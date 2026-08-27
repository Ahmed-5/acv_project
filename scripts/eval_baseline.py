"""Evaluate a published baseline under *this study's exact* protocol.

Every competitor number quoted in docs/07_competitive_position.md comes from
its own paper, measured with that paper's crop, resolution, alignment and
evaluation code. Comparing our numbers to those is therefore only as sound as
the assumption that all those protocols agree -- and the audit in
docs/09_gap_analysis.md found our own crop was wrong for months, so that
assumption deserves testing rather than trusting.

This script runs a baseline through the identical pipeline our model uses:
same dataset loader, same Eigen crop, same alignment, same metric code, same
resolution. It also produces the baseline's **boundary** metrics, which are
not published for any of these models.

    python scripts/eval_baseline.py --model fastdepth_v1
    python scripts/eval_baseline.py --model fastdepth_v2 --height 480 --width 640
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# The Hagaik92 checkpoints pickle their original dataset class; register the
# shim before torch.load or unpickling raises ModuleNotFoundError.
from fastdepth_ref import nyudepthv2_shim as _shim          # noqa: E402
sys.modules.setdefault("nyudepthv2", _shim)

from ablations.datasets import DATASET_SPECS, build_dataset  # noqa: E402
from ablations.metrics import (ALL_METRIC_KEYS, MetricAccumulator,  # noqa: E402
                               MetricConfig, evaluate_image)

# input_norm: what the baseline expects. Our loader emits ImageNet-normalised
# tensors; FastDepth was trained on raw [0,1] RGB, and feeding it normalised
# input silently costs ~0.23 delta_1 -- a wrong number for someone else's model
# is worse than quoting theirs, so this is explicit per baseline.
BASELINES = {
    "fastdepth_v1": ("FastDepth (MobileNetV1 + NNConv5)", "FastDepth_L1_Best.pth", "unit"),
    "fastdepth_v2": ("FastDepthV2 (MobileNetV2 + NNConv5V2)", "FastDepthV2_L1_Best.pth", "unit"),
}
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_unit(img: torch.Tensor) -> torch.Tensor:
    """Undo the loader's ImageNet normalisation, back to [0,1] RGB."""
    return (img * IMAGENET_STD.to(img) + IMAGENET_MEAN.to(img)).clamp(0, 1)
# FastDepth was trained at 224x224; feeding it our resolution directly would
# handicap it for reasons that have nothing to do with the model. We resize
# the input to its native size and upsample the prediction back, which is what
# its own evaluation code does.
NATIVE_HW = (224, 224)


def build(model_key: str, device: str):
    from fastdepth_ref.models import FastDepth, FastDepthV2
    cls = FastDepth if model_key == "fastdepth_v1" else FastDepthV2
    net = cls()
    ck = torch.load(REPO / "fastdepth_ref" / "Weights" / BASELINES[model_key][1],
                    map_location="cpu", weights_only=False)
    state = ck.get("model_state_dict", ck.get("state_dict", ck))
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing:
        print(f"  ! {len(missing)} missing keys (first: {missing[:2]})")
    return net.eval().to(device), len(missing), len(unexpected)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fastdepth_v1", choices=list(BASELINES))
    ap.add_argument("--dataset", default="nyu")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--alignment", default="none", choices=["none", "median"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "baseline_eval.json")
    args = ap.parse_args()

    label, _, norm = BASELINES[args.model]
    net, nmiss, nunexp = build(args.model, args.device)
    n_par = sum(p.numel() for p in net.parameters())
    spec = DATASET_SPECS[args.dataset]
    ds = build_dataset(args.dataset, "val", img_size=(args.height, args.width))
    dl = DataLoader(ds, batch_size=8, num_workers=6)

    cfg = MetricConfig(min_depth=spec.min_depth, max_depth=spec.max_depth,
                       crop=spec.crop, alignment=args.alignment, boundary=True)
    acc = MetricAccumulator(ALL_METRIC_KEYS)
    g = torch.Generator(device=args.device); g.manual_seed(0)

    print(f"{label}  {n_par/1e6:.2f} M params")
    print(f"  eval: {args.dataset}:val  {args.height}x{args.width}  "
          f"crop={spec.crop}  alignment={args.alignment}  input={norm}  n={len(ds)}")
    with torch.no_grad():
        for b in dl:
            img = b["image"].to(args.device)
            gt = b["depth"].to(args.device); m = b["mask"].to(args.device)
            if norm == "unit":
                img = to_unit(img)
            x = torch.nn.functional.interpolate(img, size=NATIVE_HW, mode="bilinear",
                                                align_corners=False)
            p = net(x).float()
            p = torch.nn.functional.interpolate(p, size=gt.shape[-2:], mode="bilinear",
                                                align_corners=False)
            for i in range(p.shape[0]):
                acc.update(evaluate_image(p[i, 0], gt[i, 0], cfg,
                                          extra_mask=m[i, 0].bool(), generator=g))
    r = acc.mean()
    print(f"  d1={r['a1']:.4f} d2={r['a2']:.4f} d3={r['a3']:.4f} "
          f"AbsRel={r['abs_rel']:.4f} RMSE={r['rmse']:.4f} log10={r['log10']:.4f}")
    print(f"  BF1={r['bf1']:.4f} DBE_acc={r['dbe_acc']:.2f} "
          f"EBW_excess={r['ebw_excess']:.2f} FPR={r['fpr']:.3f}")

    out = {}
    if args.out.exists():
        out = json.loads(args.out.read_text())
    out[f"{args.model}@{args.height}x{args.width}/{args.alignment}"] = {
        "label": label, "params_m": round(n_par / 1e6, 3),
        "missing_keys": nmiss, "unexpected_keys": nunexp,
        "dataset": args.dataset, "hw": [args.height, args.width],
        "crop": spec.crop, "alignment": args.alignment, "input_norm": norm,
        **{k: r[k] for k in ALL_METRIC_KEYS if k in r}, "n": r["num_images"]}
    args.out.write_text(json.dumps(out, indent=2))
    print(f"  -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
