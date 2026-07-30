"""Calibrate the edge-bleeding metrics on real data before they are trusted.

Synthetic unit tests (``ablations/tests/test_metrics.py``) prove the metrics
are correct on a known step edge. That is necessary but not sufficient: a
metric can be correct and still be useless on a real benchmark if its dynamic
range collapses there. This script measures that range directly.

For each dataset it takes the ground truth, applies a controlled degradation
(Gaussian blur of the depth map, then optional edge displacement), and reports
the whole metric panel as a function of degradation strength. The GT-vs-GT row
is the ceiling; the heavily-blurred row is the floor. Any metric whose values
do not separate those rows is reported as uninformative on that dataset.

    python scripts/calibrate_edge_metrics.py --datasets nyu vkitti2 --n 40
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ablations.datasets import DATASET_SPECS, build_dataset       # noqa: E402
from ablations.metrics import (ALL_METRIC_KEYS, EBWConfig,        # noqa: E402
                               MetricAccumulator, MetricConfig, evaluate_image)

REPORT_KEYS = ["a1", "abs_rel", "bf1", "bprec", "brec", "dbe_acc", "dbe_comp",
               "ebw", "ebw_gt", "ebw_excess", "fpr", "err_ratio"]


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    k = int(6 * sigma) | 1
    ax = torch.arange(k, dtype=torch.float32, device=x.device) - k // 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).view(1, 1, 1, -1)
    y = x[None, None]
    y = F.conv2d(F.pad(y, (k // 2, k // 2, 0, 0), mode="replicate"), g)
    y = F.conv2d(F.pad(y, (0, 0, k // 2, k // 2), mode="replicate"), g.transpose(-1, -2))
    return y[0, 0]


def shift(x: torch.Tensor, px: int) -> torch.Tensor:
    return torch.roll(x, shifts=px, dims=-1) if px else x


def calibrate(dataset: str, n: int, device: str, img_size):
    spec = DATASET_SPECS[dataset]
    ds = build_dataset(dataset, "val", img_size=img_size, limit=n, seed=0)
    cfg = MetricConfig(min_depth=spec.min_depth, max_depth=spec.max_depth,
                       crop=spec.crop, alignment="median", boundary=True,
                       ebw=EBWConfig())

    conditions = [("gt (ceiling)", 0.0, 0), ("blur s=1", 1.0, 0),
                  ("blur s=2", 2.0, 0), ("blur s=4", 4.0, 0),
                  ("blur s=8", 8.0, 0), ("shift 4px", 0.0, 4)]
    accs = {c[0]: MetricAccumulator(ALL_METRIC_KEYS) for c in conditions}

    gen = torch.Generator(device=device)
    gen.manual_seed(0)
    for i in range(len(ds)):
        s = ds[i]
        gt = s["depth"][0].to(device)
        m = s["mask"][0].to(device)
        if m.sum() < 500:
            continue
        for label, sigma, px in conditions:
            pred = shift(gaussian_blur(gt, sigma), px)
            accs[label].update(evaluate_image(pred, gt, cfg, extra_mask=m, generator=gen))

    return {label: accs[label].mean() for label, _, _ in conditions}, len(ds)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["nyu"])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--out", default="docs/edge_metric_calibration.json")
    args = ap.parse_args()

    all_out = {}
    for dskey in args.datasets:
        print(f"\n=== {dskey} ({DATASET_SPECS[dskey].domain}, GT={DATASET_SPECS[dskey].gt_kind}) ===")
        try:
            res, n = calibrate(dskey, args.n, args.device, (args.height, args.width))
        except FileNotFoundError as e:
            print(f"  skipped: {e}")
            continue
        all_out[dskey] = res

        hdr = f"{'condition':<14}" + "".join(f"{k:>11}" for k in REPORT_KEYS)
        print(hdr)
        print("-" * len(hdr))
        for label, m in res.items():
            print(f"{label:<14}" + "".join(f"{m.get(k, float('nan')):>11.4f}"
                                           for k in REPORT_KEYS))

        # A metric is informative here if its ceiling and floor differ enough
        # to rank models apart from noise.
        print("\n  dynamic range (|gt - blur s=4|), flagged if collapsed:")
        ceil, floor = res["gt (ceiling)"], res["blur s=4"]
        for k in REPORT_KEYS:
            a, b = ceil.get(k, float("nan")), floor.get(k, float("nan"))
            if not (np.isfinite(a) and np.isfinite(b)):
                print(f"    {k:<12} NaN"); continue
            denom = max(abs(a), abs(b), 1e-9)
            rel = abs(a - b) / denom
            flag = "" if rel > 0.10 else "   <-- collapsed on this dataset"
            print(f"    {k:<12} {a:>9.4f} -> {b:>9.4f}   rel={rel:>6.2f}{flag}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_out, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
