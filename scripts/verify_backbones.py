"""Instantiate every backbone in the zoo and record what it actually is.

Nothing in the ablation should rely on a guessed parameter count or an assumed
feature-map layout. This script builds each entry, runs a forward and backward
pass through the full DoGDepthNet wrapper, and writes the measured facts to
``docs/backbone_zoo.json`` — which is then the single source of truth for the
encoder table in the paper.

    python scripts/verify_backbones.py                 # random init, fast
    python scripts/verify_backbones.py --pretrained    # also fetch weights
    python scripts/verify_backbones.py --device cuda --bench
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ablations.backbones import BACKBONE_ZOO, BINS, FAMILIES        # noqa: E402
from ablations.models import ModelConfig, build_model               # noqa: E402


def probe(key: str, args) -> dict:
    rec = {"key": key, "timm_name": BACKBONE_ZOO[key].timm_name,
           "family": BACKBONE_ZOO[key].family, "bin": BACKBONE_ZOO[key].bin,
           "note": BACKBONE_ZOO[key].note}
    try:
        cfg = ModelConfig(backbone=key, pretrained=args.pretrained)
        net = build_model(cfg).to(args.device)
        rec.update(net.encoder.describe())
        rec.update(net.param_counts())

        # Every backbone is probed at the SAME source resolution; the network
        # pads internally for encoders with a stride/window constraint.
        h, w = args.height, args.width
        x = torch.randn(args.batch, 3, h, w, device=args.device)

        net.train()
        y = net(x)
        loss = y.mean()
        loss.backward()
        rec["out_shape"] = list(y.shape)
        rec["out_matches_input"] = list(y.shape[-2:]) == [h, w]
        rec["grad_ok"] = any(p.grad is not None and torch.isfinite(p.grad).all()
                             for p in net.parameters() if p.requires_grad)
        rec["input_hw"] = [h, w]

        if args.bench:
            net.eval()
            with torch.no_grad():
                for _ in range(3):
                    net(x[:1])
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(10):
                    net(x[:1])
                if args.device.startswith("cuda"):
                    torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / 10
            rec["latency_ms"] = round(dt * 1000, 2)
            rec["fps"] = round(1.0 / dt, 1)
            if args.device.startswith("cuda"):
                rec["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
                torch.cuda.reset_peak_memory_stats()

        rec["status"] = "ok"
        del net, x, y
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    except Exception as e:                                   # noqa: BLE001
        rec["status"] = "FAILED"
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc(limit=3)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--width", type=int, default=416)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", default="docs/backbone_zoo.json")
    args = ap.parse_args()

    keys = args.only or list(BACKBONE_ZOO)
    print(f"probing {len(keys)} backbones on {args.device} "
          f"(pretrained={args.pretrained}, bench={args.bench})\n")

    hdr = f"{'key':<10} {'family':<20} {'bin':<6} {'enc M':>7} {'tot M':>7} {'levels':>7} {'strides':<22}"
    if args.bench:
        hdr += f" {'ms':>7}"
    print(hdr)
    print("-" * (len(hdr) + 2))

    records = []
    for k in keys:
        r = probe(k, args)
        records.append(r)
        if r["status"] == "ok":
            line = (f"{k:<10} {r['family']:<20} {r['bin']:<6} "
                    f"{r['encoder_params_m']:>7.2f} {r['total_m']:>7.2f} "
                    f"{r['num_levels']:>7} {str(r['reductions']):<22}")
            if args.bench:
                line += f" {r['latency_ms']:>7.1f}"
            print(line)
        else:
            print(f"{k:<10} {r['family']:<20} {r['bin']:<6}   FAILED  {r['error'][:60]}")

    ok = [r for r in records if r["status"] == "ok"]
    bad = [r for r in records if r["status"] != "ok"]
    print(f"\n{len(ok)}/{len(records)} usable")

    # coverage of the (family x bin) design grid
    print("\ncoverage of the family x size design grid:")
    print(f"  {'':<20}" + "".join(f"{b:>8}" for b in BINS))
    for fam in FAMILIES:
        cells = []
        for b in BINS:
            n = sum(1 for r in ok if r["family"] == fam and r["bin"] == b)
            cells.append(f"{n if n else '.':>8}")
        print(f"  {fam:<20}" + "".join(cells))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "device": args.device, "pretrained": args.pretrained,
        "input_hw": [args.height, args.width],
        "torch": torch.__version__,
        "records": records,
    }, indent=2))
    print(f"\nwrote {out}")

    if bad:
        print("\nfailures:")
        for r in bad:
            print(f"  {r['key']}: {r['error']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
