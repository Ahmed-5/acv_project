"""Do the "learnable" DoG sigmas actually learn anything?

DoGDepthNet parameterises its Difference-of-Gaussians bank by log-sigma and
calls the scales adaptive. That is a claim, and it is cheap to check: every
run records the sigmas at initialisation, their trajectory during training,
and their final values. This script aggregates those across all runs and asks

  1. how far do the sigmas move, in relative terms?
  2. does the movement depend on the sigma learning rate (``lr_dog_frac``),
     the number of scales, or the loss subset?
  3. is drift associated with better metrics, or is it noise?

If the answer to (1) is "essentially nowhere", then the mechanism is a *fixed*
multi-scale band-pass filter bank with six spare parameters, and the paper
should describe it that way. That is a legitimate and useful finding; what
would not be legitimate is calling the scales adaptive without checking.

    python scripts/analyze_sigmas.py
    python scripts/analyze_sigmas.py --suite dog_design --plot
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# A relative move below this is indistinguishable from optimiser noise on a
# parameter that only sees a few hundred gradient steps.
NEGLIGIBLE = 0.02        # 2 %


def runs_root() -> Path:
    return Path(os.environ.get("ACV_RUNS", REPO / "ablation_runs"))


# Throwaway verification runs live under $ACV_RUNS too, but they are 40-60 step
# toys whose sigmas could not have moved regardless. Including them would bias
# the "do the sigmas move?" statistic toward "no" for the wrong reason.
SCRATCH = ("smoke", "timing", "outdoor_smoke", "timing_probe")


def collect(suites: Optional[List[str]]) -> List[dict]:
    root = runs_root()
    dirs = ([root / s for s in suites] if suites
            else [d for d in root.iterdir() if d.is_dir() and d.name not in SCRATCH])
    out = []
    for d in dirs:
        if not d.is_dir():
            continue
        for mf in sorted(d.glob("*/*/metrics.json")):
            try:
                r = json.loads(mf.read_text())
            except json.JSONDecodeError:
                continue
            if r.get("status") != "ok" or not r.get("learned_sigmas"):
                continue
            fin = np.asarray(r["learned_sigmas"], float)
            init = np.asarray(r.get("initial_sigmas") or [], float)
            if init.size != fin.size:
                # Runs from before trajectory recording: reconstruct the
                # initialisation from the model config's geometric ladder.
                cfg = json.loads((mf.parent / "config.json").read_text())
                base = cfg["model"]["dog_sigma_base"]
                n = cfg["model"]["dog_scales"]
                init = np.asarray([[base * 2 ** i, base * 2 ** (i + 1)]
                                   for i in range(n)], float)
            if init.shape != fin.shape:
                continue
            drift = np.abs(fin - init) / np.maximum(init, 1e-8)

            m = r.get("metrics", {}).get(r.get("val_key", ""), {})
            out.append({
                "suite": d.name, "name": r["name"], "seed": r.get("seed"),
                "n_scales": fin.shape[0],
                "lr_dog_frac": json.loads((mf.parent / "config.json").read_text())
                               ["optim"]["lr_dog_frac"],
                "steps": json.loads((mf.parent / "config.json").read_text())
                         ["optim"]["total_steps"],
                "init": init.tolist(), "final": fin.tolist(),
                "drift_max": float(drift.max()), "drift_mean": float(drift.mean()),
                "traj": r.get("sigma_trajectory"),
                "a1": m.get("a1", float("nan")), "bf1": m.get("bf1", float("nan")),
                "ebw_excess": m.get("ebw_excess", float("nan")),
            })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", nargs="*", default=None)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "sigma_analysis.json")
    args = ap.parse_args()

    rows = collect(args.suite)
    if not rows:
        print("no runs with sigma records found"); return 1

    print(f"{len(rows)} runs with recorded sigmas "
          f"across {len(set(r['suite'] for r in rows))} suite(s)\n")

    d = np.array([r["drift_max"] for r in rows])
    print("=== relative drift of the sigmas over training (max over the 2k scales) ===")
    print(f"  median {np.median(d):.4%}   mean {d.mean():.4%}   "
          f"p95 {np.percentile(d, 95):.4%}   max {d.max():.4%}")
    n_moved = int((d > NEGLIGIBLE).sum())
    print(f"  runs moving more than {NEGLIGIBLE:.0%}: {n_moved}/{len(rows)}")
    if n_moved == 0:
        print("\n  >> The sigmas do not move. Under this schedule the DoG bank is a")
        print("     FIXED multi-scale band-pass filter, and the six log-sigma")
        print("     parameters are inert. Compare against the dog_design arms with")
        print("     lr_dog_frac=1.0 and dog_learnable_sigma=false before concluding")
        print("     that adaptivity is unnecessary rather than merely unreached.\n")

    # grouped views
    for key in ("lr_dog_frac", "n_scales", "steps", "suite"):
        groups: Dict[object, List[float]] = defaultdict(list)
        for r in rows:
            groups[r[key]].append(r["drift_max"])
        if len(groups) < 2:
            continue
        print(f"=== drift by {key} ===")
        print(f"  {key:<14}{'n':>5}{'median drift':>15}{'max drift':>12}")
        for k in sorted(groups, key=str):
            v = np.array(groups[k])
            print(f"  {str(k):<14}{len(v):>5}{np.median(v):>14.4%}{v.max():>12.4%}")
        print()

    # where do they end up, on average?
    by_scales: Dict[int, List[np.ndarray]] = defaultdict(list)
    for r in rows:
        by_scales[r["n_scales"]].append(np.asarray(r["final"]))
    print("=== final sigma pairs (mean +- sd across runs) ===")
    for n in sorted(by_scales):
        arr = np.stack(by_scales[n])
        init = np.asarray(rows[[r["n_scales"] for r in rows].index(n)]["init"])
        print(f"  {n} scales, {arr.shape[0]} runs")
        for i in range(n):
            print(f"    scale {i}: init ({init[i, 0]:.3f}, {init[i, 1]:.3f})  ->  "
                  f"({arr[:, i, 0].mean():.4f}+-{arr[:, i, 0].std():.4f}, "
                  f"{arr[:, i, 1].mean():.4f}+-{arr[:, i, 1].std():.4f})")
    print()

    # does drift buy anything?
    ok = [r for r in rows if np.isfinite(r["a1"])]
    if len(ok) > 8 and np.std([r["drift_max"] for r in ok]) > 1e-9:
        print("=== association between drift and quality (Spearman) ===")
        try:
            from scipy.stats import spearmanr
            sys.path.insert(0, str(REPO))
            from ablations.analyze import holm_bonferroni

            x = [r["drift_max"] for r in ok]
            metrics, rhos, ps = [], [], []
            for m in ("a1", "bf1", "ebw_excess"):
                y = [r[m] for r in ok]
                good = [i for i in range(len(y)) if np.isfinite(y[i])]
                if len(good) > 8:
                    rho, p = spearmanr([x[i] for i in good], [y[i] for i in good])
                    metrics.append(m); rhos.append(rho); ps.append(p)
            adj = holm_bonferroni(ps)
            for m, rho, p, pa in zip(metrics, rhos, ps, adj):
                mark = "*" if pa < 0.05 else " "
                print(f"  drift vs {m:<12} rho={rho:+.3f}  p={p:.4f}  "
                      f"p_holm={pa:.4f} {mark}")
            print(f"  n={len(ok)} runs. This is observational, not causal: loss")
            print("  subsets that sharpen edges may also produce larger sigma")
            print("  gradients. The causal test is the lr_dog_frac arm of")
            print("  suites/dog_design.yaml, which varies the sigma learning rate")
            print("  while holding the loss fixed.")
        except Exception as e:                                   # noqa: BLE001
            print(f"  (scipy unavailable: {e})")
        print()

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        traj_rows = [r for r in rows if r.get("traj")]
        if traj_rows:
            fig, ax = plt.subplots(figsize=(7, 4.4))
            for r in traj_rows[:40]:
                steps = [t["step"] for t in r["traj"]]
                s = np.array([t["sigmas"] for t in r["traj"]], float)
                for i in range(s.shape[1]):
                    ax.plot(steps, s[:, i, 0] / s[0, i, 0], alpha=0.35, lw=0.9)
            ax.axhline(1.0, color="black", lw=1)
            ax.set_xlabel("optimiser step")
            ax.set_ylabel(r"$\sigma_1$ / $\sigma_1$(init)")
            ax.set_title("DoG sigma trajectories, normalised to initialisation")
            ax.grid(alpha=0.3)
            fig.tight_layout()
            p = REPO / "docs" / "sigma_trajectories.png"
            fig.savefig(p, dpi=170); plt.close(fig)
            print(f"plot -> {p}")
        else:
            print("no trajectories recorded yet (runs predate trajectory logging)")

    args.out.write_text(json.dumps(
        {"n_runs": len(rows), "negligible_threshold": NEGLIGIBLE,
         "drift_median": float(np.median(d)), "drift_max": float(d.max()),
         "n_runs_moving": n_moved,
         "runs": [{k: v for k, v in r.items() if k != "traj"} for r in rows]},
        indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
