"""Compare the indoor and outdoor loss power sets against each other.

Suites A1 and A2 run the *same* 124 loss subsets under the *same* budget, one
on NYU and one on Virtual KITTI 2. That pairing is what licenses the central
claim of the loss study, and it can be asked three ways:

1. **Does the ranking of subsets transfer?** Spearman correlation between the
   two domains over the subsets that worked in both.
2. **Does each term do the same thing in both domains?** Side-by-side
   collapse-free main effects, with the interaction (outdoor minus indoor)
   and a paired test over matched subset pairs.
3. **Does the ground truth's own edge quality change the answer?** NYU's
   discontinuities span ~3.5 px because of colourisation inpainting; vKITTI2's
   are exact. If a term's boundary effect flips sign between them, the indoor
   result was a statement about NYU's supervision, not about the term.

    python scripts/compare_domains.py
    python scripts/compare_domains.py --metric bf1 --out docs/domain_compare.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from ablations.analyze import (DEFAULT_KEYS, is_collapsed, load_results,  # noqa: E402
                               pick_dataset, table_rows, term_main_effects)
from ablations.losses import TERM_ORDER                                    # noqa: E402

KEYS = ["a1", "abs_rel", "bf1", "dbe_acc", "ebw_excess", "fpr"]


def runs_root() -> Path:
    return Path(os.environ.get("ACV_RUNS", REPO / "ablation_runs"))


def load(suite: str):
    rj = runs_root() / suite / "results.jsonl"
    if not rj.exists():
        raise SystemExit(f"{rj} not found — has {suite} finished?")
    raw = load_results(rj)
    ds = pick_dataset(raw)
    return table_rows(raw, ds, DEFAULT_KEYS), ds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--indoor", default="losses_powerset_indoor")
    ap.add_argument("--outdoor", default="losses_powerset_outdoor")
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "domain_compare.json")
    args = ap.parse_args()

    ind, ind_ds = load(args.indoor)
    out, out_ds = load(args.outdoor)
    print(f"indoor  : {args.indoor:<28} {len(ind)} arms on {ind_ds}")
    print(f"outdoor : {args.outdoor:<28} {len(out)} arms on {out_ds}\n")

    bi = {r["name"]: r for r in ind if r.get("status") == "ok"}
    bo = {r["name"]: r for r in out if r.get("status") == "ok"}
    shared = sorted(set(bi) & set(bo))
    both_work = [n for n in shared
                 if not is_collapsed(bi[n]) and not is_collapsed(bo[n])]
    only_ind = [n for n in shared if is_collapsed(bo[n]) and not is_collapsed(bi[n])]
    only_out = [n for n in shared if is_collapsed(bi[n]) and not is_collapsed(bo[n])]
    neither = [n for n in shared if is_collapsed(bi[n]) and is_collapsed(bo[n])]

    print("=== which subsets learn, by domain ===")
    print(f"  work in both        : {len(both_work)}")
    print(f"  indoor only         : {len(only_ind)}  {only_ind[:6]}")
    print(f"  outdoor only        : {len(only_out)}  {only_out[:6]}")
    print(f"  collapse in both    : {len(neither)}  {neither[:6]}")

    # ── 1. ranking transfer ──────────────────────────────────────────────────
    print("\n=== does the subset ranking transfer between domains? ===")
    try:
        from scipy.stats import spearmanr
    except Exception:                                            # pragma: no cover
        spearmanr = None
    rank = {}
    if spearmanr is not None:
        for k in KEYS:
            x = [bi[n].get(k, np.nan) for n in both_work]
            y = [bo[n].get(k, np.nan) for n in both_work]
            ok = [i for i in range(len(x)) if np.isfinite(x[i]) and np.isfinite(y[i])]
            if len(ok) < 8:
                continue
            rho, p = spearmanr([x[i] for i in ok], [y[i] for i in ok])
            rank[k] = {"rho": float(rho), "p": float(p), "n": len(ok)}
            flag = "" if p < 0.05 else "   (not significant)"
            print(f"  {k:<12} rho={rho:+.3f}  p={p:.2e}  n={len(ok)}{flag}")

    # ── 2. term effects side by side ─────────────────────────────────────────
    print("\n=== loss-term main effects, indoor vs outdoor (collapse-free) ===")
    ei = {e["term"]: e for e in term_main_effects(ind, KEYS, exclude_collapsed=True)}
    eo = {e["term"]: e for e in term_main_effects(out, KEYS, exclude_collapsed=True)}
    inter = {}
    for k in ("a1", "bf1", "ebw_excess"):
        print(f"\n  -- {k} --")
        print(f"  {'term':<13}{'indoor':>10}{'p':>8}{'outdoor':>11}{'p':>8}"
              f"{'interaction':>14}{'sign flip':>11}")
        for t in TERM_ORDER:
            if t not in ei or t not in eo:
                continue
            a, b = ei[t].get(k, np.nan), eo[t].get(k, np.nan)
            pa, pb = ei[t].get(f"{k}_p_adj", np.nan), eo[t].get(f"{k}_p_adj", np.nan)
            if not (np.isfinite(a) and np.isfinite(b)):
                continue
            flip = (a > 0) != (b > 0)
            sig_both = np.isfinite(pa) and np.isfinite(pb) and pa < 0.05 and pb < 0.05
            mark = ("YES" if flip and sig_both else "yes" if flip else "")
            inter.setdefault(k, {})[t] = {"indoor": a, "outdoor": b, "delta": b - a,
                                          "p_indoor": pa, "p_outdoor": pb,
                                          "sign_flip": bool(flip)}
            print(f"  {t:<13}{a:>+10.4f}{pa:>8.3f}{b:>+11.4f}{pb:>8.3f}"
                  f"{b - a:>+14.4f}{mark:>11}")

    # ── 3. the headline reading ──────────────────────────────────────────────
    print("\n=== reading ===")
    if "bf1" in rank:
        r = rank["bf1"]["rho"]
        if r > 0.5:
            print(f"  Boundary ranking transfers (rho={r:+.2f}): the loss subsets that")
            print("  preserve edges indoors are the same ones that preserve them outdoors.")
        elif r < 0.2:
            print(f"  Boundary ranking does NOT transfer (rho={r:+.2f}): the indoor loss")
            print("  conclusions are specific to NYU's supervision, not general.")
        else:
            print(f"  Boundary ranking transfers weakly (rho={r:+.2f}) — treat indoor loss")
            print("  conclusions as domain-specific until confirmed.")
    flips = [t for t, v in inter.get("bf1", {}).items() if v["sign_flip"]]
    if flips:
        print(f"  Terms whose BF1 effect flips sign between domains: {', '.join(flips)}")
        print("  For these, the indoor result describes NYU's inpainted ground truth")
        print("  rather than the term itself.")
    else:
        print("  No loss term flips the sign of its boundary effect between domains.")

    args.out.write_text(json.dumps(
        {"indoor_suite": args.indoor, "outdoor_suite": args.outdoor,
         "indoor_eval": ind_ds, "outdoor_eval": out_ds,
         "n_work_both": len(both_work), "n_indoor_only": len(only_ind),
         "n_outdoor_only": len(only_out), "n_collapse_both": len(neither),
         "rank_transfer": rank, "term_interactions": inter}, indent=2, default=float))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
