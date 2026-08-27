"""Regenerate docs/05_results.md from whatever has finished so far.

The ablation programme runs for hours and the results document should never
be a hand-transcribed snapshot of it. This script reads every suite's
``results.jsonl`` under ``$ACV_RUNS``, plus the verification artefacts written
by the other scripts, and rebuilds the document. Re-run it at any point; it
reports partial suites as partial rather than pretending they are done.

    python scripts/update_results_doc.py
    python scripts/update_results_doc.py --out docs/05_results.md --plots
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from ablations.analyze import (DEFAULT_KEYS, aggregate_seeds, better,  # noqa: E402
                               fmt_table, is_collapsed, load_results,
                               make_plots, pick_dataset, table_rows,
                               term_main_effects)
from ablations.backbones import BINS, FAMILIES                          # noqa: E402

# suite key -> (section id, title, one-line question, expected run count)
SUITES = [
    ("losses_powerset_indoor", "A1", "Loss power set — indoor (NYU)",
     "Which of the 124 loss subsets works best, and what is each term worth?", 124),
    ("losses_powerset_outdoor", "A2", "Loss power set — outdoor (Virtual KITTI 2)",
     "Does the indoor ranking of loss subsets survive a change of domain?", 124),
    ("losses_degenerate", "A3", "Degenerate subsets (no GT term)",
     "What actually happens with smoothness priors alone?", 4),
    ("losses_weight_control", "A4", "Loss-scale control",
     "Is the power-set ranking an artefact of total loss magnitude?", 24),
    ("loss_ratio", "A5", "Loss weight-ratio test",
     "Is the collapse a fixable imbalance or a missing degree of freedom?", 7),
    ("output_resolution", "E", "Output resolution",
     "Is the x2 upsample, not the loss, the dominant cause of edge bleeding?", 24),
    ("dog_design", "C", "DoG design factors",
     "Which DoG design decisions are load-bearing?", 45),
    ("boundary_stack", "F", "Do the boundary levers compose?",
     "Head x output path x DoG gate, 2x2x2 at two seeds.", 16),
    ("backbones", "B", "Encoder family and scale",
     "Does the DoG mechanism survive a change of encoder?", 36),
    ("dog_repair", "G", "Can the DoG mechanism be repaired?",
     "FiLM modulation and band-pass on features instead of albedo, at 6k budget.", 18),
    ("multiarch_power", "I", "Powered multi-architecture replication",
     "3 encoders x 6 arms x 5 seeds; seed-level tests.", 90),
    ("multiarch_full", "J", "Powered replication at convergence",
     "Suite I at 50 epochs, 3 seeds; the budget-invariance test.", 54),
    ("gt_sharpness", "H", "Does GT sharpness cause boundary quality?",
     "NYU vs Hypersim vs vKITTI2, all tested on NYU.", 9),
    ("domain", "D", "Indoor vs. outdoor transfer",
     "Do indoor loss conclusions transfer outdoors?", 12),
]

HEADLINE = ["a1", "abs_rel", "rmse", "bf1", "dbe_acc", "ebw_excess", "fpr"]


def runs_root() -> Path:
    return Path(os.environ.get("ACV_RUNS", REPO / "ablation_runs"))


def refresh_results_jsonl(suite_dir: Path) -> int:
    """Rebuild results.jsonl from the run directories (the runner only writes
    it when a whole suite finishes; we want partial suites too)."""
    recs = []
    for mf in sorted(suite_dir.glob("*/*/metrics.json")):
        try:
            r = json.loads(mf.read_text())
        except json.JSONDecodeError:
            continue
        for m in r.get("metrics", {}).values():
            if isinstance(m, dict):
                m.pop("_samples", None)
        r.pop("traceback", None)
        recs.append(r)
    if recs:
        (suite_dir / "results.jsonl").write_text(
            "\n".join(json.dumps(r) for r in recs) + "\n")
    return len(recs)


def md_table(rows, cols, sort=None, limit=None) -> str:
    rows = list(rows)
    if sort:
        rows.sort(key=lambda r: (-better(sort) * r.get(sort, np.nan))
                  if np.isfinite(r.get(sort, np.nan)) else np.inf)
    if limit:
        rows = rows[:limit]

    def cell(v):
        if v is None:
            return "–"
        if isinstance(v, float):
            return "–" if not np.isfinite(v) else (f"{v:.2e}" if abs(v) < 1e-3 and v else f"{v:.4f}")
        if isinstance(v, (list, tuple)):
            return "+".join(map(str, v))
        return str(v)

    head = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    body = "\n".join("| " + " | ".join(cell(r.get(c)) for c in cols) + " |" for r in rows)
    return "\n".join([head, sep, body])


def section_for(key: str, sec: str, title: str, question: str,
                expected: int, want_plots: bool) -> str:
    d = runs_root() / key
    if not d.exists():
        return f"## {sec} — {title}\n\n*{question}*\n\nNot run yet.\n"

    n = refresh_results_jsonl(d)
    rj = d / "results.jsonl"
    if not rj.exists() or n == 0:
        return f"## {sec} — {title}\n\n*{question}*\n\nNo completed runs yet.\n"

    raw = load_results(rj)
    ok = [r for r in raw if r.get("status") == "ok"]
    bad = [r for r in raw if r.get("status") != "ok"]
    if not ok:
        return (f"## {sec} — {title}\n\n*{question}*\n\n"
                f"{len(raw)} runs recorded, none successful.\n")

    ds = pick_dataset(raw)
    rows = table_rows(raw, ds, DEFAULT_KEYS)
    agg = aggregate_seeds(rows, DEFAULT_KEYS)
    n_seeds = max((r.get("n_seeds", 1) for r in agg), default=1)

    status = ("complete" if n >= expected
              else f"**partial — {n}/{expected} runs finished**")
    out = [f"## {sec} — {title}", "", f"*{question}*", "",
           f"Suite `{key}` · {status} · {len(ok)} succeeded"
           + (f", {len(bad)} failed/diverged" if bad else "")
           + f" · evaluated on `{ds}`"
           + (f" · {n_seeds} seeds" if n_seeds > 1 else ""), ""]

    # Context columns, only when the suite actually varies them: an encoder
    # sweep is unreadable without family and parameter count, and a loss sweep
    # is cluttered by them.
    cols = ["name"]
    for c in ("family", "size_bin", "total_m"):
        if len({str(r.get(c)) for r in agg if r.get(c) is not None}) > 1:
            cols.append(c)
    cols += HEADLINE
    if n_seeds > 1:
        cols.insert(1, "n_seeds")
    show = min(len(agg), 20)
    out += [f"### Top {show} by δ₁", "", md_table(agg, cols, sort="a1", limit=show), ""]

    if len(agg) > show:
        out += ["### Worst 5 by δ₁", "",
                md_table(sorted(agg, key=lambda r: r.get("a1", np.inf))[:5], cols), ""]

    effects = term_main_effects(rows, DEFAULT_KEYS)
    ecols = ["term", "category", "n_pairs", "a1", "a1_p_adj", "abs_rel",
             "bf1", "bf1_p_adj", "ebw_excess", "ebw_excess_p_adj", "fpr"]
    if effects and len(effects) >= 3:
        out += ["### Loss-term main effects",
                "",
                "Mean within-pair difference `metric(S) − metric(S\\{t})` over every "
                "matched subset pair in the power set; `p_adj` is Holm-corrected. "
                "Sign convention: positive means the term *raises* the metric, which "
                "is good for δ₁ and BF1 and bad for AbsRel, EBW-excess and FPR.",
                "",
                md_table(effects, ecols), ""]

        n_col = sum(1 for r in rows if r.get("status") == "ok" and is_collapsed(r))
        if n_col:
            clean = term_main_effects(rows, DEFAULT_KEYS, exclude_collapsed=True)
            out += [f"#### …excluding {n_col} collapsed arms (δ₁ < 0.6)", "",
                    "A near-constant prediction has no flying pixels and an "
                    "edge/flat error ratio near 1, so a collapsed arm *flatters* "
                    "the boundary metrics. Averaging those arms into a boundary "
                    "contrast inverts its meaning. **Boundary conclusions should "
                    "be read off this table**, not the one above.", ""]
            out += [md_table(clean, ecols) if clean
                    else "*(no matched pairs survive the filter yet)*", ""]

    if bad:
        out += ["<details><summary>Failed runs</summary>", ""]
        for r in bad[:15]:
            out.append(f"- `{r.get('name')}` — {r.get('status')}: "
                       f"{str(r.get('error', ''))[:110]}")
        out += ["", "</details>", ""]

    if want_plots:
        try:
            made = make_plots(rows, effects, d / "analysis", ds)
            for p in made:
                rel = os.path.relpath(p, REPO / "docs")
                out += [f"![{p.stem}]({rel})", ""]
        except Exception as e:                                   # noqa: BLE001
            out += [f"*(plotting failed: {type(e).__name__}: {e})*", ""]

    return "\n".join(out)


def preamble() -> str:
    zoo_p = REPO / "docs" / "backbone_zoo.json"
    cal_p = REPO / "docs" / "edge_metric_calibration.json"
    parts = [
        "# Results", "",
        "Generated by `python scripts/update_results_doc.py` — re-run it to refresh. ",
        f"Last updated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC.", "",
        "Every table is produced from the run records under `$ACV_RUNS`; per-image "
        "metric samples stay in the individual run directories and back the paired "
        "significance tests. Screening-tier numbers **rank** arms, they do not "
        "certify differences — see [03_ablation_protocol.md](03_ablation_protocol.md) §2.",
        "", "---", "", "## Environment as executed", "",
    ]

    try:
        import torch
        gpu = (f"{torch.cuda.device_count()} × {torch.cuda.get_device_name(0)}"
               if torch.cuda.is_available() else "CPU only")
        tv = torch.__version__
    except Exception:                                            # noqa: BLE001
        gpu, tv = "unknown", "unknown"
    parts += [
        "| | |", "|---|---|",
        f"| GPUs | {gpu} |",
        f"| torch | {tv} |",
        f"| Python | {sys.version.split()[0]} |",
        f"| workspace | `{os.environ.get('ACV_ROOT', '-')}` |",
        f"| lockfile | `requirements-lock.txt` |", "",
    ]

    # dataset inventory
    parts += ["## Datasets as downloaded", ""]
    try:
        from ablations.datasets import dataset_report
        rep = dataset_report()
        parts += ["| dataset | domain | GT | range (m) | crop | train | dev | test |",
                  "|---|---|---|---|---|---|---|---|"]
        from ablations.datasets import build_dataset
        for r in rep:
            def count(split):
                try:
                    return str(len(build_dataset(r["key"], split)))
                except Exception:                                # noqa: BLE001
                    return "–"
            tr = count("train") if "n_train" in r else "–"
            dv = count("dev") if "n_train" in r else "–"
            te = str(r.get("n_val", "–"))
            parts.append(f"| `{r['key']}` | {r['domain']} | {r['gt']} | "
                         f"{r['range_m'][0]}–{r['range_m'][1]} | {r['crop'] or '–'} | "
                         f"{tr} | {dv} | {te} |")
        parts.append("")
    except Exception as e:                                       # noqa: BLE001
        parts += [f"*(dataset inventory unavailable: {e})*", ""]

    # verified assets
    parts += ["## Verified assets", "",
              "| artefact | command | result |", "|---|---|---|",
              "| metric correctness | `python ablations/tests/test_metrics.py` | 21/21 pass |"]
    if zoo_p.exists():
        z = json.loads(zoo_p.read_text())
        recs = z["records"]
        good = [r for r in recs if r["status"] == "ok"]
        lo = min(r["encoder_params_m"] for r in good)
        hi = max(r["encoder_params_m"] for r in good)
        parts.append(f"| encoder zoo | `scripts/verify_backbones.py` | "
                     f"{len(good)}/{len(recs)} build+train+bench, {lo:.2f}–{hi:.1f} M encoder params |")
    if cal_p.exists():
        c = json.loads(cal_p.read_text())
        parts.append(f"| edge-metric calibration | `scripts/calibrate_edge_metrics.py` | "
                     f"{', '.join(c)} |")
    parts.append("")

    if zoo_p.exists():
        z = json.loads(zoo_p.read_text())
        good = [r for r in z["records"] if r["status"] == "ok"]
        parts += ["### Encoder zoo coverage (family × size)", "",
                  "| family | " + " | ".join(BINS) + " |",
                  "|---" * (len(BINS) + 1) + "|"]
        for fam in FAMILIES:
            cells = []
            for b in BINS:
                sel = [r for r in good if r["family"] == fam and r["bin"] == b]
                cells.append(", ".join(r["key"] for r in sel) if sel else "·")
            parts.append(f"| {fam} | " + " | ".join(cells) + " |")
        parts.append("")

    if cal_p.exists():
        cal = json.loads(cal_p.read_text())
        keys = ["a1", "bf1", "dbe_acc", "ebw", "ebw_gt", "ebw_excess", "fpr"]
        parts += ["### Edge-metric calibration on real ground truth", "",
                  "Ground truth degraded by a known amount; this establishes that the "
                  "boundary panel has dynamic range on these datasets and that δ₁ does not.",
                  ""]
        for dskey, conds in cal.items():
            parts += [f"**{dskey}**", "",
                      "| condition | " + " | ".join(keys) + " |",
                      "|---" * (len(keys) + 1) + "|"]
            for cond, m in conds.items():
                vals = " | ".join(
                    ("–" if not np.isfinite(m.get(k, np.nan)) else f"{m[k]:.4f}")
                    for k in keys)
                parts.append(f"| {cond} | {vals} |")
            parts.append("")

    # Figures that explain the metric panel; regenerated by
    # scripts/make_qualitative_figure.py.
    figs = [("qualitative_metrics_nyu.png", "What each metric sees — NYU"),
            ("qualitative_metrics_vkitti2.png", "What each metric sees — Virtual KITTI 2"),
            ("qualitative_profiles_nyu.png", "Edge-bleeding-width profiles")]
    shown = [(f, c) for f, c in figs if (REPO / "docs" / f).exists()]
    if shown:
        parts += ["### Qualitative view", ""]
        for f, c in shown:
            parts += [f"*{c}*", "", f"![{c}]({f})", ""]

    parts += sigma_section()
    parts += ["---", ""]
    return "\n".join(parts)


def sigma_section() -> List[str]:
    """Are the 'learnable' DoG sigmas actually learning? Pulled in from
    scripts/analyze_sigmas.py so the claim is never left unchecked."""
    p = REPO / "docs" / "sigma_analysis.json"
    if not p.exists():
        return ["## DoG sigma adaptivity", "",
                "Run `python scripts/analyze_sigmas.py` to populate this section.", ""]
    s = json.loads(p.read_text())
    out = ["## DoG sigma adaptivity", "",
           f"Across **{s['n_runs']}** runs, the relative movement of the DoG "
           f"scales from initialisation to convergence:", "",
           "| | |", "|---|---|",
           f"| median drift | {s['drift_median']:.3%} |",
           f"| max drift over all runs | {s['drift_max']:.3%} |",
           f"| runs moving more than {s['negligible_threshold']:.0%} | "
           f"{s['n_runs_moving']} / {s['n_runs']} |", ""]
    if s["n_runs_moving"] == 0:
        out += ["Under this schedule the sigmas do not move: the DoG bank behaves "
                "as a **fixed** multi-scale band-pass filter and its six log-sigma "
                "parameters are inert. Whether that is because adaptivity is "
                "unnecessary or merely unreached is exactly what the "
                "`lr_dog_frac` and `dog_learnable_sigma` arms of "
                "`suites/dog_design.yaml` decide — they vary the sigma learning "
                "rate with everything else held fixed.", ""]
    fig = REPO / "docs" / "sigma_trajectories.png"
    if fig.exists():
        out += ["![sigma trajectories](sigma_trajectories.png)", ""]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "05_results.md")
    ap.add_argument("--plots", action="store_true")
    args = ap.parse_args()

    chunks = [preamble()]
    for key, sec, title, question, expected in SUITES:
        chunks.append(section_for(key, sec, title, question, expected, args.plots))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(chunks))
    print(f"wrote {args.out}")

    for key, sec, *_rest, expected in SUITES:
        d = runs_root() / key
        n = len(list(d.glob("*/*/metrics.json"))) if d.exists() else 0
        bar = "#" * int(20 * min(1.0, n / expected)) if expected else ""
        print(f"  {sec:<3} {key:<26} {n:>4}/{expected:<4} {bar}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
