"""Turn ``results.jsonl`` into the tables, tests and figures a paper needs.

Three things this does that a plain "print the mean" script does not:

1. **Paired significance testing.** Every run stores its per-image metric
   samples, and every arm sees the same evaluation images in the same order,
   so two arms can be compared with a *paired* bootstrap over images. That is
   far more sensitive than comparing two means with independent error bars,
   and it is the honest way to claim "+0.004 a1" means anything.

2. **Term-level main effects.** With the full power set in hand, the effect of
   a loss term is not "the run that used it" but the average difference
   between every subset containing it and the same subset without it -- a
   within-pair contrast over 2^(k-1) matched pairs. That is the number the
   loss table should report, and it cannot be obtained from a one-at-a-time
   ablation.

3. **Multiple-comparison control.** Ranking 124 subsets on a dev set and then
   reporting the winner is a garden of forking paths. Holm-Bonferroni adjusted
   p-values are reported alongside the raw ones.

    python -m ablations.analyze --results $ACV_RUNS/losses_powerset_indoor/results.jsonl
    python -m ablations.analyze --results ... --latex --plots --out docs/results
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ablations.losses import LOSS_TERMS, TERM_ORDER                  # noqa: E402

HIGHER_BETTER = {"a1", "a2", "a3", "bf1", "bprec", "brec", "bf1_t10", "bf1_t25"}
DEFAULT_KEYS = ["a1", "abs_rel", "rmse", "log10", "silog",
                "bf1", "dbe_acc", "dbe_comp", "ebw_excess", "fpr", "err_ratio"]


def better(key: str) -> int:
    """+1 if larger is better, -1 otherwise."""
    return 1 if key in HIGHER_BETTER else -1


# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────
def load_results(path: Path) -> List[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_samples(run_root: Path, rec: dict, dataset: str) -> Optional[np.ndarray]:
    """Per-image samples live in the run dir, not in results.jsonl."""
    d = run_root / rec["group"] / f"{rec['name']}__seed{rec['seed']}" / "metrics.json"
    if not d.exists():
        return None
    full = json.loads(d.read_text())
    m = full.get("metrics", {}).get(dataset, {})
    return m.get("_samples")


def pick_dataset(rows: Sequence[dict], preferred: Optional[str] = None) -> str:
    if preferred:
        return preferred
    for r in rows:
        if r.get("status") == "ok" and r.get("metrics"):
            return r.get("val_key") or next(iter(r["metrics"]))
    raise SystemExit("no successful runs with metrics found")


def table_rows(rows: Sequence[dict], dataset: str,
               keys: Sequence[str] = DEFAULT_KEYS) -> List[dict]:
    """Flatten to one dict per run with the requested metrics hoisted."""
    out = []
    for r in rows:
        if r.get("status") != "ok":
            out.append({"name": r.get("name"), "seed": r.get("seed"),
                        "status": r.get("status"), **{k: float("nan") for k in keys}})
            continue
        m = r["metrics"].get(dataset, {})
        if "a1" not in m:
            continue
        row = {"name": r["name"], "seed": r["seed"], "status": "ok",
               "n_terms": r.get("n_loss_terms"), "loss_terms": r.get("loss_terms", []),
               "backbone": r.get("backbone"), "model_tag": r.get("model_tag"),
               "total_m": r.get("total_m"), "wall_s": r.get("wall_seconds"),
               "train_set": r.get("train_set"), **(r.get("tags") or {})}
        row.update({k: m.get(k, float("nan")) for k in keys})
        out.append(row)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Aggregation over seeds
# ─────────────────────────────────────────────────────────────────────────────
def aggregate_seeds(rows: Sequence[dict],
                    keys: Sequence[str] = DEFAULT_KEYS) -> List[dict]:
    groups: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        groups[r["name"]].append(r)
    out = []
    for name, rs in groups.items():
        agg = {"name": name, "n_seeds": len(rs)}
        for k in ("n_terms", "loss_terms", "backbone", "model_tag", "total_m",
                  "train_set", "family", "size_bin", "train_domain", "loss",
                  "final_upsample", "head", "dog_enabled", "factor"):
            if k in rs[0]:
                agg[k] = rs[0][k]
        for k in keys:
            v = np.array([r.get(k, np.nan) for r in rs], dtype=float)
            v = v[np.isfinite(v)]
            agg[k] = float(v.mean()) if v.size else float("nan")
            agg[f"{k}_std"] = float(v.std(ddof=1)) if v.size > 1 else 0.0
        out.append(agg)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Statistics
# ─────────────────────────────────────────────────────────────────────────────
def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000,
                     seed: int = 0) -> Dict[str, float]:
    """Two-sided paired bootstrap on the mean difference (a - b).

    Both arrays must be per-image samples over the *same* images in the same
    order. Returns the observed difference, a 95% CI and a bootstrap p-value.
    """
    n = min(len(a), len(b))
    if n < 8:
        return {"diff": float("nan"), "ci_lo": float("nan"),
                "ci_hi": float("nan"), "p": float("nan"), "n": n}
    d = np.asarray(a[:n], float) - np.asarray(b[:n], float)
    d = d[np.isfinite(d)]
    if d.size < 8:
        return {"diff": float("nan"), "ci_lo": float("nan"),
                "ci_hi": float("nan"), "p": float("nan"), "n": int(d.size)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    obs = float(d.mean())
    # p-value by centring the bootstrap distribution on zero (the null).
    centred = means - obs
    p = float((np.abs(centred) >= abs(obs)).mean())
    return {"diff": obs,
            "ci_lo": float(np.percentile(means, 2.5)),
            "ci_hi": float(np.percentile(means, 97.5)),
            "p": max(p, 1.0 / n_boot), "n": int(d.size)}


def wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    """Paired Wilcoxon signed-rank p-value; NaN if scipy is unavailable."""
    try:
        from scipy.stats import wilcoxon as _w
    except Exception:                                          # pragma: no cover
        return float("nan")
    n = min(len(a), len(b))
    d = np.asarray(a[:n], float) - np.asarray(b[:n], float)
    d = d[np.isfinite(d)]
    if d.size < 8 or np.allclose(d, 0):
        return float("nan")
    try:
        return float(_w(d).pvalue)
    except ValueError:
        return float("nan")


def seed_level_test(rows: Sequence[dict], arm_a: str, arm_b: str,
                    metric: str = "bf1", n_boot: int = 20000,
                    seed: int = 0) -> Dict[str, float]:
    """Compare two arms with the SEED as the unit of analysis.

    ``paired_bootstrap`` resamples *images*, which is correct when comparing
    two fixed trained models on a common test set. It is the wrong test for an
    *architecture* claim: there the quantity of interest is "what happens if I
    train this architecture again", so the sampling unit is the training run,
    not the image. Using the image test for architecture claims produces
    p-values that are far too small -- suite G showed seed-to-seed spread
    exceeding the entire between-architecture spread while the image test
    still reported p = 0.001.

    Runs are paired by seed where both arms share seeds (the usual case, since
    the runner uses the same seed list for every arm), otherwise unpaired.
    With the typical 2-3 seeds this will rarely be significant -- which is the
    honest answer, not a defect of the test.
    """
    by = defaultdict(dict)
    for r in rows:
        if r.get("status") == "ok" and r.get("name") in (arm_a, arm_b):
            v = r.get(metric, np.nan)
            if np.isfinite(v):
                by[r["name"]][r.get("seed")] = float(v)
    a, b = by.get(arm_a, {}), by.get(arm_b, {})
    shared = sorted(set(a) & set(b))
    if len(shared) >= 2:
        d = np.array([a[s] - b[s] for s in shared])
        paired = True
    else:
        if not a or not b:
            return {"diff": float("nan"), "p": float("nan"), "n_seeds": 0,
                    "paired": False}
        d = np.array([x - y for x in a.values() for y in b.values()])
        paired = False
    obs = float(d.mean())
    sd = float(d.std(ddof=1)) if d.size > 1 else float("nan")
    # A bootstrap over two values is degenerate: every resample is one of
    # {d0,d0}, {d0,d1}, {d1,d1}, so if both differences share a sign the
    # p-value collapses to 0 regardless of effect size. Refuse to report one.
    if d.size < 3:
        return {"diff": obs, "sd": sd, "ci_lo": float("nan"), "ci_hi": float("nan"),
                "p": float("nan"), "n_seeds": int(d.size), "paired": paired,
                "note": "need >=3 seeds for a seed-level p-value"}
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    p = float((np.abs(boot - obs) >= abs(obs)).mean())
    return {"diff": obs, "sd": sd,
            "ci_lo": float(np.percentile(boot, 2.5)),
            "ci_hi": float(np.percentile(boot, 97.5)),
            "p": max(p, 1.0 / n_boot), "n_seeds": int(d.size), "paired": paired}


def variance_components(rows: Sequence[dict], metric: str = "bf1") -> Dict[str, float]:
    """Split observed variance into between-arm and within-arm (seed) parts.

    If the within-arm component is comparable to or larger than the
    between-arm component, the suite cannot separate its arms no matter what
    test is applied, and the only fix is more seeds. Reported alongside the
    minimum effect the design *could* have detected.
    """
    by = defaultdict(list)
    for r in rows:
        if r.get("status") == "ok":
            v = r.get(metric, np.nan)
            if np.isfinite(v):
                by[r["name"]].append(float(v))
    multi = {k: v for k, v in by.items() if len(v) > 1}
    if not by:
        return {}
    arm_means = np.array([np.mean(v) for v in by.values()])
    between = float(arm_means.std(ddof=1)) if arm_means.size > 1 else float("nan")
    within = (float(np.sqrt(np.mean([np.var(v, ddof=1) for v in multi.values()])))
              if multi else float("nan"))
    n = int(np.median([len(v) for v in multi.values()])) if multi else 1
    # two-sided, 80% power, alpha .05 -> ~2.8 sigma_diff; sigma_diff = sd*sqrt(2/n)
    mde = float(2.8 * within * np.sqrt(2.0 / n)) if multi and n else float("nan")
    return {"metric": metric, "n_arms": len(by), "seeds_per_arm": n,
            "sd_between_arms": between, "sd_within_arm_seeds": within,
            "min_detectable_effect": mde,
            "separable": bool(np.isfinite(between) and np.isfinite(mde) and between > mde)}


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values (NaNs pass through)."""
    idx = [i for i, p in enumerate(pvals) if np.isfinite(p)]
    order = sorted(idx, key=lambda i: pvals[i])
    m = len(order)
    adj = [float("nan")] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, min(val, 1.0))
        adj[i] = running
    return adj


# ─────────────────────────────────────────────────────────────────────────────
# Loss-term main effects
# ─────────────────────────────────────────────────────────────────────────────
def is_collapsed(row: dict, min_a1: float = 0.6) -> bool:
    """Has this arm failed to learn usable depth at all?

    A model that predicts a nearly constant depth map scores *well* on some
    boundary metrics for the wrong reason: with no depth variation there are
    no flying pixels (FPR -> 0) and the edge/flat error ratio approaches 1.
    Averaging such arms into a boundary comparison inverts its meaning, so
    they are identified and excluded from boundary contrasts rather than
    silently included.
    """
    a1 = row.get("a1", np.nan)
    return bool(np.isfinite(a1) and a1 < min_a1)


def term_main_effects(rows: Sequence[dict], keys: Sequence[str] = DEFAULT_KEYS,
                      exclude_collapsed: bool = False,
                      min_a1: float = 0.6) -> List[dict]:
    """Within-pair contrast for each loss term across the whole power set.

    For term t, pair up every subset S containing t with S \\ {t}. The main
    effect is the mean of (metric(S) - metric(S\\{t})) over all such pairs, and
    the paired spread over pairs gives its uncertainty. Subsets whose partner
    is missing (e.g. the singleton {t}, whose partner is the empty set) are
    skipped.
    """
    by_combo: Dict[frozenset, dict] = {}
    for r in rows:
        if r.get("status") != "ok" or not r.get("loss_terms"):
            continue
        if exclude_collapsed and is_collapsed(r, min_a1):
            continue
        by_combo[frozenset(r["loss_terms"])] = r

    out = []
    for t in TERM_ORDER:
        pairs = []
        for combo, rec in by_combo.items():
            if t not in combo:
                continue
            partner = combo - {t}
            if not partner or partner not in by_combo:
                continue
            pairs.append((rec, by_combo[partner]))
        if not pairs:
            continue
        row = {"term": t, "label": LOSS_TERMS[t].label,
               "category": LOSS_TERMS[t].category, "n_pairs": len(pairs)}
        for k in keys:
            d = np.array([p[0].get(k, np.nan) - p[1].get(k, np.nan) for p in pairs],
                         dtype=float)
            d = d[np.isfinite(d)]
            if d.size < 2:
                row[k] = row[f"{k}_se"] = row[f"{k}_p"] = float("nan")
                continue
            row[k] = float(d.mean())
            row[f"{k}_se"] = float(d.std(ddof=1) / math.sqrt(d.size))
            row[f"{k}_p"] = paired_bootstrap(d, np.zeros_like(d), seed=7)["p"]
        out.append(row)

    for k in keys:
        adj = holm_bonferroni([r.get(f"{k}_p", float("nan")) for r in out])
        for r, a in zip(out, adj):
            r[f"{k}_p_adj"] = a
    return out


def pairwise_vs_reference(rows: Sequence[dict], run_root: Path, dataset: str,
                          reference: str, keys: Sequence[str],
                          top_n: Optional[int] = None,
                          rank_key: str = "a1") -> List[dict]:
    """Paired bootstrap of every arm against a named reference arm."""
    by_name = {r["name"]: r for r in rows if r.get("status") == "ok"}
    if reference not in by_name:
        return []
    ref_s = load_samples(run_root, by_name[reference], dataset)
    if not ref_s:
        return []

    cands = [n for n in by_name if n != reference]
    if top_n:
        cands.sort(key=lambda n: -better(rank_key) *
                   by_name[n]["metrics"][dataset].get(rank_key, np.nan))
        cands = cands[:top_n]

    out = []
    for n in cands:
        s = load_samples(run_root, by_name[n], dataset)
        if not s:
            continue
        row = {"name": n, "reference": reference}
        for k in keys:
            if k not in s or k not in ref_s:
                continue
            bs = paired_bootstrap(np.array(s[k]), np.array(ref_s[k]), seed=11)
            row[f"{k}_diff"] = bs["diff"]
            row[f"{k}_ci"] = (bs["ci_lo"], bs["ci_hi"])
            row[f"{k}_p"] = bs["p"]
            row[f"{k}_wilcoxon"] = wilcoxon(np.array(s[k]), np.array(ref_s[k]))
        out.append(row)
    for k in keys:
        adj = holm_bonferroni([r.get(f"{k}_p", float("nan")) for r in out])
        for r, a in zip(out, adj):
            r[f"{k}_p_adj"] = a
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Rendering
# ─────────────────────────────────────────────────────────────────────────────
def fmt_table(rows: Sequence[dict], cols: Sequence[str], sort: Optional[str] = None,
              limit: Optional[int] = None, widths: Optional[Dict[str, int]] = None) -> str:
    rows = list(rows)
    if sort:
        rows.sort(key=lambda r: (-better(sort) * r.get(sort, np.nan))
                  if np.isfinite(r.get(sort, np.nan)) else np.inf)
    if limit:
        rows = rows[:limit]
    widths = widths or {}
    w = {c: max(widths.get(c, 0), len(c), *(len(_cell(r.get(c))) for r in rows)) for c in cols} \
        if rows else {c: len(c) for c in cols}
    head = "  ".join(c.rjust(w[c]) for c in cols)
    sep = "  ".join("-" * w[c] for c in cols)
    body = "\n".join("  ".join(_cell(r.get(c)).rjust(w[c]) for c in cols) for r in rows)
    return f"{head}\n{sep}\n{body}"


def _cell(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        if not np.isfinite(v):
            return "-"
        if abs(v) >= 1000 or (abs(v) < 1e-3 and v != 0):
            return f"{v:.2e}"
        return f"{v:.4f}"
    if isinstance(v, (list, tuple)):
        return "+".join(map(str, v)) if v and isinstance(v[0], str) else str(v)
    return str(v)


def latex_table(rows: Sequence[dict], cols: Sequence[str], caption: str,
                label: str, sort: Optional[str] = None,
                limit: Optional[int] = None,
                bold_best: Sequence[str] = ()) -> str:
    rows = list(rows)
    if sort:
        rows.sort(key=lambda r: (-better(sort) * r.get(sort, np.nan))
                  if np.isfinite(r.get(sort, np.nan)) else np.inf)
    if limit:
        rows = rows[:limit]

    best = {}
    for c in bold_best:
        vals = [r.get(c, np.nan) for r in rows]
        vals = [v for v in vals if isinstance(v, float) and np.isfinite(v)]
        if vals:
            best[c] = max(vals) if better(c) > 0 else min(vals)

    def cell(r, c):
        v = r.get(c)
        s = _cell(v).replace("_", r"\_").replace("+", r"$+$")
        if c in best and isinstance(v, float) and np.isfinite(v) and abs(v - best[c]) < 1e-12:
            return r"\textbf{" + s + "}"
        return s

    header = " & ".join(c.replace("_", r"\_") for c in cols) + r" \\"
    body = "\n".join(" & ".join(cell(r, c) for c in cols) + r" \\" for r in rows)
    return "\n".join([
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", r"\toprule",
        header, r"\midrule", body, r"\bottomrule", r"\end{tabular}",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}",
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────
def make_plots(rows: Sequence[dict], effects: Sequence[dict], out_dir: Path,
               dataset: str) -> List[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    ok = [r for r in rows if r.get("status") == "ok" and np.isfinite(r.get("a1", np.nan))]
    if not ok:
        return made

    # 1. accuracy vs. edge quality -- the tension the whole study is about
    if any(np.isfinite(r.get("bf1", np.nan)) for r in ok):
        fig, ax = plt.subplots(figsize=(6.2, 4.4))
        nt = np.array([r.get("n_terms") or 0 for r in ok], float)
        sc = ax.scatter([r["a1"] for r in ok], [r.get("bf1", np.nan) for r in ok],
                        c=nt if nt.any() else None, cmap="viridis", s=34,
                        edgecolor="black", linewidth=0.3)
        if nt.any():
            fig.colorbar(sc, ax=ax, label="# active loss terms")
        ax.set_xlabel(r"$\delta_1$ (accuracy, higher better)")
        ax.set_ylabel("boundary F1 (higher better)")
        ax.set_title(f"Accuracy vs. boundary quality — {dataset}")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p = out_dir / "accuracy_vs_boundary.png"
        fig.savefig(p, dpi=170); plt.close(fig); made.append(p)

    # 2. loss-term main effects with bootstrap error bars
    if effects:
        metrics = ["a1", "bf1", "ebw_excess", "fpr"]
        metrics = [m for m in metrics if any(np.isfinite(e.get(m, np.nan)) for e in effects)]
        if metrics:
            fig, axes = plt.subplots(1, len(metrics), figsize=(3.5 * len(metrics), 4.0))
            axes = np.atleast_1d(axes)
            names = [e["term"] for e in effects]
            y = np.arange(len(names))
            for ax, m in zip(axes, metrics):
                v = np.array([e.get(m, np.nan) for e in effects], float)
                se = np.array([e.get(f"{m}_se", np.nan) for e in effects], float)
                good = np.array([np.isfinite(e.get(f"{m}_p_adj", np.nan))
                                 and e.get(f"{m}_p_adj", 1) < 0.05 for e in effects])
                ax.barh(y, v, xerr=1.96 * se, color=np.where(good, "#2b6cb0", "#a0aec0"),
                        edgecolor="black", linewidth=0.4)
                ax.axvline(0, color="black", lw=0.8)
                ax.set_yticks(y); ax.set_yticklabels(names)
                ax.set_title(m)
                ax.grid(axis="x", alpha=0.3)
            fig.suptitle("Loss-term main effects (paired over the power set; "
                         "solid = Holm-adjusted p < 0.05)", fontsize=10)
            fig.tight_layout()
            p = out_dir / "loss_term_effects.png"
            fig.savefig(p, dpi=170); plt.close(fig); made.append(p)

    # 3. metric vs. number of active terms
    if any(r.get("n_terms") for r in ok):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
        for ax, m in zip(axes, ["a1", "bf1", "ebw_excess"]):
            xs = defaultdict(list)
            for r in ok:
                if np.isfinite(r.get(m, np.nan)):
                    xs[r["n_terms"]].append(r[m])
            if not xs:
                continue
            ks = sorted(xs)
            ax.boxplot([xs[k] for k in ks], positions=ks, widths=0.6)
            ax.set_xlabel("# active loss terms"); ax.set_ylabel(m)
            ax.grid(alpha=0.3)
        fig.suptitle("Effect of loss-subset size", fontsize=10)
        fig.tight_layout()
        p = out_dir / "subset_size.png"
        fig.savefig(p, dpi=170); plt.close(fig); made.append(p)

    # 4. accuracy vs. cost (backbone suites)
    if any(r.get("total_m") for r in ok):
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        fams = sorted({r.get("family", "?") for r in ok})
        cmap = plt.get_cmap("tab10")
        for i, fam in enumerate(fams):
            sub = [r for r in ok if r.get("family", "?") == fam]
            ax.scatter([r["total_m"] for r in sub], [r["a1"] for r in sub],
                       label=fam, s=42, color=cmap(i % 10),
                       edgecolor="black", linewidth=0.3)
        ax.set_xscale("log")
        ax.set_xlabel("total parameters (M, log)")
        ax.set_ylabel(r"$\delta_1$")
        ax.set_title(f"Accuracy vs. model size — {dataset}")
        ax.grid(alpha=0.3, which="both")
        if len(fams) > 1:
            ax.legend(fontsize=7)
        fig.tight_layout()
        p = out_dir / "accuracy_vs_size.png"
        fig.savefig(p, dpi=170); plt.close(fig); made.append(p)

    return made


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--dataset", default=None, help="which eval set to report")
    ap.add_argument("--keys", nargs="*", default=DEFAULT_KEYS)
    ap.add_argument("--sort", default="a1")
    ap.add_argument("--limit", type=int, default=25)
    ap.add_argument("--reference", default=None,
                    help="arm to run paired significance tests against")
    ap.add_argument("--min-a1", type=float, default=0.6,
                    help="arms below this delta_1 are treated as collapsed; their "
                         "boundary metrics are misleading (a flat prediction has no "
                         "flying pixels) so a second, collapse-free effects table "
                         "is reported alongside the full one")
    ap.add_argument("--latex", action="store_true")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rows_raw = load_results(args.results)
    run_root = args.results.parent
    ds = pick_dataset(rows_raw, args.dataset)
    out_dir = args.out or (run_root / "analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    n_ok = sum(1 for r in rows_raw if r.get("status") == "ok")
    n_bad = len(rows_raw) - n_ok
    print(f"results : {args.results}")
    print(f"runs    : {len(rows_raw)} ({n_ok} ok, {n_bad} failed/diverged)")
    print(f"dataset : {ds}\n")
    if n_bad:
        for r in rows_raw:
            if r.get("status") != "ok":
                print(f"  ! {r.get('name')}: {r.get('status')} "
                      f"{str(r.get('error', ''))[:70]}")
        print()

    rows = table_rows(rows_raw, ds, args.keys)
    agg = aggregate_seeds(rows, args.keys)
    seeds = max((r.get("n_seeds", 1) for r in agg), default=1)

    cols = ["name"] + list(args.keys)
    if seeds > 1:
        cols.insert(1, "n_seeds")
    print(f"=== per-arm results (sorted by {args.sort}, top {args.limit}) ===")
    print(fmt_table(agg, cols, sort=args.sort, limit=args.limit))
    print()
    print(f"=== worst {min(5, len(agg))} by {args.sort} ===")
    worst = sorted(agg, key=lambda r: better(args.sort) * r.get(args.sort, np.inf))[:5]
    print(fmt_table(worst, cols))
    print()

    effects = term_main_effects(rows, args.keys)
    ecols = ["term", "category", "n_pairs"] + [c for k in args.keys
                                               for c in (k, f"{k}_p_adj")]
    if effects:
        print("=== loss-term main effects (mean within-pair difference over the power set) ===")
        print("    positive = the term moves the metric up; see docs for direction of merit")
        print(fmt_table(effects, ecols))
        print()

    n_collapsed = sum(1 for r in rows if r.get("status") == "ok"
                      and is_collapsed(r, args.min_a1))
    effects_clean = []
    # Only meaningful for the loss suites: a suite that varies the encoder or a
    # DoG switch holds the loss subset fixed, so there are no matched pairs to
    # contrast and the second table would be empty noise.
    if n_collapsed and effects:
        effects_clean = term_main_effects(rows, args.keys, exclude_collapsed=True,
                                          min_a1=args.min_a1)
        print(f"=== the same, excluding {n_collapsed} collapsed arms "
              f"(delta_1 < {args.min_a1}) ===")
        print("    A near-constant prediction has no flying pixels and an edge/flat")
        print("    error ratio near 1, so collapsed arms flatter the boundary metrics.")
        print("    Boundary conclusions should be read off THIS table.")
        if effects_clean:
            print(fmt_table(effects_clean, ecols))
        else:
            print("    (no matched pairs survive the filter yet)")
        print()

    tests = []
    if args.reference:
        tests = pairwise_vs_reference(rows_raw, run_root, ds, args.reference,
                                      args.keys, top_n=args.limit, rank_key=args.sort)
        if tests:
            print(f"=== paired bootstrap vs. '{args.reference}' (per-image, 10k resamples) ===")
            tcols = ["name"] + [c for k in ("a1", "bf1", "ebw_excess")
                                for c in (f"{k}_diff", f"{k}_p_adj") if any(c in t for t in tests)]
            print(fmt_table(tests, tcols))
            print()

    payload = {"dataset": ds, "n_runs": len(rows_raw), "n_ok": n_ok,
               "n_collapsed": n_collapsed, "min_a1": args.min_a1,
               "arms": agg, "term_effects": effects,
               "term_effects_excl_collapsed": effects_clean, "tests": tests}
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2, default=float))
    (out_dir / "table.md").write_text(
        f"# {args.results.parent.name}\n\n"
        f"Evaluation set: `{ds}` — {n_ok}/{len(rows_raw)} runs succeeded.\n\n"
        "```\n" + fmt_table(agg, cols, sort=args.sort) + "\n```\n" +
        ("\n## Loss-term main effects\n\n```\n" +
         fmt_table(effects, ["term", "category", "n_pairs"] + list(args.keys)) +
         "\n```\n" if effects else ""))

    if args.latex:
        tex = latex_table(agg, cols, sort=args.sort, limit=args.limit,
                          caption=f"Ablation results on {ds}.",
                          label=f"tab:{args.results.parent.name}",
                          bold_best=list(args.keys))
        (out_dir / "table.tex").write_text(tex)
        if effects:
            (out_dir / "term_effects.tex").write_text(latex_table(
                effects, ["term", "category", "n_pairs"] + list(args.keys),
                caption="Loss-term main effects, averaged over all matched "
                        "subset pairs in the power set.",
                label="tab:term_effects"))
        print(f"wrote LaTeX -> {out_dir}")

    if args.plots:
        made = make_plots(rows, effects, out_dir, ds)
        for p in made:
            print(f"plot -> {p}")

    print(f"\nwrote {out_dir / 'summary.json'} and {out_dir / 'table.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
