"""Ablation suite runner.

A *suite* is a YAML file describing one base configuration plus a rule for
generating variants of it. This module expands the suite into concrete
``RunConfig`` objects, distributes them over the available GPUs, and appends
each finished run to ``results.jsonl``.

    python -m ablations.run_ablation --suite ablations/suites/smoke.yaml
    python -m ablations.run_ablation --suite ablations/suites/losses_powerset.yaml --gpus 0,1
    python -m ablations.run_ablation --suite ... --dry-run       # list the jobs
    python -m ablations.run_ablation --suite ... --resume        # skip finished

Suite grammar
-------------
    name / group / description   metadata
    base:                        nested overrides applied to the default RunConfig
    seeds: [0, 1, 2]             each variant is run once per seed
    generate:                    zero or more variant generators
      - kind: loss_combinations  mode: powerset_supervised | pairs | ...
      - kind: backbones          keys / bins / families filters
      - kind: grid               params: {dotted.path: [v1, v2], ...}
      - kind: explicit           variants: [{name:, overrides:}, ...]

Dotted paths ("model.dog_scales") address nested config fields, so a suite
never has to restate the whole config to change one knob.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
import traceback
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ablations.backbones import BACKBONE_ZOO                        # noqa: E402
from ablations.engine import (DataConfig, EvalConfig, OptimConfig,   # noqa: E402
                              RunConfig, run_experiment, summarise)
from ablations.losses import (TERM_ORDER, combo_name,                # noqa: E402
                              enumerate_combinations, is_degenerate)
from ablations.models import ModelConfig                             # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# Nested override helpers
# ─────────────────────────────────────────────────────────────────────────────
def set_dotted(cfg: Any, path: str, value: Any) -> None:
    """Assign ``cfg.a.b.c = value`` given the path 'a.b.c'."""
    parts = path.split(".")
    obj = cfg
    for p in parts[:-1]:
        obj = getattr(obj, p)
    leaf = parts[-1]
    if not hasattr(obj, leaf):
        raise KeyError(f"no config field {path!r} (missing {leaf!r} on {type(obj).__name__})")
    cur = getattr(obj, leaf)
    # keep tuple-typed fields tuples so configs stay hashable / comparable
    if isinstance(cur, tuple) and isinstance(value, list):
        value = tuple(value)
    setattr(obj, leaf, value)


def apply_overrides(cfg: RunConfig, overrides: Dict[str, Any]) -> RunConfig:
    for k, v in (overrides or {}).items():
        set_dotted(cfg, k, v)
    return cfg


def base_config(base: Dict[str, Any]) -> RunConfig:
    """Build the suite's base RunConfig from a nested dict."""
    cfg = RunConfig(name="base",
                    model=ModelConfig(), data=DataConfig(),
                    optim=OptimConfig(), eval=EvalConfig())
    flat: Dict[str, Any] = {}

    def walk(prefix: str, d: Dict[str, Any]):
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict) and key in ("model", "data", "optim", "eval"):
                walk(key, v)
            elif isinstance(v, dict) and prefix in ("model", "data", "optim", "eval"):
                flat[key] = v
            elif isinstance(v, dict) and key == "loss_weights":
                flat[key] = v
            elif isinstance(v, dict):
                walk(key, v)
            else:
                flat[key] = v

    walk("", base or {})
    return apply_overrides(cfg, flat)


# ─────────────────────────────────────────────────────────────────────────────
# Variant generators
# ─────────────────────────────────────────────────────────────────────────────
def gen_loss_combinations(spec: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any], Dict]]:
    mode = spec.get("mode", "powerset_supervised")
    terms = spec.get("terms", TERM_ORDER)
    include_degenerate = spec.get("include_degenerate", False)
    combos = enumerate_combinations(mode, terms, include_degenerate)
    out = []
    for c in combos:
        out.append((combo_name(c),
                    {"loss_terms": tuple(c)},
                    {"n_terms": len(c), "degenerate": is_degenerate(c),
                     "combo": combo_name(c)}))
    return out


def gen_backbones(spec: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any], Dict]]:
    keys = spec.get("keys")
    if not keys:
        keys = [k for k, s in BACKBONE_ZOO.items()
                if (not spec.get("bins") or s.bin in spec["bins"])
                and (not spec.get("families") or s.family in spec["families"])]
    out = []
    for k in keys:
        s = BACKBONE_ZOO[k]
        out.append((k, {"model.backbone": k},
                    {"backbone": k, "family": s.family, "size_bin": s.bin}))
    return out


def _value_slug(value: Any) -> str:
    """Filesystem-safe rendering of a grid value.

    Grids may range over list-valued fields (``loss_terms``), whose repr
    contains quotes, commas and spaces -- fine in YAML, hostile as a directory
    name. Lists become ``si+log_grad``; everything else is stringified and
    stripped of characters that make a path awkward to handle in a shell.
    """
    if isinstance(value, (list, tuple)):
        s = "+".join(str(v) for v in value) or "none"
    elif isinstance(value, bool):
        s = "on" if value else "off"
    else:
        s = str(value)
    return "".join(ch if (ch.isalnum() or ch in "+-._") else "-" for ch in s)


def gen_grid(spec: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any], Dict]]:
    params: Dict[str, List[Any]] = spec["params"]
    keys = list(params)
    out = []
    for combo in itertools.product(*(params[k] for k in keys)):
        ov = dict(zip(keys, combo))
        name = "_".join(f"{k.split('.')[-1]}={_value_slug(v)}" for k, v in ov.items())
        tags = {k.split(".")[-1]: (list(v) if isinstance(v, (list, tuple)) else v)
                for k, v in ov.items()}
        out.append((name, ov, tags))
    return out


def gen_explicit(spec: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any], Dict]]:
    return [(v["name"], v.get("overrides", {}), v.get("tags", {}))
            for v in spec["variants"]]


GENERATORS = {
    "loss_combinations": gen_loss_combinations,
    "backbones": gen_backbones,
    "grid": gen_grid,
    "explicit": gen_explicit,
}


# ─────────────────────────────────────────────────────────────────────────────
# Suite expansion
# ─────────────────────────────────────────────────────────────────────────────
def expand_suite(suite: Dict[str, Any]) -> List[RunConfig]:
    group = suite.get("group", suite.get("name", "misc"))
    seeds = suite.get("seeds", [0])
    base = suite.get("base", {})

    variants: List[Tuple[str, Dict[str, Any], Dict]] = []
    for g in suite.get("generate", []):
        kind = g["kind"]
        if kind not in GENERATORS:
            raise ValueError(f"unknown generator {kind!r}; known: {sorted(GENERATORS)}")
        variants.extend(GENERATORS[kind](g))
    if not variants:
        variants = [("default", {}, {})]

    runs: List[RunConfig] = []
    for name, ov, tags in variants:
        for seed in seeds:
            cfg = base_config(base)
            cfg.group = group
            cfg.name = name
            cfg.seed = int(seed)
            apply_overrides(cfg, ov)
            cfg.tags = dict(tags)
            cfg.tags.setdefault("suite", suite.get("name", group))
            runs.append(cfg)
    return runs


# ─────────────────────────────────────────────────────────────────────────────
# Execution
# ─────────────────────────────────────────────────────────────────────────────
def run_dir_for(root: Path, cfg: RunConfig) -> Path:
    return root / cfg.group / f"{cfg.name}__seed{cfg.seed}"


def _worker(gpu: int, jobs: List[Tuple[int, RunConfig]], root: Path,
            save_ckpt: bool, log_path: Path):
    import torch
    torch.cuda.set_device(gpu)
    device = f"cuda:{gpu}"

    def log(msg):
        line = f"[gpu{gpu}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    for idx, cfg in jobs:
        d = run_dir_for(root, cfg)
        log(f"({idx}) start {cfg.run_id}")
        try:
            rec = run_experiment(cfg, d, device=device,
                                 save_checkpoint=save_ckpt, log_fn=log)
        except Exception as e:                                # noqa: BLE001
            rec = {"run_id": cfg.run_id, "name": cfg.name, "group": cfg.group,
                   "seed": cfg.seed, "status": "crashed",
                   "error": f"{type(e).__name__}: {e}",
                   "traceback": traceback.format_exc()}
            (d / "metrics.json").parent.mkdir(parents=True, exist_ok=True)
            (d / "metrics.json").write_text(json.dumps(rec, indent=2))
        log(summarise(rec))


def strip_samples(rec: Dict[str, Any]) -> Dict[str, Any]:
    """results.jsonl keeps aggregates; per-image samples stay in run dirs."""
    out = json.loads(json.dumps(rec))
    for m in out.get("metrics", {}).values():
        if isinstance(m, dict):
            m.pop("_samples", None)
    out.pop("traceback", None)
    return out


def collect_results(root: Path, runs: Sequence[RunConfig], out_file: Path) -> int:
    n = 0
    with open(out_file, "w") as f:
        for cfg in runs:
            mf = run_dir_for(root, cfg) / "metrics.json"
            if mf.exists():
                f.write(json.dumps(strip_samples(json.loads(mf.read_text()))) + "\n")
                n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--suite", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None,
                    help="run root (default $ACV_RUNS/<suite name>)")
    ap.add_argument("--gpus", default=None, help="comma-separated ids, default all")
    ap.add_argument("--jobs-per-gpu", type=int, default=1,
                    help="concurrent runs per GPU. These models are small "
                         "(<100M params at 240x320), so one job leaves an H200 "
                         "mostly idle -- 3-4 raises throughput near-linearly. "
                         "Dataloader workers are divided down to match.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true", help="skip runs that already finished")
    ap.add_argument("--limit", type=int, default=None, help="run only the first N jobs")
    ap.add_argument("--save-checkpoints", action="store_true")
    ap.add_argument("--override", nargs="*", default=[],
                    help="extra base overrides, e.g. optim.total_steps=500")
    args = ap.parse_args()

    suite = yaml.safe_load(args.suite.read_text())
    for kv in args.override:
        k, v = kv.split("=", 1)
        suite.setdefault("base", {})
        node = suite["base"]
        parts = k.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(v)

    runs = expand_suite(suite)
    root = Path(args.out or Path(os.environ.get("ACV_RUNS", REPO / "ablation_runs"))
                / suite.get("name", "suite"))
    root.mkdir(parents=True, exist_ok=True)
    (root / "suite.yaml").write_text(yaml.safe_dump(suite, sort_keys=False))

    todo = list(enumerate(runs))
    if args.resume:
        keep = []
        for i, c in todo:
            mf = run_dir_for(root, c) / "metrics.json"
            if mf.exists():
                try:
                    if json.loads(mf.read_text()).get("status") in ("ok", "diverged"):
                        continue
                except json.JSONDecodeError:
                    pass
            keep.append((i, c))
        print(f"resume: {len(runs) - len(keep)}/{len(runs)} already done")
        todo = keep
    if args.limit:
        todo = todo[:args.limit]

    print(f"\nsuite   : {suite.get('name')}")
    print(f"desc    : {suite.get('description', '-')}")
    print(f"runs    : {len(runs)} total, {len(todo)} to execute")
    print(f"root    : {root}\n")

    if args.dry_run:
        for i, c in todo:
            print(f"  {i:4d}  {c.run_id:<58} loss={combo_name(c.loss_terms):<45} "
                  f"bb={c.model.backbone:<10} steps={c.optim.total_steps}")
        est = len(todo)
        print(f"\n{est} jobs. Re-run without --dry-run to execute.")
        return 0

    import torch
    n_gpu = torch.cuda.device_count()
    gpus = [int(g) for g in args.gpus.split(",")] if args.gpus else list(range(max(1, n_gpu)))
    if n_gpu == 0:
        gpus = [0]
        print("no CUDA devices; running on CPU (slow)")

    # One shard per (gpu, slot). Round-robin so long and short jobs interleave.
    jpg = max(1, args.jobs_per_gpu)
    slots = [(g, s) for g in gpus for s in range(jpg)]
    shards: Dict[Tuple[int, int], List] = {sl: [] for sl in slots}
    for n, job in enumerate(todo):
        shards[slots[n % len(slots)]].append(job)

    # Share the dataloader budget across concurrent jobs on the host.
    total_workers = max(4, (os.cpu_count() or 8) - 4)
    per_job = max(0, total_workers // max(1, len(slots)))
    for _, cfg in todo:
        cfg.data.num_workers = min(cfg.data.num_workers, per_job)
    print(f"  slots: {len(slots)} ({len(gpus)} gpu x {jpg}), "
          f"dataloader workers/job: {per_job}")
    for sl in slots:
        print(f"  gpu{sl[0]}.slot{sl[1]}: {len(shards[sl])} jobs")

    log_path = root / "runner.log"
    t0 = time.time()
    if len(slots) == 1:
        _worker(gpus[0], shards[slots[0]], root, args.save_checkpoints, log_path)
    else:
        import torch.multiprocessing as mp
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=_worker,
                             args=(g, shards[(g, s)], root, args.save_checkpoints, log_path))
                 for (g, s) in slots]
        for p in procs:
            p.start()
        for p in procs:
            p.join()

    n = collect_results(root, runs, root / "results.jsonl")
    dt = time.time() - t0
    print(f"\ncollected {n}/{len(runs)} results -> {root / 'results.jsonl'}")
    print(f"wall time {dt / 60:.1f} min")
    print(f"\nanalyse with:\n  python -m ablations.analyze --results {root / 'results.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
