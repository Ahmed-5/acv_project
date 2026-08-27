"""Training / evaluation engine shared by every ablation arm.

One function, ``run_experiment``, takes a fully-specified ``RunConfig`` and
returns a result record. Everything that could differ between arms by accident
is pinned here instead of in the suite files:

* **equal step budget** — arms are matched on optimiser steps, not epochs, so
  a subset that happens to use a cheaper loss does not also get more updates;
* **identical data order** — the loader seed is derived from the run seed
  alone, so arm A and arm B see the same images in the same order;
* **identical schedule** — one-cycle over the same total steps regardless of
  dataset size;
* **degenerate-run handling** — loss subsets with no GT supervision, or runs
  that diverge to NaN, are recorded as such rather than silently producing a
  row of plausible-looking numbers.

The result record holds both the aggregate metrics and the per-image samples
needed for paired significance testing in ``ablations/analyze.py``.
"""
from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import random
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ablations.datasets import (AugmentConfig, DATASET_SPECS, build_loader)
from ablations.losses import CompositeDepthLoss, TERM_ORDER, combo_name, is_degenerate
from ablations.metrics import (ALL_METRIC_KEYS, EBWConfig, MetricAccumulator,
                               MetricConfig, evaluate_image)
from ablations.models import ModelConfig, build_model


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class DataConfig:
    train: str = "nyu"
    val: str = "nyu"
    # "dev" = scene-disjoint held-out split used for screening / model selection;
    # "val" = the official test split, reserved for confirmatory runs.
    val_split: str = "dev"
    eval_sets: Tuple[str, ...] = ("nyu",)
    img_size: Tuple[int, int] = (320, 416)
    batch_size: int = 16
    num_workers: int = 8
    # None = use the entire training split, which is what published results do.
    # A number subsamples deterministically and exists only for smoke tests;
    # any suite that sets it is not comparable with the literature.
    train_limit: Optional[int] = None
    val_limit: Optional[int] = None
    eval_limit: Optional[int] = 400       # cap per zero-shot eval set
    augment: bool = True


@dataclass
class OptimConfig:
    total_steps: int = 3000
    max_lr: float = 3e-4
    lr_dog_frac: float = 0.1
    lr_encoder_frac: float = 1.0
    weight_decay: float = 1e-5
    max_grad_norm: float = 1.0
    pct_start: float = 0.1
    accum: int = 1
    ema_decay: float = 0.999
    ema_warmup: int = 500
    use_ema: bool = True
    amp_dtype: str = "bf16"               # bf16 | fp16 | off
    channels_last: bool = True


@dataclass
class EvalConfig:
    alignment: str = "median"
    boundary: bool = True
    every_steps: int = 0                  # 0 = only at the end
    primary: str = "a1"                   # metric used to pick the best EMA state
    primary_higher_better: bool = True


@dataclass
class RunConfig:
    name: str
    group: str = "misc"
    seed: int = 0
    loss_terms: Tuple[str, ...] = tuple(TERM_ORDER)
    loss_weight_mode: str = "fixed"
    loss_weights: Dict[str, float] = field(default_factory=dict)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    tags: Dict[str, Any] = field(default_factory=dict)
    # Path to a checkpoint whose weights initialise this run. Used to express
    # the shipped two-stage FixRes recipe -- train at 320x416, then fine-tune
    # the same weights at 480x640 -- as two suites rather than one bespoke
    # script. Optimiser and schedule always start fresh, which is what a
    # resolution change requires.
    init_from: Optional[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["loss_terms"] = list(self.loss_terms)
        d["data"]["eval_sets"] = list(self.data.eval_sets)
        d["data"]["img_size"] = list(self.data.img_size)
        d["model"]["img_size"] = list(self.model.img_size)
        return d

    @property
    def run_id(self) -> str:
        return f"{self.group}/{self.name}/seed{self.seed}"


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


# ─────────────────────────────────────────────────────────────────────────────
# EMA
# ─────────────────────────────────────────────────────────────────────────────
class ModelEMA:
    def __init__(self, model, decay=0.999, warmup=500):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay, self.warmup, self.step = decay, warmup, 0

    @torch.no_grad()
    def update(self, model):
        d = min(self.decay, (1 + self.step) / (10 + self.step)) if self.warmup > 0 else self.decay
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])
        self.step += 1


# ─────────────────────────────────────────────────────────────────────────────
# Optimiser
# ─────────────────────────────────────────────────────────────────────────────
def build_optimizer(model, cfg: OptimConfig):
    """Three LR groups: DoG sigmas (slow), encoder, everything else.

    The sigma group is deliberately slower than the rest -- the DoG scales are
    a handful of scalars whose gradients are orders of magnitude larger than a
    conv weight's, and letting them move at the base LR destabilises training.
    """
    dog_ids, enc_ids = set(), set()
    if getattr(model, "dog", None) is not None:
        dog_ids = {id(p) for p in model.dog.parameters()}
    if hasattr(model, "encoder"):
        enc_ids = {id(p) for p in model.encoder.parameters()} - dog_ids

    groups = {"dog": [], "encoder": [], "base": []}
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if id(p) in dog_ids:
            groups["dog"].append(p)
        elif id(p) in enc_ids:
            groups["encoder"].append(p)
        else:
            groups["base"].append(p)

    param_groups, lrs = [], []
    for name, frac in (("base", 1.0), ("encoder", cfg.lr_encoder_frac),
                       ("dog", cfg.lr_dog_frac)):
        if groups[name]:
            lr = cfg.max_lr * frac
            param_groups.append({"params": groups[name], "lr": lr, "name": name})
            lrs.append(lr)
    opt = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    return opt, lrs


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, dataset_key: str, eval_cfg: EvalConfig,
             device: str, boundary: bool = True,
             collect_samples: bool = False) -> Dict[str, Any]:
    spec = DATASET_SPECS[dataset_key]
    mcfg = MetricConfig(
        min_depth=spec.min_depth, max_depth=spec.max_depth,
        crop=spec.crop, alignment=eval_cfg.alignment, boundary=boundary,
        ebw=EBWConfig(),
    )
    acc = MetricAccumulator(ALL_METRIC_KEYS)
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(1234)

    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        gt = batch["depth"].to(device, non_blocking=True)
        msk = batch["mask"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            pred = model(img)
        pred = pred.float()
        if pred.shape[-2:] != gt.shape[-2:]:
            pred = F.interpolate(pred, size=gt.shape[-2:], mode="bilinear",
                                 align_corners=False)
        for b in range(pred.shape[0]):
            m = evaluate_image(pred[b, 0], gt[b, 0], mcfg,
                               extra_mask=msk[b, 0].bool(), generator=gen)
            acc.update(m)

    out = acc.mean()
    out["dataset"] = dataset_key
    out["domain"] = spec.domain
    if collect_samples:
        out["_samples"] = {k: v.tolist() for k, v in acc.as_arrays().items()}
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────
def run_experiment(cfg: RunConfig,
                   out_dir: Path,
                   device: str = "cuda",
                   save_checkpoint: bool = False,
                   log_fn=print) -> Dict[str, Any]:
    t_start = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    record: Dict[str, Any] = {
        "run_id": cfg.run_id, "name": cfg.name, "group": cfg.group,
        "seed": cfg.seed, "tags": dict(cfg.tags),
        "loss_terms": list(cfg.loss_terms),
        "loss_combo": combo_name(cfg.loss_terms),
        "n_loss_terms": len(cfg.loss_terms),
        "loss_degenerate": is_degenerate(cfg.loss_terms),
        "backbone": cfg.model.backbone,
        "model_tag": cfg.model.tag(),
        "train_set": cfg.data.train,
        "status": "running",
    }

    try:
        seed_everything(cfg.seed)

        # ── data ─────────────────────────────────────────────────────────────
        train_loader = build_loader(
            cfg.data.train, "train", batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers, img_size=cfg.data.img_size,
            augment=AugmentConfig(enabled=cfg.data.augment),
            limit=cfg.data.train_limit, seed=cfg.seed)
        val_loader = build_loader(
            cfg.data.val, cfg.data.val_split, batch_size=max(1, cfg.data.batch_size // 2),
            num_workers=max(2, cfg.data.num_workers // 2), img_size=cfg.data.img_size,
            augment=AugmentConfig(enabled=False), limit=cfg.data.val_limit,
            seed=cfg.seed, shuffle=False, drop_last=False)

        # ── model / loss / optimiser ─────────────────────────────────────────
        mcfg = copy.deepcopy(cfg.model)
        mcfg.img_size = tuple(cfg.data.img_size)
        spec = DATASET_SPECS[cfg.data.train]
        mcfg.max_depth = spec.max_depth
        model = build_model(mcfg).to(device)
        if cfg.optim.channels_last:
            model = model.to(memory_format=torch.channels_last)
        record.update(model.param_counts())

        if cfg.init_from:
            src = Path(cfg.init_from)
            if src.is_dir():          # a run dir: take its checkpoint
                src = src / "checkpoint.pth"
            if not src.exists():
                raise FileNotFoundError(f"init_from checkpoint not found: {src}")
            ck = torch.load(src, map_location="cpu", weights_only=False)
            sd = ck.get("ema") or ck["model"]
            missing, unexpected = model.load_state_dict(sd, strict=False)
            record["init_from"] = str(src)
            record["init_missing_keys"] = len(missing)
            record["init_unexpected_keys"] = len(unexpected)
            log_fn(f"    [{cfg.run_id}] initialised from {src.name} "
                   f"({len(missing)} missing, {len(unexpected)} unexpected keys)")

        criterion = CompositeDepthLoss(
            active=cfg.loss_terms, weights=cfg.loss_weights,
            weight_mode=cfg.loss_weight_mode).to(device)
        opt, lrs = build_optimizer(model, cfg.optim)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lrs, total_steps=max(1, cfg.optim.total_steps),
            pct_start=cfg.optim.pct_start, anneal_strategy="cos",
            div_factor=25.0, final_div_factor=1e3)

        amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg.optim.amp_dtype)
        use_amp = amp_dtype is not None and device.startswith("cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=(cfg.optim.amp_dtype == "fp16"))
        ema = ModelEMA(model, cfg.optim.ema_decay, cfg.optim.ema_warmup) if cfg.optim.use_ema else None

        # ── training ─────────────────────────────────────────────────────────
        step = 0
        nan_steps = 0
        loss_hist: List[float] = []
        term_hist: Dict[str, List[float]] = {k: [] for k in TERM_ORDER}
        # Sigma trajectory. The DoG scales are advertised as learnable, so
        # whether they actually move -- and how fast -- is a result, not
        # diagnostics. Six floats every 1% of training costs nothing.
        sigma_every = max(1, cfg.optim.total_steps // 100)
        sigma_traj: List[Tuple[int, List[Tuple[float, float]]]] = [
            (0, model.get_learned_sigmas())]
        model.train()
        opt.zero_grad(set_to_none=True)
        data_iter = iter(train_loader)

        while step < cfg.optim.total_steps:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            img = batch["image"].to(device, non_blocking=True)
            gt = batch["depth"].to(device, non_blocking=True)
            msk = batch["mask"].to(device, non_blocking=True)
            if cfg.optim.channels_last:
                img = img.contiguous(memory_format=torch.channels_last)

            with torch.autocast("cuda", dtype=amp_dtype or torch.float32, enabled=use_amp):
                pred = model(img)
                boundary = model.boundary_map(img)
                losses = criterion(pred.float(), gt, img, boundary.float(), msk)
                loss = losses["total"] / cfg.optim.accum

            if not torch.isfinite(loss):
                nan_steps += 1
                opt.zero_grad(set_to_none=True)
                if nan_steps > 25:
                    record["status"] = "diverged"
                    record["diverged_at_step"] = step
                    break
                step += 1
                continue

            scaler.scale(loss).backward()
            if (step + 1) % cfg.optim.accum == 0:
                scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                    cfg.optim.max_grad_norm)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                with contextlib.suppress(ValueError):
                    sched.step()
                if ema is not None:
                    ema.update(model)

            loss_hist.append(float(losses["total"].detach()))
            for k in TERM_ORDER:
                term_hist[k].append(float(losses[k].detach()))
            step += 1
            if step % sigma_every == 0:
                sigma_traj.append((step, model.get_learned_sigmas()))

            if step % max(1, cfg.optim.total_steps // 10) == 0:
                log_fn(f"    [{cfg.run_id}] step {step}/{cfg.optim.total_steps} "
                       f"loss={np.mean(loss_hist[-100:]):.4f} "
                       f"lr={sched.get_last_lr()[0]:.2e}")

        record["train_seconds"] = round(time.time() - t_start, 1)
        record["nan_steps"] = nan_steps
        record["final_train_loss"] = float(np.mean(loss_hist[-100:])) if loss_hist else float("nan")
        record["loss_curve"] = [float(x) for x in loss_hist[::max(1, len(loss_hist) // 200)]]
        record["term_means"] = {k: (float(np.mean(v[-200:])) if v else 0.0)
                                for k, v in term_hist.items()}
        record["learned_sigmas"] = model.get_learned_sigmas()
        record["initial_sigmas"] = sigma_traj[0][1]
        record["sigma_trajectory"] = [
            {"step": s, "sigmas": v} for s, v in sigma_traj]
        if sigma_traj[0][1]:
            init = np.asarray(sigma_traj[0][1], dtype=float)
            fin = np.asarray(record["learned_sigmas"], dtype=float)
            drift = np.abs(fin - init) / np.maximum(init, 1e-8)
            record["sigma_rel_drift_max"] = float(drift.max())
            record["sigma_rel_drift_mean"] = float(drift.mean())

        if record["status"] == "diverged":
            record["metrics"] = {}
            log_fn(f"    [{cfg.run_id}] DIVERGED at step {record['diverged_at_step']}")
        else:
            eval_model = ema.ema if ema is not None else model
            eval_model = eval_model.to(device).eval()

            metrics: Dict[str, Dict[str, Any]] = {}
            # in-domain validation set
            val_key = f"{cfg.data.val}:{cfg.data.val_split}"
            metrics[val_key] = evaluate(
                eval_model, val_loader, cfg.data.val, cfg.eval, device,
                boundary=cfg.eval.boundary, collect_samples=True)
            record["val_key"] = val_key

            # zero-shot / cross-domain sets
            for ek in cfg.data.eval_sets:
                if ek == val_key:
                    continue
                try:
                    el = build_loader(ek, "val", batch_size=max(1, cfg.data.batch_size // 2),
                                      num_workers=max(2, cfg.data.num_workers // 2),
                                      img_size=cfg.data.img_size,
                                      augment=AugmentConfig(enabled=False),
                                      limit=cfg.data.eval_limit, seed=cfg.seed,
                                      shuffle=False, drop_last=False)
                    metrics[ek] = evaluate(eval_model, el, ek, cfg.eval, device,
                                           boundary=cfg.eval.boundary,
                                           collect_samples=True)
                except FileNotFoundError as e:
                    metrics[ek] = {"unavailable": str(e)}
            record["metrics"] = metrics
            record["status"] = "ok"

            if save_checkpoint:
                torch.save({"model": model.state_dict(),
                            "ema": ema.ema.state_dict() if ema else None,
                            "config": cfg.to_dict()}, out_dir / "checkpoint.pth")

    except Exception as e:                                    # noqa: BLE001
        record["status"] = "error"
        record["error"] = f"{type(e).__name__}: {e}"
        record["traceback"] = traceback.format_exc()
        log_fn(f"    [{cfg.run_id}] ERROR {record['error']}")

    record["wall_seconds"] = round(time.time() - t_start, 1)
    (out_dir / "metrics.json").write_text(json.dumps(record, indent=2))
    return record


def summarise(record: Dict[str, Any], dataset: Optional[str] = None) -> str:
    """One-line human summary used by the runner's progress log."""
    if record["status"] != "ok":
        return f"{record['run_id']}: {record['status']}"
    ds = dataset or next(iter(record["metrics"]))
    m = record["metrics"].get(ds, {})
    if "a1" not in m:
        return f"{record['run_id']}: no metrics for {ds}"
    return (f"{record['run_id']:<52} {ds:<13} "
            f"a1={m['a1']:.4f} absrel={m['abs_rel']:.4f} "
            f"bf1={m.get('bf1', float('nan')):.4f} "
            f"ebw={m.get('ebw', float('nan')):.2f} "
            f"fpr={m.get('fpr', float('nan')):.4f} "
            f"({record['wall_seconds']:.0f}s)")
