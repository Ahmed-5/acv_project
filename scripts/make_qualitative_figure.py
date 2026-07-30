"""Qualitative figures for the edge-bleeding study.

Two modes:

``illustrate``  (no checkpoint needed) — takes real ground truth, degrades it
                by a known amount, and shows what each metric sees. This is
                the figure that explains the metric panel: it makes visible
                why delta_1 barely moves while the boundary metrics collapse,
                and it draws the actual 1-D profiles the edge-bleeding width
                is measured from.

``predict``     (needs a checkpoint) — RGB, ground truth, prediction, relative
                error, and the occluding contours of GT vs. prediction side by
                side, so a reader can see the bleeding the numbers describe.

    python scripts/make_qualitative_figure.py --mode illustrate --dataset nyu
    python scripts/make_qualitative_figure.py --mode predict \
        --checkpoint $ACV_RUNS/<suite>/<group>/<run>/checkpoint.pth
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import matplotlib                                                  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402

from ablations.datasets import (DATASET_SPECS, IMAGENET_MEAN,      # noqa: E402
                                IMAGENET_STD, build_dataset)
from ablations.metrics import (EBWConfig, MetricConfig,            # noqa: E402
                               build_valid_mask, evaluate_image,
                               occluding_contour)
from scripts.calibrate_edge_metrics import gaussian_blur           # noqa: E402


# Categorical slots 1 and 2 of the reference palette, in fixed order. Blue and
# orange stay separable under every common colour-vision deficiency; the
# red/green pair this replaced does not. Identity is never carried by colour
# alone here -- every panel that uses the pair also carries a legend.
C_GT = "#2a78d6"      # ground truth
C_PRED = "#eb6834"    # prediction
INK = "#0b0b0b"
INK_SOFT = "#52514e"

plt.rcParams.update({
    "font.size": 8.5,
    "axes.edgecolor": "#b8b7b2",
    "axes.labelcolor": INK_SOFT,
    "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
    "axes.titlecolor": INK,
    "grid.color": "#dedcd6", "grid.linewidth": 0.6,
    "figure.facecolor": "white",
})


def denorm(img: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (img * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def show_depth(ax, d, mask=None, title="", vmin=None, vmax=None):
    a = d.detach().cpu().numpy().copy()
    if mask is not None:
        a = np.where(mask.detach().cpu().numpy(), a, np.nan)
    im = ax.imshow(a, cmap="magma", vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    return im


def _bbox(mask: np.ndarray):
    """Tight crop around the valid region, so the panel is not mostly padding."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        return slice(None), slice(None)
    return slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)


def _pick_index(ds, spec, requested: Optional[int]) -> int:
    """Choose a frame that actually contains depth discontinuities.

    A figure about edge bleeding is worthless on a scene with no edges, and
    NYU has plenty of near-planar frames. Score candidates by how many strong
    occluding-contour pixels survive the evaluation mask and take the best.
    """
    if requested is not None:
        return min(requested, len(ds) - 1)
    best, best_n = 0, -1
    for i in range(min(len(ds), 25)):
        s = ds[i]
        gt, m = s["depth"][0], s["mask"][0]
        valid = build_valid_mask(gt, spec.min_depth, spec.max_depth, spec.crop, m)
        c, _ = occluding_contour(gt, valid, 25.0)
        n = int((c & valid).sum())
        if n > best_n:
            best, best_n = i, n
    return best


def illustrate(args) -> Path:
    spec = DATASET_SPECS[args.dataset]
    ds = build_dataset(args.dataset, "val", img_size=(args.height, args.width),
                       limit=30, seed=0)
    idx = _pick_index(ds, spec, args.index)
    s = ds[idx]
    rgb, gt, m = s["image"], s["depth"][0], s["mask"][0]

    cfg = MetricConfig(min_depth=spec.min_depth, max_depth=spec.max_depth,
                       crop=spec.crop, alignment="median", boundary=True,
                       ebw=EBWConfig())
    sigmas = [0.0, 1.0, 2.0, 4.0]
    preds = [gaussian_blur(gt, sg) for sg in sigmas]
    mets = [evaluate_image(p, gt, cfg, extra_mask=m) for p in preds]

    valid = build_valid_mask(gt, spec.min_depth, spec.max_depth, spec.crop, m)
    vy, vx = _bbox(valid.cpu().numpy())
    vmin = float(gt[valid].min()) if valid.any() else 0.0
    vmax = float(gt[valid].max()) if valid.any() else 1.0
    gt_c, _ = occluding_contour(gt, valid, 10.0)
    gt_c = gt_c.cpu().numpy()[vy, vx]

    n = len(sigmas)
    fig, axes = plt.subplots(2, n + 1, figsize=(2.55 * (n + 1), 5.6))

    axes[0, 0].imshow(denorm(rgb)[vy, vx]); axes[0, 0].set_title("RGB")
    axes[0, 0].axis("off")
    axes[1, 0].axis("off")
    axes[1, 0].text(0.5, 0.5,
                    "depth discontinuities\n"
                    "at a 10% depth ratio\n\n"
                    "orange = boundary survives\n"
                    "blue   = boundary lost",
                    ha="center", va="center", color=INK_SOFT,
                    transform=axes[1, 0].transAxes)

    for j, (sg, p, mm) in enumerate(zip(sigmas, preds, mets), start=1):
        head = "ground truth" if sg == 0 else f"GT blurred  $\\sigma$={sg:g} px"
        sub = (f"$\\delta_1$ {mm['a1']:.4f}   BF1 {mm['bf1']:.3f}\n"
               f"DBE$_{{acc}}$ {mm['dbe_acc']:.1f} px   FPR {mm['fpr']:.2f}")
        show_depth(axes[0, j], p[vy, vx], valid[vy, vx], f"{head}\n{sub}", vmin, vmax)

        c, _ = occluding_contour(p, valid, 10.0)
        c = c.cpu().numpy()[vy, vx]
        canvas = np.ones((*c.shape, 3))
        canvas[gt_c] = matplotlib.colors.to_rgb(C_GT)          # truth, filled
        canvas[c] = matplotlib.colors.to_rgb(C_PRED)           # degraded, on top
        axes[1, j].imshow(canvas)
        axes[1, j].axis("off")

    handles = [matplotlib.patches.Patch(color=C_PRED,
                                       label="boundary still present after degradation"),
               matplotlib.patches.Patch(color=C_GT,
                                       label="true boundary the degraded map lost")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.005))

    fig.suptitle(
        f"What each metric sees — {args.dataset} frame {idx}, ground truth degraded by a known blur\n"
        r"$\delta_1$ moves by under 1% while every boundary metric collapses")
    fig.tight_layout(rect=(0, 0.05, 1, 0.9))
    out = Path(args.out or REPO / "docs" / f"qualitative_metrics_{args.dataset}.png")
    fig.savefig(out, dpi=170); plt.close(fig)
    return out


def profiles(args) -> Path:
    """Draw the 1-D profiles the edge-bleeding width is measured from."""
    from ablations.metrics import _edge_normals, _sample_profiles

    spec = DATASET_SPECS[args.dataset]
    ds = build_dataset(args.dataset, "val", img_size=(args.height, args.width),
                       limit=30, seed=0)
    s = ds[_pick_index(ds, spec, args.index)]
    gt, m = s["depth"][0], s["mask"][0]
    valid = build_valid_mask(gt, spec.min_depth, spec.max_depth, spec.crop, m)

    cfgE = EBWConfig()
    contour, _ = occluding_contour(gt, valid, cfgE.min_jump_pct)
    idx = (contour & valid).nonzero()
    if idx.shape[0] < 8:
        raise SystemExit("no strong depth steps in this image; try another --index")
    sel = idx[torch.linspace(0, idx.shape[0] - 1, 6).long()]
    nx, ny = _edge_normals(gt, valid)
    offs = torch.arange(-cfgE.half_len, cfgE.half_len + 1e-6, cfgE.step)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, sg in zip(axes, (0.0, 2.0, 4.0)):
        pr = gaussian_blur(gt, sg)
        for k in range(sel.shape[0]):
            y, x = sel[k, 0].float(), sel[k, 1].float()
            n_x, n_y = nx[sel[k, 0], sel[k, 1]], ny[sel[k, 0], sel[k, 1]]
            g = _sample_profiles(gt, x[None], y[None], n_x[None], n_y[None], offs)[0]
            q = _sample_profiles(pr, x[None], y[None], n_x[None], n_y[None], offs)[0]
            near, far = g[:8].median(), g[-8:].median()
            den = (far - near)
            if den.abs() < 1e-6:
                continue
            ax.plot(offs.numpy(), ((g - near) / den).numpy(), color=C_GT,
                    lw=1.6, alpha=0.75)
            ax.plot(offs.numpy(), ((q - near) / den).numpy(), color=C_PRED,
                    lw=1.6, alpha=0.85)
        ax.axhline(0.1, ls=":", c="#b8b7b2"); ax.axhline(0.9, ls=":", c="#b8b7b2")
        ax.set_title(f"prediction = GT blurred $\\sigma$={sg:g}", fontsize=9)
        ax.set_xlabel("px along the edge normal")
        ax.grid(alpha=0.3); ax.set_ylim(-0.4, 1.4)
    axes[0].set_ylabel("normalised depth across the step")
    handles = [matplotlib.lines.Line2D([], [], color=C_GT, lw=1.6, label="ground truth"),
               matplotlib.lines.Line2D([], [], color=C_PRED, lw=1.6, label="prediction")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Edge-bleeding width is the span each profile spends between the "
                 "dotted 10% and 90% lines.\n"
                 "A sharp step crosses in one sample; a blurred one ramps across many.")
    fig.tight_layout(rect=(0, 0.08, 1, 0.86))
    out = Path(REPO / "docs" / f"qualitative_profiles_{args.dataset}.png")
    fig.savefig(out, dpi=165); plt.close(fig)
    return out


def predict(args) -> Path:
    from ablations.models import ModelConfig, build_model
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    mcfg = ModelConfig(**{k: (tuple(v) if k == "img_size" else v)
                          for k, v in ck["config"]["model"].items()})
    mcfg.pretrained = False
    net = build_model(mcfg)
    net.load_state_dict(ck.get("ema") or ck["model"])
    net.eval()

    dkey = ck["config"]["data"]["val"] if args.dataset == "auto" else args.dataset
    spec = DATASET_SPECS[dkey]
    ds = build_dataset(dkey, "val", img_size=(args.height, args.width),
                       limit=args.n, seed=0)
    cfg = MetricConfig(min_depth=spec.min_depth, max_depth=spec.max_depth,
                       crop=spec.crop, alignment="median", boundary=True)

    rows = min(args.n, len(ds))
    fig, axes = plt.subplots(rows, 5, figsize=(15, 3.0 * rows))
    axes = np.atleast_2d(axes)
    for i in range(rows):
        s = ds[i]
        gt, m = s["depth"][0], s["mask"][0]
        with torch.no_grad():
            pred = net(s["image"][None])[0, 0]
        mm = evaluate_image(pred, gt, cfg, extra_mask=m)
        valid = build_valid_mask(gt, spec.min_depth, spec.max_depth, spec.crop, m)
        scale = torch.median(gt[valid]) / torch.median(pred[valid]).clamp_min(1e-8)
        p = (pred * scale).clamp(spec.min_depth, spec.max_depth)
        vmin, vmax = float(gt[valid].min()), float(gt[valid].max())

        axes[i, 0].imshow(denorm(s["image"])); axes[i, 0].axis("off")
        show_depth(axes[i, 1], gt, valid, "ground truth", vmin, vmax)
        show_depth(axes[i, 2], p, valid, "prediction", vmin, vmax)
        rel = ((gt - p).abs() / gt.clamp_min(1e-6))
        axes[i, 3].imshow(np.where(valid.numpy(), rel.numpy(), np.nan),
                          cmap="inferno", vmin=0, vmax=0.4)
        axes[i, 3].set_title("relative error", fontsize=9); axes[i, 3].axis("off")
        cg, _ = occluding_contour(gt, valid, 10.0)
        cp, _ = occluding_contour(p, valid, 10.0)
        canvas = np.ones((*cg.shape, 3))
        canvas[cg.numpy()] = matplotlib.colors.to_rgb(C_GT)     # true boundary
        canvas[cp.numpy()] = matplotlib.colors.to_rgb(C_PRED)   # predicted, on top
        axes[i, 4].imshow(canvas)
        axes[i, 4].set_title(f"contours  BF1={mm['bf1']:.3f}  "
                             f"EBWx={mm['ebw_excess']:.1f}px", fontsize=8)
        axes[i, 4].axis("off")
        if i == 0:
            axes[i, 0].set_title("RGB", fontsize=9)

    handles = [matplotlib.patches.Patch(color=C_GT, label="true depth boundary"),
               matplotlib.patches.Patch(color=C_PRED, label="predicted boundary")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.002))
    fig.suptitle(f"{Path(args.checkpoint).parent.name} on {dkey}")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    out = Path(args.out or REPO / "docs" / "qualitative_prediction.png")
    fig.savefig(out, dpi=160); plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["illustrate", "profiles", "predict"],
                    default="illustrate")
    ap.add_argument("--dataset", default="nyu")
    ap.add_argument("--index", type=int, default=None,
                    help="frame to use; omit to auto-pick the frame with the "
                         "most depth discontinuities")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.mode == "predict" and not args.checkpoint:
        raise SystemExit("--mode predict needs --checkpoint (run a suite with "
                         "--save-checkpoints)")
    out = {"illustrate": illustrate, "profiles": profiles, "predict": predict}[args.mode](args)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
