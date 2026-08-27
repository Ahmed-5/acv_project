"""
Depth metrics for the DoGDepthNet ablation study.

Two families live here:

1. **Standard depth accuracy** — the Eigen/BTS metric set (delta_i, AbsRel,
   SqRel, RMSE, RMSE-log, log10, SILog) with pluggable prediction/GT
   alignment (metric, median, or least-squares scale+shift) and the usual
   evaluation crops (Eigen for NYU, Garg for KITTI).

2. **Boundary / edge-bleeding metrics** — the part this study actually turns
   on. "Edge bleeding" is the failure mode where a predicted depth map smears
   a sharp depth discontinuity across many pixels, so foreground depth leaks
   into the background (and vice versa). No single number captures it, so we
   report a panel of five complementary measures:

   ============================================================================
   metric              what it answers                              direction
   ============================================================================
   BF1(t)              Are discontinuities present at the right      higher
                       places? (Depth Pro occluding-contour F1)      is better
   DBE_acc             How far are predicted edges from the          lower
                       nearest true edge? (iBims-1, px)              is better
   DBE_comp            How far are true edges from the nearest       lower
                       predicted edge? (iBims-1, px)                 is better
   EBW                 How many pixels does the prediction take to   lower
                       traverse a true depth step? (px)              is better
   FPR                 What fraction of pixels near an edge sit      lower
                       in the empty space between fore- and          is better
                       background? ("flying pixels")
   ERR                 How much larger is AbsRel in an edge band     lower
                       than in flat regions? (unitless ratio)        is better
   ============================================================================

   BF1, DBE, EBW and FPR are all defined from *depth ratios*, so they are
   invariant to the global scale ambiguity of monocular depth and need no
   alignment. ERR uses aligned depth because it is an error ratio.

References
----------
Eigen et al., NeurIPS 2014            — standard metric set
Koch et al., "Evaluation of CNN-based Single-Image Depth Estimation Methods",
    ECCVW 2018 (iBims-1)              — DBE_acc / DBE_comp (Eqs. 3-4)
Bochkovskii et al., "Depth Pro", ICLR 2025 — occluding-contour P/R/F1
Spencer et al., "The Fourth Monocular Depth Estimation Challenge", CVPRW 2025
    — edge metrics on dense LiDAR GT, least-squares 2-DoF alignment

EBW (edge bleeding width) and FPR as defined here are this project's own
formulations; both are documented in docs/03_ablation_protocol.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

EPS = 1e-8

# ─────────────────────────────────────────────────────────────────────────────
# Alignment
# ─────────────────────────────────────────────────────────────────────────────
ALIGNMENTS = ("none", "median", "lstsq_scale", "lstsq_scale_shift")


def align_depth(pred: torch.Tensor,
                gt: torch.Tensor,
                mask: torch.Tensor,
                mode: str = "median",
                clamp_scale: Tuple[float, float] = (0.05, 20.0)) -> torch.Tensor:
    """Align a single-image prediction to GT under a given ambiguity model.

    ``none``               metric prediction, compare as-is.
    ``median``             one scale factor  s = median(gt) / median(pred).
                           The convention for metric-depth papers on NYU/KITTI.
    ``lstsq_scale``        scale-only least squares in *depth* space.
    ``lstsq_scale_shift``  2-DoF affine fit in *disparity* space, i.e. the
                           MDEC / MiDaS protocol for affine-invariant methods.
    """
    if mode == "none":
        return pred
    p, g = pred[mask], gt[mask]
    if p.numel() < 8:
        return pred

    if mode == "median":
        s = torch.median(g) / (torch.median(p) + EPS)
        return pred * s.clamp(*clamp_scale)

    if mode == "lstsq_scale":
        s = (p * g).sum() / (p * p).sum().clamp_min(EPS)
        return pred * s.clamp(*clamp_scale)

    if mode == "lstsq_scale_shift":
        # Fit disp_gt ~ a * disp_pred + b, then invert back to depth.
        dp = 1.0 / p.clamp_min(EPS)
        dg = 1.0 / g.clamp_min(EPS)
        A = torch.stack([dp, torch.ones_like(dp)], dim=1)          # (N,2)
        sol = torch.linalg.lstsq(A, dg.unsqueeze(1)).solution.squeeze(1)
        a, b = sol[0], sol[1]
        disp = a * (1.0 / pred.clamp_min(EPS)) + b
        return 1.0 / disp.clamp_min(1e-4)

    raise ValueError(f"unknown alignment {mode!r}; choose from {ALIGNMENTS}")


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation crops
# ─────────────────────────────────────────────────────────────────────────────
# Canonical Eigen NYU crop: rows 45:471, cols 41:601 of the 480x640 frame
# (Eigen et al., NeurIPS 2014), which is what BTS, AdaBins, GLPDepth, LMDepth
# and this repo's own eval_nyu.py all use. Scaled by ratio so it applies at any
# evaluation resolution.
EIGEN_CROP_480x640 = (45, 471, 41, 601)


def eigen_crop_mask(h: int, w: int, device) -> torch.Tensor:
    """Eigen NYU crop, scaled from its canonical 480x640 definition."""
    t0, t1, l0, l1 = EIGEN_CROP_480x640
    m = torch.zeros(h, w, dtype=torch.bool, device=device)
    t, b = int(round(t0 * h / 480)), int(round(t1 * h / 480))
    l, r = int(round(l0 * w / 640)), int(round(l1 * w / 640))
    m[t:b, l:r] = True
    return m


def garg_crop_mask(h: int, w: int, device) -> torch.Tensor:
    """Garg KITTI crop."""
    m = torch.zeros(h, w, dtype=torch.bool, device=device)
    t, b = int(0.40810811 * h), int(0.99189189 * h)
    l, r = int(0.03594771 * w), int(0.96405229 * w)
    m[t:b, l:r] = True
    return m


def build_valid_mask(gt: torch.Tensor,
                     min_depth: float,
                     max_depth: float,
                     crop: Optional[str] = None,
                     extra: Optional[torch.Tensor] = None) -> torch.Tensor:
    """(H,W) boolean mask of pixels that take part in evaluation."""
    m = (gt > min_depth) & (gt < max_depth) & torch.isfinite(gt)
    if extra is not None:
        m = m & extra
    if crop == "eigen":
        m = m & eigen_crop_mask(*gt.shape[-2:], gt.device)
    elif crop == "garg":
        m = m & garg_crop_mask(*gt.shape[-2:], gt.device)
    elif crop not in (None, "none"):
        raise ValueError(f"unknown crop {crop!r}")
    return m


# ─────────────────────────────────────────────────────────────────────────────
# Standard depth metrics
# ─────────────────────────────────────────────────────────────────────────────
DEPTH_METRIC_KEYS = ("a1", "a2", "a3", "abs_rel", "sq_rel",
                     "rmse", "rmse_log", "log10", "silog")


def depth_metrics(pred: torch.Tensor,
                  gt: torch.Tensor,
                  mask: torch.Tensor) -> Dict[str, float]:
    """Eigen-style metrics on the masked pixels of one image."""
    p = pred[mask].double().clamp_min(EPS)
    g = gt[mask].double().clamp_min(EPS)
    if p.numel() < 8:
        return {k: float("nan") for k in DEPTH_METRIC_KEYS}

    thresh = torch.maximum(g / p, p / g)
    diff_log = torch.log(p) - torch.log(g)
    return {
        "a1": (thresh < 1.25).double().mean().item(),
        "a2": (thresh < 1.25 ** 2).double().mean().item(),
        "a3": (thresh < 1.25 ** 3).double().mean().item(),
        "abs_rel": ((g - p).abs() / g).mean().item(),
        "sq_rel": (((g - p) ** 2) / g).mean().item(),
        "rmse": ((g - p) ** 2).mean().sqrt().item(),
        "rmse_log": diff_log.pow(2).mean().sqrt().item(),
        "log10": (torch.log10(g) - torch.log10(p)).abs().mean().item(),
        "silog": (diff_log.pow(2).mean() - diff_log.mean() ** 2).clamp_min(0).sqrt().item() * 100.0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Occluding contours (shared primitive for every boundary metric)
# ─────────────────────────────────────────────────────────────────────────────
def _neighbour_pairs(depth: torch.Tensor, valid: torch.Tensor):
    """Yield (ratio, pair_valid, slice_a, slice_b) for the 4 directed 4-neighbours.

    ``ratio`` is d(b)/d(a) for the pair (a -> b); a contour exists when the
    ratio exceeds 1 + t/100, i.e. b is more than t% further away than a.
    """
    d = depth.clamp_min(EPS)
    # right, left, down, up
    specs = [
        ((slice(None), slice(0, -1)), (slice(None), slice(1, None))),
        ((slice(None), slice(1, None)), (slice(None), slice(0, -1))),
        ((slice(0, -1), slice(None)), (slice(1, None), slice(None))),
        ((slice(1, None), slice(None)), (slice(0, -1), slice(None))),
    ]
    for sa, sb in specs:
        ratio = d[sa[0], sa[1]].reciprocal() * d[sb[0], sb[1]]
        pv = valid[sa[0], sa[1]] & valid[sb[0], sb[1]]
        yield ratio, pv, sa, sb


def _ratio_stack(depth: torch.Tensor, valid: torch.Tensor):
    """Pre-compute the four directed neighbour ratios once.

    ``boundary_prf`` sweeps ~20 thresholds over the same depth map; without
    this the ratios (and their masks) would be rebuilt for every threshold,
    which dominated evaluation time. Here the expensive part happens once and
    each threshold costs a comparison.
    """
    H, W = depth.shape[-2:]
    ratios, pvs, slices = [], [], []
    for ratio, pv, sa, _sb in _neighbour_pairs(depth, valid):
        ratios.append(ratio)
        pvs.append(pv)
        slices.append(sa)
    return ratios, pvs, slices, (H, W)


def _contour_from_stack(stack, t_percent: float, device):
    ratios, pvs, slices, (H, W) = stack
    thr = 1.0 + t_percent / 100.0
    contour = torch.zeros(H, W, dtype=torch.bool, device=device)
    evaluable = torch.zeros(H, W, dtype=torch.bool, device=device)
    for ratio, pv, sa in zip(ratios, pvs, slices):
        contour[sa[0], sa[1]] |= (ratio > thr) & pv
        evaluable[sa[0], sa[1]] |= pv
    return contour, evaluable


def occluding_contour(depth: torch.Tensor,
                      valid: torch.Tensor,
                      t_percent: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Depth Pro's contour predicate, evaluated on all 4 directed neighbours.

        c_d(i, j) = [ d(j) / d(i) > 1 + t/100 ]

    Returns
    -------
    contour : (4, H', W') is a ragged stack, so instead we return a per-pixel
              (H, W) bool map -- a pixel is on a contour if any of its four
              directed neighbour pairs fires -- plus the map of pixels whose
              predicate could be evaluated at all.
    """
    thr = 1.0 + t_percent / 100.0
    H, W = depth.shape[-2:]
    contour = torch.zeros(H, W, dtype=torch.bool, device=depth.device)
    evaluable = torch.zeros(H, W, dtype=torch.bool, device=depth.device)
    for ratio, pv, sa, _sb in _neighbour_pairs(depth, valid):
        hit = (ratio > thr) & pv
        contour[sa[0], sa[1]] |= hit
        evaluable[sa[0], sa[1]] |= pv
    return contour, evaluable


def boundary_prf(pred: torch.Tensor,
                 gt: torch.Tensor,
                 valid: torch.Tensor,
                 thresholds: Sequence[float] = tuple(range(5, 26))
                 ) -> Dict[str, float]:
    """Depth Pro boundary precision / recall / F1, averaged over thresholds.

        P(t) = sum[c_pred & c_gt] / sum[c_pred]
        R(t) = sum[c_pred & c_gt] / sum[c_gt]
        F1(t) = 2PR / (P + R)

    Both predicates are ratio-based, hence scale invariant: no alignment
    is applied or needed. Images with no GT contour at threshold t contribute
    nothing at that t (rather than a spurious 0 or 1).
    """
    f1s, ps, rs = [], [], []
    per_t = {}
    ratio_counts = [0, 0]          # predicted, true contour pixels at t=10%
    stack_p = _ratio_stack(pred, valid)
    stack_g = _ratio_stack(gt, valid)
    for t in thresholds:
        c_p, ev_p = _contour_from_stack(stack_p, t, pred.device)
        c_g, ev_g = _contour_from_stack(stack_g, t, gt.device)
        ev = ev_p & ev_g
        c_p, c_g = c_p & ev, c_g & ev
        n_p, n_g = c_p.sum().item(), c_g.sum().item()
        if n_g == 0:
            continue
        inter = (c_p & c_g).sum().item()
        p = inter / n_p if n_p > 0 else 0.0
        r = inter / n_g
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        ps.append(p); rs.append(r); f1s.append(f1)
        per_t[int(t)] = f1
        if int(t) == 10:
            ratio_counts = [n_p, n_g]

    if not f1s:
        return {"bf1": float("nan"), "bprec": float("nan"), "brec": float("nan"),
                "bf1_t10": float("nan"), "bf1_t25": float("nan"),
                "contour_ratio": float("nan")}
    return {
        "bf1": float(np.mean(f1s)),
        "bprec": float(np.mean(ps)),
        "brec": float(np.mean(rs)),
        "bf1_t10": per_t.get(10, float("nan")),
        "bf1_t25": per_t.get(25, float("nan")),
        # Predicted contour pixels / true contour pixels, at t=10%.
        # F1 does not adequately punish emitting contours everywhere: recall
        # rises faster than precision falls, so a model that over-expands depth
        # contrast scores well while localising nothing. A vKITTI2-trained
        # model evaluated on NYU emits 1.26x more contours than the GT contains
        # and posts 4.75x the BF1 of an NYU-trained model whose depth is far
        # more accurate. Report this alongside BF1: ~1.0 is faithful, >>1 means
        # the BF1 is bought with over-prediction, <<1 means the model is flat.
        "contour_ratio": float(ratio_counts[0] / max(ratio_counts[1], 1)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Depth Boundary Error (iBims-1)
# ─────────────────────────────────────────────────────────────────────────────
def _distance_transform(binary: torch.Tensor, theta: float) -> torch.Tensor:
    """Euclidean distance to the nearest True pixel, truncated at ``theta``.

    Implemented as a truncated two-pass chamfer sweep so it stays on the GPU
    and inside torch (scipy's EDT would force a host round-trip per image).
    The sweep is exact for the 3x3 chamfer metric and, after truncation at
    theta <= 10 px, differs from the true Euclidean transform by well under
    0.1 px -- immaterial at the precision DBE is reported to.
    """
    big = float(theta)
    d = torch.where(binary, torch.zeros_like(binary, dtype=torch.float32),
                    torch.full(binary.shape, big, dtype=torch.float32,
                               device=binary.device))
    if not bool(binary.any()):
        return d

    diag = float(np.sqrt(2.0))
    # forward pass (top-left -> bottom-right), then backward pass.
    for _ in range(2):
        d = _chamfer_pass(d, diag, big)
        d = torch.flip(d, dims=(0, 1))
    return d.clamp_max(big)


def _chamfer_pass(d: torch.Tensor, diag: float, big: float) -> torch.Tensor:
    """One causal chamfer sweep over rows (vectorised across columns)."""
    H, W = d.shape
    out = d.clone()
    for y in range(1, H):
        prev = out[y - 1]
        cand = torch.stack([
            prev + 1.0,                                          # up
            F.pad(prev[:-1], (1, 0), value=big) + diag,          # up-left
            F.pad(prev[1:], (0, 1), value=big) + diag,           # up-right
        ], dim=0).amin(0)
        row = torch.minimum(out[y], cand)
        # left-to-right propagation within the row
        for x in range(1, W):
            row[x] = torch.minimum(row[x], row[x - 1] + 1.0)
        out[y] = row
    # first row still needs its own left-to-right pass
    row0 = out[0]
    for x in range(1, W):
        row0[x] = torch.minimum(row0[x], row0[x - 1] + 1.0)
    out[0] = row0
    return out


def _edt_numpy(binary: torch.Tensor, theta: float) -> torch.Tensor:
    """Exact EDT via scipy when available (faster and exact); torch fallback."""
    try:
        from scipy.ndimage import distance_transform_edt
    except Exception:                                            # pragma: no cover
        return _distance_transform(binary, theta)
    b = binary.detach().cpu().numpy()
    if not b.any():
        return torch.full(binary.shape, float(theta), device=binary.device)
    d = distance_transform_edt(~b)
    return torch.from_numpy(np.minimum(d, theta).astype(np.float32)).to(binary.device)


def depth_boundary_error(pred: torch.Tensor,
                         gt: torch.Tensor,
                         valid: torch.Tensor,
                         gt_edges: Optional[torch.Tensor] = None,
                         t_percent: float = 10.0,
                         theta: float = 10.0) -> Dict[str, float]:
    """iBims-1 DBE accuracy and completeness, in pixels.

        eps_acc  = (1 / sum Y)  * sum_{i,j} E*_ij * Y_ij
        eps_comp = (1 / sum Y*) * sum_{i,j} E_ij  * Y*_ij

    with E* = DT(Y*) and E = DT(Y), both truncated at ``theta`` pixels.

    ``gt_edges`` lets iBims-1's *manually annotated* discontinuities be passed
    in. When it is None the GT edges are derived from the GT depth map with
    the same ratio predicate used for the prediction, which keeps the two
    edge maps comparable but inherits any smoothing in the GT (see the NYU
    inpainting caveat in docs/03_ablation_protocol.md).
    """
    y_pred, _ = occluding_contour(pred, valid, t_percent)
    if gt_edges is None:
        y_gt, _ = occluding_contour(gt, valid, t_percent)
    else:
        y_gt = gt_edges.bool() & valid

    n_pred, n_gt = y_pred.sum().item(), y_gt.sum().item()
    if n_gt == 0:
        return {"dbe_acc": float("nan"), "dbe_comp": float("nan")}

    e_gt = _edt_numpy(y_gt, theta)
    acc = (e_gt[y_pred].mean().item() if n_pred > 0 else float(theta))

    e_pred = _edt_numpy(y_pred, theta)
    comp = e_pred[y_gt].mean().item()
    return {"dbe_acc": float(acc), "dbe_comp": float(comp)}


# ─────────────────────────────────────────────────────────────────────────────
# Edge Bleeding Width  (this project's primary bleeding measure)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class EBWConfig:
    """Sampling parameters for the edge-bleeding-width probe."""
    half_len: int = 12          # profile extends +-half_len px along the normal
    step: float = 0.5           # sample spacing in px
    min_jump_pct: float = 25.0  # only probe steps where GT jumps by >= this %
    max_edges: int = 1500       # random subsample per image (runtime control)
    plateau_frac: float = 0.35  # outer fraction of the profile used as plateau
    lo: float = 0.1             # transition band low / high quantiles
    hi: float = 0.9
    lost_step_frac: float = 0.2  # pred step below this fraction of min_jump = "edge lost"


def _edge_normals(depth: torch.Tensor, valid: torch.Tensor):
    """Unit normal of the log-depth gradient, smoothed to stabilise direction."""
    logd = torch.log(depth.clamp_min(EPS)) * valid
    k = torch.tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]],
                     device=depth.device) / 16.0
    sm = F.conv2d(logd[None, None], k[None, None], padding=1)[0, 0]
    gy, gx = torch.gradient(sm)
    mag = (gx ** 2 + gy ** 2).sqrt().clamp_min(EPS)
    return gx / mag, gy / mag


def _sample_profiles(img: torch.Tensor,
                     xs: torch.Tensor, ys: torch.Tensor,
                     nx: torch.Tensor, ny: torch.Tensor,
                     offsets: torch.Tensor) -> torch.Tensor:
    """Bilinearly sample ``img`` along lines (x,y) + s*(nx,ny) for s in offsets.

    Returns (N, S). Coordinates outside the image clamp to the border, which
    is the correct behaviour here: a profile that runs off the frame simply
    repeats the last in-frame value and its plateau stays well defined.
    """
    H, W = img.shape[-2:]
    sx = xs[:, None] + nx[:, None] * offsets[None, :]
    sy = ys[:, None] + ny[:, None] * offsets[None, :]
    gx = (sx / max(W - 1, 1)) * 2 - 1
    gy = (sy / max(H - 1, 1)) * 2 - 1
    grid = torch.stack([gx, gy], dim=-1)[None]                  # (1,N,S,2)
    out = F.grid_sample(img[None, None], grid, mode="bilinear",
                        padding_mode="border", align_corners=True)
    return out[0, 0]                                            # (N,S)


def _transition_width(profiles: torch.Tensor,
                      near: torch.Tensor, far: torch.Tensor,
                      offsets: torch.Tensor,
                      lo: float, hi: float,
                      min_rel_step: float = 0.0) -> torch.Tensor:
    """Width in px over which each profile crosses from ``lo`` to ``hi`` of its step.

    The profile is normalised to u = (d - near) / (far - near), so u runs 0 -> 1
    whether the step goes near-to-far or far-to-near. The width is then the
    length of the portion of the probe that sits strictly inside the (lo, hi)
    band, plus one sample:

        width = step_px * (1 + #{ s : lo < u(s) < hi })

    Counting samples rather than locating first/last crossings keeps the
    measure well defined for the non-monotone profiles that real predictions
    produce (ringing, overshoot near an edge), and makes a clean step come out
    at exactly one sample spacing instead of zero.

    ``min_rel_step`` guards the degenerate case where a model flattens the step
    away entirely: then ``far - near`` is ~0, u explodes, and a naive count
    would report a deceptively small width. Such profiles are saturated to the
    full probe length, which is the honest reading -- the edge is gone.
    """
    denom = far - near
    step_px = float(offsets[1] - offsets[0])
    full = float(offsets[-1] - offsets[0])

    u = (profiles - near[:, None]) / torch.where(denom.abs() < EPS,
                                                 torch.full_like(denom, EPS),
                                                 denom)[:, None]
    inside = (u > lo) & (u < hi)
    width = (inside.sum(dim=1).float() + 1.0) * step_px

    if min_rel_step > 0.0:
        rel = denom.abs() / near.abs().clamp_min(EPS)
        width = torch.where(rel < min_rel_step, torch.full_like(width, full), width)
    return width


def edge_bleeding_width(pred: torch.Tensor,
                        gt: torch.Tensor,
                        valid: torch.Tensor,
                        cfg: EBWConfig = EBWConfig(),
                        generator: Optional[torch.Generator] = None
                        ) -> Dict[str, float]:
    """Measure how many pixels the prediction takes to cross a true depth step.

    Procedure, per image:
      1. Find GT pixels sitting on a depth step of at least ``min_jump_pct``.
      2. At each, take the unit normal of the smoothed log-depth gradient and
         sample GT and prediction along a 1-D profile through the step.
      3. Estimate the near and far plateaus from the outer thirds of each
         profile; discard profiles whose GT plateaus do not actually differ by
         ``min_jump_pct`` (these are texture edges, not geometry).
      4. Report the 10%-to-90% rise distance, in pixels, for prediction and GT.

    A perfect step occupies ~1 px. GT itself is not always a perfect step
    (NYU's colourisation inpainting rounds corners; LiDAR GT is sparse), so
    ``ebw_excess = ebw - ebw_gt`` is the number to compare across models: it
    is the bleeding the *model* adds on top of what the GT already has.
    """
    device = pred.device
    H, W = gt.shape[-2:]
    contour, _ = occluding_contour(gt, valid, cfg.min_jump_pct)
    contour = contour & valid
    idx = contour.nonzero(as_tuple=False)
    if idx.shape[0] < 8:
        return {"ebw": float("nan"), "ebw_gt": float("nan"),
                "ebw_excess": float("nan"), "ebw_n": 0}

    if idx.shape[0] > cfg.max_edges:
        sel = torch.randperm(idx.shape[0], device=device, generator=generator)[:cfg.max_edges]
        idx = idx[sel]
    ys, xs = idx[:, 0].float(), idx[:, 1].float()

    nx, ny = _edge_normals(gt, valid)
    nxs = nx[idx[:, 0], idx[:, 1]]
    nys = ny[idx[:, 0], idx[:, 1]]

    offsets = torch.arange(-cfg.half_len, cfg.half_len + 1e-6, cfg.step, device=device)
    prof_gt = _sample_profiles(gt, xs, ys, nxs, nys, offsets)
    prof_pr = _sample_profiles(pred, xs, ys, nxs, nys, offsets)

    k = max(2, int(cfg.plateau_frac * offsets.numel()))
    near_gt = prof_gt[:, :k].median(dim=1).values
    far_gt = prof_gt[:, -k:].median(dim=1).values
    near_pr = prof_pr[:, :k].median(dim=1).values
    far_pr = prof_pr[:, -k:].median(dim=1).values

    # Keep only profiles that really straddle a step in the GT.
    ratio = (far_gt.clamp_min(EPS) / near_gt.clamp_min(EPS))
    keep = (ratio > 1.0 + cfg.min_jump_pct / 100.0) | (ratio < 1.0 / (1.0 + cfg.min_jump_pct / 100.0))
    keep &= torch.isfinite(near_gt) & torch.isfinite(far_gt)
    if keep.sum().item() < 8:
        return {"ebw": float("nan"), "ebw_gt": float("nan"),
                "ebw_excess": float("nan"), "ebw_n": 0}

    # The GT probe defines the reference width; the prediction probe is
    # additionally guarded against a vanished step (see _transition_width).
    w_gt = _transition_width(prof_gt[keep], near_gt[keep], far_gt[keep],
                             offsets, cfg.lo, cfg.hi)
    w_pr = _transition_width(prof_pr[keep], near_pr[keep], far_pr[keep],
                             offsets, cfg.lo, cfg.hi,
                             min_rel_step=cfg.min_jump_pct / 100.0 * cfg.lost_step_frac)

    both = torch.isfinite(w_gt) & torch.isfinite(w_pr)
    if both.sum().item() < 8:
        return {"ebw": float("nan"), "ebw_gt": float("nan"),
                "ebw_excess": float("nan"), "ebw_n": 0}

    m_pr = w_pr[both].median().item()
    m_gt = w_gt[both].median().item()
    return {"ebw": m_pr, "ebw_gt": m_gt, "ebw_excess": m_pr - m_gt,
            "ebw_n": int(both.sum().item())}


# ─────────────────────────────────────────────────────────────────────────────
# Flying pixels + edge/flat error ratio
# ─────────────────────────────────────────────────────────────────────────────
def _dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    k = 2 * radius + 1
    return F.max_pool2d(mask[None, None].float(), k, stride=1, padding=radius)[0, 0] > 0


def flying_pixel_ratio(pred: torch.Tensor,
                       gt: torch.Tensor,
                       valid: torch.Tensor,
                       band_px: int = 4,
                       t_percent: float = 25.0,
                       inner: Tuple[float, float] = (0.15, 0.85)) -> Dict[str, float]:
    """Fraction of near-edge pixels that float in the void between surfaces.

    Around every GT discontinuity we form a band of ``band_px``. Inside that
    band we compare each pixel against the local foreground and background
    depths (min / max of GT in the band neighbourhood). A pixel is *flying*
    when GT places it clearly on one of the two surfaces but the prediction
    places it in the empty middle of the step -- exactly the smeared
    interpolation that produces "bleeding" halos in a point cloud.
    """
    contour, _ = occluding_contour(gt, valid, t_percent)
    band = _dilate(contour & valid, band_px) & valid
    n_band = band.sum().item()
    if n_band < 16:
        return {"fpr": float("nan"), "fpr_n": 0}

    k = 2 * band_px + 1
    gmax = F.max_pool2d(gt[None, None], k, stride=1, padding=band_px)[0, 0]
    gt_masked = torch.where(valid, gt, torch.full_like(gt, float("inf")))
    gmin = -F.max_pool2d(-gt_masked[None, None], k, stride=1, padding=band_px)[0, 0]

    span = (gmax - gmin)
    ok = band & torch.isfinite(gmin) & torch.isfinite(gmax) & (span > EPS)
    if ok.sum().item() < 16:
        return {"fpr": float("nan"), "fpr_n": 0}

    u_gt = ((gt - gmin) / span)[ok]
    u_pr = ((pred - gmin) / span)[ok]
    lo, hi = inner
    gt_on_surface = (u_gt < lo) | (u_gt > hi)
    pred_in_void = (u_pr > lo) & (u_pr < hi)
    fly = (gt_on_surface & pred_in_void).float().mean().item()
    return {"fpr": fly, "fpr_n": int(ok.sum().item())}


def edge_error_ratio(pred: torch.Tensor,
                     gt: torch.Tensor,
                     valid: torch.Tensor,
                     band_px: int = 4,
                     t_percent: float = 25.0) -> Dict[str, float]:
    """AbsRel inside an edge band vs. AbsRel in flat regions, and their ratio.

    Requires *aligned* depth: unlike the ratio-based metrics this one is an
    error magnitude. A ratio of 1 means the model is no worse at boundaries
    than anywhere else; typical CNN depth models land between 2 and 4.
    """
    contour, _ = occluding_contour(gt, valid, t_percent)
    band = _dilate(contour & valid, band_px) & valid
    flat = valid & ~band
    if band.sum().item() < 16 or flat.sum().item() < 16:
        return {"absrel_edge": float("nan"), "absrel_flat": float("nan"),
                "err_ratio": float("nan")}
    rel = ((gt - pred).abs() / gt.clamp_min(EPS))
    e = rel[band].mean().item()
    f = rel[flat].mean().item()
    return {"absrel_edge": e, "absrel_flat": f,
            "err_ratio": e / f if f > EPS else float("nan")}


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────
BOUNDARY_METRIC_KEYS = ("bf1", "bprec", "brec", "bf1_t10", "bf1_t25", "contour_ratio",
                        "dbe_acc", "dbe_comp",
                        "ebw", "ebw_gt", "ebw_excess",
                        "fpr", "absrel_edge", "absrel_flat", "err_ratio")

ALL_METRIC_KEYS = DEPTH_METRIC_KEYS + BOUNDARY_METRIC_KEYS


@dataclass
class MetricConfig:
    min_depth: float = 1e-3
    max_depth: float = 10.0
    crop: Optional[str] = "eigen"
    alignment: str = "median"
    boundary: bool = True
    bf1_thresholds: Tuple[float, ...] = tuple(float(t) for t in range(5, 26))
    dbe_t_percent: float = 10.0
    dbe_theta: float = 10.0
    band_px: int = 4
    band_t_percent: float = 25.0
    ebw: EBWConfig = field(default_factory=EBWConfig)


@torch.no_grad()
def evaluate_image(pred: torch.Tensor,
                   gt: torch.Tensor,
                   cfg: MetricConfig,
                   gt_edges: Optional[torch.Tensor] = None,
                   extra_mask: Optional[torch.Tensor] = None,
                   generator: Optional[torch.Generator] = None
                   ) -> Dict[str, float]:
    """Full metric panel for one (H,W) prediction / GT pair.

    ``pred`` is aligned to ``gt`` once, up front; every downstream metric then
    sees the same aligned map, so accuracy and boundary numbers in a row of
    the results table always describe the same depth map.
    """
    pred = pred.squeeze().float()
    gt = gt.squeeze().float()
    assert pred.shape == gt.shape, f"shape mismatch {pred.shape} vs {gt.shape}"

    valid = build_valid_mask(gt, cfg.min_depth, cfg.max_depth, cfg.crop, extra_mask)
    if valid.sum().item() < 16:
        return {k: float("nan") for k in ALL_METRIC_KEYS}

    pred = align_depth(pred, gt, valid, cfg.alignment)
    pred = pred.clamp(cfg.min_depth, cfg.max_depth)

    out: Dict[str, float] = {}
    out.update(depth_metrics(pred, gt, valid))
    if not cfg.boundary:
        out.update({k: float("nan") for k in BOUNDARY_METRIC_KEYS})
        return out

    out.update(boundary_prf(pred, gt, valid, cfg.bf1_thresholds))
    out.update(depth_boundary_error(pred, gt, valid, gt_edges,
                                    cfg.dbe_t_percent, cfg.dbe_theta))
    out.update(edge_bleeding_width(pred, gt, valid, cfg.ebw, generator))
    out.update(flying_pixel_ratio(pred, gt, valid, cfg.band_px, cfg.band_t_percent))
    out.update(edge_error_ratio(pred, gt, valid, cfg.band_px, cfg.band_t_percent))
    return out


class MetricAccumulator:
    """Collects per-image metric dicts and reports means with per-image samples.

    Per-image values are retained (not just running means) because the
    significance tests in ``ablations/analyze.py`` need the paired samples.
    """

    def __init__(self, keys: Iterable[str] = ALL_METRIC_KEYS):
        self.keys = list(keys)
        self.samples: Dict[str, list] = {k: [] for k in self.keys}
        self.n = 0

    def update(self, m: Dict[str, float]) -> None:
        self.n += 1
        for k in self.keys:
            v = m.get(k, float("nan"))
            if v is not None and np.isfinite(v):
                self.samples[k].append(float(v))

    def mean(self) -> Dict[str, float]:
        out = {k: (float(np.mean(v)) if v else float("nan"))
               for k, v in self.samples.items()}
        out["num_images"] = self.n
        return out

    def std(self) -> Dict[str, float]:
        return {k: (float(np.std(v)) if len(v) > 1 else float("nan"))
                for k, v in self.samples.items()}

    def as_arrays(self) -> Dict[str, np.ndarray]:
        return {k: np.asarray(v, dtype=np.float64) for k, v in self.samples.items()}
