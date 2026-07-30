"""Sanity tests for ablations.metrics on synthetic scenes with known answers.

Run:  python -m pytest ablations/tests/test_metrics.py -v
      python ablations/tests/test_metrics.py          (no pytest needed)
"""
from __future__ import annotations

import math

import numpy as np
import torch

from ablations.metrics import (
    EBWConfig,
    MetricConfig,
    align_depth,
    boundary_prf,
    depth_boundary_error,
    depth_metrics,
    edge_bleeding_width,
    edge_error_ratio,
    evaluate_image,
    flying_pixel_ratio,
    occluding_contour,
)

H, W = 128, 160


def _step_scene(near=2.0, far=6.0, col=60):
    """Vertical depth step: ``near`` left of ``col``, ``far`` right of it.

    ``col`` deliberately does NOT split the frame 50/50. An exactly bimodal
    depth map makes median alignment degenerate -- the median can land on
    either mode -- which is a property of median scaling, not of the metrics.
    """
    d = torch.full((H, W), near)
    d[:, col:] = far
    return d


def _blur(d, sigma_px):
    """Gaussian blur that simulates a model smearing the step.

    Replicate padding, not zero padding: zero padding would fabricate a depth
    cliff at every image border and contaminate the metrics under test.
    """
    F = torch.nn.functional
    k = int(6 * sigma_px) | 1
    ax = torch.arange(k, dtype=torch.float32) - k // 2
    g = torch.exp(-(ax ** 2) / (2 * sigma_px ** 2))
    g = (g / g.sum()).view(1, 1, 1, -1)
    x = d[None, None]
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="replicate"), g)
    x = F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="replicate"), g.transpose(-1, -2))
    return x[0, 0]


def _valid():
    return torch.ones(H, W, dtype=torch.bool)


# ── standard metrics ─────────────────────────────────────────────────────────
def test_perfect_prediction_is_perfect():
    gt = _step_scene()
    m = depth_metrics(gt, gt, _valid())
    assert math.isclose(m["a1"], 1.0)
    assert m["abs_rel"] < 1e-9 and m["rmse"] < 1e-9 and m["silog"] < 1e-6


def test_constant_scale_error_matches_closed_form():
    gt = _step_scene()
    pred = gt * 1.1
    m = depth_metrics(pred, gt, _valid())
    # tolerances reflect float32 tensor storage, not the metric formulas
    assert math.isclose(m["abs_rel"], 0.1, abs_tol=1e-6)
    assert math.isclose(m["log10"], abs(math.log10(1.1)), abs_tol=1e-6)
    assert math.isclose(m["silog"], 0.0, abs_tol=1e-4)   # SILog ignores global scale


def test_median_alignment_removes_scale():
    gt = _step_scene()
    pred = gt * 3.0
    aligned = align_depth(pred, gt, _valid(), "median")
    assert torch.allclose(aligned, gt, atol=1e-4)


def test_lstsq_scale_shift_removes_affine_disparity_transform():
    gt = _step_scene(near=1.5, far=7.0)
    disp = 1.0 / gt
    pred = 1.0 / (0.4 * disp + 0.05)          # affine in disparity space
    aligned = align_depth(pred, gt, _valid(), "lstsq_scale_shift")
    assert torch.allclose(aligned, gt, rtol=1e-3, atol=1e-3)


# ── contour predicate ────────────────────────────────────────────────────────
def test_occluding_contour_fires_only_at_the_step():
    gt = _step_scene(near=2.0, far=6.0, col=60)
    c, _ = occluding_contour(gt, _valid(), t_percent=25.0)
    cols = c.nonzero()[:, 1].unique().tolist()
    # c_d(i,j) = [d(j)/d(i) > 1+t/100] fires on the *near* pixel only, giving a
    # 1-px contour on the foreground side of the step.
    assert set(cols) == {59}, cols


def test_contour_is_scale_invariant():
    gt = _step_scene()
    c1, _ = occluding_contour(gt, _valid(), 25.0)
    c2, _ = occluding_contour(gt * 7.3, _valid(), 25.0)
    assert torch.equal(c1, c2)


# ── boundary F1 ──────────────────────────────────────────────────────────────
def test_bf1_is_one_for_perfect_prediction():
    gt = _step_scene()
    r = boundary_prf(gt.clone(), gt, _valid())
    assert math.isclose(r["bf1"], 1.0, abs_tol=1e-9)


def test_bf1_degrades_when_edge_is_displaced():
    gt = _step_scene(col=60)
    shifted = _step_scene(col=68)          # same step, 8 px off
    r = boundary_prf(shifted, gt, _valid())
    assert r["bf1"] < 0.05, r


def test_bf1_degrades_monotonically_with_blur():
    gt = _step_scene()
    f_sharp = boundary_prf(_blur(gt, 1.0), gt, _valid())["bf1"]
    f_soft = boundary_prf(_blur(gt, 4.0), gt, _valid())["bf1"]
    assert f_sharp > f_soft, (f_sharp, f_soft)


# ── DBE ──────────────────────────────────────────────────────────────────────
def test_dbe_zero_for_perfect_prediction():
    gt = _step_scene()
    r = depth_boundary_error(gt.clone(), gt, _valid())
    assert r["dbe_acc"] < 1e-6 and r["dbe_comp"] < 1e-6


def test_dbe_equals_pixel_displacement():
    gt = _step_scene(col=60)
    pred = _step_scene(col=65)             # edge moved 5 px right
    r = depth_boundary_error(pred, gt, _valid())
    # predicted contour at col 64 vs GT contour at col 59: displacement 5 px
    assert 4.0 <= r["dbe_acc"] <= 6.0, r
    assert 4.0 <= r["dbe_comp"] <= 6.0, r


def test_dbe_truncates_at_theta():
    gt = _step_scene(col=20)
    pred = _step_scene(col=140)            # ~120 px away, far beyond theta
    r = depth_boundary_error(pred, gt, _valid(), theta=10.0)
    assert math.isclose(r["dbe_acc"], 10.0, abs_tol=1e-6)


# ── edge bleeding width ──────────────────────────────────────────────────────
def test_ebw_is_small_for_a_sharp_step():
    gt = _step_scene()
    cfg = EBWConfig(step=0.5, half_len=12)
    r = edge_bleeding_width(gt.clone(), gt, _valid(), cfg)
    assert r["ebw"] <= 1.5, r
    assert abs(r["ebw_excess"]) < 1e-6, r


def test_ebw_grows_with_blur_and_tracks_sigma():
    gt = _step_scene()
    cfg = EBWConfig(step=0.5, half_len=14)
    widths = []
    for sigma in (1.0, 2.0, 3.0):
        r = edge_bleeding_width(_blur(gt, sigma), gt, _valid(), cfg)
        widths.append(r["ebw"])
    assert widths[0] < widths[1] < widths[2], widths
    # A Gaussian CDF rises 10%->90% over 2.563*sigma; allow generous slack for
    # discrete sampling and the plateau estimator.
    for sigma, w in zip((1.0, 2.0, 3.0), widths):
        assert 1.5 * sigma <= w <= 4.0 * sigma, (sigma, w)


def test_ebw_excess_isolates_model_blur_from_gt_blur():
    """If GT is itself soft, only the *extra* blur should be reported."""
    gt_soft = _blur(_step_scene(), 2.0)
    cfg = EBWConfig(step=0.5, half_len=14, min_jump_pct=20.0)
    same = edge_bleeding_width(gt_soft.clone(), gt_soft, _valid(), cfg)
    worse = edge_bleeding_width(_blur(gt_soft, 3.0), gt_soft, _valid(), cfg)
    assert abs(same["ebw_excess"]) < 1e-6, same
    assert worse["ebw_excess"] > 1.0, worse


# ── flying pixels / error ratio ──────────────────────────────────────────────
def test_no_flying_pixels_for_perfect_prediction():
    gt = _step_scene()
    r = flying_pixel_ratio(gt.clone(), gt, _valid())
    assert r["fpr"] == 0.0, r


def test_blur_creates_flying_pixels():
    gt = _step_scene()
    r = flying_pixel_ratio(_blur(gt, 3.0), gt, _valid())
    assert r["fpr"] > 0.2, r


def test_error_ratio_is_one_when_error_is_uniform():
    gt = _step_scene()
    r = edge_error_ratio(gt * 1.1, gt, _valid())
    assert math.isclose(r["err_ratio"], 1.0, rel_tol=1e-6), r


def test_error_ratio_exceeds_one_when_error_concentrates_at_edges():
    gt = _step_scene()
    r = edge_error_ratio(_blur(gt, 3.0), gt, _valid())
    assert r["err_ratio"] > 3.0, r


# ── end-to-end ───────────────────────────────────────────────────────────────
def test_evaluate_image_returns_full_panel_and_ranks_blur_correctly():
    gt = _step_scene()
    cfg = MetricConfig(crop=None, alignment="median", max_depth=10.0)
    sharp = evaluate_image(_blur(gt, 1.0), gt, cfg)
    soft = evaluate_image(_blur(gt, 4.0), gt, cfg)

    for k in ("a1", "abs_rel", "bf1", "dbe_acc", "ebw", "fpr", "err_ratio"):
        assert k in sharp and np.isfinite(sharp[k]), k

    assert sharp["bf1"] > soft["bf1"]
    assert sharp["ebw"] < soft["ebw"]
    assert sharp["fpr"] < soft["fpr"]
    assert sharp["dbe_comp"] <= soft["dbe_comp"] + 1e-6
    assert sharp["abs_rel"] < soft["abs_rel"]


def test_evaluate_image_handles_empty_mask():
    gt = torch.zeros(H, W)
    out = evaluate_image(torch.ones(H, W), gt, MetricConfig(crop=None))
    assert all((not np.isfinite(v)) for v in out.values())


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  \033[32mPASS\033[0m {name}")
            except AssertionError as e:
                fails += 1
                print(f"  \033[31mFAIL\033[0m {name}: {e}")
            except Exception as e:                    # noqa: BLE001
                fails += 1
                print(f"  \033[31mERR \033[0m {name}: {type(e).__name__}: {e}")
    print(f"\n{'all good' if not fails else str(fails) + ' failure(s)'}")
    raise SystemExit(1 if fails else 0)
