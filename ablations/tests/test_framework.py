"""Tests for the ablation framework itself: losses, models, suite expansion.

``test_metrics.py`` covers the measurement side. This file covers the parts
that decide *what gets run*, where a silent error would not crash anything --
it would just quietly produce the wrong experiment. The cases below are the
ones where that could happen: a power set that is missing subsets, a
degenerate subset slipping into the main sweep, an override that lands on the
wrong config field, or a "no-DoG" arm that still has a DoG.

Run:  python ablations/tests/test_framework.py
      python -m pytest ablations/tests/test_framework.py -v
"""
from __future__ import annotations

import itertools
import math

import torch

from ablations.losses import (LOSS_TERMS, N_TERMS, TERM_ORDER, CompositeDepthLoss,
                              combo_mask, combo_name, enumerate_combinations,
                              is_degenerate, mask_to_terms)
from ablations.models import ModelConfig, build_model
from ablations.run_ablation import (apply_overrides, base_config, expand_suite,
                                    gen_grid, set_dotted, _value_slug)


# ─────────────────────────────────────────────────────────────────────────────
# Loss registry and power set
# ─────────────────────────────────────────────────────────────────────────────
def test_powerset_has_exactly_2k_minus_1_subsets():
    all_subsets = enumerate_combinations("powerset", include_degenerate=True)
    assert len(all_subsets) == 2 ** N_TERMS - 1 == 127


def test_powerset_subsets_are_unique_and_complete():
    got = {frozenset(c) for c in enumerate_combinations("powerset", include_degenerate=True)}
    want = {frozenset(c) for r in range(1, N_TERMS + 1)
            for c in itertools.combinations(TERM_ORDER, r)}
    assert got == want


def test_supervised_powerset_excludes_exactly_the_prior_only_subsets():
    sup = enumerate_combinations("powerset_supervised")
    assert len(sup) == 124
    priors = [k for k, v in LOSS_TERMS.items() if v.needs != "gt"]
    excluded = {frozenset(c) for r in range(1, len(priors) + 1)
                for c in itertools.combinations(priors, r)}
    assert len(excluded) == 3
    assert not any(frozenset(c) in excluded for c in sup)


def test_degeneracy_detection():
    assert is_degenerate(["consistency"])
    assert is_degenerate(["consistency", "edge"])
    assert not is_degenerate(["si"])
    assert not is_degenerate(["edge", "si"])


def test_combo_name_is_canonical_regardless_of_input_order():
    a = combo_name(["log_grad", "si"])
    b = combo_name(["si", "log_grad"])
    assert a == b == "si+log_grad"


def test_mask_roundtrip():
    for combo in enumerate_combinations("powerset", include_degenerate=True):
        assert mask_to_terms(combo_mask(combo)) == list(combo)


def test_mode_counts():
    assert len(enumerate_combinations("singletons", include_degenerate=True)) == 7
    assert len(enumerate_combinations("pairs", include_degenerate=True)) == 21
    assert len(enumerate_combinations("leave_one_out")) == 7
    assert len(enumerate_combinations("full")) == 1


# ─────────────────────────────────────────────────────────────────────────────
# Composite loss
# ─────────────────────────────────────────────────────────────────────────────
def _batch(b=2, h=32, w=40):
    torch.manual_seed(0)
    gt = torch.rand(b, 1, h, w) * 5 + 1
    pred = gt * (1 + 0.1 * torch.randn(b, 1, h, w))
    img = torch.rand(b, 3, h, w)
    boundary = torch.rand(b, 1, h, w)
    mask = torch.ones(b, 1, h, w, dtype=torch.bool)
    return pred.clamp_min(0.1), gt, img, boundary, mask


def test_every_subset_runs_forward_and_backward():
    pred, gt, img, boundary, mask = _batch()
    pred = pred.requires_grad_(True)
    for combo in enumerate_combinations("powerset", include_degenerate=True):
        crit = CompositeDepthLoss(active=combo, vnl_n_groups=8)
        out = crit(pred, gt, img, boundary, mask)
        assert torch.isfinite(out["total"]), combo
        out["total"].backward(retain_graph=True)


def test_only_active_terms_are_instantiated():
    crit = CompositeDepthLoss(active=["si", "log_grad"])
    assert set(crit.terms.keys()) == {"si", "log_grad"}
    # inactive terms still appear in the output dict, so logging has one schema
    out = crit(*_batch())
    for k in TERM_ORDER:
        assert k in out
    assert float(out["vnl"]) == 0.0


def test_total_is_the_weighted_sum_of_active_terms():
    pred, gt, img, boundary, mask = _batch()
    combo = ["si", "berhu", "log_grad"]
    crit = CompositeDepthLoss(active=combo)
    out = crit(pred, gt, img, boundary, mask)
    expect = sum(crit.weights[k] * float(out[k]) for k in combo)
    assert math.isclose(float(out["total"]), expect, rel_tol=1e-5)


def test_normalized_weight_mode_preserves_total_weight():
    full_total = sum(LOSS_TERMS[k].weight for k in TERM_ORDER)
    for combo in (["si"], ["si", "log_grad"], TERM_ORDER):
        crit = CompositeDepthLoss(active=combo, weight_mode="normalized")
        assert math.isclose(sum(crit.weights.values()), full_total, rel_tol=1e-6), combo


def test_fixed_weight_mode_keeps_tuned_weights():
    crit = CompositeDepthLoss(active=["si", "edge"], weight_mode="fixed")
    assert crit.weights["si"] == LOSS_TERMS["si"].weight
    assert crit.weights["edge"] == LOSS_TERMS["edge"].weight


def test_empty_and_unknown_subsets_are_rejected():
    for bad in ([], ["nope"]):
        try:
            CompositeDepthLoss(active=bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad}")


# ─────────────────────────────────────────────────────────────────────────────
# Model switches
# ─────────────────────────────────────────────────────────────────────────────
def test_reference_config_matches_the_shipped_network():
    from models.dog_depth_net import DoGDepthNet
    ref = DoGDepthNet(pretrained=False)
    flex = build_model(ModelConfig(pretrained=False))
    n_ref = sum(p.numel() for p in ref.parameters())
    n_flex = sum(p.numel() for p in flex.parameters())
    assert abs(n_ref - n_flex) / n_ref < 1e-6, (n_ref, n_flex)


def test_no_dog_arm_really_has_no_dog():
    net = build_model(ModelConfig(pretrained=False, dog_enabled=False))
    assert net.dog is None
    assert net.get_learned_sigmas() == []
    # but the consistency loss still needs a boundary prior
    b = net.boundary_map(torch.randn(2, 3, 64, 80))
    assert b.shape == (2, 1, 64, 80)
    assert torch.isfinite(b).all() and float(b.min()) >= 0 and float(b.max()) <= 1


def test_dog_scale_count_changes_the_bank_not_the_output_shape():
    x = torch.randn(1, 3, 64, 80)
    for n in (1, 2, 3, 5):
        net = build_model(ModelConfig(pretrained=False, dog_scales=n))
        assert net.dog.num_scales == n
        assert len(net.get_learned_sigmas()) == n
        assert net(x).shape == (1, 1, 64, 80)


def test_fixed_sigmas_are_buffers_not_parameters():
    learn = build_model(ModelConfig(pretrained=False, dog_learnable_sigma=True))
    fixed = build_model(ModelConfig(pretrained=False, dog_learnable_sigma=False))
    learn_ids = {id(p) for p in learn.dog.parameters()}
    assert len(learn_ids) == 2                      # log_sigma1, log_sigma2
    assert len(list(fixed.dog.parameters())) == 0


def test_grayscale_dog_is_cheaper_and_still_works():
    rgb = build_model(ModelConfig(pretrained=False, dog_input="rgb"))
    gray = build_model(ModelConfig(pretrained=False, dog_input="gray"))
    assert gray.dog.out_ch * 3 == rgb.dog.out_ch
    assert gray(torch.randn(1, 3, 64, 80)).shape == (1, 1, 64, 80)


def test_every_injection_mode_produces_the_right_shape():
    x = torch.randn(1, 3, 64, 80)
    for gate in ("attention", "concat", "add", "none"):
        net = build_model(ModelConfig(pretrained=False, dog_gate=gate))
        assert net(x).shape == (1, 1, 64, 80), gate


def test_every_output_path_produces_full_resolution():
    x = torch.randn(1, 3, 64, 80)
    for mode in ("bilinear", "feature_bilinear", "pixelshuffle", "convtranspose"):
        net = build_model(ModelConfig(pretrained=False, final_upsample=mode))
        assert net(x).shape == (1, 1, 64, 80), mode


def test_head_output_stays_inside_the_depth_range():
    for head in ("adabins", "direct"):
        net = build_model(ModelConfig(pretrained=False, head=head,
                                      min_depth=0.5, max_depth=9.0)).eval()
        with torch.no_grad():
            y = net(torch.randn(2, 3, 64, 80))
        assert float(y.min()) >= 0.5 - 1e-4 and float(y.max()) <= 9.0 + 1e-4, head


def test_size_constrained_encoder_is_padded_not_resized():
    # 240x320 is not a multiple of 14; the network must still return 240x320.
    net = build_model(ModelConfig(pretrained=False, backbone="dinov2_s",
                                  img_size=(240, 320)))
    assert net.size_multiple == 14
    with torch.no_grad():
        y = net(torch.randn(1, 3, 240, 320))
    assert y.shape == (1, 1, 240, 320)


def test_model_tag_is_filesystem_safe_and_distinguishes_configs():
    tags = {ModelConfig(**kw).tag() for kw in (
        {}, {"dog_enabled": False}, {"dog_scales": 5}, {"dog_gate": "add"},
        {"branches": 1}, {"head": "direct"}, {"n_bins": 128})}
    assert len(tags) == 7
    for t in tags:
        assert all(ch.isalnum() or ch in "+-._" for ch in t), t


# ─────────────────────────────────────────────────────────────────────────────
# Suite expansion
# ─────────────────────────────────────────────────────────────────────────────
def test_dotted_override_reaches_nested_config():
    cfg = base_config({})
    set_dotted(cfg, "model.dog_scales", 5)
    set_dotted(cfg, "optim.total_steps", 77)
    set_dotted(cfg, "data.train", "vkitti2")
    assert cfg.model.dog_scales == 5
    assert cfg.optim.total_steps == 77
    assert cfg.data.train == "vkitti2"


def test_unknown_override_is_an_error_not_a_silent_no_op():
    cfg = base_config({})
    try:
        set_dotted(cfg, "model.does_not_exist", 1)
    except KeyError:
        return
    raise AssertionError("a typo in a suite must not be silently ignored")


def test_list_overrides_keep_tuple_fields_as_tuples():
    cfg = base_config({"data": {"img_size": [240, 320]}})
    assert cfg.data.img_size == (240, 320)


def test_base_config_applies_nested_dicts():
    cfg = base_config({"seed": 3, "optim": {"max_lr": 1e-3},
                       "model": {"backbone": "r18"}})
    assert cfg.seed == 3 and cfg.optim.max_lr == 1e-3 and cfg.model.backbone == "r18"


def test_grid_names_are_filesystem_safe():
    variants = gen_grid({"params": {"loss_terms": [["si", "log_grad"], ["si"]],
                                    "model.dog_enabled": [True, False]}})
    assert len(variants) == 4
    for name, _ov, _tags in variants:
        assert all(ch.isalnum() or ch in "+-._=" for ch in name), name
    assert _value_slug(["si", "log_grad"]) == "si+log_grad"
    assert _value_slug(True) == "on"


def test_expand_suite_crosses_variants_with_seeds():
    suite = {"name": "t", "group": "g", "seeds": [0, 1],
             "base": {"optim": {"total_steps": 10}},
             "generate": [{"kind": "loss_combinations", "mode": "singletons"}]}
    runs = expand_suite(suite)
    # 7 terms, but the 2 prior-only ones are dropped as degenerate by default,
    # leaving 5 supervised singletons, each run at both seeds.
    n_supervised = sum(1 for v in LOSS_TERMS.values() if v.needs == "gt")
    assert n_supervised == 5
    assert len(runs) == n_supervised * 2
    names = {r.name for r in runs}
    assert "consistency" not in names and "edge" not in names
    assert all(r.optim.total_steps == 10 for r in runs)
    assert {r.seed for r in runs} == {0, 1}


def test_expand_suite_run_ids_are_unique():
    suite = {"name": "t", "group": "g", "seeds": [0],
             "generate": [{"kind": "loss_combinations", "mode": "powerset_supervised"}]}
    runs = expand_suite(suite)
    assert len({r.run_id for r in runs}) == len(runs) == 124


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
