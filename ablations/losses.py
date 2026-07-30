"""Composable loss for the DoGDepthNet loss-combination ablation.

``losses/dog_losses.py`` hard-codes one weighted sum of seven terms. This
module keeps *exactly* those seven definitions (it imports them, so there is a
single source of truth for the maths) but exposes them as an addressable
registry, so any subset of them can be switched on:

    crit = CompositeDepthLoss(active=["si", "log_grad"])
    crit = CompositeDepthLoss.from_mask(0b1010101)
    for combo in enumerate_combinations("powerset"):   # all 127 subsets
        ...

Term taxonomy
-------------
Each term is tagged with what it supervises, which is what makes the ablation
interpretable rather than a bag of 127 numbers:

  ``pointwise``  regresses depth values against GT   (si, berhu, log10)
  ``structural`` regresses spatial derivatives / geometry against GT
                 (log_grad, vnl)
  ``prior``      needs no GT at all; imposes a smoothness prior driven by the
                 image or by the DoG boundary map (consistency, edge)

A subset containing only ``prior`` terms has no depth supervision whatsoever
and is expected to collapse; the runner flags those rather than pretending the
resulting numbers are comparable.

Weight handling
---------------
``weight_mode`` controls how a subset's weights are set, which is a real
confound in loss ablations:

  ``fixed``      each active term keeps its tuned weight. The total loss
                 magnitude then grows with the number of active terms, so the
                 effective step size differs between subsets.
  ``normalized`` active weights are rescaled to sum to the same total as the
                 full set, equalising gradient magnitude across subsets.

``fixed`` is the conventional choice and the default; ``normalized`` is run as
its own control experiment (suites/loss_weighting.yaml) so the paper can state
that the ranking is not an artefact of loss scale.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import torch
import torch.nn as nn

from losses.dog_losses import (
    BerHuLoss,
    CrossScaleConsistencyLoss,
    EdgeAwareLoss,
    Log10Loss,
    LogGradientLoss,
    ScaleInvariantLoss,
    VirtualNormalLoss,
)


# ─────────────────────────────────────────────────────────────────────────────
# Registry
# ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class LossTerm:
    """One registered loss term.

    ``category`` groups terms for the taxonomy table (pointwise / structural /
    prior); ``needs`` records which forward argument the term consumes, which
    is what determines whether a subset is degenerate.
    """
    key: str
    weight: float
    category: str
    needs: str
    label: str
    doc: str


LOSS_TERMS: Dict[str, LossTerm] = {
    "si": LossTerm("si", 1.0, "pointwise", "gt", r"$\mathcal{L}_{\mathrm{SI}}$",
                   "BTS scaled scale-invariant log loss; carries global scale."),
    "berhu": LossTerm("berhu", 0.05, "pointwise", "gt", r"$\mathcal{L}_{\mathrm{berHu}}$",
                      "Reverse Huber on metric residuals; robust to outliers."),
    "log10": LossTerm("log10", 0.025, "pointwise", "gt", r"$\mathcal{L}_{\log_{10}}$",
                      "Mean |log10| error; matches the log10 report metric."),
    "log_grad": LossTerm("log_grad", 0.25, "structural", "gt", r"$\mathcal{L}_{\nabla}$",
                         "L1 between first differences of log-depth; sharpens edges."),
    "vnl": LossTerm("vnl", 0.1, "structural", "gt", r"$\mathcal{L}_{\mathrm{VNL}}$",
                    "Virtual normal loss on sampled 3-point triangles; surface geometry."),
    "consistency": LossTerm("consistency", 0.05, "prior", "boundary", r"$\mathcal{L}_{\mathrm{CSC}}$",
                            "Suppresses depth gradients where the DoG boundary map is low."),
    "edge": LossTerm("edge", 0.05, "prior", "image", r"$\mathcal{L}_{\mathrm{EA}}$",
                     "Image-guided edge-aware smoothness on mean-normalised depth."),
}

TERM_ORDER: List[str] = list(LOSS_TERMS.keys())
N_TERMS = len(TERM_ORDER)
SUPERVISED_TERMS = [k for k, v in LOSS_TERMS.items() if v.needs == "gt"]
PRIOR_TERMS = [k for k, v in LOSS_TERMS.items() if v.needs != "gt"]


def combo_name(active: Sequence[str]) -> str:
    """Stable, filesystem-safe identifier for a subset ('si+log_grad')."""
    ordered = [k for k in TERM_ORDER if k in set(active)]
    return "+".join(ordered) if ordered else "none"


def combo_mask(active: Sequence[str]) -> int:
    """Bitmask over TERM_ORDER; handy as a compact key in result tables."""
    s = set(active)
    return sum(1 << i for i, k in enumerate(TERM_ORDER) if k in s)


def mask_to_terms(mask: int) -> List[str]:
    return [k for i, k in enumerate(TERM_ORDER) if mask >> i & 1]


def is_degenerate(active: Sequence[str]) -> bool:
    """True when a subset contains no ground-truth supervision at all."""
    return not any(LOSS_TERMS[k].needs == "gt" for k in active)


# ─────────────────────────────────────────────────────────────────────────────
# Combination enumeration
# ─────────────────────────────────────────────────────────────────────────────
COMBO_MODES = ("singletons", "pairs", "leave_one_out", "full",
               "powerset", "powerset_supervised", "greedy_seed")


def enumerate_combinations(mode: str = "powerset",
                           terms: Sequence[str] = tuple(TERM_ORDER),
                           include_degenerate: bool = False) -> List[List[str]]:
    """Return the subsets of ``terms`` selected by ``mode``.

    ``powerset``            all 2^k - 1 non-empty subsets (127 for k=7).
    ``powerset_supervised`` the powerset minus subsets with no GT term (120).
    ``singletons``          each term alone (k runs).
    ``pairs``               every unordered pair (k(k-1)/2 runs).
    ``leave_one_out``       the full set with one term removed (k runs).
    ``full``                the full set (1 run).
    ``greedy_seed``         singletons + full, the seed set for forward
                            selection when the powerset is too expensive.
    """
    terms = list(terms)
    if mode == "singletons":
        combos = [[t] for t in terms]
    elif mode == "pairs":
        combos = [list(c) for c in itertools.combinations(terms, 2)]
    elif mode == "leave_one_out":
        combos = [[t for t in terms if t != drop] for drop in terms]
    elif mode == "full":
        combos = [list(terms)]
    elif mode == "greedy_seed":
        combos = [[t] for t in terms] + [list(terms)]
    elif mode in ("powerset", "powerset_supervised"):
        combos = []
        for r in range(1, len(terms) + 1):
            combos.extend(list(c) for c in itertools.combinations(terms, r))
    else:
        raise ValueError(f"unknown combo mode {mode!r}; choose from {COMBO_MODES}")

    if mode == "powerset_supervised" or not include_degenerate:
        combos = [c for c in combos if not is_degenerate(c)]
    # sort by size then canonical order for reproducible run ordering
    combos.sort(key=lambda c: (len(c), combo_mask(c)))
    return [sorted(c, key=TERM_ORDER.index) for c in combos]


# ─────────────────────────────────────────────────────────────────────────────
# Composite loss
# ─────────────────────────────────────────────────────────────────────────────
class CompositeDepthLoss(nn.Module):
    """Weighted sum over an arbitrary subset of the seven registered terms.

    The forward signature is uniform across terms -- every term receives
    ``(pred, gt, mask, image, boundary)`` and picks what it needs -- so the
    training loop never has to branch on which terms are active.

    Inactive terms are not instantiated and cost nothing, which matters when
    sweeping 127 configurations: VNL alone is ~15% of step time.
    """

    def __init__(self,
                 active: Iterable[str] = tuple(TERM_ORDER),
                 weights: Optional[Dict[str, float]] = None,
                 weight_mode: str = "fixed",
                 vnl_n_groups: int = 100,
                 si_lambda: float = 0.85,
                 si_scale: float = 10.0,
                 csc_tau: float = 0.05):
        super().__init__()
        active = [k for k in TERM_ORDER if k in set(active)]
        if not active:
            raise ValueError("CompositeDepthLoss needs at least one active term")
        unknown = set(active) - set(LOSS_TERMS)
        if unknown:
            raise ValueError(f"unknown loss terms: {sorted(unknown)}")

        self.active = active
        self.weight_mode = weight_mode
        w = {k: LOSS_TERMS[k].weight for k in active}
        if weights:
            w.update({k: v for k, v in weights.items() if k in w})
        if weight_mode == "normalized":
            total_full = sum(LOSS_TERMS[k].weight for k in TERM_ORDER)
            cur = sum(w.values()) or 1.0
            w = {k: v * total_full / cur for k, v in w.items()}
        elif weight_mode != "fixed":
            raise ValueError(f"weight_mode must be 'fixed' or 'normalized', got {weight_mode!r}")
        self.weights = w

        mods = {}
        if "si" in active:
            mods["si"] = ScaleInvariantLoss(lam=si_lambda, scale=si_scale)
        if "berhu" in active:
            mods["berhu"] = BerHuLoss()
        if "log10" in active:
            mods["log10"] = Log10Loss()
        if "log_grad" in active:
            mods["log_grad"] = LogGradientLoss()
        if "vnl" in active:
            mods["vnl"] = VirtualNormalLoss(n_groups=vnl_n_groups)
        if "consistency" in active:
            mods["consistency"] = CrossScaleConsistencyLoss(tau=csc_tau)
        if "edge" in active:
            mods["edge"] = EdgeAwareLoss()
        self.terms = nn.ModuleDict(mods)

    # -- introspection ------------------------------------------------------
    @property
    def name(self) -> str:
        return combo_name(self.active)

    @property
    def mask(self) -> int:
        return combo_mask(self.active)

    @property
    def is_degenerate(self) -> bool:
        return is_degenerate(self.active)

    @classmethod
    def from_mask(cls, mask: int, **kw) -> "CompositeDepthLoss":
        return cls(active=mask_to_terms(mask), **kw)

    def extra_repr(self) -> str:
        parts = ", ".join(f"{k}={self.weights[k]:g}" for k in self.active)
        return f"{parts} | mode={self.weight_mode}"

    # -- forward ------------------------------------------------------------
    def forward(self, pred, gt, image, boundary, mask=None) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        total = pred.new_zeros(())
        for k in self.active:
            m = self.terms[k]
            if k in ("si", "berhu", "log10", "log_grad", "vnl"):
                v = m(pred, gt, mask)
            elif k == "consistency":
                v = m(pred, boundary)
            else:                                     # edge
                v = m(pred, image)
            out[k] = v
            total = total + self.weights[k] * v
        out["total"] = total
        # Report every registered term as a key so downstream logging has a
        # fixed schema regardless of which subset is running.
        for k in TERM_ORDER:
            out.setdefault(k, pred.new_zeros(()))
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Extra terms used only by the loss-family suite (not part of the powerset)
# ─────────────────────────────────────────────────────────────────────────────
class SSIMDepthLoss(nn.Module):
    """1 - SSIM between predicted and GT depth, on mean-normalised maps.

    Included as an *alternative* structural term so the paper can argue the
    gradient loss is not merely standing in for "any structural term".
    """

    def __init__(self, window: int = 7, c1: float = 0.01 ** 2, c2: float = 0.03 ** 2):
        super().__init__()
        self.window = window
        self.c1, self.c2 = c1, c2
        self.pool = nn.AvgPool2d(window, stride=1, padding=window // 2)

    def forward(self, pred, gt, mask=None):
        p = pred / (pred.mean(dim=[2, 3], keepdim=True) + 1e-7)
        g = gt / (gt.mean(dim=[2, 3], keepdim=True) + 1e-7)
        mu_p, mu_g = self.pool(p), self.pool(g)
        sp = self.pool(p * p) - mu_p ** 2
        sg = self.pool(g * g) - mu_g ** 2
        spg = self.pool(p * g) - mu_p * mu_g
        ssim = (((2 * mu_p * mu_g + self.c1) * (2 * spg + self.c2)) /
                ((mu_p ** 2 + mu_g ** 2 + self.c1) * (sp + sg + self.c2) + 1e-8))
        v = ((1 - ssim) / 2).clamp(0, 1)
        if mask is not None:
            m = mask.float()
            return (v * m).sum() / m.sum().clamp_min(1.0)
        return v.mean()


class MultiScaleGradientLoss(nn.Module):
    """MiDaS-style multi-scale gradient matching on log-depth.

    Same idea as ``log_grad`` but evaluated at several pyramid levels, which
    is the standard recipe in affine-invariant depth work. Used in the
    loss-family suite to test whether extra scales buy anything over the
    single-scale term already in the model.
    """

    def __init__(self, scales: int = 4):
        super().__init__()
        self.scales = scales

    def forward(self, pred, gt, mask=None):
        import torch.nn.functional as F
        lp = torch.log(pred.clamp_min(1e-3))
        lg = torch.log(gt.clamp_min(1e-3))
        m = mask.float() if mask is not None else torch.ones_like(lp)
        total = lp.new_zeros(())
        for s in range(self.scales):
            if s > 0:
                lp = F.avg_pool2d(lp, 2)
                lg = F.avg_pool2d(lg, 2)
                m = (F.avg_pool2d(m, 2) > 0.99).float()
            dx = (lp[..., :, 1:] - lp[..., :, :-1]) - (lg[..., :, 1:] - lg[..., :, :-1])
            dy = (lp[..., 1:, :] - lp[..., :-1, :]) - (lg[..., 1:, :] - lg[..., :-1, :])
            mx = m[..., :, 1:] * m[..., :, :-1]
            my = m[..., 1:, :] * m[..., :-1, :]
            total = total + (dx.abs() * mx).sum() / mx.sum().clamp_min(1.0)
            total = total + (dy.abs() * my).sum() / my.sum().clamp_min(1.0)
        return total / self.scales


EXTRA_TERMS = {"ssim": SSIMDepthLoss, "msgrad": MultiScaleGradientLoss}
