"""Backbone zoo for the encoder ablation.

The shipped ``models/encoder.py`` is hard-wired to one EfficientNet-B0
checkpoint with a fixed skip-channel list. To ask "does the DoG mechanism help
regardless of encoder, and how does it scale with encoder capacity?" we need
an encoder that adapts to whatever timm produces, plus a curated zoo that
spans both *families* (what kind of inductive bias) and *sizes* (how much
capacity) so the two factors can be separated.

The zoo is organised on two axes:

  family : convnet-mobile | convnet-efficient | convnet-residual |
           convnet-modern | transformer-hier | transformer-plain
  bin    : pico (<3M) | tiny (3-8M) | small (8-30M) | base (30-70M) | large (>70M)

Selecting one row per (family, bin) cell gives a factorial design instead of
an arbitrary list of encoders, which is what makes the resulting table
interpretable.

Every entry is validated by ``scripts/verify_backbones.py``, which
instantiates it, records the real parameter count and feature-map geometry,
and writes ``docs/backbone_zoo.json``. Nothing here is taken on faith from a
model name.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


@dataclass(frozen=True)
class BackboneSpec:
    key: str                 # short name used in configs and result tables
    timm_name: str           # timm model id (with pretrained tag)
    family: str
    bin: str
    note: str = ""
    size_multiple: int = 32  # input H,W must be a multiple of this
    needs_img_size: bool = False   # timm model wants img_size at construction
    create_kwargs: Tuple[Tuple[str, object], ...] = ()   # extra timm kwargs

    @property
    def kwargs(self) -> dict:
        return dict(self.create_kwargs)


def _b(key, timm_name, family, bin_, note="", size_multiple=32,
       needs_img_size=False, **create_kwargs):
    return BackboneSpec(key, timm_name, family, bin_, note, size_multiple,
                        needs_img_size, tuple(create_kwargs.items()))


BACKBONE_ZOO: Dict[str, BackboneSpec] = {s.key: s for s in [
    # ── mobile convnets ──────────────────────────────────────────────────────
    _b("mnv3s",     "mobilenetv3_small_100.lamb_in1k",       "convnet-mobile",    "pico",
       "the smallest sensible encoder; FastDepth-class budget"),
    _b("mnv2",      "mobilenetv2_100.ra_in1k",               "convnet-mobile",    "tiny",
       "FastDepth V2's backbone family"),
    _b("mnv3l",     "mobilenetv3_large_100.ra_in1k",         "convnet-mobile",    "tiny"),
    _b("mnv4c",     "mobilenetv4_conv_small.e2400_r224_in1k", "convnet-mobile",   "tiny",
       "2024 mobile design; tests whether newer mobile blocks help depth"),

    # ── efficientnets (the paper's own family, swept by width/depth) ─────────
    _b("effb0ns",   "tf_efficientnet_b0.ns_jft_in1k",        "convnet-efficient", "tiny",
       "DoGDepthNet default encoder (Noisy-Student weights)"),
    _b("effb0",     "efficientnet_b0.ra_in1k",               "convnet-efficient", "tiny",
       "same architecture, plain IN1k weights: isolates the pretraining recipe"),
    _b("effb2",     "tf_efficientnet_b2.ns_jft_in1k",        "convnet-efficient", "small"),
    _b("effb3",     "tf_efficientnet_b3.ns_jft_in1k",        "convnet-efficient", "small"),
    _b("effb5",     "tf_efficientnet_b5.ns_jft_in1k",        "convnet-efficient", "base"),
    _b("effv2s",    "tf_efficientnetv2_s.in21k_ft_in1k",     "convnet-efficient", "small"),

    # ── residual convnets ────────────────────────────────────────────────────
    _b("r18",       "resnet18.a1_in1k",                      "convnet-residual",  "small"),
    _b("r34",       "resnet34.a1_in1k",                      "convnet-residual",  "small"),
    _b("r50",       "resnet50.a1_in1k",                      "convnet-residual",  "small",
       "the classic depth-estimation encoder (Eigen/Laina/BTS lineage)"),
    _b("r101",      "resnet101.a1_in1k",                     "convnet-residual",  "base"),

    # ── modern convnets ──────────────────────────────────────────────────────
    _b("cnxt_a",    "convnext_atto.d2_in1k",                 "convnet-modern",    "tiny"),
    _b("cnxt_t",    "convnext_tiny.fb_in22k_ft_in1k",        "convnet-modern",    "small"),
    _b("cnxt_s",    "convnext_small.fb_in22k_ft_in1k",       "convnet-modern",    "base"),

    _b("cnxt_b",    "convnext_base.fb_in22k_ft_in1k",        "convnet-modern",    "large"),

    # ── mobile hybrids (conv stem + attention; the "small bins" frontier) ────
    _b("fastvit_t8", "fastvit_t8.apple_dist_in1k",           "hybrid-mobile",     "tiny",
       "reparameterisable conv/attention hybrid built for phone latency"),
    _b("edgenext_s", "edgenext_small.usi_in1k",              "hybrid-mobile",     "small",
       "split depth-wise transpose attention; resolution agnostic"),
    _b("repvit_m1", "repvit_m1.dist_in1k",                   "hybrid-mobile",     "tiny"),
    # NOTE: efficientformer_l1 / efficientformerv2 are deliberately excluded --
    # their attention blocks bake in a 7x7=49-token grid, so they only accept
    # 224x224 input and cannot be compared at this study's resolution.

    # ── hierarchical transformers ────────────────────────────────────────────
    # PVTv2 / DaViT accept arbitrary input sizes, so they compare against the
    # convnets at identical resolution with no padding.
    _b("pvt_b0",    "pvt_v2_b0.in1k",                        "transformer-hier",  "tiny",
       "SegFormer-style hierarchical attention at mobile scale"),
    _b("pvt_b1",    "pvt_v2_b1.in1k",                        "transformer-hier",  "small"),
    _b("pvt_b2",    "pvt_v2_b2.in1k",                        "transformer-hier",  "base"),
    _b("davit_t",   "davit_tiny.msft_in1k",                  "transformer-hier",  "small"),
    # Swin's shifted windows fix the feature grid to a multiple of 4*7 = 28.
    _b("swin_t",    "swin_tiny_patch4_window7_224.ms_in22k_ft_in1k", "transformer-hier", "small",
       "the NeWCRFs / BinsFormer encoder class", size_multiple=28, needs_img_size=True),
    _b("swin_s",    "swin_small_patch4_window7_224.ms_in22k_ft_in1k", "transformer-hier", "base",
       "", size_multiple=28, needs_img_size=True),

    # ── plain ViTs (foundation-model encoders) ───────────────────────────────
    # DINOv2 needs patch-14-aligned input; dynamic_img_size interpolates the
    # position embedding instead of asserting the pretraining resolution.
    _b("dinov2_s",  "vit_small_patch14_dinov2.lvd142m",      "transformer-plain", "small",
       "the encoder behind Depth Anything / Metric3D",
       size_multiple=14, dynamic_img_size=True, out_indices=(2, 5, 8, 11)),
    _b("dinov2_b",  "vit_base_patch14_dinov2.lvd142m",       "transformer-plain", "large",
       "", size_multiple=14, dynamic_img_size=True),
]}

BINS = ("pico", "tiny", "small", "base", "large")
FAMILIES = ("convnet-mobile", "convnet-efficient", "convnet-residual",
            "convnet-modern", "hybrid-mobile", "transformer-hier",
            "transformer-plain")


def round_up_to(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def zoo_by(bin: Optional[str] = None, family: Optional[str] = None) -> List[BackboneSpec]:
    return [s for s in BACKBONE_ZOO.values()
            if (bin is None or s.bin == bin) and (family is None or s.family == family)]


# ─────────────────────────────────────────────────────────────────────────────
# Flexible encoder
# ─────────────────────────────────────────────────────────────────────────────
class FlexibleEncoder(nn.Module):
    """Any timm backbone, exposed as an ordered pyramid of skip features.

    Emits features fine-to-coarse and records the true channel widths and
    strides that timm reports, so the decoder can be built to fit rather than
    assuming EfficientNet-B0's ``[16, 24, 40, 112, 320]``.

    Two details matter for the ablation to be fair:

    * ``bottleneck_ch`` projects the coarsest level to a constant width for
      every backbone. Without it, a large encoder would also hand the decoder
      a much wider tensor, and the decoder would silently grow with the
      encoder -- confounding "better encoder" with "bigger decoder".
    * ViT-style backbones return a single stride (patch size) rather than a
      pyramid. ``_maybe_synthesise_pyramid`` resamples the token grid to the
      missing strides so the same decoder can consume them; this is flagged in
      ``self.is_synthetic_pyramid`` and reported in the results table.
    """

    def __init__(self,
                 name: str = "effb0ns",
                 pretrained: bool = True,
                 in_chans: int = 3,
                 bottleneck_ch: int = 128,
                 out_indices: Optional[Sequence[int]] = None,
                 img_size: Tuple[int, int] = (320, 416)):
        super().__init__()
        import timm

        spec = BACKBONE_ZOO.get(name)
        timm_name = spec.timm_name if spec else name
        self.key = name
        self.timm_name = timm_name
        self.spec = spec
        self.size_multiple = spec.size_multiple if spec else 32
        # The size the backbone will actually see once the network pads.
        self.padded_hw = tuple(round_up_to(v, self.size_multiple) for v in img_size)

        kwargs = dict(pretrained=pretrained, features_only=True, in_chans=in_chans)
        kwargs.update(spec.kwargs if spec else {})
        if spec is not None and spec.needs_img_size:
            kwargs["img_size"] = self.padded_hw
        if out_indices is not None:
            kwargs["out_indices"] = tuple(out_indices)

        try:
            self.backbone = timm.create_model(timm_name, **kwargs)
        except (RuntimeError, KeyError, TypeError) as e:
            # Plain ViTs expose intermediates through the 'getter' extractor.
            fallback = dict(kwargs)
            fallback.update(feature_cls="getter", out_indices=(2, 5, 8, 11))
            self.backbone = timm.create_model(timm_name, **fallback)
            self._vit_fallback_reason = str(e)

        info = self.backbone.feature_info
        self.channels: List[int] = list(info.channels())
        self.reductions: List[int] = list(info.reduction())
        self.num_levels = len(self.channels)
        self.is_synthetic_pyramid = len(set(self.reductions)) == 1

        self.bottleneck = nn.Sequential(
            nn.Conv2d(self.channels[-1], bottleneck_ch, 1, bias=False),
            nn.BatchNorm2d(bottleneck_ch),
            nn.ReLU6(inplace=True),
        )
        # channel list as seen by the decoder (coarsest level replaced)
        self.out_channels: List[int] = self.channels[:-1] + [bottleneck_ch]

    def _to_nchw(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        """Normalise layout: Swin and friends emit NHWC from features_only."""
        out = []
        for f, c in zip(feats, self.channels):
            if f.ndim == 4 and f.shape[1] != c and f.shape[-1] == c:
                f = f.permute(0, 3, 1, 2).contiguous()
            out.append(f)
        return out

    def _maybe_synthesise_pyramid(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        """Give single-stride (ViT) backbones a coarse-to-fine pyramid."""
        if not self.is_synthetic_pyramid:
            return feats
        out = []
        n = len(feats)
        for i, f in enumerate(feats):
            factor = 2 ** (n - 1 - i)          # finest level upsampled the most
            if factor != 1:
                f = nn.functional.interpolate(f, scale_factor=factor,
                                              mode="bilinear", align_corners=False)
            out.append(f)
        return out

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        feats = self._to_nchw(list(self.backbone(x)))
        feats = self._maybe_synthesise_pyramid(feats)
        feats[-1] = self.bottleneck(feats[-1])
        return feats

    def describe(self) -> Dict[str, object]:
        n = sum(p.numel() for p in self.backbone.parameters())
        return {
            "key": self.key,
            "timm_name": self.timm_name,
            "family": self.spec.family if self.spec else "custom",
            "bin": self.spec.bin if self.spec else "custom",
            "encoder_params_m": round(n / 1e6, 3),
            "channels": self.channels,
            "reductions": self.reductions,
            "num_levels": self.num_levels,
            "synthetic_pyramid": self.is_synthetic_pyramid,
            "size_multiple": self.size_multiple,
            "padded_hw": list(self.padded_hw),
        }
