"""Configurable DoGDepthNet used by every architecture ablation.

``models/dog_depth_net.py`` fixes the encoder, the DoG bank, how DoG features
enter the decoder, the number of decoder branches and the prediction head.
Each of those is a design decision the paper has to justify, so this module
re-expresses the same network with every decision exposed as a switch, and
with the reference configuration reproducing the shipped model exactly.

    net = build_model(ModelConfig())                      # == DoGDepthNet
    net = build_model(ModelConfig(backbone="swin_t"))     # encoder ablation
    net = build_model(ModelConfig(dog_enabled=False))     # the no-DoG control
    net = build_model(ModelConfig(dog_gate="add", dog_scales=5))

Switch inventory
----------------
encoder    backbone (21-entry zoo), bottleneck width
DoG bank   enabled, #scales, kernel size, learnable sigmas, sigma init,
           colour vs. grayscale input, per-channel vs. shared kernels
injection  how DoG features reach the decoder: attention gate / concat /
           additive projection / none
decoder    one branch or two, branch width
head       adaptive bins (AdaBins-lite) / direct sigmoid regression, #bins
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ablations.backbones import BACKBONE_ZOO, FlexibleEncoder

DEFAULT_SIGMAS: Tuple[Tuple[float, float], ...] = ((0.5, 1.0), (1.0, 2.0), (2.0, 4.0))


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class ModelConfig:
    # encoder
    backbone: str = "effb0ns"
    pretrained: bool = True
    bottleneck_ch: int = 128
    # DoG bank
    dog_enabled: bool = True
    dog_scales: int = 3
    dog_kernel_size: int = 9
    dog_learnable_sigma: bool = True
    dog_sigma_base: float = 0.5          # geometric ladder: base * 2^i / base * 2^(i+1)
    # rgb | gray  -- what the DoG bank is applied to.
    # ``feat`` applies the bank to the finest ENCODER feature map instead of
    # the image. A DoG on RGB responds to albedo: a poster on a flat wall
    # produces a strong band-pass response and zero depth discontinuity, so
    # the gate then modulates decoder features at texture edges, injecting
    # the wrong prior exactly where iBims-1's planarity criteria penalise it.
    # Encoder features are already partly semantic, so their band-pass
    # response should track geometry rather than paint.
    dog_input: str = "rgb"               # rgb | gray | feat
    dog_shared_kernel: bool = True       # one kernel per scale for all channels
    # injection
    dog_gate: str = "attention"          # attention | concat | add | none
    # decoder
    branches: int = 2                    # 1 or 2 parallel decoder branches
    branch_ch: int = 64
    # output resolution
    # The decoder stops at the finest encoder level (stride 2 for 5-level
    # convnets, stride 4 for 4-level ones), so the shipped model predicts
    # depth at half resolution and bilinearly upsamples it. That upsample is
    # a hard floor on how sharp a predicted discontinuity can be, whatever
    # the loss does -- which makes it a first-class factor in an
    # edge-bleeding study rather than an implementation detail.
    #   bilinear         predict at feature resolution, interpolate depth (shipped)
    #   feature_bilinear interpolate features first, predict at full resolution
    #   pixelshuffle     learned sub-pixel upsample of features, then predict
    #   convtranspose    learned transposed-conv upsample of features, then predict
    final_upsample: str = "bilinear"
    # head
    head: str = "adabins"                # adabins | direct
    n_bins: int = 64
    min_depth: float = 1e-3
    max_depth: float = 10.0
    # training resolution; only used to size input-size-sensitive encoders
    img_size: Tuple[int, int] = (320, 416)

    def sigma_pairs(self) -> List[Tuple[float, float]]:
        b = self.dog_sigma_base
        return [(b * (2 ** i), b * (2 ** (i + 1))) for i in range(self.dog_scales)]

    def tag(self) -> str:
        """Compact identifier for run directories."""
        bits = [self.backbone]
        if not self.dog_enabled:
            bits.append("nodog")
        else:
            bits.append(f"s{self.dog_scales}k{self.dog_kernel_size}")
            if not self.dog_learnable_sigma:
                bits.append("fixsig")
            if self.dog_input != "rgb":
                bits.append(self.dog_input)
            if self.dog_gate != "attention":
                bits.append(f"g-{self.dog_gate}")
        if self.branches != 2:
            bits.append(f"b{self.branches}")
        if self.branch_ch != 64:
            bits.append(f"c{self.branch_ch}")
        if self.head != "adabins":
            bits.append(self.head)
        elif self.n_bins != 64:
            bits.append(f"n{self.n_bins}")
        return "_".join(bits)


# ─────────────────────────────────────────────────────────────────────────────
# DoG bank
# ─────────────────────────────────────────────────────────────────────────────
class ConfigurableDoG(nn.Module):
    """Difference-of-Gaussians bank with every design choice exposed.

    Reduces to ``models/dog_module.py`` for the default config: 3 scales,
    9x9 kernels, learnable log-sigmas, applied to the RGB input.
    """

    def __init__(self, cfg: ModelConfig, feat_ch: Optional[int] = None):
        super().__init__()
        pairs = cfg.sigma_pairs()
        self.num_scales = len(pairs)
        self.kernel_size = cfg.dog_kernel_size
        self.mode = cfg.dog_input
        self.gray = cfg.dog_input == "gray"
        # In ``feat`` mode a 1x1 conv projects encoder features down to three
        # channels before the bank, so the DoG channel budget is identical to
        # RGB mode and the only thing that changes is *what the bank sees*.
        self.proj = (nn.Conv2d(feat_ch, 3, 1)
                     if cfg.dog_input == "feat" and feat_ch else None)
        self.in_ch = 1 if self.gray else 3

        log_s1 = torch.tensor([np.log(a) for a, _ in pairs], dtype=torch.float32)
        log_s2 = torch.tensor([np.log(b) for _, b in pairs], dtype=torch.float32)
        if cfg.dog_learnable_sigma:
            self.log_sigma1 = nn.Parameter(log_s1)
            self.log_sigma2 = nn.Parameter(log_s2)
        else:
            self.register_buffer("log_sigma1", log_s1)
            self.register_buffer("log_sigma2", log_s2)

        half = self.kernel_size // 2
        ax = torch.arange(-half, half + 1, dtype=torch.float32)
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        self.register_buffer("grid", xx ** 2 + yy ** 2)

        self.out_ch = self.num_scales * self.in_ch

    def _gaussian(self, sigma):
        k = torch.exp(-self.grid / (2 * sigma ** 2 + 1e-8))
        return k / (k.sum() + 1e-8)

    def _blur(self, x, sigma):
        c, k = x.shape[1], self.kernel_size
        kern = self._gaussian(sigma).unsqueeze(0).unsqueeze(0).expand(c, 1, k, k)
        return F.conv2d(x, kern, padding=k // 2, groups=c)

    def _prep(self, x):
        if self.proj is not None:
            x = self.proj(x)
        return x.mean(dim=1, keepdim=True) if self.gray else x

    def forward(self, x, return_split: bool = False):
        x = self._prep(x)
        s1, s2 = torch.exp(self.log_sigma1), torch.exp(self.log_sigma2)
        dogs = [self._blur(x, s1[i]) - self._blur(x, s2[i]) for i in range(self.num_scales)]
        if return_split:
            mid = self.num_scales // 2
            return torch.cat(dogs[:mid + 1], 1), torch.cat(dogs[mid:], 1)
        return torch.cat(dogs, 1)

    def split_channels(self) -> Tuple[int, int]:
        mid = self.num_scales // 2
        return (mid + 1) * self.in_ch, (self.num_scales - mid) * self.in_ch

    def boundary_map(self, x):
        d = self.forward(x)
        b = d.abs().mean(dim=1, keepdim=True)
        B = b.shape[0]
        f = b.view(B, -1)
        lo = f.min(1)[0].view(B, 1, 1, 1)
        hi = f.max(1)[0].view(B, 1, 1, 1)
        return (b - lo) / (hi - lo + 1e-8)

    def get_learned_sigmas(self):
        s1 = torch.exp(self.log_sigma1).detach().cpu().tolist()
        s2 = torch.exp(self.log_sigma2).detach().cpu().tolist()
        return [(round(a, 4), round(b, 4)) for a, b in zip(s1, s2)]


# ─────────────────────────────────────────────────────────────────────────────
# Decoder
# ─────────────────────────────────────────────────────────────────────────────
class DSConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class DoGInjection(nn.Module):
    """How DoG features modulate an encoder skip connection.

    ``attention``  feat * sigmoid(conv([feat, dog]))      -- the shipped design
    ``concat``     [feat, conv(dog)]                      -- no gating, more channels
    ``add``        feat + conv(dog)                       -- no gating, same channels
    ``none``       feat                                   -- DoG never reaches the decoder
    ``film``       feat * (1 + gamma(dog)) + beta(dog)    -- affine modulation

    ``film`` exists because the ablation identified the *injection*, not the
    DoG bank, as the thing that hurts: `dog_gate=none` significantly beat
    `dog_gate=attention` on every boundary metric, while the bank's
    hyperparameters (scale count, kernel size, sigma init) changed nothing.

    The likely reason is that a sigmoid gate can only ever *attenuate* --
    its multiplier lies in (0, 1), so the operation can remove information
    from a skip connection but never add or amplify it. At a depth
    discontinuity the useful thing to do is inject high-frequency detail,
    which the gate cannot express. Feature-wise linear modulation (Perez et
    al., FiLM, AAAI 2018; spatial variant in Park et al., SPADE, CVPR 2019)
    predicts a per-pixel scale *and* shift, so it can amplify, attenuate or
    add. Same order of parameters, strictly larger function class, and the
    residual parameterisation (1 + gamma) starts it at the identity so an
    untrained gate is a no-op rather than a half-strength mask.
    """

    def __init__(self, feat_ch: int, dog_ch: int, mode: str, proj_ch: int = 16):
        super().__init__()
        self.mode = mode
        if mode == "attention":
            self.op = nn.Sequential(nn.Conv2d(feat_ch + dog_ch, feat_ch, 1), nn.Sigmoid())
            self.out_ch = feat_ch
        elif mode == "film":
            # Two heads off a shared projection: scale and shift.
            hidden = max(8, dog_ch * 2)
            self.shared = nn.Sequential(
                nn.Conv2d(feat_ch + dog_ch, hidden, 1), nn.ReLU6(inplace=True))
            self.gamma = nn.Conv2d(hidden, feat_ch, 1)
            self.beta = nn.Conv2d(hidden, feat_ch, 1)
            # start at identity: gamma=0 -> (1+gamma)=1, beta=0
            nn.init.zeros_(self.gamma.weight); nn.init.zeros_(self.gamma.bias)
            nn.init.zeros_(self.beta.weight); nn.init.zeros_(self.beta.bias)
            self.out_ch = feat_ch
        elif mode == "concat":
            self.op = nn.Conv2d(dog_ch, proj_ch, 1)
            self.out_ch = feat_ch + proj_ch
        elif mode == "add":
            self.op = nn.Conv2d(dog_ch, feat_ch, 1)
            self.out_ch = feat_ch
        elif mode == "none":
            self.op = None
            self.out_ch = feat_ch
        else:
            raise ValueError(f"unknown dog_gate {mode!r}")

    def forward(self, feat, dog):
        if self.mode == "none" or dog is None:
            return feat
        d = F.interpolate(dog, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        if self.mode == "attention":
            return feat * self.op(torch.cat([feat, d], 1))
        if self.mode == "film":
            h = self.shared(torch.cat([feat, d], 1))
            return feat * (1.0 + self.gamma(h)) + self.beta(h)
        if self.mode == "concat":
            return torch.cat([feat, self.op(d)], 1)
        return feat + self.op(d)


class FlexibleDecoderBranch(nn.Module):
    """U-Net style decoder over an arbitrary encoder pyramid.

    ``skip_chs`` is given coarse-to-fine. Coarse levels see the coarse DoG
    stack and fine levels the fine one, matching the original two-band split;
    with an odd number of levels the split point is the midpoint.
    """

    def __init__(self,
                 skip_chs: Sequence[int],
                 dog_fine_ch: int,
                 dog_coarse_ch: int,
                 out_ch: int = 64,
                 gate: str = "attention"):
        super().__init__()
        self.n = len(skip_chs)
        n_coarse = max(1, self.n // 2)
        self.dog_is_coarse = [i < n_coarse for i in range(self.n)]
        dog_chs = [dog_coarse_ch if c else dog_fine_ch for c in self.dog_is_coarse]

        self.gates = nn.ModuleList([
            DoGInjection(skip_chs[i], dog_chs[i], gate) for i in range(self.n)
        ])
        gated_chs = [g.out_ch for g in self.gates]
        in_chs = [gated_chs[0]] + [c + out_ch for c in gated_chs[1:]]
        self.convs = nn.ModuleList([
            nn.Sequential(DSConvBlock(c, out_ch), DSConvBlock(out_ch, out_ch))
            for c in in_chs
        ])

    def forward(self, feats_coarse_to_fine, dog_fine, dog_coarse):
        dogs = [dog_coarse if c else dog_fine for c in self.dog_is_coarse]
        x = self.convs[0](self.gates[0](feats_coarse_to_fine[0], dogs[0]))
        for i in range(1, self.n):
            enc = feats_coarse_to_fine[i]
            x = F.interpolate(x, size=enc.shape[-2:], mode="bilinear", align_corners=False)
            x = self.convs[i](torch.cat([x, self.gates[i](enc, dogs[i])], 1))
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Heads
# ─────────────────────────────────────────────────────────────────────────────
class AdaBinsLiteHead(nn.Module):
    """Per-pixel softmax over adaptive bin centres (unchanged from the model)."""

    def __init__(self, in_ch, n_bins=64, min_depth=1e-3, max_depth=10.0):
        super().__init__()
        self.n_bins, self.min_depth, self.max_depth = n_bins, min_depth, max_depth
        self.bin_logits = nn.Conv2d(in_ch, n_bins, 1)
        self.center_mlp = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(in_ch, in_ch), nn.ReLU6(inplace=True), nn.Linear(in_ch, n_bins),
        )

    def forward(self, x):
        p = torch.softmax(self.bin_logits(x), dim=1)
        w = torch.softmax(self.center_mlp(x), dim=1) * (self.max_depth - self.min_depth)
        edges = torch.cumsum(w, dim=1)
        centers = (self.min_depth + edges - w / 2.0).unsqueeze(-1).unsqueeze(-1)
        return (p * centers).sum(dim=1, keepdim=True)


class DirectHead(nn.Module):
    """Plain sigmoid regression into [min_depth, max_depth] -- the bin-free control."""

    def __init__(self, in_ch, min_depth=1e-3, max_depth=10.0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, 1, 3, padding=1)
        self.min_depth, self.max_depth = min_depth, max_depth

    def forward(self, x):
        return self.min_depth + torch.sigmoid(self.conv(x)) * (self.max_depth - self.min_depth)


# ─────────────────────────────────────────────────────────────────────────────
# Network
# ─────────────────────────────────────────────────────────────────────────────
class FlexibleDoGDepthNet(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = FlexibleEncoder(cfg.backbone, pretrained=cfg.pretrained,
                                       bottleneck_ch=cfg.bottleneck_ch,
                                       img_size=cfg.img_size)
        self.size_multiple = self.encoder.size_multiple

        if cfg.dog_enabled:
            self.dog = ConfigurableDoG(
                cfg, feat_ch=self.encoder.out_channels[0]
                if cfg.dog_input == "feat" else None)
            fine_ch, coarse_ch = self.dog.split_channels()
            gate = cfg.dog_gate
        else:
            self.dog = None
            fine_ch = coarse_ch = 0
            gate = "none"

        skip_chs = list(reversed(self.encoder.out_channels))     # coarse -> fine
        self.branch_names = ["coarse_dec", "fine_dec"][:max(1, min(2, cfg.branches))]
        for nm in self.branch_names:
            setattr(self, nm, FlexibleDecoderBranch(
                skip_chs, fine_ch, coarse_ch, cfg.branch_ch, gate))

        n_br = len(self.branch_names)
        fuse_in = cfg.branch_ch * n_br
        self.fusion = nn.Sequential(
            nn.Conv2d(fuse_in, cfg.branch_ch, 1, bias=False),
            nn.BatchNorm2d(cfg.branch_ch),
            nn.ReLU6(inplace=True),
            nn.Conv2d(cfg.branch_ch, cfg.branch_ch, 3, padding=1,
                      groups=cfg.branch_ch, bias=False),
            nn.Conv2d(cfg.branch_ch, cfg.branch_ch // 2, 1, bias=False),
            nn.BatchNorm2d(cfg.branch_ch // 2),
            nn.ReLU6(inplace=True),
        )
        head_in = cfg.branch_ch // 2
        # Learned upsamplers need the stride between the finest decoder level
        # and the input, which the encoder reports.
        self.out_scale = int(self.encoder.reductions[0]) if self.encoder.reductions else 1
        self.upsampler = None
        if cfg.final_upsample == "pixelshuffle" and self.out_scale > 1:
            r = self.out_scale
            self.upsampler = nn.Sequential(
                nn.Conv2d(head_in, head_in * r * r, 3, padding=1, bias=False),
                nn.PixelShuffle(r),
                nn.BatchNorm2d(head_in),
                nn.ReLU6(inplace=True),
            )
        elif cfg.final_upsample == "convtranspose" and self.out_scale > 1:
            r = self.out_scale
            self.upsampler = nn.Sequential(
                nn.ConvTranspose2d(head_in, head_in, kernel_size=2 * r,
                                   stride=r, padding=r // 2, bias=False),
                nn.BatchNorm2d(head_in),
                nn.ReLU6(inplace=True),
            )
        elif cfg.final_upsample not in ("bilinear", "feature_bilinear",
                                        "pixelshuffle", "convtranspose"):
            raise ValueError(f"unknown final_upsample {cfg.final_upsample!r}")

        if cfg.head == "adabins":
            self.head = AdaBinsLiteHead(head_in, cfg.n_bins, cfg.min_depth, cfg.max_depth)
        elif cfg.head == "direct":
            self.head = DirectHead(head_in, cfg.min_depth, cfg.max_depth)
        else:
            raise ValueError(f"unknown head {cfg.head!r}")

    # -- forward ------------------------------------------------------------
    def _pad_to_multiple(self, x):
        """Replicate-pad so size-constrained encoders (Swin, ViT) accept x.

        Every backbone is therefore fed the *same* source image at the same
        resolution; only the trailing few pixels differ. Padding is undone on
        the output, so predictions are always the caller's resolution and the
        comparison across encoders stays like-for-like.
        """
        m = self.size_multiple
        h, w = x.shape[-2:]
        ph, pw = (-h) % m, (-w) % m
        if ph == 0 and pw == 0:
            return x, (0, 0)
        return F.pad(x, (0, pw, 0, ph), mode="replicate"), (ph, pw)

    def forward(self, x):
        out_hw = x.shape[-2:]
        x, _pad = self._pad_to_multiple(x)

        feats = self.encoder(x)
        # ``feat`` mode needs the encoder to run first, so the bank is applied
        # to feats[0] (the finest level) rather than to the image.
        dog_src = feats[0] if (self.dog is not None
                               and self.cfg.dog_input == "feat") else x

        if self.dog is not None:
            dog_fine, dog_coarse = self.dog(dog_src, return_split=True)
            # Cache for boundary_map(): the training loop asks for the
            # boundary separately, and in feat mode recomputing it would mean
            # a second full encoder pass.
            self._cached_boundary = (x.shape, self.dog.boundary_map(dog_src).detach())
        else:
            dog_fine = dog_coarse = None
        coarse_to_fine = list(reversed(feats))
        outs = [getattr(self, nm)(coarse_to_fine, dog_fine, dog_coarse)
                for nm in self.branch_names]
        fused = self.fusion(torch.cat(outs, 1) if len(outs) > 1 else outs[0])

        # Raise the *features* to full resolution before predicting, when
        # asked; otherwise depth is predicted low-res and interpolated, which
        # is what caps boundary sharpness in the shipped configuration.
        mode = self.cfg.final_upsample
        if mode == "feature_bilinear" and fused.shape[-2:] != tuple(out_hw):
            fused = F.interpolate(fused, size=tuple(out_hw), mode="bilinear",
                                  align_corners=False)
        elif self.upsampler is not None:
            fused = self.upsampler(fused)
            if fused.shape[-2:] != tuple(out_hw):
                fused = F.interpolate(fused, size=tuple(out_hw), mode="bilinear",
                                      align_corners=False)

        depth = self.head(fused)
        if depth.shape[-2:] != tuple(out_hw):
            depth = F.interpolate(depth, size=tuple(out_hw),
                                  mode="bilinear", align_corners=False)
        return depth

    # -- helpers used by the trainer / metrics ------------------------------
    def boundary_map(self, x):
        """Normalised DoG boundary response.

        Without a DoG bank the consistency loss still needs a boundary prior;
        we fall back to a fixed Sobel magnitude on the image so that the
        no-DoG control differs from the full model only in the DoG bank, not
        in whether the loss is computable.
        """
        if self.dog is not None:
            if self.cfg.dog_input == "feat":
                cached = getattr(self, "_cached_boundary", None)
                xp, _ = self._pad_to_multiple(x)
                if cached is not None and cached[0] == xp.shape:
                    b = cached[1]
                    return (b if b.shape[-2:] == x.shape[-2:] else
                            F.interpolate(b, size=x.shape[-2:], mode="bilinear",
                                          align_corners=False))
                feats = self.encoder(xp)
                b = self.dog.boundary_map(feats[0])
                return F.interpolate(b, size=x.shape[-2:], mode="bilinear",
                                     align_corners=False)
            return self.dog.boundary_map(x)
        g = x.mean(1, keepdim=True)
        gx = F.pad(g[..., :, 1:] - g[..., :, :-1], (0, 1, 0, 0))
        gy = F.pad(g[..., 1:, :] - g[..., :-1, :], (0, 0, 0, 1))
        b = (gx ** 2 + gy ** 2).sqrt()
        B = b.shape[0]
        f = b.view(B, -1)
        lo, hi = f.min(1)[0].view(B, 1, 1, 1), f.max(1)[0].view(B, 1, 1, 1)
        return (b - lo) / (hi - lo + 1e-8)

    def get_learned_sigmas(self):
        return self.dog.get_learned_sigmas() if self.dog is not None else []

    def param_counts(self):
        def n(m):
            return sum(p.numel() for p in m.parameters()) if m is not None else 0
        total = n(self)
        enc = n(self.encoder)
        dec = sum(n(getattr(self, nm)) for nm in self.branch_names)
        return {
            "total_m": round(total / 1e6, 3),
            "encoder_m": round(enc / 1e6, 3),
            "decoder_m": round(dec / 1e6, 3),
            "head_m": round(n(self.head) / 1e6, 3),
            "dog_params": n(self.dog),
        }

    def count_params(self):
        return f"{sum(p.numel() for p in self.parameters()) / 1e6:.2f}M"


def build_model(cfg: ModelConfig) -> FlexibleDoGDepthNet:
    return FlexibleDoGDepthNet(cfg)


@torch.no_grad()
def profile_model(cfg: ModelConfig, hw=(320, 416), device="cpu", warmup=2, iters=10):
    """Params + a wall-clock forward timing, for the accuracy/cost tables."""
    import time
    net = build_model(cfg).to(device).eval()
    x = torch.randn(1, 3, *hw, device=device)
    for _ in range(warmup):
        net(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        net(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    info = net.param_counts()
    info.update({"latency_ms": round(dt * 1000, 2), "fps": round(1.0 / dt, 1),
                 "input_hw": list(hw), "device": device})
    info.update(net.encoder.describe())
    return info
