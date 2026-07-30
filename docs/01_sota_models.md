# Monocular depth estimation: the model landscape, smallest to largest

Purpose: place DoGDepthNet (**3.85 M** parameters, measured — see
`docs/backbone_zoo.json`) on the map, and pick the comparison points the paper
has to beat or cite.

Two things are deliberately kept apart throughout:

* **Regime.** *Metric* models predict depth in metres; *affine-invariant* /
  *relative* models predict depth up to an unknown scale and shift and are
  evaluated after alignment. Numbers from the two regimes are not comparable,
  and a table that mixes them silently is wrong. DoGDepthNet is metric
  (bounded-bin head), but is evaluated median-aligned, which is the convention
  for the NYU/KITTI supervised line.
* **Supervision budget.** A 3.9 M model trained on 47 k NYU frames and a 1.3 B
  model trained on 62 M images are not competitors. The relevant baseline for
  this project is the *efficient supervised* bin.

---

## 1. Size bins

Parameter counts below are as reported by the source cited on the row.
Anything marked (measured) was counted locally by `scripts/verify_backbones.py`.

### Bin A — pico / embedded (< 5 M)

The bin DoGDepthNet competes in. Every number here is NYU Depth V2 at low
resolution (240×320 or 224×224 class), δ₁ ↑ / REL ↓ / RMSE ↓.

| Model | Year | Arch | Params | FLOPs | δ₁ | REL | RMSE |
|---|---|---|---|---|---|---|---|
| FastDepth | 2019 | MobileNet + NNConv5 | 3.9 M | 0.75 G | 0.771 | 0.135 | 0.580 |
| JointDepth | — | CNN | 3.0 M | 1.38 G | 0.778 | 0.142 | 0.591 |
| TuMDE | — | CNN | 4.6 M | 0.95 G | 0.772 | 0.162 | 0.536 |
| GuideDepth-S | 2022 | CNN, guided decoding | 5.7 M | 1.52 G | 0.812 | 0.144 | 0.514 |
| LMDepth | 2025 | Mamba SSM | **2.9 M** | **0.72 G** | **0.833** | **0.134** | **0.471** |
| **DoGDepthNet (this repo)** | — | EffNet-B0 + DoG + AdaBins-lite | **3.85 M** (measured) | — | see `docs/05_results.md` | | |

Source for the first five rows: LMDepth, Table 1 (arXiv 2505.00980).

Reading: the pico bin has been essentially flat at δ₁ ≈ 0.77–0.83 for six
years. Gains come from decoder design and, most recently, from replacing
attention with a state-space mixer, not from scale. This is the bin where an
architectural prior such as a learnable DoG bank can plausibly matter, which
is the premise the ablations have to test.

### Bin B — efficient / mid (5 – 30 M)

| Model | Year | Arch | Params | Notes |
|---|---|---|---|---|
| GuideDepth | 2022 | CNN, guided decoding | 5.8 M | δ₁ 0.823, REL 0.138 |
| DaNet | — | transformer | 8.2 M | δ₁ 0.829, REL 0.140 |
| Lite-Mono | 2023 | CNN+transformer hybrid | ~3.1 M | self-supervised, KITTI |
| Token-Sharing Transformer | 2023 | ViT variant | — | lightweight dense prediction |
| DepthAnything V2-Small | 2024 | DINOv2 ViT-S + DPT | 24.8 M | affine-invariant |

### Bin C — standard supervised (30 – 120 M)

The classical NYU/KITTI leaderboard line — the models a supervised depth paper
is normally asked to compare against.

| Model | Year | Encoder | Params |
|---|---|---|---|
| BTS | 2019 | DenseNet-161 / ResNet | ~47 M |
| AdaBins | 2021 | EfficientNet-B5 + mViT | 78 M (28 M enc + 44 M dec + 5.8 M bins) |
| GLPDepth | 2022 | MiT (SegFormer) | ~62 M |
| DepthAnything V2-Base | 2024 | DINOv2 ViT-B + DPT | 97.5 M |

AdaBins matters specifically here: DoGDepthNet's head is an "AdaBins-lite",
and the bin-count ablation (`suites/dog_design.yaml`, factor C9) is what
justifies keeping it at 3.85 M rather than 78 M.

### Bin D — large supervised (120 – 400 M)

| Model | Year | Encoder | Params |
|---|---|---|---|
| iDisc | 2023 | Swin-L | 209 M |
| NeWCRFs | 2022 | Swin-L | 270 M |
| BinsFormer | 2022 | Swin-L | ~250 M |
| DPT-Large | 2021 | ViT-L | 343 M |
| ZoeDepth | 2023 | BEiT-L (MiDaS) + metric bins | ~345 M |
| DepthAnything V2-Large | 2024 | DINOv2 ViT-L + DPT | 335.3 M |

### Bin E — foundation scale (> 400 M)

| Model | Year | Arch | Params | Regime |
|---|---|---|---|---|
| Depth Pro | 2024 (ICLR'25) | multi-scale ViT, shared DINOv2 | 504 M | metric, 2.25 MP in 0.3 s (V100) |
| Metric3D v2 | 2024 | DINOv2-reg ViT-S/L/g + DPT | up to ViT-g | metric + normals |
| UniDepth / V2 | 2024/25 | ViT-S/B/L, self-promptable camera | — | metric, predicts intrinsics |
| Marigold | 2024 | Stable-Diffusion UNet | ~1 B | affine-invariant, diffusion |
| DA3-Small / Base / Large / Giant | Nov 2025 | DINO ViT, depth-ray head | 0.08 / 0.12 / 0.35 / 1.15 B | any-view; Apache-2.0 for S/B |
| DA3Nested-Giant-Large | 2026 | — | 1.40 B | CC BY-NC-4.0 |

Depth Pro is the direct methodological ancestor of this project's boundary
metrics: it introduced the ratio-based occluding-contour F1 used in
`ablations/metrics.py`, precisely because standard depth metrics do not
register edge quality.

---

## 2. What the reference numbers say

Reported zero-shot AbsRel (lower is better), NYU / KITTI, from the
monocular-metric-depth survey (arXiv 2501.11841, Table 2):

| Model | NYU AbsRel | KITTI AbsRel |
|---|---|---|
| Metric3D v2 (2024) | 4.5 | **3.9** |
| Depth Anything (2024) | **4.3** | 7.6 |
| Depth Anything V2 (2024) | 4.4 | 7.4 |
| UniDepth (2024) | 5.78 | 4.2 |
| ZoeDepth (2023) | 7.7 | 5.7 |
| Metric3D (2023) | 8.3 | 5.8 |
| ZeroDepth (2023) | 8.4 | 10.5 |

These are *zero-shot* numbers from models trained on tens of millions of
images. They set the ceiling of the field, not a target for a 3.85 M model
trained on NYU alone, and the paper should say so explicitly rather than
placing DoGDepthNet in the same table.

---

## 3. Consequences for this study

1. **Comparison set.** The honest peer group is Bin A: FastDepth, GuideDepth,
   LMDepth. `eval_fastdepth_nyu.py` already exists in this repo for the
   FastDepth side; LMDepth and GuideDepth numbers are quotable from their
   papers at matching resolution (240×320), which is why the ablation
   screening protocol also runs at 240×320.

2. **Backbone ablation reach.** The encoder zoo spans 0.93 M (MobileNetV3-S)
   to 87.6 M (ConvNeXt-B) and includes the DINOv2 ViT-S/B encoders that the
   foundation models are built on. That lets the paper answer "how much of the
   remaining gap is the encoder?" without training a foundation model.

3. **Why edge metrics, not just δ₁.** Every model in Bins C–E is within a few
   points of δ₁ on NYU, and the calibration in
   `docs/edge_metric_calibration.json` shows δ₁ barely moves (1.000 → 0.993)
   under a blur that destroys boundary F1 (1.000 → 0.024). Accuracy metrics
   have saturated as a way of distinguishing depth models; boundary metrics
   have not. That is the case for the edge-bleeding panel in this study.

4. **Regimes must not be mixed.** DA3, Marigold and Depth Anything are
   affine-invariant; the alignment mode in `ablations/metrics.py`
   (`lstsq_scale_shift`) exists so that if such a model is ever added as a
   baseline it is evaluated under its own protocol rather than median-scaled.

---

## Sources

- [LMDepth: Lightweight Mamba-based Monocular Depth Estimation](https://arxiv.org/html/2505.00980v1) — Bin A table
- [FastDepth](https://ar5iv.labs.arxiv.org/html/1903.03273) / [project page](https://fastdepth.mit.edu/)
- [Lightweight Monocular Depth Estimation through Guided Decoding (GuideDepth)](https://arxiv.org/pdf/2203.04206)
- [AdaBins](https://arxiv.org/abs/2011.14141) · [official code](https://github.com/shariqfarooq123/AdaBins)
- [iDisc](https://github.com/SysCV/idisc)
- [Depth Anything V2](https://depth-anything-v2.github.io/) · [paper](https://arxiv.org/html/2406.09414v1)
- [ZoeDepth](https://arxiv.org/pdf/2302.12288)
- [Metric3D v2](https://arxiv.org/html/2404.15506v4) · [code](https://github.com/YvanYin/Metric3D)
- [UniDepthV2](https://arxiv.org/pdf/2502.20110) · [code](https://github.com/lpiccinelli-eth/unidepth)
- [Depth Pro](https://arxiv.org/html/2410.02073v1) · [Apple ML research page](https://machinelearning.apple.com/research/depth-pro)
- [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)
- [Survey on Monocular Metric Depth Estimation](https://arxiv.org/html/2501.11841v4) — zero-shot AbsRel table
- [The Fourth Monocular Depth Estimation Challenge](https://arxiv.org/pdf/2504.17787)
