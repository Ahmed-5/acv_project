# Indoor and outdoor benchmarks: what to evaluate on, and why

NYU Depth V2 is fixed as the indoor anchor. This document selects everything
else, and states the selection criteria first so the choices can be argued
with rather than just listed.

## Selection criteria

A benchmark earns a place in this study if it satisfies all four:

1. **Established.** Used as a reported benchmark by multiple independent
   papers, with a *fixed, published* test split. A dataset that every paper
   re-splits differently cannot support cross-paper comparison.
2. **Ground truth good enough for the question being asked.** For accuracy,
   sparse LiDAR is fine. For *edge* metrics it is not: sparse GT has no
   samples at the discontinuity, and inpainted GT has smoothed it. Boundary
   claims need dense GT with sharp discontinuities.
3. **Obtainable.** Downloadable without a negotiated licence, so the results
   are reproducible by a reader. Datasets failing only this are listed as
   optional with instructions.
4. **Adds a dimension the others do not.** Another indoor Kinect dataset
   alongside NYU adds cost, not evidence.

## The selected suite

| # | Dataset | Domain | Role | GT | Size | Status |
|---|---|---|---|---|---|---|
| 1 | **NYU Depth V2** | indoor | train + in-domain test | Kinect, colourisation-inpainted | 47 584 train / 654 Eigen test | downloaded (33 GB) |
| 2 | **Virtual KITTI 2** | outdoor | train + in-domain test | rendered, dense, **exact** | 42 520 imgs (5 scenes × 10 variants × 2 cams); 19 000 in the train split | downloaded (15 GB) |
| 3 | **KITTI depth-prediction val selection** | outdoor | zero-shot real outdoor | LiDAR, sparse | 1 000 frames | downloaded (1.9 GB) |
| 4 | **DIODE (val)** | **both** | zero-shot cross-domain | FARO laser, dense, with validity mask | 325 indoor + 446 outdoor | downloaded (2.6 GB) |
| 5 | *iBims-1* | indoor | boundary reference | laser + **hand-annotated depth edges** | 100 | optional, registration required |
| 6 | *SUN RGB-D* | indoor | zero-shot indoor, 4 sensors | RGB-D | 10 335 | optional (6.4 GB) |
| 7 | *Hypersim* | indoor | perfect-GT indoor edges | rendered | ~77 k | optional, ~1.9 TB |

`bash scripts/download_datasets.sh --list` shows live status;
`ablations/datasets.py` implements 1–4 behind one interface.

### Why each one is in

**NYU Depth V2** — the indoor benchmark of record since 2012 and the split
every efficient-depth paper reports (FastDepth, GuideDepth, AdaBins, LMDepth).
Its Eigen 654-image test set is what makes this work comparable to the
literature. One caveat matters for this study and is measured, not assumed:
its depth maps are filled by Levin-style colourisation inpainting, which
rounds off depth discontinuities. `scripts/calibrate_edge_metrics.py` measures
NYU's own edge width at **3.5 px** (`ebw_gt` in
`docs/edge_metric_calibration.json`). That is why the indoor edge-bleeding
number the paper reports is `ebw_excess = ebw − ebw_gt`: the blur the *model*
adds on top of the blur the GT already has.

**Virtual KITTI 2** — the outdoor training set. Note on split size: the
release ships ten variants per scene (six photometric — clone, fog, morning,
overcast, rain, sunset — and four camera rotations) for two cameras. An early
version of this study used only `clone`/`Camera_0`, which is 950 training
frames and produced a 48x imbalance against NYU; the loader now defaults to all
variants and both cameras (19 000 frames) while holding dev/test to
`clone`/`Camera_0` so held-out splits are not inflated by photometric copies of
their own frames. Chosen over KITTI raw for a
reason specific to this paper: its ground truth is rendered, so depth
discontinuities are exact single-pixel steps and the edge metrics have their
full dynamic range. KITTI's LiDAR GT is ~5 % dense and has essentially no
samples *at* an occlusion boundary, which makes it structurally incapable of
supporting an edge-bleeding measurement. vKITTI2 is also self-contained
(15 GB) where a KITTI-raw training setup needs ~175 GB, and it is part of the
ZoeDepth zero-shot suite, so it is not an exotic choice.

**KITTI val_selection_cropped** — the reality check on vKITTI2. Real sensor,
real photometry, official 1 000-frame selection, self-contained (RGB and GT
ship together, no KITTI-raw dependency). Used for accuracy only; its sparsity
makes its boundary numbers uninformative and the runner reports them as such.

**DIODE** — the linchpin of the indoor/outdoor ablation, and the reason this
suite is better than the usual NYU-vs-KITTI pairing. DIODE captures indoor
*and* outdoor scenes with **the same FARO laser scanner and the same
protocol**, at high density, with an explicit per-pixel validity mask. Every
other indoor/outdoor comparison in the literature changes the sensor at the
same time as the scene (Kinect indoors, LiDAR outdoors), so a measured
"indoor/outdoor gap" is partly a sensor gap. On DIODE the sensor is held
fixed, so the gap is attributable to the scenes: depth range, the ratio of
planar to cluttered surface, sky, and the frequency of thin structures.

**iBims-1** (optional) — the only public benchmark with *manually annotated*
depth discontinuities, which is what its DBE metric was designed around. When
present, `ablations/metrics.py` uses those annotations directly via the
`gt_edges` argument instead of deriving edges from the GT depth map; when
absent, derived edges are used and the deviation is stated. Requires a free
registration, so it cannot be scripted; `download_datasets.sh ibims1` prints
the instructions and the expected directory layout.

### Why some well-known datasets are out

| Dataset | Reason |
|---|---|
| ScanNet | requires a signed terms-of-use agreement; adds another Kinect-class indoor set that NYU already covers |
| Matterport3D | signed agreement; panoramic capture geometry differs from the pinhole setting |
| DDAD | ~250 GB for one more LiDAR driving set that KITTI already represents |
| Cityscapes | login-walled; depth is stereo-derived, so its discontinuities carry stereo artefacts |
| Make3D | 534 images, laser GT at 55×305 — too coarse for boundary work, kept only as a historical reference |
| nuScenes / Waymo | very sparse LiDAR, primarily detection benchmarks |
| SYNS-Patches | the MDEC challenge set; dense LiDAR and edge metrics, but distributed through the challenge server rather than as a plain download |

## Evaluation protocol

| Setting | Indoor | Outdoor |
|---|---|---|
| depth range | 1e-3 – 10 m | 1e-3 – 80 m |
| crop | Eigen | Garg |
| alignment | per-image median | per-image median |
| resolution | 240×320 (screening), 320×416 (confirmatory) | same |

Alignment deserves a note. The supervised NYU/KITTI line reports metric
predictions without alignment; the affine-invariant line (MiDaS, Marigold,
MDEC) aligns with a 2-DoF least-squares fit in disparity space. This study
uses **per-image median scaling** throughout, which is the convention the
existing `train_nyu.py`/`eval_nyu.py` in this repo already follow, so the new
numbers stay comparable with the repo's history. `ablations/metrics.py`
implements all four modes (`none`, `median`, `lstsq_scale`,
`lstsq_scale_shift`) and the mode is recorded in every result file, so a
reviewer can see which was used and a future baseline can be evaluated under
its own convention.

Two further points, both enforced in code rather than by convention:

* **Depth and mask are resized with nearest-neighbour, never bilinear**
  (`ablations/datasets.py::_resize_pair`). Bilinear resizing interpolates
  across depth discontinuities and would manufacture exactly the edge bleeding
  this study measures — in the ground truth.
* **Rotation and blur augmentations are off by default**
  (`AugmentConfig.rotate_deg = 0`, `blur_p = 0`) for the same reason: both
  resample depth across edges and would confound the boundary metrics.

## Edge-metric availability by dataset

| Dataset | GT edge quality | Boundary metrics usable? |
|---|---|---|
| Virtual KITTI 2 | exact (rendered) | yes — reference case |
| iBims-1 | hand-annotated | yes — gold standard, when obtained |
| DIODE | dense laser, masked | yes, with the mask applied |
| NYU Depth V2 | inpainted, ~3.5 px soft | yes, but report `ebw_excess`, not `ebw` |
| KITTI selection | ~5 % sparse LiDAR | no — reported as unavailable |

## Sources

- NYU Depth V2 — Silberman et al., ECCV 2012; H5 split via [sayakpaul/nyu_depth_v2](https://huggingface.co/datasets/sayakpaul/nyu_depth_v2)
- Virtual KITTI 2 — Cabon et al., 2020; [Naver Labs Europe download](https://download.europe.naverlabs.com/virtual_kitti_2.0.3/)
- KITTI depth prediction — Uhrig et al., 3DV 2017; [avg-kitti S3](https://s3.eu-central-1.amazonaws.com/avg-kitti/data_depth_selection.zip)
- DIODE — Vasiljevic et al., 2019; [diode-dataset.org](http://diode-dataset.s3.amazonaws.com/val.tar.gz)
- iBims-1 — [Koch et al., ECCVW 2018](https://arxiv.org/abs/1805.01328); [access request](https://www.asg.ed.tum.de/lmf/ibims1/)
- SUN RGB-D — Song et al., CVPR 2015; [rgbd.cs.princeton.edu](https://rgbd.cs.princeton.edu/)
- Hypersim — Roberts et al., ICCV 2021; [apple/ml-hypersim](https://github.com/apple/ml-hypersim)
- ZoeDepth zero-shot suite (SUN RGB-D, iBims-1, DIODE Indoor, HyperSim / vKITTI2, DDAD, DIML Outdoor, DIODE Outdoor) — [Bhat et al., 2023](https://arxiv.org/pdf/2302.12288)
- MDEC edge-metric protocol on SYNS-Patches — [Spencer et al., CVPRW 2025](https://arxiv.org/pdf/2504.17787)
