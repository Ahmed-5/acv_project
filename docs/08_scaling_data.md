# Scaling up the training data

Two things prompted this document: a decision to stop subsampling, and the
question of which larger datasets the field actually trains on.

---

## 1. Subsampling is gone

Every suite now trains on the **entire** training split. Previously
`train_limit` capped NYU at 24 000 of its 45 596 frames (53 %) and the engine
default was 8 000. That is not what published results do, and it made the
step-vs-epoch accounting misleading.

| dataset | before | now |
|---|---|---|
| NYU train | 24 000 (of 45 596) | **45 596** |
| vKITTI2 train | 950 (of 19 000 available) | **19 000** |

`train_limit` still exists but defaults to `None`; any suite that sets it is
marked as not comparable with the literature. `smoke.yaml` is the only suite
that still caps it, deliberately.

**This means the completed screening suites (A1–F) were run on 53 % of NYU.**
Their conclusions are already caveated as screening tier; this is one more
reason the confirmation tier is the citable one. The full training run in
progress uses all 45 596.

## 2. What the field actually trains on

### The foundation-model recipe

Depth Anything V2 is the clearest reference point. Its teacher is trained on
**~595 K purely synthetic images** — Hypersim, Virtual KITTI 2, BlendedMVS,
IRS and TartanAir — chosen because synthetic ground truth is exact. That
teacher then pseudo-labels **62 M unlabelled real images** (ImageNet, LSUN,
BDD100K, Open Images, …) to train the students.

The relevant lesson for this project is not the 62 M. It is that the
**supervised stage is synthetic**, for exactly the reason suite D measured:
real depth sensors do not produce sharp discontinuities, and a model cannot
learn what its targets do not contain.

### Datasets by scale

**Indoor**

| dataset | images | GT | licence | notes |
|---|---|---|---|---|
| NYU Depth V2 | 47 584 | Kinect, inpainted | open | our anchor; 3.5 px-soft edges |
| SUN RGB-D | 10 335 | 4 RGB-D sensors | open | zero-shot indoor |
| **Hypersim** | **77 400** (461 scenes) | **rendered, exact** | open (CC BY-SA) | 1024×768; per-scene zips ~2 GB |
| Matterport3D | 194 400 | RGB-D, 90 buildings | signed agreement | panoramic capture |
| InteriorNet | 20 000 scenes × 20 views | rendered | registration | mega-scale synthetic |
| ScanNet | 2.5 M frames, 1513 scenes | RGB-D | signed agreement | 1296×968 |
| ScanNet++ | 280 K DSLR + 3.7 M iPhone | laser + RGB-D | signed agreement | high fidelity |
| Taskonomy | 4.5 M, 500+ buildings | mesh-rendered | open | largest open indoor |

**Outdoor**

| dataset | images | GT | licence | notes |
|---|---|---|---|---|
| Virtual KITTI 2 | 42 520 | rendered, exact | open | ours; 19 000 in train split |
| KITTI (Eigen) | ~23 K train | LiDAR, ~5 % dense | open | the benchmark of record |
| DIODE train | 8 574 | FARO laser, dense | open | same sensor as our DIODE val |
| **DDAD** | **75 900** train (6 cams) | LiDAR, dense | open (MIT) | 256 GB single tar |
| DrivingStereo | 180 K | stereo | open | |
| nuScenes | 1.4 M | LiDAR | registration | |
| TartanAir | >1 M frames | rendered, exact | open | 3 TB; mixed indoor/outdoor |

All four marked **open** above were probed and are directly downloadable here:
Hypersim (2.09 GB/scene), DDAD (256 GB), DIODE train (81 GB), SUN RGB-D
(6.4 GB). Disk available: 3.3 TB.

## 3. The one that matters most for *this* study — and a confound it fixes

Suite D concluded that **soft ground truth teaches a model to bleed**: a
vKITTI2-trained model produced boundaries on NYU 7.5× sharper than an
NYU-trained model. But look at what was actually compared:

| | soft GT | sharp GT |
|---|---|---|
| **indoor** | NYU ✓ | **— missing —** |
| **outdoor** | (KITTI: sparse, unusable for edges) | vKITTI2 ✓ |

NYU and vKITTI2 differ in **both** ground-truth sharpness *and* domain *and*
real-vs-synthetic. The conclusion "sharp GT teaches sharp edges" is therefore
confounded with "outdoor scenes teach sharp edges" and with
"synthetic renders teach sharp edges".

**Hypersim fills the empty cell**: 77 400 photorealistic *indoor* images with
*rendered, exact* depth. Training on Hypersim and testing on NYU isolates
ground-truth sharpness from domain — if the 7.5× boundary gain reappears
indoors, the claim is about GT quality; if it does not, it was about domain.

That is the single highest-value dataset addition available, it needs no
licence agreement, and a useful subset is ~50–100 GB rather than the full
~950 GB.

Two implementation notes for whoever wires it up:

* Hypersim stores **distance from the camera centre**, not planar depth. It
  must be converted with the focal length before use, or every metric will be
  wrong toward the image edges — a well-known trap with this dataset.
* Its per-scene zips bundle several render passes; only
  `*_final_preview` (tonemapped RGB) and `*_geometry_hdf5` (depth) are needed,
  which is what keeps a useful subset to ~100 GB.

## 4. Recommended order

| priority | action | cost | what it buys |
|---|---|---|---|
| 1 | **Hypersim subset** (~60 scenes) | ~120 GB | resolves the D §2 confound; sharp indoor GT |
| 2 | **DIODE train** | 81 GB | real dense laser, both domains, same sensor as our test set |
| 3 | re-run A2 on the corrected 19 000-frame vKITTI2 split | ~4 h GPU | repairs the outdoor power-set confound |
| 4 | **DDAD** | 256 GB | real outdoor at scale; D §1 showed vKITTI2 does not stand in for outdoor |
| 5 | Taskonomy / ScanNet | TB-scale | only if the project moves toward foundation-scale pretraining |

Priorities 1–3 are what a reviewer would ask for. Priorities 4–5 are a
different paper.
