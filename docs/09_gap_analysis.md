# Gap analysis — audit of the study, and what was closed

An audit of the code and the write-up against the standard a reviewer would
apply. Findings are ordered by how much damage they do. Each says what was
wrong, what it invalidates, and whether it is now closed.

---

## G1 · The Eigen crop was wrong — **CLOSED**

**Severity: invalidates every external comparison in the study.**

`ablations/metrics.py::eigen_crop_mask` used row fractions
`0.3324324–0.91351351` and column fractions `0.0359477–0.96405229`. The
canonical Eigen crop (Eigen et al. 2014, and what BTS, AdaBins, GLPDepth,
LMDepth and *this repo's own `eval_nyu.py`* all use) is rows 45:471, cols
41:601 of the 480×640 frame.

| | rows | cols | frame kept |
|---|---|---|---|
| canonical | 45:471 | 41:601 | **77.7 %** |
| what we used | 159:438 | 23:616 | **53.9 %** |

The column fractions were Garg's; the row fractions correspond to no published
crop. The effect is a much more aggressive crop that discards the top third of
the image — ceilings and far structure, exactly where absolute error is
largest.

**Fixed**, and all six fully-trained checkpoints re-evaluated. The correction
is not cosmetic:

| | δ₁ old | δ₁ **new** | RMSE old | RMSE **new** | BF1 old | BF1 **new** |
|---|---|---|---|---|---|---|
| stage 1 | 0.8295 | 0.8274 | 0.4457 | **0.4972** | 0.0832 | 0.0792 |
| + FixRes | 0.8322 | 0.8275 | 0.4409 | **0.4949** | 0.0573 | 0.0541 |

δ₁ moved little (relative metric), **RMSE moved 12 %** (absolute metric, and
the discarded rows are the far ones).

**What this retracts.** The claim "best RMSE in the weight class" is withdrawn.
Corrected position against Bin A, at 480×640 with native-resolution GT:

| model | params | δ₁ | AbsRel | RMSE |
|---|---|---|---|---|
| FastDepth | 3.9 M | 0.771 | 0.135 | 0.580 |
| GuideDepth | 5.8 M | 0.823 | 0.138 | 0.501 |
| DaNet | 8.2 M | 0.829 | 0.140 | 0.487 |
| LMDepth | 2.9 M | **0.833** | **0.134** | **0.471** |
| **ours** | 3.85 M | 0.8275 ± 0.0033 | 0.1354 | 0.4949 |

We beat FastDepth and GuideDepth outright, tie DaNet on δ₁, and **lose to
LMDepth on both δ₁ and RMSE**. That is the honest standing.

**What this does *not* invalidate:** every arm in the study used the same
(wrong) crop, so all *internal* comparisons — the ablations — are unaffected.
Only absolute numbers and external comparisons were wrong.

---

## G2 · Evaluation resolution was non-standard — **CLOSED (as reporting)**

The standard protocol upsamples the *prediction* to the native 480×640 GT.
Our loader resizes the *GT down* to the training resolution, so the screening
(240×320) and confirmation (320×416) tiers evaluate against a downsampled GT.

Only the **FixRes 480×640** evaluation is protocol-correct, because there
`img_size` equals native GT resolution. That is the row that belongs in a
comparison table, and it is now the row reported.

Secondary consequence: **EBW and DBE are measured in pixels**, so the same
angular blur spans more pixels at higher resolution. Numbers from the 240×320,
320×416 and 480×640 suites are not directly comparable to each other. Within a
suite they are.

---

## G3 · The wrong unit of analysis for architecture claims — **CLOSED**

Every significance test used a **paired bootstrap over images**. That is
correct for comparing two fixed trained models, and wrong for an architecture
claim, where the question is "what happens if I train this again" and the
sampling unit is the *training run*.

`ablations/analyze.py` now provides `seed_level_test()` and
`variance_components()`. Re-testing suite G with the correct unit:

| arm | ΔBF1 | p (image test) | p (**seed test**) |
|---|---|---|---|
| `direct_nodog` | −0.0020 | **0.001** | **0.49** |
| `direct_gate` | +0.0002 | 1.00 | 0.49 |
| `direct_film_rgb` | +0.0006 | 0.43 | 0.49 |

The image test was over-confident by more than two orders of magnitude.

### Which suites could ever have answered their question

`variance_components()` on BF1, per suite:

| suite | arms | seeds | sd between arms | sd across seeds | min detectable effect | separable? |
|---|---|---|---|---|---|---|
| output_resolution | 12 | 2 | 0.00239 | 0.00054 | 0.00150 | **yes** |
| boundary_stack | 8 | 2 | 0.00431 | 0.00120 | 0.00336 | **yes** |
| losses_confirm_indoor | 17 | 3 | 0.00619 | 0.00178 | 0.00408 | **yes** |
| losses_weight_control | 12 | 2 | 0.00056 | 0.00020 | 0.00056 | borderline |
| domain | 3 | 2 | 0.00062 | 0.00039 | 0.00110 | **no** |
| dog_repair | 9 | 2 | 0.00104 | 0.00273 | 0.00765 | **no** (7.4× short) |
| backbones, dog_design, losses_powerset_{indoor,outdoor}, loss_ratio | 36/45/124/124/7 | **1** | — | — | — | **untestable** |

The four largest suites — 329 runs — ran a **single seed** and carry no
estimate of their own noise.

### But the power-set design rescues the loss study

A main effect in A1 is not an arm-vs-arm comparison; it is a contrast averaged
over ~55 matched subset pairs, which divides the noise by √55:

| term | effect (BF1) | se | \|effect\|/se |
|---|---|---|---|
| `si` | +0.00342 | 0.00019 | **17.8** |
| `log_grad` | −0.00093 | 0.00015 | **6.2** |
| `berhu` | +0.00032 | 0.00008 | 3.9 |
| `consistency` | −0.00041 | 0.00014 | 2.9 |
| `edge` | −0.00049 | 0.00017 | 2.9 |
| `vnl` | −0.00030 | 0.00013 | 2.2 |
| `log10` | +0.00002 | 0.00002 | 1.3 |

This predicts the replication pattern exactly. `si` (17.8σ) and `log_grad`
(6.2σ) replicated at 4× budget; `vnl` (2.2σ) flipped sign between domains;
`log10` (1.3σ) was null everywhere. **The power-set design was ~7× better
powered than the one-factor-at-a-time architecture suites** — which is the
methodological reason the loss conclusions survived and the architecture
conclusions did not.

---

## G4 · Outdoor training set was 2 % of what was available — **CLOSED (loader), OPEN (re-run)**

The vKITTI2 loader hard-coded `clone`/`Camera_0`: **950** frames of the
**42 520** the release provides (19 000 for the three training scenes). At a
matched 1500 steps that gave the outdoor arms **25.3 epochs** against the
indoor arms' 1.0, so A2's cross-domain *magnitude* comparison is confounded
with convergence. Loader fixed to 19 000; **A2 has not been re-run**.

## G5 · Subsampled training data — **CLOSED (config), OPEN (re-run)**

`train_limit` capped NYU at 24 000 of 45 596. Now `None` everywhere except
`smoke`. Suites A1–F were run on 53 % of NYU.

## G6 · The sharp-GT indoor cell was empty — **CLOSED**

D §2's claim rested on NYU (soft/indoor/real) vs vKITTI2 (sharp/outdoor/
rendered) — three simultaneous differences. Hypersim (sharp/indoor/rendered)
fills the empty cell; 60 scenes and 9 704 frames downloaded, loader added,
measured `ebw_gt` **2.26 px** against NYU's 3.47 px, so it is genuinely the
sharper source. Suite **H (`gt_sharpness`)** runs the three-way contrast.

One trap closed on the way: Hypersim stores **distance to the camera centre**,
not planar depth. Left unconverted it inflates depth by up to **23.3 %** at the
frame corners. The loader converts with the renderer's focal length (886.81 px
at 1024×768) and the conversion is verified — unchanged at the principal
point, smaller everywhere else, never larger.

---

## Still open

| gap | why it matters | cost |
|---|---|---|
| **≥5 seeds for architecture suites** | B, C, E, F, G cannot separate their arms; MDE is 3–7× the observed spread | ~2.5× the compute spent so far |
| **re-run A2 on 19 000-frame vKITTI2** | repairs the outdoor power-set confound | ~4 h |
| **re-run A1 on full NYU** | current result used 53 % of the data | ~4 h |
| **iBims-1** | the only benchmark with *annotated* depth boundaries; every DBE number here uses derived edges | registration |
| **resolution-matched baseline comparison** | baselines report at 240×320, we report at 480×640 | 1 training run |
| **run a baseline ourselves** | all competitor numbers are quoted, none reproduced | 1–2 days |

## What survives the audit

- The **metric panel and its calibration** — unaffected by G1 (ratio-based
  metrics do not depend on the crop region for their *definition*, and the
  calibration is GT-against-GT).
- The **loss conclusions** (A1, A2, confirmation tier), for the power reason
  above, with A2's magnitude claim caveated.
- **Boundary metrics transfer across domains, accuracy metrics do not** —
  computed within-domain, unaffected by the crop.
- **Soft GT teaches bleeding** — pending suite H, which tests it properly.

## What does not

- Every absolute NYU number published before G1 was fixed.
- The "best RMSE in the weight class" claim.
- Every architecture conclusion from B, C, E, F, G at the significance level
  originally reported.
