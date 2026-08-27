# What an A* paper needs from here

Written after the audit ([09_gap_analysis.md](09_gap_analysis.md)) and the
metric-redundancy analysis. It states where the research actually stands after
six retractions, what the paper should now be, and what is still missing.

---

## 1. Where the research actually stands

**Survives, and is well-evidenced:**

| finding | evidence |
|---|---|
| Accuracy metrics are blind to boundary quality | ρ(BF1, δ₁) = **0.32** over 455 runs; δ₁ moves 1.000→0.993 under a blur that takes BF1 1.000→0.024 |
| Loss terms meant to sharpen edges make edges worse | matched-pair main effects, `si` 17.8σ / `log_grad` 6.2σ; replicated at 4× budget on the official test split |
| Boundary properties transfer across domains; accuracy does not | ρ = 0.74–0.97 vs 0.04–0.34, over 114 matched subsets and two domain pairs |
| Screening-budget architecture ablations *invert* | three contrasts sign-flip between 1.5 k and 6 k steps; variance components show MDE 3–7× the observed spread |
| The power-set design is ~7× better powered than one-factor-at-a-time | se = σ/√55 vs σ; explains exactly which findings replicated |
| GT sharpness improves boundaries | **1.44×**, measured with domain held fixed (Hypersim vs NYU) |
| A fully-trained 3.85 M model is competitive in its bin | δ₁ 0.8275 ± 0.0033, between GuideDepth and LMDepth |

**Retracted or withdrawn:** DoG removal (sign-flipped at realistic budget);
the bin-head fix (did not replicate); "best RMSE in class" (crop bug); D §2's
7.5× GT-sharpness claim (contrast artefact, really 1.44×); `si` as a
variance-reducer (inverted at 4× budget); the claim that the six boundary
metrics are complementary (see below).

## 2. The metric panel is redundant and should be cut

Pooling all 455 non-collapsed runs, Spearman correlation between metrics:

| | δ₁ | BF1 | DBE_acc | DBE_comp | EBW_exc | FPR | ERR |
|---|---|---|---|---|---|---|---|
| **δ₁** | 1.00 | −0.32 | 0.47 | 0.41 | 0.34 | **0.85** | −0.29 |
| **BF1** | −0.32 | 1.00 | **−0.90** | **−0.92** | **−0.88** | −0.40 | 0.47 |
| **DBE_acc** | 0.47 | −0.90 | 1.00 | **0.90** | **0.83** | 0.51 | −0.46 |
| **ERR** | −0.29 | 0.47 | −0.46 | −0.29 | −0.58 | −0.36 | 1.00 |

Three consequences, all of which sharpen the contribution rather than weaken it:

1. **BF1, DBE_acc, DBE_comp and EBW-excess are ~0.9 correlated on real models.**
   The blur-vs-displacement dissociation demonstrated on synthetic scenes is
   real, but trained models do not occupy that part of the space. Reporting
   four near-identical numbers is padding.
2. **FPR is an accuracy metric in disguise** — ρ = 0.85 with δ₁, higher than
   with any boundary metric. It should not be presented as measuring bleeding.
3. **ERR carries the most independent signal** (|ρ| 0.29 vs δ₁, 0.47 vs BF1).

**Recommended panel: BF1 (or EBW-excess, not both) + ERR + `contour_ratio`.**
Three numbers measuring three things, with a principled reduction from six
backed by 455 runs. That is a stronger methodological claim than the original
six-metric proposal, and it comes with a documented failure mode of BF1 that
the study found and fixed.

## 3. What the paper is now

Not a DoGDepthNet method paper — the mechanism is measurably inert and the
architecture findings did not survive their own power analysis.

**It is a measurement paper**: *what monocular-depth ablations actually
measure, and why most of them cannot answer their own question.* The through
line is that the field's standard practice — one-factor-at-a-time ablations,
one seed, short schedules, accuracy metrics only — produces conclusions that
invert under scrutiny, and this study demonstrates that on itself, with the
retractions as evidence rather than embarrassment.

That framing is honest, unusual, and supported by 500+ runs. It fits CVPR /
ICCV / NeurIPS **Datasets & Benchmarks**, and it is the only framing the
evidence actually supports.

## 4. What is still missing, in priority order

| # | gap | why a reviewer will insist | cost |
|---|---|---|---|
| 1 | **Every claim rests on one architecture** | A paper asserting "architecture ablations invert" must show it on more than the architecture it was discovered on. Repeat the key contrasts on ≥3 encoders from the zoo. | ~12 h |
| 2 | **The power claim is itself underpowered** | The central methodological claim is about statistical power; the suites making it ran 1–2 seeds. Needs **≥5 seeds** on the contrasts that carry the argument. | ~15 h |
| 3 | **iBims-1 absent** | It is the only benchmark with *hand-annotated* depth boundaries. Every DBE number here uses edges derived from GT, which is precisely the thing under examination. | registration + 1 day |
| 4 | **Loss findings on one architecture** | "Edge-preserving terms hurt edges" needs ≥2 architectures to be a claim about losses rather than about DoGDepthNet. | ~8 h |
| 5 | **No reproduced baseline** | All competitor numbers are quoted. Our FastDepth reproduction sits 0.16 δ₁ below published and is unexplained — either resolve it or drop the comparison. | 1–2 days |
| 6 | **Resolution not matched to baselines** | Baselines report at 240×320; we report at 480×640. | 1 training run |

**Items 1, 2 and 4 are the same experiment**: run the decisive contrasts on
3 encoders × 5 seeds. That single suite closes the three gaps a reviewer is
most likely to reject on, and it is ~25 h on this hardware.

## 5. Recommended next action

Run **suite I — the multi-architecture, adequately-powered replication**:

* encoders: `mnv3l` (3.3 M), `effb0ns` (3.85 M), `r18` (11.7 M) — three
  families, three sizes
* contrasts: the four that carry the paper — `si` vs `si+log_grad`,
  full vs `si+berhu+log10`, DoG on/off, bin-head vs direct
* **5 seeds**, 6000 steps, 320×416, dev split
* 3 × 4 × 5 = **60 runs, ~25 h**

Analyse with `seed_level_test` and `variance_components`, which now exist. If
the loss findings replicate across encoders and the architecture findings stay
inside the noise floor, the paper's central claim is established on the only
basis that would survive review.

Everything else on the list is optional polish by comparison.
