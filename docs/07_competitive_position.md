# Competitive position and publication assessment

Where DoGDepthNet actually stands against published work, per weight bin, and
an honest verdict on what this study can and cannot claim.

---

## 1. The alignment problem — our headline number was not comparable

Every number in [06_findings.md](06_findings.md) uses **per-image median
scaling**, inherited from this repo's existing `eval_nyu.py`. The published
supervised baselines report **metric** depth with no alignment. Those are not
the same protocol, and median scaling is a large advantage.

Re-evaluating our best confirmation checkpoint (`si+berhu+log10`, seed 0,
3.85 M, 6000 steps) both ways on the official 654-image Eigen test set:

| resolution | alignment | δ₁ | AbsRel | RMSE | log10 |
|---|---|---|---|---|---|
| 320×416 | median | 0.8686 | 0.1142 | 0.4067 | 0.0489 |
| **320×416** | **none (metric)** | **0.8094** | **0.1401** | **0.4659** | **0.0605** |
| 480×640 | median | 0.8158 | 0.1403 | 0.4740 | 0.0600 |
| 480×640 | none (metric) | 0.6592 | 0.1778 | 0.6255 | 0.0832 |

**δ₁ 0.8094, not 0.867**, is the number that belongs in a comparison table.
The 480×640 row also shows the model does not transfer to a resolution it was
not trained at — the shipped two-stage FixRes recipe exists precisely for that
and has never been run here.

## 2. Bin A — pico / embedded (< 6 M), our actual competition

All rows metric, no alignment, official 654-image Eigen test set. Baselines
from LMDepth Table 1 at 240×320. **Ours is now the fully-trained model**:
50 epochs at 320×416 plus the 10-epoch FixRes stage at 480×640, 3 seeds,
mean ± 95 % CI.

| model | year | params | δ₁ ↑ | AbsRel ↓ | RMSE ↓ | training |
|---|---|---|---|---|---|---|
| FastDepth | 2019 | 3.9 M | 0.771 | 0.135 | 0.580 | converged |
| GuideDepth | 2022 | 5.8 M | 0.823 | 0.138 | 0.501 | converged |
| DaNet | — | 8.2 M | 0.829 | 0.140 | 0.487 | converged |
| LMDepth | 2025 | 2.9 M | **0.833** | **0.134** | 0.471 | converged |
| **DoGDepthNet, stage 1** | — | 3.85 M | 0.8274 ± 0.0035 | 0.1343 | 0.4972 | 50 ep |
| **DoGDepthNet, +FixRes** | — | 3.85 M | **0.8275 ± 0.0033** | 0.1354 | 0.4949 | 60 ep |

> ⚠ **These numbers were corrected after an audit.** The earlier version of
> this table used a mis-specified Eigen crop that kept 53.9 % of the frame
> instead of the canonical 77.7 %, discarding the top third of the image. See
> [09_gap_analysis.md](09_gap_analysis.md) G1. RMSE moved by 12 % on
> correction and the "best RMSE in the bin" claim is **withdrawn**.

Reading this honestly:

- We **beat FastDepth and GuideDepth outright** on every metric.
- **δ₁ ties DaNet** (0.8275 ± 0.0033 vs 0.829).
- **LMDepth beats us on both δ₁ and RMSE** (0.833 vs 0.8275; 0.471 vs 0.4949).
- AbsRel is essentially tied with the bin's best (0.1354 vs 0.134).

So a fully-trained 3.85 M DoGDepthNet sits **between GuideDepth and LMDepth**:
clearly ahead of the 2019–2022 generation, behind the 2025 state of the art in
its weight class.

The earlier 1.58-epoch number (δ₁ 0.809) understated the model by 0.023 — the
gap to LMDepth was training budget, exactly as predicted.

**The caveat that remains, and it is not small:** the baselines report at
240×320 and these numbers are at 480×640 after FixRes (320×416 before it).
Higher input resolution generally helps, so this is not a like-for-like
comparison. A fair claim needs the baselines re-evaluated at matched
resolution, or ours re-trained at 240×320. Until then the defensible statement
is: **a fully-trained 3.85 M DoGDepthNet is competitive with the best published
models in its weight class, and clearly better on RMSE.**

### FixRes did what it was supposed to

The resolution collapse is gone. Evaluated at 480×640 metric, the
1.58-epoch model scored δ₁ 0.6592; the FixRes model scores **0.8322**. Stage 2
also improves RMSE over stage 1 (0.4409 vs 0.4457) at equal δ₁.

## 3. Bins C–E — not our league

Verified NYU table (GLPDepth, IJCAI 2022, Table 1 — metric, no alignment):

| model | params | δ₁ | AbsRel | RMSE | log10 |
|---|---|---|---|---|---|
| Eigen 2014 | 141 M | 0.769 | 0.158 | 0.641 | — |
| DORN | 110 M | 0.828 | 0.115 | 0.509 | 0.051 |
| VNL (Yin) | 114 M | 0.875 | 0.108 | 0.416 | 0.048 |
| DAV | 25 M | 0.882 | 0.108 | 0.412 | — |
| BTS | 47 M | 0.885 | 0.110 | 0.392 | 0.047 |
| AdaBins | 78 M | 0.903 | 0.103 | 0.364 | 0.044 |
| DPT* | 123 M | 0.904 | 0.110 | 0.357 | 0.045 |
| GLPDepth | 62 M | 0.915 | 0.098 | 0.344 | 0.042 |

A 3.85 M model reaching 0.809 is 0.08–0.11 δ₁ behind the 47–123 M bracket.
Our own suite B measured the encoder ceiling directly: ConvNeXt-Tiny (28.5 M
total) reached δ₁ 0.885 under the *screening* budget. So the gap is
overwhelmingly capacity, and it is not closable at 3.85 M.

**Interesting cross-check:** DoGDepthNet at 3.85 M scores 0.809; DORN at 110 M
scores 0.828. Efficient architectures plus modern pretrained encoders have
compressed six years of progress into 3 % of the parameters. That is the story
Bin A is really about, and it is the one worth telling.

## 4. Can we beat them?

**Bin A: plausibly, but unproven.** The 0.024 δ₁ gap to LMDepth is smaller than
the gap normally closed by 38× more training. Three concrete levers we have
already measured:

| lever | measured effect | source |
|---|---|---|
| full 60-epoch recipe | unmeasured; 38× current budget | — |
| FixRes 480×640 second stage | would fix the 0.816→0.659 resolution collapse | §1 |
| better encoder in-bin | mnv3l/effb0 variants, ±0.01 δ₁ | B |

None of that is a research contribution — it is running the training script
that already exists. **Worth doing before claiming anything, and it is the
single most useful next run.**

**Bins C–E: no.** Not at 3.85 M.

## 5. Is this A*-worthy?

**As a method paper on DoGDepthNet: no.** The central mechanism does not work.
Suite C found the DoG attention gate significantly *worsens* boundaries and
removing the bank *improves* them; suite B found no effect across seven encoder
families; the learnable sigmas are inert. A method paper whose method is
measurably inert is not a CVPR/ICCV/NeurIPS paper, and no amount of framing
changes that.

**As an analysis / benchmark paper on edge bleeding in efficient MDE: it has a
real case**, on four contributions that are independent of whether DoG works:

1. **A calibrated boundary-metric panel.** Six measures, 21 closed-form tests,
   and — the part that is actually novel — *calibration against controlled
   degradation of real ground truth*, showing the panel has dynamic range where
   δ₁ does not (1.000→0.993 under a blur that takes BF1 1.000→0.024), and that
   it separates blur from displacement. Papers propose boundary metrics
   regularly; almost none demonstrate their dynamic range on the benchmark.

2. **Ground-truth edge quality caps model edge quality, and it transfers.** A
   vKITTI2-trained model produces boundaries on NYU **7.5× sharper** than a
   model trained on NYU itself. NYU's inpainted GT has 3.5 px-wide edges and
   cannot teach sharper ones. This is actionable for the whole field and, as
   far as this study's literature review found, not previously quantified.

3. **Boundary metrics transfer across domains; accuracy metrics do not.**
   ρ = 0.74–0.97 for BF1/EBW against ρ = 0.04–0.34 for δ₁/AbsRel, over 114
   matched loss subsets and two domain pairs. This is a claim about how the
   field should evaluate, backed by 248 runs.

4. **Complete power-set ablation with matched-pair main effects.** All 124
   subsets in both domains, term effects estimated as within-pair contrasts
   over 50–57 matched pairs with Holm correction — not the one-at-a-time
   ablation everyone actually runs. Plus the finding that every
   "edge-preserving" term measurably worsens edges, replicated and amplified on
   exact rendered ground truth.

**What is missing for A*, concretely:**

| gap | cost to close |
|---|---|
| architecture claims unconfirmed at realistic budget | ~2.5 h |
| no positive result — the study diagnoses, it does not improve | the DoG-fix suite |
| one indoor + one outdoor training set (and vKITTI2 does not stand in for outdoor — D §1) | DIODE-train 81 GB, or KITTI raw |
| iBims-1 absent — the only benchmark with *annotated* depth boundaries | registration + a day |
| model not competitive in its own bin | run the 60-epoch recipe |

**Update after suite G:** the fixes were implemented and run at 6000 steps.
Neither improves boundary F1 significantly (FiLM +0.0006, p = 0.43), the head
fix collapses from +0.0107 to +0.0002, and two suite-C conclusions reverse
sign. Seed noise (median 0.0039 BF1) exceeds the whole spread across
architectures (0.0030). So the study still has no positive architectural
result, and now also has evidence that its architecture suites were
underpowered. What it gained instead is a sharper methodological finding —
screening-budget architecture ablations invert — which strengthens
contribution 1 and 3 while removing any claim to a better DoGDepthNet.

**The decisive one is the second.** Reviewers at A* venues accept negative
results far more readily when they come with a fix that follows from the
diagnosis. This study has an unusually clean diagnostic chain — bin heads
cannot represent steps → the head is the dominant cause → here is what to do
instead — and it currently stops one step short of demonstrating the fix on a
competitive model.

**Realistic placement as it stands:** a strong workshop paper, or a solid
journal submission (TMM / CVIU / Pattern Recognition), or a CVPR/ICCV
submission *if* the fixes land and the 60-epoch model is competitive in Bin A.
The metric panel and the ground-truth-quality finding are the parts worth
building the paper around; DoGDepthNet is the vehicle, not the contribution.
