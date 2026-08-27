# Findings

Narrative reading of the measured results. The tables themselves are
machine-generated in [05_results.md](05_results.md); this file says what they
mean and, just as importantly, what they do not support yet.

Suites A1–F are **screening tier**: 1 seed, 1500 steps (**0.53 epochs — 1.8 %
of the shipped 85 440-step recipe**), 240×320, scene-disjoint NYU dev split.
They rank; they do not certify.

A **confirmation tier** has since been run — 17 selected arms at 6000 steps,
320×416, 3 seeds, on the official Eigen test split. It **refuted one headline
screening conclusion (A1 §4) and confirmed the others.** Sections that did not
survive are marked ⚠ in place. Read the CONFIRMATION TIER section before acting
on anything here.

---

## A1 — Loss power set, indoor (124/124 runs, 0 failures)

### 1. Ten of the 124 subsets never learn depth at all

Every collapsed arm (δ₁ ≈ 0.545 against ≈ 0.84 for the rest) is one where the
gradient loss dominates and nothing anchors scale: `log_grad`,
`log_grad+edge`, `log_grad+consistency`, `log10+log_grad`, and similar. The
mechanism is visible in the weights — `log_grad` carries 0.25 while `log10`
carries 0.025, so a `log10+log_grad` subset is ten-to-one in favour of a term
that is invariant to absolute scale. This is a *weighting* result as much as a
*term* result. Suites A4 and **A5** test it: A4 equalises total loss magnitude
(and finds it changes nothing), A5 varies the `log_grad`:`log10` ratio
directly, which is what the claim above actually requires.

### 2. Collapsed arms flatter the boundary metrics, so they must be excluded

A near-constant depth map has no flying pixels (FPR 0.229 against 0.44 for
working models) and an edge/flat error ratio near 1. On the boundary panel a
collapsed model *outscores* a working one. Excluding the 10 collapsed arms
changes the estimated main effect of `si` on δ₁ from **+0.057 to +0.008** —
the full-set number was mostly measuring "SI prevents collapse", not "SI
improves depth". All boundary conclusions below are read off the
collapse-free table.

### 3. Every term meant to sharpen edges makes edges worse

Collapse-free main effects, averaged over 50–57 matched subset pairs each,
Holm-corrected:

| term | δ₁ | BF1 | EBW-excess |
|---|---|---|---|
| `si` | +0.0083 ** | **+0.0034** ** | **−0.94** ** |
| `vnl` | +0.0066 ** | −0.0003 * | −0.05 |
| `berhu` | +0.0061 | +0.0003 ** | −0.27 ** |
| `log10` | +0.0010 | +0.00002 | −0.05 * |
| `log_grad` | −0.0005 | **−0.0009** ** | **+0.24** ** |
| `consistency` | −0.0000 | −0.0004 * | +0.09 ** |
| `edge` | +0.0003 | −0.0005 * | +0.12 |

`**` Holm p < 0.01, `*` p < 0.05.

The three terms in the model that exist specifically to preserve structure —
the log-gradient loss, the DoG cross-scale consistency term and the
image-guided edge-aware smoothness term — each *significantly reduce* boundary
F1, and two of the three significantly *increase* edge-bleeding width. None of
them buys accuracy in exchange. Meanwhile the plain scale-invariant loss is
the single largest positive contributor to boundary quality as well as to
accuracy.

This is mechanistically unsurprising once stated: `consistency` and `edge`
both explicitly *penalise depth gradients*, and a depth discontinuity is a
large depth gradient. They are smoothness priors, and they smooth.

### 4. But `si` stabilises boundary quality rather than maximising it

> ⚠ **This section was REFUTED by the confirmation tier.** At 4× the budget the
> effect inverts and `si` becomes the best term for boundaries, not merely the
> most consistent. Kept here because the screening result was real at its
> budget and the inversion is itself informative. See "CONFIRMATION TIER" below.


The finer structure matters and a one-line summary gets it wrong. Splitting
the 114 working arms:

| | n | BF1 mean ± sd | BF1 range |
|---|---|---|---|
| subsets containing `si` | 64 | 0.00429 ± 0.00040 | [0.00368, 0.00495] |
| subsets without `si` | 50 | 0.00088 ± 0.00153 | [0.00000, 0.00631] |

Every one of the 64 `si` subsets lands in a narrow band, whatever else is
switched on — `si` makes the model *immune* to the smoothness terms. Without
it, boundary quality is erratic: 45 of 50 arms collapse to near-zero BF1, but
the remaining five — `berhu`, `log10`, `berhu+log10`, `berhu+vnl`,
`berhu+log10+vnl`, all small pointwise-only subsets — reach **0.0063**, higher
than any `si` subset achieves.

So `si` is neither necessary nor sufficient for good boundaries. It is a
*variance reducer*: it guarantees a floor and imposes a ceiling. The best
boundary scores come from small pointwise-only subsets that avoid every
structural and prior term.

### 5. Accuracy and boundary quality are not aligned

The best subset by δ₁ (`berhu+log10+vnl+consistency+edge`, δ₁ 0.8560) is
significantly *worse* than plain `si` on both boundary measures — BF1 −0.0043
and EBW-excess +0.56, paired bootstrap over images, Holm p = 0.0012 for both.
No subset in the 124 is simultaneously at the top of both rankings.

### 6. Boundary quality transfers between datasets; accuracy does not

Every A1 arm was also evaluated zero-shot on DIODE-indoor — a different sensor
(FARO laser rather than Kinect), different scenes, never trained on. Rank
agreement between the NYU dev split and DIODE-indoor across the 99 working
arms present in both:

| metric | Spearman ρ | p |
|---|---|---|
| **BF1** | **+0.970** | 2×10⁻⁶¹ |
| **EBW-excess** | **+0.738** | 3×10⁻¹⁸ |
| AbsRel | +0.162 | 0.11 |
| δ₁ | **+0.036** | 0.72 |

The boundary ranking of loss subsets is almost perfectly preserved across a
change of dataset and sensor. The **accuracy ranking is not preserved at all** —
ρ = 0.036 is indistinguishable from chance.

Two consequences. First, the δ₁ differences between loss subsets on NYU (a
spread of about 0.03 across the working arms) are largely dataset-specific and
should not be reported as a property of the loss; the boundary differences
are a portable property and can be. Second, this is independent evidence that
the boundary panel measures something real rather than an artefact of NYU's
inpainted ground truth — the same ordering appears on dense laser data.

The `si` structure from §4 reproduces zero-shot: on DIODE-indoor, `si` subsets
give BF1 0.00307 ± 0.00036 (tight) against 0.00057 ± 0.00066 (erratic) without
it — while their δ₁ is slightly *lower* (0.7564 against 0.7646). Accuracy and
boundary quality dissociate in the same direction on a dataset neither was
tuned on.

### 7. The caveat that dominates all of the above

> ⚠ **Partly revised by the confirmation tier**: at 6000 steps the best arms
> reach BF1 0.0171 rather than 0.004, so the ceiling below is substantially a
> budget effect. The relative conclusions in §3 survive and strengthen.


**Absolute BF1 for every arm is between 0.000 and 0.006.** The calibration in
[03_ablation_protocol.md](03_ablation_protocol.md) puts a σ=4 Gaussian blur of
the ground truth at BF1 = 0.024 and σ=8 at 0.0007. Every trained model here is
therefore between "worse than a 4-pixel blur" and "as bad as an 8-pixel blur"
at reproducing depth discontinuities. The differences above are real and
statistically robust, but they are differences between *bad* and *slightly
less bad*.

The suspected reason was architectural rather than a matter of loss: the
decoder stops at the finest encoder level and predicts depth at **half
resolution**, then bilinearly upsamples ×2, and that upsample alone spreads
any step over at least two pixels. Suite E below tested this and found it
**partly** responsible — replacing the upsample more than doubles BF1, which
is a larger effect than any loss term, but leaves the result still well short
of the σ=4 reference. So the loss conclusions in §3–§6 stand, but they are
conclusions about a secondary factor: the output path matters more, and
whatever holds the remaining gap matters more still.

---

## E — Output resolution (24/24 runs, 0 failures)

§7 predicted that the half-resolution head and its ×2 bilinear upsample, not
the loss, set the ceiling on boundary quality. The suite tests four output
paths at matched parameter cost, crossed with three loss configurations.

Means over 2 seeds, NYU dev split:

| output path | loss | δ₁ | BF1 | DBE_acc | EBW-excess | params |
|---|---|---|---|---|---|---|
| bilinear (shipped) | si | 0.8443 | 0.0050 | 6.87 | 9.07 | 3.85 M |
| feature-bilinear | si | 0.8423 | 0.0051 | 6.77 | 9.09 | 3.85 M |
| **pixelshuffle** | si | 0.8452 | **0.0115** | **5.88** | 9.08 | 3.89 M |
| convtranspose | si | 0.8424 | 0.0069 | 6.31 | 9.05 | 3.87 M |
| bilinear | si+grad | 0.8440 | 0.0042 | 7.09 | 9.09 | 3.85 M |
| **pixelshuffle** | si+grad | 0.8452 | **0.0090** | 6.13 | 9.17 | 3.89 M |
| bilinear | full | 0.8397 | 0.0040 | 7.11 | 9.10 | 3.85 M |
| **pixelshuffle** | full | 0.8453 | **0.0080** | 6.25 | 9.14 | 3.89 M |

Paired bootstrap over images against the shipped `bilinear + si` baseline,
Holm-corrected:

| arm | ΔBF1 | p | Δδ₁ | p |
|---|---|---|---|---|
| pixelshuffle + si | **+0.0056** | 0.0011 | +0.0030 | 1.00 |
| pixelshuffle + si+grad | **+0.0036** | 0.0011 | +0.0017 | 1.00 |
| pixelshuffle + full | **+0.0023** | 0.0011 | +0.0048 | 0.77 |
| convtranspose + si | **+0.0022** | 0.0011 | −0.0001 | 1.00 |
| feature-bilinear + si | +0.0001 | 0.0033 | −0.0017 | 0.86 |

### What this establishes

**1. The output path is a bigger lever on boundary quality than the entire
loss function.** Switching bilinear → pixel-shuffle is worth **+0.0056 BF1**;
the main effect of the single most useful loss term across the whole 124-arm
power set was **+0.0034**. The output path costs **+0.04 M parameters (1 %)**.

**2. It has to be a *learned* upsampler.** `feature_bilinear` moves the
interpolation from the depth map to the feature map, changing nothing else,
and buys essentially nothing (+0.0001). So the gain is not from predicting at
full resolution per se — it is from learning the upsampling kernel.
Pixel-shuffle also clearly beats transposed convolution (+0.0056 vs +0.0022),
consistent with the checkerboard artefacts transposed convolutions are known
for.

**3. Accuracy is indifferent.** No δ₁ difference reaches significance in any
of the twelve cells. This is a boundary-only intervention, which is exactly
why it would be invisible to a study that reported δ₁ alone.

**4. Better *localised*, not sharper.** BF1 and DBE_acc improve while
EBW-excess does not move at all (9.07 → 9.08, p = 0.35). The learned
upsampler puts discontinuities in the right *place*; it does not make the
transition across them any *steeper*. This is precisely the blur/displacement
dissociation the metric calibration was built to expose, appearing now in a
real architectural comparison rather than a synthetic one.

**5. The ceiling is still not explained.** 0.0115 remains far below the 0.024
that a σ=4 blur of the ground truth scores. The ×2 upsample was *a* binding
constraint, not *the* binding constraint. Something else — decoder capacity,
training budget, or the DoG mechanism itself — is holding the rest, which is
what suites C and B address.

---

## C — DoG design (45/45 runs, 0 failures)

One factor at a time from the reference configuration (δ₁ 0.8398, BF1 0.0038,
DBE_acc 7.36, EBW-excess 9.45, 3.85 M). Paired bootstrap against the reference,
Holm-corrected within each metric:

| arm | Δδ₁ | p | ΔBF1 | p | ΔDBE | p | ΔEBW-exc | p |
|---|---|---|---|---|---|---|---|---|
| **`head=direct`** | −0.0031 | 0.50 | **+0.0107** | **0.001** | −0.16 | 0.54 | **−0.87** | **0.001** |
| `dog_gate=none` | −0.0048 | 0.43 | **+0.0015** | **0.001** | **−0.61** | **0.001** | **−0.64** | **0.001** |
| `no_dog` | −0.0045 | 0.43 | **+0.0011** | **0.001** | **−0.48** | **0.003** | **−0.54** | **0.001** |
| `dog_gate=attention` (shipped) | −0.0051 | 0.001 | −0.0001 | 0.41 | +0.03 | 0.92 | −0.08 | 0.58 |
| `branch_ch=128` | +0.0058 | 0.14 | **−0.0008** | **0.003** | **+1.31** | **0.001** | −0.44 | 0.002 |
| `lr_dog_frac=1.0` | −0.0005 | 1.00 | −0.0001 | 0.87 | −0.21 | 0.15 | −0.07 | 0.58 |
| `dog_learnable_sigma=off` | −0.0002 | 1.00 | −0.0000 | 0.87 | −0.07 | 0.92 | −0.10 | 0.58 |

### 1. The adaptive-bin head is the single largest cause of edge bleeding

> ⚠ **WITHDRAWN.** This did not replicate at 6000 steps: the effect falls from
> +0.0107 BF1 to +0.0002 (p = 1.00). The representational argument — a softmax
> over bin centres returns a convex combination and cannot express a step — is
> still sound, but it evidently does not bind once the model is trained past
> half an epoch. See suite G.


Replacing the AdaBins-lite head with a plain sigmoid regression **nearly
quadruples boundary F1** (0.0038 → 0.0145, Δ +0.0107, p = 0.001) at *identical*
parameter count and with no significant accuracy cost. It is the largest
boundary effect measured anywhere in this study — larger than the learned
upsampler (+0.0056) and three times the best loss term (+0.0034).

Unlike the upsampler, it also significantly reduces edge-bleeding *width*
(−0.87, p = 0.001), so it makes discontinuities genuinely **sharper**, not
merely better placed.

The mechanism is structural and, once stated, hard to argue with. The bin head
predicts depth as a softmax-weighted convex combination of bin centres,
`d(x) = Σ_n p_n(x) · c_n`. At a depth discontinuity the softmax must place mass
on both near and far bins, and the output is then their weighted average — a
value strictly *between* the two surfaces. **A bin head cannot represent a step
edge**; it can only interpolate across it. That is a precise description of
edge bleeding, produced by the head by construction rather than by any failure
of training.

### 2. The DoG mechanism does not pay for itself on boundaries

> ⚠ **WITHDRAWN — sign flip.** At 6000 steps removing the DoG bank
> *significantly worsens* boundaries (−0.0020 BF1, p = 0.001), the opposite of
> what is reported below. The recommendation to drop the DoG mechanism is
> retracted. See suite G.


The premise of the architecture is that a multi-scale band-pass prior helps
place discontinuities. It does not, at this budget:

* removing the DoG bank entirely (`no_dog`) **improves** every boundary metric
  significantly — BF1 +0.0011, DBE −0.48, EBW-excess −0.54;
* keeping the bank but not injecting it into the decoder (`dog_gate=none`) is
  better still (+0.0015 BF1), which localises the harm to the *injection*, not
  the bank;
* the shipped attention gate is the worst of the four injection modes on BF1
  and is the only one that significantly *lowers* δ₁ (−0.0051, p = 0.001);
* none of the DoG hyperparameters matter at all. Across `dog_scales` ∈ 1–5,
  `dog_kernel_size` ∈ 5–17 and `dog_sigma_base` ∈ 0.25–2.0, BF1 spans
  0.0036–0.0044 — inside the noise band.

The honest reading is that the DoG gate buys a small, non-significant accuracy
gain (δ₁ +0.0045 over `no_dog`, p = 0.43) and pays for it with significantly
worse boundaries. Suite B will say whether this holds across encoders.

### 3. Sigma adaptivity is unnecessary, not merely unreached

Earlier the sigmas were observed not to move, leaving open whether adaptivity
was unhelpful or just under-trained. The `lr_dog_frac` arm settles it:

| arm | sigma drift | ΔBF1 vs reference | p |
|---|---|---|---|
| `lr_dog_frac=0.0` (frozen) | 0.000 % | +0.0001 | – |
| `lr_dog_frac=0.1` (shipped) | 0.085 % | – | – |
| `lr_dog_frac=1.0` | **1.09 %** | −0.0001 | 0.87 |
| `dog_learnable_sigma=off` | 0.000 % | −0.0000 | 0.87 |

At ten times the learning rate the sigmas move thirteen times as far — and
nothing changes. Freezing them completely also changes nothing. **The six
learnable log-sigmas can be deleted at no cost**, and the DoG bank should be
described as a fixed multi-scale band-pass filter.

### 4. A wider decoder smooths

`branch_ch=128` adds 0.32 M parameters and buys +0.0058 δ₁ (n.s.) while
significantly *degrading* boundaries: BF1 −0.0008 (p = 0.003), DBE +1.31
(p = 0.001). More decoder capacity spent on a smoothing objective produces
more smoothing.

---

## B — Encoder family and scale (36/36 runs, 0 failures)

29 encoders spanning 0.93–87.6 M encoder parameters across seven families,
decoder width and bottleneck held constant, plus a matched no-DoG arm for one
representative encoder per family.

### 1. The encoder is worth ten times more than anything else measured

δ₁ ranges from **0.598** (DINOv2-S) and 0.762 (MobileNetV3-Small) to **0.885**
(ConvNeXt-Tiny) — a spread of 0.29, against 0.03 across the entire 124-arm loss
power set. Capacity predicts quality monotonically across the zoo:

| | Spearman ρ vs log(params) | p |
|---|---|---|
| δ₁ | +0.560 | 0.0016 |
| BF1 | +0.500 | 0.0057 |
| EBW-excess | −0.551 | 0.0019 |

Notably, **boundary quality scales with encoder size too** — bigger encoders
do not merely predict more accurate depth, they predict sharper depth. That is
not obvious a priori: capacity could have bought smoother, better-fitting
surfaces instead.

The shipped EfficientNet-B0-NS sits at δ₁ 0.8361, roughly mid-table. Moving to
ConvNeXt-Tiny costs 7× the parameters and buys +0.049 δ₁.

### 2. DINOv2 fails in this decoder

The plain-ViT encoders are the outlier: DINOv2-S reaches only δ₁ 0.598 despite
23 M parameters. The cause is visible in `docs/backbone_zoo.json` — a plain ViT
emits a single stride, so `FlexibleEncoder` synthesises a pyramid by resampling
the token grid. A U-Net decoder built for genuine multi-resolution features
does not get what it needs from that. The finding is about *this decoder's*
compatibility with plain ViTs, not about DINOv2, and it is why the
foundation-model encoders in the zoo should not be read as a comparison
against Depth Anything.

### 3. The DoG mechanism has no effect on any encoder

Matched DoG-on vs DoG-off, one representative encoder per family:

| encoder | family | Δδ₁ | ΔBF1 | BF1 p (Holm) |
|---|---|---|---|---|
| mnv3s | convnet-mobile | −0.0088 | −0.00042 | 0.001 |
| effb0ns | convnet-efficient | −0.0001 | −0.00097 | 0.001 |
| r18 | convnet-residual | −0.0007 | −0.00018 | 0.59 |
| cnxt_a | convnet-modern | +0.0009 | −0.00026 | 0.59 |
| fastvit_t8 | hybrid-mobile | +0.0009 | +0.00003 | 1.00 |
| pvt_b0 | transformer-hier | +0.0003 | +0.00002 | 1.00 |
| dinov2_s | transformer-plain | +0.0023 | +0.00005 | 0.001 |

Pooled across the seven encoders (Wilcoxon signed-rank): Δδ₁ = −0.0007
(p = 0.69), ΔBF1 = −0.00025 (p = 0.22). DoG helps accuracy on 4 of 7 encoders
and boundaries on 3 of 7 — a coin flip. Where individual differences do reach
significance they point in **both** directions (it helps DINOv2's BF1 and hurts
EfficientNet-B0's), which is the signature of encoder-specific noise rather
than a mechanism.

Combined with C §2 — where removing DoG *improved* every boundary metric on
the reference encoder — the conclusion is that the DoG bank and its attention
gate are not earning their place in the architecture. They cost 0.06 M
parameters and a forward pass over six Gaussian convolutions for no measurable
return, on any encoder tested.

---

## A2 — Loss power set, outdoor (124/124 runs, 0 failures)

> ⚠ **Confounded by an outdoor training-set size error.** The vKITTI2 loader
> was restricted to the `clone` variant and `Camera_0`, giving **950** training
> frames where the release actually provides **19 000** for the same three
> scenes (10 photometric/rotation variants x 2 cameras) and 42 520 overall.
> At a matched 1500 steps that meant the outdoor arms ran **25.3 epochs**
> against the indoor arms' **1.0** — so every cross-domain *magnitude*
> comparison below is confounded with degree of convergence, and the
> confirmation tier separately showed these effects grow with convergence.
>
> What survives: the *sign* agreement (the same terms hurt in both domains)
> and the rank-transfer correlations, both of which are computed within a
> domain. What does not: the claim in section 3 that the harm *amplifies*
> outdoors. The loader is fixed (`ablations/datasets.py`, 19 000 frames) and
> re-running A2 is the clean test.

The same 124 subsets, same budget, same schedule, trained on Virtual KITTI 2
instead of NYU. Because vKITTI2's ground truth is rendered, its discontinuities
are exact — so this is the test of whether A1's loss conclusions were about the
loss terms or about NYU's inpainted supervision.

### 1. Which subsets learn at all is nearly domain-independent

| | count | examples |
|---|---|---|
| work in both domains | 114 | |
| collapse in both | 8 | `log_grad`, `log_grad+consistency`, `log10+consistency` |
| work outdoors only | **2** | `log10+log_grad`, `log10+log_grad+edge` |
| work indoors only | 0 | |

The two subsets that recover outdoors are both `log10+log_grad`. Indoors that
pairing collapses; outdoors it learns. Rendered ground truth gives the gradient
term a signal worth following, which is a small but direct piece of evidence
that A1 §1's collapse is partly about what the supervision contains, not only
about weights. A5 separates the remaining possibilities.

### 2. Boundary metrics transfer across domains; accuracy metrics do not

Rank correlation between the two domains over the 114 subsets that work in
both:

| metric | Spearman ρ | p |
|---|---|---|
| **EBW-excess** | **+0.763** | 6×10⁻²³ |
| **BF1** | **+0.741** | 4×10⁻²¹ |
| DBE_acc | +0.428 | 2×10⁻⁶ |
| δ₁ | +0.335 | 2.6×10⁻⁴ |
| AbsRel | +0.127 | 0.18 |
| FPR | +0.009 | 0.92 |

This replicates A1 §6 across a far larger gap — indoor Kinect to outdoor
rendered, rather than Kinect to laser. A loss subset that preserves edges does
so in both domains; a loss subset that is accurate in one is close to
uninformative about the other. **Boundary behaviour is a property of the loss;
accuracy is largely a property of the domain.**

### 3. The A1 verdict on the structure-preserving terms replicates and amplifies

Collapse-free main effects, both domains, Holm-corrected within each:

| term | BF1 indoor | p | BF1 outdoor | p | δ₁ indoor | δ₁ outdoor |
|---|---|---|---|---|---|---|
| `si` | +0.0034 | 0.001 | **+0.0211** | 0.001 | +0.0083 | **+0.0318** |
| `log_grad` | −0.0009 | 0.001 | **−0.0050** | 0.001 | −0.0005 | −0.0022 |
| `consistency` | −0.0004 | 0.018 | **−0.0025** | 0.035 | −0.0000 | −0.0022 |
| `edge` | −0.0005 | 0.018 | −0.0015 | 0.061 | +0.0003 | −0.0004 |
| `berhu` | +0.0003 | 0.005 | −0.0004 | 1.00 | +0.0061 | +0.0036 |
| `vnl` | −0.0003 | 0.044 | +0.0001 | 1.00 | +0.0066 | +0.0045 |
| `log10` | +0.0000 | 0.20 | +0.0000 | 1.00 | +0.0010 | +0.0003 |

This is the result that matters most, because it kills the strongest
alternative explanation for A1 §3. One could reasonably have argued that
`log_grad` only looked harmful indoors *because* NYU's 3.5 px-soft ground truth
makes gradient matching meaningless — that the term was being blamed for a
defect in the data. If that were true, the term should help where the targets
contain genuine single-pixel discontinuities.

It does the opposite. With exact edges, `log_grad` hurts boundary F1 **5.5×
more** (−0.0050 vs −0.0009) and `consistency` **6× more** (−0.0025 vs −0.0004),
both still significant. Same sign, larger magnitude, sharper ground truth. The
gradient and smoothness terms are not victims of soft supervision; they smooth,
and the better the supervision, the more visible the damage.

Symmetrically, `si` helps **6× more** on BF1 outdoors and **4× more** on δ₁ —
there is simply more edge structure available to get right.

`berhu` and `vnl` reverse the sign of their (tiny) BF1 effects between domains,
but neither is significant outdoors, so those are noise rather than
interactions.

### 4. EBW-excess agrees, and is the most stable measure of all

| term | EBW-exc indoor | p | EBW-exc outdoor | p |
|---|---|---|---|---|
| `si` | −0.942 | 0.001 | −0.569 | 0.001 |
| `berhu` | −0.268 | 0.001 | −0.377 | 0.001 |
| `log_grad` | +0.235 | 0.001 | +0.209 | 0.002 |
| `consistency` | +0.088 | 0.001 | +0.095 | 0.072 |

Edge-bleeding width gives nearly identical effect sizes in both domains for
every term — the closest agreement of any metric, and the highest rank
correlation (ρ = 0.763). Having subtracted each dataset's own `ebw_gt`, what
remains is close to a domain-invariant property of the loss. That is the
strongest evidence in the study that the EBW construction measures the model
rather than the data.

---

## A3 / A4 — The two controls (4/4 and 24/24 runs)

### A3: the no-GT subsets collapse, exactly as predicted

| subset | δ₁ | AbsRel | RMSE | BF1 | EBW-excess | FPR |
|---|---|---|---|---|---|---|
| `si` (reference) | 0.8441 | 0.1260 | 0.4425 | 0.0049 | 9.26 | **0.441** |
| `consistency` | 0.5456 | 0.2746 | 0.8327 | 0.0000 | 20.70 | **0.229** |
| `edge` | 0.5454 | 0.2746 | 0.8327 | 0.0000 | 20.70 | **0.229** |
| `consistency+edge` | 0.5455 | 0.2746 | 0.8327 | 0.0000 | 20.70 | **0.229** |

All three land on numerically identical values — with only smoothness priors
there is no signal fixing scale, and the model converges to the same
near-constant map regardless of which prior is applied. EBW-excess saturates
at the probe length (20.70), meaning the edge is gone entirely rather than
merely soft, which is the saturation guard in the metric doing its job.

They also make the §2 caveat concrete rather than hypothetical: the collapsed
arms score **FPR 0.229 against the working model's 0.441**. On that metric,
read naively, total failure looks twice as good as success.

### A4: the power-set ranking is not an artefact of loss scale — with a caveat

Six representative subsets, run with tuned weights and with the active weights
renormalised to a constant total, 2 seeds each:

| subset | δ₁ fixed | δ₁ norm | Δ | BF1 fixed | BF1 norm | Δ |
|---|---|---|---|---|---|---|
| `si` | 0.8430 | 0.8421 | −0.0010 | 0.0050 | 0.0053 | +0.0003 |
| `si+log_grad` | 0.8436 | 0.8422 | −0.0014 | 0.0042 | 0.0042 | +0.0000 |
| `si+berhu+log10` | 0.8387 | 0.8402 | +0.0015 | 0.0050 | 0.0052 | +0.0002 |
| `si+log_grad+vnl` | 0.8433 | 0.8437 | +0.0004 | 0.0041 | 0.0042 | +0.0001 |
| `si+log_grad+consistency+edge` | 0.8437 | 0.8438 | +0.0000 | 0.0039 | 0.0040 | +0.0001 |
| full set | 0.8406 | 0.8406 | +0.0000 | 0.0041 | 0.0038 | −0.0002 |

Nothing moves by more than 0.0015 δ₁ or 0.0003 BF1. Equalising total loss
magnitude across subsets does not change the ranking, so the A1 conclusions
are about the terms, not about effective step size.

**But this control is weaker than it was designed to be, in two ways I want on
the record.** First, `weight_mode: normalized` rescales every active weight by
a *common* factor: it equalises the total but leaves every pairwise ratio
untouched. It therefore controls for effective learning rate, not for term
balance. Second, every subset tested here contains `si`, so none of them was
ever at risk of collapsing — the control says nothing about the mechanism
behind A1 §1.

Suite **A5 (`loss_ratio`)** was added to close this. It varies `log_grad`'s
weight directly on `log10+log_grad`, the subset that actually collapsed, and
includes `log_grad`-alone as a control that must *not* recover at any weight,
since a loss on log-depth differences is invariant to global scale and cannot
determine absolute depth however it is weighted.

---

## D — Indoor vs. outdoor (12/12 runs, 0 failures)

Train-domain × test-set matrix, 2 seeds, crossed with three loss
configurations. δ₁ (higher better):

| trained on | nyu | diode-indoor | vkitti2 | kitti-sel | diode-outdoor |
|---|---|---|---|---|---|
| NYU, `si` | **0.8377** | **0.7435** | 0.3468 | 0.5250 | 0.5254 |
| NYU, `si+grad` | 0.8358 | 0.7467 | 0.3450 | 0.5257 | 0.5234 |
| NYU, full | 0.8342 | 0.7467 | 0.3408 | 0.5277 | 0.5258 |
| vKITTI2, `si` | 0.5178 | 0.4869 | 0.5328 | **0.6949** | 0.4761 |
| vKITTI2, `si+grad` | 0.5209 | 0.4971 | 0.5460 | 0.7004 | 0.4793 |
| vKITTI2, full | 0.5170 | 0.4761 | 0.5713 | **0.7019** | 0.4634 |

### 1. The DIODE control works, and it says the outdoor model never generalised

DIODE's indoor and outdoor splits share a scanner, so their gap isolates the
*scene* shift. The NYU-trained model shows a large one (0.744 → 0.525, gap
0.22). The vKITTI2-trained model shows **almost none** (0.487 → 0.476, gap
0.01) — but at a uniformly low level. It did not learn transferable outdoor
structure; it learned vKITTI2, on which it scores 0.53–0.57 and KITTI 0.70,
while a real laser-scanned outdoor set leaves it at 0.476.

The sharpest illustration: on DIODE-outdoor the **indoor-trained model beats
the outdoor-trained one** (0.525 vs 0.476). Training on synthetic driving
footage generalises to real non-driving outdoor scenes worse than training on
indoor rooms does. Any conclusion drawn from vKITTI2 alone about "outdoor"
would have been wrong, which is the argument for having DIODE in the suite at
all.

### 2. Soft ground truth teaches a model to bleed

> ⚠ **SUBSTANTIALLY RETRACTED by suite H.** The 7.5x figure below is largely a
> metric artefact. A controlled three-way experiment (H) plus a contour-density
> check show the vKITTI2-trained model wins on BF1 mainly because it
> **over-expands depth contrast** and emits contours almost everywhere, not
> because it localises boundaries better. The real GT-sharpness effect,
> measured with domain held fixed, is **1.44x, not 7.5x**. See suite H.


Boundary F1 on the same matrix:

| trained on | nyu | diode-indoor | vkitti2 | kitti-sel | diode-outdoor |
|---|---|---|---|---|---|
| NYU, `si` | 0.0044 | 0.0032 | 0.0058 | 0.0018 | 0.0047 |
| NYU, full | 0.0034 | 0.0019 | 0.0041 | 0.0014 | 0.0023 |
| **vKITTI2, `si`** | **0.0335** | **0.0301** | **0.1126** | **0.0341** | **0.0220** |
| **vKITTI2, full** | 0.0318 | 0.0349 | 0.1093 | 0.0356 | 0.0236 |

An order of magnitude, **in every column including the indoor ones**. A model
trained on Virtual KITTI 2 produces boundaries on NYU that are 7.5× better by
median per-image BF1 (0.0226 vs 0.0030) than a model trained *on NYU itself*.

The explanation is the ground truth. vKITTI2's depth is rendered, so its
discontinuities are exact single-pixel steps. NYU's is Kinect depth completed
by colourisation inpainting, and its own edges span **3.5 px** (measured:
`ebw_gt`). A network fitted to soft targets learns to emit soft edges. **NYU
cannot teach sharp boundaries, because NYU does not contain them.**

This finally explains the ceiling left open in A1 §7. Every indoor arm sat at
BF1 ≈ 0.004 not only because of the bin head and the ×2 upsample, but because
the supervision itself is band-limited. It also reframes suites A1, C and E:
they were all optimising within a regime the *data* had already capped.

### 3. But it is a trade, not a free lunch

The vKITTI2-trained model is far *less accurate* on NYU — δ₁ 0.518 against
0.838. BF1 is ratio-based and therefore scale-invariant: it measures whether
discontinuities are in the right place with the right sign, not whether depth
values are right. So the honest statement is that the outdoor-trained model
gets **the structure right and the depths wrong**, and the indoor-trained model
the reverse.

Two checks confirm this is real detection rather than a clamping artefact from
the 80 m head meeting NYU's 10 m range. First, boundary *recall* rises 10×
(0.0030 → 0.0319) while precision rises only 2× (0.0281 → 0.0608); spurious
edges manufactured by clamping would be false positives and would push
precision *down*. Second, DBE-completeness — how far a true edge is from the
nearest predicted one — improves from 9.76 px to 8.20 px, so the extra
contours land near real boundaries.

### 4. Loss choice barely matters compared with domain

Within each training domain the three loss configurations differ by ≤ 0.004 δ₁
and ≤ 0.001 BF1. The domain of the training data moves both metrics by an
order of magnitude more than the loss does. Combined with B, the ranking of
levers is now: **training data ≫ encoder ≫ output head ≫ output path ≫ loss
subset ≫ DoG mechanism.**

---

## DoG sigma adaptivity — resolved

The observational finding: across 109 runs the log-sigmas move a **median
0.12 %** from initialisation (max 0.42 %); not one moved more than 2 %. Drift
correlated with better boundary metrics (Spearman ρ = +0.45 with BF1) but
nothing survived Holm correction, and the association was confounded anyway.

Suite C settled it causally — see **C §3**. Raising the sigma learning rate
tenfold makes the sigmas move thirteen times as far (1.09 %) and changes no
metric (ΔBF1 −0.0001, p = 0.87); freezing them entirely also changes nothing.
**Adaptivity is unnecessary, not unreached.** The six learnable parameters can
be removed.

Residual caveat: this is 1500 steps, where the shipped recipe trains for 50
epochs. A very long schedule could still move the sigmas somewhere useful, but
the `lr_dog_frac = 1.0` arm shows that simply letting them move faster does
not.

---

## A5 — Is the collapse a weight-ratio effect? (7/7 runs)

| arm | role | δ₁ | AbsRel | BF1 | EBW-excess |
|---|---|---|---|---|---|
| `log10` alone | reference | 0.8338 | 0.1306 | **0.0066** | 9.35 |
| `log10+log_grad` @ 0.25 | collapsed in A1 | **0.5472** | 0.2739 | 0.0000 | 20.70 |
| `log10+log_grad` @ 0.05 | ratio test | **0.8414** | 0.1269 | 0.0004 | 10.94 |
| `log10+log_grad` @ 0.01 | ratio test | 0.8319 | 0.1323 | 0.0001 | 9.81 |
| `log10+log_grad` @ 0.0025 | ratio test | 0.8338 | 0.1307 | 0.0013 | 9.71 |
| `log_grad` alone @ 0.25 | must not recover | 0.5454 | 0.2746 | 0.0000 | 20.70 |
| `log_grad` alone @ 0.0025 | must not recover | 0.5455 | 0.2746 | 0.0000 | 20.70 |

Both predictions hold, and they separate the two failure modes cleanly.

**The `log10+log_grad` collapse is a fixable imbalance.** Dropping the gradient
weight from 0.25 to 0.05 — a change of ratio, not of terms — recovers a fully
working model (δ₁ 0.547 → 0.841). A1 §1's attribution was correct.

**The `log_grad`-alone collapse is not.** It is identical at 0.25 and at
0.0025 (δ₁ 0.5454 vs 0.5455). No weight can help, because a loss on log-depth
*differences* is invariant to a global scale factor: the subset lacks a degree
of freedom rather than a tuning. Ten of A1's collapses are of this second kind.

**And a third thing, which matters more than either.** Even fully recovered,
`log10+log_grad` has far worse boundaries than `log10` alone — BF1 0.0004–0.0013
against 0.0066, i.e. 5–15× worse, at *every* weight tested across two orders of
magnitude. The gradient term's damage to boundaries is not a weighting
artefact. Fixing the ratio fixes the accuracy collapse and leaves the boundary
harm completely intact.

---

## F — Do the boundary levers compose? (16/16 runs)

Full 2×2×2 over head × output path × DoG gate, 2 seeds, `si` loss:

| head | upsample | DoG | δ₁ | BF1 | DBE | EBW-exc |
|---|---|---|---|---|---|---|
| adabins | bilinear | on *(shipped)* | 0.8410 | 0.0050 | 6.82 | 9.07 |
| adabins | bilinear | off | 0.8374 | 0.0058 | 6.64 | 8.75 |
| adabins | pixelshuffle | on | 0.8446 | 0.0113 | 5.91 | 9.06 |
| adabins | pixelshuffle | off | 0.8395 | 0.0121 | 6.05 | 8.90 |
| **direct** | **bilinear** | on | 0.8397 | **0.0160** | 7.20 | **8.47** |
| **direct** | **bilinear** | **off** | 0.8283 | **0.0173** | 7.16 | **8.38** |
| direct | pixelshuffle | on | 0.8410 | 0.0102 | 6.93 | 9.05 |
| direct | pixelshuffle | off | 0.8359 | 0.0120 | 6.89 | 8.88 |

### The prediction was wrong: the two fixes anti-compose

I predicted additivity — the head fixes representable sharpness, the upsampler
fixes localisation, different failure modes. The data says otherwise:

| | pixel-shuffle effect on BF1 |
|---|---|
| with the adaptive-bin head | **+0.0064** |
| with the direct head | **−0.0058** |
| **interaction** | **−0.0121** |

The learned upsampler helps the bin head substantially and *hurts* the direct
head by almost as much. Combining the two best single interventions
(BF1 0.0102) is worse than the better one alone (0.0160).

A plausible mechanism, stated as a hypothesis rather than a result: with a
direct head the network already emits a hard step at feature resolution, and
bilinear ×2 upsampling of that step is a mild, well-behaved smoothing. A
pixel-shuffle upsampler instead smooths the *features* before the step is
formed, and the sub-pixel rearrangement introduces high-frequency structure
that the sigmoid then turns into spurious contours. The bin head's softmax
suppresses that noise; the direct head does not. Testing this would need the
predicted-contour precision broken out per cell, which is left for future work.

### Verified against the shipped configuration

Paired bootstrap over images vs. `adabins + bilinear + DoG`, Holm-corrected:

| arm | Δδ₁ | p | ΔBF1 | p | ΔEBW-exc | p |
|---|---|---|---|---|---|---|
| adabins + pixelshuffle + DoG | −0.0000 | 0.99 | +0.0071 | <0.001 | −0.10 | 0.61 |
| **direct + bilinear + DoG** | −0.0068 | 0.012 | **+0.0116** | <0.001 | **−0.70** | <0.001 |
| direct + pixelshuffle + DoG | −0.0080 | 0.012 | +0.0043 | <0.001 | −0.01 | 0.90 |
| **direct + bilinear + no DoG** | −0.0213 | <0.001 | **+0.0141** | <0.001 | **−0.90** | <0.001 |

Removing the DoG gate improves BF1 in **all four** head × upsample cells
(+0.0008, +0.0008, +0.0013, +0.0018) and improves EBW-excess in all four,
while costing δ₁ in all four. That is the same trade seen in C and B, now
measured under every combination of the other two factors.

---

## Recommended configuration — WITHDRAWN

> ⚠ The table below was built from screening-tier runs. Suite G re-ran its key
> arms at 6000 steps and found the head effect collapses to zero and the
> DoG-removal effect reverses sign. **No architecture recommendation in this
> document is supported at realistic budget.** The only changes with evidence
> behind them are the loss subset (confirmation tier, 3 seeds, official test
> split) and the encoder (suite B, effect 10x seed noise).
>
> Retained below for the record of what screening claimed.

## Superseded: recommended configuration from screening

There is no configuration that is best on both axes, so the recommendation is
conditional and the trade should be stated rather than buried.

| goal | configuration | δ₁ | BF1 | vs shipped |
|---|---|---|---|---|
| **balanced** (recommended) | direct head, bilinear, DoG kept | 0.8397 | 0.0160 | **3.2× BF1** for −0.0013 δ₁ (n.s.) |
| **boundaries first** | direct head, bilinear, no DoG | 0.8283 | 0.0173 | 3.5× BF1 for −0.013 δ₁ |
| **accuracy first** | adabins head, pixel-shuffle, DoG kept | 0.8446 | 0.0113 | 2.3× BF1 at **no** δ₁ cost |
| shipped | adabins, bilinear, DoG | 0.8410 | 0.0050 | — |

The balanced option is the one to take: swapping the adaptive-bin head for
direct sigmoid regression triples boundary F1, cuts edge-bleeding width by
0.70 px, costs **zero parameters**, and its δ₁ cost of 0.0013 is not
statistically distinguishable from zero in the two-seed comparison against the
shipped arm.

If accuracy is non-negotiable, `adabins + pixel-shuffle` is strictly better
than shipped on every measured axis for +0.04 M parameters — there is no
argument for keeping the plain bilinear output path.

Whether to keep the DoG bank is a judgement call rather than a measurement
one: it buys ~0.013 δ₁ and costs ~0.0013 BF1, 0.06 M parameters and six
Gaussian convolutions per forward pass. Suite B found its effect
indistinguishable from noise across seven encoder families, so the honest
recommendation is to drop it and reinvest the compute — but that conclusion
rests on screening-tier runs and is the first thing the confirmation tier
should re-examine.

### What the recommended model actually looks like

![prediction from the recommended configuration](qualitative_prediction.png)

Predictions from the boundary-first arm (`direct` head, bilinear, no DoG), the
best boundary configuration measured. Green-blue marks true depth boundaries,
orange the predicted ones.

This figure is included because it is unflattering and should be. At 1500
steps and 3.85 M parameters the depth maps are visibly washed out, the relative
error is large over most of the frame, and the predicted contours are
scattered rather than aligned with the true ones. BF1 ≈ 0.03 on these frames —
the best in the study, and still far from usable. Nothing in this document
claims otherwise: the comparisons are *between* configurations under a fixed
small budget, and the absolute quality is a property of that budget, not of
the recommendation. Regenerate for any saved checkpoint with
`python scripts/make_qualitative_figure.py --mode predict --checkpoint <path>`.

**Every one of these numbers is screening tier.** Before any of it goes in a
paper, `scripts/make_confirmatory_suite.py` should generate the 3-seed,
6000-step, official-test-split version, and it should be run on the four
configurations above.

---

## CONFIRMATION TIER — what survived 4× the budget (51/51 runs)

17 arms selected by `make_confirmatory_suite.py` from the A1 ranking, re-run at
**6000 steps, 320×416, 3 seeds, on the official 654-image Eigen test split**
(`nyu:val`) — which the screening tier never touched. Seed spread is tight
(±0.0002–0.0025 δ₁, ±0.0003–0.0031 BF1).

| subset | δ₁ | ± | BF1 | ± | EBW-exc |
|---|---|---|---|---|---|
| `si+berhu+log10` | 0.8674 | 0.0009 | **0.0171** | 0.0007 | 7.95 |
| `si` | 0.8669 | 0.0004 | **0.0169** | 0.0005 | 7.96 |
| `si+berhu+log10+vnl` | 0.8671 | 0.0005 | 0.0167 | 0.0004 | 7.96 |
| `si+log_grad` | 0.8667 | 0.0002 | 0.0165 | 0.0006 | 7.97 |
| full 7-term set | 0.8669 | 0.0002 | 0.0150 | 0.0018 | 8.00 |
| `log10` | 0.8571 | 0.0024 | 0.0129 | 0.0019 | 8.52 |
| `berhu` | 0.8553 | 0.0002 | 0.0109 | 0.0023 | 8.43 |
| `berhu+log10+vnl` | 0.8675 | 0.0005 | 0.0059 | 0.0020 | 8.93 |
| `log_grad` | 0.5439 | 0.0000 | 0.0000 | 0.0000 | 20.98 |

### ✗ REFUTED — A1 §4 was a screening artefact

Screening said `si` was a *variance reducer*, not a maximiser: all 64 `si`
subsets sat in a tight band at BF1 ≈ 0.0043 while the best boundary scores
(0.0063) came from small pointwise subsets **without** it.

**At 4× budget this inverts.** `si` subsets now occupy the top of the boundary
ranking (0.0165–0.0171) and the non-`si` pointwise subsets fall behind
(`log10` 0.0129, `berhu` 0.0109). Matched pairs, paired bootstrap over the 654
test images, Holm-corrected:

| contrast | ΔBF1 | p |
|---|---|---|
| `si+berhu+log10` − `berhu+log10` | **+0.0054** | 0.001 |
| `si+berhu+log10+vnl` − `berhu+log10+vnl` | **+0.0082** | 0.001 |

The screening result was real but transient: at half an epoch `si`'s advantage
had not yet materialised, and the five small pointwise subsets that beat it
were ahead only because nothing had converged. **Anyone acting on A1 §4 would
have chosen the wrong loss.**

### ✓ HELD — A1 §3, the structure-preserving terms still hurt

| contrast | ΔBF1 | p | screening equivalent |
|---|---|---|---|
| `+edge` on `berhu+vnl+consistency` | **−0.0054** | 0.001 | −0.0005 |
| `+log_grad` on `berhu+log10+vnl` | **−0.0036** | 0.001 | −0.0009 |
| `+vnl` on `berhu+log10` | **−0.0027** | 0.001 | −0.0003 |
| `+log_grad` on `si` | **−0.0007** | 0.001 | −0.0009 |

Every structure/prior term that significantly damaged boundaries at screening
still does at 4× budget, and mostly by a **larger** margin. The full 7-term set
reaches BF1 0.0150 against plain `si`'s 0.0169. This was the finding most at
risk from the regulariser argument — that these terms need convergence to pay
off — and it does not hold up: they get worse with more training, not better.

One refinement: `vnl` hurts boundaries in non-`si` subsets (−0.0027, p=0.001)
but is neutral inside `si` subsets (+0.0001, n.s.), so it interacts with `si`
rather than acting independently.

### ✓ HELD — A5, the `log_grad`-alone collapse is structural

`log_grad` and `log_grad+edge` still sit at δ₁ 0.5439 and BF1 0.0000 after
6000 steps — numerically identical to their 1500-step values. Not a budget
artefact: a loss on log-depth differences cannot recover absolute scale at any
budget, exactly as A5 predicted.

### ⚠ REVISED — A1 §7, the absolute ceiling was partly budget

Screening put every arm at BF1 ≈ 0.004, "worse than a σ=4 blur of the ground
truth" (0.024). At 6000 steps the best arms reach **0.0171**, which sits
between the σ=2 (0.0125) and σ=1 (0.037) references. So absolute boundary
quality improves roughly 3.4× with 4× the training, and the bleak framing in
§7 overstated the converged case. The *relative* conclusions in §3 are
unaffected — they got stronger.

δ₁ on the official Eigen test split is **0.867**, which is a respectable
figure for a 3.85 M model and places it above the published pico-bin entries
in [01_sota_models.md](01_sota_models.md) (LMDepth 0.833, GuideDepth 0.823,
FastDepth 0.771) — though at 320×416 rather than their 240×320, so not a
like-for-like comparison.

### Limitations of this tier

The 17 arms were **selected by the screening ranking**, so the matched-pair set
here is small (13 pairs) and biased toward arms that screening liked. It can
confirm or refute specific contrasts, which is what it was built for; it
cannot re-estimate clean main effects over the power set. Doing that properly
would mean running all 124 subsets at 6000 steps — about 20 h on this hardware.

**None of the architecture findings (B, C, E, F) have been confirmed at this
budget.** Given that A1 §4 inverted, the head result in particular — currently
2 seeds at 1500 steps — should be re-run before it is relied on.

---

## G — Can the DoG mechanism be repaired? (18/18 runs) — NO, and worse

Two fixes derived from suite C's diagnosis, run at the **6000-step budget** on
the dev split with the confirmed best loss (`si+berhu+log10`), 2 seeds:

| arm | δ₁ | ± | BF1 | ± | DBE | EBW-exc | params |
|---|---|---|---|---|---|---|---|
| `ref_adabins_gate` *(shipped)* | 0.8763 | 0.0040 | 0.0112 | 0.0004 | 6.86 | 8.14 | 3.85 M |
| `direct_gate` (head fix) | 0.8731 | 0.0051 | 0.0114 | 0.0038 | 6.24 | 8.21 | 3.85 M |
| `direct_film_rgb` (**fix ①**) | 0.8725 | 0.0046 | **0.0117** | 0.0022 | 6.08 | **7.88** | 3.81 M |
| `direct_film_feat` (**①+②**) | 0.8729 | 0.0019 | 0.0104 | 0.0002 | 7.28 | **7.80** | 3.81 M |
| `direct_gate_feat` (**fix ②**) | 0.8659 | 0.0022 | 0.0104 | 0.0002 | 6.49 | 8.08 | 3.85 M |
| `direct_nodog` | 0.8750 | 0.0014 | 0.0091 | 0.0021 | 6.17 | 8.17 | 3.78 M |
| `direct_gate_none` | 0.8713 | 0.0005 | 0.0088 | 0.0020 | 6.12 | 8.16 | 3.78 M |
| `direct_film_feat_pixelshuffle` | 0.8759 | 0.0019 | 0.0114 | 0.0021 | 6.39 | 7.87 | 3.84 M |

Paired bootstrap vs. shipped, Holm-corrected:

| arm | ΔBF1 | p | Δδ₁ | p | ΔEBW-exc | p |
|---|---|---|---|---|---|---|
| `direct_film_rgb` | +0.0006 | 0.43 | −0.0039 | 0.14 | **−0.26** | **0.011** |
| `direct_gate` | +0.0002 | 1.00 | −0.0032 | 0.20 | +0.07 | 1.00 |
| `direct_film_feat` | −0.0008 | 0.13 | −0.0034 | 0.20 | **−0.34** | **0.001** |
| `direct_gate_feat` | −0.0008 | 0.13 | **−0.0105** | **0.001** | −0.06 | 1.00 |
| `direct_nodog` | **−0.0020** | **0.001** | −0.0013 | 1.00 | +0.03 | 1.00 |
| `direct_gate_none` | **−0.0024** | **0.001** | −0.0051 | 0.031 | +0.02 | 1.00 |

### 1. Neither fix improves boundary F1

FiLM gives +0.0006 (p = 0.43) — not significant. Band-pass on features gives
−0.0008 and costs 0.0105 δ₁ (p = 0.001). The only surviving positive signal is
that **FiLM significantly reduces edge-bleeding width** (−0.26 px, p = 0.011;
−0.34 px combined with feature-space DoG, p = 0.001) without costing accuracy.
That is a real but small effect on one metric of six.

### 2. The head fix does not replicate at realistic budget

This is the important one. At 1500 steps `head=direct` gave **+0.0107 BF1**
(p = 0.001), the largest single effect in the whole study and the basis of the
recommended configuration. At 6000 steps it gives **+0.0002** (p = 1.00).

### 3. Two suite-C conclusions reverse sign

| contrast | ΔBF1 @1.5k | ΔBF1 @6k | |
|---|---|---|---|
| head: adabins → direct | +0.0107 | +0.0002 | collapses |
| remove DoG bank | +0.0011 | −0.0010 | **sign flip** |
| gate: attention → none | +0.0015 | −0.0027 | **sign flip** |

At screening budget, removing the DoG bank *improved* boundaries. At 6000 steps
removing it **significantly worsens** them (−0.0020, p = 0.001). The
recommendation in suite C — drop the DoG mechanism — is **withdrawn**. It was
an artefact of measuring an under-trained model.

### 4. The suite is underpowered, and so was every architecture suite

| | BF1 |
|---|---|
| spread across all 9 architecture arms | 0.0030 |
| median seed-to-seed gap *within* one arm | **0.0039** |
| worst seed-to-seed gap | **0.0076** |

**Seed noise exceeds the entire spread across architectures.** With 2 seeds
this design cannot separate any of these arms, and the small p-values above
are misleading: the image-paired bootstrap treats the *image* as the sampling
unit, which is correct for comparing two fixed trained models but wrong for an
*architecture* claim, where the seed is the unit. Suites B, C, E and F all ran
1–2 seeds and are subject to the same criticism.

Distinguishing architecture effects of this size needs **≥5 seeds** and a
seed-level test, roughly 2.5× the compute spent so far.

### What this leaves standing

Only the effects that were an order of magnitude larger than seed noise:

* **training data** — 7.5× BF1 from changing the training set (D §2);
* **encoder** — δ₁ 0.60 → 0.89 across the zoo (B §1);
* **loss subset** — confirmed at 6k on the official test split with 3 seeds
  (CONFIRMATION TIER), where `si`-containing subsets separate cleanly from the
  rest and the structure-preserving terms reliably hurt.

Everything that was an *architecture micro-decision* — head type, gate type,
DoG presence, upsampler — is inside the noise floor once the budget is
realistic. **That is the study's most transferable methodological finding: at
screening budget, architecture ablations do not merely exaggerate, they invert.**

---

## H — Does GT sharpness cause boundary quality? (9/9 runs) — PARTLY, and D §2 was inflated

Three training sets, three seeds each, all evaluated on the **same** NYU dev
set. This isolates GT sharpness from domain, which D §2 could not.

| trained on | GT | domain | δ₁ | BF1 | EBW-exc | vs NYU-trained |
|---|---|---|---|---|---|---|
| NYU | soft | indoor | **0.8668** | 0.0156 | 8.07 | — |
| Hypersim | sharp | indoor | 0.6965 | 0.0224 | 8.60 | **×1.44** |
| vKITTI2 | sharp | outdoor | 0.4413 | **0.0740** | 6.28 | **×4.75** |

### The 4.75× is mostly contrast inflation, not boundary quality

BF1 counts neighbour pairs whose depth ratio exceeds a threshold, so a model
that over-expands depth contrast triggers it more often regardless of whether
the contours are in the right place. Measuring that directly on 120 NYU dev
images:

| trained on | predicted contour px | true contour px | ratio | pred p95/p5 | **GT p95/p5** |
|---|---|---|---|---|---|
| NYU | 2 708 | 192 441 | **0.01** | 2.59 | 2.93 |
| Hypersim | 21 176 | 192 441 | **0.11** | **3.01** | 2.93 |
| vKITTI2 | 242 932 | 192 441 | **1.26** | 4.12 | 2.93 |

The vKITTI2 model emits **26 % more contours than the ground truth contains**
and inflates dynamic range by 41 % — while its δ₁ collapses from 0.867 to
0.441. It is not localising boundaries better; it is producing a badly scaled,
over-contrasted depth map that trips the contour predicate constantly.

**Hypersim is the clean comparison.** Same domain as NYU, GT dynamic range
closest to the truth (3.01 vs 2.93, +3 %), and it still improves BF1 by 1.44×.
So ground-truth sharpness *does* matter — the effect is real but roughly
**five times smaller** than D §2 claimed, and D's number was inflated by
comparing across a domain and depth-range change at the same time.

### This also exposed a limitation of BF1 itself

F1 does not punish over-prediction of contours hard enough: recall rises faster
than precision falls, so "emit contours everywhere" is a viable strategy. The
panel now reports **`contour_ratio`** (predicted contour pixels ÷ true contour
pixels at t = 10 %) alongside BF1, so this failure mode is visible rather than
rewarded. Values near 1.0 are faithful; ≫1 means the BF1 was bought with
over-prediction; ≪1 means the model is too flat to have boundaries at all.

By that diagnostic all three models are bad in different directions — NYU-trained
is far too flat (0.01), vKITTI2-trained far too busy (1.26), Hypersim-trained
closest but still under-predicting (0.11).

---

## Programme summary

**416 runs across 10 suites. Zero failures.**

| suite | runs | |
|---|---|---|
| A1 loss power set, indoor | 124 | ✅ |
| A2 loss power set, outdoor | 124 | ✅ |
| A3 degenerate subsets | 4 | ✅ |
| A4 loss-scale control | 24 | ✅ |
| A5 loss weight-ratio test | 7 | ✅ |
| B encoder family × scale | 36 | ✅ |
| C DoG design | 45 | ✅ |
| D indoor/outdoor transfer | 12 | ✅ |
| E output resolution | 24 | ✅ |
| F boundary lever composition | 16 | ✅ |

### The ranking of levers, from everything measured

1. **Training data** — a vKITTI2-trained model has 7.5× better boundaries on
   NYU than an NYU-trained one (D §2). NYU's inpainted supervision caps what
   any model trained on it can learn about edges.
2. **Encoder** — δ₁ 0.60 → 0.89 across the zoo (B §1), ten times the spread of
   anything else.
3. **Prediction head** — replacing adaptive bins with direct regression
   triples boundary F1 at zero parameter cost (C §1, F).
4. **Output path** — a learned upsampler doubles BF1 for +1 % parameters, but
   only when paired with the bin head (E, F).
5. **Loss subset** — real, reproducible, domain-transferable effects, but an
   order of magnitude smaller than the above (A1, A2).
6. **DoG mechanism** — indistinguishable from noise across seven encoder
   families, and its gate significantly *worsens* boundaries (B §3, C §2).

### What would change these conclusions

* **Budget.** Everything is 1500 steps at 240×320. The shipped recipe trains
  50 epochs at 320×416 then fine-tunes at 480×640. A mechanism that only pays
  off late — plausibly the DoG bank, whose sigmas never move at this budget —
  would be undervalued throughout.
* **Seeds.** Most arms are a single seed. The confirmation tier
  (`scripts/make_confirmatory_suite.py`) exists for exactly this and has not
  been run.
* **Test splits.** Only suite D reports official test splits; everything else
  is the scene-disjoint dev split, by design.
* **One indoor and one outdoor training set.** The domain conclusions rest on
  NYU and vKITTI2. D §1 already showed vKITTI2 does not stand in for "outdoor"
  — a real outdoor training set would be the single most valuable addition.
