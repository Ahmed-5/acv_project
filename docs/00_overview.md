# DoGDepthNet ablation study — overview

DoGDepthNet is a 3.85 M-parameter monocular depth network: an EfficientNet-B0
encoder, a learnable Difference-of-Gaussians bank whose responses gate the
skip connections of two parallel depth-wise-separable decoders, and an
AdaBins-lite bin-regression head.

This directory adds the experimental apparatus needed to turn that into a
paper: an environment bootstrap, a survey of what the model is competing
against, a defensible benchmark suite, a boundary-metric panel that can
actually measure edge bleeding, and four ablation studies covering losses,
encoders, DoG design, output resolution and the indoor/outdoor split.

## Documents

| File | Contents |
|---|---|
| [01_sota_models.md](01_sota_models.md) | The model landscape from 0.9 M to 1.4 B parameters, in five size bins, with the peer group DoGDepthNet actually competes in |
| [02_datasets_benchmarks.md](02_datasets_benchmarks.md) | Benchmark selection criteria, the seven-dataset suite, and why several well-known datasets are excluded |
| [03_ablation_protocol.md](03_ablation_protocol.md) | The experimental contract: what is held fixed, screening vs. confirmation, statistics, the edge-bleeding metric definitions and their calibration |
| [05_results.md](05_results.md) | Measured results (machine-generated; re-run `scripts/update_results_doc.py`) |
| [06_findings.md](06_findings.md) | What the results mean, and what they do not support yet |
| `backbone_zoo.json` | Measured parameter counts, feature geometry and latency for all 29 encoders |
| `edge_metric_calibration.json` | Metric response to controlled GT degradation on real data |

## Code

```
scripts/
  setup_env.sh                 environment bootstrap + verification + lockfile
  download_datasets.sh         dataset registry and resumable downloader
  verify_backbones.py          builds every encoder, measures it, writes backbone_zoo.json
  calibrate_edge_metrics.py    measures metric dynamic range on real GT
  make_confirmatory_suite.py   turns screening results into the confirmation suite
  make_qualitative_figure.py   the figures that explain the metric panel
  analyze_sigmas.py            do the "learnable" DoG sigmas actually move?
  update_results_doc.py        regenerates docs/05_results.md from the run records
  run_all_suites.sh            runs the whole programme in priority order, resumable

ablations/
  metrics.py       depth metrics + the six-metric edge-bleeding panel
  losses.py        seven loss terms as an addressable registry; power-set enumeration
  backbones.py     29-encoder zoo (7 families x 5 size bins) + resolution-agnostic encoder
  models.py        DoGDepthNet with every design decision exposed as a switch
  datasets.py      NYU / vKITTI2 / KITTI / DIODE behind one interface, scene-disjoint dev splits
  engine.py        the training + evaluation loop, with the controls that make arms comparable
  run_ablation.py  suite expansion and multi-GPU scheduling
  analyze.py       aggregation, paired bootstrap, term main effects, LaTeX, plots
  suites/*.yaml    the five studies
  tests/           21 metric tests + 31 framework tests, all against known answers
```

## The five studies

**A — Losses.** All 124 non-empty subsets of the seven loss terms that contain
at least one ground-truth term, trained indoors *and* outdoors under identical
step budgets. Because the whole power set is available, each term's effect is
reported as a within-pair contrast averaged over all matched subset pairs,
which a one-at-a-time ablation cannot estimate. Two controls accompany it: the
three degenerate no-GT subsets, run to document that they collapse, and a
weight-renormalisation arm that tests whether the ranking is an artefact of
loss scale.

**B — Encoders.** 29 encoders spanning 0.93 M to 87.6 M parameters across
seven families, with the decoder width held constant so encoder capacity is
not confounded with decoder capacity, plus a matched no-DoG arm per family to
test whether the DoG mechanism keeps paying as the encoder grows.

**C — DoG design.** Ten one-factor-at-a-time studies (scale count, kernel
size, sigma learnability and initialisation, colour vs. luminance, injection
mechanism, branch count, head type, bin count, decoder width), a
gate × scale-count factorial, and the never-before-tested sigma learning rate.

**D — Domain.** A train-domain × test-domain matrix crossed with three loss
configurations, evaluated on DIODE — whose indoor and outdoor splits come from
the same laser scanner, so the measured gap is a property of the scenes rather
than of a change of sensor.

**E — Output resolution.** The decoder predicts depth at half resolution and
bilinearly upsamples it, which is a hard floor on boundary sharpness that no
loss can get under. Four output paths at matched parameter cost, crossed with
three loss configurations. Added *because* the loss study found every arm
pinned at BF1 ≈ 0.004 — see [06_findings.md](06_findings.md) §7.

## Why the edge-bleeding panel exists

On real NYU data, blurring the ground truth until boundary F1 falls from 1.000
to 0.024 moves δ₁ only from 1.000 to 0.993
(`docs/edge_metric_calibration.json`). Standard accuracy metrics cannot see
edge quality. The panel — BF1, DBE accuracy/completeness, edge-bleeding width,
flying-pixel ratio, edge/flat error ratio — can, and it distinguishes a *blurred*
edge from a *displaced* one, which matters because the two have different
architectural causes.

## Quick start

```bash
bash scripts/setup_env.sh
source env.sh
bash scripts/download_datasets.sh --all-core
python -m ablations.run_ablation --suite ablations/suites/smoke.yaml
```
