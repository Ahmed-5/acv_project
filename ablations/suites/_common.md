Shared screening protocol (see docs/03_ablation_protocol.md for the rationale)

  resolution   240x320      half of NYU native; keeps 3:4 aspect
  batch        16
  steps        1500         SAME for every arm -- arms are matched on optimiser
                            steps, never on epochs
  schedule     OneCycle, pct_start 0.1, AdamW, wd 1e-5, grad-clip 1.0
  EMA          decay 0.999, Polyak warmup 400 steps; EMA weights are evaluated
  selection    nyu:dev / vkitti2:dev  (scene-disjoint held-out split)
  test         nyu:val (654 Eigen) and vkitti2:val touched only by the
               confirmatory suites
  seeds        screening 1 seed; confirmatory 3 seeds
