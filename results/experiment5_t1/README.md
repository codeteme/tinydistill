# Experiment 05 — Classical and decoupled KD (T=1)

## Scope

A frozen TinyStories-33M teacher trains fresh 1M students with `classical_kd`,
`tckd_only`, `nckd_only`, and full `dkd`. Every treatment uses a 50M-token
pass, seeds 0–2, context 512, batch size 8, 12,207 steps, `T = 1`,
`lambda_kd = 0.5`, `alpha_tckd = 1`, and `beta_nckd = 4`.

## Main result

| Method | Validation loss | Perplexity | Teacher agreement |
| --- | ---: | ---: | ---: |
| Classical KD | **2.016 ± 0.010** | **7.507** | **0.594** |
| Full DKD | 2.026 ± 0.013 | 7.583 | 0.585 |
| TCKD-only | 2.074 ± 0.042 | 7.960 | 0.580 |
| NCKD-only | 2.079 ± 0.030 | 7.996 | 0.564 |

Classical KD has the best mean on every reported metric. Full DKD improves on
either isolated term but does not surpass classical KD.

## Artifacts

Each `*_seed*.json` file records the full configuration and metrics for one
seed; each `*_summary.csv` aggregates its three seeds. Checkpoints are kept
locally but are intentionally not committed.
