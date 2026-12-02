# Experiment 05 — Classical and decoupled KD (historical T=2)

This directory preserves the earlier T=2 aggregate. The current reportable T=1
run is in [`../experiment5_t1/`](../experiment5_t1/README.md).

## Scope

A frozen TinyStories-33M teacher trains fresh 1M students with classical KD,
TCKD-only, NCKD-only, and full DKD. Every treatment uses three seeds, one
50M-token pass, `T = 2`, `lambda_kd = 0.5`, `alpha_tckd = 1`, and `beta_nckd = 4`.

## Historical result

| Method | Validation loss | Perplexity | Teacher agreement |
| --- | ---: | ---: | ---: |
| Classical KD | **2.136 ± 0.016** | **8.465** | **0.581** |
| Full DKD | 2.211 ± 0.038 | 9.132 | 0.565 |
| TCKD-only | 2.240 ± 0.076 | 9.413 | 0.565 |
| NCKD-only | 2.247 ± 0.036 | 9.461 | 0.536 |

Classical KD is best on all reported metrics; full DKD improves on either
isolated term but does not beat classical KD here.

## Artifact

`experiment5_summary.csv` contains the historical three-seed aggregate.
