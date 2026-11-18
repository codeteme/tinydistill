# Experiment 5 full results

| Method | Validation loss (mean ± sample SD) | Perplexity (mean) | Teacher agreement (mean) |
| --- | ---: | ---: | ---: |
| Classical KD | **2.136 ± 0.016** | **8.465** | **0.581** |
| Full DKD | 2.211 ± 0.038 | 9.132 | 0.565 |
| TCKD-only | 2.240 ± 0.076 | 9.413 | 0.565 |
| NCKD-only | 2.247 ± 0.036 | 9.461 | 0.536 |

Each treatment was trained for one 50M-token pass with seeds 0–2. The matching
per-seed checkpoints and JSON records are retained in the project Drive folder;
this repository keeps the compact, reportable aggregate.
