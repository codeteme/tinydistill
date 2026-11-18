# Experiment 4 full results

| Method | Validation loss (mean ± sample SD) | Perplexity (mean) | Teacher agreement (mean) |
| --- | ---: | ---: | ---: |
| Weak-teacher KD | **1.806 ± 0.025** | **6.087** | **0.785** |
| Teacher-free control | 1.862 ± 0.020 | 6.437 | 0.724 |

Each treatment was trained for one 50M-token pass with seeds 0–2. The matching
per-seed checkpoints and JSON records are retained in the project Drive folder;
this repository keeps the compact, reportable aggregate.
