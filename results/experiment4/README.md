# Experiment 04 — Weak teacher

## Scope

A TinyStories-1M teacher distills into a fresh 3M student and is compared with a
teacher-free uniform-label-smoothing control. Each treatment uses three seeds,
a 50M-token pass, context 512, batch size 8, `T = 2`, and `lambda_kd = 0.5`.

## Main result

| Method | Validation loss | Perplexity | Teacher agreement |
| --- | ---: | ---: | ---: |
| Weak-teacher KD | **1.806 ± 0.025** | **6.087** | **0.785** |
| Teacher-free control | 1.862 ± 0.020 | 6.437 | 0.724 |

Weak-teacher KD improves every reported metric over the matched control.

## Artifact

`experiment4_summary.csv` contains the reportable three-seed aggregate. See
[`docs/experiments.md`](../../docs/experiments.md) for the shared protocol.
