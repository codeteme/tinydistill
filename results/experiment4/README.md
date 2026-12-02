# Experiment 04 — Weak teacher (historical T=2)

This directory preserves the earlier T=2 aggregate. The current reportable T=1
run, including the hard-label baseline, is in
[`../experiment4_t1/`](../experiment4_t1/README.md).

## Scope

A TinyStories-1M teacher distills into a fresh 3M student and is compared with a
teacher-free uniform-label-smoothing control. Each treatment uses three seeds,
a 50M-token pass, context 512, batch size 8, `T = 2`, and `lambda_kd = 0.5`.

## Historical result

| Method | Validation loss | Perplexity | Teacher agreement |
| --- | ---: | ---: | ---: |
| Weak-teacher KD | **1.806 ± 0.025** | **6.087** | **0.785** |
| Teacher-free control | 1.862 ± 0.020 | 6.437 | 0.724 |

Weak-teacher KD improves every reported metric over the matched control.

## Artifact

`experiment4_summary.csv` contains the historical three-seed aggregate.
