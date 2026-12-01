# Experiment 02 — Temperature sweep

## Scope

Three paired seeds sweep `T ∈ {1, 2, 4, 8}` for classical KD with
`lambda = 0.5`. Fresh TinyStories 1M and 3M students train for one 50M-token
pass against a frozen 33M teacher over the full vocabulary.

## Main result

| Student | Best temperature | Validation loss | Key comparison |
| --- | ---: | ---: | --- |
| 1M | **1** | **2.3779 ± 0.0209** | `T = 2`: 2.4894 ± 0.0183 |
| 3M | **1** | **2.0360 ± 0.0224** | `T = 2`: 2.1802 ± 0.0914 |

`T = 1` wins all six paired comparisons. Higher temperatures spread probability
mass across too much of the vocabulary; `T = 2` is the weakest setting.

## Artifacts

- `results_experiment2.json` — 24 per-run records.
- `experiment2_summary.csv` and `experiment2_figure.png` — report table and figure.
- `teacher_softening.json`, `reference_points.json`, and `a100_timing.json` — diagnostics.

See [`docs/experiments.md`](../../docs/experiments.md).
