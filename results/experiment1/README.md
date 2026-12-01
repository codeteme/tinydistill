# Experiment 01 — Soft labels

## Scope

Three paired seeds compare hard-label training (`lambda = 0`) with classical KD
(`lambda = 0.5`, `T = 1`) for fresh TinyStories 1M and 3M students. A frozen
TinyStories-33M teacher is evaluated over the full vocabulary for one 50M-token
training pass.

## Main result

| Student | Hard labels: validation loss | Soft labels: validation loss | Soft-label gain |
| --- | ---: | ---: | ---: |
| 1M | 2.4110 ± 0.0122 | **2.3726 ± 0.0289** | −0.0384 paired mean |
| 3M | 2.0878 ± 0.0201 | **2.0360 ± 0.0224** | −0.0518 paired mean |

Soft labels win all six paired groups and improve teacher agreement. The gain is
small relative to added teacher compute.

## Artifacts

- `results_experiment1_50M.json` — per-run records.
- `history_experiment1_50M.json` — training traces.
- `experiment1_summary.csv` and `experiment1_figure.png` — report table and figure.
- `teacher_dark_knowledge.json`, `reference_points_experiment1.json`, and
  `a100_timing_experiment1.json` — diagnostics and compute references.

See [`docs/experiments.md`](../../docs/experiments.md).
