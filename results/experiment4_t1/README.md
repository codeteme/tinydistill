# Experiment 04 — Weak teacher and controls (T=1)

## Scope

A TinyStories-1M teacher distills into a fresh 3M student. The three matched
arms are hard-label `baseline`, uniform-label-smoothing
`teacher_free_control`, and `weak_teacher` KD. Every arm uses a 50M-token pass,
seeds 0–2, context 512, batch size 8, 12,207 steps, and `T = 1`.

## Main result

| Method | Validation loss | Perplexity | Teacher agreement |
| --- | ---: | ---: | ---: |
| Weak-teacher KD | **1.747 ± 0.015** | **5.738** | **0.784** |
| Hard-label baseline | 1.759 ± 0.020 | 5.805 | 0.720 |
| Teacher-free control | 1.862 ± 0.004 | 6.434 | 0.722 |

Weak-teacher KD has the best mean on all three metrics. The small loss gap to
the hard-label baseline is descriptive rather than a significance claim.

## Artifacts

Each `*_seed*.json` file records the full configuration and metrics for one
seed; each `*_summary.csv` aggregates its three seeds. `teacher_reference.json`
records the frozen 1M teacher's evaluation. Checkpoints are kept locally but
are intentionally not committed.
