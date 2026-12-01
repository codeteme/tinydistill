# Experiment 03 — Unseen-concept transfer

## Scope

Dog-related tokens are removed from every student-training story. A hard-label
control and a classical-KD student, both fresh TinyStories 1M models, train for
three paired seeds against a frozen 33M teacher.

## Main result

| Model | Dog log-probability | Dog top-1 rate | Dog mentions |
| --- | ---: | ---: | ---: |
| Control | −20.35 ± 0.92 | 0.0% | 0 / 1,128 |
| Distilled | **−5.99 ± 0.42** | 0.3% | 20 / 1,128 |
| Reference KD, trained with dogs | −2.39 ± 0.04 | 51.8% | 107 / 1,128 |

The distilled student transfers concept-specific information absent from hard
labels, while still underestimating the concept's base rate.

## Artifacts

- `experiment_3.json` — aggregate metrics and paired comparisons.
- `data_manifest.json` and `dog_filter_counts.json` — filtering provenance.
- `eval/` — per-model scores and generated-story mention counts.

See [`docs/experiments.md`](../../docs/experiments.md).
