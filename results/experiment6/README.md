# Experiment 06 — Dark knowledge support

## Scope

This experiment tests full NCKD against top-10 and top-100 variants, either
renormalized or retaining omitted mass as one bucket. Fresh 1M students train
from a frozen 33M teacher for three seeds at `T = 2` over 50M tokens.

## Main result

| Arm | Full-file validation loss | Gemini story-quality outcome |
| --- | ---: | --- |
| Baseline | **2.406 ± 0.003** | Reference |
| Full NCKD | 2.568 ± 0.020 | Better than baseline on every criterion |
| Top-10 bucket | 2.531 ± 0.044 | Matches full NCKD quality |
| Top-100 bucket | 2.494 ± 0.049 | Matches full NCKD quality |
| Top-10 / top-100 renormalized | 2.915 / 2.672 | Degenerate generations |

No distillation arm improves validation loss over the baseline. The bucket
variants preserve useful story-quality signal; renormalizing away the tail
breaks generation.

## Artifacts

- `experiment_6_full.json` — three-seed metrics and NCKD split analysis.
- `experiment_6_t1*.json` and `experiment_6_t05_pilot.json` — temperature checks.
- `topk_pilot_seed0.json` and `nckd_split_seed0.json` — diagnostic runs.
- `../gemini_judge/experiment_6/` — completions and Gemini scores.

See [`docs/experiments.md`](../../docs/experiments.md).
