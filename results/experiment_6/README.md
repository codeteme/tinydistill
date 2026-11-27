# Experiment 6 results

Does the teacher's top-k carry most of the dark knowledge? Students learn NCKD (the teacher's distribution over non-target tokens) restricted to the teacher's top-k, k = 10 or 100. Two arms per k: renormalized over the set, dropping the mass outside it, and `_bucket`, which keeps that mass as one extra category. Setup as in `CLAUDE.md`: 33M teacher, 1M student from scratch, T = 2, λ = 0.5, β = 4, batch 8, 12,207 steps (50M tokens), seeds 0–2, on the course v6e. Metrics are in `experiment_6_full.json`.

## Validation loss

| Arm | Val loss (full file) | Teacher top-1 agreement | NCKD scale | Student's mass on teacher's top-10 / top-100 |
| --- | ---: | ---: | ---: | ---: |
| `baseline` (λ = 0) | 2.406 ± 0.003 | 0.544 | — | 0.15 / 0.33 |
| `nckd_only` (full NCKD) | 2.568 ± 0.020 | 0.516 | 2.79 | 0.30 / 0.54 |
| `top10_bucket` | 2.531 ± 0.044 | 0.525 | 1.05 | 0.36 / 0.69 |
| `top100_bucket` | 2.494 ± 0.049 | 0.524 | 1.75 | 0.32 / 0.59 |
| `top10` (renormalized) | 2.915 ± 0.007 | 0.523 | 1.00 | 0.06 / 0.17 |
| `top100` (renormalized) | 2.672 ± 0.014 | 0.531 | 1.84 | 0.08 / 0.15 |

Means ± SD over seeds 0–2. The last column is the share of the student's non-target probability (at T = 2) on the teacher's top-k set, from `split_at_T2`; the teacher's own share is 0.47 / 0.69.

No arm beats the baseline on validation loss, and full NCKD is worse than the baseline, so the recovery ratio is undefined. Of the distillation arms, the bucket arms come closest to the baseline.

## Story quality (Gemini judge)

Same protocol as Experiment 7 (`results/experiment_7/README.md`): the 50 frozen validation story starts, one sample per prompt and seed at T = 1 for up to 256 tokens, scored 1–10 by `gemini-3.8-flash` under `docs/gemini_judge_rubric.md`. All 900 stories were scored, with none missing.

| Arm | Grammar | Creativity | Consistency | Plot | Mean length (tokens) | Ending within 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` (λ = 0) | 3.03 ± 0.15 | 2.72 ± 0.21 | 2.63 ± 0.19 | 1.65 ± 0.20 | 158 | 83% |
| `nckd_only` (full NCKD) | 3.69 ± 0.24 | 3.05 ± 0.07 | 2.97 ± 0.25 | 2.07 ± 0.11 | 186 | 73% |
| `top10_bucket` | 3.57 ± 0.17 | 3.03 ± 0.08 | 3.09 ± 0.31 | 2.12 ± 0.07 | 163 | 83% |
| `top100_bucket` | 3.57 ± 0.22 | 2.96 ± 0.05 | 2.93 ± 0.10 | 1.97 ± 0.10 | 172 | 73% |
| `top10` (renormalized) | 1.03 ± 0.01 | 1.05 ± 0.01 | 1.19 ± 0.01 | 1.00 ± 0.00 | 168 | 81% |
| `top100` (renormalized) | 1.20 ± 0.07 | 1.21 ± 0.05 | 1.33 ± 0.08 | 1.01 ± 0.01 | 188 | 70% |
| 33M teacher (reference) | 7.83 ± 0.25 | 5.75 ± 0.14 | 7.60 ± 0.28 | 5.85 ± 0.16 | 172 | 80% |

Scores are the mean over seeds of each seed's mean over 50 stories, ± SD across seeds. The teacher row samples the pretrained TinyStories-33M with sampling seeds 0–2.

Paired differences on the same prompts (each prompt's score averaged over seeds), with 95% bootstrap intervals over prompts (`gemini_eval.paired_difference`):

| Comparison | Grammar | Creativity | Consistency | Plot |
| --- | ---: | ---: | ---: | ---: |
| `nckd_only` − `baseline` | +0.66 [+0.42, +0.89] | +0.33 [+0.17, +0.48] | +0.34 [+0.12, +0.57] | +0.41 [+0.25, +0.58] |
| `top10_bucket` − `baseline` | +0.53 [+0.30, +0.77] | +0.31 [+0.15, +0.48] | +0.46 [+0.24, +0.68] | +0.47 [+0.31, +0.63] |
| `top100_bucket` − `baseline` | +0.54 [+0.33, +0.73] | +0.24 [+0.09, +0.39] | +0.29 [+0.08, +0.51] | +0.32 [+0.19, +0.46] |
| `top10` − `baseline` | −2.01 [−2.20, −1.83] | −1.67 [−1.79, −1.55] | −1.45 [−1.60, −1.29] | −0.65 [−0.76, −0.55] |
| `top100` − `baseline` | −1.83 [−2.03, −1.65] | −1.51 [−1.63, −1.38] | −1.31 [−1.46, −1.15] | −0.65 [−0.75, −0.55] |
| `top10_bucket` − `nckd_only` | −0.13 [−0.32, +0.08] | −0.01 [−0.15, +0.13] | +0.12 [−0.10, +0.34] | +0.05 [−0.11, +0.21] |
| `top100_bucket` − `nckd_only` | −0.12 [−0.30, +0.05] | −0.09 [−0.23, +0.06] | −0.05 [−0.29, +0.20] | −0.09 [−0.27, +0.08] |

- **Story quality reverses the validation-loss ranking, as in Experiment 7.** Full NCKD has a worse validation loss than the baseline but writes better stories on every criterion.
- **The bucket arms keep all of full NCKD's gain, even at k = 10.** Neither differs from `nckd_only` on any criterion. For story quality, the teacher's top-10 plus one category for everything else carries what full NCKD transfers.
- **The renormalized arms break the student.** `top10` and `top100` write word salad and score near the floor of 1. The likely cause is that renormalizing leaves the mass outside the set unconstrained: their students put 0.06 and 0.15 of their non-target probability on the teacher's set (teacher: 0.47 and 0.69), below even the baseline. They still pick the teacher's top token about as often as the other arms, but sampling at T = 1 draws from the inflated tail.
- **All students are far from the teacher**, 3–5 points below it on every criterion.

**Caveat:** sampling at T = 1 only, the rubric's setting. A lower temperature or top-k sampling would hide much of the tail, so the renormalized arms in particular may look less broken there; that was not tested for Experiment 6. In Experiment 7, the same check at T = 0.7 closed most of the gap between arms and the baseline (`results/experiment_7/README.md`, "Sensitivity to sampling temperature"), so treat the differences above as T = 1 results. The T = 1 and T = 0.5 training runs (`experiment_6_t1.json`, `experiment_6_t05_pilot.json`) were not scored.

## Files

- `experiment_6_full.json`: the three-seed metrics, including `split_at_T2`.
- `experiment_6_t1.json`, `experiment_6_t1_pilot.json`, `experiment_6_t05_pilot.json`: the temperature runs.
- `topk_pilot_seed0.json`, `nckd_split_seed0.json`: the one-seed pilot.
- `results/gemini_judge/experiment_6/` and `results/gemini_judge/references/`: stories, scores and summaries.
- Checkpoints: `/mnt/group/experiment_6/runs/` in the group bucket.
