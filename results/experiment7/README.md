# Experiment 07 — Divergence for generation

## Scope

Fresh TinyStories-1M students are trained from a frozen 33M teacher with
classical forward KL, reverse KL on data, and reverse KL on student-generated
text with or without warmup. Every arm uses three seeds, 12,207 steps, and the
same 50M-token data budget.

## Main result

| Arm | Validation loss, 64 blocks | Gemini story-quality outcome |
| --- | ---: | --- |
| Classical KD | **2.016 ± 0.010** | Lowest quality at sampling `T = 1` |
| Reverse KL | 2.223 ± 0.016 | Better grammar than classical KD |
| On-policy, no warmup | 2.152 ± 0.011 | Best creativity, consistency, and plot |
| On-policy, warmup | 2.157 ± 0.013 | Matches no-warmup within one SD |

Forward KL is the only arm that beats the no-distillation baseline on validation
loss. Reverse KL and on-policy training improve sampled story quality at `T = 1`;
lowering sampling temperature to 0.7 narrows much of that gap. Warmup does not
materially change the final outcome.

## Artifacts

- `experiment_7_full.json` — configuration and three-seed summary.
- `experiment_7_curves.png` — mean sample-quality curves.
- `experiment_7_samples_seed0.json` and `seed0_sample_comparison.json` — samples.
- `records/` — per-arm, per-seed run records.
- `../gemini_judge/experiment_7/` — completions and Gemini scores.

See [`docs/experiments.md`](../../docs/experiments.md) for design decisions and
[`docs/gemini_judge_rubric.md`](../../docs/gemini_judge_rubric.md) for scoring.
