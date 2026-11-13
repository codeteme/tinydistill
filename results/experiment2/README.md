# Experiment 2: temperature in language-model distillation

Full three-seed results for the proposal's temperature sweep.  Produced by
`experiment_2_temperature.ipynb` on a Colab A100-SXM4-40GB; 24 runs, about five
hours of GPU time.

## Setup

Teacher TinyStories-33M, frozen, run live at full vocabulary (no top-k cache).
Students built from the TinyStories-1M and TinyStories-3M configurations with
random weights.  Each run is one pass over a fixed 50,000,000-token TinyStories
prefix at batch 16 and context 512 (6,103 steps), AdamW at `lr = 1e-3`, loss
`(1 - lambda) * CE + lambda * T^2 * KL(teacher(T) || student(T))` with
`lambda = 0.5`.  Forwards in bf16; all softmax, summation, and evaluation in
float32.  Validation is 256 held-out blocks.

Within each `(student, seed)` group the four arms share initial weights, batch
order, and one teacher forward, so a single scalar differs across a whole run.

## Result

Lower validation loss and perplexity are better; higher teacher agreement is
better.  Teacher reference on the same slice: 1.3559 (perplexity 3.880).

| Student | T | Val. loss | Perplexity | Agreement |
| --- | ---: | ---: | ---: | ---: |
| 1M | 1 | **2.3779 +- 0.0209** | 10.784 | **0.5616** |
| 1M | 2 | 2.4894 +- 0.0183 | 12.056 | 0.5458 |
| 1M | 4 | 2.4366 +- 0.0081 | 11.434 | 0.5345 |
| 1M | 8 | 2.4328 +- 0.0122 | 11.391 | 0.5355 |
| 3M | 1 | **2.0360 +- 0.0224** | 7.661 | **0.6233** |
| 3M | 2 | 2.1802 +- 0.0914 | 8.873 | 0.5964 |
| 3M | 4 | 2.1601 +- 0.0311 | 8.675 | 0.5781 |
| 3M | 8 | 2.1009 +- 0.0406 | 8.178 | 0.5927 |

Paired differences against `T = 1`, positive meaning worse:

| Student | T = 2 | T = 4 | T = 8 |
| --- | ---: | ---: | ---: |
| 1M | +0.1115 +- 0.0075 | +0.0586 +- 0.0128 | +0.0549 +- 0.0172 |
| 3M | +0.1443 +- 0.1093 | +0.1241 +- 0.0244 | +0.0650 +- 0.0548 |

**`T = 1` wins all six groups.**  The proposal predicted a moderate temperature
would be best; the measured curve has its worst point in the middle (`T = 2`)
and partially recovers by `T = 8`.  Teacher agreement is also highest at
`T = 1`, so softening does not even help the student imitate the teacher.

The mechanism is in `teacher_softening.json`: the teacher's entropy reaches 35%
of its maximum at `T = 2`, 93% at `T = 4`, and 99.1% at `T = 8`, where its
effective support is 45,752 of 50,257 tokens.  At `T = 8` the target is close
enough to uniform that the distillation term behaves like label smoothing,
which is why that arm recovers relative to `T = 2` and `T = 4`.

`lambda` was fixed at 0.5 with the standard `T^2` gradient scaling, so the
claim is about the settings practitioners use, not about every `(lambda, T)`
pair.

## Files

| File | Contents |
| --- | --- |
| `results_experiment2.json` | 24 per-run records, the schema shared across experiments |
| `experiment2_summary.csv` | cell means and sample standard deviations |
| `experiment2_figure.png` | validation loss by temperature; paired training gap against `T = 1` |
| `teacher_softening.json` | teacher entropy, effective support, and top-k mass at each temperature |
| `reference_points.json` | teacher and untrained-student losses, parameter counts |
| `a100_timing.json` | measured seconds per step and peak memory |

Not included: story-quality scores.  The sweep did not save student
checkpoints, so the Gemini evaluation the proposal specifies would require
re-running it.
