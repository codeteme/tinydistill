# Experiment 1: hard labels versus soft labels

Full three-seed results for the proposal's soft-label comparison.  Produced by
`experiment_1_soft_labels.ipynb` on a Colab A100-SXM4-40GB; 12 runs, about two
hours of GPU time.

## Setup

Teacher TinyStories-33M, frozen, run live at full vocabulary (no top-k cache).
Students built from the TinyStories-1M and TinyStories-3M configurations with
random weights.  Each run is one pass over a fixed 50,000,000-token TinyStories
prefix at batch 16 and context 512 (6,103 steps), AdamW at `lr = 1e-3`, loss
`(1 - lambda) * CE + lambda * T^2 * KL(teacher(T) || student(T))` at a fixed
`T = 1`, so the teacher's distribution is used unsoftened.  Forwards in bf16;
all softmax, summation, and evaluation in float32.  Validation is 256 held-out
blocks.

The two arms are `lambda = 0` (hard labels only, the teacher is never run) and
`lambda = 0.5`.  Within each `(student, seed)` group they share initial weights
and batch order, so a single scalar differs across a whole run.

## Result

Lower validation loss and perplexity are better; higher teacher agreement is
better.  Teacher reference on the same slice: 1.3559 (perplexity 3.880).

| Student | lambda | Val. loss | Perplexity | Agreement |
| --- | ---: | ---: | ---: | ---: |
| 1M | 0.0 | 2.4110 +- 0.0122 | 11.146 | 0.5437 |
| 1M | 0.5 | **2.3726 +- 0.0289** | 10.729 | **0.5621** |
| 3M | 0.0 | 2.0878 +- 0.0201 | 8.068 | 0.6009 |
| 3M | 0.5 | **2.0360 +- 0.0224** | 7.661 | **0.6233** |

Paired differences by seed, negative meaning soft labels won:

| Student | seed 0 | seed 1 | seed 2 | mean |
| --- | ---: | ---: | ---: | ---: |
| 1M | -0.0578 | -0.0477 | -0.0096 | -0.0384 +- 0.0255 |
| 3M | -0.0459 | -0.0350 | -0.0744 | -0.0518 +- 0.0203 |

**Soft labels win all six groups** (sign test, two-sided `p = 0.031`).  The
hypothesis is confirmed in direction at both sizes, and teacher agreement rises
in every group as well, so the distillation term moved the student toward the
teacher rather than acting only as a regulariser.

The effect is small: 3.7% of perplexity at 1M and 5.0% at 3M.  It is also
expensive.  Running the frozen 68.5M-parameter teacher alongside a 3.7M-
parameter student costs **7.10x** the hard-label arm's FLOPs at 1M and 3.76x at
3M, because the teacher's fixed `2N` forward amortises over a larger `6N`
student as the student grows.  Spent differently, that compute buys much more:
the 3M hard-label student reaches 2.0878, beating the 1M *soft-label* student's
2.3726 by 0.34 nats, nine times the distillation gain.  At this scale a bigger
student on hard labels dominates a smaller one distilled.

Two caveats the numbers carry on their face.  The 1M mean gap (-0.0384) is
smaller than its own seed-to-seed spread (0.0255), so the sign test, not the
magnitude, is carrying the claim at that size; the point estimate grows with
student size but three seeds cannot separate the two means.  And the paired
training gap in `experiment1_figure.png` deepens to about -0.095 by step 1,300
and then narrows steadily to -0.061 by step 6,103, so a single epoch cannot
distinguish a better final model from faster convergence to the same one.

Context for the size of the effect is in `teacher_dark_knowledge.json`: at
`T = 1` the teacher puts 0.625 of its mass on the target token and 0.375
elsewhere, with an effective support of 2.43 tokens.  That non-target mass is
the ceiling on what the soft term can add, and it is thin compared with the
image-classification setting the method comes from.

`T` was fixed at 1 and `lambda` at 0.5, so the claim is about one point in the
`(lambda, T)` plane, not the whole surface.

## Files

| File | Contents |
| --- | --- |
| `results_experiment1_50M.json` | 12 per-run records, the schema shared across experiments |
| `history_experiment1_50M.json` | per-step training traces, used for the paired-gap panel |
| `experiment1_summary.csv` | cell means and sample standard deviations |
| `experiment1_figure.png` | validation loss by lambda; paired training gap against `lambda = 0` |
| `teacher_dark_knowledge.json` | teacher entropy, effective support, and top-k mass at `T = 1` |
| `reference_points_experiment1.json` | teacher and untrained-student losses, parameter counts, FLOPs |
| `a100_timing_experiment1.json` | measured seconds per step and peak memory |

One deviation from a clean sweep: the 1M seed 0 group was trained on an L4
before the runtime was changed, and the other five groups on the A100.  Both
arms of that group ran on the same device with the same batch order, so its
paired difference is internally consistent; only its absolute loss level is
affected.

The notebook's section 13 cross-check measures that shift.  Against the
temperature sweep's `T = 1` arm -- the same configuration as this notebook's
soft arm -- five of six groups match exactly (`0.0000`, bit-identical across
two independently written notebooks) and the sixth, the L4 group, differs by
`-0.0159`.  That device effect is larger than the smallest paired gap
observed here (`-0.0096`, 1M seed 2), which is worth keeping in mind when
reading the 1M effect size.

Not included: story-quality scores.  The sweep did not save student
checkpoints, so the Gemini evaluation the proposal specifies would require
re-running it.
