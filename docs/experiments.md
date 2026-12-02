# Experiments

This is the single canonical documentation record for the seven experiments in
the ECE 661 proposal. Each experiment has one primary notebook and one
reportable result directory; pilots, timing measurements, and shared Gemini
evaluation artifacts are supporting evidence rather than separate experiments.

| # | Question | Primary notebook | Reportable results |
| --- | --- | --- | --- |
| 01 | Do soft labels improve over ground truth? | `notebooks/experiment_1_soft_labels.ipynb` | `results/experiment1/` |
| 02 | Which distillation temperature works best? | `notebooks/experiment_2_temperature.ipynb` | `results/experiment2/` |
| 03 | Can distillation teach an unseen concept? | `notebooks/experiment_3.ipynb` | `results/experiment3/` |
| 04 | Can a weak or absent teacher help? | `notebooks/experiment_4.ipynb` | `results/experiment4_t1/` |
| 05 | Does decoupled distillation help, and which term matters? | `notebooks/experiment_5.ipynb` | `results/experiment5_t1/` |
| 06 | Where does dark knowledge live in the vocabulary? | `notebooks/experiment_6_full.ipynb` | `results/experiment6/` |
| 07 | Which divergence produces better generations? | `notebooks/experiment_7_full.ipynb` | `results/experiment7/` |

## Experiment 01 — Soft labels versus ground truth

**Question.** Do soft labels improve a randomly initialized TinyStories student
over hard-label-only training at a matched token budget?

**Protocol.** A frozen TinyStories-33M teacher trains 1M and 3M students for one
50M-token pass, using three paired seeds. The hard-label arm uses `lambda = 0`;
the distillation arm uses `lambda = 0.5` and `T = 1`.

**Finding.** Soft labels lower validation loss in all six paired groups: from
2.4110 to 2.3726 for the 1M student and from 2.0878 to 2.0360 for the 3M
student. The improvement is modest relative to the extra teacher compute.

## Experiment 02 — Temperature sweep

**Question.** Is a moderate softening temperature better for language-model
distillation?

**Protocol.** The same 33M teacher and 1M/3M students are trained with
`lambda = 0.5`, three paired seeds, and `T ∈ {1, 2, 4, 8}`.

**Finding.** `T = 1` wins all six paired comparisons. Higher temperatures spread
the teacher distribution over too many vocabulary items; `T = 2` is the worst
setting, with partial recovery as `T = 8` approaches uniform label smoothing.

## Experiment 03 — Learning an unseen concept

**Question.** Can teacher probabilities teach a concept that never appears in
the student's training data?

**Protocol.** Every story containing a dog-related token is removed from the
50M-token training set. A 1M control and distilled student use three paired
seeds; the frozen 33M teacher provides the soft targets.

**Finding.** The distilled student assigns dog tokens about 14 nats more
probability than the control and writes dog mentions from dog-free prompts,
although it still underestimates their overall frequency. This confirms that
soft labels transfer concept-specific information absent from hard labels.

## Experiment 04 — Weak teacher versus teacher-free control

**Question.** Does a 1M weak teacher help a fresh 3M student beyond hard-label
training and a teacher-free uniform-label-smoothing control?

**Protocol.** The teacher is `roneneldan/TinyStories-1M`; the student is a fresh
TinyStories-3M model. The `baseline` arm uses hard-label CE, the
`teacher_free_control` arm uses uniform label smoothing 0.1, and `weak_teacher`
uses KD with `lambda_kd = 0.5`. Every arm uses `T = 1`, the shared 50M-token
budget, seeds 0–2, context 512, batch size 8, and 12,207 steps.

**Finding.** Weak-teacher KD has the lowest mean validation loss (1.747 ± 0.015)
and highest teacher agreement (0.784 ± 0.001). The hard-label baseline is close
in validation loss (1.759 ± 0.020), while the teacher-free control is worse
(1.862 ± 0.004). The result supports a benefit from the weak teacher relative
to the matched smoothing control; the small difference from hard-label CE should
not be read as a significance claim.

## Experiment 05 — Classical and decoupled KD

**Question.** Do classical KD, TCKD-only, NCKD-only, or full DKD make the
strongest 1M student from a 33M teacher?

**Protocol.** Each treatment uses three seeds, the shared 50M-token budget,
`T = 1`, `lambda_kd = 0.5`, `alpha_tckd = 1`, and `beta_nckd = 4`.

**Finding.** Classical KD has the best validation loss (2.016 ± 0.010),
perplexity (7.507 ± 0.076), and teacher agreement (0.594 ± 0.000). Full DKD is
second (2.026 ± 0.013 validation loss), followed by TCKD-only and NCKD-only.
Full DKD improves on either isolated term but does not surpass classical KD.

## Experiment 06 — Where dark knowledge lives

**Question.** Can the teacher's top-k non-target distribution recover the value
of full-vocabulary NCKD?

**Protocol.** A 33M teacher trains 1M students with full NCKD and top-10/top-100
variants, either renormalized or with the omitted probability mass retained as a
bucket. All arms use three seeds, `T = 2`, and the shared 50M-token budget.

**Finding.** No NCKD arm improves validation loss over the hard-label baseline.
For generated story quality, however, the bucket variants retain full NCKD's
benefit even at top-10; renormalizing away the tail produces severely degraded
generations.

## Experiment 07 — Divergence for generation

Isaac Vergara, 2026-11-14. Design decisions were made with the code owner before
the on-policy loop was finished.

Experiment 7 asks whether training on student-generated text (on-policy
distillation, GKD [7]) beats distilling on data, and whether reverse KL beats
forward KL. The detailed decisions, pilot rationale, and final findings follow.

### Arms

| Arm | Loss | Text the distillation term sees |
| --- | --- | --- |
| `classical_kd` | (1 − λ) CE + λ forward KL | data |
| `reverse_kl` | (1 − λ) CE + λ reverse KL | data |
| `on_policy_w0` | (1 − λ) CE + λ reverse KL | the student's own samples from step 0 |
| `on_policy` | as `reverse_kl` until step W, then as `on_policy_w0` | data, then the student's own samples |

All arms use the 33M teacher, 1M student trained from scratch, λ = 0.5 and seeds 0–2. Each step along the chain changes one thing: the divergence, then the text, then the warmup.

### Decisions

1. **Four arms, including a no-warmup arm.** Published on-policy work assumes a student that can already write. GKD [7] says so outright ("we assume access to a student that can generate sequences of adequate quality", §3.1) and starts every method from a supervised fine-tuned student. MiniLLM [8] fine-tunes its pretrained student on the task data before distilling. [5] adds an off-policy cold start, SFT on teacher-generated rollouts, even for pretrained students (§5.1). None of the three trains from random initialization, so `on_policy_w0` against `on_policy` is the experiment's most novel comparison.
2. **The warmup trains on CE + reverse KL on data.** Before W, `on_policy` is the same as `reverse_kl`, so after W the only difference is whose text the KL is computed on.
3. **W is a fixed fraction of the run, set from a pilot curve.** One `reverse_kl` pilot saves checkpoints, and at each one we measure the teacher's NLL on the student's samples. W goes where the curve flattens, and every seed uses the same W. The same curve, logged during the on-policy runs, shows when samples become good enough to grade.
4. **A hard switch at W**, as in [5]'s two-stage cold start (§5.1), which finishes the off-policy stage and then continues with on-policy distillation. A ramp would add a setting, with no evidence yet that the switch causes trouble. Revisit only if the pilot shows instability at W.
5. **CE on data stays in every step, at λ = 0.5.** Our λ weights the distillation term against CE, as in Experiments 4–6. It is not GKD's λ, which is the fraction of training outputs generated by the student (§3.1); in GKD's terms, our on-policy arms compute the distillation term only on student outputs after W (λ = 1), with CE on data kept beside it. It grounds a from-scratch student, guards against reverse KL's mode-seeking collapsing into repetitive text, keeps `on_policy_w0` a meaningful test rather than a certain failure, and matches Experiments 4–6. *Limitation:* half of each on-policy step is still teacher-forced CE, so this is a conservative test of on-policy. If time allows, a one-seed exploratory `on_policy` run without CE after W would show whether this matters.
6. **Full-vocabulary reverse KL** on each generated token. It is exact, it is the same term as the `reverse_kl` arm, and the teacher's logits are already computed. [5] defines full-vocabulary, sampled-token and student top-k variants, uses student top-k (k = 16) by default, and finds sampled-token about as good as top-k (§6.3). The cheaper variants exist to save memory on large vocabularies times large models; a 1M student doesn't need it, and it would add noise and a second difference between arms.
7. **Rollouts:** prompts are the first 32 tokens of a story, so training matches the Gemini evaluation's story beginnings. The student then generates up to 128 tokens, stopping at the first EOS, by sampling at T = 1. The KL also uses T = 1, unlike Experiment 6's T = 2.
8. **A rollout pool of 128.** One sampling call generates 128 continuations, which feed the next 16 steps. Each rollout is used once and is at most 15 steps stale, a small departure from GKD's Algorithm 1, which samples new student outputs at each step. See the timing below for why.
9. **Arms are matched on steps and data, not on time.** Every arm trains 12,207 steps at batch 8 on the same 50M tokens in the same order. GKD likewise reports every method at a fixed step count per task and does not match on time; it reports student sampling as roughly a 1.8–2.2× overhead (§A.2). Each arm's wall-clock is reported beside its results, so readers can judge whether on-policy is worth its cost.
10. **Run on the course v6e when available, otherwise Colab v5e.** Tinker was considered and rejected: it fine-tunes pretrained models with LoRA, which would drop the from-scratch question and comparability with Experiments 1–6.

### Timing that drove decision 8

Course TPU v6e-1, batch 8, 33M teacher online (`results/on_policy_timing/on_policy_timing_v6e.json`; the Colab v5e-1 run is in `on_policy_timing_tpu.json`):

| Arm | Seconds per step | Minutes per full run |
| --- | --- | --- |
| `reverse_kl` on data | 0.09 | 18 |
| on-policy, fresh rollouts each step | 1.87 | 380 |
| on-policy, pool of 128 | 0.20 | 42 |

Generation takes almost the same time for 128 rows as for 8 (1.82 s against 1.79 s for 128 new tokens), because its cost is per-token overhead rather than computation. Without the pool, generation was 95% of each step, and the four arms at three seeds would have taken about 36 hours on the v6e. With it, generation is about half the step, and Experiment 7 takes about 6.5 hours.

### Implementation

The loop in `src/experiment_7.py` has the pool and the warmup. It also runs the `reverse_kl` arm (decided 2026-11-22): with `experiment="reverse_kl"` it never samples and takes the warmup branch at every step, so the arm and the `on_policy` warmup share one code path, and Sung-Tse's `loss_for` stays unchanged. `classical_kd` also runs through it, with the shared `forward_kl` (see the full runs below). All arms run on TPU; `train_on_policy(config, runtime="tpu")` uses TorchTPU directly. Prompts are the first 32 tokens of stories in the training blocks: stories start at 0 and after each EOS, and stories shorter than 32 tokens are skipped, so no prompt crosses a story boundary. They come in a shuffled order from their own seeded stream, and each pass visits every story once. Sample quality is measured during training (decided 2026-11-22). Every `quality_every` = 500 steps, and after the last step, the student continues the same 128 validation story starts at T = 1, with a fixed sampling seed. Each point records the teacher's NLL per generated token up to the first EOS. Because reverse KL is mode-seeking, a student could lower that NLL by looping, so each point also records the share of repeated 4-grams, the mean length, and the share of samples that reached EOS. The curve goes into the run's JSON as `sample_quality`. `elapsed_seconds` includes `quality_seconds`, so subtract it to compare wall-clock between arms.

### The pilot that sets W

Decided 2026-11-22; run with `notebooks/experiment_7_pilot.ipynb` on the course v6e.

1. **One `reverse_kl` run, seed 0, at the full 12,207 steps.** The learning rate is constant, so the late part of the curve cannot be inferred from a short run, and a full run takes about 20 minutes. Its config is the final `reverse_kl` seed 0, so the run is reused as that seed.
2. **`quality_every` = 250** in the pilot (49 points), since W probably falls where the curve drops fastest. The final runs use 250 too, so every arm's curve has the same steps.
3. **The rule for W, fixed before looking:** the first checkpoint where the teacher's NLL has covered 90% of its drop from step 0 to the end, as a fraction of the run, used for every seed. If the repeated-4-gram share is rising there, the samples are read before W is accepted.
4. **A stability run before the rest:** `on_policy` seed 0 with the switch at W runs alone first, which is also its final seed 0. A jump in CE, validation loss, or repetition right after W would reopen decision 4.

The pilot also prints and saves 4 decoded samples at each quality point, so a falling NLL can be checked against the text.

**Outcome (2026-11-22).** All three checks passed. The pilot (`results/experiment7/`) reached val_loss 2.204 in 21.3 minutes. The teacher's NLL on the student's samples fell from 16.4 to about 4.4 by step 1,500 and was nearly flat after about step 4,000, ending near 3.1. The rule above gave W = step 1,500 (0.123). Its repetition warning was harmless: the repeated-4-gram share rises from 0 to a plateau of 2–2.5% and stays there, and the samples do not loop.

**Decision: W = step 4,000 (0.328 of the run), replacing the rule's 1,500.** The rule measures the drop from the random initialization, which puts 90% of it early; at step 1,500 the samples are sentence-shaped but incoherent. On-policy work usually starts from a student already trained on the data: GKD [7] and MiniLLM start from a fine-tuned student, and [5] uses an off-policy cold start. Switching where the curve flattens is the closest match to that recipe in our fixed budget. The early-switch extreme is already covered by `on_policy_w0`, so `on_policy` stands for the standard recipe and the two together show the effect of warmup length. This choice was made after seeing the curve, and the report says so. The citations were checked against the papers on 2026-11-23: GKD §3.1 and §A.2, MiniLLM §2.3 and Algorithm 1, [5] §5.1.

**Stability run (2026-11-22): the switch at W is stable, so decision 4 stands.** `on_policy` seed 0 with W = 4,000 matched the pilot exactly through the warmup. In the steps after the switch, CE stayed in its pre-switch range (2.65–2.92) and the reverse KL on the student's own samples settled around 1.3, against 2.1 on data. At the end, val_loss was 2.142, against 2.204 for `reverse_kl` (one seed each, against the three-seed λ=0 baseline of 2.061 from Experiment 6), and teacher NLL on samples was 2.56 against 3.16. Two drifts appeared: the repeated-4-gram share rose to about 3% (2–2.5% in the pilot, peak 4.0%), and samples rarely reached EOS within 128 tokens (0–3%, against 2–15% before the switch). Decoded samples (`results/experiment7/seed0_sample_comparison.json`) do not loop and are about as coherent as `reverse_kl`'s; the extra repetition is echoed phrases. The EOS drop may come from scoring the KL only up to the first EOS, so a sample that ends early contributes fewer tokens; worth watching across seeds, and a reason to report sample length beside the quality curve.

**Full runs (decided 2026-11-22), in `notebooks/experiment_7_full.ipynb`.** `classical_kd` also runs through `train_on_policy`, as a data-only arm that uses the shared `forward_kl`, so every arm logs the same quality curve and pays the same quality overhead; a 30-step check confirms it trains the same as `train()`. The summary has one row per arm (mean and standard deviation over seeds 0–2) with:
- val_loss on 64 blocks (the primary metric, comparable with Experiments 4–6) and on the whole validation file
- teacher agreement
- the final sample-quality point: teacher NLL, repeated-4-gram share, mean length, EOS share
- training minutes without quality time
- each arm's val_loss minus Experiment 6's three-seed λ=0 baseline, which has the same teacher, student, data and hardware

A figure shows each arm's mean quality curve, and a file holds each arm's seed-0 continuations of 4 fixed prompts. Checkpoints stay in the bucket for the Gemini evaluation.

**Run plan (agreed 2026-11-22).** Session 1 runs only the checks and the pilot, then stops so W can be reviewed. Session 2 starts with the stability run. If the switch is stable, the remaining runs follow in seed order: first the seed-0 runs not done yet (`classical_kd`, `on_policy_w0`), then every arm at seed 1, then every arm at seed 2. If the budget or the sessions run out, the finished arms then cover the same seeds. Only `on_policy` seeds 1–2 depend on W.

### Results (2026-11-22)

All 12 runs finished in one v6e session of 5.6 hours, about $7.61. The table, the figure and the records are in `results/experiment7/` (see its README).

| Arm | val_loss, 64 blocks | vs λ = 0 baseline | Teacher NLL on samples | Repeated 4-grams | Samples reaching EOS |
| --- | ---: | ---: | ---: | ---: | ---: |
| `classical_kd` | 2.016 ± 0.010 | −0.045 | 4.21 | 1.0% | 27% |
| `reverse_kl` | 2.223 ± 0.016 | +0.162 | 3.01 | 2.1% | 6.5% |
| `on_policy_w0` | 2.152 ± 0.011 | +0.091 | 2.54 | 3.0% | 0.5% |
| `on_policy` | 2.157 ± 0.013 | +0.096 | 2.57 | 2.9% | 0.5% |

- **Forward KL on data is the only arm that beats the baseline.**
- **On-policy beats reverse KL on data** by about 0.07 in val_loss, and its samples score a lower teacher NLL.
- **Warmup length did not matter:** `on_policy_w0` and `on_policy` agree within one SD. The only cost of starting from random initialization was a brief early spike in repetition, peaking near 10% at step 500.
- **The EOS drift seen in the stability run held across all seeds:** on-policy samples almost never end within 128 tokens. The EOS share drops to about 1% exactly when each arm starts training on its own samples: early in training for `on_policy_w0`, and right at W for `on_policy`. Given 256 tokens in the Gemini evaluation, they end 26–39% of stories, so they write longer stories rather than never stopping. The stability run's guess, that masking the KL after the first EOS causes it, is unlikely: the KL is over the full vocabulary with no gradient through the sampling, so ending early does not change the loss. Reverse KL's mode-seeking is the leading candidate, since `reverse_kl` on data already lowers the EOS share from 27% to 6.5%.

Validation loss favors the arms trained on data, and teacher NLL on samples favors reverse KL.

**Gemini evaluation (2026-11-25): story quality reverses the validation-loss ranking.** `gemini-3.8-flash` scored each arm's stories on the 50 frozen validation prompts (one sample per prompt and seed, T = 1, up to 256 tokens; `docs/gemini_judge_rubric.md`). Means over seeds 0–2:

| Arm | Grammar | Creativity | Consistency | Plot |
| --- | ---: | ---: | ---: | ---: |
| `classical_kd` | 2.71 | 2.45 | 2.57 | 1.45 |
| `reverse_kl` | 4.19 | 2.95 | 3.04 | 2.04 |
| `on_policy_w0` | 4.19 | 3.25 | 3.69 | 2.34 |
| `on_policy` | 4.27 | 3.15 | 3.55 | 2.25 |

Paired over the same prompts and seeds, reverse KL beats forward KL on every criterion (grammar +1.48, 95% interval +1.25 to +1.72). On-policy beats reverse KL on data in consistency (+0.51), plot (+0.21) and creativity (+0.19), but not grammar. Warmup makes no difference. Forward KL is mass-covering, which gives the best likelihood but derails when sampled at T = 1; reverse KL is mode-seeking, with worse likelihood and more coherent samples. **Temperature check (2026-11-26): at T = 0.7 most of the gap closes.** Sampling every arm and the baseline again at T = 0.7 raises every arm's grammar by about 2 points. Reverse KL then keeps a grammar lead over forward KL (+0.9) but loses in creativity (−0.55) and no longer differs in consistency or plot, and forward KL's deficit against the baseline disappears. On-policy training still beats reverse KL on data in creativity, consistency and plot, at both temperatures. So the story-quality result is better stated as: reverse KL and on-policy training make the student much less sensitive to sampling temperature, and once T is lowered the remaining effect is mostly grammar against creativity. Full tables: `results/experiment7/README.md`.

### References

- [5] Y. Li, Y. Zuo, et al., "Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe," arXiv:2604.13016, 2026.
- [7] R. Agarwal et al., "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes," ICLR 2024, arXiv:2306.13649.
- [8] Y. Gu, L. Dong, F. Wei, and M. Huang, "MiniLLM: Knowledge Distillation of Large Language Models," ICLR 2024, arXiv:2306.08543. Later arXiv versions retitle it "MiniLLM: On-Policy Distillation of Large Language Models."
