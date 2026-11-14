# Experiment 7 Design Decisions

Isaac Vergara, 2026-11-14. Decided with the code owner before the on-policy loop was finished.

Experiment 7 asks whether training the student on its own generated text (on-policy distillation, GKD [7]) beats distilling on the data, and whether reverse KL beats forward KL. This records what we chose and why.

## Arms

| Arm | Loss | Text the distillation term sees |
| --- | --- | --- |
| `classical_kd` | (1 − λ) CE + λ forward KL | data |
| `reverse_kl` | (1 − λ) CE + λ reverse KL | data |
| `on_policy_w0` | (1 − λ) CE + λ reverse KL | the student's own samples from step 0 |
| `on_policy` | as `reverse_kl` until step W, then as `on_policy_w0` | data, then the student's own samples |

All arms use the 33M teacher, 1M student trained from scratch, λ = 0.5 and seeds 0–2. Each step along the chain changes one thing: the divergence, then the text, then the warmup.

## Decisions

1. **Four arms, including a no-warmup arm.** GKD and [5] assume a student that can already write; GKD states it outright, and [5] adds an off-policy cold start even for pretrained students. Nobody has tested on-policy distillation from random initialization, so `on_policy_w0` against `on_policy` is the experiment's most novel comparison.
2. **The warmup trains on CE + reverse KL on data.** Before W, `on_policy` is the same as `reverse_kl`, so after W the only difference is whose text the KL is computed on.
3. **W is a fixed fraction of the run, set from a pilot curve.** One `reverse_kl` pilot saves checkpoints, and at each one we measure the teacher's NLL on the student's samples. W goes where the curve flattens, and every seed uses the same W. The same curve, logged during the on-policy runs, shows when samples become good enough to grade.
4. **A hard switch at W**, as in [5]'s two-stage cold start. A ramp would add a setting, with no evidence yet that the switch causes trouble. Revisit only if the pilot shows instability at W.
5. **CE on data stays in every step, at λ = 0.5.** It grounds a from-scratch student, guards against reverse KL's mode-seeking collapsing into repetitive text, keeps `on_policy_w0` a meaningful test rather than a certain failure, and matches Experiments 4–6. *Limitation:* half of each on-policy step is still teacher-forced CE, so this is a conservative test of on-policy. If time allows, a one-seed exploratory `on_policy` run without CE after W would show whether this matters.
6. **Full-vocabulary reverse KL** on each generated token. It is exact, it is the same term as the `reverse_kl` arm, and the teacher's logits are already computed. Sampled-token KL, which recent work uses, exists to save memory on large vocabularies times large models; a 1M student doesn't need it, and it would add noise and a second difference between arms.
7. **Rollouts:** prompts are the first 32 tokens of a story, so training matches the Gemini evaluation's story beginnings. The student then generates up to 128 tokens, stopping at the first EOS, by sampling at T = 1. The KL also uses T = 1, unlike Experiment 6's T = 2.
8. **A rollout pool of 128.** One sampling call generates 128 continuations, which feed the next 16 steps. Each rollout is used once and is at most 15 steps stale, a small departure from GKD's fresh rollouts per batch. See the timing below for why.
9. **Arms are matched on steps and data, not on time.** Every arm trains 12,207 steps at batch 8 on the same 50M tokens in the same order, as in GKD. Each arm's wall-clock is reported beside its results, so readers can judge whether on-policy is worth its cost.
10. **Run on the course v6e when available, otherwise Colab v5e.** Tinker was considered and rejected: it fine-tunes pretrained models with LoRA, which would drop the from-scratch question and comparability with Experiments 1–6.

## Timing that drove decision 8

Course TPU v6e-1, batch 8, 33M teacher online (`results/on_policy_timing/on_policy_timing_v6e.json`; the Colab v5e-1 run is in `on_policy_timing_tpu.json`):

| Arm | Seconds per step | Minutes per full run |
| --- | --- | --- |
| `reverse_kl` on data | 0.09 | 18 |
| on-policy, fresh rollouts each step | 1.87 | 380 |
| on-policy, pool of 128 | 0.20 | 42 |

Generation takes almost the same time for 128 rows as for 8 (1.82 s against 1.79 s for 128 new tokens), because its cost is per-token overhead rather than computation. Without the pool, generation was 95% of each step, and the four arms at three seeds would have taken about 36 hours on the v6e. With it, generation is about half the step, and Experiment 7 takes about 6.5 hours.

## Not yet implemented

The loop in `src/experiment_7.py` has the pool and the warmup. Still to add: prompts from story starts (it currently cuts them from the start of each data block), logging the teacher's NLL on student samples, and the pilot that sets W.

## References

- [5] Y. Zuo et al., "Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe," arXiv:2604.13016, 2026.
- [7] R. Agarwal et al., "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes," ICLR 2024, arXiv:2306.13649.
