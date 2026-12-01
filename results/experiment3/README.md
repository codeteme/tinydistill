# Experiment 3: learning an unseen concept

Can a student learn a concept it never sees, from the teacher's soft labels alone? This is our version
of Hinton et al.'s omitted digit 3. Produced by `notebooks/experiment_3.ipynb` on the course v6e-1
(`torch_tpu` 0.3.0): 6 new runs, about 1.5 hours of TPU time, on 2026-11-30.

## Setup

**The concept** is *dog*: nine words (dog, dogs, doggy, doggie, doggies, puppy, puppies, pup, pups) and
the 10 GPT-Neo tokens they map to. `prepare_tinystories_data.py --exclude-dogs` leaves out every story
that matches a word or contains one of the tokens, so the students never see a dog token as an input
or a target. Reading the training split until 50M dog-free tokens were kept left out 18,680 stories
(7.7%); the dog-free validation file left out 375. The validation split's 1,663 dog stories (404,459
tokens) are the held-out test set. Words like *tail*, *paw* and *bark* stay in, by design, and are
counted in `dog_filter_counts.json`.

**Training** matches Experiments 6–7: TinyStories-33M teacher, frozen and run live over the full
vocabulary; students built from the TinyStories-1M configuration with random weights; batch 8,
context 512, 12,207 steps (one pass over 50M tokens), AdamW at `lr = 1e-3`, seeds 0–2. Within a seed,
`control` and `distilled` share their initial weights and batch order.

| Model | Saw dogs | Loss | Source |
| --- | --- | --- | --- |
| `control` | no | hard labels only (λ = 0) | trained here |
| `distilled` | no | (1 − λ) CE + λ forward KL, T = 1, λ = 0.5 | trained here |
| `reference_ce` | yes | hard labels only | Experiment 6 `baseline` |
| `reference_kd` | yes | as `distilled` | Experiment 7 `classical_kd` |
| `teacher` | yes | — | TinyStories-33M |

**Measures.** Every model is scored on the same files (`src/experiment_3.py`):

- *Dog log-probability:* at the 6,169 held-out positions whose next token is a dog token, the mean
  log-probability the model gives that token, and how often its top guess is a dog token.
- *Cat log-probability:* the same at the 541 cat positions of the dog-free validation file. Every arm
  saw cats, so this separates a dog-specific effect from distillation helping in general.
- *Loss* over the whole held-out dog file and the whole dog-free validation file.
- *Dog mentions:* stories that match a dog word, out of 376 per model (the 47 frozen Gemini prompts
  whose stories don't mention dogs × 8 sampling seeds, T = 1, up to 256 tokens).

## Result

Mean ± SD over seeds 0–2; the teacher is one model.

| Model | Saw dogs | Dog log-prob | Top guess is a dog | Loss, dog stories | Loss, dog-free | Cat log-prob | Stories mentioning a dog |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `control` | no | −20.35 ± 0.92 | 0.0% | 2.636 ± 0.003 | 2.429 ± 0.009 | −3.21 ± 0.28 | 0 / 1,128 |
| `distilled` | no | **−5.99 ± 0.42** | 0.3% | 2.367 ± 0.081 | 2.415 ± 0.076 | −2.90 ± 0.25 | 20 / 1,128 |
| `reference_ce` | yes | −2.50 ± 0.07 | 50.2% | 2.230 ± 0.004 | 2.428 ± 0.003 | −3.20 ± 0.05 | 91 / 1,128 |
| `reference_kd` | yes | −2.39 ± 0.04 | 51.8% | 2.188 ± 0.017 | 2.390 ± 0.010 | −2.73 ± 0.13 | 107 / 1,128 |
| `teacher` | yes | −1.12 | 74.0% | 1.233 | 1.553 | −1.31 | 18 / 376 |

The two new arms by seed:

| Seed | Dog log-prob, control | Dog log-prob, distilled | Gap (nats) | Dog stories, control / distilled | Loss on dog-free file, control / distilled |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | −21.38 | −5.56 | 15.8 | 0 / 13 | 2.420 / 2.370 |
| 1 | −19.60 | −6.02 | 13.6 | 0 / 1 | 2.437 / 2.373 |
| 2 | −20.06 | −6.40 | 13.7 | 0 / 6 | 2.431 / 2.502 |

### Findings

1. **The hypothesis holds.** On every seed, the distilled student gives the held-out dog tokens about
   14 nats more log-probability than the control, a factor of about 1.7 million. Where the next word
   is *dog*, the control gives it about 1 in 700 million (e^−20.35) and the distilled student about
   1 in 400 (e^−5.99). That is **80% of the gap** from the control to `reference_kd`, a student that
   saw dogs, and also to `reference_ce`.
2. **The effect is specific to the missing concept.** On cats, which every arm saw, distillation helps
   by 0.31 nats; on dogs, by 14.4. Most of what the distilled student knows about dogs comes from the
   teacher's probability on dogs in dog-free stories, not from distillation improving the student overall.
3. **It knows where *dog* fits, but rates it too low to pick it.** Its top guess is a dog token at only
   0.3% of dog positions, against 52% for `reference_kd`. Hinton et al. saw the same with the omitted 3,
   and fixed most of it by raising the 3's bias. Adding a constant to the dog logits does the same here:

   | Offset added to dog logits | 0 | 1 | 2 | 3 | 4 | 5 |
   | --- | ---: | ---: | ---: | ---: | ---: | ---: |
   | `distilled`: top guess is a dog, at dog positions | 0.3% | 3.7% | 13.4% | 30.3% | **50.4%** | 68.8% |
   | `distilled`: top guess becomes a dog, at other positions | 0.00% | 0.05% | 0.23% | 0.65% | **1.43%** | 2.72% |
   | `reference_kd`: top guess is a dog, at dog positions | 51.8% | 64.5% | 75.5% | 83.2% | 89.4% | 94.4% |
   | `reference_kd`: top guess becomes a dog, at other positions | 0.60% | 1.15% | 2.00% | 3.26% | 5.04% | 7.36% |

   At an offset of 4, the distilled student picks *dog* at dog positions as often as `reference_kd`
   does with no offset (50% against 52%), while turning 1.4% of other positions into *dog* (against
   0.6%). So the student has learned which contexts suit a dog; what it lacks is mostly one number,
   how likely dogs are overall, which it could only have learned by seeing them.
4. **It writes about dogs unprompted.** From dog-free prompts, the distilled students wrote 20 stories
   out of 1,128 that mention a dog, using *dog* and *dogs* as ordinary nouns ("She came to the door and
   saw a dog."); the controls wrote none. That is 19% of the rate of `reference_kd` (107 of 1,128),
   in line with finding 3: a student that rates dogs too low rarely samples them. The count also varies
   widely by seed (13, 1 and 6), so the probability measures are the steadier evidence. The teacher
   mentions dogs less often than either reference (18 of 376, 4.8%, against 8–9%).
5. **It reads dog stories better.** Loss on the held-out dog stories drops from 2.636 to 2.367,
   60% of the way to `reference_kd`'s 2.188.

**Seed 2.** `distilled` seed 2 started slowly: its training losses trailed seed 0's from the first
1,000 steps onward, with no spike or NaN, and it ended with a worse dog-free loss than its control
(2.502 against 2.431; on `train()`'s 64-block metric, 2.140 against 2.074). Its dog result still
holds (−6.40 against −20.06), so it is reported as is, not rerun.

### Caveats

- One concept, one student size (1M), one teacher.
- The filter cannot catch dog names such as *Spot*, or other indirect references; the adjacent words
  it keeps are listed in `dog_filter_counts.json`. Some of what the student learns may come through them.
- The reference arms trained on unfiltered data, in a different order, so they show the level a
  student reaches by seeing dogs rather than a paired comparison. All models were scored on the same
  files and hardware.
- Mentions were sampled at T = 1 only, as in the Gemini protocol.

## Files

| File | Contents |
| --- | --- |
| `dog_filter_counts.json` | The filter's counts before training: what it drops, adjacent words, token leaks. |
| `data_manifest.json` | The build's manifest: the dog words and token IDs, stories left out, the held-out file. |
| `runs/` | `train()`'s record for each new run (`baseline_*` is `control`, `classical_kd_*` is `distilled`). |
| `eval/{model}_seed{seed}.json` | Each model's dog, cat and loss scores, including the bias-fix offsets. |
| `eval/{model}_seed{seed}_mentions.json` | Each model's mention count and the stories that mention a dog. |
| `experiment_3.json` | The notebook's summary: means, paired differences, recovery, bias-fix table, per-seed rows. |

The executed notebook, with its outputs, is `notebooks/experiment_3_executed.ipynb`.

The checkpoints are in the group bucket at `/mnt/group/experiment_3/runs/`.
