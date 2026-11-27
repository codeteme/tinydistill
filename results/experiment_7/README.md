# Experiment 7 results

Each arm distills the 33M teacher into a 1M student trained from scratch. Every arm uses T = 1 and λ = 0.5, runs 12,207 steps at batch 8 (one pass over 50M tokens), and uses seeds 0–2. The runs used `torch_tpu` 0.3.0 on the course v6e-1. In `on_policy`, the student switches to its own samples at W = step 4,000. The design and its decisions are in `docs/experiment_7_design.md`.

| Arm | Validation loss, 64 blocks (mean ± SD) | vs λ = 0 baseline | Validation loss, full file | Teacher agreement | Teacher NLL on samples | Repeated 4-grams | Samples reaching EOS | Training minutes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `classical_kd` | **2.016 ± 0.010** | **−0.045** | **2.366 ± 0.011** | 0.563 | 4.21 ± 0.11 | 1.0% | 27% | 17.0 |
| `reverse_kl` | 2.223 ± 0.016 | +0.162 | 2.577 ± 0.011 | 0.565 | 3.01 ± 0.16 | 2.1% | 6.5% | 17.9 |
| `on_policy_w0` | 2.152 ± 0.011 | +0.091 | 2.493 ± 0.012 | 0.535 | **2.54 ± 0.08** | 3.0% | 0.5% | 40.9 |
| `on_policy` | 2.157 ± 0.013 | +0.096 | 2.499 ± 0.008 | 0.536 | 2.57 ± 0.01 | 2.9% | 0.5% | 33.4 |

- **Baseline:** the λ = 0 numbers come from Experiment 6's three-seed run, which used the same student, data and hardware. Its validation loss is 2.061 on 64 blocks and 2.406 on the full file.
- **Validation loss:** teacher-forced CE on the validation data. The 64-block number is comparable with Experiments 4–6.
- **Sample columns:** these come from the last quality point. At that point each student continues 128 fixed validation story starts at T = 1, for up to 128 tokens, with a fixed sampling seed.
- **Training minutes:** these exclude the time spent measuring sample quality.

## Findings

1. **On data, forward KL beats reverse KL.** `classical_kd` is the only arm that beats the baseline, by about 4 SD. `reverse_kl` is worse than the baseline by 0.16.
2. **With reverse KL, training on the student's own samples beats training on data.** Its validation loss is lower by about 0.07, and the teacher scores its samples as better (2.5–2.6 against 3.0). That matches the direction GKD reports for its tasks ("On-policy GKD substantially outperforms supervised KD and SeqKD"), though GKD starts from fine-tuned students and finds the best divergence to be task-dependent. Even so, no on-policy arm reaches `classical_kd` or the baseline.
3. **Warmup made no difference.** `on_policy_w0`, which goes on-policy from random initialization, matches `on_policy` within one SD on every metric. Its only cost was a burst of repetition early on: the repeated-4-gram share peaked near 10% at step 500 and settled within about 1,000 steps.
4. **The reverse-KL students write longer stories.** Within 128 tokens, the on-policy students almost never end a story (0.5%), against 27% for `classical_kd`. Given 256 tokens in the Gemini evaluation, they end 26–39% of stories, so they write longer ones rather than never stopping. The cause is not established. Masking the KL after the first EOS is unlikely to explain it: the KL is computed over the full vocabulary, with no gradient through the sampling, so ending early does not change the loss. Reverse KL's mode-seeking is the leading candidate: EOS has low probability at most positions, and `reverse_kl` on data already lowers the EOS share from 27% to 6.5% before any on-policy training.
5. **At T = 1, Gemini judges the stories in the opposite order to validation loss.** The arm with the best validation loss, `classical_kd`, writes the worst stories, and the on-policy arms write the best. At T = 0.7 most of that gap closes: reverse KL and on-policy training keep a grammar lead but lose in creativity, while on-policy training still beats reverse KL on data. See "Story quality" below.

![Sample-quality curves](experiment_7_curves.png)

*Each point: the student continues 128 fixed validation story starts at T = 1 with a fixed sampling seed. Lines are the mean over seeds 0–2; bands span the seed minimum and maximum. The NLL axis is cut at 8; every arm starts near 16.4 at step 0. Before W, `on_policy` is identical to `reverse_kl` (same code path and seeds), so only the red line shows there. Reverse KL on the student's own samples equals the teacher's NLL on those samples minus the student's entropy, so the on-policy arms are trained on most of the top panel's metric, and their lead on it is partly by construction.*

In the EOS panel, the share falls to about 1% exactly when each arm starts training on its own samples: within the first 500 steps for `on_policy_w0`, and right after W for `on_policy`, which had been at `reverse_kl`'s 5–10% until then. Training on its own samples amplifies the shift that reverse KL starts on data (finding 4).

## Story quality (Gemini judge)

Each student continued the 50 frozen validation story starts in `results/gemini_judge/eval_prompts.json`, one sample per prompt and seed, at T = 1 for up to 256 tokens. `gemini-3.8-flash` scored each story from 1 to 10 under `docs/gemini_judge_rubric.md`. All 600 stories were scored, with none missing.

| Arm | Grammar | Creativity | Consistency | Plot | Mean length (tokens) | Stories ending within 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `classical_kd` | 2.71 ± 0.07 | 2.45 ± 0.01 | 2.57 ± 0.07 | 1.45 ± 0.05 | 185 | 72% |
| `reverse_kl` | **4.19 ± 0.10** | 2.95 ± 0.15 | 3.04 ± 0.14 | 2.04 ± 0.12 | 234 | 33% |
| `on_policy_w0` | **4.19 ± 0.24** | **3.25 ± 0.14** | **3.69 ± 0.21** | **2.34 ± 0.12** | 239 | 39% |
| `on_policy` | **4.27 ± 0.10** | **3.15 ± 0.09** | **3.55 ± 0.15** | **2.25 ± 0.06** | 245 | 26% |

Scores are the mean over seeds 0–2 of each seed's mean over 50 stories, ± SD across seeds. For scale, the pretrained TinyStories-1M averaged 2.3–4.6 and the 33M teacher 6.1–8.6 in the judge check (`results/gemini_judge/judge_check_summary.json`).

Paired differences on the same prompts and seeds, with 95% bootstrap intervals over prompts:

| Comparison | Grammar | Creativity | Consistency | Plot |
| --- | ---: | ---: | ---: | ---: |
| `reverse_kl` − `classical_kd` | +1.48 [+1.25, +1.72] | +0.51 [+0.35, +0.66] | +0.47 [+0.23, +0.69] | +0.59 [+0.44, +0.72] |
| `on_policy` − `reverse_kl` | +0.08 [−0.19, +0.34] | +0.19 [+0.05, +0.33] | +0.51 [+0.33, +0.71] | +0.21 [+0.06, +0.35] |
| `on_policy_w0` − `reverse_kl` | +0.01 [−0.28, +0.27] | +0.30 [+0.13, +0.47] | +0.65 [+0.46, +0.85] | +0.30 [+0.17, +0.43] |
| `on_policy_w0` − `on_policy` | −0.07 [−0.35, +0.22] | +0.11 [−0.06, +0.29] | +0.14 [−0.07, +0.35] | +0.09 [−0.04, +0.22] |

- **At T = 1, reverse KL writes better stories than forward KL**, on every criterion, most of all grammar (+1.5).
- **On-policy training improves on reverse KL on data** in consistency, plot and creativity, but not in grammar.
- **Warmup still makes no difference.**

### Against no distillation

Experiment 6's `baseline` is the λ = 0 reference: cross-entropy only, with the same student, data (the same deterministic 50M/1M build, which Experiment 7's notebook reuses from Experiment 6 when present), batch 8, 12,207 steps, learning rate and seeds as the arms above. Its stories were scored in the same way.

| Arm | Grammar | Creativity | Consistency | Plot | Mean length (tokens) | Stories ending within 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 3.03 ± 0.15 | 2.72 ± 0.21 | 2.63 ± 0.19 | 1.65 ± 0.20 | 158 | 83% |

| Comparison | Grammar | Creativity | Consistency | Plot |
| --- | ---: | ---: | ---: | ---: |
| `classical_kd` − `baseline` | −0.33 [−0.53, −0.14] | −0.27 [−0.41, −0.15] | −0.07 [−0.23, +0.10] | −0.20 [−0.33, −0.07] |
| `reverse_kl` − `baseline` | +1.15 [+0.90, +1.40] | +0.23 [+0.08, +0.40] | +0.41 [+0.20, +0.62] | +0.39 [+0.25, +0.53] |
| `on_policy_w0` − `baseline` | +1.16 [+0.87, +1.41] | +0.53 [+0.35, +0.73] | +1.06 [+0.79, +1.35] | +0.69 [+0.55, +0.82] |
| `on_policy` − `baseline` | +1.23 [+0.93, +1.51] | +0.43 [+0.25, +0.61] | +0.92 [+0.68, +1.17] | +0.59 [+0.44, +0.75] |

- **At T = 1, reverse KL and on-policy distillation beat no distillation**, by about +1.2 in grammar for all three and +0.9 to +1.1 in consistency for the on-policy arms.
- **Forward KL on data does not:** `classical_kd` is slightly worse than the baseline in grammar, creativity and plot, though it is the only arm with a lower validation loss than the baseline (2.366 against 2.406 on the full file).

At T = 1 this reverses the validation-loss ranking. Forward KL is mass-covering: it makes the student spread probability over everything the teacher might say, which gives the best likelihood on real text, but sampling at T = 1 then draws from that spread and the stories derail. Reverse KL is mode-seeking, with worse likelihood and more coherent samples, and on-policy training adds consistency by training on the kind of text the student actually writes. Lowering the temperature removes much of forward KL's tail, and with it most of the gap; see the next section.

### Sensitivity to sampling temperature (T = 0.7)

Everything above samples at T = 1, the rubric's setting, which is where a mass-covering student looks worst. To check, every arm and the baseline were sampled again at T = 0.7, with the same prompts, sampling seeds and 256-token limit, and scored by the same judge. All 750 stories were scored, with none missing. Files: `results/gemini_judge/temperature_0.7/`.

| Arm | Grammar | Creativity | Consistency | Plot | Mean length (tokens) | Stories ending within 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 5.34 ± 0.19 | 3.05 ± 0.08 | 3.61 ± 0.08 | 2.36 ± 0.07 | 167 | 79% |
| `classical_kd` | 5.26 ± 0.14 | 3.01 ± 0.05 | 3.73 ± 0.05 | 2.37 ± 0.06 | 190 | 65% |
| `reverse_kl` | 6.15 ± 0.24 | 2.47 ± 0.11 | 3.65 ± 0.17 | 2.32 ± 0.09 | 241 | 21% |
| `on_policy_w0` | 6.39 ± 0.33 | 2.71 ± 0.14 | 4.10 ± 0.21 | 2.50 ± 0.11 | 239 | 33% |
| `on_policy` | 6.38 ± 0.09 | 2.75 ± 0.07 | 3.97 ± 0.14 | 2.47 ± 0.23 | 245 | 28% |

Paired differences with 95% bootstrap intervals over prompts; bold intervals exclude zero.

| Comparison | Grammar | Creativity | Consistency | Plot |
| --- | ---: | ---: | ---: | ---: |
| `baseline`, T = 0.7 − T = 1 | **+2.31 [+1.95, +2.68]** | **+0.33 [+0.15, +0.50]** | **+0.97 [+0.71, +1.29]** | **+0.71 [+0.55, +0.87]** |
| `classical_kd`, T = 0.7 − T = 1 | **+2.55 [+2.28, +2.81]** | **+0.57 [+0.43, +0.71]** | **+1.16 [+0.91, +1.41]** | **+0.92 [+0.77, +1.07]** |
| `reverse_kl`, T = 0.7 − T = 1 | **+1.97 [+1.63, +2.29]** | **−0.49 [−0.63, −0.35]** | **+0.61 [+0.40, +0.83]** | **+0.28 [+0.13, +0.43]** |
| `on_policy_w0`, T = 0.7 − T = 1 | **+2.19 [+1.86, +2.52]** | **−0.55 [−0.75, −0.35]** | **+0.41 [+0.18, +0.64]** | **+0.16 [+0.01, +0.31]** |
| `on_policy`, T = 0.7 − T = 1 | **+2.11 [+1.77, +2.47]** | **−0.40 [−0.57, −0.22]** | **+0.42 [+0.23, +0.62]** | **+0.22 [+0.10, +0.34]** |
| `reverse_kl` − `classical_kd`, both at T = 0.7 | **+0.89 [+0.59, +1.23]** | **−0.55 [−0.69, −0.40]** | −0.07 [−0.29, +0.16] | −0.05 [−0.21, +0.11] |
| `classical_kd` − `baseline`, both at T = 0.7 | −0.08 [−0.43, +0.29] | −0.03 [−0.19, +0.11] | +0.12 [−0.19, +0.37] | +0.01 [−0.13, +0.15] |
| `reverse_kl` − `baseline`, both at T = 0.7 | **+0.81 [+0.46, +1.16]** | **−0.58 [−0.74, −0.42]** | +0.05 [−0.25, +0.33] | −0.04 [−0.21, +0.13] |
| `on_policy` − `reverse_kl`, both at T = 0.7 | +0.23 [−0.08, +0.51] | **+0.28 [+0.11, +0.45]** | **+0.32 [+0.05, +0.60]** | **+0.15 [+0.01, +0.28]** |
| `on_policy_w0` − `reverse_kl`, both at T = 0.7 | +0.23 [−0.07, +0.53] | **+0.24 [+0.07, +0.41]** | **+0.45 [+0.20, +0.69]** | **+0.18 [+0.05, +0.31]** |
| `on_policy` − `classical_kd`, both at T = 0.7 | **+1.12 [+0.80, +1.44]** | **−0.27 [−0.45, −0.09]** | +0.25 [−0.03, +0.54] | +0.09 [−0.04, +0.23] |
| `on_policy` − `baseline`, both at T = 0.7 | **+1.04 [+0.66, +1.42]** | **−0.30 [−0.45, −0.14]** | **+0.37 [+0.01, +0.72]** | +0.11 [−0.04, +0.25] |
| `on_policy_w0` − `on_policy`, both at T = 0.7 | +0.01 [−0.26, +0.27] | −0.04 [−0.20, +0.12] | +0.13 [−0.11, +0.37] | +0.03 [−0.09, +0.15] |

- **Temperature matters more than the loss.** Lowering T to 0.7 raises every arm's grammar by about 2 points, more than any difference between losses at either temperature.
- **Forward vs reverse KL becomes a trade-off.** At T = 0.7, `reverse_kl` keeps a grammar lead over `classical_kd` (+0.9) but loses in creativity (−0.55) and no longer differs in consistency or plot. Reverse KL is the family whose creativity falls when T drops, as expected of a mode-seeking student that already concentrates on common phrasing.
- **Forward KL's deficit against the baseline disappears.** At T = 1 it came from sampling the student's tail.
- **On-policy training still beats reverse KL on data**, in creativity, consistency and plot, at both temperatures. This is the most robust Experiment 7 result.
- **Against forward KL or the baseline at T = 0.7, the on-policy arms trade creativity (about −0.3) for grammar (about +1.1).** Their consistency lead shrinks to +0.25–0.37, and plot is level.
- **Warmup still makes no difference.**

Each arm's best temperature was not searched; T = 0.7 is one point. The fair reading is that reverse KL and on-policy training make the student's samples much less sensitive to temperature, and that once temperature is lowered the remaining effect is mostly grammar against creativity, not better stories overall. Comparing every arm at T = 1 favors reverse KL: `classical_kd` sampled at T = 0.7 beats `reverse_kl` sampled at T = 1 in grammar (+1.07), consistency (+0.69) and plot (+0.33).

The reverse-KL arms' stories are longer and more often cut off at 256 tokens. The judge is told not to penalize an unfinished final sentence, so a missing ending could only lower their plot scores, which makes their lead on plot conservative.

### Example stories

One prompt, chosen by a rule rather than by hand: on seed 0, prompt 15 is the one where every arm's average score is closest to that arm's overall mean, so it shows typical stories, not the best or worst. The arms' scores on it are within 0.5 of their means. Each story continues the prompt mid-sentence, after the '…'.

**Prompt:** Once upon a time, there was a fish named Nemo. Nemo loved to swim in the ocean and explore new places. One day, Nemo saw

<details>
<summary>Real continuation (TinyStories validation)</summary>

> …a big rock in the distance and wanted to see what was behind it. He swam closer and closer until he was right in front of the rock. 
>
> Suddenly, Nemo saw something shiny and new on the other side of the rock. It was a big, blue dictionary! Nemo had never seen anything like it before. He wanted to dive down and take a closer look, but he was afraid. 
>
> Nemo took a deep breath and closed his eyes. He counted to three and then dove down towards the dictionary. When he got there, he saw that it was filled with all kinds of words and pictures. Nemo was so happy that he had faced his fear and found something new and exciting!

</details>

<details>
<summary><code>classical_kd</code>: grammar 4, creativity 2, consistency 2, plot 1 (140 tokens, ended)</summary>

> …the filthy rocks on the ground and decided to go with it. He put it in a basket and started to chew on it. Just as fast as he did, he tasted the beauty of the heavy oats. After eating the rice, Nemo was eating every moment to chew on. Now loaded Nemo and ended up to mud with his half of the juicy shrimp. Nemo was so happy with the bubbles!
>
> From that day on, Nemo and he made sure to go camping again and enjoy his dinner. Luxival was so much fun and couldn't sleep in the water getting messy or spicy. Tim loved his spicy bread and wagged his fur when he rubbed. The end.

*Judge:* The student completes the split sentence grammatically, but the continuation immediately falls into disjointed, nonsensical statements. The story lacks consistency with the oceanic setting and the main character Nemo, introducing unrelated elements like oats, camping, and a furry animal named Tim. Because the sentences do not connect into meaningful ideas, the overall narrative fails to make sense.

</details>

<details>
<summary><code>reverse_kl</code>: grammar 4, creativity 3, consistency 3, plot 1 (253 tokens, ended)</summary>

> …the ocean in the ocean and decided to take it home to eat. 
>
> He asked his mom to take the sea to the beach and asked for help. He was excited to know that the sea was smelly and he wondered if he could do it. 
>
> As he loaded his luck, he found a big anchor with a huge smile. He saw a big, red shell with lots of blue fish swimming in the ocean. Tim was so excited that he couldn't find it. He said to his mom, "Mom, please take it from the shore and relax like it needs!" 
>
> The next morning, Nemo felt so excited that he decided to go back to school. He climbed up his comfortable creek and he lay down in a big tomato and then fell asleep. He had so much fun he climbed up and went back to give his mom a safe passport. 
>
> From that day on, Nemo always remembered to take his sweet-up every day in the sea. He only welcomed his wallet by himself and promised to share it with him.
>
> The end.
>
> The end.
>
> You should be more careful, to stay up and make sure enough, accidents happen.
>
> The end.

*Judge:* The student grammatically completes the split sentence, but the resulting phrase ('saw the ocean in the ocean and decided to take it home to eat') makes little sense. Throughout the text, the sentences are largely nonsensical combinations of words and disconnected ideas, featuring sudden character changes like 'Tim' and bizarre details such as sleeping in a tomato and giving a safe passport. The story lacks logical cohesion and reads like an incoherent sequence of thoughts rather than a structured narrative.

</details>

<details>
<summary><code>on_policy_w0</code>: grammar 4, creativity 4, consistency 3, plot 3 (cut off at 256 tokens)</summary>

> …a big sign that said, "What is that, little fish. We can't see a big hole in the big rock."
>
> So, they went to the big rock and started to climb up. After a few minutes, they saw a big rock on the ground. The rock was so big and it made a loud noise. People got scared and didn't know what to do.
>
> Suddenly, a big mean man came and said, "Don't worry, I should help you. Let's see if we can find some more treasures and see what's in the water." The man said, "Don't worry, I will help you."
>
> The man followed the little fish and said, "If we are not scared, we can't help the big fish. Maybe we can come back to you, I'll be kind to the big fish."
>
> The man spent the moral of the story:
>
> The moral of the story is that it's important to not drop the stick and that it's important to be safe. So, it can be fun and try the little fish what animals thatver. If you don't do it, let go to the big fish, the little fish can make a fake.
>
> The moral of

*Judge:* The student successfully connects the split sentence by having Nemo see a big sign. However, the story quickly loses coherence, forgetting that Nemo is a fish swimming in the ocean as characters begin climbing rocks, humans appear, and the dialogue and moral degenerate into nonsensical phrases. The grammar starts reasonably well but becomes severely broken and confusing toward the end.

</details>

<details>
<summary><code>on_policy</code>: grammar 4, creativity 4, consistency 3, plot 2 (cut off at 256 tokens)</summary>

> …a big sign that was very rare and had a huge star.
>
> "I want to go see the comet," said Nemo. "I am very careful."
>
> "I don't want to go on the big rock," said the water. "But we can get it and try to give it to you."
>
> "I want to help you," the fish said. "Let's have a big have this treasure."
>
> So, Nemo and his friends went to the shore. They counted all the big animals in the sea. They saw a big mountain and a small forest. Inside the mountain were lots of ants!
>
> "Are you sure we need to get them?" said the hippo. "Yes!"
>
> "I'm going to help you," said the hippo. "Let's feed the animals."
>
> Bun thought for a minute and they looked at their neighbours. The ants were all the animals and many animals. They all sang a little fox with a snack. The hippo and the animals asked. They and Finn and Bubbles nodded them. They thought of a small fish, like zebras, like the animals.
>
> They had a different land and they made a beautiful place. Mr

*Judge:* The student successfully completes the split sentence with valid phrasing, but the writing quickly deteriorates into confusing, ungrammatical statements later in the passage. Consistency with the beginning is poorly maintained as the fish inexplicably travels on land to a shore, mountain, and forest. The story lacks a coherent plot, jumping between unrelated ideas, speaking elements, and sudden character introductions without explanation.

</details>

All four students lose the thread; none is close to the real continuation. `classical_kd` changes subject almost every sentence, from oats to camping to Tim wagging his fur. `reverse_kl` stays near the sea but its sentences make little sense, and it ends with "The end." three times. The two on-policy students hold a scene and a dialogue for several paragraphs before breaking down, which is where their consistency and plot lead comes from.

## Files

| File | Contents |
| --- | --- |
| `experiment_7_full.json` | Configuration, baseline, per-arm summary and per-seed rows. |
| `records/` | The run record for each of the 12 runs, including each run's `sample_quality` curve. |
| `experiment_7_curves.png` | The seed-mean quality curves. Redraw it with `python scripts/plot_experiment_7_curves.py`. |
| `experiment_7_samples_seed0.json` | Each arm's seed-0 continuations of 4 fixed validation prompts. |
| `experiment_7_pilot.json`, `experiment_7_pilot.png`, `experiment_7_pilot_samples.json` | The one-seed `reverse_kl` pilot that set W. |
| `seed0_sample_comparison.json` | `reverse_kl` and `on_policy` seed-0 samples from the stability check. |

The stories, their scores and the summary are in `results/gemini_judge/experiment_7/`, written by `src/gemini_eval.py`. The checkpoints are in the group bucket at `/mnt/group/experiment_7/runs/`.
