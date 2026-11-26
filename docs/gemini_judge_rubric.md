# Gemini Judge Rubric (Draft)

Isaac Vergara, 2026-11-04; revised 2026-11-25 for the course API's limits (see "Scale" below). The judge code is `src/gemini_judge.py`.

This rubric scores story quality for every trained model, following the GPT-Eval method in Eldan and Li [4]. Loss-based metrics stay primary, and these scores are secondary. The rubric must be frozen before any scored result is reported, because changing it later makes models scored under different versions incomparable.

## What is taken from [4], and what we added

| Item | From [4] | Ours |
| --- | --- | --- |
| Judge | GPT-4 | Gemini through the course API, with a pinned model ID |
| Prompts | About 50 hand-written story beginnings, cut mid-sentence | Same design; 50 prompts |
| Sampling | 10 completions per prompt, temperature 1 | 1 completion per prompt and seed, temperature 1 (the proposal said 4; see "Scale") |
| Conversation | Verbal assessment first, then grades | One call: a short assessment, then the grades, in one JSON reply |
| Scale | Scores out of 10 | Same, plus score anchors, which [4] does not publish |
| Criteria | Grammar, creativity, consistency, plot, age group | Grammar, creativity, consistency, plot; no age group |

The proposal lists only grammar, creativity, and consistency. I added plot because Experiment 7's hypothesis is about coherent stories, and [4] already asks about it. I dropped age group because no hypothesis uses it.

## The judge prompt

Each completion gets its own call. `{beginning}` is the fixed prompt, and `{completion}` is the model's text.

**Since 2026-11-25 the two turns below are merged into one call**, which asks for the assessment and then the grades in a single JSON reply (`{"assessment": ..., "grammar": ..., ...}`). The wording is the same; the exact text is `PROMPT` in `src/gemini_judge.py`, versioned as `RUBRIC_VERSION`. The two turns are kept here as the source.

**Turn 1:**

```text
In the following exercise, the student is given a beginning of a story. The student needs to complete it into a full story. The exercise tests the student's language abilities and creativity. The symbol *** marks the separator between the prescribed beginning and the student's completion:

{beginning}***{completion}

Please provide your general assessment about the part written by the student (the one after the *** symbol). Is it grammatically correct? Is it consistent with the beginning of the story? Pay special attention to whether the student manages to complete the sentence which is split in the middle by the separator ***.

The completion may stop mid-sentence because of a length limit. Do not penalize the final unfinished sentence.
```

**Turn 2:**

```text
Now, grade the student's completion in terms of grammar, creativity, consistency with the story's beginning, and whether the plot makes sense. Give each an integer from 1 to 10, using this guide:

Grammar: 1 = mostly not valid sentences. 4 = frequent errors that often break the meaning. 7 = a few errors, meaning always clear. 10 = no errors, and the split sentence is completed correctly.

Creativity: 1 = repeated or copied phrases, with no new ideas. 4 = a generic story with little that is specific to it. 7 = at least one original event or detail that fits a children's story. 10 = several original ideas that work together. Judge this as a story for young children, not as adult fiction.

Consistency: 1 = unrelated to the beginning. 4 = keeps some names or setting, but contradicts or ignores key facts. 7 = keeps the characters and setting, with small gaps. 10 = builds directly on the details of the beginning, with no contradictions.

Plot: 1 = no connected events. 4 = events follow each other with little cause. 7 = a clear sequence with a small gap or a weak ending. 10 = events follow logically to a fitting ending, apart from any cut-off at the length limit.

Return only JSON: {"grammar": <int>, "creativity": <int>, "consistency": <int>, "plot": <int>}
```

Turn 1 follows the wording in [4], apart from the cut-off sentence, and fixes its apparent missing "In" at the start. The anchors in turn 2 are ours and are the part most likely to need tuning.

## How to run it

**Generation**
- Sample at temperature 1, four times per prompt, for each model and seed.
- Stop at EOS or a fixed token limit, the same for every model.
- Keep the prompts separate from the training data, and use the same set for all models.

**Judging**
- Call the course API's `/chat/completions` endpoint, with each member's key in `ECE661_API_KEY`.
- Use temperature 0 and a pinned model ID, and record both with the results. The course model list can change during the semester, so if the pinned model disappears, re-score everything.
- Hide the model's identity, and shuffle the order across models so that model isn't confounded with submission time.
- Retry a failed or unparseable reply once. Then log it as missing, and report the missing count per model.

**Scoring**
- Average up the levels: sample, then prompt, then seed. Report mean ± standard deviation across the 3 seeds.
- Report each criterion separately, with no composite score.
- Each seed needs 200 completions (50 prompts × 4 samples) and 400 model calls with two turns. Each configuration therefore needs 600 completions and 1,200 calls. The total depends on the final number of configurations. All members share one Gemini budget, so check the estimate against it before a large batch.

## Scale (decided 2026-11-25)

On 2026-11-25 the course staff asked groups not to run "bulk evaluation over thousands of prompts" on the Gemini API, because all groups share one course budget. The original plan, 50 prompts x 4 samples x 3 seeds x 2 turns for about 30 configurations, would have been about 36,000 calls, so it was cut:

- **One call per completion** instead of two turns.
- **One sample per prompt and seed**: 50 prompts x 3 seeds = 150 calls per configuration.
- **Only the configurations a hypothesis needs**, about 12-15: Experiment 7's four arms, Experiment 6's top-k arms and full NCKD, Experiment 5's four methods, Experiment 4's pair, and the 33M teacher and lambda = 0 baseline as references. That is about 2,000 calls, sent in small batches over several days.

The Gemini 2.5 models are no longer available on the course API, and the model list changed again on 2026-11-25.

## Evaluation prompts (decided 2026-11-25)

The 50 prompts are the first 32 GPT-Neo tokens of TinyStories validation stories, frozen with their token ids in `results/gemini_judge/eval_prompts.json` by `scripts/make_eval_prompts.py`. Training uses only the train split, so no prompt was seen in training. Only stories with at least 80 tokens qualify (21,944 of 21,990), so each prompt has a real continuation to compare with, stored beside it. The 50 are evenly spaced over the qualifying stories. 46 of the 50 stop mid-sentence, as in [4]. The same kind of beginning is what Experiment 7 trains on.

## Judge settings

- Temperature 0, and `reasoning_effort="low"`, the lowest level `gemini-3.8-flash` accepts. Without a setting, the models spend hidden reasoning tokens even on a one-word reply.
- Calls go to the course API's OpenAI-compatible endpoint, with `OPENAI_API_KEY` and `OPENAI_BASE_URL` as in the course quickstart.

## Checks before trusting the scores

Run these on a small sample, about 20 completions per source, before scoring any experiment.

1. **The judge can tell quality apart.** Expected order: real TinyStories continuations and the 33M teacher, then the 1M baseline, then shuffled-word text. If this order fails, fix the rubric first.
2. **The scores repeat.** Re-score the same completions. If a criterion moves by more than about 1 point on average, its anchors need tightening.
3. **The scale has room.** If scores bunch at one or two values, the judge can't separate similar students, so tune the anchors before freezing.
4. **The judge doesn't drift.** Keep a fixed reference set and re-score it in every scoring batch.

## Open questions

- [x] Judge model: **`gemini-3.8-flash`**, pinned 2026-11-25. Shortlist check on 20 validation story starts x 4 sources (real continuation, 33M teacher, pretrained 1M, shuffled words), each scored twice (`results/gemini_judge/judge_check_summary.json`). Both `gemini-3.8-flash` and `gemini-3.5-flash` ranked real > teacher > 1M > shuffled on every criterion and used the whole scale; 3.8-flash repeated more tightly (mean change 0.15-0.25 points against 0.29-0.36), which matters most for separating similar students. Real stories hit the ceiling on grammar and consistency, and the pretrained 1M averages 2-5, so our students will be compared in the lower half of the scale.
- [x] Credit: the group has about $100 left (2026-11-25), enough for the reduced plan. The binding limit is the shared course budget, not ours.
- [x] Token limit: **256 new tokens** (decided 2026-11-25), stopping earlier at EOS. On the 50 frozen prompts, the share of stories that finish within 128 / 192 / 256 / 384 / 512 tokens is 14 / 68 / 78 / 92 / 98% for real stories, 17 / 62 / 82 / 90 / 95% for the 33M teacher and 33 / 65 / 87 / 92 / 96% for the pretrained 1M (two samples per prompt). 128 would cut off over 80% of real and teacher stories before their ending, which depresses the plot score for every model; 256 lets about 80% finish. Experiment 7's on-policy students rarely emit EOS, so they will nearly always use all 256; report that beside their scores.
- [x] Prompts: 50 TinyStories validation story starts (decided 2026-11-25), frozen in `results/gemini_judge/eval_prompts.json`; see "Evaluation prompts".
- [ ] Does the team accept adding plot and dropping age group?

## Reference

[4] R. Eldan and Y. Li, "TinyStories: How small can language models be and still speak coherent English?" arXiv:2305.07759, 2023, Section 3.
