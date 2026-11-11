# Gemini Judge Rubric (Draft)

Isaac Vergara, 2026-11-04. Draft for team review; not yet tested on Gemini.

This rubric scores story quality for every trained model, following the GPT-Eval method in Eldan and Li [4]. Loss-based metrics stay primary, and these scores are secondary. The rubric must be frozen before any scored result is reported, because changing it later makes models scored under different versions incomparable.

## What is taken from [4], and what we added

| Item | From [4] | Ours |
| --- | --- | --- |
| Judge | GPT-4 | Gemini through the course API, with a pinned model ID |
| Prompts | About 50 hand-written story beginnings, cut mid-sentence | Same design; 50 prompts |
| Sampling | 10 completions per prompt, temperature 1 | 4 completions per prompt, temperature 1 (proposal) |
| Conversation | Verbal assessment first, then grades | Same two turns |
| Scale | Scores out of 10 | Same, plus score anchors, which [4] does not publish |
| Criteria | Grammar, creativity, consistency, plot, age group | Grammar, creativity, consistency, plot; no age group |

The proposal lists only grammar, creativity, and consistency. I added plot because Experiment 7's hypothesis is about coherent stories, and [4] already asks about it. I dropped age group because no hypothesis uses it.

## The judge prompt

Each completion gets its own new conversation. `{beginning}` is the fixed prompt, and `{completion}` is the model's text.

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

## Checks before trusting the scores

Run these on a small sample, about 20 completions per source, before scoring any experiment.

1. **The judge can tell quality apart.** Expected order: real TinyStories continuations and the 33M teacher, then the 1M baseline, then shuffled-word text. If this order fails, fix the rubric first.
2. **The scores repeat.** Re-score the same completions. If a criterion moves by more than about 1 point on average, its anchors need tightening.
3. **The scale has room.** If scores bunch at one or two values, the judge can't separate similar students, so tune the anchors before freezing.
4. **The judge doesn't drift.** Keep a fixed reference set and re-score it in every scoring batch.

## Open questions

- [ ] Which Gemini model should we pin? My usage and the API's `/models` list the options and their prices.
- [ ] How should the group split its $250 credit between Gemini and TPU? The TPU share is currently $150, but course TPU sessions failed to allocate in every zone tried and the timing run used Colab instead, so moving credit to Gemini may make sense. Any member can change the split, in $10 steps, until December 20.
- [ ] What token limit should generation use? It should be long enough for a story to finish, so measure this on the 33M teacher.
- [ ] Are the prompts from [4] available, or do we write our own 50?
- [ ] Does the team accept adding plot and dropping age group?

## Reference

[4] R. Eldan and Y. Li, "TinyStories: How small can language models be and still speak coherent English?" arXiv:2305.07759, 2023, Section 3.
