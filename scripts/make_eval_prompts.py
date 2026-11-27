"""Freeze the 50 story beginnings for the Gemini evaluation.

Run from the repo root: python scripts/make_eval_prompts.py
Writes results/gemini_judge/eval_prompts.json. Every model is evaluated on these exact token ids, so the
file is committed and never regenerated after scoring starts.

Prompts are the first 32 GPT-Neo tokens of TinyStories validation stories, the same kind of beginning
Experiment 7 trains on. Training uses only the train split, so no prompt was seen in training. Stories
must have at least 32 + 48 tokens, so each has a real continuation to compare with, and the 50 are evenly
spaced over the eligible stories rather than taken from the start, so they don't cluster on one topic.
"""
import json
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

COUNT, PROMPT_TOKENS, MIN_CONTINUATION, NEW_TOKENS = 50, 32, 48, 256  # 256: see the rubric's token-limit decision
OUT = Path("results/gemini_judge/eval_prompts.json")

tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M")
eligible = []
for index, row in enumerate(load_dataset("roneneldan/TinyStories", split="validation")):
    text = row["text"].strip()
    ids = tok(text).input_ids
    if len(ids) >= PROMPT_TOKENS + MIN_CONTINUATION:
        eligible.append((index, ids))

stride = len(eligible) / COUNT
chosen = [eligible[int(i * stride)] for i in range(COUNT)]
prompts = [{
    "prompt_id": n,
    "validation_index": index,
    "prompt_ids": ids[:PROMPT_TOKENS],
    "prompt": tok.decode(ids[:PROMPT_TOKENS]),
    "real_continuation": tok.decode(ids[PROMPT_TOKENS:PROMPT_TOKENS + NEW_TOKENS]),
} for n, (index, ids) in enumerate(chosen)]

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({
    "source": "roneneldan/TinyStories, validation split",
    "tokenizer": "EleutherAI/gpt-neo-125M",
    "prompt_tokens": PROMPT_TOKENS,
    "new_tokens": NEW_TOKENS,
    "eligible_stories": len(eligible),
    "prompts": prompts,
}, indent=1) + "\n", encoding="utf-8")
print(f"Wrote {len(prompts)} prompts from {len(eligible)} eligible stories to {OUT}")
