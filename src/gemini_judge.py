"""Gemini judge for story quality, following docs/gemini_judge_rubric.md.

One call per completion: the judge writes a short assessment, then grades grammar, creativity,
consistency and plot from 1 to 10, all in one JSON reply. The course API is OpenAI-compatible; the key
and base URL come from OPENAI_API_KEY and OPENAI_BASE_URL, as in the course quickstart. Only the
standard library is used, so this runs anywhere without the openai package.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.error
import urllib.request

CRITERIA = ("grammar", "creativity", "consistency", "plot")
# Pinned 2026-11-25 after the shortlist check (results/gemini_judge/judge_check_summary.json). If the course
# API drops it, re-score everything with the new model rather than mixing judges.
JUDGE_MODEL = "gemini-3.8-flash"
RUBRIC_VERSION = "one-turn-v1"

PROMPT = """In the following exercise, the student is given a beginning of a story. The student needs to complete it into a full story. The exercise tests the student's language abilities and creativity. The symbol *** marks the separator between the prescribed beginning and the student's completion:

{beginning}***{completion}

First, write a short general assessment of the part written by the student (the one after the *** symbol). Is it grammatically correct? Is it consistent with the beginning of the story? Pay special attention to whether the student manages to complete the sentence which is split in the middle by the separator ***.

The completion may stop mid-sentence because of a length limit. Do not penalize the final unfinished sentence.

Then grade the student's completion in terms of grammar, creativity, consistency with the story's beginning, and whether the plot makes sense. Give each an integer from 1 to 10, using this guide:

Grammar: 1 = mostly not valid sentences. 4 = frequent errors that often break the meaning. 7 = a few errors, meaning always clear. 10 = no errors, and the split sentence is completed correctly.

Creativity: 1 = repeated or copied phrases, with no new ideas. 4 = a generic story with little that is specific to it. 7 = at least one original event or detail that fits a children's story. 10 = several original ideas that work together. Judge this as a story for young children, not as adult fiction.

Consistency: 1 = unrelated to the beginning. 4 = keeps some names or setting, but contradicts or ignores key facts. 7 = keeps the characters and setting, with small gaps. 10 = builds directly on the details of the beginning, with no contradictions.

Plot: 1 = no connected events. 4 = events follow each other with little cause. 7 = a clear sequence with a small gap or a weak ending. 10 = events follow logically to a fitting ending, apart from any cut-off at the length limit.

Return only JSON: {{"assessment": "<two or three sentences>", "grammar": <int>, "creativity": <int>, "consistency": <int>, "plot": <int>}}"""


def judge_prompt(beginning: str, completion: str) -> str:
    return PROMPT.format(beginning=beginning, completion=completion)


def parse_scores(text: str) -> dict | None:
    """The scores from a judge reply, or None if any criterion is missing or out of range."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        reply = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    scores = {}
    for name in CRITERIA:
        value = reply.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 10:
            return None
        scores[name] = value
    scores["assessment"] = str(reply.get("assessment", ""))
    return scores


def chat(model: str, prompt: str, reasoning_effort: str | None = "low", timeout: float = 120.0) -> dict:
    """One chat completion at temperature 0. Returns the reply text and the token usage."""
    base_url = os.environ.get("OPENAI_BASE_URL", "").rstrip("/")
    key = os.environ.get("OPENAI_API_KEY", "")
    if not base_url or not key:
        raise RuntimeError("Set OPENAI_API_KEY and OPENAI_BASE_URL to the course key and gateway URL.")
    body = {"model": model, "temperature": 0, "messages": [{"role": "user", "content": prompt}]}
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    request = urllib.request.Request(base_url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        reply = json.load(response)
    usage = reply.get("usage") or {}
    return {
        "text": reply["choices"][0]["message"]["content"] or "",
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0,
    }


def judge(beginning: str, completion: str, model: str = JUDGE_MODEL, reasoning_effort: str | None = "low") -> dict:
    """Score one completion. Retries once on a failed call or an unparseable reply, then reports it missing."""
    record = {"model": model, "rubric": RUBRIC_VERSION, "reasoning_effort": reasoning_effort, "scores": None,
              "error": None, "attempts": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
    for attempt in range(2):
        record["attempts"] = attempt + 1
        try:
            reply = chat(model, judge_prompt(beginning, completion), reasoning_effort)
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as error:
            detail = error.read()[:300].decode(errors="replace") if isinstance(error, urllib.error.HTTPError) else ""
            record["error"] = f"{type(error).__name__}: {error} {detail}".strip()
            # The course gateway returns bursts of 502s; a short pause only lands inside the same burst.
            time.sleep(60 if getattr(error, "code", 0) >= 500 else 5)
            continue
        for name in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
            record[name] += reply[name]
        record["scores"] = parse_scores(reply["text"])
        if record["scores"] is not None:
            record["error"] = None
            return record
        record["error"] = "unparseable reply: " + reply["text"][:200]
    return record


def judge_all(items: list[dict], model: str = JUDGE_MODEL, reasoning_effort: str | None = "low", seed: int = 0,
              pause: float = 0.5, log=print) -> list[dict]:
    """Score items of the form {"beginning", "completion", ...} in a shuffled order, so the source of a
    completion is not confounded with when it was scored. Extra keys are copied into each result."""
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    results = [None] * len(items)
    for done, index in enumerate(order, 1):
        item = items[index]
        results[index] = {**{k: v for k, v in item.items() if k not in ("beginning", "completion")},
                          **judge(item["beginning"], item["completion"], model, reasoning_effort)}
        if done % 20 == 0 or done == len(items):
            log(f"{model}: {done}/{len(items)} scored")
        time.sleep(pause)
    return results
