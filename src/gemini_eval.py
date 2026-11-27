"""Generate completions from trained students and score them with the Gemini judge.

The evaluation follows docs/gemini_judge_rubric.md: the 50 frozen prompts in
results/gemini_judge/eval_prompts.json, one sample per prompt and seed at T = 1, up to 256 new tokens.

Each configuration and seed gets two files in one output directory:
- `{config}_seed{seed}_completions.json`, written once by `write_completions`
- `{config}_seed{seed}_scores.json`, filled by `score_pending`, which skips completions already scored

`score_pending` gathers unscored completions from many files, shuffles them so that a configuration is not
confounded with when it was scored, and stops after `limit` calls. The course asks for no bulk jobs, so
run it in small batches; it resumes where it stopped. Generation needs torch and transformers and runs on
CPU in minutes for a 1M student; scoring needs only the standard library.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from statistics import mean, stdev

from gemini_judge import CRITERIA, JUDGE_MODEL, RUBRIC_VERSION, judge

EOS_TOKEN_ID = 50256
DEFAULT_PROMPTS = Path(__file__).resolve().parent.parent / "results" / "gemini_judge" / "eval_prompts.json"


def load_prompts(path: Path | str = DEFAULT_PROMPTS) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_student(checkpoint: Path | str | None, student_name: str = "roneneldan/TinyStories-1M"):
    """A student built like in training (from_config) with the checkpoint's weights, on CPU.

    With checkpoint=None, the pretrained `student_name` itself, such as the 33M teacher as a reference."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    if checkpoint is None:
        return AutoModelForCausalLM.from_pretrained(student_name).eval()
    model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(student_name))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval()


def generate_completions(model, prompts: dict, seed: int, temperature: float = 1.0) -> list[dict]:
    """One sample per prompt from the full distribution at `temperature`, stopping at the first EOS."""
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(prompts["tokenizer"])
    ids = torch.tensor([p["prompt_ids"] for p in prompts["prompts"]])  # Every prompt has the same length.
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=prompts["new_tokens"],
                             do_sample=True, temperature=temperature, top_k=0, top_p=1.0,
                             eos_token_id=EOS_TOKEN_ID, pad_token_id=EOS_TOKEN_ID)
    rows = []
    for prompt, generated in zip(prompts["prompts"], out[:, ids.shape[1]:].tolist()):
        ended = EOS_TOKEN_ID in generated
        tokens = generated[:generated.index(EOS_TOKEN_ID)] if ended else generated
        rows.append({"prompt_id": prompt["prompt_id"], "completion": tokenizer.decode(tokens),
                     "tokens": len(tokens), "ended": ended})
    return rows


def write_completions(out_dir: Path | str, config: str, seed: int, checkpoint: Path | str | None,
                      student_name: str = "roneneldan/TinyStories-1M", prompts_path: Path | str = DEFAULT_PROMPTS,
                      overwrite: bool = False, checkpoint_label: str | None = None,
                      temperature: float = 1.0) -> Path:
    """Generate and save one configuration and seed. An existing file is kept unless overwrite=True.

    checkpoint=None samples the pretrained `student_name`. `checkpoint_label` is what the file records as the
    checkpoint, such as its path in the group bucket, instead of the local path it was loaded from. The rubric
    samples at temperature 1.0; other temperatures are a sensitivity check and belong in their own out_dir."""
    path = Path(out_dir) / f"{config}_seed{seed}_completions.json"
    if path.exists() and not overwrite:
        return path
    prompts = load_prompts(prompts_path)
    rows = generate_completions(load_student(checkpoint, student_name), prompts, seed, temperature)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "config": config, "seed": seed,
        "checkpoint": checkpoint_label or (str(checkpoint) if checkpoint else f"pretrained {student_name}"),
        "student": student_name,
        "temperature": temperature, "new_tokens": prompts["new_tokens"], "prompts": str(prompts_path),
        "completions": rows,
    }, indent=1) + "\n", encoding="utf-8")
    return path


def _scores_path(completions_path: Path) -> Path:
    return completions_path.with_name(completions_path.name.replace("_completions.json", "_scores.json"))


def score_pending(completion_files: list[Path | str], limit: int, model: str = JUDGE_MODEL, shuffle_seed: int = 0,
                  log=print) -> int:
    """Score up to `limit` unscored completions across the files, in a shuffled order. Returns the number scored.

    Scores are saved after every call, so an interrupted batch loses nothing. A completion whose judge reply
    failed twice is saved with scores None and is not retried here; rescore it by deleting its entry."""
    prompts = {p["prompt_id"]: p["prompt"] for p in load_prompts()["prompts"]}
    pending, stores = [], {}
    for file in map(Path, completion_files):
        data = json.loads(file.read_text(encoding="utf-8"))
        out = _scores_path(file)
        store = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {
            "config": data["config"], "seed": data["seed"], "judge": model, "rubric": RUBRIC_VERSION, "scores": {}}
        if store["judge"] != model or store["rubric"] != RUBRIC_VERSION:
            raise ValueError(f"{out} was scored with {store['judge']} / {store['rubric']}; do not mix judges.")
        stores[out] = store
        pending += [(out, row) for row in data["completions"] if str(row["prompt_id"]) not in store["scores"]]
    random.Random(shuffle_seed).shuffle(pending)
    for done, (out, row) in enumerate(pending[:limit], 1):
        record = judge(prompts[row["prompt_id"]], row["completion"], model)
        stores[out]["scores"][str(row["prompt_id"])] = record
        out.write_text(json.dumps(stores[out], indent=1) + "\n", encoding="utf-8")
        if done % 25 == 0 or done == min(limit, len(pending)):
            log(f"scored {done}/{min(limit, len(pending))}; {len(pending) - done} still pending")
    return min(limit, len(pending))


def prompt_means(out_dir: Path | str, config: str) -> dict[int, dict[str, float]]:
    """Each prompt's score per criterion, averaged over the seeds that scored it."""
    by_prompt: dict[int, list[dict]] = {}
    for scores_file in sorted(Path(out_dir).glob(f"{config}_seed*_scores.json")):
        for prompt_id, record in json.loads(scores_file.read_text(encoding="utf-8"))["scores"].items():
            if record["scores"]:
                by_prompt.setdefault(int(prompt_id), []).append(record["scores"])
    if not by_prompt:
        raise ValueError(f"no scores for {config} in {out_dir}")
    return {p: {c: mean(s[c] for s in rows) for c in CRITERIA} for p, rows in by_prompt.items()}


def paired_difference(a: dict, b: dict, draws: int = 5000, seed: int = 0) -> dict[str, dict]:
    """Mean of a - b over the prompts both scored, with a 95% bootstrap interval that resamples prompts.

    a and b come from `prompt_means`. Pairing on prompts removes prompt difficulty from the comparison; the
    seeds are averaged first, so the interval reflects prompt-to-prompt variation, not training seeds."""
    prompts = sorted(set(a) & set(b))
    rng = random.Random(seed)
    out = {}
    for c in CRITERIA:
        diffs = [a[p][c] - b[p][c] for p in prompts]
        boot = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(draws))
        out[c] = {"diff": round(mean(diffs), 2), "low": round(boot[int(0.025 * draws)], 2),
                  "high": round(boot[int(0.975 * draws) - 1], 2), "prompts": len(prompts)}
    return out


def summarize(out_dir: Path | str) -> list[dict]:
    """Per configuration: each criterion's mean over seeds of the per-seed mean, with the SD across seeds.

    Also reports completions scored, missing judge replies, and the mean completion length and share that
    reached EOS, which the rubric asks to report beside the scores."""
    by_config: dict[str, list[dict]] = {}
    for scores_file in sorted(Path(out_dir).glob("*_scores.json")):
        store = json.loads(scores_file.read_text(encoding="utf-8"))
        completions = json.loads(scores_file.with_name(scores_file.name.replace("_scores.json", "_completions.json"))
                                 .read_text(encoding="utf-8"))["completions"]
        records = list(store["scores"].values())
        scored = [r["scores"] for r in records if r["scores"]]
        by_config.setdefault(store["config"], []).append({
            "seed": store["seed"],
            "scored": len(scored), "missing": len(records) - len(scored),
            "tokens": mean(c["tokens"] for c in completions), "ended": mean(c["ended"] for c in completions),
            **{c: mean(s[c] for s in scored) for c in CRITERIA if scored},
        })
    rows = []
    for config, seeds in by_config.items():
        row = {"config": config, "seeds": len(seeds), "scored": sum(s["scored"] for s in seeds),
               "missing": sum(s["missing"] for s in seeds),
               "mean_tokens": round(mean(s["tokens"] for s in seeds), 1),
               "ended_share": round(mean(s["ended"] for s in seeds), 3)}
        for c in CRITERIA:
            values = [s[c] for s in seeds if c in s]
            row[f"{c}_mean"] = round(mean(values), 2) if values else None
            row[f"{c}_sd"] = round(stdev(values), 2) if len(values) > 1 else None
        rows.append(row)
    return rows
