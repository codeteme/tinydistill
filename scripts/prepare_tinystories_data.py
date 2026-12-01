"""Create the fixed token arrays required by Experiments 3 to 7.

With --exclude-dogs (Experiment 3), every story that mentions a dog is left out of both
arrays, and the validation split's dog stories are written to their own array instead.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

DOG_WORDS = ("dog", "dogs", "doggy", "doggie", "doggies", "puppy", "puppies", "pup", "pups")
DOG_PATTERN = re.compile(r"\b(" + "|".join(DOG_WORDS) + r")\b", re.IGNORECASE)


def dog_token_ids(tokenizer) -> set[int]:
    """Every vocabulary token that is a dog word once its leading space is removed (10 for GPT-Neo)."""
    return {i for token, i in tokenizer.get_vocab().items() if token.lstrip("Ġ").lower() in DOG_WORDS}


def mentions_dog(text: str, ids: list[int], dog_ids: set[int]) -> bool:
    # The text check catches "Puppy", which is not a single token; the token check catches
    # "bulldog", "hotdog" and "dog’s" with a garbled apostrophe, which the text check misses.
    return bool(DOG_PATTERN.search(text)) or not dog_ids.isdisjoint(ids)


def collect_tokens(dataset, tokenizer, token_limit: int, skip=None) -> tuple[np.ndarray, int]:
    """Take a deterministic dataset prefix, separating every story with EOS.

    Stories for which skip(text, ids) is true are left out and counted.
    """
    chunks, collected, skipped = [], 0, 0
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("The selected tokenizer must define eos_token_id")
    for row in dataset:
        ids = tokenizer.encode(row["text"], add_special_tokens=False)
        remaining = token_limit - collected
        if remaining <= 0:
            break
        if skip is not None and skip(row["text"], ids):
            skipped += 1
            continue
        ids.append(eos)
        ids = ids[:remaining]
        chunks.append(np.asarray(ids, dtype=np.uint16))
        collected += len(ids)
        if collected % 1_000_000 < len(ids):
            print(f"collected {collected:,}/{token_limit:,} tokens")
    if collected != token_limit:
        raise RuntimeError(f"Dataset ended after {collected:,}; needed {token_limit:,} tokens")
    return np.concatenate(chunks), skipped


def build(split: str, token_limit: int, destination: Path, tokenizer, skip=None) -> int | None:
    """Write the array and return how many stories were skipped, or None if an existing array was reused."""
    if destination.exists():
        existing = np.load(destination, mmap_mode="r")
        if existing.ndim == 1 and len(existing) == token_limit:
            print(f"Reusing {destination} ({len(existing):,} tokens)")
            return None
        raise ValueError(f"{destination} already exists but has shape {existing.shape}; remove it deliberately before rebuilding")
    print(f"Streaming TinyStories {split!r} and tokenizing a deterministic prefix")
    data = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    tokens, skipped = collect_tokens(data, tokenizer, token_limit, skip)
    np.save(destination, tokens)
    print(f"Wrote {destination} ({len(tokens):,} tokens, {skipped:,} stories skipped)")
    return skipped


def build_dog_stories(destination: Path, tokenizer, dog_ids: set[int]) -> int | None:
    """Write every validation story that mentions a dog, each followed by EOS; return the story count."""
    if destination.exists():
        print(f"Reusing {destination}")
        return None
    data = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)
    chunks = []
    for row in data:
        ids = tokenizer.encode(row["text"], add_special_tokens=False)
        if mentions_dog(row["text"], ids, dog_ids):
            chunks.append(np.asarray(ids + [tokenizer.eos_token_id], dtype=np.uint16))
    tokens = np.concatenate(chunks)
    np.save(destination, tokens)
    print(f"Wrote {destination} ({len(chunks):,} dog stories, {len(tokens):,} tokens)")
    return len(chunks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--train-tokens", type=int, default=50_000_000)
    parser.add_argument("--valid-tokens", type=int, default=1_000_000)
    parser.add_argument("--exclude-dogs", action="store_true", help="Experiment 3: leave out every story that mentions a dog")
    args = parser.parse_args()
    if args.train_tokens < 513 or args.valid_tokens < 513:
        raise ValueError("Each split needs at least 513 tokens for a 512-token context")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer_name = "EleutherAI/gpt-neo-125M"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    dog_ids = dog_token_ids(tokenizer)
    skip = (lambda text, ids: mentions_dog(text, ids, dog_ids)) if args.exclude_dogs else None
    skipped = {
        "train": build("train", args.train_tokens, output / "train_50M_tokens.npy", tokenizer, skip),
        "validation": build("validation", args.valid_tokens, output / "valid_tokens.npy", tokenizer, skip),
    }
    manifest_path = output / "data_manifest.json"
    # Keep the counts of a previous build for arrays that were reused this time.
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest = {
        "dataset": "roneneldan/TinyStories",
        "tokenizer": tokenizer_name,
        "train_split": "train", "train_tokens": args.train_tokens,
        "validation_split": "validation", "validation_tokens": args.valid_tokens,
        "story_separator_token_id": tokenizer.eos_token_id,
        "selection": "deterministic streaming prefix",
    }
    if args.exclude_dogs:
        dog_stories = build_dog_stories(output / "valid_dog_tokens.npy", tokenizer, dog_ids)
        before = previous.get("excluded_concept", {})
        dropped = {split: n if n is not None else before.get("stories_skipped", {}).get(split) for split, n in skipped.items()}
        for name in ("train_50M_tokens.npy", "valid_tokens.npy"):
            assert not np.isin(np.load(output / name, mmap_mode="r"), sorted(dog_ids)).any(), f"{name} still has a dog token"
        manifest["excluded_concept"] = {
            "words": list(DOG_WORDS),
            "token_ids": sorted(dog_ids),
            "stories_skipped": dropped,
            "held_out_file": "valid_dog_tokens.npy",
            "held_out_stories": dog_stories if dog_stories is not None else before.get("held_out_stories"),
        }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
