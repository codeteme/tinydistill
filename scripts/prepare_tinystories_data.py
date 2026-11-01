"""Create the fixed token arrays required by Experiments 4 and 5."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer


def collect_tokens(dataset, tokenizer, token_limit: int) -> np.ndarray:
    """Take a deterministic dataset prefix, separating every story with EOS."""
    chunks, collected = [], 0
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("The selected tokenizer must define eos_token_id")
    for row in dataset:
        ids = tokenizer.encode(row["text"], add_special_tokens=False)
        ids.append(eos)
        remaining = token_limit - collected
        if remaining <= 0:
            break
        ids = ids[:remaining]
        chunks.append(np.asarray(ids, dtype=np.uint16))
        collected += len(ids)
        if collected % 1_000_000 < len(ids):
            print(f"collected {collected:,}/{token_limit:,} tokens")
    if collected != token_limit:
        raise RuntimeError(f"Dataset ended after {collected:,}; needed {token_limit:,} tokens")
    return np.concatenate(chunks)


def build(split: str, token_limit: int, destination: Path, tokenizer):
    if destination.exists():
        existing = np.load(destination, mmap_mode="r")
        if existing.ndim == 1 and len(existing) == token_limit:
            print(f"Reusing {destination} ({len(existing):,} tokens)")
            return
        raise ValueError(f"{destination} already exists but has shape {existing.shape}; remove it deliberately before rebuilding")
    print(f"Streaming TinyStories {split!r} and tokenizing a deterministic prefix")
    data = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
    tokens = collect_tokens(data, tokenizer, token_limit)
    np.save(destination, tokens)
    print(f"Wrote {destination} ({len(tokens):,} tokens)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--train-tokens", type=int, default=50_000_000)
    parser.add_argument("--valid-tokens", type=int, default=1_000_000)
    args = parser.parse_args()
    if args.train_tokens < 513 or args.valid_tokens < 513:
        raise ValueError("Each split needs at least 513 tokens for a 512-token context")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer_name = "EleutherAI/gpt-neo-125M"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    build("train", args.train_tokens, output / "train_50M_tokens.npy", tokenizer)
    build("validation", args.valid_tokens, output / "valid_tokens.npy", tokenizer)
    manifest = {
        "dataset": "roneneldan/TinyStories",
        "tokenizer": tokenizer_name,
        "train_split": "train", "train_tokens": args.train_tokens,
        "validation_split": "validation", "validation_tokens": args.valid_tokens,
        "story_separator_token_id": tokenizer.eos_token_id,
        "selection": "deterministic streaming prefix",
    }
    (output / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {output / 'data_manifest.json'}")


if __name__ == "__main__":
    main()
