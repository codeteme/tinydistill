"""Experiment 3: can a student learn a concept it never sees, from the teacher's soft labels alone?

Training reuses train() from the shared file, on data built with
`prepare_tinystories_data.py --exclude-dogs`: `baseline` (hard labels only) is the control and
`classical_kd` (forward KL at T = 1, lambda = 0.5) the distilled student. This file holds the
evaluation: what each model does at the held-out positions where the next token is a dog word.
"""

from __future__ import annotations

import re

import torch
from torch.utils.data import DataLoader

from distillation_experiments import NextTokenBlocks


def word_token_ids(tokenizer, words) -> list[int]:
    """Every vocabulary token that is one of `words` once its leading space is removed, ignoring case."""
    return sorted(i for token, i in tokenizer.get_vocab().items() if token.lstrip("Ġ").lower() in words)


def word_pattern(words) -> re.Pattern:
    return re.compile(r"\b(" + "|".join(words) + r")\b", re.IGNORECASE)


@torch.no_grad()
def concept_scores(model, tokens: str, block_size: int, device: torch.device, concept_ids: list[int],
                   offsets=(0.0,), max_blocks: int | None = None) -> dict:
    """How a model treats a set of tokens at the positions where the next token is in the set.

    At those positions: the mean log-probability of the actual next token, the mean log of the whole
    set's probability, and the share where the model's top guess is in the set. Each offset repeats
    the top-guess share after adding that constant to the set's logits, which is Hinton's bias fix
    for the omitted 3; `false_alarm` is the share of all other positions whose top guess becomes a
    set token at that offset.
    """
    model.eval()
    loader = DataLoader(NextTokenBlocks(tokens, block_size, max_blocks), batch_size=8)
    ids = torch.tensor(concept_ids, device=device)
    target_lp, set_lp, best_in, best_out, hits = [], [], [], [], []
    for sequence in loader:
        inputs, targets = sequence[:, :-1], sequence[:, 1:]
        logits = model(inputs.to(device)).logits.float()
        logp = torch.log_softmax(logits, dim=-1)
        # Every tensor keeps a fixed shape on the device; the positions are picked out on the CPU.
        target_lp.append(logp.gather(-1, targets.to(device).unsqueeze(-1)).squeeze(-1).cpu())
        set_lp.append(torch.logsumexp(logp.index_select(-1, ids), dim=-1).cpu())
        best_in.append(logits.index_select(-1, ids).max(-1).values.cpu())
        best_out.append(logits.index_fill(-1, ids, float("-inf")).max(-1).values.cpu())
        hits.append(torch.isin(targets, torch.tensor(concept_ids)))
    target_lp, set_lp, best_in, best_out, hits = (torch.cat(x).flatten() for x in (target_lp, set_lp, best_in, best_out, hits))
    result = {
        "positions": int(hits.sum()),
        "mean_logprob_target": float(target_lp[hits].mean()),
        "mean_logprob_set": float(set_lp[hits].mean()),
    }
    for offset in offsets:
        top_in_set = best_in + offset > best_out
        result[f"top1_in_set@{offset:g}"] = float(top_in_set[hits].float().mean())
        result[f"false_alarm@{offset:g}"] = float(top_in_set[~hits].float().mean())
    return result


def mention_count(rows: list[dict], pattern: re.Pattern) -> int:
    """How many generated stories (rows from gemini_eval.generate_completions) match the pattern."""
    return sum(bool(pattern.search(row["completion"])) for row in rows)
