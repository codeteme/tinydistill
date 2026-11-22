"""Experiment 6: where the dark knowledge lives.

Compares NCKD over the teacher's top-k non-target tokens with NCKD over the
full vocabulary.  In the primary arm both distributions are renormalized over
the selected set, so mass outside it is dropped.  The bucket arm instead keeps
that mass as one extra category.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from distillation_experiments import NextTokenBlocks


def topk_nckd(student_logits: torch.Tensor, teacher_logits: torch.Tensor, targets: torch.Tensor, temperature: float, k: int, bucket: bool = False) -> torch.Tensor:
    """KL(teacher || student) over the teacher's top-k non-target tokens, per token position.

    The target is excluded before ranking, so every position has exactly k
    tokens.  k = vocab_size - 1 is exact full-vocabulary NCKD, and k = 1 is
    zero because one token renormalizes to probability 1 in both distributions.

    With bucket=True, the remaining non-target tokens are collected into one
    extra category, so the KL runs over k + 1 entries.  That equals the
    "between" plus "inside" parts of nckd_split, and is nonzero at k = 1.
    """
    vocab_size = teacher_logits.size(-1)
    if not 1 <= k <= vocab_size - 1:
        raise ValueError(f"k must be between 1 and {vocab_size - 1}; got {k}")
    if bucket and k == vocab_size - 1:
        raise ValueError("bucket needs at least one non-target token outside the top-k set")
    # Temperature does not change the ranking, so the set is the same at every T.
    non_target = teacher_logits.scatter(-1, targets.unsqueeze(-1), float("-inf"))
    selected = non_target.topk(k, dim=-1).indices
    s = student_logits.gather(-1, selected) / temperature
    t = teacher_logits.gather(-1, selected) / temperature
    if bucket:
        # The logsumexp of the other non-target logits acts as one logit holding their total mass.
        s_rest = student_logits.scatter(-1, targets.unsqueeze(-1), float("-inf")).scatter(-1, selected, float("-inf")) / temperature
        t_rest = non_target.scatter(-1, selected, float("-inf")) / temperature
        s = torch.cat([s, s_rest.logsumexp(-1, keepdim=True)], -1)
        t = torch.cat([t, t_rest.logsumexp(-1, keepdim=True)], -1)
    s_logp, t_logp = F.log_softmax(s, -1), F.log_softmax(t, -1)
    return (t_logp.exp() * (t_logp - s_logp)).sum(-1).mean() * temperature**2


def nckd_split(student_logits: torch.Tensor, teacher_logits: torch.Tensor, targets: torch.Tensor, temperature: float, ks) -> tuple[float, dict]:
    """Split full NCKD at the teacher's top-k boundary, averaged over token positions.

    With S the top-k set and P_S the teacher's non-target mass inside it:
    NCKD = between + inside + outside, where between is the KL over {S, not S},
    inside is P_S * KL(within S), and outside is (1 - P_S) * KL(outside S).
    Double precision keeps the small tail masses of a 50k vocabulary accurate.
    """
    s, t = student_logits.double() / temperature, teacher_logits.double() / temperature
    # The masked target sorts last, so dropping it leaves non-target tokens in teacher order.
    order = t.scatter(-1, targets.unsqueeze(-1), float("-inf")).argsort(-1, descending=True)[..., :-1]
    s_logp = F.log_softmax(s.gather(-1, order), -1)
    t_logp = F.log_softmax(t.gather(-1, order), -1)
    terms = t_logp.exp() * (t_logp - s_logp)
    scale = temperature**2
    rows = {}
    for k in ks:
        if not 1 <= k < order.size(-1):
            raise ValueError(f"k must be between 1 and {order.size(-1) - 1}; got {k}")
        in_p, out_p = t_logp[..., :k].logsumexp(-1), t_logp[..., k:].logsumexp(-1)
        in_q, out_q = s_logp[..., :k].logsumexp(-1), s_logp[..., k:].logsumexp(-1)
        between_in = in_p.exp() * (in_p - in_q)
        between_out = out_p.exp() * (out_p - out_q)
        inside = terms[..., :k].sum(-1) - between_in
        rows[k] = {
            "teacher_mass": in_p.exp().mean().item(),
            "student_mass": in_q.exp().mean().item(),
            # Positions are in teacher order, so an index below k is in the teacher's top-k.
            "overlap": (s_logp.topk(k, -1).indices < k).double().mean().item(),
            "between": (between_in + between_out).mean().item() * scale,
            "inside": inside.mean().item() * scale,
            "outside": (terms[..., k:].sum(-1) - between_out).mean().item() * scale,
            # The value topk_nckd would train on, which sets the distillation term's scale.
            "topk_loss": (inside / in_p.exp()).mean().item() * scale,
        }
    return terms.sum(-1).mean().item() * scale, rows


@torch.no_grad()
def nckd_split_table(student, teacher, valid_tokens: str, block_size: int, device: torch.device, ks, temperatures, max_blocks: int | None = 64, batch_size: int = 1, split_device: torch.device | None = None) -> list[dict]:
    """Average nckd_split over validation blocks, with one row per (temperature, k).

    Batch size does not change the averages.  It stays at 1 because nckd_split
    holds several double-precision copies of each batch's full-vocabulary logits.
    split_device moves the logits before splitting.  On a TPU, pass the CPU:
    the models still run on the TPU, and the split avoids TPU float64.
    """
    student.eval()
    loader = DataLoader(NextTokenBlocks(valid_tokens, block_size, max_blocks), batch_size=batch_size)
    totals: dict = {}
    positions = 0
    for sequence in loader:
        sequence = sequence.to(device)
        inputs, targets = sequence[:, :-1], sequence[:, 1:]
        student_logits, teacher_logits = student(inputs).logits, teacher(inputs).logits
        if split_device is not None:
            student_logits, teacher_logits, targets = (x.to(split_device) for x in (student_logits, teacher_logits, targets))
        weight = targets.numel()
        positions += weight
        for temperature in temperatures:
            full, rows = nckd_split(student_logits, teacher_logits, targets, temperature, ks)
            for k, row in rows.items():
                total = totals.setdefault((temperature, k), {"full_nckd": 0.0})
                total["full_nckd"] += full * weight
                for name, value in row.items():
                    total[name] = total.get(name, 0.0) + value * weight
    table = []
    for (temperature, k), total in totals.items():
        row = {"temperature": temperature, "k": k, **{name: value / positions for name, value in total.items()}}
        row["inside_share"] = row["inside"] / row["full_nckd"]
        table.append(row)
    return table
