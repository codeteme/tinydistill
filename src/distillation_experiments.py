"""Reproducible implementations for Proposal experiments 4 and 5.

The input arrays are flat GPT-Neo token IDs.  A training example consists of
512 input tokens and their 512 next-token labels, so no label is silently
dropped at a block boundary.  Teacher distributions are evaluated online:
this is deliberately more expensive than a top-k cache, but it makes the
weak-teacher and exact DKD comparisons mathematically valid.
"""

from __future__ import annotations

import csv
import json
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForCausalLM


Experiment = Literal["baseline", "weak_teacher", "teacher_free_control", "classical_kd", "tckd_only", "nckd_only", "dkd", "nckd_topk"]


@dataclass
class DistillationConfig:
    train_tokens: str = "data/train_50M_tokens.npy"
    valid_tokens: str = "data/valid_tokens.npy"
    output_dir: str = "runs/experiments_4_5"
    teacher_name: str = "roneneldan/TinyStories-1M"
    student_name: str = "roneneldan/TinyStories-3M"
    experiment: Experiment = "weak_teacher"
    seed: int = 0
    block_size: int = 512
    batch_size: int = 8
    steps: int = 100
    learning_rate: float = 1e-3
    temperature: float = 2.0
    lambda_kd: float = 0.5
    label_smoothing: float = 0.1
    alpha_tckd: float = 1.0
    beta_nckd: float = 4.0
    top_k: int | None = None  # Experiment 6: size of the teacher's top-k set for nckd_topk.
    topk_bucket: bool = False  # Experiment 6: keep the mass outside the top-k set as one extra category.
    max_train_blocks: int | None = 1000
    log_every: int = 20


def run_profile(config: DistillationConfig, mode: Literal["smoke", "pilot", "full"] = "smoke") -> DistillationConfig:
    """Return a smoke check, a 2,000-step pilot, or the full 50M-token run.

    `smoke` is intentionally tiny: it verifies model download, data layout,
    forward/backward passes, loss, metrics, and output persistence.  `full`
    is one pass over 50M tokens for the selected batch/context size.  Change
    only this mode in a notebook; do not confuse a successful smoke run with
    an experimental result.
    """
    if mode == "smoke":
        return replace(config, steps=5, max_train_blocks=max(64, config.batch_size * 5))
    if mode == "pilot":
        # One seed and 2,000 steps over the separate 10M-token pilot set.
        return replace(config, steps=2_000, max_train_blocks=None)
    if mode == "full":
        token_budget = 50_000_000
        full_steps = token_budget // (config.batch_size * config.block_size)
        return replace(config, steps=full_steps, max_train_blocks=None)
    raise ValueError("mode must be 'smoke', 'pilot', or 'full'")


class NextTokenBlocks(Dataset):
    """Non-overlapping context windows, retaining every next-token target."""

    def __init__(self, path: str, block_size: int, limit: int | None = None):
        token_path = Path(path)
        if not token_path.is_file():
            raise FileNotFoundError(f"Missing token array: {token_path}")
        flat = np.load(token_path, mmap_mode="r")
        if flat.ndim != 1:
            raise ValueError(f"{token_path} must be a flat token array; got shape {flat.shape}")
        n = (len(flat) - 1) // block_size
        if n <= 0:
            raise ValueError(f"{token_path} needs at least {block_size + 1} token IDs")
        if limit is not None:
            n = min(n, limit)
        self.flat, self.block_size, self.n = flat, block_size, n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, index: int) -> torch.Tensor:
        start = index * self.block_size
        return torch.from_numpy(np.asarray(self.flat[start : start + self.block_size + 1], dtype=np.int64))


def device_for(runtime: str = "local") -> torch.device:
    if runtime == "tpu":
        import torch_xla.core.xla_model as xm
        return xm.xla_device()
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_models(config: DistillationConfig, device: torch.device):
    teacher = AutoModelForCausalLM.from_pretrained(config.teacher_name).to(device).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    # from_config is intentional: each student is trained from scratch.
    student = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(config.student_name)).to(device)
    return teacher, student


def hard_ce(student_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(student_logits.flatten(0, 1), targets.flatten())


def forward_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """KL(p_teacher(T) || p_student(T)), averaged over token positions."""
    return F.kl_div(
        F.log_softmax(student_logits / temperature, dim=-1),
        F.softmax(teacher_logits / temperature, dim=-1),
        reduction="none",
    ).sum(-1).mean() * temperature**2


def dkd_terms(student_logits: torch.Tensor, teacher_logits: torch.Tensor, targets: torch.Tensor, temperature: float):
    """Exact language-model TCKD/NCKD; each returned term is per token position."""
    s = student_logits / temperature
    t = teacher_logits / temperature
    target = targets.unsqueeze(-1)
    s_logp, t_logp = F.log_softmax(s, -1), F.log_softmax(t, -1)
    s_target = s_logp.gather(-1, target).squeeze(-1)
    t_target = t_logp.gather(-1, target).squeeze(-1)
    s_other = (1 - s_target.exp()).clamp_min(1e-8).log()
    t_other = (1 - t_target.exp()).clamp_min(1e-8).log()
    # KL between {target, all-other}; unlike CE this is reported as an actual KL.
    t_target_p, t_other_p = t_target.exp(), t_other.exp()
    tckd = (t_target_p * (t_target - s_target) + t_other_p * (t_other - s_other)).mean()

    # Mask only the target class, then both softmaxes normalize over non-target classes.
    non_target = torch.ones_like(s, dtype=torch.bool).scatter_(-1, target, False)
    masked_s = s.masked_fill(~non_target, float("-inf"))
    masked_t = t.masked_fill(~non_target, float("-inf"))
    s_non = F.log_softmax(masked_s, -1)
    t_non = F.softmax(masked_t, -1)
    # Set the excluded target position to finite zero *before* multiplying.
    # Otherwise KL's formal 0 * (log(0) - -inf) can materialize as NaN.
    s_non = s_non.masked_fill(~non_target, 0.0)
    t_non = t_non.masked_fill(~non_target, 0.0)
    nckd = (t_non * (t_non.clamp_min(1e-12).log() - s_non)).sum(-1).mean()
    return tckd * temperature**2, nckd * temperature**2


def loss_for(config: DistillationConfig, student_logits: torch.Tensor, teacher_logits: torch.Tensor, targets: torch.Tensor):
    ce = hard_ce(student_logits, targets)
    if config.experiment == "baseline":
        return ce, {"ce": ce.detach()}
    if config.experiment == "teacher_free_control":
        # The required no-teacher comparison: conventional uniform label smoothing.
        smooth = F.cross_entropy(student_logits.flatten(0, 1), targets.flatten(), label_smoothing=config.label_smoothing)
        return smooth, {"ce": ce.detach(), "smoothed_ce": smooth.detach()}
    if config.experiment == "nckd_topk":
        # Experiment 6. This returns before the full-vocabulary terms, which top-k does not need.
        # Imported here because experiment_6 imports from this module.
        from experiment_6 import topk_nckd

        if config.top_k is None:
            raise ValueError("nckd_topk needs config.top_k")
        nckd = topk_nckd(student_logits, teacher_logits, targets, config.temperature, config.top_k, config.topk_bucket)
        loss = (1 - config.lambda_kd) * ce + config.lambda_kd * config.beta_nckd * nckd
        return loss, {"ce": ce.detach(), "nckd": nckd.detach()}
    kd = forward_kl(student_logits, teacher_logits, config.temperature)
    if config.experiment in {"weak_teacher", "classical_kd"}:
        loss = (1 - config.lambda_kd) * ce + config.lambda_kd * kd
        return loss, {"ce": ce.detach(), "kd": kd.detach()}
    tckd, nckd = dkd_terms(student_logits, teacher_logits, targets, config.temperature)
    if config.experiment == "tckd_only":
        distill = config.alpha_tckd * tckd
    elif config.experiment == "nckd_only":
        distill = config.beta_nckd * nckd
    elif config.experiment == "dkd":
        distill = config.alpha_tckd * tckd + config.beta_nckd * nckd
    else:
        raise ValueError(f"Unsupported distillation experiment: {config.experiment}")
    loss = (1 - config.lambda_kd) * ce + config.lambda_kd * distill
    return loss, {"ce": ce.detach(), "kd": kd.detach(), "tckd": tckd.detach(), "nckd": nckd.detach()}


@torch.no_grad()
def evaluate(student, teacher, valid_tokens: str, block_size: int, device: torch.device, max_blocks: int | None = 64):
    student.eval()
    data = NextTokenBlocks(valid_tokens, block_size, max_blocks)
    loader = DataLoader(data, batch_size=8)
    ce_values, agreements = [], []
    for sequence in loader:
        sequence = sequence.to(device)
        inputs, targets = sequence[:, :-1], sequence[:, 1:]
        student_logits, teacher_logits = student(inputs).logits, teacher(inputs).logits
        ce_values.append(hard_ce(student_logits, targets).item())
        agreements.append((student_logits.argmax(-1) == teacher_logits.argmax(-1)).float().mean().item())
    loss = float(np.mean(ce_values))
    return {"val_loss": loss, "perplexity": float(np.exp(loss)), "teacher_agreement": float(np.mean(agreements))}


def train(config: DistillationConfig, runtime: str = "local"):
    """Train one seed and persist its configuration and evaluation metrics."""
    seed_everything(config.seed)
    device = device_for(runtime)
    train_data = NextTokenBlocks(config.train_tokens, config.block_size, config.max_train_blocks)
    loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True, drop_last=True)
    if len(loader) == 0:
        raise ValueError("batch_size exceeds available training blocks")
    teacher, student = load_models(config, device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=config.learning_rate)
    student.train()
    started = time.time()
    for step, sequence in enumerate(loader):
        if step >= config.steps:
            break
        sequence = sequence.to(device)
        inputs, targets = sequence[:, :-1], sequence[:, 1:]
        student_logits = student(inputs).logits
        # Do not query the teacher during the teacher-free control's training.
        # It is still used once during evaluation for the agreement metric.
        if config.experiment == "teacher_free_control":
            teacher_logits = None
        else:
            with torch.no_grad():
                teacher_logits = teacher(inputs).logits
        loss, metrics = loss_for(config, student_logits, teacher_logits, targets)
        if not torch.isfinite(loss):
            diagnostic = {name: float(value.detach().float().cpu()) for name, value in metrics.items()}
            raise FloatingPointError(f"Non-finite loss at step {step}: {diagnostic}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if runtime == "tpu":
            import torch_xla.core.xla_model as xm
            xm.optimizer_step(optimizer, barrier=False)
        else:
            optimizer.step()
        if step % config.log_every == 0:
            print({"step": step, "loss": round(loss.item(), 4), **{k: round(v.item(), 4) for k, v in metrics.items()}})
    metrics = evaluate(student, teacher, config.valid_tokens, config.block_size, device)
    metrics.update(seed=config.seed, experiment=config.experiment, elapsed_seconds=round(time.time() - started, 2))
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{config.experiment}_seed{config.seed}"
    torch.save(student.state_dict(), out / f"{stem}.pt")
    (out / f"{stem}.json").write_text(json.dumps({"config": asdict(config), "metrics": metrics}, indent=2) + "\n")
    return student, metrics


def summarize(output_dir: str, experiment: str) -> dict:
    """Aggregate the three required per-seed JSON records as mean ± sample SD."""
    records = []
    for path in sorted(Path(output_dir).glob(f"{experiment}_seed*.json")):
        records.append(json.loads(path.read_text())["metrics"])
    if len(records) != 3:
        raise ValueError(f"Need exactly 3 seed records for {experiment}; found {len(records)}")
    result = {"experiment": experiment, "n_seeds": len(records)}
    for name in ("val_loss", "perplexity", "teacher_agreement"):
        values = np.array([row[name] for row in records], dtype=float)
        result[f"{name}_mean"] = float(values.mean())
        result[f"{name}_std"] = float(values.std(ddof=1))
    with (Path(output_dir) / f"{experiment}_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=result.keys())
        writer.writeheader(); writer.writerow(result)
    return result
