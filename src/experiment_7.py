"""Experiment 7: forward KL, reverse KL, and on-policy distillation.

On-policy distillation follows GKD (Agarwal et al. [7]): the student samples
continuations of prompts cut from the training data, and is trained toward the
teacher with a token-level reverse KL on its own samples.  Gradients do not
flow through the sampling.  Every arm keeps the hard-label CE on the data
block, so the arms differ only in the distillation term:
L = (1 - lambda) CE + lambda D.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from distillation_experiments import DistillationConfig, NextTokenBlocks, device_for, evaluate, hard_ce, load_models, seed_everything

EOS_TOKEN_ID = 50256  # GPT-Neo's end-of-text token, which also separates stories in the data.


@dataclass
class OnPolicyConfig(DistillationConfig):
    experiment: str = "on_policy"
    output_dir: str = "runs/experiment_7"
    prompt_tokens: int = 64  # Prompt length, cut from the start of each training block.
    rollout_tokens: int = 128  # Maximum tokens the student generates per prompt.
    rollout_temperature: float = 1.0  # Sampling temperature; config.temperature softens the KL instead.
    # Rollouts generated per sampling call. Generation time barely depends on batch size (Colab v5e-1:
    # 2.08 s for 8 rows, 2.15 s for 128), so one call feeds rollout_pool / batch_size steps. Each rollout
    # is used once, at most that many steps after it was sampled. Set it to batch_size for fresh rollouts.
    rollout_pool: int = 128
    warmup_steps: int = 0  # Off-policy reverse-KL steps on the data block before sampling starts.


def reverse_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float, mask: torch.Tensor | None = None) -> torch.Tensor:
    """KL(student || teacher) at temperature T, times T^2, averaged over the positions in mask."""
    s_logp = F.log_softmax(student_logits / temperature, -1)
    t_logp = F.log_softmax(teacher_logits / temperature, -1)
    per_position = (s_logp.exp() * (s_logp - t_logp)).sum(-1)
    if mask is None:
        return per_position.mean() * temperature**2
    mask = mask.to(per_position.dtype)
    return (per_position * mask).sum() / mask.sum().clamp_min(1) * temperature**2


def generated_mask(generated: torch.Tensor) -> torch.Tensor:
    """Mark generated tokens up to and including the first EOS.

    A story ends at EOS, and generate pads finished rows with EOS, so later
    positions are not part of the sample.
    """
    is_eos = (generated == EOS_TOKEN_ID).long()
    return (is_eos.cumsum(-1) - is_eos) == 0


@torch.no_grad()
def sample_rollouts(student, prompts: torch.Tensor, new_tokens: int, temperature: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample continuations from the full student distribution, with no top-k or top-p cut."""
    was_training = student.training
    student.eval()
    sequences = student.generate(
        prompts, attention_mask=torch.ones_like(prompts), do_sample=True, temperature=temperature,
        top_k=0, top_p=1.0, max_new_tokens=new_tokens, pad_token_id=EOS_TOKEN_ID,
    )
    student.train(was_training)
    return sequences, generated_mask(sequences[:, prompts.size(1):])


class RolloutPool:
    """Generates rollout_pool continuations per sampling call and hands them out batch_size rows at a time.

    Prompts are the first prompt_tokens of shuffled training blocks, drawn from their own seeded
    stream so that the data batches stay the same as in the off-policy arms.
    """

    def __init__(self, student, data: NextTokenBlocks, config: OnPolicyConfig, device: torch.device):
        if config.rollout_pool % config.batch_size:
            raise ValueError("rollout_pool must be a multiple of batch_size")
        generator = torch.Generator().manual_seed(config.seed + 1)
        self.loader = DataLoader(data, batch_size=config.rollout_pool, shuffle=True, drop_last=True, generator=generator)
        if len(self.loader) == 0:
            raise ValueError("rollout_pool exceeds available training blocks")
        self.student, self.config, self.device = student, config, device
        self.batches = iter(self.loader)
        self.sequences = self.mask = None
        self.next_row = 0
        self.calls = 0

    def _refill(self) -> None:
        try:
            blocks = next(self.batches)
        except StopIteration:
            self.batches = iter(self.loader)
            blocks = next(self.batches)
        prompts = blocks[:, : self.config.prompt_tokens].to(self.device)
        self.sequences, self.mask = sample_rollouts(self.student, prompts, self.config.rollout_tokens, self.config.rollout_temperature)
        self.next_row = 0
        self.calls += 1

    def take(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The next batch_size rollouts and their masks over the generated tokens."""
        if self.sequences is None or self.next_row == self.sequences.size(0):
            self._refill()
        rows = slice(self.next_row, self.next_row + self.config.batch_size)
        self.next_row += self.config.batch_size
        return self.sequences[rows], self.mask[rows]


def on_policy_loss(student, teacher, sequences: torch.Tensor, mask: torch.Tensor, config: OnPolicyConfig) -> tuple[torch.Tensor, int]:
    """Reverse KL on the student's own continuations; also returns the number of tokens scored."""
    inputs = sequences[:, :-1]
    student_logits = student(inputs).logits
    with torch.no_grad():
        teacher_logits = teacher(inputs).logits
    # The logits at position i predict token i + 1, so generated tokens start at prompt length - 1.
    start = config.prompt_tokens - 1
    loss = reverse_kl(student_logits[:, start:], teacher_logits[:, start:], config.temperature, mask)
    return loss, int(mask.sum())


def train_on_policy(config: OnPolicyConfig, runtime: str = "local"):
    """Train one on-policy seed; mirrors distillation_experiments.train, including its outputs."""
    if not 0 < config.prompt_tokens < config.block_size:
        raise ValueError("prompt_tokens must be between 1 and block_size - 1")
    seed_everything(config.seed)
    device = device_for(runtime)
    train_data = NextTokenBlocks(config.train_tokens, config.block_size, config.max_train_blocks)
    loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True, drop_last=True)
    if len(loader) == 0:
        raise ValueError("batch_size exceeds available training blocks")
    teacher, student = load_models(config, device)
    pool = RolloutPool(student, train_data, config, device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=config.learning_rate)
    student.train()
    started = time.time()
    rollout_tokens = 0
    for step, sequence in enumerate(loader):
        if step >= config.steps:
            break
        sequence = sequence.to(device)
        inputs, targets = sequence[:, :-1], sequence[:, 1:]
        student_logits = student(inputs).logits
        ce = hard_ce(student_logits, targets)
        if step < config.warmup_steps:
            # [5] warms up on teacher rollouts; here the data block stands in for them.
            with torch.no_grad():
                teacher_logits = teacher(inputs).logits
            distill = reverse_kl(student_logits, teacher_logits, config.temperature)
        else:
            distill, scored = on_policy_loss(student, teacher, *pool.take(), config)
            rollout_tokens += scored
        loss = (1 - config.lambda_kd) * ce + config.lambda_kd * distill
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}: ce={ce.item()}, distill={distill.item()}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % config.log_every == 0:
            phase = "warmup" if step < config.warmup_steps else "on_policy"
            print({"step": step, "phase": phase, "loss": round(loss.item(), 4), "ce": round(ce.item(), 4), "reverse_kl": round(distill.item(), 4)})
    metrics = evaluate(student, teacher, config.valid_tokens, config.block_size, device)
    metrics.update(seed=config.seed, experiment=config.experiment, rollout_tokens=rollout_tokens, sampling_calls=pool.calls,
                   elapsed_seconds=round(time.time() - started, 2))
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{config.experiment}_seed{config.seed}"
    torch.save(student.state_dict(), out / f"{stem}.pt")
    (out / f"{stem}.json").write_text(json.dumps({"config": asdict(config), "metrics": metrics}, indent=2) + "\n")
    return student, metrics
