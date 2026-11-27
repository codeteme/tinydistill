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

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from distillation_experiments import (DistillationConfig, NextTokenBlocks, device_for, evaluate, forward_kl, hard_ce, load_models,
                                      seed_everything)

EOS_TOKEN_ID = 50256  # GPT-Neo's end-of-text token, which also separates stories in the data.
# The four Experiment 7 arms, all run by train_on_policy so that every arm logs the same sample-quality curve.
# classical_kd and reverse_kl never sample; reverse_kl is the on_policy warmup run for the whole run, and
# classical_kd is the same with the shared forward_kl, matching distillation_experiments.train.
ARMS = {"classical_kd", "reverse_kl", "on_policy_w0", "on_policy"}
DATA_ONLY_ARMS = {"classical_kd", "reverse_kl"}


@dataclass
class OnPolicyConfig(DistillationConfig):
    experiment: str = "on_policy"
    output_dir: str = "runs/experiment_7"
    # Experiment 7's pair and temperature; the shared defaults are Experiment 4's (1M -> 3M, T = 2).
    teacher_name: str = "roneneldan/TinyStories-33M"
    student_name: str = "roneneldan/TinyStories-1M"
    temperature: float = 1.0
    prompt_tokens: int = 32  # Prompt length: the first tokens of a story, like the Gemini evaluation's prompts.
    rollout_tokens: int = 128  # Maximum tokens the student generates per prompt.
    rollout_temperature: float = 1.0  # Sampling temperature; config.temperature softens the KL instead.
    # Rollouts generated per sampling call. Generation time barely depends on batch size (Colab v5e-1:
    # 2.08 s for 8 rows, 2.15 s for 128), so one call feeds rollout_pool / batch_size steps. Each rollout
    # is used once, at most that many steps after it was sampled. Set it to batch_size for fresh rollouts.
    rollout_pool: int = 128
    warmup_steps: int = 0  # Off-policy reverse-KL steps on the data block before sampling starts.
    # Sample quality (decision 3): every quality_every steps, and after the last step, the student continues
    # the same quality_prompts validation story starts and the teacher scores the samples. 0 turns it off.
    quality_every: int = 500
    quality_prompts: int = 128
    quality_seed: int = 0  # Fixed sampling seed, so every checkpoint and arm draws with the same random numbers.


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


def story_starts(flat: np.ndarray, prompt_tokens: int, span: int) -> np.ndarray:
    """Offsets in flat of every story whose first prompt_tokens lie in flat[:span] and contain no EOS.

    The data is stories separated by EOS and starts at a story, so stories begin at 0 and after each EOS.
    Stories shorter than prompt_tokens are skipped, so no prompt crosses into the next story.
    """
    eos = np.flatnonzero(np.asarray(flat[:span]) == EOS_TOKEN_ID)
    starts = np.concatenate(([0], eos + 1))[: len(eos)]  # Each start's own EOS is eos[i]; a last open story is dropped.
    return starts[eos - starts >= prompt_tokens]


class RolloutPool:
    """Generates rollout_pool continuations per sampling call and hands them out batch_size rows at a time.

    Prompts are the first prompt_tokens of stories from the training blocks, in an order drawn from
    their own seeded stream so that the data batches stay the same as in the off-policy arms.
    Each pass visits every story once, in a new order.
    """

    def __init__(self, student, data: NextTokenBlocks, config: OnPolicyConfig, device: torch.device):
        if config.rollout_pool % config.batch_size:
            raise ValueError("rollout_pool must be a multiple of batch_size")
        self.flat = data.flat
        # The training blocks cover flat[: n * block_size + 1].
        self.starts = story_starts(data.flat, config.prompt_tokens, data.n * data.block_size + 1)
        if len(self.starts) < config.rollout_pool:
            raise ValueError(f"Only {len(self.starts)} story starts in the training blocks; rollout_pool is {config.rollout_pool}")
        self.generator = torch.Generator().manual_seed(config.seed + 1)
        self.order, self.next_start = torch.randperm(len(self.starts), generator=self.generator), 0
        self.student, self.config, self.device = student, config, device
        self.sequences = self.mask = None
        self.next_row = 0
        self.calls = 0

    def _prompts(self) -> torch.Tensor:
        """The next rollout_pool prompts; a pass that cannot fill a whole pool is dropped, like drop_last."""
        if self.next_start + self.config.rollout_pool > len(self.order):
            self.order, self.next_start = torch.randperm(len(self.starts), generator=self.generator), 0
        picked = self.starts[self.order[self.next_start : self.next_start + self.config.rollout_pool].numpy()]
        self.next_start += self.config.rollout_pool
        offsets = picked[:, None] + np.arange(self.config.prompt_tokens)
        return torch.from_numpy(np.asarray(self.flat[offsets], dtype=np.int64))

    def _refill(self) -> None:
        prompts = self._prompts().to(self.device)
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


def quality_prompt_set(valid_tokens: str, prompt_tokens: int, count: int) -> torch.Tensor:
    """count story-start prompts spread evenly over the validation file, the same for every run."""
    flat = np.load(valid_tokens, mmap_mode="r")
    starts = story_starts(flat, prompt_tokens, len(flat))
    if len(starts) < count:
        raise ValueError(f"Only {len(starts)} story starts in {valid_tokens}; quality_prompts is {count}")
    picked = starts[np.linspace(0, len(starts) - 1, count).round().astype(np.int64)]
    return torch.from_numpy(np.asarray(flat[picked[:, None] + np.arange(prompt_tokens)], dtype=np.int64))


def repeated_ngram_share(rows: list[list[int]], n: int = 4) -> float:
    """Share of n-grams that repeat an earlier n-gram of the same sample, pooled over samples.

    Reverse KL is mode-seeking, so a student can lower the teacher's NLL by looping; this exposes that.
    """
    total = repeated = 0
    for row in rows:
        grams = [tuple(row[i : i + n]) for i in range(len(row) - n + 1)]
        total += len(grams)
        repeated += len(grams) - len(set(grams))
    return repeated / total if total else 0.0


@torch.no_grad()
def sample_quality(student, teacher, prompts: torch.Tensor, new_tokens: int, seed: int = 0) -> dict:
    """The teacher's NLL per generated token on the student's T=1 samples, and how repetitive they are.

    The NLL covers generated tokens up to and including the first EOS. The repetition share and the
    length leave out the EOS. Reseeds the global RNG, so the caller restores its own stream afterwards.
    """
    torch.manual_seed(seed)
    sequences, mask = sample_rollouts(student, prompts, new_tokens, temperature=1.0)
    start = prompts.size(1) - 1  # Logits at position i predict token i + 1.
    generated = sequences[:, prompts.size(1):]
    # Scored in chunks: logits for all 128 rows at once would take about 3 GB.
    nll = torch.cat([
        F.cross_entropy(teacher(rows[:, :-1]).logits[:, start:].float().transpose(1, 2), rows[:, start + 1:], reduction="none")
        for rows in sequences.split(16)
    ])
    mask_f = mask.to(nll.dtype)
    teacher_nll = (nll * mask_f).sum() / mask_f.sum().clamp_min(1)
    # The mask covers tokens up to the first EOS, so the tokens before it are each row's first `length`.
    lengths = (mask & (generated != EOS_TOKEN_ID)).sum(-1).cpu().tolist()
    rows = [row[:length] for row, length in zip(generated.cpu().tolist(), lengths)]
    return {
        "teacher_nll": teacher_nll.item(),
        "repeated_4gram_share": repeated_ngram_share(rows, 4),
        "mean_tokens": sum(map(len, rows)) / len(rows),
        "ended_share": (generated == EOS_TOKEN_ID).any(-1).float().mean().item(),
    }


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


def device_for_arm(runtime: str = "local") -> torch.device:
    """TorchTPU for runtime="tpu"; otherwise the shared device_for, whose TPU path needs torch_xla."""
    if runtime == "tpu":
        import torch_tpu  # noqa: F401  Registers the "tpu" device.

        return torch.device("tpu")
    return device_for(runtime)


def train_on_policy(config: OnPolicyConfig, runtime: str = "local"):
    """Train one seed of an Experiment 7 arm.

    Mirrors distillation_experiments.train, including its outputs; for classical_kd the training is the
    same as train's. Every arm sees the same data batches in the same order as train, because the
    rollout prompts come from a separately seeded stream and the quality points restore the RNG.
    """
    if config.experiment not in ARMS:
        raise ValueError(f"experiment must be one of {sorted(ARMS)}")
    if config.experiment == "on_policy_w0" and config.warmup_steps:
        raise ValueError("on_policy_w0 has no warmup; set warmup_steps=0")
    if not 0 < config.prompt_tokens < config.block_size:
        raise ValueError("prompt_tokens must be between 1 and block_size - 1")
    data_only = config.experiment in DATA_ONLY_ARMS
    data_divergence = forward_kl if config.experiment == "classical_kd" else reverse_kl
    seed_everything(config.seed)
    device = device_for_arm(runtime)
    train_data = NextTokenBlocks(config.train_tokens, config.block_size, config.max_train_blocks)
    loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True, drop_last=True)
    if len(loader) == 0:
        raise ValueError("batch_size exceeds available training blocks")
    teacher, student = load_models(config, device)
    pool = None if data_only else RolloutPool(student, train_data, config, device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=config.learning_rate)
    quality_prompts = None
    if config.quality_every:
        quality_prompts = quality_prompt_set(config.valid_tokens, config.prompt_tokens, config.quality_prompts).to(device)
    quality_curve, quality_seconds = [], 0.0

    def measure_quality(updates: int) -> None:
        nonlocal quality_seconds
        began = time.time()
        # sample_quality reseeds the global RNG; a seed drawn from this run's stream picks it up again after.
        resume_seed = int(torch.randint(2**62, ()).item())
        point = {"step": updates, **sample_quality(student, teacher, quality_prompts, config.rollout_tokens, config.quality_seed)}
        torch.manual_seed(resume_seed)
        quality_curve.append(point)
        quality_seconds += time.time() - began
        print({"quality": {k: round(v, 4) for k, v in point.items()}})

    student.train()
    started = time.time()
    rollout_tokens = 0
    updates = 0
    for step, sequence in enumerate(loader):
        if step >= config.steps:
            break
        if quality_prompts is not None and step % config.quality_every == 0:
            measure_quality(step)  # The student after `step` updates; step 0 is the random initialization.
        sequence = sequence.to(device)
        inputs, targets = sequence[:, :-1], sequence[:, 1:]
        student_logits = student(inputs).logits
        ce = hard_ce(student_logits, targets)
        on_data = data_only or step < config.warmup_steps
        if on_data:
            # The classical_kd and reverse_kl arms, and the on_policy warmup. [5] warms up on teacher
            # rollouts; here the data block stands in for them.
            with torch.no_grad():
                teacher_logits = teacher(inputs).logits
            distill = data_divergence(student_logits, teacher_logits, config.temperature)
        else:
            distill, scored = on_policy_loss(student, teacher, *pool.take(), config)
            rollout_tokens += scored
        loss = (1 - config.lambda_kd) * ce + config.lambda_kd * distill
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}: ce={ce.item()}, distill={distill.item()}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        updates += 1
        if step % config.log_every == 0:
            phase = "data" if data_only else "warmup" if on_data else "on_policy"
            print({"step": step, "phase": phase, "loss": round(loss.item(), 4), "ce": round(ce.item(), 4), "distill": round(distill.item(), 4)})
    if quality_prompts is not None and (not quality_curve or quality_curve[-1]["step"] != updates):
        measure_quality(updates)
    metrics = evaluate(student, teacher, config.valid_tokens, config.block_size, device)
    # elapsed_seconds includes quality_seconds, which classical_kd's train() does not spend; subtract it to compare arms.
    metrics.update(seed=config.seed, experiment=config.experiment, rollout_tokens=rollout_tokens, sampling_calls=pool.calls if pool else 0,
                   elapsed_seconds=round(time.time() - started, 2), quality_seconds=round(quality_seconds, 2),
                   sample_quality=quality_curve)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{config.experiment}_seed{config.seed}"
    torch.save(student.state_dict(), out / f"{stem}.pt")
    (out / f"{stem}.json").write_text(json.dumps({"config": asdict(config), "metrics": metrics}, indent=2) + "\n")
    return student, metrics
