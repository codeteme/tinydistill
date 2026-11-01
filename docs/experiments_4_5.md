# Distillation Experiments 4–5

`src/distillation_experiments.py` is the executable implementation for the project
proposal's reversed-teacher and decoupled-distillation experiments.  It uses
online teacher logits, so the reported forward-KL and DKD terms are exact over
the complete vocabulary.

Before a real run, create the two flat, one-dimensional NumPy arrays named in
`DistillationConfig`: `data/train_50M_tokens.npy` and `data/valid_tokens.npy`.  They
must contain GPT-Neo token IDs from the same tokenizer used by both
TinyStories checkpoints.  Each sample has 512 input tokens and all 512
next-token labels.

The Colab notebook first creates a separate 100k-token `data_smoke/` set. It
is only for feasibility checks; the full launcher always uses the separate
50M-token `data/` set.

Run one smoke test first (this is intentionally not an experimental result):

```python
from distillation_experiments import DistillationConfig, train

cfg = DistillationConfig(experiment="dkd", steps=5, max_train_blocks=64)
student, metrics = train(cfg)
print(metrics)
```

Alternatively use `run_profile(DistillationConfig(...), "smoke")`; changing only the
second argument to `"full"` produces the corresponding full 50M-token budget
for that batch size and context length.

For experiment 4, keep the default 1M teacher and 3M student, and run all
three seeds for both variants:

```python
for variant in ("weak_teacher", "teacher_free_control"):
    for seed in range(3):
        train(DistillationConfig(experiment=variant, seed=seed, steps=12_207,
                        max_train_blocks=None))
```

For experiment 5, use a 33M teacher and 1M student, then run the four
ablations with three seeds each:

```python
for variant in ("classical_kd", "tckd_only", "nckd_only", "dkd"):
    for seed in range(3):
        train(DistillationConfig(
            teacher_name="roneneldan/TinyStories-33M",
            student_name="roneneldan/TinyStories-1M",
            experiment=variant, seed=seed, steps=12_207, max_train_blocks=None,
        ))
```

After each completed three-seed variant, run
`summarize("runs/experiments_4_5", "<variant>")`.  It refuses to aggregate fewer or more
than three records, writes a CSV, and reports validation loss, perplexity, and
teacher agreement as mean and sample standard deviation.

This intentionally does not claim that a teacher-free method is identical to
weak-teacher KD: it is the explicit uniform-label-smoothing control proposed
for testing that question.

`steps=100` is deliberately the smoke-test default.  For one pass over the
proposal's fixed 50M tokens with `batch_size=8` and `block_size=512`, use
`steps=12_207` (or recompute it if either batch size, sequence length, or token
budget changes).  Record the final token budget with every result.
