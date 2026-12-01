# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

ECE 661 (Fall 2026) project: do classic knowledge-distillation findings from image classification still hold for next-token prediction on TinyStories? Each of seven experiments adapts one published result. The proposal is `docs/ECE661_Project6_Proposal.docx`.

| Experiments | Topic | Owner |
| --- | --- | --- |
| 1–3 | Soft labels, temperature, unseen concept; data and teacher pipeline | Temesgen Tewolde |
| 4–5 | Reversed teacher, TCKD/NCKD/DKD | Sung-Tse Wu (commits as JayWu) |
| 6–7 | Top-k dark knowledge, divergence and on-policy; Gemini evaluation | Isaac Vergara |

Code review order: Temesgen reviews Sung-Tse, Sung-Tse reviews Isaac, Isaac reviews Temesgen. `src/distillation_experiments.py` belongs to Sung-Tse, so raise changes to it with them.

## Commands

There is no build, lint, or test framework. Checks live in notebook cells as `assert`s. Real runs need a GPU and happen on Colab; `torch` and `transformers` may be absent locally.

```bash
# Install dependencies
pip install -r requirements.txt

# Build token arrays (run from the repo root). Existing arrays of the right size are reused.
python scripts/prepare_tinystories_data.py --output-dir data_smoke --train-tokens 100000 --valid-tokens 100000      # smoke
python scripts/prepare_tinystories_data.py --output-dir data_pilot_10m --train-tokens 10000000 --valid-tokens 100000  # pilot
python scripts/prepare_tinystories_data.py --output-dir data --train-tokens 50000000 --valid-tokens 1000000          # full
```

Run one experiment with `src/` on the path, from the repo root:

```python
from distillation_experiments import DistillationConfig, run_profile, train, summarize

cfg = DistillationConfig(experiment="dkd", train_tokens="data_smoke/train_50M_tokens.npy",
                         valid_tokens="data_smoke/valid_tokens.npy")
student, metrics = train(run_profile(cfg, "smoke"))   # "smoke" = 5 steps, "pilot" = 2,000, "full" = 50M tokens
summarize("runs/experiments_4_5", "dkd")              # raises unless exactly 3 seed records exist
```

## Architecture

- **`src/distillation_experiments.py`** is the shared training code. `DistillationConfig.experiment` selects a variant, and `loss_for` dispatches on it, so adding a loss-based experiment means adding a branch there rather than a new loop. `train()` runs one seed and writes `{experiment}_seed{seed}.pt` and `.json` to `output_dir`.
- **`scripts/prepare_tinystories_data.py`** streams a deterministic TinyStories prefix, tokenizes with GPT-Neo, and separates stories with EOS. It writes flat `uint16` arrays.
- **`src/experiment_6.py`** holds the Experiment 6 top-k NCKD loss and the diagnostic that splits NCKD at the top-k boundary. It builds on `dkd_terms` and `NextTokenBlocks` from the shared file. The training arm is `experiment="nckd_topk"` with `top_k` set in the config; `loss_for` imports `topk_nckd` lazily to avoid a circular import. Give each k its own `output_dir`.
- **`src/experiment_7.py`** holds reverse KL and on-policy distillation. On-policy needs sampling inside the step, so it has its own loop, `train_on_policy`, which mirrors `train()` and writes the same outputs. The student samples continuations of a data prompt, and the loss is `(1 - lambda) CE` on the data block plus `lambda` times the reverse KL on its own tokens up to the first EOS.
- **`src/experiment_3.py`** holds the Experiment 3 evaluation: `concept_scores` measures what a model does at positions whose next token is a dog word (log-probability, top-1 rate, and Hinton's bias-offset sweep). Training reuses `train()` on data built with `prepare_tinystories_data.py --exclude-dogs`; `baseline` is the control and `classical_kd` the distilled student.
- **Notebooks launch runs; reusable logic belongs in `src/`.** `notebooks/experiment_4.ipynb` and `notebooks/experiment_5.ipynb` cover Experiments 4–5, while `notebooks/experiment_6.ipynb` covers Experiment 6. `notebooks/archive/prototype_experiments_01_to_03.ipynb` is the original prototype for Experiments 1–3, with a separate raw-text data path and a top-64 teacher cache.
- **`results/`** holds small committed metric JSONs. Data arrays, `runs/`, and checkpoints are gitignored.

Teachers run online during training, so KL and DKD terms are exact over the full vocabulary. Students are built with `from_config` and trained from scratch. The default pair is a 1M teacher and 3M student (Experiment 4); Experiment 5 uses a 33M teacher and 1M student.

## Pitfalls in the current code

- `train()` calls `evaluate` with its default `max_blocks=64`, so its metrics cover 32,768 tokens regardless of validation file size. To score the whole file, call `evaluate(..., max_blocks=None)`.
- Output names contain only the experiment and seed. Different teachers, students, top-k values, or run modes overwrite each other unless they use separate `output_dir`s.
- `DistillationConfig.max_train_blocks` defaults to 1,000. `run_profile` overrides it, but a direct `train(DistillationConfig(...))` call must pass `max_train_blocks=None` for a real run.
- The training array is always named `train_50M_tokens.npy`, whatever its size. Check the directory name, such as `data_pilot_10m/`.
- `results/pilot/` is one seed at 2,000 steps. Those numbers show the pipeline is stable, and must not be used to accept or reject a hypothesis, which requires the three-seed runs.

## Experiment 6 design

Agreed settings, chosen to match the Experiment 5 `nckd_only` run so the two stay comparable: 33M teacher, 1M student, T=2, lambda=0.5, beta=4, seeds 0–2.

- The top-k set is the **teacher's** top-k with the target excluded, so every position has exactly k tokens.
- The primary arm renormalizes both distributions over the set and drops the mass outside it. A second arm (`topk_bucket=True`, agreed 2026-11-11) keeps that mass as one extra category, which equals the "between" plus "inside" parts of `nckd_split`. Both run at k=10 and k=100.
- Beta stays fixed across k. Log NCKD scale per arm, and add a scale-matched run only if the scales differ substantially. In the one-seed pilot (`results/experiment6/topk_pilot_seed0.json`), scales spanned 1.3 (top10) to 4.3 (full NCKD) but did not predict the val-loss order, so Isaac decided on 2026-11-12 to run no scale-matched arm for now: report `nckd_scale` beside each arm and look again after the three seeds.
- Recovery is `(L_baseline - L_k) / (L_baseline - L_full)`, and top-100 counts as recovering "most" of the gain at 80% or more. The baseline is a lambda=0 run.
- In the one-seed pilot, full NCKD scored worse than the baseline. Isaac treats that as a result to report if the three-seed runs confirm it, not as a blocker; the recovery ratio is then undefined, so report each arm's loss against both references.
- Reference [5] (arXiv 2604.13016) uses reverse KL, student top-k, student-generated text, and pretrained students, so Experiment 6 tests whether its finding transfers. It is not a replication.

## Running on Colab through VS Code

Isaac runs notebooks locally in VS Code with the Colab extension and a Colab kernel, **without mounting Google Drive**. `notebooks/experiment_4.ipynb` and `notebooks/experiment_5.ipynb` instead assume the repo is in Drive.

- The kernel cannot see local files. Upload `src` and `scripts` with Explorer > right-click > Upload to Colab, and upload again after local edits.
- Colab machine files are temporary, so copy results back into `results/` before a session ends. A new session rebuilds its data.
- The GitHub repo is private, so an unauthenticated clone from Colab fails.

## Course TPU and Gemini access

The [course docs](https://ece661-26fa-tpu.github.io/#/docs) are the source for these. The page renders with JavaScript, so a plain fetch of the URL returns an empty shell; download its HTML to read the docs.

- Each member's course key covers both TPU and Gemini. Keep it in `ECE661_API_KEY`, and never commit it or print it in a notebook.
- `ece661 compute start --shape v6e-1 --hours N` starts a one-chip TPU session, which you reach over SSH or VS Code Remote-SSH. The command needs macOS, Linux, or WSL. Always set `--hours`, since the default is 24.
- A start reserves the hourly rate times the hours from the group's TPU share until the session ends, so stop sessions with `ece661 compute stop <id>`.
- The machine's disk is deleted with the session, which happens when its hours expire or after 30 idle minutes. Keep checkpoints in the group bucket at `/mnt/group`.
- Gemini goes through an OpenAI-compatible API at `https://<host>/api/v1`. The model list can change, so check `/models` or the My usage page.
- The group shares $250 of credit, split between Gemini and TPU in $10 steps until December 20, 2026.
- **PyTorch on TPU goes through `torch_tpu` (TorchTPU), not `torch_xla`.** `torch_xla` stopped at 2.9.0 (November 2025) and cannot install on Colab's Python 3.13. `pip install torch_tpu` then `torch.device("tpu")` with ordinary PyTorch code trained the 1M student on Colab's v5e-1 TPU (smoke test, 2026-11-11). `notebooks/tpu_timing.ipynb` uses it. The `runtime="tpu"` path in `train()` still uses `torch_xla` and cannot run; pointing `device_for` at `torch.device("tpu")` was enough for `train()` to run 20 steps.
- **Colab v5e-1 timing at batch 8, 33M teacher online** (`results/tpu_timing/tpu_timing.json`): minutes per full 50M-token run are about 22 for `baseline`, 34 for `classical_kd`, 50 for `dkd` (1M), and 52 for `dkd` (3M). Batch 8 fits for `dkd`, unlike on the T4. Course v6e sessions now allocate and run `torch_tpu` 0.3.0. There, reverse KL on data with the 33M teacher online takes 0.088 s/step at batch 8 (about 18 minutes per full run), about twice as fast as on v5e. On-policy timing is in `results/on_policy_timing/`.
