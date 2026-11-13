# TinyStories Knowledge Distillation

ECE 661 project code for controlled TinyStories language-model distillation.
This repository currently contains the reproducible implementations and pilot
results for:

- Experiment 1 — soft labels versus ground truth (complete, three seeds, both student sizes).
- Experiment 2 — temperature sweep (complete, three seeds, both student sizes).
- Experiment 4 — weak-teacher versus teacher-free training.
- Experiment 5 — classical KD, TCKD-only, NCKD-only, and full DKD.

## Repository layout

- `experiment_1_soft_labels.ipynb` — self-contained Colab notebook for the hard/soft-label comparison.
- `experiment_2_temperature.ipynb` — self-contained Colab notebook for the temperature sweep.
- `notebooks/distillation_experiments_4_5.ipynb` — Colab launcher with smoke, pilot, and full modes.
- `src/distillation_experiments.py` — training, DKD losses, evaluation, and aggregation.
- `scripts/prepare_tinystories_data.py` — deterministic TinyStories token-array builder.
- `results/experiment1/` — full three-seed hard/soft-label results and figure.
- `results/experiment2/` — full three-seed temperature-sweep results and figure.
- `results/pilot/` — committed 2,000-step, seed-0 pilot metrics.
- `docs/` — experiment instructions.
- `01_prototype.ipynb` — the shared prototype: data pipeline, teacher analysis, and the
  `top64_*.npy` precompute every experiment's cache check uses. Its sections 13-14 ran an
  early, smaller version of experiment 1 and are superseded by `experiment_1_soft_labels.ipynb`.

Experiment notebooks are named `experiment_<n>_<topic>.ipynb`, live at the repository root,
are self-contained, and write their outputs to `results/experiment<n>/`.

## Quick start

Open `notebooks/distillation_experiments_4_5.ipynb` in Colab, set `PROJECT_DIR` to the mounted
repository path, and execute the setup cells. The notebook defaults to the
2,000-step pilot on a separate 10M-token dataset. Token arrays and model
checkpoints are deliberately ignored by Git because they are rebuildable or
large; the notebook creates them when needed.

## Pilot status

The committed pilot used one seed, 2,000 optimization steps, batch size 8,
context length 512, a 10M-token TinyStories training prefix, and a disjoint
100k-token validation prefix. These are diagnostics, not final three-seed
results. See `results/pilot/README.md`.
