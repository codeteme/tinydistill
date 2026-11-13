# TinyStories Knowledge Distillation

ECE 661 project code for controlled TinyStories language-model distillation.
This repository currently contains the reproducible implementations and pilot
results for:

- Experiment 2 — temperature sweep (complete, three seeds, both student sizes).
- Experiment 4 — weak-teacher versus teacher-free training.
- Experiment 5 — classical KD, TCKD-only, NCKD-only, and full DKD.

## Repository layout

- `experiment_2_temperature.ipynb` — self-contained Colab notebook for the temperature sweep.
- `notebooks/distillation_experiments_4_5.ipynb` — Colab launcher with smoke, pilot, and full modes.
- `src/distillation_experiments.py` — training, DKD losses, evaluation, and aggregation.
- `scripts/prepare_tinystories_data.py` — deterministic TinyStories token-array builder.
- `results/experiment2/` — full three-seed temperature-sweep results and figure.
- `results/pilot/` — committed 2,000-step, seed-0 pilot metrics.
- `docs/` — experiment instructions; `01_prototype.ipynb` is the original shared prototype.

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
