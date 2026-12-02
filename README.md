# TinyStories Knowledge Distillation

ECE 661 project testing whether seven classic knowledge-distillation findings
transfer from image classification to next-token prediction with TinyStories.

## Experiment suite

| Experiment | Question | Notebook | Results |
| --- | --- | --- | --- |
| 01 | Soft labels versus hard labels | `notebooks/experiment_1_soft_labels.ipynb` | `results/experiment1/` |
| 02 | Temperature sweep | `notebooks/experiment_2_temperature.ipynb` | `results/experiment2/` |
| 03 | Unseen-concept transfer | `notebooks/experiment_3.ipynb` | `results/experiment3/` |
| 04 | Weak teacher versus teacher-free control | `notebooks/experiment_4.ipynb` | `results/experiment4_t1/` |
| 05 | Classical and decoupled KD | `notebooks/experiment_5.ipynb` | `results/experiment5_t1/` |
| 06 | Where dark knowledge lives | `notebooks/experiment_6_full.ipynb` | `results/experiment6/` |
| 07 | Divergence for generation | `notebooks/experiment_7_full.ipynb` | `results/experiment7/` |

Read [the experiment record](docs/experiments.md) for protocols and findings,
[the documentation guide](docs/README.md) for project documents, and [the
results index](results/README.md) for stored artifacts.

## Repository layout

- `src/` — shared training, loss, evaluation, and judging code.
- `notebooks/` — primary experiment entry points and supporting runs.
- `results/` — reportable artifacts, shared evaluations, and timing data.
- `scripts/` — reproducible data preparation, evaluation, and plotting tools.
- `docs/` — experiment record, rubric, proposal, and timeline.

## Running an experiment

Use the primary notebook named in the table, run its smoke mode first, then run
the full three-seed configuration. Rebuildable data, checkpoints, and Python
caches are ignored by Git; committed `results/` files are the reportable
artifacts. The historical prototype is retained in
`notebooks/archive/prototype_experiments_01_to_03.ipynb` and is not part of the
official suite.
