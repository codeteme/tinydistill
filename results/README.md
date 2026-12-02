# Results

Committed files in this directory are the reportable artifacts for the seven
proposal experiments. Protocols and conclusions are in
[`docs/experiments.md`](../docs/experiments.md).

| Experiment | Directory | Primary artifacts |
| --- | --- | --- |
| 01 — Soft labels | `experiment1/` | Three-seed records, summary, figure |
| 02 — Temperature | `experiment2/` | Sweep records, summary, figure |
| 03 — Unseen concept | `experiment3/` | Metrics, concept evaluations, manifest |
| 04 — Weak teacher (T=1) | `experiment4_t1/` | Per-seed records and three-seed summaries |
| 05 — Decoupled KD (T=1) | `experiment5_t1/` | Per-seed records and three-seed summaries |
| 06 — Dark knowledge | `experiment_6/` | Full runs, temperature checks, Gemini scores |
| 07 — Generation divergence | `experiment_7/` | Full runs, curves, samples, Gemini scores |

Shared data: `gemini_judge/` contains frozen prompts and story-quality results;
`pilot/` contains non-reportable diagnostic runs; `tpu_timing/` and
`on_policy_timing/` contain compute measurements. Historical directory names
are retained so completed notebook outputs remain traceable. The older
`experiment4/` and `experiment5/` directories contain the superseded T=2
aggregates; do not combine them with the T=1 records above.
