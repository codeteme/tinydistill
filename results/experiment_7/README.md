# Experiment 7 results

Each arm distills the 33M teacher into a 1M student trained from scratch. Every arm uses T = 1 and λ = 0.5, runs 12,207 steps at batch 8 (one pass over 50M tokens), and uses seeds 0–2. The runs used `torch_tpu` 0.3.0 on the course v6e-1. In `on_policy`, the student switches to its own samples at W = step 4,000. The design and its decisions are in `docs/experiment_7_design.md`.

| Arm | Validation loss, 64 blocks (mean ± SD) | vs λ = 0 baseline | Validation loss, full file | Teacher agreement | Teacher NLL on samples | Repeated 4-grams | Samples reaching EOS | Training minutes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `classical_kd` | **2.016 ± 0.010** | **−0.045** | **2.366 ± 0.011** | 0.563 | 4.21 ± 0.11 | 1.0% | 27% | 17.0 |
| `reverse_kl` | 2.223 ± 0.016 | +0.162 | 2.577 ± 0.011 | 0.565 | 3.01 ± 0.16 | 2.1% | 6.5% | 17.9 |
| `on_policy_w0` | 2.152 ± 0.011 | +0.091 | 2.493 ± 0.012 | 0.535 | **2.54 ± 0.08** | 3.0% | 0.5% | 40.9 |
| `on_policy` | 2.157 ± 0.013 | +0.096 | 2.499 ± 0.008 | 0.536 | 2.57 ± 0.01 | 2.9% | 0.5% | 33.4 |

- **Baseline:** the λ = 0 numbers come from Experiment 6's three-seed run, which used the same student, data and hardware. Its validation loss is 2.061 on 64 blocks and 2.406 on the full file.
- **Validation loss:** teacher-forced CE on the validation data. The 64-block number is comparable with Experiments 4–6.
- **Sample columns:** these come from the last quality point. At that point each student continues 128 fixed validation story starts at T = 1, for up to 128 tokens, with a fixed sampling seed.
- **Training minutes:** these exclude the time spent measuring sample quality.

## Findings

1. **On data, forward KL beats reverse KL.** `classical_kd` is the only arm that beats the baseline, by about 4 SD. `reverse_kl` is worse than the baseline by 0.16.
2. **With reverse KL, training on the student's own samples beats training on data.** Its validation loss is lower by about 0.07, and the teacher scores its samples as better (2.5–2.6 against 3.0). That matches the direction GKD reports for its tasks ("On-policy GKD substantially outperforms supervised KD and SeqKD"), though GKD starts from fine-tuned students and finds the best divergence to be task-dependent. Even so, no on-policy arm reaches `classical_kd` or the baseline.
3. **Warmup made no difference.** `on_policy_w0`, which goes on-policy from random initialization, matches `on_policy` within one SD on every metric. Its only cost was a burst of repetition early on: the repeated-4-gram share peaked near 10% at step 500 and settled within about 1,000 steps.
4. **The on-policy students almost never end a story within 128 tokens.** A possible cause is that the KL is scored only up to the first EOS, so a sample that ends early contributes fewer tokens to the loss.

![Sample-quality curves](experiment_7_curves.png)

*Each point: the student continues 128 fixed validation story starts at T = 1 with a fixed sampling seed. Lines are the mean over seeds 0–2; bands span the seed minimum and maximum. The NLL axis is cut at 8; every arm starts near 16.4 at step 0. Before W, `on_policy` is identical to `reverse_kl` (same code path and seeds), so only the red line shows there. Reverse KL on the student's own samples equals the teacher's NLL on those samples minus the student's entropy, so the on-policy arms are trained on most of the top panel's metric, and their lead on it is partly by construction.*

The EOS panel supports the explanation in finding 4. The EOS share falls to about 1% exactly when each arm starts training on its own samples: within the first 500 steps for `on_policy_w0`, and right after W for `on_policy`, which had been at `reverse_kl`'s 5–10% until then.

The two kinds of metric pull in opposite directions. Validation loss is scored on data, which favors the arms trained on data. Teacher NLL on samples favors reverse KL. The Gemini evaluation will judge the stories themselves.

## Files

| File | Contents |
| --- | --- |
| `experiment_7_full.json` | Configuration, baseline, per-arm summary and per-seed rows. |
| `records/` | The run record for each of the 12 runs, including each run's `sample_quality` curve. |
| `experiment_7_curves.png` | The seed-mean quality curves. Redraw it with `python scripts/plot_experiment_7_curves.py`. |
| `experiment_7_samples_seed0.json` | Each arm's seed-0 continuations of 4 fixed validation prompts. |
| `experiment_7_pilot.json`, `experiment_7_pilot.png`, `experiment_7_pilot_samples.json` | The one-seed `reverse_kl` pilot that set W. |
| `seed0_sample_comparison.json` | `reverse_kl` and `on_policy` seed-0 samples from the stability check. |

The checkpoints are in the group bucket at `/mnt/group/experiment_7/runs/`, for the Gemini evaluation.
