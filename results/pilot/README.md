# Pilot results

These are diagnostic, seed-0 runs for Experiments 04–05, not reportable final
results. Each uses 2,000 steps, batch size 8, context length 512, a 10M-token
training prefix, and a separate 100k-token validation prefix.

| Experiment | Method | Validation loss | Perplexity | Teacher agreement |
| --- | --- | ---: | ---: | ---: |
| 04 | Weak teacher | 2.1624 | 8.6919 | 0.6911 |
| 04 | Teacher-free control | 2.4704 | 11.8274 | 0.6475 |
| 05 | Classical KD | 2.8926 | 18.0401 | 0.4749 |
| 05 | TCKD-only | 3.0528 | 21.1746 | 0.4585 |
| 05 | NCKD-only | 2.9481 | 19.0704 | 0.4424 |
| 05 | Full DKD | 2.9450 | 19.0102 | 0.4601 |

See [the pilot figure](../../figures/pilot_results.png). Final three-seed
artifacts are in `../experiment4/` and `../experiment5/`.
