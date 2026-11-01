# 2,000-step pilot results

All runs use seed 0, batch size 8, context length 512, a 10M-token training
prefix, and a separate 100k-token validation prefix. Lower validation loss and
perplexity are better; higher teacher agreement is better.

| Experiment | Method | Val. loss | Perplexity | Agreement |
| --- | --- | ---: | ---: | ---: |
| 4 | weak teacher | 2.1624 | 8.6919 | 0.6911 |
| 4 | teacher-free control | 2.4704 | 11.8274 | 0.6475 |
| 5 | classical KD | 2.8926 | 18.0401 | 0.4749 |
| 5 | TCKD-only | 3.0528 | 21.1746 | 0.4585 |
| 5 | NCKD-only | 2.9481 | 19.0704 | 0.4424 |
| 5 | full DKD | 2.9450 | 19.0102 | 0.4601 |

These results establish that the pipelines are numerically stable and provide
an initial ranking only. They must not be used to accept or reject a proposal
hypothesis without the planned three-seed runs.
