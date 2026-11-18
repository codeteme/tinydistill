# Experiment 5 — Classical KD and decoupled-KD ablation

## Question

For a 33M-parameter TinyStories teacher and a freshly initialized 1M student,
does classical knowledge distillation, TCKD-only, NCKD-only, or their full DKD
combination produce the strongest student under a matched training budget?

## Full-run protocol

- Teacher: `roneneldan/TinyStories-33M`
- Student: fresh `roneneldan/TinyStories-1M`
- Training data: fixed 50M-token TinyStories prefix
- Validation source: fixed 1M-token TinyStories validation split
- Context: 512 tokens; batch size: 8; 12,207 steps per seed
- Seeds: 0, 1, and 2 for every treatment
- Shared parameters: temperature 2.0, `lambda_kd = 0.5`, `alpha_tckd = 1.0`,
  and `beta_nckd = 4.0`
- Treatments: classical KD, TCKD-only, NCKD-only, and full DKD.

## Result

Classical KD obtained the lowest validation loss, lowest perplexity, and highest
teacher agreement among the four variants. Full DKD improved on either isolated
DKD term for validation loss and agreement, but did not surpass classical KD in
this configuration. The three-seed summary is committed in
`results/experiment5/experiment5_summary.csv`.

This is an ablation result for the specified teacher, student, token budget, and
DKD coefficients. With three seeds it provides a consistent ranking, but should
not be generalized as a universal claim about DKD.
