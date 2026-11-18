# Experiment 4 — Weak teacher versus teacher-free control

## Question

Does distillation from a weak 1M-parameter TinyStories teacher help a freshly
initialized 3M-parameter student more than a teacher-free uniform
label-smoothing control?

## Full-run protocol

- Teacher: `roneneldan/TinyStories-1M`
- Student: fresh `roneneldan/TinyStories-3M`
- Training data: fixed 50M-token TinyStories prefix
- Validation source: fixed 1M-token TinyStories validation split
- Context: 512 tokens; batch size: 8; 12,207 steps per seed
- Seeds: 0, 1, and 2
- KD configuration: temperature 2.0 and `lambda_kd = 0.5`
- Control: cross-entropy with uniform label smoothing 0.1; it does not query
  the teacher during training.

## Result

Weak-teacher KD achieved lower validation loss and perplexity, while also
producing higher top-token agreement with the weak teacher. The three-seed
summary is committed in `results/experiment4/experiment4_summary.csv`.

The result supports the narrow claim that this weak-teacher signal improves on
the matched teacher-free label-smoothing control under this training budget. It
does not establish that the two objectives are equivalent or that the result
generalizes beyond TinyStories and these hyperparameters.
