"""Generate Gemini-judge completions for one arm, one file per seed (src/gemini_eval.write_completions).

Run from the repo root, with torch and transformers installed (CPU is fine for 1M students):

    python scripts/gemini_generate.py --out-dir results/gemini_judge/experiment_6_T1 --config nckd_only \
        --checkpoint "ckpts/nckd_only/nckd_only_seed{seed}.pt" \
        --label "/mnt/group/experiment_6/runs_T1/nckd_only/nckd_only_seed{seed}.pt"

`{seed}` in --checkpoint and --label is replaced per seed. --label is what the completion file records as the
checkpoint (the bucket path), since local download paths mean nothing to others. Without --checkpoint, the
pretrained --student is sampled instead (used for the 33M teacher reference). Existing files are kept.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gemini_eval import write_completions  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--config", required=True, help="arm name used in the file names, e.g. nckd_only")
    parser.add_argument("--checkpoint", help="state-dict path pattern with {seed}; omit to sample --student")
    parser.add_argument("--label", help="checkpoint path pattern to record, with {seed}")
    parser.add_argument("--student", default="roneneldan/TinyStories-1M")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    start = time.time()
    for seed in args.seeds:
        checkpoint = Path(args.checkpoint.format(seed=seed)) if args.checkpoint else None
        label = args.label.format(seed=seed) if args.label else None
        write_completions(args.out_dir, args.config, seed, checkpoint, student_name=args.student,
                          checkpoint_label=label, temperature=args.temperature)
        print(args.config, seed, f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
