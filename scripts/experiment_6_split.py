"""Experiment 6 top-k mass diagnostic (experiment_6.nckd_split_table) for saved checkpoints, on CPU.

Same call as notebooks/experiment_6_full.ipynb: 64 validation blocks of 512 tokens, k = 10 and 100, with the 33M
teacher and 1M students. Run from the repo root:

    python scripts/experiment_6_split.py --valid-tokens data/valid_tokens.npy --temperature 1 \
        --out results/experiment6/experiment_6_t1_split.json \
        baseline_seed0=ckpts/baseline_seed0.pt nckd_only_seed0=ckpts/nckd_only_seed0.pt ...

Each NAME=CHECKPOINT pair becomes one entry. About 6 minutes per checkpoint on a laptop CPU. Produced
results/experiment6/experiment_6_t1_split.json (2026-12-02); --check reproduces a stored T = 2 baseline row first.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from distillation_experiments import DistillationConfig, load_models  # noqa: E402
from experiment_6 import nckd_split_table  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="+", help="NAME=CHECKPOINT pairs")
    parser.add_argument("--valid-tokens", required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--note", default="")
    parser.add_argument("--check", help="baseline seed 0 checkpoint: recompute its stored T = 2 split first")
    args = parser.parse_args()

    cpu = torch.device("cpu")
    cfg = DistillationConfig(teacher_name="roneneldan/TinyStories-33M", student_name="roneneldan/TinyStories-1M")
    teacher, student = load_models(cfg, cpu)

    def split(checkpoint, temperature):
        student.load_state_dict(torch.load(checkpoint, map_location=cpu, weights_only=True))
        return nckd_split_table(student, teacher, args.valid_tokens, cfg.block_size, cpu, [10, 100], [temperature])

    start = time.time()
    if args.check:
        stored = json.loads((ROOT / "results/experiment6/experiment_6_full.json").read_text())["split_at_T2"]
        for new, old in zip(sorted(split(args.check, 2.0), key=lambda r: r["k"]),
                            sorted(stored["baseline_seed0"], key=lambda r: r["k"])):
            print(f"check k={new['k']}: student_mass {new['student_mass']:.4f}, stored {old['student_mass']:.4f}",
                  flush=True)

    out = {}
    for pair in args.runs:
        name, checkpoint = pair.split("=", 1)
        out[name] = split(checkpoint, args.temperature)
        k10 = next(r for r in out[name] if r["k"] == 10)
        print(f"{name}: student_mass@10 {k10['student_mass']:.3f}, teacher {k10['teacher_mass']:.3f}, "
              f"{time.time() - start:.0f}s", flush=True)
    key = f"split_at_T{args.temperature:g}"
    Path(args.out).write_text(json.dumps({"note": args.note, key: out}, indent=1) + "\n", encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
