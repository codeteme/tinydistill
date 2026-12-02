"""Score pending completions with the Gemini judge, then write each directory's summary.json.

Run from the repo root with OPENAI_BASE_URL set to the course gateway and OPENAI_API_KEY set to your course key
(never commit or print the key):

    python scripts/gemini_score.py --limit 225 experiment_6_T1

DIRs are relative to results/gemini_judge/. Completions from all DIRs form one shuffled pool, and at most --limit
of them are scored per call, so large jobs go in small batches as the course asks; rerun until nothing is pending.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from gemini_eval import score_pending, summarize  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dirs", nargs="+", help="directories under results/gemini_judge/")
    parser.add_argument("--limit", type=int, required=True, help="most completions to score in this call")
    args = parser.parse_args()
    dirs = [ROOT / "results" / "gemini_judge" / d for d in args.dirs]
    files = sorted(f for d in dirs for f in d.glob("*_completions.json"))
    print(len(files), "completion files", flush=True)
    score_pending(files, limit=args.limit, log=lambda m: print(m, flush=True))
    for d in dirs:
        summary = summarize(d)
        (d / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        for row in summary:
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
