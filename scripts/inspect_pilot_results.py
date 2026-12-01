"""Validate and print the committed pilot metrics without modifying them."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "pilot"


def load_metrics() -> dict[str, dict]:
    return {
        path.stem.removesuffix("_seed0"): json.loads(path.read_text())["metrics"]
        for path in RESULTS.glob("*_seed0.json")
    }


if __name__ == "__main__":
    metrics = load_metrics()
    required = {"weak_teacher", "teacher_free_control", "classical_kd", "tckd_only", "nckd_only", "dkd"}
    missing = required - metrics.keys()
    if missing:
        raise SystemExit(f"Missing pilot metrics: {sorted(missing)}")
    print("Pilot metrics loaded. The accompanying figure is figures/pilot_results.svg.")
    print({name: round(item["val_loss"], 4) for name, item in metrics.items()})
