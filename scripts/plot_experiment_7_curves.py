"""Draw the Experiment 7 sample-quality curves from the committed run records, sized for the report.

Run from the repo root: python scripts/plot_experiment_7_curves.py
Reads results/experiment7/records/*.json and writes results/experiment7/experiment_7_curves.pdf (vector, for
LaTeX at \\linewidth) and .png (for the README).
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from report_style import ARM_STYLE, MUTED, apply_style

RESULTS = Path("results/experiment7")
LEGEND_ORDER = ["classical_kd", "reverse_kl", "on_policy_w0", "on_policy"]
# Drawing order: reverse_kl last, because on_policy is identical to it until W and would hide it.
DRAW_ORDER = ["classical_kd", "on_policy_w0", "on_policy", "reverse_kl"]
W_STEP = 4000
PANELS = [  # column, title, y label, scale, y limits
    ("teacher_nll", "(a) Teacher NLL on samples", "Nats per token", 1.0, (0, 8)),
    ("repeated_4gram_share", "(b) Repeated 4-grams", "% of 4-grams", 100.0, (0, None)),
    ("ended_share", "(c) Samples ending by 128 tokens", "% of samples", 100.0, (0, None)),
]


def seed_curves():
    """Per arm: steps, and for each quality column the seed mean, minimum and maximum."""
    points = defaultdict(lambda: defaultdict(list))
    for path in sorted((RESULTS / "records").glob("*_seed*.json")):
        metrics = json.loads(path.read_text())["metrics"]
        for point in metrics["sample_quality"]:
            points[metrics["experiment"]][point["step"]].append(point)
    curves = {}
    for arm, by_step in points.items():
        steps = sorted(by_step)
        curves[arm] = {"step": np.array(steps)}
        for column, *_ in PANELS:
            values = [[p[column] for p in by_step[s]] for s in steps]
            curves[arm][column] = {stat: np.array([fn(v) for v in values])
                                   for stat, fn in (("mean", np.mean), ("min", np.min), ("max", np.max))}
    return curves


def main():
    apply_style()
    curves = seed_curves()
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.15))
    for ax, (column, title, ylabel, scale, ylim) in zip(axes, PANELS):
        for z, arm in enumerate(a for a in DRAW_ORDER if a in curves):
            c, style = curves[arm], ARM_STYLE[arm]
            ax.fill_between(c["step"], c[column]["min"] * scale, c[column]["max"] * scale,
                            color=style["color"], alpha=0.14, linewidth=0, zorder=z)
            ax.plot(c["step"], c[column]["mean"] * scale, color=style["color"], linestyle=style["linestyle"],
                    marker=style["marker"], markevery=(z * 3, 12), markersize=3.2, markerfacecolor="white",
                    markeredgewidth=0.9, linewidth=1.3, label=arm, zorder=10 + z)
        ax.set_ylim(*ylim)
        ax.axvline(W_STEP, color=MUTED, linewidth=0.7, linestyle=(0, (2, 2)), zorder=20)
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Training step")
        ax.set_xlim(0, 12207)
        ax.set_xticks([0, 4000, 8000, 12000], ["0", "4k", "8k", "12k"])
    axes[0].text(W_STEP + 150, 7.55, "$W$", color=MUTED, fontsize=8, va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend([by_label[a] for a in LEGEND_ORDER], LEGEND_ORDER, loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.02), handlelength=2.6, prop={"family": "monospace", "size": 6.5})
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.2)
    for suffix in ("pdf", "png"):
        fig.savefig(RESULTS / f"experiment_7_curves.{suffix}", dpi=300)
    print("Wrote", RESULTS / "experiment_7_curves.pdf", "and .png")


if __name__ == "__main__":
    main()
