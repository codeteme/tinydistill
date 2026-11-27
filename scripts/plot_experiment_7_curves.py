"""Redraw the Experiment 7 sample-quality curves from the committed run records.

Run from the repo root: python scripts/plot_experiment_7_curves.py
Reads results/experiment_7/records/*.json and writes results/experiment_7/experiment_7_curves.png.
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("results/experiment_7")
# Drawing order: reverse_kl goes after on_policy, because on_policy is identical to it until W and would hide it.
ARMS = ["classical_kd", "on_policy_w0", "on_policy", "reverse_kl"]
LEGEND_ORDER = ["classical_kd", "reverse_kl", "on_policy_w0", "on_policy"]
W_STEP = 4000
COLUMNS = ("teacher_nll", "repeated_4gram_share", "ended_share")
# Fixed categorical order, validated for light mode. Two colors are below 3:1 against the surface, so every
# line carries a direct end label as well as the legend, and the summary table holds the numbers.
COLORS = {"classical_kd": "#2a78d6", "reverse_kl": "#eb6834", "on_policy_w0": "#1baf7a", "on_policy": "#eda100"}
INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"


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
        for column in COLUMNS:
            values = [[p[column] for p in by_step[s]] for s in steps]
            curves[arm][column] = {stat: np.array([fn(v) for v in values])
                                   for stat, fn in (("mean", np.mean), ("min", np.min), ("max", np.max))}
    return curves


def spread(values, gap, floor):
    """Move label positions apart so neighbours are at least `gap` apart, keeping their order and centre,
    and none below `floor`."""
    order = np.argsort(values)
    placed = np.array(values, dtype=float)[order]
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + gap)
    placed -= (placed.mean() - np.mean(values))
    placed += max(0.0, floor - placed[0])
    out = np.empty_like(placed)
    out[order] = placed
    return out


def main():
    curves = seed_curves()
    arms = [arm for arm in ARMS if arm in curves]
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True, facecolor=SURFACE)
    panels = [("teacher_nll", "Teacher's NLL per generated token", (0, 8), False),
              ("repeated_4gram_share", "Share of repeated 4-grams", None, True),
              ("ended_share", "Share of samples that reach EOS within 128 tokens", None, True)]
    for ax, (column, title, ylim, percent) in zip(axes, panels):
        scale = 100.0 if percent else 1.0
        ax.set_facecolor(SURFACE)
        for z, arm in enumerate(arms):
            c = curves[arm]
            ax.fill_between(c["step"], c[column]["min"] * scale, c[column]["max"] * scale,
                            color=COLORS[arm], alpha=0.15, linewidth=0, zorder=z)
            ax.plot(c["step"], c[column]["mean"] * scale, color=COLORS[arm], linewidth=2, label=arm, zorder=10 + z)
        if ylim:
            ax.set_ylim(*ylim)  # Step 0 sits at about 16.4 for every arm; the cut keeps the differences visible.
        else:
            ax.set_ylim(bottom=0)
        low, high = ax.get_ylim()
        ends = [curves[arm][column]["mean"][-1] * scale for arm in arms]
        for arm, end, y in zip(arms, ends, spread(ends, 0.08 * (high - low), low + 0.04 * (high - low))):
            step = curves[arm]["step"][-1]
            ax.annotate((f"{arm}  {end:.1f}%" if percent else f"{arm}  {end:.2f}"), (step, end), xytext=(step + 250, y),
                        textcoords="data", color=INK, fontsize=8, va="center",
                        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.6))
        if percent:
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.axvline(W_STEP, color=MUTED, linewidth=1, linestyle="--", zorder=20)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED)
    axes[0].annotate("W = step 4,000 (on_policy)", (W_STEP, 7.6), xytext=(6, 0), textcoords="offset points",
                     color=MUTED, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    axes[0].legend([by_label[a] for a in LEGEND_ORDER if a in by_label], [a for a in LEGEND_ORDER if a in by_label],
                   frameon=False, loc="upper right", fontsize=9)
    axes[-1].set_xlabel("Training step", color=MUTED)
    axes[-1].set_xlim(right=15200)  # Room for the end labels.
    fig.text(0.01, 0.005, "Lines: mean over seeds 0-2. Bands: seed min to max. 128 fixed validation story starts per point.",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    fig.savefig(RESULTS / "experiment_7_curves.png", dpi=150, facecolor=SURFACE)
    print("Wrote", RESULTS / "experiment_7_curves.png")


if __name__ == "__main__":
    main()
