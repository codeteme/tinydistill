"""Forest plot of Gemini story-quality scores against the lambda = 0 baseline, for the report.

Run from the repo root: python scripts/plot_gemini_differences.py
Each point is one arm's mean paired difference from the baseline over the 50 frozen prompts (each prompt's score
averaged over seeds 0-2), with a 95% bootstrap interval over prompts (src/gemini_eval.paired_difference). Both are
sampled at the same temperature: T = 1 for every arm, and T = 0.7 for the Experiment 7 arms. Writes
results/gemini_judge/gemini_differences.pdf and .png.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gemini_eval import CRITERIA, paired_difference, prompt_means  # noqa: E402
from report_style import INK, MUTED, apply_style  # noqa: E402

G = Path("results/gemini_judge")
GROUPS = [  # (label, directory at T = 1, arms), top to bottom
    ("Exp. 7", "experiment_7", ["classical_kd", "reverse_kl", "on_policy_w0", "on_policy"]),
    ("Exp. 6", "experiment_6", ["nckd_only", "top10_bucket", "top100_bucket", "top10", "top100"]),
]
TEMPS = [  # label, directory, vertical offset, marker style
    ("$T = 1$", None, 0.16, dict(marker="o", markersize=3.6, color=INK, markerfacecolor=INK)),
    ("$T = 0.7$", "temperature_0.7", -0.16, dict(marker="D", markersize=3.2, color=INK, markerfacecolor="white")),
]
TITLES = {"grammar": "Grammar", "creativity": "Creativity", "consistency": "Consistency", "plot": "Plot"}


def rows():
    """(y, label, {temperature label: paired difference or None}), plus group label positions."""
    base = {None: prompt_means(G / "experiment_6", "baseline"), "temperature_0.7": prompt_means(G / "temperature_0.7", "baseline")}
    out, groups, y = [], [], 0.0
    for label, directory, arms in GROUPS:
        groups.append((y, label))
        y -= 1.0
        for arm in arms:
            diffs = {}
            for temp_label, temp_dir, *_ in TEMPS:
                source = G / (temp_dir or directory)
                if (source / f"{arm}_seed0_scores.json").exists():
                    diffs[temp_label] = paired_difference(prompt_means(source, arm), base[temp_dir])
            out.append((y, arm, diffs))
            y -= 1.0
        y -= 0.4
    return out, groups


def main():
    apply_style()
    data, groups = rows()
    fig, axes = plt.subplots(1, 4, figsize=(5.5, 2.35), sharey=True, layout="constrained")
    for ax, criterion in zip(axes, CRITERIA):
        ax.axvline(0, color=MUTED, linewidth=0.7, zorder=1)
        for y, _, diffs in data:
            for temp_label, _, offset, style in TEMPS:
                if temp_label not in diffs:
                    continue
                d = diffs[temp_label][criterion]
                ax.plot([d["low"], d["high"]], [y + offset] * 2, color=style["color"], linewidth=0.9, zorder=2)
                ax.plot(d["diff"], y + offset, linestyle="none", markeredgewidth=0.9, zorder=3,
                        label=temp_label, **style)
        ax.set_title(TITLES[criterion])
        ax.set_xlim(-2.4, 1.8)
        ax.set_xticks([-2, -1, 0, 1])
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.5)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([y for y, *_ in data], [arm for _, arm, _ in data], family="monospace", fontsize=6.5)
    for y, label in groups:
        axes[0].text(-0.02, y, label, transform=axes[0].get_yaxis_transform(), ha="right", va="center",
                     fontsize=7.5)
    axes[0].set_ylim(min(y for y, *_ in data) - 0.6, groups[0][0] + 0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), loc="outside upper center", ncol=2)
    fig.supxlabel(r"Score difference from the $\lambda = 0$ baseline (1-10 scale), with 95% bootstrap interval",
                  fontsize=8)
    for suffix in ("pdf", "png"):
        fig.savefig(G / f"gemini_differences.{suffix}", dpi=300)
    print("Wrote", G / "gemini_differences.pdf", "and .png")


if __name__ == "__main__":
    main()
