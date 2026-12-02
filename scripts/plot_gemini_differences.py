"""Forest plots of Gemini story-quality scores against the lambda = 0 baseline, for the report.

Run from the repo root: python scripts/plot_gemini_differences.py
Each point is one arm's mean paired difference from the baseline over the 50 frozen prompts (each prompt's score
averaged over seeds 0-2), with a 95% bootstrap interval over prompts (src/gemini_eval.paired_difference). An arm and
its baseline are always sampled at the same temperature.

- gemini_differences.pdf (main paper): Experiments 6 and 7, all trained and sampled at T = 1.
- gemini_differences_exp6_temperature.pdf (supplement): Experiment 6 arms trained at T = 2 and at T = 1.
- gemini_differences_exp7_temperature.pdf (supplement): Experiment 7 arms sampled at T = 1 and at T = 0.7.
All are written to results/gemini_judge/ as .pdf and .png.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from gemini_eval import CRITERIA, paired_difference, prompt_means  # noqa: E402
from report_style import INK, MUTED, apply_style  # noqa: E402

G = Path("results/gemini_judge")
SAMPLED_T1 = ("Sampled at $T = 1$", dict(marker="o", markersize=3.6, color=INK, markerfacecolor=INK))
SAMPLED_T07 = ("Sampled at $T = 0.7$", dict(marker="D", markersize=3.2, color=INK, markerfacecolor="white"))
TRAINED_T2 = ("Trained at $T = 2$", dict(marker="o", markersize=3.6, color=INK, markerfacecolor=INK))
TRAINED_T1 = ("Trained at $T = 1$", dict(marker="s", markersize=3.2, color=MUTED, markerfacecolor=MUTED))
EXP6_ARMS = ["nckd_only", "top10_bucket", "top100_bucket", "top10", "top100"]
EXP7_ARMS = ["classical_kd", "reverse_kl", "on_policy_w0", "on_policy"]
FIGURES = {  # file stem: [(group label, arms, [(legend entry, arm directory, baseline directory, offset)])]
    "gemini_differences": [
        ("Exp. 6", EXP6_ARMS, [(SAMPLED_T1, "experiment_6_T1", "experiment_6", 0.0)]),
        ("Exp. 7", EXP7_ARMS, [(SAMPLED_T1, "experiment_7", "experiment_6", 0.0)]),
    ],
    "gemini_differences_exp7_temperature": [
        ("Exp. 7", EXP7_ARMS, [(SAMPLED_T1, "experiment_7", "experiment_6", 0.16),
                               (SAMPLED_T07, "temperature_0.7", "temperature_0.7", -0.16)]),
    ],
    "gemini_differences_exp6_temperature": [
        ("Exp. 6", EXP6_ARMS, [(TRAINED_T2, "experiment_6", "experiment_6", 0.16),
                               (TRAINED_T1, "experiment_6_T1", "experiment_6", -0.16)]),
    ],
}
TITLES = {"grammar": "Grammar", "creativity": "Creativity", "consistency": "Consistency", "plot": "Plot"}


def rows(groups_spec):
    """(y, arm, [(offset, style, legend label, paired difference)]), plus group label positions."""
    base = {}
    out, groups, y = [], [], 0.0
    for label, arms, variants in groups_spec:
        groups.append((y, label))
        y -= 1.0
        for arm in arms:
            points = []
            for (legend, style), directory, base_dir, offset in variants:
                if (G / directory / f"{arm}_seed0_scores.json").exists():
                    if base_dir not in base:
                        base[base_dir] = prompt_means(G / base_dir, "baseline")
                    diff = paired_difference(prompt_means(G / directory, arm), base[base_dir])
                    points.append((offset, style, legend, diff))
            out.append((y, arm, points))
            y -= 1.0
        y -= 0.4
    return out, groups


def plot(stem, groups_spec):
    data, groups = rows(groups_spec)
    height = 0.75 + 0.14 * (len(data) + 1.4 * len(groups))
    fig, axes = plt.subplots(1, 4, figsize=(5.5, height), sharey=True, layout="constrained")
    for ax, criterion in zip(axes, CRITERIA):
        ax.axvline(0, color=MUTED, linewidth=0.7, zorder=1)
        for y, _, points in data:
            for offset, style, legend, diff in points:
                d = diff[criterion]
                ax.plot([d["low"], d["high"]], [y + offset] * 2, color=style["color"], linewidth=0.9, zorder=2)
                ax.plot(d["diff"], y + offset, linestyle="none", markeredgewidth=0.9, zorder=3, label=legend, **style)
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
    if len(by_label) > 1:  # one marker type needs no legend; the caption names it
        fig.legend(by_label.values(), by_label.keys(), loc="outside upper center", ncol=len(by_label))
    fig.supxlabel(r"Score difference from the $\lambda = 0$ baseline (1-10 scale), with 95% bootstrap interval",
                  fontsize=8)
    for suffix in ("pdf", "png"):
        fig.savefig(G / f"{stem}.{suffix}", dpi=300)
    plt.close(fig)
    print("Wrote", G / f"{stem}.pdf", "and .png")


def main():
    apply_style()
    for stem, groups_spec in FIGURES.items():
        plot(stem, groups_spec)


if __name__ == "__main__":
    main()
