"""Shared matplotlib style for the report figures: LaTeX-like Times (NeurIPS) text, thin recessive axes, and one fixed
color, line style and marker per Experiment 7 arm.

The four colors are the first four slots of a categorical palette that passes colorblind (worst adjacent
protan ΔE 11.8) and normal-vision checks on white. Three are below 3:1 contrast against white, so every arm also
has its own line style and marker, which keeps the figures readable in grayscale, and the report's tables give
every number.
"""
import matplotlib as mpl

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
ARM_STYLE = {
    "classical_kd": {"color": BLUE, "linestyle": "-", "marker": "o"},
    "reverse_kl": {"color": ORANGE, "linestyle": (0, (5, 1.6)), "marker": "s"},
    "on_policy_w0": {"color": AQUA, "linestyle": (0, (4, 1.4, 1, 1.4)), "marker": "^"},
    "on_policy": {"color": YELLOW, "linestyle": (0, (1, 1.2)), "marker": "D"},
}


def apply_style():
    mpl.rcParams.update({
        "font.family": "serif",
        # Times, to match the NeurIPS body text.
        "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
        "font.monospace": ["DejaVu Sans Mono"],
        "mathtext.fontset": "stix",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    })
