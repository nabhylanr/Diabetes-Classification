"""Shared figure style. Colours follow the entity (model or feature setting) in a fixed order."""
import matplotlib.pyplot as plt

MODEL_COLORS = {"lr": "#2a78d6", "rf": "#eb6834", "xgb": "#1baf7a", "tabpfn": "#eda100", "cdrs": "#8a8985"}
SETTING_COLORS = {"f1": "#2a78d6", "f2": "#eb6834", "f3": "#1baf7a", "cdrs": "#8a8985"}
CLASS_COLORS = {"NGR": "#2a78d6", "Prediabetes": "#eb6834", "DM": "#1baf7a"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
        "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2, "lines.markersize": 7,
        "font.size": 10,
    })


def save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    print("saved", path.name)
