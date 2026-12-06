"""Shared matplotlib style: fixed method->colour mapping (validated categorical palette)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots in fixed order (validated: adjacent CVD dE >= 9.1, normal-vision >= 19.6 on #fcfcfb).
# Colour follows the method entity, never its rank.
METHOD_COLORS = {
    "tis": "#2a78d6",      # slot 1 blue
    "tis_sc": "#eb6834",   # slot 2 orange
    "pg": "#1baf7a",       # slot 3 aqua
    "sc": "#eda100",       # slot 4 yellow
    "vtrace": "#e87ba4",   # slot 5 magenta
    "ppo": "#008300",      # slot 6 green
    "is": "#6250d6",       # slot 7 violet
}
METHOD_LABELS = {"tis": "TIS", "tis_sc": "TIS SC", "pg": "PG", "sc": "SC", "vtrace": "V-trace", "ppo": "PPO",
                 "is": "IS"}
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e4e3df"


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 10,
        "axes.labelsize": 9, "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0, "legend.fontsize": 8,
        "legend.frameon": False, "font.size": 9, "figure.dpi": 110,
    })


def color(method: str) -> str:
    return METHOD_COLORS.get(method, TEXT2)


def label(method: str) -> str:
    return METHOD_LABELS.get(method, method)
