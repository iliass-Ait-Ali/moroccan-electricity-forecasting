"""Shared Matplotlib style for the Phase 1 figures.

Palette: three categorical slots (blue, orange, aqua) from a colour-vision-deficiency-validated
palette whose first three slots separate in every pairing; a one-hue blue ramp for magnitude;
a blue <-> red diverging pair with a neutral grey midpoint for signed quantities.
Zone identity keeps the same colour in every figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from .data_loader import FIGURES_DIR

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"

ZONE_COLORS = {"zone_1": "#2a78d6", "zone_2": "#eb6834", "zone_3": "#1baf7a"}
ZONE_LABELS = {"zone_1": "Zone 1", "zone_2": "Zone 2", "zone_3": "Zone 3"}
ACCENT_WARN = "#d03b3b"

SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)
DIVERGING = LinearSegmentedColormap.from_list("div_blue_red", ["#256abf", "#86b6ef", "#f0efec", "#ee9d96", "#d03b3b"])


def set_style() -> None:
    """Apply the project's light, low-ink figure style."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.labelcolor": INK_2,
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "text.color": INK,
            "lines.linewidth": 1.6,
            "legend.frameon": False,
            "axes.prop_cycle": mpl.cycler(color=list(ZONE_COLORS.values())),
        }
    )


def save_figure(fig: plt.Figure, name: str, directory: Path | str = FIGURES_DIR) -> Path:
    """Save ``fig`` as ``<directory>/<name>.png`` (tight bounding box) and return the path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    return path
