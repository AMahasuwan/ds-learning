"""One consistent matplotlib look for every notebook and app page."""
from __future__ import annotations

import sys

import matplotlib as mpl
import matplotlib.pyplot as plt

# Okabe-Ito colour-blind-safe cycle, same hexes and order as dslearn.live_eq.PARAM_COLORS
# (index 0 blue, 1 vermillion, 2 green, ...), so default series colours match the equation colours.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#B8860B", "#555555"]
TEXT = "#1E293B"
MUTED = "#475569"
GRID = "#CBD5E1"

_STYLE = {
    "figure.figsize": (7.0, 4.0),
    "figure.dpi": 100,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.frameon": False,
    "axes.prop_cycle": mpl.cycler(color=PALETTE),
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "lines.linewidth": 2.0,
    "font.size": 10.5,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
}


def use_style() -> None:
    """Apply the course style to all following plots (and the app theme CSS inside Streamlit)."""
    mpl.rcParams.update(_STYLE)
    if "streamlit" in sys.modules:
        try:
            from dslearn.ui import apply_theme
            apply_theme()
        except Exception:
            pass


def new_figure(title: str = "", xlabel: str = "", ylabel: str = "", **kwargs):
    """Return (fig, ax) with the course style, a title and axis labels."""
    use_style()
    fig, ax = plt.subplots(**kwargs)
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    return fig, ax
