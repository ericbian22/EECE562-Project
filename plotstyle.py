"""Shared matplotlib style for the paper figures (IEEE two-column format)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).parent / "figures"
COL_W = 3.45          # IEEE single-column width in inches
TEXT_W = 7.1          # full text width in inches

# Series identity is carried by colour AND marker AND line style, so the
# figures survive greyscale printing.
SERIES = [
    dict(color="#0072B2", marker="o", linestyle="-"),
    dict(color="#D55E00", marker="s", linestyle="--"),
    dict(color="#009E73", marker="^", linestyle="-."),
    dict(color="#555555", marker="D", linestyle=":"),
]

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#DDDDDD",
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def save(fig, name):
    """Write figures/<name>.png at 600 dpi, plus a vector PDF where possible.

    On this machine a Windows Application Control policy blocks a compiled
    fontTools module that matplotlib's PDF backend imports, so the PDF step
    is skipped there; pdflatex accepts the 600-dpi PNG directly.
    """
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=600)
    try:
        fig.savefig(FIG_DIR / f"{name}.pdf")
    except ImportError:
        pass
    plt.close(fig)
