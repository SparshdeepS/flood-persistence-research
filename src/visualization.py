"""Shared figure style. Colours are colourblind-checked; line style and marker repeat the identity."""
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402

FIGURES = Path(__file__).resolve().parents[1] / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
STYLE = {  # colour, line style, marker
    "depth_only": ("#666666", (0, (4, 2)), "s"), "logistic": ("#257de0", "-", "o"),
    "random_forest": ("#f47230", (0, (6, 1, 1, 1)), "^"), "xgboost": ("#00b894", (0, (2, 1)), "D"),
    "tidal_flag": ("#666666", "-", "X"), "site_history": ("#191919", "-", "P")}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8,
    "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "lines.linewidth": 1.5, "lines.markersize": 4,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{ext}", metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)
