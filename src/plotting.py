"""Shared matplotlib styling so every Class A figure looks consistent."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe: these scripts run from the CLI, no display
import matplotlib.pyplot as plt  # noqa: E402

STYLE = {
    "figure.figsize": (7.5, 4.5),
    "figure.dpi": 150,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "lines.linewidth": 2.0,
    "lines.markersize": 5,
    "legend.frameon": False,
}

COLORS = {
    "primary": "#2b6cb0",
    "secondary": "#c05621",
    "tertiary": "#38761d",
    "neutral": "#666666",
    "ci_band": "#2b6cb033",
}


def apply_style() -> None:
    """Call once at the top of a script's `main()`, before creating figures."""
    plt.rcParams.update(STYLE)


def save_figure(fig: "plt.Figure", path: str | Path) -> Path:
    """Save `fig` to `path`, creating parent directories as needed, and
    close it so repeated calls in one script process don't accumulate
    open figures."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
