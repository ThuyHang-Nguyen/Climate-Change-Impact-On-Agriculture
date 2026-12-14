"""Consistent plotting theme, label enforcement, and figure export helpers."""

from pathlib import Path
from typing import Optional
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from .config import FIG_DIR, GAS_COLORS


def set_theme() -> None:
    """Apply a clean, colorblind-safe publication theme across all notebooks."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "axes.titlesize": 13.0,
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
        "axes.labelsize": 11.0,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 10.0,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#e2e6ea",
        "grid.color": "#edf0f3",
        "grid.linewidth": 0.8,
        "axes.edgecolor": "#d5dce2",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def fmt_mt(ax: plt.Axes, axis: str = "y", decimals: int = 0) -> None:
    """Format numeric axis ticks cleanly with comma separators."""
    fmt = mticker.StrMethodFormatter(f"{{x:,.{decimals}f}}")
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(fmt)
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(fmt)


def label_ax(
    ax: plt.Axes,
    title: str,
    xlabel: str = "",
    ylabel: str = "",
    units: Optional[str] = None,
    legend: bool = False,
    legend_title: Optional[str] = None,
) -> None:
    """Set chart title, axes labels (including units), and optional legend."""
    ax.set_title(title, pad=10)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        full_y = f"{ylabel} ({units})" if units and units not in ylabel else ylabel
        ax.set_ylabel(full_y)
    if legend:
        ax.legend(title=legend_title, frameon=True)


def save_fig(fig: plt.Figure, filename: str, dpi: int = 300) -> Path:
    """Save a figure tightly to reports/figures/ and return its path."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / filename
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    return out_path
