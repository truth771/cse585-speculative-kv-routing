"""Share the layout, saving and input helpers of the report figures.

Every figure is saved as a PNG beside a CSV of its plotted values, because
several series colors sit below 3:1 contrast on the surface. A figure whose
input is not available raises ``Missing``, which the report records instead
of failing.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.plots import DPI, INK_2, SURFACE, style_axes  # noqa: E402

MARKER = 5


class Missing(Exception):
    """Report that a figure's input is not available yet."""


def save_figure(fig: plt.Figure, out: Path, table: pd.DataFrame) -> Path:
    """Save the figure as PNG and its plotted values as a CSV with the same stem.

    Args:
        fig: Fig whose tight layout is read.
        out: Out whose parent is read.
        table: Table whose to csv is read.

    Returns:
        The save figure.
    """
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    table.to_csv(out.with_suffix(".csv"), index=False)
    return out


def figure_axes(title: str, xlabel: str, ylabel: str, ncols: int = 1) -> tuple[plt.Figure, list[plt.Axes]]:
    """Return a styled figure with ``ncols`` side-by-side axes whose y-axis scales to the data.

    Args:
        title: Title passed to style axes.
        xlabel: Xlabel passed to style axes.
        ylabel: Ylabel passed to style axes.
        ncols: Ncols passed to subplots.

    Returns:
        The figure axes.
    """
    fig, axes = plt.subplots(1, ncols, figsize=(6.5 * ncols, 4.2), dpi=DPI, squeeze=False)
    for ax in axes[0]:
        style_axes(ax, title, xlabel, ylabel)
        ax.autoscale(axis="y")
    return fig, list(axes[0])


def show_legend(ax: plt.Axes) -> None:
    """Add a legend in the text color when the axes carry more than one labeled series.

    Args:
        ax: Ax whose get legend handles labels is read.
    """
    if len(ax.get_legend_handles_labels()[0]) > 1:
        leg = ax.legend(frameon=False, fontsize=8)
        for text in leg.get_texts():
            text.set_color(INK_2)


def read_csv(path: Path) -> pd.DataFrame:
    """Read a figure input, raising ``Missing`` when it does not exist yet.

    Args:
        path: Path whose exists is read.

    Returns:
        The read csv.

    Raises:
        Missing: Not found.
    """
    if not path.exists():
        raise Missing(f"{path} not found")
    return pd.read_csv(path)
