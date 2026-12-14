"""Build the paper's figures from the archived results.

Run ``uv run --locked python -m paper.make_figures`` from the repository root.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.plots import AXIS, INK, INK_2, SERIES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
A100 = ROOT / "results" / "measure-first-2026-12-05" / "a100"
FIGURES = Path(__file__).resolve().parent / "figures"

# ICML columns are 3.25 inches wide. Type 42 avoids the Type 3 fonts that ICML rejects.
COLUMN_IN = 3.25
STYLE = {"font.size": 7, "font.family": "sans-serif", "pdf.fonttype": 42, "axes.linewidth": 0.6}

APPEND = 4096
MISSING_PREFIX = 16384


def token_gaps() -> pd.Series:
    """Return other sessions' median token gap in ms, indexed by the inline append length."""
    sweep = pd.read_csv(A100 / "interference" / "interference.csv")
    gaps = sweep.groupby("append_tokens")["victim_gap_mean_s"].median()
    gaps.loc[0] = sweep["control_gap_mean_s"].median()
    return gaps.sort_index() * 1000


def resume_ttft() -> pd.Series:
    """Return the median resume TTFT in ms by route for one append and missing prefix."""
    resume = pd.read_csv(A100 / "resume_recompute" / "resume.csv")
    cell = resume[(resume["append_tokens"] == APPEND) & (resume["m_r"] == MISSING_PREFIX)]
    return cell.groupby("route")["resume_ttft_s"].median() * 1000


def draw_bars(ax: plt.Axes, labels: list[str], values: list[float], digits: int) -> None:
    """Draw one labeled bar per value, without a y-axis."""
    bars = ax.bar(labels, values, width=0.6, color=SERIES[0])
    ax.bar_label(bars, fmt=f"%.{digits}f", padding=1.5, color=INK, fontsize=7)

    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0, labelcolor=INK_2)
    ax.set_yticks([])


def motivation(out: Path) -> None:
    """Plot the cost of keeping a long tool result on decode and of sending it to prefill."""
    gaps = token_gaps()
    ttft = resume_ttft()
    fig, (left, right) = plt.subplots(1, 2, figsize=(COLUMN_IN, 1.45))

    draw_bars(left, ["None" if n == 0 else f"{n // 1024}k" for n in gaps.index], list(gaps), digits=1)
    left.set_ylabel("Others' token gap (ms)", color=INK_2)
    left.set_xlabel("Tokens read on decode", color=INK_2)

    routes = {"inline": "Decode", "pull_on_return": "Prefill", "staged": "Prefill,\nstaged"}
    draw_bars(right, list(routes.values()), [ttft[route] for route in routes], digits=0)
    right.set_ylabel("First token (ms)", color=INK_2)

    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    """Write every figure to ``paper/figures``."""
    FIGURES.mkdir(exist_ok=True)

    with plt.rc_context(STYLE):
        motivation(FIGURES / "motivation.pdf")


if __name__ == "__main__":
    main()
