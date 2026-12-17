"""Build the paper's figures from the archived results.

Run ``uv run --locked python -m paper.make_figures`` from the repository root.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from analysis.plots import AXIS, GRID, INK, INK_2, MUTED, SERIES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
A100 = ROOT / "results" / "measure-first-2026-12-05" / "a100"
QWEN3_8B = ROOT / "results" / "copilot-vastai-8b-2026-12-05"
MAIN_ORACLE = QWEN3_8B / "trials-c16-same-route" / "20261206-052654-pd-oracle-ls1-s0" / "summary.json"
FIGURES = Path(__file__).resolve().parent / "figures"

# ICML columns are 3.25 inches wide. Type 42 avoids the Type 3 fonts that ICML rejects.
COLUMN_IN = 3.25

APPEND = 4096
MISSING_PREFIX = 16384

# Times to rebuild missing context, in seconds, drawn as one cutoff line each.
T_MISS_LINES = [0.0, 0.25, 1.0]


def token_gaps() -> pd.Series:
    """Return other sessions' median token gap in ms, indexed by the inline append length."""
    sweep = pd.read_csv(A100 / "interference" / "interference.csv")
    gaps = pd.Series(sweep.groupby("append_tokens")["victim_gap_mean_s"].median(), dtype=float)
    gaps.loc[0] = float(sweep["control_gap_mean_s"].median())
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


def cutoffs() -> pd.DataFrame:
    """Return the Qwen3-8B offload cutoff in tokens, indexed by decode batch, one column per missing-context time."""
    table = yaml.safe_load((QWEN3_8B / "model" / "thresholds.yaml").read_text())
    grid = table["t_miss_grid_s"]
    columns = {t: min(range(len(grid)), key=lambda i: abs(grid[i] - t)) for t in T_MISS_LINES}
    rows = {row["b"]: [row["l_star_tokens"][i] for i in columns.values()] for row in table["by_b"]}
    return pd.DataFrame.from_dict(rows, orient="index", columns=T_MISS_LINES).astype(float)


def routing_cutoff(out: Path) -> None:
    """Plot the offload cutoff against decode batch, with the replay's typical result length and load."""
    table = cutoffs()
    table = table[table.index >= 1]
    summary = json.loads(MAIN_ORACLE.read_text())
    lengths = summary["new_tokens_resume"]
    mean_b = summary["run_checks"]["mean_b_window"]

    fig, ax = plt.subplots(figsize=(COLUMN_IN, 1.55))
    labels = {0.0: "staged", 0.25: "0.25 s missing", 1.0: "1.0 s missing"}
    for color, t_miss in zip(SERIES, T_MISS_LINES, strict=False):
        line = table[t_miss].replace(float("inf"), float("nan")).dropna()
        ax.plot(line.index, line.values, color=color, linewidth=1.2, marker="o", markersize=2.2)
        ax.annotate(
            labels[t_miss],
            (line.index[-1], line.values[-1]),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            fontsize=6,
            color=INK_2,
        )

    for value, label, va, shift in [
        (lengths["p50"], "median result", "top", 0.93),
        (lengths["p90"], "90th percentile result", "bottom", 1.07),
    ]:
        ax.axhline(value, color=MUTED, linewidth=0.7, linestyle="--")
        ax.text(16, value * shift, f"{label} ({value:,.0f})", fontsize=6, color=INK_2, va=va, ha="right")
    ax.axvline(mean_b, color=MUTED, linewidth=0.7, linestyle=":")
    ax.text(mean_b + 0.2, 13000, f"mean batch {mean_b:.1f}", fontsize=6, color=INK_2)

    ax.set_yscale("log")
    ax.set_ylim(250, 20000)
    ax.set_xlim(0.8, 16.2)
    ax.set_xticks([1, 2, 4, 8, 12, 16])
    ax.set_xlabel("Other sessions decoding on the GPU (b)", color=INK_2)
    ax.set_ylabel("Cutoff (tokens)", color=INK_2)

    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=6)
    ax.grid(True, axis="y", which="major", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)

    fig.tight_layout(pad=0.3)
    fig.subplots_adjust(right=0.8)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    """Write every figure to ``paper/figures``."""
    FIGURES.mkdir(exist_ok=True)

    with plt.rc_context({"font.size": 7, "font.family": "sans-serif", "pdf.fonttype": 42, "axes.linewidth": 0.6}):
        motivation(FIGURES / "motivation.pdf")
        routing_cutoff(FIGURES / "cutoff.pdf")


if __name__ == "__main__":
    main()
