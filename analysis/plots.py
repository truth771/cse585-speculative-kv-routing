"""Per-run and cross-run plots (PNG).

    new_tokens_vs_trace.png   CDF of replayed new_tokens on resume requests vs
                              the trace's tool-output lengths
    resume_ttft_cdf.png       CDF of resume TTFT
    tpot_cdf.png              CDF of per-request TPOT

Usage:
    python -m analysis.plots RUN_DIR                      # writes RUN_DIR/analysis/*.png
    python -m analysis.plots RUN_A RUN_B --compare -o DIR  # one CDF per metric, one line per run

Style follows the dataviz reference palette: categorical blue then orange
(validated), thin 2px lines, hairline grid, legend only for two or more
series plus a direct label at each line's median.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis.metrics import RESUME_KINDS, load_requests, run_config, run_policy  # noqa: E402

# Fixed categorical order, never cycled. Slots 5 and 6 extend the validated
# set for the six routing policies; three slots sit below 3:1 contrast on the
# surface, so report figures ship with a CSV table of the plotted values.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#ee7fac", "#008a17"]
# Each policy keeps its color in every figure, whichever subset is plotted.

POLICY_COLORS = dict(
    zip(["upstream_offload", "decode_inline", "reactive", "stage_always", "predictive", "oracle"], SERIES, strict=True)
)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

DPI = 150
LINE_W = 2 * 72 / DPI  # 2px lines, in points


def style_axes(ax: plt.Axes, title: str, xlabel: str, ylabel: str = "Fraction of requests") -> None:
    """Apply the shared surface, recessive axes and hairline grid; the y-axis spans 0 to 1.

    Args:
        ax: Ax whose set facecolor is read.
        title: Title passed to set title.
        xlabel: Xlabel passed to set xlabel.
        ylabel: Ylabel passed to set ylabel.
    """
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, loc="left", fontsize=12, pad=10)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)

    ax.tick_params(colors=MUTED, labelcolor=MUTED)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1.02)


def _cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute the cdf.

    Args:
        values: Numeric values.

    Returns:
        The v and the scaled value.
    """
    v = np.sort(values[np.isfinite(values)])
    return v, np.arange(1, len(v) + 1) / max(1, len(v))


def plot_cdfs(
    series: list[tuple[str, np.ndarray]], title: str, xlabel: str, out: Path, logx: bool = False
) -> Path | None:
    """Plot finite observations and return the output path if a series remains.

    Args:
        series: Numeric series.
        title: Title passed to style axes.
        xlabel: Xlabel passed to style axes.
        out: Out whose parent is read.
        logx: When true, override the following value.

    Returns:
        The plot cdfs, or nothing when it is absent.

    Raises:
        ValueError: At most series per chart; facet the rest.
    """
    series = [(label, np.asarray(v, dtype=float)) for label, v in series]
    series = [(label, v[np.isfinite(v)]) for label, v in series]
    series = [(label, v) for label, v in series if len(v)]
    if not series:
        return None
    if len(series) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} series per chart; facet the rest")

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=DPI)
    style_axes(ax, title, xlabel)
    for i, (label, values) in enumerate(series):
        x, y = _cdf(values)
        if logx:
            x = np.maximum(x, 1e-9)
        color = POLICY_COLORS.get(label, SERIES[i])
        ax.step(x, y, where="post", color=color, linewidth=LINE_W, label=label)

        if len(series) > 1:
            # Label each line at its own height so overlapping lines (the
            # expected case when replay matches the trace) keep readable labels.
            q = 0.2 + 0.6 * i / (len(series) - 1)

            ax.annotate(
                label,
                (float(np.quantile(values, q)), q),
                xytext=(6, -10),
                textcoords="offset points",
                color=INK_2,
                fontsize=8,
            )

    if logx:
        ax.set_xscale("log")
    if len(series) > 1:
        leg = ax.legend(frameon=False, loc="lower right", fontsize=9)
        for text in leg.get_texts():
            text.set_color(INK_2)

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


def plot_run(run_dir: Path) -> list[Path]:
    """Write the request-level CDFs for one run.

    Args:
        run_dir: Run directory passed to load requests.

    Returns:
        The made.
    """
    run_dir = Path(run_dir)
    df = load_requests(run_dir)
    out_dir = run_dir / "analysis"
    made: list[Path] = []
    if df.empty:
        return made

    ok = df[df["ok"]]
    resume = ok[ok["request_kind"].isin(RESUME_KINDS)]

    p = plot_cdfs(
        [
            ("Replayed new_tokens", resume["new_tokens"].to_numpy()),
            ("Trace tool-output length", pd.to_numeric(resume["trace_output_len"], errors="coerce").to_numpy()),
        ],
        "Resume requests: appended tokens vs trace tool-output length",
        "Tokens (log scale)",
        out_dir / "new_tokens_vs_trace.png",
        logx=True,
    )

    made += [p] if p else []

    p = plot_cdfs(
        [("Resume TTFT", resume["resume_ttft_s"].to_numpy())],
        "Resume TTFT (tool return to first token)",
        "Seconds (log scale)",
        out_dir / "resume_ttft_cdf.png",
        logx=True,
    )
    made += [p] if p else []

    p = plot_cdfs(
        [("TPOT", ok["tpot_s"].to_numpy() * 1000)],
        "Time per output token, per request",
        "Milliseconds",
        out_dir / "tpot_cdf.png",
    )
    made += [p] if p else []
    return made


def plot_compare(run_dirs: list[Path], out_dir: Path) -> list[Path]:
    """Write latency CDFs that compare successful requests across runs.

    Args:
        run_dirs: Run dirs walked one rd at a time.
        out_dir: Filesystem path of the out directory.

    Returns:
        The made.
    """
    runs = []
    for rd in run_dirs:
        label = run_policy(run_config(rd)) or Path(rd).name
        runs.append((label, load_requests(rd)))
    made: list[Path] = []

    resume = [
        (lbl, df[df["ok"] & df["request_kind"].isin(RESUME_KINDS)]["resume_ttft_s"].to_numpy())
        for lbl, df in runs
        if not df.empty
    ]

    tpot = [(lbl, df[df["ok"]]["tpot_s"].to_numpy() * 1000) for lbl, df in runs if not df.empty]

    _group = (
        (resume, "Resume TTFT by run", "Seconds (log scale)", "compare_resume_ttft.png", True),
        (tpot, "TPOT by run", "Milliseconds", "compare_tpot.png", False),
    )

    for series, title, xlabel, name, logx in _group:
        p = plot_cdfs(series, title, xlabel, out_dir / name, logx=logx)
        made += [p] if p else []
    return made


def main(argv: list[str] | None = None) -> int:
    """Run the requested plot mode and print the generated paths.

    Args:
        argv: Command-line arguments passed to parse arguments.

    Returns:
        Zero.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    ap.add_argument("run_dirs", nargs="+")

    ap.add_argument("--compare", action="store_true")

    ap.add_argument("-o", "--out-dir", default=None)

    args = ap.parse_args(argv)

    if args.compare:
        out = Path(args.out_dir or "runs/compare")

        for p in plot_compare([Path(r) for r in args.run_dirs], out):
            print(p)
    else:
        for rd in args.run_dirs:
            for p in plot_run(Path(rd)):
                print(p)

    return 0


if __name__ == "__main__":
    sys.exit(main())
