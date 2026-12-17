"""Plot the microbenchmark figures: decode and interference, transfer time, and resume by route.

Each function reads the CSVs under the microbenchmark directory in
``ctx["micro"]`` and writes one figure with its CSV.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402

from analysis.figures import MARKER, figure_axes, read_csv, save_figure, show_legend  # noqa: E402
from analysis.plots import INK_2, LINE_W, SERIES  # noqa: E402


def fig_decode_interference(ctx: dict[str, Any], out: Path) -> Path:
    """Plot decode gap vs b per context, and victim inflation vs append length per b.

    Args:
        ctx: Context used by this function.
        out: Out passed to save figure.

    Returns:
        The save figure.
    """
    decode = read_csv(ctx["micro"] / "decode" / "decode.csv")
    inter = read_csv(ctx["micro"] / "interference" / "interference.csv")
    fig, (left, right) = figure_axes("Decode iteration and victim inflation", "", "", ncols=2)
    left.set_title("Decode gap vs b", loc="left")

    for i, (c, g) in enumerate(decode.groupby("context_tokens")):
        m = g.groupby("b")["median_gap_s"].median() * 1000
        left.plot(m.index, m.values, marker="o", ms=MARKER, lw=LINE_W, color=SERIES[i], label=f"c = {c}")

    left.set_xlabel("Decode batch b")
    left.set_ylabel("Median gap (ms)")
    show_legend(left)
    inter = inter[(inter["b"] > 0) & ~inter.get("fit", False).astype(bool)].copy()
    inter["inflation"] = inter["victim_gap_mean_s"] / inter["control_gap_mean_s"]
    right.set_title("Victim inflation vs append", loc="left")

    for i, (b, g) in enumerate(inter.groupby("b")):
        m = g.groupby("append_tokens")["inflation"].mean()
        right.plot(m.index, m.values, marker="o", ms=MARKER, lw=LINE_W, color=SERIES[i], label=f"b = {b}")

    right.set_xscale("log")
    right.axhline(1.2, color=INK_2, lw=0.8, ls="--")
    right.set_xlabel("Append tokens")
    right.set_ylabel("Gap / control gap")
    show_legend(right)

    return save_figure(fig, out, inter)


def fig_transfer_time(ctx: dict[str, Any], out: Path) -> Path:
    """Plot NIXL transfer time vs tokens per direction, with the link-probe line.

    Args:
        ctx: Context used by this function.
        out: Out passed to save figure.

    Returns:
        The save figure.
    """
    transfer = read_csv(ctx["micro"] / "transfer" / "transfer.csv")
    fig, (ax,) = figure_axes("KV transfer time", "Tokens", "Transfer time (s)")

    for i, (direction, g) in enumerate(transfer.groupby("direction")):
        m = g.groupby("n_tokens")["xfer_time_s"].median()
        ax.plot(m.index, m.values, marker="o", ms=MARKER, lw=LINE_W, color=SERIES[i], label=direction)

    link = ctx["micro"] / "link" / "link_probe.json"

    if link.exists():
        peak = json.loads(link.read_text())["peak_gb_per_s"] * 1e9
        bytes_per_token = transfer["bytes_per_token"].dropna().median()
        xs = np.array(sorted(transfer["n_tokens"].unique()), dtype=float)
        ax.plot(xs, xs * bytes_per_token / peak, lw=LINE_W, ls="--", color=SERIES[2], label="Link probe bound")
    ax.set_xscale("log")
    ax.set_yscale("log")
    show_legend(ax)

    return save_figure(fig, out, transfer)


def fig_resume_routes(ctx: dict[str, Any], out: Path) -> Path:
    """Plot resume TTFT by route vs append length, faceted by missing-prefix state.

    Args:
        ctx: Context used by this function.
        out: Out passed to save figure.

    Returns:
        The save figure.
    """
    resume = read_csv(ctx["micro"] / "resume" / "resume.csv")
    resume["label"] = resume["route"] + resume["stage_mode"].fillna("").map(lambda m: f" ({m})" if m else "")
    resume["state"] = "m_h = " + resume["m_h"].astype(str) + ", m_r = " + resume["m_r"].astype(str)
    states = resume.groupby("state")
    fig, axes = figure_axes("Resume TTFT by route", "Append tokens", "Resume TTFT (s)", ncols=min(3, len(states)))

    for ax, (state, g) in zip(axes, states, strict=False):
        ax.set_title(str(state), loc="left", fontsize=10)
        for i, (label, gg) in enumerate(g.groupby("label")):
            m = gg.groupby("append_tokens")["resume_ttft_s"].median()
            ax.plot(m.index, m.values, marker="o", ms=MARKER, lw=LINE_W, color=SERIES[i % len(SERIES)], label=label)
        ax.set_xscale("log")
        show_legend(ax)
    return save_figure(fig, out, resume)
