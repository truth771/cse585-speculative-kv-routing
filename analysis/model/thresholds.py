"""Own the spec routing table, classification figures and projection tables.

Publish the pinned spec point using exact chunked crossings from the solver.
The YAML table needs no trace. TraceLab supplies reference bucket shares only
when generating reports, which use a headless backend and default to runs/model.

``python -m analysis.model.thresholds --tracelab runs/model/syfi_coding_trace.jsonl.gz``
"""

from __future__ import annotations

import argparse
from math import ceil, sqrt
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, TypedDict

import yaml

from analysis.model import cost, spec
from analysis.model.solver import exact_thresholds

if TYPE_CHECKING:
    from analysis.model.tracelab import TraceLab

_EXPOSURE_POINTS = (
    (1024, 8192, 0),
    (1024, 0, 8192),
    (4096, 8192, 0),
    (4096, 0, 8192),
    (4096, 32768, 0),
    (4096, 0, 32768),
)


class _TransferRow(TypedDict):
    """Describe the transfer inputs read by the proxy."""

    tau_x_s: float
    b_x_bytes_per_s: float
    kappa_bytes_per_token: int
    theta_r_tokens: int


class _RecomputeRow(TypedDict):
    """Describe the linear recompute fit read by the proxy."""

    t_rc0_s_per_token: float
    t_rc1_s_per_token_per_context_token: float


class _LoadRow(TypedDict):
    """Describe the thresholds and waste coefficients at one D load."""

    b: int
    l_star_tokens: list[int]
    c_w_x: float
    c_w_rc: float


class _RoutingTable(TypedDict):
    """Describe the section 7.1 YAML contract consumed by the proxy."""

    objective: str
    params: str
    model_revision: str
    x_eval_tokens: int
    transfer: _TransferRow
    recompute: _RecomputeRow
    t_miss_grid_s: list[float]
    by_b: list[_LoadRow]


def routing_table() -> _RoutingTable:
    """Build the section 7.1 routing table for the pinned, uncalibrated spec point.

    The spec cost assumes zero D transfer slowdown, so exposed prefix time in
    seconds is also the added objective cost. Staging waste uses separate load
    assumptions from section 7.2.

    Returns:
        The proxy table with thresholds in tokens aligned to the sorted exposure
        grid in seconds. The context limit encodes an unreachable crossing and
        is above every legal append at the fixed evaluation prefix.

    Raises:
        OSError: If the pinned model snapshot cannot be read.
        ValueError: If the pinned inputs are invalid or cannot encode the sentinel.
    """
    p = spec.spec_parameters()
    x = spec.X_EVAL_TOKENS
    limit = p.context_limit_tokens
    if not 0 < x < limit:
        raise ValueError("the spec evaluation prefix must be positive and below the context limit")
    if p.transfer_slowdown != 0:
        raise ValueError("the spec routing grid requires zero transfer slowdown")

    rc0, rc1 = cost.recompute_fit(p)
    # 01_math_model.md section 7.1: Cover both the exact and proxy-linear extremes.
    max_miss = max(
        cost.prefill_s(p, limit, 0),
        limit * max(rc0 + rc1 * x, p.model.kv_bytes_per_token / p.link_bytes_per_s) + p.transfer_overhead_s,
    )
    grid = sorted(
        set(
            [i / 1000 for i in range(0, ceil(max_miss * 1000), 5)]
            + [max_miss]
            + [cost.prefix_work(p, x, h, m).total_s for h, m in ((8192, 0), (0, 8192))]
        )
    )
    by_b: list[_LoadRow] = []
    for victims in spec.LOADS:
        cw_x, cw_rc = _waste_coefficients(victims)
        crossings = exact_thresholds(p, victims, x, x, grid)
        by_b.append(
            {
                "b": victims,
                "l_star_tokens": [limit if crossing is None else crossing for crossing in crossings],
                "c_w_x": cw_x,
                "c_w_rc": cw_rc,
            }
        )
    return {
        "objective": "completion_time",
        "params": "spec",
        "model_revision": spec.MODEL_REVISION,
        "x_eval_tokens": x,
        "transfer": {
            "tau_x_s": p.transfer_overhead_s,
            "b_x_bytes_per_s": p.link_bytes_per_s,
            "kappa_bytes_per_token": p.model.kv_bytes_per_token,
            "theta_r_tokens": p.recompute_threshold_tokens,
        },
        "recompute": {
            "t_rc0_s_per_token": rc0,
            "t_rc1_s_per_token_per_context_token": rc1,
        },
        "t_miss_grid_s": grid,
        "by_b": by_b,
    }


def _waste_coefficients(victims: int) -> tuple[float, float]:
    return cost.waste_coefficients(
        victims, spec.SPEC_WASTE_SLOWDOWN, spec.SPEC_LINK_UTILIZATION, spec.SPEC_UTILIZATION, spec.SPEC_SERVICE_CV
    )


def _heatmap(
    path: Path, panels: list[list[list[float]]], rows: list[str], columns: list[str], title: str, cutoff: float
) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(15, 6), layout="constrained")
    FigureCanvasAgg(fig)
    vmax = max(cutoff, max(value for panel in panels for row in panel for value in row))
    for i, (b, panel) in enumerate(zip(spec.LOADS, panels, strict=True)):
        ax = fig.add_subplot(1, len(spec.LOADS), i + 1)
        image = ax.imshow(panel, vmin=0, vmax=vmax, cmap="Blues", aspect="auto")
        ax.set_title(f"b = {b}")
        ax.set_xticks(range(len(columns)), columns)
        ax.set_yticks(range(len(rows)), rows if not i else [""] * len(rows))
        for y, row in enumerate(panel):
            for x, value in enumerate(row):
                mark = "*" if value > cutoff else ""
                ax.text(
                    x,
                    y,
                    f"{value:.2f}{mark}",
                    ha="center",
                    va="center",
                    color="white" if value > 0.65 * vmax else "black",
                )
    fig.colorbar(image, ax=fig.axes, shrink=0.8)
    fig.suptitle(title)
    fig.savefig(path, dpi=150)


def _render_heatmaps(out: Path, points: dict[str, cost.Parameters], trace: TraceLab) -> None:
    import numpy as np
    import pandas as pd

    from analysis.model.tracelab import APPEND_EDGES_TOKENS

    x = spec.X_EVAL_TOKENS
    columns, appends = [], []
    max_append_tokens = min(p.context_limit_tokens for p in points.values()) - x
    total_steps, total_tokens = sum(trace.bucket_counts), sum(trace.bucket_tokens)
    for i, (low, high) in enumerate(zip(APPEND_EDGES_TOKENS, APPEND_EDGES_TOKENS[1:], strict=False)):
        appends.append(round(sqrt(low * min(high - 1, max_append_tokens))))
        step_share = trace.bucket_counts[i] / total_steps
        token_share = trace.bucket_tokens[i] / total_tokens
        columns.append(f"{low:,}–{high - 1:,}\n{appends[-1]:,} modeled\n{step_share:.1%} / {token_share:.1%}")

    phi, rx = [], []
    for b in spec.LOADS:
        panel_phi, panel_rx = [], []
        for p in points.values():
            rs = [cost.Resume(n, x, b, x) for n in appends]
            panel_phi.append([cost.inline_cost(p, r).total_s / cost.offload_cost(p, r).total_s for r in rs])
            row_rx = []
            for n, h, m in _EXPOSURE_POINTS:
                # Set X high enough to contain the missing suffix; victim context stays fixed.
                r = cost.Resume(n, max(x, h + m), b, x)
                row_rx.append(cost.prefix_work(p, r.prefix_tokens, h, m).total_s / cost.offload_cost(p, r).total_s)
            panel_rx.append(row_rx)
        phi.append(panel_phi)
        rx.append(panel_rx)
    _heatmap(
        out / "F-M2_phi.png",
        phi,
        list(points),
        columns,
        "Ready-prefix offload advantage (* > 1); TraceLab step / token share, raw appends",
        1.0,
    )
    rx_columns = [f"{n // 1024}k\n{h // 1024}k, {m // 1024}k" for n, h, m in _EXPOSURE_POINTS]
    _heatmap(
        out / "F-M3_exposure.png",
        rx,
        list(points),
        rx_columns,
        "Missing-prefix exposure (* > 0.1); append / (pulled, recomputed) tokens",
        0.1,
    )
    labels = [f"{low}–{high - 1}" for low, high in zip(APPEND_EDGES_TOKENS, APPEND_EDGES_TOKENS[1:], strict=False)] + [
        "outside plotted buckets"
    ]
    pd.DataFrame(
        {
            "append_tokens_bucket": labels,
            "steps": trace.bucket_counts,
            "append_tokens": trace.bucket_tokens,
            "step_share": np.array(trace.bucket_counts) / total_steps,
            "token_share": np.array(trace.bucket_tokens) / total_tokens,
        }
    ).to_csv(out / "tracelab_append_buckets.csv", index=False)


def _write_projections(out: Path, p: cost.Parameters, points: dict[str, cost.Parameters], table: _RoutingTable) -> None:
    import pandas as pd

    x = spec.X_EVAL_TOKENS
    constants, decode, staging, worked = [], [], [], []
    for name, point in points.items():
        rc0, rc1 = cost.recompute_fit(point)
        gamma = (
            point.model.kv_bytes_per_token
            * point.eta_p
            * point.peak_flops_per_s
            / (2 * point.model.parameters * point.link_bytes_per_s)
        )
        for b in spec.LOADS:
            baseline = cost.Resume(0, x, b, x)
            (l_star,) = exact_thresholds(point, b, x, x, [0.0])
            constants.append(
                {
                    "model_hardware": name,
                    "b": b,
                    "kappa_bytes_per_token": point.model.kv_bytes_per_token,
                    "parameters": point.model.parameters,
                    "gamma": gamma,
                    "t_dec_s": cost.decode_s(point, baseline),
                    "l_free_tokens": cost.free_tokens(point, baseline),
                    "l_star_tokens": l_star,
                    "t_rc0_s_per_token": rc0,
                    "t_rc1_s_per_token_per_context_token": rc1,
                }
            )

    for b in spec.LOADS:
        long = cost.Resume(x, x, b, x)
        inline = cost.inline_cost(p, long)

        decode.append(
            {
                "b": b,
                "t_dec_s": cost.decode_s(p, long),
                "l_free_tokens": cost.free_tokens(p, long),
                "full_chunk_s": cost.iteration_s(p, cost.Resume(p.budget_tokens - b, x, b, x)),
                "decode_slowdown": cost.decode_slowdown(p, long),
                "stall_per_victim_s": inline.victim_s / b,
                "victim_delay_s": inline.victim_s,
                **{
                    f"ready_offload_minus_inline_{n}_tokens_s": cost.offload_cost(p, r).total_s
                    - cost.inline_cost(p, r).total_s
                    for n in (128, 512)
                    for r in (cost.Resume(n, x, b, x),)
                },
            }
        )

        for h, m in ((8192, 0), (32768, 0), (0, 8192), (0, 32768)):
            r = cost.Resume(4096, h + m, b, x)
            miss = cost.prefix_work(p, r.prefix_tokens, h, m).total_s
            staged_s = cost.offload_cost(p, r).resume_s
            staging.append(
                {
                    "b": b,
                    "handle_tokens": h,
                    "recompute_tokens": m,
                    "t_miss_s": miss,
                    "staged_ttft_s": staged_s,
                    "reactive_offload_ttft_s": staged_s + miss,
                    "ttft_share_hidden": miss / (staged_s + miss),
                }
            )

        row = next(row for row in table["by_b"] if row["b"] == b)
        for h, m in ((0, 0), (8192, 0), (0, 8192)):
            miss = cost.prefix_work(p, x, h, m).total_s
            index = table["t_miss_grid_s"].index(miss)
            worked.append(
                {
                    "b": b,
                    "handle_tokens": h,
                    "recompute_tokens": m,
                    "t_miss_s": miss,
                    "l_star_tokens": row["l_star_tokens"][index],
                    "c_w_x": row["c_w_x"],
                    "c_w_rc": row["c_w_rc"],
                    "p_min_pull": row["c_w_x"] / (1 + row["c_w_x"]),
                    "p_min_recompute": row["c_w_rc"] / (1 + row["c_w_rc"]),
                }
            )

    for name, rows in (
        ("T-M2_constants", constants),
        ("T-M4_thresholds", worked),
        ("projected_decode", decode),
        ("projected_staging", staging),
    ):
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)

    (out / "T-M4_grid.yaml").write_text(_table_yaml(table), encoding="utf-8", newline="\n")


def _table_yaml(table: _RoutingTable) -> str:
    sections = {"transfer", "recompute", "t_miss_grid_s", "by_b"}

    return "".join(
        ("\n" if key in sections else "") + yaml.safe_dump({key: value}, sort_keys=False)
        for key, value in table.items()
    )


def _publish_table(destination: Path, table: _RoutingTable) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=destination.parent) as temp_dir:
        staged = Path(temp_dir) / destination.name
        staged.write_text(_table_yaml(table), encoding="utf-8", newline="\n")

        try:
            mode = S_IMODE(destination.stat().st_mode)
        except FileNotFoundError:
            pass
        else:
            staged.chmod(mode)

        staged.replace(destination)


def main() -> None:
    """Publish the spec routing file and generate reports if a trace is supplied."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tracelab", type=Path, help="Generate reports from TraceLab v0.0.1 sanitized JSONL or JSONL.gz"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/model"))
    parser.add_argument("--thresholds", type=Path, default=Path(__file__).with_name("thresholds.yaml"))
    args = parser.parse_args()

    table = routing_table()
    if args.tracelab is not None:
        from analysis.model.tracelab import read_tracelab

        p = spec.spec_parameters()
        trace = read_tracelab(args.tracelab, p.context_limit_tokens, include_windows=False)
        if not sum(trace.bucket_tokens):
            parser.error("TraceLab input contains no positive raw append counts")

        points = spec.comparison_points()
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _render_heatmaps(args.output_dir, points, trace)
        _write_projections(args.output_dir, p, points, table)

    _publish_table(args.thresholds, table)


if __name__ == "__main__":
    main()
