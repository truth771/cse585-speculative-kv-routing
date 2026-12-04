"""Publish the spec routing table and generate classification and projection reports.

Publish the pinned spec point using exact chunked crossings from the solver.
The YAML table needs no trace. TraceLab supplies reference bucket shares only
when generating reports, which use a headless backend and default to runs/model.

``python -m analysis.model.thresholds --tracelab runs/model/syfi_coding_trace.jsonl.gz``
"""

from __future__ import annotations

import argparse
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from analysis.model import cost, routing_table, spec
from analysis.model.paths import publish_output, validate_output_paths
from analysis.model.solver import exact_thresholds
from analysis.model.tracelab import APPEND_EDGES_TOKENS, TraceLab, read_tracelab

_EXPOSURE_POINTS = (
    (1024, 8192, 0),
    (1024, 0, 8192),
    (4096, 8192, 0),
    (4096, 0, 8192),
    (4096, 32768, 0),
    (4096, 0, 32768),
)


def _heatmap(
    path: Path, panels: list[list[list[float]]], rows: list[str], columns: list[str], title: str, cutoff: float
) -> None:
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


def _render_heatmaps(reports: dict[str, Path], points: dict[str, cost.Parameters], trace: TraceLab) -> None:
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
        reports["phi"],
        phi,
        list(points),
        columns,
        "Ready-prefix offload advantage (* > 1); TraceLab step / token share, raw appends",
        1.0,
    )
    rx_columns = [f"{n // 1024}k\n{h // 1024}k, {m // 1024}k" for n, h, m in _EXPOSURE_POINTS]
    _heatmap(
        reports["exposure"],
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
    ).to_csv(reports["append_buckets"], index=False)


def _write_projections(
    reports: dict[str, Path],
    p: cost.Parameters,
    points: dict[str, cost.Parameters],
    table: routing_table.RoutingTable,
) -> None:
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

    worked_exposures_s = [cost.prefix_work(p, x, h, m).total_s for h, m in routing_table.WORKED_PREFIX_CASES]
    for b in spec.LOADS:
        long = cost.Resume(x, x, b, x)
        inline = cost.inline_cost(p, long)

        ready_deltas = {}
        for n in (128, 512):
            r = cost.Resume(n, x, b, x)
            ready_deltas[f"ready_offload_minus_inline_{n}_tokens_s"] = (
                cost.offload_cost(p, r).total_s - cost.inline_cost(p, r).total_s
            )

        decode.append(
            {
                "b": b,
                "t_dec_s": cost.decode_s(p, long),
                "l_free_tokens": cost.free_tokens(p, long),
                "full_chunk_s": cost.iteration_s(p, cost.Resume(p.budget_tokens - b, x, b, x)),
                "decode_slowdown": cost.decode_slowdown(p, long),
                "stall_per_victim_s": inline.victim_s / b,
                "victim_delay_s": inline.victim_s,
                **ready_deltas,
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
        worked_thresholds = exact_thresholds(p, b, x, x, worked_exposures_s)
        for (h, m), miss, l_star in zip(
            routing_table.WORKED_PREFIX_CASES, worked_exposures_s, worked_thresholds, strict=True
        ):
            worked.append(
                {
                    "b": b,
                    "handle_tokens": h,
                    "recompute_tokens": m,
                    "t_miss_s": miss,
                    "l_star_tokens": l_star if l_star is not None else p.context_limit_tokens,
                    "c_w_x": row["c_w_x"],
                    "c_w_rc": row["c_w_rc"],
                    "p_min_pull": row["c_w_x"] / (1 + row["c_w_x"]),
                    "p_min_recompute": row["c_w_rc"] / (1 + row["c_w_rc"]),
                }
            )

    for name, rows in (
        ("constants", constants),
        ("thresholds", worked),
        ("decode", decode),
        ("staging", staging),
    ):
        pd.DataFrame(rows).to_csv(reports[name], index=False)

    reports["grid"].write_text(routing_table.table_yaml(table), encoding="utf-8", newline="\n")


def main() -> None:
    """Publish the spec routing file and generate reports if a trace is supplied."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tracelab", type=Path, help="Generate reports from TraceLab v0.0.1 sanitized JSONL or JSONL.gz"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/model"))
    parser.add_argument("--thresholds", type=Path, default=Path(__file__).with_name("thresholds.yaml"))
    args = parser.parse_args()

    out = args.output_dir
    sources = [spec.MODEL_SNAPSHOT]
    reports: dict[str, Path] = {}
    if args.tracelab is not None:
        sources.append(args.tracelab)
        reports = {
            "phi": out / "F-M2_phi.png",
            "exposure": out / "F-M3_exposure.png",
            "append_buckets": out / "tracelab_append_buckets.csv",
            "constants": out / "T-M2_constants.csv",
            "thresholds": out / "T-M4_thresholds.csv",
            "decode": out / "projected_decode.csv",
            "staging": out / "projected_staging.csv",
            "grid": out / "T-M4_grid.yaml",
        }
    try:
        validate_output_paths(sources, (args.thresholds, *reports.values()))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    p, revision = spec.load_spec()
    table = routing_table.build_routing_table(p, revision)
    if args.tracelab is None:
        routing_table.publish_table(args.thresholds, table)
        return

    trace = read_tracelab(args.tracelab, p.context_limit_tokens, include_windows=False)
    if not sum(trace.bucket_tokens):
        parser.error("TraceLab input contains no positive raw append counts")

    points = spec.comparison_points(p)
    stage_parent = out if out.is_dir() else out.parent
    stage_parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=stage_parent) as temp:
        staged = {name: Path(temp) / destination.name for name, destination in reports.items()}
        _render_heatmaps(staged, points, trace)
        _write_projections(staged, p, points, table)

        out.mkdir(exist_ok=True)
        routing_table.publish_table(args.thresholds, table)
        for name, destination in reports.items():
            publish_output(staged[name], destination)


if __name__ == "__main__":
    main()
