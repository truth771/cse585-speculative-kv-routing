"""Publish the spec routing table and generate classification and projection reports.

Publish the pinned spec point using exact chunked crossings from the solver.
The YAML table needs no trace. TraceLab supplies reference bucket shares only
when generating reports, which use a headless backend and default to runs/model.

``python -m analysis.model.thresholds --tracelab runs/model/syfi_coding_trace.jsonl.gz``
"""

from __future__ import annotations

import argparse
import json
import zlib
from math import isinf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from analysis.model import calibrate, cost, provenance, routing_table, spec
from analysis.model.paths import publish_output, stage_outputs, validate_output_paths
from analysis.model.solver import exact_thresholds
from analysis.model.tracelab import APPEND_EDGES_TOKENS, TraceLab, read_tracelab
from common.util import sha256_file

_EXPOSURE_POINTS = (
    (1024, 8192, 0),
    (1024, 0, 8192),
    (4096, 8192, 0),
    (4096, 0, 8192),
    (4096, 32768, 0),
    (4096, 0, 32768),
)

_EXTRAPOLATION_SCOPE = "Roofline extrapolation; VRAM fit not modeled"


def _modeled_rows(table: routing_table.RoutingTable) -> list[routing_table.LoadRow]:
    # Reports cover the modeled loads; the table adds rows for the proxy.
    """Compute the modeled rows.

    Args:
        table: Table used by this function.

    Returns:
        The modeled rows.
    """
    return [row for row in table["by_b"] if row["b"] in spec.LOADS]


def _reachable(tokens: int | float) -> int | None:
    """Compute the reachable.

    Args:
        tokens: Tokens passed to isinf.

    Returns:
        The reachable.
    """
    return None if isinf(tokens) else int(tokens)


def _heatmap(
    path: Path, panels: list[list[list[float]]], rows: list[str], columns: list[str], title: str, cutoff: float
) -> None:
    """Compute the heatmap.

    Args:
        path: Path passed to savefig.
        panels: Panels used by this function.
        rows: Rows used by this function.
        columns: Columns passed to set xticks.
        title: Title passed to suptitle.
        cutoff: Cutoff as a number.
    """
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


def _render_heatmaps(
    reports: dict[str, Path], p: cost.Parameters, points: dict[str, cost.Parameters], trace: TraceLab
) -> None:
    """Render the heatmaps.

    Args:
        reports: Reports used by this function.
        p: P used by this function.
        points: Points whose values is read.
        trace: Trace whose bucket counts is read.
    """
    x = spec.X_EVAL_TOKENS
    columns, appends = [], []
    labels = [name if point == p else f"{name}\n(extrapolation)" for name, point in points.items()]
    append_limit_tokens = min(cost.max_append_tokens(point, x) for point in points.values())
    total_steps, total_tokens = sum(trace.bucket_counts), sum(trace.bucket_tokens)

    for i, (low, high) in enumerate(zip(APPEND_EDGES_TOKENS, APPEND_EDGES_TOKENS[1:], strict=False)):
        appends.append(round(sqrt(low * min(high - 1, append_limit_tokens))))
        step_share = trace.bucket_counts[i] / total_steps
        token_share = trace.bucket_tokens[i] / total_tokens
        columns.append(f"{low:,}–{high - 1:,}\n{appends[-1]:,} modeled\n{step_share:.1%} / {token_share:.1%}")

    phi, rx = [], []
    for b in spec.LOADS:
        panel_phi, panel_rx = [], []
        for point in points.values():
            rs = [cost.Resume(n, x, b, x) for n in appends]
            panel_phi.append([cost.inline_cost(point, r).total_s / cost.offload_cost(point, r).total_s for r in rs])

            row_rx = []
            for n, h, m in _EXPOSURE_POINTS:
                # Set X high enough to contain the missing suffix; victim context stays fixed.
                r = cost.Resume(n, max(x, h + m), b, x)
                work = cost.prefix_work(point, r.prefix_tokens, h, m)
                row_rx.append(work.total_s / cost.offload_cost(point, r).total_s)
            panel_rx.append(row_rx)

        phi.append(panel_phi)
        rx.append(panel_rx)

    _heatmap(
        reports["phi"],
        phi,
        labels,
        columns,
        "Ready-prefix offload advantage (* > 1); TraceLab step / token share, raw appends\n"
        f"{_EXTRAPOLATION_SCOPE} for non-reference points",
        1.0,
    )

    rx_columns = [f"{n // 1024}k\n{h // 1024}k, {m // 1024}k" for n, h, m in _EXPOSURE_POINTS]

    _heatmap(
        reports["exposure"],
        rx,
        labels,
        rx_columns,
        "Missing-prefix exposure (* > 0.1); append / (pulled, recomputed) tokens\n"
        f"{_EXTRAPOLATION_SCOPE} for non-reference points",
        0.1,
    )

    bucket_labels = [
        f"{low}–{high - 1}" for low, high in zip(APPEND_EDGES_TOKENS, APPEND_EDGES_TOKENS[1:], strict=False)
    ] + ["outside plotted buckets"]

    pd.DataFrame(
        {
            "append_tokens_bucket": bucket_labels,
            "steps": trace.bucket_counts,
            "append_tokens": trace.bucket_tokens,
            "step_share": np.array(trace.bucket_counts) / total_steps,
            "token_share": np.array(trace.bucket_tokens) / total_tokens,
        }
    ).to_csv(reports["append_buckets"], index=False)


def _project_staging(p: cost.Parameters, b: int, victim_context_tokens: int) -> list[dict[str, int | float | str]]:
    """Project the staging.

    Args:
        p: P passed to prefix work.
        b: B passed to Resume.
        victim_context_tokens: Victim context tokens passed to Resume.

    Returns:
        The rows.
    """
    rows = []
    for handle_tokens, recompute_tokens in ((8192, 0), (32768, 0), (0, 8192), (0, 32768)):
        r = cost.Resume(4096, handle_tokens + recompute_tokens, b, victim_context_tokens)
        work = cost.prefix_work(p, r.prefix_tokens, handle_tokens, recompute_tokens)
        reactive_offload = cost.offload_cost(p, r, work.total_s, prefix_transfer_s=work.transfer_s)
        inline = cost.inline_cost(p, r)
        use_offload = reactive_offload.total_s <= inline.total_s

        reactive = reactive_offload if use_offload else inline
        staged_s = cost.offload_cost(p, r).resume_s

        _fields_2 = {
            "b": b,
            "handle_tokens": handle_tokens,
            "recompute_tokens": recompute_tokens,
            "t_miss_s": work.total_s,
            "staged_ttft_s": staged_s,
            "reactive_offload_ttft_s": reactive_offload.resume_s,
            "ttft_share_hidden_if_offloaded": work.total_s / reactive_offload.resume_s,
            "reactive_route": "offload" if use_offload else "inline",
            "reactive_ttft_s": reactive.resume_s,
        }

        _fields_2.update({"staged_minus_reactive_ttft_s": staged_s - reactive.resume_s})

        rows.append(_fields_2)

    return rows


def _project_constants(
    p: cost.Parameters,
    points: dict[str, cost.Parameters],
    table: routing_table.RoutingTable,
) -> list[dict[str, int | float | str | None]]:
    """Project the constants.

    Args:
        p: P used by this function.
        points: Points used by this function.
        table: Table passed to modeled rows.

    Returns:
        The rows.
    """
    x = table["x_eval_tokens"]
    ready_index = table["t_miss_grid_s"].index(0.0)
    rows = []

    for name, point in points.items():
        is_reference = point == p
        rc0, rc1 = cost.recompute_fit(point)

        gamma = (
            point.model.kv_bytes_per_token
            * point.eta_p
            * point.peak_flops_per_s
            / (2 * point.model.parameters * point.link_bytes_per_s)
        )

        for row in _modeled_rows(table):
            b = row["b"]
            baseline = cost.Resume(0, x, b, x)
            if is_reference:
                l_star = _reachable(row["l_star_tokens"][ready_index])
            else:
                (l_star,) = exact_thresholds(point, b, x, x, [0.0])

            _fields = {
                "model_hardware": name,
                "projection_scope": "Reference roofline" if is_reference else _EXTRAPOLATION_SCOPE,
                "b": b,
                "kappa_bytes_per_token": point.model.kv_bytes_per_token,
                "parameters": point.model.parameters,
                "gamma": gamma,
                "t_dec_s": cost.decode_s(point, baseline),
                "l_free_tokens": cost.free_tokens(point, baseline),
                "l_star_tokens": l_star,
            }

            _fields.update({"t_rc0_s_per_token": rc0, "t_rc1_s_per_token_per_context_token": rc1})

            rows.append(_fields)

    return rows


def _write_projections(
    reports: dict[str, Path],
    p: cost.Parameters,
    points: dict[str, cost.Parameters],
    table: routing_table.RoutingTable,
) -> None:
    """Write the projections.

    Args:
        reports: Reports used by this function.
        p: P whose budget tokens is read.
        points: Points passed to project constants.
        table: Table passed to modeled rows.
    """
    x = table["x_eval_tokens"]
    grid_s = table["t_miss_grid_s"]
    worked_indices = [
        grid_s.index(cost.prefix_work(p, x, handle_tokens, recompute_tokens).total_s)
        for handle_tokens, recompute_tokens in routing_table.WORKED_PREFIX_CASES
    ]

    decode, staging, worked = [], [], []
    for row in _modeled_rows(table):
        b = row["b"]
        long = cost.Resume(x, x, b, x)
        long_inline = cost.inline_cost(p, long)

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
                "stall_per_victim_s": long_inline.victim_s / b,
                "victim_delay_s": long_inline.victim_s,
                **ready_deltas,
            }
        )

        staging.extend(_project_staging(p, b, x))

        for (handle_tokens, recompute_tokens), index in zip(
            routing_table.WORKED_PREFIX_CASES, worked_indices, strict=True
        ):
            _value = {"b": b, "handle_tokens": handle_tokens, "recompute_tokens": recompute_tokens}

            _value.update({"t_miss_s": grid_s[index], "l_star_tokens": _reachable(row["l_star_tokens"][index])})

            _value.update({"calculation_scope": "Exact model exposure and crossing; not proxy routing"})

            _value.update({"c_w_x": row["c_w_x"], "c_w_rc": row["c_w_rc"]})

            _value.update({"p_min_pull": row["c_w_x"] / (1 + row["c_w_x"])})

            _value.update({"p_min_recompute": row["c_w_rc"] / (1 + row["c_w_rc"])})

            worked.append(_value)

    _group = (
        ("constants", _project_constants(p, points, table)),
        ("thresholds", worked),
        ("decode", decode),
        ("staging", staging),
    )

    for name, rows in _group:
        frame = pd.DataFrame(rows)

        if "l_star_tokens" in frame:
            # Keep token counts integral when an unreachable crossing leaves a blank.

            frame["l_star_tokens"] = frame["l_star_tokens"].astype("Int64")
        frame.to_csv(reports[name], index=False)

    reports["grid"].write_text(routing_table.table_yaml(table), encoding="utf-8", newline="\n")


def _publish_calibrated_table(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Publish the routing table stored in a calibration result.

    Args:
        parser: Parser that reports an unreadable or conflicting calibration path.
        args: Parsed options naming the calibration file, table path, and max load.
    """
    if args.tracelab is not None:
        parser.error("--calibration publishes the routing table only; omit --tracelab")

    try:
        validate_output_paths([spec.MODEL_SNAPSHOT, args.calibration], (args.thresholds,))

        result = json.loads(args.calibration.read_text(encoding="utf-8"))
        _, revision = spec.load_spec()

        table = routing_table.build_routing_table(
            calibrate.parameters_from(result),
            revision,
            params=result["label"],
            waste=calibrate.waste_from(result),
            max_load=args.max_load,
        )

    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    routing_table.publish_table(args.thresholds, table)


def _publish_trace_reports(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    out: Path,
    manifest: Path,
    reports: dict[str, Path],
    parameters: spec.Parameters,
    revision: str,
    table: routing_table.RoutingTable,
) -> None:
    """Render TraceLab reports into the output directory and publish them.

    Args:
        parser: Parser that reports an unreadable or empty trace.
        args: Parsed options naming the TraceLab input.
        out: Directory that receives the published reports.
        manifest: Destination of the provenance manifest.
        reports: Report names and their published destinations.
        parameters: Serving parameters used for the projections.
        revision: Model snapshot revision recorded in the manifest.
        table: Routing table published alongside the reports.
    """
    try:
        trace_sha256 = sha256_file(args.tracelab)
        trace = read_tracelab(args.tracelab, parameters.context_limit_tokens, include_windows=False)
    except (OSError, EOFError, ValueError, zlib.error) as exc:
        parser.error(f"could not read TraceLab input {args.tracelab}: {exc}")

    if not sum(trace.bucket_tokens):
        parser.error("TraceLab input contains no positive raw append counts")

    points = spec.comparison_points(parameters)
    with stage_outputs(out) as directory:
        staged = {name: directory / destination.name for name, destination in reports.items()}
        _render_heatmaps(staged, parameters, points, trace)
        _write_projections(staged, parameters, points, table)
        staged_manifest = directory / manifest.name

        provenance.write_manifest(
            staged_manifest,
            trace=args.tracelab,
            trace_sha256=trace_sha256,
            model_revision=revision,
            settings={"command": "thresholds", "params": table["params"]},
            reports=staged.values(),
        )

        out.mkdir(parents=True, exist_ok=True)
        routing_table.publish_table(args.thresholds, table)
        for name, destination in reports.items():
            publish_output(staged[name], destination)
        publish_output(staged_manifest, manifest)


def main() -> None:
    """Publish the spec routing file and generate reports if a trace is supplied."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tracelab", type=Path, help="Generate reports from TraceLab v0.0.1 sanitized JSONL or JSONL.gz"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/model"))
    parser.add_argument("--thresholds", type=Path, default=Path(__file__).with_name("thresholds.yaml"))

    parser.add_argument(
        "--calibration", type=Path, help="Publish the table from a calibrate.py result instead of the spec point"
    )

    parser.add_argument(
        "--max-load",
        type=int,
        default=routing_table.ROUTING_LOADS[-1],
        help="Largest decode batch row to publish with --calibration",
    )

    args = parser.parse_args()

    if args.calibration is None and args.max_load != routing_table.ROUTING_LOADS[-1]:
        parser.error("--max-load applies only with --calibration")

    if args.calibration is not None:
        _publish_calibrated_table(parser, args)
        return

    out = args.output_dir
    manifest = out / "thresholds_run.json"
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

    outputs = (*reports.values(), manifest) if reports else ()
    try:
        validate_output_paths(sources, (args.thresholds, *outputs))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    p, revision = spec.load_spec()
    table = routing_table.build_routing_table(p, revision)
    if args.tracelab is None:
        routing_table.publish_table(args.thresholds, table)
        return

    _publish_trace_reports(parser, args, out, manifest, reports, p, revision, table)


if __name__ == "__main__":
    main()
