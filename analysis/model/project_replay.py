r"""Replay project traces through the cost model from an exported turn file.

Export planned turn lengths where the traces and the trace tokenizer live,
then replay the exported file anywhere:

    uv run python -m analysis.model.project_replay export EVAL.jsonl --out turns.json
    uv run python -m analysis.model.project_replay run turns.json --out replay.csv \
        --params a100_calibration.json --b 4 16 --wait-scale 1 4 \
        --prediction-s 0.05 --link-gbps 25

``export`` writes one row per held-out session: ``session_id``, ``benchmark``,
``initial_tokens``, ``final_max_tokens``, ``truncated`` and ``turns``. Each
turn has ``turn_idx``, ``output_tokens`` (its generation budget),
``append_tokens``, ``wait_s`` and ``tools`` (category keys).

``run`` replays each benchmark's sessions as one window per session and
writes one CSV row per setup, benchmark, wait scale, active-victim count and
policy. Without ``--params`` the setups are the uncalibrated spec points.
With ``--params`` they are the calibrated point plus one variant per
``--link-gbps`` value. The policies in ``HANDLE_POLICIES`` also run with
inline handles and appear with a ``+handles`` suffix.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from dataclasses import replace
from math import isfinite
from pathlib import Path
from typing import Any

import pandas as pd

from analysis.model import calibrate, cost, gap, spec
from analysis.model.tracelab import ReplayWindow, ToolResume

EXPORT_MAX_MODEL_LEN = 40960
WINDOW_START_S = 1_000_000.0
HANDLE_POLICIES = ("reactive", "predictive", "stage_always", "oracle")

SUMMARY_COLUMNS = (
    "cost_s",
    "resume_s",
    "victim_s",
    "long",
    "offload_frac",
    "staged_used",
    "n_sessions",
    "long_missing_ms",
)

KEY_COLUMNS = ("setup", "benchmark", "wait_scale", "b", "policy")


def export_turns(eval_paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Plan held-out sessions and return their token counts per turn.

    Sessions use the trace tokenizer, the default planner settings with a
    ``EXPORT_MAX_MODEL_LEN`` context, no margin and no filler corpus. Sessions
    that cannot fit are skipped. This needs the tokenizer files.

    Args:
        eval_paths: JSONL trace files, each with one shared tokenizer.

    Returns:
        One row per planned session, in the schema of the module docstring.

    """
    from analysis import _predictor_traces as traces
    from proxy import category
    from replayer import session, tokens
    from traces import schema

    settings = replace(
        traces.DEFAULT_REPLAY_SETTINGS,
        max_model_len=EXPORT_MAX_MODEL_LEN,
        margin_tokens=0,
        filler_corpus=None,
        filler_seed=0,
    )
    rows = []

    for path in eval_paths:
        sessions = schema.load_sessions(path)
        identity = traces._trace_tokenizer(sessions)
        if identity is None:
            continue

        tokenizer = tokens.ChatTokenizer(
            identity["name"],
            settings.filler_corpus,
            settings.filler_seed,
            revision=identity["revision"],
            chat_template_kwargs=identity["chat_template_kwargs"],
        )

        for trace_session in sessions:
            try:
                plan = session.plan_session(trace_session, tokenizer, settings.max_model_len, settings.margin_tokens)
            except session.DroppedSession:
                continue

            _fields = {
                "session_id": trace_session.session_id,
                "benchmark": category.source_benchmark(trace_session.source),
                "initial_tokens": len(plan.initial_ids),
                "final_max_tokens": plan.final_max_tokens,
                "truncated": plan.truncated,
            }

            _fields.update(
                {
                    "turns": [
                        {
                            "turn_idx": turn.turn_idx,
                            "output_tokens": turn.max_tokens,
                            "append_tokens": len(turn.segment_ids),
                            "wait_s": turn.wait_s,
                            "tools": [
                                category.category_key(trace_session.source, call) or call.get("name") or "tool"
                                for call in turn.tool_calls
                            ],
                        }
                        for turn in plan.turns
                    ]
                }
            )

            rows.append(_fields)

    return rows


def windows(
    sessions: Iterable[dict[str, Any]],
    benchmark: str,
    wait_scale: float = 1.0,
    spacing_s: float = 120.0,
) -> tuple[ReplayWindow, ...]:
    """Build one replay window per exported session of a benchmark.

    The first prefix is the initial prompt plus the first turn's output. Each
    resume's output is the next turn's output, or ``final_max_tokens`` for the
    last turn, and prefixes are contiguous. Sessions without turns are
    skipped. Window ``i`` starts ``i * spacing_s`` after ``WINDOW_START_S`` so
    sessions do not overlap in time.

    Args:
        sessions: Rows produced by ``export_turns``.
        benchmark: Benchmark to select.
        wait_scale: Positive factor applied to every wait.
        spacing_s: Nonnegative start-time gap between consecutive windows.

    Returns:
        Windows in input order, which is also their source order.

    Raises:
        ValueError: If a selected row is malformed or a scale is invalid.
    """
    if not (isfinite(wait_scale) and wait_scale > 0):
        raise ValueError("wait_scale must be positive and finite")
    if not (isfinite(spacing_s) and spacing_s >= 0):
        raise ValueError("spacing_s must be nonnegative and finite")

    out = []
    for i, row in enumerate(s for s in sessions if s["benchmark"] == benchmark):
        try:
            turns = row["turns"]
            if not turns:
                continue

            prefix = row["initial_tokens"] + turns[0]["output_tokens"]
            resumes = []
            for k, turn in enumerate(turns):
                output = turns[k + 1]["output_tokens"] if k + 1 < len(turns) else row["final_max_tokens"]

                resumes.append(
                    ToolResume(
                        prefix,
                        turn["append_tokens"],
                        output,
                        turn["wait_s"] * wait_scale,
                        tuple(turn["tools"]) or ("tool",),
                    )
                )

                prefix += turn["append_tokens"] + output
        except (KeyError, TypeError) as error:
            raise ValueError(f"malformed session row {row.get('session_id', i)!r}: {error!r}") from error

        out.append(ReplayWindow(benchmark, WINDOW_START_S + i * spacing_s, tuple(resumes), source_order=i))
    return tuple(out)


def replay_policies(
    p: cost.Parameters,
    windows: tuple[ReplayWindow, ...],
    b: int,
    policies: Sequence[str] = gap.POLICIES,
    *,
    prediction_s: float = 0.0,
    handle_variants: Sequence[str] = HANDLE_POLICIES,
    waste: spec.WasteAssumptions = spec.SPEC_WASTE,
) -> list[dict[str, Any]]:
    """Replay windows under each policy and summarize each run in one row.

    Args:
        p: Serving point, as for ``gap.replay``.
        windows: Windows to replay.
        b: Number of active decode victims.
        policies: Policies to run without handles.
        prediction_s: Launch delay of predicted warm-ups, in seconds.
        handle_variants: Policies to also run with ``inline_handles``. Their
            rows are named ``<policy>+handles``.
        waste: Load assumptions that price wasted staging.

    Returns:
        One row per run with the ``policy`` name and ``SUMMARY_COLUMNS``.
    """
    runs = [(name, False) for name in policies] + [(name, True) for name in handle_variants]
    rows = []
    for name, handles in runs:
        df = gap.replay(p, windows, b, name, prediction_s=prediction_s, inline_handles=handles, waste=waste)
        long = df[df["long"]]

        rows.append(
            {
                "policy": name + ("+handles" if handles else ""),
                "cost_s": df["cost_s"].sum(),
                "resume_s": df["resume_s"].sum(),
                "victim_s": df["victim_s"].sum(),
                "long": int(df["long"].sum()),
                "offload_frac": df["offload"].mean(),
                "staged_used": int(df["staged_used"].sum()),
                "n_sessions": df["window"].nunique(),
                "long_missing_ms": 1000 * long["missing_s"].mean() if len(long) else 0.0,
            }
        )

    return rows


Setup = tuple[cost.Parameters, spec.WasteAssumptions]


def setups(params_path: Path | None, link_gbps: Sequence[float]) -> dict[str, Setup]:
    """Return the named serving points to replay, each with its staging-waste assumptions.

    Args:
        params_path: Calibration JSON, or ``None`` for the spec comparison points.
        link_gbps: With a calibration, extra variants with this link rate in GB/s.

    Returns:
        The points.
    """
    if params_path is None:
        return {name: (p, spec.SPEC_WASTE) for name, p in spec.comparison_points(spec.spec_parameters()).items()}

    result = json.loads(params_path.read_text())
    calibrated, waste = calibrate.parameters_from(result), calibrate.waste_from(result)
    points = {"calibrated": (calibrated, waste)}
    for gbps in link_gbps:
        points[f"calibrated, link {gbps:g} GB/s"] = (replace(calibrated, link_bytes_per_s=gbps * 1e9), waste)
    return points


def run(
    sessions: list[dict[str, Any]],
    points: dict[str, Setup],
    wait_scales: Sequence[float],
    victims: Sequence[int],
    prediction_s: float,
) -> pd.DataFrame:
    """Replay every setup, benchmark, wait scale and victim count.

    Args:
        sessions: Sessions passed to windows.
        points: Points used by this function.
        wait_scales: Wait scales walked one scale at a time.
        victims: Victims walked one b at a time.
        prediction_s: Prediction s passed to replay policies.

    Returns:
        The run.
    """
    benchmarks = list(dict.fromkeys(s["benchmark"] for s in sessions))
    rows = []
    for setup, (p, waste) in points.items():
        for benchmark in benchmarks:
            for scale in wait_scales:
                benchmark_windows = windows(sessions, benchmark, scale)
                if not benchmark_windows:
                    continue

                for b in victims:
                    key = {"setup": setup, "benchmark": benchmark, "wait_scale": scale, "b": b}
                    for row in replay_policies(p, benchmark_windows, b, prediction_s=prediction_s, waste=waste):
                        rows.append({**key, **row})
    return pd.DataFrame(rows, columns=[*KEY_COLUMNS, *SUMMARY_COLUMNS])


def _parser() -> argparse.ArgumentParser:
    """Compute the parser.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    export = commands.add_parser("export", help="plan held-out sessions and write turn lengths")
    export.add_argument("eval_paths", nargs="+", type=Path, metavar="EVAL.jsonl")
    export.add_argument("--out", type=Path, required=True)

    replay = commands.add_parser("run", help="replay an exported turn file")
    replay.add_argument("turns", type=Path, metavar="TURNS.json")
    replay.add_argument("--out", type=Path, required=True)
    replay.add_argument("--params", type=Path, help="calibration JSON; default is the spec points")
    replay.add_argument("--wait-scale", type=float, nargs="+", default=[1.0])
    replay.add_argument("--b", type=int, nargs="+", default=[4, 16])

    replay.add_argument("--prediction-s", type=float, default=0.0)
    replay.add_argument("--link-gbps", type=float, nargs="*", default=[], help="link variants of --params")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run the ``export`` or ``run`` subcommand.

    Args:
        argv: Command-line arguments passed to parse arguments.
    """
    args = _parser().parse_args(argv)
    if args.command == "export":
        rows = export_turns(args.eval_paths)
        args.out.write_text(json.dumps(rows))
        print(f"{len(rows)} sessions, {sum(len(r['turns']) for r in rows)} turns")
        return

    sessions = json.loads(args.turns.read_text())
    points = setups(args.params, args.link_gbps)
    table = run(sessions, points, args.wait_scale, args.b, args.prediction_s)
    table.to_csv(args.out, index=False)
    print(f"{len(table)} rows written to {args.out}")


if __name__ == "__main__":
    main()
