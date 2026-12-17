"""Measure benchmark coverage and decide when the runner should expand capture.

The runner supplies the accepted plans for the converted candidates. The
expansion gate counts only outputs in kept turns, while the diagnostic
distributions include all converted candidates, including rejected sessions.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from capture.ledger import write_json
from replayer.session import SessionPlan
from traces.schema import load_sessions
from traces.stats import stats

LONG_OUTPUT_TOKENS = 2048
MIN_SESSION_TURNS = 3
MAX_LONG_OUTPUTS_PER_SESSION = 5
TARGET_SESSIONS = 40
TARGET_OUTPUTS = 30


def _cdf(path: Path, distributions: dict[str, list[float]], xlabel: str) -> None:
    """Cdf.

    Args:
        path: Path.
        distributions: Distributions.
        xlabel: Xlabel.
    """
    figure = Figure(figsize=(8, 5), layout="constrained")
    axes = figure.subplots()
    for name, values in distributions.items():
        if values:
            axes.step(sorted(values), np.arange(1, len(values) + 1) / len(values), where="post", label=name)
    axes.set(xlabel=xlabel, ylabel="Cumulative fraction", ylim=(0, 1.02))
    handles, labels = axes.get_legend_handles_labels()

    if handles:
        axes.legend(handles, labels, fontsize="small")
    figure.savefig(path)


def _write_plots(
    target: Path,
    output_tokens_by_command: dict[str, list[float]],
    tool_latencies_s: list[float],
    waits_s: list[float],
) -> None:
    """Write plots.

    Args:
        target: Target.
        output_tokens_by_command: Output tokens by command.
        tool_latencies_s: Tool latencies s.
        waits_s: Waits s.
    """
    top = sorted(output_tokens_by_command, key=lambda name: (-len(output_tokens_by_command[name]), name))[:15]
    other = [tokens for name, values in output_tokens_by_command.items() if name not in top for tokens in values]
    _cdf(
        target / "tool_output_tokens.png",
        {name: output_tokens_by_command[name] for name in top} | {"other": other},
        "Output tokens",
    )

    _cdf(target / "latencies_s.png", {"Tool latency": tool_latencies_s, "Between-turn wait": waits_s}, "Seconds")


def _describe_tool(
    session_id: str,
    name: str | None,
    tokens: int,
    latency_s: float | None,
    output_tokens_by_command: dict[str, list[float]],
    tool_latencies_s: list[float],
    contributing: dict[int, set[str]],
    reached: Counter[int],
) -> None:
    """Record one tool observation in the coverage tallies.

    Args:
        session_id: Session id.
        name: Name.
        tokens: Tokens.
        latency_s: Latency s.
        output_tokens_by_command: Output tokens by command.
        tool_latencies_s: Tool latencies s.
        contributing: Contributing.
        reached: Reached.
    """
    output_tokens_by_command[name or "?"].append(tokens)
    if latency_s is not None:
        tool_latencies_s.append(latency_s)
    for threshold, ids in contributing.items():
        if tokens >= threshold:
            reached[threshold] += 1
            ids.add(session_id)


def report(run_dir: Path, benchmark: str, plans: list[SessionPlan]) -> dict[str, Any]:
    """Write coverage JSON and plots for a benchmark.

    Use the kept turn prefix of each accepted plan for the expansion gate.
    Count long outputs in the discarded suffix separately from gate totals.

    Args:
        run_dir: Run directory containing the converted benchmark file.
        benchmark: Benchmark label used in the output paths.
        plans: Accepted replay plans for this exact converted file.

    Returns:
        All report fields, including the numbers used to decide expansion.
    """
    path = run_dir / "converted" / f"{benchmark}.jsonl"
    sessions = load_sessions(path)
    kept_turns = {plan.session_id: len(plan.turns) for plan in plans}
    output_tokens_by_command: dict[str, list[float]] = defaultdict(list)
    contributing: dict[int, set[str]] = {threshold: set() for threshold in (512, 2048, 8192)}
    reached: Counter[int] = Counter()
    waits_s: list[float] = []
    tool_latencies_s: list[float] = []

    long_outputs = dropped_long_outputs = 0
    for session in sessions:
        kept_prefix = kept_turns.get(session.session_id)

        kept_long = 0

        for turn in session.turns:
            if turn.wait_s is not None:
                waits_s.append(turn.wait_s)

            for obs in turn.observations:
                if obs.kind != "tool":
                    continue

                output_tokens = obs.output_len_tokens

                _describe_tool(
                    session.session_id,
                    obs.name,
                    output_tokens,
                    obs.latency_s,
                    output_tokens_by_command,
                    tool_latencies_s,
                    contributing,
                    reached,
                )

                if output_tokens >= LONG_OUTPUT_TOKENS and kept_prefix is not None:
                    if turn.turn_idx < kept_prefix:
                        kept_long += 1
                    else:
                        dropped_long_outputs += 1

        trailing = session.meta.get("trailing_observation")

        if trailing:
            observed = (
                session.session_id,
                trailing["name"],
                trailing["output_len_tokens"],
                trailing["latency_s"],
            )

            _describe_tool(*observed, output_tokens_by_command, tool_latencies_s, contributing, reached)
        long_outputs += min(MAX_LONG_OUTPUTS_PER_SESSION, kept_long)

    replayable_sessions = sum(len(plan.turns) >= MIN_SESSION_TURNS for plan in plans)
    result = stats(str(path), max_model_len=40960) | {
        "replayable_sessions": replayable_sessions,
        "long_outputs": long_outputs,
        "dropped_long_outputs": dropped_long_outputs,
        "expand": replayable_sessions < TARGET_SESSIONS or long_outputs < TARGET_OUTPUTS,
    }

    result["thresholds"] = {
        str(threshold): {"outputs": reached[threshold], "sessions": len(ids)} for threshold, ids in contributing.items()
    }
    result["terminations"] = dict(Counter(session.meta["termination"] for session in sessions))
    result["n_format_error_turns"] = sum(session.meta["n_format_error_turns"] for session in sessions)
    result["n_length_finishes"] = sum(session.meta["n_length_finishes"] for session in sessions)

    result["per_session"] = [
        {
            "session_id": plan.session_id,
            "turns": len(plan.turns),
            "final_context_tokens": plan.total_tokens,
            "context_drift_tokens": plan.meta["context_drift"]["total"],
        }
        for plan in plans
    ]

    target = run_dir / "coverage" / benchmark
    target.mkdir(parents=True, exist_ok=True)
    _write_plots(target, output_tokens_by_command, tool_latencies_s, waits_s)
    write_json(target.with_suffix(".json"), result)
    return result
