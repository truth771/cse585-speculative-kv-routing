"""Report representative tool outputs and decide when to expand capture.

Only turns kept by the replay planner count toward the long-output gate.
The JSON report also retains whole-trace distributions and lost long outputs.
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
TARGET_SESSIONS = 40
TARGET_OUTPUTS = 30


def _cdf(path: Path, distributions: dict[str, list[float]], xlabel: str) -> None:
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


def report(run_dir: Path, benchmark: str, plans: list[SessionPlan]) -> dict[str, Any]:
    """Write benchmark coverage using the kept turn prefix of each session.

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
    lengths: dict[str, list[float]] = defaultdict(list)
    contributing: dict[int, set[str]] = {threshold: set() for threshold in (512, 2048, 8192)}
    reached: Counter[int] = Counter()
    waits: list[float] = []
    tool_latencies: list[float] = []
    long_outputs = dropped_long_outputs = 0
    for session in sessions:
        kept_long = 0
        for turn in session.turns:
            if turn.wait_s is not None:
                waits.append(turn.wait_s)
            for obs in turn.observations:
                if obs.kind != "tool":
                    continue
                length = obs.output_len_tokens
                lengths[obs.name].append(length)
                tool_latencies.append(obs.latency_s)
                for threshold in contributing:
                    if length >= threshold:
                        reached[threshold] += 1
                        contributing[threshold].add(session.session_id)
                if length >= LONG_OUTPUT_TOKENS and session.session_id in kept_turns:
                    if turn.turn_idx < kept_turns[session.session_id]:
                        kept_long += 1
                    else:
                        dropped_long_outputs += 1
        long_outputs += min(5, kept_long)

    replayable_sessions = sum(len(plan.turns) >= 3 for plan in plans)
    result = stats(str(path), max_model_len=40960) | {
        "replayable_sessions": replayable_sessions,
        "long_outputs": long_outputs,
        "dropped_long_outputs": dropped_long_outputs,
        "expand": replayable_sessions < TARGET_SESSIONS or long_outputs < TARGET_OUTPUTS,
        "thresholds": {
            str(threshold): {"outputs": reached[threshold], "sessions": len(ids)}
            for threshold, ids in contributing.items()
        },
        "terminations": dict(Counter(session.meta["termination"] for session in sessions)),
        "n_format_error_turns": sum(session.meta["n_format_error_turns"] for session in sessions),
        "n_length_finishes": sum(session.meta["n_length_finishes"] for session in sessions),
        "per_session": [
            {
                "session_id": plan.session_id,
                "turns": len(plan.turns),
                "final_context_tokens": plan.total_tokens,
                "context_drift_tokens": plan.meta["context_drift"]["total"],
            }
            for plan in plans
        ],
    }
    target = run_dir / "coverage" / benchmark
    target.mkdir(parents=True, exist_ok=True)
    top = sorted(lengths, key=lambda name: (-len(lengths[name]), name))[:15]
    other = [length for name, values in lengths.items() if name not in top for length in values]
    _cdf(target / "tool_output_tokens.png", {name: lengths[name] for name in top} | {"other": other}, "Output tokens")
    _cdf(target / "latencies_s.png", {"Tool latency": tool_latencies, "Between-turn wait": waits}, "Seconds")
    write_json(target.with_suffix(".json"), result)
    return result
