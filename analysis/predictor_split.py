"""Own the deterministic train/eval split and produce training-only history.

The manifest identifies every source session. Only replayable training turns
contribute to the history.

``uv run python -m analysis.predictor_split TRACES.jsonl --benchmark swebench-verified``
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import TypedDict

from analysis._predictor_traces import (
    DEFAULT_REPLAY_SETTINGS,
    ReplaySettings,
    add_replay_options,
    replay_settings,
    replay_turns,
)
from common.util import sha256_file, write_jsonl
from proxy.category import BENCHMARKS
from proxy.predictor import HistoryHeader, HistoryRow, TurnWaitRow
from traces.schema import Session, load_sessions

DEFAULT_SPLIT_ROOT = Path("analysis/predictor")
HASH_RULE = 'int.from_bytes(sha256(session_id.encode()).digest()[:8], "big") % 2 (0=train, 1=eval)'


class Split(TypedDict):
    """Identify both disjoint halves and the trace file they came from."""

    benchmark: str
    hash_rule: str
    source_sha256: str
    train: list[str]
    eval: list[str]


def is_training_session(session_id: str) -> bool:
    """Return whether the trace ID hashes into the training half."""
    digest = hashlib.sha256(session_id.encode()).digest()
    return int.from_bytes(digest[:8], "big") % 2 == 0


def partition_sessions(trace_path: Path, benchmark: str) -> tuple[Split, list[Session]]:
    """Validate a benchmark's traces and return its manifest and trace-order sessions."""
    if benchmark not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {benchmark!r}")
    sessions = load_sessions(trace_path)
    for session in sessions:
        source_benchmark = session.source.partition("/")[0]
        declared_benchmark = session.meta.get("benchmark")
        if (source_benchmark in BENCHMARKS and source_benchmark != benchmark) or (
            declared_benchmark is not None and declared_benchmark != benchmark
        ):
            raise ValueError(f"{trace_path}: session {session.session_id!r} does not belong to {benchmark}")
    ids = sorted(session.session_id for session in sessions)
    if len(set(ids)) != len(ids) or "" in ids:
        raise ValueError(f"{trace_path}: session IDs must be unique and nonempty")
    train, evaluation = [], []
    for session_id in ids:
        (train if is_training_session(session_id) else evaluation).append(session_id)
    return {
        "benchmark": benchmark,
        "hash_rule": HASH_RULE,
        "source_sha256": sha256_file(trace_path),
        "train": train,
        "eval": evaluation,
    }, sessions


def write_split(
    trace_path: Path,
    benchmark: str,
    output_dir: Path,
    settings: ReplaySettings = DEFAULT_REPLAY_SETTINGS,
) -> Split:
    """Write the manifest and training history without planning evaluation turns.

    Args:
        trace_path: Converted session JSONL for one benchmark.
        benchmark: Supported workload slug.
        output_dir: Directory for ``split.json`` and ``history.jsonl``.
        settings: Planner settings used to determine replayable turns and waits.

    Returns:
        The manifest with the source digest and both disjoint lists of session IDs.

    Raises:
        ValueError: If trace data or replay settings are invalid.
    """
    split, sessions = partition_sessions(trace_path, benchmark)
    train_ids = set(split["train"])
    non_tool_waits: list[TurnWaitRow] = []
    rows: list[HistoryRow] = []
    for turn in replay_turns(benchmark, [s for s in sessions if s.session_id in train_ids], settings):
        wait: TurnWaitRow = {"session_id": turn.session_id, "turn_idx": turn.turn_idx, "wait_s": turn.wait_s}
        tools = [
            (category, length)
            for category, length in zip(turn.categories, turn.lengths, strict=True)
            if category is not None
        ]
        if not tools:
            non_tool_waits.append(wait)
        for category, length in tools:
            rows.append(
                {
                    **wait,
                    "category": category,
                    "output_len_tokens": length,
                    "observation_count": len(turn.categories),
                }
            )

    header: HistoryHeader = {
        "benchmark": benchmark,
        "source_sha256": split["source_sha256"],
        "train_session_ids": split["train"],
        "non_tool_turn_waits": non_tool_waits,
    }
    write_jsonl(output_dir / "history.jsonl", [dict(header), *(dict(row) for row in rows)])
    (output_dir / "split.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    return split


def main(argv: list[str] | None = None) -> int:
    """Run the split command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--output-dir", type=Path, help="Defaults to analysis/predictor/<benchmark>.")
    add_replay_options(parser)
    args = parser.parse_args(argv)
    output_dir = args.output_dir or DEFAULT_SPLIT_ROOT / args.benchmark
    write_split(args.traces, args.benchmark, output_dir, replay_settings(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
