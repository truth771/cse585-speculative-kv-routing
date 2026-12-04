"""Own the deterministic train/eval split and produce training-only history.

The manifest identifies every source session and records the planner provenance
and history digest. Only replayable training turns contribute to the history.
Use ``--eval-jsonl PATH`` to export the held-out sessions for the replayer.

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
    PlannerProvenance,
    ReplaySettings,
    add_replay_options,
    planner_provenance,
    replay_settings,
    replay_turns,
)
from common.util import sha256_file, write_jsonl
from proxy.category import BENCHMARKS
from proxy.predictor import HistoryHeader, HistoryRow, TurnWaitRow
from traces.schema import Session, load_sessions, write_sessions

DEFAULT_SPLIT_ROOT = Path("analysis/predictor")
HASH_RULE = 'int.from_bytes(sha256(session_id.encode()).digest()[:8], "big") % 2 (0=train, 1=eval)'


class Partition(TypedDict):
    """Identify both disjoint halves and the trace file they came from."""

    benchmark: str
    hash_rule: str
    source_sha256: str
    train: list[str]
    eval: list[str]


class Split(Partition):
    """Bind the training history to the partition and planner inputs."""

    planner: PlannerProvenance
    history_sha256: str


def is_training_session(session_id: str) -> bool:
    """Return whether the trace ID hashes into the training half."""
    digest = hashlib.sha256(session_id.encode()).digest()
    return int.from_bytes(digest[:8], "big") % 2 == 0


def partition_sessions(trace_path: Path, benchmark: str) -> tuple[Partition, list[Session]]:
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
    *,
    eval_jsonl: Path | None = None,
) -> Split:
    """Write the manifest and training history without planning evaluation turns.

    Args:
        trace_path: Converted session JSONL for one benchmark.
        benchmark: Supported workload slug.
        output_dir: Directory for ``split.json`` and ``history.jsonl``.
        settings: Planner settings used to determine replayable turns and waits.
        eval_jsonl: Optional output for the full held-out sessions in source order.

    Returns:
        The manifest with the partition, planner provenance, and history digest.

    Raises:
        ValueError: If trace data or replay settings are invalid.
    """
    partition, sessions = partition_sessions(trace_path, benchmark)
    history_file = output_dir / "history.jsonl"
    split_file = output_dir / "split.json"

    protected = [trace_path, settings.latency_model, history_file, split_file]
    if settings.filler_corpus is not None:
        protected.append(settings.filler_corpus)
    if eval_jsonl is not None and any(
        eval_jsonl.resolve() == path.resolve() or (eval_jsonl.exists() and path.exists() and eval_jsonl.samefile(path))
        for path in protected
    ):
        raise ValueError("--eval-jsonl must not overwrite the source trace, a planner resource, or a split artifact")

    planner = planner_provenance(sessions, settings)
    train_ids = set(partition["train"])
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
        "source_sha256": partition["source_sha256"],
        "train_session_ids": partition["train"],
        "non_tool_turn_waits": non_tool_waits,
    }
    write_jsonl(history_file, [dict(header), *(dict(row) for row in rows)])

    if eval_jsonl is not None:
        eval_ids = set(partition["eval"])
        write_sessions(eval_jsonl, (s for s in sessions if s.session_id in eval_ids))

    split: Split = {**partition, "planner": planner, "history_sha256": sha256_file(history_file)}
    split_file.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    return split


def main(argv: list[str] | None = None) -> int:
    """Run the split command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    parser.add_argument("--output-dir", type=Path, help="Defaults to analysis/predictor/<benchmark>.")
    parser.add_argument("--eval-jsonl", type=Path, help="Write held-out sessions in source order for the replayer.")
    add_replay_options(parser)
    args = parser.parse_args(argv)
    output_dir = args.output_dir or DEFAULT_SPLIT_ROOT / args.benchmark
    try:
        write_split(args.traces, args.benchmark, output_dir, replay_settings(args), eval_jsonl=args.eval_jsonl)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
