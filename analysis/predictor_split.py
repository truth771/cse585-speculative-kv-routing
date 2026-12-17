"""Own the deterministic train/eval split and produce training-only history.

The manifest identifies every source session and binds the planner inputs,
training history, and optional held-out export by digest. Only replayable
training turns contribute to the history.

``uv run python -m analysis.predictor_split TRACES.jsonl --benchmark swebench-verified [--train-percent 25]``
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
from pathlib import Path
from typing import NotRequired, TypedDict

from common import config, util
from proxy import category, predictor
from proxy.predictors import turns
from proxy.predictors.base import LabeledTurn
from traces import schema

DEFAULT_SPLIT_ROOT = Path("analysis/predictor")
DEFAULT_TRAIN_PERCENT = 25
HASH_RULE = 'int.from_bytes(sha256(session_id.encode()).digest()[:8], "big") % 100 < train_percent (train, else eval)'


@functools.lru_cache(maxsize=1)
def live_settings() -> turns.PlannerSettings:
    """Return the planner settings from ``deploy/config.yaml`` (loaded lazily)."""
    cfg = config.load_config()
    replay_cfg = cfg["replay"]
    return turns.PlannerSettings(
        max_model_len=cfg["model"]["max_model_len"],
        margin_tokens=replay_cfg["margin_tokens"],
        filler_corpus=config.resolve_path(replay_cfg["filler_corpus"]),
        filler_seed=replay_cfg["filler_seed"],
    )


class Partition(TypedDict):
    """Identify both disjoint halves and the trace file they came from."""

    benchmark: str
    hash_rule: str
    train_percent: int
    source_sha256: str
    train: list[str]
    eval: list[str]


class Split(Partition):
    """Bind the training history and optional eval export to the partition."""

    planner: turns.PlannerProvenance
    history_sha256: str
    eval_sha256: NotRequired[str]


def is_training_session(session_id: str, train_percent: int = DEFAULT_TRAIN_PERCENT) -> bool:
    """Return whether the trace ID hashes into the training split.

    Args:
        session_id: Session identifier whose encode is read.
        train_percent: Train percent as a number.

    Returns:
        Whether the value is less than train percent.

    Raises:
        ValueError: If ``train_percent`` is not an integer from 1 to 99.
    """
    if type(train_percent) is not int or not 1 <= train_percent <= 99:
        raise ValueError("train_percent must be an integer from 1 to 99")
    digest = hashlib.sha256(session_id.encode()).digest()
    return int.from_bytes(digest[:8], "big") % 100 < train_percent


def partition_sessions(
    trace_path: Path, benchmark: str, train_percent: int = DEFAULT_TRAIN_PERCENT
) -> tuple[Partition, list[schema.Session]]:
    """Partition a workload's sessions without changing their source order.

    Args:
        trace_path: Converted session JSONL for one workload.
        benchmark: Supported workload slug. Known source slugs and any explicit
            benchmark metadata must agree with it.
        train_percent: Share of sessions, in percent, that hash into training.

    Returns:
        The partition with sorted IDs in each half, and sessions in trace order.

    Raises:
        ValueError: If trace data, session IDs, or workload labels are invalid.
    """
    if benchmark not in category.BENCHMARKS:
        raise ValueError(f"unknown benchmark {benchmark!r}")

    sessions = schema.load_sessions(trace_path)
    for session in sessions:
        source_benchmark = category.source_benchmark(session.source)
        declared_benchmark = session.meta.get("benchmark")
        if (source_benchmark in category.BENCHMARKS and source_benchmark != benchmark) or (
            declared_benchmark is not None and declared_benchmark != benchmark
        ):
            raise ValueError(f"{trace_path}: session {session.session_id!r} does not belong to {benchmark}")

    ids = sorted(session.session_id for session in sessions)
    if len(set(ids)) != len(ids) or "" in ids:
        raise ValueError(f"{trace_path}: session IDs must be unique and nonempty")

    train, evaluation = [], []
    for session_id in ids:
        (train if is_training_session(session_id, train_percent) else evaluation).append(session_id)

    return {
        "benchmark": benchmark,
        "hash_rule": HASH_RULE,
        "train_percent": train_percent,
        "source_sha256": util.sha256_file(trace_path),
        "train": train,
        "eval": evaluation,
    }, sessions


def _history_row(turn: LabeledTurn) -> predictor.HistoryRow:
    """Convert one planned labeled turn into a history JSONL row."""
    if turn.wait_s is None:
        raise ValueError("planned training turn is missing wait_s")
    return {
        "session_id": turn.features.session_id,
        "turn_idx": turn.features.turn_idx,
        "wait_s": turn.wait_s,
        "append_tokens": turn.append_tokens,
        "categories": list(turn.features.categories),
    }


def write_split(
    trace_path: Path,
    benchmark: str,
    output_dir: Path,
    settings: turns.PlannerSettings | None = None,
    *,
    eval_jsonl: Path | None = None,
    train_percent: int = DEFAULT_TRAIN_PERCENT,
) -> Split:
    """Write the manifest and training history without planning evaluation turns.

    The manifest is written after the history and any requested export.

    Args:
        trace_path: Converted session JSONL for one benchmark.
        benchmark: Supported workload slug.
        output_dir: Directory for ``split.json`` and ``history.jsonl``.
        settings: Planner settings used to determine replayable turns and waits.
            Defaults to :func:`live_settings`.
        eval_jsonl: Optional output for the full held-out sessions in source order.
        train_percent: Share of sessions, in percent, that hash into training.

    Returns:
        The manifest with the partition, planner provenance, and output digests.

    """
    resolved_settings = live_settings() if settings is None else settings
    history_file = output_dir / "history.jsonl"
    split_file = output_dir / "split.json"

    partition, sessions = partition_sessions(trace_path, benchmark, train_percent)
    planner = turns.planner_provenance(sessions, resolved_settings)

    train_ids = set(partition["train"])
    train_sessions = [session for session in sessions if session.session_id in train_ids]
    rows = [
        _history_row(turn) for record in turns.plan_sessions(train_sessions, resolved_settings) for turn in record.turns
    ]
    header: predictor.HistoryHeader = {
        "benchmark": benchmark,
        "source_sha256": partition["source_sha256"],
        "train_session_ids": partition["train"],
    }

    if eval_jsonl is not None:
        eval_ids = set(partition["eval"])
        schema.write_sessions(eval_jsonl, (session for session in sessions if session.session_id in eval_ids))

    util.write_jsonl(history_file, [dict(header), *(dict(row) for row in rows)])
    split: Split = {**partition, "planner": planner, "history_sha256": util.sha256_file(history_file)}
    if eval_jsonl is not None:
        split["eval_sha256"] = util.sha256_file(eval_jsonl)

    split_file.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    return split


def add_planner_options(parser: argparse.ArgumentParser) -> None:
    """Add planner settings flags defaulting to :func:`live_settings`.

    Args:
        parser: Parser that receives ``--max-model-len``, ``--margin-tokens``,
            ``--filler-corpus`` and ``--filler-seed``.
    """
    defaults = live_settings()
    parser.add_argument("--max-model-len", type=int, default=defaults.max_model_len)
    parser.add_argument("--margin-tokens", type=int, default=defaults.margin_tokens)
    parser.add_argument("--filler-corpus", type=Path, default=defaults.filler_corpus)
    parser.add_argument("--filler-seed", type=int, default=defaults.filler_seed)


def planner_settings(args: argparse.Namespace) -> turns.PlannerSettings:
    """Build planner settings from arguments parsed with ``add_planner_options``.

    Args:
        args: Parsed command-line arguments.

    Returns:
        The settings.

    Raises:
        ValueError: If the context limit or margin is invalid.
    """
    return turns.PlannerSettings(args.max_model_len, args.margin_tokens, args.filler_corpus, args.filler_seed)


def main(argv: list[str] | None = None) -> int:
    """Run the split command.

    Args:
        argv: Command-line arguments passed to parse arguments.

    Returns:
        Zero.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("--benchmark", choices=category.BENCHMARKS, required=True)
    parser.add_argument("--output-dir", type=Path, help="Defaults to analysis/predictor/<benchmark>.")
    parser.add_argument("--eval-jsonl", type=Path, help="Write held-out sessions in source order for the replayer.")

    parser.add_argument(
        "--train-percent", type=int, default=DEFAULT_TRAIN_PERCENT, help="Share of sessions in the training split."
    )

    add_planner_options(parser)
    args = parser.parse_args(argv)
    output_dir = args.output_dir or DEFAULT_SPLIT_ROOT / args.benchmark

    try:
        settings = planner_settings(args)

        write_split(
            args.traces,
            args.benchmark,
            output_dir,
            settings,
            eval_jsonl=args.eval_jsonl,
            train_percent=args.train_percent,
        )

    except (OSError, ValueError) as error:
        parser.error(str(error))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
