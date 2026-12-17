"""Pretraining data loader and CLI for generating proxy predictor checkpoints."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from common.util import read_jsonl
from proxy.category import category_key, source_benchmark
from proxy.predictor import TurnContext, validate_history_file, validate_wait
from proxy.predictors import PREDICTORS, make_predictor
from proxy.predictors.base import LabeledTurn, validate_offline_turn
from replayer import session as replay_session
from replayer import tokens as replay_tokens
from traces.schema import load_sessions

__all__ = [
    "load_pretrain_turns",
    "main",
]

_DEFAULT_MAX_MODEL_LEN = 40960
_DEFAULT_MARGIN_TOKENS = 512


def _detect_format(path: Path) -> str:
    """Detect format.

    Args:
        path: Path to the file.

    Returns:
        Result of detect format.

    Raises:
        ValueError: If the operation fails.
    """
    first_row = next(read_jsonl(path), None)
    if first_row is None:
        raise ValueError(f"{path}: empty JSONL file")
    if not isinstance(first_row, dict):
        raise ValueError(f"{path}: expected JSON object rows")

    if {"benchmark", "source_sha256", "train_session_ids"}.issubset(first_row.keys()):
        return "history"

    turns_val = first_row.get("turns")
    if isinstance(turns_val, list):
        has_feature_turns = bool(turns_val) and isinstance(turns_val[0], dict) and "features" in turns_val[0]
        has_normalized_header = "initial_tokens" in first_row and "final_tokens" in first_row
        if has_feature_turns or has_normalized_header:
            return "normalized"

    if (
        "final_len_tokens" in first_row
        or "initial_len_tokens" in first_row
        or "schema_version" in first_row
        or (isinstance(turns_val, list) and "tokenizer" in first_row and "source" in first_row)
    ):
        return "trace"

    raise ValueError(f"{path}: unrecognized JSONL format")


def _validate_optional_int(value: object, name: str) -> int | None:
    """Validate optional int.

    Args:
        value: Value to validate.
        name: Object name.

    Returns:
        Result of validate optional int.

    Raises:
        ValueError: If the operation fails.
    """
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer or None")
    return value


def _validate_optional_str(value: object, name: str) -> str | None:
    """Validate optional str.

    Args:
        value: Value to validate.
        name: Object name.

    Returns:
        Result of validate optional str.

    Raises:
        ValueError: If the operation fails.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string or None")
    return value


def _parse_normalized_turn(
    session_row: Mapping[str, Any],
    turn_row: object,
    fallback_idx: int,
    latency_scale: float,
    path: Path,
) -> LabeledTurn:
    """Parse normalized turn.

    Args:
        session_row: Session row.
        turn_row: Turn row.
        fallback_idx: Fallback idx.
        latency_scale: Latency scale applied to recorded waits.
        path: Path to the file.

    Returns:
        Result of parse normalized turn.

    Raises:
        ValueError: If the operation fails.
    """
    if not isinstance(turn_row, Mapping):
        raise ValueError(f"{path}: normalized turn must be an object")
    feat = turn_row.get("features")
    if not isinstance(feat, Mapping):
        raise ValueError(f"{path}: normalized turn missing features object")

    raw_cats = feat.get("categories")
    if not isinstance(raw_cats, (list, tuple)):
        raise ValueError(f"{path}: features.categories must be a list")

    raw_calls = feat.get("tool_calls") or ()
    if not isinstance(raw_calls, (list, tuple)) or any(not isinstance(c, Mapping) for c in raw_calls):
        raise ValueError(f"{path}: features.tool_calls must be a list of objects")

    wait_raw = turn_row.get("wait_s")
    wait_s = None if wait_raw is None else validate_wait(validate_wait(wait_raw) * latency_scale)

    turn_idx_raw = feat.get("turn_idx", fallback_idx)
    if type(turn_idx_raw) is not int or turn_idx_raw < 0:
        raise ValueError(f"{path}: features.turn_idx must be a nonnegative integer")

    _fields = {
        "session_id": str(feat.get("session_id") or session_row.get("session_id") or ""),
        "turn_idx": turn_idx_raw,
        "benchmark": str(feat.get("benchmark") or session_row.get("benchmark") or ""),
        "categories": tuple(raw_cats),
        "tool_calls": tuple(dict(call) for call in raw_calls),
        "prefix_tokens": _validate_optional_int(feat.get("prefix_tokens"), "prefix_tokens"),
    }

    _fields.update(
        {
            "assistant_tokens": _validate_optional_int(feat.get("assistant_tokens"), "assistant_tokens"),
            "assistant_text": _validate_optional_str(feat.get("assistant_text"), "assistant_text"),
        }
    )

    turn_ctx = TurnContext(**_fields)

    append_raw = turn_row.get("append_tokens")
    if type(append_raw) is not int or append_raw < 0:
        raise ValueError(f"{path}: append_tokens must be a nonnegative integer")

    labeled = LabeledTurn(features=turn_ctx, append_tokens=append_raw, wait_s=wait_s)
    validate_offline_turn(labeled)
    return labeled


def _load_normalized_turns(path: Path, latency_scale: float) -> list[LabeledTurn]:
    """Load normalized turns.

    Args:
        path: Path to the file.
        latency_scale: Latency scale applied to recorded waits.

    Returns:
        Result of load normalized turns.

    Raises:
        ValueError: If the operation fails.
    """
    turns: list[LabeledTurn] = []

    for session_row in read_jsonl(path):
        if not isinstance(session_row, Mapping):
            raise ValueError(f"{path}: expected session object")

        raw_turns = session_row.get("turns")

        if not isinstance(raw_turns, list):
            raise ValueError(f"{path}: session missing turns list")

        for idx, turn_row in enumerate(raw_turns):
            turns.append(_parse_normalized_turn(session_row, turn_row, idx, latency_scale, path))

    return turns


def _load_history_turns(path: Path, latency_scale: float) -> list[LabeledTurn]:
    """Load history turns.

    Args:
        path: Path to the file.
        latency_scale: Latency scale applied to recorded waits.

    Returns:
        Result of load history turns.
    """
    validated = validate_history_file(path, latency_scale)

    return [
        LabeledTurn(
            features=TurnContext(
                session_id=row.session_id,
                turn_idx=row.turn_idx,
                benchmark=row.benchmark,
                categories=row.categories,
                tool_calls=row.tool_calls,
                prefix_tokens=row.prefix_tokens,
                assistant_tokens=row.assistant_tokens,
                assistant_text=row.assistant_text,
            ),
            append_tokens=row.append_tokens,
            wait_s=row.wait_s,
        )
        for row in validated.rows
    ]


def _load_trace_turns(
    path: Path,
    latency_scale: float,
    *,
    tokenizer: str | None,
    max_model_len: int,
    margin_tokens: int,
) -> list[LabeledTurn]:
    """Load trace turns.

    Args:
        path: Path to the file.
        latency_scale: Latency scale applied to recorded waits.
        tokenizer: Tokenizer.
        max_model_len: Max model len.
        margin_tokens: Margin tokens.

    Returns:
        Result of load trace turns.
    """
    sessions = load_sessions(path)
    if not sessions:
        return []

    tok_cache: dict[tuple[str, str | None, str], Any] = {}
    turns: list[LabeledTurn] = []

    for sess in sessions:
        tok_name = tokenizer or sess.tokenizer
        revision = sess.meta.get("tokenizer_revision") if tok_name == sess.tokenizer else None
        kwargs_key = json.dumps(sess.chat_template_kwargs or {}, sort_keys=True)
        cache_key = (tok_name, revision, kwargs_key)

        tok = tok_cache.get(cache_key)
        if tok is None:
            tok = replay_tokens.ChatTokenizer(
                tok_name,
                revision=revision,
                chat_template_kwargs=sess.chat_template_kwargs,
            )
            tok_cache[cache_key] = tok

        try:
            plan = replay_session.plan_session(sess, tok, max_model_len, margin_tokens)
        except replay_session.DroppedSession:
            continue

        prefix = len(plan.initial_ids)
        benchmark = source_benchmark(sess.source)
        for turn_plan, raw_turn in zip(plan.turns, sess.turns, strict=False):
            prefix += turn_plan.max_tokens
            cats = tuple(category_key(sess.source, call) for call in turn_plan.tool_calls)

            calls = tuple(
                {
                    "kind": obs.kind,
                    "name": obs.name,
                    "args": obs.args,
                    "args_raw": obs.args_raw or "",
                    "input_chars": obs.input_chars if obs.input_chars is not None else len(obs.args_raw or ""),
                    "executables": None,
                    "command_skeleton": None,
                }
                for obs in raw_turn.observations
            )

            feat = TurnContext(
                session_id=sess.session_id,
                turn_idx=turn_plan.turn_idx,
                benchmark=benchmark,
                categories=cats,
                tool_calls=calls,
                prefix_tokens=prefix,
                assistant_tokens=turn_plan.max_tokens,
                assistant_text=raw_turn.assistant_text,
            )

            append_tok = len(turn_plan.segment_ids)
            wait_s = validate_wait(turn_plan.wait_s * latency_scale)
            turns.append(LabeledTurn(features=feat, append_tokens=append_tok, wait_s=wait_s))
            prefix += append_tok

    return turns


def load_pretrain_turns(
    paths: Sequence[Path],
    *,
    latency_scale: float = 1.0,
    max_turns: int | None = None,
    tokenizer: str | None = None,
    max_model_len: int | None = None,
    margin_tokens: int | None = None,
) -> list[LabeledTurn]:
    """Load labeled turns from normalized, history, or trace-schema JSONL files.

    Args:
        paths: Input JSONL file paths in any supported format.
        latency_scale: Finite, nonnegative multiplier applied to waits.
        max_turns: Optional cap triggering deterministic strided subsampling.
        tokenizer: Optional tokenizer override for ``traces/schema.py`` files.
        max_model_len: Context limit used when planning trace-schema sessions.
        margin_tokens: Reserved context margin for trace-schema planning.

    Returns:
        Ordered list of validated ``LabeledTurn`` records.

    Raises:
        ValueError: If arguments, file formats, or turn records are invalid.
    """
    scale = validate_wait(latency_scale)
    if max_turns is not None and (type(max_turns) is not int or max_turns <= 0):
        raise ValueError("max_turns must be a positive integer")

    eff_max_len = _DEFAULT_MAX_MODEL_LEN if max_model_len is None else max_model_len
    eff_margin = _DEFAULT_MARGIN_TOKENS if margin_tokens is None else margin_tokens
    if type(eff_max_len) is not int or eff_max_len <= 0:
        raise ValueError("max_model_len must be a positive integer")
    if type(eff_margin) is not int or not 0 <= eff_margin < eff_max_len:
        raise ValueError("margin_tokens must be nonnegative and less than max_model_len")

    turns: list[LabeledTurn] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            raise ValueError(f"input file not found: {path}")
        fmt = _detect_format(path)
        if fmt == "normalized":
            turns.extend(_load_normalized_turns(path, scale))

        elif fmt == "history":
            turns.extend(_load_history_turns(path, scale))

        else:
            turns.extend(
                _load_trace_turns(
                    path,
                    scale,
                    tokenizer=tokenizer,
                    max_model_len=eff_max_len,
                    margin_tokens=eff_margin,
                )
            )

    if max_turns is not None and len(turns) > max_turns:
        step = len(turns) / float(max_turns)
        turns = [turns[int(i * step)] for i in range(max_turns)]

    return turns


def _build_parser() -> argparse.ArgumentParser:
    """Build parser.

    Returns:
        Result of build parser.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--predictor",
        choices=sorted(PREDICTORS.keys()),
        help="Registered predictor name to pretrain.",
    )

    target.add_argument(
        "--all",
        action="store_true",
        help="Pretrain all registered predictors.",
    )

    parser.add_argument("--input", nargs="+", type=Path, required=True, help="Input JSONL file paths.")
    parser.add_argument("--out", type=Path, default=None, help="Output checkpoint path (required with --predictor).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output checkpoint directory (required with --all).",
    )

    parser.add_argument("--min-history", type=int, default=20, help="Cold-start turn cutoff.")
    parser.add_argument("--default-p-long", type=float, default=0.0, help="Cold-start default probability.")

    parser.add_argument("--max-turns", type=int, default=None, help="Optional maximum turns via strided subsampling.")
    parser.add_argument("--latency-scale", type=float, default=1.0, help="Multiplier applied to input waits.")
    parser.add_argument("--tokenizer", type=str, default=None, help="Tokenizer override for trace-schema inputs.")

    parser.add_argument("--max-model-len", type=int, default=None, help="Context limit for trace-schema planning.")
    parser.add_argument("--margin-tokens", type=int, default=None, help="Reserved margin for trace-schema planning.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run offline pretraining from the command line and write ``.npz`` checkpoints.

    Args:
        argv: Optional command-line argument list.

    Returns:
        Exit status code ``0`` on success.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.predictor is not None:
        if args.out is None:
            parser.error("--out is required with --predictor")
        if args.out_dir is not None:
            parser.error("--out-dir cannot be used with --predictor")
    else:
        if args.out_dir is None:
            parser.error("--out-dir is required with --all")

        if args.out is not None:
            parser.error("--out cannot be used with --all")

    turns = load_pretrain_turns(
        args.input,
        latency_scale=args.latency_scale,
        max_turns=args.max_turns,
        tokenizer=args.tokenizer,
        max_model_len=args.max_model_len,
        margin_tokens=args.margin_tokens,
    )

    if args.predictor is not None:
        jobs = [(args.predictor, args.out)]
    else:
        jobs = [(name, args.out_dir / f"{name}.npz") for name in sorted(PREDICTORS.keys())]

    for name, out_path in jobs:
        predictor = make_predictor(
            name,
            min_history=args.min_history,
            default_p_long=args.default_p_long,
            online_adapt=True,
        )
        predictor.fit_offline(turns)

        predictor.save_checkpoint(out_path)
        print(json.dumps({"predictor": name, "n_turns": len(turns), "checkpoint": str(out_path)}), flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
