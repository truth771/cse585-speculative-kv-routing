"""Define the predictor interface, turn validation, and the preload history format.

Predictors estimate append lengths: the tokens a resume adds to the stored
prefix, which routing compares with ``L*_0``. A history JSONL begins with a
benchmark, source SHA-256, and training session IDs. Each later row describes
one replayable training turn.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, TypedDict, TypeGuard

from common.util import read_jsonl

Source = Literal["default", "global", "category"]
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class TurnContext:
    """Describe one turn using pre-return fields available at tool call time.

    Attributes:
        session_id: Active proxy or trace session identifier.
        turn_idx: Zero-based turn index within the session.
        benchmark: Workload slug or trace source.
        categories: Position-matched categories, with ``None`` for non-tools.
        tool_calls: Normalized tool metadata dictionaries in observation order.
        prefix_tokens: Accumulated prompt token length before tool return.
        assistant_tokens: Assistant generation length before the tool call.
        assistant_text: Assistant text before tool calls, when available.
    """

    session_id: str
    turn_idx: int
    benchmark: str
    categories: tuple[str | None, ...]
    tool_calls: tuple[dict[str, Any], ...] = ()

    prefix_tokens: int | None = None
    assistant_tokens: int | None = None
    assistant_text: str | None = None


class PredictorProtocol(Protocol):
    """Define the uniform interface consumed by proxy policies and server hooks."""

    def predict_turn(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Estimate the tail probability and wait samples for ``turn`` without mutation.

        Args:
            turn: Pre-return turn context.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            The estimate.
        """

    def update_turn(self, turn: TurnContext, append_tokens: int, wait_s: float) -> None:
        """Record the outcome of a completed turn.

        Args:
            turn: Pre-return turn context.
            append_tokens: Tokens the resume appended to the stored prefix.
            wait_s: Elapsed tool wait in seconds.
        """

    def preload(self, path: str | Path, latency_scale: float = 1.0) -> dict[str, Any]:
        """Train on a validated history JSONL file.

        Args:
            path: History file.
            latency_scale: Multiplier applied to the file's waits.

        Returns:
            Provenance of the file, matching ``PredictorPreload``.
        """


class HistoryHeader(TypedDict):
    """Identify the split that produced the training data."""

    benchmark: str
    source_sha256: str
    train_session_ids: list[str]


class HistoryRow(TypedDict):
    """Record one replayable training turn.

    Attributes:
        session_id: Training session ID.
        turn_idx: Zero-based turn index in the session.
        wait_s: Unscaled tool wait in seconds.
        append_tokens: Tokens the resume appended to the stored prefix.
        categories: One entry per observation, with ``None`` for non-tools.
            A turn has at least one observation.
    """

    session_id: str
    turn_idx: int
    wait_s: float
    append_tokens: int
    categories: list[str | None]


@dataclass(frozen=True)
class Estimate:
    """Represent the prediction for a turn before observing its outcome.

    Attributes:
        p_long: Fraction of append lengths at or above the threshold, or the cold-start default.
        waits_s: Samples from the selected wait distribution, in seconds.
        source: History selected by the cold-start rule.
        history_n: Number of append lengths in the selected or cold history.
    """

    p_long: float
    waits_s: tuple[float, ...]
    source: Source
    history_n: int


@dataclass(frozen=True)
class ValidatedHistoryRow:
    """Represent one validated training turn read from a history JSONL."""

    session_id: str
    turn_idx: int
    benchmark: str
    categories: tuple[str | None, ...]
    append_tokens: int
    wait_s: float

    tool_calls: tuple[dict[str, Any], ...] = ()
    prefix_tokens: int | None = None
    assistant_tokens: int | None = None
    assistant_text: str | None = None


@dataclass(frozen=True)
class ValidatedHistory:
    """Bundle validated training rows with preload provenance metadata."""

    rows: tuple[ValidatedHistoryRow, ...]
    provenance: dict[str, Any]


def _is_count(value: object) -> TypeGuard[int]:
    """Is count.

    Args:
        value: Value to validate.

    Returns:
        Result of is count.
    """
    return type(value) is int and value >= 0


def validate_wait(wait_s: object) -> float:
    """Validate that a tool wait duration is finite and nonnegative.

    Args:
        wait_s: Candidate tool wait duration in seconds.

    Returns:
        Validated wait duration as float or int.

    Raises:
        ValueError: If ``wait_s`` is not finite and nonnegative.
    """
    if (type(wait_s) is not int and type(wait_s) is not float) or not math.isfinite(wait_s) or wait_s < 0:
        raise ValueError("wait_s must be finite and nonnegative")
    return float(wait_s)


def validate_turn(categories: object, append_tokens: object, wait_s: object) -> tuple[list[str | None], int, float]:
    """Validate online turn categories, append length, and wait duration.

    Args:
        categories: Candidate sequence of observation category keys.
        append_tokens: Candidate appended token count.
        wait_s: Candidate wait duration in seconds.

    Returns:
        Tuple of ``(categories_list, append_tokens, wait_s)``.

    Raises:
        ValueError: If any input violates the turn contract.
    """
    if not isinstance(categories, (list, tuple)) or not categories:
        raise ValueError("categories must be a nonempty list")

    validated: list[str | None] = []
    for category in categories:
        if category is not None and (not isinstance(category, str) or not category):
            raise ValueError("categories must be nonempty strings or None")
        validated.append(category)

    if not _is_count(append_tokens):
        raise ValueError("append_tokens must be a nonnegative integer")
    return validated, append_tokens, validate_wait(wait_s)


def _validate_optional_tool_calls(raw: object) -> tuple[dict[str, Any], ...]:
    """Validate optional tool calls.

    Args:
        raw: Raw text.

    Returns:
        Result of validate optional tool calls.

    Raises:
        ValueError: If the operation fails.
    """
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError("tool_calls must be a list of objects")
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("tool_calls entries must be objects")

        out.append(dict(item))
    return tuple(out)


def _validate_optional_count(raw: object, name: str) -> int | None:
    """Validate optional count.

    Args:
        raw: Raw text.
        name: Object name.

    Returns:
        Result of validate optional count.

    Raises:
        ValueError: If the operation fails.
    """
    if raw is None:
        return None
    if not _is_count(raw):
        raise ValueError(f"{name} must be a nonnegative integer")
    return raw


def _validate_optional_text(raw: object, name: str) -> str | None:
    """Validate optional text.

    Args:
        raw: Raw text.
        name: Object name.

    Returns:
        Result of validate optional text.

    Raises:
        ValueError: If the operation fails.
    """
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"{name} must be a string")
    return raw


def validate_history_file(path: str | Path, latency_scale: float = 1.0) -> ValidatedHistory:
    """Read and validate an entire history JSONL file before mutating state.

    Accepts both standard 5-field history rows and extended rows carrying
    optional ``tool_calls``, ``prefix_len``, ``assistant_tokens``, or
    ``assistant_text`` fields.

    Args:
        path: Path to the training history JSONL file.
        latency_scale: Finite, nonnegative multiplier applied to waits.

    Returns:
        ``ValidatedHistory`` holding ordered rows and provenance metadata.

    Raises:
        ValueError: If the header, rows, or latency scale fail validation.
    """
    if type(latency_scale) not in (int, float) or not math.isfinite(latency_scale) or latency_scale < 0:
        raise ValueError("latency_scale must be finite and nonnegative")

    rows = read_jsonl(path)
    header = next(rows, None)
    if not isinstance(header, dict):
        raise ValueError(f"{path}: missing or invalid history header")

    benchmark, source_sha256, training_ids = (
        header.get(key) for key in ("benchmark", "source_sha256", "train_session_ids")
    )

    invalid_header = (
        not isinstance(benchmark, str)
        or not benchmark
        or not isinstance(source_sha256, str)
        or not _SHA256.fullmatch(source_sha256)
        or not isinstance(training_ids, list)
        or any(not isinstance(sid, str) or not sid for sid in training_ids)
        or len(set(training_ids)) != len(training_ids)
    )

    if invalid_header:
        raise ValueError(f"{path}: invalid history header")

    allowed_ids = set(training_ids)
    parsed: dict[tuple[str, int], ValidatedHistoryRow] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{path}: expected a history object")

        sid, idx = row.get("session_id"), row.get("turn_idx")
        if not isinstance(sid, str) or sid not in allowed_ids or not _is_count(idx):
            raise ValueError(f"{path}: invalid training session or turn: {sid!r}, {idx!r}")
        key = sid, idx
        if key in parsed:
            raise ValueError(f"{path}: duplicate training turn {key}")

        try:
            categories, append_tokens, wait_s = validate_turn(
                row.get("categories"), row.get("append_tokens"), row.get("wait_s")
            )
            scaled_wait = validate_wait(wait_s * latency_scale)
            tool_calls = _validate_optional_tool_calls(row.get("tool_calls"))
            prefix_tokens = _validate_optional_count(row.get("prefix_len"), "prefix_len")
            assistant_tokens = _validate_optional_count(row.get("assistant_tokens"), "assistant_tokens")

            assistant_text = _validate_optional_text(row.get("assistant_text"), "assistant_text")
        except ValueError as exc:
            raise ValueError(f"{path}: invalid training turn {key}: {exc}") from exc

        parsed[key] = ValidatedHistoryRow(
            session_id=sid,
            turn_idx=idx,
            benchmark=benchmark,
            categories=tuple(categories),
            append_tokens=append_tokens,
            wait_s=scaled_wait,
            tool_calls=tool_calls,
            prefix_tokens=prefix_tokens,
            assistant_tokens=assistant_tokens,
            assistant_text=assistant_text,
        )

    return ValidatedHistory(
        rows=tuple(parsed.values()),
        provenance={
            "history_file": str(path),
            "benchmark": benchmark,
            "source_sha256": source_sha256,
            "n_turns": len(parsed),
            "n_training_sessions": len(allowed_ids),
            "latency_scale": latency_scale,
        },
    )
