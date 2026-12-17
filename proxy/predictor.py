"""Own the predictor's empirical histories and preload format.

Length histories hold append lengths: the tokens a resume adds to the stored
prefix, which routing compares with ``L*_0``. A history JSONL begins with a
benchmark, source SHA-256, and training session IDs. Each later row describes
one replayable training turn.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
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

    def predict(self, categories: Sequence[str | None], threshold_tokens: float) -> Estimate:
        """Predict long-append probability from category names only.

        Args:
            categories: Tool categories.
            threshold_tokens: Threshold tokens.

        Returns:
            Result of predict.
        """

    def update(self, categories: Sequence[str | None], append_tokens: int, wait_s: float) -> None:
        """Update predictor state from category names only.

        Args:
            categories: Tool categories.
            append_tokens: Append tokens.
            wait_s: Observed tool wait in seconds.
        """

    def predict_turn(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Predict long-append probability from rich turn context.

        Args:
            turn: Turn being updated, if any.
            threshold_tokens: Threshold tokens.

        Returns:
            Result of predict turn.
        """

    def update_turn(self, turn: TurnContext, append_tokens: int, wait_s: float) -> None:
        """Update predictor state from rich turn context.

        Args:
            turn: Turn being updated, if any.
            append_tokens: Append tokens.
            wait_s: Observed tool wait in seconds.
        """

    def preload(self, path: str | Path, latency_scale: float = 1.0) -> dict[str, Any]:
        """Preload validated training history from a JSONL file.

        Args:
            path: Path to the file.
            latency_scale: Latency scale applied to recorded waits.

        Returns:
            Result of preload.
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


@dataclass
class _History:
    """Keep the observations available to an empirical distribution.

    Attributes:
        append_lengths_tokens: One append length per turn eligible for this history.
        waits_s: One wait per turn eligible for this history.
    """

    append_lengths_tokens: list[int] = field(default_factory=list)
    waits_s: list[float] = field(default_factory=list)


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
    return validated, append_tokens, _validate_wait(wait_s)


def _validate_wait(wait_s: object) -> float:
    """Validate wait.

    Args:
        wait_s: Observed tool wait in seconds.

    Returns:
        Result of validate wait.

    Raises:
        ValueError: If the operation fails.
    """
    if (type(wait_s) is not int and type(wait_s) is not float) or not math.isfinite(wait_s) or wait_s < 0:
        raise ValueError("wait_s must be finite and nonnegative")
    return wait_s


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
            scaled_wait = _validate_wait(wait_s * latency_scale)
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


class Predictor:
    """Keep global and per-category length and wait samples across sessions.

    Set the cold-start cutoff and probability before accumulating history.

    Args:
        min_history: Min history.
        default_p_long: Default p long.

    Raises:
        ValueError: If the operation fails.
    """

    def __init__(self, min_history: int = 20, default_p_long: float = 0.0) -> None:
        if not _is_count(min_history):
            raise ValueError("min_history must be a nonnegative integer")
        if type(default_p_long) not in (int, float) or not 0 <= default_p_long <= 1:
            raise ValueError("default_p_long must be between 0 and 1")
        self._min_history = min_history
        self._default_p_long = default_p_long
        self._global = _History()
        self._categories: dict[str, _History] = defaultdict(_History)

    def predict_turn(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Return empirical category or global estimate for ``turn``.

        Args:
            turn: Turn being updated, if any.
            threshold_tokens: Threshold tokens.

        Returns:
            Result of predict turn.
        """
        return self.predict(turn.categories, threshold_tokens)

    def update_turn(self, turn: TurnContext, append_tokens: int, wait_s: float) -> None:
        """Record one completed turn using its category sequence.

        Args:
            turn: Turn being updated, if any.
            append_tokens: Append tokens.
            wait_s: Observed tool wait in seconds.
        """
        self.update(turn.categories, append_tokens, wait_s)

    def predict(self, categories: Sequence[str | None], threshold_tokens: float) -> Estimate:
        """Return the largest probability and its wait history without updating.

        For tied probabilities, use the first tool observation. A non-tool turn
        returns a default estimate with no wait distribution.

        Args:
            categories: Tool categories in observation order, with none for non-tools.
            threshold_tokens: Inclusive append-length threshold ``L*_0``, possibly infinite.

        Returns:
            The winning estimate and the empirical wait samples from its history.
        """
        n_global = len(self._global.append_lengths_tokens)
        if n_global <= self._min_history or not any(c is not None for c in categories):
            return Estimate(self._default_p_long, (), "default", n_global)

        best_p = -1.0
        best_history = self._global
        best_source: Source = "global"
        for category in dict.fromkeys(categories):
            if category is None:
                continue

            history = self._categories.get(category)
            source: Source = "category"
            if history is None or len(history.append_lengths_tokens) <= self._min_history:
                history, source = self._global, "global"

            lengths_tokens = history.append_lengths_tokens
            p_long = sum(length_tokens >= threshold_tokens for length_tokens in lengths_tokens) / len(lengths_tokens)
            if p_long > best_p:
                best_p, best_history, best_source = p_long, history, source

        return Estimate(best_p, tuple(best_history.waits_s), best_source, len(best_history.append_lengths_tokens))

    def update(self, categories: Sequence[str | None], append_tokens: int, wait_s: float) -> None:
        """Record one resumed turn after its decision.

        Every turn adds its wait to the global history, and every tool turn
        adds its append length. A turn whose only observation is a tool also
        adds both to that tool's category, since the turn's outcome cannot be
        attributed among several observations.

        Args:
            categories: Tool categories in observation order, with none for non-tools.
            append_tokens: Tokens the resume appended to the stored prefix.
            wait_s: Finite, nonnegative elapsed tool wait in seconds.
        """
        self._record(*validate_turn(categories, append_tokens, wait_s))

    def _record(self, categories: Sequence[str | None], append_tokens: int, wait_s: float) -> None:
        """Record.

        Args:
            categories: Tool categories.
            append_tokens: Append tokens.
            wait_s: Observed tool wait in seconds.
        """
        self._global.waits_s.append(wait_s)
        if not any(category is not None for category in categories):
            return

        self._global.append_lengths_tokens.append(append_tokens)
        if len(categories) == 1 and categories[0] is not None:
            history = self._categories[categories[0]]
            history.append_lengths_tokens.append(append_tokens)
            history.waits_s.append(wait_s)

    def preload(self, path: str | Path, latency_scale: float = 1.0) -> dict[str, Any]:
        """Validate and add training history, scaling waits but not lengths.

        Invalid files do not change the predictor's histories.

        Args:
            path: Training-only history JSONL.
            latency_scale: Finite, nonnegative multiplier applied to tool waits.

        Returns:
            Validated provenance and turn counts for the preload event.
        """
        validated = validate_history_file(path, latency_scale)
        for row in validated.rows:
            self._record(row.categories, row.append_tokens, row.wait_s)
        return dict(validated.provenance)
