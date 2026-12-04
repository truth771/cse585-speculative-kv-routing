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
from typing import Any, Literal, TypedDict, TypeGuard

from common.util import read_jsonl

Source = Literal["default", "global", "category"]
_SHA256 = re.compile(r"[0-9a-f]{64}")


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


def _is_count(value: object) -> TypeGuard[int]:
    return type(value) is int and value >= 0


def _validate_turn(categories: object, append_tokens: object, wait_s: object) -> tuple[list[str | None], int, float]:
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
    if (type(wait_s) is not int and type(wait_s) is not float) or not math.isfinite(wait_s) or wait_s < 0:
        raise ValueError("wait_s must be finite and nonnegative")
    return wait_s


class Predictor:
    """Keep global and per-category length and wait samples across sessions."""

    def __init__(self, min_history: int = 20, default_p_long: float = 0.0) -> None:
        """Set the cold-start cutoff and probability before accumulating history."""
        if not _is_count(min_history):
            raise ValueError("min_history must be a nonnegative integer")
        if type(default_p_long) not in (int, float) or not 0 <= default_p_long <= 1:
            raise ValueError("default_p_long must be between 0 and 1")
        self._min_history = min_history
        self._default_p_long = default_p_long
        self._global = _History()
        self._categories: dict[str, _History] = defaultdict(_History)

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

        Raises:
            ValueError: If the categories are empty or invalid, or the append length or wait is invalid.
        """
        self._record(*_validate_turn(categories, append_tokens, wait_s))

    def _record(self, categories: Sequence[str | None], append_tokens: int, wait_s: float) -> None:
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

        Raises:
            ValueError: If the file content or latency scale is invalid.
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
        if (
            not isinstance(benchmark, str)
            or not benchmark
            or not isinstance(source_sha256, str)
            or not _SHA256.fullmatch(source_sha256)
            or not isinstance(training_ids, list)
            or any(not isinstance(sid, str) or not sid for sid in training_ids)
            or len(set(training_ids)) != len(training_ids)
        ):
            raise ValueError(f"{path}: invalid history header")

        training_ids = set(training_ids)
        turns: dict[tuple[str, int], tuple[list[str | None], int, float]] = {}
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError(f"{path}: expected a history object")

            sid, idx = row.get("session_id"), row.get("turn_idx")
            if not isinstance(sid, str) or sid not in training_ids or not _is_count(idx):
                raise ValueError(f"{path}: invalid training session or turn: {sid!r}, {idx!r}")
            key = sid, idx
            if key in turns:
                raise ValueError(f"{path}: duplicate training turn {key}")

            try:
                categories, append_tokens, wait_s = _validate_turn(
                    row.get("categories"), row.get("append_tokens"), row.get("wait_s")
                )
                turns[key] = categories, append_tokens, _validate_wait(wait_s * latency_scale)
            except ValueError as exc:
                raise ValueError(f"{path}: invalid training turn {key}: {exc}") from exc

        for categories, append_tokens, wait_s in turns.values():
            self._record(categories, append_tokens, wait_s)

        return {
            "history_file": str(path),
            "benchmark": benchmark,
            "source_sha256": source_sha256,
            "n_turns": len(turns),
            "n_training_sessions": len(training_ids),
            "latency_scale": latency_scale,
        }
