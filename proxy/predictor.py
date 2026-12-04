"""Own the predictor's empirical histories and preload format.

A history JSONL begins with a benchmark, source SHA-256, and training session
IDs. Each later row describes one tool observation. The optional
``observation_count`` includes non-tool observations in the same turn. When
omitted, the number of rows for the turn is used. The optional header field
``non_tool_turn_waits`` covers turns that have no observation rows.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, TypeGuard

from common.util import read_jsonl

Source = Literal["default", "global", "category"]
_SHA256 = re.compile(r"[0-9a-f]{64}")


class TurnWaitRow(TypedDict):
    """Identify a training turn and give its unscaled wait in seconds."""

    session_id: str
    turn_idx: int
    wait_s: float


class HistoryHeader(TypedDict):
    """Identify the split that produced the training data."""

    benchmark: str
    source_sha256: str
    train_session_ids: list[str]
    non_tool_turn_waits: NotRequired[list[TurnWaitRow]]


class HistoryRow(TurnWaitRow):
    """Record a tool's observed output in a replayable training turn."""

    category: str
    output_len_tokens: int
    observation_count: NotRequired[int]


@dataclass(frozen=True)
class Estimate:
    """Represent the prediction for a turn before observing its outcome.

    Attributes:
        p_long: Fraction of tool outputs at or above the threshold, or the cold-start default.
        waits_s: Samples from the selected wait distribution, in seconds.
        source: History selected by the cold-start rule.
        history_n: Number of output lengths in the selected or cold history.
    """

    p_long: float
    waits_s: tuple[float, ...]
    source: Source
    history_n: int


@dataclass
class _History:
    """Keep the observations available to an empirical distribution.

    Attributes:
        output_lengths_tokens: One length per recorded tool observation.
        waits_s: One wait per turn eligible for this history.
    """

    output_lengths_tokens: list[int] = field(default_factory=list)
    waits_s: list[float] = field(default_factory=list)


@dataclass
class _TrainingTurn:
    """Group rows for a turn before adding them to the histories.

    Attributes:
        wait_s: Unscaled tool wait in seconds.
        observation_count: Total observations, including non-tools, if supplied.
        tools: Recorded tool categories paired with their output lengths in tokens.
    """

    wait_s: float
    observation_count: int | None
    tools: list[tuple[str, int]] = field(default_factory=list)


def _is_count(value: object) -> TypeGuard[int]:
    return type(value) is int and value >= 0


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
            threshold_tokens: Inclusive long-output threshold, possibly infinite.

        Returns:
            The winning estimate and the empirical wait samples from its history.
        """
        n_global = len(self._global.output_lengths_tokens)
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
            if history is None or len(history.output_lengths_tokens) <= self._min_history:
                history, source = self._global, "global"

            lengths_tokens = history.output_lengths_tokens
            p_long = sum(length_tokens >= threshold_tokens for length_tokens in lengths_tokens) / len(lengths_tokens)
            if p_long > best_p:
                best_p, best_history, best_source = p_long, history, source

        return Estimate(best_p, tuple(best_history.waits_s), best_source, len(best_history.output_lengths_tokens))

    def update(self, categories: Sequence[str | None], lengths: Sequence[int], wait_s: float) -> None:
        """Record one resumed turn after its decision.

        Categories and output lengths align by position. ``None`` categories
        do not contribute lengths. Every turn contributes its wait once to the
        global distribution; only single-observation turns add category waits.

        Args:
            categories: Tool categories in observation order, with none for non-tools.
            lengths: Nonnegative raw observation lengths in tokens.
            wait_s: Finite, nonnegative elapsed tool wait in seconds.

        Raises:
            ValueError: If the arrays are misaligned or any observation is invalid.
        """
        if len(categories) != len(lengths):
            raise ValueError("categories and lengths must align")

        if any(category is not None and (not isinstance(category, str) or not category) for category in categories):
            raise ValueError("categories must be nonempty strings or None")
        _validate_wait(wait_s)
        if any(not _is_count(length) for length in lengths):
            raise ValueError("lengths must be nonnegative integers")

        tools = [
            (category, length_tokens)
            for category, length_tokens in zip(categories, lengths, strict=True)
            if category is not None
        ]
        self._record(tools, wait_s, single_observation=len(categories) == 1)

    def _record(self, tools: list[tuple[str, int]], wait_s: float, *, single_observation: bool) -> None:
        self._global.waits_s.append(wait_s)
        for category, length_tokens in tools:
            self._global.output_lengths_tokens.append(length_tokens)
            history = self._categories[category]
            history.output_lengths_tokens.append(length_tokens)
            if single_observation:
                history.waits_s.append(wait_s)

    def preload(self, path: str | Path, latency_scale: float = 1.0) -> dict[str, Any]:
        """Validate and add training history, scaling waits but not lengths.

        Invalid files do not change the predictor's histories.

        Args:
            path: Training-only history JSONL.
            latency_scale: Finite, nonnegative multiplier applied to tool waits.

        Returns:
            Validated provenance and observation counts for the preload event.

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

        def turn_key(row: Any) -> tuple[str, int]:
            if not isinstance(row, dict):
                raise ValueError(f"{path}: expected a history object")
            sid, idx = row.get("session_id"), row.get("turn_idx")
            if not isinstance(sid, str) or sid not in training_ids or not _is_count(idx):
                raise ValueError(f"{path}: invalid training session or turn: {sid!r}, {idx!r}")
            return sid, idx

        turns: dict[tuple[str, int], _TrainingTurn] = {}
        n_observations = 0
        for row in rows:
            key = turn_key(row)
            category, length_tokens = row.get("category"), row.get("output_len_tokens")
            wait_s = _validate_wait(row.get("wait_s"))
            observation_count = row.get("observation_count")

            if not isinstance(category, str) or not category or not _is_count(length_tokens):
                raise ValueError(f"{path}: invalid category or length for training turn {key}")
            if observation_count is not None and (not _is_count(observation_count) or observation_count == 0):
                raise ValueError(f"{path}: invalid observation_count for training turn {key}")

            turn = turns.setdefault(key, _TrainingTurn(wait_s, observation_count))
            if turn.wait_s != wait_s or turn.observation_count != observation_count:
                raise ValueError(f"{path}: inconsistent wait or observation_count for training turn {key}")
            turn.tools.append((category, length_tokens))
            n_observations += 1

        non_tool_rows = header.get("non_tool_turn_waits", [])
        if not isinstance(non_tool_rows, list):
            raise ValueError(f"{path}: non_tool_turn_waits must be a list")

        for row in non_tool_rows:
            key = turn_key(row)
            if key in turns:
                raise ValueError(f"{path}: duplicate training turn {key}")
            wait_s = _validate_wait(row.get("wait_s"))
            turns[key] = _TrainingTurn(wait_s, None)

        for key, turn in turns.items():
            if turn.observation_count is not None and turn.observation_count < len(turn.tools):
                raise ValueError(f"{path}: too many tool rows for training turn {key}")
            _validate_wait(turn.wait_s * latency_scale)

        for turn in turns.values():
            observation_count = turn.observation_count if turn.observation_count is not None else len(turn.tools)
            self._record(turn.tools, turn.wait_s * latency_scale, single_observation=observation_count == 1)

        return {
            "history_file": str(path),
            "benchmark": benchmark,
            "source_sha256": source_sha256,
            "n_observations": n_observations,
            "n_training_sessions": len(training_ids),
            "latency_scale": latency_scale,
        }
