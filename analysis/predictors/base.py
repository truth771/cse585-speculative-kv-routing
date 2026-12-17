"""Shared interfaces, feature containers, and helpers for predictor designs.

Each predictor consumes immutable turn features, returns a standard
``proxy.predictor.Estimate``, and learns only after its prediction is scored.
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from analysis.predictor_split import is_training_session
from proxy.predictor import Estimate

LENGTH_BINS: tuple[int, ...] = (0, 32, 64, 128, 256, 512, 768, 1024, 1536, 2048, 4096, 8192)
NUM_LENGTH_BINS = len(LENGTH_BINS)


@dataclass(frozen=True)
class TurnFeatures:
    """Describe one tool turn using only information available before tool return.

    Attributes:
        session_id: Unique session identifier.
        turn_idx: Zero-based turn index within the session.
        benchmark: Workload slug such as ``swebench-verified`` or ``taubench``.
        categories: Baseline category keys from ``proxy.category.category_key``.
        tool_calls: Normalized tool call metadata dictionaries.
        prefix_tokens: Prompt tokens accumulated before this turn, if known.
        assistant_tokens: Assistant generation tokens before tool calls, if known.
        assistant_text: Assistant text before tool calls, when available.
    """

    session_id: str
    turn_idx: int
    benchmark: str
    categories: tuple[str | None, ...]
    tool_calls: tuple[dict[str, Any], ...]

    prefix_tokens: int | None = None
    assistant_tokens: int | None = None
    assistant_text: str | None = None


@dataclass(frozen=True)
class LabeledTurn:
    """Pair pre-return turn features with the observed resume outcome.

    Attributes:
        features: Pre-return turn features visible to predictors.
        append_tokens: Appended prompt tokens observed when the turn resumes.
        wait_s: Observed tool wait in seconds, or ``None`` if unavailable.
    """

    features: TurnFeatures
    append_tokens: int
    wait_s: float | None = None


@dataclass(frozen=True)
class SessionRecord:
    """Represent a complete normalized session for predictor evaluation.

    Attributes:
        session_id: Unique session identifier.
        benchmark: Workload slug for this session.
        initial_tokens: Initial prompt tokens before the first turn.
        final_tokens: Final generation tokens at session end.
        has_real_waits: Whether ``wait_s`` reflects real recorded durations.
        turns: Ordered sequence of labeled turns in the session.
    """

    session_id: str
    benchmark: str
    initial_tokens: int
    final_tokens: int
    has_real_waits: bool
    turns: tuple[LabeledTurn, ...]


class BasePredictor(ABC):
    """Define the uniform online and offline prediction contract.

    Attributes:
        name: Short identifier for reports and registry lookup.
        family: Predictor family such as ``statistical`` or ``neural``.
        supports_args: Whether the predictor inspects tool arguments.
        supports_assistant_text: Whether the predictor inspects assistant text.
    """

    name: str = "base"
    family: str = "base"
    supports_args: bool = False
    supports_assistant_text: bool = False

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Train on an offline sequence of labeled turns.

        The default implementation replays turns sequentially through ``update``.

        Args:
            turns: Training turns in session and turn order.
        """
        for turn in turns:
            self.update(turn.features, turn.append_tokens, turn.wait_s)

    @abstractmethod
    def predict(self, turn: TurnFeatures, threshold_tokens: float) -> Estimate:
        """Estimate long-append probability and waits without mutating state.

        Args:
            turn: Pre-return features for the pending turn.
            threshold_tokens: Inclusive append-length threshold ``L*_0(b)``.

        Returns:
            An ``Estimate`` compatible with the proxy cost model.
        """

    @abstractmethod
    def update(self, turn: TurnFeatures, append_tokens: int, wait_s: float | None) -> None:
        """Record the observed outcome of a turn after prediction.

        Args:
            turn: Pre-return features for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None`` if unrecorded.
        """


def bin_index(append_tokens: int) -> int:
    """Map an append token count to its index in ``LENGTH_BINS``.

    Args:
        append_tokens: Nonnegative integer append length in tokens.

    Returns:
        Integer bin index in ``0..NUM_LENGTH_BINS - 1``.
    """
    value = max(0, int(append_tokens))
    for idx in range(NUM_LENGTH_BINS - 1, -1, -1):
        if value >= LENGTH_BINS[idx]:
            return idx
    return 0


def cdf_tail_prob(bin_probs: Sequence[float] | np.ndarray, threshold_tokens: float) -> float:
    """Convert a binned probability vector into ``P(length >= threshold)``.

    Uses log-space linear interpolation inside the bin containing the
    threshold and an exponential decay in the unbounded top bin.

    Args:
        bin_probs: Probability distribution aligned with ``LENGTH_BINS``.
        threshold_tokens: Inclusive append-length threshold ``L*_0``.

    Returns:
        Monotone tail probability clamped to ``[0.0, 1.0]``.
    """
    if threshold_tokens <= 0:
        return 1.0
    if math.isinf(threshold_tokens):
        return 0.0

    probs = np.asarray(bin_probs, dtype=np.float64)
    total = float(probs.sum())
    if total <= 0 or not math.isfinite(total):
        return 0.0
    probs = probs / total

    for idx, lo in enumerate(LENGTH_BINS):
        hi = LENGTH_BINS[idx + 1] if idx + 1 < NUM_LENGTH_BINS else None
        if hi is None:
            tail = float(probs[idx]) * math.exp(-(threshold_tokens - lo) / float(lo))
            return float(min(1.0, max(0.0, tail)))
        if threshold_tokens < hi:
            above = float(probs[idx + 1 :].sum())
            span = math.log1p(hi) - math.log1p(lo)

            frac = (math.log1p(hi) - math.log1p(threshold_tokens)) / max(1e-9, span)
            return float(min(1.0, max(0.0, above + float(probs[idx]) * frac)))

    return 0.0


def split_sessions(
    sessions: Sequence[SessionRecord], train_percent: int = 25
) -> tuple[list[SessionRecord], list[SessionRecord]]:
    """Partition sessions deterministically into train and eval splits.

    Args:
        sessions: Normalized session records.
        train_percent: Percentage of session IDs assigned to training.

    Returns:
        ``(train_sessions, eval_sessions)`` preserving source order.
    """
    train: list[SessionRecord] = []
    evaluation: list[SessionRecord] = []
    for session in sessions:
        if is_training_session(session.session_id, train_percent):
            train.append(session)
        else:
            evaluation.append(session)
    return train, evaluation


def command_signature(turn: TurnFeatures) -> str:
    """Build a canonical call signature for detecting repeated commands.

    Args:
        turn: Turn features to summarize.

    Returns:
        Deterministic string key combining categories, names, and raw arguments.
    """
    parts: list[str] = []

    for idx, call in enumerate(turn.tool_calls):
        cat = turn.categories[idx] if idx < len(turn.categories) else None

        name = str(call.get("name") or cat or "")

        args_raw = call.get("args_raw")

        if not isinstance(args_raw, str) or not args_raw:
            args = call.get("args")

            if isinstance(args, dict):
                args_raw = json.dumps(args, sort_keys=True, ensure_ascii=True)
            else:
                args_raw = str(call.get("command_skeleton") or "")

        parts.append(f"{name}:{args_raw.strip()}")

    if not parts:
        return ":".join(str(cat or "") for cat in turn.categories)

    return "|".join(parts)


def extract_primary_raw_text(turn: TurnFeatures) -> str:
    """Return a single combined text string for tool names and raw arguments.

    Args:
        turn: Pre-return turn features.

    Returns:
        Combined tool name and argument string suitable for text predictors.
    """
    chunks: list[str] = []
    for idx, call in enumerate(turn.tool_calls):
        name = call.get("name") or (turn.categories[idx] if idx < len(turn.categories) else "")
        if name:
            chunks.append(str(name))

        args = call.get("args")

        if isinstance(args, dict) and isinstance(args.get("command"), str):
            chunks.append(args["command"])

        elif isinstance(call.get("args_raw"), str) and call["args_raw"]:
            chunks.append(call["args_raw"])

        elif isinstance(args, dict) and args:
            chunks.append(json.dumps(args, sort_keys=True, ensure_ascii=True))

        elif isinstance(call.get("command_skeleton"), str) and call["command_skeleton"]:
            chunks.append(call["command_skeleton"])

        exes = call.get("executables")
        if isinstance(exes, (list, tuple)) and exes:
            chunks.append(" ".join(str(item) for item in exes))

    if not chunks:
        chunks.extend(str(cat) for cat in turn.categories if cat is not None)
    return " ".join(chunks)


def session_to_dict(session: SessionRecord) -> dict[str, Any]:
    """Serialize one ``SessionRecord`` into a JSON-compatible dictionary.

    Args:
        session: Session passed to asdict.

    Returns:
        The asdict.
    """
    return asdict(session)


def session_from_dict(payload: dict[str, Any]) -> SessionRecord:
    """Deserialize one ``SessionRecord`` from a JSON dictionary.

    Args:
        payload: Payload used by this function.

    Returns:
        The Session Record.
    """
    _built = []

    for row in payload["turns"]:
        _fields = {"session_id": row["features"]["session_id"]}

        _fields.update({"turn_idx": int(row["features"]["turn_idx"])})

        _fields.update({"benchmark": row["features"]["benchmark"]})

        _fields.update({"categories": tuple(row["features"]["categories"])})

        _fields.update({"tool_calls": tuple(row["features"]["tool_calls"])})

        _fields.update({"prefix_tokens": row["features"].get("prefix_tokens")})

        _fields.update({"assistant_tokens": row["features"].get("assistant_tokens")})

        _fields.update({"assistant_text": row["features"].get("assistant_text")})

        _built.append(
            LabeledTurn(
                features=TurnFeatures(**_fields),
                append_tokens=int(row["append_tokens"]),
                wait_s=None if row.get("wait_s") is None else float(row["wait_s"]),
            )
        )

    turns = tuple(_built)

    return SessionRecord(
        session_id=payload["session_id"],
        benchmark=payload["benchmark"],
        initial_tokens=int(payload["initial_tokens"]),
        final_tokens=int(payload["final_tokens"]),
        has_real_waits=bool(payload["has_real_waits"]),
        turns=turns,
    )


def save_sessions_jsonl(path: Path, sessions: Iterable[SessionRecord]) -> int:
    """Write normalized sessions to a JSONL file.

    Args:
        path: Output JSONL file path.
        sessions: Normalized sessions to serialize.

    Returns:
        Number of sessions written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for session in sessions:
            handle.write(json.dumps(session_to_dict(session), ensure_ascii=True) + "\n")
            count += 1
    return count


def load_sessions_jsonl(path: Path) -> list[SessionRecord]:
    """Read normalized sessions from a JSONL file.

    Args:
        path: Path produced by ``save_sessions_jsonl``.

    Returns:
        List of ``SessionRecord`` objects in file order.
    """
    sessions: list[SessionRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                sessions.append(session_from_dict(json.loads(stripped)))
    return sessions
