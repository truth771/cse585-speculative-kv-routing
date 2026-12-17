"""Shared interface, session container, and helpers for lab predictor designs.

Each predictor consumes an immutable ``proxy.predictor.TurnContext``, returns a standard
``proxy.predictor.Estimate``, and learns only after its prediction is scored.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from analysis.predictor_split import is_training_session
from proxy.predictor import Estimate, TurnContext
from proxy.predictors.base import LabeledTurn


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
    def predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Estimate long-append probability and waits without mutating state.

        Args:
            turn: Pre-return features for the pending turn.
            threshold_tokens: Inclusive append-length threshold ``L*_0(b)``.

        Returns:
            An ``Estimate`` compatible with the proxy cost model.
        """

    @abstractmethod
    def update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Record the observed outcome of a turn after prediction.

        Args:
            turn: Pre-return features for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None`` if unrecorded.
        """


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


def command_signature(turn: TurnContext) -> str:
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
                features=TurnContext(**_fields),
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
