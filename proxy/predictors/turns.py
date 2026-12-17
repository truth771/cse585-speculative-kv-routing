"""Turn the proxy predictors learn from: planning trace sessions and loading turn files.

Every offline consumer gets its labeled turns here. ``plan_sessions`` plans trace
sessions with the replay planner and builds each ``LabeledTurn`` once, with the
features the live proxy sees before a tool returns. ``SessionRecord`` is the session
container and its JSONL format. ``load_turns`` reads trace, normalized and history
files into a flat list of labeled turns.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, TypedDict

from common import util
from proxy.category import category_key, source_benchmark
from proxy.predictor import TurnContext, validate_history_file, validate_wait
from proxy.predictors.base import LabeledTurn, validate_offline_turn
from proxy.predictors.models import evenly_sampled
from replayer import session, tokens
from traces import schema


@dataclass(frozen=True)
class PlannerSettings:
    """Specify the replay inputs that affect turn lengths and waits.

    Attributes:
        max_model_len: Context limit in tokens, before reserving the margin.
        margin_tokens: Tokens reserved for generation or replay overhead.
        filler_corpus: Optional corpus for observations without text.
        filler_seed: Seed for filler token IDs.

    Raises:
        ValueError: If ``max_model_len`` is not a positive integer or
            ``margin_tokens`` is not in ``[0, max_model_len)``.
    """

    max_model_len: int
    margin_tokens: int
    filler_corpus: Path | None
    filler_seed: int

    def __post_init__(self) -> None:
        """Reject a context limit or margin the planner cannot use."""
        if type(self.max_model_len) is not int or self.max_model_len <= 0:
            raise ValueError("max_model_len must be a positive integer")
        if type(self.margin_tokens) is not int or not 0 <= self.margin_tokens < self.max_model_len:
            raise ValueError("margin_tokens must be nonnegative and below max_model_len")


# Settings of the checked-in turn exports and the local captured traces.
CAPTURE_SETTINGS = PlannerSettings(max_model_len=40960, margin_tokens=0, filler_corpus=None, filler_seed=0)

# Settings of the pretraining command, which plans trace files with a margin.
PRETRAIN_SETTINGS = PlannerSettings(max_model_len=40960, margin_tokens=512, filler_corpus=None, filler_seed=0)


class TokenizerIdentity(TypedDict):
    """Identify the tokenizer and template options declared by the traces."""

    name: str
    revision: str | None
    chat_template_kwargs: dict[str, Any] | None


class PlannerProvenance(TypedDict):
    """Identify planning inputs, using content hashes for relocatable files."""

    category_source: Literal["session.source"]
    max_model_len: int
    margin_tokens: int
    filler_seed: int
    filler_corpus_sha256: str | None
    tokenizer: TokenizerIdentity | None


def _tokenizer_identity(trace_session: schema.Session) -> TokenizerIdentity:
    """Extract the tokenizer name, revision, and template options of one trace session."""
    return {
        "name": trace_session.tokenizer,
        "revision": trace_session.meta.get("tokenizer_revision"),
        "chat_template_kwargs": trace_session.chat_template_kwargs,
    }


def _trace_tokenizer(sessions: Sequence[schema.Session]) -> TokenizerIdentity | None:
    """Return the one tokenizer identity shared by ``sessions``, or ``None`` if there are none.

    Raises:
        ValueError: If the sessions mix tokenizers, tokenizer revisions or chat templates.
    """
    if not sessions:
        return None

    identity = _tokenizer_identity(sessions[0])
    if any(_tokenizer_identity(trace_session) != identity for trace_session in sessions):
        raise ValueError("trace mixes tokenizers, tokenizer revisions or chat templates")

    return identity


def planner_provenance(sessions: Sequence[schema.Session], settings: PlannerSettings) -> PlannerProvenance:
    """Fingerprint the settings and resources needed to reproduce planned turns.

    Args:
        sessions: All sessions from one source trace file.
        settings: Planner inputs to record in the split manifest.

    Returns:
        The planner settings, resource digests, and shared trace tokenizer.

    Raises:
        ValueError: If the sessions mix tokenizers.
    """
    return {
        "category_source": "session.source",
        "max_model_len": settings.max_model_len,
        "margin_tokens": settings.margin_tokens,
        "filler_seed": settings.filler_seed,
        "filler_corpus_sha256": util.sha256_file(settings.filler_corpus)
        if settings.filler_corpus is not None
        else None,
        "tokenizer": _trace_tokenizer(sessions),
    }


@dataclass(frozen=True)
class SessionRecord:
    """Represent a complete session of labeled turns for offline predictor use.

    Attributes:
        session_id: Unique session identifier.
        benchmark: Workload slug for this session.
        initial_tokens: Initial prompt tokens before the first turn.
        final_tokens: Final generation budget at session end.
        has_real_waits: Whether ``wait_s`` reflects real recorded durations.
        turns: Ordered labeled turns of the session.
        truncated: Whether the planner's context budget omitted trailing turns.
    """

    session_id: str
    benchmark: str
    initial_tokens: int
    final_tokens: int
    has_real_waits: bool
    turns: tuple[LabeledTurn, ...]
    truncated: bool = False


def plan_sessions(
    sessions: Sequence[schema.Session],
    settings: PlannerSettings,
    *,
    tokenizer: str | None = None,
    benchmark: str | None = None,
) -> Iterator[SessionRecord]:
    """Plan trace sessions and yield them with their labeled turns, in trace order.

    The sessions must share one tokenizer identity. Sessions that do not fit the
    context budget are skipped. Waits are the recorded, unscaled values. Each turn's
    categories come from ``proxy.category.category_key`` over the planned tool calls,
    ``prefix_tokens`` accumulates the planned prompt, and a tool call whose input
    length was not recorded gets the length of its raw arguments.

    Args:
        sessions: Converted trace sessions.
        settings: Planner inputs that determine append lengths and waits.
        tokenizer: Tokenizer name to use instead of the traces' own. The traces'
            revision applies only when the name is the traces' own.
        benchmark: Benchmark stored on every record. Defaults to the benchmark of
            each session's source.

    Yields:
        One record per session that fits the context budget.

    Raises:
        ValueError: If the sessions mix tokenizers.
    """
    identity = _trace_tokenizer(sessions)
    if identity is None:
        return

    name = tokenizer or identity["name"]
    chat_tokenizer = tokens.ChatTokenizer(
        name,
        settings.filler_corpus,
        settings.filler_seed,
        revision=identity["revision"] if name == identity["name"] else None,
        chat_template_kwargs=identity["chat_template_kwargs"],
    )

    for trace_session in sessions:
        try:
            plan = session.plan_session(trace_session, chat_tokenizer, settings.max_model_len, settings.margin_tokens)
        except session.DroppedSession:
            continue

        session_benchmark = benchmark or source_benchmark(trace_session.source)
        prefix = len(plan.initial_ids)
        turns = []

        for turn_plan, raw_turn in zip(plan.turns, trace_session.turns, strict=False):
            prefix += turn_plan.max_tokens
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

            features = TurnContext(
                session_id=trace_session.session_id,
                turn_idx=turn_plan.turn_idx,
                benchmark=session_benchmark,
                categories=tuple(category_key(trace_session.source, call) for call in turn_plan.tool_calls),
                tool_calls=calls,
                prefix_tokens=prefix,
                assistant_tokens=turn_plan.max_tokens,
                assistant_text=raw_turn.assistant_text,
            )

            append_tokens = len(turn_plan.segment_ids)
            turns.append(LabeledTurn(features, append_tokens, turn_plan.wait_s))
            prefix += append_tokens

        yield SessionRecord(
            session_id=trace_session.session_id,
            benchmark=session_benchmark,
            initial_tokens=len(plan.initial_ids),
            final_tokens=plan.final_max_tokens,
            has_real_waits=True,
            turns=tuple(turns),
            truncated=plan.truncated,
        )


def _optional_int(value: object, name: str) -> int | None:
    """Validate an optional nonnegative integer field."""
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer or None")
    return value


def _optional_str(value: object, name: str) -> str | None:
    """Validate an optional string field."""
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{name} must be a string or None")
    return value


def _turn_from_dict(session_row: Mapping[str, Any], turn_row: object, fallback_idx: int) -> LabeledTurn:
    """Deserialize and validate one turn dictionary inside a normalized session."""
    if not isinstance(turn_row, Mapping):
        raise ValueError("normalized turn must be an object")
    features = turn_row.get("features")
    if not isinstance(features, Mapping):
        raise ValueError("normalized turn missing features object")

    categories = features.get("categories")
    if not isinstance(categories, (list, tuple)):
        raise ValueError("features.categories must be a list")

    calls = features.get("tool_calls") or ()
    if not isinstance(calls, (list, tuple)) or any(not isinstance(call, Mapping) for call in calls):
        raise ValueError("features.tool_calls must be a list of objects")

    turn_idx = features.get("turn_idx", fallback_idx)
    if type(turn_idx) is not int or turn_idx < 0:
        raise ValueError("features.turn_idx must be a nonnegative integer")

    append_tokens = turn_row.get("append_tokens")
    if type(append_tokens) is not int or append_tokens < 0:
        raise ValueError("append_tokens must be a nonnegative integer")

    wait_s = turn_row.get("wait_s")
    labeled = LabeledTurn(
        features=TurnContext(
            session_id=str(features.get("session_id") or session_row.get("session_id") or ""),
            turn_idx=turn_idx,
            benchmark=str(features.get("benchmark") or session_row.get("benchmark") or ""),
            categories=tuple(categories),
            tool_calls=tuple(dict(call) for call in calls),
            prefix_tokens=_optional_int(features.get("prefix_tokens"), "prefix_tokens"),
            assistant_tokens=_optional_int(features.get("assistant_tokens"), "assistant_tokens"),
            assistant_text=_optional_str(features.get("assistant_text"), "assistant_text"),
        ),
        append_tokens=append_tokens,
        wait_s=None if wait_s is None else validate_wait(wait_s),
    )
    validate_offline_turn(labeled)
    return labeled


def session_to_dict(record: SessionRecord) -> dict[str, Any]:
    """Serialize a session into a JSON-compatible dictionary.

    Args:
        record: Session to serialize.

    Returns:
        The session's fields, with its turns as nested dictionaries.
    """
    return asdict(record)


def session_from_dict(payload: Mapping[str, Any]) -> SessionRecord:
    """Deserialize and validate a session written by ``session_to_dict``.

    A turn may omit its session ID, benchmark or index, which then come from the
    session or its position. Files written before ``truncated`` existed load with
    ``truncated=False``.

    Args:
        payload: Session dictionary.

    Returns:
        The session.

    Raises:
        ValueError: If a field or turn is missing or invalid.
    """
    raw_turns = payload.get("turns")
    if not isinstance(raw_turns, list):
        raise ValueError("session missing turns list")

    turns = tuple(_turn_from_dict(payload, row, idx) for idx, row in enumerate(raw_turns))
    session_id = payload.get("session_id")
    benchmark = payload.get("benchmark")
    if not isinstance(session_id, str) or not isinstance(benchmark, str):
        raise ValueError("session missing string session_id or benchmark")

    initial_tokens = _optional_int(payload.get("initial_tokens"), "initial_tokens")
    final_tokens = _optional_int(payload.get("final_tokens"), "final_tokens")
    if initial_tokens is None or final_tokens is None:
        raise ValueError("session missing initial_tokens or final_tokens")

    has_real_waits = payload.get("has_real_waits")
    return SessionRecord(
        session_id=session_id,
        benchmark=benchmark,
        initial_tokens=initial_tokens,
        final_tokens=final_tokens,
        has_real_waits=any(t.wait_s is not None for t in turns) if has_real_waits is None else bool(has_real_waits),
        turns=turns,
        truncated=bool(payload.get("truncated", False)),
    )


def save_sessions_jsonl(path: Path, sessions: Iterable[SessionRecord]) -> int:
    """Write sessions to a JSONL file, one per line.

    Args:
        path: Output file. Its parent directory is created.
        sessions: Sessions to serialize.

    Returns:
        Number of sessions written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in sessions:
            handle.write(json.dumps(session_to_dict(record), ensure_ascii=True) + "\n")
            count += 1
    return count


def load_sessions_jsonl(path: Path) -> list[SessionRecord]:
    """Read sessions from a JSONL file.

    Args:
        path: File produced by ``save_sessions_jsonl``.

    Returns:
        Sessions in file order.

    Raises:
        ValueError: If a row is not a valid session. The message names the file.
    """
    records = []
    for row in util.read_jsonl(path):
        if not isinstance(row, Mapping):
            raise ValueError(f"{path}: expected session object")
        try:
            records.append(session_from_dict(row))
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
    return records


def _detect_format(path: Path) -> str:
    """Identify whether ``path`` is a history, normalized, or trace JSONL file."""
    first_row = next(util.read_jsonl(path), None)
    if first_row is None:
        raise ValueError(f"{path}: empty JSONL file")
    if not isinstance(first_row, dict):
        raise ValueError(f"{path}: expected JSON object rows")

    if {"benchmark", "source_sha256", "train_session_ids"}.issubset(first_row.keys()):
        return "history"

    turns = first_row.get("turns")
    if isinstance(turns, list):
        has_feature_turns = bool(turns) and isinstance(turns[0], dict) and "features" in turns[0]
        has_normalized_header = "initial_tokens" in first_row and "final_tokens" in first_row
        if has_feature_turns or has_normalized_header:
            return "normalized"

    if (
        "final_len_tokens" in first_row
        or "initial_len_tokens" in first_row
        or "schema_version" in first_row
        or (isinstance(turns, list) and "tokenizer" in first_row and "source" in first_row)
    ):
        return "trace"

    raise ValueError(f"{path}: unrecognized JSONL format")


def _history_turns(path: Path, latency_scale: float) -> list[LabeledTurn]:
    """Read labeled turns from a validated training history file."""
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


def _scaled(turn: LabeledTurn, latency_scale: float) -> LabeledTurn:
    """Return ``turn`` with its recorded wait multiplied by ``latency_scale``."""
    if turn.wait_s is None:
        return turn
    return replace(turn, wait_s=validate_wait(turn.wait_s * latency_scale))


def load_turns(
    paths: Sequence[Path],
    *,
    latency_scale: float = 1.0,
    max_turns: int | None = None,
    tokenizer: str | None = None,
    settings: PlannerSettings = PRETRAIN_SETTINGS,
) -> list[LabeledTurn]:
    """Load labeled turns from trace, normalized or history JSONL files.

    The format of each file is detected from its first row.

    Args:
        paths: Input JSONL files, in any supported format.
        latency_scale: Finite, nonnegative multiplier applied to waits.
        max_turns: Optional cap, applied by sampling the turns evenly.
        tokenizer: Optional tokenizer name that overrides the one in trace files.
        settings: Planner inputs for trace files.

    Returns:
        Validated turns in file order.

    Raises:
        ValueError: If an argument, file format, or turn record is invalid.
    """
    scale = validate_wait(latency_scale)
    if max_turns is not None and (type(max_turns) is not int or max_turns <= 0):
        raise ValueError("max_turns must be a positive integer")

    turns: list[LabeledTurn] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            raise ValueError(f"input file not found: {path}")

        match _detect_format(path):
            case "history":
                turns.extend(_history_turns(path, scale))
            case "normalized":
                turns.extend(_scaled(turn, scale) for record in load_sessions_jsonl(path) for turn in record.turns)
            case _:
                planned = plan_sessions(schema.load_sessions(path), settings, tokenizer=tokenizer)
                turns.extend(_scaled(turn, scale) for record in planned for turn in record.turns)

    return list(turns if max_turns is None else evenly_sampled(turns, max_turns))
