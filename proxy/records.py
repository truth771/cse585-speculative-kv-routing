"""Define the proxy's JSONL event schema and machine-readable reasons.

The writer adds run and session metadata to the payload supplied by each
producer. Infinite routing cutoffs are written as JSON null.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from enum import StrEnum
from math import isinf
from pathlib import Path
from typing import Any

from common.util import JsonlWriter, now


class Reason(StrEnum):
    """Identify a route, staging decision, or rejected event."""

    INITIAL = "initial"
    SHORT = "short"
    STAGED = "staged"
    HANDLE_VALID = "handle_valid"
    HANDLE_EXPIRED = "handle_expired"
    NO_HANDLE = "no_handle"
    PREFIX_MISMATCH = "prefix_mismatch"

    COLD_START = "cold_start"
    BELOW_THRESHOLD = "below_threshold"
    WAIT_TOO_SHORT = "wait_too_short"
    P_INFLIGHT_CAP = "p_inflight_cap"

    RESPONSE_NOT_READY = "response_not_ready"
    STALE_EVENT = "stale_event"
    UNKNOWN_SESSION = "unknown_session"

    M_ZERO = "m_zero"
    POLICY = "policy"
    NON_TOOL = "non_tool"
    INLINE = "inline"
    WARMUP_FAILED = "warmup_failed"
    WARMUP_LATE = "warmup_late"


class HandleState(StrEnum):
    """Describe access to a held D handle when routing."""

    ABSENT = "absent"
    VALID = "valid"
    EXPIRED = "expired"
    TAKEN = "taken"


class StageState(StrEnum):
    """Identify an observable warm-up lifecycle state."""

    SKIPPED = "SKIPPED"
    INFLIGHT = "INFLIGHT"
    READY = "READY"
    FAILED = "FAILED"

    USED = "USED"
    UNUSED = "UNUSED"
    FALLBACK = "FALLBACK"
    ABANDONED = "ABANDONED"


@dataclass
class WorkerPhase:
    """Record the worker exchange, from send to completion or failure.

    Attributes:
        instance: Configured worker name.
        role: Worker operation, prefill, decode, or warm-up.
        kv_in: Summarized inbound transfer params.
        kv_out: Summarized outbound transfer params.
        t_send: Proxy clock at send.
        t_first_chunk: Proxy clock at the first response chunk.
        t_done: Proxy clock at response completion.
        prompt_tokens: Worker-reported prompt length.
        cached_tokens: Worker-reported cache hit length.
        status: HTTP status.
        error: Error description if the exchange failed.
    """

    instance: str
    role: str
    kv_in: dict[str, Any] | None = None
    kv_out: dict[str, Any] | None = None

    t_send: float | None = None
    t_first_chunk: float | None = None
    t_done: float | None = None

    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    status: int | None = None
    error: str | None = None


@dataclass
class RequestRecord:
    """Record a completion decision and its worker outcomes.

    Attributes:
        request_id: Request correlation ID.
        turn_idx: Zero-based request index.
        request_kind: Initial, resume, or final.
        prompt_len: Total prompt tokens.
        n: Actual appended tokens.
        m_h: Missing tokens covered by a handle.
        m_r: Remaining missing prefix tokens.
        route: Route label.
        route_reason: Reason for the route.
        decode_worker: Decoder selected for the completion.
        b: Load on the selected decoder at the routing decision.
        l_star_0: Staged threshold in tokens.
        l_star_m: Unstaged threshold in tokens. With ``preserve_reactive_routing`` it is taken at the miss without
            warm-up coverage, as applied.
        handle_state: Handle state at dispatch.
        handle_covered_tokens: Token count reported by D.
        staging_state: Warm-up disposition.
        late_wait_s: Time spent waiting for an in-flight warm-up.
        reuse_expected: Expected aligned P cache hits.
        reuse_cached: P cache hits reported by the worker.
        reuse_miss: Whether P reported fewer hits than expected.
        phases: Ordered worker exchanges.
        t_recv: Proxy clock at request receipt.
        t_done: Proxy clock when the request completed.
        error: Request failure, if any.
    """

    request_id: str
    turn_idx: int | None
    request_kind: str | None
    prompt_len: int | None
    n: int | None
    m_h: int = 0
    m_r: int = 0

    route: str = "P>D"
    route_reason: str = Reason.INITIAL
    b: int = 0
    l_star_0: float | None = None
    l_star_m: float | None = None
    handle_state: HandleState = HandleState.ABSENT
    handle_covered_tokens: int = 0

    staging_state: StageState | None = None
    late_wait_s: float = 0.0
    reuse_expected: int | None = None
    reuse_cached: int | None = None
    reuse_miss: bool = False

    phases: list[WorkerPhase] = field(default_factory=list)
    t_recv: float = 0.0
    t_done: float | None = None
    error: str | None = None
    decode_worker: str | None = None


@dataclass
class ToolCallRecord:
    """Record the staging decision for a received tool event.

    Attributes:
        turn_idx: Response index that issued the tool call.
        prefix_len: Expected total prefix tokens.
        n_observations: Number of observations reported.
        categories: Category of each observation, if any.
        category_source: Predictor history selection.
        history_n: Selected history length.
        p_long: Estimated probability of a long append.
        wait_q50_s: Median of the selected wait distribution.
        wait_cover_prob: Probability the wait covers staging.
        decision: Whether the warm-up was dispatched.
        reason: Decision or rejection code.
        mode: Effective warm-up mode.
        decode_worker: Decoder assigned to the session at the staging decision.
        b: Load on that decoder at the staging decision.
        l_star_0: Staged cutoff used by the policy, in tokens; none if not used.
            An unreachable cutoff is infinity and is written as JSON null.
        m_h: Missing tokens covered by a handle.
        m_r: Remaining missing tokens.
        truth_new_tokens: Actual append length supplied for evaluation.
        truth_wait_s: Actual replay wait supplied for evaluation.
    """

    turn_idx: int
    prefix_len: int
    n_observations: int
    categories: list[str | None]

    category_source: str | None = None
    history_n: int | None = None
    p_long: float | None = None
    wait_q50_s: float | None = None
    wait_cover_prob: float | None = None

    decision: bool = False
    reason: str = Reason.POLICY
    mode: str | None = None
    b: int | None = None
    l_star_0: float | None = None

    m_h: int = 0
    m_r: int = 0
    truth_new_tokens: int | None = None
    truth_wait_s: float | None = None
    decode_worker: str | None = None


@dataclass
class StagingLog:
    """Record one closed warm-up and its worker outcome.

    Attributes:
        staging_id: Warm-up request ID.
        turn_idx: Response index that issued the tool call.
        mode: Effective warm-up mode.
        t_decide: Decision time on the proxy clock.
        t_send: Dispatch time on the proxy clock.
        t_done: Worker completion time on the proxy clock.
        status: Worker outcome, independently of reuse.
        final_state: Terminal disposition.
        http_status: Worker HTTP status.
        error: Error description.
        prompt_tokens: Worker-reported prompt length.
        cached_tokens: Worker-reported cache hits.
        handle_consumed: Whether dispatch took a D handle.
        p_lease_unused: Whether a P lease was returned but not read.
        wasted_compute_tokens: Locally computed tokens from unused or
            abandoned warm-ups, or none if worker usage is unavailable.
        wasted_transfer_tokens: Zero when no unused transfer is possible,
            otherwise none because worker usage does not attribute transfers.
    """

    staging_id: str
    turn_idx: int
    mode: str
    t_decide: float
    t_send: float | None = None
    t_done: float | None = None

    status: str | None = None
    final_state: StageState | None = None
    http_status: int | None = None
    error: str | None = None
    prompt_tokens: int | None = None
    cached_tokens: int | None = None

    handle_consumed: bool = False
    p_lease_unused: bool = False
    wasted_compute_tokens: int | None = 0
    wasted_transfer_tokens: int | None = 0


@dataclass(frozen=True)
class PredictorUpdate:
    """Record the turn outcome available after the resume's decision.

    Attributes:
        turn_idx: Tool event's response index.
        categories: Position-matched categories.
        append_tokens: Tokens the resume appended to the stored prefix.
        wait_s: Observed tool wait.
    """

    turn_idx: int
    categories: list[str | None]
    append_tokens: int
    wait_s: float


@dataclass(frozen=True)
class PredictorPreload:
    """Record the provenance of the predictor's starting history.

    Attributes:
        history_file: Path to the history JSONL.
        benchmark: Training workload.
        source_sha256: Digest of the source traces.
        n_turns: Number of training turns loaded.
        n_training_sessions: Number of sessions in the training split.
        latency_scale: Multiplier applied to training waits.
    """

    history_file: str
    benchmark: str
    source_sha256: str
    n_turns: int
    n_training_sessions: int
    latency_scale: float


@dataclass(frozen=True)
class Load:
    """Sample prefill work and mean load across decode workers.

    Attributes:
        b: Mean active requests per decode worker.
        p_inflight: Outstanding P prefills and warm-ups.
    """

    b: float
    p_inflight: int


@dataclass(frozen=True)
class DecodeAdmission:
    """Record the queue wait and token reservation for a dispatched request."""

    request_id: str
    request_kind: str
    reserved_tokens: int
    wait_s: float


@dataclass(frozen=True)
class SessionEnd:
    """Record session teardown.

    Attributes:
        status: Replayer's terminal status.
        known: Whether this session existed.
        open_staging: Number of open warm-up records before teardown.
    """

    status: str
    known: bool
    open_staging: int


@dataclass(frozen=True)
class ProxyDrained:
    """Confirm that proxy shutdown drained warm-ups and closed worker I/O."""


_Record = (
    RequestRecord
    | ToolCallRecord
    | StagingLog
    | PredictorUpdate
    | PredictorPreload
    | Load
    | DecodeAdmission
    | SessionEnd
    | ProxyDrained
)
_EVENTS: dict[type[_Record], str] = {
    RequestRecord: "request",
    ToolCallRecord: "tool_call",
    StagingLog: "staging",
    PredictorUpdate: "predictor_update",
    PredictorPreload: "predictor_preload",
    Load: "load",
    DecodeAdmission: "decode_admission",
    SessionEnd: "session_end",
    ProxyDrained: "proxy_drained",
}


class DecisionLog:
    """Write typed records with common run and session metadata."""

    def __init__(self, path: str | Path | None, run_id: str, policy: str, clock: Callable[[], float] = now) -> None:
        """Open an optional append-only log for one run and policy.

        Args:
            path: Log file, or None to discard records.
            run_id: Run correlation ID.
            policy: Policy name written with each record.
            clock: Source of the ``t`` timestamp; the simulator passes its simulated clock.
        """
        self._writer = JsonlWriter(path)
        self._run_id = run_id
        self._policy = policy
        self._clock = clock

    def write(self, record: _Record, session_id: str | None = None) -> None:
        """Append one JSON object; represent an infinite threshold as null.

        Args:
            record: Payload matching an event in the proxy schema.
            session_id: Session ID, omitted for run-level events.
        """
        fields = asdict(record)
        for key in ("l_star_0", "l_star_m"):
            if (value := fields.get(key)) is not None and isinf(value):
                fields[key] = None
        self._writer.write(
            {
                "event": _EVENTS[type(record)],
                "t": self._clock(),
                "run_id": self._run_id,
                "policy": self._policy,
                "session_id": session_id,
                **fields,
            }
        )

    def close(self) -> None:
        """Close the underlying log file."""
        self._writer.close()


_ENVELOPE = frozenset({"event", "t", "run_id", "policy", "session_id"})
_ENUM_FIELDS: dict[str, type[StrEnum]] = {
    "route_reason": Reason,
    "reason": Reason,
    "handle_state": HandleState,
    "staging_state": StageState,
    "final_state": StageState,
}


def validate_row(row: object) -> list[str]:
    """Check one logged JSON row against the decision-log schema.

    A valid row has the writer's envelope fields, a known ``event``, exactly the
    fields of that event's record type, and valid enum values where the schema
    uses enums.

    Args:
        row: One parsed line of ``proxy.jsonl``.

    Returns:
        Problems found; empty when the row matches the schema.
    """
    if not isinstance(row, dict):
        return ["row is not an object"]
    by_name = {name: record for record, name in _EVENTS.items()}
    record_type = by_name.get(str(row.get("event")))
    if record_type is None:
        return [f"unknown event {row.get('event')!r}"]

    expected = _ENVELOPE | {f.name for f in fields(record_type)}
    problems = []
    if missing := sorted(expected - row.keys()):
        problems.append(f"{row['event']}: missing {missing}")
    if extra := sorted(row.keys() - expected):
        problems.append(f"{row['event']}: unexpected {extra}")
    for key, enum in _ENUM_FIELDS.items():
        value = row.get(key)
        if key in expected and value is not None and value not in {member.value for member in enum}:
            problems.append(f"{row['event']}: {key}={value!r} is not a {enum.__name__}")
    return problems
