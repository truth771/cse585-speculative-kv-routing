"""Define the inputs, outputs, and rules shared by the routing policies.

Policies consume immutable snapshots and return decisions. The server owns
session changes and executes the selected route. Warm-up predictions do not
replace the actual append length used at resume.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from statistics import median
from typing import Any, ClassVar

from proxy.cost import CostModel, StageInputs
from proxy.records import HandleState, Reason, StageState


class Phase(StrEnum):
    """Identify a worker phase in a route plan."""

    PREFILL = "prefill"
    DECODE = "decode"


@dataclass(frozen=True)
class RoutePlan:
    """Describe worker order and D-handle use for a completion.

    Attributes:
        label: Public route label.
        reason: Reason the policy chose the route.
        thresholds: Staged and unstaged append thresholds, if evaluated.
    """

    label: str
    reason: Reason
    thresholds: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        """Reject a label that does not describe a supported worker sequence.

        Raises:
            ValueError: If the operation fails.
        """
        if self.label not in {"P>D", "D>P>D", "D", "Pstaged>D"}:
            raise ValueError(f"unknown route: {self.label}")

    @property
    def phases(self) -> tuple[Phase, ...]:
        """Return the ordered HTTP calls; the first D in ``D>P>D`` is a KV source.

        Returns:
            Result of phases.
        """
        return (Phase.DECODE,) if self.label == "D" else (Phase.PREFILL, Phase.DECODE)


@dataclass(frozen=True)
class ValidatedRequest:
    """Hold the routing inputs validated by the request handler.

    Attributes:
        kind: Initial, resume, or final request.
        n: Actual appended tokens.
        m_h: Missing tokens covered by the D handle.
        m_r: Remaining missing prefix tokens.
        b: Current decode batch.
        handle_state: D handle state.
        staging_state: Worker progress for the previous turn's warm-up, if any.
        prefix_mismatch: Whether reuse was invalidated.
        unstaged_miss: ``(m_h, m_r)`` without the P coverage that warm-ups added, the miss reactive would see.
            None means the same as ``(m_h, m_r)``.
    """

    kind: str
    n: int
    m_h: int = 0
    m_r: int = 0
    b: int = 0

    handle_state: HandleState = HandleState.ABSENT
    staging_state: StageState | None = None
    prefix_mismatch: bool = False
    unstaged_miss: tuple[int, int] | None = None


@dataclass(frozen=True)
class OracleTruth:
    """Hold replay ground truth visible only to the oracle policy.

    Attributes:
        new_tokens: Exact appended length.
        wait_s: Scaled replay tool wait.
    """

    new_tokens: int
    wait_s: float


@dataclass(frozen=True)
class ToolEvent:
    """Hold the inputs a policy needs to decide whether to stage.

    Attributes:
        categories: Position-matched tool categories.
        b: Decode batch at decision time.
        m_h: Missing prefix tokens covered by a valid D handle.
        m_r: Remaining missing tokens.
        mode: Eligible warm-up mechanism.
        oracle: Ground truth, available only to oracle.
        t_pred_s: Time elapsed since the tool call reached the proxy.
        session_id: Active proxy session identifier.
        turn_idx: Zero-based turn index within the session.
        source: Benchmark slug associated with the session.
        tool_calls: Normalized tool metadata dictionaries in observation order.
        prefix_len: Accumulated prompt token length at tool-call time.
        assistant_tokens: Assistant generation length for this turn, if known.
        unstaged_miss: ``(m_h, m_r)`` without the P coverage that earlier warm-ups added, or None if the same.
    """

    categories: tuple[str | None, ...]
    b: int
    m_h: int
    m_r: int
    mode: str
    oracle: OracleTruth | None = None
    t_pred_s: float = 0.0

    session_id: str = ""
    turn_idx: int = 0
    source: str = ""
    tool_calls: tuple[dict[str, Any], ...] = ()
    prefix_len: int | None = None
    assistant_tokens: int | None = None
    unstaged_miss: tuple[int, int] | None = None


@dataclass(frozen=True)
class StageDecision:
    """Hold a pure staging decision and the estimates that explain it.

    Attributes:
        stage: Whether to request a warm-up.
        reason: Decision reason code.
        mode: Requested warm-up mechanism.
        source: Predictor history source.
        history_n: Number of entries in the selected history.
        p_long: Estimated probability of a long append.
        wait_q50_s: Median estimated tool wait.
        wait_cover_prob: Estimated probability of covering the warm-up.
        l_star_0: Staged cutoff used to classify appends, in tokens.
    """

    stage: bool
    reason: Reason
    mode: str | None = None

    source: str | None = None
    history_n: int | None = None
    p_long: float | None = None
    wait_q50_s: float | None = None
    wait_cover_prob: float | None = None
    l_star_0: float | None = None

    @classmethod
    def no(cls, reason: Reason = Reason.POLICY, *, l_star_0: float | None = None) -> StageDecision:
        """Return a decision that does not request a warm-up.

        Args:
            reason: Decision reason.
            l_star_0: L star 0.

        Returns:
            Result of no.
        """
        return cls(False, reason, l_star_0=l_star_0)


class Policy(ABC):
    """Provide worker-independent decisions without mutating session state."""

    name: ClassVar[str]

    @abstractmethod
    def route(self, req: ValidatedRequest) -> RoutePlan:
        """Return the route given the validated per-request snapshot.

        Args:
            req: Req.

        Returns:
            Result of route.
        """

    def decide_staging(self, event: ToolEvent) -> StageDecision:
        """Return the default no-staging decision.

        Args:
            event: Matched tool event.

        Returns:
            Result of decide staging.
        """
        return StageDecision.no()


class StagingPolicy(Policy):
    """Share actual-length resume routing across policies that can stage.

    Bind the final-route thresholds.

    Args:
        cost: Cost model.
        preserve_reactive_routing: Preserve reactive routing.
    """

    def __init__(self, cost: CostModel, *, preserve_reactive_routing: bool = False) -> None:
        self.cost = cost
        self.preserve_reactive_routing = preserve_reactive_routing

    def staging_threshold(self, event: ToolEvent) -> float:
        """Return the append cutoff used to decide staging, which matches the staged route's cutoff.

        Args:
            event: Matched tool event.

        Returns:
            Result of staging threshold.
        """
        if self.preserve_reactive_routing:
            return self.cost.final_thresholds(event.b, *(event.unstaged_miss or (event.m_h, event.m_r)))[1]
        return self.cost.final_thresholds(event.b, event.m_h, event.m_r)[0]

    def route(self, req: ValidatedRequest) -> RoutePlan:
        """Return the route given the actual append and staging state.

        Args:
            req: Req.

        Returns:
            Result of route.
        """
        return final_route(self.cost, req, preserve_reactive_routing=self.preserve_reactive_routing)


def estimated_decision(
    cost: CostModel,
    event: ToolEvent,
    p_long: float,
    waits_s: tuple[float, ...],
    source: str,
    history_n: int,
    *,
    l_star_0: float,
) -> StageDecision:
    """Score empirical or oracle estimates using the same staging cost model.

    Args:
        cost: Cost model.
        event: Matched tool event.
        p_long: P long.
        waits_s: Waits s.
        source: Benchmark or request source.
        history_n: History n.
        l_star_0: L star 0.

    Returns:
        Result of estimated decision.
    """
    if not waits_s:
        return StageDecision(False, Reason.COLD_START, event.mode, source, history_n, p_long, l_star_0=l_star_0)

    inputs = StageInputs(
        b=event.b,
        m_h=event.m_h,
        m_r=event.m_r,
        p_long=p_long,
        waits_s=waits_s,
        mode=event.mode,
        t_pred_s=event.t_pred_s,
    )

    stage, reason = cost.should_stage(inputs)

    stage_s, _ = cost.staging_cost(event.b, event.m_h, event.m_r, event.mode)
    cover = sum(wait_s >= event.t_pred_s + stage_s for wait_s in waits_s) / len(waits_s)

    return StageDecision(stage, reason, event.mode, source, history_n, p_long, median(waits_s), cover, l_star_0)


def initial_route(req: ValidatedRequest) -> RoutePlan | None:
    """Return a compulsory fresh prefill for first or mismatched requests.

    Args:
        req: Req.

    Returns:
        Result of initial route.
    """
    if req.prefix_mismatch:
        return RoutePlan("P>D", Reason.PREFIX_MISMATCH)

    if req.kind == "initial":
        return RoutePlan("P>D", Reason.INITIAL)
    return None


def offload(req: ValidatedRequest, thresholds: tuple[float, float] | None = None) -> RoutePlan:
    """Return the offload route for the available handle state.

    Args:
        req: Req.
        thresholds: Thresholds.

    Returns:
        Result of offload.
    """
    if req.handle_state == HandleState.VALID:
        return RoutePlan("D>P>D", Reason.HANDLE_VALID, thresholds)
    return RoutePlan("P>D", Reason.NO_HANDLE, thresholds)


def final_route(
    cost: CostModel, req: ValidatedRequest, *, staging: bool = True, preserve_reactive_routing: bool = False
) -> RoutePlan:
    """Select a resume route using actual tokens and the staging outcome.

    With ``preserve_reactive_routing``, staging never changes which resumes offload: every cutoff is ``L*`` at the
    miss reactive would see (``unstaged_miss``), not at the smaller miss that warm-ups left on P.

    Args:
        cost: Cost model.
        req: Req.
        staging: Staging manager.
        preserve_reactive_routing: Preserve reactive routing.

    Returns:
        Result of final route.
    """
    if compulsory := initial_route(req):
        return compulsory

    thresholds = cost.final_thresholds(req.b, req.m_h, req.m_r)
    l_star_0, l_star_m = thresholds
    if preserve_reactive_routing and req.unstaged_miss is not None:
        l_star_m = cost.final_thresholds(req.b, *req.unstaged_miss)[1]
        thresholds = (l_star_0, l_star_m)

    if staging and req.staging_state in (StageState.INFLIGHT, StageState.READY, StageState.FAILED):
        cutoff = l_star_m if preserve_reactive_routing else l_star_0
        if req.n < cutoff:
            return RoutePlan("D", Reason.SHORT, thresholds)
        if req.staging_state == StageState.FAILED:
            return RoutePlan("P>D", Reason.WARMUP_FAILED, thresholds)
        return RoutePlan("Pstaged>D", Reason.STAGED, thresholds)

    if req.n < l_star_m:
        return RoutePlan("D", Reason.SHORT, thresholds)
    return offload(req, thresholds)
