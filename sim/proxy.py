"""Simulate the routing proxy on the engine's clock.

The live proxy (``proxy/server.py`` and ``proxy/staging.py``) runs on HTTP and
asyncio. This module repeats its orchestration as simulator events and calls
the same pure code for every decision: ``proxy.policies`` for routes and
staging, ``proxy.cost`` for cutoffs and the resume wait limit,
``proxy.category`` for tool categories and ``proxy.records`` for the log.
Comments name the live method each step follows.

Decode-to-prefill handles are not modeled, so every missing prefix is
recomputed (``m_h`` is zero) and the only routes are ``D``, ``P>D`` and
``Pstaged>D``.

The live proxy has one prefill worker. With several, each session is assigned
the prefill worker with the least open context at its first request, as for
decoders, and keeps it so that staged KV is where its resume runs. The staging
in-flight cap and warm-up cancellation apply per prefill worker.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from itertools import count
from statistics import mean
from typing import Any

from vidur import (
    BaseEvent,
    BaseGlobalScheduler,
    Cluster,
    ControllerEvent,
    ReplicaScheduleEvent,
    Request,
    RequestArrivalEvent,
)

from common.config import resolve_path
from proxy.category import category_key
from proxy.cost import CostModel, effective_stage_mode
from proxy.policies import COST_POLICIES, make_policy
from proxy.policies.base import OracleTruth, Phase, RoutePlan, ToolEvent, ValidatedRequest
from proxy.predictor import PredictorProtocol, TurnContext
from proxy.predictors import make_predictor
from proxy.records import (
    DecisionLog,
    HandleState,
    Load,
    PredictorPreload,
    PredictorUpdate,
    ProxyDrained,
    Reason,
    RequestRecord,
    SessionEnd,
    StageState,
    StagingLog,
    ToolCallRecord,
    WorkerPhase,
)
from sim.config import SimSettings, request_delay_s

Events = list[BaseEvent]


@dataclass(frozen=True)
class Completion:
    """Describe one agentic completion as the replayer sends it.

    Attributes:
        session_id: Replay session ID.
        source: Trace source, used for tool categories.
        turn_idx: Zero-based request index.
        request_kind: ``initial``, ``resume`` or ``final``.
        prompt_len: Prompt tokens.
        new_tokens: Tokens appended since the previous committed prefix.
        max_tokens: Tokens to generate.
        observations: Kind and name of each observation appended by this request.
        cache_salt: Cache namespace of a repeated session copy.
    """

    session_id: str
    source: str
    turn_idx: int
    request_kind: str
    prompt_len: int
    new_tokens: int
    max_tokens: int
    observations: tuple[tuple[str, str | None], ...] = ()

    cache_salt: str | None = None


@dataclass(frozen=True)
class CompletionResult:
    """Report what the client observed for a completion.

    Attributes:
        token_times: Arrival time of each output token.
        route: Route label from the proxy's response header.
        cached_tokens: Decode worker's reported prompt cache hits.
        prompt_tokens: Decode worker's reported prompt length.
    """

    token_times: list[float]
    route: str
    cached_tokens: int | None
    prompt_tokens: int


@dataclass
class _MatchedToolEvent:
    """Track Matched Tool Event state."""

    received_at: float
    categories: tuple[str | None, ...]
    observations: tuple[tuple[str, str | None], ...]
    tool_calls: tuple[dict[str, Any], ...]
    prefix_len: int
    source: str
    assistant_tokens: int | None


@dataclass
class _Warmup:
    """Follow ``proxy.staging.Warmup``: one warm-up's worker state and log."""

    session_id: str
    worker: str
    fields: StagingLog
    prefix_tokens: int = 0
    cache_epoch: int = 0
    request: Request | None = None
    unstaged_miss: tuple[int, int] | None = None
    logged: bool = False

    waiter: Callable[[float], Events] | None = None

    @property
    def settled(self) -> bool:
        """Return whether any condition holds."""
        return self.fields.status is not None or self.fields.final_state is not None

    @property
    def progress(self) -> StageState:
        """Compute the progress."""
        match self.fields.status:
            case None:
                return StageState.INFLIGHT

            case "ready":
                return StageState.READY

            case "failed":
                return StageState.FAILED

            case _:
                return StageState.SKIPPED


@dataclass
class _Turn:
    """Track Turn state."""

    idx: int
    succeeded: bool = False
    tool_event: _MatchedToolEvent | None = None
    staging: _Warmup | None = None
    assistant_tokens: int | None = None


@dataclass
class _Session:
    """Follow ``proxy.session.SessionState`` with token counts instead of token IDs."""

    session_id: str
    source: str
    cache_key: str
    decode_worker: str
    prefill_worker: str
    turn: _Turn
    context_tokens: int
    prefix_tokens: int = 0

    p_len: int = 0
    prefill_len: int = 0
    cache_epoch: int = 0
    ended: bool = False

    def missing(self, *, warmups: bool = True) -> tuple[int, int]:
        """Return missing prefix tokens; without handles all of them are recomputed.

        ``warmups=False`` ignores P coverage added by warm-ups, giving the miss an unstaged policy would see.

        Args:
            warmups: Whether warmups is enabled.

        Returns:
            Zero and the difference.
        """
        covered = self.p_len if warmups else self.prefill_len
        return 0, self.prefix_tokens - min(self.prefix_tokens, covered)


@dataclass
class _Request:
    """Track one completion from receipt to the client's last token."""

    meta: Completion
    session: _Session
    turn: _Turn
    entry: RequestRecord
    on_done: Callable[[CompletionResult, float], Events]
    snapshot: ValidatedRequest | None = None
    warmup: _Warmup | None = None
    matched_event: _MatchedToolEvent | None = None

    wait_started_at: float = 0.0
    prefill: Request | None = None
    phases: dict[str, WorkerPhase] = field(default_factory=dict)


class SimProxy(BaseGlobalScheduler):
    """Route completions, stage during tool waits and log decisions.

    Load the policy and its routing table, and start with no sessions.

    Args:
        settings: Settings whose policy is read.
        cluster: Cluster whose configuration is read.
        log: Log used by this function.

    Raises:
        ValueError: The cost table's theta_r_tokens must match kv_recompute_threshold.
    """

    def __init__(self, settings: SimSettings, cluster: Cluster, log: DecisionLog) -> None:
        self.settings = settings
        self.cluster = cluster
        self.log = log
        self.block_size = cluster.config.replicas[0].block_size

        self.cost: CostModel | None = None
        if settings.policy in COST_POLICIES:
            assert settings.thresholds_file is not None
            self.cost = CostModel.load(settings.thresholds_file)
            if self.cost.theta_r_tokens != settings.theta_r_tokens:
                raise ValueError("the cost table's theta_r_tokens must match kv_recompute_threshold")

        self.predictor = self._predictor(settings.cfg) if settings.policy == "predictive" else None
        staging = settings.staging
        self.policy = make_policy(
            settings.policy,
            self.cost,
            self.predictor,
            preserve_reactive_routing=staging.preserve_reactive_routing if staging else False,
        )

        self.sessions: dict[str, _Session] = {}
        self.active = dict.fromkeys(settings.decoders, 0)
        self.p_inflight = dict.fromkeys(settings.prefills, 0)
        self._running_warmups: dict[int, _Warmup] = {}
        self._handlers: dict[int, tuple[Callable[[float], Events] | None, Callable[[float], Events]]] = {}
        self._ids = count()

    def _predictor(self, cfg: dict[str, Any]) -> PredictorProtocol:
        # Follows _Service.__init__ for the predictive policy.
        """Compute the predictor.

        Args:
            cfg: Configuration used by this function.

        Returns:
            The predictor.
        """
        settings = cfg.get("predictor") or {}
        online = bool(settings.get("online_adapt", True))
        predictor = make_predictor(
            settings.get("name", "baseline_empirical"),
            int(settings.get("min_history", 20)),
            float(settings.get("default_p_long", 0.0)),
            online_adapt=online,
        )

        scale = (cfg.get("replay") or {}).get("latency_scale", 1.0)
        if checkpoint := resolve_path(settings.get("checkpoint_file")):
            predictor.load_checkpoint(checkpoint, online_adapt=online, latency_scale=scale)
        if history := resolve_path(settings.get("history_file")):
            self.log.write(PredictorPreload(**predictor.preload(history, scale)))
        return predictor

    # Engine callbacks

    def on_first_token(self, request: Request, time: float) -> Events:
        """Dispatch to the handler of the request's phase.

        Args:
            request: Request whose identifier is read.
            time: Time passed to first.

        Returns:
            The on first token.
        """
        first, _ = self._handlers[request.id]
        return first(time) if first is not None else []

    def on_request_finished(self, request: Request, time: float) -> Events:
        """Dispatch to the handler of the request's phase.

        Args:
            request: Request whose identifier is read.
            time: Time passed to finished.

        Returns:
            The finished.
        """
        _, finished = self._handlers.pop(request.id)
        return finished(time)

    # Client events

    def complete(self, time: float, meta: Completion, on_done: Callable[[CompletionResult, float], Events]) -> Events:
        """Receive a completion and route it, following ``_Service.complete``.

        Args:
            time: Time passed to Request Record.
            meta: Meta whose session identifier is read.
            on_done: On done passed to Request.

        Returns:
            The complete.

        Raises:
            ValueError: Turn does not follow a committed turn.
        """
        session = self.sessions.get(meta.session_id)
        previous = session.turn if session is not None else None
        if meta.request_kind != "initial" and (session is None or previous is None or not previous.succeeded):
            raise ValueError(f"{meta.session_id} turn {meta.turn_idx} does not follow a committed turn")

        replayed = self.settings.placement.get(meta.session_id) if self.settings.placement else None
        if session is not None:
            decoder = session.decode_worker
        elif replayed is not None:
            decoder = replayed[0]
        else:
            decoder = self._least_loaded(self.settings.decoders, "decode_worker")

        entry = RequestRecord(
            request_id=f"sim-{next(self._ids)}",
            turn_idx=meta.turn_idx,
            request_kind=meta.request_kind,
            prompt_len=meta.prompt_len,
            n=meta.new_tokens,
            t_recv=time,
            decode_worker=decoder,
        )

        turn = _Turn(meta.turn_idx)
        if session is None:
            cache_key = meta.session_id if meta.cache_salt is None else f"{meta.session_id}|{meta.cache_salt}"
            prefill = (
                replayed[1] if replayed is not None else self._least_loaded(self.settings.prefills, "prefill_worker")
            )
            session = _Session(meta.session_id, meta.source, cache_key, decoder, prefill, turn, meta.prompt_len)

            self.sessions[meta.session_id] = session
        else:
            session.turn = turn
            session.context_tokens = meta.prompt_len

        req = _Request(meta, session, turn, entry, on_done)
        if previous is not None:
            req.warmup = previous.staging
            req.matched_event = previous.tool_event
            if req.matched_event is not None and meta.observations != req.matched_event.observations:
                raise ValueError("observations must match the previous tool_call by position")

        resume = meta.request_kind != "initial"
        m_h, m_r = session.missing() if resume else (0, 0)
        unstaged_miss = None
        if req.warmup is not None and req.warmup.unstaged_miss is not None:
            unstaged_miss = req.warmup.unstaged_miss
        elif resume:
            unstaged_miss = session.missing(warmups=False)

        req.snapshot = ValidatedRequest(
            meta.request_kind,
            meta.new_tokens,
            m_h,
            m_r,
            self.active[decoder],
            HandleState.ABSENT,
            req.warmup.progress if req.warmup else None,
            False,
            unstaged_miss,
        )

        entry.b, entry.m_h, entry.m_r, entry.handle_state = req.snapshot.b, m_h, m_r, HandleState.ABSENT

        plan = self.policy.route(req.snapshot)
        if req.warmup is not None:
            return self._settle_staging(time, req, plan)
        return self._dispatch(time, req, plan)

    def tool_call(
        self,
        time: float,
        session_id: str,
        turn_idx: int,
        prefix_len: int,
        tool_calls: list[dict[str, Any]],
        truth: OracleTruth,
    ) -> Events:
        """Match a tool event to its turn and consider staging, following ``_Service.tool_call``.

        Args:
            time: Time passed to Matched Tool Event.
            session_id: Session identifier passed to write.
            turn_idx: Turn index passed to Tool Call Record.
            prefix_len: Prefix len passed to Tool Call Record.
            tool_calls: Tool calls used by this function.
            truth: Truth whose new tokens is read.

        Returns:
            The events.
        """
        session = self.sessions.get(session_id)
        source = session.source if session is not None else ""
        calls = tuple(tool_calls)
        categories = [category_key(source, call) for call in calls]
        log = ToolCallRecord(turn_idx, prefix_len, len(categories), categories)
        log.truth_new_tokens, log.truth_wait_s = truth.new_tokens, truth.wait_s

        events: Events = []
        turn = session.turn if session is not None else None
        if session is None or turn is None:
            log.reason = Reason.UNKNOWN_SESSION
        elif turn.idx != turn_idx or turn.tool_event is not None or session.ended:
            log.reason = Reason.STALE_EVENT
        elif not turn.succeeded:
            log.reason = Reason.RESPONSE_NOT_READY

        elif session.prefix_tokens != prefix_len:
            log.reason = Reason.PREFIX_MISMATCH

        else:
            turn.tool_event = _MatchedToolEvent(
                time,
                tuple(categories),
                tuple((call["kind"], call["name"]) for call in calls),
                calls,
                prefix_len,
                source,
                turn.assistant_tokens,
            )

            if self.settings.staging is not None:
                events = self._stage_tool(time, session, turn, truth, log)

        self.log.write(log, session_id)
        return events

    def session_end(self, time: float, session_id: str, status: str) -> Events:
        """Close a session and its open warm-ups, following ``_Service.end``.

        Args:
            time: Time passed to abandon.
            session_id: Session identifier passed to pop.
            status: Status passed to Session End.

        Returns:
            The session end.
        """
        session = self.sessions.pop(session_id, None)
        count_open = self._abandon(time, session) if session is not None else 0
        self.log.write(SessionEnd(status, session is not None, count_open), session_id)
        return []

    def sample_load(self, time: float) -> None:
        """Write one load record, following ``_Service.sample_load``.

        Args:
            time: Time as a number.
        """
        self.log.write(Load(mean(self.active.values()), sum(self.p_inflight.values())))

    def drain(self, time: float) -> None:
        """Close every open session at the end of the run, following ``_Service.stop``.

        Args:
            time: Time passed to abandon.
        """
        for session in list(self.sessions.values()):
            self._abandon(time, session)
        for warmup in list(self._running_warmups.values()):
            self._stop_worker(time, warmup, "cancelled")
        self.log.write(ProxyDrained())

    # Routing

    def _least_loaded(self, workers: tuple[str, ...], attribute: str) -> str:
        # Open context per worker, where attribute names the session's worker of that role.
        """Compute the least loaded.

        Args:
            workers: Workers passed to fromkeys.
            attribute: Attribute passed to getattr.

        Returns:
            The least loaded.
        """
        tokens = dict.fromkeys(workers, 0)
        for session in self.sessions.values():
            if not session.ended:
                tokens[getattr(session, attribute)] += max(session.prefix_tokens, session.context_tokens)
        return min(tokens, key=tokens.__getitem__)

    def _settle_staging(self, time: float, req: _Request, plan: RoutePlan) -> Events:
        # Follows _Service._settle_staging up to the wait.
        """Compute the settle staging.

        Args:
            time: Time passed to after wait.
            req: Request whose warmup is read.
            plan: Plan whose label is read.

        Returns:
            The after wait.
        """
        warmup = req.warmup
        assert warmup is not None and req.snapshot is not None
        if plan.label != "Pstaged>D" or warmup.settled:
            return self._after_wait(time, req, plan, settled=True)

        # Wait no longer than recomputing the missing prefix at resume would take.
        assert self.cost is not None
        limit_s, _ = self.cost.staging_cost(req.snapshot.b, req.snapshot.m_h, req.snapshot.m_r, warmup.fields.mode)
        req.wait_started_at = time
        done = False

        def resume(t: float, settled: bool) -> Events:
            """Compute the resume.

            Args:
                t: T passed to after wait.
                settled: Settled passed to after wait.

            Returns:
                The after wait.
            """
            nonlocal done
            if done:
                return []
            done = True
            warmup.waiter = None
            return self._after_wait(t, req, plan, settled=settled)

        warmup.waiter = lambda t: resume(t, True)
        return [ControllerEvent(time + limit_s, lambda t: resume(t, False))]

    def _after_wait(self, time: float, req: _Request, plan: RoutePlan, *, settled: bool) -> Events:
        """Compute the after wait.

        Args:
            time: Time passed to close.
            req: Request whose warmup is read.
            plan: Plan whose label is read.
            settled: When true, override the following value.

        Returns:
            The sum.
        """
        warmup, snapshot = req.warmup, req.snapshot
        assert warmup is not None and snapshot is not None
        events: Events = []

        if plan.label == "Pstaged>D":
            req.entry.late_wait_s = time - req.wait_started_at if req.wait_started_at else 0.0

            if not settled:
                unstaged = self.policy.route(replace(snapshot, staging_state=StageState.SKIPPED))

                plan = RoutePlan(unstaged.label, Reason.WARMUP_LATE, unstaged.thresholds)

            elif warmup.progress == StageState.FAILED:
                plan = RoutePlan("P>D", Reason.WARMUP_FAILED, plan.thresholds)

            elif warmup.progress == StageState.SKIPPED:
                plan = self.policy.route(replace(snapshot, staging_state=StageState.SKIPPED))

        if warmup.fields.final_state is None:
            if plan.label == "Pstaged>D":
                disposition = StageState.USED
            elif plan.label == "D":
                disposition = StageState.UNUSED
            else:
                disposition = StageState.FALLBACK
            events += self._close(time, warmup, disposition, cancel=plan.reason == Reason.WARMUP_LATE)

        req.entry.staging_state = warmup.fields.final_state
        return events + self._dispatch(time, req, plan)

    def _dispatch(self, time: float, req: _Request, plan: RoutePlan) -> Events:
        """Compute the dispatch.

        Args:
            time: Time passed to update predictor.
            req: Request whose entry is read.
            plan: Plan whose thresholds is read.

        Returns:
            The dispatch.
        """
        entry = req.entry
        if plan.thresholds is not None:
            entry.l_star_0, entry.l_star_m = plan.thresholds
        entry.route, entry.route_reason = plan.label, plan.reason

        if req.matched_event is not None:
            self._update_predictor(time, req)
        if Phase.PREFILL in plan.phases:
            return self._send_prefill(time, req)
        return self._send_decode(time, req)

    def _update_predictor(self, time: float, req: _Request) -> None:
        # Follows _Service._update.
        """Update the predictor.

        Args:
            time: Time as a number.
            req: Request whose matched event is read.
        """
        event = req.matched_event
        if self.predictor is None or event is None:
            return
        wait_s = max(0.0, time - event.received_at)

        turn = TurnContext(
            session_id=req.meta.session_id,
            turn_idx=req.meta.turn_idx - 1,
            benchmark=event.source or req.meta.source,
            categories=event.categories,
            tool_calls=event.tool_calls,
            prefix_tokens=event.prefix_len,
            assistant_tokens=event.assistant_tokens,
        )

        self.predictor.update_turn(turn, req.meta.new_tokens, wait_s)
        record = PredictorUpdate(req.meta.turn_idx - 1, list(event.categories), req.meta.new_tokens, wait_s)
        self.log.write(record, req.meta.session_id)

    def _send_prefill(self, time: float, req: _Request) -> Events:
        # Follows _Service._prefill_for_decode.
        """Compute the send prefill.

        Args:
            time: Time passed to stop worker.
            req: Request whose session is read.

        Returns:
            The sum.
        """
        events: Events = []
        staging = self.settings.staging
        worker = req.session.prefill_worker
        if staging is not None and staging.preempt_on_p_arrival:
            for warmup in list(self._running_warmups.values()):
                if warmup.worker == worker:
                    events += self._stop_worker(time, warmup, "cancelled")

        prefill = Request(
            cache_key=req.session.cache_key, prompt_tokens=req.meta.prompt_len, max_tokens=1, kv_export=True
        )
        req.prefill = prefill
        req.phases["prefill"] = WorkerPhase(worker, "prefill", t_send=time)
        req.entry.phases.append(req.phases["prefill"])
        self.p_inflight[worker] += 1
        self._handlers[prefill.id] = (None, lambda t: self._prefill_done(t, req))

        arrival = time + request_delay_s(self.settings, prefill.prompt_tokens)
        return events + [RequestArrivalEvent(arrival, worker, prefill)]

    def _prefill_done(self, time: float, req: _Request) -> Events:
        """Compute the prefill done.

        Args:
            time: Time as a number.
            req: Request whose prefill is read.

        Returns:
            The prefill done.
        """
        prefill = req.prefill
        assert prefill is not None
        self.p_inflight[req.session.prefill_worker] -= 1

        phase = req.phases["prefill"]
        phase.t_first_chunk = phase.t_done = time
        phase.prompt_tokens, phase.cached_tokens, phase.status = prefill.prompt_tokens, prefill.num_cached_tokens, 200
        if req.entry.route == "Pstaged>D":
            req.entry.reuse_expected = req.session.prefix_tokens // self.block_size * self.block_size
            req.entry.reuse_cached = prefill.num_cached_tokens

            req.entry.reuse_miss = (prefill.num_cached_tokens or 0) < req.entry.reuse_expected
        req.session.p_len = req.session.prefill_len = req.meta.prompt_len

        start = time + self.settings.round_trip_s
        return [ControllerEvent(start, lambda t: self._send_decode(t, req))]

    def _send_decode(self, time: float, req: _Request) -> Events:
        """Compute the send decode.

        Args:
            time: Time passed to Worker Phase.
            req: Request whose session is read.

        Returns:
            The send decode.
        """
        decoder = req.session.decode_worker
        decode = Request(
            cache_key=req.session.cache_key,
            prompt_tokens=req.meta.prompt_len,
            max_tokens=req.meta.max_tokens,
            kv_import=req.prefill,
        )
        phase = WorkerPhase(decoder, "decode", t_send=time)

        req.phases["decode"] = phase
        req.entry.phases.append(phase)

        def first(t: float) -> Events:
            """Compute the first.

            Args:
                t: T as a number.

            Returns:
                The first.
            """
            self.active[decoder] += 1
            phase.t_first_chunk = t
            return []

        self._handlers[decode.id] = (first, lambda t: self._decode_done(t, req, decode))
        return [RequestArrivalEvent(time + request_delay_s(self.settings, decode.prompt_tokens), decoder, decode)]

    def _decode_done(self, time: float, req: _Request, decode: Request) -> Events:
        # Follows _Service._commit_decode and _finish.
        """Decode the done.

        Args:
            time: Time passed to on done.
            req: Request whose session is read.
            decode: Decode whose prompt tokens is read.

        Returns:
            The on done.
        """
        decoder = req.session.decode_worker
        self.active[decoder] -= 1
        phase = req.phases["decode"]
        phase.t_done, phase.status = time, 200
        phase.prompt_tokens, phase.cached_tokens = decode.prompt_tokens, decode.num_cached_tokens

        session, turn = req.session, req.turn
        if not session.ended:
            session.prefix_tokens = req.meta.prompt_len + decode.num_output_tokens
            turn.assistant_tokens = decode.num_output_tokens
            turn.succeeded = True

        req.entry.t_done = time
        self.log.write(req.entry, session.session_id)
        result = CompletionResult(
            list(decode.token_times), req.entry.route, decode.num_cached_tokens, decode.prompt_tokens
        )
        return req.on_done(result, time)

    # Staging

    def _stage_tool(
        self, time: float, session: _Session, turn: _Turn, truth: OracleTruth, log: ToolCallRecord
    ) -> Events:
        # Follows _Service._stage_tool and StagingManager.admission_reason and start.
        """Stage the tool.

        Args:
            time: Time passed to skip.
            session: Session whose missing is read.
            turn: Turn whose tool event is read.
            truth: Truth used by this function.
            log: Log whose reason is read.

        Returns:
            The start warmup.
        """
        staging = self.settings.staging
        event = turn.tool_event
        assert staging is not None and event is not None
        if not any(event.categories):
            log.reason = Reason.NON_TOOL
            self._skip(time, session, turn, staging.mode)
            return []

        log.m_h, log.m_r = session.missing()
        unstaged_miss = session.missing(warmups=False)
        mode = effective_stage_mode(staging.mode, log.m_h, self.settings.theta_r_tokens)

        inputs = ToolEvent(
            categories=event.categories,
            b=self.active[session.decode_worker],
            m_h=log.m_h,
            m_r=log.m_r,
            mode=mode,
            oracle=truth if self.settings.policy == "oracle" else None,
            t_pred_s=staging.warmup_overhead_s,
            session_id=session.session_id,
            turn_idx=turn.idx,
            source=event.source,
            tool_calls=event.tool_calls,
            prefix_len=event.prefix_len,
            assistant_tokens=event.assistant_tokens,
            unstaged_miss=unstaged_miss,
        )

        decision = self.policy.decide_staging(inputs)

        log.decode_worker, log.b, log.l_star_0 = session.decode_worker, inputs.b, decision.l_star_0
        log.category_source, log.history_n, log.p_long = decision.source, decision.history_n, decision.p_long
        log.wait_q50_s, log.wait_cover_prob, log.mode = decision.wait_q50_s, decision.wait_cover_prob, decision.mode

        denied = None
        if decision.stage:
            if self.p_inflight[session.prefill_worker] >= staging.p_inflight_cap:
                denied = Reason.P_INFLIGHT_CAP
            elif log.m_h + log.m_r == 0:
                denied = Reason.M_ZERO
        log.reason = denied or decision.reason
        log.decision = decision.stage and denied is None

        if not log.decision:
            self._skip(time, session, turn, mode)
            return []
        return self._start_warmup(time, session, turn, decision.mode or mode, unstaged_miss)

    def _record(self, time: float, session: _Session, turn: _Turn, mode: str) -> _Warmup:
        """Record.

        Args:
            time: Time passed to Staging Log.
            session: Session whose session identifier is read.
            turn: Turn whose index is read.
            mode: Mode passed to Staging Log.

        Returns:
            The warmup.
        """
        log = StagingLog(f"stage-sim-{next(self._ids)}", turn.idx, mode, time)
        warmup = _Warmup(session.session_id, session.prefill_worker, log)
        turn.staging = warmup
        return warmup

    def _skip(self, time: float, session: _Session, turn: _Turn, mode: str) -> None:
        """Compute the skip.

        Args:
            time: Time passed to record.
            session: Session passed to record.
            turn: Turn passed to record.
            mode: Mode passed to record.
        """
        warmup = self._record(time, session, turn, mode)
        warmup.fields.status = "skipped"
        self._close(time, warmup, StageState.SKIPPED)

    def _start_warmup(
        self, time: float, session: _Session, turn: _Turn, mode: str, unstaged_miss: tuple[int, int]
    ) -> Events:
        """Compute the start warmup.

        Args:
            time: Time passed to record.
            session: Session whose prefix tokens is read.
            turn: Turn passed to record.
            mode: Mode passed to record.
            unstaged_miss: Unstaged miss used by this function.

        Returns:
            The start warmup.
        """
        staging = self.settings.staging
        assert staging is not None
        warmup = self._record(time, session, turn, mode)
        warmup.prefix_tokens, warmup.cache_epoch = session.prefix_tokens, session.cache_epoch
        warmup.unstaged_miss = unstaged_miss
        warmup.fields.t_send = time

        request = Request(
            cache_key=session.cache_key,
            prompt_tokens=session.prefix_tokens,
            max_tokens=1,
            priority=staging.warmup_priority,
        )
        warmup.request = request
        self.p_inflight[warmup.worker] += 1

        self._running_warmups[request.id] = warmup
        self._handlers[request.id] = (None, lambda t: self._warmup_done(t, session, warmup))
        arrival = time + request_delay_s(self.settings, request.prompt_tokens)
        return [RequestArrivalEvent(arrival, warmup.worker, request)]

    def _warmup_done(self, time: float, session: _Session, warmup: _Warmup) -> Events:
        # Follows StagingManager._run after the worker responds.
        """Compute the warmup done.

        Args:
            time: Time passed to waiter.
            session: Session whose ended is read.
            warmup: Warmup whose request is read.

        Returns:
            The warmup done.
        """
        request = warmup.request
        assert request is not None
        self.p_inflight[warmup.worker] -= 1
        del self._running_warmups[request.id]

        fields = warmup.fields
        fields.prompt_tokens, fields.cached_tokens, fields.http_status = (
            request.prompt_tokens,
            request.num_cached_tokens,
            200,
        )
        fields.status = "ready"

        if (
            fields.final_state != StageState.ABANDONED
            and not session.ended
            and warmup.cache_epoch == session.cache_epoch
        ):
            session.p_len = max(session.p_len, warmup.prefix_tokens)

        fields.t_done = time
        self._write_closed(warmup)
        return warmup.waiter(time) if warmup.waiter is not None else []

    def _stop_worker(self, time: float, warmup: _Warmup, status: str) -> Events:
        # Follows StagingManager.preempt_active and a cancelled _run: the worker request is aborted.
        """Compute the stop worker.

        Args:
            time: Time passed to abort.
            warmup: Warmup whose request is read.
            status: Status text.

        Returns:
            The events.
        """
        request = warmup.request
        if request is None or request.id not in self._running_warmups:
            return []
        del self._running_warmups[request.id]
        del self._handlers[request.id]
        self.p_inflight[warmup.worker] -= 1

        self.cluster.replicas[warmup.worker].abort(request, time)
        warmup.fields.status = status
        warmup.fields.t_done = time
        self._write_closed(warmup)

        events = [ReplicaScheduleEvent(time, warmup.worker)]
        if warmup.waiter is not None:
            events += warmup.waiter(time)
        return events

    def _close(self, time: float, warmup: _Warmup, disposition: StageState, *, cancel: bool = False) -> Events:
        # Follows StagingManager.close.
        """Close.

        Args:
            time: Time passed to stop worker.
            warmup: Warmup whose fields is read.
            disposition: Disposition used by this function.
            cancel: When true, override the following value.

        Returns:
            The events.
        """
        fields = warmup.fields
        if fields.final_state is not None:
            return []
        if fields.t_send is None and fields.status is None:
            fields.status = "not_dispatched"
        fields.final_state = disposition

        events: Events = []
        if cancel:
            events = self._stop_worker(time, warmup, "cancelled")
        self._write_closed(warmup)
        return events

    def _write_closed(self, warmup: _Warmup) -> None:
        # Follows StagingManager._write_closed.
        """Write the closed.

        Args:
            warmup: Warmup whose fields is read.
        """
        fields = warmup.fields
        if warmup.logged or fields.final_state is None or (fields.t_send is not None and fields.t_done is None):
            return
        if fields.t_send is not None and fields.final_state in (StageState.UNUSED, StageState.ABANDONED):
            fields.wasted_compute_tokens = (
                max(0, warmup.prefix_tokens - fields.cached_tokens) if fields.cached_tokens is not None else None
            )
        warmup.logged = True

        self.log.write(fields, warmup.session_id)

    def _abandon(self, time: float, session: _Session) -> int:
        # Follows _Service._abandon.
        """Compute the abandon.

        Args:
            time: Time passed to close.
            session: Session whose ended is read.

        Returns:
            The open count.
        """
        session.ended = True
        open_count = 0
        warmup = session.turn.staging
        if warmup is not None and warmup.fields.final_state is None:
            self._close(time, warmup, StageState.ABANDONED)
            open_count += 1
        return open_count
