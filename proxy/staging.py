"""Own tool-time warm-up tasks and their terminal dispositions.

Dispatch and handle acquisition run on the proxy event loop. Closing a
sent warm-up records its disposition without cancelling its worker read.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from time import monotonic
from typing import Any
from uuid import uuid4

from common.util import now
from proxy.executor import Executor, WorkerError, pull_from_d_params
from proxy.records import DecisionLog, Reason, StageState, StagingLog
from proxy.session import SessionState, Turn


@dataclass(frozen=True)
class StagingConfig:
    """Configure warm-up admission and aligned reuse checks.

    Attributes:
        mode: Requested pull or recompute mechanism.
        p_inflight_cap: Maximum outstanding P requests at admission.
        response_wait_s: Maximum time to wait for response finalization.
        reuse_align_tokens: Full P cache block length.
    """

    mode: str
    p_inflight_cap: int
    response_wait_s: float
    reuse_align_tokens: int


@dataclass
class Warmup:
    """Hold the live state and eventual log of one warm-up.

    Attributes:
        session_id: Owning session.
        fields: Outcome fields written once the warm-up closes.
        state: Current lifecycle state.
        task: Worker task, if scheduled.
        dispatched: Signals when a task has started or skipped worker I/O.
        prefix_len_tokens: Number of prefix tokens in the dispatch snapshot.
        logged: Whether the terminal event has been written.
    """

    session_id: str
    fields: StagingLog
    state: StageState
    task: asyncio.Task[None] | None = None
    dispatched: asyncio.Event = field(default_factory=asyncio.Event)
    prefix_len_tokens: int = 0
    logged: bool = False


class StagingManager:
    """Admit tool-time warm-ups and drain sent requests on shutdown."""

    def __init__(
        self, executor: Executor, log: DecisionLog, config: StagingConfig, ttl_s: float, recompute_threshold_tokens: int
    ) -> None:
        """Bind worker execution and the admission limits for this process."""
        self.executor = executor
        self.log = log
        self.config = config
        self.ttl_s = ttl_s
        self.recompute_threshold_tokens = recompute_threshold_tokens
        self._tasks: set[asyncio.Task[None]] = set()
        self._reserved = 0

    async def ready(self, session: SessionState, turn: Turn) -> Reason | None:
        """Wait for the requested turn to commit a usable prefix.

        Return no rejection only if the turn finalized successfully and still
        owns the session after the wait. The caller checks that the event's
        prefix length matches the committed prefix.
        """
        if not turn.finalized.is_set():
            try:
                await asyncio.wait_for(turn.finalized.wait(), self.config.response_wait_s)
            except TimeoutError:
                return Reason.RESPONSE_NOT_READY

        if session.ended or session.turn is not turn:
            return Reason.STALE_EVENT
        if not turn.succeeded:
            return Reason.RESPONSE_NOT_READY
        return None

    def mode(self, m_h: int) -> str:
        """Select pull only when enabled and enough missing tokens are covered."""
        if self.config.mode == "pull" and m_h >= self.recompute_threshold_tokens and m_h > 0:
            return "pull"
        return "recompute"

    def admission_reason(self, m_h: int, m_r: int) -> Reason | None:
        """Return a rejection if there is no work or no available warm-up slot.

        In-flight P requests and pending reservations both count against the
        cap. A normal prefill can still start, so dispatch checks capacity again.
        """
        if self.executor.p_inflight + self._reserved >= self.config.p_inflight_cap:
            return Reason.P_INFLIGHT_CAP
        if m_h + m_r == 0:
            return Reason.M_ZERO
        return None

    def skip(self, session: SessionState, turn: Turn, mode: str | None = None) -> None:
        """Close a skipped record without starting any worker operation."""
        warmup = self._record(session, turn, mode or self.config.mode, StageState.SKIPPED)
        warmup.fields.status = "skipped"
        self.close(warmup, StageState.SKIPPED)

    def start(self, session: SessionState, turn: Turn, mode: str) -> Warmup:
        """Snapshot the admitted prefix and reserve capacity until dispatch.

        The caller must pass the current turn immediately after admission,
        without yielding to another request between the check and reservation.
        The task takes any D handle only when it is ready to send.
        """
        warmup = self._record(session, turn, mode, StageState.INFLIGHT)
        prefix = session.prefix.copy()
        warmup.prefix_len_tokens = len(prefix)

        payload = {"model": session.model, "prompt": prefix, "temperature": 0.0, "max_tokens": 1, "stream": False}
        if session.cache_salt is not None:
            payload["cache_salt"] = session.cache_salt

        self._reserved += 1
        task = asyncio.create_task(self._run(session, warmup, payload, session.cache_epoch))
        warmup.task = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return warmup

    def _record(self, session: SessionState, turn: Turn, mode: str, state: StageState) -> Warmup:
        request_id = f"stage-{uuid4().hex}"
        warmup = Warmup(session.session_id, StagingLog(request_id, turn.idx, mode, now()), state)
        turn.staging = warmup
        return warmup

    async def _run(self, session: SessionState, warmup: Warmup, payload: dict[str, Any], cache_epoch: int) -> None:
        self._reserved -= 1
        fields = warmup.fields

        if fields.final_state is not None:
            warmup.dispatched.set()
            self._write_closed(warmup)
            return

        if self.executor.p_inflight >= self.config.p_inflight_cap:
            fields.status = Reason.P_INFLIGHT_CAP
            self.close(warmup, StageState.SKIPPED)
            warmup.dispatched.set()
            return

        params = None
        if fields.mode == "pull":
            handle = session.take_handle(monotonic(), self.ttl_s)
            if handle is None:
                fields.mode = "recompute"
            else:
                params = pull_from_d_params(handle.params)
                fields.handle_consumed = True

        fields.t_send = now()
        warmup.dispatched.set()

        try:
            response, phase = await self.executor.prefill(payload, params, fields.staging_id)
        except WorkerError as exc:
            fields.http_status = exc.phase.status
            fields.error = str(exc)
            fields.status = "failed"
            if fields.final_state is None:
                warmup.state = StageState.FAILED
        else:
            fields.http_status = phase.status
            fields.prompt_tokens = phase.prompt_tokens
            fields.cached_tokens = phase.cached_tokens
            fields.p_lease_unused = fields.mode == "pull" and bool(response.get("kv_transfer_params"))
            fields.status = "ready"

            if fields.final_state is None:
                warmup.state = StageState.READY
            if fields.final_state != StageState.ABANDONED:
                session.record_warmed_prefix(payload["prompt"], cache_epoch)
        finally:
            fields.t_done = now()
            self._write_closed(warmup)

    async def wait(self, warmup: Warmup) -> float:
        """Wait for a sent warm-up without propagating caller cancellation."""
        if warmup.task is None or warmup.task.done():
            return 0.0

        start = monotonic()
        await asyncio.shield(warmup.task)
        return monotonic() - start

    def close(self, warmup: Warmup, state: StageState) -> None:
        """Close a warm-up without cancelling sent worker I/O."""
        if warmup.fields.final_state is not None:
            return

        warmup.state = warmup.fields.final_state = state
        self._write_closed(warmup)

    def _write_closed(self, warmup: Warmup) -> None:
        fields = warmup.fields
        if warmup.logged or fields.final_state is None or (fields.t_send is not None and fields.t_done is None):
            return

        if fields.status == "ready" and fields.final_state in (StageState.UNUSED, StageState.ABANDONED):
            fields.wasted_tokens = max(0, warmup.prefix_len_tokens - (fields.cached_tokens or 0))

        warmup.logged = True
        self.log.write(fields, warmup.session_id)

    async def aclose(self) -> None:
        """Drain all warm-ups before the worker clients close."""
        if self._tasks:
            results = await asyncio.gather(*self._tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result
