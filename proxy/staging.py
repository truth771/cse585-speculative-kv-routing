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
from proxy.cost import effective_stage_mode
from proxy.executor import Executor, WorkerError, pull_from_d_params
from proxy.records import DecisionLog, Reason, StageState, StagingLog
from proxy.session import SessionState, Turn


@dataclass(frozen=True)
class StagingConfig:
    """Configure the warm-up mechanism and admission limit.

    Attributes:
        mode: Requested pull or recompute mechanism.
        p_inflight_cap: Maximum outstanding P requests at admission.
        warmup_priority: vLLM request priority for warm-ups, or 0 to send none. Larger values run later, so
            a positive value lets resumes go first on a P worker that uses priority scheduling.
    """

    mode: str
    p_inflight_cap: int
    warmup_priority: int = 0
    warmup_overhead_s: float = 0.0
    preempt_on_p_arrival: bool = False


@dataclass
class Warmup:
    """Hold the live state and eventual log of one warm-up.

    Attributes:
        session_id: Owning session.
        fields: Outcome fields written once the warm-up closes.
        task: Worker task, if scheduled.
        dispatched: Signals when a task has started or skipped worker I/O.
        settled: Signals when the worker is done or a resume no longer needs it.
        prefix_len_tokens: Number of prefix tokens in the dispatch snapshot.
        unstaged_miss: Session's unstaged ``(m_h, m_r)`` at admission, or None if never admitted. A pull consumes
            the D handle, so the resume cannot recompute this miss from the session.
        logged: Whether the terminal event has been written.
    """

    session_id: str
    fields: StagingLog
    task: asyncio.Task[None] | None = None
    dispatched: asyncio.Event = field(default_factory=asyncio.Event)
    settled: asyncio.Event = field(default_factory=asyncio.Event)
    prefix_len_tokens: int = 0
    unstaged_miss: tuple[int, int] | None = None
    logged: bool = False

    @property
    def progress(self) -> StageState:
        """Return the routing view of worker progress, independent of disposition.

        Returns:
            Result of progress.
        """
        match self.fields.status:
            case None:
                return StageState.INFLIGHT

            case "ready":
                return StageState.READY

            case "failed":
                return StageState.FAILED

            case _:
                return StageState.SKIPPED


class StagingManager:
    """Admit tool-time warm-ups and drain sent requests on shutdown.

    Bind worker execution and the admission limits for this process.

    Args:
        executor: Worker HTTP client.
        log: Decision log.
        config: Deployment configuration.
        ttl_s: Lifetime in seconds.
        recompute_threshold_tokens: Recompute threshold tokens.
    """

    def __init__(
        self, executor: Executor, log: DecisionLog, config: StagingConfig, ttl_s: float, recompute_threshold_tokens: int
    ) -> None:
        self.executor = executor
        self.log = log
        self.config = config
        self.ttl_s = ttl_s
        self.recompute_threshold_tokens = recompute_threshold_tokens
        self._tasks: set[asyncio.Task[None]] = set()
        self._active: dict[str, Warmup] = {}
        self._reserved = 0

    def mode(self, m_h: int) -> str:
        """Select pull only when enabled and enough missing tokens are covered.

        Args:
            m_h: M h.

        Returns:
            Result of mode.
        """
        return effective_stage_mode(self.config.mode, m_h, self.recompute_threshold_tokens)

    def admission_reason(self, m_h: int, m_r: int) -> Reason | None:
        """Return a rejection if there is no work or no available warm-up slot.

        In-flight P requests and pending reservations both count against the
        cap. A normal prefill can still start, so dispatch checks capacity again.

        Args:
            m_h: M h.
            m_r: M r.

        Returns:
            Result of admission reason.
        """
        if self.executor.p_inflight + self._reserved >= self.config.p_inflight_cap:
            return Reason.P_INFLIGHT_CAP
        if m_h + m_r == 0:
            return Reason.M_ZERO
        return None

    def skip(self, session: SessionState, turn: Turn, mode: str | None = None) -> None:
        """Close a skipped record without starting any worker operation.

        Args:
            session: Session for this request, if one exists.
            turn: Turn being updated, if any.
            mode: Warm-up mode.
        """
        warmup = self._record(session, turn, mode or self.config.mode)
        warmup.fields.status = "skipped"
        self.close(warmup, StageState.SKIPPED)

    def start(self, session: SessionState, turn: Turn, mode: str, unstaged_miss: tuple[int, int]) -> Warmup:
        """Snapshot the admitted prefix and reserve capacity until dispatch.

        The caller must pass the current turn immediately after admission,
        without yielding to another request between the check and reservation.
        The task takes any D handle only when it is ready to send.

        Args:
            session: Session for this request, if one exists.
            turn: Turn being updated, if any.
            mode: Warm-up mode.
            unstaged_miss: Unstaged miss.

        Returns:
            Result of start.
        """
        warmup = self._record(session, turn, mode)
        prefix = session.prefix.copy()
        warmup.prefix_len_tokens = len(prefix)
        warmup.unstaged_miss = unstaged_miss

        payload = {"model": session.model, "prompt": prefix, "temperature": 0.0, "max_tokens": 1, "stream": False}
        if self.config.warmup_priority:
            payload["priority"] = self.config.warmup_priority
        if session.cache_salt is not None:
            payload["cache_salt"] = session.cache_salt

        self._reserved += 1
        task = asyncio.create_task(self._run(session, warmup, payload, session.cache_epoch))
        warmup.task = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        task.add_done_callback(lambda _: warmup.settled.set())
        return warmup

    def _record(self, session: SessionState, turn: Turn, mode: str) -> Warmup:
        """Record.

        Args:
            session: Session for this request, if one exists.
            turn: Turn being updated, if any.
            mode: Warm-up mode.

        Returns:
            Result of record.
        """
        request_id = f"stage-{uuid4().hex}"
        warmup = Warmup(session.session_id, StagingLog(request_id, turn.idx, mode, now()))
        turn.staging = warmup
        return warmup

    async def _run(self, session: SessionState, warmup: Warmup, payload: dict[str, Any], cache_epoch: int) -> None:
        """Run.

        Args:
            session: Session for this request, if one exists.
            warmup: Previous turn's warm-up, if any.
            payload: Decoded event payload.
            cache_epoch: Cache epoch.

        Raises:
            asyncio.CancelledError: If the operation fails.
        """
        self._reserved -= 1
        fields = warmup.fields

        if fields.final_state is not None:
            warmup.dispatched.set()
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
        self._active[fields.staging_id] = warmup

        try:
            response, phase = await self.executor.prefill(payload, params, fields.staging_id)
        except WorkerError as exc:
            fields.http_status = exc.phase.status
            fields.error = str(exc)
            fields.status = "failed"
        except asyncio.CancelledError:
            fields.status = "cancelled"

            raise
        else:
            fields.http_status = phase.status
            fields.prompt_tokens = phase.prompt_tokens
            fields.cached_tokens = phase.cached_tokens
            fields.p_lease_unused = fields.mode == "pull" and bool(response.get("kv_transfer_params"))
            fields.status = "ready"

            if fields.final_state != StageState.ABANDONED:
                session.record_warmed_prefix(payload["prompt"], cache_epoch)
        finally:
            self._active.pop(fields.staging_id, None)
            fields.t_done = now()
            self._write_closed(warmup)

    def preempt_active(self) -> int:
        """Cancel all in-flight warm-ups on P so an incoming real request is not blocked.

        Returns:
            Result of preempt active.
        """
        count = 0
        for warmup in list(self._active.values()):
            if warmup.task is not None and not warmup.task.done():
                warmup.fields.status = "cancelled"
                warmup.settled.set()
                warmup.task.cancel()
                count += 1
        return count

    async def wait(self, warmup: Warmup, limit_s: float | None = None) -> tuple[float, bool]:
        """Wait until the worker finishes or the warm-up closes, for at most ``limit_s`` seconds.

        Cancelling the caller or reaching the limit only stops the wait, not the worker operation.

        Args:
            warmup: Previous turn's warm-up, if any.
            limit_s: Limit s.

        Returns:
            The elapsed wait in seconds, and whether the warm-up settled within it.
        """
        task = warmup.task
        if task is None:
            return 0.0, True

        start = None
        if not task.done() and not warmup.settled.is_set():
            start = monotonic()
            try:
                await asyncio.wait_for(warmup.settled.wait(), limit_s)
            except TimeoutError:
                return monotonic() - start, False

        if task.done() and warmup.fields.final_state != StageState.ABANDONED:
            task.result()
        return (monotonic() - start if start is not None else 0.0), True

    def close(self, warmup: Warmup, disposition: StageState, *, cancel: bool = False) -> None:
        """Close a warm-up, optionally cancelling its in-flight worker I/O.

        Args:
            warmup: Previous turn's warm-up, if any.
            disposition: Disposition.
            cancel: Cancel.
        """
        if warmup.fields.final_state is not None:
            return

        if warmup.fields.t_send is None and warmup.fields.status is None:
            warmup.fields.status = "not_dispatched"
        warmup.fields.final_state = disposition
        warmup.settled.set()
        if cancel and warmup.task is not None and not warmup.task.done():
            warmup.task.cancel()
        self._write_closed(warmup)

    def _write_closed(self, warmup: Warmup) -> None:
        """Write closed.

        Args:
            warmup: Previous turn's warm-up, if any.
        """
        fields = warmup.fields
        if warmup.logged or fields.final_state is None or (fields.t_send is not None and fields.t_done is None):
            return

        if fields.t_send is not None and fields.final_state in (StageState.UNUSED, StageState.ABANDONED):
            fields.wasted_compute_tokens = (
                max(0, warmup.prefix_len_tokens - fields.cached_tokens) if fields.cached_tokens is not None else None
            )
            # Worker usage combines local hits and external transfers.
            if fields.mode == "pull":
                fields.wasted_transfer_tokens = None

        warmup.logged = True
        self.log.write(fields, warmup.session_id)

    async def aclose(self) -> None:
        """Drain all warm-ups before the worker clients close.

        Raises:
            result: If the operation fails.
        """
        if self._tasks:
            results = await asyncio.gather(*self._tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError):
                    raise result
