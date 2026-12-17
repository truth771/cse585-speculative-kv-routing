"""Replay session plans against the simulated proxy.

This repeats ``replayer.replay`` on the simulated clock. Arrival offsets come
from ``arrival_offsets``, so a simulated run starts the same sessions at the
same offsets as a live run with the same seed, rate and trace. Sessions wait
for an in-flight slot in arrival order. Each request appends the previous
generation and the recorded observation segment, the tool event is sent when
the last token arrives, and the next request waits for the scaled tool wait.

Sessions still running at ``duration_s`` are censored: like the live
replayer, the simulator logs their completed requests but no session row.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from vidur import BaseEvent, ControllerEvent

from common.util import JsonlWriter
from proxy.policies.base import OracleTruth
from replayer.options import ReplayOptions
from replayer.replay import arrival_offsets
from replayer.session import SessionPlan, TurnPlan
from sim.proxy import Completion, CompletionResult, SimProxy

Events = list[BaseEvent]


class SimReplayer:
    """Start sessions on schedule and drive each through its turns.

    Bind the replay options, the proxy and the request and session logs.

    Args:
        opts: Options whose rate is read.
        proxy: Proxy used by this function.
        requests: Requests used by this function.
        sessions: Sessions used by this function.

    Raises:
        ValueError: Simulated replay needs a positive replay.rate and replay.duration_s.
    """

    def __init__(self, opts: ReplayOptions, proxy: SimProxy, requests: JsonlWriter, sessions: JsonlWriter) -> None:
        if opts.rate <= 0 or opts.duration_s is None:
            raise ValueError("simulated replay needs a positive replay.rate and replay.duration_s")
        self.opts = opts
        self.proxy = proxy
        self.requests = requests
        self.sessions = sessions

        self.started = 0
        self.finished: list[dict[str, Any]] = []
        self.arrival_interval: dict[str, Any] = {}
        self._in_flight = 0
        self._queue: deque[tuple[SessionPlan, float, float]] = deque()

    def schedule(self, plans: list[SessionPlan]) -> Events:
        """Return the arrival events of every session scheduled before ``duration_s``.

        Args:
            plans: Plans used by this function.

        Returns:
            The schedule.
        """
        offsets = arrival_offsets(len(plans), self.opts.rate, self.opts.seed)
        duration = self.opts.duration_s
        assert duration is not None
        scheduled = int(np.searchsorted(offsets, duration))
        last = float(offsets[-1]) if len(plans) else 0.0

        self.arrival_interval = {
            "planned": True,
            "t_first": float(offsets[0]) if len(plans) else 0.0,
            "t_last": min(last, duration),
            "rate": self.opts.rate,
            "n_sessions": scheduled,
        }

        return [
            ControllerEvent(float(offset), lambda t, plan=plan, offset=float(offset): self._arrive(t, plan, offset))
            for plan, offset in zip(plans[:scheduled], offsets[:scheduled], strict=True)
        ]

    def _arrive(self, time: float, plan: SessionPlan, offset: float) -> Events:
        """Compute the arrive.

        Args:
            time: Time passed to start.
            plan: Plan passed to start.
            offset: Offset passed to start.

        Returns:
            The start.
        """
        if self.opts.max_in_flight and self._in_flight >= self.opts.max_in_flight:
            self._queue.append((plan, time, offset))
            return []
        return self._start(time, plan, time, offset)

    def _start(self, time: float, plan: SessionPlan, t_arrival: float, offset: float) -> Events:
        """Compute the start.

        Args:
            time: Time passed to step.
            plan: Plan passed to Session Run.
            t_arrival: T arrival passed to Session Run.
            offset: Offset passed to Session Run.

        Returns:
            The step.
        """
        self.started += 1
        self._in_flight += 1
        return _SessionRun(self, plan, time, t_arrival, offset).step(time)

    def _release_slot(self, time: float) -> Events:
        """Compute the release slot.

        Args:
            time: Time passed to start.

        Returns:
            The start.
        """
        self._in_flight -= 1
        if not self._queue:
            return []
        plan, t_arrival, offset = self._queue.popleft()
        return self._start(time, plan, t_arrival, offset)

    def row(self, plan: SessionPlan, **fields: Any) -> dict[str, Any]:
        """Return the common fields of a request row, as ``Replayer._row`` does.

        Args:
            plan: Plan whose replay identifier is read.
            **fields: Extra keyword arguments accepted by this function.

        Returns:
            Run id, policy, session id, trace session id, and source.
        """
        return {
            "run_id": self.opts.run_id,
            "policy": self.opts.policy_label,
            "session_id": plan.replay_id,
            "trace_session_id": plan.session_id,
            "source": plan.source,
            **fields,
        }


class _SessionRun:
    """Follow ``Replayer.run_session`` for one session.

    Args:
        replayer: Replayer used by this function.
        plan: Plan whose initial ids is read.
        t_start: T start as a number.
        t_arrival: T arrival as a number.
        offset: Offset as a number.
    """

    def __init__(self, replayer: SimReplayer, plan: SessionPlan, t_start: float, t_arrival: float, offset: float):
        self.replayer = replayer
        self.plan = plan
        self.t_start = t_start
        self.t_arrival = t_arrival
        self.offset = offset

        self.context = len(plan.initial_ids)
        self.prev: TurnPlan | None = None
        self.t_tool_call: float | None = None
        self.t_tool_return: float | None = None
        self.scaled_wait: float | None = None
        self.n_requests = 0

        steps = [("initial" if i == 0 else "resume", i, turn.max_tokens) for i, turn in enumerate(plan.turns)]
        steps.append(("initial" if not plan.turns else "final", len(plan.turns), plan.final_max_tokens))
        self.steps = steps

    def step(self, time: float) -> Events:
        """Compute the step.

        Args:
            time: Time passed to complete.

        Returns:
            The complete.
        """
        kind, turn_idx, max_tokens = self.steps[self.n_requests]
        prev = self.prev
        new_tokens = self.context if prev is None else len(prev.segment_ids)
        observations = prev.observations if prev else []

        meta = Completion(
            session_id=self.plan.replay_id,
            source=self.plan.source,
            turn_idx=turn_idx,
            request_kind=kind,
            prompt_len=self.context,
            new_tokens=new_tokens,
            max_tokens=max_tokens,
            observations=tuple((o["kind"], o["name"]) for o in observations),
            cache_salt=self.plan.cache_salt,
        )

        _fields = {
            "turn_idx": turn_idx,
            "request_kind": kind,
            "prompt_len": self.context,
            "new_tokens": new_tokens,
            "expected_output_len": max_tokens,
            "trace_output_len": prev.trace_output_len if prev else None,
            "tool_name": ",".join(str(o["name"]) for o in observations) if observations else None,
            "n_observations": len(observations),
            "tool_latency_s": self.scaled_wait,
        }

        _fields.update({"t_tool_call": self.t_tool_call, "t_tool_return": self.t_tool_return})

        row = self.replayer.row(self.plan, **_fields)

        self.n_requests += 1
        row["t_send"] = time

        def on_done(result: CompletionResult, t: float) -> Events:
            """Compute the on done.

            Args:
                result: Result passed to done.
                t: T passed to done.

            Returns:
                The done.
            """
            return self._done(t, kind, turn_idx, row, result)

        return self.replayer.proxy.complete(time, meta, on_done)

    def _done(self, time: float, kind: str, turn_idx: int, row: dict[str, Any], result: CompletionResult) -> Events:
        # The client sends at session start or tool return, with no network delay.
        """Compute the done.

        Args:
            time: Time passed to end.
            kind: Kind text.
            turn_idx: Turn index passed to tool call.
            row: Row whose update is read.
            result: Result whose token times is read.

        Returns:
            The done.
        """
        times = result.token_times

        row.update(
            t_first_token=times[0],
            t_last_token=times[-1],
            token_times=[round(t - row["t_send"], 6) for t in times],
            output_len=len(times),
            finish_reason="length",
            routed_to=result.route,
            cached_tokens=result.cached_tokens,
            usage_prompt_tokens=result.prompt_tokens,
            server_metrics=None,
            error=None,
        )

        self.replayer.requests.write(row)
        self.context += len(times)

        if kind == "final" or (kind == "initial" and not self.plan.turns):
            return self._end(time)

        turn = self.plan.turns[turn_idx]
        self.t_tool_call = times[-1]
        self.scaled_wait = turn.wait_s * self.replayer.opts.latency_scale
        truth = OracleTruth(len(turn.segment_ids), self.scaled_wait)
        events = self.replayer.proxy.tool_call(
            time, self.plan.replay_id, turn_idx, self.context, turn.tool_calls, truth
        )

        def tool_return(t: float) -> Events:
            """Compute the tool return.

            Args:
                t: T passed to step.

            Returns:
                The step.
            """
            self.t_tool_return = t
            self.context += len(turn.segment_ids)
            self.prev = turn
            return self.step(t)

        return events + [ControllerEvent(time + self.scaled_wait, tool_return)]

    def _end(self, time: float) -> Events:
        """Compute the end.

        Args:
            time: Time passed to session end.

        Returns:
            The sum.
        """
        replayer = self.replayer
        events = replayer.proxy.session_end(time, self.plan.replay_id, "ok")

        out = {
            "run_id": replayer.opts.run_id,
            "policy": replayer.opts.policy_label,
            **self.plan.summary(),
            "status": "ok",
            "error": None,
            "n_requests": self.n_requests,
            "t_arrival": self.t_arrival,
            "planned_offset_s": self.offset,
            "t_start": self.t_start,
            "t_end": time,
            "admission_delay_s": self.t_start - self.t_arrival,
            "final_context_tokens": self.context,
        }

        replayer.sessions.write(out)
        replayer.finished.append(out)
        return events + replayer._release_slot(time)
