"""Build token segments and waits for one session within its context budget.

Planning happens before any request is sent and resolves the wait for each
turn that fits the context budget.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from replayer.tokens import ChatTokenizer
from traces.schema import Session, Turn


@dataclass
class TurnPlan:
    turn_idx: int
    max_tokens: int  # assistant tokens generated for this turn
    segment_ids: list[int]  # appended after the generated tokens
    observations: list[dict[str, Any]]  # per-observation summary for resume requests
    tool_calls: list[dict[str, Any]]  # name/args for the tool-call event
    wait_s: float  # unscaled; the replayer multiplies by latency_scale

    @property
    def trace_output_len(self) -> int:
        return sum(o["output_len_tokens"] for o in self.observations)


@dataclass
class SessionPlan:
    replay_id: str  # unique per replayed copy
    session_id: str  # id in the trace file
    source: str
    initial_ids: list[int]
    turns: list[TurnPlan]
    final_max_tokens: int
    n_turns_trace: int
    truncated: bool
    total_tokens: int  # exact context length at the end of the session
    cache_salt: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "replay_id": self.replay_id,
            "session_id": self.session_id,
            "source": self.source,
            "initial_tokens": len(self.initial_ids),
            "n_turns_trace": self.n_turns_trace,
            "n_turns_planned": len(self.turns),
            "truncated": self.truncated,
            "total_tokens": self.total_tokens,
        }


class DroppedSession(Exception):
    pass


def _recorded_wait(session_id: str, turn: Turn) -> float:
    wait_s = turn.wait_s
    location = f"session {session_id!r}, turn {turn.turn_idx}"
    if wait_s is None:
        latencies = []
        for observation in turn.observations:
            if observation.latency_source != "recorded" or observation.latency_s is None:
                raise ValueError(f"{location}: missing recorded wait")
            latencies.append(observation.latency_s)
        wait_s = max(latencies) if turn.parallel else sum(latencies)

    if not math.isfinite(wait_s) or wait_s < 0:
        raise ValueError(f"{location}: wait_s must be finite and nonnegative")
    return wait_s


def plan_session(
    session: Session,
    tok: ChatTokenizer,
    max_model_len: int,
    margin: int,
    replay_id: str | None = None,
    cache_salt: str | None = None,
) -> SessionPlan:
    """Plan the longest prefix of turns that fits with the final generation.

    The budget is ``max_model_len - margin``. Each kept turn uses its recorded
    wait or the recorded latencies of all its observations.

    Raises:
        DroppedSession: If the initial prompt and final generation exceed the budget.
        ValueError: If a kept turn lacks a finite, nonnegative recorded wait.
    """
    budget = max_model_len - margin
    initial = tok.initial_prompt_ids(session)
    final = session.final_len_tokens
    ctx = len(initial)
    if ctx + final > budget:
        raise DroppedSession(f"initial prompt ({ctx}) + final ({final}) > budget {budget}")

    turns: list[TurnPlan] = []
    truncated = False
    for turn in session.turns:
        seg = tok.observation_segment_ids(turn.observations, (session.session_id, turn.turn_idx))
        need = turn.assistant_len_tokens + len(seg)
        if ctx + need + final > budget:
            truncated = True
            break
        turns.append(
            TurnPlan(
                turn_idx=turn.turn_idx,
                max_tokens=turn.assistant_len_tokens,
                segment_ids=seg,
                observations=[
                    {"kind": o.kind, "name": o.name, "output_len_tokens": o.output_len_tokens}
                    for o in turn.observations
                ],
                tool_calls=[
                    {"name": o.name, "kind": o.kind, "args": o.args}
                    for o in turn.observations
                ],
                wait_s=_recorded_wait(session.session_id, turn),
            )
        )
        ctx += need

    return SessionPlan(
        replay_id=replay_id or session.session_id,
        session_id=session.session_id,
        source=session.source,
        initial_ids=initial,
        turns=turns,
        final_max_tokens=final,
        n_turns_trace=len(session.turns),
        truncated=truncated,
        total_tokens=ctx + final,
        cache_salt=cache_salt,
        meta=dict(session.meta),
    )
