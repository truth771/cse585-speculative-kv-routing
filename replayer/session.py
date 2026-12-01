"""Turn a Session into a SessionPlan: every token segment and wait computed
up front, then truncated to fit max_model_len.

Planning happens before any request is sent, so a bad trace, a missing
latency parameter or a tokenizer problem fails the run before it uses GPUs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from replayer.latency import LatencyModel
from replayer.tokens import ChatTokenizer
from traces.schema import Session


@dataclass
class TurnPlan:
    turn_idx: int
    max_tokens: int  # assistant tokens generated for this turn
    segment_ids: list[int]  # appended after the generated tokens
    observations: list[dict[str, Any]]  # per-observation summary for logs
    tool_calls: list[dict[str, Any]]  # name/args for the tool-call event
    wait_s: float  # unscaled; the replayer multiplies by latency_scale
    wait_source: str
    predicted_wait_s: float | None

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


def plan_session(
    session: Session,
    tok: ChatTokenizer,
    latency: LatencyModel,
    max_model_len: int,
    margin: int,
    replay_id: str | None = None,
    cache_salt: str | None = None,
) -> SessionPlan:
    """Build the plan; keep turns while the context (plus the final
    generation) fits in max_model_len - margin. Raises DroppedSession if not
    even the initial prompt and final generation fit."""
    budget = max_model_len - margin
    initial = tok.initial_prompt_ids(session)
    final = session.final_len_tokens
    ctx = len(initial)
    if ctx + final > budget:
        raise DroppedSession(f"initial prompt ({ctx}) + final ({final}) > budget {budget}")

    turns: list[TurnPlan] = []
    truncated = False
    for turn in session.turns:
        seg, content_lens = tok.observation_segment_ids(turn.observations, (session.session_id, turn.turn_idx))
        need = turn.assistant_len_tokens + len(seg)
        if ctx + need + final > budget:
            truncated = True
            break
        wait = latency.turn_wait(turn, (session.session_id, turn.turn_idx))
        obs_summary = []
        for i, obs in enumerate(turn.observations):
            obs_summary.append(
                {
                    "kind": obs.kind,
                    "name": obs.name,
                    "output_len_tokens": obs.output_len_tokens,
                    "content_tokens": content_lens[i],
                    "latency_s": wait.per_obs_s[i] if wait.per_obs_s else None,
                    "latency_source": wait.per_obs_source[i] if wait.per_obs_source else wait.source,
                }
            )
        turns.append(
            TurnPlan(
                turn_idx=turn.turn_idx,
                max_tokens=turn.assistant_len_tokens,
                segment_ids=seg,
                observations=obs_summary,
                tool_calls=[
                    {"name": o.name, "kind": o.kind, "args": o.args, "args_raw": o.args_raw, "input_chars": o.input_chars}
                    for o in turn.observations
                ],
                wait_s=wait.wait_s,
                wait_source=wait.source,
                predicted_wait_s=latency.predicted_wait(turn),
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
