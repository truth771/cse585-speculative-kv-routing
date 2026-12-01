"""Policy interface.

A policy sees three events per session and answers one question:

    on_tool_call(session, event, ctx)      the model just emitted a tool call
                                           (Step 5: predict, maybe pre-stage)
    route(session, request, ctx) -> plan   where this request prefills/decodes
    on_response(session, request, result, ctx)   update state after a request
    on_session_end(session, ctx)           release anything still held

A RoutePlan is an ordered list of phases. Every phase but the last is a
prefill-only call (max_tokens=1, not streamed) whose returned
kv_transfer_params can feed the next phase; the last phase generates and is
streamed back to the client.

Policies never talk HTTP themselves. They get a PolicyContext for side
effects: background requests (Step 4 warm-ups), releasing D's held blocks,
and logging.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Awaitable, Literal, Protocol

from router.state import SessionState

# Marker: use the kv_transfer_params returned by the previous phase.
FROM_PREVIOUS = "from_previous"


@dataclass
class Phase:
    instance: str  # instance name from the deployment config ("P", "D", "S0", ...)
    role: Literal["prefill", "generate"]
    # kv_transfer_params to attach: a dict, None, or FROM_PREVIOUS.
    kv_params: dict[str, Any] | str | None = None


@dataclass
class RoutePlan:
    phases: list[Phase]
    label: str  # short description logged and returned in x-agentic-route, e.g. "P>D"
    # Free-form decision details for the router log.
    info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.phases or self.phases[-1].role != "generate":
            raise ValueError("a RoutePlan must end with a generate phase")
        if any(p.role != "prefill" for p in self.phases[:-1]):
            raise ValueError("only the last phase may generate")


@dataclass
class AgenticMeta:
    """Session metadata the replayer attaches as the top-level ``agentic``
    field; the router removes it before forwarding."""

    session_id: str
    turn_idx: int = 0
    request_kind: str = "initial"  # initial | resume | final
    new_tokens: int | None = None
    prompt_len: int | None = None
    observations: list[dict[str, Any]] = field(default_factory=list)
    tool_output_len: int | None = None
    source: str | None = None

    @classmethod
    def parse(cls, raw: dict[str, Any] | None) -> "AgenticMeta | None":
        if not raw or "session_id" not in raw:
            return None
        known = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw}
        return cls(**known)


@dataclass
class RoutedRequest:
    request_id: str
    body: dict[str, Any]  # OpenAI completions body, without "agentic"
    meta: AgenticMeta | None
    t_recv: float


@dataclass
class RequestResult:
    plan_label: str
    final_instance: str
    kv_out: dict[str, Any] | None  # kv_transfer_params returned by the generating instance
    usage: dict[str, Any] | None
    error: str | None
    t_first_chunk: float | None
    t_done: float | None


class PolicyContext(Protocol):
    """What the router offers policies. Implemented by router.server.Router."""

    prefill_instance: str | None  # name of the P instance (P/D deployments)
    decode_instance: str | None  # name of the D instance
    instance_names: list[str]
    sessions: Any  # SessionStore

    def spawn(self, coro: Awaitable[Any], label: str) -> None: ...

    async def release_d_blocks(self, session: SessionState, reason: str) -> bool: ...

    def log_event(self, event: str, **fields: Any) -> None: ...


def fresh_remote_decode_params() -> dict[str, Any]:
    """kv_transfer_params for a P request with no blocks to pull: P computes
    the full prompt and holds its blocks for D (vLLM toy-proxy convention)."""
    return {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }


def pull_from_d_params(d_params: dict[str, Any]) -> dict[str, Any]:
    """kv_transfer_params telling P to pull D's blocks (bidirectional mode),
    as disagg_proxy_multiturn.py builds them."""
    params = copy.deepcopy(d_params)
    params["do_remote_decode"] = True
    params["do_remote_prefill"] = False
    return params


def summarize_kv(params: dict[str, Any] | None) -> dict[str, Any] | None:
    """Compact form of kv_transfer_params for logs."""
    if not params:
        return None
    blocks = params.get("remote_block_ids")
    n_blocks = None
    if isinstance(blocks, list) and blocks:
        n_blocks = [len(g) for g in blocks] if isinstance(blocks[0], list) else len(blocks)
    return {
        "do_remote_prefill": params.get("do_remote_prefill"),
        "do_remote_decode": params.get("do_remote_decode"),
        "remote_engine_id": params.get("remote_engine_id"),
        "remote_request_id": params.get("remote_request_id"),
        "remote_num_tokens": params.get("remote_num_tokens"),
        "n_blocks": n_blocks,
        "expiry": params.get("remote_blocks_expiry_time"),
    }


class Policy(ABC):
    name: str = "base"
    #: True if the policy needs one P (kv_producer) and one D (kv_consumer).
    needs_pd: bool = False

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg

    async def on_session_start(self, session: SessionState, ctx: PolicyContext) -> None:
        return None

    async def on_tool_call(self, session: SessionState, event: dict[str, Any], ctx: PolicyContext) -> None:
        """Step 5 hook. Default: remember the event, do nothing."""
        session.last_tool_event = event

    @abstractmethod
    def route(self, session: SessionState | None, req: RoutedRequest, ctx: PolicyContext) -> RoutePlan: ...

    async def on_response(self, session: SessionState | None, req: RoutedRequest, result: RequestResult,
                          ctx: PolicyContext) -> None:
        if session is None:
            return
        session.turn_count += 1
        session.last_route = result.plan_label
        if result.error is None:
            session.kv_holder = result.final_instance
            if result.final_instance == ctx.decode_instance and result.kv_out:
                session.d_kv_params = result.kv_out
                session.d_kv_params_at = result.t_done

    async def on_session_end(self, session: SessionState, ctx: PolicyContext) -> None:
        return None
