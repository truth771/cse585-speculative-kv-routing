"""Always-offload: vLLM's stock bidirectional multi-turn mode.

Initial request: P prefills, D pulls from P and decodes.
Later requests: P gets D's latest kv_transfer_params, pulls the session's
prefix KV from D at request time (transfer on the critical path), prefills
only the new tokens, then D pulls the new KV from P and decodes.

D's params are single-use: once P has read the blocks, D frees them. At
session end the final request's blocks are still held on D; with
router.release_d_blocks on, the router releases them.
"""

from __future__ import annotations

from common.util import now
from router.policies.base import (
    FROM_PREVIOUS,
    Phase,
    Policy,
    PolicyContext,
    RoutedRequest,
    RoutePlan,
    fresh_remote_decode_params,
    pull_from_d_params,
    summarize_kv,
)
from router.state import SessionState


class AlwaysOffloadPolicy(Policy):
    name = "always_offload"
    needs_pd = True

    def route(self, session: SessionState | None, req: RoutedRequest, ctx: PolicyContext) -> RoutePlan:
        P, D = ctx.prefill_instance, ctx.decode_instance
        kind = req.meta.request_kind if req.meta else "initial"
        if session is None or kind == "initial":
            return RoutePlan(
                [Phase(P, "prefill", fresh_remote_decode_params()), Phase(D, "generate", FROM_PREVIOUS)],  # type: ignore[arg-type]
                label="P>D",
            )
        d_params = session.d_kv_params
        if d_params is None:
            # No D blocks to pull (failed or missing earlier response):
            # P recomputes the whole prompt. Logged so it can't hide.
            return RoutePlan(
                [Phase(P, "prefill", fresh_remote_decode_params()), Phase(D, "generate", FROM_PREVIOUS)],  # type: ignore[arg-type]
                label="P>D",
                info={"pull_from_d": False, "reason": "no_d_kv_params"},
            )
        session.d_kv_params = None  # consumed: P's read releases D's blocks
        age = now() - session.d_kv_params_at if session.d_kv_params_at else None
        return RoutePlan(
            [Phase(P, "prefill", pull_from_d_params(d_params)), Phase(D, "generate", FROM_PREVIOUS)],  # type: ignore[arg-type]
            label="D>P>D",
            info={"pull_from_d": True, "d_kv": summarize_kv(d_params), "d_kv_age_s": age},
        )

    async def on_session_end(self, session: SessionState, ctx: PolicyContext) -> None:
        if session.d_kv_params is not None:
            ctx.spawn(ctx.release_d_blocks(session, "always_offload: final blocks never pulled"), "release")
