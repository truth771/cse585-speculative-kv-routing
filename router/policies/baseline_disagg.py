"""Baseline disaggregation (the project's main baseline).

Initial request: prefill on P, D pulls the KV from P and decodes.
Every later request (resume/final) goes straight to D as a plain request with
no kv_transfer_params: D's prefix cache covers the context, so D prefills only
the new tool-output tokens, inline with its other decodes.

In bidirectional mode D holds the initial request's blocks for
decoder_kv_blocks_ttl waiting for a P pull that never comes. With
router.release_d_blocks on, the router releases them right after the initial
request, so D behaves like plain prefix caching (blocks stay cached but
evictable).
"""

from __future__ import annotations

from router.policies.base import (
    FROM_PREVIOUS,
    Phase,
    Policy,
    PolicyContext,
    RequestResult,
    RoutedRequest,
    RoutePlan,
    fresh_remote_decode_params,
)
from router.state import SessionState


class BaselineDisaggPolicy(Policy):
    name = "baseline_disagg"
    needs_pd = True

    def route(self, session: SessionState | None, req: RoutedRequest, ctx: PolicyContext) -> RoutePlan:
        P, D = ctx.prefill_instance, ctx.decode_instance
        kind = req.meta.request_kind if req.meta else "initial"
        if session is None or kind == "initial":
            return RoutePlan(
                [Phase(P, "prefill", fresh_remote_decode_params()), Phase(D, "generate", FROM_PREVIOUS)],  # type: ignore[arg-type]
                label="P>D",
            )
        return RoutePlan([Phase(D, "generate", None)], label="D")  # type: ignore[arg-type]

    async def on_response(self, session: SessionState | None, req: RoutedRequest, result: RequestResult,
                          ctx: PolicyContext) -> None:
        await super().on_response(session, req, result, ctx)
        if session is not None and session.d_kv_params is not None:
            ctx.spawn(ctx.release_d_blocks(session, "baseline_disagg: P never pulls these blocks"), "release")
