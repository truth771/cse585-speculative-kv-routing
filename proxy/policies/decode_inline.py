"""Keep appends on D after the initial disaggregated prefill."""

from __future__ import annotations

from proxy.policies.base import Policy, RoutePlan, ValidatedRequest, initial_route
from proxy.records import Reason
from proxy.session import SessionState


class DecodeInline(Policy):
    """Keep resume prefills on D without using any held handles."""

    name = "decode_inline"

    def route(self, session: SessionState | None, req: ValidatedRequest) -> RoutePlan:
        """Return the forced prefill or a direct D route."""
        return initial_route(req) or RoutePlan("D", Reason.INLINE)
