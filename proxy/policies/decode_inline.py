"""Keep appends on D after the initial disaggregated prefill."""

from __future__ import annotations

from proxy.policies.base import Policy, RoutePlan, ValidatedRequest, initial_route
from proxy.records import Reason


class DecodeInline(Policy):
    """Keep resume prefills on D without using any held handles."""

    name = "decode_inline"

    def route(self, req: ValidatedRequest) -> RoutePlan:
        """Return the forced prefill or a direct D route.

        Args:
            req: Req.

        Returns:
            Result of route.
        """
        return initial_route(req) or RoutePlan("D", Reason.INLINE)
