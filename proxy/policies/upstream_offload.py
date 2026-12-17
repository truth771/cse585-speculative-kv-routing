"""Reproduce the upstream proxy's always-prefill routing rule."""

from __future__ import annotations

from proxy.policies.base import Policy, RoutePlan, ValidatedRequest, initial_route, offload


class UpstreamOffload(Policy):
    """Run every turn through P and use the latest valid D handle once."""

    name = "upstream_offload"

    def route(self, req: ValidatedRequest) -> RoutePlan:
        """Return the upstream route without consuming a handle.

        Args:
            req: Req.

        Returns:
            Result of route.
        """
        return initial_route(req) or offload(req)
