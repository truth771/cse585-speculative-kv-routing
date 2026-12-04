"""Route from the actual append length without staging."""

from __future__ import annotations

from proxy.cost import CostModel
from proxy.policies.base import Policy, RoutePlan, ValidatedRequest, final_route
from proxy.session import SessionState


class Reactive(Policy):
    """Compare actual append lengths with the unstaged offload threshold."""

    name = "reactive"

    def __init__(self, cost: CostModel) -> None:
        """Bind the thresholds used for unstaged resumes."""
        self.cost = cost

    def route(self, session: SessionState | None, req: ValidatedRequest) -> RoutePlan:
        """Return the lower-cost route under the actual append length."""
        return final_route(self.cost, req, staging=False)
