"""Route from the actual append length without staging."""

from __future__ import annotations

from proxy.cost import CostModel
from proxy.policies.base import Policy, RoutePlan, ValidatedRequest, final_route


class Reactive(Policy):
    """Compare actual append lengths with the unstaged offload threshold.

    Bind the thresholds used for unstaged resumes.

    Args:
        cost: Cost model.
    """

    name = "reactive"

    def __init__(self, cost: CostModel) -> None:
        self.cost = cost

    def route(self, req: ValidatedRequest) -> RoutePlan:
        """Return the lower-cost route under the actual append length.

        Args:
            req: Req.

        Returns:
            Result of route.
        """
        return final_route(self.cost, req, staging=False)
