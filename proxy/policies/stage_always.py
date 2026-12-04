"""Stage every eligible tool turn and route on its actual append."""

from __future__ import annotations

from proxy.cost import CostModel
from proxy.policies.base import Policy, RoutePlan, StageDecision, ToolEvent, ValidatedRequest, final_route
from proxy.records import Reason
from proxy.session import SessionState


class StageAlways(Policy):
    """Request a warm-up whenever a turn includes a tool."""

    name = "stage_always"

    def __init__(self, cost: CostModel) -> None:
        """Bind the final-route thresholds."""
        self.cost = cost

    def route(self, session: SessionState | None, req: ValidatedRequest) -> RoutePlan:
        """Return the route given the actual append and staging state."""
        return final_route(self.cost, req)

    def decide_staging(self, session: SessionState, event: ToolEvent) -> StageDecision:
        """Request staging only for a turn with a tool observation."""
        if not any(event.categories):
            return StageDecision.no(Reason.NON_TOOL)
        return StageDecision(True, Reason.STAGED, event.mode)
