"""Stage every eligible tool turn and route on its actual append."""

from __future__ import annotations

from proxy.policies.base import StageDecision, StagingPolicy, ToolEvent
from proxy.records import Reason
from proxy.session import SessionState


class StageAlways(StagingPolicy):
    """Request a warm-up whenever a turn includes a tool."""

    name = "stage_always"

    def decide_staging(self, session: SessionState, event: ToolEvent) -> StageDecision:
        """Request staging only for a turn with a tool observation."""
        if not any(event.categories):
            return StageDecision.no(Reason.NON_TOOL)
        return StageDecision(True, Reason.STAGED, event.mode)
