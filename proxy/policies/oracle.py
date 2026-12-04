"""Use true append length and wait for an upper-bound staging policy."""

from __future__ import annotations

from proxy.policies.base import StageDecision, ToolEvent
from proxy.policies.predictive import estimated_decision
from proxy.policies.stage_always import StageAlways
from proxy.records import Reason
from proxy.session import SessionState


class Oracle(StageAlways):
    """Stage true long tool turns when the wait covers enough work."""

    name = "oracle"

    def decide_staging(self, session: SessionState, event: ToolEvent) -> StageDecision:
        """Return the staging decision given true append and wait values."""
        if not any(event.categories):
            return StageDecision.no(Reason.NON_TOOL)
        threshold, _ = self.cost.final_thresholds(event.b, event.m_h, event.m_r)
        if event.oracle is None or event.oracle.new_tokens < threshold:
            return StageDecision.no(Reason.BELOW_THRESHOLD)
        return estimated_decision(self.cost, event, 1.0, (event.oracle.wait_s,), "oracle", 1)
