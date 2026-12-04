"""Use history to decide whether to stage during the tool wait."""

from __future__ import annotations

from proxy.cost import CostModel
from proxy.policies.base import StageDecision, StagingPolicy, ToolEvent, estimated_decision
from proxy.predictor import Predictor
from proxy.records import Reason
from proxy.session import SessionState


class Predictive(StagingPolicy):
    """Stage only when the empirical length and wait estimates justify it."""

    name = "predictive"

    def __init__(self, cost: CostModel, predictor: Predictor) -> None:
        """Bind the final-route thresholds and the online histories."""
        super().__init__(cost)
        self.predictor = predictor

    def decide_staging(self, session: SessionState, event: ToolEvent) -> StageDecision:
        """Return the staging decision without learning this turn's outcome."""
        if not any(event.categories):
            return StageDecision.no(Reason.NON_TOOL)
        threshold, _ = self.cost.final_thresholds(event.b, event.m_h, event.m_r)
        estimate = self.predictor.predict(event.categories, threshold)
        return estimated_decision(
            self.cost, event, estimate.p_long, estimate.waits_s, estimate.source, estimate.history_n
        )
