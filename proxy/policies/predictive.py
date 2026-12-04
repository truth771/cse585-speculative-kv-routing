"""Use history to decide whether to stage during the tool wait."""

from __future__ import annotations

from statistics import median

from proxy.cost import CostModel, StageInputs
from proxy.policies.base import StageDecision, ToolEvent
from proxy.policies.stage_always import StageAlways
from proxy.predictor import Predictor
from proxy.records import Reason
from proxy.session import SessionState


def estimated_decision(
    cost: CostModel,
    event: ToolEvent,
    p_long: float,
    waits_s: tuple[float, ...],
    source: str,
    history_n: int,
) -> StageDecision:
    """Apply the shared model and attach the estimates used for staging."""
    if not waits_s:
        return StageDecision(False, Reason.COLD_START, event.mode, source, history_n, p_long)
    inputs = StageInputs(
        b=event.b,
        m_h=event.m_h,
        m_r=event.m_r,
        p_long=p_long,
        waits_s=waits_s,
        mode=event.mode,
        t_pred_s=event.t_pred_s,
    )
    stage, reason = cost.should_stage(inputs)
    stage_s, _ = cost.staging_cost(event.b, event.m_h, event.m_r, event.mode)
    cover = sum(wait_s >= event.t_pred_s + stage_s for wait_s in waits_s) / len(waits_s)
    return StageDecision(stage, reason, event.mode, source, history_n, p_long, median(waits_s), cover)


class Predictive(StageAlways):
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
