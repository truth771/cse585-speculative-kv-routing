"""Use history to decide whether to stage during the tool wait."""

from __future__ import annotations

from proxy.cost import CostModel
from proxy.policies.base import StageDecision, StagingPolicy, ToolEvent, estimated_decision
from proxy.predictor import PredictorProtocol, TurnContext
from proxy.records import Reason


class Predictive(StagingPolicy):
    """Stage only when the empirical length and wait estimates justify it.

    Bind the final-route thresholds and the online predictor.

    Args:
        cost: Cost model.
        predictor: Token predictor.
        preserve_reactive_routing: Preserve reactive routing.
    """

    name = "predictive"

    def __init__(
        self, cost: CostModel, predictor: PredictorProtocol, *, preserve_reactive_routing: bool = False
    ) -> None:
        super().__init__(cost, preserve_reactive_routing=preserve_reactive_routing)
        self.predictor: PredictorProtocol = predictor

    def decide_staging(self, event: ToolEvent) -> StageDecision:
        """Return the staging decision without learning this turn's outcome.

        Args:
            event: Matched tool event.

        Returns:
            Result of decide staging.
        """
        if not any(event.categories):
            return StageDecision.no(Reason.NON_TOOL)
        threshold = self.staging_threshold(event)

        turn = TurnContext(
            session_id=event.session_id,
            turn_idx=event.turn_idx,
            benchmark=event.source,
            categories=event.categories,
            tool_calls=event.tool_calls,
            prefix_tokens=event.prefix_len,
            assistant_tokens=event.assistant_tokens,
        )

        estimate = self.predictor.predict_turn(turn, threshold)
        return estimated_decision(
            self.cost, event, estimate.p_long, estimate.waits_s, estimate.source, estimate.history_n, l_star_0=threshold
        )
