"""Apply the staging heuristic with true append length and wait."""

from __future__ import annotations

from proxy.policies.base import StageDecision, StagingPolicy, ToolEvent, estimated_decision
from proxy.records import Reason


class Oracle(StagingPolicy):
    """Use ground truth with the shared staging rule, not an optimal routing bound.

    The staged append threshold qualifies the turn, and the wait is scored
    against unstaged offload. This does not compare the residual warm-up
    cost with inline decode at the actual append length.
    """

    name = "oracle"

    def decide_staging(self, event: ToolEvent) -> StageDecision:
        """Return the staging decision given true append and wait values.

        Args:
            event: Matched tool event.

        Returns:
            Result of decide staging.
        """
        if not any(event.categories):
            return StageDecision.no(Reason.NON_TOOL)
        threshold = self.staging_threshold(event)
        if event.oracle is None or event.oracle.new_tokens < threshold:
            return StageDecision.no(Reason.BELOW_THRESHOLD, l_star_0=threshold)
        return estimated_decision(self.cost, event, 1.0, (event.oracle.wait_s,), "oracle", 1, l_star_0=threshold)
