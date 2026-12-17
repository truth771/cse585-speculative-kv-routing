"""Adapter that scores the shipped proxy predictors inside the offline lab."""

from __future__ import annotations

from collections.abc import Sequence

from analysis.predictors.base import BasePredictor
from proxy.predictor import Estimate, TurnContext
from proxy.predictors import make_predictor
from proxy.predictors.base import LabeledTurn


class ShippedPredictor(BasePredictor):
    """Expose one shipped ``ProxyPredictor`` through the lab ``BasePredictor`` contract.

    The wrapped predictor is built with the ``make_predictor`` defaults
    (``min_history=20``, ``default_p_long=0.0``, ``online_adapt=True``). These
    equal the ``predictor:`` settings in ``deploy/config.yaml``, so lab scores
    reflect live behavior, including the cold-start rule.

    Args:
        name: Name of a design in ``proxy.predictors.PREDICTORS``.

    Raises:
        ValueError: If ``name`` is not a shipped design.
    """

    def __init__(self, name: str) -> None:
        self._predictor = make_predictor(name)
        self.name = self._predictor.name
        self.family = self._predictor.family
        self.supports_args = self._predictor.supports_args
        self.supports_assistant_text = self._predictor.supports_assistant_text

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Train the wrapped predictor on offline labeled turns.

        Args:
            turns: Training turns in session and turn order.
        """
        self._predictor.fit_offline(turns)

    def predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Estimate long-append probability and waits without mutating state.

        Args:
            turn: Pre-return context for the pending turn.
            threshold_tokens: Inclusive append-length threshold ``L*_0(b)``.

        Returns:
            The wrapped predictor's ``Estimate``.
        """
        return self._predictor.predict_turn(turn, threshold_tokens)

    def update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Record the observed outcome of a turn after prediction.

        Args:
            turn: Pre-return context for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None`` if unrecorded.
        """
        self._predictor.update_turn(turn, append_tokens, wait_s)
