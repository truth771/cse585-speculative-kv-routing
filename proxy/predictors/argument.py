"""Argument-aware predictors: a smoothed subcommand hierarchy and a hashed linear model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from proxy.predictor import Estimate, Source, TurnContext
from proxy.predictors.base import (
    LabeledTurn,
    ProxyPredictor,
    bin_index,
    cdf_tail_prob,
    has_tool,
    nest_state,
    unnest_state,
)
from proxy.predictors.features import classify_output_cap, command_tokens, hash_idx, subcommand_parts
from proxy.predictors.models import BinTable, HashedSoftmax

_MAX_HIERARCHY_KEYS = 8192


class SubcommandHierarchyPredictor(ProxyPredictor):
    """Smooth 12-bin length histograms through three levels: global, executable, and subcommand.

    Each level is a Dirichlet posterior whose prior is the level above.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        m_coarse: Prior weight pulling an executable toward the global counts.
        m_fine: Prior weight pulling an executable, subcommand, and output cap toward the executable.
        online_adapt: Whether live updates change the model.
    """

    name = "arg_subcommand_hierarchy"
    family = "argument"
    supports_args = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        m_coarse: float = 5.0,
        m_fine: float = 4.0,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.m_coarse = m_coarse
        self.m_fine = m_fine
        self._max_keys = _MAX_HIERARCHY_KEYS
        self._reset()

    def _reset(self) -> None:
        self._coarse = BinTable(_MAX_HIERARCHY_KEYS, self.m_coarse)
        self._fine = BinTable(_MAX_HIERARCHY_KEYS, self.m_fine)

    @staticmethod
    def _hierarchy_keys(turn: TurnContext) -> tuple[str, str]:
        """Return the executable key and the executable, subcommand, and cap key of a tool turn."""
        coarse, mode = subcommand_parts(turn)
        if coarse is None:
            raise ValueError("turn has no tool call")
        return coarse, f"{coarse}::{mode or 'plain'}::{classify_output_cap(turn)}"

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        coarse, fine = self._hierarchy_keys(turn)
        p_g = self._coarse.global_probs()
        n_g = self._coarse.n_global
        p_c, n_c = self._coarse.shrunk(coarse, p_g)
        p_f, n_f = self._fine.shrunk(fine, p_c)

        waits, _ = self._waits.waits_for(turn.categories)
        source: Source = "category" if (n_f > 0.0 or n_c > 0.0) else "global"
        history_n = int(round(n_f)) if n_f > 0.0 else (int(round(n_c)) if n_c > 0.0 else int(round(n_g)))
        return Estimate(cdf_tail_prob(p_f, threshold_tokens), waits, source, history_n)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        coarse, fine = self._hierarchy_keys(turn)
        self._coarse.record(coarse, append_tokens)
        self._fine.record(fine, append_tokens)

    def _state(self) -> dict[str, Any]:
        return {**nest_state("coarse.", self._coarse.state()), **nest_state("fine.", self._fine.state())}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._coarse.load_state(unnest_state("coarse.", state))
        self._fine.load_state(unnest_state("fine.", state))


class HashedLinearArgPredictor(ProxyPredictor):
    """Fit an AdaGrad softmax regression over hashed argument tokens to the 12 length bins.

    Offline training runs two shuffled epochs with seed 17. Checkpoints keep the weights and
    bias and restart the AdaGrad accumulators, larger when the loaded model keeps adapting.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        dim: Number of hash buckets.
        lr: AdaGrad learning rate.
        l2: L2 penalty on the weights of active features.
        online_adapt: Whether live updates change the model.
    """

    name = "arg_hashed_linear"
    family = "argument"
    supports_args = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        dim: int = 2048,
        lr: float = 0.2,
        l2: float = 1e-4,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.dim = dim
        self.lr = lr
        self.l2 = l2
        self._reset()

    def _reset(self) -> None:
        self._model = HashedSoftmax(self.dim, self.lr, self.l2)

    def indices_for(self, turn: TurnContext) -> list[int]:
        """Compute hashed feature indices in ``0..dim - 1`` for ``turn``.

        Args:
            turn: Pre-return turn context.

        Returns:
            List of hashed feature bucket indices.
        """
        return [hash_idx(token, self.dim) for token in command_tokens(turn)]

    def predict_bin_probs(self, turn: TurnContext) -> np.ndarray:
        """Return the 12-bin softmax probability vector for ``turn`` without mutation.

        Args:
            turn: Pre-return turn context.

        Returns:
            Normalized 12-bin probability vector aligned with ``LENGTH_BINS``.
        """
        return self._model.probs(self.indices_for(turn))

    def _fit(self, turns: Sequence[LabeledTurn]) -> None:
        self._model.fit(
            [
                (self.indices_for(labeled.features), bin_index(labeled.append_tokens))
                for labeled in turns
                if has_tool(labeled.features)
            ]
        )

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        p_long = cdf_tail_prob(self.predict_bin_probs(turn), threshold_tokens)
        waits, _ = self._waits.waits_for(turn.categories)
        return Estimate(p_long, waits, "category", self._n_seen)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._model.step(self.indices_for(turn), bin_index(append_tokens))

    def _state(self) -> dict[str, Any]:
        return self._model.state()

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._model.load_state(state, online_adapt=self.online_adapt)
