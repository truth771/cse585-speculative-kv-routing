"""Argument-aware predictors: key-based length histograms and hashed linear models."""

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
from proxy.predictors.features import (
    assistant_text_tokens,
    classify_output_cap,
    command_tokens,
    first_tool_category,
    hash_idx,
    improved_category_key,
    subcommand_parts,
)
from proxy.predictors.models import BinTable, HashedSoftmax, LengthSamples

_MAX_KEYS = 8192


class CompoundKeyPredictor(ProxyPredictor):
    """Shrink the exact tail rate of each normalized shell command toward the global rate.

    The key is ``improved_category_key``, which resolves compound shell commands, wrappers
    and aliases. A key without lengths uses the global rate. See ``LengthSamples`` for the
    shrinkage.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        prior_strength: Pseudo-count pulling a key toward the global rate.
        online_adapt: Whether live updates change the model.
    """

    name = "arg_compound_key"
    family = "argument"
    supports_args = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        prior_strength: float = 5.0,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.prior_strength = prior_strength
        self._reset()

    def _reset(self) -> None:
        self._samples = LengthSamples(_MAX_KEYS, self.prior_strength)

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        p_long, _, source, history_n = self._samples.best_tail((improved_category_key(turn),), threshold_tokens)
        waits, _ = self._waits.waits_for(turn.categories)
        return Estimate(p_long, waits, source, history_n)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._samples.record(improved_category_key(turn), append_tokens)

    def _state(self) -> dict[str, Any]:
        return self._samples.state()

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._samples.load_state(state)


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
        self._reset()

    def _reset(self) -> None:
        self._coarse = BinTable(_MAX_KEYS, self.m_coarse)
        self._fine = BinTable(_MAX_KEYS, self.m_fine)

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


class ArgumentCapPredictor(ProxyPredictor):
    """Back off the exact tail rate from tool category with output cap, to output cap, to global.

    The output cap comes from explicit line limits, view ranges, and redirections
    (``classify_output_cap``). Each level shrinks toward the level above (see
    ``LengthSamples``). A suppressed-output turn with fewer than 3 lengths at both levels has
    its tail rate scaled by 0.25, since its output is likely small.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        m_cap: Prior strength pulling an output cap toward the global rate.
        m_pair: Prior strength pulling a tool category with output cap toward the output cap.
        online_adapt: Whether live updates change the model.
    """

    name = "arg_caps_heuristic"
    family = "argument"
    supports_args = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        m_cap: float = 4.0,
        m_pair: float = 4.0,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.m_cap = m_cap
        self.m_pair = m_pair
        self._reset()

    def _reset(self) -> None:
        self._caps = LengthSamples(_MAX_KEYS, self.m_cap)
        self._pairs = LengthSamples(_MAX_KEYS, self.m_pair)

    @staticmethod
    def _keys(turn: TurnContext) -> tuple[str, str]:
        """Return the output cap and the tool category with output cap of a tool turn."""
        cap = classify_output_cap(turn)
        return cap, f"{first_tool_category(turn)}::{cap}"

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        cap, pair = self._keys(turn)
        p_cap, n_cap = self._caps.shrunk_tail_prob(cap, threshold_tokens, self._caps.global_tail_prob(threshold_tokens))
        p_pair, n_pair = self._pairs.shrunk_tail_prob(pair, threshold_tokens, p_cap)

        if cap == "suppressed" and n_pair < 3 and n_cap < 3:
            p_pair *= 0.25

        waits, _ = self._waits.waits_for(turn.categories)
        source: Source = "category" if (n_pair or n_cap) else "global"
        return Estimate(p_pair, waits, source, n_pair or n_cap or self._caps.count())

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        cap, pair = self._keys(turn)
        self._caps.record(cap, append_tokens)
        self._pairs.record(pair, append_tokens, count_global=False)

    def _state(self) -> dict[str, Any]:
        return {**nest_state("caps.", self._caps.state()), **nest_state("pairs.", self._pairs.state())}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._caps.load_state(unnest_state("caps.", state))
        self._pairs.load_state(unnest_state("pairs.", state))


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


class AssistantTextLinearPredictor(ProxyPredictor):
    """Fit an AdaGrad softmax regression over hashed assistant-text tokens to the 12 length bins.

    The model reads only the text the assistant wrote before the tool call, never the call
    itself. Offline fitting replays the turns in order, and checkpoints keep the weights and
    bias and restart the AdaGrad accumulators, as for ``arg_hashed_linear``.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        dim: Number of hash buckets.
        lr: AdaGrad learning rate.
        l2: L2 penalty on the weights of active features.
        online_adapt: Whether live updates change the model.
    """

    name = "assistant_text_linear"
    family = "argument"
    supports_assistant_text = True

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

    def _indices(self, turn: TurnContext) -> list[int]:
        return [hash_idx(token, self.dim) for token in assistant_text_tokens(turn)]

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        p_long = cdf_tail_prob(self._model.probs(self._indices(turn)), threshold_tokens)
        waits, _ = self._waits.waits_for(turn.categories)
        return Estimate(p_long, waits, "category" if turn.assistant_text else "global", self._n_seen)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._model.step(self._indices(turn), bin_index(append_tokens))

    def _state(self) -> dict[str, Any]:
        return self._model.state()

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._model.load_state(state, online_adapt=self.online_adapt)
