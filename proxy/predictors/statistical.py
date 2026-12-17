"""Statistical and session-state predictors adapted for live proxy routing."""

from __future__ import annotations

import sys
from collections import OrderedDict, deque
from collections.abc import Mapping
from typing import Any

import numpy as np

from proxy.predictor import Estimate, Source, TurnContext
from proxy.predictors.base import (
    LENGTH_BINS,
    NUM_LENGTH_BINS,
    ProxyPredictor,
    WaitStore,
    bin_index,
    cdf_tail_prob,
    nest_state,
    pack_lru_table,
    record_lru_bin,
    state_array,
    unnest_state,
    unpack_lru_table,
)

_MAX_BETA_CATEGORIES = 4096
_SESSION_HISTORY_MAXLEN = 64


class BaselineEmpiricalPredictor(ProxyPredictor):
    """Estimate from the empirical append lengths and waits of the turn's category.

    Each tool turn adds its append length to the global history. A turn with exactly
    one observation, which is a tool, also adds it to that tool's history. A
    category's history is used once it holds more than ``min_history`` lengths.
    Among the categories of a turn, the one with the largest probability wins, and
    the first wins ties. Histories are unbounded, and so are the wait samples.
    """

    name = "baseline_empirical"
    family = "statistical"
    supports_args = False

    def __init__(self, min_history: int = 20, default_p_long: float = 0.0, *, online_adapt: bool = True) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self._waits = WaitStore(max_waits=sys.maxsize, max_categories=sys.maxsize)
        self._reset()

    def _reset(self) -> None:
        self._lengths: list[int] = []
        self._cat_lengths: dict[str, list[int]] = {}

    def _cold_start_estimate(self, turn: TurnContext) -> Estimate | None:
        """Apply ``min_history`` to the history size even after a checkpoint load."""
        if not any(category is not None for category in turn.categories) or self._n_seen <= self._min_history:
            return Estimate(self._default_p_long, (), "default", self._n_seen)
        return None

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        best_p = -1.0
        best_lengths = self._lengths
        best_category: str | None = None

        for category in dict.fromkeys(turn.categories):
            if category is None:
                continue

            lengths = self._cat_lengths.get(category)
            if lengths is None or len(lengths) <= self._min_history:
                lengths, source_category = self._lengths, None
            else:
                source_category = category

            p_long = sum(length >= threshold_tokens for length in lengths) / len(lengths)
            if p_long > best_p:
                best_p, best_lengths, best_category = p_long, lengths, source_category

        if best_category is None:
            return Estimate(best_p, tuple(self._waits.global_waits), "global", len(best_lengths))
        return Estimate(best_p, tuple(self._waits.cat_waits.get(best_category, ())), "category", len(best_lengths))

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._lengths.append(append_tokens)
        if len(turn.categories) == 1:
            self._cat_lengths.setdefault(turn.categories[0], []).append(append_tokens)

    def _state(self) -> dict[str, Any]:
        keys = list(self._cat_lengths)
        return {
            "lengths": np.asarray(self._lengths, dtype=np.int64),
            "cat_keys": keys,
            "cat_counts": [len(self._cat_lengths[key]) for key in keys],
            "cat_lengths": np.asarray([n for key in keys for n in self._cat_lengths[key]], dtype=np.int64),
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        keys, counts, flat = state["cat_keys"], state["cat_counts"], state["cat_lengths"].tolist()
        if len(keys) != len(counts) or sum(counts) != len(flat):
            raise ValueError("category lengths do not match their counts")

        self._lengths = state["lengths"].tolist()
        self._cat_lengths = {}
        start = 0
        for key, count in zip(keys, counts, strict=True):
            self._cat_lengths[key] = flat[start : start + count]
            start += count


class BetaShrinkagePredictor(ProxyPredictor):
    """Shrink per-category 12-bin length histograms toward a global Dirichlet prior.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        prior_strength: Pseudo-count pulling a category toward the global distribution.
        min_cat_waits: Category wait samples required before preferring them to global waits.
        online_adapt: Whether live updates change the model.
    """

    name = "beta_shrinkage"
    family = "statistical"
    supports_args = False

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        prior_strength: float = 5.0,
        min_cat_waits: int = 3,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.prior_strength = prior_strength
        self.min_cat_waits = min_cat_waits
        self._max_categories = _MAX_BETA_CATEGORIES
        self._reset()

    def _reset(self) -> None:
        self._global_bins = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        self._cat_bins: OrderedDict[str, np.ndarray] = OrderedDict()

    def _global_probs(self) -> np.ndarray:
        uniform = np.full(NUM_LENGTH_BINS, 1.0 / NUM_LENGTH_BINS, dtype=np.float64)
        return (self._global_bins + uniform) / (float(self._global_bins.sum()) + 1.0)

    def _category_probs(self, category: str, p_global: np.ndarray) -> tuple[np.ndarray, float]:
        """Return the shrunk distribution of ``category`` and its sample count."""
        counts = self._cat_bins.get(category)
        n_cat = float(counts.sum()) if counts is not None else 0.0
        if counts is None or n_cat <= 0.0:
            return p_global, 0.0
        return (counts + self.prior_strength * p_global) / (n_cat + self.prior_strength), n_cat

    def predict_bin_probs(self, turn: TurnContext) -> np.ndarray:
        """Return the shrunk bin distribution of the category with the largest expected length.

        Args:
            turn: Pre-return turn context.

        Returns:
            Probability vector aligned with ``LENGTH_BINS``.
        """
        p_global = self._global_probs()
        bins = np.asarray(LENGTH_BINS, dtype=np.float64)
        best_probs = p_global
        best_score = -1.0

        for category in dict.fromkeys(turn.categories):
            if category is None:
                continue

            p_cat, _ = self._category_probs(category, p_global)
            score = float(np.dot(p_cat, bins))
            if score > best_score:
                best_score, best_probs = score, p_cat
        return best_probs.copy()

    def source_for(self, turn: TurnContext) -> tuple[Source, int]:
        """Return the history that the largest expected length selects, and its sample count.

        Args:
            turn: Pre-return turn context with at least one tool category.

        Returns:
            The source label and the number of samples behind it.
        """
        p_global = self._global_probs()
        bins = np.asarray(LENGTH_BINS, dtype=np.float64)
        best_n = 0.0
        best_score = -1.0
        has_cat_history = False

        for category in dict.fromkeys(turn.categories):
            if category is None:
                continue

            p_cat, n_cat = self._category_probs(category, p_global)
            has_cat_history = has_cat_history or n_cat > 0.0
            score = float(np.dot(p_cat, bins))
            if score > best_score:
                best_score, best_n = score, n_cat

        if has_cat_history and best_n > 0.0:
            return "category", int(round(best_n))
        return "global", int(round(float(self._global_bins.sum())))

    def best_estimate(self, turn: TurnContext, threshold_tokens: float) -> tuple[float, str | None, Source, int]:
        """Pick the category with the largest tail probability.

        Args:
            turn: Pre-return turn context with at least one tool category.
            threshold_tokens: Inclusive append-length threshold.

        Returns:
            The tail probability, the winning category, its source, and its sample count.
        """
        p_global = self._global_probs()
        n_global = int(round(float(self._global_bins.sum())))
        best_p = -1.0
        best_category: str | None = None
        best_source: Source = "global"
        best_n = n_global

        for category in dict.fromkeys(turn.categories):
            if category is None:
                continue

            p_cat, n_cat = self._category_probs(category, p_global)
            p_long = cdf_tail_prob(p_cat, threshold_tokens)
            if p_long > best_p:
                best_p, best_category = p_long, category
                best_source = "category" if n_cat > 0.0 else "global"
                best_n = int(round(n_cat)) if n_cat > 0.0 else n_global
        return best_p, best_category, best_source, best_n

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        p_long, category, source, n = self.best_estimate(turn, threshold_tokens)
        waits, _ = self._waits.waits_for(
            (category,) if category is not None else turn.categories, min_cat=self.min_cat_waits
        )
        return Estimate(p_long, waits, source, n)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        target_bin = bin_index(append_tokens)
        self._global_bins[target_bin] += 1.0
        if len(turn.categories) == 1:
            record_lru_bin(self._cat_bins, turn.categories[0], target_bin, self._max_categories)

    def _state(self) -> dict[str, Any]:
        keys, counts = pack_lru_table(self._cat_bins)
        return {"global_bins": self._global_bins.copy(), "cat_keys": keys, "cat_counts": counts}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._global_bins = state_array(state, "global_bins", (NUM_LENGTH_BINS,))
        self._cat_bins = unpack_lru_table(state["cat_keys"], state["cat_counts"], self._max_categories)


class SessionMarkovPredictor(ProxyPredictor):
    """Blend a Beta-shrunk category prior with recency-weighted earlier turns of the same session.

    Session history is not part of the checkpoint.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        session_decay: Weight multiplier for each step back in the session.
        session_prior_weight: Weight of the category prior against the session turns.
        same_cat_boost: Weight multiplier for earlier turns of a category in the pending turn.
        max_sessions: Sessions kept in the recency-ordered cache.
        online_adapt: Whether live updates change the model.
    """

    name = "session_markov"
    family = "statistical"
    supports_args = False

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        session_decay: float = 0.7,
        session_prior_weight: float = 1.5,
        same_cat_boost: float = 2.0,
        max_sessions: int = 2048,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.session_decay = session_decay
        self.session_prior_weight = session_prior_weight
        self.same_cat_boost = same_cat_boost
        self.max_sessions = max_sessions
        self._base = BetaShrinkagePredictor(prior_strength=5.0)
        self._reset()

    def _reset(self) -> None:
        self._base._reset()
        self._session_history: OrderedDict[str, deque[tuple[str | None, int]]] = OrderedDict()

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        history = self._session_history.get(turn.session_id) if turn.session_id else None
        waits, _ = self._waits.waits_for(turn.categories, min_cat=self._base.min_cat_waits)

        if not history:
            p_long, _, source, history_n = self._base.best_estimate(turn, threshold_tokens)
            return Estimate(p_long, waits, source, history_n)

        current_categories = {category for category in turn.categories if category is not None}
        session_bins = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        total = 0.0
        weight = 1.0

        for earlier_category, earlier_bin in reversed(history):
            effective = weight * (self.same_cat_boost if earlier_category in current_categories else 1.0)
            session_bins[earlier_bin] += effective
            total += effective
            weight *= self.session_decay

        blended = (session_bins + self.session_prior_weight * self._base.predict_bin_probs(turn)) / (
            total + self.session_prior_weight
        )
        source, history_n = self._base.source_for(turn)
        return Estimate(cdf_tail_prob(blended, threshold_tokens), waits, source, history_n)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._base._update(turn, append_tokens, wait_s)
        if not turn.session_id:
            return

        history = self._session_history.get(turn.session_id)
        if history is None:
            history = deque(maxlen=_SESSION_HISTORY_MAXLEN)
            self._session_history[turn.session_id] = history
            while len(self._session_history) > self.max_sessions:
                self._session_history.popitem(last=False)
        else:
            self._session_history.move_to_end(turn.session_id)

        history.append((turn.categories[0] if len(turn.categories) == 1 else None, bin_index(append_tokens)))

    def _state(self) -> dict[str, Any]:
        return nest_state("prior.", self._base._state())

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._base._load_state(unnest_state("prior.", state))
        self._session_history.clear()
