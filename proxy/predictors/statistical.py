"""Statistical and session-state predictors: empirical, Beta-shrunk, recency-weighted, log-normal, and session-aware."""

from __future__ import annotations

import math
import sys
from collections import deque
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from proxy.predictor import Estimate, Source, TurnContext
from proxy.predictors.base import (
    NUM_LENGTH_BINS,
    ProxyPredictor,
    WaitStore,
    bin_index,
    cdf_tail_prob,
    nest_state,
    pack_ragged,
    sole_tool_category,
    state_array,
    unnest_state,
    unpack_ragged,
)
from proxy.predictors.models import BinTable, LengthSamples, LruCache

SESSION_HISTORY_MAXLEN = 64
_MAX_CATEGORIES = 4096


def recency_bin_counts(
    history: Iterable[tuple[str | None, int]], categories: set[str], decay: float, same_cat_boost: float
) -> tuple[np.ndarray, float]:
    """Count the length bins of earlier session turns, weighting recent turns more.

    Args:
        history: ``(category, length bin)`` of earlier turns, oldest first.
        categories: Tool categories of the pending turn.
        decay: Weight multiplier for each step back, starting at weight one for the latest turn.
        same_cat_boost: Weight multiplier for earlier turns whose category is in ``categories``.

    Returns:
        The weighted count of each bin and the total weight.
    """
    counts = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
    total = 0.0
    weight = 1.0

    for earlier_category, earlier_bin in reversed(history):
        effective = weight * (same_cat_boost if earlier_category in categories else 1.0)
        counts[earlier_bin] += effective
        total += effective
        weight *= decay
    return counts, total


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
        self._samples = LengthSamples(max_keys=sys.maxsize)

    def _cold_start_estimate(self, turn: TurnContext) -> Estimate | None:
        """Apply ``min_history`` to the history size even after a checkpoint load."""
        if not any(category is not None for category in turn.categories) or self._n_seen <= self._min_history:
            return Estimate(self._default_p_long, (), "default", self._n_seen)
        return None

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        best_p = -1.0
        best_source_key: str | None = None

        for category in dict.fromkeys(turn.categories):
            if category is None:
                continue

            source_key = category if self._samples.count(category) > self._min_history else None
            p_long = self._samples.tail_count(source_key, threshold_tokens) / self._samples.count(source_key)
            if p_long > best_p:
                best_p, best_source_key = p_long, source_key

        history_n = self._samples.count(best_source_key)
        if best_source_key is None:
            return Estimate(best_p, tuple(self._waits.global_waits), "global", history_n)
        return Estimate(best_p, tuple(self._waits.cat_waits.get(best_source_key, ())), "category", history_n)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._samples.record(turn.categories[0] if len(turn.categories) == 1 else None, append_tokens)

    def _state(self) -> dict[str, Any]:
        return self._samples.state()

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._samples.load_state(state)


class BetaShrinkagePredictor(ProxyPredictor):
    """Shrink the exact tail rate of each category toward the global rate.

    A category with ``n`` lengths, ``k`` of them at or above the threshold, has the rate
    ``(k + s * p_global) / (n + s)`` for prior strength ``s``. The global rate is
    ``(k + 0.5) / (n + 1)``. Among the categories of a turn, the largest rate wins, and the
    first wins ties.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        prior_strength: Pseudo-count pulling a category toward the global rate.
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
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.prior_strength = prior_strength
        self._reset()

    def _reset(self) -> None:
        self._samples = LengthSamples(prior_strength=self.prior_strength)

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        p_long, category, source, history_n = self._samples.best_tail(turn.categories, threshold_tokens)
        waits, _ = self._waits.waits_for((category,) if category is not None else turn.categories)
        return Estimate(p_long, waits, source, history_n)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._samples.record_categories(turn.categories, append_tokens)

    def _state(self) -> dict[str, Any]:
        return self._samples.state()

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._samples.load_state(state)


class EwmaRecencyPredictor(ProxyPredictor):
    """Weight the latest append lengths of each category more, shrunk toward a global recency estimate.

    The global window and the window of each category (for turns with one tool
    observation) keep the latest ``window_size`` lengths. Each step back in a window
    multiplies the weight of a length by ``gamma``. A category estimate is the weighted
    share of lengths at or above the threshold, shrunk toward the global estimate with
    pseudo-weight ``prior_weight``. The category with the largest estimate wins, and the
    first wins ties.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        gamma: Weight multiplier for each step back in a window.
        window_size: Lengths kept per window.
        prior_weight: Pseudo-weight pulling a category toward the global estimate.
        online_adapt: Whether live updates change the model.
    """

    name = "ewma_recency"
    family = "statistical"
    supports_args = False

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        gamma: float = 0.92,
        window_size: int = 64,
        prior_weight: float = 3.0,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.gamma = gamma
        self.window_size = window_size
        self.prior_weight = prior_weight
        self._reset()

    def _reset(self) -> None:
        self._lengths: deque[int] = deque(maxlen=self.window_size)
        self._cat_lengths: LruCache[deque[int]] = LruCache(_MAX_CATEGORIES)

    def _weighted_hits(self, lengths: deque[int] | None, threshold_tokens: float) -> tuple[float, float]:
        """Return the weight of the lengths at or above the threshold and the total weight."""
        hits = total = 0.0
        weight = 1.0
        for length in reversed(lengths or ()):
            if length >= threshold_tokens:
                hits += weight
            total += weight
            weight *= self.gamma
        return hits, total

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        g_hits, g_total = self._weighted_hits(self._lengths, threshold_tokens)
        p_global = (g_hits + 0.5) / (g_total + 1.0)

        best_p = -1.0
        best_category: str | None = None
        best_source: Source = "global"
        best_n = len(self._lengths)

        for category in dict.fromkeys(turn.categories):
            if category is None:
                continue

            lengths = self._cat_lengths.get(category)
            c_hits, c_total = self._weighted_hits(lengths, threshold_tokens)
            p_cat = (c_hits + self.prior_weight * p_global) / (c_total + self.prior_weight)
            if p_cat > best_p:
                best_p, best_category = p_cat, category
                best_source = "category" if lengths else "global"
                best_n = len(lengths) if lengths else len(self._lengths)

        waits, _ = self._waits.waits_for((best_category,) if best_category is not None else turn.categories)
        return Estimate(best_p, waits, best_source, best_n)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._lengths.append(append_tokens)
        if (category := sole_tool_category(turn.categories)) is not None:
            self._cat_lengths.touch(category, lambda: deque(maxlen=self.window_size)).append(append_tokens)

    def _state(self) -> dict[str, Any]:
        keys, counts, lengths = pack_ragged(self._cat_lengths, np.int64)
        return {
            "lengths": np.asarray(self._lengths, dtype=np.int64),
            "cat_keys": keys,
            "cat_counts": counts,
            "cat_lengths": lengths,
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        groups = unpack_ragged(state["cat_keys"], state["cat_counts"], state["cat_lengths"])

        self._lengths = deque(state["lengths"].tolist(), maxlen=self.window_size)
        self._cat_lengths = LruCache(_MAX_CATEGORIES)
        for key, lengths in groups.items():
            self._cat_lengths[key] = deque(lengths, maxlen=self.window_size)


class LogNormalPredictor(ProxyPredictor):
    """Model log append length as a normal distribution per category, shrunk toward the global one.

    A category with ``n`` turns of mean ``m`` has the mean ``(n * m + s * mu) / (n + s)``
    for global mean ``mu`` and prior strength ``s``. Its variance is the pooled
    within-category, global, and between-mean variance, never below ``var_floor``. Only
    turns with one tool observation count toward a category. The category with the
    largest tail probability wins, and the first wins ties.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        prior_strength: Pseudo-count ``s`` pulling a category toward the global distribution.
        var_floor: Smallest variance of log1p length.
        online_adapt: Whether live updates change the model.
    """

    name = "lognormal_dist"
    family = "statistical"
    supports_args = False

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        prior_strength: float = 5.0,
        var_floor: float = 0.25,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.prior_strength = prior_strength
        self.var_floor = var_floor
        self._reset()

    def _reset(self) -> None:
        # Each moment row holds the turn count, the sum of log1p lengths, and the sum of their squares.
        self._global = np.zeros(3, dtype=np.float64)
        self._cats: LruCache[np.ndarray] = LruCache(_MAX_CATEGORIES)

    def _category_tail_prob(self, moments: np.ndarray | None, mu_g: float, var_g: float, threshold: float) -> float:
        if moments is None:
            mu, var = mu_g, var_g
        else:
            n, total, total_sq = moments.tolist()
            mean = total / n
            spread = max(0.0, total_sq - n * mean * mean)
            m = self.prior_strength

            mu = (n * mean + m * mu_g) / (n + m)
            between = (n * m / (n + m)) * ((mean - mu_g) ** 2)
            var = max(self.var_floor, (spread + m * var_g + between) / (n + m))

        z = (math.log1p(threshold) - mu) / math.sqrt(var)
        return float(min(1.0, max(0.0, 0.5 * math.erfc(z / math.sqrt(2.0)))))

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        n_global, total, total_sq = self._global.tolist()
        mu_g = total / n_global
        var_g = max(self.var_floor, max(0.0, total_sq - n_global * mu_g * mu_g) / n_global)

        best_p = -1.0
        best_category: str | None = None
        best_source: Source = "global"
        best_n = int(n_global)

        for category in dict.fromkeys(turn.categories):
            if category is None:
                continue

            moments = self._cats.get(category)
            if threshold_tokens <= 0.0:
                p_cat = 1.0
            elif math.isinf(threshold_tokens):
                p_cat = 0.0
            else:
                p_cat = self._category_tail_prob(moments, mu_g, var_g, threshold_tokens)

            if p_cat > best_p:
                best_p, best_category = p_cat, category
                best_source = "category" if moments is not None else "global"
                best_n = int(moments[0]) if moments is not None else int(n_global)

        waits, _ = self._waits.waits_for((best_category,) if best_category is not None else turn.categories)
        return Estimate(best_p, waits, best_source, best_n)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        y = math.log1p(append_tokens)
        row = np.array([1.0, y, y * y])

        self._global += row
        if (category := sole_tool_category(turn.categories)) is not None:
            self._cats.touch(category, lambda: np.zeros(3, dtype=np.float64))[:] += row

    def _state(self) -> dict[str, Any]:
        keys = list(self._cats)
        moments = np.stack([self._cats[key] for key in keys]) if keys else np.zeros((0, 3))
        return {"global_moments": self._global.copy(), "cat_keys": keys, "cat_moments": moments}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        keys = state["cat_keys"]
        moments = state_array(state, "cat_moments", (len(keys), 3))

        self._global = state_array(state, "global_moments", (3,))
        self._cats = LruCache(_MAX_CATEGORIES)
        for key, row in zip(keys, moments, strict=True):
            self._cats[key] = row.copy()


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
        self._reset()

    def _reset(self) -> None:
        self._prior = BinTable(prior_strength=5.0)
        self._session_history: LruCache[deque[tuple[str | None, int]]] = LruCache(self.max_sessions)

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        history = self._session_history.get(turn.session_id) if turn.session_id else None
        waits, _ = self._waits.waits_for(turn.categories)

        if not history:
            p_long, _, source, history_n = self._prior.best_tail(turn.categories, threshold_tokens)
            return Estimate(p_long, waits, source, history_n)

        current_categories = {category for category in turn.categories if category is not None}
        session_bins, total = recency_bin_counts(history, current_categories, self.session_decay, self.same_cat_boost)
        blended = (session_bins + self.session_prior_weight * self._prior.longest_probs(turn.categories)) / (
            total + self.session_prior_weight
        )
        source, history_n = self._prior.longest_source(turn.categories)
        return Estimate(cdf_tail_prob(blended, threshold_tokens), waits, source, history_n)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._prior.record_categories(turn.categories, append_tokens)
        if not turn.session_id:
            return

        history = self._session_history.touch(turn.session_id, lambda: deque(maxlen=SESSION_HISTORY_MAXLEN))
        history.append((turn.categories[0] if len(turn.categories) == 1 else None, bin_index(append_tokens)))

    def _state(self) -> dict[str, Any]:
        return nest_state("prior.", self._prior.state())

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._prior.load_state(unnest_state("prior.", state))
        self._session_history.clear()
