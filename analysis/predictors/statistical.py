"""Lab-only statistical predictors (Family A).

Each class isolates one clean statistical improvement over the baseline
per-category empirical CDF predictor without inspecting tool arguments:
Beta shrinkage, EWMA recency, and a log-normal length model. The shipped
``baseline_empirical`` and ``session_markov`` designs are scored through
``analysis.predictors.shipped``.
"""

from __future__ import annotations

import bisect
import math
from collections import defaultdict, deque
from collections.abc import Iterable

from analysis.predictors.base import BasePredictor
from proxy.predictor import Estimate, Source, TurnContext

_WAIT_WINDOW = 512


def _valid_wait(wait_s: float | None) -> float | None:
    """Compute the valid wait.

    Args:
        wait_s: Wait s as a number.

    Returns:
        The valid wait, or nothing when it is absent.
    """
    if wait_s is None or not math.isfinite(wait_s) or wait_s < 0:
        return None
    return float(wait_s)


def _waits_tuple(waits: Iterable[float]) -> tuple[float, ...]:
    """Compute the waits tuple.

    Args:
        waits: Waits used by this function.

    Returns:
        The waits tuple.
    """
    return tuple(waits)


def _tail_count(lengths: list[int], threshold_tokens: float) -> int:
    """Compute the tail count.

    Args:
        lengths: Lengths passed to bisect left.
        threshold_tokens: Threshold tokens passed to isinf.

    Returns:
        The tail count.
    """
    if not lengths or (math.isinf(threshold_tokens) and threshold_tokens > 0):
        return 0
    if math.isinf(threshold_tokens):
        return len(lengths)
    return len(lengths) - bisect.bisect_left(lengths, threshold_tokens)


class BetaShrinkagePredictor(BasePredictor):
    """Empirical Bayes Beta shrinkage from category toward global rate.

    Initialize Beta shrinkage hyperparameters.

    Args:
        prior_strength: Prior strength as a number.
        min_cat_waits: Min cat waits as a number.
        default_p_long: Default p long as a number.
    """

    name = "beta_shrinkage"
    family = "statistical"

    def __init__(self, prior_strength: float = 5.0, min_cat_waits: int = 3, default_p_long: float = 0.0) -> None:
        self.prior_strength = prior_strength
        self.min_cat_waits = min_cat_waits
        self.default_p_long = default_p_long
        self._global_lengths: list[int] = []
        self._global_waits: deque[float] = deque(maxlen=_WAIT_WINDOW)
        self._cat_lengths: dict[str, list[int]] = defaultdict(list)
        self._cat_waits: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=_WAIT_WINDOW))

    def predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Return Beta-shrunk tail probability across tool categories.

        Args:
            turn: Turn whose categories is read.
            threshold_tokens: Threshold tokens passed to tail count.

        Returns:
            The Estimate.
        """
        n_global = len(self._global_lengths)
        if n_global == 0 or not any(c is not None for c in turn.categories):
            return Estimate(self.default_p_long, (), "default", n_global)

        k_global = _tail_count(self._global_lengths, threshold_tokens)
        p_global = (k_global + 0.5) / (n_global + 1.0)
        best_p = -1.0
        best_waits: deque[float] = self._global_waits
        best_source: Source = "global"
        best_n = n_global

        for cat in dict.fromkeys(turn.categories):
            if cat is None:
                continue

            lengths = self._cat_lengths.get(cat)

            n_cat = len(lengths) if lengths is not None else 0

            k_cat = _tail_count(lengths, threshold_tokens) if lengths else 0

            p_cat = (k_cat + self.prior_strength * p_global) / (n_cat + self.prior_strength)

            if p_cat > best_p:
                best_p = p_cat

                cat_waits = self._cat_waits.get(cat)

                best_waits = (
                    cat_waits if cat_waits is not None and len(cat_waits) >= self.min_cat_waits else self._global_waits
                )

                best_source = "category" if n_cat > 0 else "global"

                best_n = n_cat if n_cat > 0 else n_global

        return Estimate(best_p, _waits_tuple(best_waits), best_source, best_n)

    def update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Record append length and wait into global and category lists.

        Args:
            turn: Turn whose categories is read.
            append_tokens: Append tokens as a number.
            wait_s: Wait s passed to valid wait.
        """
        valid_wait = _valid_wait(wait_s)
        if valid_wait is not None:
            self._global_waits.append(valid_wait)

        tools = [cat for cat in turn.categories if cat is not None]
        if not tools:
            return
        bisect.insort(self._global_lengths, int(append_tokens))

        if len(tools) == 1:
            cat = tools[0]
            bisect.insort(self._cat_lengths[cat], int(append_tokens))
            if valid_wait is not None:
                self._cat_waits[cat].append(valid_wait)


class EwmaRecencyPredictor(BasePredictor):
    """Recency-weighted sliding-window empirical CDF with global shrinkage.

    Initialize exponential decay factor and window capacity.

    Args:
        gamma: Gamma as a number.
        window_size: Window size passed to deque.
        prior_weight: Prior weight as a number.
    """

    name = "ewma_recency"
    family = "statistical"

    def __init__(self, gamma: float = 0.92, window_size: int = 64, prior_weight: float = 3.0) -> None:
        self.gamma = gamma
        self.window_size = window_size
        self.prior_weight = prior_weight
        self._global_lengths: deque[int] = deque(maxlen=window_size)
        self._global_waits: deque[float] = deque(maxlen=window_size)
        self._cat_lengths: dict[str, deque[int]] = defaultdict(lambda: deque(maxlen=window_size))
        self._cat_waits: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window_size))

    def _ewma_counts(self, lengths: deque[int], threshold_tokens: float) -> tuple[float, float]:
        """Compute the ewma counts.

        Args:
            lengths: Lengths passed to reversed.
            threshold_tokens: Threshold tokens as a number.

        Returns:
            The ewma counts.
        """
        if not lengths:
            return 0.0, 0.0
        weight = 1.0
        weighted_hits = 0.0
        weight_sum = 0.0
        for length in reversed(lengths):
            if length >= threshold_tokens:
                weighted_hits += weight

            weight_sum += weight
            weight *= self.gamma
        return weighted_hits, weight_sum

    def predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Estimate tail probability weighting recent turns more heavily.

        Args:
            turn: Turn whose categories is read.
            threshold_tokens: Threshold tokens passed to ewma counts.

        Returns:
            The Estimate.
        """
        n_global = len(self._global_lengths)
        if n_global == 0 or not any(c is not None for c in turn.categories):
            return Estimate(0.0, (), "default", n_global)

        g_hits, g_sum = self._ewma_counts(self._global_lengths, threshold_tokens)
        p_global = (g_hits + 0.5) / (g_sum + 1.0)
        best_p = -1.0
        best_waits: deque[float] = self._global_waits
        best_source: Source = "global"
        best_n = n_global

        for cat in dict.fromkeys(turn.categories):
            if cat is None:
                continue
            lengths = self._cat_lengths.get(cat)
            c_hits, c_sum = self._ewma_counts(lengths, threshold_tokens) if lengths else (0.0, 0.0)
            p_cat = (c_hits + self.prior_weight * p_global) / (c_sum + self.prior_weight)
            if p_cat > best_p:
                best_p = p_cat

                c_waits = self._cat_waits.get(cat)
                best_waits = c_waits if c_waits and len(c_waits) >= 3 else self._global_waits
                best_source = "category" if lengths else "global"
                best_n = len(lengths) if lengths else n_global

        return Estimate(best_p, _waits_tuple(best_waits), best_source, best_n)

    def update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Append outcome into bounded recency windows.

        Args:
            turn: Turn whose categories is read.
            append_tokens: Append tokens as a number.
            wait_s: Wait s passed to valid wait.
        """
        valid_wait = _valid_wait(wait_s)
        if valid_wait is not None:
            self._global_waits.append(valid_wait)

        tools = [cat for cat in turn.categories if cat is not None]
        if not tools:
            return
        self._global_lengths.append(int(append_tokens))

        if len(tools) == 1:
            cat = tools[0]
            self._cat_lengths[cat].append(int(append_tokens))
            if valid_wait is not None:
                self._cat_waits[cat].append(valid_wait)


class LogNormalPredictor(BasePredictor):
    """Parametric log-normal tail predictor with hierarchical shrinkage.

    Initialize log-normal sufficient statistics and shrinkage prior.

    Args:
        prior_strength: Prior strength as a number.
        var_floor: Var floor as a number.
    """

    name = "lognormal_dist"
    family = "statistical"

    def __init__(self, prior_strength: float = 5.0, var_floor: float = 0.25) -> None:
        self.prior_strength = prior_strength
        self.var_floor = var_floor

        self._g_n = 0
        self._g_sum = 0.0
        self._g_sum2 = 0.0
        self._cat_stats: dict[str, list[float]] = {}

        self._global_waits: deque[float] = deque(maxlen=_WAIT_WINDOW)
        self._cat_waits: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=_WAIT_WINDOW))

    def _cat_tail_prob(self, stats: list[float] | None, mu_g: float, var_g: float, threshold: float) -> float:
        """Compute the cat tail prob.

        Args:
            stats: Statistics used by this function.
            mu_g: Mu g as a number.
            var_g: Var g as a number.
            threshold: Threshold passed to isinf.

        Returns:
            The cat tail prob.
        """
        if threshold <= 0:
            return 1.0
        if math.isinf(threshold):
            return 0.0

        m = self.prior_strength
        if stats is None or stats[0] == 0:
            mu, var = mu_g, var_g
        else:
            n_c, s1, s2 = stats
            mean_c = s1 / n_c
            ss_c = max(0.0, s2 - n_c * mean_c * mean_c)
            mu = (n_c * mean_c + m * mu_g) / (n_c + m)

            between = (n_c * m / (n_c + m)) * ((mean_c - mu_g) ** 2)
            var = max(self.var_floor, (ss_c + m * var_g + between) / (n_c + m))

        z = (math.log1p(threshold) - mu) / math.sqrt(var)
        return float(min(1.0, max(0.0, 0.5 * math.erfc(z / math.sqrt(2.0)))))

    def predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Evaluate the closed-form log-normal survival probability at ``threshold_tokens``.

        Args:
            turn: Turn whose categories is read.
            threshold_tokens: Threshold tokens passed to cat tail prob.

        Returns:
            The Estimate.
        """
        if self._g_n == 0 or not any(c is not None for c in turn.categories):
            return Estimate(0.0, (), "default", self._g_n)

        mu_g = self._g_sum / self._g_n
        ss_g = max(0.0, self._g_sum2 - self._g_n * mu_g * mu_g)
        var_g = max(self.var_floor, ss_g / max(1, self._g_n))

        best_p = -1.0
        best_waits = self._global_waits
        best_source: Source = "global"
        best_n = self._g_n

        for cat in dict.fromkeys(turn.categories):
            if cat is None:
                continue
            stats = self._cat_stats.get(cat)
            p_cat = self._cat_tail_prob(stats, mu_g, var_g, threshold_tokens)
            if p_cat > best_p:
                best_p = p_cat
                cat_waits = self._cat_waits.get(cat)

                best_waits = cat_waits if cat_waits is not None and len(cat_waits) >= 3 else self._global_waits
                best_source = "category" if stats is not None else "global"
                best_n = int(stats[0]) if stats is not None else self._g_n

        return Estimate(best_p, _waits_tuple(best_waits), best_source, best_n)

    def update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Update running log-length first and second moments.

        Args:
            turn: Turn whose categories is read.
            append_tokens: Append tokens as a number.
            wait_s: Wait s passed to valid wait.
        """
        valid_wait = _valid_wait(wait_s)
        if valid_wait is not None:
            self._global_waits.append(valid_wait)

        tools = [cat for cat in turn.categories if cat is not None]
        if not tools:
            return
        y = math.log1p(max(0, int(append_tokens)))
        self._g_n += 1
        self._g_sum += y
        self._g_sum2 += y * y

        if len(tools) == 1:
            cat = tools[0]
            stats = self._cat_stats.setdefault(cat, [0.0, 0.0, 0.0])
            stats[0] += 1.0
            stats[1] += y
            stats[2] += y * y
            if valid_wait is not None:
                self._cat_waits[cat].append(valid_wait)
