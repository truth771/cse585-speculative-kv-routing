"""Numeric pieces shared by several predictor designs.

These are softmax and its loss, count tables, an AdaGrad classifier, and the histogram
binning, flat tree layout and cold-fit buffer of the tree ensembles.
"""

from __future__ import annotations

import bisect
import math
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from proxy.predictor import Source
from proxy.predictors.base import (
    LENGTH_BINS,
    NUM_LENGTH_BINS,
    bin_index,
    cdf_tail_prob,
    pack_ragged,
    sole_tool_category,
    state_array,
    unpack_ragged,
)

COLD_FIT_MILESTONES = (256, 1024)  # tool turns at which an unfitted online model fits
MAX_TRAIN_ROWS = 25_000
N_HISTOGRAM_BINS = 16

_FIT_EPOCHS = 2
_FIT_SEED = 17


def softmax(logits: np.ndarray) -> np.ndarray:
    """Return the numerically stable softmax over the last axis.

    Args:
        logits: Logits of shape ``(classes,)`` or ``(rows, classes)``.

    Returns:
        Probabilities of the same shape that sum to one along the last axis.
    """
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def cross_entropy_and_grad(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute mean cross-entropy and its gradient with respect to the logits.

    Args:
        logits: Matrix of shape ``(rows, classes)``.
        targets: Integer class index per row.

    Returns:
        ``(loss, grad)`` where ``grad`` has the shape of ``logits``.
    """
    probs = softmax(logits)
    n = logits.shape[0]
    chosen = np.clip(probs[np.arange(n), targets], 1e-12, 1.0)
    loss = float(-np.mean(np.log(chosen)))

    grad = probs.copy()
    grad[np.arange(n), targets] -= 1.0
    grad /= float(n)
    return loss, grad


def clip_grads(grads: dict[str, np.ndarray], max_norm: float = 5.0) -> None:
    """Scale all gradients in place so their global L2 norm is at most ``max_norm``.

    Args:
        grads: Gradient arrays keyed by parameter name, modified in place.
        max_norm: Largest allowed global L2 norm.
    """
    total_sq = sum(float(np.sum(g * g)) for g in grads.values())
    norm = math.sqrt(total_sq)
    if norm > max_norm:
        scale = max_norm / norm
        for key in grads:
            grads[key] *= scale


def evenly_sampled[T](rows: Sequence[T], max_rows: int) -> Sequence[T]:
    """Return at most ``max_rows`` rows spread evenly over ``rows``, keeping their order."""
    if len(rows) <= max_rows:
        return rows
    step = len(rows) / float(max_rows)
    return [rows[int(i * step)] for i in range(max_rows)]


class Adam:
    """Adam over named parameter arrays, with optional decoupled weight decay (AdamW).

    Every step first clips the gradients to a global norm of 5. With a positive
    ``weight_decay``, matrices (parameters with two or more dimensions) shrink by
    ``lr * weight_decay`` before the Adam update. Vectors are not decayed.

    Args:
        params: Parameters to optimize. Only their shapes are read.
        lr: Default learning rate.
        weight_decay: Decoupled decay coefficient. Zero gives plain Adam.
    """

    def __init__(self, params: dict[str, np.ndarray], lr: float = 3e-3, weight_decay: float = 0.0) -> None:
        self.lr = lr
        self.weight_decay = weight_decay
        self.t = 0
        self.m = {key: np.zeros_like(value) for key, value in params.items()}
        self.v = {key: np.zeros_like(value) for key, value in params.items()}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray], lr: float | None = None) -> None:
        """Update ``params`` in place. ``grads`` are clipped in place.

        Args:
            params: Parameters to update.
            grads: Gradients with the keys of ``params``.
            lr: Learning rate for this step, or ``None`` for the default.
        """
        clip_grads(grads)
        rate = self.lr if lr is None else lr
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        b1_corr = 1.0 - b1**self.t
        b2_corr = 1.0 - b2**self.t

        for key, param in params.items():
            grad = grads[key]
            if self.weight_decay > 0 and param.ndim >= 2:
                param -= rate * self.weight_decay * param
            self.m[key] = b1 * self.m[key] + (1.0 - b1) * grad
            self.v[key] = b2 * self.v[key] + (1.0 - b2) * (grad * grad)
            m_hat = self.m[key] / b1_corr
            v_hat = self.v[key] / b2_corr
            param -= rate * m_hat / (np.sqrt(v_hat) + eps)


@dataclass(frozen=True)
class SessionSplit:
    """Rule that holds out every seventh session for early stopping.

    Attributes:
        min_rows: Fewer rows than this are all used for training.
        min_sessions: Fewer sessions than this are all used for training.
        min_side: When either side of the split has fewer rows than this, everything trains.
    """

    min_rows: int
    min_sessions: int
    min_side: int

    def indices(self, session_ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Split row indices by session so no session spans both sides.

        Args:
            session_ids: Session id of each row.

        Returns:
            ``(train, validation)`` index arrays. Validation is empty when the rule does not split.
        """
        everything = np.arange(len(session_ids), dtype=np.int64)
        none = np.empty(0, dtype=np.int64)
        if len(session_ids) < self.min_rows:
            return everything, none

        order = list(dict.fromkeys(session_ids))
        if len(order) < self.min_sessions:
            return everything, none

        held_out = {sid for i, sid in enumerate(order) if i % 7 == 0}
        train = [i for i, sid in enumerate(session_ids) if sid not in held_out]
        val = [i for i, sid in enumerate(session_ids) if sid in held_out]
        if len(val) < self.min_side or len(train) < self.min_side:
            return everything, none
        return np.asarray(train, dtype=np.int64), np.asarray(val, dtype=np.int64)


class LruCache[T](OrderedDict[str, T]):
    """Recency-ordered map that evicts its least recently touched key beyond ``max_items``.

    Args:
        max_items: Number of keys kept.
    """

    def __init__(self, max_items: int) -> None:
        super().__init__()
        self.max_items = max_items

    def touch(self, key: str, factory: Callable[[], T]) -> T:
        """Return the value of ``key`` and mark it most recent, creating it with ``factory`` if absent.

        Args:
            key: Cache key.
            factory: Builds the value of a new key.

        Returns:
            The stored value. A new key may evict the oldest keys, including itself when
            ``max_items`` is not positive.
        """
        value = self.get(key)
        if value is None:
            value = factory()
            self[key] = value
            while len(self) > self.max_items:
                self.popitem(last=False)
        else:
            self.move_to_end(key)
        return value


class BinTable:
    """Length-bin counts for all turns and for each key, with each key shrunk toward a prior.

    The global distribution is the global counts plus one uniform pseudo-observation.
    A key with counts ``c`` and ``n`` observations has the distribution
    ``(c + s * prior) / (n + s)`` for prior strength ``s``. Keys form an LRU table.

    Args:
        max_keys: Number of keys kept.
        prior_strength: Pseudo-count ``s`` pulling a key toward its prior.
    """

    def __init__(self, max_keys: int = 4096, prior_strength: float = 5.0) -> None:
        self.max_keys = max_keys
        self.prior_strength = prior_strength
        self.global_bins = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        self._keys: LruCache[np.ndarray] = LruCache(max_keys)

    @property
    def n_global(self) -> float:
        """Number of observations recorded."""
        return float(self.global_bins.sum())

    def record(self, key: str | None, append_tokens: int) -> None:
        """Count one observation globally and, unless ``key`` is ``None``, under ``key``.

        Args:
            key: Table key, or ``None`` to count globally only.
            append_tokens: Observed append length in tokens.
        """
        target_bin = bin_index(append_tokens)
        self.global_bins[target_bin] += 1.0
        if key is not None:
            self._keys.touch(key, lambda: np.zeros(NUM_LENGTH_BINS, dtype=np.float64))[target_bin] += 1.0

    def record_categories(self, categories: Sequence[str | None], append_tokens: int) -> None:
        """Count one turn globally, and under its category when exactly one observation is a tool.

        Args:
            categories: Tool category of each observation, ``None`` for a non-tool.
            append_tokens: Observed append length in tokens.
        """
        if any(category is not None for category in categories):
            self.record(sole_tool_category(categories), append_tokens)

    def global_probs(self) -> np.ndarray:
        """Return the global bin distribution."""
        uniform = np.full(NUM_LENGTH_BINS, 1.0 / NUM_LENGTH_BINS, dtype=np.float64)
        return (self.global_bins + uniform) / (self.n_global + 1.0)

    def shrunk(self, key: str, prior: np.ndarray) -> tuple[np.ndarray, float]:
        """Return the distribution of ``key`` shrunk toward ``prior``, and its observation count.

        Args:
            key: Table key.
            prior: Bin distribution used when the key has no observations.

        Returns:
            ``(probs, n)``, where ``probs`` is ``prior`` itself and ``n`` is zero for an unseen key.
        """
        counts = self._keys.get(key)
        n = float(counts.sum()) if counts is not None else 0.0
        if counts is None or n <= 0.0:
            return prior, 0.0
        return (counts + self.prior_strength * prior) / (n + self.prior_strength), n

    def best_tail(
        self, categories: Sequence[str | None], threshold_tokens: float
    ) -> tuple[float, str | None, Source, int]:
        """Pick the category with the largest ``P(length >= threshold_tokens)``.

        The first category wins ties. A category without observations uses the global
        distribution.

        Args:
            categories: Tool category of each observation, ``None`` for a non-tool.
            threshold_tokens: Inclusive append-length threshold.

        Returns:
            The tail probability, the winning category, its source, and its observation
            count. Without a tool category, the global tail probability and ``None``.
        """
        p_global = self.global_probs()
        n_global = int(round(self.n_global))
        best_p = -1.0
        best_category: str | None = None
        best_source: Source = "global"
        best_n = n_global

        for category in dict.fromkeys(categories):
            if category is None:
                continue

            probs, n = self.shrunk(category, p_global)
            p_long = cdf_tail_prob(probs, threshold_tokens)
            if p_long > best_p:
                best_p, best_category = p_long, category
                best_source = "category" if n > 0.0 else "global"
                best_n = int(round(n)) if n > 0.0 else n_global

        if best_category is None:
            return cdf_tail_prob(p_global, threshold_tokens), None, "global", n_global
        return best_p, best_category, best_source, best_n

    def longest_probs(self, categories: Sequence[str | None]) -> np.ndarray:
        """Return the distribution of the category with the largest expected length.

        The first category wins ties. Without a tool category, or when no category has
        observations, the result is the global distribution.

        Args:
            categories: Tool category of each observation, ``None`` for a non-tool.

        Returns:
            Probability vector aligned with ``LENGTH_BINS``.
        """
        p_global = self.global_probs()
        bins = np.asarray(LENGTH_BINS, dtype=np.float64)
        best_probs, best_score = p_global, -1.0

        for category in dict.fromkeys(categories):
            if category is None:
                continue

            probs, _ = self.shrunk(category, p_global)
            score = float(np.dot(probs, bins))
            if score > best_score:
                best_score, best_probs = score, probs
        return best_probs.copy()

    def longest_source(self, categories: Sequence[str | None]) -> tuple[Source, int]:
        """Return the source and observation count behind ``longest_probs``.

        Args:
            categories: Tool category of each observation, ``None`` for a non-tool.

        Returns:
            ``("category", n)`` when some category has observations and the winner has
            some, else ``("global", n_global)``.
        """
        p_global = self.global_probs()
        bins = np.asarray(LENGTH_BINS, dtype=np.float64)
        best_n, best_score, has_history = 0.0, -1.0, False

        for category in dict.fromkeys(categories):
            if category is None:
                continue

            probs, n = self.shrunk(category, p_global)
            has_history = has_history or n > 0.0
            score = float(np.dot(probs, bins))
            if score > best_score:
                best_score, best_n = score, n

        if has_history and best_n > 0.0:
            return "category", int(round(best_n))
        return "global", int(round(self.n_global))

    def prior_tail_prob(self, categories: Sequence[str | None], threshold_tokens: float) -> tuple[float, Source]:
        """Return the tail probability that a model without history falls back to.

        Args:
            categories: Tool category of each observation, ``None`` for a non-tool.
            threshold_tokens: Inclusive append-length threshold.

        Returns:
            ``(p_long, source)``. An empty table gives source ``"default"`` and a placeholder
            probability that the caller must replace.
        """
        if self.n_global <= 0.0:
            return (1.0 if threshold_tokens <= 0.0 else 0.0), "default"
        p_long, _, source, _ = self.best_tail(categories, threshold_tokens)
        return p_long, source

    def state(self) -> dict[str, Any]:
        """Return the counts as a flat dict of arrays and JSON-able values, oldest key first."""
        keys = list(self._keys)
        matrix = np.stack([self._keys[key] for key in keys]) if keys else np.zeros((0, NUM_LENGTH_BINS))
        return {"global_bins": self.global_bins.copy(), "cat_keys": keys, "cat_bins": matrix.astype(np.float64)}

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Replace the counts with a dict produced by ``state``, dropping the oldest keys beyond ``max_keys``.

        Args:
            state: Dict with the keys of ``state()``.

        Raises:
            ValueError: If the keys are not strings, or the counts are misshapen, not finite, or negative.
        """
        keys = state["cat_keys"]
        if not isinstance(keys, list) or any(not isinstance(key, str) for key in keys):
            raise ValueError("table keys must be a list of strings")

        counts = np.array(state["cat_bins"], dtype=np.float64, copy=True)
        if counts.shape != (len(keys), NUM_LENGTH_BINS) or not np.all(np.isfinite(counts)) or np.any(counts < 0):
            raise ValueError("table counts have an invalid shape or values")

        self.global_bins = state_array(state, "global_bins", (NUM_LENGTH_BINS,))
        self._keys = LruCache(self.max_keys)
        for key, row in zip(keys, counts, strict=True):
            self._keys.touch(key, lambda row=row: row.copy())


class LengthSamples:
    """Raw append lengths for all turns and for each key, with exact tail counts.

    Lengths are kept sorted, so the share of lengths at or above a threshold is exact.
    Keys form an LRU table. A key's tail rate shrinks toward a prior rate:
    ``(k + s * prior) / (n + s)`` for ``k`` lengths at or above the threshold among ``n``,
    and prior strength ``s``. The global rate is ``(k + 0.5) / (n + 1)``.

    Args:
        max_keys: Number of keys kept.
        prior_strength: Pseudo-count ``s`` pulling a key toward its prior.
    """

    def __init__(self, max_keys: int = 4096, prior_strength: float = 5.0) -> None:
        self.max_keys = max_keys
        self.prior_strength = prior_strength
        self._global: list[int] = []
        self._keys: LruCache[list[int]] = LruCache(max_keys)

    def count(self, key: str | None = None) -> int:
        """Return the number of lengths of ``key``, or of all turns for ``None``."""
        return len(self._global if key is None else self._keys.get(key, ()))

    def lengths(self, key: str | None = None) -> list[int]:
        """Return the sorted lengths of ``key``, or of all turns for ``None``. The list is shared."""
        return self._global if key is None else self._keys.get(key, [])

    def tail_count(self, key: str | None, threshold_tokens: float) -> int:
        """Count the lengths of ``key``, or of all turns for ``None``, at or above the threshold."""
        lengths = self.lengths(key)
        if math.isnan(threshold_tokens) or threshold_tokens == math.inf:
            return 0
        return len(lengths) - bisect.bisect_left(lengths, threshold_tokens)

    def record(self, key: str | None, append_tokens: int, *, count_global: bool = True) -> None:
        """Add one length to ``key`` when given, and to the global lengths unless ``count_global`` is false.

        Args:
            key: Table key, or ``None`` to count globally only.
            append_tokens: Observed append length in tokens.
            count_global: Whether to add the length to the global lengths.
        """
        if count_global:
            bisect.insort(self._global, append_tokens)
        if key is not None:
            bisect.insort(self._keys.touch(key, list), append_tokens)

    def record_categories(self, categories: Sequence[str | None], append_tokens: int) -> None:
        """Count one turn globally, and under its category when exactly one observation is a tool.

        Args:
            categories: Tool category of each observation, ``None`` for a non-tool.
            append_tokens: Observed append length in tokens.
        """
        if any(category is not None for category in categories):
            self.record(sole_tool_category(categories), append_tokens)

    def global_tail_prob(self, threshold_tokens: float) -> float:
        """Return the global tail rate."""
        return (self.tail_count(None, threshold_tokens) + 0.5) / (self.count() + 1.0)

    def shrunk_tail_prob(self, key: str, threshold_tokens: float, prior: float) -> tuple[float, int]:
        """Return the tail rate of ``key`` shrunk toward ``prior``, and its number of lengths.

        Args:
            key: Table key.
            threshold_tokens: Inclusive append-length threshold.
            prior: Tail rate used when the key has no lengths.

        Returns:
            ``(p, n)``, where ``p`` is ``prior`` itself and ``n`` is zero for an unseen key.
        """
        n = self.count(key)
        k = self.tail_count(key, threshold_tokens)
        return (k + self.prior_strength * prior) / (n + self.prior_strength), n

    def best_tail(
        self, categories: Sequence[str | None], threshold_tokens: float
    ) -> tuple[float, str | None, Source, int]:
        """Pick the category with the largest shrunk tail rate. The first category wins ties.

        Args:
            categories: Tool category of each observation, ``None`` for a non-tool.
            threshold_tokens: Inclusive append-length threshold.

        Returns:
            The tail rate, the winning category, its source, and its length count. Without a
            tool category, the global tail rate and ``None``.
        """
        p_global = self.global_tail_prob(threshold_tokens)
        n_global = self.count()
        best_p, best_category, best_source, best_n = -1.0, None, "global", n_global

        for category in dict.fromkeys(categories):
            if category is None:
                continue

            p_cat, n = self.shrunk_tail_prob(category, threshold_tokens, p_global)
            if p_cat > best_p:
                best_p, best_category = p_cat, category
                best_source = "category" if n > 0 else "global"
                best_n = n if n > 0 else n_global

        if best_category is None:
            return p_global, None, "global", n_global
        return best_p, best_category, best_source, best_n  # type: ignore[return-value]

    def state(self) -> dict[str, Any]:
        """Return the lengths as a flat dict of arrays and JSON-able values, oldest key first."""
        keys, counts, flat = pack_ragged(self._keys, np.int64)
        return {
            "global_lengths": np.asarray(self._global, dtype=np.int64),
            "cat_keys": keys,
            "cat_counts": counts,
            "cat_lengths": flat,
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        """Replace the lengths with a dict produced by ``state``, dropping the oldest keys beyond ``max_keys``.

        Args:
            state: Dict with the keys of ``state()``.

        Raises:
            ValueError: If the counts do not match the lengths, or a length is negative.
        """
        groups = unpack_ragged(state["cat_keys"], state["cat_counts"], state["cat_lengths"])
        global_lengths = state["global_lengths"].tolist()
        if any(n < 0 for n in global_lengths) or any(n < 0 for values in groups.values() for n in values):
            raise ValueError("lengths must be nonnegative")

        self._global = sorted(global_lengths)
        self._keys = LruCache(self.max_keys)
        for key, values in groups.items():
            self._keys.touch(key, lambda values=values: sorted(values))


class HashedSoftmax:
    """Online AdaGrad softmax regression from hashed feature indices to the 12 length bins.

    Each active feature index adds its weight row to the logits. A step adds the L2
    penalty to the weights of the active indices only.

    Args:
        dim: Number of hash buckets.
        lr: AdaGrad learning rate.
        l2: L2 penalty on the weights of active features.
    """

    def __init__(self, dim: int, lr: float, l2: float) -> None:
        self.dim = dim
        self.lr = lr
        self.l2 = l2
        self.reset()

    def reset(self) -> None:
        """Zero the parameters and restart AdaGrad."""
        self._set_parameters(np.zeros((self.dim, NUM_LENGTH_BINS)), np.zeros(NUM_LENGTH_BINS), acc_w=1e-2, acc_b=1e-2)

    def _set_parameters(self, weights: np.ndarray, bias: np.ndarray, *, acc_w: float, acc_b: float) -> None:
        self.weights = weights
        self.bias = bias
        self.acc_w = np.full((self.dim, NUM_LENGTH_BINS), acc_w, dtype=np.float64)
        self.acc_b = np.full(NUM_LENGTH_BINS, acc_b, dtype=np.float64)

    def probs(self, indices: Sequence[int]) -> np.ndarray:
        """Return the bin distribution for the active feature indices.

        Args:
            indices: Hashed feature indices in ``0..dim - 1``.

        Returns:
            Probability vector aligned with ``LENGTH_BINS``.
        """
        logits = self.bias.copy()
        if indices:
            logits += self.weights[list(indices)].sum(axis=0)
        return softmax(logits)

    def step(self, indices: Sequence[int], target_bin: int) -> None:
        """Take one AdaGrad step on the cross-entropy of ``target_bin``.

        Args:
            indices: Hashed feature indices in ``0..dim - 1``.
            target_bin: Observed index into ``LENGTH_BINS``.
        """
        grad = self.probs(indices)
        grad[target_bin] -= 1.0

        self.acc_b += grad * grad
        self.bias -= (self.lr / np.sqrt(self.acc_b)) * grad

        if indices:
            uniq = np.array(sorted(set(indices)), dtype=np.int64)
            w_sub = self.weights[uniq]
            g_w = grad[None, :] + self.l2 * w_sub
            self.acc_w[uniq] += g_w * g_w
            self.weights[uniq] = w_sub - (self.lr / np.sqrt(self.acc_w[uniq])) * g_w

    def fit(self, samples: Sequence[tuple[list[int], int]]) -> None:
        """Train for two shuffled epochs with a fixed seed.

        Args:
            samples: ``(indices, target_bin)`` pairs.
        """
        rng = np.random.default_rng(_FIT_SEED)
        for _ in range(_FIT_EPOCHS):
            for idx in rng.permutation(len(samples)):
                indices, target_bin = samples[int(idx)]
                self.step(indices, target_bin)

    def state(self) -> dict[str, Any]:
        """Return the weights and bias."""
        return {"weights": self.weights.copy(), "bias": self.bias.copy()}

    def load_state(self, state: Mapping[str, Any], *, online_adapt: bool) -> None:
        """Replace the parameters with a dict produced by ``state`` and restart AdaGrad.

        The accumulators restart larger when the model keeps adapting, so that loaded
        weights move slowly at first.

        Args:
            state: Dict with the keys of ``state()``.
            online_adapt: Whether the loaded model keeps learning.

        Raises:
            ValueError: If an array has the wrong shape.
        """
        acc_w, acc_b = (0.25, 0.05) if online_adapt else (1e-2, 1e-2)
        self._set_parameters(
            state_array(state, "weights", (self.dim, NUM_LENGTH_BINS)),
            state_array(state, "bias", (NUM_LENGTH_BINS,)),
            acc_w=acc_w,
            acc_b=acc_b,
        )


class ColdFitBuffer:
    """Collect the rows of an unfitted online model until it fits at the ``COLD_FIT_MILESTONES``."""

    def __init__(self) -> None:
        self._x: list[np.ndarray] = []
        self._y: list[float] = []

    def clear(self) -> None:
        """Drop the collected rows."""
        self._x.clear()
        self._y.clear()

    def add(self, x: np.ndarray, y: float, n_seen: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Add one row, and drop all rows after the last milestone.

        Args:
            x: Feature vector.
            y: Target.
            n_seen: Tool turns seen, including this one.

        Returns:
            The collected feature matrix and targets when ``n_seen`` is a milestone, else ``None``.
        """
        self._x.append(x)
        self._y.append(y)
        rows = (np.stack(self._x), np.array(self._y)) if n_seen in COLD_FIT_MILESTONES else None
        if n_seen >= COLD_FIT_MILESTONES[-1]:
            self.clear()
        return rows


def compute_bin_edges(x: np.ndarray, n_bins: int = N_HISTOGRAM_BINS) -> np.ndarray:
    """Compute per-feature histogram bin edges from column quantiles.

    Columns with at most ``n_bins`` distinct values use midpoints between them.
    Unused edge slots are ``inf``.

    Args:
        x: Feature matrix of shape ``(rows, features)``.
        n_bins: Maximum bins per feature.

    Returns:
        Edge matrix of shape ``(features, n_bins - 1)``.
    """
    n_features = x.shape[1]
    n_edges = n_bins - 1
    edges = np.full((n_features, n_edges), np.inf, dtype=np.float64)
    qs = np.linspace(1.0 / n_bins, 1.0 - 1.0 / n_bins, n_edges)

    for f in range(n_features):
        col = x[:, f]
        uniq = np.unique(col)
        if len(uniq) <= 1:
            continue
        if len(uniq) <= n_bins:
            mids = 0.5 * (uniq[:-1] + uniq[1:])
            edges[f, : len(mids)] = mids
        else:
            cand = np.unique(np.quantile(col, qs))
            cand = cand[cand < float(uniq[-1])]
            if len(cand) == 0:
                edges[f, 0] = 0.5 * (float(uniq[0]) + float(uniq[-1]))
            else:
                edges[f, : len(cand)] = cand

    return edges


def bin_matrix(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Map each feature value to its histogram bin index.

    Args:
        x: Feature matrix of shape ``(rows, features)``.
        edges: Edge matrix from ``compute_bin_edges``.

    Returns:
        ``uint8`` bin indices with the shape of ``x``.
    """
    n_rows, n_features = x.shape
    binned = np.empty((n_rows, n_features), dtype=np.uint8)
    for f in range(n_features):
        binned[:, f] = np.searchsorted(edges[f], x[:, f], side="left")
    return binned


def subsample_rows(n_rows: int, max_rows: int, rng: np.random.Generator) -> np.ndarray:
    """Choose up to ``max_rows`` row indices without replacement.

    Args:
        n_rows: Total number of rows.
        max_rows: Maximum rows to keep.
        rng: Random generator used when subsampling.

    Returns:
        Sorted ``int64`` row indices; all rows when ``n_rows <= max_rows``.
    """
    if n_rows <= max_rows:
        return np.arange(n_rows, dtype=np.int64)
    chosen = rng.choice(n_rows, size=max_rows, replace=False)
    return np.sort(chosen).astype(np.int64)


@dataclass(frozen=True)
class FlatTree:
    """Binary decision tree stored as parallel node arrays, with the root at node 0.

    A node with ``feat[node] < 0`` is a leaf. Any other node sends a row to ``left[node]``
    when its value of feature ``feat[node]`` is at most ``thresh[node]``, else to
    ``right[node]``.

    Attributes:
        feat: Split feature of each node, or ``-1`` for a leaf.
        thresh: Split threshold of each node.
        left: Left child of each node.
        right: Right child of each node.
        values: Leaf value of each node, a scalar or a vector. Only leaf entries are meaningful.
    """

    feat: tuple[int, ...]
    thresh: tuple[float, ...]
    left: tuple[int, ...]
    right: tuple[int, ...]
    values: np.ndarray

    def leaf(self, x: Sequence[float]) -> int:
        """Return the leaf node that the feature vector reaches.

        Args:
            x: Feature vector.

        Returns:
            The leaf node index.
        """
        node = 0
        f = self.feat[0]
        while f >= 0:
            node = self.left[node] if x[f] <= self.thresh[node] else self.right[node]
            f = self.feat[node]
        return node

    def eval_batch(self, x_mat: np.ndarray) -> np.ndarray:
        """Return the leaf value reached by each row.

        Args:
            x_mat: Feature matrix of shape ``(rows, features)``.

        Returns:
            Array of shape ``(rows, *leaf value shape)``.
        """
        out = np.empty((x_mat.shape[0], *self.values.shape[1:]), dtype=self.values.dtype)
        stack: list[tuple[int, np.ndarray]] = [(0, np.arange(x_mat.shape[0], dtype=np.int64))]

        while stack:
            node, rows = stack.pop()
            f = self.feat[node]
            if f < 0:
                out[rows] = self.values[node]
                continue

            go_left = x_mat[rows, f] <= self.thresh[node]
            if np.any(go_left):
                stack.append((self.left[node], rows[go_left]))
            if not np.all(go_left):
                stack.append((self.right[node], rows[~go_left]))
        return out


class FlatTreeBuilder:
    """Collect the nodes of a tree grown depth first, then freeze them into a ``FlatTree``.

    Args:
        value_shape: Shape of one leaf value, empty for a scalar.
    """

    def __init__(self, value_shape: tuple[int, ...] = ()) -> None:
        self._zero = np.zeros(value_shape, dtype=np.float64)
        self._feat: list[int] = []
        self._thresh: list[float] = []
        self._left: list[int] = []
        self._right: list[int] = []
        self._values: list[Any] = []

    def add_leaf(self, value: Any = None) -> int:
        """Append a leaf node and return its index.

        Args:
            value: Leaf value, or ``None`` for zero.

        Returns:
            The node index.
        """
        self._feat.append(-1)
        self._thresh.append(0.0)
        self._left.append(-1)
        self._right.append(-1)
        self._values.append(self._zero if value is None else value)
        return len(self._feat) - 1

    def set_value(self, node: int, value: Any) -> None:
        """Set the leaf value of ``node``."""
        self._values[node] = value

    def split(self, node: int, feat: int, thresh: float, left: int, right: int) -> None:
        """Turn ``node`` into a split on ``feat`` with the given children."""
        self._feat[node] = feat
        self._thresh[node] = thresh
        self._left[node] = left
        self._right[node] = right

    def build(self) -> FlatTree:
        """Return the collected nodes as a ``FlatTree``."""
        return FlatTree(
            feat=tuple(self._feat),
            thresh=tuple(self._thresh),
            left=tuple(self._left),
            right=tuple(self._right),
            values=np.array(self._values, dtype=np.float64),
        )


def pack_trees(trees: Sequence[FlatTree], value_shape: tuple[int, ...] = ()) -> dict[str, np.ndarray]:
    """Concatenate the trees into node arrays and tree offsets.

    Args:
        trees: Trees whose leaf values have shape ``value_shape``.
        value_shape: Shape of one leaf value, empty for a scalar.

    Returns:
        Node arrays and offsets, as read by ``unpack_trees``.
    """
    if not trees:
        return {
            "node_feat": np.empty(0, dtype=np.int32),
            "node_thresh": np.empty(0, dtype=np.float64),
            "node_left": np.empty(0, dtype=np.int32),
            "node_right": np.empty(0, dtype=np.int32),
            "node_val": np.empty((0, *value_shape), dtype=np.float64),
            "tree_offsets": np.zeros(1, dtype=np.int32),
        }

    offsets = np.cumsum([0] + [len(tree.feat) for tree in trees])
    return {
        "node_feat": np.concatenate([np.asarray(tree.feat, dtype=np.int32) for tree in trees]),
        "node_thresh": np.concatenate([np.asarray(tree.thresh, dtype=np.float64) for tree in trees]),
        "node_left": np.concatenate([np.asarray(tree.left, dtype=np.int32) for tree in trees]),
        "node_right": np.concatenate([np.asarray(tree.right, dtype=np.int32) for tree in trees]),
        "node_val": np.concatenate([tree.values.astype(np.float64, copy=False) for tree in trees]),
        "tree_offsets": offsets.astype(np.int32),
    }


def unpack_trees(arrays: Mapping[str, np.ndarray], value_shape: tuple[int, ...] = ()) -> list[FlatTree]:
    """Rebuild the trees written by ``pack_trees``.

    Args:
        arrays: Packed node arrays.
        value_shape: Shape of one leaf value, empty for a scalar.

    Returns:
        The trees.

    Raises:
        ValueError: If the arrays are misshapen, not finite, or point outside their tree.
    """
    node_feat = np.asarray(arrays["node_feat"], dtype=np.int32)
    node_thresh = np.asarray(arrays["node_thresh"], dtype=np.float64)
    node_left = np.asarray(arrays["node_left"], dtype=np.int32)
    node_right = np.asarray(arrays["node_right"], dtype=np.int32)
    node_val = np.asarray(arrays["node_val"], dtype=np.float64)
    tree_offsets = np.asarray(arrays["tree_offsets"], dtype=np.int32)

    n_nodes = len(node_feat)
    if (
        node_feat.ndim != 1
        or node_thresh.shape != (n_nodes,)
        or node_left.shape != (n_nodes,)
        or node_right.shape != (n_nodes,)
        or node_val.shape != (n_nodes, *value_shape)
    ):
        raise ValueError("incompatible tree node array shapes")

    if tree_offsets.ndim != 1 or len(tree_offsets) < 1 or int(tree_offsets[0]) != 0 or int(tree_offsets[-1]) != n_nodes:
        raise ValueError("invalid tree_offsets")

    if not np.all(np.isfinite(node_thresh)) or not np.all(np.isfinite(node_val)):
        raise ValueError("non-finite values in tree nodes")

    trees: list[FlatTree] = []
    for start, end in zip(tree_offsets[:-1].tolist(), tree_offsets[1:].tolist(), strict=True):
        if end <= start:
            raise ValueError("empty tree slice in checkpoint")

        size = end - start
        feat = node_feat[start:end].tolist()
        left = node_left[start:end].tolist()
        right = node_right[start:end].tolist()
        for f_idx, l_idx, r_idx in zip(feat, left, right, strict=True):
            if f_idx >= 0 and (not (0 <= l_idx < size) or not (0 <= r_idx < size)):
                raise ValueError("out-of-bounds child index in tree checkpoint")

        trees.append(
            FlatTree(
                feat=tuple(feat),
                thresh=tuple(node_thresh[start:end].tolist()),
                left=tuple(left),
                right=tuple(right),
                values=node_val[start:end].copy(),
            )
        )
    return trees
