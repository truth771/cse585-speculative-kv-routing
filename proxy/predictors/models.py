"""Numeric pieces shared by several predictor designs: softmax and its loss, count tables, and an AdaGrad classifier."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from proxy.predictor import Source
from proxy.predictors.base import NUM_LENGTH_BINS, bin_index, cdf_tail_prob, state_array

COLD_FIT_MILESTONES = (256, 1024)  # tool turns at which an unfitted online model fits
MAX_TRAIN_ROWS = 25_000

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
        tools = [category for category in categories if category is not None]
        if tools:
            self.record(tools[0] if len(tools) == 1 else None, append_tokens)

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
