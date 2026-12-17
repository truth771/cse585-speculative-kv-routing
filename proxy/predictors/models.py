"""Numeric building blocks shared by the proxy predictor designs.

Includes numerically stable softmax, an LRU cache, binned and exact length
tables, an online AdaGrad hashed-softmax classifier, a cold-fit buffer, and a
compact flat-tree layout for fast inference and pickle-free ``.npz`` storage.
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


def evenly_sampled[T](rows: Sequence[T], max_rows: int) -> Sequence[T]:
    """Return at most ``max_rows`` rows spread evenly over ``rows``, keeping their order."""
    if len(rows) <= max_rows:
        return rows
    step = len(rows) / float(max_rows)
    return [rows[int(i * step)] for i in range(max_rows)]


class LruCache[T](OrderedDict[str, T]):
    """Recency-ordered string-keyed map with a fixed entry limit.

    Args:
        max_size: Maximum number of entries kept.
    """

    def __init__(self, max_size: int) -> None:
        super().__init__()
        self.max_size = max_size

    def touch(self, key: str, default: Callable[[], T]) -> T:
        """Return the entry for ``key``, creating it with ``default`` if absent, and mark it newest.

        Evicts the oldest entry when inserting past ``max_size``.

        Args:
            key: Entry key.
            default: Factory called only when ``key`` is absent.

        Returns:
            The entry stored at ``key``.
        """
        if key in self:
            self.move_to_end(key)
            return self[key]

        value = default()
        self[key] = value
        if len(self) > self.max_size:
            self.popitem(last=False)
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
    """Sorted append lengths for all turns and per category, with exact tail counts.

    Args:
        max_keys: Number of keys kept.
    """

    def __init__(self, max_keys: int = 4096) -> None:
        self.max_keys = max_keys
        self._global: list[int] = []
        self._keys: LruCache[list[int]] = LruCache(max_keys)

    def count(self, key: str | None = None) -> int:
        """Return the number of lengths of ``key``, or of all turns for ``None``."""
        return len(self._global if key is None else self._keys.get(key, ()))

    def tail_count(self, key: str | None, threshold_tokens: float) -> int:
        """Count the lengths of ``key``, or of all turns for ``None``, at or above the threshold."""
        lengths = self._global if key is None else self._keys.get(key, [])
        if math.isnan(threshold_tokens) or threshold_tokens == math.inf:
            return 0
        return len(lengths) - bisect.bisect_left(lengths, threshold_tokens)

    def record(self, key: str | None, append_tokens: int) -> None:
        """Add one length globally and, when given, under ``key``."""
        bisect.insort(self._global, append_tokens)
        if key is not None:
            bisect.insort(self._keys.touch(key, list), append_tokens)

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
        """Replace the lengths with a dict produced by ``state``.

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
        """Return the bin distribution for the active feature indices."""
        logits = self.bias.copy()
        if indices:
            logits += self.weights[list(indices)].sum(axis=0)
        return softmax(logits)

    def step(self, indices: Sequence[int], target_bin: int) -> None:
        """Take one AdaGrad step on the cross-entropy of ``target_bin``."""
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
        """Train for two shuffled epochs with a fixed seed."""
        rng = np.random.default_rng(_FIT_SEED)
        for _ in range(_FIT_EPOCHS):
            for idx in rng.permutation(len(samples)):
                indices, target_bin = samples[int(idx)]
                self.step(indices, target_bin)

    def state(self) -> dict[str, Any]:
        """Return the weights and bias."""
        return {"weights": self.weights.copy(), "bias": self.bias.copy()}

    def load_state(self, state: Mapping[str, Any], *, online_adapt: bool) -> None:
        """Replace the parameters with a dict produced by ``state`` and restart AdaGrad."""
        acc_w, acc_b = (0.25, 0.05) if online_adapt else (1e-2, 1e-2)
        self._set_parameters(
            state_array(state, "weights", (self.dim, NUM_LENGTH_BINS)),
            state_array(state, "bias", (NUM_LENGTH_BINS,)),
            acc_w=acc_w,
            acc_b=acc_b,
        )


class ColdFitBuffer:
    """Collect the rows of an unfitted online model until it fits at ``COLD_FIT_MILESTONES``."""

    def __init__(self) -> None:
        self._x: list[np.ndarray] = []
        self._y: list[float] = []

    def clear(self) -> None:
        """Drop the collected rows."""
        self._x.clear()
        self._y.clear()

    def add(self, x: np.ndarray, y: float, n_seen: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Add one row and return ``(X, y)`` when ``n_seen`` reaches a milestone."""
        self._x.append(x)
        self._y.append(y)
        rows = (np.stack(self._x), np.array(self._y)) if n_seen in COLD_FIT_MILESTONES else None
        if n_seen >= COLD_FIT_MILESTONES[-1]:
            self.clear()
        return rows


def subsample_rows(n_rows: int, max_rows: int, rng: np.random.Generator) -> np.ndarray:
    """Return sorted row indices, subsampling without replacement if ``n_rows > max_rows``."""
    if n_rows <= max_rows:
        return np.arange(n_rows, dtype=np.int64)
    return np.sort(rng.choice(n_rows, size=max_rows, replace=False))


@dataclass(frozen=True)
class FlatTree:
    """Read-only regression tree extracted from ``HistGradientBoostingRegressor`` for fast inference.

    Attributes:
        features: Split feature index per node, or ``-1`` for a leaf.
        thresholds: Split threshold per node.
        left: Left child index per node.
        right: Right child index per node.
        values: Leaf prediction value per node.
    """

    features: tuple[int, ...]
    thresholds: tuple[float, ...]
    left: tuple[int, ...]
    right: tuple[int, ...]
    values: tuple[float, ...]

    @classmethod
    def from_sklearn(cls, nodes: np.ndarray) -> FlatTree:
        """Build a ``FlatTree`` from one sklearn ``TreePredictor.nodes`` structured array."""
        features = np.where(nodes["is_leaf"], -1, nodes["feature_idx"]).tolist()
        return cls(
            features=tuple(int(v) for v in features),
            thresholds=tuple(float(v) for v in nodes["num_threshold"].tolist()),
            left=tuple(int(v) for v in nodes["left"].tolist()),
            right=tuple(int(v) for v in nodes["right"].tolist()),
            values=tuple(float(v) for v in nodes["value"].tolist()),
        )

    def predict_one(self, x: Sequence[float]) -> float:
        """Traverse the tree from root to leaf for one feature vector and return its leaf value."""
        node = 0
        while (feat := self.features[node]) >= 0:
            node = self.left[node] if x[feat] <= self.thresholds[node] else self.right[node]
        return self.values[node]


def pack_trees(trees: Sequence[FlatTree]) -> dict[str, np.ndarray]:
    """Concatenate flat trees into six arrays suitable for ``.npz`` checkpoints."""
    lengths = np.asarray([len(tree.features) for tree in trees], dtype=np.int32)
    if not trees:
        return {
            "tree_lengths": lengths,
            "tree_features": np.zeros(0, dtype=np.int32),
            "tree_thresholds": np.zeros(0, dtype=np.float64),
            "tree_left": np.zeros(0, dtype=np.int32),
            "tree_right": np.zeros(0, dtype=np.int32),
            "tree_values": np.zeros(0, dtype=np.float64),
        }

    return {
        "tree_lengths": lengths,
        "tree_features": np.asarray([v for t in trees for v in t.features], dtype=np.int32),
        "tree_thresholds": np.asarray([v for t in trees for v in t.thresholds], dtype=np.float64),
        "tree_left": np.asarray([v for t in trees for v in t.left], dtype=np.int32),
        "tree_right": np.asarray([v for t in trees for v in t.right], dtype=np.int32),
        "tree_values": np.asarray([v for t in trees for v in t.values], dtype=np.float64),
    }


def unpack_trees(arrays: Mapping[str, Any]) -> list[FlatTree]:
    """Reconstruct the trees written by ``pack_trees``."""
    lengths = np.asarray(arrays["tree_lengths"], dtype=np.int32).tolist()
    total = sum(lengths)
    features = np.asarray(arrays["tree_features"], dtype=np.int32).tolist()
    thresholds = np.asarray(arrays["tree_thresholds"], dtype=np.float64).tolist()
    left = np.asarray(arrays["tree_left"], dtype=np.int32).tolist()
    right = np.asarray(arrays["tree_right"], dtype=np.int32).tolist()
    values = np.asarray(arrays["tree_values"], dtype=np.float64).tolist()
    if any(len(seq) != total for seq in (features, thresholds, left, right, values)):
        raise ValueError("packed tree arrays do not match tree_lengths")

    trees: list[FlatTree] = []
    offset = 0
    for length in lengths:
        end = offset + length
        trees.append(
            FlatTree(
                features=tuple(features[offset:end]),
                thresholds=tuple(thresholds[offset:end]),
                left=tuple(left[offset:end]),
                right=tuple(right[offset:end]),
                values=tuple(values[offset:end]),
            )
        )
        offset = end
    return trees
