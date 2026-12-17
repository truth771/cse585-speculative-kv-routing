"""Pure-NumPy classical machine learning predictors for the proxy."""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from proxy.predictor import Estimate, TurnContext
from proxy.predictors.base import (
    NUM_LENGTH_BINS,
    LabeledTurn,
    ProxyPredictor,
    bin_index,
    cdf_tail_prob,
    has_tool,
    nest_state,
    state_array,
    unnest_state,
)
from proxy.predictors.features import (
    NUM_TRACKER_FEATURES,
    PrequentialFeatureTracker,
    command_tokens,
    hash_idx,
)
from proxy.predictors.models import (
    COLD_FIT_MILESTONES,
    MAX_TRAIN_ROWS,
    N_HISTOGRAM_BINS,
    BinTable,
    ColdFitBuffer,
    FlatTree,
    FlatTreeBuilder,
    bin_matrix,
    compute_bin_edges,
    pack_trees,
    subsample_rows,
    unpack_trees,
)

__all__ = [
    "GbdtResidualPredictor",
    "KnnTfidfPredictor",
    "NaiveBayesArgPredictor",
    "RandomForestBinsPredictor",
    "RidgeLogLengthPredictor",
]

_MAX_CALIB_RESIDUALS = 2048
_MAX_FOREST_ROWS = 20_000
_WAIT_WINDOW = 512


class _CountsFallbackPredictor(ProxyPredictor):
    """Base of the models that answer from per-category length counts until they have fitted.

    A subclass sets ``self._fallback`` in ``_reset``, records every tool turn in it, and
    stores its state.
    """

    _fallback: BinTable

    def _prior_estimate(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Estimate from the length counts alone, or return the default while they are empty."""
        waits, wait_source = self._waits.waits_for(turn.categories)
        p_prior, source = self._fallback.prior_tail_prob(turn.categories, threshold_tokens)
        if source == "default":
            return Estimate(self._default_p_long, waits, "default", self._n_seen)
        return Estimate(p_prior, waits, wait_source, self._n_seen)


class NaiveBayesArgPredictor(ProxyPredictor):
    """Classify the append-length bin with multinomial Naive Bayes over hashed argument tokens.

    The log likelihood is damped by ``temp``.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        dim: Number of hash buckets.
        alpha: Additive smoothing pseudo-count per bucket.
        temp: Multiplier on the log-likelihood sum.
        online_adapt: Whether live updates change the model.
    """

    name = "classic_naive_bayes"
    family = "classical"
    supports_args = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        dim: int = 2048,
        alpha: float = 0.5,
        temp: float = 0.35,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.dim = dim
        self.alpha = alpha
        self.temp = temp
        self._reset()

    def _reset(self) -> None:
        self._class_counts = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        self._token_counts = np.zeros((NUM_LENGTH_BINS, self.dim), dtype=np.float64)
        self._total_tokens = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)

    def _indices(self, turn: TurnContext) -> np.ndarray:
        raw_tokens = command_tokens(turn, char4=True, bigrams=False)
        return np.fromiter(sorted({hash_idx(tok, self.dim) for tok in raw_tokens}), dtype=np.int64)

    def predict_bin_probs(self, turn: TurnContext) -> np.ndarray:
        """Compute normalized 12-bin probabilities without mutating state.

        Args:
            turn: Pre-return context for the pending turn.

        Returns:
            Float64 array of shape ``(12,)`` summing to ``1.0``.
        """
        if self._n_seen == 0:
            return np.full(NUM_LENGTH_BINS, 1.0 / NUM_LENGTH_BINS, dtype=np.float64)

        log_prior = np.log((self._class_counts + 0.5) / (float(self._n_seen) + 0.5 * NUM_LENGTH_BINS))
        idx = self._indices(turn)
        if len(idx) == 0:
            logits = log_prior
        else:
            denom = (self._total_tokens + self.alpha * self.dim)[:, None]
            log_lik = np.log((self._token_counts[:, idx] + self.alpha) / denom).sum(axis=1)
            logits = log_prior + self.temp * log_lik

        probs = np.exp(logits - float(np.max(logits)))
        return probs / float(np.sum(probs))

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        if self._n_seen == 0:
            return Estimate(self._default_p_long, (), "default", 0)

        p_long = cdf_tail_prob(self.predict_bin_probs(turn), threshold_tokens)
        waits, source = self._waits.waits_for(turn.categories)
        return Estimate(p_long, waits, source, self._n_seen)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        target_bin = bin_index(append_tokens)
        idx = self._indices(turn)
        self._class_counts[target_bin] += 1.0
        if len(idx) > 0:
            self._token_counts[target_bin, idx] += 1.0
            self._total_tokens[target_bin] += float(len(idx))

    def _state(self) -> dict[str, Any]:
        return {
            "class_counts": self._class_counts.copy(),
            "token_counts": self._token_counts.copy(),
            "total_tokens": self._total_tokens.copy(),
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._class_counts = state_array(state, "class_counts", (NUM_LENGTH_BINS,))
        self._token_counts = state_array(state, "token_counts", (NUM_LENGTH_BINS, self.dim))
        self._total_tokens = state_array(state, "total_tokens", (NUM_LENGTH_BINS,))


class KnnTfidfPredictor(_CountsFallbackPredictor):
    """Average the append lengths of the nearest stored turns by IDF-weighted random-projection cosine.

    The neighbor estimate is blended with an empirical per-category prior. Stored turns
    form a ring buffer of ``max_items`` entries. Offline fitting computes document
    frequencies over all turns first and keeps an evenly spaced subset of turns.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        proj_dim: Random projection dimension.
        max_items: Ring buffer capacity.
        k: Number of nearest neighbors averaged per query.
        seed: Seed of the fixed signed random projection matrix.
        online_adapt: Whether live updates change the model.
    """

    name = "classic_knn_tfidf"
    family = "classical"
    supports_args = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        proj_dim: int = 128,
        max_items: int = 2048,
        k: int = 15,
        seed: int = 17,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.proj_dim = proj_dim
        self.max_items = max_items
        self.k = k
        self.seed = seed
        self._vocab_dim = 4096
        self._prior_weight = 0.5
        self._proj = np.random.default_rng(seed).choice(
            np.array([-1.0, 1.0], dtype=np.float32), size=(self._vocab_dim, proj_dim)
        )
        self._reset()

    def _reset(self) -> None:
        self._doc_freq = np.zeros(self._vocab_dim, dtype=np.int32)
        self._vecs = np.zeros((self.max_items, self.proj_dim), dtype=np.float32)
        self._append_tokens = np.zeros(self.max_items, dtype=np.int64)
        self._wait_arr = np.full(self.max_items, -1.0, dtype=np.float64)
        self._buf_count = 0
        self._buf_ptr = 0
        self._fallback = BinTable()

    def _token_indices(self, turn: TurnContext) -> np.ndarray:
        raw_tokens = command_tokens(turn, char4=False, bigrams=True)
        hashed = {hash_idx(tok, self._vocab_dim) for tok in raw_tokens}
        return np.fromiter(sorted(hashed), dtype=np.int64)

    def _embed(self, idx: np.ndarray) -> np.ndarray | None:
        """Return the unit IDF-weighted projection of the token indices, or ``None`` if it is degenerate."""
        if len(idx) == 0:
            return None
        idf = np.log((1.0 + float(self._n_seen)) / (1.0 + self._doc_freq[idx].astype(np.float32))) + 1.0
        vec = np.sum(idf[:, None] * self._proj[idx], axis=0)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8 or not math.isfinite(norm):
            return None
        return (vec / norm).astype(np.float32, copy=False)

    def _store_item(self, vec: np.ndarray | None, append_tokens: int, wait_s: float | None) -> None:
        if vec is None:
            return

        pos = self._buf_ptr
        self._vecs[pos] = vec
        self._append_tokens[pos] = append_tokens
        self._wait_arr[pos] = -1.0 if wait_s is None else wait_s
        self._buf_ptr = (pos + 1) % self.max_items
        self._buf_count = min(self._buf_count + 1, self.max_items)

    def _fit(self, turns: Sequence[LabeledTurn]) -> None:
        tool_turns: list[tuple[np.ndarray, int, float | None]] = []
        for labeled in turns:
            if not has_tool(labeled.features):
                continue

            self._fallback.record_categories(labeled.features.categories, labeled.append_tokens)
            idx = self._token_indices(labeled.features)
            if len(idx) > 0:
                self._doc_freq[idx] += 1
            tool_turns.append((idx, labeled.append_tokens, labeled.wait_s))

        if len(tool_turns) > self.max_items:
            step = len(tool_turns) / float(self.max_items)
            tool_turns = [tool_turns[int(i * step)] for i in range(self.max_items)]

        for idx, length, wait_s in tool_turns:
            self._store_item(self._embed(idx), length, wait_s)

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        if self._buf_count == 0:
            return self._prior_estimate(turn, threshold_tokens)

        waits, wait_source = self._waits.waits_for(turn.categories)
        p_prior, _ = self._fallback.prior_tail_prob(turn.categories, threshold_tokens)
        if threshold_tokens <= 0.0:
            return Estimate(1.0, waits, wait_source, self._n_seen)
        if math.isinf(threshold_tokens) and threshold_tokens > 0.0:
            return Estimate(0.0, waits, wait_source, self._n_seen)

        q = self._embed(self._token_indices(turn))
        if q is None:
            return Estimate(p_prior, waits, wait_source, self._n_seen)

        sims = self._vecs[: self._buf_count] @ q
        k_eff = min(self.k, self._buf_count)
        if self._buf_count <= k_eff:
            top_idx = np.arange(self._buf_count, dtype=np.int64)
        else:
            top_idx = np.argpartition(sims, -k_eff)[-k_eff:]

        top_sims = sims[top_idx]
        weights = np.square(np.maximum(0.0, top_sims.astype(np.float64)))
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-8:
            return Estimate(p_prior, waits, wait_source, self._n_seen)

        hits = (self._append_tokens[top_idx] >= threshold_tokens).astype(np.float64)
        w_hits = float(np.sum(weights * hits))
        p_long = (w_hits + self._prior_weight * p_prior) / (w_sum + self._prior_weight)
        p_long = float(min(1.0, max(0.0, p_long)))

        sim_waits = [
            float(self._wait_arr[i])
            for i, sim in zip(top_idx, top_sims, strict=True)
            if sim >= 0.3 and self._wait_arr[i] >= 0.0
        ]
        selected_waits = tuple(sim_waits[:_WAIT_WINDOW]) if len(sim_waits) >= 3 else waits
        return Estimate(p_long, selected_waits, wait_source, self._n_seen)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._fallback.record_categories(turn.categories, append_tokens)
        idx = self._token_indices(turn)
        if len(idx) > 0:
            self._doc_freq[idx] += 1
        self._store_item(self._embed(idx), append_tokens, wait_s)

    def _state(self) -> dict[str, Any]:
        n = self._buf_count
        waits = self._wait_arr[:n]
        return {
            "buf_ptr": self._buf_ptr,
            "buf_count": n,
            "vecs": self._vecs[:n].copy(),
            "append_tokens": self._append_tokens[:n].copy(),
            "buffer_waits": np.maximum(waits, 0.0),
            "buffer_has_wait": waits >= 0.0,
            "doc_freq": self._doc_freq.copy(),
            **nest_state("fallback.", self._fallback.state()),
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        n, ptr = int(state["buf_count"]), int(state["buf_ptr"])
        if not 0 <= n <= self.max_items or not 0 <= ptr < self.max_items:
            raise ValueError("ring buffer pointers are out of range")

        vecs = np.asarray(state["vecs"], dtype=np.float32)
        append_tokens = np.asarray(state["append_tokens"], dtype=np.int64)
        waits = np.asarray(state["buffer_waits"], dtype=np.float64)
        has_wait = np.asarray(state["buffer_has_wait"], dtype=bool)
        doc_freq = np.asarray(state["doc_freq"], dtype=np.int32)
        if (
            vecs.shape != (n, self.proj_dim)
            or append_tokens.shape != (n,)
            or waits.shape != (n,)
            or has_wait.shape != (n,)
            or doc_freq.shape != (self._vocab_dim,)
        ):
            raise ValueError("ring buffer arrays have incompatible shapes")
        if np.any(append_tokens < 0) or np.any(doc_freq < 0):
            raise ValueError("ring buffer counts must be nonnegative")

        self._reset()
        self._vecs[:n] = vecs
        self._append_tokens[:n] = append_tokens
        self._wait_arr[:n] = np.where(has_wait, waits, -1.0)
        self._doc_freq = doc_freq.copy()
        self._buf_count = n
        self._buf_ptr = ptr
        self._fallback.load_state(unnest_state("fallback.", state))


def _best_histogram_split(
    xb: np.ndarray,
    rows: np.ndarray,
    r_sub: np.ndarray,
    offsets: np.ndarray,
    *,
    n_bins: int,
    n_features: int,
    n_node: int,
    sum_r: float,
    eff_min_leaf: int,
) -> tuple[np.ndarray, np.ndarray, int, int, float, float]:
    """Return the best histogram split for one boosted-tree node.

    Args:
        xb: Binned training features.
        rows: Row indices that reach this node.
        r_sub: Residuals for those rows.
        offsets: Per-feature offsets used to flatten histograms.
        n_bins: Histogram bin count.
        n_features: Number of feature columns.
        n_node: Number of rows in this node.
        sum_r: Sum of residuals in this node.
        eff_min_leaf: Minimum rows required on each side of a split.

    Returns:
        Binned rows, valid-split mask, feature, bin, score, and parent score.
    """
    xb_sub = xb[rows].astype(np.int32)
    flat_bins = (xb_sub + offsets).ravel()
    r_rep = np.broadcast_to(r_sub[:, None], (n_node, n_features)).ravel()

    cnt_hist = np.bincount(flat_bins, minlength=n_features * n_bins).reshape(n_features, n_bins)
    sum_hist = np.bincount(flat_bins, weights=r_rep, minlength=n_features * n_bins).reshape(n_features, n_bins)

    c_left = np.cumsum(cnt_hist[:, :-1], axis=1)
    s_left = np.cumsum(sum_hist[:, :-1], axis=1)
    c_right = n_node - c_left
    s_right = sum_r - s_left

    valid = (c_left >= eff_min_leaf) & (c_right >= eff_min_leaf)
    parent_score = (sum_r * sum_r) / float(n_node)
    scores = np.where(
        valid,
        (s_left * s_left) / np.maximum(c_left, 1) + (s_right * s_right) / np.maximum(c_right, 1),
        -np.inf,
    )

    best_flat = int(np.argmax(scores))
    best_feat, best_bin = divmod(best_flat, n_bins - 1)
    best_score = float(scores[best_feat, best_bin])
    return xb_sub, valid, best_feat, best_bin, best_score, parent_score


class GbdtResidualPredictor(_CountsFallbackPredictor):
    """Fit histogram gradient-boosted trees on log append length with empirical residual tails.

    Offline fitting uses the last 15 percent of 100 or more turns for residual
    calibration. Online, an unfitted model fits at 256 and 1024 turns, and an EWMA of
    the prediction error corrects the mean. Before the first fit, an empirical
    per-category prior answers.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        n_trees: Number of boosting rounds.
        max_depth: Maximum depth of each tree.
        lr: Shrinkage per tree.
        min_leaf: Minimum training rows per leaf.
        seed: Seed of the row subsampling.
        online_adapt: Whether live updates change the model.
    """

    name = "classic_gbdt"
    family = "classical"
    supports_args = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        n_trees: int = 35,
        max_depth: int = 3,
        lr: float = 0.12,
        min_leaf: int = 20,
        seed: int = 17,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.lr = lr
        self.min_leaf = min_leaf
        self.seed = seed
        self._reset()

    def _reset(self) -> None:
        self._trees: list[FlatTree] = []
        self._base_score = 0.0
        self._ewma_bias = 0.0
        self._residuals: list[float] = []
        self._resid_std = 1.0
        self._fitted = False
        self._from_offline = False
        self._tracker = PrequentialFeatureTracker()
        self._fallback = BinTable()
        self._cold = ColdFitBuffer()

    def _fit_one_tree(
        self,
        xb: np.ndarray,
        edges: np.ndarray,
        resid: np.ndarray,
        pred_train: np.ndarray,
        eff_min_leaf: int,
        tree_idx: int,
    ) -> FlatTree:
        """Fit one tree to the residuals and add its leaf values to ``pred_train`` in place.

        Args:
            xb: Binned training features.
            edges: Histogram bin edges of the features.
            resid: Residual of each training row.
            pred_train: Current training predictions, updated in place.
            eff_min_leaf: Minimum rows on each side of a split.
            tree_idx: Index of this tree in the ensemble.

        Returns:
            The fitted tree.
        """
        n_rows, n_features = xb.shape
        offsets = (np.arange(n_features, dtype=np.int32) * N_HISTOGRAM_BINS)[None, :]
        builder = FlatTreeBuilder()

        def finish_leaf(node_id: int, rows: np.ndarray, value: float) -> int:
            builder.set_value(node_id, value)
            pred_train[rows] += value
            return node_id

        def build(rows: np.ndarray, depth: int) -> int:
            node_id = builder.add_leaf()
            n_node = len(rows)
            r_sub = resid[rows]
            sum_r = float(np.sum(r_sub))
            mean_r = sum_r / float(max(1, n_node))
            node_sse = float(np.sum(r_sub * r_sub)) - (sum_r * sum_r) / float(max(1, n_node))

            if depth >= self.max_depth or n_node < 2 * eff_min_leaf or node_sse <= 1e-9:
                return finish_leaf(node_id, rows, self.lr * mean_r)

            xb_sub, valid, best_feat, best_bin, best_score, parent_score = _best_histogram_split(
                xb,
                rows,
                r_sub,
                offsets,
                n_bins=N_HISTOGRAM_BINS,
                n_features=n_features,
                n_node=n_node,
                sum_r=sum_r,
                eff_min_leaf=eff_min_leaf,
            )

            # Break exact XOR saddle symmetry at the root on impure nodes.
            if not math.isfinite(best_score) or best_score <= parent_score + 1e-9:
                if depth == 0 and depth + 1 < self.max_depth and np.any(valid):
                    fallback_feat = tree_idx % n_features
                    row_valid = np.flatnonzero(valid[fallback_feat])
                    if len(row_valid) > 0:
                        best_feat = fallback_feat
                        best_bin = int(row_valid[len(row_valid) // 2])

                        best_score = parent_score + 1.0
                if not math.isfinite(best_score) or best_score <= parent_score + 1e-9:
                    return finish_leaf(node_id, rows, self.lr * mean_r)

            threshold = float(edges[best_feat, best_bin])
            if not math.isfinite(threshold):
                return finish_leaf(node_id, rows, self.lr * mean_r)

            go_left = xb_sub[:, best_feat] <= best_bin
            left = build(rows[go_left], depth + 1)
            right = build(rows[~go_left], depth + 1)
            builder.split(node_id, best_feat, threshold, left, right)
            return node_id

        build(np.arange(n_rows, dtype=np.int64), 0)
        return builder.build()

    def fit_matrix(self, x_all: np.ndarray, y_log: np.ndarray, val_mask: np.ndarray | None = None) -> None:
        """Fit histogram MSE GBDT and calibrate empirical residuals on a feature matrix.

        Args:
            x_all: 2D array of input features of shape ``(N, F)``.
            y_log: 1D array of ``log1p(append_tokens)`` targets of shape ``(N,)``.
            val_mask: Optional boolean mask selecting held-out calibration rows.
        """
        x_mat = np.nan_to_num(np.asarray(x_all, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y_vec = np.asarray(y_log, dtype=np.float64)
        n_total = x_mat.shape[0]
        if n_total == 0:
            return

        if val_mask is not None:
            mask = np.asarray(val_mask, dtype=bool)

            train_idx = np.flatnonzero(~mask)

            val_idx = np.flatnonzero(mask)

            if len(train_idx) == 0:
                train_idx = np.arange(n_total, dtype=np.int64)

                val_idx = np.empty(0, dtype=np.int64)
        else:
            train_idx = np.arange(n_total, dtype=np.int64)

            val_idx = np.empty(0, dtype=np.int64)

        rng = np.random.default_rng(self.seed)
        train_idx = train_idx[subsample_rows(len(train_idx), MAX_TRAIN_ROWS, rng)]
        x_train = x_mat[train_idx]
        y_train = y_vec[train_idx]
        edges = compute_bin_edges(x_train)
        xb_train = bin_matrix(x_train, edges)

        base_score = float(np.mean(y_train))
        pred_train = np.full(len(y_train), base_score, dtype=np.float64)
        eff_min_leaf = min(self.min_leaf, max(1, len(y_train) // 8))

        trees: list[FlatTree] = []
        for tree_idx in range(self.n_trees):
            resid = y_train - pred_train
            trees.append(self._fit_one_tree(xb_train, edges, resid, pred_train, eff_min_leaf, tree_idx))

        if len(val_idx) >= 20:
            val_sub = val_idx[subsample_rows(len(val_idx), _MAX_CALIB_RESIDUALS, rng)]
            x_cal = x_mat[val_sub]
            y_cal = y_vec[val_sub]
            pred_cal = np.full(len(y_cal), base_score, dtype=np.float64)
            for tree in trees:
                pred_cal += tree.eval_batch(x_cal)

            cal_res = y_cal - pred_cal
        else:
            cal_sub = subsample_rows(len(y_train), _MAX_CALIB_RESIDUALS, rng)
            cal_res = y_train[cal_sub] - pred_train[cal_sub]

        self._trees = trees
        self._base_score = base_score
        self._ewma_bias = 0.0
        self._residuals = sorted(float(v) for v in cal_res)
        self._resid_std = max(0.5, float(np.std(cal_res))) if len(cal_res) > 0 else 1.0
        self._fitted = True

    def predict_log_mean(self, x: np.ndarray) -> float:
        """Predict log1p append length for one feature vector.

        Args:
            x: 1D feature vector matching the fitted feature width.

        Returns:
            Predicted log1p mean including intercept and online EWMA bias.
        """
        x_arr = np.asarray(x, dtype=np.float64)
        xv = x_arr.tolist() if x_arr.ndim == 1 else x_arr.ravel().tolist()
        total = self._base_score + self._ewma_bias

        for tree in self._trees:
            total += float(tree.values[tree.leaf(xv)])
        return total

    def tail_prob_from_x(self, x: np.ndarray, threshold_tokens: float) -> float:
        """Compute tail probability ``P(length >= threshold_tokens)`` from a feature vector.

        Args:
            x: 1D feature vector matching the fitted feature width.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Monotonic tail probability clamped to ``[0.0, 1.0]``.
        """
        if math.isnan(threshold_tokens):
            return 0.0
        if threshold_tokens <= 0.0:
            return 1.0
        if math.isinf(threshold_tokens):
            return 0.0

        mu = self.predict_log_mean(x)
        thresh_log = math.log1p(max(0.0, threshold_tokens))
        resid = self._residuals
        if not resid:
            sigma = max(0.5, self._resid_std)
            z = (thresh_log - mu) / (math.sqrt(2.0) * sigma)
            return float(min(1.0, max(0.0, 0.5 * math.erfc(z))))

        pos = bisect.bisect_left(resid, thresh_log - mu)
        n_gt = len(resid) - pos
        p_long = (n_gt + 0.5) / (len(resid) + 1.0)
        return float(min(1.0, max(0.0, p_long)))

    def _fit(self, turns: Sequence[LabeledTurn]) -> None:
        xs: list[np.ndarray] = []
        ys: list[float] = []
        for labeled in turns:
            if not has_tool(labeled.features):
                continue

            self._fallback.record_categories(labeled.features.categories, labeled.append_tokens)
            xs.append(self._tracker.extract(labeled.features))
            ys.append(math.log1p(labeled.append_tokens))
            self._tracker.update(labeled.features, labeled.append_tokens)

        if not xs:
            return
        n_rows = len(ys)
        val_mask = np.zeros(n_rows, dtype=bool)
        if n_rows >= 100:
            val_mask[int(0.85 * n_rows) :] = True

        self.fit_matrix(np.stack(xs), np.array(ys, dtype=np.float64), val_mask=val_mask if n_rows >= 100 else None)
        self._from_offline = True

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        if not self._fitted:
            return self._prior_estimate(turn, threshold_tokens)

        waits, wait_source = self._waits.waits_for(turn.categories)
        p_long = self.tail_prob_from_x(self._tracker.extract(turn), threshold_tokens)
        return Estimate(p_long, waits, wait_source, self._n_seen)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._fallback.record_categories(turn.categories, append_tokens)
        x = self._tracker.extract(turn)
        y_log = math.log1p(append_tokens)
        self._tracker.update(turn, append_tokens)

        if self._fitted:
            err = y_log - self.predict_log_mean(x)
            self._ewma_bias += 0.05 * err

        if not self._from_offline and not self._pretrained_loaded and self._n_seen <= COLD_FIT_MILESTONES[-1]:
            if (rows := self._cold.add(x, y_log, self._n_seen)) is not None:
                x_all, y_all = rows
                val_mask = np.zeros(len(y_all), dtype=bool)
                val_mask[int(0.85 * len(y_all)) :] = True
                self.fit_matrix(x_all, y_all, val_mask=val_mask)

    def _state(self) -> dict[str, Any]:
        return {
            **pack_trees(self._trees),
            "sorted_residuals": np.asarray(self._residuals, dtype=np.float64),
            "base_score": self._base_score,
            "ewma_bias": self._ewma_bias,
            "resid_std": self._resid_std,
            "fitted": self._fitted,
            "from_offline": self._from_offline,
            **nest_state("fallback.", self._fallback.state()),
            **nest_state("tracker.", self._tracker.state()),
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._trees = unpack_trees(state)
        self._base_score = float(state["base_score"])
        self._ewma_bias = float(state["ewma_bias"])
        self._residuals = sorted(float(v) for v in state["sorted_residuals"])
        self._resid_std = max(0.5, float(state["resid_std"]))
        self._fitted = bool(state["fitted"])
        self._from_offline = bool(state["from_offline"])
        self._fallback.load_state(unnest_state("fallback.", state))
        self._tracker.load_state(unnest_state("tracker.", state))
        self._cold.clear()


class RidgeLogLengthPredictor(_CountsFallbackPredictor):
    """Fit L2 ridge regression of log1p append length on the 54 tracker features, with a Gaussian tail.

    The model keeps the normal equations. Offline fitting solves them once and takes the
    residual variance from the training rows. Online, they are solved again after 32 tool
    turns and then every ``online_refit_every`` turns, with the variance taken from the
    equations. The residual standard deviation is at least 0.5. Before the first solve,
    an empirical per-category prior answers.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        l2: L2 penalty on the 54 feature weights. The intercept is barely penalized.
        online_refit_every: Tool turns between online solves.
        online_adapt: Whether live updates change the model.
    """

    name = "classic_ridge_loglen"
    family = "classical"
    supports_args = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        l2: float = 10.0,
        online_refit_every: int = 128,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.l2 = l2
        self.online_refit_every = online_refit_every
        self._penalty = np.diag([max(1e-6, float(l2))] * NUM_TRACKER_FEATURES + [1e-8])
        self._reset()

    def _reset(self) -> None:
        dim = NUM_TRACKER_FEATURES + 1
        self._xtx = np.zeros((dim, dim), dtype=np.float64)
        self._xty = np.zeros(dim, dtype=np.float64)
        self._yty = 0.0
        self._resid_var = 0.25
        self._beta: np.ndarray | None = None
        self._tracker = PrequentialFeatureTracker()
        self._fallback = BinTable()

    def _row(self, turn: TurnContext) -> np.ndarray:
        """Return the tracker features followed by the intercept term."""
        row = np.empty(NUM_TRACKER_FEATURES + 1, dtype=np.float64)
        row[:NUM_TRACKER_FEATURES] = self._tracker.extract(turn)
        row[NUM_TRACKER_FEATURES] = 1.0
        return row

    def _solve(self, x_mat: np.ndarray | None = None, y: np.ndarray | None = None) -> None:
        """Solve the normal equations and set the residual variance from ``x_mat`` and ``y`` if given."""
        beta = np.linalg.solve(self._xtx + self._penalty, self._xty)
        if x_mat is not None and y is not None:
            residual = y - x_mat @ beta
            mse = float(np.mean(residual * residual))
        else:
            rss = self._yty - 2.0 * float(beta @ self._xty) + float(beta @ (self._xtx @ beta))
            mse = max(0.0, rss) / float(max(1, self._n_seen))

        self._beta = beta
        self._resid_var = max(0.25, mse)

    def _fit(self, turns: Sequence[LabeledTurn]) -> None:
        rows: list[np.ndarray] = []
        targets: list[float] = []
        for labeled in turns:
            if not has_tool(labeled.features):
                continue

            self._fallback.record_categories(labeled.features.categories, labeled.append_tokens)
            rows.append(self._row(labeled.features))
            targets.append(math.log1p(labeled.append_tokens))
            self._tracker.update(labeled.features, labeled.append_tokens)

        if not rows:
            return
        x_mat = np.stack(rows)
        y = np.array(targets, dtype=np.float64)

        self._xtx += x_mat.T @ x_mat
        self._xty += x_mat.T @ y
        self._yty += float(y @ y)
        self._solve(x_mat, y)

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        if self._beta is None:
            return self._prior_estimate(turn, threshold_tokens)

        waits, wait_source = self._waits.waits_for(turn.categories)
        if threshold_tokens <= 0.0:
            return Estimate(1.0, waits, wait_source, self._n_seen)
        if math.isinf(threshold_tokens):
            return Estimate(0.0, waits, wait_source, self._n_seen)

        mu = float(self._tracker.extract(turn) @ self._beta[:NUM_TRACKER_FEATURES] + self._beta[NUM_TRACKER_FEATURES])
        sigma = max(0.5, math.sqrt(self._resid_var))
        z = (math.log1p(threshold_tokens) - mu) / (math.sqrt(2.0) * sigma)
        return Estimate(float(min(1.0, max(0.0, 0.5 * math.erfc(z)))), waits, wait_source, self._n_seen)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._fallback.record_categories(turn.categories, append_tokens)
        row = self._row(turn)
        y = math.log1p(append_tokens)
        self._tracker.update(turn, append_tokens)

        self._xtx += np.outer(row, row)
        self._xty += row * y
        self._yty += y * y

        if self._n_seen >= 32 and (self._beta is None or self._n_seen % self.online_refit_every == 0):
            self._solve()

    def _state(self) -> dict[str, Any]:
        dim = NUM_TRACKER_FEATURES + 1
        return {
            "xtx": self._xtx.copy(),
            "xty": self._xty.copy(),
            "yty": self._yty,
            "resid_var": self._resid_var,
            "beta": np.zeros(dim) if self._beta is None else self._beta.copy(),
            "solved": self._beta is not None,
            **nest_state("fallback.", self._fallback.state()),
            **nest_state("tracker.", self._tracker.state()),
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        dim = NUM_TRACKER_FEATURES + 1
        self._xtx = state_array(state, "xtx", (dim, dim))
        self._xty = state_array(state, "xty", (dim,))
        self._yty = float(state["yty"])
        self._resid_var = max(0.25, float(state["resid_var"]))
        self._beta = state_array(state, "beta", (dim,)) if state["solved"] else None
        self._fallback.load_state(unnest_state("fallback.", state))
        self._tracker.load_state(unnest_state("tracker.", state))


class RandomForestBinsPredictor(_CountsFallbackPredictor):
    """Fit a histogram random forest of Gini trees on the 54 tracker features to the 12 length bins.

    Each tree grows on a bootstrap sample, and each split considers ``sqrt(54)`` random
    features. A leaf holds the Laplace-smoothed bin distribution of its rows, and the
    forest averages the leaves. Offline fitting uses at most 20,000 rows. Online, an
    unfitted model fits at 256 and 1024 turns. Before the first fit, an empirical
    per-category prior answers.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        n_trees: Number of trees.
        max_depth: Maximum depth of each tree.
        min_leaf: Minimum training rows per leaf.
        seed: Seed of the row subsampling, bootstrap samples and feature choice.
        online_adapt: Whether live updates change the model.
    """

    name = "classic_random_forest"
    family = "classical"
    supports_args = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        n_trees: int = 20,
        max_depth: int = 5,
        min_leaf: int = 15,
        seed: int = 17,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.seed = seed
        self._reset()

    def _reset(self) -> None:
        self._trees: list[FlatTree] = []
        self._fitted = False
        self._from_offline = False
        self._tracker = PrequentialFeatureTracker()
        self._fallback = BinTable()
        self._cold = ColdFitBuffer()

    def _fit_one_tree(
        self,
        xb: np.ndarray,
        edges: np.ndarray,
        y_bins: np.ndarray,
        boot_rows: np.ndarray,
        eff_min_leaf: int,
        rng: np.random.Generator,
    ) -> FlatTree:
        """Grow one tree on a bootstrap sample.

        Args:
            xb: Binned training features.
            edges: Histogram bin edges of the features.
            y_bins: Length bin of each training row.
            boot_rows: Bootstrap row indices.
            eff_min_leaf: Minimum rows on each side of a split.
            rng: Random generator choosing the features of each split.

        Returns:
            The fitted tree, with a length bin distribution in each leaf.
        """
        n_features = xb.shape[1]
        m_try = max(1, min(n_features, math.isqrt(n_features)))
        offsets = (np.arange(m_try, dtype=np.int32) * N_HISTOGRAM_BINS)[None, :]
        builder = FlatTreeBuilder((NUM_LENGTH_BINS,))

        def build(rows: np.ndarray, depth: int) -> int:
            y_sub = y_bins[rows]
            n_node = len(rows)
            node_counts = np.bincount(y_sub, minlength=NUM_LENGTH_BINS).astype(np.float64)
            node_id = builder.add_leaf((node_counts + 0.5) / (float(n_node) + 0.5 * NUM_LENGTH_BINS))

            if depth >= self.max_depth or n_node < 2 * eff_min_leaf or int(np.count_nonzero(node_counts)) <= 1:
                return node_id

            cand_feats = rng.choice(n_features, size=m_try, replace=False)
            xb_cand = xb[rows][:, cand_feats].astype(np.int32)
            flat_idx = ((xb_cand + offsets) * NUM_LENGTH_BINS + y_sub[:, None]).ravel()
            hist = np.bincount(flat_idx, minlength=m_try * N_HISTOGRAM_BINS * NUM_LENGTH_BINS).reshape(
                m_try, N_HISTOGRAM_BINS, NUM_LENGTH_BINS
            )

            c_left = np.cumsum(hist[:, :-1, :], axis=1).astype(np.float64)
            c_right = node_counts[None, None, :] - c_left
            n_left = c_left.sum(axis=2)
            n_right = float(n_node) - n_left
            valid = (n_left >= eff_min_leaf) & (n_right >= eff_min_leaf)

            parent_score = float(np.sum(node_counts * node_counts)) / float(n_node)
            scores = np.where(
                valid,
                np.sum(c_left * c_left, axis=2) / np.maximum(n_left, 1.0)
                + np.sum(c_right * c_right, axis=2) / np.maximum(n_right, 1.0),
                -np.inf,
            )

            cand_pos, best_bin = divmod(int(np.argmax(scores)), N_HISTOGRAM_BINS - 1)
            best_score = float(scores[cand_pos, best_bin])
            if not math.isfinite(best_score) or best_score <= parent_score + 1e-9:
                return node_id

            best_feat = int(cand_feats[cand_pos])
            threshold = float(edges[best_feat, best_bin])
            if not math.isfinite(threshold):
                return node_id

            go_left = xb_cand[:, cand_pos] <= best_bin
            left = build(rows[go_left], depth + 1)
            right = build(rows[~go_left], depth + 1)
            builder.split(node_id, best_feat, threshold, left, right)
            return node_id

        build(boot_rows, 0)
        return builder.build()

    def _fit_forest(self, x_all: np.ndarray, y_bins: np.ndarray) -> None:
        rng = np.random.default_rng(self.seed)
        rows = subsample_rows(len(y_bins), _MAX_FOREST_ROWS, rng)
        x_train, y_train = x_all[rows], y_bins[rows]

        edges = compute_bin_edges(x_train)
        xb_train = bin_matrix(x_train, edges)
        n_train = len(y_train)
        eff_min_leaf = min(self.min_leaf, max(1, n_train // 8))

        trees: list[FlatTree] = []
        for _ in range(self.n_trees):
            boot = rng.integers(0, n_train, size=n_train, dtype=np.int64)
            trees.append(self._fit_one_tree(xb_train, edges, y_train, boot, eff_min_leaf, rng))

        self._trees = trees
        self._fitted = True

    def _fit(self, turns: Sequence[LabeledTurn]) -> None:
        xs: list[np.ndarray] = []
        ys: list[int] = []
        for labeled in turns:
            if not has_tool(labeled.features):
                continue

            self._fallback.record_categories(labeled.features.categories, labeled.append_tokens)
            xs.append(self._tracker.extract(labeled.features))
            ys.append(bin_index(labeled.append_tokens))
            self._tracker.update(labeled.features, labeled.append_tokens)

        if not xs:
            return
        self._fit_forest(np.stack(xs), np.array(ys, dtype=np.int64))
        self._from_offline = True

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        if not self._fitted:
            return self._prior_estimate(turn, threshold_tokens)

        x = self._tracker.extract(turn).tolist()
        probs = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        for tree in self._trees:
            probs += tree.values[tree.leaf(x)]
        probs /= float(max(1, len(self._trees)))

        waits, wait_source = self._waits.waits_for(turn.categories)
        return Estimate(cdf_tail_prob(probs, threshold_tokens), waits, wait_source, self._n_seen)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._fallback.record_categories(turn.categories, append_tokens)
        x = self._tracker.extract(turn)
        y_bin = bin_index(append_tokens)
        self._tracker.update(turn, append_tokens)

        if not self._from_offline and not self._pretrained_loaded and self._n_seen <= COLD_FIT_MILESTONES[-1]:
            if (rows := self._cold.add(x, y_bin, self._n_seen)) is not None:
                self._fit_forest(*rows)

    def _state(self) -> dict[str, Any]:
        return {
            **pack_trees(self._trees, (NUM_LENGTH_BINS,)),
            "fitted": self._fitted,
            "from_offline": self._from_offline,
            **nest_state("fallback.", self._fallback.state()),
            **nest_state("tracker.", self._tracker.state()),
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._trees = unpack_trees(state, (NUM_LENGTH_BINS,))
        self._fitted = bool(state["fitted"])
        self._from_offline = bool(state["from_offline"])
        self._fallback.load_state(unnest_state("fallback.", state))
        self._tracker.load_state(unnest_state("tracker.", state))
        self._cold.clear()
