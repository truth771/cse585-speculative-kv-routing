"""The four registered live proxy predictor designs.

1. ``baseline_empirical``: exact empirical append-length history per tool category.
2. ``session_markov``: recency-weighted within-session length bins blended with a category prior.
3. ``arg_hashed_linear``: online AdaGrad softmax regression over hashed tool-argument tokens.
4. ``classic_gbdt``: histogram gradient-boosted regression on ``log1p(append_tokens)``
   trained with ``scikit-learn`` and calibrated with empirical residuals.
"""

from __future__ import annotations

import bisect
import math
import sys
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from proxy.predictor import Estimate, TurnContext
from proxy.predictors.base import (
    NUM_LENGTH_BINS,
    LabeledTurn,
    ProxyPredictor,
    WaitStore,
    bin_index,
    cdf_tail_prob,
    has_tool,
    nest_state,
    unnest_state,
)
from proxy.predictors.features import PrequentialFeatureTracker, command_tokens, hash_idx
from proxy.predictors.models import (
    COLD_FIT_MILESTONES,
    MAX_TRAIN_ROWS,
    BinTable,
    ColdFitBuffer,
    FlatTree,
    HashedSoftmax,
    LengthSamples,
    LruCache,
    pack_trees,
    subsample_rows,
    unpack_trees,
)

SESSION_HISTORY_MAXLEN = 64
_MAX_CALIB_RESIDUALS = 4096


def _recency_bin_counts(
    history: Sequence[tuple[str | None, int]], categories: set[str], decay: float, same_cat_boost: float
) -> tuple[np.ndarray, float]:
    """Count earlier session length bins, weighting recent turns and matching categories higher."""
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
    the first wins ties. Histories and wait samples are unbounded.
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


class SessionMarkovPredictor(ProxyPredictor):
    """Blend a session's recent length bins with a shrunk per-category prior.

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
        session_bins, total = _recency_bin_counts(history, current_categories, self.session_decay, self.same_cat_boost)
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


class HashedLinearArgPredictor(ProxyPredictor):
    """Fit an AdaGrad softmax regression over hashed argument tokens to the 12 length bins.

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

    def _indices_for(self, turn: TurnContext) -> list[int]:
        return [hash_idx(token, self.dim) for token in command_tokens(turn)]

    def _fit(self, turns: Sequence[LabeledTurn]) -> None:
        self._model.fit(
            [
                (self._indices_for(labeled.features), bin_index(labeled.append_tokens))
                for labeled in turns
                if has_tool(labeled.features)
            ]
        )

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        p_long = cdf_tail_prob(self._model.probs(self._indices_for(turn)), threshold_tokens)
        waits, _ = self._waits.waits_for(turn.categories)
        return Estimate(p_long, waits, "category", self._n_seen)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._model.step(self._indices_for(turn), bin_index(append_tokens))

    def _state(self) -> dict[str, Any]:
        return self._model.state()

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._model.load_state(state, online_adapt=self.online_adapt)


class GbdtResidualPredictor(ProxyPredictor):
    """Fit ``HistGradientBoostingRegressor`` on ``log1p(append_tokens)`` with empirical residual tails.

    Offline fitting holds out the last 15 percent of 100 or more turns for residual
    calibration. Online, an unfitted model fits at 256 and 1024 turns, and an EWMA of
    the prediction error corrects the mean. Fitted sklearn trees are extracted into
    ``FlatTree`` tuples for microsecond single-turn inference and pickle-free checkpoints.

    Args:
        min_history: Tool turns required before leaving the cold-start default.
        default_p_long: Tail probability returned during cold start.
        n_trees: Number of boosting rounds.
        max_depth: Maximum depth of each tree.
        lr: Shrinkage per tree.
        min_leaf: Minimum training rows per leaf.
        seed: Seed for subsampling and tree building.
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

    def _fit_matrix(self, x_all: np.ndarray, y_log: np.ndarray, val_mask: np.ndarray | None = None) -> None:
        """Fit sklearn histogram GBDT and calibrate sorted residuals on held-out or training rows."""
        x_mat = np.nan_to_num(np.asarray(x_all, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y_vec = np.asarray(y_log, dtype=np.float64)
        n_total = x_mat.shape[0]
        if n_total == 0:
            return

        if val_mask is not None and np.any(~val_mask):
            train_idx = np.flatnonzero(~val_mask)
            val_idx = np.flatnonzero(val_mask)
        else:
            train_idx = np.arange(n_total, dtype=np.int64)
            val_idx = np.empty(0, dtype=np.int64)

        rng = np.random.default_rng(self.seed)
        train_idx = train_idx[subsample_rows(len(train_idx), MAX_TRAIN_ROWS, rng)]
        x_train, y_train = x_mat[train_idx], y_vec[train_idx]

        if len(y_train) < 2:
            self._trees = []
            self._base_score = float(np.mean(y_train))
            self._ewma_bias = 0.0
            self._residuals = [0.0]
            self._resid_std = 1.0
            self._fitted = True
            return

        model = HistGradientBoostingRegressor(
            max_iter=self.n_trees,
            max_depth=self.max_depth,
            learning_rate=self.lr,
            min_samples_leaf=min(self.min_leaf, max(1, len(y_train) // 8)),
            random_state=self.seed,
            early_stopping=False,
        )
        model.fit(x_train, y_train)

        if len(val_idx) >= 20:
            val_sub = val_idx[subsample_rows(len(val_idx), _MAX_CALIB_RESIDUALS, rng)]
            cal_res = y_vec[val_sub] - model.predict(x_mat[val_sub])
        else:
            cal_sub = subsample_rows(len(y_train), _MAX_CALIB_RESIDUALS, rng)
            cal_res = y_train[cal_sub] - model.predict(x_train[cal_sub])

        self._trees = [FlatTree.from_sklearn(predictor.nodes) for (predictor,) in model._predictors]
        self._base_score = float(np.asarray(model._baseline_prediction).ravel()[0])
        self._ewma_bias = 0.0
        self._residuals = sorted(float(v) for v in cal_res)
        self._resid_std = max(0.5, float(np.std(cal_res))) if len(cal_res) > 0 else 1.0
        self._fitted = True

    def _predict_log_mean(self, x: np.ndarray) -> float:
        xv = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).tolist()
        return self._base_score + self._ewma_bias + sum(tree.predict_one(xv) for tree in self._trees)

    def _tail_prob(self, x: np.ndarray, threshold_tokens: float) -> float:
        if math.isnan(threshold_tokens) or math.isinf(threshold_tokens):
            return 0.0
        if threshold_tokens <= 0.0:
            return 1.0

        mu = self._predict_log_mean(x)
        thresh_log = math.log1p(threshold_tokens)
        if not self._residuals:
            z = (thresh_log - mu) / (math.sqrt(2.0) * max(0.5, self._resid_std))
            return float(min(1.0, max(0.0, 0.5 * math.erfc(z))))

        pos = bisect.bisect_left(self._residuals, thresh_log - mu)
        p_long = (len(self._residuals) - pos + 0.5) / (len(self._residuals) + 1.0)
        return float(min(1.0, max(0.0, p_long)))

    def _calib_mask(self, n: int) -> np.ndarray | None:
        if n < 100:
            return None
        mask = np.zeros(n, dtype=bool)
        rng = np.random.default_rng(self.seed)
        mask[rng.choice(n, size=max(20, int(0.15 * n)), replace=False)] = True
        return mask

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
        self._fit_matrix(np.stack(xs), np.array(ys, dtype=np.float64), val_mask=self._calib_mask(len(ys)))
        self._from_offline = True

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        waits, wait_source = self._waits.waits_for(turn.categories)
        if not self._fitted:
            p_long, source = self._fallback.prior_tail_prob(turn.categories, threshold_tokens)
            if source == "default":
                return Estimate(self._default_p_long, waits, "default", self._n_seen)
            return Estimate(p_long, waits, source, self._n_seen)

        p_long = self._tail_prob(self._tracker.extract(turn), threshold_tokens)
        return Estimate(p_long, waits, wait_source, self._n_seen)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._fallback.record_categories(turn.categories, append_tokens)
        x = self._tracker.extract(turn)
        y_log = math.log1p(append_tokens)
        self._tracker.update(turn, append_tokens)

        if self._fitted:
            self._ewma_bias += 0.05 * (y_log - self._predict_log_mean(x))

        if not self._from_offline and not self._pretrained_loaded and self._n_seen <= COLD_FIT_MILESTONES[-1]:
            if (rows := self._cold.add(x, y_log, self._n_seen)) is not None:
                x_all, y_all = rows
                self._fit_matrix(x_all, y_all, val_mask=self._calib_mask(len(y_all)))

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
