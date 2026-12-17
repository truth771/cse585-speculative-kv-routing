"""Pure-NumPy MLP predictor over the dense turn features."""

from __future__ import annotations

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
from proxy.predictors.features import DENSE_FEATURE_DIM, extract_dense_features
from proxy.predictors.models import (
    COLD_FIT_MILESTONES,
    MAX_TRAIN_ROWS,
    BinTable,
    clip_grads,
    cross_entropy_and_grad,
    softmax,
)

__all__ = ["FeatureMlpPredictor"]


def _train_val_session_indices(session_ids: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Train val session indices.

    Args:
        session_ids: Session ids.

    Returns:
        Result of train val session indices.
    """
    if len(session_ids) < 512:
        return np.arange(len(session_ids), dtype=np.int64), np.empty(0, dtype=np.int64)

    session_order = list(dict.fromkeys(session_ids))
    if len(session_order) < 7:
        return np.arange(len(session_ids), dtype=np.int64), np.empty(0, dtype=np.int64)

    val_sids = {sid for i, sid in enumerate(session_order) if i % 7 == 0}
    train_idx = [i for i, sid in enumerate(session_ids) if sid not in val_sids]
    val_idx = [i for i, sid in enumerate(session_ids) if sid in val_sids]

    if len(val_idx) < 64 or len(train_idx) < 64:
        return np.arange(len(session_ids), dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.asarray(train_idx, dtype=np.int64), np.asarray(val_idx, dtype=np.int64)


class _Adam:
    """Minimal Adam optimizer over named NumPy parameter arrays.

    Args:
        params: KV transfer parameters.
        lr: Learning rate.
    """

    def __init__(self, params: dict[str, np.ndarray], lr: float = 3e-3) -> None:
        self.lr = lr
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        """Step.

        Args:
            params: KV transfer parameters.
            grads: Gradients.
        """
        clip_grads(grads)
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        b1_corr = 1.0 - b1**self.t
        b2_corr = 1.0 - b2**self.t

        for key, param in params.items():
            grad = grads[key]
            self.m[key] = b1 * self.m[key] + (1.0 - b1) * grad
            self.v[key] = b2 * self.v[key] + (1.0 - b2) * (grad * grad)
            m_hat = self.m[key] / b1_corr
            v_hat = self.v[key] / b2_corr
            param -= self.lr * m_hat / (np.sqrt(v_hat) + eps)


class FeatureMlpPredictor(ProxyPredictor):
    """Pure-NumPy 3-layer MLP over 48 dense features with empirical cold-start fallback.

    Args:
        min_history: Minimum tool turns before non-pretrained predictions activate.
        default_p_long: Default probability returned during initial cold start.
        hidden1: Width of the first hidden ReLU layer.
        hidden2: Width of the second hidden ReLU layer.
        lr: Adam learning rate for offline and cold-start batch training.
        online_lr: SGD step size for online adaptation updates.
        epochs: Maximum number of offline Adam training epochs.
        l2: L2 weight regularization coefficient on weight matrices.
        seed: Random seed for initialization and deterministic batching.
        online_adapt: Whether ``update_turn`` adapts model weights.
    """

    name = "nn_feature_mlp"
    family = "neural"
    supports_args = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        hidden1: int = 48,
        hidden2: int = 24,
        lr: float = 3e-3,
        online_lr: float = 5e-3,
        epochs: int = 25,
        l2: float = 1e-4,
        seed: int = 17,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.lr = lr
        self.online_lr = online_lr
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self._reset()

    def _reset(self) -> None:
        self._feat_mean = np.zeros(DENSE_FEATURE_DIM, dtype=np.float64)
        self._feat_std = np.ones(DENSE_FEATURE_DIM, dtype=np.float64)
        self._params = self._init_params()
        self._trained = False
        self._from_offline = False
        self._fallback = BinTable()
        self._cold_x: list[np.ndarray] = []
        self._cold_y: list[int] = []
        self._cold_sids: list[str] = []

    def _init_params(self) -> dict[str, np.ndarray]:
        """Init params.

        Returns:
            Result of init params.
        """
        rng = np.random.default_rng(self.seed)

        return {
            "w1": rng.normal(0.0, math.sqrt(2.0 / DENSE_FEATURE_DIM), (DENSE_FEATURE_DIM, self.hidden1)),
            "b1": np.zeros(self.hidden1, dtype=np.float64),
            "w2": rng.normal(0.0, math.sqrt(2.0 / self.hidden1), (self.hidden1, self.hidden2)),
            "b2": np.zeros(self.hidden2, dtype=np.float64),
            "w3": rng.normal(0.0, math.sqrt(2.0 / self.hidden2), (self.hidden2, NUM_LENGTH_BINS)),
            "b3": np.zeros(NUM_LENGTH_BINS, dtype=np.float64),
        }

    def _standardize_batch(self, x_raw: np.ndarray) -> np.ndarray:
        """Standardize batch.

        Args:
            x_raw: X raw.

        Returns:
            Result of standardize batch.
        """
        return np.clip((x_raw - self._feat_mean) / self._feat_std, -10.0, 10.0)

    def _forward_cache(self, x_norm: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Forward cache.

        Args:
            x_norm: X norm.

        Returns:
            Result of forward cache.
        """
        p = self._params
        z1 = x_norm @ p["w1"] + p["b1"]
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ p["w2"] + p["b2"]
        a2 = np.maximum(0.0, z2)
        logits = a2 @ p["w3"] + p["b3"]
        return logits, {"x": x_norm, "z1": z1, "a1": a1, "z2": z2, "a2": a2}

    def _loss_and_grads(self, x_norm: np.ndarray, y_bins: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        """Loss and grads.

        Args:
            x_norm: X norm.
            y_bins: Y bins.

        Returns:
            Result of loss and grads.
        """
        logits, cache = self._forward_cache(x_norm)
        ce_loss, grad_logits = cross_entropy_and_grad(logits, y_bins)
        p = self._params

        dw3 = cache["a2"].T @ grad_logits + self.l2 * p["w3"]
        db3 = grad_logits.sum(axis=0)
        da2 = grad_logits @ p["w3"].T
        dz2 = da2 * (cache["z2"] > 0.0)

        dw2 = cache["a1"].T @ dz2 + self.l2 * p["w2"]
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ p["w2"].T
        dz1 = da1 * (cache["z1"] > 0.0)

        dw1 = cache["x"].T @ dz1 + self.l2 * p["w1"]
        db1 = dz1.sum(axis=0)
        reg = 0.5 * self.l2 * sum(float(np.sum(p[k] * p[k])) for k in ("w1", "w2", "w3"))
        return ce_loss + reg, {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2, "w3": dw3, "b3": db3}

    def _fit_mlp_arrays(self, x_raw: np.ndarray, y_bins: np.ndarray, session_ids: Sequence[str]) -> None:
        """Fit mlp arrays.

        Args:
            x_raw: X raw.
            y_bins: Y bins.
            session_ids: Session ids.
        """
        if len(y_bins) == 0:
            return

        self._feat_mean = x_raw.mean(axis=0)
        std = x_raw.std(axis=0)
        self._feat_std = np.where(std >= 1e-3, std, 1.0)
        self._params = self._init_params()

        x_norm = self._standardize_batch(x_raw)
        train_idx, val_idx = _train_val_session_indices(session_ids)
        batch_size = 128 if len(train_idx) > 256 else min(32, max(8, len(train_idx) // 4))

        opt = _Adam(self._params, lr=self.lr)
        rng = np.random.default_rng(self.seed)
        best_val = float("inf")
        best_state = {k: v.copy() for k, v in self._params.items()}
        patience = 0
        use_early_stop = len(val_idx) > 0

        for _ in range(self.epochs):
            perm = rng.permutation(train_idx)
            for start in range(0, len(perm), batch_size):
                batch = perm[start : start + batch_size]
                _, grads = self._loss_and_grads(x_norm[batch], y_bins[batch])
                opt.step(self._params, grads)

            if not use_early_stop:
                best_state = {k: v.copy() for k, v in self._params.items()}
                continue

            val_logits, _ = self._forward_cache(x_norm[val_idx])
            val_loss, _ = cross_entropy_and_grad(val_logits, y_bins[val_idx])
            if val_loss < best_val - 1e-4:
                best_val = val_loss
                best_state = {k: v.copy() for k, v in self._params.items()}
                patience = 0
            else:
                patience += 1

                if patience >= 4:
                    break

        self._params = {k: v.copy() for k, v in best_state.items()}
        self._trained = True

    def _fit(self, turns: Sequence[LabeledTurn]) -> None:
        tool_records: list[tuple[TurnContext, int]] = []
        for labeled in turns:
            if has_tool(labeled.features):
                self._fallback.record_categories(labeled.features.categories, labeled.append_tokens)
                tool_records.append((labeled.features, labeled.append_tokens))

        if not tool_records:
            return
        if len(tool_records) > MAX_TRAIN_ROWS:
            step = len(tool_records) / float(MAX_TRAIN_ROWS)
            tool_records = [tool_records[int(i * step)] for i in range(MAX_TRAIN_ROWS)]

        x_raw = np.stack([extract_dense_features(feat) for feat, _ in tool_records])
        y_bins = np.array([bin_index(tok) for _, tok in tool_records], dtype=np.int64)
        sids = [feat.session_id for feat, _ in tool_records]

        self._fit_mlp_arrays(x_raw, y_bins, sids)
        self._from_offline = True

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        waits, wait_source = self._waits.waits_for(turn.categories)
        if not self._trained:
            p_fb, fb_source = self._fallback.prior_tail_prob(turn.categories, threshold_tokens)
            if fb_source == "default":
                return Estimate(self._default_p_long, waits, "default", self._n_seen)
            return Estimate(p_fb, waits, wait_source, self._n_seen)

        x_norm = self._standardize_batch(extract_dense_features(turn)[None, :])
        logits, _ = self._forward_cache(x_norm)
        p_long = cdf_tail_prob(softmax(logits)[0], threshold_tokens)
        return Estimate(p_long, waits, wait_source, self._n_seen)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._fallback.record_categories(turn.categories, append_tokens)
        x_raw = extract_dense_features(turn)
        target_bin = bin_index(append_tokens)

        if self._trained and self.online_lr > 0.0:
            x_norm = self._standardize_batch(x_raw[None, :])
            y_arr = np.array([target_bin], dtype=np.int64)
            _, grads = self._loss_and_grads(x_norm, y_arr)
            clip_grads(grads)
            for key, param in self._params.items():
                param -= self.online_lr * grads[key]

        if not self._from_offline and not self._pretrained_loaded and self._n_seen <= COLD_FIT_MILESTONES[-1]:
            self._cold_x.append(x_raw)
            self._cold_y.append(target_bin)
            self._cold_sids.append(turn.session_id)
            if self._n_seen in COLD_FIT_MILESTONES:
                self._fit_mlp_arrays(np.stack(self._cold_x), np.array(self._cold_y, dtype=np.int64), self._cold_sids)
            if self._n_seen >= COLD_FIT_MILESTONES[-1]:
                self._cold_x.clear()
                self._cold_y.clear()
                self._cold_sids.clear()

    def _state(self) -> dict[str, Any]:
        return {
            "trained": self._trained,
            "from_offline": self._from_offline,
            "feat_mean": self._feat_mean.copy(),
            "feat_std": self._feat_std.copy(),
            **{key: value.copy() for key, value in self._params.items()},
            **nest_state("fallback.", self._fallback.state()),
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        shapes = {
            "w1": (DENSE_FEATURE_DIM, self.hidden1),
            "b1": (self.hidden1,),
            "w2": (self.hidden1, self.hidden2),
            "b2": (self.hidden2,),
            "w3": (self.hidden2, NUM_LENGTH_BINS),
            "b3": (NUM_LENGTH_BINS,),
        }
        feat_std = state_array(state, "feat_std", (DENSE_FEATURE_DIM,))
        if np.any(feat_std <= 0.0):
            raise ValueError("feat_std must be strictly positive")

        self._params = {key: state_array(state, key, shape) for key, shape in shapes.items()}
        self._feat_mean = state_array(state, "feat_mean", (DENSE_FEATURE_DIM,))
        self._feat_std = feat_std
        self._trained = bool(state["trained"])
        self._from_offline = bool(state["from_offline"])
        self._fallback.load_state(unnest_state("fallback.", state))
        self._cold_x.clear()
        self._cold_y.clear()
        self._cold_sids.clear()
