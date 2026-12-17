"""Pure-NumPy neural predictors over the 12 length bins.

Four designs share the training machinery of this module:

* ``nn_feature_mlp``: MLP over the dense turn features, with an empirical cold-start fallback.
* ``nn_text_embed_mlp``: hashed token-embedding bag with mean and max pooling.
* ``nn_char_cnn``: character-level CNN with kernel-3 and kernel-5 filters.
* ``nn_session_gru``: GRU that carries a hidden state through each session.

``_MiniBatchNet`` owns the early-stopped mini-batch Adam loop. ``_EncodedNet`` adds the
online retraining on a buffer of recent turns for the two designs that encode a turn to
an integer id array.
"""

from __future__ import annotations

import math
from abc import abstractmethod
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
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
    CHAR_VOCAB,
    DENSE_FEATURE_DIM,
    SESSION_NUM_DIM,
    SESSION_TOOL_BUCKETS,
    TEXT_VOCAB,
    char_ids,
    extract_dense_features,
    session_step_inputs,
    text_token_ids,
)
from proxy.predictors.models import (
    COLD_FIT_MILESTONES,
    MAX_TRAIN_ROWS,
    Adam,
    BinTable,
    LruCache,
    SessionSplit,
    clip_grads,
    cross_entropy_and_grad,
    evenly_sampled,
    softmax,
)

__all__ = ["CharCnnPredictor", "FeatureMlpPredictor", "SessionGruPredictor", "TextEmbedMlpPredictor"]

_WEIGHT_DECAY = 1e-4
_MAX_ONLINE_BATCH = 32


class _OnlineSchedule(ProxyPredictor):
    """Fire online retraining after the 8th, 16th and 24th tool turn and then every 32nd.

    The count restarts at one when a checkpoint loads, so a model pretrained on another
    corpus takes its first steps early in the new workload.
    """

    _schedule_start = 0

    def _online_step_due(self) -> bool:
        count = self._n_seen - self._schedule_start
        return count in (8, 16, 24) or count % 32 == 0

    def _restart_schedule(self) -> None:
        self._schedule_start = self._n_seen - 1


class _MiniBatchNet(ProxyPredictor):
    """Train a small NumPy network with Adam on mini-batches of tool turns.

    A subclass defines the network through ``_init_params``, ``_forward`` and ``_backward``.
    ``_train`` holds out sessions by ``_split`` and stops early once the held-out loss stops
    improving for ``_patience`` epochs. It then restores the best parameters.

    Args:
        min_history: Tool turns before a trained-from-scratch predictor leaves cold start.
        default_p_long: Tail probability returned during cold start.
        seed: Seed of the parameter initialization and of the batch order.
        epochs: Maximum number of training epochs.
        lr: Adam learning rate of offline training.
        online_lr: Learning rate of online updates.
        weight_decay: Decoupled weight decay of offline training.
        online_adapt: Whether live updates change the model.
    """

    family = "neural"
    supports_args = True

    _split = SessionSplit(min_rows=0, min_sessions=6, min_side=0)
    _patience = 3

    def __init__(
        self,
        min_history: int,
        default_p_long: float,
        *,
        seed: int,
        epochs: int,
        lr: float,
        online_lr: float,
        weight_decay: float = 0.0,
        online_adapt: bool,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.seed = seed
        self.epochs = epochs
        self.lr = lr
        self.online_lr = online_lr
        self.weight_decay = weight_decay
        self._params: dict[str, np.ndarray] = {}

    @abstractmethod
    def _init_params(self) -> dict[str, np.ndarray]:
        """Return freshly initialized parameters."""

    @abstractmethod
    def _forward(self, x: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Return the logits of a batch and the values ``_backward`` needs."""

    @abstractmethod
    def _backward(self, grad_logits: np.ndarray, cache: dict[str, Any]) -> dict[str, np.ndarray]:
        """Return the parameter gradients given the logit gradients and the forward cache."""

    def _batch_size(self, n_train: int) -> int:
        return 128

    def _loss_and_grads(self, x: np.ndarray, y: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        logits, cache = self._forward(x)
        loss, grad_logits = cross_entropy_and_grad(logits, y)
        return loss, self._backward(grad_logits, cache)

    def _train(self, x: np.ndarray, y: np.ndarray, session_ids: Sequence[str]) -> None:
        """Train ``self._params`` in place on rows ``x`` with length-bin labels ``y``."""
        train_idx, val_idx = self._split.indices(session_ids)
        batch_size = self._batch_size(len(train_idx))

        opt = Adam(self._params, lr=self.lr, weight_decay=self.weight_decay)
        rng = np.random.default_rng(self.seed)
        best_val = float("inf")
        best_params = {key: value.copy() for key, value in self._params.items()}
        patience = 0

        for _ in range(self.epochs):
            perm = rng.permutation(train_idx)
            for start in range(0, len(perm), batch_size):
                batch = perm[start : start + batch_size]
                _, grads = self._loss_and_grads(x[batch], y[batch])
                opt.step(self._params, grads)

            if len(val_idx) == 0:
                best_params = {key: value.copy() for key, value in self._params.items()}
                continue

            val_logits, _ = self._forward(x[val_idx])
            val_loss, _ = cross_entropy_and_grad(val_logits, y[val_idx])
            if val_loss < best_val - 1e-4:
                best_val = val_loss
                best_params = {key: value.copy() for key, value in self._params.items()}
                patience = 0
            else:
                patience += 1
                if patience >= self._patience:
                    break

        self._params = best_params

    def _params_state(self) -> dict[str, np.ndarray]:
        return {key: value.copy() for key, value in self._params.items()}

    def _load_params(self, state: Mapping[str, Any]) -> None:
        self._params = {key: state_array(state, key, value.shape) for key, value in self._params.items()}


class _EncodedNet(_OnlineSchedule, _MiniBatchNet):
    """Network over an integer encoding of the turn that retrains online on recent turns.

    A subclass adds ``_encode``. Offline training uses AdamW over all tool turns. Online,
    the last turns held in a buffer train one AdamW step on the schedule of ``_OnlineSchedule``.
    """

    _max_train_rows = 40_000
    _buffer_size = 64

    def __init__(
        self,
        min_history: int,
        default_p_long: float,
        *,
        seed: int,
        epochs: int,
        lr: float,
        online_lr: float,
        online_adapt: bool,
    ) -> None:
        super().__init__(
            min_history,
            default_p_long,
            seed=seed,
            epochs=epochs,
            lr=lr,
            online_lr=online_lr,
            weight_decay=_WEIGHT_DECAY,
            online_adapt=online_adapt,
        )
        self._reset()

    @abstractmethod
    def _encode(self, turn: TurnContext) -> np.ndarray:
        """Return the integer id array fed to the network."""

    def _new_online_opt(self) -> Adam:
        return Adam(self._params, lr=self.online_lr, weight_decay=_WEIGHT_DECAY)

    def _reset(self) -> None:
        self._schedule_start = 0
        self._params = self._init_params()
        self._opt = self._new_online_opt()
        self._buffer: deque[tuple[np.ndarray, int]] = deque(maxlen=self._buffer_size)

    def _fit(self, turns: Sequence[LabeledTurn]) -> None:
        tool_turns = evenly_sampled([t for t in turns if has_tool(t.features)], self._max_train_rows)
        if not tool_turns:
            return

        x = np.stack([self._encode(t.features) for t in tool_turns])
        y = np.array([bin_index(t.append_tokens) for t in tool_turns], dtype=np.int64)
        self._train(x, y, [t.features.session_id for t in tool_turns])
        self._opt = self._new_online_opt()

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        logits, _ = self._forward(self._encode(turn)[None, :])
        waits, source = self._waits.waits_for(turn.categories)
        return Estimate(cdf_tail_prob(softmax(logits)[0], threshold_tokens), waits, source, self._n_seen)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        self._buffer.append((self._encode(turn), bin_index(append_tokens)))
        if self.online_lr <= 0 or len(self._buffer) < 8 or not self._online_step_due():
            return

        recent = list(self._buffer)[-_MAX_ONLINE_BATCH:]
        x = np.stack([row for row, _ in recent])
        y = np.array([label for _, label in recent], dtype=np.int64)
        _, grads = self._loss_and_grads(x, y)
        self._opt.step(self._params, grads)

    def _state(self) -> dict[str, Any]:
        return self._params_state()

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._load_params(state)
        self._opt = self._new_online_opt()
        self._buffer.clear()
        self._restart_schedule()


class FeatureMlpPredictor(_MiniBatchNet):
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

    _split = SessionSplit(min_rows=512, min_sessions=7, min_side=64)
    _patience = 4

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
        super().__init__(
            min_history,
            default_p_long,
            seed=seed,
            epochs=epochs,
            lr=lr,
            online_lr=online_lr,
            online_adapt=online_adapt,
        )
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.l2 = l2
        self._reset()

    def _batch_size(self, n_train: int) -> int:
        return 128 if n_train > 256 else min(32, max(8, n_train // 4))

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
        return np.clip((x_raw - self._feat_mean) / self._feat_std, -10.0, 10.0)

    def _forward(self, x: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        p = self._params
        z1 = x @ p["w1"] + p["b1"]
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ p["w2"] + p["b2"]
        a2 = np.maximum(0.0, z2)
        logits = a2 @ p["w3"] + p["b3"]
        return logits, {"x": x, "z1": z1, "a1": a1, "z2": z2, "a2": a2}

    def _backward(self, grad_logits: np.ndarray, cache: dict[str, Any]) -> dict[str, np.ndarray]:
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
        return {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2, "w3": dw3, "b3": db3}

    def _fit_mlp_arrays(self, x_raw: np.ndarray, y_bins: np.ndarray, session_ids: Sequence[str]) -> None:
        if len(y_bins) == 0:
            return

        self._feat_mean = x_raw.mean(axis=0)
        std = x_raw.std(axis=0)
        self._feat_std = np.where(std >= 1e-3, std, 1.0)
        self._params = self._init_params()

        self._train(self._standardize_batch(x_raw), y_bins, session_ids)
        self._trained = True

    def _fit(self, turns: Sequence[LabeledTurn]) -> None:
        tool_records: list[tuple[TurnContext, int]] = []
        for labeled in turns:
            if has_tool(labeled.features):
                self._fallback.record_categories(labeled.features.categories, labeled.append_tokens)
                tool_records.append((labeled.features, labeled.append_tokens))

        if not tool_records:
            return
        tool_records = list(evenly_sampled(tool_records, MAX_TRAIN_ROWS))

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
        logits, _ = self._forward(x_norm)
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
            **self._params_state(),
            **nest_state("fallback.", self._fallback.state()),
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        feat_std = state_array(state, "feat_std", (DENSE_FEATURE_DIM,))
        if np.any(feat_std <= 0.0):
            raise ValueError("feat_std must be strictly positive")

        self._load_params(state)
        self._feat_mean = state_array(state, "feat_mean", (DENSE_FEATURE_DIM,))
        self._feat_std = feat_std
        self._trained = bool(state["trained"])
        self._from_offline = bool(state["from_offline"])
        self._fallback.load_state(unnest_state("fallback.", state))
        self._cold_x.clear()
        self._cold_y.clear()
        self._cold_sids.clear()


class TextEmbedMlpPredictor(_EncodedNet):
    """Hashed token-embedding bag with mean and max pooling and an MLP head.

    The network is Embedding(4096, 32) -> [mean; max] -> Linear(64, 48) -> Linear(48, 12).

    Args:
        min_history: Minimum tool turns before non-pretrained predictions activate.
        default_p_long: Default probability returned during cold start.
        seed: Random seed for initialization and batching.
        epochs: Maximum number of offline epochs.
        lr: AdamW learning rate of offline training.
        online_lr: AdamW learning rate of online updates.
        online_adapt: Whether live updates change the model.
    """

    name = "nn_text_embed_mlp"

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        seed: int = 17,
        epochs: int = 12,
        lr: float = 3e-3,
        online_lr: float = 1e-3,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(
            min_history,
            default_p_long,
            seed=seed,
            epochs=epochs,
            lr=lr,
            online_lr=online_lr,
            online_adapt=online_adapt,
        )

    def _init_params(self) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        params = {
            "E": rng.normal(0.0, 0.05, (TEXT_VOCAB, 32)),
            "W1": rng.normal(0.0, math.sqrt(2.0 / 64), (64, 48)),
            "b1": np.zeros(48, dtype=np.float64),
            "W2": rng.normal(0.0, math.sqrt(2.0 / 48), (48, NUM_LENGTH_BINS)),
            "b2": np.zeros(NUM_LENGTH_BINS, dtype=np.float64),
        }
        params["E"][0] = 0.0
        return params

    def _encode(self, turn: TurnContext) -> np.ndarray:
        return text_token_ids(turn)

    def _forward(self, x: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        mask = x != 0
        emb = self._params["E"][x]
        counts = np.maximum(1.0, mask.sum(axis=1, keepdims=True))
        mean_pool = (emb * mask[..., None]).sum(axis=1) / counts

        masked_emb = np.where(mask[..., None], emb, -1e9)
        max_idx = np.argmax(masked_emb, axis=1)
        has_tok = mask.any(axis=1, keepdims=True)
        max_pool = np.where(has_tok, masked_emb.max(axis=1), 0.0)

        h = np.concatenate([mean_pool, max_pool], axis=1)
        z1 = h @ self._params["W1"] + self._params["b1"]
        a1 = np.maximum(0.0, z1)
        logits = a1 @ self._params["W2"] + self._params["b2"]

        cache = {
            "ids": x,
            "mask": mask,
            "counts": counts,
            "max_idx": max_idx,
            "has_tok": has_tok[:, 0],
            "h": h,
            "z1": z1,
            "a1": a1,
        }
        return logits, cache

    def _backward(self, grad_logits: np.ndarray, cache: dict[str, Any]) -> dict[str, np.ndarray]:
        dW2 = cache["a1"].T @ grad_logits
        db2 = grad_logits.sum(axis=0)
        da1 = grad_logits @ self._params["W2"].T
        dz1 = da1 * (cache["z1"] > 0)

        dW1 = cache["h"].T @ dz1
        db1 = dz1.sum(axis=0)
        dh = dz1 @ self._params["W1"].T

        d_mean = dh[:, :32]
        d_max = dh[:, 32:]
        b_size, seq_len = cache["ids"].shape
        d_emb = np.zeros((b_size, seq_len, 32), dtype=np.float64)
        d_emb += (d_mean / cache["counts"])[:, None, :] * cache["mask"][..., None]

        valid_b = np.where(cache["has_tok"])[0]
        if len(valid_b) > 0:
            rows = valid_b[:, None]
            cols = cache["max_idx"][valid_b]
            feats = np.arange(32)[None, :]
            np.add.at(d_emb, (rows, cols, feats), d_max[valid_b])

        dE = np.zeros_like(self._params["E"])
        np.add.at(dE, cache["ids"], d_emb)
        dE[0] = 0.0
        return {"E": dE, "W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


class CharCnnPredictor(_EncodedNet):
    """Character-level 1D CNN with parallel kernel-3 and kernel-5 filters.

    The network is a 16-wide character embedding, two max-pooled convolutions of 20
    filters each, and a Linear(40, 32) -> Linear(32, 12) head.

    Args:
        min_history: Minimum tool turns before non-pretrained predictions activate.
        default_p_long: Default probability returned during cold start.
        seed: Random seed for initialization and batching.
        epochs: Maximum number of offline epochs.
        lr: AdamW learning rate of offline training.
        online_lr: AdamW learning rate of online updates.
        online_adapt: Whether live updates change the model.
    """

    name = "nn_char_cnn"

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        seed: int = 17,
        epochs: int = 12,
        lr: float = 3e-3,
        online_lr: float = 1e-3,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(
            min_history,
            default_p_long,
            seed=seed,
            epochs=epochs,
            lr=lr,
            online_lr=online_lr,
            online_adapt=online_adapt,
        )

    def _init_params(self) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        params = {
            "E": rng.normal(0.0, 0.05, (CHAR_VOCAB, 16)),
            "Wc3": rng.normal(0.0, math.sqrt(2.0 / (3 * 16)), (3 * 16, 20)),
            "bc3": np.zeros(20, dtype=np.float64),
            "Wc5": rng.normal(0.0, math.sqrt(2.0 / (5 * 16)), (5 * 16, 20)),
            "bc5": np.zeros(20, dtype=np.float64),
            "W1": rng.normal(0.0, math.sqrt(2.0 / 40), (40, 32)),
            "b1": np.zeros(32, dtype=np.float64),
            "W2": rng.normal(0.0, math.sqrt(2.0 / 32), (32, NUM_LENGTH_BINS)),
            "b2": np.zeros(NUM_LENGTH_BINS, dtype=np.float64),
        }
        params["E"][0] = 0.0
        return params

    def _encode(self, turn: TurnContext) -> np.ndarray:
        return char_ids(turn)

    @staticmethod
    def _conv_pool_forward(
        x_seq: np.ndarray, w_conv: np.ndarray, b_conv: np.ndarray, k: int
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Return the max-pooled ReLU convolution of window ``k`` and the values its backward pass needs."""
        win = np.lib.stride_tricks.sliding_window_view(x_seq, window_shape=k, axis=1)
        win_flat = np.transpose(win, (0, 1, 3, 2)).reshape(x_seq.shape[0], x_seq.shape[1] - k + 1, k * 16)
        pre = win_flat @ w_conv + b_conv
        act = np.maximum(0.0, pre)
        max_idx = np.argmax(act, axis=1)
        pooled = act.max(axis=1)
        return pooled, {"win_flat": win_flat, "pre": pre, "max_idx": max_idx, "k": k}

    @staticmethod
    def _conv_pool_backward(
        d_pool: np.ndarray, w_conv: np.ndarray, c_cache: dict[str, Any], seq_len: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the gradients of the embedded sequence, the filters and the bias."""
        win_flat = c_cache["win_flat"]
        pre = c_cache["pre"]
        k = c_cache["k"]
        b_size, out_len, channels = pre.shape

        d_act = np.zeros_like(pre)
        rows = np.arange(b_size)[:, None]
        chans = np.arange(channels)[None, :]
        np.add.at(d_act, (rows, c_cache["max_idx"], chans), d_pool)

        d_pre = d_act * (pre > 0)
        db = d_pre.sum(axis=(0, 1))
        dW = win_flat.reshape(-1, k * 16).T @ d_pre.reshape(-1, channels)

        d_win = (d_pre @ w_conv.T).reshape(b_size, out_len, k, 16)
        d_seq = np.zeros((b_size, seq_len, 16), dtype=np.float64)
        for offset in range(k):
            d_seq[:, offset : offset + out_len, :] += d_win[:, :, offset, :]
        return d_seq, dW, db

    def _forward(self, x: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        p = self._params
        x_seq = p["E"][x]
        p3, c3 = self._conv_pool_forward(x_seq, p["Wc3"], p["bc3"], 3)
        p5, c5 = self._conv_pool_forward(x_seq, p["Wc5"], p["bc5"], 5)
        feat = np.concatenate([p3, p5], axis=1)

        z1 = feat @ p["W1"] + p["b1"]
        a1 = np.maximum(0.0, z1)
        logits = a1 @ p["W2"] + p["b2"]
        return logits, {"ids": x, "c3": c3, "c5": c5, "feat": feat, "z1": z1, "a1": a1}

    def _backward(self, grad_logits: np.ndarray, cache: dict[str, Any]) -> dict[str, np.ndarray]:
        p = self._params
        dW2 = cache["a1"].T @ grad_logits
        db2 = grad_logits.sum(axis=0)
        da1 = grad_logits @ p["W2"].T
        dz1 = da1 * (cache["z1"] > 0)

        dW1 = cache["feat"].T @ dz1
        db1 = dz1.sum(axis=0)
        d_feat = dz1 @ p["W1"].T

        seq_len = cache["ids"].shape[1]
        d_seq3, dWc3, dbc3 = self._conv_pool_backward(d_feat[:, :20], p["Wc3"], cache["c3"], seq_len)
        d_seq5, dWc5, dbc5 = self._conv_pool_backward(d_feat[:, 20:], p["Wc5"], cache["c5"], seq_len)

        dE = np.zeros_like(p["E"])
        np.add.at(dE, cache["ids"], d_seq3 + d_seq5)
        dE[0] = 0.0
        return {
            "E": dE,
            "Wc3": dWc3,
            "bc3": dbc3,
            "Wc5": dWc5,
            "bc5": dbc5,
            "W1": dW1,
            "b1": db1,
            "W2": dW2,
            "b2": db2,
        }


_GRU_TOOL_EMBED = 16
_GRU_MAX_OFFLINE_SEQUENCES = 1500
_GRU_OFFLINE_SEQUENCE_LEN = 48
_GRU_ONLINE_SEQUENCE_LEN = 24
_GRU_ONLINE_SEQUENCES = 4
_GRU_BATCH = 64
_GRU_MAX_SESSIONS = 1024

_Step = tuple[int, np.ndarray, int]  # tool id, scaled numbers, length bin


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@dataclass
class _SessionState:
    """Recurrent state of one live session."""

    h: np.ndarray
    prev_len: int = 0
    prev_wait: float = 0.0
    steps: list[_Step] = field(default_factory=list)


class SessionGruPredictor(_OnlineSchedule):
    """Single-layer GRU that follows each session's tool and length trajectory.

    The network is a 16-wide tool embedding plus 6 numbers, a GRU of ``hidden_dim`` units,
    and a linear output over the 12 length bins. Each live session keeps its own hidden
    state, which a checkpoint does not store. Offline training runs truncated BPTT over
    session subsequences. Online, the schedule of ``_OnlineSchedule`` trains one epoch on
    the most recent session subsequences.

    Args:
        min_history: Minimum tool turns before non-pretrained predictions activate.
        default_p_long: Default probability returned during cold start.
        seed: Random seed for initialization and batching.
        hidden_dim: Number of GRU units.
        epochs: Number of offline epochs.
        lr: AdamW learning rate of offline training.
        online_lr: AdamW learning rate of online updates.
        online_adapt: Whether live updates change the model.
    """

    name = "nn_session_gru"
    family = "neural"

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        seed: int = 17,
        hidden_dim: int = 32,
        epochs: int = 15,
        lr: float = 4e-3,
        online_lr: float = 1e-3,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.seed = seed
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.online_lr = online_lr
        self._reset()

    def _init_params(self) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        h = self.hidden_dim
        x = _GRU_TOOL_EMBED + SESSION_NUM_DIM

        return {
            "E_tool": rng.normal(0.0, 0.1, (SESSION_TOOL_BUCKETS, _GRU_TOOL_EMBED)),
            "W_xz": rng.normal(0.0, math.sqrt(1.0 / x), (x, h)),
            "W_hz": rng.normal(0.0, math.sqrt(1.0 / h), (h, h)),
            "b_z": np.zeros(h, dtype=np.float64),
            "W_xr": rng.normal(0.0, math.sqrt(1.0 / x), (x, h)),
            "W_hr": rng.normal(0.0, math.sqrt(1.0 / h), (h, h)),
            "b_r": np.zeros(h, dtype=np.float64),
            "W_xn": rng.normal(0.0, math.sqrt(1.0 / x), (x, h)),
            "W_hn": rng.normal(0.0, math.sqrt(1.0 / h), (h, h)),
            "b_n": np.zeros(h, dtype=np.float64),
            "W_out": rng.normal(0.0, math.sqrt(2.0 / h), (h, NUM_LENGTH_BINS)),
            "b_out": np.zeros(NUM_LENGTH_BINS, dtype=np.float64),
        }

    def _reset(self) -> None:
        self._schedule_start = 0
        self._params = self._init_params()
        self._opt = Adam(self._params, lr=self.lr, weight_decay=_WEIGHT_DECAY)
        self._sessions: LruCache[_SessionState] = LruCache(_GRU_MAX_SESSIONS)
        self._recent: deque[list[_Step]] = deque(maxlen=16)

    def _cell_forward(
        self, x_t: np.ndarray, h_prev: np.ndarray
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Return the next hidden state and the values the backward pass needs."""
        p = self._params
        z = _sigmoid(x_t @ p["W_xz"] + h_prev @ p["W_hz"] + p["b_z"])
        r = _sigmoid(x_t @ p["W_xr"] + h_prev @ p["W_hr"] + p["b_r"])
        rh = r * h_prev
        n = np.tanh(x_t @ p["W_xn"] + rh @ p["W_hn"] + p["b_n"])
        h_new = (1.0 - z) * n + z * h_prev
        return h_new, (x_t, h_prev, z, r, n)

    def _sequence_loss_and_grads(
        self, tool_ids: np.ndarray, nums: np.ndarray, targets: np.ndarray, mask: np.ndarray
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Run a padded batch forward, then backpropagate through time.

        Args:
            tool_ids: Tool ids of shape ``(batch, steps)``.
            nums: Scaled numbers of shape ``(batch, steps, SESSION_NUM_DIM)``.
            targets: Length bins of shape ``(batch, steps)``.
            mask: One for real steps and zero for padding.

        Returns:
            The mean loss over real steps and the parameter gradients.
        """
        b_size, seq_len = tool_ids.shape
        p = self._params
        h = np.zeros((b_size, self.hidden_dim), dtype=np.float64)
        caches = []
        probs_seq = np.zeros((b_size, seq_len, NUM_LENGTH_BINS), dtype=np.float64)

        total_loss = 0.0
        total_mask = max(1.0, float(mask.sum()))
        for t in range(seq_len):
            x_t = np.concatenate([p["E_tool"][tool_ids[:, t]], nums[:, t]], axis=1)
            h_next, cell_cache = self._cell_forward(x_t, h)
            m_t = mask[:, t : t + 1]
            h = np.where(m_t > 0, h_next, h)
            caches.append(cell_cache)

            probs = softmax(h @ p["W_out"] + p["b_out"])
            probs_seq[:, t] = probs
            chosen = np.clip(probs[np.arange(b_size), targets[:, t]], 1e-12, 1.0)
            total_loss += float(-np.sum(np.log(chosen) * mask[:, t]))

        grads = {key: np.zeros_like(value) for key, value in p.items()}
        dh_next = np.zeros((b_size, self.hidden_dim), dtype=np.float64)
        for t in range(seq_len - 1, -1, -1):
            m_t = mask[:, t : t + 1]
            d_logits = probs_seq[:, t].copy()
            d_logits[np.arange(b_size), targets[:, t]] -= 1.0
            d_logits = (d_logits * m_t) / total_mask

            x_t, h_prev, z, r, n = caches[t]
            h_t = (1.0 - z) * n + z * h_prev
            grads["W_out"] += h_t.T @ d_logits
            grads["b_out"] += d_logits.sum(axis=0)
            dh = (d_logits @ p["W_out"].T + dh_next) * m_t

            dn = dh * (1.0 - z) * (1.0 - n * n)
            dz = dh * (h_prev - n) * z * (1.0 - z)
            drh = dn @ p["W_hn"].T
            dr = drh * h_prev * r * (1.0 - r)

            grads["W_xn"] += x_t.T @ dn
            grads["W_hn"] += (r * h_prev).T @ dn
            grads["b_n"] += dn.sum(axis=0)

            grads["W_xr"] += x_t.T @ dr
            grads["W_hr"] += h_prev.T @ dr
            grads["b_r"] += dr.sum(axis=0)

            grads["W_xz"] += x_t.T @ dz
            grads["W_hz"] += h_prev.T @ dz
            grads["b_z"] += dz.sum(axis=0)

            dx = dn @ p["W_xn"].T + dr @ p["W_xr"].T + dz @ p["W_xz"].T
            np.add.at(grads["E_tool"], tool_ids[:, t], dx[:, :_GRU_TOOL_EMBED])
            dh_next = dh * z + dz @ p["W_hz"].T + dr @ p["W_hr"].T + drh * r

        return total_loss / total_mask, grads

    def _train_on_sequences(self, sequences: list[list[_Step]], epochs: int, lr: float) -> None:
        rng = np.random.default_rng(self.seed)
        for _ in range(epochs):
            perm = rng.permutation(len(sequences))
            for start in range(0, len(perm), _GRU_BATCH):
                batch = [sequences[i] for i in perm[start : start + _GRU_BATCH]]

                max_t = max(len(seq) for seq in batch)
                tool_ids = np.zeros((len(batch), max_t), dtype=np.int64)
                nums = np.zeros((len(batch), max_t, SESSION_NUM_DIM), dtype=np.float64)
                targets = np.zeros((len(batch), max_t), dtype=np.int64)
                mask = np.zeros((len(batch), max_t), dtype=np.float64)

                for i, seq in enumerate(batch):
                    for t, (tool_id, num, target) in enumerate(seq):
                        tool_ids[i, t] = tool_id
                        nums[i, t] = num
                        targets[i, t] = target
                        mask[i, t] = 1.0

                _, grads = self._sequence_loss_and_grads(tool_ids, nums, targets, mask)
                self._opt.step(self._params, grads, lr=lr)

    @staticmethod
    def _session_sequences(turns: Sequence[LabeledTurn]) -> list[list[_Step]]:
        """Cut each session into runs of at most ``_GRU_OFFLINE_SEQUENCE_LEN`` tool steps.

        Non-tool turns add no step, but their append length and wait feed the next step.
        """
        by_session: dict[str, list[LabeledTurn]] = defaultdict(list)
        for labeled in turns:
            by_session[labeled.features.session_id].append(labeled)

        sequences: list[list[_Step]] = []
        for session_turns in by_session.values():
            prev_len, prev_wait = 0, 0.0
            steps: list[_Step] = []
            for labeled in session_turns:
                if has_tool(labeled.features):
                    tool_id, num = session_step_inputs(labeled.features, prev_len, prev_wait)
                    steps.append((tool_id, num, bin_index(labeled.append_tokens)))
                    if len(steps) >= _GRU_OFFLINE_SEQUENCE_LEN:
                        sequences.append(steps)
                        steps = []
                prev_len = int(labeled.append_tokens)
                prev_wait = float(labeled.wait_s or 0.0)
            if steps:
                sequences.append(steps)
        return sequences

    def _fit(self, turns: Sequence[LabeledTurn]) -> None:
        sequences = self._session_sequences(turns)[:_GRU_MAX_OFFLINE_SEQUENCES]
        if sequences:
            self._train_on_sequences(sequences, epochs=self.epochs, lr=self.lr)

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        state = self._sessions.get(turn.session_id)
        h_prev = state.h if state is not None else np.zeros((1, self.hidden_dim), dtype=np.float64)
        prev_len = state.prev_len if state is not None else 0
        prev_wait = state.prev_wait if state is not None else 0.0

        tool_id, num = session_step_inputs(turn, prev_len, prev_wait)
        x_t = np.concatenate([self._params["E_tool"][tool_id], num])[None, :]
        h_next, _ = self._cell_forward(x_t, h_prev)
        probs = softmax(h_next @ self._params["W_out"] + self._params["b_out"])[0]

        waits, source = self._waits.waits_for(turn.categories)
        return Estimate(cdf_tail_prob(probs, threshold_tokens), waits, source, self._n_seen)

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        state = self._sessions.touch(
            turn.session_id, lambda: _SessionState(np.zeros((1, self.hidden_dim), dtype=np.float64))
        )
        tool_id, num = session_step_inputs(turn, state.prev_len, state.prev_wait)
        x_t = np.concatenate([self._params["E_tool"][tool_id], num])[None, :]
        state.h, _ = self._cell_forward(x_t, state.h)
        state.steps = [*state.steps, (tool_id, num, bin_index(append_tokens))][-_GRU_ONLINE_SEQUENCE_LEN:]

        if self.online_lr > 0 and self._online_step_due():
            self._recent.append(list(state.steps))
            self._train_on_sequences(list(self._recent)[-_GRU_ONLINE_SEQUENCES:], epochs=1, lr=self.online_lr)

        state.prev_len = int(append_tokens)
        state.prev_wait = float(wait_s or 0.0)

    def _state(self) -> dict[str, Any]:
        return {key: value.copy() for key, value in self._params.items()}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        self._params = {key: state_array(state, key, value.shape) for key, value in self._params.items()}
        self._opt = Adam(self._params, lr=self.lr, weight_decay=_WEIGHT_DECAY)
        self._sessions.clear()
        self._recent.clear()
        self._restart_schedule()
