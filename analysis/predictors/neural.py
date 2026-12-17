"""Pure-NumPy neural network predictors (Family C).

Implements four compact, distinct neural architectures over the shared 12-bin
length distribution: a structured feature MLP, a hashed token-embedding MLP,
a character-level 1D CNN, and a per-session recurrent GRU.
"""

from __future__ import annotations

import math
import re
import zlib
from collections import OrderedDict, defaultdict, deque
from collections.abc import Sequence
from typing import Any

import numpy as np

from analysis.predictors.argument import classify_output_cap, improved_category_key
from analysis.predictors.base import (
    NUM_LENGTH_BINS,
    BasePredictor,
    LabeledTurn,
    TurnFeatures,
    bin_index,
    cdf_tail_prob,
    extract_primary_raw_text,
)
from proxy.predictor import Estimate

_ARG_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+|[|><&;]+")

_FEATURE_DIM = 48
_TEXT_VOCAB = 4096
_TEXT_MAX_LEN = 48
_CHAR_VOCAB = 96
_CHAR_MAX_LEN = 128
_GRU_TOOL_BUCKETS = 64
_GRU_NUM_DIM = 6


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


def _hash_idx(text: str, mod: int) -> int:
    """Hash the idx.

    Args:
        text: Text whose encode is read.
        mod: Mod as a number.

    Returns:
        The hash index.
    """
    return zlib.crc32(text.encode("utf-8")) % mod


def _softmax_batch(logits: np.ndarray) -> np.ndarray:
    """Compute the softmax batch.

    Args:
        logits: Numeric logits.

    Returns:
        The scaled value.
    """
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _cross_entropy_and_grad(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute the cross entropy and grad.

    Args:
        logits: Logits whose shape is read.
        targets: Numeric targets.

    Returns:
        The loss and the grad.
    """
    probs = _softmax_batch(logits)
    n = logits.shape[0]
    chosen = np.clip(probs[np.arange(n), targets], 1e-12, 1.0)
    loss = float(-np.mean(np.log(chosen)))

    grad = probs.copy()
    grad[np.arange(n), targets] -= 1.0
    grad /= float(n)
    return loss, grad


def _clip_grads(grads: dict[str, np.ndarray], max_norm: float = 5.0) -> None:
    """Compute the clip grads.

    Args:
        grads: Grads whose values is read.
        max_norm: Max norm as a number.
    """
    total_sq = sum(float(np.sum(g * g)) for g in grads.values())
    norm = math.sqrt(total_sq)
    if norm > max_norm:
        scale = max_norm / norm
        for key in grads:
            grads[key] *= scale


class _AdamW:
    """Minimal AdamW optimizer over named NumPy parameter arrays.

    Args:
        params: Numeric parameters.
        lr: Lr as a number.
        weight_decay: Weight decay as a number.
    """

    def __init__(self, params: dict[str, np.ndarray], lr: float = 3e-3, weight_decay: float = 1e-4) -> None:
        self.lr = lr
        self.weight_decay = weight_decay
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def reset_state(self, params: dict[str, np.ndarray]) -> None:
        """Store t, m, and v.

        Args:
            params: Numeric parameters.
        """
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(
        self,
        params: dict[str, np.ndarray],
        grads: dict[str, np.ndarray],
        lr_override: float | None = None,
    ) -> None:
        """Compute the step.

        Args:
            params: Numeric parameters.
            grads: Grads passed to clip grads.
            lr_override: Lr override as a number.
        """
        _clip_grads(grads)
        self.t += 1
        lr = self.lr if lr_override is None else lr_override
        b1, b2, eps = 0.9, 0.999, 1e-8
        b1_corr = 1.0 - b1**self.t
        b2_corr = 1.0 - b2**self.t

        for key, param in params.items():
            grad = grads[key]
            if self.weight_decay > 0 and param.ndim >= 2:
                param -= lr * self.weight_decay * param
            self.m[key] = b1 * self.m[key] + (1.0 - b1) * grad
            self.v[key] = b2 * self.v[key] + (1.0 - b2) * (grad * grad)
            m_hat = self.m[key] / b1_corr
            v_hat = self.v[key] / b2_corr

            param -= lr * m_hat / (np.sqrt(v_hat) + eps)


class _WaitTracker:
    """Shared empirical wait tracker for neural predictors."""

    def __init__(self) -> None:
        self.global_waits: deque[float] = deque(maxlen=512)
        self.cat_waits: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=512))

    def record(self, turn: TurnFeatures, wait_s: float | None) -> None:
        """Record.

        Args:
            turn: Turn whose categories is read.
            wait_s: Wait s passed to valid wait.
        """
        valid = _valid_wait(wait_s)
        if valid is None:
            return
        self.global_waits.append(valid)
        cats = [c for c in turn.categories if c is not None]
        if len(cats) == 1:
            self.cat_waits[cats[0]].append(valid)

    def waits_for(self, turn: TurnFeatures) -> tuple[float, ...]:
        """Compute the waits for.

        Args:
            turn: Turn whose categories is read.

        Returns:
            The waits for.
        """
        cats = [c for c in turn.categories if c is not None]
        if cats:
            c_waits = self.cat_waits.get(cats[0])
            if c_waits is not None and len(c_waits) >= 3:
                return tuple(c_waits)
        return tuple(self.global_waits)


def extract_dense_features(turn: TurnFeatures) -> np.ndarray:
    """Extract a fixed 48-dimensional cross-harness dense feature vector.

    Args:
        turn: Pre-return turn features.

    Returns:
        Float64 array of shape ``(48,)``.
    """
    vec = np.zeros(_FEATURE_DIM, dtype=np.float64)
    cats = [c for c in turn.categories if c is not None]
    for cat in cats:
        vec[_hash_idx(cat, 32)] += 1.0

    imp_key = improved_category_key(turn)
    if imp_key is not None:
        vec[_hash_idx(imp_key, 32)] += 0.5

    raw = extract_primary_raw_text(turn)
    lower = raw.lower()
    in_chars = sum(int(c.get("input_chars") or 0) for c in turn.tool_calls) or len(raw)
    cap = classify_output_cap(turn)

    vec[32] = math.log1p(max(0, in_chars)) / 8.0
    vec[33] = float("|" in lower)
    vec[34] = float(cap in ("cap_tiny", "cap_medium"))
    vec[35] = float(cap == "suppressed")
    vec[36] = float("<< " in lower or "<<" in lower)

    vec[37] = float(any(flag in lower for flag in (" -r", " -rn", " -nr", " -la", " -l ")))
    vec[38] = float(any(kw in lower for kw in ("test", "pytest", "unittest")))
    vec[39] = float(any(kw in lower for kw in ("cat ", "read", "view", "get_document", "search")))
    vec[40] = float(any(kw in lower for kw in ("sed -i", "edit", "write", "str_replace", "create", "commit")))

    vec[41] = math.log1p(len(lower.split())) / 5.0
    vec[42] = math.log1p(lower.count("&&") + lower.count(";")) / 3.0
    vec[43] = min(2.0, turn.turn_idx / 50.0)
    vec[44] = math.log1p(max(0, turn.prefix_tokens or 0)) / 12.0
    vec[45] = math.log1p(max(0, turn.assistant_tokens or 0)) / 8.0
    vec[46] = float(len(turn.tool_calls)) / 4.0
    vec[47] = float(bool(raw))

    return vec


def encode_text_ids(turn: TurnFeatures) -> np.ndarray:
    """Hash tool names, argument tokens, and char 4-grams into a fixed ID array.

    Args:
        turn: Turn whose categories is read.

    Returns:
        The ids.
    """
    ids = np.zeros(_TEXT_MAX_LEN, dtype=np.int64)
    tokens: list[str] = []
    for cat in turn.categories:
        if cat is not None:
            tokens.append(f"c:{cat}")

    raw = extract_primary_raw_text(turn).lower()[:240]
    for tok in _ARG_TOKEN_RE.findall(raw):
        tokens.append(f"w:{tok}")
        if tok.startswith("-"):
            tokens.append(f"f:{tok}")
    compact = re.sub(r"\s+", " ", raw)[:100]
    for i in range(max(0, len(compact) - 3)):
        tokens.append(f"g:{compact[i : i + 4]}")

    for pos, tok in enumerate(tokens[:_TEXT_MAX_LEN]):
        ids[pos] = 1 + _hash_idx(tok, _TEXT_VOCAB - 1)
    return ids


def encode_char_ids(turn: TurnFeatures) -> np.ndarray:
    """Encode printable ASCII characters of the tool call into ``0..95``.

    Args:
        turn: Turn passed to extract primary raw text.

    Returns:
        The ids.
    """
    ids = np.zeros(_CHAR_MAX_LEN, dtype=np.int64)
    raw = extract_primary_raw_text(turn)[:_CHAR_MAX_LEN]
    for pos, ch in enumerate(raw):
        code = ord(ch)
        if 32 <= code <= 126:
            ids[pos] = code - 31
        else:
            ids[pos] = 95

    return ids


def _train_val_session_indices(turns: Sequence[LabeledTurn]) -> tuple[np.ndarray, np.ndarray]:
    """Train the val session indices.

    Args:
        turns: Turns walked one t at a time.

    Returns:
        The index and the empty.
    """
    session_order: list[str] = []
    seen: set[str] = set()
    for t in turns:
        sid = t.features.session_id
        if sid not in seen:
            seen.add(sid)
            session_order.append(sid)

    if len(session_order) < 6:
        idx = np.arange(len(turns), dtype=np.int64)
        return idx, np.empty(0, dtype=np.int64)

    val_sids = {sid for i, sid in enumerate(session_order) if i % 7 == 0}
    train_idx = [i for i, t in enumerate(turns) if t.features.session_id not in val_sids]
    val_idx = [i for i, t in enumerate(turns) if t.features.session_id in val_sids]
    return np.asarray(train_idx, dtype=np.int64), np.asarray(val_idx, dtype=np.int64)


class _BatchNeuralBase(BasePredictor):
    """Shared offline early-stopped AdamW training and online buffer adaptation.

    Args:
        seed: Seed as a number.
        epochs: Epochs as a number.
        batch_size: Batch size as a number.
        online_lr: Online lr as a number.
    """

    family = "neural"

    def __init__(self, seed: int = 17, epochs: int = 12, batch_size: int = 128, online_lr: float = 1e-3) -> None:
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.online_lr = online_lr

        self.params: dict[str, np.ndarray] = {}
        self.opt: _AdamW | None = None
        self.waits = _WaitTracker()
        self.n_seen = 0
        self._online_buf: deque[tuple[TurnFeatures, int]] = deque(maxlen=64)

    def state_dict(self) -> dict[str, np.ndarray]:
        """Return a copy of all model parameters.

        Returns:
            The state dict.
        """
        return {k: v.copy() for k, v in self.params.items()}

    def load_state_dict(self, state: dict[str, np.ndarray], *, reset_waits: bool = False) -> None:
        """Load model parameters from a state dictionary.

        Args:
            state: Numeric state.
            reset_waits: When true, override the following value.

        Raises:
            ValueError: Incompatible parameter.
        """
        for key, arr in state.items():
            if key not in self.params or self.params[key].shape != arr.shape:
                raise ValueError(f"incompatible parameter {key}")

            self.params[key] = arr.astype(np.float64, copy=True)

        if self.opt is not None:
            self.opt.reset_state(self.params)

        self.n_seen = max(self.n_seen, 1)

        if reset_waits:
            self.waits = _WaitTracker()

    def _encode_turn(self, turn: TurnFeatures) -> np.ndarray:
        """Reject invalid encode turn.

        Args:
            turn: Turn used by this function.

        Returns:
            Nothing.

        Raises:
            NotImplementedError: Raised when this operation cannot continue.
        """
        raise NotImplementedError

    def _forward_batch(self, x_batch: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Reject invalid forward batch.

        Args:
            x_batch: Numeric x batch.

        Returns:
            Nothing.

        Raises:
            NotImplementedError: Raised when this operation cannot continue.
        """
        raise NotImplementedError

    def _backward_batch(self, grad_logits: np.ndarray, cache: dict[str, Any]) -> dict[str, np.ndarray]:
        """Reject invalid backward batch.

        Args:
            grad_logits: Numeric grad logits.
            cache: Cache used by this function.

        Returns:
            Nothing.

        Raises:
            NotImplementedError: Raised when this operation cannot continue.
        """
        raise NotImplementedError

    def batch_loss_and_grads(self, x_batch: np.ndarray, y_batch: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        """Compute cross-entropy loss and exact gradients for a mini-batch.

        Args:
            x_batch: X batch passed to forward batch.
            y_batch: Y batch passed to cross entropy and grad.

        Returns:
            The loss and the grads.
        """
        logits, cache = self._forward_batch(x_batch)
        loss, grad_logits = _cross_entropy_and_grad(logits, y_batch)
        grads = self._backward_batch(grad_logits, cache)
        return loss, grads

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Train offline using mini-batch AdamW with validation early stopping.

        Args:
            turns: Turns walked one t at a time.
        """
        tool_turns = [t for t in turns if any(c is not None for c in t.features.categories)]
        for t in turns:
            self.waits.record(t.features, t.wait_s)
        if not tool_turns:
            return

        if len(tool_turns) > 40_000:
            step = len(tool_turns) / 40_000.0
            tool_turns = [tool_turns[int(i * step)] for i in range(40_000)]

        x_all = np.stack([self._encode_turn(t.features) for t in tool_turns])
        y_all = np.array([bin_index(t.append_tokens) for t in tool_turns], dtype=np.int64)
        train_idx, val_idx = _train_val_session_indices(tool_turns)

        assert self.opt is not None
        rng = np.random.default_rng(self.seed)
        best_val = float("inf")
        best_state = self.state_dict()
        patience = 0

        for _ in range(self.epochs):
            perm = rng.permutation(train_idx)
            for start in range(0, len(perm), self.batch_size):
                batch = perm[start : start + self.batch_size]
                _, grads = self.batch_loss_and_grads(x_all[batch], y_all[batch])
                self.opt.step(self.params, grads)

            if len(val_idx) > 0:
                val_logits, _ = self._forward_batch(x_all[val_idx])

                val_loss, _ = _cross_entropy_and_grad(val_logits, y_all[val_idx])

                if val_loss < best_val - 1e-4:
                    best_val = val_loss

                    best_state = self.state_dict()

                    patience = 0
                else:
                    patience += 1

                    if patience >= 3:
                        break
            else:
                best_state = self.state_dict()

        self.load_state_dict(best_state, reset_waits=False)
        self.n_seen += len(tool_turns)

    def predict(self, turn: TurnFeatures, threshold_tokens: float) -> Estimate:
        """Predict tail probability without modifying weights or replay buffers.

        Args:
            turn: Turn whose categories is read.
            threshold_tokens: Threshold tokens passed to cdf tail prob.

        Returns:
            The Estimate.
        """
        if self.n_seen == 0 or not any(c is not None for c in turn.categories):
            return Estimate(0.0, (), "default", self.n_seen)

        x = self._encode_turn(turn)[None, ...]
        logits, _ = self._forward_batch(x)
        probs = _softmax_batch(logits)[0]
        p_long = cdf_tail_prob(probs, threshold_tokens)
        return Estimate(p_long, self.waits.waits_for(turn), "category", self.n_seen)

    def update(self, turn: TurnFeatures, append_tokens: int, wait_s: float | None) -> None:
        """Record wait and perform periodic mini-batch online AdamW updates.

        Args:
            turn: Turn whose categories is read.
            append_tokens: Append tokens as a number.
            wait_s: Wait s passed to record.
        """
        self.waits.record(turn, wait_s)
        if not any(c is not None for c in turn.categories):
            return

        self._online_buf.append((turn, int(append_tokens)))
        self.n_seen += 1
        if self.online_lr <= 0 or self.opt is None:
            return

        if len(self._online_buf) < 8 or not (self.n_seen in (8, 16, 24) or self.n_seen % 32 == 0):
            return
        recent = list(self._online_buf)[-32:]
        x_b = np.stack([self._encode_turn(item[0]) for item in recent])
        y_b = np.array([bin_index(item[1]) for item in recent], dtype=np.int64)
        _, grads = self.batch_loss_and_grads(x_b, y_b)
        self.opt.step(self.params, grads, lr_override=self.online_lr)


class FeatureMlpPredictor(_BatchNeuralBase):
    """Two-hidden-layer MLP over 48 cross-harness structured features.

    Initialize a 48 -> 64 -> 32 -> 12 ReLU MLP.

    Args:
        seed: Seed passed to initial.
        epochs: Epochs passed to initial.
        lr: Lr passed to Adam W.
        online_lr: Online lr passed to initial.
    """

    name = "nn_feature_mlp"
    supports_args = True

    def __init__(self, seed: int = 17, epochs: int = 14, lr: float = 3e-3, online_lr: float = 1e-3) -> None:
        super().__init__(seed=seed, epochs=epochs, online_lr=online_lr)
        rng = np.random.default_rng(seed)

        self.params = {
            "W1": rng.normal(0.0, math.sqrt(2.0 / _FEATURE_DIM), (_FEATURE_DIM, 64)),
            "b1": np.zeros(64, dtype=np.float64),
            "W2": rng.normal(0.0, math.sqrt(2.0 / 64), (64, 32)),
            "b2": np.zeros(32, dtype=np.float64),
            "W3": rng.normal(0.0, math.sqrt(2.0 / 32), (32, NUM_LENGTH_BINS)),
            "b3": np.zeros(NUM_LENGTH_BINS, dtype=np.float64),
        }

        self.opt = _AdamW(self.params, lr=lr, weight_decay=1e-4)

    def _encode_turn(self, turn: TurnFeatures) -> np.ndarray:
        """Encode the turn.

        Args:
            turn: Turn passed to extract dense features.

        Returns:
            The extract dense features.
        """
        return extract_dense_features(turn)

    def _forward_batch(self, x_batch: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Compute the forward batch.

        Args:
            x_batch: Numeric x batch.

        Returns:
            The logits and x, z1, a1, z2, and a2.
        """
        z1 = x_batch @ self.params["W1"] + self.params["b1"]
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.params["W2"] + self.params["b2"]
        a2 = np.maximum(0.0, z2)
        logits = a2 @ self.params["W3"] + self.params["b3"]
        return logits, {"x": x_batch, "z1": z1, "a1": a1, "z2": z2, "a2": a2}

    def _backward_batch(self, grad_logits: np.ndarray, cache: dict[str, Any]) -> dict[str, np.ndarray]:
        """Compute the backward batch.

        Args:
            grad_logits: Grad logits whose sum is read.
            cache: Cache used by this function.

        Returns:
            W1, b1, W2, b2, W3, and b3.
        """
        dW3 = cache["a2"].T @ grad_logits
        db3 = grad_logits.sum(axis=0)
        da2 = grad_logits @ self.params["W3"].T
        dz2 = da2 * (cache["z2"] > 0)

        dW2 = cache["a1"].T @ dz2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ self.params["W2"].T
        dz1 = da1 * (cache["z1"] > 0)

        dW1 = cache["x"].T @ dz1
        db1 = dz1.sum(axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}


class TextEmbedMlpPredictor(_BatchNeuralBase):
    """Hashed token-embedding bag with mean/max pooling and an MLP head.

    Initialize an Embedding(4096, 32) -> [Mean;Max] -> Linear(64, 48) -> Linear(48, 12) net.

    Args:
        seed: Seed passed to initial.
        epochs: Epochs passed to initial.
        lr: Lr passed to Adam W.
        online_lr: Online lr passed to initial.
    """

    name = "nn_text_embed_mlp"
    supports_args = True

    def __init__(self, seed: int = 17, epochs: int = 12, lr: float = 3e-3, online_lr: float = 1e-3) -> None:
        super().__init__(seed=seed, epochs=epochs, online_lr=online_lr)
        rng = np.random.default_rng(seed)

        self.params = {
            "E": rng.normal(0.0, 0.05, (_TEXT_VOCAB, 32)),
            "W1": rng.normal(0.0, math.sqrt(2.0 / 64), (64, 48)),
            "b1": np.zeros(48, dtype=np.float64),
            "W2": rng.normal(0.0, math.sqrt(2.0 / 48), (48, NUM_LENGTH_BINS)),
            "b2": np.zeros(NUM_LENGTH_BINS, dtype=np.float64),
        }

        self.params["E"][0] = 0.0
        self.opt = _AdamW(self.params, lr=lr, weight_decay=1e-4)

    def _encode_turn(self, turn: TurnFeatures) -> np.ndarray:
        """Encode the turn.

        Args:
            turn: Turn passed to encode text ids.

        Returns:
            The encode text ids.
        """
        return encode_text_ids(turn)

    def _forward_batch(self, x_batch: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Compute the forward batch.

        Args:
            x_batch: Numeric x batch.

        Returns:
            The forward batch.
        """
        mask = x_batch != 0
        emb = self.params["E"][x_batch]
        counts = np.maximum(1.0, mask.sum(axis=1, keepdims=True))
        mean_pool = (emb * mask[..., None]).sum(axis=1) / counts

        masked_emb = np.where(mask[..., None], emb, -1e9)
        max_idx = np.argmax(masked_emb, axis=1)
        has_tok = mask.any(axis=1, keepdims=True)
        max_pool = np.where(has_tok, masked_emb.max(axis=1), 0.0)

        h = np.concatenate([mean_pool, max_pool], axis=1)
        z1 = h @ self.params["W1"] + self.params["b1"]
        a1 = np.maximum(0.0, z1)
        logits = a1 @ self.params["W2"] + self.params["b2"]

        cache = {
            "ids": x_batch,
            "mask": mask,
            "counts": counts,
            "max_idx": max_idx,
            "has_tok": has_tok[:, 0],
            "h": h,
            "z1": z1,
            "a1": a1,
        }

        return logits, cache

    def _backward_batch(self, grad_logits: np.ndarray, cache: dict[str, Any]) -> dict[str, np.ndarray]:
        """Compute the backward batch.

        Args:
            grad_logits: Grad logits whose sum is read.
            cache: Cache used by this function.

        Returns:
            E, W1, b1, W2, and b2.
        """
        dW2 = cache["a1"].T @ grad_logits
        db2 = grad_logits.sum(axis=0)
        da1 = grad_logits @ self.params["W2"].T
        dz1 = da1 * (cache["z1"] > 0)

        dW1 = cache["h"].T @ dz1
        db1 = dz1.sum(axis=0)
        dh = dz1 @ self.params["W1"].T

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

        dE = np.zeros_like(self.params["E"])
        np.add.at(dE, cache["ids"], d_emb)
        dE[0] = 0.0
        return {"E": dE, "W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


class CharCnnPredictor(_BatchNeuralBase):
    """Character-level 1D CNN with parallel kernel-3 and kernel-5 filters.

    Initialize char embedding (96x16), k=3/k=5 1D convolutions, and MLP head.

    Args:
        seed: Seed passed to initial.
        epochs: Epochs passed to initial.
        lr: Lr passed to Adam W.
        online_lr: Online lr passed to initial.
    """

    name = "nn_char_cnn"
    supports_args = True

    def __init__(self, seed: int = 17, epochs: int = 12, lr: float = 3e-3, online_lr: float = 1e-3) -> None:
        super().__init__(seed=seed, epochs=epochs, online_lr=online_lr)
        rng = np.random.default_rng(seed)

        self.params = {
            "E": rng.normal(0.0, 0.05, (_CHAR_VOCAB, 16)),
            "Wc3": rng.normal(0.0, math.sqrt(2.0 / (3 * 16)), (3 * 16, 20)),
            "bc3": np.zeros(20, dtype=np.float64),
            "Wc5": rng.normal(0.0, math.sqrt(2.0 / (5 * 16)), (5 * 16, 20)),
            "bc5": np.zeros(20, dtype=np.float64),
            "W1": rng.normal(0.0, math.sqrt(2.0 / 40), (40, 32)),
            "b1": np.zeros(32, dtype=np.float64),
        }

        self.params.update(
            {
                "W2": rng.normal(0.0, math.sqrt(2.0 / 32), (32, NUM_LENGTH_BINS)),
                "b2": np.zeros(NUM_LENGTH_BINS, dtype=np.float64),
            }
        )

        self.params["E"][0] = 0.0
        self.opt = _AdamW(self.params, lr=lr, weight_decay=1e-4)

    def _encode_turn(self, turn: TurnFeatures) -> np.ndarray:
        """Encode the turn.

        Args:
            turn: Turn passed to encode char ids.

        Returns:
            The encode char ids.
        """
        return encode_char_ids(turn)

    def _conv_pool_forward(
        self, x_seq: np.ndarray, w_conv: np.ndarray, b_conv: np.ndarray, k: int
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Compute the conv pool forward.

        Args:
            x_seq: X sequence whose shape is read.
            w_conv: Numeric w conv.
            b_conv: Numeric b conv.
            k: K passed to sliding window view.

        Returns:
            The pooled and win flat, pre, max idx, and k.
        """
        win = np.lib.stride_tricks.sliding_window_view(x_seq, window_shape=k, axis=1)
        win_flat = np.transpose(win, (0, 1, 3, 2)).reshape(x_seq.shape[0], x_seq.shape[1] - k + 1, k * 16)
        pre = win_flat @ w_conv + b_conv
        act = np.maximum(0.0, pre)
        max_idx = np.argmax(act, axis=1)
        pooled = act.max(axis=1)
        return pooled, {"win_flat": win_flat, "pre": pre, "max_idx": max_idx, "k": k}

    def _conv_pool_backward(
        self, d_pool: np.ndarray, w_conv: np.ndarray, c_cache: dict[str, Any], seq_len: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute the conv pool backward.

        Args:
            d_pool: D pool passed to at.
            w_conv: W conv whose T is read.
            c_cache: C cache used by this function.
            seq_len: Sequence len as a number.

        Returns:
            The d sequence, the d W, and the db.
        """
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

    def _forward_batch(self, x_batch: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Compute the forward batch.

        Args:
            x_batch: Numeric x batch.

        Returns:
            The logits and ids, c3, c5, feat, z1, and a1.
        """
        x_seq = self.params["E"][x_batch]
        p3, c3 = self._conv_pool_forward(x_seq, self.params["Wc3"], self.params["bc3"], 3)
        p5, c5 = self._conv_pool_forward(x_seq, self.params["Wc5"], self.params["bc5"], 5)
        feat = np.concatenate([p3, p5], axis=1)

        z1 = feat @ self.params["W1"] + self.params["b1"]
        a1 = np.maximum(0.0, z1)
        logits = a1 @ self.params["W2"] + self.params["b2"]
        return logits, {"ids": x_batch, "c3": c3, "c5": c5, "feat": feat, "z1": z1, "a1": a1}

    def _backward_batch(self, grad_logits: np.ndarray, cache: dict[str, Any]) -> dict[str, np.ndarray]:
        """Compute the backward batch.

        Args:
            grad_logits: Grad logits whose sum is read.
            cache: Cache used by this function.

        Returns:
            E, Wc3, bc3, Wc5, bc5, W1, b1, and W2, and other fields.
        """
        dW2 = cache["a1"].T @ grad_logits
        db2 = grad_logits.sum(axis=0)
        da1 = grad_logits @ self.params["W2"].T
        dz1 = da1 * (cache["z1"] > 0)

        dW1 = cache["feat"].T @ dz1
        db1 = dz1.sum(axis=0)
        d_feat = dz1 @ self.params["W1"].T

        seq_len = cache["ids"].shape[1]
        d_seq3, dWc3, dbc3 = self._conv_pool_backward(d_feat[:, :20], self.params["Wc3"], cache["c3"], seq_len)
        d_seq5, dWc5, dbc5 = self._conv_pool_backward(d_feat[:, 20:], self.params["Wc5"], cache["c5"], seq_len)

        dE = np.zeros_like(self.params["E"])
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


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Compute the sigmoid.

    Args:
        x: X passed to clip.

    Returns:
        The scaled value.
    """
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class SessionGruPredictor(BasePredictor):
    """Single-layer recurrent GRU tracking session tool and length trajectories.

    Initialize the 1-layer GRU (22 -> 32 -> 12) and session state cache.

    Args:
        seed: Seed passed to default rng.
        hidden_dim: Hidden dim as a number.
        epochs: Epochs as a number.
        lr: Lr passed to Adam W.
        online_lr: Online lr as a number.
    """

    name = "nn_session_gru"
    family = "neural"

    def __init__(
        self,
        seed: int = 17,
        hidden_dim: int = 32,
        epochs: int = 15,
        lr: float = 4e-3,
        online_lr: float = 1e-3,
    ) -> None:
        self.seed = seed
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.online_lr = online_lr
        self.in_dim = 16 + _GRU_NUM_DIM
        rng = np.random.default_rng(seed)

        h = hidden_dim
        x = self.in_dim

        self.params = {
            "E_tool": rng.normal(0.0, 0.1, (_GRU_TOOL_BUCKETS, 16)),
            "W_xz": rng.normal(0.0, math.sqrt(1.0 / x), (x, h)),
            "W_hz": rng.normal(0.0, math.sqrt(1.0 / h), (h, h)),
            "b_z": np.zeros(h, dtype=np.float64),
            "W_xr": rng.normal(0.0, math.sqrt(1.0 / x), (x, h)),
            "W_hr": rng.normal(0.0, math.sqrt(1.0 / h), (h, h)),
            "b_r": np.zeros(h, dtype=np.float64),
        }

        self.params.update(
            {
                "W_xn": rng.normal(0.0, math.sqrt(1.0 / x), (x, h)),
                "W_hn": rng.normal(0.0, math.sqrt(1.0 / h), (h, h)),
                "b_n": np.zeros(h, dtype=np.float64),
                "W_out": rng.normal(0.0, math.sqrt(2.0 / h), (h, NUM_LENGTH_BINS)),
                "b_out": np.zeros(NUM_LENGTH_BINS, dtype=np.float64),
            }
        )

        self.opt = _AdamW(self.params, lr=lr, weight_decay=1e-4)
        self.waits = _WaitTracker()
        self.n_seen = 0
        self._sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._online_seq_buf: deque[list[tuple[int, np.ndarray, int]]] = deque(maxlen=16)

    def _step_inputs(self, turn: TurnFeatures, prev_append: int, prev_wait: float) -> tuple[int, np.ndarray]:
        """Compute the step inputs.

        Args:
            turn: Turn whose categories is read.
            prev_append: Previous append as a number.
            prev_wait: Previous wait as a number.

        Returns:
            The tool identifier and the number.
        """
        cats = [c for c in turn.categories if c is not None]
        tool_id = _hash_idx(cats[0], _GRU_TOOL_BUCKETS) if cats else 0

        num = np.array(
            [
                math.log1p(max(0, prev_append)) / 10.0,
                float(prev_append >= 1024),
                math.log1p(max(0.0, prev_wait)) / 4.0,
                math.log1p(max(0, turn.prefix_tokens or 0)) / 12.0,
                math.log1p(max(0, turn.assistant_tokens or 0)) / 8.0,
                min(2.0, turn.turn_idx / 50.0),
            ],
            dtype=np.float64,
        )

        return tool_id, num

    def _gru_cell_forward(
        self, x_t: np.ndarray, h_prev: np.ndarray
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Compute the gru cell forward.

        Args:
            x_t: Numeric x t.
            h_prev: Numeric h previous.

        Returns:
            The h new and the x t, the h previous, the z, and the r.
        """
        p = self.params
        z = _sigmoid(x_t @ p["W_xz"] + h_prev @ p["W_hz"] + p["b_z"])
        r = _sigmoid(x_t @ p["W_xr"] + h_prev @ p["W_hr"] + p["b_r"])
        rh = r * h_prev
        n = np.tanh(x_t @ p["W_xn"] + rh @ p["W_hn"] + p["b_n"])
        h_new = (1.0 - z) * n + z * h_prev
        return h_new, (x_t, h_prev, z, r, n)

    def sequence_loss_and_grads(
        self,
        tool_ids: np.ndarray,
        nums: np.ndarray,
        targets: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Run padded sequence forward and BPTT backward passes.

        Args:
            tool_ids: Tool ids whose shape is read.
            nums: Numeric nums.
            targets: Numeric targets.
            mask: Mask whose sum is read.

        Returns:
            The scaled value and the grads.
        """
        b_size, seq_len = tool_ids.shape
        p = self.params
        h = np.zeros((b_size, self.hidden_dim), dtype=np.float64)
        caches: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        logits_seq = np.zeros((b_size, seq_len, NUM_LENGTH_BINS), dtype=np.float64)
        probs_seq = np.zeros((b_size, seq_len, NUM_LENGTH_BINS), dtype=np.float64)

        total_loss = 0.0
        total_mask = max(1.0, float(mask.sum()))
        for t in range(seq_len):
            x_t = np.concatenate([p["E_tool"][tool_ids[:, t]], nums[:, t]], axis=1)
            h_next, cell_cache = self._gru_cell_forward(x_t, h)
            m_t = mask[:, t : t + 1]
            h = np.where(m_t > 0, h_next, h)
            caches.append(cell_cache)

            logits = h @ p["W_out"] + p["b_out"]
            probs = _softmax_batch(logits)
            logits_seq[:, t] = logits
            probs_seq[:, t] = probs
            chosen = np.clip(probs[np.arange(b_size), targets[:, t]], 1e-12, 1.0)
            total_loss += float(-np.sum(np.log(chosen) * mask[:, t]))

        grads = {k: np.zeros_like(v) for k, v in p.items()}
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
            np.add.at(grads["E_tool"], tool_ids[:, t], dx[:, :16])
            dh_next = dh * z + dz @ p["W_hz"].T + dr @ p["W_hr"].T + drh * r

        return total_loss / total_mask, grads

    def _build_session_sequences(self, turns: Sequence[LabeledTurn]) -> list[list[tuple[int, np.ndarray, int]]]:
        """Build the session sequences.

        Args:
            turns: Turns walked one t at a time.

        Returns:
            The sequences.
        """
        by_sid: dict[str, list[LabeledTurn]] = defaultdict(list)
        for t in turns:
            by_sid[t.features.session_id].append(t)

        sequences: list[list[tuple[int, np.ndarray, int]]] = []
        for sess_turns in by_sid.values():
            prev_len = 0
            prev_wait = 0.0
            seq: list[tuple[int, np.ndarray, int]] = []
            for t in sess_turns:
                if any(c is not None for c in t.features.categories):
                    tid, num = self._step_inputs(t.features, prev_len, prev_wait)

                    seq.append((tid, num, bin_index(t.append_tokens)))
                    if len(seq) >= 48:
                        sequences.append(seq)
                        seq = []
                prev_len = int(t.append_tokens)
                prev_wait = float(t.wait_s or 0.0)
            if seq:
                sequences.append(seq)

        return sequences

    def _train_on_sequences(self, seqs: list[list[tuple[int, np.ndarray, int]]], epochs: int, lr: float) -> None:
        """Train the on sequences.

        Args:
            seqs: Numeric seqs.
            epochs: Epochs as a number.
            lr: Lr passed to step.
        """
        if not seqs:
            return
        rng = np.random.default_rng(self.seed)
        batch_size = 64
        for _ in range(epochs):
            perm = rng.permutation(len(seqs))
            for start in range(0, len(perm), batch_size):
                batch_seqs = [seqs[i] for i in perm[start : start + batch_size]]

                max_t = max(len(s) for s in batch_seqs)
                b_size = len(batch_seqs)
                tool_ids = np.zeros((b_size, max_t), dtype=np.int64)
                nums = np.zeros((b_size, max_t, _GRU_NUM_DIM), dtype=np.float64)
                targets = np.zeros((b_size, max_t), dtype=np.int64)
                mask = np.zeros((b_size, max_t), dtype=np.float64)

                for i, seq in enumerate(batch_seqs):
                    for t, (tid, num, tgt) in enumerate(seq):
                        tool_ids[i, t] = tid
                        nums[i, t] = num
                        targets[i, t] = tgt
                        mask[i, t] = 1.0

                _, grads = self.sequence_loss_and_grads(tool_ids, nums, targets, mask)
                self.opt.step(self.params, grads, lr_override=lr)

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Train the GRU over session subsequences with truncated BPTT.

        Args:
            turns: Turns walked one t at a time.
        """
        for t in turns:
            self.waits.record(t.features, t.wait_s)
        seqs = self._build_session_sequences(turns)
        if not seqs:
            return
        if len(seqs) > 1500:
            seqs = seqs[:1500]
        self._train_on_sequences(seqs, epochs=self.epochs, lr=self.opt.lr)

        self.n_seen += sum(len(s) for s in seqs)

    def _session_state(self, session_id: str) -> dict[str, Any]:
        """Compute the session state.

        Args:
            session_id: Session identifier passed to move to end.

        Returns:
            The state.
        """
        state = self._sessions.get(session_id)
        if state is None:
            state = {
                "h": np.zeros((1, self.hidden_dim), dtype=np.float64),
                "prev_len": 0,
                "prev_wait": 0.0,
                "seq": [],
            }

            self._sessions[session_id] = state
            while len(self._sessions) > 1024:
                self._sessions.popitem(last=False)
        else:
            self._sessions.move_to_end(session_id)
        return state

    def predict(self, turn: TurnFeatures, threshold_tokens: float) -> Estimate:
        """Compute one GRU step from current session hidden state without mutating it.

        Args:
            turn: Turn whose categories is read.
            threshold_tokens: Threshold tokens passed to cdf tail prob.

        Returns:
            The Estimate.
        """
        if self.n_seen == 0 or not any(c is not None for c in turn.categories):
            return Estimate(0.0, (), "default", self.n_seen)

        state = self._sessions.get(turn.session_id)
        h_prev = state["h"] if state is not None else np.zeros((1, self.hidden_dim), dtype=np.float64)
        prev_len = state["prev_len"] if state is not None else 0
        prev_wait = state["prev_wait"] if state is not None else 0.0

        tid, num = self._step_inputs(turn, prev_len, prev_wait)
        x_t = np.concatenate([self.params["E_tool"][tid], num])[None, :]
        h_next, _ = self._gru_cell_forward(x_t, h_prev)
        logits = h_next @ self.params["W_out"] + self.params["b_out"]
        probs = _softmax_batch(logits)[0]
        p_long = cdf_tail_prob(probs, threshold_tokens)
        return Estimate(p_long, self.waits.waits_for(turn), "category", self.n_seen)

    def update(self, turn: TurnFeatures, append_tokens: int, wait_s: float | None) -> None:
        """Advance the session hidden state and periodically run online sequence BPTT.

        Args:
            turn: Turn whose session identifier is read.
            append_tokens: Append tokens passed to bin index.
            wait_s: Wait s passed to record.
        """
        self.waits.record(turn, wait_s)
        state = self._session_state(turn.session_id)
        prev_len = state["prev_len"]
        prev_wait = state["prev_wait"]

        if any(c is not None for c in turn.categories):
            tid, num = self._step_inputs(turn, prev_len, prev_wait)
            x_t = np.concatenate([self.params["E_tool"][tid], num])[None, :]
            h_next, _ = self._gru_cell_forward(x_t, state["h"])
            state["h"] = h_next
            state["seq"].append((tid, num, bin_index(append_tokens)))
            if len(state["seq"]) > 24:
                state["seq"] = state["seq"][-24:]

            self.n_seen += 1
            if self.online_lr > 0 and (self.n_seen in (8, 16, 24) or self.n_seen % 32 == 0):
                self._online_seq_buf.append(list(state["seq"]))
                self._train_on_sequences(list(self._online_seq_buf)[-4:], epochs=1, lr=self.online_lr)

        state["prev_len"] = int(append_tokens)
        state["prev_wait"] = float(wait_s or 0.0)
