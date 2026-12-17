"""Pure-NumPy classical machine learning predictors for the proxy."""

from __future__ import annotations

import bisect
import math
import re
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from proxy.predictor import Estimate, TurnContext
from proxy.predictors.base import (
    NUM_LENGTH_BINS,
    LabeledTurn,
    ProxyPredictor,
    bin_index,
    cdf_tail_prob,
    extract_primary_raw_text,
    load_npz_checkpoint,
    save_npz_checkpoint,
    validate_offline_turn,
)
from proxy.predictors.neural import (
    DENSE_FEATURE_DIM,
    _classify_output_cap,
    _EmpiricalBinPrior,
    _improved_category_key,
    _validate_turn_input,
    extract_dense_features,
    hash_idx,
)

__all__ = [
    "NUM_CLASSICAL_FEATURES",
    "GbdtResidualPredictor",
    "KnnTfidfPredictor",
    "NaiveBayesArgPredictor",
    "PrequentialFeatureTracker",
]

NUM_CLASSICAL_FEATURES = 54
_MAX_TRAIN_ROWS = 25_000
_MAX_CALIB_RESIDUALS = 2048
_COLD_MILESTONES = (256, 1024)
_WAIT_WINDOW = 512

_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+|[|><&;]+")
_SUBWORD_RE = re.compile(r"[a-z0-9]+")
_WS_RE = re.compile(r"\s+")


def has_tool(turn: TurnContext) -> bool:
    """Report whether the turn has at least one tool category.

    Args:
        turn: Pre-return turn context.

    Returns:
        ``True`` if any category is not ``None``.
    """
    return any(cat is not None for cat in turn.categories)


def _category_key(turn: TurnContext) -> str | None:
    """Category key.

    Args:
        turn: Turn being updated, if any.

    Returns:
        Result of category key.
    """
    key = _improved_category_key(turn)
    if key is not None:
        return key
    return next((cat for cat in turn.categories if cat is not None), None)


def _arg_tokens(turn: TurnContext, *, include_char4: bool, include_bigrams: bool) -> list[str]:
    """Arg tokens.

    Args:
        turn: Turn being updated, if any.
        include_char4: Include char4.
        include_bigrams: Include bigrams.

    Returns:
        Result of arg tokens.
    """
    tokens = [f"cat:{cat}" for cat in turn.categories if cat is not None]
    imp = _improved_category_key(turn)
    if imp is not None:
        tokens.append(f"imp:{imp}")
    tokens.append(f"cap:{_classify_output_cap(turn)}")

    raw = extract_primary_raw_text(turn)[:300].lower()
    words = _TOKEN_RE.findall(raw)
    for word in words:
        tokens.append(f"tok:{word}")
        if word.startswith("-"):
            tokens.append(f"flag:{word}")
        if "." in word and len(word) < 32:
            ext = word.rsplit(".", 1)[-1]

            if ext.isalnum():
                tokens.append(f"ext:{ext}")
        if include_bigrams and ("/" in word or "_" in word):
            tokens.extend(f"sub:{part}" for part in _SUBWORD_RE.findall(word) if len(part) >= 2)

    if include_bigrams:
        tokens.extend(f"bg:{words[idx]}_{words[idx + 1]}" for idx in range(len(words) - 1))

    if include_char4:
        compact = _WS_RE.sub(" ", raw)[:160]
        tokens.extend(f"c4:{compact[idx : idx + 4]}" for idx in range(max(0, len(compact) - 3)))

    in_chars = sum(max(0, int(call.get("input_chars") or 0)) for call in turn.tool_calls)
    tokens.append(f"lenb:{int(math.log1p(in_chars))}")
    return tokens


class PrequentialFeatureTracker:
    """Extract 54 causal features combining dense turn features and session/category priors.

    Initialize bounded session and category prequential statistics.

    Args:
        max_sessions: Maximum number of sessions retained in LRU order.
        session_decay: Exponential decay factor for within-session statistics.
        cat_decay: Exponential decay factor for per-category statistics.
        max_categories: Maximum number of tracked category entries.
    """

    def __init__(
        self,
        max_sessions: int = 2048,
        session_decay: float = 0.65,
        cat_decay: float = 0.90,
        max_categories: int = 4096,
    ) -> None:
        self.max_sessions = max_sessions
        self.session_decay = session_decay
        self.cat_decay = cat_decay
        self.max_categories = max_categories

        self._global_count = 0
        self._global_log_sum = 0.0
        self._global_long_count = 0
        self._sessions: OrderedDict[str, list[float]] = OrderedDict()
        self._categories: OrderedDict[str, list[float]] = OrderedDict()

    def clear(self) -> None:
        """Reset all global, category, and session statistics."""
        self._global_count = 0
        self._global_log_sum = 0.0
        self._global_long_count = 0
        self._sessions.clear()
        self._categories.clear()

    def reset_sessions(self) -> None:
        """Clear ephemeral per-session history while preserving category priors."""
        self._sessions.clear()

    def extract(self, turn: TurnContext) -> np.ndarray:
        """Build the 54-dimensional feature vector without mutating internal state.

        Args:
            turn: Pre-return turn context.

        Returns:
            Float64 array of shape ``(54,)``.
        """
        vec = np.empty(NUM_CLASSICAL_FEATURES, dtype=np.float64)
        vec[:DENSE_FEATURE_DIM] = extract_dense_features(turn)

        if self._global_count > 0:
            global_mean = self._global_log_sum / float(self._global_count)
            global_long = (self._global_long_count + 0.5) / (self._global_count + 1.0)
        else:
            global_mean = 0.0
            global_long = 0.0

        cat_key = _category_key(turn)
        cat_stats = self._categories.get(cat_key) if cat_key is not None else None
        if cat_stats is not None:
            c_count, c_wsum, c_ysum, c_lsum = cat_stats
            cat_ewma = (c_ysum + 2.0 * global_mean) / (c_wsum + 2.0)
            cat_long = (c_lsum + 2.0 * global_long) / (c_wsum + 2.0)
        else:
            c_count = 0.0

            cat_ewma = global_mean
            cat_long = global_long

        sess_stats = self._sessions.get(turn.session_id)
        if sess_stats is not None:
            s_prev, s_wsum, s_ysum, s_lsum = sess_stats
            sess_prev = (s_prev + 0.5 * cat_ewma) / 1.5
            sess_ewma = (s_ysum + cat_ewma) / (s_wsum + 1.0)
            sess_long = (s_lsum + cat_long) / (s_wsum + 1.0)
        else:
            sess_prev = cat_ewma

            sess_ewma = cat_ewma
            sess_long = cat_long

        vec[48] = sess_prev / 10.0
        vec[49] = sess_ewma / 10.0
        vec[50] = sess_long
        vec[51] = cat_ewma / 10.0
        vec[52] = cat_long
        vec[53] = math.log1p(c_count) / 10.0
        return vec

    def update(self, turn: TurnContext, append_tokens: int) -> None:
        """Update causal session and category statistics after observing ``append_tokens``.

        Args:
            turn: Pre-return context for the completed turn.
            append_tokens: Observed resume append length in tokens.
        """
        if not has_tool(turn):
            return

        y_log = math.log1p(max(0, int(append_tokens)))
        is_long = 1.0 if append_tokens > 1024 else 0.0
        self._global_count += 1
        self._global_log_sum += y_log
        self._global_long_count += int(is_long)

        cat_key = _category_key(turn)

        if cat_key is not None:
            c_stats = self._categories.get(cat_key)

            if c_stats is None:
                self._categories[cat_key] = [1.0, 1.0, y_log, is_long]

                while len(self._categories) > self.max_categories:
                    self._categories.popitem(last=False)
            else:
                c_stats[0] += 1.0

                c_stats[1] = self.cat_decay * c_stats[1] + 1.0

                c_stats[2] = self.cat_decay * c_stats[2] + y_log

                c_stats[3] = self.cat_decay * c_stats[3] + is_long

                self._categories.move_to_end(cat_key)

        s_stats = self._sessions.get(turn.session_id)
        if s_stats is None:
            self._sessions[turn.session_id] = [y_log, 1.0, y_log, is_long]
        else:
            s_stats[0] = y_log
            s_stats[1] = self.session_decay * s_stats[1] + 1.0
            s_stats[2] = self.session_decay * s_stats[2] + y_log
            s_stats[3] = self.session_decay * s_stats[3] + is_long

            self._sessions.move_to_end(turn.session_id)

        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)

    def to_npz_arrays(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Serialize global and category tracker statistics without pickles.

        Returns:
            Result of to npz arrays.
        """
        keys = list(self._categories.keys())
        if keys:
            cat_stats = np.asarray([self._categories[k] for k in keys], dtype=np.float64)
        else:
            cat_stats = np.zeros((0, 4), dtype=np.float64)

        meta: dict[str, Any] = {
            "tracker_global": [
                int(self._global_count),
                float(self._global_log_sum),
                int(self._global_long_count),
            ],
            "tracker_cat_keys": keys,
        }

        arrays = {"tracker_cat_stats": cat_stats}
        return meta, arrays

    def load_npz_arrays(self, meta: Mapping[str, Any], arrays: Mapping[str, np.ndarray]) -> None:
        """Restore category and global priors from checkpoint arrays and reset sessions.

        Args:
            meta: Agentic metadata, if present.
            arrays: Arrays.

        Raises:
            ValueError: If the operation fails.
        """
        if "tracker_cat_stats" not in arrays:
            raise ValueError("checkpoint missing tracker_cat_stats")

        g_info = meta.get("tracker_global")
        if not isinstance(g_info, list) or len(g_info) != 3:
            raise ValueError("checkpoint has invalid tracker_global metadata")

        g_count = int(g_info[0])
        g_log_sum = float(g_info[1])
        g_long_count = int(g_info[2])
        if g_count < 0 or g_long_count < 0 or not math.isfinite(g_log_sum):
            raise ValueError("checkpoint has invalid tracker global counts")

        keys = meta.get("tracker_cat_keys") or []
        cat_stats = np.asarray(arrays["tracker_cat_stats"], dtype=np.float64)
        if cat_stats.shape != (len(keys), 4) or not np.all(np.isfinite(cat_stats)):
            raise ValueError("checkpoint has invalid tracker_cat_stats shape or values")

        self.clear()
        self._global_count = g_count
        self._global_log_sum = g_log_sum
        self._global_long_count = g_long_count
        for key, row in zip(keys, cat_stats, strict=True):
            self._categories[str(key)] = [float(v) for v in row]


class NaiveBayesArgPredictor(ProxyPredictor):
    """Multinomial Naive Bayes over hashed argument tokens with temperature damping.

    Initialize token count tables and smoothing hyperparameters.

    Args:
        min_history: Minimum tool turns before non-pretrained predictions activate.
        default_p_long: Default probability returned during cold start.
        dim: Hash bucket count for deduplicated argument features.
        alpha: Additive Laplace smoothing pseudocount per bucket.
        temp: Temperature multiplier applied to log-likelihood sums.
        online_adapt: Whether live updates modify token counts.

    Raises:
        ValueError: If ``dim``, ``alpha``, or ``temp`` is out of range.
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
        if type(dim) is not int or dim <= 0:
            raise ValueError("dim must be a positive integer")
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError("alpha must be finite and positive")
        if not math.isfinite(temp) or temp < 0.0:
            raise ValueError("temp must be finite and nonnegative")

        self.dim = dim
        self.alpha = float(alpha)
        self.temp = float(temp)

        self._class_counts = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        self._token_counts = np.zeros((NUM_LENGTH_BINS, dim), dtype=np.float64)
        self._total_tokens = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)

    def _indices(self, turn: TurnContext) -> np.ndarray:
        """Indices.

        Args:
            turn: Turn being updated, if any.

        Returns:
            Result of indices.
        """
        raw_tokens = _arg_tokens(turn, include_char4=True, include_bigrams=False)
        hashed = {hash_idx(tok, self.dim) for tok in raw_tokens}
        return np.fromiter(sorted(hashed), dtype=np.int64)

    def _record_tool_turn(self, turn: TurnContext, append_tokens: int) -> None:
        """Record tool turn.

        Args:
            turn: Turn being updated, if any.
            append_tokens: Append tokens.
        """
        target_bin = bin_index(append_tokens)
        idx = self._indices(turn)
        self._class_counts[target_bin] += 1.0
        if len(idx) > 0:
            self._token_counts[target_bin, idx] += 1.0
            self._total_tokens[target_bin] += float(len(idx))
        self._n_seen += 1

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
            sub = self._token_counts[:, idx]
            log_lik = np.log((sub + self.alpha) / denom).sum(axis=1)

            logits = log_prior + self.temp * log_lik

        shifted = logits - float(np.max(logits))
        probs = np.exp(shifted)
        return probs / float(np.sum(probs))

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Fit Naive Bayes token counts on validated offline turns.

        Args:
            turns: Offline labeled training turns.
        """
        validated = [(t, *validate_offline_turn(t)) for t in turns]
        if self._pretrained_loaded and not self.online_adapt:
            return
        if self._pretrained_loaded and self.online_adapt:
            for turn, _, tokens_val, wait_val in validated:
                self.update_turn(turn.features, tokens_val, wait_val)
            return

        self._waits.clear()
        self._class_counts.fill(0.0)
        self._token_counts.fill(0.0)
        self._total_tokens.fill(0.0)
        self._n_seen = 0

        for turn, cats, tokens_val, wait_val in validated:
            self._waits.record(cats, wait_val)
            if any(c is not None for c in cats):
                self._record_tool_turn(turn.features, tokens_val)

    def predict_turn(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Estimate tail probability from temperature-damped Naive Bayes bin probs.

        Args:
            turn: Pre-return context for the pending turn.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Non-mutating ``Estimate`` using empirical category or global waits.
        """
        cold = self._cold_start_estimate(turn)
        if cold is not None:
            return cold
        if self._n_seen == 0:
            return Estimate(self._default_p_long, (), "default", 0)

        probs = self.predict_bin_probs(turn)
        p_long = cdf_tail_prob(probs, threshold_tokens)
        waits, source = self._waits.waits_for(turn.categories)
        return Estimate(p_long, waits, source, self._n_seen)

    def update_turn(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Validate and update Naive Bayes token counts and wait histories.

        Args:
            turn: Pre-return context for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None``.
        """
        cats, tokens_val, valid_wait = _validate_turn_input(turn, append_tokens, wait_s)
        if not self.online_adapt:
            return

        self._waits.record(cats, valid_wait)
        if not any(c is not None for c in cats):
            return
        self._record_tool_turn(turn, tokens_val)

    def save_checkpoint(self, path: str | Path) -> None:
        """Persist Naive Bayes token counts and wait histories to ``.npz``.

        Args:
            path: Destination ``.npz`` checkpoint path.
        """
        meta, arrays = self._base_checkpoint_state()

        meta.update(
            {
                "dim": int(self.dim),
                "alpha": float(self.alpha),
                "temp": float(self.temp),
                "min_history": int(self._min_history),
                "default_p_long": float(self._default_p_long),
            }
        )

        arrays.update(
            {
                "class_counts": self._class_counts.astype(np.float64, copy=True),
                "token_counts": self._token_counts.astype(np.float64, copy=True),
                "total_tokens": self._total_tokens.astype(np.float64, copy=True),
            }
        )
        save_npz_checkpoint(path, meta, arrays)

    def load_checkpoint(
        self, path: str | Path, *, online_adapt: bool | None = None, latency_scale: float = 1.0
    ) -> None:
        """Load Naive Bayes token counts and scaled waits from ``.npz``.

        Args:
            path: Checkpoint file created by ``save_checkpoint``.
            online_adapt: Optional override for online adaptation after loading.
            latency_scale: Finite, nonnegative multiplier applied to restored waits.

        Raises:
            ValueError: If required arrays are missing or have invalid shapes.
        """
        meta, arrays = load_npz_checkpoint(path, self.name)
        for key in ("class_counts", "token_counts", "total_tokens"):
            if key not in arrays:
                raise ValueError(f"{path}: checkpoint missing array {key!r}")

        dim = int(meta.get("dim", self.dim))
        alpha = float(meta.get("alpha", self.alpha))
        temp = float(meta.get("temp", self.temp))
        class_counts = np.asarray(arrays["class_counts"], dtype=np.float64)
        token_counts = np.asarray(arrays["token_counts"], dtype=np.float64)
        total_tokens = np.asarray(arrays["total_tokens"], dtype=np.float64)

        if dim <= 0 or not math.isfinite(alpha) or alpha <= 0.0 or not math.isfinite(temp) or temp < 0.0:
            raise ValueError(f"{path}: invalid NaiveBayes hyperparameters")
        if (
            class_counts.shape != (NUM_LENGTH_BINS,)
            or token_counts.shape != (NUM_LENGTH_BINS, dim)
            or total_tokens.shape != (NUM_LENGTH_BINS,)
        ):
            raise ValueError(f"{path}: incompatible NaiveBayes array shapes")

        invalid_counts = (
            not np.all(np.isfinite(class_counts))
            or np.any(class_counts < 0.0)
            or not np.all(np.isfinite(token_counts))
            or np.any(token_counts < 0.0)
            or not np.all(np.isfinite(total_tokens))
            or np.any(total_tokens < 0.0)
        )

        if invalid_counts:
            raise ValueError(f"{path}: non-finite or negative NaiveBayes counts")

        self._restore_base_checkpoint(meta, arrays, online_adapt=online_adapt, latency_scale=latency_scale)
        self.dim = dim
        self.alpha = alpha
        self.temp = temp
        self._class_counts = class_counts.copy()
        self._token_counts = token_counts.copy()
        self._total_tokens = total_tokens.copy()


class KnnTfidfPredictor(ProxyPredictor):
    """IDF-weighted signed random projection cosine k-NN blended with empirical prior.

    Initialize projection matrix, bounded ring buffer, and empirical prior.

    Args:
        min_history: Minimum tool turns before non-pretrained predictions activate.
        default_p_long: Default probability returned during cold start.
        proj_dim: Random projection dimensionality.
        max_items: Circular buffer capacity of stored historical turns.
        k: Number of nearest neighbors averaged per query.
        seed: Seed generating the fixed signed random projection matrix.
        online_adapt: Whether live updates modify document frequencies and buffer.

    Raises:
        ValueError: If ``proj_dim``, ``max_items``, or ``k`` is not positive.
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
        if type(proj_dim) is not int or proj_dim <= 0:
            raise ValueError("proj_dim must be a positive integer")
        if type(max_items) is not int or max_items <= 0:
            raise ValueError("max_items must be a positive integer")
        if type(k) is not int or k <= 0:
            raise ValueError("k must be a positive integer")

        self.proj_dim = proj_dim
        self.max_items = max_items
        self.k = k
        self.seed = int(seed)
        self._vocab_dim = 4096
        self._prior_weight = 0.5

        self._proj = self._build_proj(self.seed, self.proj_dim)
        self._doc_freq = np.zeros(self._vocab_dim, dtype=np.int32)
        self._vecs = np.zeros((max_items, proj_dim), dtype=np.float32)
        self._append_tokens = np.zeros(max_items, dtype=np.int64)
        self._wait_arr = np.full(max_items, -1.0, dtype=np.float64)

        self._buf_count = 0
        self._buf_ptr = 0
        self._fallback = _EmpiricalBinPrior(prior_strength=5.0)

    def _build_proj(self, seed: int, proj_dim: int) -> np.ndarray:
        """Build proj.

        Args:
            seed: Random seed.
            proj_dim: Proj dim.

        Returns:
            Result of build proj.
        """
        rng = np.random.default_rng(seed)
        return rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(self._vocab_dim, proj_dim))

    def _token_indices(self, turn: TurnContext) -> np.ndarray:
        """Token indices.

        Args:
            turn: Turn being updated, if any.

        Returns:
            Result of token indices.
        """
        raw_tokens = _arg_tokens(turn, include_char4=False, include_bigrams=True)
        hashed = {hash_idx(tok, self._vocab_dim) for tok in raw_tokens}
        return np.fromiter(sorted(hashed), dtype=np.int64)

    def _embed(self, idx: np.ndarray) -> np.ndarray | None:
        """Embed.

        Args:
            idx: Idx.

        Returns:
            Result of embed.
        """
        if len(idx) == 0:
            return None
        idf = np.log((1.0 + float(self._n_seen)) / (1.0 + self._doc_freq[idx].astype(np.float32))) + 1.0
        vec = np.sum(idf[:, None] * self._proj[idx], axis=0)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-8 or not math.isfinite(norm):
            return None
        return (vec / norm).astype(np.float32, copy=False)

    def _store_item(self, vec: np.ndarray | None, append_tokens: int, wait_s: float | None) -> None:
        """Store item.

        Args:
            vec: Vec.
            append_tokens: Append tokens.
            wait_s: Observed tool wait in seconds.
        """
        if vec is None:
            return

        pos = self._buf_ptr

        self._vecs[pos] = vec

        self._append_tokens[pos] = int(append_tokens)

        self._wait_arr[pos] = -1.0 if wait_s is None else float(wait_s)

        self._buf_ptr = (pos + 1) % self.max_items

        if self._buf_count < self.max_items:
            self._buf_count += 1

    def _clear_state(self) -> None:
        """Clear state."""
        self._doc_freq.fill(0)
        self._vecs.fill(0.0)
        self._append_tokens.fill(0)
        self._wait_arr.fill(-1.0)

        self._buf_count = 0
        self._buf_ptr = 0
        self._n_seen = 0
        self._waits.clear()
        self._fallback.clear()

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Compute corpus IDF weights and populate the circular buffer offline.

        Args:
            turns: Offline labeled training turns.
        """
        validated = [(t, *validate_offline_turn(t)) for t in turns]
        if self._pretrained_loaded and not self.online_adapt:
            return
        if self._pretrained_loaded and self.online_adapt:
            for turn, _, tokens_val, wait_val in validated:
                self.update_turn(turn.features, tokens_val, wait_val)
            return

        self._clear_state()
        tool_turns: list[tuple[np.ndarray, int, float | None]] = []
        for turn, cats, tokens_val, wait_val in validated:
            self._waits.record(cats, wait_val)
            if not any(c is not None for c in cats):
                continue
            self._fallback.update(cats, tokens_val)
            idx = self._token_indices(turn.features)

            if len(idx) > 0:
                self._doc_freq[idx] += 1
            self._n_seen += 1
            tool_turns.append((idx, tokens_val, wait_val))

        if not tool_turns:
            return
        if len(tool_turns) > self.max_items:
            step = len(tool_turns) / float(self.max_items)
            selected = [tool_turns[int(i * step)] for i in range(self.max_items)]
        else:
            selected = tool_turns

        for idx, length, wait_val in selected:
            self._store_item(self._embed(idx), length, wait_val)

    def predict_turn(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Blend top-k cosine similarity tail probability with empirical prior.

        Args:
            turn: Pre-return context for the pending turn.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Non-mutating ``Estimate`` for ``turn``.
        """
        cold = self._cold_start_estimate(turn)
        if cold is not None:
            return cold

        waits, wait_source = self._waits.waits_for(turn.categories)
        p_prior, prior_source = self._fallback.predict_p_long(turn.categories, threshold_tokens)
        if self._buf_count == 0:
            if prior_source == "default":
                return Estimate(self._default_p_long, waits, "default", self._n_seen)
            return Estimate(p_prior, waits, wait_source, self._n_seen)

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

    def update_turn(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Validate and update document frequencies, ring buffer, and prior.

        Args:
            turn: Pre-return context for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None``.
        """
        cats, tokens_val, valid_wait = _validate_turn_input(turn, append_tokens, wait_s)
        if not self.online_adapt:
            return

        self._waits.record(cats, valid_wait)
        if not any(c is not None for c in cats):
            return

        self._fallback.update(cats, tokens_val)
        idx = self._token_indices(turn)
        if len(idx) > 0:
            self._doc_freq[idx] += 1
        self._n_seen += 1
        self._store_item(self._embed(idx), tokens_val, valid_wait)

    def save_checkpoint(self, path: str | Path) -> None:
        """Persist ring-buffer vectors, doc frequencies, fallback counts, and waits.

        Args:
            path: Destination ``.npz`` checkpoint path.
        """
        meta, arrays = self._base_checkpoint_state()
        fb_meta, fb_arrays = self._fallback.to_npz_arrays()

        meta.update(
            {
                **fb_meta,
                "proj_dim": int(self.proj_dim),
                "max_items": int(self.max_items),
                "k": int(self.k),
                "seed": int(self.seed),
                "buf_ptr": int(self._buf_ptr),
                "buf_count": int(self._buf_count),
                "min_history": int(self._min_history),
                "default_p_long": float(self._default_p_long),
            }
        )

        n_buf = self._buf_count
        arrays.update(fb_arrays)

        arrays.update(
            {
                "vecs": self._vecs[:n_buf].astype(np.float32, copy=True),
                "append_tokens": self._append_tokens[:n_buf].astype(np.int64, copy=True),
                "wait_arr": self._wait_arr[:n_buf].astype(np.float64, copy=True),
                "doc_freq": self._doc_freq.astype(np.int32, copy=True),
            }
        )

        save_npz_checkpoint(path, meta, arrays)

    def load_checkpoint(
        self, path: str | Path, *, online_adapt: bool | None = None, latency_scale: float = 1.0
    ) -> None:
        """Load ring-buffer state, doc frequencies, fallback counts, and scaled waits.

        Args:
            path: Checkpoint file created by ``save_checkpoint``.
            online_adapt: Optional override for online adaptation after loading.
            latency_scale: Finite, nonnegative multiplier applied to restored waits.

        Raises:
            ValueError: If checkpoint arrays are missing, corrupt, or incompatible.
        """
        meta, arrays = load_npz_checkpoint(path, self.name)
        for key in ("vecs", "append_tokens", "wait_arr", "doc_freq"):
            if key not in arrays:
                raise ValueError(f"{path}: checkpoint missing array {key!r}")

        proj_dim = int(meta.get("proj_dim", self.proj_dim))
        max_items = int(meta.get("max_items", self.max_items))
        k = int(meta.get("k", self.k))
        seed = int(meta.get("seed", self.seed))
        buf_ptr = int(meta.get("buf_ptr", 0))
        buf_count = int(meta.get("buf_count", 0))

        if proj_dim <= 0 or max_items <= 0 or k <= 0:
            raise ValueError(f"{path}: invalid KnnTfidf hyperparameters")
        if not (0 <= buf_count <= max_items) or not (0 <= buf_ptr < max_items):
            raise ValueError(f"{path}: invalid ring buffer pointers")

        vecs = np.asarray(arrays["vecs"], dtype=np.float32)
        append_tokens = np.asarray(arrays["append_tokens"], dtype=np.int64)
        wait_arr = np.asarray(arrays["wait_arr"], dtype=np.float64)
        doc_freq = np.asarray(arrays["doc_freq"], dtype=np.int32)

        if (
            vecs.shape != (buf_count, proj_dim)
            or append_tokens.shape != (buf_count,)
            or wait_arr.shape != (buf_count,)
            or doc_freq.shape != (self._vocab_dim,)
        ):
            raise ValueError(f"{path}: incompatible KnnTfidf array shapes")

        if not np.all(np.isfinite(vecs)) or np.any(append_tokens < 0) or np.any(doc_freq < 0):
            raise ValueError(f"{path}: invalid KnnTfidf buffer values")

        if not np.all(np.isfinite(wait_arr)):
            raise ValueError(f"{path}: non-finite wait values in KnnTfidf checkpoint")

        fallback = _EmpiricalBinPrior(prior_strength=5.0)
        fallback.load_npz_arrays(meta, arrays)
        self._restore_base_checkpoint(meta, arrays, online_adapt=online_adapt, latency_scale=latency_scale)

        self.proj_dim = proj_dim
        self.max_items = max_items
        self.k = k
        self.seed = seed
        self._proj = self._build_proj(seed, proj_dim)
        self._doc_freq = doc_freq.copy()

        self._vecs = np.zeros((max_items, proj_dim), dtype=np.float32)
        self._append_tokens = np.zeros(max_items, dtype=np.int64)
        self._wait_arr = np.full(max_items, -1.0, dtype=np.float64)
        if buf_count > 0:
            self._vecs[:buf_count] = vecs
            self._append_tokens[:buf_count] = append_tokens
            scaled_waits = np.where(wait_arr >= 0.0, wait_arr * float(latency_scale), -1.0)
            self._wait_arr[:buf_count] = scaled_waits

        self._buf_count = buf_count
        self._buf_ptr = buf_ptr
        self._fallback = fallback


@dataclass(frozen=True)
class _FlatTree:
    """Compact flat node arrays for fast scalar and batch tree inference."""

    feat: tuple[int, ...]
    thresh: tuple[float, ...]
    left: tuple[int, ...]
    right: tuple[int, ...]
    values: np.ndarray
    values_tuple: tuple[float, ...]


def _eval_tree_batch(tree: _FlatTree, x_mat: np.ndarray) -> np.ndarray:
    """Eval tree batch.

    Args:
        tree: Boosted tree.
        x_mat: X mat.

    Returns:
        Result of eval tree batch.
    """
    n_rows = x_mat.shape[0]
    out = np.empty(n_rows, dtype=tree.values.dtype)
    stack: list[tuple[int, np.ndarray]] = [(0, np.arange(n_rows, dtype=np.int64))]

    while stack:
        node, rows = stack.pop()
        f = tree.feat[node]
        if f < 0:
            out[rows] = tree.values[node]
            continue

        go_left = x_mat[rows, f] <= tree.thresh[node]
        if np.any(go_left):
            stack.append((tree.left[node], rows[go_left]))
        if not np.all(go_left):
            stack.append((tree.right[node], rows[~go_left]))
    return out


def compute_bin_edges(x: np.ndarray, n_bins: int = 16) -> np.ndarray:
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


def _empty_packed_trees() -> dict[str, np.ndarray]:
    """Return packed arrays for a forest with no trees.

    Returns:
        Empty node arrays and a single zero offset.
    """
    return {
        "node_feat": np.empty(0, dtype=np.int32),
        "node_thresh": np.empty(0, dtype=np.float64),
        "node_left": np.empty(0, dtype=np.int32),
        "node_right": np.empty(0, dtype=np.int32),
        "node_val": np.empty(0, dtype=np.float64),
        "tree_offsets": np.zeros(1, dtype=np.int32),
    }


def _pack_trees(trees: Sequence[_FlatTree]) -> dict[str, np.ndarray]:
    """Pack trees.

    Args:
        trees: Boosted trees.

    Returns:
        Result of pack trees.
    """
    if not trees:
        return _empty_packed_trees()

    offsets = [0]
    feat_parts: list[np.ndarray] = []
    thresh_parts: list[np.ndarray] = []
    left_parts: list[np.ndarray] = []
    right_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []

    for tree in trees:
        offsets.append(offsets[-1] + len(tree.feat))
        feat_parts.append(np.asarray(tree.feat, dtype=np.int32))
        thresh_parts.append(np.asarray(tree.thresh, dtype=np.float64))
        left_parts.append(np.asarray(tree.left, dtype=np.int32))
        right_parts.append(np.asarray(tree.right, dtype=np.int32))
        val_parts.append(tree.values.astype(np.float64, copy=False))

    return {
        "node_feat": np.concatenate(feat_parts),
        "node_thresh": np.concatenate(thresh_parts),
        "node_left": np.concatenate(left_parts),
        "node_right": np.concatenate(right_parts),
        "node_val": np.concatenate(val_parts),
        "tree_offsets": np.asarray(offsets, dtype=np.int32),
    }


def _unpack_trees(arrays: Mapping[str, np.ndarray]) -> list[_FlatTree]:
    """Unpack trees.

    Args:
        arrays: Arrays.

    Returns:
        Result of unpack trees.

    Raises:
        ValueError: If the operation fails.
    """
    required = ("node_feat", "node_thresh", "node_left", "node_right", "node_val", "tree_offsets")
    for key in required:
        if key not in arrays:
            raise ValueError(f"checkpoint missing GBDT array {key!r}")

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
        or node_val.shape != (n_nodes,)
    ):
        raise ValueError("incompatible GBDT node array shapes")

    if tree_offsets.ndim != 1 or len(tree_offsets) < 1 or int(tree_offsets[0]) != 0 or int(tree_offsets[-1]) != n_nodes:
        raise ValueError("invalid GBDT tree_offsets")

    if not np.all(np.isfinite(node_thresh)) or not np.all(np.isfinite(node_val)):
        raise ValueError("non-finite values in GBDT tree nodes")

    trees: list[_FlatTree] = []
    for t in range(len(tree_offsets) - 1):
        start = int(tree_offsets[t])
        end = int(tree_offsets[t + 1])
        if end <= start:
            raise ValueError("empty GBDT tree slice in checkpoint")

        size = end - start
        feat_slice = tuple(int(v) for v in node_feat[start:end])
        left_slice = tuple(int(v) for v in node_left[start:end])
        right_slice = tuple(int(v) for v in node_right[start:end])
        for f_idx, l_idx, r_idx in zip(feat_slice, left_slice, right_slice, strict=True):
            if f_idx >= 0 and (not (0 <= l_idx < size) or not (0 <= r_idx < size)):
                raise ValueError("out-of-bounds child index in GBDT checkpoint")

        vals = node_val[start:end].copy()

        trees.append(
            _FlatTree(
                feat=feat_slice,
                thresh=tuple(float(v) for v in node_thresh[start:end]),
                left=left_slice,
                right=right_slice,
                values=vals,
                values_tuple=tuple(float(v) for v in vals),
            )
        )

    return trees


def _store_leaf(vals_list: list[float], pred_train: np.ndarray, rows: np.ndarray, node_id: int, leaf_val: float) -> int:
    """Record a leaf prediction and return its node id.

    Args:
        vals_list: Leaf values indexed by node.
        pred_train: Training predictions updated in place.
        rows: Rows that reached this node.
        node_id: Index of the node being finished.
        leaf_val: Prediction stored at the leaf.

    Returns:
        The finished node id.
    """
    vals_list[node_id] = leaf_val
    pred_train[rows] += leaf_val
    return node_id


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


class GbdtResidualPredictor(ProxyPredictor):
    """Histogram MSE gradient-boosted trees with non-parametric empirical residual tails.

    Initialize GBDT hyperparameters and empirical residual calibration state.

    Args:
        min_history: Minimum tool turns before non-pretrained predictions activate.
        default_p_long: Default probability returned during cold start.
        n_trees: Number of boosting rounds.
        max_depth: Maximum depth of each regression tree.
        lr: Shrinkage learning rate per tree.
        min_leaf: Minimum training rows per leaf node.
        seed: Seed controlling deterministic row subsampling.
        online_adapt: Whether live updates track EWMA bias and cold-start fit.

    Raises:
        ValueError: If any GBDT hyperparameter is out of range.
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

        if type(n_trees) is not int or n_trees <= 0:
            raise ValueError("n_trees must be a positive integer")

        if type(max_depth) is not int or max_depth <= 0:
            raise ValueError("max_depth must be a positive integer")

        if not math.isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be finite and positive")

        if type(min_leaf) is not int or min_leaf <= 0:
            raise ValueError("min_leaf must be a positive integer")

        self.n_trees = n_trees
        self.max_depth = max_depth
        self.lr = float(lr)
        self.min_leaf = min_leaf
        self.seed = int(seed)

        self._trees: list[_FlatTree] = []
        self._base_score = 0.0
        self._ewma_bias = 0.0
        self._residuals: list[float] = []
        self._resid_std = 1.0
        self._fitted = False
        self._from_offline = False

        self._tracker = PrequentialFeatureTracker()
        self._fallback = _EmpiricalBinPrior(prior_strength=5.0)
        self._online_x: list[np.ndarray] = []
        self._online_y: list[float] = []

    def _fit_one_tree(
        self,
        xb: np.ndarray,
        edges: np.ndarray,
        resid: np.ndarray,
        pred_train: np.ndarray,
        eff_min_leaf: int,
        tree_idx: int,
    ) -> _FlatTree:
        """Fit one tree.

        Args:
            xb: Xb.
            edges: Bin edges.
            resid: Resid.
            pred_train: Pred train.
            eff_min_leaf: Eff min leaf.
            tree_idx: Tree idx.

        Returns:
            Result of fit one tree.
        """
        n_rows, n_features = xb.shape
        n_bins = 16
        offsets = (np.arange(n_features, dtype=np.int32) * n_bins)[None, :]

        feat_list: list[int] = []
        thresh_list: list[float] = []
        left_list: list[int] = []
        right_list: list[int] = []
        vals_list: list[float] = []

        def build(rows: np.ndarray, depth: int) -> int:
            """Build.

            Args:
                rows: Table rows.
                depth: Tree depth.

            Returns:
                Result of build.
            """
            node_id = len(feat_list)
            feat_list.append(-1)
            thresh_list.append(0.0)
            left_list.append(-1)
            right_list.append(-1)
            vals_list.append(0.0)

            n_node = len(rows)
            r_sub = resid[rows]
            sum_r = float(np.sum(r_sub))
            mean_r = sum_r / float(max(1, n_node))
            node_sse = float(np.sum(r_sub * r_sub)) - (sum_r * sum_r) / float(max(1, n_node))

            if depth >= self.max_depth or n_node < 2 * eff_min_leaf or node_sse <= 1e-9:
                return _store_leaf(vals_list, pred_train, rows, node_id, self.lr * mean_r)

            xb_sub, valid, best_feat, best_bin, best_score, parent_score = _best_histogram_split(
                xb,
                rows,
                r_sub,
                offsets,
                n_bins=n_bins,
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
                    return _store_leaf(vals_list, pred_train, rows, node_id, self.lr * mean_r)

            threshold = float(edges[best_feat, best_bin])
            if not math.isfinite(threshold):
                return _store_leaf(vals_list, pred_train, rows, node_id, self.lr * mean_r)

            go_left = xb_sub[:, best_feat] <= best_bin
            feat_list[node_id] = best_feat
            thresh_list[node_id] = threshold
            left_list[node_id] = build(rows[go_left], depth + 1)
            right_list[node_id] = build(rows[~go_left], depth + 1)
            return node_id

        build(np.arange(n_rows, dtype=np.int64), 0)
        vals_arr = np.array(vals_list, dtype=np.float64)

        return _FlatTree(
            feat=tuple(feat_list),
            thresh=tuple(thresh_list),
            left=tuple(left_list),
            right=tuple(right_list),
            values=vals_arr,
            values_tuple=tuple(vals_list),
        )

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
        train_idx = train_idx[subsample_rows(len(train_idx), _MAX_TRAIN_ROWS, rng)]
        x_train = x_mat[train_idx]
        y_train = y_vec[train_idx]
        edges = compute_bin_edges(x_train, n_bins=16)
        xb_train = bin_matrix(x_train, edges)

        base_score = float(np.mean(y_train))
        pred_train = np.full(len(y_train), base_score, dtype=np.float64)
        eff_min_leaf = min(self.min_leaf, max(1, len(y_train) // 8))

        trees: list[_FlatTree] = []
        for tree_idx in range(self.n_trees):
            resid = y_train - pred_train
            trees.append(self._fit_one_tree(xb_train, edges, resid, pred_train, eff_min_leaf, tree_idx))

        if len(val_idx) >= 20:
            val_sub = val_idx[subsample_rows(len(val_idx), _MAX_CALIB_RESIDUALS, rng)]
            x_cal = x_mat[val_sub]
            y_cal = y_vec[val_sub]
            pred_cal = np.full(len(y_cal), base_score, dtype=np.float64)
            for tree in trees:
                pred_cal += _eval_tree_batch(tree, x_cal)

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
            node = 0
            feat = tree.feat
            thresh = tree.thresh
            left = tree.left
            right = tree.right

            f = feat[0]
            while f >= 0:
                node = left[node] if xv[f] <= thresh[node] else right[node]
                f = feat[node]
            total += tree.values_tuple[node]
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

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Extract causal 54-dim features and train GBDT with validation residual calibration.

        Args:
            turns: Offline labeled training turns in session and turn order.
        """
        validated = [(t, *validate_offline_turn(t)) for t in turns]
        if self._pretrained_loaded and not self.online_adapt:
            return
        if self._pretrained_loaded and self.online_adapt:
            for turn, _, tokens_val, wait_val in validated:
                self.update_turn(turn.features, tokens_val, wait_val)
            return

        self._waits.clear()
        self._fallback.clear()
        self._tracker.clear()

        self._trees = []
        self._base_score = 0.0
        self._ewma_bias = 0.0
        self._residuals = []
        self._resid_std = 1.0

        self._fitted = False
        self._from_offline = False
        self._n_seen = 0
        self._online_x.clear()
        self._online_y.clear()

        xs: list[np.ndarray] = []
        ys: list[float] = []
        for turn, cats, tokens_val, wait_val in validated:
            self._waits.record(cats, wait_val)
            if not any(c is not None for c in cats):
                continue
            self._fallback.update(cats, tokens_val)
            xs.append(self._tracker.extract(turn.features))

            ys.append(math.log1p(tokens_val))
            self._tracker.update(turn.features, tokens_val)
            self._n_seen += 1

        if not xs:
            return
        x_all = np.stack(xs)
        y_log = np.array(ys, dtype=np.float64)
        n_rows = len(ys)
        val_mask = np.zeros(n_rows, dtype=bool)
        if n_rows >= 100:
            val_mask[int(0.85 * n_rows) :] = True

        self.fit_matrix(x_all, y_log, val_mask=val_mask if n_rows >= 100 else None)
        self._from_offline = True

    def predict_turn(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Estimate tail probability using calibrated GBDT residuals or cold-start fallback.

        Args:
            turn: Pre-return context for the pending turn.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Non-mutating ``Estimate`` for ``turn``.
        """
        cold = self._cold_start_estimate(turn)
        if cold is not None:
            return cold

        waits, wait_source = self._waits.waits_for(turn.categories)
        if not self._fitted:
            p_fb, fb_source = self._fallback.predict_p_long(turn.categories, threshold_tokens)
            if fb_source == "default":
                return Estimate(self._default_p_long, waits, "default", self._n_seen)
            return Estimate(p_fb, waits, wait_source, self._n_seen)

        x = self._tracker.extract(turn)
        p_long = self.tail_prob_from_x(x, threshold_tokens)
        return Estimate(p_long, waits, wait_source, self._n_seen)

    def update_turn(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Validate and update tracker, EWMA bias, and cold-start GBDT fits.

        Args:
            turn: Pre-return context for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None``.
        """
        cats, tokens_val, valid_wait = _validate_turn_input(turn, append_tokens, wait_s)
        if not self.online_adapt:
            return

        self._waits.record(cats, valid_wait)
        if not any(c is not None for c in cats):
            return

        self._fallback.update(cats, tokens_val)
        x = self._tracker.extract(turn)
        y_log = math.log1p(tokens_val)
        self._tracker.update(turn, tokens_val)
        self._n_seen += 1

        if self._fitted:
            err = y_log - self.predict_log_mean(x)
            self._ewma_bias += 0.05 * err

        if not self._from_offline and not self._pretrained_loaded and self._n_seen <= _COLD_MILESTONES[-1]:
            self._online_x.append(x)
            self._online_y.append(y_log)
            if self._n_seen in _COLD_MILESTONES:
                n_buf = len(self._online_y)
                val_mask = np.zeros(n_buf, dtype=bool)
                val_mask[int(0.85 * n_buf) :] = True

                self.fit_matrix(
                    np.stack(self._online_x),
                    np.array(self._online_y, dtype=np.float64),
                    val_mask=val_mask,
                )

            if self._n_seen >= _COLD_MILESTONES[-1]:
                self._online_x.clear()
                self._online_y.clear()

    def save_checkpoint(self, path: str | Path) -> None:
        """Persist packed trees, calibration residuals, tracker stats, and waits.

        Args:
            path: Destination ``.npz`` checkpoint path.
        """
        meta, arrays = self._base_checkpoint_state()
        fb_meta, fb_arrays = self._fallback.to_npz_arrays()
        tr_meta, tr_arrays = self._tracker.to_npz_arrays()

        _fields = {
            **fb_meta,
            **tr_meta,
            "base_score": float(self._base_score),
            "lr": float(self.lr),
            "ewma_bias": float(self._ewma_bias),
            "resid_std": float(self._resid_std),
            "fitted": bool(self._fitted),
            "from_offline": bool(self._from_offline),
            "n_trees": int(self.n_trees),
            "max_depth": int(self.max_depth),
            "min_leaf": int(self.min_leaf),
            "seed": int(self.seed),
        }

        _fields.update({"min_history": int(self._min_history), "default_p_long": float(self._default_p_long)})

        meta.update(_fields)

        arrays.update(fb_arrays)
        arrays.update(tr_arrays)
        arrays.update(_pack_trees(self._trees))
        arrays["sorted_residuals"] = np.asarray(self._residuals, dtype=np.float64)
        save_npz_checkpoint(path, meta, arrays)

    def load_checkpoint(
        self, path: str | Path, *, online_adapt: bool | None = None, latency_scale: float = 1.0
    ) -> None:
        """Load packed trees, calibration residuals, tracker stats, and scaled waits.

        Args:
            path: Checkpoint file created by ``save_checkpoint``.
            online_adapt: Optional override for online adaptation after loading.
            latency_scale: Finite, nonnegative multiplier applied to restored waits.

        Raises:
            ValueError: If checkpoint arrays are missing, corrupt, or incompatible.
        """
        meta, arrays = load_npz_checkpoint(path, self.name)
        if "sorted_residuals" not in arrays:
            raise ValueError(f"{path}: checkpoint missing sorted_residuals")

        trees = _unpack_trees(arrays)
        residuals_arr = np.asarray(arrays["sorted_residuals"], dtype=np.float64)
        if residuals_arr.ndim != 1 or not np.all(np.isfinite(residuals_arr)):
            raise ValueError(f"{path}: invalid sorted_residuals in checkpoint")

        lr = float(meta.get("lr", self.lr))
        base_score = float(meta.get("base_score", 0.0))
        ewma_bias = float(meta.get("ewma_bias", 0.0))
        resid_std = float(meta.get("resid_std", 1.0))

        if (
            not math.isfinite(lr)
            or lr <= 0.0
            or not math.isfinite(base_score)
            or not math.isfinite(ewma_bias)
            or not math.isfinite(resid_std)
        ):
            raise ValueError(f"{path}: non-finite GBDT scalars in checkpoint")

        fallback = _EmpiricalBinPrior(prior_strength=5.0)
        fallback.load_npz_arrays(meta, arrays)
        tracker = PrequentialFeatureTracker(
            max_sessions=self._tracker.max_sessions,
            session_decay=self._tracker.session_decay,
            cat_decay=self._tracker.cat_decay,
            max_categories=self._tracker.max_categories,
        )

        tracker.load_npz_arrays(meta, arrays)
        tracker.reset_sessions()

        self._restore_base_checkpoint(meta, arrays, online_adapt=online_adapt, latency_scale=latency_scale)
        self.lr = lr
        self.n_trees = int(meta.get("n_trees", len(trees) or self.n_trees))
        self.max_depth = int(meta.get("max_depth", self.max_depth))
        self.min_leaf = int(meta.get("min_leaf", self.min_leaf))
        self.seed = int(meta.get("seed", self.seed))

        self._trees = trees
        self._base_score = base_score
        self._ewma_bias = ewma_bias
        self._residuals = sorted(float(v) for v in residuals_arr)
        self._resid_std = max(0.5, resid_std)

        self._fitted = bool(meta.get("fitted", len(trees) > 0))
        self._from_offline = bool(meta.get("from_offline", self._fitted))
        self._fallback = fallback
        self._tracker = tracker

        self._online_x.clear()
        self._online_y.clear()
