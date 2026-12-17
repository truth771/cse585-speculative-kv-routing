"""Statistical and session-state predictors adapted for live proxy routing."""

from __future__ import annotations

import math
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from proxy.predictor import Estimate, Predictor, Source, TurnContext, validate_turn, validate_wait
from proxy.predictors.base import (
    LENGTH_BINS,
    NUM_LENGTH_BINS,
    LabeledTurn,
    ProxyPredictor,
    WaitStore,
    bin_index,
    cdf_tail_prob,
    load_npz_checkpoint,
    save_npz_checkpoint,
    validate_offline_turn,
)

_MAX_BETA_CATEGORIES = 4096
_SESSION_HISTORY_MAXLEN = 64


def _validate_nonneg_float(value: float, name: str) -> float:
    """Validate nonneg float.

    Args:
        value: Value to validate.
        name: Object name.

    Returns:
        Result of validate nonneg float.

    Raises:
        ValueError: If the operation fails.
    """
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def _validate_nonneg_int(value: int, name: str) -> int:
    """Validate nonneg int.

    Args:
        value: Value to validate.
        name: Object name.

    Returns:
        Result of validate nonneg int.

    Raises:
        ValueError: If the operation fails.
    """
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _record_lru_bin(
    buckets: OrderedDict[str, np.ndarray],
    key: str,
    target_bin: int,
    max_keys: int,
) -> None:
    """Record lru bin.

    Args:
        buckets: Buckets.
        key: Lookup key.
        target_bin: Target bin.
        max_keys: Max keys.
    """
    counts = buckets.get(key)
    if counts is None:
        counts = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        buckets[key] = counts
        while len(buckets) > max_keys:
            buckets.popitem(last=False)
    else:
        buckets.move_to_end(key)

    counts[target_bin] += 1.0


def _serialize_bin_table(
    global_bins: np.ndarray,
    cat_bins: OrderedDict[str, np.ndarray],
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Serialize bin table.

    Args:
        global_bins: Global bins.
        cat_bins: Cat bins.

    Returns:
        Result of serialize bin table.
    """
    keys = list(cat_bins.keys())
    if keys:
        matrix = np.stack([cat_bins[k] for k in keys], axis=0).astype(np.float64)
    else:
        matrix = np.zeros((0, NUM_LENGTH_BINS), dtype=np.float64)

    arrays = {
        "global_bins": np.asarray(global_bins, dtype=np.float64),
        "cat_bins": matrix,
    }

    return keys, arrays


def _deserialize_bin_table(
    meta: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    max_keys: int,
) -> tuple[np.ndarray, OrderedDict[str, np.ndarray]]:
    """Deserialize bin table.

    Args:
        meta: Agentic metadata, if present.
        arrays: Arrays.
        max_keys: Max keys.

    Returns:
        Result of deserialize bin table.

    Raises:
        ValueError: If the operation fails.
    """
    if "global_bins" not in arrays or "cat_bins" not in arrays:
        raise ValueError("checkpoint missing global_bins or cat_bins")

    global_bins = np.array(arrays["global_bins"], dtype=np.float64, copy=True)
    if global_bins.shape != (NUM_LENGTH_BINS,) or not np.all(np.isfinite(global_bins)) or np.any(global_bins < 0):
        raise ValueError("checkpoint has invalid global_bins shape or values")

    cat_keys_raw = meta.get("cat_keys") or []
    if not isinstance(cat_keys_raw, list) or any(not isinstance(k, str) for k in cat_keys_raw):
        raise ValueError("checkpoint has invalid cat_keys metadata")

    cat_matrix = np.array(arrays["cat_bins"], dtype=np.float64, copy=True)
    expected_shape = (len(cat_keys_raw), NUM_LENGTH_BINS)
    if cat_matrix.shape != expected_shape or not np.all(np.isfinite(cat_matrix)) or np.any(cat_matrix < 0):
        raise ValueError("checkpoint has invalid cat_bins shape or values")

    cat_bins: OrderedDict[str, np.ndarray] = OrderedDict()
    for idx, key in enumerate(cat_keys_raw):
        cat_bins[key] = cat_matrix[idx].copy()
        while len(cat_bins) > max_keys:
            cat_bins.popitem(last=False)
    return global_bins, cat_bins


class BaselineEmpiricalPredictor(ProxyPredictor):
    """Wrap ``proxy.predictor.Predictor`` with offline fitting and checkpoints.

    Initialize the empirical baseline wrapper.

    Args:
        min_history: Cold-start threshold matching ``proxy.predictor.Predictor``.
        default_p_long: Default probability returned during cold start.
        online_adapt: Whether live updates adapt after loading a checkpoint.
    """

    name = "baseline_empirical"
    family = "statistical"
    supports_args = False

    def __init__(self, min_history: int = 20, default_p_long: float = 0.0, *, online_adapt: bool = True) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self._predictor = Predictor(min_history=min_history, default_p_long=default_p_long)

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Validate and replay offline labeled turns through the wrapped predictor.

        Args:
            turns: Ordered offline training turns.
        """
        validated = [validate_offline_turn(labeled) for labeled in turns]
        for cats, append_tokens, wait_s in validated:
            self._predictor._record(cats, append_tokens, wait_s or 0.0)
            if any(c is not None for c in cats):
                self._n_seen += 1

    def _apply_preloaded_turns(self, turns: Sequence[LabeledTurn]) -> None:
        """Apply preloaded turns.

        Args:
            turns: Labeled turns to fit.
        """
        if not self._pretrained_loaded:
            self.fit_offline(turns)
            return

        if self.online_adapt:
            for labeled in turns:
                self.update_turn(labeled.features, labeled.append_tokens, labeled.wait_s)
            return

        for labeled in turns:
            if labeled.wait_s is None:
                continue
            wait_val = validate_wait(labeled.wait_s)
            self._predictor._global.waits_s.append(wait_val)
            cats = labeled.features.categories
            if len(cats) == 1 and cats[0] is not None and cats[0] in self._predictor._categories:
                self._predictor._categories[cats[0]].waits_s.append(wait_val)

    def predict_turn(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Delegate empirical prediction to the wrapped ``Predictor`` without mutation.

        Args:
            turn: Pre-return turn context.
            threshold_tokens: Inclusive append-length threshold.

        Returns:
            Empirical ``Estimate`` matching ``proxy.predictor.Predictor``.
        """
        return self._predictor.predict_turn(turn, threshold_tokens)

    def update_turn(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Validate and record one turn into the wrapped predictor unless frozen.

        Args:
            turn: Pre-return turn context.
            append_tokens: Observed resume append length in tokens.
            wait_s: Elapsed tool wait in seconds, or ``None`` for offline rows.
        """
        if wait_s is None:
            cats, tokens, _ = validate_offline_turn(LabeledTurn(turn, append_tokens, None))
            recorded_wait = 0.0
        else:
            cats, tokens, recorded_wait = validate_turn(turn.categories, append_tokens, wait_s)

        if not self.online_adapt:
            return

        self._predictor._record(cats, tokens, recorded_wait)
        if any(c is not None for c in cats):
            self._n_seen += 1

    def save_checkpoint(self, path: str | Path) -> None:
        """Serialize wrapped global and per-category histories into an ``.npz`` file.

        Args:
            path: Destination checkpoint path.
        """
        keys = list(self._predictor._categories.keys())
        cat_len_counts = [len(self._predictor._categories[k].append_lengths_tokens) for k in keys]
        cat_wait_counts = [len(self._predictor._categories[k].waits_s) for k in keys]

        flat_cat_lens: list[int] = []
        flat_cat_waits: list[float] = []
        for key in keys:
            hist = self._predictor._categories[key]
            flat_cat_lens.extend(hist.append_lengths_tokens)
            flat_cat_waits.extend(hist.waits_s)

        meta: dict[str, Any] = {
            "predictor": self.name,
            "n_seen": int(self._n_seen),
            "cat_keys": keys,
            "cat_len_counts": cat_len_counts,
            "cat_wait_counts": cat_wait_counts,
        }

        arrays = {
            "global_lengths": np.asarray(self._predictor._global.append_lengths_tokens, dtype=np.int64),
            "global_waits": np.asarray(self._predictor._global.waits_s, dtype=np.float64),
            "cat_lengths": np.asarray(flat_cat_lens, dtype=np.int64),
            "cat_waits": np.asarray(flat_cat_waits, dtype=np.float64),
        }

        save_npz_checkpoint(path, meta, arrays)

    def load_checkpoint(
        self, path: str | Path, *, online_adapt: bool | None = None, latency_scale: float = 1.0
    ) -> None:
        """Load wrapped empirical lengths and scaled waits from an ``.npz`` checkpoint.

        Args:
            path: Checkpoint path created by ``save_checkpoint``.
            online_adapt: Optional override for live adaptation after loading.
            latency_scale: Finite, nonnegative multiplier applied to restored waits.

        Raises:
            ValueError: If the checkpoint or ``latency_scale`` is invalid.
        """
        scale = validate_wait(latency_scale)
        meta, arrays = load_npz_checkpoint(path, self.name)
        required = ("global_lengths", "global_waits", "cat_lengths", "cat_waits")
        if any(key not in arrays for key in required):
            raise ValueError("baseline_empirical checkpoint missing required history arrays")

        new_pred = Predictor(min_history=self._min_history, default_p_long=self._default_p_long)
        new_pred._global.append_lengths_tokens = [
            _validate_nonneg_int(int(val), "append_tokens") for val in arrays["global_lengths"].tolist()
        ]
        new_pred._global.waits_s = [validate_wait(float(val) * scale) for val in arrays["global_waits"].tolist()]

        keys = meta.get("cat_keys") or []
        len_counts = meta.get("cat_len_counts") or []
        wait_counts = meta.get("cat_wait_counts") or []
        if not (len(keys) == len(len_counts) == len(wait_counts)):
            raise ValueError("baseline_empirical checkpoint category metadata length mismatch")

        cat_lengths = arrays["cat_lengths"].tolist()
        cat_waits = arrays["cat_waits"].tolist()
        if sum(int(c) for c in len_counts) != len(cat_lengths) or sum(int(c) for c in wait_counts) != len(cat_waits):
            raise ValueError("baseline_empirical checkpoint category array length mismatch")

        len_offset = 0
        wait_offset = 0
        for key, n_len_raw, n_wait_raw in zip(keys, len_counts, wait_counts, strict=True):
            n_len = int(n_len_raw)
            n_wait = int(n_wait_raw)
            hist = new_pred._categories[str(key)]

            hist.append_lengths_tokens = [
                _validate_nonneg_int(int(v), "append_tokens") for v in cat_lengths[len_offset : len_offset + n_len]
            ]

            hist.waits_s = [validate_wait(float(v) * scale) for v in cat_waits[wait_offset : wait_offset + n_wait]]
            len_offset += n_len
            wait_offset += n_wait

        if online_adapt is not None:
            self.online_adapt = bool(online_adapt)
        self._predictor = new_pred
        self._n_seen = len(new_pred._global.append_lengths_tokens)
        self._pretrained_loaded = True


class BetaShrinkagePredictor(ProxyPredictor):
    """Empirical Bayes Dirichlet/Beta shrinkage across the 12 ``LENGTH_BINS``.

    Initialize conjugate shrinkage hyperparameters and bounded bin tables.

    Args:
        min_history: Minimum tool turns before non-pretrained predictions activate.
        default_p_long: Default probability returned during cold start.
        prior_strength: Pseudo-count weight pulling categories toward the global prior.
        min_cat_waits: Minimum category wait samples before preferring category waits.
        online_adapt: Whether ``update_turn`` mutates state.
    """

    name = "beta_shrinkage"
    family = "statistical"
    supports_args = False

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        prior_strength: float = 5.0,
        min_cat_waits: int = 3,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.prior_strength = _validate_nonneg_float(prior_strength, "prior_strength")
        self.min_cat_waits = _validate_nonneg_int(min_cat_waits, "min_cat_waits")
        self._max_categories = _MAX_BETA_CATEGORIES
        self._global_bins = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        self._cat_bins: OrderedDict[str, np.ndarray] = OrderedDict()

    def _global_probs(self) -> np.ndarray:
        """Global probs.

        Returns:
            Result of global probs.
        """
        uniform = np.full(NUM_LENGTH_BINS, 1.0 / NUM_LENGTH_BINS, dtype=np.float64)
        n_global = float(self._global_bins.sum())
        return (self._global_bins + uniform) / (n_global + 1.0)

    def _category_probs(self, category: str, p_global: np.ndarray) -> tuple[np.ndarray, float]:
        """Category probs.

        Args:
            category: Category.
            p_global: P global.

        Returns:
            Result of category probs.
        """
        counts = self._cat_bins.get(category)
        n_cat = float(counts.sum()) if counts is not None else 0.0
        if counts is None or n_cat <= 0.0:
            return p_global, 0.0
        p_cat = (counts + self.prior_strength * p_global) / (n_cat + self.prior_strength)
        return p_cat, n_cat

    def predict_bin_probs(self, turn: TurnContext) -> np.ndarray:
        """Return the shrunk 12-bin probability vector for ``turn`` without mutation.

        Args:
            turn: Pre-return turn context.

        Returns:
            Normalized 12-bin probability vector aligned with ``LENGTH_BINS``.
        """
        p_global = self._global_probs()
        cats = [cat for cat in dict.fromkeys(turn.categories) if cat is not None]
        if not cats:
            return p_global.copy()

        bins_arr = np.asarray(LENGTH_BINS, dtype=np.float64)
        best_probs: np.ndarray | None = None
        best_score = -1.0
        for cat in cats:
            p_cat, _ = self._category_probs(cat, p_global)
            expected_len = float(np.dot(p_cat, bins_arr))
            if expected_len > best_score:
                best_score = expected_len

                best_probs = p_cat
        return (best_probs if best_probs is not None else p_global).copy()

    def source_for(self, turn: TurnContext) -> tuple[Source, int]:
        """Return the selected distribution source and sample count without mutation.

        Args:
            turn: Pre-return turn context.

        Returns:
            Tuple of ``(source, history_n)``.
        """
        if self._cold_start_estimate(turn) is not None:
            return "default", self._n_seen

        p_global = self._global_probs()
        bins_arr = np.asarray(LENGTH_BINS, dtype=np.float64)
        best_n = 0.0
        best_score = -1.0
        has_cat_history = False

        for cat in dict.fromkeys(turn.categories):
            if cat is None:
                continue

            p_cat, n_cat = self._category_probs(cat, p_global)

            expected_len = float(np.dot(p_cat, bins_arr))

            if n_cat > 0.0:
                has_cat_history = True

            if expected_len > best_score:
                best_score = expected_len

                best_n = n_cat

        if has_cat_history and best_n > 0.0:
            return "category", int(round(best_n))
        return "global", int(round(float(self._global_bins.sum())))

    def _record_turn(self, categories: Sequence[str | None], append_tokens: int, wait_s: float | None) -> None:
        """Record turn.

        Args:
            categories: Tool categories.
            append_tokens: Append tokens.
            wait_s: Observed tool wait in seconds.
        """
        self._waits.record(categories, wait_s)
        if not any(cat is not None for cat in categories):
            return

        target_bin = bin_index(append_tokens)
        self._global_bins[target_bin] += 1.0
        self._n_seen += 1

        if len(categories) == 1 and categories[0] is not None:
            _record_lru_bin(self._cat_bins, categories[0], target_bin, self._max_categories)

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Reset state and train on validated offline labeled turns.

        Args:
            turns: Ordered offline training turns.
        """
        validated = [validate_offline_turn(labeled) for labeled in turns]
        self._global_bins.fill(0.0)
        self._cat_bins.clear()
        self._waits.clear()
        self._n_seen = 0

        for cats, append_tokens, wait_s in validated:
            self._record_turn(cats, append_tokens, wait_s)

    def predict_turn(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Predict shrunk tail probability and waits without mutating state.

        Args:
            turn: Pre-return turn context.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Non-mutating ``Estimate`` for ``turn``.
        """
        if (cold := self._cold_start_estimate(turn)) is not None:
            return cold

        p_global = self._global_probs()
        n_global = int(round(float(self._global_bins.sum())))
        best_p = -1.0
        best_cat: str | None = None
        best_source: Source = "global"
        best_n = n_global

        for cat in dict.fromkeys(turn.categories):
            if cat is None:
                continue
            p_cat, n_cat = self._category_probs(cat, p_global)
            p_long = cdf_tail_prob(p_cat, threshold_tokens)
            if p_long > best_p:
                best_p = p_long
                best_cat = cat

                best_source = "category" if n_cat > 0.0 else "global"
                best_n = int(round(n_cat)) if n_cat > 0.0 else n_global

        waits, _ = self._waits.waits_for(
            (best_cat,) if best_cat is not None else turn.categories,
            min_cat=self.min_cat_waits,
        )
        return Estimate(best_p, waits, best_source, best_n)

    def update_turn(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Validate turn outcome and update bin counts and waits unless frozen.

        Args:
            turn: Pre-return turn context.
            append_tokens: Observed resume append length in tokens.
            wait_s: Elapsed tool wait in seconds, or ``None``.
        """
        cats, tokens, valid_wait = validate_offline_turn(LabeledTurn(turn, append_tokens, wait_s))
        if not self.online_adapt:
            return
        self._record_turn(cats, tokens, valid_wait)

    def save_checkpoint(self, path: str | Path) -> None:
        """Persist shrunk bin counts, metadata, and wait histories into ``.npz``.

        Args:
            path: Destination checkpoint path.
        """
        meta, wait_arrays = self._base_checkpoint_state()
        cat_keys, bin_arrays = _serialize_bin_table(self._global_bins, self._cat_bins)

        meta.update(
            {
                "cat_keys": cat_keys,
                "prior_strength": float(self.prior_strength),
                "min_cat_waits": int(self.min_cat_waits),
            }
        )

        save_npz_checkpoint(path, meta, {**wait_arrays, **bin_arrays})

    def load_checkpoint(
        self, path: str | Path, *, online_adapt: bool | None = None, latency_scale: float = 1.0
    ) -> None:
        """Restore shrunk bin counts and scaled wait histories from ``.npz``.

        Args:
            path: Checkpoint path created by ``save_checkpoint``.
            online_adapt: Optional override for live adaptation after loading.
            latency_scale: Finite, nonnegative multiplier applied to restored waits.
        """
        scale = validate_wait(latency_scale)
        meta, arrays = load_npz_checkpoint(path, self.name)
        global_bins, cat_bins = _deserialize_bin_table(meta, arrays, self._max_categories)
        prior_strength = _validate_nonneg_float(
            float(meta.get("prior_strength", self.prior_strength)),
            "prior_strength",
        )
        min_cat_waits = _validate_nonneg_int(int(meta.get("min_cat_waits", self.min_cat_waits)), "min_cat_waits")

        temp_waits = WaitStore(max_waits=self._waits.max_waits, max_categories=self._waits.max_categories)
        temp_waits.load_npz_arrays(meta, arrays, scale)

        self._global_bins = global_bins
        self._cat_bins = cat_bins
        self.prior_strength = prior_strength
        self.min_cat_waits = min_cat_waits
        self._restore_base_checkpoint(meta, arrays, online_adapt=online_adapt, latency_scale=scale)


class SessionMarkovPredictor(ProxyPredictor):
    """Combine Beta-shrunk priors with within-session recency-weighted 12-bin transitions.

    Initialize cross-session Beta prior and within-session Markov decay.

    Args:
        min_history: Minimum tool turns before non-pretrained predictions activate.
        default_p_long: Default probability returned during cold start.
        session_decay: Exponential decay factor per earlier turn in the session.
        session_prior_weight: Weight placed on the cross-session Beta prior.
        same_cat_boost: Multiplier for earlier turns matching the pending category.
        max_sessions: Maximum distinct session trajectories kept in LRU cache.
        online_adapt: Whether ``update_turn`` mutates state.

    Raises:
        ValueError: If the operation fails.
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

        self.session_decay = _validate_nonneg_float(session_decay, "session_decay")

        self.session_prior_weight = _validate_nonneg_float(session_prior_weight, "session_prior_weight")

        self.same_cat_boost = _validate_nonneg_float(same_cat_boost, "same_cat_boost")

        if type(max_sessions) is not int or max_sessions < 1:
            raise ValueError("max_sessions must be a positive integer")

        self.max_sessions = max_sessions

        self._base = BetaShrinkagePredictor(
            min_history=min_history,
            default_p_long=default_p_long,
            prior_strength=5.0,
            online_adapt=online_adapt,
        )
        self._session_history: OrderedDict[str, deque[tuple[str | None, int]]] = OrderedDict()

    def _record_turn(
        self,
        turn: TurnContext,
        categories: Sequence[str | None],
        append_tokens: int,
        wait_s: float | None,
    ) -> None:
        """Record turn.

        Args:
            turn: Turn being updated, if any.
            categories: Tool categories.
            append_tokens: Append tokens.
            wait_s: Observed tool wait in seconds.
        """
        self._waits.record(categories, wait_s)
        self._base._record_turn(categories, append_tokens, wait_s)
        self._n_seen = self._base._n_seen

        if not any(cat is not None for cat in categories) or not turn.session_id:
            return

        cat = categories[0] if len(categories) == 1 and categories[0] is not None else None

        history = self._session_history.get(turn.session_id)

        if history is None:
            history = deque(maxlen=_SESSION_HISTORY_MAXLEN)

            self._session_history[turn.session_id] = history

            while len(self._session_history) > self.max_sessions:
                self._session_history.popitem(last=False)
        else:
            self._session_history.move_to_end(turn.session_id)

        history.append((cat, bin_index(append_tokens)))

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Reset base priors and session buffers, then fit on offline turns.

        Args:
            turns: Ordered offline training turns.
        """
        validated = [validate_offline_turn(labeled) for labeled in turns]

        self._base._global_bins.fill(0.0)
        self._base._cat_bins.clear()
        self._base._waits.clear()
        self._base._n_seen = 0

        self._waits.clear()
        self._session_history.clear()
        self._n_seen = 0

        for labeled, (cats, append_tokens, wait_s) in zip(turns, validated, strict=True):
            self._record_turn(labeled.features, cats, append_tokens, wait_s)

    def predict_turn(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Blend cross-session prior with recent within-session bin transitions.

        Args:
            turn: Pre-return turn context.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Non-mutating ``Estimate`` for ``turn``.
        """
        if (cold := self._cold_start_estimate(turn)) is not None:
            return cold

        history = self._session_history.get(turn.session_id) if turn.session_id else None
        source, history_n = self._base.source_for(turn)
        waits, _ = self._waits.waits_for(turn.categories, min_cat=self._base.min_cat_waits)

        if not history:
            base_est = self._base.predict_turn(turn, threshold_tokens)
            return Estimate(base_est.p_long, waits, base_est.source, base_est.history_n)

        base_probs = self._base.predict_bin_probs(turn)
        current_cats = {cat for cat in turn.categories if cat is not None}
        num_bins = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        den = 0.0
        weight = 1.0

        for prev_cat, prev_bin in reversed(history):
            multiplier = self.same_cat_boost if prev_cat in current_cats else 1.0
            effective_w = weight * multiplier
            num_bins[prev_bin] += effective_w
            den += effective_w
            weight *= self.session_decay

        blended = (num_bins + self.session_prior_weight * base_probs) / (den + self.session_prior_weight)
        p_long = cdf_tail_prob(blended, threshold_tokens)
        return Estimate(p_long, waits, source, history_n)

    def update_turn(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Validate turn outcome and update base priors, session buffer, and waits unless frozen.

        Args:
            turn: Pre-return turn context.
            append_tokens: Observed resume append length in tokens.
            wait_s: Elapsed tool wait in seconds, or ``None``.
        """
        cats, tokens, valid_wait = validate_offline_turn(LabeledTurn(turn, append_tokens, wait_s))
        if not self.online_adapt:
            return
        self._record_turn(turn, cats, tokens, valid_wait)

    def save_checkpoint(self, path: str | Path) -> None:
        """Persist inner ``BetaShrinkagePredictor`` state and waits without session caches.

        Args:
            path: Destination checkpoint path.
        """
        meta, wait_arrays = self._base_checkpoint_state()
        cat_keys, bin_arrays = _serialize_bin_table(self._base._global_bins, self._base._cat_bins)

        meta.update(
            {
                "cat_keys": cat_keys,
                "prior_strength": float(self._base.prior_strength),
                "min_cat_waits": int(self._base.min_cat_waits),
                "session_decay": float(self.session_decay),
                "session_prior_weight": float(self.session_prior_weight),
                "same_cat_boost": float(self.same_cat_boost),
                "max_sessions": int(self.max_sessions),
            }
        )

        save_npz_checkpoint(path, meta, {**wait_arrays, **bin_arrays})

    def load_checkpoint(
        self, path: str | Path, *, online_adapt: bool | None = None, latency_scale: float = 1.0
    ) -> None:
        """Restore inner ``BetaShrinkagePredictor`` state and scaled waits, clearing session caches.

        Args:
            path: Checkpoint path created by ``save_checkpoint``.
            online_adapt: Optional override for live adaptation after loading.
            latency_scale: Finite, nonnegative multiplier applied to restored waits.

        Raises:
            ValueError: If the checkpoint or parameters are invalid.
        """
        scale = validate_wait(latency_scale)
        meta, arrays = load_npz_checkpoint(path, self.name)
        global_bins, cat_bins = _deserialize_bin_table(meta, arrays, self._base._max_categories)

        prior_strength = _validate_nonneg_float(
            float(meta.get("prior_strength", self._base.prior_strength)),
            "prior_strength",
        )
        min_cat_waits = _validate_nonneg_int(
            int(meta.get("min_cat_waits", self._base.min_cat_waits)),
            "min_cat_waits",
        )

        session_decay = _validate_nonneg_float(
            float(meta.get("session_decay", self.session_decay)),
            "session_decay",
        )
        session_prior_weight = _validate_nonneg_float(
            float(meta.get("session_prior_weight", self.session_prior_weight)),
            "session_prior_weight",
        )

        same_cat_boost = _validate_nonneg_float(
            float(meta.get("same_cat_boost", self.same_cat_boost)),
            "same_cat_boost",
        )
        max_sessions = int(meta.get("max_sessions", self.max_sessions))
        if max_sessions < 1:
            raise ValueError("max_sessions must be a positive integer")

        temp_waits = WaitStore(max_waits=self._waits.max_waits, max_categories=self._waits.max_categories)
        temp_waits.load_npz_arrays(meta, arrays, scale)

        self._base._global_bins = global_bins
        self._base._cat_bins = cat_bins
        self._base.prior_strength = prior_strength
        self._base.min_cat_waits = min_cat_waits

        self.session_decay = session_decay
        self.session_prior_weight = session_prior_weight
        self.same_cat_boost = same_cat_boost
        self.max_sessions = max_sessions

        self._session_history.clear()
        self._restore_base_checkpoint(meta, arrays, online_adapt=online_adapt, latency_scale=scale)
        self._base._n_seen = self._n_seen
        self._base._pretrained_loaded = True
        self._base.online_adapt = self.online_adapt
