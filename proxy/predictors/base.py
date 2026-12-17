"""Shared base classes, length-bin CDF helpers, wait buffers, and checkpoint I/O."""

from __future__ import annotations

import json
import math
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from proxy.predictor import (
    Estimate,
    Source,
    TurnContext,
    validate_history_file,
    validate_turn,
    validate_wait,
)

LENGTH_BINS: tuple[int, ...] = (0, 32, 64, 128, 256, 512, 768, 1024, 1536, 2048, 4096, 8192)
NUM_LENGTH_BINS = len(LENGTH_BINS)


@dataclass(frozen=True)
class LabeledTurn:
    """Pair pre-return turn context with observed resume outcome.

    Attributes:
        features: Pre-return turn context visible before resume.
        append_tokens: Appended token count observed when the turn resumed.
        wait_s: Elapsed tool wait in seconds, or ``None`` if unavailable.
    """

    features: TurnContext
    append_tokens: int
    wait_s: float | None = None


def bin_index(append_tokens: int) -> int:
    """Map an append token count to its index in ``LENGTH_BINS``.

    Args:
        append_tokens: Nonnegative integer append length in tokens.

    Returns:
        Integer bin index in ``0..NUM_LENGTH_BINS - 1``.
    """
    value = max(0, int(append_tokens))
    for idx in range(NUM_LENGTH_BINS - 1, -1, -1):
        if value >= LENGTH_BINS[idx]:
            return idx
    return 0


def cdf_tail_prob(bin_probs: Sequence[float] | np.ndarray, threshold_tokens: float) -> float:
    """Convert a binned probability vector into ``P(length >= threshold)``.

    Uses log-space linear interpolation inside the threshold's bin and
    exponential decay across the unbounded final bin.

    Args:
        bin_probs: Probability distribution aligned with ``LENGTH_BINS``.
        threshold_tokens: Inclusive append-length threshold ``L*_0``.

    Returns:
        Monotone tail probability clamped to ``[0.0, 1.0]``.
    """
    if threshold_tokens <= 0:
        return 1.0
    if math.isinf(threshold_tokens):
        return 0.0

    probs = np.asarray(bin_probs, dtype=np.float64)
    total = float(probs.sum())
    if total <= 0 or not math.isfinite(total):
        return 0.0
    probs = probs / total

    for idx, lo in enumerate(LENGTH_BINS):
        hi = LENGTH_BINS[idx + 1] if idx + 1 < NUM_LENGTH_BINS else None
        if hi is None:
            tail = float(probs[idx]) * math.exp(-(threshold_tokens - lo) / float(lo))
            return float(min(1.0, max(0.0, tail)))

        if threshold_tokens < hi:
            above = float(probs[idx + 1 :].sum())
            span = math.log1p(hi) - math.log1p(lo)
            frac = (math.log1p(hi) - math.log1p(threshold_tokens)) / max(1e-9, span)
            return float(min(1.0, max(0.0, above + float(probs[idx]) * frac)))

    return 0.0


def extract_primary_raw_text(turn: TurnContext) -> str:
    """Return a single combined text string for tool names and raw arguments.

    Args:
        turn: Pre-return turn context.

    Returns:
        Combined tool name and argument string for feature hashing.
    """
    chunks: list[str] = []
    for idx, call in enumerate(turn.tool_calls):
        name = call.get("name") or (turn.categories[idx] if idx < len(turn.categories) else "")
        if name:
            chunks.append(str(name))

        args = call.get("args")

        if isinstance(args, dict) and isinstance(args.get("command"), str):
            chunks.append(args["command"])

        elif isinstance(call.get("args_raw"), str) and call["args_raw"]:
            chunks.append(call["args_raw"])

        elif isinstance(args, dict) and args:
            chunks.append(json.dumps(args, sort_keys=True, ensure_ascii=True))

        elif isinstance(call.get("command_skeleton"), str) and call["command_skeleton"]:
            chunks.append(call["command_skeleton"])

        exes = call.get("executables")
        if isinstance(exes, (list, tuple)) and exes:
            chunks.append(" ".join(str(item) for item in exes))

    if not chunks:
        chunks.extend(str(cat) for cat in turn.categories if cat is not None)
    return " ".join(chunks)


class WaitStore:
    """Keep bounded global and per-category empirical wait histories.

    Initialize bounded deques and LRU category wait mapping.

    Args:
        max_waits: Maximum retained wait durations per bucket.
        max_categories: Maximum distinct category wait deques tracked.
    """

    def __init__(self, max_waits: int = 512, max_categories: int = 4096) -> None:
        self.max_waits = max_waits
        self.max_categories = max_categories
        self.global_waits: deque[float] = deque(maxlen=max_waits)
        self.cat_waits: OrderedDict[str, deque[float]] = OrderedDict()

    def clear(self) -> None:
        """Drop all stored global and per-category wait samples."""
        self.global_waits.clear()
        self.cat_waits.clear()

    def record(self, categories: Sequence[str | None], wait_s: float | None) -> None:
        """Append one validated wait sample to global and eligible category histories.

        Args:
            categories: Observation categories in order.
            wait_s: Wait duration in seconds, or ``None`` if unavailable.
        """
        if wait_s is None:
            return
        w = validate_wait(wait_s)
        self.global_waits.append(w)

        if len(categories) == 1 and categories[0] is not None:
            cat = categories[0]

            bucket = self.cat_waits.get(cat)

            if bucket is None:
                bucket = deque(maxlen=self.max_waits)

                self.cat_waits[cat] = bucket

                while len(self.cat_waits) > self.max_categories:
                    self.cat_waits.popitem(last=False)
            else:
                self.cat_waits.move_to_end(cat)

            bucket.append(w)

    def waits_for(self, categories: Sequence[str | None], *, min_cat: int = 3) -> tuple[tuple[float, ...], Source]:
        """Select per-category waits when populated, else global waits.

        Args:
            categories: Pending turn observation categories.
            min_cat: Minimum category samples before preferring category waits.

        Returns:
            Tuple of ``(waits_tuple, source_label)``.
        """
        for cat in categories:
            if cat is not None and cat in self.cat_waits and len(self.cat_waits[cat]) >= min_cat:
                return tuple(self.cat_waits[cat]), "category"
        return tuple(self.global_waits), "global"

    def to_npz_arrays(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Serialize bounded wait distributions into JSON metadata and float arrays.

        Returns:
            Result of to npz arrays.
        """
        keys = list(self.cat_waits.keys())
        counts = [len(self.cat_waits[k]) for k in keys]
        flat_vals: list[float] = []
        for k in keys:
            flat_vals.extend(self.cat_waits[k])

        meta = {"wait_cat_keys": keys, "wait_cat_counts": counts}
        arrays = {
            "wait_global": np.asarray(list(self.global_waits), dtype=np.float64),
            "wait_cat_vals": np.asarray(flat_vals, dtype=np.float64),
        }
        return meta, arrays

    def load_npz_arrays(self, meta: Mapping[str, Any], arrays: Mapping[str, np.ndarray], latency_scale: float) -> None:
        """Restore wait histories from checkpoint arrays scaled by ``latency_scale``.

        Args:
            meta: Agentic metadata, if present.
            arrays: Arrays.
            latency_scale: Latency scale applied to recorded waits.
        """
        scale = validate_wait(latency_scale)
        self.clear()

        if "wait_global" in arrays:
            for val in arrays["wait_global"].tolist():
                self.global_waits.append(validate_wait(float(val) * scale))

        keys = meta.get("wait_cat_keys") or []
        counts = meta.get("wait_cat_counts") or []
        flat_vals = arrays.get("wait_cat_vals")
        if not keys or flat_vals is None:
            return

        vals_list = flat_vals.tolist()
        offset = 0
        for key, count in zip(keys, counts, strict=True):
            n = int(count)
            bucket: deque[float] = deque(maxlen=self.max_waits)
            for raw_val in vals_list[offset : offset + n]:
                bucket.append(validate_wait(float(raw_val) * scale))
            self.cat_waits[str(key)] = bucket

            offset += n


def save_npz_checkpoint(path: str | Path, meta: dict[str, Any], arrays: Mapping[str, np.ndarray]) -> None:
    """Save predictor metadata and dense/sparse arrays without Python pickles.

    Args:
        path: Output ``.npz`` checkpoint path.
        meta: JSON-serializable metadata dictionary including ``predictor``.
        arrays: Mapping of named NumPy arrays to persist.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    meta_bytes = np.frombuffer(json.dumps(meta, ensure_ascii=True).encode("utf-8"), dtype=np.uint8)
    payload: dict[str, np.ndarray] = {"meta_json": meta_bytes, **{k: np.asarray(v) for k, v in arrays.items()}}
    np.savez_compressed(target, allow_pickle=False, **payload)


def load_npz_checkpoint(path: str | Path, expected_predictor: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load and validate an ``.npz`` checkpoint against ``expected_predictor``.

    Args:
        path: Checkpoint file created by ``save_npz_checkpoint``.
        expected_predictor: Registered name expected in ``meta['predictor']``.

    Returns:
        Tuple of parsed metadata dictionary and loaded NumPy array dictionary.

    Raises:
        ValueError: If the checkpoint is unreadable, corrupt, or from another predictor.
    """
    src = Path(path)
    if not src.is_file():
        raise ValueError(f"checkpoint not found: {src}")

    try:
        with np.load(src, allow_pickle=False) as archive:
            if "meta_json" not in archive.files:
                raise ValueError(f"{src}: missing checkpoint metadata")

            raw_meta = archive["meta_json"].tobytes().decode("utf-8")

            meta = json.loads(raw_meta)

            arrays = {key: np.array(archive[key], copy=True) for key in archive.files if key != "meta_json"}
    except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{src}: invalid checkpoint: {exc}") from exc

    if not isinstance(meta, dict) or meta.get("predictor") != expected_predictor:
        found = meta.get("predictor") if isinstance(meta, dict) else None
        raise ValueError(f"{src}: expected checkpoint for {expected_predictor!r}, found {found!r}")
    return meta, arrays


def validate_offline_turn(turn: LabeledTurn) -> tuple[list[str | None], int, float | None]:
    """Validate an offline labeled turn while allowing ``wait_s=None``.

    Args:
        turn: Turn being updated, if any.

    Returns:
        Result of validate offline turn.
    """
    wait_check = 0.0 if turn.wait_s is None else turn.wait_s
    categories, append_tokens, _ = validate_turn(turn.features.categories, turn.append_tokens, wait_check)
    return categories, append_tokens, None if turn.wait_s is None else validate_wait(turn.wait_s)


def has_tool(turn: TurnContext) -> bool:
    """Return whether any observation of ``turn`` is a tool call."""
    return any(category is not None for category in turn.categories)


def validate_scaled_waits(samples: np.ndarray, scale: float) -> np.ndarray:
    """Multiply stored wait samples by ``scale``.

    Args:
        samples: Wait samples in seconds.
        scale: Finite, nonnegative latency multiplier.

    Returns:
        The scaled samples as a float64 array.

    Raises:
        ValueError: If a scaled sample is not finite and nonnegative.
    """
    scaled = np.asarray(samples, dtype=np.float64) * scale
    if not np.all(np.isfinite(scaled)) or np.any(scaled < 0):
        raise ValueError("wait_s must be finite and nonnegative")
    return scaled


def record_lru_bin(table: OrderedDict[str, np.ndarray], key: str, target_bin: int, max_keys: int) -> None:
    """Count one observation in the bin histogram of ``key``, evicting the least recent key if full.

    Args:
        table: Recency-ordered map from key to length-bin counts.
        key: Table key.
        target_bin: Index into ``LENGTH_BINS``.
        max_keys: Maximum number of keys kept.
    """
    counts = table.get(key)
    if counts is None:
        counts = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        table[key] = counts
        while len(table) > max_keys:
            table.popitem(last=False)
    else:
        table.move_to_end(key)

    counts[target_bin] += 1.0


def pack_lru_table(table: OrderedDict[str, np.ndarray], width: int = NUM_LENGTH_BINS) -> tuple[list[str], np.ndarray]:
    """Convert a key to count-vector table into keys and a matrix, oldest key first.

    Args:
        table: Recency-ordered map from key to a vector of ``width`` counts.
        width: Length of each vector.

    Returns:
        The keys and a float64 matrix with one row per key.
    """
    keys = list(table)
    if not keys:
        return keys, np.zeros((0, width), dtype=np.float64)
    return keys, np.stack([table[key] for key in keys]).astype(np.float64)


def unpack_lru_table(
    keys: object, matrix: object, max_keys: int, width: int = NUM_LENGTH_BINS
) -> OrderedDict[str, np.ndarray]:
    """Rebuild a table written by ``pack_lru_table``, dropping the oldest keys beyond ``max_keys``.

    Args:
        keys: Table keys, oldest first.
        matrix: Count matrix with one row per key.
        max_keys: Maximum number of keys kept.
        width: Expected row length.

    Returns:
        The recency-ordered table.

    Raises:
        ValueError: If the keys are not strings or the matrix is misshapen, not finite, or negative.
    """
    if not isinstance(keys, list) or any(not isinstance(key, str) for key in keys):
        raise ValueError("table keys must be a list of strings")

    counts = np.array(matrix, dtype=np.float64, copy=True)
    if counts.shape != (len(keys), width) or not np.all(np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError("table counts have an invalid shape or values")

    table: OrderedDict[str, np.ndarray] = OrderedDict((key, row.copy()) for key, row in zip(keys, counts, strict=True))
    while len(table) > max_keys:
        table.popitem(last=False)
    return table


def state_array(state: Mapping[str, Any], key: str, shape: tuple[int, ...]) -> np.ndarray:
    """Return a copy of ``state[key]`` as float64 after checking its shape.

    Args:
        state: Design state.
        key: Entry name.
        shape: Required shape.

    Returns:
        The copied array.

    Raises:
        ValueError: If the array has another shape.
    """
    array = np.array(state[key], dtype=np.float64, copy=True)
    if array.shape != shape:
        raise ValueError(f"state {key!r} has shape {array.shape}, expected {shape}")
    return array


def nest_state(prefix: str, state: Mapping[str, Any]) -> dict[str, Any]:
    """Prefix every key of a child design's state, for use inside a composite's ``_state``.

    Args:
        prefix: Namespace such as ``"prior."``.
        state: The child's state.

    Returns:
        The state with prefixed keys.
    """
    return {f"{prefix}{key}": value for key, value in state.items()}


def unnest_state(prefix: str, state: Mapping[str, Any]) -> dict[str, Any]:
    """Select and unprefix the entries ``nest_state`` added, for a composite's ``_load_state``.

    Args:
        prefix: Namespace used by ``nest_state``.
        state: The composite's state.

    Returns:
        The child's state.
    """
    return {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)}


_SHARED_STATE_KEYS = frozenset({"n_seen", "wait_global", "wait_cat_keys", "wait_cat_counts", "wait_cat_vals"})
_WAIT_SAMPLE_KEYS = frozenset({"wait_global", "wait_cat_vals"})


class ProxyPredictor:
    """Run the steps every predictor shares and delegate the model to small hooks.

    The public methods are template methods. A design implements these hooks and
    never overrides the public methods:

    * ``_reset()``: set all design state to its untrained value. Constructors call it
      once, and ``fit_offline`` calls it before training.
    * ``_predict(turn, threshold_tokens)``: return an ``Estimate`` without mutating
      state.
    * ``_update(turn, append_tokens, wait_s)``: learn from one completed turn.
    * ``_fit(turns)``: optional. Train on all turns at once. The default replays
      ``_update`` over the tool turns in order, which suits online designs.
    * ``_state()`` and ``_load_state(state)``: convert design state to and from a flat
      dict. Values are NumPy arrays or JSON-able objects (numbers, strings, lists).
    * ``_cold_start_estimate(turn)``: optional. Override only to change the cold-start rule.

    The base guarantees to the hooks that:

    * Inputs are validated. ``turn.categories`` is a nonempty tuple of nonempty
      strings or ``None``, ``append_tokens`` is a nonnegative int, and ``wait_s`` is
      ``None`` or finite and nonnegative.
    * ``_predict`` runs only after the cold-start rule passed, so the turn has at
      least one tool category and, unless a checkpoint was loaded, more than
      ``min_history`` tool turns were seen.
    * ``_update`` and the default ``_fit`` see tool turns only, and never see an
      update the base skipped because ``online_adapt`` is false.
    * Waits and ``n_seen`` are recorded by the base before ``_update`` or ``_fit``
      runs, so hooks must not read them while learning. ``self._waits`` and
      ``self._n_seen`` are valid in ``_predict``.
    * ``_load_state`` receives exactly the keys ``_state()`` returns, with finite float
      arrays, and ``self.online_adapt`` already holds the final value.

    Checkpoints are written once here. The base stores ``n_seen`` and the wait
    samples next to ``_state()``, so those key names are reserved. A composite design
    nests a child's state with ``nest_state`` and restores it with ``unnest_state``.

    Args:
        min_history: Tool turns required before a trained-from-scratch predictor
            leaves the cold-start default.
        default_p_long: Tail probability returned during cold start.
        online_adapt: Whether live updates change the model.

    Raises:
        ValueError: If ``min_history`` or ``default_p_long`` is out of range.
    """

    name: str = "base"
    family: str = "base"
    supports_args: bool = False
    supports_assistant_text: bool = False

    def __init__(self, min_history: int = 20, default_p_long: float = 0.0, *, online_adapt: bool = True) -> None:
        if type(min_history) is not int or min_history < 0:
            raise ValueError("min_history must be a nonnegative integer")
        if type(default_p_long) not in (int, float) or not 0 <= default_p_long <= 1:
            raise ValueError("default_p_long must be between 0 and 1")

        self._min_history = min_history
        self._default_p_long = float(default_p_long)
        self.online_adapt = bool(online_adapt)
        self._n_seen = 0
        self._pretrained_loaded = False
        self._waits = WaitStore()

    def _reset(self) -> None:
        raise NotImplementedError(f"{type(self).__name__} must implement _reset")

    def _predict(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        raise NotImplementedError(f"{type(self).__name__} must implement _predict")

    def _update(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        raise NotImplementedError(f"{type(self).__name__} must implement _update")

    def _fit(self, turns: Sequence[LabeledTurn]) -> None:
        for labeled in turns:
            if has_tool(labeled.features):
                self._update(labeled.features, labeled.append_tokens, labeled.wait_s)

    def _state(self) -> dict[str, Any]:
        """Return the design state as a flat dict of arrays and JSON-able values."""
        raise NotImplementedError(f"{type(self).__name__} must implement _state")

    def _load_state(self, state: Mapping[str, Any]) -> None:
        """Replace the design state with one produced by ``_state``.

        Args:
            state: Flat dict with the keys of ``_state()``.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement _load_state")

    def _cold_start_estimate(self, turn: TurnContext) -> Estimate | None:
        """Return the default estimate while the predictor has too little history, else ``None``."""
        if not has_tool(turn):
            return Estimate(self._default_p_long, (), "default", self._n_seen)
        if not self._pretrained_loaded and self._n_seen <= self._min_history:
            return Estimate(self._default_p_long, (), "default", self._n_seen)
        return None

    def _record_shared(self, turn: TurnContext, wait_s: float | None) -> None:
        self._waits.record(turn.categories, wait_s)
        if has_tool(turn):
            self._n_seen += 1

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Discard all learned state and train on ``turns`` in order.

        Args:
            turns: Training turns in chronological order.

        Raises:
            ValueError: If any turn is invalid. Nothing changes in that case.
        """
        for labeled in turns:
            validate_offline_turn(labeled)

        self._n_seen = 0
        self._waits.clear()
        self._reset()
        for labeled in turns:
            self._record_shared(labeled.features, labeled.wait_s)
        self._fit(turns)

    def predict_turn(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Estimate ``P(append length >= threshold_tokens)`` and tool wait samples without mutation.

        Args:
            turn: Pre-return turn context.
            threshold_tokens: Inclusive append-length threshold, possibly infinite.

        Returns:
            The cold-start default while history is short, else the design's estimate.
        """
        if (cold := self._cold_start_estimate(turn)) is not None:
            return cold
        return self._predict(turn, threshold_tokens)

    def update_turn(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Learn from one completed turn unless the predictor is frozen.

        Args:
            turn: Pre-return turn context.
            append_tokens: Tokens the resume appended to the stored prefix.
            wait_s: Elapsed tool wait in seconds, or ``None`` if unavailable.

        Raises:
            ValueError: If the turn is invalid, even when the predictor is frozen.
        """
        validate_offline_turn(LabeledTurn(turn, append_tokens, wait_s))
        if not self.online_adapt:
            return

        self._record_shared(turn, wait_s)
        if has_tool(turn):
            self._update(turn, append_tokens, wait_s)

    def preload(self, path: str | Path, latency_scale: float = 1.0) -> dict[str, Any]:
        """Validate a history JSONL file, then train on it.

        A fresh predictor fits on the rows. A predictor restored from a checkpoint
        updates on them, or only records their waits when frozen.

        Args:
            path: Training-only history JSONL path.
            latency_scale: Finite, nonnegative multiplier applied to waits.

        Returns:
            Provenance metadata matching ``PredictorPreload``.
        """
        validated = validate_history_file(path, latency_scale)

        labeled = [
            LabeledTurn(
                features=TurnContext(
                    session_id=row.session_id,
                    turn_idx=row.turn_idx,
                    benchmark=row.benchmark,
                    categories=row.categories,
                    tool_calls=row.tool_calls,
                    prefix_tokens=row.prefix_tokens,
                    assistant_tokens=row.assistant_tokens,
                    assistant_text=row.assistant_text,
                ),
                append_tokens=row.append_tokens,
                wait_s=row.wait_s,
            )
            for row in validated.rows
        ]

        self._apply_preloaded_turns(labeled)
        return dict(validated.provenance)

    def _apply_preloaded_turns(self, turns: Sequence[LabeledTurn]) -> None:
        if not self._pretrained_loaded:
            self.fit_offline(turns)
        elif self.online_adapt:
            for labeled in turns:
                self.update_turn(labeled.features, labeled.append_tokens, labeled.wait_s)
        else:
            for labeled in turns:
                self._waits.record(labeled.features.categories, labeled.wait_s)

    def _checkpoint_state(self) -> dict[str, Any]:
        """Return ``_state()`` together with ``n_seen`` and the wait samples."""
        wait_meta, wait_arrays = self._waits.to_npz_arrays()
        return {"n_seen": int(self._n_seen), **wait_meta, **wait_arrays, **self._state()}

    def _restore_checkpoint_state(self, state: Mapping[str, Any]) -> None:
        """Restore what ``_checkpoint_state`` returned. Wait samples must already be scaled."""
        self._waits.load_npz_arrays(state, state, 1.0)
        self._n_seen = int(state["n_seen"])
        self._pretrained_loaded = True
        self._load_state({key: value for key, value in state.items() if key not in _SHARED_STATE_KEYS})

    def save_checkpoint(self, path: str | Path) -> None:
        """Write the predictor's learned state to an ``.npz`` file.

        Args:
            path: Destination path. Parent directories are created.
        """
        state = self._checkpoint_state()
        arrays = {key: value for key, value in state.items() if isinstance(value, np.ndarray)}
        meta = {key: value for key, value in state.items() if key not in arrays}
        save_npz_checkpoint(path, {"predictor": self.name, **meta}, arrays)

    def load_checkpoint(
        self, path: str | Path, *, online_adapt: bool | None = None, latency_scale: float = 1.0
    ) -> None:
        """Replace the predictor's learned state with a checkpoint.

        Args:
            path: Checkpoint written by ``save_checkpoint`` of the same predictor.
            online_adapt: New adaptation mode, or ``None`` to keep the current one.
            latency_scale: Finite, nonnegative multiplier applied to stored waits.

        Raises:
            ValueError: If the file is unreadable or belongs to another predictor, its keys
                differ from ``_state()``, a float array is not finite, or the scale is invalid.
        """
        scale = validate_wait(latency_scale)
        meta, arrays = load_npz_checkpoint(path, self.name)
        state = {**{k: v for k, v in meta.items() if k != "predictor"}, **arrays}

        expected = set(self._checkpoint_state())
        if set(state) != expected:
            missing, extra = sorted(expected - set(state)), sorted(set(state) - expected)
            raise ValueError(f"{path}: checkpoint keys differ from {self.name}: missing {missing}, unexpected {extra}")
        for key, array in arrays.items():
            if np.issubdtype(array.dtype, np.floating) and not np.all(np.isfinite(array)):
                raise ValueError(f"{path}: checkpoint array {key!r} is not finite")

        for key in state:
            if key.rpartition(".")[2] in _WAIT_SAMPLE_KEYS:
                state[key] = validate_scaled_waits(state[key], scale)

        if online_adapt is not None:
            self.online_adapt = bool(online_adapt)
        self._restore_checkpoint_state(state)

    def _base_checkpoint_state(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        wait_meta, wait_arrays = self._waits.to_npz_arrays()
        return {"predictor": self.name, "n_seen": int(self._n_seen), **wait_meta}, wait_arrays

    def _restore_base_checkpoint(
        self,
        meta: Mapping[str, Any],
        arrays: Mapping[str, np.ndarray],
        *,
        online_adapt: bool | None,
        latency_scale: float,
    ) -> None:
        if online_adapt is not None:
            self.online_adapt = bool(online_adapt)
        self._n_seen = int(meta.get("n_seen", 0))
        self._pretrained_loaded = True
        self._waits.load_npz_arrays(meta, arrays, latency_scale)
