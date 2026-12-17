"""Shared base classes, length-bin CDF helpers, wait buffers, and checkpoint I/O."""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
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


class ProxyPredictor(ABC):
    """Define the shared runtime, offline training, and checkpoint contract.

    Initialize cold-start thresholds and adaptation mode.

    Args:
        min_history: Minimum tool turns before non-pretrained predictions activate.
        default_p_long: Default tail probability returned during cold start.
        online_adapt: Whether live updates modify model parameters.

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

    def _cold_start_estimate(self, turn: TurnContext) -> Estimate | None:
        """Cold start estimate.

        Args:
            turn: Turn being updated, if any.

        Returns:
            Result of cold start estimate.
        """
        if not any(c is not None for c in turn.categories):
            return Estimate(self._default_p_long, (), "default", self._n_seen)
        if not self._pretrained_loaded and self._n_seen <= self._min_history:
            return Estimate(self._default_p_long, (), "default", self._n_seen)
        return None

    def predict(self, categories: Sequence[str | None], threshold_tokens: float) -> Estimate:
        """Predict using only category names by wrapping them into a minimal context.

        Args:
            categories: Tool categories.
            threshold_tokens: Threshold tokens.

        Returns:
            Result of predict.
        """
        turn = TurnContext(session_id="", turn_idx=0, benchmark="", categories=tuple(categories))
        return self.predict_turn(turn, threshold_tokens)

    def update(self, categories: Sequence[str | None], append_tokens: int, wait_s: float) -> None:
        """Update using only category names by wrapping them into a minimal context.

        Args:
            categories: Tool categories.
            append_tokens: Append tokens.
            wait_s: Observed tool wait in seconds.
        """
        validate_turn(categories, append_tokens, wait_s)
        turn = TurnContext(session_id="", turn_idx=0, benchmark="", categories=tuple(categories))
        self.update_turn(turn, append_tokens, wait_s)

    def preload(self, path: str | Path, latency_scale: float = 1.0) -> dict[str, Any]:
        """Atomically validate and ingest a history JSONL file.

        Args:
            path: Training-only history JSONL path.
            latency_scale: Finite, nonnegative multiplier applied to waits.

        Returns:
            Validated preload metadata dictionary matching ``PredictorPreload``.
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
        """Apply preloaded turns.

        Args:
            turns: Labeled turns to fit.
        """
        if self._pretrained_loaded:
            if self.online_adapt:
                for labeled in turns:
                    self.update_turn(labeled.features, labeled.append_tokens, labeled.wait_s)

            else:
                for labeled in turns:
                    self._waits.record(labeled.features.categories, labeled.wait_s)

        else:
            self.fit_offline(turns)

    def _base_checkpoint_state(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Base checkpoint state.

        Returns:
            Result of base checkpoint state.
        """
        wait_meta, wait_arrays = self._waits.to_npz_arrays()
        meta: dict[str, Any] = {
            "predictor": self.name,
            "n_seen": int(self._n_seen),
            **wait_meta,
        }
        return meta, wait_arrays

    def _restore_base_checkpoint(
        self,
        meta: Mapping[str, Any],
        arrays: Mapping[str, np.ndarray],
        *,
        online_adapt: bool | None,
        latency_scale: float,
    ) -> None:
        """Restore base checkpoint.

        Args:
            meta: Agentic metadata, if present.
            arrays: Arrays.
            online_adapt: Whether the model may keep adapting.
            latency_scale: Latency scale applied to recorded waits.
        """
        if online_adapt is not None:
            self.online_adapt = bool(online_adapt)
        self._n_seen = int(meta.get("n_seen", 0))
        self._pretrained_loaded = True
        self._waits.load_npz_arrays(meta, arrays, latency_scale)

    @abstractmethod
    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Train predictor parameters and wait buffers on offline labeled turns.

        Args:
            turns: Labeled turns to fit.
        """

    @abstractmethod
    def predict_turn(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Return a non-mutating ``Estimate`` for ``turn``.

        Args:
            turn: Turn being updated, if any.
            threshold_tokens: Threshold tokens.

        Returns:
            Result of predict turn.
        """

    @abstractmethod
    def update_turn(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Validate and ingest one completed turn's outcome.

        Args:
            turn: Turn being updated, if any.
            append_tokens: Append tokens.
            wait_s: Observed tool wait in seconds.
        """

    @abstractmethod
    def save_checkpoint(self, path: str | Path) -> None:
        """Persist trained predictor parameters and waits into an ``.npz`` file.

        Args:
            path: Path to the file.
        """

    @abstractmethod
    def load_checkpoint(
        self, path: str | Path, *, online_adapt: bool | None = None, latency_scale: float = 1.0
    ) -> None:
        """Load predictor parameters and scaled waits from an ``.npz`` checkpoint.

        Args:
            path: Path to the file.
            online_adapt: Whether the model may keep adapting.
            latency_scale: Latency scale applied to recorded waits.
        """
