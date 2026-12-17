"""Hybrid argument, session-state, stacking, and ensemble predictors for the proxy."""

from __future__ import annotations

import hashlib
import math
import re
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from proxy.predictor import Estimate, Source, TurnContext, validate_wait
from proxy.predictors.argument import (
    HashedLinearArgPredictor,
    SubcommandHierarchyPredictor,
    _pack_lru_bins,
    _unpack_lru_bins,
    extract_command_tokens,
)
from proxy.predictors.base import (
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
from proxy.predictors.classical import (
    GbdtResidualPredictor,
    NaiveBayesArgPredictor,
    PrequentialFeatureTracker,
    _pack_trees,
    _unpack_trees,
)
from proxy.predictors.neural import _EmpiricalBinPrior
from proxy.predictors.statistical import (
    SessionMarkovPredictor,
    _deserialize_bin_table,
    _serialize_bin_table,
)

__all__ = [
    "ArgSessionLinearPredictor",
    "GbdtTextStackPredictor",
    "OnlineHedgeEnsemblePredictor",
]

_WORD_RE = re.compile(r"[a-z0-9_]+")
_COLD_MILESTONES = (256, 1024)
_COLD_BUFFER_MAXLEN = 25_000
_NUM_HEDGE_EXPERTS = 5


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
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def _validate_positive_float(value: float, name: str) -> float:
    """Validate positive float.

    Args:
        value: Value to validate.
        name: Object name.

    Returns:
        Result of validate positive float.

    Raises:
        ValueError: If the operation fails.
    """
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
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


def _validate_positive_int(value: int, name: str) -> int:
    """Validate positive int.

    Args:
        value: Value to validate.
        name: Object name.

    Returns:
        Result of validate positive int.

    Raises:
        ValueError: If the operation fails.
    """
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _hash_feature(token: str, dim: int) -> int:
    """Hash feature.

    Args:
        token: Token.
        dim: Dim.

    Returns:
        Result of hash feature.
    """
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % dim


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Softmax.

    Args:
        logits: Logits.

    Returns:
        Result of softmax.
    """
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _tail_probs_at_refs(bin_probs: np.ndarray) -> tuple[float, float, float]:
    """Tail probs at refs.

    Args:
        bin_probs: Bin probs.

    Returns:
        Result of tail probs at refs.
    """
    vals = bin_probs.tolist()
    total = float(sum(vals))
    if total <= 0.0 or not math.isfinite(total):
        return 0.0, 0.0, 0.0

    # Reference thresholds 512, 1024, and 2048 align with LENGTH_BINS indices 5, 7, and 9.
    inv_total = 1.0 / total
    p512 = float(sum(vals[5:])) * inv_total
    p1024 = float(sum(vals[7:])) * inv_total
    p2048 = float(sum(vals[9:])) * inv_total

    return (
        min(1.0, max(0.0, p512)),
        min(1.0, max(0.0, p1024)),
        min(1.0, max(0.0, p2048)),
    )


def _prefix_state(
    prefix: str,
    meta: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Prefix state.

    Args:
        prefix: Prefix.
        meta: Agentic metadata, if present.
        arrays: Arrays.

    Returns:
        Result of prefix state.
    """
    return (
        {f"{prefix}{key}": value for key, value in meta.items()},
        {f"{prefix}{key}": np.asarray(value) for key, value in arrays.items()},
    )


def _unprefix_state(
    prefix: str,
    meta: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Unprefix state.

    Args:
        prefix: Prefix.
        meta: Agentic metadata, if present.
        arrays: Arrays.

    Returns:
        Result of unprefix state.
    """
    return (
        {key.removeprefix(prefix): value for key, value in meta.items() if key.startswith(prefix)},
        {key.removeprefix(prefix): value for key, value in arrays.items() if key.startswith(prefix)},
    )


def _pack_hashed_linear(
    prefix: str,
    predictor: HashedLinearArgPredictor,
    *,
    include_waits: bool,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Pack hashed linear.

    Args:
        prefix: Prefix.
        predictor: Token predictor.
        include_waits: Include waits.

    Returns:
        Result of pack hashed linear.
    """
    meta: dict[str, Any] = {
        "dim": int(predictor.dim),
        "lr": float(predictor.lr),
        "l2": float(predictor.l2),
        "n_seen": int(predictor._n_seen),
    }

    arrays: dict[str, np.ndarray] = {
        "weights": np.asarray(predictor.weights, dtype=np.float64),
        "bias": np.asarray(predictor.bias, dtype=np.float64),
    }

    if include_waits:
        wait_meta, wait_arrays = predictor._waits.to_npz_arrays()
        meta.update(wait_meta)
        arrays.update(wait_arrays)

    return _prefix_state(prefix, meta, arrays)


def _unpack_hashed_linear(
    prefix: str,
    meta: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    *,
    default_p_long: float,
    online_adapt: bool,
    latency_scale: float,
    include_waits: bool,
) -> HashedLinearArgPredictor:
    """Unpack hashed linear.

    Args:
        prefix: Prefix.
        meta: Agentic metadata, if present.
        arrays: Arrays.
        default_p_long: Default p long.
        online_adapt: Whether the model may keep adapting.
        latency_scale: Latency scale applied to recorded waits.
        include_waits: Include waits.

    Returns:
        Result of unpack hashed linear.

    Raises:
        ValueError: If the operation fails.
    """
    sub_meta, sub_arrays = _unprefix_state(prefix, meta, arrays)
    if "weights" not in sub_arrays or "bias" not in sub_arrays:
        raise ValueError(f"checkpoint missing {prefix}weights or {prefix}bias")

    weights = np.array(sub_arrays["weights"], dtype=np.float64, copy=True)
    bias = np.array(sub_arrays["bias"], dtype=np.float64, copy=True)
    dim = _validate_positive_int(int(sub_meta.get("dim", weights.shape[0])), f"{prefix}dim")
    if weights.shape != (dim, NUM_LENGTH_BINS) or not np.all(np.isfinite(weights)):
        raise ValueError(f"checkpoint has invalid {prefix}weights shape or values")

    if bias.shape != (NUM_LENGTH_BINS,) or not np.all(np.isfinite(bias)):
        raise ValueError(f"checkpoint has invalid {prefix}bias shape or values")

    lr = _validate_positive_float(float(sub_meta.get("lr", 0.2)), f"{prefix}lr")
    l2 = _validate_nonneg_float(float(sub_meta.get("l2", 1e-4)), f"{prefix}l2")
    n_seen = _validate_nonneg_int(int(sub_meta.get("n_seen", 0)), f"{prefix}n_seen")

    pred = HashedLinearArgPredictor(
        min_history=0,
        default_p_long=default_p_long,
        dim=dim,
        lr=lr,
        l2=l2,
        online_adapt=online_adapt,
    )

    if include_waits:
        pred._waits.load_npz_arrays(sub_meta, sub_arrays, latency_scale)

    acc_w_init = 0.25 if online_adapt else 1e-2
    acc_b_init = 0.05 if online_adapt else 1e-2
    pred.weights = weights
    pred.bias = bias

    pred.acc_w = np.full((dim, NUM_LENGTH_BINS), acc_w_init, dtype=np.float64)
    pred.acc_b = np.full(NUM_LENGTH_BINS, acc_b_init, dtype=np.float64)
    pred._n_seen = n_seen
    pred._pretrained_loaded = True
    return pred


def _pack_naive_bayes(
    prefix: str,
    predictor: NaiveBayesArgPredictor,
    *,
    include_waits: bool,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Pack naive bayes.

    Args:
        prefix: Prefix.
        predictor: Token predictor.
        include_waits: Include waits.

    Returns:
        Result of pack naive bayes.
    """
    meta: dict[str, Any] = {
        "dim": int(predictor.dim),
        "alpha": float(predictor.alpha),
        "temp": float(predictor.temp),
        "n_seen": int(predictor._n_seen),
    }

    arrays: dict[str, np.ndarray] = {
        "class_counts": predictor._class_counts.astype(np.float64, copy=True),
        "token_counts": predictor._token_counts.astype(np.float64, copy=True),
        "total_tokens": predictor._total_tokens.astype(np.float64, copy=True),
    }

    if include_waits:
        wait_meta, wait_arrays = predictor._waits.to_npz_arrays()
        meta.update(wait_meta)
        arrays.update(wait_arrays)

    return _prefix_state(prefix, meta, arrays)


def _unpack_naive_bayes(
    prefix: str,
    meta: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    *,
    default_p_long: float,
    online_adapt: bool,
    latency_scale: float,
    include_waits: bool,
) -> NaiveBayesArgPredictor:
    """Unpack naive bayes.

    Args:
        prefix: Prefix.
        meta: Agentic metadata, if present.
        arrays: Arrays.
        default_p_long: Default p long.
        online_adapt: Whether the model may keep adapting.
        latency_scale: Latency scale applied to recorded waits.
        include_waits: Include waits.

    Returns:
        Result of unpack naive bayes.

    Raises:
        ValueError: If the operation fails.
    """
    sub_meta, sub_arrays = _unprefix_state(prefix, meta, arrays)
    for key in ("class_counts", "token_counts", "total_tokens"):
        if key not in sub_arrays:
            raise ValueError(f"checkpoint missing {prefix}{key}")

    dim = _validate_positive_int(int(sub_meta.get("dim", 2048)), f"{prefix}dim")
    alpha = _validate_positive_float(float(sub_meta.get("alpha", 0.5)), f"{prefix}alpha")
    temp = _validate_nonneg_float(float(sub_meta.get("temp", 0.35)), f"{prefix}temp")
    n_seen = _validate_nonneg_int(int(sub_meta.get("n_seen", 0)), f"{prefix}n_seen")

    class_counts = np.array(sub_arrays["class_counts"], dtype=np.float64, copy=True)

    token_counts = np.array(sub_arrays["token_counts"], dtype=np.float64, copy=True)

    total_tokens = np.array(sub_arrays["total_tokens"], dtype=np.float64, copy=True)

    if (
        class_counts.shape != (NUM_LENGTH_BINS,)
        or token_counts.shape != (NUM_LENGTH_BINS, dim)
        or total_tokens.shape != (NUM_LENGTH_BINS,)
    ):
        raise ValueError(f"checkpoint has invalid {prefix}NaiveBayes array shapes")

    invalid_counts = (
        not np.all(np.isfinite(class_counts))
        or np.any(class_counts < 0.0)
        or not np.all(np.isfinite(token_counts))
        or np.any(token_counts < 0.0)
        or not np.all(np.isfinite(total_tokens))
        or np.any(total_tokens < 0.0)
    )

    if invalid_counts:
        raise ValueError(f"checkpoint has non-finite or negative {prefix}NaiveBayes counts")

    pred = NaiveBayesArgPredictor(
        min_history=0,
        default_p_long=default_p_long,
        dim=dim,
        alpha=alpha,
        temp=temp,
        online_adapt=online_adapt,
    )

    if include_waits:
        pred._waits.load_npz_arrays(sub_meta, sub_arrays, latency_scale)

    pred._class_counts = class_counts
    pred._token_counts = token_counts
    pred._total_tokens = total_tokens
    pred._n_seen = n_seen
    pred._pretrained_loaded = True
    return pred


def _pack_subcommand_hierarchy(
    prefix: str,
    predictor: SubcommandHierarchyPredictor,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Pack subcommand hierarchy.

    Args:
        prefix: Prefix.
        predictor: Token predictor.

    Returns:
        Result of pack subcommand hierarchy.
    """
    wait_meta, wait_arrays = predictor._waits.to_npz_arrays()
    coarse_keys, coarse_matrix = _pack_lru_bins("coarse", predictor._coarse_bins)
    fine_keys, fine_matrix = _pack_lru_bins("fine", predictor._fine_bins)

    meta: dict[str, Any] = {
        **wait_meta,
        "n_seen": int(predictor._n_seen),
        "m_coarse": float(predictor.m_coarse),
        "m_fine": float(predictor.m_fine),
        "coarse_keys": coarse_keys,
        "fine_keys": fine_keys,
    }

    arrays: dict[str, np.ndarray] = {
        **wait_arrays,
        "global_bins": np.asarray(predictor._global_bins, dtype=np.float64),
        "coarse_bins": coarse_matrix,
        "fine_bins": fine_matrix,
    }
    return _prefix_state(prefix, meta, arrays)


def _unpack_subcommand_hierarchy(
    prefix: str,
    meta: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    *,
    default_p_long: float,
    online_adapt: bool,
    latency_scale: float,
) -> SubcommandHierarchyPredictor:
    """Unpack subcommand hierarchy.

    Args:
        prefix: Prefix.
        meta: Agentic metadata, if present.
        arrays: Arrays.
        default_p_long: Default p long.
        online_adapt: Whether the model may keep adapting.
        latency_scale: Latency scale applied to recorded waits.

    Returns:
        Result of unpack subcommand hierarchy.

    Raises:
        ValueError: If the operation fails.
    """
    sub_meta, sub_arrays = _unprefix_state(prefix, meta, arrays)
    if "global_bins" not in sub_arrays:
        raise ValueError(f"checkpoint missing {prefix}global_bins")

    global_bins = np.array(sub_arrays["global_bins"], dtype=np.float64, copy=True)
    if global_bins.shape != (NUM_LENGTH_BINS,) or not np.all(np.isfinite(global_bins)) or np.any(global_bins < 0.0):
        raise ValueError(f"checkpoint has invalid {prefix}global_bins")

    m_coarse = _validate_nonneg_float(float(sub_meta.get("m_coarse", 5.0)), f"{prefix}m_coarse")
    m_fine = _validate_nonneg_float(float(sub_meta.get("m_fine", 4.0)), f"{prefix}m_fine")
    n_seen = _validate_nonneg_int(int(sub_meta.get("n_seen", 0)), f"{prefix}n_seen")

    pred = SubcommandHierarchyPredictor(
        min_history=0,
        default_p_long=default_p_long,
        m_coarse=m_coarse,
        m_fine=m_fine,
        online_adapt=online_adapt,
    )
    pred._coarse_bins = _unpack_lru_bins(sub_meta, sub_arrays, "coarse_keys", "coarse_bins", pred._max_keys)

    pred._fine_bins = _unpack_lru_bins(sub_meta, sub_arrays, "fine_keys", "fine_bins", pred._max_keys)
    pred._waits.load_npz_arrays(sub_meta, sub_arrays, latency_scale)

    pred._global_bins = global_bins
    pred._n_seen = n_seen
    pred._pretrained_loaded = True
    return pred


def _pack_session_markov(
    prefix: str,
    predictor: SessionMarkovPredictor,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Pack session markov.

    Args:
        prefix: Prefix.
        predictor: Token predictor.

    Returns:
        Result of pack session markov.
    """
    wait_meta, wait_arrays = predictor._waits.to_npz_arrays()
    cat_keys, bin_arrays = _serialize_bin_table(predictor._base._global_bins, predictor._base._cat_bins)

    meta: dict[str, Any] = {
        **wait_meta,
        "n_seen": int(predictor._n_seen),
        "cat_keys": cat_keys,
        "prior_strength": float(predictor._base.prior_strength),
        "min_cat_waits": int(predictor._base.min_cat_waits),
        "session_decay": float(predictor.session_decay),
        "session_prior_weight": float(predictor.session_prior_weight),
        "same_cat_boost": float(predictor.same_cat_boost),
        "max_sessions": int(predictor.max_sessions),
    }

    arrays = {**wait_arrays, **bin_arrays}
    return _prefix_state(prefix, meta, arrays)


def _unpack_session_markov(
    prefix: str,
    meta: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    *,
    default_p_long: float,
    online_adapt: bool,
    latency_scale: float,
) -> SessionMarkovPredictor:
    """Unpack session markov.

    Args:
        prefix: Prefix.
        meta: Agentic metadata, if present.
        arrays: Arrays.
        default_p_long: Default p long.
        online_adapt: Whether the model may keep adapting.
        latency_scale: Latency scale applied to recorded waits.

    Returns:
        Result of unpack session markov.
    """
    sub_meta, sub_arrays = _unprefix_state(prefix, meta, arrays)
    n_seen = _validate_nonneg_int(int(sub_meta.get("n_seen", 0)), f"{prefix}n_seen")
    prior_strength = _validate_nonneg_float(float(sub_meta.get("prior_strength", 5.0)), f"{prefix}prior_strength")
    min_cat_waits = _validate_nonneg_int(int(sub_meta.get("min_cat_waits", 3)), f"{prefix}min_cat_waits")

    session_decay = _validate_nonneg_float(float(sub_meta.get("session_decay", 0.7)), f"{prefix}session_decay")
    session_prior_weight = _validate_nonneg_float(
        float(sub_meta.get("session_prior_weight", 1.5)),
        f"{prefix}session_prior_weight",
    )
    same_cat_boost = _validate_nonneg_float(float(sub_meta.get("same_cat_boost", 2.0)), f"{prefix}same_cat_boost")

    max_sessions = _validate_positive_int(int(sub_meta.get("max_sessions", 2048)), f"{prefix}max_sessions")

    pred = SessionMarkovPredictor(
        min_history=0,
        default_p_long=default_p_long,
        session_decay=session_decay,
        session_prior_weight=session_prior_weight,
        same_cat_boost=same_cat_boost,
        max_sessions=max_sessions,
        online_adapt=online_adapt,
    )

    global_bins, cat_bins = _deserialize_bin_table(sub_meta, sub_arrays, pred._base._max_categories)
    pred._waits.load_npz_arrays(sub_meta, sub_arrays, latency_scale)

    pred._base._global_bins = global_bins
    pred._base._cat_bins = cat_bins
    pred._base.prior_strength = prior_strength
    pred._base.min_cat_waits = min_cat_waits
    pred._base._n_seen = n_seen
    pred._base._pretrained_loaded = True

    pred._n_seen = n_seen
    pred._pretrained_loaded = True
    return pred


def _pack_gbdt(
    prefix: str,
    predictor: GbdtResidualPredictor,
    *,
    include_substate: bool,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Pack gbdt.

    Args:
        prefix: Prefix.
        predictor: Token predictor.
        include_substate: Include substate.

    Returns:
        Result of pack gbdt.
    """
    meta: dict[str, Any] = {
        "n_seen": int(predictor._n_seen),
        "base_score": float(predictor._base_score),
        "lr": float(predictor.lr),
        "ewma_bias": float(predictor._ewma_bias),
        "resid_std": float(predictor._resid_std),
        "fitted": bool(predictor._fitted),
        "from_offline": bool(predictor._from_offline),
        "n_trees": int(predictor.n_trees),
        "max_depth": int(predictor.max_depth),
    }

    meta.update({"min_leaf": int(predictor.min_leaf), "seed": int(predictor.seed)})

    arrays: dict[str, np.ndarray] = {
        **_pack_trees(predictor._trees),
        "sorted_residuals": np.asarray(predictor._residuals, dtype=np.float64),
    }

    if include_substate:
        wait_meta, wait_arrays = predictor._waits.to_npz_arrays()
        fb_meta, fb_arrays = predictor._fallback.to_npz_arrays()
        tr_meta, tr_arrays = predictor._tracker.to_npz_arrays()
        meta.update({**wait_meta, **fb_meta, **tr_meta})
        arrays.update({**wait_arrays, **fb_arrays, **tr_arrays})

    return _prefix_state(prefix, meta, arrays)


def _unpack_gbdt(
    prefix: str,
    meta: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    *,
    default_p_long: float,
    online_adapt: bool,
    latency_scale: float,
    include_substate: bool,
) -> GbdtResidualPredictor:
    """Unpack gbdt.

    Args:
        prefix: Prefix.
        meta: Agentic metadata, if present.
        arrays: Arrays.
        default_p_long: Default p long.
        online_adapt: Whether the model may keep adapting.
        latency_scale: Latency scale applied to recorded waits.
        include_substate: Include substate.

    Returns:
        Result of unpack gbdt.

    Raises:
        ValueError: If the operation fails.
    """
    sub_meta, sub_arrays = _unprefix_state(prefix, meta, arrays)
    if "sorted_residuals" not in sub_arrays:
        raise ValueError(f"checkpoint missing {prefix}sorted_residuals")

    trees = _unpack_trees(sub_arrays)
    residuals_arr = np.asarray(sub_arrays["sorted_residuals"], dtype=np.float64)
    if residuals_arr.ndim != 1 or not np.all(np.isfinite(residuals_arr)):
        raise ValueError(f"checkpoint has invalid {prefix}sorted_residuals")

    n_seen = _validate_nonneg_int(int(sub_meta.get("n_seen", 0)), f"{prefix}n_seen")
    n_trees = _validate_positive_int(int(sub_meta.get("n_trees", len(trees) or 35)), f"{prefix}n_trees")
    max_depth = _validate_positive_int(int(sub_meta.get("max_depth", 3)), f"{prefix}max_depth")
    min_leaf = _validate_positive_int(int(sub_meta.get("min_leaf", 20)), f"{prefix}min_leaf")

    lr = _validate_positive_float(float(sub_meta.get("lr", 0.12)), f"{prefix}lr")
    seed = int(sub_meta.get("seed", 17))

    base_score = float(sub_meta.get("base_score", 0.0))
    ewma_bias = float(sub_meta.get("ewma_bias", 0.0))
    resid_std = float(sub_meta.get("resid_std", 1.0))
    if not math.isfinite(base_score) or not math.isfinite(ewma_bias) or not math.isfinite(resid_std):
        raise ValueError(f"checkpoint has non-finite {prefix}GBDT scalars")

    pred = GbdtResidualPredictor(
        min_history=0,
        default_p_long=default_p_long,
        n_trees=n_trees,
        max_depth=max_depth,
        lr=lr,
        min_leaf=min_leaf,
        seed=seed,
        online_adapt=online_adapt,
    )

    if include_substate:
        fallback = _EmpiricalBinPrior(prior_strength=5.0)
        fallback.load_npz_arrays(sub_meta, sub_arrays)
        tracker = PrequentialFeatureTracker()
        tracker.load_npz_arrays(sub_meta, sub_arrays)
        tracker.reset_sessions()

        pred._waits.load_npz_arrays(sub_meta, sub_arrays, latency_scale)
        pred._fallback = fallback
        pred._tracker = tracker

    pred._trees = trees
    pred._base_score = base_score
    pred._ewma_bias = ewma_bias
    pred._residuals = sorted(float(v) for v in residuals_arr)
    pred._resid_std = max(0.5, resid_std)

    pred._fitted = bool(sub_meta.get("fitted", len(trees) > 0))
    pred._from_offline = bool(sub_meta.get("from_offline", pred._fitted))
    pred._n_seen = n_seen
    pred._pretrained_loaded = True
    return pred


@dataclass
class _SessionLinearState:
    """Compact causal per-session state for ``ArgSessionLinearPredictor``."""

    last_bin: int | None = None
    prev2_bin: int | None = None
    last_cat: str | None = None
    cat_last_bin: dict[str, int] = field(default_factory=dict)


class ArgSessionLinearPredictor(ProxyPredictor):
    """Unified AdaGrad 12-bin softmax over arguments, assistant text, and session state.

    Initialize unified hashed linear parameters and bounded session state.

    Args:
        min_history: Minimum tool turns before non-pretrained predictions activate.
        default_p_long: Default probability returned during cold start.
        dim: Hash bucket dimension for feature indices.
        lr: AdaGrad learning rate.
        l2: L2 weight decay applied to active feature weights.
        max_sessions: Maximum number of active sessions tracked in LRU order.
        online_adapt: Whether ``update_turn`` mutates weights and waits.
    """

    name = "hybrid_arg_session_linear"
    family = "hybrid"
    supports_args = True
    supports_assistant_text = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        dim: int = 4096,
        lr: float = 0.18,
        l2: float = 1e-4,
        max_sessions: int = 2048,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.dim = _validate_positive_int(dim, "dim")
        self.lr = _validate_positive_float(lr, "lr")
        self.l2 = _validate_nonneg_float(l2, "l2")
        self.max_sessions = _validate_nonneg_int(max_sessions, "max_sessions")

        self.weights = np.zeros((self.dim, NUM_LENGTH_BINS), dtype=np.float64)
        self.bias = np.zeros(NUM_LENGTH_BINS, dtype=np.float64)
        self.acc_w = np.full((self.dim, NUM_LENGTH_BINS), 1e-2, dtype=np.float64)
        self.acc_b = np.full(NUM_LENGTH_BINS, 1e-2, dtype=np.float64)
        self._sessions: OrderedDict[str, _SessionLinearState] = OrderedDict()

    def _feature_tokens(self, turn: TurnContext) -> list[str]:
        """Feature tokens.

        Args:
            turn: Turn being updated, if any.

        Returns:
            Result of feature tokens.
        """
        tokens = [f"arg:{tok}" for tok in extract_command_tokens(turn)]

        text = (turn.assistant_text or "").strip().lower()[:500]
        if text:
            words = _WORD_RE.findall(text)[:80]
            tokens.extend(f"asst:u:{w}" for w in words)
            tokens.extend(f"asst:b:{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
            tokens.append(f"asst:tlen:{int(math.log1p(len(text)))}")

        if turn.assistant_tokens is not None:
            tokens.append(f"asst:alen:{min(20, int(math.log1p(max(0, turn.assistant_tokens))))}")
        else:
            tokens.append("asst:alen:none")

        tidx_bucket = min(15, int(math.log1p(max(0, turn.turn_idx)) * 2.0))
        tokens.append(f"sess:tidx:{tidx_bucket}")
        if turn.prefix_tokens is not None:
            tokens.append(f"sess:pref:{min(20, int(math.log1p(max(0, turn.prefix_tokens))))}")
        else:
            tokens.append("sess:pref:none")

        state = self._sessions.get(turn.session_id) if turn.session_id else None
        if state is None or state.last_bin is None:
            tokens.append("sess:prev:none")
            return tokens

        tokens.append(f"sess:prev:{state.last_bin}")
        tokens.append(f"sess:prev_long:{int(state.last_bin >= 7)}")
        if state.prev2_bin is not None:
            tokens.append(f"sess:trans:{state.prev2_bin}->{state.last_bin}")

        cats = [c for c in turn.categories if c is not None]

        primary_cat = cats[0] if cats else None

        if primary_cat is not None:
            cat_prev = state.cat_last_bin.get(primary_cat)

            if cat_prev is not None:
                tokens.append(f"sess:cat_prev:{cat_prev}")

                tokens.append(f"sess:cat_pair:{primary_cat}:{cat_prev}")
            else:
                tokens.append("sess:cat_prev:none")

            if state.last_cat is not None:
                tokens.append(f"sess:cat_trans:{state.last_cat}->{primary_cat}:{state.last_bin}")

        return tokens

    def indices_for(self, turn: TurnContext) -> list[int]:
        """Compute hashed feature indices in ``0..dim - 1`` for ``turn``.

        Args:
            turn: Pre-return turn context.

        Returns:
            List of hashed feature bucket indices without mutating state.
        """
        return [_hash_feature(tok, self.dim) for tok in self._feature_tokens(turn)]

    def _predict_probs_from_indices(self, indices: Sequence[int]) -> np.ndarray:
        """Predict probs from indices.

        Args:
            indices: Selected positions.

        Returns:
            Result of predict probs from indices.
        """
        logits = self.bias.copy()
        if indices:
            logits += self.weights[list(indices)].sum(axis=0)
        return _softmax(logits)

    def predict_bin_probs(self, turn: TurnContext) -> np.ndarray:
        """Return the 12-bin softmax probability vector for ``turn`` without mutation.

        Args:
            turn: Pre-return turn context.

        Returns:
            Normalized 12-bin probability vector aligned with ``LENGTH_BINS``.
        """
        return self._predict_probs_from_indices(self.indices_for(turn))

    def _step_indices(self, indices: Sequence[int], target_bin: int) -> None:
        """Step indices.

        Args:
            indices: Selected positions.
            target_bin: Target bin.
        """
        grad = self._predict_probs_from_indices(indices)
        grad[target_bin] -= 1.0

        self.acc_b += grad * grad
        self.bias -= (self.lr / np.sqrt(self.acc_b)) * grad

        if indices:
            uniq = np.array(sorted(set(indices)), dtype=np.int64)
            w_sub = self.weights[uniq]
            g_w = grad[None, :] + self.l2 * w_sub
            self.acc_w[uniq] += g_w * g_w
            self.weights[uniq] = w_sub - (self.lr / np.sqrt(self.acc_w[uniq])) * g_w

    def _advance_session(self, turn: TurnContext, target_bin: int) -> None:
        """Advance session.

        Args:
            turn: Turn being updated, if any.
            target_bin: Target bin.
        """
        if self.max_sessions <= 0 or not turn.session_id:
            return

        cats = [c for c in turn.categories if c is not None]
        primary_cat = cats[0] if cats else None
        state = self._sessions.get(turn.session_id)
        if state is None:
            state = _SessionLinearState()
            self._sessions[turn.session_id] = state
        else:
            self._sessions.move_to_end(turn.session_id)

        state.prev2_bin = state.last_bin
        state.last_bin = target_bin
        state.last_cat = primary_cat
        if primary_cat is not None:
            state.cat_last_bin[primary_cat] = target_bin

        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Pre-extract causal session features once, then run two shuffled epochs.

        Args:
            turns: Chronological labeled training turns.
        """
        validated = [(t, *validate_offline_turn(t)) for t in turns]
        if self._pretrained_loaded and not self.online_adapt:
            return
        if self._pretrained_loaded and self.online_adapt:
            for labeled, _, tokens_val, wait_val in validated:
                self.update_turn(labeled.features, tokens_val, wait_val)
            return

        self.weights.fill(0.0)
        self.bias.fill(0.0)
        self.acc_w.fill(1e-2)
        self.acc_b.fill(1e-2)
        self._sessions.clear()
        self._waits.clear()
        self._n_seen = 0

        samples: list[tuple[list[int], int]] = []
        for labeled, cats, append_tokens, wait_s in validated:
            self._waits.record(cats, wait_s)
            if not any(c is not None for c in cats):
                continue

            target_bin = bin_index(append_tokens)
            indices = self.indices_for(labeled.features)
            samples.append((indices, target_bin))
            self._advance_session(labeled.features, target_bin)
            self._n_seen += 1

        if not samples:
            return

        rng = np.random.default_rng(17)
        for _ in range(2):
            perm = rng.permutation(len(samples))
            for idx in perm:
                feat_idx, target_bin = samples[int(idx)]
                self._step_indices(feat_idx, target_bin)

    def predict_turn(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Predict tail probability without mutating weights or session state.

        Args:
            turn: Pre-return turn context.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Non-mutating ``Estimate`` for ``turn``.
        """
        if (cold := self._cold_start_estimate(turn)) is not None:
            return cold
        if self._n_seen == 0:
            return Estimate(self._default_p_long, (), "default", 0)

        probs = self.predict_bin_probs(turn)
        p_long = cdf_tail_prob(probs, threshold_tokens)
        waits, _ = self._waits.waits_for(turn.categories)
        cats = [cat for cat in turn.categories if cat is not None]
        source: Source = "category" if cats else "global"
        return Estimate(p_long, waits, source, self._n_seen)

    def update_turn(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Validate turn outcome and update AdaGrad weights, session history, and waits.

        Args:
            turn: Pre-return turn context for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Elapsed tool wait in seconds, or ``None``.
        """
        cats, tokens_val, valid_wait = validate_offline_turn(LabeledTurn(turn, append_tokens, wait_s))
        if not self.online_adapt:
            return

        self._waits.record(cats, valid_wait)
        if not any(c is not None for c in cats):
            return

        indices = self.indices_for(turn)
        target_bin = bin_index(tokens_val)
        self._step_indices(indices, target_bin)
        self._advance_session(turn, target_bin)
        self._n_seen += 1

    def save_checkpoint(self, path: str | Path) -> None:
        """Persist weights, bias, hyperparameters, and wait histories into ``.npz``.

        Args:
            path: Destination ``.npz`` checkpoint path.
        """
        meta, wait_arrays = self._base_checkpoint_state()

        meta.update(
            {
                "dim": int(self.dim),
                "lr": float(self.lr),
                "l2": float(self.l2),
                "max_sessions": int(self.max_sessions),
                "min_history": int(self._min_history),
                "default_p_long": float(self._default_p_long),
            }
        )

        arrays = {
            **wait_arrays,
            "weights": np.asarray(self.weights, dtype=np.float64),
            "bias": np.asarray(self.bias, dtype=np.float64),
        }
        save_npz_checkpoint(path, meta, arrays)

    def load_checkpoint(
        self, path: str | Path, *, online_adapt: bool | None = None, latency_scale: float = 1.0
    ) -> None:
        """Restore weights, bias, hyperparameters, and scaled waits from ``.npz``.

        Resets AdaGrad accumulators and clears session history when
        ``online_adapt`` is active after loading.

        Args:
            path: Checkpoint path created by ``save_checkpoint``.
            online_adapt: Optional override for live adaptation after loading.
            latency_scale: Finite, nonnegative multiplier applied to restored waits.

        Raises:
            ValueError: If the checkpoint, arrays, or parameters are invalid.
        """
        scale = validate_wait(latency_scale)
        meta, arrays = load_npz_checkpoint(path, self.name)
        if "weights" not in arrays or "bias" not in arrays:
            raise ValueError("checkpoint missing weights or bias")

        weights = np.array(arrays["weights"], dtype=np.float64, copy=True)

        bias = np.array(arrays["bias"], dtype=np.float64, copy=True)

        dim = _validate_positive_int(int(meta.get("dim", weights.shape[0])), "dim")

        if weights.shape != (dim, NUM_LENGTH_BINS) or not np.all(np.isfinite(weights)):
            raise ValueError("checkpoint has invalid weights shape or values")

        if bias.shape != (NUM_LENGTH_BINS,) or not np.all(np.isfinite(bias)):
            raise ValueError("checkpoint has invalid bias shape or values")

        lr = _validate_positive_float(float(meta.get("lr", self.lr)), "lr")
        l2 = _validate_nonneg_float(float(meta.get("l2", self.l2)), "l2")
        max_sessions = _validate_nonneg_int(int(meta.get("max_sessions", self.max_sessions)), "max_sessions")

        temp_waits = WaitStore(max_waits=self._waits.max_waits, max_categories=self._waits.max_categories)
        temp_waits.load_npz_arrays(meta, arrays, scale)

        effective_adapt = self.online_adapt if online_adapt is None else bool(online_adapt)
        acc_w_init = 0.25 if effective_adapt else 1e-2
        acc_b_init = 0.05 if effective_adapt else 1e-2

        self.dim = dim
        self.lr = lr
        self.l2 = l2
        self.max_sessions = max_sessions

        self.weights = weights
        self.bias = bias
        self.acc_w = np.full((dim, NUM_LENGTH_BINS), acc_w_init, dtype=np.float64)
        self.acc_b = np.full(NUM_LENGTH_BINS, acc_b_init, dtype=np.float64)
        self._sessions.clear()
        self._restore_base_checkpoint(meta, arrays, online_adapt=online_adapt, latency_scale=scale)


class GbdtTextStackPredictor(ProxyPredictor):
    """Leak-free two-stage prequential stack feeding Stage-1 tails into GBDT.

    Initialize Stage-1 predictors, prequential tracker, and Stage-2 GBDT.

    Args:
        min_history: Minimum tool turns before non-pretrained predictions activate.
        default_p_long: Default probability returned during cold start.
        n_trees: Number of boosting rounds for Stage-2 GBDT.
        max_depth: Maximum depth of each Stage-2 regression tree.
        lr: Shrinkage learning rate for Stage-2 GBDT.
        seed: Random seed for Stage-2 GBDT subsampling.
        online_adapt: Whether live updates adapt parameters and waits.
    """

    name = "hybrid_gbdt_with_text_oof"
    family = "hybrid"
    supports_args = True
    supports_assistant_text = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        n_trees: int = 35,
        max_depth: int = 3,
        lr: float = 0.12,
        seed: int = 17,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.n_trees = _validate_positive_int(n_trees, "n_trees")
        self.max_depth = _validate_positive_int(max_depth, "max_depth")
        self.lr = _validate_positive_float(lr, "lr")
        self.seed = int(seed)

        self._stage1_linear = HashedLinearArgPredictor(
            min_history=0,
            default_p_long=default_p_long,
            online_adapt=online_adapt,
        )

        self._stage1_nb = NaiveBayesArgPredictor(
            min_history=0,
            default_p_long=default_p_long,
            online_adapt=online_adapt,
        )

        self._tracker = PrequentialFeatureTracker()

        self._stage2 = GbdtResidualPredictor(
            min_history=0,
            default_p_long=default_p_long,
            n_trees=self.n_trees,
            max_depth=self.max_depth,
            lr=self.lr,
            seed=self.seed,
            online_adapt=online_adapt,
        )

        self._stage2_ready = False
        self._ewma_bias = 0.0
        self._cold_x: deque[np.ndarray] = deque(maxlen=_COLD_BUFFER_MAXLEN)
        self._cold_y: deque[float] = deque(maxlen=_COLD_BUFFER_MAXLEN)

    def _extract_x60(self, turn: TurnContext) -> np.ndarray:
        """Extract x60.

        Args:
            turn: Turn being updated, if any.

        Returns:
            Result of extract x60.
        """
        x60 = np.empty(60, dtype=np.float64)
        x60[:54] = self._tracker.extract(turn)
        has_cat = any(c is not None for c in turn.categories)

        if self._stage1_linear._n_seen == 0 or not has_cat:
            x60[54] = x60[55] = x60[56] = 0.0
        else:
            lin_probs = self._stage1_linear.predict_bin_probs(turn)
            x60[54], x60[55], x60[56] = _tail_probs_at_refs(lin_probs)

        if self._stage1_nb._n_seen == 0 or not has_cat:
            x60[57] = x60[58] = x60[59] = 0.0
        else:
            nb_probs = self._stage1_nb.predict_bin_probs(turn)
            x60[57], x60[58], x60[59] = _tail_probs_at_refs(nb_probs)

        return x60

    def _fit_stage2(self, x_mat: np.ndarray, y_vec: np.ndarray) -> None:
        """Fit stage2.

        Args:
            x_mat: X mat.
            y_vec: Y vec.
        """
        n = len(y_vec)
        val_mask: np.ndarray | None = None
        if n >= 100:
            val_mask = np.zeros(n, dtype=bool)
            val_mask[int(n * 0.85) :] = True

        self._stage2.fit_matrix(x_mat, y_vec, val_mask=val_mask)
        self._stage2_ready = True
        self._ewma_bias = 0.0

    def _reset_untrained_state(self) -> None:
        """Reset untrained state."""
        self._waits.clear()
        self._tracker.clear()
        self._cold_x.clear()
        self._cold_y.clear()
        self._n_seen = 0
        self._stage2_ready = False
        self._ewma_bias = 0.0

        self._stage1_linear = HashedLinearArgPredictor(
            min_history=0,
            default_p_long=self._default_p_long,
            online_adapt=True,
        )

        self._stage1_nb = NaiveBayesArgPredictor(
            min_history=0,
            default_p_long=self._default_p_long,
            online_adapt=True,
        )

        self._stage2 = GbdtResidualPredictor(
            min_history=0,
            default_p_long=self._default_p_long,
            n_trees=self.n_trees,
            max_depth=self.max_depth,
            lr=self.lr,
            seed=self.seed,
            online_adapt=True,
        )

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Build leak-free causal Stage-1 features before fitting Stage-2 GBDT.

        Args:
            turns: Chronological labeled training turns.
        """
        validated = [(t, *validate_offline_turn(t)) for t in turns]
        if self._pretrained_loaded and not self.online_adapt:
            return
        if self._pretrained_loaded and self.online_adapt:
            for labeled, _, tokens_val, wait_val in validated:
                self.update_turn(labeled.features, tokens_val, wait_val)
            return

        self._reset_untrained_state()
        x_rows: list[np.ndarray] = []
        y_rows: list[float] = []

        for labeled, cats, append_tokens, wait_s in validated:
            self._waits.record(cats, wait_s)
            if not any(c is not None for c in cats):
                continue

            turn = labeled.features
            x60 = self._extract_x60(turn)
            y_val = math.log1p(append_tokens)
            x_rows.append(x60)
            y_rows.append(y_val)
            self._cold_x.append(x60)
            self._cold_y.append(y_val)

            self._stage1_linear.update_turn(turn, append_tokens, wait_s)
            self._stage1_nb.update_turn(turn, append_tokens, wait_s)
            self._tracker.update(turn, append_tokens)
            self._n_seen += 1

        if x_rows:
            self._fit_stage2(np.stack(x_rows), np.asarray(y_rows, dtype=np.float64))

        self._stage1_linear.online_adapt = self.online_adapt
        self._stage1_nb.online_adapt = self.online_adapt
        self._stage2.online_adapt = self.online_adapt

    def predict_turn(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Predict tail probability using Stage-2 GBDT or Stage-1 blend without mutation.

        Args:
            turn: Pre-return turn context.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Non-mutating ``Estimate`` for ``turn``.
        """
        if (cold := self._cold_start_estimate(turn)) is not None:
            return cold
        if self._n_seen == 0:
            return Estimate(self._default_p_long, (), "default", 0)

        waits, _ = self._waits.waits_for(turn.categories)
        cats = [c for c in turn.categories if c is not None]
        source: Source = "category" if cats else "global"

        if self._stage2_ready:
            x60 = self._extract_x60(turn)
            if math.isnan(threshold_tokens):
                p_long = 0.0
            elif threshold_tokens <= 0.0:
                p_long = 1.0
            elif math.isinf(threshold_tokens):
                p_long = 0.0

            elif self._ewma_bias != 0.0:
                adj_threshold = math.expm1(max(0.0, math.log1p(threshold_tokens) - self._ewma_bias))
                p_long = self._stage2.tail_prob_from_x(x60, adj_threshold)
            else:
                p_long = self._stage2.tail_prob_from_x(x60, threshold_tokens)
            clamped = float(min(1.0, max(0.0, p_long)))
            return Estimate(clamped, waits, source, self._n_seen)

        p_lin = self._stage1_linear.predict_turn(turn, threshold_tokens).p_long
        p_nb = self._stage1_nb.predict_turn(turn, threshold_tokens).p_long
        p_blend = float(min(1.0, max(0.0, 0.5 * (p_lin + p_nb))))
        return Estimate(p_blend, waits, source, self._n_seen)

    def update_turn(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Validate and update Stage-1 models, tracker, EWMA bias, and Stage-2 GBDT.

        Args:
            turn: Pre-return turn context for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Elapsed tool wait in seconds, or ``None``.
        """
        cats, tokens_val, valid_wait = validate_offline_turn(LabeledTurn(turn, append_tokens, wait_s))
        if not self.online_adapt:
            return

        self._waits.record(cats, valid_wait)
        if not any(c is not None for c in cats):
            return

        x60 = self._extract_x60(turn)
        y_val = math.log1p(tokens_val)
        self._cold_x.append(x60)
        self._cold_y.append(y_val)

        self._stage1_linear.update_turn(turn, tokens_val, valid_wait)
        self._stage1_nb.update_turn(turn, tokens_val, valid_wait)
        self._tracker.update(turn, tokens_val)
        self._n_seen += 1

        if self._stage2_ready:
            pred_log = self._stage2.predict_log_mean(x60)
            self._ewma_bias = 0.98 * self._ewma_bias + 0.02 * (y_val - pred_log)

        if (
            (not self._pretrained_loaded or not self._stage2_ready)
            and self._n_seen in _COLD_MILESTONES
            and len(self._cold_x) >= 40
        ):
            self._fit_stage2(np.stack(self._cold_x), np.asarray(self._cold_y, dtype=np.float64))

    def save_checkpoint(self, path: str | Path) -> None:
        """Persist Stage-1 models, tracker, Stage-2 GBDT, bias, and waits into one ``.npz``.

        Args:
            path: Destination ``.npz`` checkpoint path.
        """
        meta, arrays = self._base_checkpoint_state()
        lin_meta, lin_arrays = _pack_hashed_linear("s1_lin_", self._stage1_linear, include_waits=False)
        nb_meta, nb_arrays = _pack_naive_bayes("s1_nb_", self._stage1_nb, include_waits=False)
        s2_meta, s2_arrays = _pack_gbdt("s2_", self._stage2, include_substate=False)
        tr_meta, tr_arrays = self._tracker.to_npz_arrays()

        meta.update(
            {
                **lin_meta,
                **nb_meta,
                **s2_meta,
                **tr_meta,
                "ewma_bias": float(self._ewma_bias),
                "stage2_ready": bool(self._stage2_ready),
                "n_trees": int(self.n_trees),
                "max_depth": int(self.max_depth),
                "lr": float(self.lr),
                "seed": int(self.seed),
                "min_history": int(self._min_history),
                "default_p_long": float(self._default_p_long),
            }
        )

        arrays.update(lin_arrays)
        arrays.update(nb_arrays)
        arrays.update(s2_arrays)
        arrays.update(tr_arrays)
        save_npz_checkpoint(path, meta, arrays)

    def load_checkpoint(
        self, path: str | Path, *, online_adapt: bool | None = None, latency_scale: float = 1.0
    ) -> None:
        """Restore Stage-1 models, tracker, Stage-2 GBDT, and scaled waits from ``.npz``.

        Args:
            path: Checkpoint path created by ``save_checkpoint``.
            online_adapt: Optional override for live adaptation after loading.
            latency_scale: Finite, nonnegative multiplier applied to restored waits.

        Raises:
            ValueError: If the checkpoint, arrays, or parameters are invalid.
        """
        scale = validate_wait(latency_scale)
        meta, arrays = load_npz_checkpoint(path, self.name)
        effective_adapt = self.online_adapt if online_adapt is None else bool(online_adapt)

        ewma_bias = float(meta.get("ewma_bias", 0.0))
        if not math.isfinite(ewma_bias):
            raise ValueError("checkpoint has non-finite ewma_bias")
        stage2_ready = bool(meta.get("stage2_ready", False))

        stage1_linear = _unpack_hashed_linear(
            "s1_lin_",
            meta,
            arrays,
            default_p_long=self._default_p_long,
            online_adapt=effective_adapt,
            latency_scale=scale,
            include_waits=False,
        )

        stage1_nb = _unpack_naive_bayes(
            "s1_nb_",
            meta,
            arrays,
            default_p_long=self._default_p_long,
            online_adapt=effective_adapt,
            latency_scale=scale,
            include_waits=False,
        )

        stage2 = _unpack_gbdt(
            "s2_",
            meta,
            arrays,
            default_p_long=self._default_p_long,
            online_adapt=effective_adapt,
            latency_scale=scale,
            include_substate=False,
        )

        tracker = PrequentialFeatureTracker()
        tracker.load_npz_arrays(meta, arrays)
        tracker.reset_sessions()

        temp_waits = WaitStore(max_waits=self._waits.max_waits, max_categories=self._waits.max_categories)
        temp_waits.load_npz_arrays(meta, arrays, scale)

        self._restore_base_checkpoint(meta, arrays, online_adapt=online_adapt, latency_scale=scale)
        self.n_trees = stage2.n_trees
        self.max_depth = stage2.max_depth
        self.lr = stage2.lr
        self.seed = stage2.seed

        self._stage1_linear = stage1_linear
        self._stage1_nb = stage1_nb
        self._stage2 = stage2
        self._tracker = tracker

        self._stage2_ready = stage2_ready
        self._ewma_bias = ewma_bias
        self._cold_x.clear()
        self._cold_y.clear()


class OnlineHedgeEnsemblePredictor(ProxyPredictor):
    """Multiplicative-weights Hedge meta-ensemble combining five diverse experts.

    Initialize the Hedge learning rate, weight floor, and five experts.

    Args:
        min_history: Minimum tool turns before non-pretrained predictions activate.
        default_p_long: Default probability returned during cold start.
        eta: Multiplicative-weights exponentiation learning rate.
        min_weight: Minimum weight floor applied before renormalization.
        ref_threshold: Reference token threshold used for log-loss scoring.
        online_adapt: Whether live updates modify weights, experts, and waits.

    Raises:
        ValueError: If Hedge hyperparameters are out of range.
    """

    name = "hybrid_online_hedge_ensemble"
    family = "hybrid"
    supports_args = True
    supports_assistant_text = True

    def __init__(
        self,
        min_history: int = 20,
        default_p_long: float = 0.0,
        eta: float = 0.15,
        min_weight: float = 0.02,
        ref_threshold: float = 1024.0,
        *,
        online_adapt: bool = True,
    ) -> None:
        super().__init__(min_history=min_history, default_p_long=default_p_long, online_adapt=online_adapt)
        self.eta = _validate_nonneg_float(eta, "eta")
        self.min_weight = _validate_nonneg_float(min_weight, "min_weight")
        if self.min_weight > 1.0 / float(_NUM_HEDGE_EXPERTS):
            raise ValueError("min_weight must be at most 0.2 for 5 experts")
        self.ref_threshold = _validate_positive_float(ref_threshold, "ref_threshold")

        self._experts = self._make_experts(default_p_long=self._default_p_long, online_adapt=self.online_adapt)
        self._weights = np.full(_NUM_HEDGE_EXPERTS, 1.0 / float(_NUM_HEDGE_EXPERTS), dtype=np.float64)
        self._weights_tuple: tuple[float, ...] = tuple(self._weights.tolist())

    @staticmethod
    def _make_experts(*, default_p_long: float, online_adapt: bool) -> tuple[ProxyPredictor, ...]:
        """Make experts.

        Args:
            default_p_long: Default p long.
            online_adapt: Whether the model may keep adapting.

        Returns:
            Result of make experts.
        """
        _items = (
            HashedLinearArgPredictor(min_history=0, default_p_long=default_p_long, online_adapt=online_adapt),
            SubcommandHierarchyPredictor(min_history=0, default_p_long=default_p_long, online_adapt=online_adapt),
            SessionMarkovPredictor(min_history=0, default_p_long=default_p_long, online_adapt=online_adapt),
        )

        _items += (
            NaiveBayesArgPredictor(min_history=0, default_p_long=default_p_long, online_adapt=online_adapt),
            GbdtResidualPredictor(min_history=0, default_p_long=default_p_long, online_adapt=online_adapt),
        )

        return _items

    @property
    def expert_weights(self) -> dict[str, float]:
        """Return normalized Hedge weights keyed by expert predictor name.

        Returns:
            Result of expert weights.
        """
        return {expert.name: float(w) for expert, w in zip(self._experts, self._weights, strict=True)}

    def _set_expert_adapt(self, *, online_adapt: bool, pretrained_loaded: bool) -> None:
        """Set expert adapt.

        Args:
            online_adapt: Whether the model may keep adapting.
            pretrained_loaded: Pretrained loaded.
        """
        for expert in self._experts:
            expert.online_adapt = online_adapt
            if pretrained_loaded:
                expert._pretrained_loaded = True
            if isinstance(expert, SessionMarkovPredictor):
                expert._base.online_adapt = online_adapt
                if pretrained_loaded:
                    expert._base._pretrained_loaded = True

    def _hedge_step(self, turn: TurnContext, append_tokens: int) -> None:
        """Hedge step.

        Args:
            turn: Turn being updated, if any.
            append_tokens: Append tokens.
        """
        y = 1.0 if append_tokens >= self.ref_threshold else 0.0
        losses = np.empty(_NUM_HEDGE_EXPERTS, dtype=np.float64)
        for idx, expert in enumerate(self._experts):
            raw_p = expert.predict_turn(turn, self.ref_threshold).p_long
            p_i = min(1.0 - 1e-4, max(1e-4, raw_p))
            losses[idx] = -(y * math.log(p_i) + (1.0 - y) * math.log(1.0 - p_i))

        scaled = -self.eta * (losses - float(np.min(losses)))
        weights = self._weights * np.exp(scaled)
        total = float(np.sum(weights))
        if total > 0.0 and math.isfinite(total):
            weights /= total
        else:
            weights = np.full(_NUM_HEDGE_EXPERTS, 1.0 / float(_NUM_HEDGE_EXPERTS), dtype=np.float64)

        weights = np.maximum(weights, self.min_weight)
        weights /= float(np.sum(weights))
        self._weights = weights
        self._weights_tuple = tuple(weights.tolist())

    def fit_offline(self, turns: Sequence[LabeledTurn]) -> None:
        """Calibrate Hedge weights on a 20% holdout split, then refit all experts.

        Args:
            turns: Chronological labeled training turns.
        """
        validated = [(t, *validate_offline_turn(t)) for t in turns]
        if self._apply_pretrained_fit(validated):
            return

        self._waits.clear()
        for _, cats, _, wait_s in validated:
            self._waits.record(cats, wait_s)

        if len(turns) >= 120:
            self._fit_holdout(turns, validated)
        else:
            self._fit_all_experts(turns)

        self._n_seen = sum(1 for _, cats, _, _ in validated if any(c is not None for c in cats))
        self._set_expert_adapt(online_adapt=self.online_adapt, pretrained_loaded=False)

    def _apply_pretrained_fit(
        self, validated: list[tuple[LabeledTurn, tuple[str | None, ...], int, float | None]]
    ) -> bool:
        """Update from a loaded checkpoint, or leave a frozen checkpoint unchanged.

        Args:
            validated: Labeled turns paired with categories, tokens, and waits.

        Returns:
            True when the checkpoint path handled the fit.
        """
        if self._pretrained_loaded and not self.online_adapt:
            return True
        if not self._pretrained_loaded or not self.online_adapt:
            return False

        for labeled, _, tokens_val, wait_val in validated:
            self.update_turn(labeled.features, tokens_val, wait_val)
        return True

    def _fit_all_experts(self, turns: Sequence[LabeledTurn]) -> None:
        """Refit every expert on the full sample with equal Hedge weights.

        Args:
            turns: Chronological labeled training turns.
        """
        self._experts = self._make_experts(default_p_long=self._default_p_long, online_adapt=True)
        self._weights = np.full(_NUM_HEDGE_EXPERTS, 1.0 / float(_NUM_HEDGE_EXPERTS), dtype=np.float64)
        self._weights_tuple = tuple(self._weights.tolist())
        for expert in self._experts:
            expert.fit_offline(turns)

    def _fit_holdout(
        self,
        turns: Sequence[LabeledTurn],
        validated: list[tuple[LabeledTurn, tuple[str | None, ...], int, float | None]],
    ) -> None:
        """Calibrate Hedge weights on the last 20 percent, then refit on all turns.

        Args:
            turns: Chronological labeled training turns.
            validated: Those turns paired with categories, tokens, and waits.
        """
        split_idx = int(len(turns) * 0.8)
        self._experts = self._make_experts(default_p_long=self._default_p_long, online_adapt=True)
        self._weights = np.full(_NUM_HEDGE_EXPERTS, 1.0 / float(_NUM_HEDGE_EXPERTS), dtype=np.float64)
        for expert in self._experts:
            expert.fit_offline(turns[:split_idx])

        for labeled, cats, tokens_val, wait_val in validated[split_idx:]:
            if any(c is not None for c in cats):
                self._hedge_step(labeled.features, tokens_val)
            for expert in self._experts:
                expert.update_turn(labeled.features, tokens_val, wait_val)

        calibrated_weights = self._weights.copy()
        self._experts = self._make_experts(default_p_long=self._default_p_long, online_adapt=True)
        for expert in self._experts:
            expert.fit_offline(turns)
        self._weights = calibrated_weights
        self._weights_tuple = tuple(calibrated_weights.tolist())

    def predict_turn(self, turn: TurnContext, threshold_tokens: float) -> Estimate:
        """Return convex mixture of expert predictions without mutating state.

        Args:
            turn: Pre-return turn context.
            threshold_tokens: Inclusive append-length threshold ``L*_0``.

        Returns:
            Non-mutating ``Estimate`` combining all five experts.
        """
        if (cold := self._cold_start_estimate(turn)) is not None:
            return cold
        if self._n_seen == 0:
            return Estimate(self._default_p_long, (), "default", 0)
        if math.isnan(threshold_tokens):
            waits, _ = self._waits.waits_for(turn.categories)
            cats = [c for c in turn.categories if c is not None]
            return Estimate(0.0, waits, "category" if cats else "global", self._n_seen)

        mix = 0.0
        for weight, expert in zip(self._weights_tuple, self._experts, strict=True):
            mix += weight * expert.predict_turn(turn, threshold_tokens).p_long

        p_long = float(min(1.0, max(0.0, mix)))
        waits, _ = self._waits.waits_for(turn.categories)
        cats = [c for c in turn.categories if c is not None]
        source: Source = "category" if cats else "global"
        return Estimate(p_long, waits, source, self._n_seen)

    def update_turn(self, turn: TurnContext, append_tokens: int, wait_s: float | None) -> None:
        """Score experts causally before updating weights, experts, and wait history.

        Args:
            turn: Pre-return turn context for the completed turn.
            append_tokens: Observed resume append length in tokens.
            wait_s: Observed tool wait in seconds, or ``None``.
        """
        cats, tokens_val, valid_wait = validate_offline_turn(LabeledTurn(turn, append_tokens, wait_s))
        if not self.online_adapt:
            return

        self._waits.record(cats, valid_wait)

        if any(c is not None for c in cats):
            self._hedge_step(turn, tokens_val)
            self._n_seen += 1

        for expert in self._experts:
            expert.update_turn(turn, tokens_val, valid_wait)

    def save_checkpoint(self, path: str | Path) -> None:
        """Persist all five experts, Hedge weights, and waits into one ``.npz`` file.

        Args:
            path: Destination ``.npz`` checkpoint path.
        """
        meta, arrays = self._base_checkpoint_state()

        meta.update(
            {
                "eta": float(self.eta),
                "min_weight": float(self.min_weight),
                "ref_threshold": float(self.ref_threshold),
                "min_history": int(self._min_history),
                "default_p_long": float(self._default_p_long),
            }
        )

        arrays["hedge_weights"] = np.asarray(self._weights, dtype=np.float64)

        exp_lin = self._experts[0]
        exp_hier = self._experts[1]
        exp_markov = self._experts[2]
        exp_nb = self._experts[3]
        exp_gbdt = self._experts[4]

        assert isinstance(exp_lin, HashedLinearArgPredictor)
        assert isinstance(exp_hier, SubcommandHierarchyPredictor)
        assert isinstance(exp_markov, SessionMarkovPredictor)
        assert isinstance(exp_nb, NaiveBayesArgPredictor)
        assert isinstance(exp_gbdt, GbdtResidualPredictor)

        parts = (
            _pack_hashed_linear("exp0_", exp_lin, include_waits=True),
            _pack_subcommand_hierarchy("exp1_", exp_hier),
            _pack_session_markov("exp2_", exp_markov),
            _pack_naive_bayes("exp3_", exp_nb, include_waits=True),
            _pack_gbdt("exp4_", exp_gbdt, include_substate=True),
        )

        for sub_meta, sub_arrays in parts:
            meta.update(sub_meta)

            arrays.update(sub_arrays)

        save_npz_checkpoint(path, meta, arrays)

    def load_checkpoint(
        self, path: str | Path, *, online_adapt: bool | None = None, latency_scale: float = 1.0
    ) -> None:
        """Restore all five experts, Hedge weights, and scaled waits from ``.npz``.

        Resets Hedge weights to uniform ``0.2`` and resets the hashed-linear
        AdaGrad accumulators when ``online_adapt`` is enabled after loading.

        Args:
            path: Checkpoint path created by ``save_checkpoint``.
            online_adapt: Optional override for live adaptation after loading.
            latency_scale: Finite, nonnegative multiplier applied to restored waits.

        Raises:
            ValueError: If the checkpoint, expert arrays, or Hedge weights are invalid.
        """
        scale = validate_wait(latency_scale)
        meta, arrays = load_npz_checkpoint(path, self.name)
        if "hedge_weights" not in arrays:
            raise ValueError("checkpoint missing hedge_weights")

        loaded_weights = np.array(arrays["hedge_weights"], dtype=np.float64, copy=True)

        w_sum = float(np.sum(loaded_weights))

        if (
            loaded_weights.shape != (_NUM_HEDGE_EXPERTS,)
            or not np.all(np.isfinite(loaded_weights))
            or np.any(loaded_weights < 0.0)
            or w_sum <= 0.0
        ):
            raise ValueError("checkpoint has invalid hedge_weights")

        loaded_weights /= w_sum

        eta = _validate_nonneg_float(float(meta.get("eta", self.eta)), "eta")
        min_weight = _validate_nonneg_float(float(meta.get("min_weight", self.min_weight)), "min_weight")
        if min_weight > 1.0 / float(_NUM_HEDGE_EXPERTS):
            raise ValueError("checkpoint min_weight exceeds 0.2")
        ref_threshold = _validate_positive_float(float(meta.get("ref_threshold", self.ref_threshold)), "ref_threshold")

        effective_adapt = self.online_adapt if online_adapt is None else bool(online_adapt)

        experts: tuple[ProxyPredictor, ...] = (
            _unpack_hashed_linear(
                "exp0_",
                meta,
                arrays,
                default_p_long=self._default_p_long,
                online_adapt=effective_adapt,
                latency_scale=scale,
                include_waits=True,
            ),
            _unpack_subcommand_hierarchy(
                "exp1_",
                meta,
                arrays,
                default_p_long=self._default_p_long,
                online_adapt=effective_adapt,
                latency_scale=scale,
            ),
        )

        experts += (
            _unpack_session_markov(
                "exp2_",
                meta,
                arrays,
                default_p_long=self._default_p_long,
                online_adapt=effective_adapt,
                latency_scale=scale,
            ),
            _unpack_naive_bayes(
                "exp3_",
                meta,
                arrays,
                default_p_long=self._default_p_long,
                online_adapt=effective_adapt,
                latency_scale=scale,
                include_waits=True,
            ),
        )

        experts += (
            _unpack_gbdt(
                "exp4_",
                meta,
                arrays,
                default_p_long=self._default_p_long,
                online_adapt=effective_adapt,
                latency_scale=scale,
                include_substate=True,
            ),
        )

        temp_waits = WaitStore(max_waits=self._waits.max_waits, max_categories=self._waits.max_categories)
        temp_waits.load_npz_arrays(meta, arrays, scale)

        self.eta = eta
        self.min_weight = min_weight
        self.ref_threshold = ref_threshold
        self._experts = experts

        if effective_adapt:
            self._weights = np.full(_NUM_HEDGE_EXPERTS, 1.0 / float(_NUM_HEDGE_EXPERTS), dtype=np.float64)
        else:
            self._weights = loaded_weights
        self._weights_tuple = tuple(self._weights.tolist())

        self._restore_base_checkpoint(meta, arrays, online_adapt=online_adapt, latency_scale=scale)
        self._set_expert_adapt(online_adapt=self.online_adapt, pretrained_loaded=True)
