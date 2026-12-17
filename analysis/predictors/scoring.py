"""Score predictors offline: operating points, the prequential loop, and metrics.

``operating_point`` turns a cost model into the cutoff and threshold at which turns
count as long. ``score_prequential`` replays sessions in order, predicts each tool
turn at every requested cutoff before the predictor learns it, and then updates the
predictor with every turn. ``ScoredRun.point_scores`` selects what one operating
point needs, and ``metrics`` summarizes it. ``analysis.predictor_eval`` and
``analysis.predictors.benchmark`` both report from these definitions.

A ratio whose denominator is zero is ``None``. A turn is predicted long when its
probability is above the operating point's ``p_threshold``, as in the proxy's
staging rule. A wait covers staging when it is at least ``t_pred_s + t_stage_s``.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import median
from typing import Any, Literal

import numpy as np

from analysis.predictor_split import is_training_session
from proxy import cost
from proxy.predictor import TurnContext
from proxy.predictors.base import ProxyPredictor
from proxy.predictors.turns import SessionRecord


@dataclass(frozen=True)
class OperatingPoint:
    """Represent one cost-model operating point.

    Attributes:
        b: Decode batch size.
        mode: Requested method for staging the prefix.
        m_h: Missing tokens covered by the D handle.
        m_r: Missing tokens not covered by the D handle.
        effective_mode: Staging method after applying the pull eligibility rules.
        l_star_0_tokens: Inclusive cutoff for long appends.
        t_stage_s: Time to stage the missing prefix.
        c_waste_s: Cost of a wasted warm-up, in equivalent seconds.
        t_miss_s: Reactive missing-prefix time.
        p_threshold: Break-even probability when the wait covers staging.
    """

    b: int
    mode: Literal["pull", "recompute"]
    m_h: int
    m_r: int
    effective_mode: Literal["pull", "recompute"]
    l_star_0_tokens: float
    t_stage_s: float
    c_waste_s: float
    t_miss_s: float
    p_threshold: float


def operating_point(
    model: cost.CostModel, b: int, mode: Literal["pull", "recompute"], m_h: int, m_r: int
) -> OperatingPoint:
    """Compute the operating point for a load and a missing prefix.

    Args:
        model: Cost model with the published thresholds and costs.
        b: Decode batch size.
        mode: Requested staging method.
        m_h: Missing tokens covered by the D handle.
        m_r: Missing tokens not covered by the D handle.

    Returns:
        The cutoff, staging costs and break-even probability.

    Raises:
        ValueError: If the published costs give no positive missing-prefix time.
    """
    l_star_0_tokens, _ = model.final_thresholds(b, m_h, m_r)
    t_stage_s, c_waste_s = model.staging_cost(b, m_h, m_r, mode=mode)
    t_miss_s, p_threshold = model.full_wait_bound(m_h, m_r, c_waste_s)

    if t_miss_s <= 0 or t_stage_s <= 0:
        raise ValueError(f"b={b} {mode} m_h={m_h} m_r={m_r}: the published costs give no positive missing-prefix time")

    effective_mode = cost.effective_stage_mode(mode, m_h, model.theta_r_tokens)
    return OperatingPoint(
        b, mode, m_h, m_r, effective_mode, l_star_0_tokens, t_stage_s, c_waste_s, t_miss_s, p_threshold
    )


@dataclass(frozen=True)
class ScoredTurn:
    """Hold the predictions and outcome of one tool turn.

    Attributes:
        probabilities: Predicted probability of a long append, one per cutoff of the run.
        append_tokens: Actual appended tokens.
        waits_s: Wait samples of the first cutoff's estimate.
        covered: Whether the first cutoff's estimate used category or global history.
        categories: Distinct tool categories of the turn.
        first_seen: Whether the turn's command signature is new in its session.
    """

    probabilities: tuple[float, ...]
    append_tokens: int
    waits_s: tuple[float, ...]
    covered: bool
    categories: tuple[str, ...]
    first_seen: bool
    wait_summary: dict[float, tuple[bool, float]] | None = None


@dataclass(frozen=True)
class PointScore:
    """Pair a prediction with its outcome at one operating point.

    Attributes:
        p_long: Predicted probability of a long append.
        is_long: Whether the actual append meets the length cutoff.
        covered: Whether the predictor used category or global history.
        has_wait: Whether the selected history provided any wait samples.
        wait_covers: Whether the median predicted wait covers staging.
        wait_cover_probability: Fraction of wait samples that cover staging.
    """

    p_long: float
    is_long: bool
    covered: bool
    has_wait: bool
    wait_covers: bool
    wait_cover_probability: float


@dataclass(frozen=True)
class ScoredRun:
    """Hold the scored tool turns of one prequential pass.

    Attributes:
        cutoffs: Ascending length cutoffs the turns were predicted at.
        turns: Scored tool turns in replay order.
        infer_ns: Time of each tool turn's prediction at the first cutoff, in nanoseconds.
    """

    cutoffs: tuple[float, ...]
    turns: list[ScoredTurn]
    infer_ns: list[int]

    def point_scores(
        self, point: OperatingPoint, t_pred_s: float = 0.0, *, first_seen_only: bool = False
    ) -> list[PointScore]:
        """Select the scores one operating point needs.

        Args:
            point: Operating point whose cutoff must be one of the run's cutoffs.
            t_pred_s: Delay before a warm-up can start. A wait covers staging when
                it is at least ``t_pred_s + point.t_stage_s``.
            first_seen_only: Keep only turns whose command signature is new in the session.

        Returns:
            One score per kept turn, in replay order.
        """
        index = self.cutoffs.index(point.l_star_0_tokens)
        needed_wait_s = t_pred_s + point.t_stage_s
        scores = []

        for turn in self.turns:
            if first_seen_only and not turn.first_seen:
                continue

            if turn.wait_summary is not None and needed_wait_s in turn.wait_summary:
                has_wait = bool(turn.wait_summary)
                wait_covers, wait_cover_prob = turn.wait_summary[needed_wait_s]
            else:
                has_wait = bool(turn.waits_s)
                wait_covers = has_wait and median(turn.waits_s) >= needed_wait_s
                wait_cover_prob = sum(w >= needed_wait_s for w in turn.waits_s) / len(turn.waits_s) if has_wait else 0.0
            scores.append(
                PointScore(
                    p_long=turn.probabilities[index],
                    is_long=turn.append_tokens >= point.l_star_0_tokens,
                    covered=turn.covered,
                    has_wait=has_wait,
                    wait_covers=wait_covers,
                    wait_cover_probability=wait_cover_prob,
                )
            )

        return scores


def _summarize_waits(waits_s: tuple[float, ...], needed_waits: tuple[float, ...]) -> dict[float, tuple[bool, float]]:
    """Precompute ``(wait_covers, wait_cover_prob)`` for every requested wait threshold."""
    if not waits_s:
        return {}
    arr = np.asarray(waits_s, dtype=np.float64)
    med = float(np.median(arr))
    return {w: (med >= w, float(np.mean(arr >= w))) for w in needed_waits}


def score_prequential(
    estimator: ProxyPredictor,
    sessions: Iterable[SessionRecord],
    cutoffs: Iterable[float],
    *,
    latency_scale: float = 1.0,
    needed_waits_s: Iterable[float] | None = None,
) -> ScoredRun:
    """Predict every tool turn before the predictor learns it, then update on every turn.

    Non-tool turns are not scored but still update the predictor. Waits are
    multiplied by ``latency_scale`` when the predictor learns them. The wait
    samples and coverage of a turn come from the estimate at the lowest cutoff.

    Args:
        estimator: Predictor to score. It is updated in place.
        sessions: Sessions in replay order.
        cutoffs: Length cutoffs to predict at.
        latency_scale: Nonnegative multiplier for recorded waits.
        needed_waits_s: Optional wait thresholds to precompute on the fly so large
            unbounded wait tuples do not have to be retained per turn.

    Returns:
        The scored tool turns.

    Raises:
        ValueError: If there are no cutoffs.
    """
    ordered = tuple(sorted(set(cutoffs)))
    if not ordered:
        raise ValueError("score_prequential needs at least one cutoff")
    needed = tuple(sorted(set(needed_waits_s))) if needed_waits_s is not None else None
    scored: list[ScoredTurn] = []
    infer_ns: list[int] = []

    for record in sessions:
        seen_signatures: set[str] = set()

        for turn in record.turns:
            features = turn.features
            tool_categories = tuple(dict.fromkeys(key for key in features.categories if key is not None))

            if tool_categories:
                signature = command_signature(features)
                start = time.perf_counter_ns()
                first = estimator.predict_turn(features, ordered[0])
                infer_ns.append(time.perf_counter_ns() - start)
                estimates = [first, *(estimator.predict_turn(features, cutoff) for cutoff in ordered[1:])]
                waits_raw = estimates[0].waits_s
                wait_summary = _summarize_waits(waits_raw, needed) if needed is not None else None

                scored.append(
                    ScoredTurn(
                        probabilities=tuple(estimate.p_long for estimate in estimates),
                        append_tokens=turn.append_tokens,
                        waits_s=() if wait_summary is not None else waits_raw,
                        covered=estimates[0].source != "default",
                        categories=tool_categories,
                        first_seen=signature not in seen_signatures,
                        wait_summary=wait_summary,
                    )
                )
                seen_signatures.add(signature)

            wait_s = None if turn.wait_s is None else turn.wait_s * latency_scale
            estimator.update_turn(features, turn.append_tokens, wait_s)

    return ScoredRun(ordered, scored, infer_ns)


def _ratio(numerator: float, denominator: int) -> float | None:
    """Return ``numerator / denominator``, or ``None`` when ``denominator`` is zero."""
    return numerator / denominator if denominator else None


def metrics(scores: Sequence[PointScore], p_threshold: float) -> dict[str, Any]:
    """Summarize scores at one probability threshold.

    Args:
        scores: Scores of one operating point.
        p_threshold: A turn is predicted long when its probability exceeds this.

    Returns:
        Counts, precision, recall, base rate, coverage and wait-cover rates.
        Ratios with no denominator are ``None``.
    """
    long = [score for score in scores if score.is_long]
    predicted = [score for score in scores if score.p_long > p_threshold]
    n_true_positive = sum(score.is_long for score in predicted)

    return {
        "n_turns": len(scores),
        "n_long": len(long),
        "n_predicted_long": len(predicted),
        "n_true_positive": n_true_positive,
        "precision": _ratio(n_true_positive, len(predicted)),
        "recall": _ratio(n_true_positive, len(long)),
        "base_rate": _ratio(len(long), len(scores)),
        "coverage": _ratio(sum(score.covered for score in scores), len(scores)),
        "n_turns_with_wait_estimate": sum(score.has_wait for score in scores),
        "n_long_with_wait_estimate": sum(score.has_wait for score in long),
        "wait_cover_rate_true_long": _ratio(sum(score.wait_covers for score in long), len(long)),
        "wait_cover_probability_true_long": _ratio(sum(score.wait_cover_probability for score in long), len(long)),
    }


def precision_recall_curve(scores: Sequence[PointScore], p_threshold: float) -> list[dict[str, Any]]:
    """Compute precision and recall at every distinct probability.

    Each point counts only the probabilities above its threshold. The curve also
    has points at 0, 1 and ``p_threshold``.

    Args:
        scores: Scores of one operating point.
        p_threshold: Probability that must appear as a curve point.

    Returns:
        Points from the highest threshold to the lowest.
    """
    bins: dict[float, list[int]] = defaultdict(lambda: [0, 0])
    for score in scores:
        bins[score.p_long][0] += 1
        bins[score.p_long][1] += score.is_long

    n_long = sum(score.is_long for score in scores)
    n_positive = 0
    n_true_positive = 0
    points = []

    for threshold in sorted(bins.keys() | {0.0, 1.0, p_threshold}, reverse=True):
        points.append(
            {
                "threshold": threshold,
                "precision": _ratio(n_true_positive, n_positive),
                "recall": _ratio(n_true_positive, n_long),
                "n_predicted_long": n_positive,
            }
        )

        n_at_threshold, n_long_at_threshold = bins[threshold]
        n_positive += n_at_threshold
        n_true_positive += n_long_at_threshold
    return points


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact step-wise average precision, which is 0 without positives."""
    n_pos = int(np.sum(y_true))
    if n_pos == 0:
        return 0.0

    order = np.argsort(-y_score, kind="mergesort")
    sorted_y = y_true[order]
    precisions = np.cumsum(sorted_y) / np.arange(1, len(sorted_y) + 1, dtype=np.float64)
    return float(np.sum(precisions * sorted_y) / n_pos)


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute the exact Mann-Whitney ROC-AUC with average ranks for ties, or 0.5 without both classes."""
    n_pos = float(np.sum(y_true == 1))
    n_neg = float(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    sorted_labels = y_true[order]
    n = len(sorted_scores)
    ranks = np.empty(n, dtype=np.float64)

    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[start:end] = 0.5 * (start + 1 + end)
        start = end

    sum_pos_ranks = float(np.sum(ranks[sorted_labels == 1]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def utility_metrics(scores: Sequence[PointScore], point: OperatingPoint) -> dict[str, float | None]:
    """Compute the ranking and net-gain metrics of one operating point.

    Args:
        scores: Scores of the point.
        point: Operating point that sets the threshold and the gain per turn.

    Returns:
        ``f1`` (0 without a positive precision and recall), ``pr_auc`` (0 without
        long turns), ``roc_auc`` (0.5 without both classes), ``brier``,
        ``net_gain_s`` (true positives gain ``t_miss_s``, false positives cost
        ``c_waste_s``) and ``oracle_gain_capture_pct`` (``None`` without long turns).
    """
    summary = metrics(scores, point.p_threshold)
    precision, recall = summary["precision"], summary["recall"]
    n_false_positive = summary["n_predicted_long"] - summary["n_true_positive"]
    net_gain_s = summary["n_true_positive"] * point.t_miss_s - n_false_positive * point.c_waste_s
    oracle_gain_s = summary["n_long"] * point.t_miss_s

    y_true = np.asarray([score.is_long for score in scores], dtype=np.int64)
    y_score = np.asarray([score.p_long for score in scores], dtype=np.float64)

    return {
        "f1": 2 * precision * recall / (precision + recall) if precision and recall else 0.0,
        "pr_auc": average_precision(y_true, y_score),
        "roc_auc": roc_auc(y_true, y_score),
        "brier": float(np.mean((y_score - y_true) ** 2)) if scores else 0.0,
        "net_gain_s": net_gain_s,
        "oracle_gain_capture_pct": 100.0 * net_gain_s / oracle_gain_s if oracle_gain_s > 0 else None,
    }


def split_sessions(
    sessions: Sequence[SessionRecord], train_percent: int = 25
) -> tuple[list[SessionRecord], list[SessionRecord]]:
    """Partition sessions deterministically into train and eval splits.

    Args:
        sessions: Session records.
        train_percent: Percentage of session IDs assigned to training.

    Returns:
        ``(train_sessions, eval_sessions)`` preserving source order.
    """
    train: list[SessionRecord] = []
    evaluation: list[SessionRecord] = []
    for record in sessions:
        (train if is_training_session(record.session_id, train_percent) else evaluation).append(record)
    return train, evaluation


def command_signature(turn: TurnContext) -> str:
    """Build a canonical call signature for detecting repeated commands.

    Args:
        turn: Turn features to summarize.

    Returns:
        Deterministic string key combining categories, names, and raw arguments.
    """
    parts: list[str] = []

    for idx, call in enumerate(turn.tool_calls):
        cat = turn.categories[idx] if idx < len(turn.categories) else None
        name = str(call.get("name") or cat or "")
        args_raw = call.get("args_raw")

        if not isinstance(args_raw, str) or not args_raw:
            args = call.get("args")
            if isinstance(args, dict):
                args_raw = json.dumps(args, sort_keys=True, ensure_ascii=True)
            else:
                args_raw = str(call.get("command_skeleton") or "")

        parts.append(f"{name}:{args_raw.strip()}")

    if not parts:
        return ":".join(str(cat or "") for cat in turn.categories)

    return "|".join(parts)
