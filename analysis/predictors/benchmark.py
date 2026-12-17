"""Parallel predictor benchmarking harness, metrics, plots, and report generator.

Evaluates all 27 predictors (10 shipped designs via ``ShippedPredictor`` and
17 lab-only designs) across downloaded public datasets and checked-in repo
traces using ``ProcessPoolExecutor``, then runs calibrated A100 cost-model
replays on datasets with real tool wait durations.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import matplotlib
import numpy as np

from analysis.predictors import PREDICTOR_REGISTRY
from analysis.predictors.base import (
    BasePredictor,
    SessionRecord,
    command_signature,
    split_sessions,
)
from analysis.predictors.cost_replay import load_calibrated_setup, replay_policy_cost
from analysis.predictors.datasets import (
    NORMALIZED_DIR,
    load_all_eval_benchmarks,
    load_pretrain_corpora,
)
from analysis.predictors.hybrid import PretrainedHashedLinearPredictor
from analysis.predictors.pretrain import (
    PretrainedMultiCorpusMlpPredictor,
    PretrainedTextNnPredictor,
    PretrainedTraceLabPriorPredictor,
)
from proxy.cost import CostModel
from proxy.predictors.base import LabeledTurn

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_THRESHOLDS_PATH = Path("results/measure-first-2026-12-05/model/thresholds_a100.yaml")

DEFAULT_OUT_DIR = Path("runs/predictor_lab")


@dataclass(frozen=True)
class OperatingPoint:
    """Represent one calibrated staging operating point from ``thresholds_a100.yaml``."""

    b: int

    mode: str

    m_h: int

    m_r: int

    l_star_0: float

    t_stage_s: float

    c_waste_s: float

    t_miss_s: float

    p_threshold: float


def load_operating_points(thresholds_path: Path = DEFAULT_THRESHOLDS_PATH) -> list[OperatingPoint]:
    """Load the A100 pull and recompute operating points used in benchmarking.

    Args:
        thresholds_path: Thresholds path passed to load.

    Returns:
        The points.
    """
    model = CostModel.load(thresholds_path)

    specs = [
        (4, "pull", 8192, 0),
        (8, "pull", 8192, 0),
        (16, "pull", 8192, 0),
        (8, "recompute", 0, 8192),
        (16, "recompute", 0, 8192),
    ]

    points: list[OperatingPoint] = []

    for b, mode, m_h, m_r in specs:
        l_star_0, _ = model.final_thresholds(b, m_h, m_r)

        t_stage_s, c_waste_s = model.staging_cost(b, m_h, m_r, mode=mode)

        t_miss_s, p_threshold = model.full_wait_bound(m_h, m_r, c_waste_s)

        points.append(
            OperatingPoint(
                b=b,
                mode=mode,
                m_h=m_h,
                m_r=m_r,
                l_star_0=float(l_star_0),
                t_stage_s=t_stage_s,
                c_waste_s=c_waste_s,
                t_miss_s=t_miss_s,
                p_threshold=p_threshold,
            )
        )

    return points


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact step-wise Average Precision (PR-AUC).

    Args:
        y_true: Numeric y true.
        y_score: Numeric y score.

    Returns:
        Zero.
    """
    n_pos = int(np.sum(y_true))

    if n_pos == 0:
        return 0.0

    order = np.argsort(-y_score, kind="mergesort")

    sorted_y = y_true[order]

    tp = np.cumsum(sorted_y)

    ranks = np.arange(1, len(sorted_y) + 1, dtype=np.float64)

    precisions = tp / ranks

    return float(np.sum(precisions * sorted_y) / n_pos)


def roc_auc_score_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact Mann-Whitney ROC-AUC handling score ties cleanly.

    Args:
        y_true: Numeric y true.
        y_score: Y score passed to argsort.

    Returns:
        The number 0.5.
    """
    pos = y_score[y_true == 1]

    neg = y_score[y_true == 0]

    if len(pos) == 0 or len(neg) == 0:
        return 0.5

    order = np.argsort(y_score, kind="mergesort")

    sorted_scores = y_score[order]

    sorted_labels = y_true[order]

    n = len(sorted_scores)

    ranks = np.empty(n, dtype=np.float64)

    idx = 0

    while idx < n:
        end = idx + 1

        while end < n and sorted_scores[end] == sorted_scores[idx]:
            end += 1

        avg_rank = 0.5 * (idx + 1 + end)

        ranks[idx:end] = avg_rank

        idx = end

    n_pos = float(len(pos))

    n_neg = float(len(neg))

    sum_pos_ranks = float(np.sum(ranks[sorted_labels == 1]))

    return float((sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def compute_binary_metrics(
    y_true: Sequence[bool],
    p_scores: Sequence[float],
    point: OperatingPoint,
    waits_list: Sequence[tuple[float, ...]],
    has_real_waits: bool,
    *,
    wait_med_flags: Sequence[bool] | None = None,
    wait_probs: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute thresholded and threshold-free classification and utility metrics.

    Args:
        y_true: Y true used by this function.
        p_scores: P scores used by this function.
        point: Point whose p threshold is read.
        waits_list: Waits list used by this function.
        has_real_waits: When true, override the following value.
        wait_med_flags: Wait med flags used by this function.
        wait_probs: Wait probs used by this function.

    Returns:
        The compute binary metrics.
    """
    n = len(y_true)

    if n == 0:
        _result = {"n_turns": 0, "n_long": 0, "base_rate": 0.0, "precision": 0.0, "recall": 0.0}

        _result.update({"f1": 0.0, "pr_auc": 0.0, "roc_auc": 0.5, "brier": 0.0, "net_gain_s": 0.0})

        _result.update({"oracle_gain_capture_pct": 0.0, "wait_cover_rate_true_long": None})

        _result.update({"wait_cover_prob_true_long": None})

        return _result

    yt = np.asarray(y_true, dtype=np.int64)

    ps = np.asarray(p_scores, dtype=np.float64)

    pred = ps > point.p_threshold

    tp = int(np.sum((yt == 1) & pred))

    fp = int(np.sum((yt == 0) & pred))

    n_long = int(np.sum(yt))

    n_pred = int(np.sum(pred))

    precision = tp / n_pred if n_pred > 0 else 0.0

    recall = tp / n_long if n_long > 0 else 0.0

    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    brier = float(np.mean((ps - yt) ** 2))

    net_gain_s = tp * point.t_miss_s - fp * point.c_waste_s

    oracle_gain_s = n_long * point.t_miss_s

    capture_pct = (100.0 * net_gain_s / oracle_gain_s) if oracle_gain_s > 0 else 0.0

    wait_cover_rate = None

    wait_cover_prob = None

    if has_real_waits and n_long > 0:
        if wait_med_flags is not None:
            cover_med = sum(1 for is_long, ok in zip(y_true, wait_med_flags, strict=True) if is_long and ok)

        else:
            cover_med = sum(
                int(median(ws) >= point.t_stage_s)
                for is_long, ws in zip(y_true, waits_list, strict=True)
                if is_long and ws
            )

        if wait_probs is not None:
            cover_prob = float(sum(prob for is_long, prob in zip(y_true, wait_probs, strict=True) if is_long))

        else:
            cover_prob = float(
                sum(
                    sum(w >= point.t_stage_s for w in ws) / len(ws)
                    for is_long, ws in zip(y_true, waits_list, strict=True)
                    if is_long and ws
                )
            )

        wait_cover_rate = cover_med / n_long

        wait_cover_prob = cover_prob / n_long

    return {
        "n_turns": n,
        "n_long": n_long,
        "base_rate": n_long / n,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": average_precision(yt, ps),
        "roc_auc": roc_auc_score_binary(yt, ps),
        "brier": brier,
        "net_gain_s": net_gain_s,
        "oracle_gain_capture_pct": capture_pct,
        "wait_cover_rate_true_long": wait_cover_rate,
        "wait_cover_prob_true_long": wait_cover_prob,
    }


def _lodo_group(benchmark: str) -> str:
    """Compute the lodo group.

    Args:
        benchmark: Benchmark whose startswith is read.

    Returns:
        The lodo group.
    """
    if benchmark.startswith("tracelab"):
        return "tracelab"

    if benchmark.startswith("swesmith"):
        return "swesmith"

    if benchmark == "openhands":
        return "openhands"

    if benchmark == "taubench":
        return "taubench"

    return "repo"


def _subsample_turns(turns: list[LabeledTurn], cap: int) -> list[LabeledTurn]:
    """Compute the subsample turns.

    Args:
        turns: Turns used by this function.
        cap: Cap as a number.

    Returns:
        The turns.
    """
    if len(turns) <= cap:
        return turns

    step = len(turns) / float(cap)

    return [turns[int(i * step)] for i in range(cap)]


def _cache_lodo_predictors(
    pretrain_dir: Path, corpora: dict[str, list[SessionRecord]], artifacts: dict[str, str]
) -> None:
    """Fit leave-one-dataset-out checkpoints that are not already on disk.

    Args:
        pretrain_dir: Directory that stores the cached checkpoints.
        corpora: Pretraining sessions keyed by dataset name.
        artifacts: Paths recorded for checkpoints that exist after this call.
    """
    for target_group in ("tracelab", "swesmith", "openhands", "taubench", "repo"):
        lodo_path = pretrain_dir / f"lodo_{target_group}.npz"

        lodo_lin_path = pretrain_dir / f"lodo_lin_{target_group}.npz"

        if not lodo_path.exists() or not lodo_lin_path.exists():
            pooled: list[LabeledTurn] = []

            for name, sess_list in sorted(corpora.items()):
                if name == target_group:
                    continue

                turns = [t for s in sess_list for t in s.turns]

                pooled.extend(_subsample_turns(turns, 9000))

            if pooled and not lodo_path.exists():
                lodo_pred = PretrainedMultiCorpusMlpPredictor()

                lodo_pred.fit_pretrain(pooled)

                lodo_pred.save(lodo_path)

            if pooled and not lodo_lin_path.exists():
                lodo_lin = PretrainedHashedLinearPredictor()

                lodo_lin.fit_pretrain(pooled)

                lodo_lin.save(lodo_lin_path)

        if lodo_path.exists():
            artifacts[f"lodo_{target_group}"] = str(lodo_path)

        if lodo_lin_path.exists():
            artifacts[f"lodo_lin_{target_group}"] = str(lodo_lin_path)


def prepare_pretrain_artifacts(pretrain_dir: Path, corpora: dict[str, list[SessionRecord]]) -> dict[str, str]:
    """Train and cache Family D pretraining checkpoints into ``pretrain_dir``.

    Args:
        pretrain_dir: Pretrain directory whose mkdir is read.
        corpora: Corpora passed to cache lodo predictors.

    Returns:
        The artifacts.
    """
    pretrain_dir.mkdir(parents=True, exist_ok=True)

    artifacts: dict[str, str] = {}

    if "tracelab" in corpora:
        tl_path = pretrain_dir / "tracelab_prior.json"

        if not tl_path.exists():
            tl_turns = [t for s in corpora["tracelab"] for t in s.turns]

            tl_pred = PretrainedTraceLabPriorPredictor()

            tl_pred.fit_pretrain(tl_turns)

            tl_pred.save(tl_path)

        artifacts["tracelab_prior"] = str(tl_path)

    if "swesmith" in corpora:
        swe_path = pretrain_dir / "swesmith_text_nn.npz"

        if not swe_path.exists():
            swe_turns = [t for s in corpora["swesmith"] for t in s.turns]

            swe_pred = PretrainedTextNnPredictor()

            swe_pred.fit_pretrain(_subsample_turns(swe_turns, 24_000))

            swe_pred.save(swe_path)

        artifacts["swesmith_text_nn"] = str(swe_path)

    _cache_lodo_predictors(pretrain_dir, corpora, artifacts)

    return artifacts


def _build_predictor_for_task(
    predictor_name: str,
    benchmark: str,
    regime: str,
    artifacts: dict[str, str],
) -> BasePredictor:
    """Build the predictor for task.

    Args:
        predictor_name: Predictor name text.
        benchmark: Benchmark passed to lodo group.
        regime: Regime text.
        artifacts: Artifacts used by this function.

    Returns:
        The built predictor for task.
    """
    online_adapt = regime == "pretrained_online"

    if predictor_name == "pretrain_tracelab_prior":
        path = Path(artifacts["tracelab_prior"])

        return PretrainedTraceLabPriorPredictor.load(path, online_adapt=online_adapt)

    if predictor_name == "pretrain_swesmith_text_nn":
        pred = PretrainedTextNnPredictor(online_adapt=online_adapt)

        pred.load(Path(artifacts["swesmith_text_nn"]))

        pred.reset_to_pretrained(online_adapt=online_adapt)

        return pred

    if predictor_name == "pretrain_lodo_feature_mlp":
        pred = PretrainedMultiCorpusMlpPredictor(online_adapt=online_adapt)

        group = _lodo_group(benchmark)

        pred.load(Path(artifacts[f"lodo_{group}"]))

        pred.reset_to_pretrained(online_adapt=online_adapt)

        return pred

    if predictor_name == "hybrid_pretrained_hashed_linear":
        pred = PretrainedHashedLinearPredictor(online_adapt=online_adapt)

        group = _lodo_group(benchmark)

        pred.load(Path(artifacts[f"lodo_lin_{group}"]))

        pred.reset_to_pretrained(online_adapt=online_adapt)

        return pred

    return PREDICTOR_REGISTRY[predictor_name]()


def _metric_rows(
    estimator: BasePredictor,
    benchmark: str,
    regime: str,
    points: Sequence[OperatingPoint],
    probs_by_cutoff: dict[float, list[float]],
    truth_by_cutoff: dict[float, list[bool]],
    wait_med_by_ts: dict[float, list[bool]],
    wait_prob_by_ts: dict[float, list[float]],
    has_real_waits: bool,
    first_idx: np.ndarray,
    p50_us: float,
    p99_us: float,
) -> list[dict[str, Any]]:
    """Build one metrics row for every operating point.

    Args:
        estimator: Predictor that produced the probabilities.
        benchmark: Benchmark name stored on each row.
        regime: Training regime stored on each row.
        points: Operating points to score.
        probs_by_cutoff: Predicted probabilities keyed by the long-turn cutoff.
        truth_by_cutoff: Long-turn labels keyed by the same cutoff.
        wait_med_by_ts: Median-wait coverage flags keyed by staging time.
        wait_prob_by_ts: Wait-coverage probabilities keyed by staging time.
        has_real_waits: Whether the sessions record tool waits.
        first_idx: Indexes of the first time each command signature was seen.
        p50_us: Median inference time in microseconds.
        p99_us: 99th percentile inference time in microseconds.

    Returns:
        One row of rounded metrics per operating point.
    """
    rows: list[dict[str, Any]] = []

    for pt in points:
        yt_all = truth_by_cutoff[pt.l_star_0]

        ps_all = probs_by_cutoff[pt.l_star_0]

        wm_all = wait_med_by_ts[pt.t_stage_s] if has_real_waits else None

        wp_all = wait_prob_by_ts[pt.t_stage_s] if has_real_waits else None

        m_all = compute_binary_metrics(yt_all, ps_all, pt, (), has_real_waits, wait_med_flags=wm_all, wait_probs=wp_all)

        yt_first = [yt_all[i] for i in first_idx]

        ps_first = [ps_all[i] for i in first_idx]

        wm_first = [wm_all[i] for i in first_idx] if wm_all is not None else None

        wp_first = [wp_all[i] for i in first_idx] if wp_all is not None else None

        m_first = compute_binary_metrics(
            yt_first, ps_first, pt, (), has_real_waits, wait_med_flags=wm_first, wait_probs=wp_first
        )

        row = {
            "predictor": estimator.name,
            "family": estimator.family,
            "benchmark": benchmark,
            "regime": regime,
            "b": pt.b,
            "mode": pt.mode,
            "l_star_0": pt.l_star_0,
            "p_threshold": round(pt.p_threshold, 6),
            "has_real_waits": has_real_waits,
            "infer_p50_us": round(p50_us, 2),
            "infer_p99_us": round(p99_us, 2),
        }

        row.update(
            {
                "n_turns": m_all["n_turns"],
                "n_long": m_all["n_long"],
                "base_rate": round(m_all["base_rate"], 6),
                "precision": round(m_all["precision"], 6),
                "recall": round(m_all["recall"], 6),
                "f1": round(m_all["f1"], 6),
                "pr_auc": round(m_all["pr_auc"], 6),
                "roc_auc": round(m_all["roc_auc"], 6),
                "brier": round(m_all["brier"], 6),
            }
        )

        row.update(
            {
                "net_gain_s": round(m_all["net_gain_s"], 4),
                "oracle_gain_capture_pct": round(m_all["oracle_gain_capture_pct"], 4),
                "wait_cover_rate_true_long": m_all["wait_cover_rate_true_long"],
                "wait_cover_prob_true_long": m_all["wait_cover_prob_true_long"],
            }
        )

        row.update(
            {
                "first_seen_n_turns": m_first["n_turns"],
                "first_seen_n_long": m_first["n_long"],
                "first_seen_precision": round(m_first["precision"], 6),
                "first_seen_recall": round(m_first["recall"], 6),
                "first_seen_pr_auc": round(m_first["pr_auc"], 6),
                "first_seen_oracle_capture_pct": round(m_first["oracle_gain_capture_pct"], 4),
            }
        )

        rows.append(row)

    return rows


def evaluate_predictor_on_benchmark(
    predictor_name: str,
    benchmark: str,
    regime: str,
    train_sessions: Sequence[SessionRecord],
    eval_sessions: Sequence[SessionRecord],
    points: Sequence[OperatingPoint],
    artifacts: dict[str, str],
) -> list[dict[str, Any]]:
    """Run one ``(predictor, benchmark, regime)`` evaluation across all operating points.

    Args:
        predictor_name: Predictor name passed to build predictor for task.
        benchmark: Benchmark passed to build predictor for task.
        regime: Regime passed to build predictor for task.
        train_sessions: Train sessions used by this function.
        eval_sessions: Eval sessions walked one sess at a time.
        points: Points passed to metric rows.
        artifacts: Artifacts passed to build predictor for task.

    Returns:
        The metric rows.
    """
    estimator = _build_predictor_for_task(predictor_name, benchmark, regime, artifacts)

    if regime == "in_domain" and train_sessions:
        train_turns = [t for s in train_sessions for t in s.turns]

        estimator.fit_offline(train_turns)

    unique_cutoffs = sorted({pt.l_star_0 for pt in points})

    unique_stage_ts = sorted({pt.t_stage_s for pt in points})

    has_real_waits = bool(eval_sessions and eval_sessions[0].has_real_waits)

    probs_by_cutoff: dict[float, list[float]] = {c: [] for c in unique_cutoffs}

    truth_by_cutoff: dict[float, list[bool]] = {c: [] for c in unique_cutoffs}

    wait_med_by_ts: dict[float, list[bool]] = {ts: [] for ts in unique_stage_ts}

    wait_prob_by_ts: dict[float, list[float]] = {ts: [] for ts in unique_stage_ts}

    first_seen_flags: list[bool] = []

    infer_ns: list[int] = []

    for sess in eval_sessions:
        seen_sigs: set[str] = set()

        for turn in sess.turns:
            has_tool = any(c is not None for c in turn.features.categories)

            if has_tool:
                sig = command_signature(turn.features)

                is_first = sig not in seen_sigs

                seen_sigs.add(sig)

                first_seen_flags.append(is_first)

                first_wait: tuple[float, ...] = ()

                for idx, cutoff in enumerate(unique_cutoffs):
                    t0 = time.perf_counter_ns()

                    est = estimator.predict(turn.features, cutoff)

                    t1 = time.perf_counter_ns()

                    if idx == 0:
                        infer_ns.append(t1 - t0)

                        first_wait = est.waits_s

                    probs_by_cutoff[cutoff].append(est.p_long)

                    truth_by_cutoff[cutoff].append(turn.append_tokens >= cutoff)

                if has_real_waits:
                    med_wait = median(first_wait) if first_wait else None

                    n_waits = len(first_wait)

                    for ts in unique_stage_ts:
                        med_ok = med_wait is not None and med_wait >= ts

                        prob_ok = (sum(w >= ts for w in first_wait) / n_waits) if n_waits else 0.0

                        wait_med_by_ts[ts].append(med_ok)

                        wait_prob_by_ts[ts].append(prob_ok)

            estimator.update(turn.features, turn.append_tokens, turn.wait_s)

    p50_us = float(np.percentile(infer_ns, 50) / 1000.0) if infer_ns else 0.0

    p99_us = float(np.percentile(infer_ns, 99) / 1000.0) if infer_ns else 0.0

    first_mask = np.asarray(first_seen_flags, dtype=bool)

    first_idx = np.where(first_mask)[0]

    return _metric_rows(
        estimator,
        benchmark,
        regime,
        points,
        probs_by_cutoff,
        truth_by_cutoff,
        wait_med_by_ts,
        wait_prob_by_ts,
        has_real_waits,
        first_idx,
        p50_us,
        p99_us,
    )


_WORKER_STATE: dict[str, Any] = {}


def _init_worker(state: dict[str, Any]) -> None:
    """Install the shared state for one benchmark worker process.

    Args:
        state: State used by this function.
    """
    _WORKER_STATE.clear()

    _WORKER_STATE.update(state)


def _run_eval_task(task: tuple[str, str, str]) -> list[dict[str, Any]]:
    """Run the eval task.

    Args:
        task: Task used by this function.

    Returns:
        The evaluate predictor on benchmark.
    """
    predictor_name, benchmark, regime = task

    splits = _WORKER_STATE["splits"][benchmark]

    return evaluate_predictor_on_benchmark(
        predictor_name=predictor_name,
        benchmark=benchmark,
        regime=regime,
        train_sessions=splits["train"],
        eval_sessions=splits["eval"],
        points=_WORKER_STATE["points"],
        artifacts=_WORKER_STATE["artifacts"],
    )


def _run_cost_task(task: tuple[str, str, str, int, bool]) -> dict[str, Any]:
    """Run the cost task.

    Args:
        task: Task used by this function.

    Returns:
        The row.
    """
    predictor_name, benchmark, regime, b, inline_handles = task

    splits = _WORKER_STATE["splits"][benchmark]

    p, waste = _WORKER_STATE["calibrated"]

    artifacts = _WORKER_STATE["artifacts"]

    if predictor_name in ("reactive", "stage_always", "oracle"):
        row = replay_policy_cost(splits["eval"], p, waste, b, predictor_name, inline_handles=inline_handles)

        row["predictor"] = predictor_name

        row["family"] = "reference"

        row["regime"] = "reference"
    else:
        train_turns = [t for s in splits["train"] for t in s.turns] if regime == "in_domain" else []

        row = replay_policy_cost(
            splits["eval"],
            p,
            waste,
            b,
            "predictor",
            predictor_factory=lambda: _build_predictor_for_task(predictor_name, benchmark, regime, artifacts),
            train_turns=train_turns,
            inline_handles=inline_handles,
        )

        row["predictor"] = predictor_name

        row["family"] = PREDICTOR_REGISTRY[predictor_name]().family

        row["regime"] = regime

    row["benchmark"] = benchmark

    return row


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write the csv.

    Args:
        path: Path whose parent is read.
        rows: Rows passed to writerows.
    """
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(rows[0].keys())

    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)

        writer.writeheader()

        writer.writerows(rows)


def _plot_accuracy_figures(
    by_pred: dict[str, list[dict[str, Any]]], family_colors: dict[str, str], fig_dir: Path
) -> None:
    """Write the PR-AUC, oracle-capture, and latency comparison figures.

    Args:
        by_pred: Metric rows keyed by predictor name.
        family_colors: Hex colors keyed by predictor family.
        fig_dir: Directory that receives the PNG files.
    """
    preds = sorted(by_pred.keys(), key=lambda k: np.mean([x["pr_auc"] for x in by_pred[k]]))

    all_means = [float(np.mean([x["pr_auc"] for x in by_pred[k]])) for k in preds]

    first_means = [float(np.mean([x["first_seen_pr_auc"] for x in by_pred[k]])) for k in preds]

    colors = [family_colors.get(by_pred[k][0]["family"], "#888888") for k in preds]

    y = np.arange(len(preds))

    fig, ax = plt.subplots(figsize=(10.5, 9.0))

    ax.barh(y + 0.18, all_means, height=0.35, color=colors, alpha=0.95, label="All tool turns")

    ax.barh(y - 0.18, first_means, height=0.35, color=colors, alpha=0.45, label="First-seen only")

    ax.set_yticks(y)

    ax.set_yticklabels(preds, fontsize=9)

    ax.set_xlabel("Mean PR-AUC across 5 agent workloads (b=8 pull)")

    ax.set_title("Predictor PR-AUC Comparison: All Turns vs First-Seen Turns")

    ax.legend(loc="lower right")

    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()

    fig.savefig(fig_dir / "family_pr_auc.png", dpi=160)

    plt.close(fig)

    cap_means = [float(np.mean([x["oracle_gain_capture_pct"] for x in by_pred[k]])) for k in preds]

    fig, ax = plt.subplots(figsize=(10.5, 9.0))

    ax.barh(y, cap_means, height=0.6, color=colors)

    ax.axvline(0.0, color="black", linewidth=1.0)

    ax.set_yticks(y)

    ax.set_yticklabels(preds, fontsize=9)

    ax.set_xlabel("Mean Oracle Net Gain Capture (%) at b=8 pull")

    ax.set_title("Staging Utility Capture vs Baseline and Oracle (b=8 pull)")

    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()

    fig.savefig(fig_dir / "oracle_gain_capture.png", dpi=160)

    plt.close(fig)

    lat_means = [float(np.mean([x["infer_p50_us"] for x in by_pred[k]])) for k in preds]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for p_name, x_lat, y_pr, col in zip(preds, lat_means, all_means, colors, strict=True):
        ax.scatter([x_lat], [y_pr], color=col, s=70)

        ax.annotate(p_name, (x_lat, y_pr), fontsize=7.5, xytext=(4, 2), textcoords="offset points")

    ax.set_xscale("log")

    ax.set_xlabel("Median predict() latency (microseconds, log scale)")

    ax.set_ylabel("Mean PR-AUC (5 workloads, b=8)")

    ax.set_title("Inference Latency vs Accuracy Pareto Frontier")

    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    fig.savefig(fig_dir / "latency_vs_accuracy.png", dpi=160)

    plt.close(fig)


def _plot_cost_savings(cost_rows: list[dict[str, Any]], fig_dir: Path) -> None:
    """Write the calibrated cost-savings bar chart.

    Args:
        cost_rows: Cost replay rows for every policy and benchmark.
        fig_dir: Directory that receives the PNG file.
    """
    fig, ax = plt.subplots(figsize=(9, 4.5))

    reactive_costs = {
        (r["benchmark"], r["b"], r["inline_handles"]): r["cost_s"] for r in cost_rows if r["predictor"] == "reactive"
    }

    top_names = [
        "baseline_empirical",
        "session_markov",
        "arg_hashed_linear",
        "classic_gbdt",
        "hybrid_arg_session_linear",
        "hybrid_online_hedge_ensemble",
        "nn_feature_mlp",
        "oracle",
    ]

    bms = sorted({r["benchmark"] for r in cost_rows if r["b"] == 16 and not r["inline_handles"]})

    x_idx = np.arange(len(bms))

    width = 0.10

    for offset_i, pname in enumerate(top_names):
        savings = []

        for bm in bms:
            ref = reactive_costs.get((bm, 16, False), 1.0)

            match = [
                r
                for r in cost_rows
                if r["benchmark"] == bm and r["b"] == 16 and not r["inline_handles"] and r["predictor"] == pname
            ]

            savings.append(100.0 * (ref - match[0]["cost_s"]) / ref if match else 0.0)

        ax.bar(x_idx + offset_i * width, savings, width=width, label=pname)

    ax.set_xticks(x_idx + width * (len(top_names) - 1) / 2.0)

    ax.set_xticklabels(bms, rotation=15, ha="right", fontsize=8)

    ax.set_ylabel("Cost Savings vs Reactive (%)")

    ax.set_title("End-to-End Calibrated A100 Cost Savings (b=16)")

    ax.legend(fontsize=8)

    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(fig_dir / "cost_replay_b16.png", dpi=160)

    plt.close(fig)


def _plot_figures(
    metrics_rows: list[dict[str, Any]],
    cost_rows: list[dict[str, Any]],
    fig_dir: Path,
) -> None:
    """Plot the figures.

    Args:
        metrics_rows: Metrics rows used by this function.
        cost_rows: Cost rows passed to plot cost savings.
        fig_dir: Fig directory whose mkdir is read.
    """
    fig_dir.mkdir(parents=True, exist_ok=True)

    family_colors = {
        "statistical": "#4C78A8",
        "argument": "#F58518",
        "neural": "#54A24B",
        "pretrain": "#B279A2",
        "classical": "#E45756",
        "hybrid": "#72B7B2",
    }

    # Plot 1: Mean PR-AUC across primary arg-rich benchmarks at b=8 pull.
    primary_bms = {"swesmith-mini", "openhands", "taubench", "tracelab-claude", "tracelab-codex"}

    sub = [
        r
        for r in metrics_rows
        if r["b"] == 8
        and r["mode"] == "pull"
        and r["benchmark"] in primary_bms
        and ((r["family"] != "pretrain" and r["regime"] == "in_domain") or r["regime"] == "pretrained_online")
    ]

    by_pred: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in sub:
        by_pred[r["predictor"]].append(r)

    if by_pred:
        _plot_accuracy_figures(by_pred, family_colors, fig_dir)

    # Plot 4: Cold-start vs Pretrained Lift (swesmith-mini & openhands & taubench).
    cs_bms = {"swesmith-mini", "openhands", "taubench"}

    cs_rows = [r for r in metrics_rows if r["b"] == 8 and r["mode"] == "pull" and r["benchmark"] in cs_bms]

    targets = [
        ("baseline_empirical (cold)", "baseline_empirical", "cold_start"),
        ("beta_shrinkage (cold)", "beta_shrinkage", "cold_start"),
        ("arg_caps_heuristic (cold)", "arg_caps_heuristic", "cold_start"),
        ("arg_hashed_linear (cold)", "arg_hashed_linear", "cold_start"),
        ("hybrid_arg_session_linear (cold)", "hybrid_arg_session_linear", "cold_start"),
    ]

    targets.extend(
        [
            ("hybrid_online_hedge_ensemble (cold)", "hybrid_online_hedge_ensemble", "cold_start"),
            ("pretrain_tracelab_prior (0-shot)", "pretrain_tracelab_prior", "pretrained_zero_shot"),
            ("pretrain_tracelab_prior (+online)", "pretrain_tracelab_prior", "pretrained_online"),
            ("pretrain_swesmith_text_nn (0-shot)", "pretrain_swesmith_text_nn", "pretrained_zero_shot"),
        ]
    )

    targets.extend(
        [
            ("pretrain_swesmith_text_nn (+online)", "pretrain_swesmith_text_nn", "pretrained_online"),
            ("pretrain_lodo_feature_mlp (0-shot)", "pretrain_lodo_feature_mlp", "pretrained_zero_shot"),
            ("pretrain_lodo_feature_mlp (+online)", "pretrain_lodo_feature_mlp", "pretrained_online"),
        ]
    )

    targets.extend(
        [
            ("hybrid_pretrained_hashed_linear (0-shot)", "hybrid_pretrained_hashed_linear", "pretrained_zero_shot"),
            ("hybrid_pretrained_hashed_linear (+online)", "hybrid_pretrained_hashed_linear", "pretrained_online"),
        ]
    )

    labels, vals = [], []

    for label, p_name, reg in targets:
        matched = [r["pr_auc"] for r in cs_rows if r["predictor"] == p_name and r["regime"] == reg]

        if matched:
            labels.append(label)

            vals.append(float(np.mean(matched)))

    if labels:
        fig, ax = plt.subplots(figsize=(10.5, 6.5))

        y_cs = np.arange(len(labels))

        ax.barh(y_cs, vals, color="#B279A2")

        ax.set_yticks(y_cs)

        ax.set_yticklabels(labels, fontsize=9)

        ax.set_xlabel("Mean PR-AUC on Zero Target Training Splits (b=8)")

        ax.set_title("Cold-Start vs Pretrained Transfer on Unseen Target Workloads")

        ax.grid(axis="x", alpha=0.3)

        fig.tight_layout()

        fig.savefig(fig_dir / "cold_start_vs_pretrain.png", dpi=160)

        plt.close(fig)

    if cost_rows:
        _plot_cost_savings(cost_rows, fig_dir)


def _write_summary_and_report(
    metrics_rows: list[dict[str, Any]],
    cost_rows: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    """Write the summary and report.

    Args:
        metrics_rows: Metrics rows used by this function.
        cost_rows: Cost rows used by this function.
        out_dir: Filesystem path of the out directory.

    Returns:
        The summary.
    """
    primary_bms = {"swesmith-mini", "openhands", "taubench", "tracelab-claude", "tracelab-codex"}

    focus = [
        r
        for r in metrics_rows
        if r["b"] == 8
        and r["mode"] == "pull"
        and r["benchmark"] in primary_bms
        and ((r["family"] != "pretrain" and r["regime"] == "in_domain") or r["regime"] == "pretrained_online")
    ]

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in focus:
        grouped[r["predictor"]].append(r)

    leaderboard: list[dict[str, Any]] = []

    for pred, rows in grouped.items():
        _fields = {
            "predictor": pred,
            "family": rows[0]["family"],
            "mean_pr_auc": round(float(np.mean([r["pr_auc"] for r in rows])), 4),
            "mean_first_seen_pr_auc": round(float(np.mean([r["first_seen_pr_auc"] for r in rows])), 4),
            "mean_oracle_capture_pct": round(float(np.mean([r["oracle_gain_capture_pct"] for r in rows])), 2),
        }

        _fields.update(
            {
                "mean_brier": round(float(np.mean([r["brier"] for r in rows])), 4),
                "mean_infer_p50_us": round(float(np.mean([r["infer_p50_us"] for r in rows])), 1),
            }
        )

        leaderboard.append(_fields)

    leaderboard.sort(key=lambda r: -r["mean_pr_auc"])

    summary = {"leaderboard_b8_pull": leaderboard, "n_metric_rows": len(metrics_rows), "n_cost_rows": len(cost_rows)}

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Predictor Exploration Lab Report",
        "",
        "## Aggregate Leaderboard (5 Public Agent Workloads, b=8 Pull, L*_0=971)",
        "",
        "| Predictor | Family | PR-AUC | First-Seen PR-AUC | Oracle Gain Capture (%) | Brier | Infer p50 (us) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for row in leaderboard:
        lines.append(
            f"| `{row['predictor']}` | {row['family']} | {row['mean_pr_auc']:.4f} | "
            f"{row['mean_first_seen_pr_auc']:.4f} | {row['mean_oracle_capture_pct']:.2f}% | "
            f"{row['mean_brier']:.4f} | {row['mean_infer_p50_us']:.1f} |"
        )

    lines.extend(["", "## Calibrated A100 Cost-Model Replay (b=16, No Inline Handles)", ""])

    reactive_costs = {
        (r["benchmark"], r["b"], r["inline_handles"]): r["cost_s"] for r in cost_rows if r["predictor"] == "reactive"
    }

    lines.append("| Benchmark | Policy | Regime | Cost (s) | Savings vs Reactive |")

    lines.append("|---|---|---|---:|---:|")

    _group = sorted(
        (row for row in cost_rows if row["b"] == 16 and not row["inline_handles"]),
        key=lambda x: (x["benchmark"], x["cost_s"]),
    )

    for r in _group:
        ref = reactive_costs.get((r["benchmark"], 16, False), r["cost_s"])

        sav = 100.0 * (ref - r["cost_s"]) / ref if ref > 0 else 0.0

        lines.append(f"| {r['benchmark']} | `{r['predictor']}` | {r['regime']} | {r['cost_s']:.2f} | {sav:+.2f}% |")

    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return summary


_COLD_START_PREDICTORS = frozenset(
    {
        "baseline_empirical",
        "beta_shrinkage",
        "session_markov",
        "arg_compound_key",
        "arg_subcommand_hierarchy",
        "arg_caps_heuristic",
        "arg_hashed_linear",
        "nn_feature_mlp",
        "nn_session_gru",
        "classic_naive_bayes",
        "classic_ridge_loglen",
        "classic_knn_tfidf",
        "hybrid_arg_session_linear",
        "hybrid_linear_plus_session_bayes",
        "hybrid_online_hedge_ensemble",
    }
)

_COST_PREDICTORS = (
    "reactive",
    "stage_always",
    "oracle",
    "baseline_empirical",
    "beta_shrinkage",
    "session_markov",
    "arg_compound_key",
    "arg_subcommand_hierarchy",
    "arg_caps_heuristic",
    "arg_hashed_linear",
    "nn_feature_mlp",
    "nn_text_embed_mlp",
)

_COST_PREDICTORS += (
    "nn_session_gru",
    "pretrain_tracelab_prior",
    "pretrain_lodo_feature_mlp",
    "classic_naive_bayes",
    "classic_ridge_loglen",
    "classic_gbdt",
    "classic_random_forest",
    "classic_knn_tfidf",
    "hybrid_arg_session_linear",
    "hybrid_linear_plus_session_bayes",
    "hybrid_gbdt_with_text_oof",
    "hybrid_pretrained_hashed_linear",
    "hybrid_online_hedge_ensemble",
)


def _evaluation_tasks(
    splits: dict[str, dict[str, list[SessionRecord]]], artifacts: dict[str, str]
) -> list[tuple[str, str, str]]:
    """List the predictor, benchmark, and regime combinations to score.

    Args:
        splits: Train and eval sessions keyed by benchmark.
        artifacts: Pretraining checkpoint paths keyed by artifact name.

    Returns:
        Tasks as predictor name, benchmark, and regime.
    """
    eval_tasks: list[tuple[str, str, str]] = []

    for bm in sorted(splits):
        has_train = bool(splits[bm]["train"])

        for pname, factory in PREDICTOR_REGISTRY.items():
            family = factory().family

            if family == "pretrain":
                _append_pretrained_task(eval_tasks, pname, bm, artifacts)
            elif has_train:
                eval_tasks.append((pname, bm, "in_domain"))

            if family != "pretrain" and pname in _COLD_START_PREDICTORS:
                eval_tasks.append((pname, bm, "cold_start"))

    return eval_tasks


def _append_pretrained_task(tasks: list[tuple[str, str, str]], pname: str, bm: str, artifacts: dict[str, str]) -> None:
    """Append the zero-shot and online tasks when this predictor's checkpoint exists.

    Args:
        tasks: Task list to extend.
        pname: Predictor name.
        bm: Benchmark name.
        artifacts: Pretraining checkpoint paths keyed by artifact name.
    """
    if pname == "pretrain_tracelab_prior" and "tracelab_prior" in artifacts:
        tasks.append((pname, bm, "pretrained_zero_shot"))

        tasks.append((pname, bm, "pretrained_online"))
    elif pname == "pretrain_swesmith_text_nn" and "swesmith_text_nn" in artifacts:
        tasks.append((pname, bm, "pretrained_zero_shot"))

        tasks.append((pname, bm, "pretrained_online"))
    elif pname == "pretrain_lodo_feature_mlp" and f"lodo_{_lodo_group(bm)}" in artifacts:
        tasks.append((pname, bm, "pretrained_zero_shot"))

        tasks.append((pname, bm, "pretrained_online"))
    elif pname == "hybrid_pretrained_hashed_linear" and f"lodo_lin_{_lodo_group(bm)}" in artifacts:
        tasks.append((pname, bm, "pretrained_zero_shot"))

        tasks.append((pname, bm, "pretrained_online"))


def _cost_replay_tasks(
    splits: dict[str, dict[str, list[SessionRecord]]], artifacts: dict[str, str]
) -> list[tuple[str, str, str, int, bool]]:
    """List cost-replay tasks for benchmarks that record tool waits.

    Args:
        splits: Train and eval sessions keyed by benchmark.
        artifacts: Pretraining checkpoint paths keyed by artifact name.

    Returns:
        Tasks as predictor, benchmark, regime, batch size, and inline-handle flag.
    """
    cost_tasks: list[tuple[str, str, str, int, bool]] = []

    wait_bms = [bm for bm, group in splits.items() if group["eval"] and group["eval"][0].has_real_waits]

    for bm in wait_bms:
        has_train = bool(splits[bm]["train"])

        handle_opts = (False, True) if bm.startswith("repo-") else (False,)

        for batch, inline_handles in ((b, ih) for b in (4, 16) for ih in handle_opts):
            for pname in _COST_PREDICTORS:
                regime = _cost_regime(pname, bm, has_train, artifacts)

                if regime is not None:
                    cost_tasks.append((pname, bm, regime, batch, inline_handles))

    return cost_tasks


def _cost_regime(pname: str, bm: str, has_train: bool, artifacts: dict[str, str]) -> str | None:
    """Return the cost-replay regime, or None when its checkpoint is missing.

    Args:
        pname: Predictor or reference policy name.
        bm: Benchmark name.
        has_train: Whether the benchmark has a training split.
        artifacts: Pretraining checkpoint paths keyed by artifact name.

    Returns:
        Regime name, or None when this predictor should be skipped.
    """
    if pname in ("reactive", "stage_always", "oracle"):
        return "reference"

    if pname == "hybrid_pretrained_hashed_linear":
        if f"lodo_lin_{_lodo_group(bm)}" in artifacts:
            return "pretrained_online"

        return None

    if pname.startswith("pretrain_"):
        key = "tracelab_prior" if pname == "pretrain_tracelab_prior" else f"lodo_{_lodo_group(bm)}"

        if key in artifacts:
            return "pretrained_online"

        return None

    return "in_domain" if has_train else "cold_start"


def _collect_parallel(
    state: dict[str, Any],
    eval_tasks: list[tuple[str, str, str]],
    cost_tasks: list[tuple[str, str, str, int, bool]],
    max_workers: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run evaluation and cost tasks in a process pool.

    Args:
        state: Worker initializer state.
        eval_tasks: Predictor scoring tasks.
        cost_tasks: Cost replay tasks.
        max_workers: Worker count, or None to use a small default.

    Returns:
        Metric rows and cost rows in completion order.
    """
    t0 = time.perf_counter()

    workers = max_workers or min(12, os.cpu_count() or 4)

    metrics_rows: list[dict[str, Any]] = []

    cost_rows: list[dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(state,)) as pool:
        eval_futs = [pool.submit(_run_eval_task, task) for task in eval_tasks]

        cost_futs = [pool.submit(_run_cost_task, ctask) for ctask in cost_tasks]

        for done_e, fut in enumerate(as_completed(eval_futs), 1):
            metrics_rows.extend(fut.result())

            if done_e % 25 == 0 or done_e == len(eval_tasks):
                print(f"[benchmark] eval {done_e}/{len(eval_tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)

        for done_c, fut in enumerate(as_completed(cost_futs), 1):
            cost_rows.append(fut.result())

            if done_c % 25 == 0 or done_c == len(cost_tasks):
                print(f"[benchmark] cost {done_c}/{len(cost_tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    return metrics_rows, cost_rows


def run_benchmark(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    normalized_dir: Path = NORMALIZED_DIR,
    thresholds_path: Path = DEFAULT_THRESHOLDS_PATH,
    max_workers: int | None = None,
    sequential: bool = False,
) -> dict[str, Any]:
    """Execute the full parallel predictor benchmark and write CSV, JSON, PNG, and Markdown outputs.

    Args:
        out_dir: Destination directory for metrics, figures, and summary files.
        normalized_dir: Directory containing normalized dataset JSONLs.
        thresholds_path: Calibrated A100 thresholds YAML path.
        max_workers: Worker process count for parallel execution.
        sequential: Run in-process without spawning workers when True.

    Returns:
        Summary dictionary matching ``summary.json``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    benchmarks = load_all_eval_benchmarks(normalized_dir)

    corpora = load_pretrain_corpora(normalized_dir)

    points = load_operating_points(thresholds_path)

    calibrated = load_calibrated_setup()

    splits: dict[str, dict[str, list[SessionRecord]]] = {}

    for bm, sessions in sorted(benchmarks.items()):
        if bm.startswith("repo-"):
            # Keep repo sessions as train/eval split and also evaluate cold-start over all eval turns.
            train_s, eval_s = split_sessions(sessions, train_percent=25)

            if not train_s or not eval_s:
                train_s, eval_s = [], list(sessions)

            splits[bm] = {"train": train_s, "eval": eval_s}
        else:
            train_s, eval_s = split_sessions(sessions, train_percent=25)

            splits[bm] = {"train": train_s, "eval": eval_s}

    artifacts = prepare_pretrain_artifacts(out_dir / "pretrained", corpora)

    eval_tasks = _evaluation_tasks(splits, artifacts)

    cost_tasks = _cost_replay_tasks(splits, artifacts)

    state = {"splits": splits, "points": points, "artifacts": artifacts, "calibrated": calibrated}

    metrics_rows: list[dict[str, Any]] = []

    cost_rows: list[dict[str, Any]] = []

    if sequential:
        _init_worker(state)

        for task in eval_tasks:
            metrics_rows.extend(_run_eval_task(task))

        for ctask in cost_tasks:
            cost_rows.append(_run_cost_task(ctask))
    else:
        metrics_rows, cost_rows = _collect_parallel(state, eval_tasks, cost_tasks, max_workers)

    metrics_rows.sort(key=lambda r: (r["benchmark"], r["b"], r["mode"], r["regime"], r["predictor"]))

    cost_rows.sort(key=lambda r: (r["benchmark"], r["b"], r["inline_handles"], r["cost_s"]))

    _write_csv(out_dir / "metrics.csv", metrics_rows)

    _write_csv(out_dir / "cost_replay.csv", cost_rows)

    _plot_figures(metrics_rows, cost_rows, out_dir / "figures")

    return _write_summary_and_report(metrics_rows, cost_rows, out_dir)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the parallel predictor benchmark.

    Args:
        argv: Command-line arguments passed to parse arguments.

    Returns:
        Zero.
    """
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)

    parser.add_argument("--normalized-dir", type=Path, default=NORMALIZED_DIR)

    parser.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS_PATH)

    parser.add_argument("--workers", type=int, default=None)

    parser.add_argument("--sequential", action="store_true")

    args = parser.parse_args(argv)

    t0 = time.perf_counter()

    summary = run_benchmark(
        out_dir=args.out,
        normalized_dir=args.normalized_dir,
        thresholds_path=args.thresholds,
        max_workers=args.workers,
        sequential=args.sequential,
    )

    dt = time.perf_counter() - t0

    print(f"Benchmark completed in {dt:.1f}s -> {args.out}")

    print(json.dumps(summary, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
