"""Parallel predictor benchmarking harness, metrics, plots, and report generator.

Scores every design in ``proxy.predictors.PREDICTORS`` across downloaded public
datasets and checked-in repo traces using ``ProcessPoolExecutor``, then runs
calibrated A100 cost-model replays on datasets with real tool wait durations.
The regimes are ``in_domain`` (trained on the benchmark's training split),
``cold_start`` (untrained), and the two pretrained regimes of ``PRETRAINED_SOURCES``,
where a design starts from a checkpoint trained on other corpora.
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
from typing import Any, Literal

import matplotlib
import numpy as np

from analysis.predictors import scoring
from analysis.predictors.cost_replay import load_calibrated_setup, replay_policy_cost
from analysis.predictors.datasets import (
    NORMALIZED_DIR,
    load_all_eval_benchmarks,
    load_pretrain_corpora,
)
from proxy.cost import CostModel
from proxy.predictors import PREDICTORS, make_predictor
from proxy.predictors.base import LabeledTurn, ProxyPredictor
from proxy.predictors.models import evenly_sampled
from proxy.predictors.turns import SessionRecord

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_THRESHOLDS_PATH = Path("results/measure-first-2026-12-05/model/thresholds_a100.yaml")

DEFAULT_OUT_DIR = Path("runs/predictor_lab")


def load_operating_points(thresholds_path: Path = DEFAULT_THRESHOLDS_PATH) -> list[scoring.OperatingPoint]:
    """Load the A100 pull and recompute operating points used in benchmarking.

    Args:
        thresholds_path: Path to the calibrated thresholds YAML file.

    Returns:
        The five A100 pull and recompute operating points.
    """
    model = CostModel.load(thresholds_path)
    specs: tuple[tuple[int, Literal["pull", "recompute"], int, int], ...] = (
        (4, "pull", 8192, 0),
        (8, "pull", 8192, 0),
        (16, "pull", 8192, 0),
        (8, "recompute", 0, 8192),
        (16, "recompute", 0, 8192),
    )
    return [scoring.operating_point(model, b, mode, m_h, m_r) for b, mode, m_h, m_r in specs]


PRETRAINED_REGIMES = ("pretrained_zero_shot", "pretrained_online")
_LODO_GROUPS = ("tracelab", "swesmith", "openhands", "taubench", "repo")


@dataclass(frozen=True)
class PretrainedSource:
    """Pair a library design with the corpus it is trained on for the pretrained regimes.

    The pretrained regimes score ``design`` from a checkpoint trained on turns of another
    corpus. ``pretrained_zero_shot`` freezes it and ``pretrained_online`` keeps adapting.

    Attributes:
        design: Name in ``proxy.predictors.PREDICTORS``.
        corpus: Pretraining corpus name, or ``None`` to train leave-one-dataset-out on every
            corpus outside the scored benchmark's ``_lodo_group``.
        max_turns: Turns kept from each corpus, spread evenly, or ``None`` to keep all.
    """

    design: str
    corpus: str | None
    max_turns: int | None


PRETRAINED_SOURCES = (
    PretrainedSource("arg_subcommand_hierarchy", "tracelab", None),
    PretrainedSource("nn_text_embed_mlp", "swesmith", 24_000),
    PretrainedSource("nn_feature_mlp", None, 9000),
    PretrainedSource("arg_hashed_linear", None, 9000),
)
_PRETRAINED_BY_DESIGN = {source.design: source for source in PRETRAINED_SOURCES}


def _lodo_group(benchmark: str) -> str:
    """Return the dataset group of ``benchmark``, which leave-one-dataset-out training excludes."""
    if benchmark.startswith("tracelab"):
        return "tracelab"
    if benchmark.startswith("swesmith"):
        return "swesmith"
    if benchmark in ("openhands", "taubench"):
        return benchmark
    return "repo"


def _artifact_key(source: PretrainedSource, group: str) -> str:
    return f"{source.design}_{source.corpus or f'lodo_{group}'}"


def _pretraining_turns(
    source: PretrainedSource, group: str, corpora: dict[str, list[SessionRecord]]
) -> list[LabeledTurn]:
    """Pool the capped turns of the corpora ``source`` trains on for a benchmark group."""
    names = [source.corpus] if source.corpus else sorted(name for name in corpora if name != group)

    pooled: list[LabeledTurn] = []
    for name in names:
        turns = [t for s in corpora.get(name, ()) for t in s.turns]
        pooled.extend(turns if source.max_turns is None else evenly_sampled(turns, source.max_turns))
    return pooled


def prepare_pretrain_artifacts(pretrain_dir: Path, corpora: dict[str, list[SessionRecord]]) -> dict[str, str]:
    """Train and cache one checkpoint for each pretrained source and benchmark group.

    A checkpoint that already exists in ``pretrain_dir`` is reused. A source with a
    fixed corpus has one checkpoint. A leave-one-dataset-out source has one per group.

    Args:
        pretrain_dir: Directory that stores the checkpoints. It is created if absent.
        corpora: Pretraining sessions keyed by corpus name.

    Returns:
        Checkpoint paths keyed by ``_artifact_key``, for the checkpoints that exist.
    """
    pretrain_dir.mkdir(parents=True, exist_ok=True)

    artifacts: dict[str, str] = {}
    for source in PRETRAINED_SOURCES:
        for group in (source.corpus,) if source.corpus else _LODO_GROUPS:
            key = _artifact_key(source, group)
            path = pretrain_dir / f"{key}.npz"

            if not path.exists() and (turns := _pretraining_turns(source, group, corpora)):
                predictor = make_predictor(source.design)
                predictor.fit_offline(turns)
                predictor.save_checkpoint(path)

            if path.exists():
                artifacts[key] = str(path)
    return artifacts


def _pretrained_artifact(source: PretrainedSource, benchmark: str, artifacts: dict[str, str]) -> str | None:
    """Return the checkpoint path ``source`` uses to score ``benchmark``, if it was trained."""
    return artifacts.get(_artifact_key(source, source.corpus or _lodo_group(benchmark)))


def _build_predictor_for_task(
    predictor_name: str,
    benchmark: str,
    regime: str,
    artifacts: dict[str, str],
) -> ProxyPredictor:
    """Build a library design, loading its pretrained checkpoint in the pretrained regimes.

    Args:
        predictor_name: Name in ``PREDICTORS``.
        benchmark: Benchmark being scored. It selects the leave-one-dataset-out checkpoint.
        regime: ``in_domain``, ``cold_start`` or one of ``PRETRAINED_REGIMES``.
        artifacts: Checkpoint paths from ``prepare_pretrain_artifacts``.

    Returns:
        An untrained predictor, or one restored from its checkpoint and frozen unless
        ``regime`` is ``pretrained_online``.

    Raises:
        ValueError: If ``predictor_name`` is not a design.
        KeyError: In a pretrained regime, if ``predictor_name`` has no pretrained source or checkpoint.
    """
    predictor = make_predictor(predictor_name)
    if regime in PRETRAINED_REGIMES:
        path = _pretrained_artifact(_PRETRAINED_BY_DESIGN[predictor_name], benchmark, artifacts)
        if path is None:
            raise KeyError(f"no pretrained checkpoint of {predictor_name} for {benchmark}")
        predictor.load_checkpoint(path, online_adapt=regime == "pretrained_online")
    return predictor


def _row_family(family: str, regime: str) -> str:
    """Return the family reported for a row. Rows of the pretrained regimes form the family ``pretrain``."""
    return "pretrain" if regime in PRETRAINED_REGIMES else family


def _point_summary(
    scores: Sequence[scoring.PointScore], point: scoring.OperatingPoint, *, has_real_waits: bool
) -> dict[str, Any]:
    """Combine thresholded, ranking, utility, and wait-cover metrics for one slice."""
    summary = scoring.metrics(scores, point.p_threshold)
    utility = scoring.utility_metrics(scores, point)
    base_rate = summary["base_rate"]
    precision = summary["precision"]
    recall = summary["recall"]
    capture_pct = utility["oracle_gain_capture_pct"]

    return {
        "n_turns": summary["n_turns"],
        "n_long": summary["n_long"],
        "base_rate": 0.0 if base_rate is None else base_rate,
        "precision": 0.0 if precision is None else precision,
        "recall": 0.0 if recall is None else recall,
        "f1": utility["f1"],
        "pr_auc": utility["pr_auc"],
        "roc_auc": utility["roc_auc"],
        "brier": utility["brier"],
        "net_gain_s": utility["net_gain_s"],
        "oracle_gain_capture_pct": 0.0 if capture_pct is None else capture_pct,
        "wait_cover_rate_true_long": summary["wait_cover_rate_true_long"] if has_real_waits else None,
        "wait_cover_prob_true_long": summary["wait_cover_probability_true_long"] if has_real_waits else None,
    }


def _metric_rows(
    estimator: ProxyPredictor,
    benchmark: str,
    regime: str,
    points: Sequence[scoring.OperatingPoint],
    run: scoring.ScoredRun,
    has_real_waits: bool,
    p50_us: float,
    p99_us: float,
) -> list[dict[str, Any]]:
    """Build one metrics row for every operating point.

    Args:
        estimator: Predictor that produced the probabilities.
        benchmark: Benchmark name stored on each row.
        regime: Training regime stored on each row.
        points: Operating points to score.
        run: Prequential scored run covering every operating point's cutoff.
        has_real_waits: Whether the sessions record tool waits.
        p50_us: Median inference time in microseconds.
        p99_us: 99th percentile inference time in microseconds.

    Returns:
        One row of rounded metrics per operating point.
    """
    rows: list[dict[str, Any]] = []

    for pt in points:
        m_all = _point_summary(run.point_scores(pt), pt, has_real_waits=has_real_waits)
        m_first = _point_summary(run.point_scores(pt, first_seen_only=True), pt, has_real_waits=has_real_waits)

        rows.append(
            {
                "predictor": estimator.name,
                "family": _row_family(estimator.family, regime),
                "benchmark": benchmark,
                "regime": regime,
                "b": pt.b,
                "mode": pt.mode,
                "l_star_0": pt.l_star_0_tokens,
                "p_threshold": round(pt.p_threshold, 6),
                "has_real_waits": has_real_waits,
                "infer_p50_us": round(p50_us, 2),
                "infer_p99_us": round(p99_us, 2),
                "n_turns": m_all["n_turns"],
                "n_long": m_all["n_long"],
                "base_rate": round(m_all["base_rate"], 6),
                "precision": round(m_all["precision"], 6),
                "recall": round(m_all["recall"], 6),
                "f1": round(m_all["f1"], 6),
                "pr_auc": round(m_all["pr_auc"], 6),
                "roc_auc": round(m_all["roc_auc"], 6),
                "brier": round(m_all["brier"], 6),
                "net_gain_s": round(m_all["net_gain_s"], 4),
                "oracle_gain_capture_pct": round(m_all["oracle_gain_capture_pct"], 4),
                "wait_cover_rate_true_long": m_all["wait_cover_rate_true_long"],
                "wait_cover_prob_true_long": m_all["wait_cover_prob_true_long"],
                "first_seen_n_turns": m_first["n_turns"],
                "first_seen_n_long": m_first["n_long"],
                "first_seen_precision": round(m_first["precision"], 6),
                "first_seen_recall": round(m_first["recall"], 6),
                "first_seen_pr_auc": round(m_first["pr_auc"], 6),
                "first_seen_oracle_capture_pct": round(m_first["oracle_gain_capture_pct"], 4),
            }
        )

    return rows


def evaluate_predictor_on_benchmark(
    predictor_name: str,
    benchmark: str,
    regime: str,
    train_sessions: Sequence[SessionRecord],
    eval_sessions: Sequence[SessionRecord],
    points: Sequence[scoring.OperatingPoint],
    artifacts: dict[str, str],
) -> list[dict[str, Any]]:
    """Run one ``(predictor, benchmark, regime)`` evaluation across all operating points.

    Args:
        predictor_name: Predictor name passed to build predictor for task.
        benchmark: Benchmark passed to build predictor for task.
        regime: Regime passed to build predictor for task.
        train_sessions: Train sessions used for offline fitting when ``regime`` is ``in_domain``.
        eval_sessions: Held-out sessions replayed in order.
        points: Operating points to score.
        artifacts: Pretraining checkpoint paths from ``prepare_pretrain_artifacts``.

    Returns:
        One metrics row per operating point.
    """
    if not points:
        return []

    estimator = _build_predictor_for_task(predictor_name, benchmark, regime, artifacts)
    if regime == "in_domain" and train_sessions:
        estimator.fit_offline([t for s in train_sessions for t in s.turns])

    run = scoring.score_prequential(estimator, eval_sessions, [pt.l_star_0_tokens for pt in points])
    has_real_waits = bool(eval_sessions and eval_sessions[0].has_real_waits)
    p50_us = float(np.percentile(run.infer_ns, 50) / 1000.0) if run.infer_ns else 0.0
    p99_us = float(np.percentile(run.infer_ns, 99) / 1000.0) if run.infer_ns else 0.0
    return _metric_rows(estimator, benchmark, regime, points, run, has_real_waits, p50_us, p99_us)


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

        row["family"] = _row_family(PREDICTORS[predictor_name].family, regime)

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
                if r["benchmark"] == bm
                and r["b"] == 16
                and not r["inline_handles"]
                and r["predictor"] == pname
                and r["regime"] != "pretrained_online"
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


_COLD_START_PLOT_DESIGNS = (
    "baseline_empirical",
    "beta_shrinkage",
    "arg_caps_heuristic",
    "arg_hashed_linear",
    "hybrid_arg_session_linear",
    "hybrid_online_hedge_ensemble",
)


def _policy_label(row: dict[str, Any]) -> str:
    """Name the design of a row, marking the pretrained regime so it is not mixed with the in-domain one."""
    return f"{row['predictor']} (pretrained)" if row["regime"] == "pretrained_online" else row["predictor"]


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
        and r["regime"] in ("in_domain", "pretrained_online")
    ]

    by_pred: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in sub:
        by_pred[_policy_label(r)].append(r)

    if by_pred:
        _plot_accuracy_figures(by_pred, family_colors, fig_dir)

    # Plot 4: Cold-start vs Pretrained Lift (swesmith-mini & openhands & taubench).
    cs_bms = {"swesmith-mini", "openhands", "taubench"}

    cs_rows = [r for r in metrics_rows if r["b"] == 8 and r["mode"] == "pull" and r["benchmark"] in cs_bms]

    targets = [(f"{name} (cold)", name, "cold_start") for name in _COLD_START_PLOT_DESIGNS]
    for source in PRETRAINED_SOURCES:
        targets.append((f"{source.design} (0-shot)", source.design, "pretrained_zero_shot"))
        targets.append((f"{source.design} (+online)", source.design, "pretrained_online"))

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
        and r["regime"] in ("in_domain", "pretrained_online")
    ]

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in focus:
        grouped[_policy_label(r)].append(r)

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
    "nn_session_gru",
    "classic_naive_bayes",
    "classic_ridge_loglen",
    "classic_gbdt",
    "classic_random_forest",
    "classic_knn_tfidf",
    "hybrid_arg_session_linear",
    "hybrid_linear_plus_session_bayes",
    "hybrid_gbdt_with_text_oof",
    "hybrid_online_hedge_ensemble",
)


def _evaluation_tasks(
    splits: dict[str, dict[str, list[SessionRecord]]], artifacts: dict[str, str]
) -> list[tuple[str, str, str]]:
    """List the predictor, benchmark, and regime combinations to score.

    Args:
        splits: Train and eval sessions keyed by benchmark.
        artifacts: Pretraining checkpoint paths from ``prepare_pretrain_artifacts``.

    Returns:
        Tasks as predictor name, benchmark, and regime. Each pretrained source adds both
        pretrained regimes for the benchmarks it has a checkpoint for.
    """
    eval_tasks: list[tuple[str, str, str]] = []

    for bm in sorted(splits):
        for pname in PREDICTORS:
            if splits[bm]["train"]:
                eval_tasks.append((pname, bm, "in_domain"))
            if pname in _COLD_START_PREDICTORS:
                eval_tasks.append((pname, bm, "cold_start"))

        for source in PRETRAINED_SOURCES:
            if _pretrained_artifact(source, bm, artifacts):
                eval_tasks.extend((source.design, bm, regime) for regime in PRETRAINED_REGIMES)

    return eval_tasks


def _cost_replay_tasks(
    splits: dict[str, dict[str, list[SessionRecord]]], artifacts: dict[str, str]
) -> list[tuple[str, str, str, int, bool]]:
    """List cost-replay tasks for benchmarks that record tool waits.

    Args:
        splits: Train and eval sessions keyed by benchmark.
        artifacts: Pretraining checkpoint paths from ``prepare_pretrain_artifacts``.

    Returns:
        Tasks as predictor, benchmark, regime, batch size, and inline-handle flag. The
        reference policies and designs of ``_COST_PREDICTORS`` run in-domain, or cold when
        the benchmark has no training split. Each pretrained source runs ``pretrained_online``.
    """
    cost_tasks: list[tuple[str, str, str, int, bool]] = []

    wait_bms = [bm for bm, group in splits.items() if group["eval"] and group["eval"][0].has_real_waits]

    for bm in wait_bms:
        regimes = [(pname, _cost_regime(pname, bool(splits[bm]["train"]))) for pname in _COST_PREDICTORS]
        regimes.extend(
            (source.design, "pretrained_online")
            for source in PRETRAINED_SOURCES
            if _pretrained_artifact(source, bm, artifacts)
        )

        handle_opts = (False, True) if bm.startswith("repo-") else (False,)
        for batch, inline_handles in ((b, ih) for b in (4, 16) for ih in handle_opts):
            cost_tasks.extend((pname, bm, regime, batch, inline_handles) for pname, regime in regimes)

    return cost_tasks


def _cost_regime(pname: str, has_train: bool) -> str:
    if pname in ("reactive", "stage_always", "oracle"):
        return "reference"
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
            train_s, eval_s = scoring.split_sessions(sessions, train_percent=25)

            if not train_s or not eval_s:
                train_s, eval_s = [], list(sessions)

            splits[bm] = {"train": train_s, "eval": eval_s}
        else:
            train_s, eval_s = scoring.split_sessions(sessions, train_percent=25)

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
