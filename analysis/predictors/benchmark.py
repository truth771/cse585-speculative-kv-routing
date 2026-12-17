"""Offline predictor benchmarking harness built on ``scoring`` and ``datasets``.

Scores the registered predictor designs in ``proxy.predictors.PREDICTORS`` across
available normalized public datasets and optional explicit trace/normalized JSONL
files under ``in_domain``, ``cold_start``, and optional pretrained checkpoint
regimes (``pretrained_zero_shot`` and ``pretrained_online``).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from analysis.predictor_split import is_training_session
from analysis.predictors import scoring
from analysis.predictors.datasets import load_all_eval_benchmarks, load_benchmark_file
from proxy.cost import CostModel
from proxy.predictors import PREDICTORS, make_predictor
from proxy.predictors.base import ProxyPredictor
from proxy.predictors.turns import SessionRecord

DEFAULT_THRESHOLDS_PATH = Path("sim/reference/thresholds.yaml")
DEFAULT_OUT_DIR = Path("runs/predictor_lab")
PRETRAINED_REGIMES = ("pretrained_zero_shot", "pretrained_online")


def load_operating_points(thresholds_path: Path = DEFAULT_THRESHOLDS_PATH) -> list[scoring.OperatingPoint]:
    """Load the five A100 pull and recompute operating points used in benchmarking."""
    model = CostModel.load(thresholds_path)
    specs: tuple[tuple[int, Literal["pull", "recompute"], int, int], ...] = (
        (4, "pull", 8192, 0),
        (8, "pull", 8192, 0),
        (16, "pull", 8192, 0),
        (8, "recompute", 0, 8192),
        (16, "recompute", 0, 8192),
    )
    return [scoring.operating_point(model, b, mode, m_h, m_r) for b, mode, m_h, m_r in specs]


def split_sessions(
    sessions: Sequence[SessionRecord], train_percent: int = 25
) -> tuple[list[SessionRecord], list[SessionRecord]]:
    """Split ``sessions`` into deterministic train/eval partitions by session ID hash."""
    train = [s for s in sessions if is_training_session(s.session_id, train_percent)]
    held_out = [s for s in sessions if not is_training_session(s.session_id, train_percent)]
    return train, held_out


def _build_predictor(predictor_name: str, regime: str, checkpoint_path: Path | None) -> ProxyPredictor:
    """Instantiate ``predictor_name``, restoring ``checkpoint_path`` in pretrained regimes."""
    predictor = make_predictor(predictor_name)
    if regime in PRETRAINED_REGIMES:
        if checkpoint_path is None:
            raise KeyError(f"no pretrained checkpoint provided for {predictor_name}")
        predictor.load_checkpoint(checkpoint_path, online_adapt=regime == "pretrained_online")
    return predictor


def _point_summary(
    scores: Sequence[scoring.PointScore], point: scoring.OperatingPoint, *, has_real_waits: bool
) -> dict[str, Any]:
    """Combine thresholded, ranking, utility, and wait-cover metrics for one slice."""
    summary = scoring.metrics(scores, point.p_threshold)
    utility = scoring.utility_metrics(scores, point)
    return {
        "n_turns": summary["n_turns"],
        "n_long": summary["n_long"],
        "base_rate": 0.0 if summary["base_rate"] is None else summary["base_rate"],
        "precision": 0.0 if summary["precision"] is None else summary["precision"],
        "recall": 0.0 if summary["recall"] is None else summary["recall"],
        "f1": utility["f1"],
        "pr_auc": utility["pr_auc"],
        "roc_auc": utility["roc_auc"],
        "brier": utility["brier"],
        "net_gain_s": utility["net_gain_s"],
        "oracle_gain_capture_pct": (
            0.0 if utility["oracle_gain_capture_pct"] is None else utility["oracle_gain_capture_pct"]
        ),
        "wait_cover_rate_true_long": summary["wait_cover_rate_true_long"] if has_real_waits else None,
        "wait_cover_prob_true_long": summary["wait_cover_probability_true_long"] if has_real_waits else None,
    }


def evaluate_predictor_on_benchmark(
    predictor_name: str,
    benchmark: str,
    regime: str,
    train_sessions: Sequence[SessionRecord],
    eval_sessions: Sequence[SessionRecord],
    points: Sequence[scoring.OperatingPoint],
    checkpoint_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Run one ``(predictor, benchmark, regime)`` evaluation across all operating points."""
    if not points or not eval_sessions:
        return []

    estimator = _build_predictor(predictor_name, regime, checkpoint_path)
    if regime == "in_domain" and train_sessions:
        estimator.fit_offline([t for s in train_sessions for t in s.turns])

    run = scoring.score_prequential(
        estimator,
        eval_sessions,
        [pt.l_star_0_tokens for pt in points],
        needed_waits_s=[pt.t_stage_s for pt in points],
    )
    has_real_waits = bool(eval_sessions[0].has_real_waits)
    p50_us = float(np.percentile(run.infer_ns, 50) / 1000.0) if run.infer_ns else 0.0
    p99_us = float(np.percentile(run.infer_ns, 99) / 1000.0) if run.infer_ns else 0.0
    family = "pretrain" if regime in PRETRAINED_REGIMES else estimator.family

    rows: list[dict[str, Any]] = []
    for pt in points:
        m_all = _point_summary(run.point_scores(pt), pt, has_real_waits=has_real_waits)
        m_first = _point_summary(run.point_scores(pt, first_seen_only=True), pt, has_real_waits=has_real_waits)
        rows.append(
            {
                "predictor": estimator.name,
                "family": family,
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


def _summarize_rows(rows: Sequence[dict[str, Any]], points: Sequence[scoring.OperatingPoint]) -> dict[str, Any]:
    """Build a compact leaderboard summary at ``b=8 pull`` (or the first operating point)."""
    if not rows or not points:
        return {"leaderboard": [], "n_metric_rows": len(rows)}

    focus_pt = next((pt for pt in points if pt.b == 8 and pt.mode == "pull"), points[0])
    focus = [r for r in rows if r["b"] == focus_pt.b and r["mode"] == focus_pt.mode]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in focus:
        grouped[(row["predictor"], row["regime"])].append(row)

    leaderboard: list[dict[str, Any]] = [
        {
            "predictor": pred,
            "regime": regime,
            "family": grp[0]["family"],
            "n_benchmarks": len(grp),
            "mean_pr_auc": round(float(np.mean([r["pr_auc"] for r in grp])), 4),
            "mean_first_seen_pr_auc": round(float(np.mean([r["first_seen_pr_auc"] for r in grp])), 4),
            "mean_oracle_capture_pct": round(float(np.mean([r["oracle_gain_capture_pct"] for r in grp])), 2),
            "mean_brier": round(float(np.mean([r["brier"] for r in grp])), 4),
            "mean_infer_p50_us": round(float(np.mean([r["infer_p50_us"] for r in grp])), 1),
        }
        for (pred, regime), grp in grouped.items()
    ]
    leaderboard.sort(key=lambda r: -float(r["mean_pr_auc"]))
    return {
        "operating_point": {"b": focus_pt.b, "mode": focus_pt.mode, "l_star_0": focus_pt.l_star_0_tokens},
        "leaderboard": leaderboard,
        "n_metric_rows": len(rows),
    }


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write ``rows`` to ``path`` as CSV when non-empty."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_benchmark(
    benchmarks: Mapping[str, Sequence[SessionRecord]],
    *,
    predictors: Sequence[str] | None = None,
    points: Sequence[scoring.OperatingPoint] | None = None,
    checkpoints: Mapping[str, Path] | None = None,
    train_percent: int = 25,
    out_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate predictors across ``benchmarks`` and optionally write ``metrics.csv`` and ``summary.json``."""
    names = list(PREDICTORS.keys()) if predictors is None else list(predictors)
    op_points = load_operating_points() if points is None else list(points)
    ckpt_map = dict(checkpoints or {})

    rows: list[dict[str, Any]] = []
    for bm, sessions in sorted(benchmarks.items()):
        train_sessions, eval_sessions = split_sessions(sessions, train_percent)
        if not eval_sessions:
            continue
        for name in names:
            regimes: list[str] = ["cold_start"]
            if train_sessions:
                regimes.insert(0, "in_domain")
            if name in ckpt_map:
                regimes.extend(PRETRAINED_REGIMES)
            for regime in regimes:
                rows.extend(
                    evaluate_predictor_on_benchmark(
                        name,
                        bm,
                        regime,
                        train_sessions,
                        eval_sessions,
                        op_points,
                        checkpoint_path=ckpt_map.get(name),
                    )
                )

    summary = _summarize_rows(rows, op_points)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(out_dir / "metrics.csv", rows)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return rows, summary


def _parse_checkpoints(raw_items: Sequence[str]) -> dict[str, Path]:
    """Parse ``NAME=PATH`` checkpoint CLI flags into a validated mapping."""
    checkpoints: dict[str, Path] = {}
    for item in raw_items:
        if "=" not in item:
            raise ValueError(f"expected NAME=PATH for --checkpoint, got {item!r}")
        name, raw_path = item.split("=", 1)
        if name not in PREDICTORS:
            raise ValueError(f"unknown predictor {name!r} in --checkpoint")
        checkpoints[name] = Path(raw_path)
    return checkpoints


def main(argv: list[str] | None = None) -> int:
    """Run offline predictor benchmarking from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        nargs="+",
        type=Path,
        default=None,
        help="Optional normalized or trace JSONL files to score instead of auto-discovered benchmarks.",
    )
    parser.add_argument(
        "--predictors",
        nargs="+",
        choices=sorted(PREDICTORS.keys()),
        default=None,
        help="Subset of registered predictors to score (default: all).",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Pretrained .npz checkpoint to evaluate in pretrained_zero_shot and pretrained_online regimes.",
    )
    parser.add_argument(
        "--thresholds",
        type=Path,
        default=DEFAULT_THRESHOLDS_PATH,
        help=(
            f"Thresholds YAML path (default: {DEFAULT_THRESHOLDS_PATH}; "
            "use analysis/model/thresholds.yaml for Qwen3-1.7B)."
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument("--train-percent", type=int, default=25, help="Hash-split training percentage.")
    args = parser.parse_args(argv)

    benchmarks = (
        {path.stem: load_benchmark_file(path) for path in args.input} if args.input else load_all_eval_benchmarks()
    )
    _, summary = run_benchmark(
        benchmarks,
        predictors=args.predictors,
        points=load_operating_points(args.thresholds),
        checkpoints=_parse_checkpoints(args.checkpoint),
        train_percent=args.train_percent,
        out_dir=args.out_dir,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
