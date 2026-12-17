"""Score the online predictor on both held-out workloads.

Scores are for tool turns; non-tool turns still update the global wait history.
A multi-tool turn contributes once to each distinct category on that turn.
The wait-cover rate uses the empirical median; the report also gives the mean
empirical probability of covering the warm-up. No wait estimate counts as
uncovered. Undefined ratios are JSON null. Loads where offload never pays
are omitted.
Both reports keep the requested ``mode`` and show the actual staging method
as ``effective_mode``.

Pass the original, unfiltered traces and use the same planner settings and
resource contents used to create the training histories.

``uv run python -m analysis.predictor_eval --name NAME --swebench-traces SWE.jsonl --browsecomp-traces BROWSE.jsonl``
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from analysis import predictor_split
from analysis.predictors import scoring
from common import config, util
from proxy import category, cost
from proxy.predictors import make_predictor, turns

_CONFIG = config.load_config()
_DEFAULT_MIN_HISTORY = _CONFIG["predictor"]["min_history"]
_DEFAULT_P_LONG = _CONFIG["predictor"]["default_p_long"]
_DEFAULT_LATENCY_SCALE = _CONFIG["replay"]["latency_scale"]


@dataclass(frozen=True)
class Scenario:
    """Specify a fixed missing prefix for the offline operating point.

    Attributes:
        mode: Requested method for staging the prefix.
        m_h: Missing tokens covered by the D handle.
        m_r: Missing tokens not covered by the D handle.
    """

    mode: Literal["pull", "recompute"]
    m_h: int
    m_r: int

    def __post_init__(self) -> None:
        """Require a staging mode and a nonempty missing prefix.

        Raises:
            ValueError: Mode must be pull or recompute.
        """
        if self.mode not in ("pull", "recompute"):
            raise ValueError("mode must be pull or recompute")
        if any(type(n) is not int or n < 0 for n in (self.m_h, self.m_r)) or self.m_h + self.m_r == 0:
            raise ValueError("missing counts must be nonnegative integers with a positive sum")


DEFAULT_SCENARIOS = (Scenario("pull", 8192, 0), Scenario("recompute", 0, 8192))


def _point_fields(point: scoring.OperatingPoint) -> dict[str, Any]:
    """Return the operating-point fields serialized into each report row."""
    return {
        "effective_mode": point.effective_mode,
        "l_star_0_tokens": point.l_star_0_tokens,
        "t_stage_s": point.t_stage_s,
        "c_waste_s": point.c_waste_s,
        "t_miss_s": point.t_miss_s,
        "p_threshold": point.p_threshold,
    }


def _group_metrics(scores: list[scoring.PointScore], p_threshold: float) -> dict[str, Any]:
    """Summarize one slice of scores along with its precision-recall curve."""
    return {
        **scoring.metrics(scores, p_threshold),
        "precision_recall_curve": scoring.precision_recall_curve(scores, p_threshold),
    }


def _load_eval_sessions(
    traces: dict[str, Path],
    manifests: dict[str, Path],
    histories: dict[str, Path],
    settings: turns.PlannerSettings,
) -> tuple[dict[str, list[turns.SessionRecord]], dict[str, Any]]:
    """Verify both splits and histories before planning their held-out sessions.

    Args:
        traces: Traces used by this function.
        manifests: Manifests used by this function.
        histories: Histories used by this function.
        settings: Settings passed to planner provenance.

    Returns:
        The planned held-out sessions and the inputs, keyed by benchmark.

    Raises:
        ValueError: : split has no integer train_percent; regenerate the split.
    """
    eval_sessions = {}
    inputs = {}
    for benchmark in category.BENCHMARKS:
        trace = traces[benchmark]
        history_file = histories[benchmark]
        split_file = manifests[benchmark]
        persisted = json.loads(split_file.read_text(encoding="utf-8"))
        train_percent = persisted.get("train_percent") if isinstance(persisted, dict) else None

        if type(train_percent) is not int:
            raise ValueError(f"{split_file}: split has no integer train_percent; regenerate the split")
        split, sessions = predictor_split.partition_sessions(trace, benchmark, train_percent)
        if not isinstance(persisted, dict) or any(persisted.get(key) != value for key, value in split.items()):
            raise ValueError(f"{split_file}: split does not match the trace and hash rule")

        planner = turns.planner_provenance(sessions, settings)
        if persisted.get("planner") != planner:
            raise ValueError(
                f"{split_file}: planner provenance does not match the evaluation inputs; "
                "use the split's replay settings and resources or regenerate the split"
            )

        history_sha256 = util.sha256_file(history_file)
        if persisted.get("history_sha256") != history_sha256:
            raise ValueError(f"{history_file}: history digest does not match {split_file}; regenerate the split")
        rows = util.read_jsonl(history_file)
        try:
            header = next(rows, None)
        finally:
            rows.close()

        if (
            not isinstance(header, dict)
            or header.get("benchmark") != benchmark
            or header.get("source_sha256") != split["source_sha256"]
            or header.get("train_session_ids") != split["train"]
        ):
            raise ValueError(f"{history_file}: history header does not match the training split")

        eval_ids = set(split["eval"])
        eval_sessions[benchmark] = [s for s in sessions if s.session_id in eval_ids]

        inputs[benchmark] = {
            "traces_file": str(trace),
            "source_sha256": split["source_sha256"],
            "split_file": str(split_file),
            "history_file": str(history_file),
            "history_sha256": history_sha256,
            "planner": planner,
            "n_eval_sessions": len(eval_ids),
        }

    planned = {}
    for benchmark, sessions in eval_sessions.items():
        planned[benchmark] = list(turns.plan_sessions(sessions, settings, benchmark=benchmark))
        inputs[benchmark]["n_replayable_resume_turns"] = sum(len(record.turns) for record in planned[benchmark])

    return planned, inputs


_CONFIGURATIONS = ("in_domain", "cross_workload", "cold_start")


def _replay_configurations(
    sessions: dict[str, list[turns.SessionRecord]],
    histories: dict[str, Path],
    cutoffs: list[float],
    min_history: int,
    default_p_long: float,
    latency_scale: float,
) -> dict[tuple[str, str], tuple[str | None, scoring.ScoredRun]]:
    """Replay each configuration and benchmark once across every cutoff."""
    runs = {}
    for configuration in _CONFIGURATIONS:
        for benchmark in category.BENCHMARKS:
            preload = None
            if configuration == "in_domain":
                preload = benchmark
            elif configuration == "cross_workload":
                preload = next(other for other in category.BENCHMARKS if other != benchmark)

            estimator = make_predictor("baseline_empirical", min_history, default_p_long)
            if preload is not None:
                estimator.preload(histories[preload], latency_scale)

            run = scoring.score_prequential(estimator, sessions[benchmark], cutoffs, latency_scale=latency_scale)
            runs[configuration, benchmark] = (preload, run)
    return runs


def _score_load_grid(
    model: cost.CostModel,
    loads: list[int],
    scenarios: tuple[Scenario, ...],
    sessions: dict[str, list[turns.SessionRecord]],
    histories: dict[str, Path],
    min_history: int,
    default_p_long: float,
    latency_scale: float,
    t_pred_s: float,
) -> list[dict[str, Any]]:
    """Score every load, scenario, and preload configuration.

    A predictor's state does not depend on the operating point, so each
    configuration and benchmark is replayed once, predicting at every cutoff.

    Args:
        model: Cost model that supplies operating points.
        loads: Decode batch sizes where offload can pay.
        scenarios: Missing-prefix counts and staging modes.
        sessions: Held-out sessions keyed by benchmark.
        histories: Training history paths keyed by benchmark.
        min_history: Nonnegative cold-start cutoff.
        default_p_long: Cold-start probability in the unit interval.
        latency_scale: Nonnegative multiplier for recorded waits.
        t_pred_s: Nonnegative delay before a warm-up can start.

    Returns:
        One result row per load, scenario, and configuration.
    """
    points = [
        (scenario, scoring.operating_point(model, b, scenario.mode, scenario.m_h, scenario.m_r))
        for b in loads
        for scenario in scenarios
    ]
    cutoffs = [point.l_star_0_tokens for _, point in points]
    runs = _replay_configurations(sessions, histories, cutoffs, min_history, default_p_long, latency_scale)

    results = []
    for scenario, point in points:
        for configuration in _CONFIGURATIONS:
            pooled = []

            by_benchmark = {}

            for benchmark in category.BENCHMARKS:
                preload, run = runs[configuration, benchmark]
                scores = run.point_scores(point, t_pred_s)
                pooled.extend(scores)

                by_category: dict[str, list[scoring.PointScore]] = defaultdict(list)
                for turn, score in zip(run.turns, scores, strict=True):
                    for key in turn.categories:
                        by_category[key].append(score)

                by_benchmark[benchmark] = {
                    "preload_benchmark": preload,
                    "overall": _group_metrics(scores, point.p_threshold),
                    "per_category": {
                        key: _group_metrics(group, point.p_threshold) for key, group in sorted(by_category.items())
                    },
                }

            results.append(
                {
                    "b": point.b,
                    **asdict(scenario),
                    **_point_fields(point),
                    "configuration": configuration,
                    "overall": _group_metrics(pooled, point.p_threshold),
                    "by_benchmark": by_benchmark,
                }
            )

    return results


def evaluate(
    traces: dict[str, Path],
    thresholds_file: Path,
    split_root: Path,
    output_dir: Path,
    *,
    settings: turns.PlannerSettings = predictor_split.LIVE_SETTINGS,
    scenarios: tuple[Scenario, ...] = DEFAULT_SCENARIOS,
    min_history: int = _DEFAULT_MIN_HISTORY,
    default_p_long: float = _DEFAULT_P_LONG,
    latency_scale: float = _DEFAULT_LATENCY_SCALE,
    t_pred_s: float = 0.0,
) -> dict[str, Any]:
    """Run all three preload configurations and write JSON/CSV evaluation reports.

    Trace paths must identify both supported benchmarks. Their persisted
    splits and histories must match the trace, training IDs, planner inputs,
    and recorded history digests.
    Each workload starts with an independent predictor, updated only after
    each replayable eval turn. A tool turn is predicted long when its
    probability exceeds the operating point, as in the proxy's staging rule.
    The scores do not model the proxy's live staging admission.

    Args:
        traces: Converted JSONL paths keyed by the two supported benchmarks.
        thresholds_file: Published completion-time threshold and cost table.
        split_root: Directory containing both benchmark manifests and histories.
        output_dir: Directory for ``report.json`` and ``per_category.csv``.
        settings: Planner settings for exact replay append lengths and tool waits.
        scenarios: Missing-prefix counts and staging mode at each operating point.
        min_history: Nonnegative cold-start cutoff.
        default_p_long: Cold-start probability in [0, 1].
        latency_scale: Finite, nonnegative multiplier for recorded waits.
        t_pred_s: Finite, nonnegative delay in seconds before a warm-up can start.

    Returns:
        The report written to ``report.json``.

    Raises:
        ValueError: If inputs are invalid or an output path conflicts.
    """
    if set(traces) != set(category.BENCHMARKS):
        raise ValueError("evaluation needs traces for both benchmarks")
    if any(not math.isfinite(n) or n < 0 for n in (latency_scale, t_pred_s)):
        raise ValueError("latency_scale and t_pred_s must be finite and nonnegative")
    if not scenarios or len({scenario.mode for scenario in scenarios}) != len(scenarios):
        raise ValueError("provide at least one staging scenario, with each mode at most once")

    manifests = {benchmark: split_root / benchmark / "split.json" for benchmark in category.BENCHMARKS}
    histories = {benchmark: split_root / benchmark / "history.jsonl" for benchmark in category.BENCHMARKS}
    report_file = output_dir / "report.json"
    category_file = output_dir / "per_category.csv"

    model = cost.CostModel.load(thresholds_file)
    sessions, inputs = _load_eval_sessions(traces, manifests, histories, settings)

    # No append is long where offload never pays, and live staging never runs there.
    loads = [b for b in model.batch_sizes if not math.isinf(model.final_thresholds(b, 0, 0)[0])]

    results = _score_load_grid(
        model, loads, scenarios, sessions, histories, min_history, default_p_long, latency_scale, t_pred_s
    )

    report = {
        "thresholds_file": str(thresholds_file),
        "thresholds_sha256": util.sha256_file(thresholds_file),
        "inputs": inputs,
        "replay": {key: str(value) if isinstance(value, Path) else value for key, value in asdict(settings).items()},
        "latency_scale": latency_scale,
        "t_pred_s": t_pred_s,
        "min_history": min_history,
        "default_p_long": default_p_long,
        "results": results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_category_report(category_file, results)
    report_file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def _write_category_report(category_file: Path, results: list[dict[str, Any]]) -> None:
    """Write the category report.

    Args:
        category_file: Category file whose open is read.
        results: Results walked one result at a time.
    """
    with category_file.open("w", encoding="utf-8", newline="") as stream:
        fields = ("b", "mode", "m_h", "m_r", "l_star_0_tokens", "t_stage_s", "c_waste_s", "t_miss_s")

        fields += ("p_threshold", "configuration")

        metric_fields = list(scoring.metrics([], 0.0))
        category_fields = ["benchmark", "preload_benchmark", "category"]
        writer = csv.DictWriter(stream, fieldnames=[*fields, *category_fields, *metric_fields, "effective_mode"])
        writer.writeheader()

        for result in results:
            keys = {key: result[key] for key in fields}

            for benchmark, groups in result["by_benchmark"].items():
                for category_name, metrics in groups["per_category"].items():
                    row = {**keys, "benchmark": benchmark, "category": category_name}

                    row["preload_benchmark"] = groups["preload_benchmark"]
                    row.update({key: metrics[key] for key in metric_fields})
                    row["effective_mode"] = result["effective_mode"]
                    writer.writerow(row)


def main(argv: list[str] | None = None) -> int:
    """Run the offline evaluation command.

    Args:
        argv: Command-line arguments passed to parse arguments.

    Returns:
        Zero.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--swebench-traces", type=Path, required=True)
    parser.add_argument("--browsecomp-traces", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, default=config.resolve_path(_CONFIG["cost"]["thresholds_file"]))

    parser.add_argument("--split-root", type=Path, default=predictor_split.DEFAULT_SPLIT_ROOT)
    parser.add_argument("--runs-root", type=Path, default=Path("runs/predictor_eval"))

    parser.add_argument("--pull-missing", nargs=2, type=int, metavar=("M_H", "M_R"), default=(8192, 0))
    parser.add_argument("--recompute-missing", nargs=2, type=int, metavar=("M_H", "M_R"), default=(0, 8192))

    parser.add_argument("--min-history", type=int, default=_DEFAULT_MIN_HISTORY)
    parser.add_argument("--default-p-long", type=float, default=_DEFAULT_P_LONG)
    parser.add_argument("--latency-scale", type=float, default=_DEFAULT_LATENCY_SCALE)
    parser.add_argument("--t-pred-s", type=float, default=0.0)
    predictor_split.add_planner_options(parser)
    args = parser.parse_args(argv)

    if not args.name or Path(args.name).name != args.name or args.name == "..":
        parser.error("--name must be a single run directory name")

    try:
        _args = (
            {"swebench-verified": args.swebench_traces, "browsecomp-plus": args.browsecomp_traces},
            args.thresholds,
            args.split_root,
            args.runs_root / args.name,
        )

        _fields = {
            "settings": predictor_split.planner_settings(args),
            "scenarios": (Scenario("pull", *args.pull_missing), Scenario("recompute", *args.recompute_missing)),
            "min_history": args.min_history,
            "default_p_long": args.default_p_long,
            "latency_scale": args.latency_scale,
            "t_pred_s": args.t_pred_s,
        }

        evaluate(*_args, **_fields)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
