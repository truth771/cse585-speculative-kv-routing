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
from statistics import median
from typing import Any, Literal

from analysis import _predictor_traces, predictor_split
from common import config, util
from proxy import category, cost
from proxy.predictor import TurnContext
from proxy.predictors import ProxyPredictor, make_predictor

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


@dataclass(frozen=True)
class _Point:
    """Represent one cost-model operating point in the report.

    Attributes:
        effective_mode: Staging method after applying the pull eligibility rules.
        l_star_0_tokens: Inclusive cutoff for long appends.
        t_stage_s: Time to stage the missing prefix.
        c_waste_s: Cost of a wasted warm-up, in equivalent seconds.
        t_miss_s: Reactive missing-prefix time.
        p_threshold: Break-even probability when the wait covers staging.
    """

    effective_mode: Literal["pull", "recompute"]
    l_star_0_tokens: float
    t_stage_s: float
    c_waste_s: float
    t_miss_s: float
    p_threshold: float


@dataclass(frozen=True)
class _Score:
    """Pair a prediction with its outcome for one tool turn.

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


def _point(model: cost.CostModel, b: int, scenario: Scenario) -> _Point:
    """Compute the point.

    Args:
        model: Model whose final thresholds is read.
        b: B passed to final thresholds.
        scenario: Scenario whose m h is read.

    Returns:
        The Point.

    Raises:
        ValueError: : the published costs give no positive missing-prefix time.
    """
    m_h, m_r = scenario.m_h, scenario.m_r
    l_star_0_tokens, _ = model.final_thresholds(b, m_h, m_r)
    t_stage_s, c_waste_s = model.staging_cost(b, m_h, m_r, mode=scenario.mode)
    t_miss_s, p_threshold = model.full_wait_bound(m_h, m_r, c_waste_s)

    if t_miss_s <= 0 or t_stage_s <= 0:
        raise ValueError(f"{scenario}: the published costs give no positive missing-prefix time")
    effective_mode = cost.effective_stage_mode(scenario.mode, m_h, model.theta_r_tokens)
    return _Point(effective_mode, l_star_0_tokens, t_stage_s, c_waste_s, t_miss_s, p_threshold)


def _ratio(numerator: float, denominator: int) -> float | None:
    """Compute the ratio.

    Args:
        numerator: Numerator as a number.
        denominator: Denominator as a number.

    Returns:
        The scaled value when the guard holds, otherwise nothing.
    """
    return numerator / denominator if denominator else None


def _predicts_long(p_long: float, threshold: float) -> bool:
    # Match the proxy's staging rule, which requires p_long above the bound.
    """Return whether p long is greater than threshold.

    Args:
        p_long: P long as a number.
        threshold: Threshold as a number.

    Returns:
        Whether p long is greater than threshold.
    """
    return p_long > threshold


def _curve(scores: list[_Score], n_long: int, operating_point: float) -> list[dict[str, Any]]:
    # Bucket ties, and record each point before adding its bucket, so a point
    # counts only probabilities above its threshold, as in _predicts_long.
    """Compute the curve.

    Args:
        scores: Scores walked one score at a time.
        n_long: Number of long passed to ratio.
        operating_point: Operating point as a number.

    Returns:
        The points.
    """
    bins: dict[float, list[int]] = defaultdict(lambda: [0, 0])
    for score in scores:
        bins[score.p_long][0] += 1
        bins[score.p_long][1] += score.is_long

    n_positive = 0

    n_true_positive = 0

    points = []

    for threshold in sorted(bins.keys() | {0.0, 1.0, operating_point}, reverse=True):
        _value = {"threshold": threshold, "precision": _ratio(n_true_positive, n_positive)}

        _value.update({"recall": _ratio(n_true_positive, n_long), "n_predicted_long": n_positive})

        points.append(_value)

        n_at_threshold, n_long_at_threshold = bins[threshold]
        n_positive += n_at_threshold
        n_true_positive += n_long_at_threshold
    return points


def _metrics(scores: list[_Score], operating_point: float) -> dict[str, Any]:
    """Compute the metrics.

    Args:
        scores: Scores passed to curve.
        operating_point: Operating point passed to predicts long.

    Returns:
        The fields 2.
    """
    long = [score for score in scores if score.is_long]
    predicted = [score for score in scores if _predicts_long(score.p_long, operating_point)]
    n_true_positive = sum(score.is_long for score in predicted)

    _fields_2 = {
        "n_turns": len(scores),
        "n_long": len(long),
        "n_predicted_long": len(predicted),
        "n_true_positive": n_true_positive,
        "precision": _ratio(n_true_positive, len(predicted)),
        "recall": _ratio(n_true_positive, len(long)),
        "base_rate": _ratio(len(long), len(scores)),
        "coverage": _ratio(sum(score.covered for score in scores), len(scores)),
    }

    _fields_2.update(
        {
            "n_turns_with_wait_estimate": sum(score.has_wait for score in scores),
            "n_long_with_wait_estimate": sum(score.has_wait for score in long),
            "wait_cover_rate_true_long": _ratio(sum(score.wait_covers for score in long), len(long)),
            "wait_cover_probability_true_long": _ratio(sum(score.wait_cover_probability for score in long), len(long)),
        }
    )

    _fields_2.update({"precision_recall_curve": _curve(scores, len(long), operating_point)})

    return _fields_2


def _score_turns(
    benchmark: str,
    turns: list[_predictor_traces.ReplayTurn],
    estimator: ProxyPredictor,
    point: _Point,
    latency_scale: float,
    t_pred_s: float,
) -> tuple[list[_Score], dict[str, list[_Score]]]:
    """Score each tool turn before recording its append length and scaled wait.

    Args:
        benchmark: Benchmark of the turns.
        turns: Turns walked one turn at a time.
        estimator: Estimator whose predictions are scored, then updated with each turn.
        point: Point whose t stage s is read.
        latency_scale: Latency scale as a number.
        t_pred_s: T pred s as a number.

    Returns:
        The scores and the by category.
    """
    scores = []
    by_category: dict[str, list[_Score]] = defaultdict(list)
    needed_wait_s = t_pred_s + point.t_stage_s

    for turn in turns:
        context = TurnContext(turn.session_id, turn.turn_idx, benchmark, tuple(turn.categories))
        tool_categories = dict.fromkeys(key for key in turn.categories if key is not None)
        if tool_categories:
            estimate = estimator.predict_turn(context, point.l_star_0_tokens)
            waits_s = estimate.waits_s
            has_wait = bool(waits_s)

            score = _Score(
                p_long=estimate.p_long,
                is_long=turn.append_tokens >= point.l_star_0_tokens,
                covered=estimate.source != "default",
                has_wait=has_wait,
                wait_covers=has_wait and median(waits_s) >= needed_wait_s,
                wait_cover_probability=sum(wait_s >= needed_wait_s for wait_s in waits_s) / len(waits_s)
                if has_wait
                else 0.0,
            )

            scores.append(score)
            for key in tool_categories:
                by_category[key].append(score)

        estimator.update_turn(context, turn.append_tokens, turn.wait_s * latency_scale)

    return scores, by_category


def _load_eval_turns(
    traces: dict[str, Path],
    manifests: dict[str, Path],
    histories: dict[str, Path],
    settings: _predictor_traces.ReplaySettings,
) -> tuple[dict[str, list[_predictor_traces.ReplayTurn]], dict[str, Any]]:
    """Verify both splits and histories before planning their held-out turns.

    Args:
        traces: Traces used by this function.
        manifests: Manifests used by this function.
        histories: Histories used by this function.
        settings: Settings passed to planner provenance.

    Returns:
        The turns and the inputs.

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

        planner = _predictor_traces.planner_provenance(sessions, settings)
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

    turns = {}
    for benchmark, sessions in eval_sessions.items():
        planned = list(_predictor_traces.replay_turns(sessions, settings))
        turns[benchmark] = planned
        inputs[benchmark]["n_replayable_resume_turns"] = len(planned)

    return turns, inputs


def _score_load_grid(
    model: cost.CostModel,
    loads: list[int],
    scenarios: tuple[Scenario, ...],
    turns: dict[str, list[_predictor_traces.ReplayTurn]],
    histories: dict[str, Path],
    min_history: int,
    default_p_long: float,
    latency_scale: float,
    t_pred_s: float,
) -> list[dict[str, Any]]:
    """Score every load, scenario, and preload configuration.

    Args:
        model: Cost model that supplies operating points.
        loads: Decode batch sizes where offload can pay.
        scenarios: Missing-prefix counts and staging modes.
        turns: Held-out replay turns keyed by benchmark.
        histories: Training history paths keyed by benchmark.
        min_history: Nonnegative cold-start cutoff.
        default_p_long: Cold-start probability in the unit interval.
        latency_scale: Nonnegative multiplier for recorded waits.
        t_pred_s: Nonnegative delay before a warm-up can start.

    Returns:
        One result row per load, scenario, and configuration.
    """
    results = []
    for b in loads:
        for scenario in scenarios:
            point = _point(model, b, scenario)

            for configuration in ("in_domain", "cross_workload", "cold_start"):
                pooled = []

                by_benchmark = {}

                for benchmark in category.BENCHMARKS:
                    preload = None

                    if configuration == "in_domain":
                        preload = benchmark

                    elif configuration == "cross_workload":
                        preload = next(other for other in category.BENCHMARKS if other != benchmark)

                    estimator = make_predictor("baseline_empirical", min_history, default_p_long)
                    if preload is not None:
                        estimator.preload(histories[preload], latency_scale)

                    scores, by_category = _score_turns(
                        benchmark, turns[benchmark], estimator, point, latency_scale, t_pred_s
                    )
                    pooled.extend(scores)

                    by_benchmark[benchmark] = {
                        "preload_benchmark": preload,
                        "overall": _metrics(scores, point.p_threshold),
                        "per_category": {
                            key: _metrics(group, point.p_threshold) for key, group in sorted(by_category.items())
                        },
                    }

                results.append(
                    {
                        "b": b,
                        **asdict(scenario),
                        **asdict(point),
                        "configuration": configuration,
                        "overall": _metrics(pooled, point.p_threshold),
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
    settings: _predictor_traces.ReplaySettings = _predictor_traces.DEFAULT_REPLAY_SETTINGS,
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
    turns, inputs = _load_eval_turns(traces, manifests, histories, settings)

    # No append is long where offload never pays, and live staging never runs there.
    loads = [b for b in model.batch_sizes if not math.isinf(model.final_thresholds(b, 0, 0)[0])]

    results = _score_load_grid(
        model, loads, scenarios, turns, histories, min_history, default_p_long, latency_scale, t_pred_s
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

        metric_fields = [key for key in _metrics([], 0) if key != "precision_recall_curve"]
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
    _predictor_traces.add_replay_options(parser)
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
            "settings": _predictor_traces.replay_settings(args),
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
