"""Verify scoring order, operating points, and offline predictor reports."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest

from analysis import _predictor_traces, predictor_eval, predictor_split
from common import util
from replayer import latency
from tests import predictor_helpers as helpers
from traces import schema

SWE = "swebench-verified"
BROWSE = "browsecomp-plus"
EvalInputs = tuple[dict[str, Path], Path, Path, _predictor_traces.ReplaySettings]


@pytest.fixture
def eval_inputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> EvalInputs:
    settings = helpers.synthetic_settings(monkeypatch, tmp_path)
    settings.latency_model.write_text("default: {dist: constant, value_s: 1}\n", encoding="utf-8")
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("synthetic filler", encoding="utf-8")
    settings = replace(settings, filler_corpus=corpus)
    split_root = tmp_path / "splits"

    traces = {}
    for benchmark, tool, train_lengths, eval_lengths in (
        (SWE, "cat", [10], [45, 80, 10]),
        (BROWSE, "search", [100], [100, 10, 10]),
    ):
        path = tmp_path / f"{benchmark}.jsonl"
        sessions = []

        for is_train, lengths in ((True, train_lengths), (False, eval_lengths)):
            args = {"command": '"/bin/grep" pattern file'} if benchmark == SWE else None
            turns = [
                schema.Turn(
                    turn_idx=i,
                    assistant_len_tokens=1,
                    observations=[schema.Observation(name=tool, args=args, output_len_tokens=length)],
                    wait_s=0.25 if is_train else None,
                )
                for i, length in enumerate(lengths)
            ]

            session = helpers.synthetic_session(benchmark, is_train, turns)
            if benchmark == SWE:
                session = session.model_copy(update={"source": "swe-bench/swe-agent"})
            sessions.append(session)

        schema.write_sessions(path, sessions)
        predictor_split.write_split(path, benchmark, split_root / benchmark, settings)
        traces[benchmark] = path

    thresholds = tmp_path / "thresholds.yaml"
    thresholds.write_text(
        """objective: completion_time
x_eval_tokens: 1024
transfer: {tau_x_s: 0.0, b_x_bytes_per_s: 1000, kappa_bytes_per_token: 1, theta_r_tokens: 64}
recompute: {t_rc0_s_per_token: 0.01, t_rc1_s_per_token_per_context_token: 0.0}
t_miss_grid_s: [0.0, 10.0]
by_b:
  - {b: 0, l_star_tokens: [.inf, .inf], c_w_x: 0.25, c_w_rc: 0.5}
  - {b: 4, l_star_tokens: [50, 150], c_w_x: 0.25, c_w_rc: 0.5}
  - {b: 16, l_star_tokens: [80, 160], c_w_x: 0.75, c_w_rc: 0.5}
""",
        encoding="utf-8",
    )
    return traces, thresholds, split_root, settings


def test_eval_reports_both_transfers_and_all_configurations(eval_inputs: EvalInputs, tmp_path: Path) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    assert settings.filler_corpus is not None
    corpus_sha256 = util.sha256_file(settings.filler_corpus)
    output = tmp_path / "report"
    report = predictor_eval.evaluate(
        traces,
        thresholds,
        split_root,
        output,
        settings=settings,
        scenarios=(predictor_eval.Scenario("pull", 100, 0), predictor_eval.Scenario("recompute", 0, 50)),
        min_history=0,
        latency_scale=0.5,
    )

    assert json.loads((output / "report.json").read_text(encoding="utf-8")) == report
    for benchmark in (SWE, BROWSE):
        manifest = json.loads((split_root / benchmark / "split.json").read_text(encoding="utf-8"))
        provenance = report["inputs"][benchmark]
        assert (
            provenance["history_sha256"] == manifest["history_sha256"] == util.sha256_file(provenance["history_file"])
        )
        assert provenance["planner"] == manifest["planner"]
        assert provenance["planner"]["filler_corpus_sha256"] == corpus_sha256
        assert provenance["n_eval_sessions"] == 1
        assert provenance["n_replayable_resume_turns"] == 3

    points = {(r["b"], r["mode"], r["configuration"]): r for r in report["results"]}
    assert len(points) == 2 * 2 * 3
    assert {b for b, _, _ in points} == {4, 16}  # b=0 never offloads.
    cross = points[4, "pull", "cross_workload"]
    assert cross["by_benchmark"][SWE]["preload_benchmark"] == BROWSE
    assert cross["by_benchmark"][BROWSE]["preload_benchmark"] == SWE
    assert cross["effective_mode"] == "pull"
    assert cross["p_threshold"] == pytest.approx(0.2)
    assert cross["overall"]["n_turns"] == 6
    assert cross["overall"]["n_long"] == 3
    assert points[16, "pull", "in_domain"]["p_threshold"] == pytest.approx(3 / 7)

    swe_cross = cross["by_benchmark"][SWE]["overall"]
    # The 45-token output plus 5 template tokens reaches L*_0, and the history records it as long.
    assert swe_cross["base_rate"] == pytest.approx(2 / 3)
    assert swe_cross["precision"] == pytest.approx(2 / 3)
    assert swe_cross["recall"] == 1
    assert swe_cross["coverage"] == 1
    assert swe_cross["wait_cover_rate_true_long"] == 1
    curve = swe_cross["precision_recall_curve"]
    assert (curve[0]["threshold"], curve[0]["n_predicted_long"]) == (1.0, 0)

    cold = points[4, "pull", "cold_start"]["by_benchmark"][SWE]["overall"]
    assert cold["coverage"] == pytest.approx(2 / 3)
    # The first long turn has no history yet; the second sees the first's append length.
    assert cold["recall"] == 0.5
    assert cold["n_predicted_long"] == 2
    assert cold["n_turns_with_wait_estimate"] == 2
    assert cold["n_long_with_wait_estimate"] == 1
    assert cold["wait_cover_probability_true_long"] == 0.5

    recompute = points[4, "recompute", "cross_workload"]
    assert recompute["effective_mode"] == "recompute"
    assert recompute["t_stage_s"] == 0.5
    assert recompute["p_threshold"] == pytest.approx(1 / 3)
    assert recompute["by_benchmark"][SWE]["overall"]["wait_cover_rate_true_long"] == 0.5

    with (output / "per_category.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2 * len(points)
    assert {(row["benchmark"], row["category"]) for row in rows} == {(SWE, "grep"), (BROWSE, "search")}
    swe_cross_row = next(
        row
        for row in rows
        if (row["b"], row["mode"], row["configuration"], row["benchmark"]) == ("4", "pull", "cross_workload", SWE)
    )
    assert swe_cross_row["effective_mode"] == "pull"
    assert float(swe_cross_row["l_star_0_tokens"]) == cross["l_star_0_tokens"]
    assert float(swe_cross_row["t_stage_s"]) == cross["t_stage_s"]
    assert float(swe_cross_row["wait_cover_rate_true_long"]) == swe_cross["wait_cover_rate_true_long"]


def _score(p_long: float, is_long: bool) -> predictor_eval._Score:
    return predictor_eval._Score(p_long, is_long, True, True, True, 1.0)


def test_probability_at_the_operating_point_is_not_predicted_long() -> None:
    scores = [_score(0.2, True), _score(0.4, True), _score(0.0, False)]

    metrics = predictor_eval._metrics(scores, 0.2)
    assert (metrics["n_predicted_long"], metrics["recall"]) == (1, 0.5)

    curve = {point["threshold"]: point["n_predicted_long"] for point in metrics["precision_recall_curve"]}
    assert curve == {1.0: 0, 0.4: 0, 0.2: 1, 0.0: 2}


def test_zero_operating_point_excludes_default_probability() -> None:
    assert predictor_eval._metrics([_score(0.0, False)], 0.0)["n_predicted_long"] == 0


def test_recompute_uses_reactive_missing_prefix_cost_at_full_wait(eval_inputs: EvalInputs, tmp_path: Path) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    report = predictor_eval.evaluate(
        traces,
        thresholds,
        split_root,
        tmp_path / "report",
        settings=settings,
        scenarios=(predictor_eval.Scenario("pull", 32, 0), predictor_eval.Scenario("recompute", 100, 0)),
    )

    results = [r for r in report["results"] if r["b"] == 4 and r["configuration"] == "in_domain"]
    pull, recompute = results
    assert (pull["mode"], pull["effective_mode"]) == ("pull", "recompute")
    assert pull["t_stage_s"] == 0.32  # Below the minimum transfer, so use recompute cost.
    assert pull["p_threshold"] == pytest.approx(1 / 3)
    assert (recompute["mode"], recompute["effective_mode"]) == ("recompute", "recompute")
    assert recompute["t_stage_s"] == 1.0
    assert recompute["t_miss_s"] == 0.1
    assert recompute["p_threshold"] == pytest.approx(5 / 6)


@pytest.mark.parametrize(
    ("m_h", "m_r", "cutoff", "effective_mode"),
    [(0, 64, 0, "recompute"), (63, 1, 64, "recompute"), (64, 1, 64, "pull")],
)
def test_reports_effective_pull_mode_at_cutoff(
    eval_inputs: EvalInputs, tmp_path: Path, m_h: int, m_r: int, cutoff: int, effective_mode: str
) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    table = thresholds.read_text(encoding="utf-8").replace("theta_r_tokens: 64", f"theta_r_tokens: {cutoff}")
    thresholds.write_text(table, encoding="utf-8")
    output = tmp_path / "report"
    predictor_eval.evaluate(
        traces,
        thresholds,
        split_root,
        output,
        settings=settings,
        scenarios=(predictor_eval.Scenario("pull", m_h, m_r),),
    )

    results = json.loads((output / "report.json").read_text(encoding="utf-8"))["results"]
    with (output / "per_category.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for records in (results, rows):
        assert records
        assert {(r["mode"], r["effective_mode"]) for r in records} == {("pull", effective_mode)}


def test_rejects_split_with_wrong_source_hash(eval_inputs: EvalInputs, tmp_path: Path) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    path = split_root / SWE / "split.json"
    split = json.loads(path.read_text(encoding="utf-8"))
    split["source_sha256"] = "0" * 64
    path.write_text(json.dumps(split), encoding="utf-8")
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="split does not match"):
        predictor_eval.evaluate(traces, thresholds, split_root, output, settings=settings)
    assert not output.exists()


def test_invalid_modeled_wait_prevents_eval_artifacts(
    eval_inputs: EvalInputs, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    monkeypatch.setattr(latency.Dist, "sample", lambda *_args: float("inf"))
    output = tmp_path / "report"

    with pytest.raises(ValueError, match=r"turn 0: wait_s must be finite and nonnegative"):
        predictor_eval.evaluate(traces, thresholds, split_root, output, settings=settings)

    assert not output.exists()


@pytest.mark.parametrize("setting", ["max_model_len", "margin_tokens", "seed", "filler_seed"])
def test_rejects_mismatched_planner_setting(eval_inputs: EvalInputs, tmp_path: Path, setting: str) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="planner provenance does not match"):
        predictor_eval.evaluate(traces, thresholds, split_root, output, settings=replace(settings, **{setting: 17}))
    assert not output.exists()


@pytest.mark.parametrize("resource", ["latency_model", "filler_corpus"])
def test_rejects_modified_planner_resource_at_same_path(eval_inputs: EvalInputs, tmp_path: Path, resource: str) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    path = getattr(settings, resource)
    with path.open("a", encoding="utf-8") as file:
        file.write("\n# changed\n")
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="planner provenance does not match"):
        predictor_eval.evaluate(traces, thresholds, split_root, output, settings=settings)
    assert not output.exists()


def test_accepts_identical_planner_resource_at_different_path(eval_inputs: EvalInputs, tmp_path: Path) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    relocated = settings.latency_model.rename(tmp_path / "compatible.yaml")
    report = predictor_eval.evaluate(
        traces, thresholds, split_root, tmp_path / "report", settings=replace(settings, latency_model=relocated)
    )
    assert report["replay"]["latency_model"] == str(relocated)


def test_rejects_history_with_compatible_header_but_changed_rows(eval_inputs: EvalInputs, tmp_path: Path) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    path = split_root / SWE / "history.jsonl"
    header, row = path.read_text(encoding="utf-8").splitlines()
    path.write_text(header + "\n" + json.dumps({**json.loads(row), "wait_s": 1.0}) + "\n", encoding="utf-8")
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="history digest does not match"):
        predictor_eval.evaluate(traces, thresholds, split_root, output, settings=settings)
    assert not output.exists()


def test_rejects_legacy_split_without_planner_provenance(eval_inputs: EvalInputs, tmp_path: Path) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    path = split_root / SWE / "split.json"
    split = json.loads(path.read_text(encoding="utf-8"))
    del split["planner"]
    path.write_text(json.dumps(split), encoding="utf-8")
    with pytest.raises(ValueError, match="regenerate the split"):
        predictor_eval.evaluate(traces, thresholds, split_root, tmp_path / "report", settings=settings)


def test_rejects_history_without_source_based_category_provenance(eval_inputs: EvalInputs, tmp_path: Path) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    path = split_root / SWE / "split.json"
    split = json.loads(path.read_text(encoding="utf-8"))
    del split["planner"]["category_source"]
    path.write_text(json.dumps(split), encoding="utf-8")

    with pytest.raises(ValueError, match="regenerate the split"):
        predictor_eval.evaluate(traces, thresholds, split_root, tmp_path / "report", settings=settings)


@pytest.mark.parametrize("filename", ["report.json", "per_category.csv"])
@pytest.mark.parametrize("target_name", ["trace", "thresholds", "latency", "corpus", "manifest", "history"])
@pytest.mark.parametrize("link_method", ["symlink_to", "hardlink_to"])
def test_rejects_report_aliases_of_inputs(
    eval_inputs: EvalInputs, tmp_path: Path, filename: str, target_name: str, link_method: str
) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    target = {
        "trace": traces[SWE],
        "thresholds": thresholds,
        "latency": settings.latency_model,
        "corpus": settings.filler_corpus,
        "manifest": split_root / BROWSE / "split.json",
        "history": split_root / BROWSE / "history.jsonl",
    }[target_name]
    assert target is not None
    original = target.read_bytes()
    output = tmp_path / "report"
    output.mkdir()

    alias = output / filename
    getattr(alias, link_method)(target)

    with pytest.raises(ValueError, match="output path .* conflicts"):
        predictor_eval.evaluate(traces, thresholds, split_root, output, settings=settings)

    assert target.read_bytes() == original
    assert list(output.iterdir()) == [alias]


@pytest.mark.parametrize("link_method", ["symlink_to", "hardlink_to"])
def test_rejects_aliased_report_artifacts(eval_inputs: EvalInputs, tmp_path: Path, link_method: str) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    report, categories = tmp_path / "report.json", tmp_path / "per_category.csv"
    report.write_text("previous report", encoding="utf-8")
    getattr(categories, link_method)(report)

    with pytest.raises(ValueError, match=r"per_category\.csv conflicts with .*report\.json"):
        predictor_eval.evaluate(traces, thresholds, split_root, tmp_path, settings=settings)

    assert report.read_text(encoding="utf-8") == "previous report"


def test_does_not_overwrite_new_category_csv_through_dangling_alias(eval_inputs: EvalInputs, tmp_path: Path) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    if not thresholds.with_name("THRESHOLDS.YAML").exists():
        pytest.skip("requires a case-insensitive filesystem")

    output = tmp_path / "report"
    output.mkdir()
    (output / "report.json").symlink_to(output / "PER_CATEGORY.CSV")

    with pytest.raises(ValueError, match=r"report\.json conflicts with .*per_category\.csv"):
        predictor_eval.evaluate(traces, thresholds, split_root, output, settings=settings)

    assert (output / "per_category.csv").read_text(encoding="utf-8").startswith("b,mode,")
