"""Verify offline online-learning order, operating points, and report outputs."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest

from analysis._predictor_traces import ReplaySettings
from analysis.predictor_eval import Scenario, evaluate
from analysis.predictor_split import write_split
from common.util import sha256_file
from tests.test_predictor_split import synthetic_session, synthetic_settings
from traces.schema import Observation, Turn, write_sessions

SWE = "swebench-verified"
BROWSE = "browsecomp-plus"


@pytest.fixture
def eval_inputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[dict[str, Path], Path, Path, ReplaySettings]:
    settings = synthetic_settings(monkeypatch, tmp_path)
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
            turns = [
                Turn(
                    turn_idx=i,
                    assistant_len_tokens=1,
                    observations=[Observation(name=tool, output_len_tokens=length)],
                    wait_s=0.25 if is_train else 1.0,
                )
                for i, length in enumerate(lengths)
            ]
            sessions.append(synthetic_session(benchmark, is_train, turns))
        write_sessions(path, sessions)
        write_split(path, benchmark, split_root / benchmark, settings)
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


def test_eval_reports_both_transfers_and_all_configurations(eval_inputs: tuple, tmp_path: Path) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    output = tmp_path / "report"
    report = evaluate(
        traces,
        thresholds,
        split_root,
        output,
        settings=settings,
        scenarios=(Scenario("pull", 100, 0), Scenario("recompute", 0, 50)),
        min_history=0,
        latency_scale=0.5,
    )
    assert json.loads((output / "report.json").read_text()) == report
    for benchmark in (SWE, BROWSE):
        manifest = json.loads((split_root / benchmark / "split.json").read_text())
        provenance = report["inputs"][benchmark]
        assert provenance["history_sha256"] == manifest["history_sha256"] == sha256_file(provenance["history_file"])
        assert provenance["planner"] == manifest["planner"]
        assert provenance["planner"]["filler_corpus_sha256"] == sha256_file(settings.filler_corpus)
    points = {(r["b"], r["mode"], r["configuration"]): r for r in report["results"]}
    assert len(points) == 3 * 2 * 3
    cross = points[4, "pull", "cross_workload"]
    assert cross["by_benchmark"][SWE]["preload_benchmark"] == BROWSE
    assert cross["by_benchmark"][BROWSE]["preload_benchmark"] == SWE
    assert cross["p_threshold"] == pytest.approx(0.2)
    assert cross["overall"]["n_turns"] == 6
    assert cross["overall"]["n_long"] == 3
    assert points[16, "pull", "in_domain"]["p_threshold"] == pytest.approx(3 / 7)
    assert points[0, "pull", "in_domain"]["l_star_0_tokens"] is None

    swe_cross = cross["by_benchmark"][SWE]["overall"]
    assert swe_cross["base_rate"] == pytest.approx(2 / 3)  # 45 raw + 5 wrapper reaches L*_0.
    assert swe_cross["precision"] == 0.5
    assert swe_cross["recall"] == 0.5
    assert swe_cross["coverage"] == 1
    assert swe_cross["wait_cover_rate_true_long"] == 1
    assert swe_cross["precision_recall_curve"][0]["n_predicted_long"] == 1

    cold = points[4, "pull", "cold_start"]["by_benchmark"][SWE]["overall"]
    assert cold["coverage"] == pytest.approx(2 / 3)
    assert cold["recall"] == 0  # Predict before observing a turn's own output.
    assert cold["n_predicted_long"] == 1
    assert cold["n_long_with_wait_estimate"] == 1
    assert cold["wait_cover_probability_true_long"] == 0.5

    recompute = points[4, "recompute", "cross_workload"]
    assert recompute["t_stage_s"] == 0.5
    assert recompute["p_threshold"] == pytest.approx(1 / 3)
    assert recompute["by_benchmark"][SWE]["overall"]["wait_cover_rate_true_long"] == 0.5
    with (output / "per_category.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2 * len(points)
    assert {(row["benchmark"], row["category"]) for row in rows} == {(SWE, "cat"), (BROWSE, "search")}


def test_recompute_uses_reactive_missing_prefix_cost_at_full_wait(eval_inputs: tuple, tmp_path: Path) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    report = evaluate(
        traces,
        thresholds,
        split_root,
        tmp_path / "report",
        settings=settings,
        scenarios=(Scenario("pull", 32, 0), Scenario("recompute", 100, 0)),
    )
    results = [r for r in report["results"] if r["b"] == 4 and r["configuration"] == "in_domain"]
    pull, recompute = results
    assert pull["t_stage_s"] == 0.32  # Below the minimum transfer, so use recompute cost.
    assert pull["p_threshold"] == pytest.approx(1 / 3)
    assert recompute["t_stage_s"] == 1.0
    assert recompute["t_miss_s"] == 0.1
    assert recompute["p_threshold"] == pytest.approx(5 / 6)


def test_rejects_split_with_wrong_source_hash(eval_inputs: tuple, tmp_path: Path) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    path = split_root / SWE / "split.json"
    split = json.loads(path.read_text())
    split["source_sha256"] = "0" * 64
    path.write_text(json.dumps(split), encoding="utf-8")
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="split does not match"):
        evaluate(traces, thresholds, split_root, output, settings=settings)
    assert not output.exists()


@pytest.mark.parametrize("setting", ["max_model_len", "margin_tokens", "seed", "filler_seed"])
def test_rejects_mismatched_planner_setting(eval_inputs: tuple, tmp_path: Path, setting: str) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="planner provenance does not match"):
        evaluate(traces, thresholds, split_root, output, settings=replace(settings, **{setting: 17}))
    assert not output.exists()


@pytest.mark.parametrize("resource", ["latency_model", "filler_corpus"])
def test_rejects_modified_planner_resource_at_same_path(eval_inputs: tuple, tmp_path: Path, resource: str) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    path = getattr(settings, resource)
    with path.open("a", encoding="utf-8") as file:
        file.write("\n# changed\n")
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="planner provenance does not match"):
        evaluate(traces, thresholds, split_root, output, settings=settings)
    assert not output.exists()


def test_accepts_identical_planner_resource_at_different_path(eval_inputs: tuple, tmp_path: Path) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    relocated = settings.latency_model.rename(tmp_path / "compatible.yaml")
    report = evaluate(
        traces, thresholds, split_root, tmp_path / "report", settings=replace(settings, latency_model=relocated)
    )
    assert report["replay"]["latency_model"] == str(relocated)


def test_rejects_history_with_compatible_header_but_changed_rows(eval_inputs: tuple, tmp_path: Path) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    path = split_root / SWE / "history.jsonl"
    header, row = path.read_text().splitlines()
    path.write_text(header + "\n" + json.dumps({**json.loads(row), "wait_s": 1.0}) + "\n", encoding="utf-8")
    output = tmp_path / "report"
    with pytest.raises(ValueError, match="history digest does not match"):
        evaluate(traces, thresholds, split_root, output, settings=settings)
    assert not output.exists()


def test_rejects_legacy_split_without_planner_provenance(eval_inputs: tuple, tmp_path: Path) -> None:
    traces, thresholds, split_root, settings = eval_inputs
    path = split_root / SWE / "split.json"
    split = json.loads(path.read_text())
    del split["planner"]
    path.write_text(json.dumps(split), encoding="utf-8")
    with pytest.raises(ValueError, match="regenerate the split"):
        evaluate(traces, thresholds, split_root, tmp_path / "report", settings=settings)
