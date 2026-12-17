"""Tests for paired run comparison."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from analysis import compare
from common.util import read_jsonl
from tests.support.runs import fake_run, resume_ttft, write_jsonl


def test_pairs_match_resumes_and_pool_seeds_with_cluster_intervals(tmp_path: Path) -> None:
    for seed in (0, 1, 2):
        base = resume_ttft(1.0, seed)
        fake_run(tmp_path, "upstream_offload", seed, base)
        fake_run(tmp_path, "reactive", seed, {k: v * 0.5 for k, v in base.items()})

    result = compare.compare_runs(compare.load_runs(tmp_path), n_boot=200)

    [pair] = result["comparisons"]
    stat = pair["resume_ttft_s"]
    assert (pair["reference"], pair["policy"], pair["seeds"]) == ("upstream_offload", "reactive", [0, 1, 2])
    assert stat["geomean_ratio"] == pytest.approx(0.5)

    assert stat["ci95"]["geomean_ratio"] == pytest.approx([0.5, 0.5])
    assert stat["n_pairs"] == 72 and stat["n_clusters"] == 12
    assert len(pair["per_seed"]) == 3 and pair["per_run"]["wasted_compute_tokens"]["diff_by_seed"] == [0, 0, 0]
    assert pair["completion_s"]["n_pairs"] == 36


def test_cluster_bootstrap_resamples_whole_source_sessions() -> None:
    pairs = pd.DataFrame(
        {"diff": [1.0, 1.0, -1.0, -1.0], "log_ratio": [0.1, 0.1, -0.1, -0.1], "cluster": ["a", "a", "b", "b"]}
    )

    result = compare.cluster_bootstrap(pairs, n_boot=500)

    assert result["n_clusters"] == 2
    assert result["ci95"]["median_diff"][0] == -1.0 and result["ci95"]["median_diff"][1] == 1.0


def test_capped_comparison_uses_resumes_within_both_windows(tmp_path: Path) -> None:
    arrivals = {"arrival_interval": {"t_first": 0, "t_last": 12}}
    for policy, return_times in (("reactive", [2, 4, 8]), ("oracle", [4, 5, 10])):
        run = fake_run(tmp_path, policy, 0, {("s0", turn): 0.5 for turn in range(3)})
        (run / "replay_summary.json").write_text(json.dumps(arrivals))
        with (run / "config.yaml").open("a") as config:
            config.write("  duration_s: 12\n")
        path = run / "requests.jsonl"
        rows = list(read_jsonl(path))

        for row, t in zip(rows, return_times, strict=True):
            row.update(t_tool_return=t, t_send=t, t_first_token=t + 0.5, t_last_token=t + 1.5)
        write_jsonl(path, rows)

    [pair] = compare.compare_runs(compare.load_runs(tmp_path), n_boot=10)["comparisons"]

    assert pair["resume_ttft_s"]["n_pairs"] == 1
    [seed] = pair["per_seed"]
    assert seed["n_resume_reference"] == seed["n_resume_policy"] == 2
    assert pair["completion_s"]["n_pairs"] == 0


def test_capacity_failures_are_excluded_and_reported_as_lost_pairs(tmp_path: Path) -> None:
    fake_run(tmp_path, "upstream_offload", 0, resume_ttft(1.0, 0))
    fake_run(tmp_path, "reactive", 0, resume_ttft(1.0, 0), capacity_ok=False)
    fake_run(tmp_path, "decode_inline", 0, resume_ttft(1.0, 0), ok=False)

    result = compare.compare_runs(compare.load_runs(tmp_path), n_boot=50)

    assert result["comparisons"] == []
    assert result["lost_pairs"][0]["reason"] == "capacity check failed"
    assert any(p.endswith("decode_inline-s0") for p in result["excluded_runs"])


def test_slo_attainment_uses_the_baseline_p50_per_bucket(tmp_path: Path) -> None:
    base = {("s0", 1): 1.0, ("s1", 1): 2.0, ("s2", 1): 3.0}
    fake_run(tmp_path, "upstream_offload", 0, base)
    fake_run(tmp_path, "reactive", 0, {k: v * 2 for k, v in base.items()})

    rows = pd.DataFrame(compare.slo_attainment(compare.load_runs(tmp_path), cutoff_tokens=None))

    reactive = rows[(rows["policy"] == "reactive")].set_index("k")["attainment"]
    assert reactive[1.5] == pytest.approx(1 / 3) and reactive[3.0] == 1.0
    assert set(rows["eligible"]) == {3}
