"""Tests for recorded-run validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from analysis import run_checks
from tests.support.runs import proxy_event, write_jsonl

D_CFG = {
    "deployment": "pd",
    "deployments": {"pd": {"instances": {"P": {"kv_role": "kv_producer"}, "D": {"kv_role": "kv_consumer"}}}},
    "cost": {"thresholds_file": "tests/fixtures/staging_thresholds.yaml"},
    "proxy": {"policy": "reactive"},
    "replay": {"seed": 0},
}


def test_time_average_holds_each_sample_until_the_next() -> None:
    samples = [(0.0, 0.0), (10.0, 4.0), (20.0, 8.0)]

    assert run_checks.time_average(samples) == pytest.approx(2.0)
    assert run_checks.time_average(samples, 5.0, 25.0) == pytest.approx((5 * 0 + 10 * 4 + 5 * 8) / 20)


def test_run_checks_use_the_middle_half_of_the_planned_interval(tmp_path: Path) -> None:
    (tmp_path / "replay_summary.json").write_text(
        json.dumps({"arrival_interval": {"planned": True, "t_first": 0.0, "t_last": 40.0}})
    )
    loads = [proxy_event("load", t=float(t), b=b, p_inflight=0) for t, b in [(0, 0), (10, 16), (30, 2), (40, 0)]]
    requests = [proxy_event("request", b=b) for b in (0, 1, 20)]

    write_jsonl(
        tmp_path / "metrics" / "poll.jsonl",
        [
            {"t": 0, "server": "D", "vllm:kv_cache_usage_perc": 0.2},
            {"t": 5, "server": "D", "vllm:kv_cache_usage_perc": 0.9},
        ],
    )

    checks = run_checks.run_checks(tmp_path, D_CFG, loads + requests, {"D": {"vllm:num_preemptions_total": 0.0}})

    assert checks["load_window"] == [10.0, 30.0]
    assert checks["mean_b_window"] == pytest.approx(16.0)
    assert checks["mean_b_full"] == pytest.approx((10 * 0 + 20 * 16 + 10 * 2) / 40)
    assert checks["share_above_table_b"] == pytest.approx(2 / 3)
    assert checks["d_kv_usage_peak"] == 0.9 and checks["capacity_ok"] is True


def test_capacity_check_fails_on_full_kv_or_preemption(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "metrics" / "poll.jsonl", [{"t": 0, "server": "D", "vllm:kv_cache_usage_perc": 0.5}])

    assert (
        run_checks.run_checks(tmp_path, D_CFG, [], {"D": {"vllm:num_preemptions_total": 3.0}})["capacity_ok"] is False
    )


def test_multi_decoder_capacity_checks_every_decoder(tmp_path: Path) -> None:
    cfg = {
        **D_CFG,
        "deployments": {"pd": {"instances": {name: {"kv_role": "kv_consumer"} for name in ("D", "D2", "D3")}}},
    }
    path = tmp_path / "metrics" / "poll.jsonl"
    samples = [{"t": 0, "server": name, "vllm:kv_cache_usage_perc": 0.4} for name in ("D", "D2", "D3")]
    write_jsonl(path, samples[:2])
    assert run_checks.run_checks(tmp_path, cfg, [], {})["capacity_ok"] is None

    samples[-1]["vllm:kv_cache_usage_perc"] = 1.0
    write_jsonl(path, samples)
    checks = run_checks.run_checks(tmp_path, cfg, [], {})
    assert checks["d_kv_usage_peak"] == 1.0
    assert checks["capacity_ok"] is False


def test_full_replay_summary_includes_all_five_warmup_minutes(tmp_path: Path) -> None:
    cfg = {**D_CFG, "replay": {"duration_s": 900, "measurement_window_s": [300, 900]}}
    (tmp_path / "replay_summary.json").write_text(
        json.dumps({"arrival_interval": {"t_first": 1000}, "t_end": 1900.1, "measurement_window": [1300, 1900]})
    )
    loads = [proxy_event("load", t=t, b=b, p_inflight=0) for t, b in [(1000, 2), (1300, 13)]]

    write_jsonl(
        tmp_path / "metrics" / "poll.jsonl",
        [
            {"t": t, "server": "D", "vllm:num_requests_running": b, "vllm:kv_cache_usage_perc": kv}
            for t, b, kv in [(1000, 2, 0.1), (1300, 13, 0.6)]
        ],
    )

    checks = run_checks.run_checks(tmp_path, cfg, loads, {})

    assert checks["mean_b_window"] == 13
    assert len(checks["load_by_minute"]) == 10

    full = checks["full_replay_load_by_minute"]
    assert len(full) == 15
    assert [row["in_scoring_window"] for row in full] == [False] * 5 + [True] * 10
    assert full[0]["mean_running"]["D"] == 2
    assert full[0]["d_kv_usage_peak"] == 0.1
    assert full[5]["mean_running"]["D"] == 13


def test_table_max_b_is_none_when_no_file_is_configured(tmp_path: Path) -> None:
    assert run_checks.table_max_b({}) is None
    assert run_checks.table_max_b({"cost": {"thresholds_file": str(tmp_path / "missing.yaml")}}) is None


def test_table_max_b_rejects_a_file_that_is_not_a_thresholds_table(tmp_path: Path) -> None:
    path = tmp_path / "thresholds.yaml"
    path.write_text("[]\n")
    with pytest.raises(ValueError, match="completion_time"):
        run_checks.table_max_b({"cost": {"thresholds_file": str(path)}})
