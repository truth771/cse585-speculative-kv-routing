"""Verify simulator baseline sweep config, pairing, and output writers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sim.baselines import (
    DEFAULT_CONFIG,
    BaselinePoint,
    _aggregate_group,
    _compare_splits,
    _pair_runs,
    _render_markdown,
    _seed_metrics,
    _write_csv,
    build_point_config,
)


def _write_fake_run(run_dir: Path, *, ttft: float, route: str, used: int = 0) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    resumes = [
        ["s0", 1, 200.0, ttft, route, ttft * 0.8 if "P" in route else 0.0, ttft * 0.2, 500 if "P" in route else None],
        ["s1", 1, 300.0, ttft * 1.1, "D", 0.0, ttft * 1.1, None],
    ]
    analysis = {
        "resume_ttft_s": {"p50": ttft, "mean": ttft * 1.05, "p90": ttft * 1.2},
        "tpot_s": {"p50": 0.020, "p90": 0.024},
        "throughput_output_tok_s": 300.0,
        "run_checks": {
            "mean_b_window": 2.0,
            "d_kv_usage_avg": 0.35,
            "d_kv_usage_peak": 0.90,
            "d_preemptions": 0,
        },
        "routes": {"D": 100, "P>D": 20, "Pstaged>D": used},
        "staging": {
            "n": 50,
            "final_states": {"SKIPPED": 50 - used, "USED": used, "UNUSED": 1 if used else 0},
            "wasted_compute_tokens": 1200 if used else 0,
        },
    }
    (run_dir / "resumes.json").write_text(json.dumps(resumes))
    (run_dir / "analysis.json").write_text(json.dumps(analysis))
    events = [
        {"event": "tool_call", "reason": "below_threshold"},
        {"event": "tool_call", "reason": "wait_too_short"},
        {"event": "tool_call", "reason": "p_inflight_cap"},
        *({"event": "tool_call", "reason": "staged"} for _ in range(used)),
    ]
    (run_dir / "proxy.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")


def test_build_point_config_applies_2p2d_and_policy_overrides() -> None:
    p1 = BaselinePoint("1p3d", "decode_inline", seed=3, sessions=16, config=DEFAULT_CONFIG)
    cfg1 = build_point_config(p1)
    assert cfg1["proxy"]["policy"] == "decode_inline"
    assert cfg1["replay"]["seed"] == 3
    assert cfg1["deployments"]["pd"]["instances"]["D3"]["kv_role"] == "kv_consumer"

    p2 = BaselinePoint("2p2d", "predictive_gbdt", seed=4, sessions=16, config=DEFAULT_CONFIG)
    cfg2 = build_point_config(p2)
    assert cfg2["proxy"]["policy"] == "predictive"
    assert cfg2["predictor"]["name"] == "classic_gbdt"
    assert cfg2["deployments"]["pd"]["instances"]["D3"]["kv_role"] == "kv_producer"
    assert cfg2["deployments"]["pd"]["instances"]["D3"]["serve_args"]["scheduling-policy"] == "priority"


def test_pair_aggregate_and_writers(tmp_path: Path) -> None:
    for seed in (0, 1):
        for layout, scale in (("1p3d", 1.0), ("2p2d", 1.2)):
            _write_fake_run(
                BaselinePoint(layout, "reactive", seed, 16, DEFAULT_CONFIG).run_dir(tmp_path),
                ttft=0.25 * scale,
                route="P>D",
            )
            _write_fake_run(
                BaselinePoint(layout, "oracle", seed, 16, DEFAULT_CONFIG).run_dir(tmp_path),
                ttft=0.20 * scale,
                route="Pstaged>D",
                used=5,
            )

    r0 = BaselinePoint("1p3d", "reactive", 0, 16, DEFAULT_CONFIG).run_dir(tmp_path)
    o0 = BaselinePoint("1p3d", "oracle", 0, 16, DEFAULT_CONFIG).run_dir(tmp_path)
    m = _seed_metrics(o0)
    assert m["warmups_used"] == 5
    assert m["warmups_dispatched"] == 6
    assert m["wasted_compute_tokens"] == 1200
    assert m["tc_wait_too_short"] == 1
    assert m["tc_p_inflight_cap"] == 1
    assert m["tc_above_threshold"] == 7

    pair = _pair_runs(r0, o0, (180.0, 600.0))
    assert pair["n_pairs"] == 2
    assert len(pair["staged_turns"]) == 1
    assert pair["staged_turns"][0][0] == pytest.approx(-50.0)

    groups = [
        _aggregate_group(layout, policy, (0, 1), 16, tmp_path, (180.0, 600.0))
        for layout in ("1p3d", "2p2d")
        for policy in ("reactive", "oracle")
    ]
    split = _compare_splits(("reactive", "oracle"), (0, 1), 16, tmp_path, (180.0, 600.0))
    assert len(split) == 2
    assert split[0]["geo_change"] == pytest.approx(0.2)

    csv_path = tmp_path / "baselines.csv"
    _write_csv(csv_path, groups)
    assert "predictive" not in csv_path.read_text()
    assert "1p3d,oracle" in csv_path.read_text()

    md = _render_markdown({"groups": groups, "split_2p2d_vs_1p3d": split})
    assert "2P:2D vs 1P:3D" in md
    assert "`oracle`" in md
