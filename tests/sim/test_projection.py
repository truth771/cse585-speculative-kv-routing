"""Tests of the projection study: specification checks, built inputs and the paired analysis."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import yaml

from common.config import REPO_ROOT, load_yaml
from proxy.cost import CostModel
from sim.projection.__main__ import validation_points
from sim.projection.analyze import analyze, judge, pair_seed, pooled_interval, seed_interval
from sim.projection.build import build_inputs
from sim.projection.study import REFERENCE_LABEL, STUDY_FILE, load_study
from sim.projection.sweep import BASE_VARIANT, Point, run_config


def write_study(tmp_path: Path, **changes) -> Path:
    raw = load_yaml(STUDY_FILE)
    for path, value in changes.items():
        node = raw
        *parents, leaf = path.split(".")
        for key in parents:
            node = node[key]
        node[leaf] = value
    out = tmp_path / "study.yaml"

    out.write_text(yaml.safe_dump(raw))
    return out


def test_checked_in_study_loads_with_the_reference_layout():
    study = load_study()
    assert REFERENCE_LABEL in study.layouts
    assert all(label in study.layouts for label, _ in study.sensitivity_points)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"layouts": [{"model": "missing", "prefill": [1, 1], "decode": [1, 1]}]}, "unknown model"),
        ({"layouts": [{"model": "qwen3-235b-a22b-fp8", "prefill": [1, 1], "decode": [1, 4]}]}, "cannot hold"),
        ({"layouts": [{"model": "qwen3-8b", "prefill": [1, 0], "decode": [1, 1]}]}, "positive integers"),
        ({"sweep.seeds": [0]}, "two seeds"),
        ({"sweep.policies": ["oracle", "reactive"]}, "policies"),
    ],
)
def test_invalid_studies_are_rejected(tmp_path, changes, message):
    path = write_study(tmp_path, **{"sensitivity.points": []}, **changes)
    with pytest.raises(ValueError, match=message):
        load_study(path)


def test_experts_count_only_active_parameters():
    model = load_study().layouts["qwen3-235b-a22b-fp8-1p4-1d4"].model
    assert model is not None
    assert model.active_parameters == pytest.approx(235.1e9 - 227.0e9 * (1 - 8 / 128))


def test_built_table_covers_every_reachable_decode_batch(tmp_path):
    study = load_study()
    layout = study.layouts["llama-3.3-70b-fp8-4p2-1d8"]
    inputs = build_inputs(study, layout, None, tmp_path)

    table = CostModel.load(inputs.thresholds)
    assert table.batch_sizes[-1] == study.max_load(layout) == 128
    calibration = json.loads(inputs.calibration.read_text())["parameters"]
    assert calibration["model"]["weight_element_bytes"] == 1
    assert calibration["p_capacity_tokens"] == layout.cap_p


def test_reference_layout_is_the_live_layout_with_its_calibration_and_table(tmp_path):
    study = load_study()
    layout = study.layouts[REFERENCE_LABEL]
    inputs = build_inputs(study, layout, None, tmp_path)
    live = json.loads(study.reference_calibration.read_text())["parameters"]
    assert json.loads(inputs.calibration.read_text())["parameters"] == live

    live_cfg = load_yaml(study.reference_config)
    roles = [inst["kv_role"] for inst in live_cfg["deployments"]["pd"]["instances"].values()]
    assert (layout.n_p, layout.n_d) == (roles.count("kv_producer"), roles.count("kv_consumer"))
    live_table = CostModel.load(REPO_ROOT / live_cfg["cost"]["thresholds_file"])
    table = CostModel.load(inputs.thresholds)
    assert table.batch_sizes == live_table.batch_sizes


def test_run_config_builds_the_layout_workers(tmp_path):
    study = load_study()
    inputs = build_inputs(study, study.layouts["llama-3.3-70b-fp8-2p2-1d4"], None, tmp_path)
    layout = inputs.layout
    point = Point(layout.label, BASE_VARIANT, study.reference_config, (), 32, "oracle", 3, layout.gpus, inputs)
    cfg = run_config(point)

    instances = cfg["deployments"]["pd"]["instances"]
    assert sorted(instances) == ["D", "P", "P2"]
    assert instances["P2"]["serve_args"]["tensor-parallel-size"] == 2
    assert cfg["sim"]["kv_capacity_tokens"] == {
        "P": inputs.layout.cap_p,
        "P2": inputs.layout.cap_p,
        "D": inputs.layout.cap_d,
    }

    assert cfg["replay"]["max_in_flight"] == 32
    assert cfg["proxy"]["policy"] == "oracle"


def fake_run(path: Path, rows: list[list], kv: float = 0.3) -> Path:
    path.mkdir(parents=True)
    (path / "resumes.json").write_text(json.dumps(rows))
    (path / "analysis.json").write_text(json.dumps({"run_checks": {"d_kv_usage_avg": kv}}))
    return path


def rows(ttft: float, staged_gain: float, n: int = 40) -> tuple[list[list], list[list]]:
    """Reactive and oracle rows: half the resumes go through P, and oracle stages those."""
    reactive, oracle = [], []
    for i in range(n):
        t = 200.0 + 10 * i
        if i % 2:
            reactive.append(["s", i, t, ttft, "P>D", 0.2, 0.1, 500])
            oracle.append(["s", i, t, ttft - staged_gain, "Pstaged>D", 0.2 - staged_gain, 0.1, 0])
        else:
            reactive.append(["s", i, t, ttft / 2, "D", 0.0, ttft / 2, None])

            oracle.append(["s", i, t, ttft / 2, "D", 0.0, ttft / 2, None])
    return reactive, oracle


def test_staged_turns_are_offloaded_by_reactive_and_staged_by_oracle_inside_the_window(tmp_path):
    reactive, oracle = rows(1.0, 0.1)
    reactive.append(["s", 99, 10.0, 5.0, "P>D", 1.0, 0.1, 500])
    oracle.append(["s", 99, 10.0, 0.5, "Pstaged>D", 0.1, 0.1, 0])
    reactive.append(["s", 98, 300.0, 1.0, "D", 0.0, 1.0, None])
    oracle.append(["s", 98, 300.0, 0.9, "Pstaged>D", 0.1, 0.1, 0])
    reactive.append(["s", 97, 300.0, 1.0, "P>D", 0.5, 0.1, 9000])
    oracle.append(["s", 97, 300.0, 2.0, "Pstaged>D", 1.5, 0.1, 9000])

    result = pair_seed(fake_run(tmp_path / "r", reactive), fake_run(tmp_path / "o", oracle), (180.0, 600.0))

    assert result.n_pairs == 42
    assert len(result.turns) == 21
    assert sum(t[3] for t in result.turns) == 1
    assert sorted({t[4] for t in result.turns}) == [500, 9000]
    kept = [t for t in result.turns if not t[3]]
    assert all(d == pytest.approx(-0.1) and p == pytest.approx(-0.1) and dd == 0 for d, p, dd, *_ in kept)


def test_pooled_interval_resamples_whole_seeds():
    lo, hi = pooled_interval([[-10.0, -12.0], [-30.0, -32.0], [-50.0]])
    assert -50 <= lo <= hi <= -10
    assert pooled_interval([[1.0, 2.0], []]) != pooled_interval([[1.0, 2.0], [3.0]])
    assert all(math.isnan(x) for x in pooled_interval([[1.0, 2.0], []]))


def test_seed_interval_uses_the_t_quantile():
    lo, hi = seed_interval([1.0, 3.0])
    assert (lo, hi) == pytest.approx((2 - 12.706, 2 + 12.706))
    assert all(math.isnan(x) for x in seed_interval([1.0]))


def write_point(runs: Path, layout: str, sessions: int, ttft: float, gain: float, kv: float = 0.3) -> None:
    for seed, jitter in enumerate((0.0, 0.004, -0.004)):
        reactive, oracle = rows(ttft, gain + jitter)
        fake_run(runs / layout / "base" / f"c{sessions}-reactive-s{seed}", reactive, kv)
        fake_run(runs / layout / "base" / f"c{sessions}-oracle-s{seed}", oracle, kv)


def test_verdicts_need_a_staged_turn_interval_clear_of_zero_on_a_healthy_baseline(tmp_path):
    study = load_study()
    runs = tmp_path / "runs"
    layout = "llama-3.3-70b-fp8-2p2-1d4"
    write_point(runs, layout, 16, 1.0, 0.1)
    write_point(runs, layout, 32, 1.0, 0.0)
    write_point(runs, layout, 48, 4.0, 0.1)
    write_point(runs, REFERENCE_LABEL, 8, 1.0, 0.1, kv=0.9)

    points = analyze(runs, study.gpus_by_label(), study.window_s)
    judge(points, study.overload_factor, study.growing_factor, study.max_decoder_kv)
    verdicts = {(p.layout, p.sessions): (p.verdict, p.excluded) for p in points}
    assert verdicts[layout, 16] == ("gain", None)
    assert verdicts[layout, 32] == ("no clear effect", None)
    assert verdicts[layout, 48] == ("excluded", "overloaded")

    assert verdicts[REFERENCE_LABEL, 8] == ("excluded", "decoder KV")


def write_validation_run(run_dir: Path, policy: str, sessions: int) -> str:
    cfg = load_yaml(REPO_ROOT / "sim" / "reference" / "config.yaml")
    cfg["proxy"]["policy"] = policy
    cfg["replay"]["max_in_flight"] = sessions
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    return str(run_dir)


def test_validation_repeats_each_live_pair_from_its_own_configurations(tmp_path):
    validation = {
        "c16": {
            "reactive": write_validation_run(tmp_path / "trials-c16" / "r", "reactive", 16),
            "oracle": write_validation_run(tmp_path / "trials-c16" / "o", "oracle", 16),
            "staged_turn_median_ms": -100.0,
            "staged_turns": 10,
        },
        "c22-preempt": {
            "reactive": write_validation_run(tmp_path / "trials-c22" / "r", "reactive", 22),
            "oracle": write_validation_run(tmp_path / "trials-c22-preempt" / "o", "oracle", 22),
            "staged_turn_median_ms": -150.0,
            "staged_turns": 12,
        },
    }
    study = load_study(write_study(tmp_path, validation=validation))
    points = validation_points(study)
    assert len(points) == len(study.trials) * 2 * len(study.seeds)

    preempt = [p for p in points if p.label == "c22-preempt"]
    assert {p.config.parent.parent.name for p in preempt if p.policy == "reactive"} == {"trials-c22"}
    assert {p.config.parent.parent.name for p in preempt if p.policy == "oracle"} == {"trials-c22-preempt"}
    assert all(p.inputs is None and p.sessions == 22 and p.gpus == 4 for p in preempt)


def test_a_validation_run_must_match_its_policy(tmp_path):
    reactive = write_validation_run(tmp_path / "trials-c16" / "r", "reactive", 16)
    trial = {
        "reactive": reactive,
        "oracle": reactive,
        "staged_turn_median_ms": -100.0,
        "staged_turns": 10,
    }
    path = write_study(tmp_path, validation={"c16": trial})
    with pytest.raises(ValueError, match="not a oracle run"):
        load_study(path)


def test_a_layout_can_sweep_its_own_loads():
    study = load_study()
    layout = study.layouts["llama-3.1-405b-fp8-1p8-1d8"]
    assert layout.loads_per_gpu == (1, 2, 3, 4)
    assert study.max_load(layout) == 4 * 16
    assert study.layouts[REFERENCE_LABEL].loads_per_gpu == tuple(load_yaml(STUDY_FILE)["sweep"]["loads_per_gpu"])


def test_an_overloaded_lightest_load_is_excluded_by_its_growing_queue(tmp_path):
    study = load_study()
    runs = tmp_path / "runs"
    layout = "llama-3.3-70b-fp8-2p2-1d4"
    for seed, jitter in enumerate((0.0, 0.004, -0.004)):
        reactive, oracle = rows(1.0, 0.1 + jitter)
        for row in reactive:
            row[3] *= 1 + 4 * (row[2] > 390)  # the second half of the window is five times slower
        fake_run(runs / layout / "base" / f"c16-reactive-s{seed}", reactive)

        fake_run(runs / layout / "base" / f"c16-oracle-s{seed}", oracle)

    points = analyze(runs, study.gpus_by_label(), study.window_s)
    judge(points, study.overload_factor, study.growing_factor, study.max_decoder_kv)
    assert [(p.verdict, p.excluded) for p in points] == [("excluded", "overloaded")]
