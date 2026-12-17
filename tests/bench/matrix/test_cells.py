from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from bench.matrix import cells
from common.config import REPO_ROOT
from tests.support.experiments import attempt_dir, cell_plan, experiment_spec

POLICIES5 = ["upstream_offload", "decode_inline", "reactive", "stage_always", "predictive"]


def test_core_and_full_matrices_have_30_and_72_cells(tmp_path: Path) -> None:
    spec = experiment_spec(tmp_path)
    for name, n in (("core", 30), ("full", 72)):
        expanded = cells.expand(spec, name, cell_plan(spec, name, tmp_path), tmp_path)
        assert len(expanded) == n
        assert len({c.key for c in expanded}) == n


def test_policy_order_rotates_with_the_seed_and_inputs_are_shared(tmp_path: Path) -> None:
    spec = experiment_spec(tmp_path)
    expanded = cells.expand(spec, "core", cell_plan(spec, "core", tmp_path), tmp_path)

    swe = [c for c in expanded if c.workload == "swe"]
    orders = [[c.policy for c in swe if c.seed == seed] for seed in (0, 1, 2)]
    assert orders[0] == POLICIES5 and orders[1] == POLICIES5[1:] + POLICIES5[:1] and orders[0] != orders[2]
    for seed in (0, 1, 2):
        group = [c for c in swe if c.seed == seed]

        shared = [
            {
                o
                for o in c.overrides
                if o.startswith(("replay.rate", "replay.seed", "replay.sessions_file", "replay.num"))
            }
            for c in group
        ]

        assert all(s == shared[0] for s in shared)


def test_only_predictive_preloads_the_training_history(tmp_path: Path) -> None:
    spec = experiment_spec(tmp_path)
    plan = cell_plan(spec, "core", tmp_path)
    plan["workloads"]["swe"]["inputs"]["history"] = "runs/inputs/swe/history.jsonl"

    group = [c for c in cells.expand(spec, "core", plan, tmp_path) if c.workload == "swe" and c.seed == 0]

    history = {c.policy: next(o for o in c.overrides if o.startswith("predictor.history_file=")) for c in group}
    assert history.pop("predictive").endswith("history.jsonl")
    assert set(history.values()) == {"predictor.history_file=null"}


def test_bucket_boundary_is_the_staged_cutoff_at_the_target_load(tmp_path: Path) -> None:
    spec = experiment_spec(tmp_path)
    [cell] = cells.expand(spec, "core", cell_plan(spec, "core", tmp_path), tmp_path)[:1]

    assert "analysis.append_bucket_tokens=8" in cell.overrides


def test_policy_matrix_requires_a_calibrated_table(tmp_path: Path) -> None:
    spec = experiment_spec(tmp_path)
    spec["thresholds"] = str(REPO_ROOT / "analysis" / "model" / "thresholds.yaml")

    with pytest.raises(ValueError, match="calibrated a100 table"):
        cells.expand(spec, "core", cell_plan(spec, "core", tmp_path), tmp_path)
    assert cells.expand(spec, "core", cell_plan(spec, "core", tmp_path), tmp_path, allow_uncalibrated=True)


def test_cells_need_confirmed_pilot_rates(tmp_path: Path) -> None:
    spec = experiment_spec(tmp_path)
    (tmp_path / "load_points.yaml").write_text(yaml.safe_dump({"workloads": {}}))

    with pytest.raises(ValueError, match="run the pilot first"):
        cells.expand(spec, "core", cell_plan(spec, "core", tmp_path), tmp_path)


def test_reuse_only_verified_attempts_and_retry_under_fresh_ids(tmp_path: Path) -> None:
    spec = experiment_spec(tmp_path)
    plan = cell_plan(spec, "core", tmp_path)
    cell = cells.expand(spec, "core", plan, tmp_path)[0]
    exp_dir = tmp_path / "core"

    first = cells.decide(cell, None, plan, tmp_path)
    assert (first.run_id, first.reuse) == (f"{cell.key}-a1", False)

    attempt_dir(exp_dir, first.run_id, first, ok=False, n_failed=2, error="replay failures")
    retry = cells.decide(cell, None, plan, tmp_path)
    assert (retry.run_id, retry.reuse) == (f"{cell.key}-a2", False) and "failed" in retry.reason

    attempt_dir(exp_dir, retry.run_id, retry)
    assert cells.decide(cell, None, plan, tmp_path).reuse

    (exp_dir / retry.run_id / "requests.jsonl").unlink()
    assert cells.decide(cell, None, plan, tmp_path).run_id == f"{cell.key}-a3"


def test_changed_settings_or_inputs_prevent_reuse(tmp_path: Path) -> None:
    spec = experiment_spec(tmp_path)
    plan = cell_plan(spec, "core", tmp_path)
    cell = cells.expand(spec, "core", plan, tmp_path)[0]
    attempt_dir(tmp_path / "core", f"{cell.key}-a1", cells.decide(cell, None, plan, tmp_path))

    cell.overrides.append("replay.request_timeout_s=10")
    assert cells.decide(cell, None, plan, tmp_path).reason == "settings changed"
    cell.overrides.pop()
    plan["workloads"][cell.workload]["digests"]["sessions"] = "0" * 64
    assert cells.decide(cell, None, plan, tmp_path).reason == "input digests changed"
