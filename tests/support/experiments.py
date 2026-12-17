"""Build experiment definitions, dry plans and run attempts for matrix tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import yaml

from bench.matrix import cells, inputs
from common.config import REPO_ROOT, read_model_pin
from tests.support.config import FIXTURES

FIXTURE_TABLE = REPO_ROOT / "tests" / "fixtures" / "staging_thresholds.yaml"


def calibrated_table(tmp_path: Path) -> Path:
    table = yaml.safe_load(FIXTURE_TABLE.read_text())
    table.update(params="a100", model_revision=read_model_pin()[1])
    table["by_b"] = [{**table["by_b"][0], "b": b} for b in (0, 4, 16)]
    path = tmp_path / "a100.yaml"
    path.write_text(yaml.safe_dump(table))
    return path


def experiment_spec(tmp_path: Path, **experiments: dict[str, Any]) -> dict[str, Any]:
    spec = copy.deepcopy(inputs.load_experiments())
    spec["workloads"] = {"swe": {"sessions": str(FIXTURES)}, "bcp": {"sessions": str(FIXTURES)}}
    spec["thresholds"] = str(calibrated_table(tmp_path))
    spec["load_points_file"] = str(tmp_path / "load_points.yaml")
    spec["experiments"].update(experiments)

    (tmp_path / "load_points.yaml").write_text(
        yaml.safe_dump({"workloads": {w: {"b16": {"rate": 0.5}, "b4": {"rate": 0.2}} for w in ("swe", "bcp")}})
    )

    return spec


def cell_plan(spec: dict[str, Any], exp: str, tmp_path: Path) -> dict[str, Any]:
    plan: dict[str, Any] = {"workloads": {}}
    for name in inputs.experiment(spec, exp)["workloads"]:
        w = inputs.resolve_workload(spec, name, tmp_path / "inputs")
        paths = {"sessions": str(w.sessions)}
        if w.history is not None:
            paths["history"] = str(w.history)
        plan["workloads"][name] = {"inputs": paths, "digests": w.digests, "decoder_kv_blocks_ttl": 480}
    return plan


def attempt_dir(exp_dir: Path, run_id: str, decision: cells.Decision, **status: Any) -> Path:
    run_dir = exp_dir / run_id
    (run_dir / "analysis").mkdir(parents=True)
    for name in cells.EXPECTED_OUTPUTS:
        (run_dir / name).write_text("{}")
    meta = {"settings_digest": decision.digest, "cell_input_digests": decision.inputs}
    (run_dir / "run_meta.json").write_text(json.dumps(meta))
    (run_dir / "run_status.json").write_text(json.dumps({"ok": True, "n_failed": 0, "drained": True, **status}))
    return run_dir
