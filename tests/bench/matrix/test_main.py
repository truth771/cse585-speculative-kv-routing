from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from bench.matrix import __main__ as matrix
from bench.matrix.__main__ import main
from common.config import REPO_ROOT
from tests.support.config import FIXTURES
from tests.support.experiments import experiment_spec
from tests.support.servers import free_port


@pytest.mark.tokenizer
@pytest.mark.usefixtures("needs_tokenizer")
def test_mock_smoke_runs_every_cell_then_reuses_them(tmp_path: Path) -> None:
    spec = experiment_spec(
        tmp_path,
        tiny={
            "policies": ["upstream_offload", "reactive"],
            "workloads": ["fixture"],
            "rates": {"smoke": 2.0},
            "seeds": [0],
            "thresholds": str(REPO_ROOT / "bench" / "functional_thresholds.yaml"),
            "overrides": [
                "replay.margin_tokens=0",
                "replay.latency_scale=0.05",
                f"deployments.pd.instances.P.port={free_port()}",
                f"deployments.pd.instances.D.port={free_port()}",
                f"proxy.port={free_port()}",
            ],
        },
    )

    spec["workloads"]["fixture"] = {"sessions": str(FIXTURES)}
    experiments = tmp_path / "experiments.yaml"
    experiments.write_text(yaml.safe_dump(spec))
    argv = ["--experiments", str(experiments), "--runs-root", str(tmp_path / "runs"), "run", "tiny", "--env", "mock"]

    assert main(argv) == 0
    status = json.loads((tmp_path / "runs" / "tiny" / "matrix_status.json").read_text())
    assert [s["ok"] for s in status] == [True, True] and not any(s["reuse"] for s in status)
    run_dir = tmp_path / "runs" / "tiny" / status[1]["run_id"]
    meta = json.loads((run_dir / "run_meta.json").read_text())
    assert meta["cell"]["policy"] == "reactive" and "thresholds" in meta["input_digests"]

    assert json.loads((run_dir / "isolation.json").read_text())["prepare"]["warmup_requests"] == 2

    assert main(argv) == 0
    status = json.loads((tmp_path / "runs" / "tiny" / "matrix_status.json").read_text())
    assert all(s["reuse"] for s in status)


@pytest.mark.parametrize("env", ["vastai", "vastai-2gpu"])
def test_vastai_matrix_uses_its_own_thresholds_and_pilot_rates(
    env: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(matrix, "REPO_ROOT", tmp_path)
    dryplan = Mock(return_value={})
    monkeypatch.setattr(matrix, "dryplan", dryplan)

    assert matrix.main(["dryplan", "core", "--env", env]) == 0
    spec, experiment, inputs = dryplan.call_args.args
    assert experiment == "core" and inputs == tmp_path / "runs" / env / "core" / "inputs"
    assert spec["thresholds"] == f"runs/{env}/model/thresholds.yaml"
    assert Path(spec["load_points_file"]) == tmp_path / "runs" / env / "load_points.yaml"
