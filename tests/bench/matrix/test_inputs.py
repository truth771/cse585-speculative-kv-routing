from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from bench.matrix import inputs
from bench.matrix.__main__ import main
from common.util import sha256_file
from tests.support.config import FIXTURES
from tests.support.experiments import experiment_spec


@pytest.mark.tokenizer
@pytest.mark.usefixtures("needs_tokenizer")
def test_bundle_verifies_the_accepted_digest_and_binds_the_split(tmp_path: Path) -> None:
    from traces.schema import load_sessions, write_sessions

    accepted = tmp_path / "accepted.jsonl"
    sessions = load_sessions(FIXTURES)

    for i, s in enumerate(sessions):
        s.source = "swebench-verified"
        s.session_id = f"swe-{i}"

    write_sessions(accepted, sessions)
    validation = tmp_path / "validation.json"
    validation.write_text(json.dumps({"accepted_sha256": "0" * 64}))
    spec = experiment_spec(tmp_path)

    spec["workloads"]["swe"] = {"benchmark": "swebench-verified", "bundle": str(tmp_path / "bundle" / "swe")}
    experiments = tmp_path / "experiments.yaml"
    experiments.write_text(yaml.safe_dump(spec))
    argv = ["--experiments", str(experiments), "bundle", "swe", "--accepted", str(accepted)]

    with pytest.raises(SystemExit, match="does not match accepted_sha256"):
        main([*argv, "--validation", str(validation)])

    validation.write_text(json.dumps({"accepted_sha256": sha256_file(accepted)}))
    assert main([*argv, "--validation", str(validation)]) == 0
    workload = inputs.verify_bundle(tmp_path / "bundle" / "swe", spec["replay"])
    assert workload.history is not None and set(workload.digests) == {"sessions", "history", "split"}

    (tmp_path / "bundle" / "swe" / "eval.jsonl").write_text("")
    with pytest.raises(ValueError, match="eval_sha256"):
        inputs.verify_bundle(tmp_path / "bundle" / "swe", spec["replay"])
