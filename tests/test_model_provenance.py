"""Verify the model report manifest records its inputs and outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from analysis.model import provenance
from common.util import sha256_file


def test_manifest_identifies_the_input_and_hashes_each_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trace = tmp_path / "trace.jsonl"
    trace.write_text("{}\n")
    report = tmp_path / "resumes.csv"
    report.write_text("cost_s\n0.1\n")
    destination = tmp_path / "gap_run.json"
    monkeypatch.setattr(provenance, "git_commit", lambda: "abc-dirty")

    provenance.write_manifest(
        destination,
        trace=trace,
        trace_sha256=sha256_file(trace),
        model_revision="model-revision",
        settings={"command": "gap", "params": "spec", "stage_mode": "recompute", "prediction_s": 0.1},
        reports=[report],
    )

    assert json.loads(destination.read_text()) == {
        "input": {"name": trace.name, "sha256": sha256_file(trace)},
        "model_revision": "model-revision",
        "code_revision": "abc-dirty",
        "settings": {"command": "gap", "params": "spec", "stage_mode": "recompute", "prediction_s": 0.1},
        "reports_sha256": {report.name: sha256_file(report)},
    }
