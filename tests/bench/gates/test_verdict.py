"""Verify the gate verdict."""

from __future__ import annotations

import json
from pathlib import Path

from bench.gates import verdict


def test_verdict_file_records_checks_and_provenance(tmp_path: Path) -> None:
    check = verdict.Check("G1x", ok=False, criteria="c", values={"v": 1})

    path = verdict.write_verdict(
        "pd_correctness", verdict.overall([check]), {"checks": [check], "run_root": tmp_path}, tmp_path
    )

    record = json.loads(path.read_text())
    assert record["verdict"] == "fail" and record["checks"][0]["values"] == {"v": 1}
    assert "git_commit" in record and record["run_root"] == str(tmp_path)


def test_probe_checks_do_not_fail_the_gate() -> None:
    assert verdict.overall([verdict.Check("p_to_d", ok=True), verdict.Check("direct_d_probe", ok=None)]) == "pass"
