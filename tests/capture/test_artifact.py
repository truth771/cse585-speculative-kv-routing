"""Test local archive publication and its separate status record."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from capture import artifact
from common.util import sha256_file


def test_archive_failure_is_distinct_from_capture_outcome(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_archive(_run_dir: Path, _host_label: str) -> Path:
        raise OSError("zstd unavailable")

    monkeypatch.setattr(artifact, "_archive", fail_archive)
    with pytest.raises(OSError, match="zstd unavailable"):
        artifact.finish(tmp_path, "linux-4090", {"status": "complete", "until": "pilot"})

    assert json.loads((tmp_path / "status.json").read_text())["status"] == "complete"
    assert json.loads((tmp_path / "archive_status.json").read_text())["status"] == "failed"


@pytest.mark.skipif(shutil.which("zstd") is None, reason="archive creation needs zstd")
def test_interrupted_run_can_publish_diagnostics(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for name in ("job.json", "job.lock", "runner.log"):
        (run_dir / name).write_text("live-only state")
    staging = run_dir / "converted" / "abandoned.tmp"
    staging.mkdir(parents=True)
    (staging / "benchmark.jsonl").write_text("partial candidate\n")

    artifact.finish(run_dir, "linux-4090", {"status": "interrupted", "until": "expansion"}, KeyboardInterrupt())

    status_path = run_dir / "status.json"
    published = json.loads((run_dir / "archive_status.json").read_text())
    assert json.loads(status_path.read_text())["status"] == "interrupted"
    assert published["status"] == "published"

    archive = tmp_path / published["archive"]
    assert subprocess.check_output(["tar", "-xOf", archive, "status.json"]) == status_path.read_bytes()
    sums = subprocess.check_output(["tar", "-xOf", archive, "SHA256SUMS"], text=True)
    assert sums == f"{sha256_file(status_path)}  status.json\n"
    assert "abandoned.tmp" not in subprocess.check_output(["tar", "-tf", archive], text=True)
