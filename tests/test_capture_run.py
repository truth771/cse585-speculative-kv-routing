"""Test capture finalization without launching host services."""

from __future__ import annotations

import json
import shutil
import subprocess
from contextlib import nullcontext
from pathlib import Path

import pytest

from capture.ledger import Ledger
from capture.tasks import BCP, SWE, Task
from common.util import sha256_file


def test_host_cleanup_when_capture_stages_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("minisweagent")
    from capture import run

    commands: list[tuple[str, ...]] = []
    owner_filter = ("ps", "-q", "--filter", f"label=cse585.capture=linux-4090-{tmp_path.name}")

    def docker(*args: str, check: bool = True) -> str:
        commands.append(args)
        return "owned-container" if args == owner_filter else ""

    def fail_stage(*_args: object) -> None:
        raise RuntimeError("stage failed")

    monkeypatch.setattr(run, "docker", docker)
    monkeypatch.setattr(run, "_compute_processes", lambda: "")
    monkeypatch.setattr(run, "_server", lambda *_: nullcontext("http://127.0.0.1:8000/v1"))
    monkeypatch.setattr(run, "retrieval", lambda *_: nullcontext("retrieval"))
    monkeypatch.setattr(run, "_probe_model", lambda *_, **_options: None)
    monkeypatch.setattr(run, "_probe_sandbox", lambda *_: None)
    monkeypatch.setattr(run, "ensure_retrieval", lambda *_: None)
    monkeypatch.setattr(run, "_stages", fail_stage)

    with Ledger(tmp_path) as ledger, pytest.raises(RuntimeError, match="stage failed"):
        run._capture_on_host(
            ledger,
            {"host_label": "linux-4090", "vllm_port": 8000},
            {"paths": {"index": str(tmp_path)}},
            {"retrieval": "retrieval-image", BCP: "browsecomp-image"},
            {SWE: [Task("task", "smoke", "swe-image")]},
            {},
            {SWE: {}, BCP: {}},
            "smoke",
        )

    assert commands[-4:] == [("image", "rm", "swe-image"), owner_filter, ("rm", "-f", "owned-container"), ("ps", "-q")]


def test_archive_failure_is_distinct_from_capture_outcome(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("minisweagent")
    from capture import run

    def fail_archive(_run_dir: Path, _host_label: str) -> Path:
        raise OSError("zstd unavailable")

    monkeypatch.setattr(run, "_archive", fail_archive)
    with pytest.raises(OSError, match="zstd unavailable"):
        run._finish(tmp_path, "linux-4090", {"status": "complete", "until": "pilot"})

    assert json.loads((tmp_path / "status.json").read_text())["status"] == "complete"
    assert json.loads((tmp_path / "archive_status.json").read_text())["status"] == "failed"


@pytest.mark.skipif(shutil.which("zstd") is None, reason="archive creation needs zstd")
def test_interrupted_run_can_publish_diagnostics(tmp_path: Path) -> None:
    pytest.importorskip("minisweagent")
    from capture import run

    run_dir = tmp_path / "run"

    run._finish(run_dir, "linux-4090", {"status": "interrupted", "until": "expansion"}, KeyboardInterrupt())

    status_path = run_dir / "status.json"
    published = json.loads((run_dir / "archive_status.json").read_text())
    assert json.loads(status_path.read_text())["status"] == "interrupted"
    assert published["status"] == "published"
    archive = tmp_path / published["archive"]
    assert subprocess.check_output(["tar", "-xOf", archive, "status.json"]) == status_path.read_bytes()
    sums = subprocess.check_output(["tar", "-xOf", archive, "SHA256SUMS"], text=True)
    assert sums == f"{sha256_file(status_path)}  status.json\n"
