"""Test capture finalization without launching host services."""

from __future__ import annotations

import json
import shutil
import subprocess
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from capture import artifact
from capture.ledger import Ledger, write_json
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
    monkeypatch.setattr(run, "_server", lambda *_: nullcontext(("http://127.0.0.1:8000/v1", lambda: None)))
    monkeypatch.setattr(run, "retrieval", lambda *_: nullcontext("retrieval"))
    monkeypatch.setattr(run, "_probe_model", lambda *_, **_options: None)
    monkeypatch.setattr(run, "_probe_sandbox", lambda *_: None)
    monkeypatch.setattr(run, "ensure_retrieval", lambda *_: None)
    monkeypatch.setattr(run, "swe_image_is_local", lambda _: False)
    monkeypatch.setattr(run, "prune_swe_image", lambda image: docker("image", "rm", image))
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

    artifact.finish(run_dir, "linux-4090", {"status": "interrupted", "until": "expansion"}, KeyboardInterrupt())

    status_path = run_dir / "status.json"
    published = json.loads((run_dir / "archive_status.json").read_text())
    assert json.loads(status_path.read_text())["status"] == "interrupted"
    assert published["status"] == "published"
    archive = tmp_path / published["archive"]
    assert subprocess.check_output(["tar", "-xOf", archive, "status.json"]) == status_path.read_bytes()
    sums = subprocess.check_output(["tar", "-xOf", archive, "SHA256SUMS"], text=True)
    assert sums == f"{sha256_file(status_path)}  status.json\n"


def test_image_probe_can_consume_the_remaining_stage_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("minisweagent")
    from capture import run

    clock = SimpleNamespace(now=0.0)

    def inspect_image(_image: str) -> bool:
        clock.now = 2.0
        return True

    monkeypatch.setattr(run, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(run, "swe_image_is_local", inspect_image)

    with Ledger(tmp_path) as ledger:
        complete = run._capture_block(
            ledger,
            SWE,
            [Task("task", "pilot", "image")],
            {"task": "prompt"},
            {},
            {"concurrency": 1},
            "api",
            "owner",
            1.0,
            None,
            lambda: None,
        )
        assert not complete
        assert not ledger.path.exists()


def test_shared_outage_preserves_unused_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("minisweagent")
    from capture import run

    stop_server = Event()
    monkeypatch.setattr(run, "run_attempt", lambda *_, **_options: "infra_failed")
    monkeypatch.setattr(run, "_unavailable_service", lambda *_: "vLLM")
    tasks = [Task(name, "pilot", "image") for name in ("failed", "untouched")]

    with Ledger(tmp_path) as ledger:
        with pytest.raises(RuntimeError, match="vLLM is unavailable"):
            run._capture_block(
                ledger,
                BCP,
                tasks,
                {task.task_id: "prompt" for task in tasks},
                {},
                {"concurrency": 1, "host_label": "test"},
                "api",
                "owner",
                float("inf"),
                "retrieval",
                stop_server.set,
            )
        assert stop_server.is_set()
        (history,) = ledger.histories(BCP)
        assert len(history) == 1
        assert history[0]["termination"] == "infra_failed"


def test_interrupt_stops_server_before_waiting_for_blocked_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("minisweagent")
    from capture import run

    started = Event()
    stream_closed = Event()

    def blocked_attempt(*_args: object, stopped: Event) -> str:
        started.set()
        assert stream_closed.wait(2)
        assert stopped.is_set()
        return "interrupted"

    def interrupt(*_args: object, **_kwargs: object) -> None:
        assert started.wait(2)
        raise KeyboardInterrupt

    monkeypatch.setattr(run, "run_attempt", blocked_attempt)
    monkeypatch.setattr(run, "wait", interrupt)

    with Ledger(tmp_path) as ledger:
        with pytest.raises(KeyboardInterrupt):
            run._capture_block(
                ledger,
                BCP,
                [Task("task", "pilot", "image")],
                {"task": "prompt"},
                {},
                {"concurrency": 1, "host_label": "test"},
                "api",
                "owner",
                float("inf"),
                "retrieval",
                stream_closed.set,
            )
        assert ledger.histories(BCP)[0][0]["termination"] == "interrupted"


def test_missing_handoff_is_rebuilt_without_rerunning_completed_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("minisweagent")
    from capture import run

    stages = [
        {"stage": stage, "benchmark": benchmark, "block": 0, "complete": True, "invalid": 0, "expand": True}
        for stage in ("smoke", "pilot")
        for benchmark in (SWE, BCP)
    ]
    write_json(tmp_path / "stages.json", stages)
    rebuilt = []

    def summarize(
        _ledger: Ledger, benchmark: str, _profile: dict[str, object], decision: dict[str, object]
    ) -> dict[str, object]:
        rebuilt.append((benchmark, decision["stage"]))
        return decision | {"replayable_sessions": 1, "long_outputs": 2}

    def unexpected_attempt(*_args: object) -> bool:
        pytest.fail("completed stages must not recapture attempts")

    monkeypatch.setattr(run, "_summarize", summarize)
    monkeypatch.setattr(run, "_capture_block", unexpected_attempt)
    monkeypatch.setattr(run, "_probe_model", lambda *_, **_options: None)
    monkeypatch.setattr(run, "_memory_probe", lambda *_: nullcontext())
    monkeypatch.setattr(run, "retrieval", lambda *_: nullcontext())
    monkeypatch.setattr(run, "run_path", lambda _: {"QUERY_TEMPLATE": "{Question}"})

    with Ledger(tmp_path) as ledger:
        run._stages(
            ledger,
            {"stage_budget_s": {"smoke": 1, "pilot": 1}},
            {"paths": {"code": str(tmp_path), "index": str(tmp_path)}},
            {BCP: "sandbox-image", "retrieval": "retrieval-image"},
            {SWE: [], BCP: []},
            {SWE: {}, BCP: {}},
            {SWE: {}, BCP: {}},
            "api",
            lambda: None,
            "owner",
            "pilot",
        )

    assert rebuilt == [(SWE, "pilot"), (BCP, "pilot")]
    assert [row["long_outputs"] for row in json.loads((tmp_path / "stages.json").read_text())[-2:]] == [2, 2]
