"""Test capture orchestration without launching host services."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import ModuleType, SimpleNamespace

import pytest

from capture import job
from capture.ledger import Ledger, write_json
from capture.tasks import BCP, SUPPLEMENT, SWE, SupplementRequest, Task
from common.util import sha256_file


@pytest.fixture
def run() -> ModuleType:
    pytest.importorskip("minisweagent")
    from capture import run as runner

    return runner


def test_host_cleanup_when_capture_stages_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: ModuleType
) -> None:
    commands: list[tuple[str, ...]] = []
    owner = "a" * 32
    owner_filter = ("ps", "-aq", "--filter", f"label=cse585.capture={owner}")

    def docker(*args: str, check: bool = True) -> str:
        commands.append(args)
        return "owned-container" if args == owner_filter else ""

    def fail_stage(*_args: object) -> None:
        raise RuntimeError("stage failed")

    monkeypatch.setattr(run, "docker", docker)
    monkeypatch.setattr(run, "_compute_processes", lambda: "")
    monkeypatch.setattr(run, "reap_owned_processes", lambda _: None)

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
            profile={"host_label": "linux-4090", "vllm_port": 8000},
            inputs={"paths": {"index": str(tmp_path)}},
            images={"retrieval": "retrieval-image", BCP: "browsecomp-image"},
            tasks={SWE: [Task("task", "smoke", "swe-image")]},
            prompts={},
            configs={SWE: {}, BCP: {}},
            owner=owner,
            until="smoke",
        )

    assert commands[-4:] == [("image", "rm", "swe-image"), owner_filter, ("rm", "-f", "owned-container"), ("ps", "-q")]


def test_recovery_targets_only_recorded_owner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: ModuleType) -> None:
    owner = "1" * 32
    commands: list[tuple[str, ...]] = []

    def docker(*args: str) -> str:
        commands.append(args)
        return "owned-container" if args[0] == "ps" else ""

    monkeypatch.setattr(run, "docker", docker)
    monkeypatch.setattr(run, "reap_owned_processes", lambda token: commands.append(("vllm", token)))

    run._recover_services(tmp_path)
    assert not commands
    write_json(tmp_path / "services.json", {"owner": owner})
    run._recover_services(tmp_path)

    assert commands == [
        ("vllm", owner),
        ("ps", "-aq", "--filter", f"label=cse585.capture={owner}"),
        ("rm", "-f", "owned-container"),
    ]


def test_resume_before_manifest_rebuilds_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: ModuleType
) -> None:
    profile = {"capture_root": str(tmp_path), "host_label": "test"}
    recovered = []
    captured = []

    monkeypatch.setattr(run, "_load_profile", lambda _: profile)
    monkeypatch.setattr(run, "_recover_services", recovered.append)
    monkeypatch.setattr(run, "_host_preflight", lambda _: {})

    monkeypatch.setattr(run, "verify", lambda _: {"pins": {"seed": 17, "salt": "test"}, "paths": {}})
    monkeypatch.setattr(run, "image_ids", lambda _: {BCP: "bcp-image"})
    monkeypatch.setattr(run, "load_prompts", lambda *_: {SWE: {"swe-task": "prompt"}, BCP: {"bcp-task": "prompt"}})
    monkeypatch.setattr(run, "swe_image", lambda _: "swe-image")
    monkeypatch.setattr(run, "merged_config", lambda *_: {})

    monkeypatch.setattr(run, "build_manifest", lambda *_: {"identity": "test"})

    monkeypatch.setattr(
        run, "write_run_metadata", lambda directory, manifest, *_: write_json(directory / "manifest.json", manifest)
    )
    monkeypatch.setattr(run, "_capture_on_host", lambda ledger, *_: captured.append(ledger.root))
    monkeypatch.setattr(run, "finish", lambda *_: None)

    run.execute(tmp_path / "profile.yaml", tmp_path, True, "smoke", lambda _: None)
    assert recovered == [tmp_path]
    assert json.loads((tmp_path / "tasks" / f"{SWE}.json").read_text()) == [
        {"task_id": "swe-task", "stage": "smoke", "image": "swe-image"},
    ]
    assert captured == [tmp_path]
    assert (tmp_path / "manifest.json").is_file()


def test_image_probe_can_consume_the_remaining_stage_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: ModuleType
) -> None:
    clock = SimpleNamespace(now=0.0)

    def inspect_image(_image: str) -> bool:
        clock.now = 2.0
        return True

    monkeypatch.setattr(run, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(run, "swe_image_is_local", inspect_image)

    with Ledger(tmp_path) as ledger:
        complete = run._capture_block(
            ledger,
            benchmark=SWE,
            tasks=[Task("task", "pilot", "image")],
            prompts={"task": "prompt"},
            config={},
            profile={"concurrency": 1},
            api_base="api",
            owner="owner",
            deadline=1.0,
            service=None,
            stop_server=lambda: None,
        )

        assert not complete
        assert not ledger.path.exists()


def test_shared_outage_preserves_unused_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: ModuleType
) -> None:
    stop_server = Event()
    monkeypatch.setattr(run, "run_attempt", lambda *_, **_options: "infra_failed")
    monkeypatch.setattr(run, "_unavailable_service", lambda *_: "vLLM")
    tasks = [Task(name, "pilot", "image") for name in ("failed", "untouched")]

    with Ledger(tmp_path) as ledger:
        with pytest.raises(RuntimeError, match="vLLM is unavailable"):
            run._capture_block(
                ledger,
                benchmark=BCP,
                tasks=tasks,
                prompts={task.task_id: "prompt" for task in tasks},
                config={},
                profile={"concurrency": 1, "host_label": "test"},
                api_base="api",
                owner="owner",
                deadline=float("inf"),
                service="retrieval",
                stop_server=stop_server.set,
            )

        assert stop_server.is_set()
        (history,) = ledger.histories(BCP)
        assert len(history) == 1
        assert history[0]["termination"] == "infra_failed"


def test_interrupt_stops_server_before_waiting_for_blocked_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: ModuleType
) -> None:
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
                benchmark=BCP,
                tasks=[Task("task", "pilot", "image")],
                prompts={"task": "prompt"},
                config={},
                profile={"concurrency": 1, "host_label": "test"},
                api_base="api",
                owner="owner",
                deadline=float("inf"),
                service="retrieval",
                stop_server=stream_closed.set,
            )

        assert ledger.histories(BCP)[0][0]["termination"] == "interrupted"


def test_confirmed_retrieval_outage_closes_attempt_without_retrying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: ModuleType
) -> None:
    def failed_attempt(*_args: object, stopped: Event) -> str:
        stopped.set()
        raise run.RetrievalUnavailable("retrieval request timed out")

    monkeypatch.setattr(run, "run_attempt", failed_attempt)
    tasks = [Task(name, "pilot", "image") for name in ("failed", "untouched")]
    stop_server = Event()

    with Ledger(tmp_path) as ledger:
        with pytest.raises(RuntimeError, match="resume the run after host recovery"):
            run._capture_block(
                ledger,
                BCP,
                tasks,
                {"failed": "prompt"},
                {},
                {"concurrency": 1, "host_label": "test"},
                "api",
                "owner",
                float("inf"),
                "retrieval",
                stop_server.set,
            )

        (history,) = ledger.histories(BCP)
        assert [(row["task_id"], row["termination"]) for row in history] == [("failed", "infra_failed")]
    assert stop_server.is_set()


def test_handoff_is_rebuilt_if_accepted_file_was_replaced_before_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: ModuleType
) -> None:

    _group = (
        ("converted", f"{SWE}.jsonl"),
        ("converted", f"{SWE}.report.json"),
        ("accepted", f"{SWE}.jsonl"),
        ("coverage", f"{SWE}.json"),
        (f"coverage/{SWE}", "tool_output_tokens.png"),
        (f"coverage/{SWE}", "latencies_s.png"),
    )

    for folder, name in _group:
        path = tmp_path / folder / name

        path.parent.mkdir(parents=True, exist_ok=True)

        path.write_text("completed smoke output")

    candidate = tmp_path / "converted" / f"{SWE}.jsonl"

    accepted = tmp_path / "accepted" / f"{SWE}.jsonl"

    validation = tmp_path / "validation" / f"{SWE}.json"

    decision = {"benchmark": SWE, "stage": "smoke", "complete": True, "invalid": 0}

    rebuilt = []

    def write_report() -> None:
        write_json(validation, {"candidate_sha256": sha256_file(candidate), "accepted_sha256": sha256_file(accepted)})

    def summarize(_ledger: Ledger, benchmark: str, _profile: object, decision: dict) -> dict:
        rebuilt.append(benchmark)
        write_report()
        return decision

    write_report()
    monkeypatch.setattr(run, "_summarize", summarize)
    with Ledger(tmp_path) as ledger:
        run._refresh_handoff(ledger, {}, [decision])
        assert not rebuilt
        accepted.write_text("pilot output before its report")
        run._refresh_handoff(ledger, {}, [decision])

    assert rebuilt == [SWE]
    assert run._handoff_matches_report(tmp_path, SWE)


def test_missing_handoff_is_rebuilt_without_rerunning_completed_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: ModuleType
) -> None:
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
            profile={"stage_budget_s": {"smoke": 1, "pilot": 1}},
            inputs={"paths": {"code": str(tmp_path), "index": str(tmp_path)}},
            images={BCP: "sandbox-image", "retrieval": "retrieval-image"},
            tasks={SWE: [], BCP: []},
            prompts={SWE: {}, BCP: {}},
            configs={SWE: {}, BCP: {}},
            api_base="api",
            stop_server=lambda: None,
            owner="owner",
            until="pilot",
        )

    assert rebuilt == [(SWE, "pilot"), (BCP, "pilot")]
    assert [row["long_outputs"] for row in json.loads((tmp_path / "stages.json").read_text())[-2:]] == [2, 2]


def test_supplemental_resume_keeps_selection_without_reopening_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: ModuleType
) -> None:
    directory = tmp_path / "host" / "supplement"
    request = SupplementRequest("baseline", SWE, 2)
    tasks = [
        Task("used", None),
        Task("new2", SUPPLEMENT, "original-image:new2"),
        Task("new1", SUPPLEMENT),
        Task("later", None, "original-image:later"),
    ]

    selections = []
    image_requests = []
    captures = []

    def select(source: Path, benchmark: str, count: int, _inputs: dict, _ids: object) -> tuple:
        selections.append((source, benchmark, count))
        return tasks, {"excluded_task_ids": ["used"]}

    def image_for(task_id: str) -> str:
        image_requests.append(task_id)
        return f"image:{task_id}"

    def capture(ledger: Ledger, _profile: dict, _inputs: dict, _images: dict, tasks: dict, *args: object) -> None:
        captures.append(tasks)
        if attempt := ledger.start(SWE, "new2", SUPPLEMENT):
            write_json(ledger.attempt_path(attempt) / "result.json", {"termination": "submitted"})
            ledger.end(attempt, "submitted")

    monkeypatch.setattr(run, "_load_profile", lambda _: {"capture_root": str(tmp_path), "host_label": "host"})
    monkeypatch.setattr(run, "_recover_services", lambda _: None)
    monkeypatch.setattr(run, "_host_preflight", lambda _: {})

    monkeypatch.setattr(run, "verify", lambda _: {"pins": {"seed": 17}, "paths": {}, "sha256": {}})
    monkeypatch.setattr(run, "load_prompts", lambda *_: {SWE: {task.task_id: "prompt" for task in tasks}})
    monkeypatch.setattr(run, "supplemental_tasks", select)
    monkeypatch.setattr(run, "swe_image", image_for)
    monkeypatch.setattr(run, "merged_config", lambda *_: {})

    monkeypatch.setattr(
        run, "write_run_metadata", lambda path, manifest, *_: write_json(path / "manifest.json", manifest)
    )
    monkeypatch.setattr(run, "_capture_on_host", capture)
    monkeypatch.setattr(run, "finish", lambda *_: None)

    profile = tmp_path / "profile.yaml"
    write_json(profile, {})

    run.execute(profile, directory, False, SUPPLEMENT, lambda _: None, request)
    run.execute(profile, directory, True, SUPPLEMENT, lambda _: None, request)

    assert selections == [(directory.parent / "baseline", SWE, 2)]
    assert image_requests == ["new1"]
    expected = [replace(task, image="image:new1") if task.task_id == "new1" else task for task in tasks]
    assert captures == [{SWE: expected}, {SWE: expected}]

    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["supplement"] == {
        "source_run_id": "baseline",
        "benchmark": SWE,
        "task_count": 2,
        "excluded_task_ids": ["used"],
    }
    assert set(manifest["task_list_sha256"]) == {SWE}

    assert list((directory / "tasks").iterdir()) == [directory / "tasks" / f"{SWE}.json"]

    with pytest.raises(ValueError, match="changed since capture started"):
        run.execute(profile, directory, True, SUPPLEMENT, lambda _: None, replace(request, task_count=3))


@pytest.mark.parametrize("benchmark", [SWE, BCP])
def test_supplement_runs_requested_batch_without_regular_coverage_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: ModuleType, benchmark: str
) -> None:
    tasks = [Task(str(i), SUPPLEMENT, "image") for i in range(25)]
    blocks = []

    def capture(_ledger: Ledger, name: str, block: list[Task], *_args: object) -> bool:
        blocks.append((name, block))
        return True

    monkeypatch.setattr(run, "_capture_block", capture)
    monkeypatch.setattr(run, "_probe_model", lambda *_, **_options: None)
    monkeypatch.setattr(run, "retrieval", lambda *_: nullcontext())
    monkeypatch.setattr(run, "run_path", lambda _: {"QUERY_TEMPLATE": "{Question}"})
    monkeypatch.setattr(run, "_summarize", lambda *args: args[-1] | {"accepted_sessions": 1, "expand": True})

    monkeypatch.setattr(run, "_handoff_matches_report", lambda *_: True)

    with Ledger(tmp_path) as ledger:
        run._stages(
            ledger,
            profile={"stage_budget_s": {"expansion": 1}},
            inputs={"paths": {"code": str(tmp_path), "index": str(tmp_path)}},
            images={"retrieval": "retrieval-image"},
            tasks={benchmark: tasks},
            prompts={benchmark: {}},
            configs={benchmark: {}},
            api_base="api",
            stop_server=lambda: None,
            owner="owner",
            until=SUPPLEMENT,
        )

    assert blocks == [(benchmark, tasks)]


def test_supplement_cli_persists_request_and_resumes_with_same_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = tmp_path / "profile.yaml"
    write_json(profile, {"capture_root": str(tmp_path), "host_label": "host"})
    monkeypatch.setenv("CAPTURE_ROOT", str(tmp_path))
    run_dir = tmp_path / "host" / "extra"
    launches = []

    def execute(
        _profile: Path,
        path: Path,
        resume: bool,
        until: str,
        _progress: Callable[[str], None],
        request: SupplementRequest | None,
    ) -> None:
        assert path == run_dir
        launches.append((resume, until, request))

    monkeypatch.setattr(job, "process_identity", lambda pid: {"pid": pid})
    monkeypatch.setattr(job.os, "umask", lambda _: None)
    args = ["capture.job", "--profile", str(profile)]
    monkeypatch.setattr(
        sys,
        "argv",
        [*args, "--run-id", "extra", "--supplement-from", "baseline", "--benchmark", SWE, "--task-count", "20"],
    )

    job.cli(execute, tmp_path / "host.lock")
    monkeypatch.setattr(sys, "argv", [*args, "--resume", run_dir.name])
    job.cli(execute, tmp_path / "host.lock")

    request = SupplementRequest("baseline", SWE, 20)
    assert launches == [(False, SUPPLEMENT, request), (True, SUPPLEMENT, request)]
    assert job.snapshot(run_dir, 30)["status"] == "complete"

    monkeypatch.setattr(sys, "argv", [*args, "--resume", run_dir.name, "--until", "expansion"])
    with pytest.raises(SystemExit) as error:
        job.cli(execute, tmp_path / "host.lock")
    assert error.value.code == 1


def test_detached_worker_receives_supplemental_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    profile = tmp_path / "profile.yaml"
    write_json(profile, {"capture_root": str(tmp_path), "host_label": "host"})
    monkeypatch.setenv("CAPTURE_ROOT", str(tmp_path))
    worker = """
import sys
from dataclasses import asdict
from pathlib import Path

from capture import job
from capture.ledger import write_json

job.process_identity = lambda pid: {"pid": pid}

def capture(_profile, run_dir, resume, until, _progress, supplement):
    write_json(run_dir / "received.json", {"until": until, "supplement": asdict(supplement), "resume": resume})

job.cli(capture, Path(sys.argv.pop(1)))
"""
    command = [sys.executable, "-c", worker, str(tmp_path / "host.lock"), "--profile", str(profile)]

    subprocess.run(
        [
            *command,
            "--run-id",
            "extra",
            "--supplement-from",
            "baseline",
            "--benchmark",
            SWE,
            "--task-count",
            "20",
            "--detach",
        ],
        check=True,
        timeout=5,
    )

    subprocess.run([*command, "--watch", "extra", "--interval", "1"], check=True, timeout=5)

    receipt = tmp_path / "host" / "extra" / "received.json"
    assert json.loads(receipt.read_text()) == {
        "until": SUPPLEMENT,
        "supplement": {"source_run_id": "baseline", "benchmark": SWE, "task_count": 20},
        "resume": False,
    }
