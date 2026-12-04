"""Test capture orchestration without launching host services."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from types import ModuleType, SimpleNamespace

import pytest

from capture.ledger import Ledger, write_json
from capture.tasks import BCP, SWE, Task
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
    froze = []
    captured = []
    monkeypatch.setattr(run, "_load_profile", lambda _: profile)
    monkeypatch.setattr(run, "_recover_services", recovered.append)
    monkeypatch.setattr(run, "_host_preflight", lambda _: {})
    monkeypatch.setattr(run, "verify", lambda _: {"pins": {"seed": 17}, "paths": {}})
    monkeypatch.setattr(run, "image_ids", lambda _: {})
    monkeypatch.setattr(run, "load_prompts", lambda _: {})
    monkeypatch.setattr(run, "_freeze_tasks", lambda _dir, _prompts, _inputs, _images, resume: froze.append(resume))
    monkeypatch.setattr(run, "merged_config", lambda *_: {})
    monkeypatch.setattr(run, "build_manifest", lambda *_: {"identity": "test"})
    monkeypatch.setattr(
        run, "write_run_metadata", lambda directory, manifest, *_: write_json(directory / "manifest.json", manifest)
    )
    monkeypatch.setattr(run, "_capture_on_host", lambda ledger, *_: captured.append(ledger.root))
    monkeypatch.setattr(run, "finish", lambda *_: None)

    run.execute(tmp_path / "profile.yaml", tmp_path, True, "smoke", lambda _: None)
    assert recovered == [tmp_path]
    assert froze == [False]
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
                ledger, BCP, tasks, {"failed": "prompt"}, {}, {"concurrency": 1, "host_label": "test"},
                "api", "owner", float("inf"), "retrieval", stop_server.set,
            )
        (history,) = ledger.histories(BCP)
        assert [(row["task_id"], row["termination"]) for row in history] == [("failed", "infra_failed")]
    assert stop_server.is_set()


def test_handoff_is_rebuilt_if_accepted_file_was_replaced_before_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: ModuleType
) -> None:
    for folder, name in (
        ("converted", f"{SWE}.jsonl"),
        ("converted", f"{SWE}.report.json"),
        ("accepted", f"{SWE}.jsonl"),
        ("coverage", f"{SWE}.json"),
        (f"coverage/{SWE}", "tool_output_tokens.png"),
        (f"coverage/{SWE}", "latencies_s.png"),
    ):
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
