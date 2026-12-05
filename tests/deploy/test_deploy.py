"""Verify deployment configuration, launch commands, and dry-run validation."""

from __future__ import annotations

import asyncio
import json
import signal
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any
from unittest.mock import create_autospec

import pytest
import yaml

from analysis.metrics import prom_parse
from analysis.model.spec import load_spec
from common.config import REPO_ROOT, apply_overrides, load_config
from common.util import read_jsonl
from deploy import launch, run
from deploy.capture_env import capture, read_lock, read_model_pin
from deploy.run import main
from proxy.server import create_app
from replayer.replay import Replayer
from tests.support.config import FIXTURES, ConfigFactory
from tests.support.mock_vllm import MockFabric, MockState
from tests.support.mock_vllm import create_app as mock_worker
from tests.support.servers import ServerThread, free_port
from traces.schema import load_sessions, write_sessions


def _args_after(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_pd_serve_commands_map_gpus_ports_and_kv_roles() -> None:
    cfg = load_config(overrides=["deployment=pd"])
    insts = cfg["deployments"]["pd"]["instances"]
    gpus = ["3", "5"]  # GPUs visible to the launcher
    p_argv, p_env = launch.serve_command(cfg, "P", insts["P"], gpus)
    d_argv, d_env = launch.serve_command(cfg, "D", insts["D"], gpus)

    assert p_env["CUDA_VISIBLE_DEVICES"] == "3" and d_env["CUDA_VISIBLE_DEVICES"] == "5"
    assert (p_env["VLLM_NIXL_SIDE_CHANNEL_PORT"], d_env["VLLM_NIXL_SIDE_CHANNEL_PORT"]) == ("5600", "5601")

    name, revision = read_model_pin()
    for argv in (p_argv, d_argv):
        assert argv[argv.index("serve") + 1] == name
        assert _args_after(argv, "--revision") == _args_after(argv, "--tokenizer-revision") == revision
        assert "--max-model-len" not in argv

    p_kv = json.loads(_args_after(p_argv, "--kv-transfer-config"))
    d_kv = json.loads(_args_after(d_argv, "--kv-transfer-config"))
    assert (p_kv["kv_role"], d_kv["kv_role"]) == ("kv_producer", "kv_consumer")
    for kv in (p_kv, d_kv):
        assert kv["kv_connector"] == "NixlConnector"
        assert kv["kv_load_failure_policy"] == "fail"
        assert kv["kv_connector_extra_config"]["bidirectional_kv_xfer"] is True

    # Identical serving knobs on both instances.
    for flag in ("--max-num-batched-tokens", "--block-size", "--gpu-memory-utilization", "--generation-config"):
        assert _args_after(p_argv, flag) == _args_after(d_argv, flag)
    assert "--enable-prompt-tokens-details" in p_argv and "--enable-per-request-metrics" in d_argv


@pytest.mark.parametrize(("transport", "value"), [(None, "y"), ("cuda_ipc", "y"), ("tcp", "n")])
def test_read_transport_sets_cuda_ipc_reads_on_connector_workers(transport: str | None, value: str) -> None:
    overrides = ["deployment=pd"] + ([f"vllm.kv_transfer.read_transport={transport}"] if transport else [])
    cfg = load_config(overrides=overrides)
    for name, inst in cfg["deployments"]["pd"]["instances"].items():
        _, env = launch.serve_command(cfg, name, inst, ["0", "1"])
        assert env["UCX_CUDA_IPC_ENABLE_GET_ZCOPY"] == value


def test_unknown_read_transport_is_an_error() -> None:
    cfg = load_config(overrides=["deployment=pd", "vllm.kv_transfer.read_transport=rdma"])
    with pytest.raises(ValueError, match="read_transport"):
        launch.serve_command(cfg, "P", cfg["deployments"]["pd"]["instances"]["P"], ["0", "1"])


def test_single_server_has_no_connector() -> None:
    cfg = load_config(overrides=["deployment=single"])
    for name, inst in cfg["deployments"]["single"]["instances"].items():
        argv, env = launch.serve_command(cfg, name, inst, ["0", "1"])
        assert "--kv-transfer-config" not in argv
        assert "VLLM_NIXL_SIDE_CHANNEL_PORT" not in env


def test_gpu_index_beyond_allocation_is_an_error() -> None:
    cfg = load_config(overrides=["deployment=pd"])
    with pytest.raises(ValueError, match="GPU index 1"):
        launch.serve_command(cfg, "D", cfg["deployments"]["pd"]["instances"]["D"], ["0"])


@pytest.mark.parametrize(
    "override", ["vllm.extra_args=['--tokenizer-revision=other']", "vllm.serve_args.revision=other"]
)
def test_worker_args_cannot_override_the_model_identity(override: str) -> None:
    cfg = load_config(overrides=[override])
    with pytest.raises(ValueError, match="conflicts with the configured model identity"):
        launch.serve_command(cfg, "P", cfg["deployments"]["pd"]["instances"]["P"], ["0", "1"])


@pytest.mark.parametrize(("gpus", "index"), [(["0"], 1), (["0", "1"], -1), ([], -1)])
def test_invalid_second_worker_command_prevents_first_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gpus: list[str], index: int
) -> None:
    cfg = load_config(overrides=["deployment=pd", f"deployments.pd.instances.D.gpu={index}"])
    monkeypatch.setattr(launch, "allocated_gpus", lambda: gpus)
    monkeypatch.setattr(launch.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("worker must not start"))

    with pytest.raises(ValueError, match=f"GPU index {index}"):
        launch.up(cfg, tmp_path)

    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", ["spawn", "register"])
def test_worker_launch_rolls_back_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    cfg = load_config(overrides=["deployment=pd"])
    registry = tmp_path / "pids.json"
    registry.write_text('{"existing": 100}')
    spawned = []
    logs = []
    stopped = []

    def popen(argv, *, stdout, **kwargs):
        logs.append(stdout)
        if failure == "spawn" and spawned:
            raise OSError("second spawn failed")
        proc = SimpleNamespace(pid=1234 + len(spawned), poll=lambda: None, wait=lambda timeout: 0)
        spawned.append(proc)
        return proc

    def fail_registration(source: Path, destination: Path) -> None:
        assert json.loads(source.read_text()) == {"P": 1234, "D": 1235}
        assert destination == registry
        raise OSError("pid registration failed")

    monkeypatch.setattr(launch, "allocated_gpus", lambda: ["0", "1"])
    monkeypatch.setattr(launch.subprocess, "Popen", popen)
    monkeypatch.setattr(Path, "replace", fail_registration)
    monkeypatch.setattr(launch, "_signal_group", lambda pid, sig: stopped.append((pid, sig)))

    with pytest.raises(OSError, match="second spawn failed" if failure == "spawn" else "pid registration failed"):
        launch.up(cfg, tmp_path)

    assert len(spawned) == (1 if failure == "spawn" else 2)
    assert stopped == [(proc.pid, signal.SIGTERM) for proc in spawned]
    assert len(logs) == 2 and all(log.closed for log in logs)
    assert json.loads(registry.read_text()) == {"existing": 100}
    assert set(tmp_path.iterdir()) == {registry, tmp_path / "logs"}


def test_overrides_parse_yaml_scalars() -> None:
    cfg = apply_overrides(
        {"replay": {"rate": None}},
        ["replay.rate=0.25", "replay.mode=closed", "replay.ignore_eos=true", "proxy.load_log_s=2"],
    )
    assert cfg["replay"]["rate"] == 0.25 and cfg["replay"]["mode"] == "closed"
    assert cfg["replay"]["ignore_eos"] is True
    assert cfg["proxy"]["load_log_s"] == 2


def test_start_proxy_uses_run_config_and_decision_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(load_config(overrides=["proxy.port=8123", "proxy.policy=decode_inline"])))

    def popen(argv: list[str], **kwargs: Any) -> SimpleNamespace:
        assert argv[:3] == [sys.executable, "-m", "proxy.server"]
        assert _args_after(argv, "--config") == str(config_path)
        assert _args_after(argv, "--log") == str(tmp_path / "proxy.jsonl")
        assert _args_after(argv, "--run-id") == "test"
        assert Path(kwargs["stdout"].name) == tmp_path / "logs" / "proxy.log"
        return SimpleNamespace(pid=1234)

    monkeypatch.setattr(launch.subprocess, "Popen", popen)
    proxy = launch.start_proxy(config_path, tmp_path, "test")
    assert (proxy.name, proxy.url) == ("proxy", "http://127.0.0.1:8123")
    assert json.loads((tmp_path / "pids.json").read_text()) == {"proxy": 1234}


def test_proxy_is_stopped_if_pid_registration_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(load_config()))
    registry = tmp_path / "pids.json"
    registry.write_text('{"P": 100}')
    proc = SimpleNamespace(pid=1234)
    stopped: list[launch.Launched] = []

    def fail_registration(source: Path, destination: Path) -> None:
        assert json.loads(source.read_text()) == {"P": 100, "proxy": 1234}
        assert destination == registry
        raise OSError("pid registry unavailable")

    monkeypatch.setattr(launch.subprocess, "Popen", lambda *args, **kwargs: proc)
    monkeypatch.setattr(Path, "replace", fail_registration)
    monkeypatch.setattr(launch, "stop", stopped.extend)

    with pytest.raises(OSError, match="pid registry unavailable"):
        launch.start_proxy(config_path, tmp_path, "test")

    assert [proxy.proc for proxy in stopped] == [proc]
    assert json.loads(registry.read_text()) == {"P": 100}


def test_invalid_pid_registry_prevents_proxy_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(load_config()))
    (tmp_path / "pids.json").write_text("[]")
    monkeypatch.setattr(launch.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("proxy must not start"))

    with pytest.raises(ValueError, match="mapping of instance names to positive process IDs"):
        launch.start_proxy(config_path, tmp_path, "test")


@pytest.mark.parametrize(
    ("returncode", "marker_run_id", "error"),
    [
        (-signal.SIGKILL, "failed-drain", "proxy did not exit gracefully"),
        (-signal.SIGTERM, None, "proxy did not confirm drain"),
        (0, "another-run", "proxy did not confirm drain"),
    ],
)
def test_unconfirmed_proxy_does_not_snapshot_and_still_stops_workers(
    cfg_factory: ConfigFactory, monkeypatch: pytest.MonkeyPatch, returncode: int, marker_run_id: str | None, error: str
) -> None:
    cfg = cfg_factory("pd", {})
    workers = [launch.Launched("P", "http://worker", None, Path("worker.log"))]
    stops = []

    def start_proxy(config_path, run_dir, run_id):
        log_path = run_dir / "proxy.log"
        if marker_run_id is not None:
            (run_dir / "proxy.jsonl").write_text(f'{{"event":"proxy_drained","run_id":"{marker_run_id}"}}\n')
        proc = create_autospec(launch.subprocess.Popen, instance=True, returncode=returncode)
        return launch.Launched("proxy", "http://proxy", proc, log_path)

    async def replay(cfg, run_dir, run_id, planned, *, final_snapshot):
        assert not final_snapshot
        return {"n_failed": 0}

    monkeypatch.setattr(run, "load_config", lambda *args, **kwargs: cfg)
    monkeypatch.setattr(run, "build_plans", lambda opts: ([], _EMPTY_PLAN_REPORT))
    monkeypatch.setattr(run, "capture", lambda run_dir, env=None: {"version_mismatches": {}})
    monkeypatch.setattr(run.workers, "prepare_fresh", lambda *args, **kwargs: run.workers.IsolationCheck("prepare"))
    monkeypatch.setattr(run, "replay", replay)
    monkeypatch.setattr(run, "snapshot_metrics", lambda *args: pytest.fail("must not scrape after failed drain"))

    monkeypatch.setattr(launch, "up", lambda *args: workers)
    monkeypatch.setattr(launch, "start_proxy", start_proxy)
    monkeypatch.setattr(launch, "wait_healthy", lambda *args, **kwargs: None)
    monkeypatch.setattr(launch, "stop", lambda processes, **kwargs: stops.extend(p.name for p in processes))

    with pytest.raises(RuntimeError, match=error):
        main(["--run-id", "failed-drain"])

    assert stops == ["proxy", "P"]
    run_dir = Path(cfg["paths"]["runs_dir"]) / "failed-drain"
    assert not (run_dir / "analysis" / "summary.json").exists()
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["ok"] is False and error in status["error"]


_EMPTY_PLAN_REPORT = {
    "n_planned": 0,
    "n_truncated": 0,
    "n_dropped": 0,
    "sessions_file_sha256": "unused",
}


def test_final_metrics_include_a_warmup_drained_by_proxy_shutdown(
    cfg_factory: ConfigFactory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p_port, d_port = free_port(), free_port()
    cfg = cfg_factory("pd", {"P": p_port, "D": d_port}, "stage_always", metrics_poll_s=None)
    cfg["cost"]["thresholds_file"] = str(REPO_ROOT / "tests/fixtures/staging_thresholds.yaml")
    cfg["staging"]["mode"] = "recompute"

    cfg["vllm"]["launcher"] = "mock"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    run_dir = Path(cfg["paths"]["runs_dir"]) / "drain"

    arrived, release, proxy_stopping = Event(), Event(), Event()
    fabric = MockFabric()
    p_app = mock_worker(MockState("P", "producer", fabric=fabric))
    d_app = mock_worker(MockState("D", "consumer", fabric=fabric))

    @p_app.middleware("http")
    async def gate_warmup(request, call_next):
        if request.headers.get("x-request-id", "").startswith("stage-"):
            arrived.set()
            assert await asyncio.to_thread(release.wait, 20)
        return await call_next(request)

    async def send_warmup(rep, plans):
        prompt = list(range(32))
        meta = {
            "session_id": "s",
            "source": "browsecomp-plus",
            "turn_idx": 0,
            "prompt_len": len(prompt),
            "new_tokens": len(prompt),
            "request_kind": "initial",
        }
        result = await rep.client.generate(prompt, 8, meta, 0, None)

        event = {
            "session_id": "s",
            "turn_idx": 0,
            "prefix_len": len(prompt) + len(result.token_ids),
            "tool_calls": [{"kind": "tool", "name": "search"}],
        }
        http = rep.client.http
        (await http.post("/agentic/tool_call", json=event)).raise_for_status()
        assert await asyncio.to_thread(arrived.wait, 10)
        (await http.post("/agentic/session_end", json={"session_id": "s", "status": "ok"})).raise_for_status()
        return {"n_failed": 0}

    p_server, d_server = ServerThread(p_app, p_port), ServerThread(d_app, d_port)
    workers = [
        launch.Launched(server, thread.url, None, run_dir / "logs" / f"{server}.log")
        for server, thread in [("P", p_server), ("D", d_server)]
    ]
    stop = launch.stop
    snapshots_at_worker_stop = {}

    def stop_after_snapshot(processes, **kwargs):
        if processes is workers:
            for path in (run_dir / "metrics").glob("*.prom"):
                snapshots_at_worker_stop[path.stem] = prom_parse(path.read_text())["vllm:request_success_total"]
            p_server.server.should_exit = d_server.server.should_exit = True
        else:
            proxy_stopping.set()
            stop(processes, **kwargs)

    monkeypatch.setattr(run, "build_plans", lambda opts: ([], _EMPTY_PLAN_REPORT))
    monkeypatch.setattr(run, "capture", lambda run_dir, env=None: {"version_mismatches": {}})
    monkeypatch.setattr(Replayer, "run", send_warmup)
    monkeypatch.setattr(launch, "up", lambda *args: workers)
    monkeypatch.setattr(launch, "stop", stop_after_snapshot)

    with p_server, d_server, ThreadPoolExecutor(max_workers=1) as pool:
        finished = pool.submit(main, ["--config", str(config_path), "--run-id", "drain"])
        try:
            assert proxy_stopping.wait(10)
            assert arrived.is_set()
            assert not finished.done()
            assert not list((run_dir / "metrics").glob("*_after.prom"))
        finally:
            release.set()
        assert finished.result(timeout=15) == 0

    # Two fixed isolation warm-ups per worker precede the initial counters.
    assert snapshots_at_worker_stop == {"P_before": 2, "D_before": 2, "P_after": 4, "D_after": 3}
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["ok"] and status["drained"] and status["isolation"]["prepare"]["warmup_requests"] == 2
    [stage] = [row for row in read_jsonl(run_dir / "proxy.jsonl") if row["event"] == "staging"]
    assert stage["status"] == "ready" and stage["final_state"] == "ABANDONED"


def test_deployment_defaults_match_spec_model() -> None:
    cfg = load_config()
    spec, revision = load_spec()

    assert cfg["model"]["revision"] == revision
    assert cfg["model"]["max_model_len"] == spec.context_limit_tokens
    assert cfg["vllm"]["serve_args"]["max-num-batched-tokens"] == spec.budget_tokens
    assert cfg["vllm"]["serve_args"]["block-size"] == spec.block_tokens

    connector = cfg["vllm"]["kv_transfer"]["kv_connector_extra_config"]
    assert connector["kv_recompute_threshold"] == spec.recompute_threshold_tokens


def test_capture_env_never_needs_a_gpu(tmp_path: Path) -> None:
    info = capture(tmp_path)
    assert (tmp_path / "env.json").exists()
    assert set(info["packages"]) == set(read_lock())


@pytest.mark.tokenizer
@pytest.mark.usefixtures("needs_tokenizer")
def test_run_dry_run_rejects_a_missing_recorded_wait(tmp_path: Path) -> None:
    sessions = load_sessions(FIXTURES)
    sessions[1].turns[0].wait_s = None
    sessions_file = tmp_path / "missing-wait.jsonl"
    write_sessions(sessions_file, sessions)

    with pytest.raises(ValueError, match=r"fixture:parallel.*turn 0: missing recorded wait"):
        main(
            [
                "--deployment",
                "pd",
                "--policy",
                "upstream_offload",
                "--sessions",
                str(sessions_file),
                "--set",
                "replay.num_sessions=3",
                "--dry-run",
            ]
        )


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--deployment", "single"], "requires exactly one kv_producer and one kv_consumer"),
        (["--policy", "invalid"], "unknown policy"),
        (["--set", "proxy.policy=[]"], "Input should be a valid string"),
    ],
)
def test_dry_run_reports_proxy_config_errors(args: list[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--dry-run", *args])

    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_dry_run_checks_policy_resources_before_planning(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = tmp_path / "missing.yaml"
    with pytest.raises(SystemExit) as exc:
        main(["--dry-run", "--policy", "reactive", "--set", f"cost.thresholds_file={missing}"])
    assert exc.value.code == 2
    assert "reactive requires a thresholds file" in capsys.readouterr().err


@pytest.mark.parametrize(
    "policy", ["upstream_offload", "decode_inline", "reactive", "predictive", "stage_always", "oracle"]
)
def test_proxy_policies_use_pd(policy: str) -> None:
    thresholds = REPO_ROOT / "tests" / "fixtures" / "staging_thresholds.yaml"
    cfg = load_config(overrides=["deployment=pd", f"proxy.policy={policy}", f"cost.thresholds_file={thresholds}"])

    create_app(cfg)


def test_model_override_survives_saving_resolved_config(tmp_path: Path) -> None:
    cfg = load_config(overrides=["model.max_model_len=4096"])
    assert cfg["model"]["max_model_len"] == 4096 and cfg["model"]["name"] == read_model_pin()[0]
    # A run's saved config keeps the override when reloaded by the proxy.
    saved = tmp_path / "config.yaml"
    saved.write_text(yaml.safe_dump(cfg))
    assert load_config(saved)["model"]["max_model_len"] == 4096


@pytest.mark.parametrize("key", ["name", "revision"])
def test_model_identity_must_match_lock(key: str) -> None:
    with pytest.raises(ValueError, match=rf"model\.{key} must match"):
        load_config(overrides=[f"model.{key}=different"])


def test_model_pin_is_read_with_trailing_comment(tmp_path: Path) -> None:
    lock = tmp_path / "versions.lock"
    lock.write_text("vllm==0.34.0\nmodel: Qwen/Qwen3-1.7B@abc123  # pinned\n")
    assert read_model_pin(lock) == ("Qwen/Qwen3-1.7B", "abc123")


def test_model_pin_is_not_read_as_a_package(tmp_path: Path) -> None:
    lock = tmp_path / "versions.lock"
    lock.write_text("vllm==0.34.0\nmodel: Qwen/Qwen3-1.7B@abc123\n")
    assert read_lock(lock) == {"vllm": "0.34.0"}


def test_model_pin_without_revision_is_an_error(tmp_path: Path) -> None:
    lock = tmp_path / "versions.lock"
    lock.write_text("model: Qwen/Qwen3-1.7B\n")
    with pytest.raises(ValueError):
        read_model_pin(lock)


def test_repo_lock_pins_the_model() -> None:
    repo_id, revision = read_model_pin()
    assert repo_id == "Qwen/Qwen3-1.7B"
    assert len(revision) == 40
