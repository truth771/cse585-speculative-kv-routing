"""Tests for RunPod policy guardrails and in-pod watchdog scripts."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from common.config import REPO_ROOT
from deploy.runpod.guard import PodSpec, PolicyError, check_concurrency_limit, main, validate_and_build_payload

VALID_IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404@sha256:" + "a" * 64


def _valid_spec(**overrides: Any) -> PodSpec:
    defaults: dict[str, Any] = {
        "name": "bench-a100",
        "image": VALID_IMAGE,
        "network_volume_id": "vol_abc123",
    }
    defaults.update(overrides)
    return PodSpec(**defaults)


def test_validate_and_build_payload_injects_watchdog_and_volume() -> None:
    payload = validate_and_build_payload(_valid_spec(max_hours=2.5, idle_minutes=10, action="delete"))

    assert payload["cloudType"] == "SECURE"
    assert payload["gpu"] == {"id": "NVIDIA A100-SXM4-80GB", "count": 2}
    assert payload["startSsh"] is True
    assert payload["ports"] == ["22/tcp"]
    assert payload["mounts"] == {"network": [{"volumeId": "vol_abc123", "path": "/workspace"}]}

    assert payload["env"]["WATCHDOG_MAX_SECONDS"] == "9000"
    assert payload["env"]["WATCHDOG_IDLE_SECONDS"] == "600"
    assert payload["env"]["WATCHDOG_ACTION"] == "delete"
    assert payload["env"]["BENCH_IMAGE"] == VALID_IMAGE

    assert "sleep 9000; runpodctl pod delete $RUNPOD_POD_ID" in payload["cmd"][2]
    assert "exec /start.sh" in payload["cmd"][2]


def test_spec_without_network_volume_requests_no_mount() -> None:
    payload = validate_and_build_payload(_valid_spec(network_volume_id=None))

    assert "mounts" not in payload


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"name": "  "}, "name"),
        ({"image": "runpod/pytorch:latest"}, "@sha256:"),
        ({"image": "runpod/pytorch:1.0.2"}, "@sha256:"),
        ({"network_volume_id": ""}, "network_volume_id"),
        ({"volume_mount_path": "/data"}, "/workspace"),
        ({"gpu_id": "NVIDIA H100 80GB HBM3"}, "allowed GPUs"),
        ({"gpu_count": 4}, "gpu_count"),
        ({"cloud_type": "COMMUNITY"}, "SECURE"),
        ({"container_disk_gb": 500}, "container_disk_gb"),
        ({"max_hours": 0}, "max_hours"),
        ({"max_hours": 24.0}, "max_hours"),
        ({"idle_minutes": 120}, "idle_minutes"),
        ({"action": "reboot"}, "action"),
        ({"ports": ("8000/http",)}, "22/tcp"),
        ({"max_concurrent_pods": 5}, "max_concurrent_pods"),
    ],
)
def test_validate_rejects_policy_violations(overrides: dict[str, Any], match: str) -> None:
    with pytest.raises(PolicyError, match=match):
        validate_and_build_payload(_valid_spec(**overrides))


def test_cli_plan_prints_valid_json_without_api_key(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["plan", "--name", "bench-a100", "--image", VALID_IMAGE, "--network-volume-id", "vol_1"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["gpu"] == {"id": "NVIDIA A100-SXM4-80GB", "count": 2}


def test_cli_create_requires_yes_flag(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["create", "--name", "bench-a100", "--image", VALID_IMAGE, "--network-volume-id", "vol_1"])
    assert rc == 2
    assert "Refusing to create billable pod without --yes" in capsys.readouterr().err


class _FakeClient:
    calls: list[tuple[str, Any]] = []

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    def create_pod(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("create", payload))
        return {"id": "pod_created_1"}

    def list_pods(self) -> list[dict[str, Any]]:
        self.calls.append(("list", None))
        return [{"id": "pod_1", "status": "RUNNING"}]

    def stop_pod(self, pod_id: str) -> dict[str, Any]:
        self.calls.append(("stop", pod_id))
        return {"id": pod_id, "action": "stop"}

    def delete_pod(self, pod_id: str) -> dict[str, Any]:
        self.calls.append(("delete", pod_id))
        return {"id": pod_id, "action": "delete"}


def test_cli_create_status_stop_terminate(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _FakeClient.calls = []
    monkeypatch.setenv("RUNPOD_API_KEY", "rpa_test_key")

    assert (
        main(
            [
                "create",
                "--yes",
                "--max-pods",
                "2",
                "--name",
                "bench-a100",
                "--image",
                VALID_IMAGE,
                "--network-volume-id",
                "vol_1",
            ],
            client_factory=_FakeClient,  # type: ignore[arg-type]
        )
        == 0
    )

    assert json.loads(capsys.readouterr().out) == {"id": "pod_created_1"}

    assert main(["status"], client_factory=_FakeClient) == 0  # type: ignore[arg-type]
    assert json.loads(capsys.readouterr().out) == [{"id": "pod_1", "status": "RUNNING"}]

    assert main(["stop", "pod_1"], client_factory=_FakeClient) == 0  # type: ignore[arg-type]
    assert json.loads(capsys.readouterr().out) == {"id": "pod_1", "action": "stop"}

    assert main(["terminate", "pod_1"], client_factory=_FakeClient) == 0  # type: ignore[arg-type]
    assert json.loads(capsys.readouterr().out) == {"id": "pod_1", "action": "delete"}

    assert [c[0] for c in _FakeClient.calls] == ["list", "create", "list", "stop", "delete"]


def test_concurrency_limit_blocks_past_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    pods = [
        {"id": "p1", "status": "RUNNING"},
        {"id": "p2", "status": "EXITED"},
        {"id": "p3", "status": "TERMINATED"},
    ]
    # Default max_pods=1 blocks a second active pod while ignoring EXITED/TERMINATED.
    monkeypatch.setenv("RUNPOD_API_KEY", "rpa_test_key")

    class _OneActiveClient(_FakeClient):
        def list_pods(self) -> list[dict[str, Any]]:
            return pods

    with pytest.raises(PolicyError, match="1/1 active pods"):
        main(
            ["create", "--yes", "--name", "bench-a100", "--image", VALID_IMAGE, "--network-volume-id", "vol_1"],
            client_factory=_OneActiveClient,  # type: ignore[arg-type]
        )

    # Explicit --max-pods 4 allows up to 4 active pods for parallel matrix runs.
    check_concurrency_limit(pods, max_pods=4)
    full_pods = [{"id": f"p{i}", "status": "RUNNING"} for i in range(4)]
    with pytest.raises(PolicyError, match="4/4 active pods"):
        check_concurrency_limit(full_pods, max_pods=4)


def test_watchdog_dry_run_triggers_on_hard_ttl(tmp_path: Path) -> None:
    script = REPO_ROOT / "deploy" / "runpod" / "watchdog.sh"
    pid_file = tmp_path / "wd.pid"
    lease_file = tmp_path / "lease"
    # Active lease won't stop hard TTL.
    lease_file.write_text(str(int(time.time()) + 3600))

    env = os.environ.copy()

    env.update(
        {
            "WATCHDOG_MAX_SECONDS": "1",
            "WATCHDOG_IDLE_SECONDS": "60",
            "WATCHDOG_POLL_SECONDS": "1",
            "WATCHDOG_DRY_RUN": "1",
            "WATCHDOG_PID_FILE": str(pid_file),
            "WATCHDOG_LEASE_FILE": str(lease_file),
            "RUNPOD_POD_ID": "pod_test_ttl",
        }
    )

    proc = subprocess.run(["bash", str(script)], env=env, timeout=10, check=False)
    assert proc.returncode == 0
    assert pid_file.exists()


def test_run_guarded_preserves_exit_code_and_cleans_lease(tmp_path: Path) -> None:
    script = REPO_ROOT / "deploy" / "runpod" / "run_guarded.sh"
    lease_file = tmp_path / "lease"
    env = os.environ.copy()

    env.update(
        {
            "WATCHDOG_LEASE_FILE": str(lease_file),
            "WATCHDOG_DRY_RUN": "1",
            "RUNPOD_POD_ID": "pod_test_run",
        }
    )

    ok = subprocess.run(
        ["bash", str(script), "--stop-on-exit", "--", "bash", "-c", f"test -f {lease_file}"],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )

    assert ok.returncode == 0
    assert "dry-run: would runpodctl pod stop pod_test_run" in ok.stdout
    assert not lease_file.exists()

    fail = subprocess.run(
        ["bash", str(script), "--stop-on-exit", "--", "bash", "-c", "exit 7"],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )

    assert fail.returncode == 7
