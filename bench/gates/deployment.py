"""Start and stop the worker deployments that gates drive, and open clients to them.

Gates start workers only on an idle GPU and always stop them on exit.
"""

from __future__ import annotations

import subprocess
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from bench.client import WorkerClient
from common.config import deployment_instances, instance_url, load_config
from deploy import launch
from deploy.capture_env import capture, record_effective

BIDIRECTIONAL_KV_OVERRIDE = "vllm.kv_transfer.kv_connector_extra_config.bidirectional_kv_xfer=true"


def gpu_compute_processes() -> list[str] | None:
    """Return running GPU compute processes, or None when ``nvidia-smi`` is unavailable.

    Returns:
        The computed result.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,name,used_memory", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout

    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None

    return [line.strip() for line in out.splitlines() if line.strip()]


def require_idle_gpu() -> None:
    """Stop before launching workers when another task holds a GPU.

    Raises:
        RuntimeError: If ``nvidia-smi`` lists any compute process.
    """
    busy = gpu_compute_processes()
    if busy:
        raise RuntimeError(f"GPU is busy; not starting workers: {busy}")


def gate_config(env: str | None, deployment: str, overrides: list[str] | None = None) -> dict[str, Any]:
    """Resolve the configuration for one gate deployment.

    Args:
        env: Env.
        deployment: Deployment.
        overrides: Overrides.

    Returns:
        The computed result.
    """
    return load_config(overrides=[f"deployment={deployment}", *(overrides or [])], env=env)


@contextmanager
def workers(cfg: dict[str, Any], run_dir: Path, extra_env: dict[str, str] | None = None) -> Generator[None]:
    """Start the configured deployment, record its effective settings, and always stop it.

    Args:
        cfg: Cfg.
        run_dir: Run dir.
        extra_env: Extra env.

    Yields:
        The yielded value.
    """
    if cfg["vllm"].get("launcher") != "mock":
        require_idle_gpu()
    run_dir.mkdir(parents=True, exist_ok=True)
    capture(run_dir, cfg.get("env"))
    servers = launch.up(cfg, run_dir, extra_env=extra_env)

    try:
        launch.wait_healthy(servers)

        if cfg["vllm"].get("launcher") != "mock":
            record_effective(run_dir, cfg)
        yield

    finally:
        launch.stop(servers)

        (run_dir / "pids.json").unlink(missing_ok=True)


def clients(cfg: dict[str, Any]) -> dict[str, WorkerClient]:
    """Open a client for each configured instance, keyed by instance name.

    Args:
        cfg: Cfg.

    Returns:
        The computed result.
    """
    model = cfg["model"]["served_name"]
    return {name: WorkerClient(instance_url(cfg, inst), model) for name, inst in deployment_instances(cfg).items()}


async def close_clients(cs: dict[str, WorkerClient]) -> None:
    """Close every client opened by ``clients``.

    Args:
        cs: Cs.
    """
    for client in cs.values():
        await client.aclose()


def block_size(cfg: dict[str, Any]) -> int:
    """Return the configured worker block size.

    Args:
        cfg: Cfg.

    Returns:
        The computed result.
    """
    return int(cfg["vllm"]["serve_args"]["block-size"])
