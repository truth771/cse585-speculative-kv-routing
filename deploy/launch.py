"""Start and stop the vLLM instances of a deployment (pd | single).

    python -m deploy.launch up --deployment pd --run-dir runs/debug [--foreground]
    python -m deploy.launch up --deployment pd --dry-run        # print commands only
    python -m deploy.launch down --run-dir runs/debug

Each instance's `gpu` indexes the GPUs visible to the launcher. Enumeration
uses `CUDA_VISIBLE_DEVICES` when set and otherwise falls back to `nvidia-smi`,
without creating a CUDA context.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import httpx

from common.config import (
    REPO_ROOT,
    deployment_instances,
    instance_host,
    instance_url,
    load_config,
    proxy_url,
    resolve_path,
)


@dataclass
class Launched:
    """Track a worker or proxy and its local process and log.

    Attributes:
        name: Instance name used in the process registry.
        url: HTTP base URL used for readiness checks.
        proc: Child process, or None when no process was started.
        log_path: Path to the instance's combined output.
    """

    name: str
    url: str
    proc: subprocess.Popen | None
    log_path: Path


def allocated_gpus() -> list[str]:
    """List the GPUs visible to the launcher without creating a CUDA context."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd:
        return [g.strip() for g in cvd.split(",") if g.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout
        return [str(i) for i, line in enumerate(out.splitlines()) if line.startswith("GPU")]
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []


def vllm_executable() -> list[str]:
    """Return the vLLM CLI command prefix for the current environment."""
    exe = shutil.which("vllm")
    return [exe] if exe else [sys.executable, "-m", "vllm.entrypoints.cli.main"]


def kv_transfer_config(cfg: dict[str, Any], kv_role: str) -> dict[str, Any]:
    """Build the transfer configuration for one worker role."""
    kt = cfg["vllm"]["kv_transfer"]
    return {
        "kv_connector": kt["kv_connector"],
        "kv_role": kv_role,
        "kv_load_failure_policy": kt.get("kv_load_failure_policy", "fail"),
        "kv_connector_extra_config": dict(kt.get("kv_connector_extra_config") or {}),
    }


def serve_command(
    cfg: dict[str, Any], name: str, inst: dict[str, Any], gpus: list[str]
) -> tuple[list[str], dict[str, str]]:
    """Build the worker command without allowing flags to override model identity."""
    model = cfg["model"]
    serve_args = cfg["vllm"].get("serve_args") or {}
    extra_args = [str(arg) for arg in cfg["vllm"].get("extra_args") or []]
    identity_flags = {"--model", "--revision", "--tokenizer", "--tokenizer-revision", "--served-model-name"}
    for arg in (*(f"--{key}" for key in serve_args), *extra_args):
        if arg.split("=", 1)[0].replace("_", "-") in identity_flags:
            raise ValueError(f"{arg} conflicts with the configured model identity")

    host = instance_host(cfg, inst)
    argv = vllm_executable() + [
        "serve",
        model["name"],
        "--revision",
        model["revision"],
        "--tokenizer-revision",
        model["revision"],
        "--host",
        host,
        "--port",
        str(inst["port"]),
        "--served-model-name",
        model["served_name"],
    ]
    for key, value in serve_args.items():
        if value is None:
            continue
        if value is True:
            argv.append(f"--{key}")
        elif value is False:
            argv.append(f"--no-{key}")
        else:
            argv += [f"--{key}", str(value)]
    argv += extra_args
    if inst.get("kv_role"):
        argv += ["--kv-transfer-config", json.dumps(kv_transfer_config(cfg, inst["kv_role"]), separators=(",", ":"))]

    env = {k: str(v) for k, v in (cfg["vllm"].get("env") or {}).items()}
    idx = int(inst["gpu"])
    if idx < 0:
        raise ValueError(f"instance {name} wants GPU index {idx}, which must be nonnegative")
    if gpus:
        if idx >= len(gpus):
            raise ValueError(f"instance {name} wants GPU index {idx} but the job has {len(gpus)} GPU(s): {gpus}")
        env["CUDA_VISIBLE_DEVICES"] = gpus[idx]
    else:
        env["CUDA_VISIBLE_DEVICES"] = str(idx)

    if inst.get("kv_role"):
        env["VLLM_NIXL_SIDE_CHANNEL_PORT"] = str(inst["side_channel_port"])
        env["VLLM_NIXL_SIDE_CHANNEL_HOST"] = host
    hf_home = cfg.get("paths", {}).get("hf_home")
    if hf_home:
        env["HF_HOME"] = os.path.expandvars(str(hf_home))
    return argv, env


def wait_healthy(launched: list[Launched], timeout_s: float = 1200.0) -> None:
    """Wait for every instance to become healthy or report its failure."""
    deadline = time.time() + timeout_s
    pending = {instance.name: instance for instance in launched}
    with httpx.Client(timeout=5.0) as http:
        while pending:
            for name, instance in list(pending.items()):
                if instance.proc is not None and instance.proc.poll() is not None:
                    tail = instance.log_path.read_text(errors="replace")[-4000:] if instance.log_path.exists() else ""
                    raise RuntimeError(
                        f"{name} exited with code {instance.proc.returncode} before becoming healthy:\n{tail}"
                    )
                try:
                    if http.get(f"{instance.url}/health").status_code == 200:
                        print(f"[launch] {name} healthy at {instance.url}", flush=True)
                        del pending[name]
                except httpx.HTTPError:
                    pass
            if pending and time.time() > deadline:
                raise TimeoutError(f"not healthy after {timeout_s:.0f}s: {sorted(pending)}")
            if pending:
                time.sleep(2.0)


def up(cfg: dict[str, Any], run_dir: Path, dry_run: bool = False) -> list[Launched]:
    """Prepare all worker commands, then launch and register them as a group."""
    gpus = allocated_gpus()
    logs = run_dir / "logs"
    commands = []
    for name, inst in deployment_instances(cfg).items():
        argv, env = serve_command(cfg, name, inst, gpus)
        commands.append((Launched(name, instance_url(cfg, inst), None, logs / f"{name}.log"), argv, env))

    launched: list[Launched] = []
    if not dry_run:
        logs.mkdir(parents=True, exist_ok=True)
    try:
        for worker, argv, env in commands:
            if dry_run:
                env_str = " ".join(f"{k}={v}" for k, v in sorted(env.items()))
                print(f"# {worker.name}\n{env_str} \\\n  " + " ".join(_quote(a) for a in argv) + "\n")
                launched.append(worker)
                continue
            with worker.log_path.open("ab") as log:
                worker.proc = subprocess.Popen(
                    argv, env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
                launched.append(worker)
            print(
                f"[launch] {worker.name}: pid {worker.proc.pid}, "
                f"GPU {env['CUDA_VISIBLE_DEVICES']}, log {worker.log_path}",
                flush=True,
            )
        if not dry_run:
            _write_pids(run_dir, {worker.name: worker.proc.pid for worker in launched if worker.proc is not None})
    except BaseException:
        stop(launched)
        raise
    return launched


def start_proxy(config_path: Path, run_dir: Path, run_id: str) -> Launched:
    """Start and register the proxy process for a run.

    Args:
        config_path: Saved configuration the proxy subprocess will read.
        run_dir: Directory for the proxy logs and process registry.
        run_id: Run identifier used in decision records.

    Returns:
        The registered process and its health-check URL.
    """
    cfg = load_config(config_path)
    url = proxy_url(cfg)
    pids = _read_pids(run_dir)

    log_path = run_dir / "logs" / "proxy.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        sys.executable,
        "-m",
        "proxy.server",
        "--config",
        str(config_path),
        "--log",
        str(run_dir / "proxy.jsonl"),
        "--run-id",
        run_id,
    ]
    with log_path.open("ab") as log:
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=REPO_ROOT)

    proxy = Launched("proxy", url, proc, log_path)
    try:
        print(f"[launch] proxy: pid {proc.pid}, {url}, log {log_path}", flush=True)
        pids["proxy"] = proc.pid
        _write_pids(run_dir, pids)
    except BaseException:
        stop([proxy])
        raise

    return proxy


def stop(launched: list[Launched], grace_s: float = 30.0) -> None:
    """Stop child process groups with a shared grace period before escalation."""
    for instance in launched:
        if instance.proc is not None and instance.proc.poll() is None:
            _signal_group(instance.proc.pid, signal.SIGTERM)
    deadline = time.time() + grace_s
    for instance in launched:
        if instance.proc is None:
            continue
        try:
            instance.proc.wait(timeout=max(0.1, deadline - time.time()))
        except subprocess.TimeoutExpired:
            _signal_group(instance.proc.pid, signal.SIGKILL)


def down(run_dir: Path, grace_s: float = 30.0) -> None:
    """Stop process groups recorded in the run directory and clear its registry."""
    pids = _read_pids(run_dir)
    for name, pid in pids.items():
        _signal_group(pid, signal.SIGTERM)
        print(f"[launch] SIGTERM {name} (pid {pid})")
    deadline = time.time() + grace_s
    while time.time() < deadline and any(_alive(p) for p in pids.values()):
        time.sleep(0.5)
    for name, pid in pids.items():
        if _alive(pid):
            _signal_group(pid, signal.SIGKILL)
            print(f"[launch] SIGKILL {name} (pid {pid})")
    (run_dir / "pids.json").unlink(missing_ok=True)


def reset_prefix_caches(cfg: dict[str, Any]) -> None:
    """Clear each reused worker's prefix cache before the next replay.

    The endpoint requires server development mode from the vLLM environment.
    """
    with httpx.Client(timeout=60.0) as http:
        for name, inst in deployment_instances(cfg).items():
            r = http.post(f"{instance_url(cfg, inst)}/reset_prefix_cache")
            if r.status_code != 200:
                raise RuntimeError(f"reset_prefix_cache on {name} failed: HTTP {r.status_code} {r.text[:200]}")


def _signal_group(pid: int, sig: int) -> None:
    try:
        os.killpg(os.getpgid(pid), sig)
    except (ProcessLookupError, PermissionError):
        pass


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def _read_pids(run_dir: Path) -> dict[str, int]:
    path = run_dir / "pids.json"
    if not path.exists():
        return {}

    pids = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(pids, dict) or any(type(pid) is not int or pid <= 0 for pid in pids.values()):
        raise ValueError(f"{path}: expected a mapping of instance names to positive process IDs")
    return pids


def _write_pids(run_dir: Path, pids: dict[str, int]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=run_dir, delete=False) as file:
            temporary = Path(file.name)
            file.write(json.dumps(pids, indent=2) + "\n")
        temporary.replace(run_dir / "pids.json")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _quote(arg: str) -> str:
    return f"'{arg}'" if any(c in arg for c in ' {}"$') else arg


def main(argv: list[str] | None = None) -> int:
    """Run the deployment launcher command."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    u = sub.add_parser("up")
    u.add_argument("--config", default=None)
    u.add_argument("--deployment", default=None)
    u.add_argument("--run-dir", default=None)
    u.add_argument("--dry-run", action="store_true")
    u.add_argument("--foreground", action="store_true", help="stay attached; Ctrl-C stops the instances")
    u.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")

    d = sub.add_parser("down")
    d.add_argument("--run-dir", required=True)
    args = p.parse_args(argv)

    if args.cmd == "down":
        down(Path(args.run_dir))
        return 0

    overrides = list(args.set) + ([f"deployment={args.deployment}"] if args.deployment else [])
    cfg = load_config(args.config, overrides)
    run_dir = (
        Path(args.run_dir) if args.run_dir else resolve_path(cfg["paths"]["runs_dir"]) / f"servers-{cfg['deployment']}"
    )  # type: ignore[operator]

    launched = up(cfg, run_dir, dry_run=args.dry_run)
    if args.dry_run:
        return 0
    try:
        wait_healthy(launched)
        print(f"[launch] all healthy; stop with: python -m deploy.launch down --run-dir {run_dir}", flush=True)
        if args.foreground:
            while all(instance.proc is None or instance.proc.poll() is None for instance in launched):
                time.sleep(2.0)
            print("[launch] an instance exited; stopping the rest", flush=True)
            stop(launched)
    except KeyboardInterrupt:
        stop(launched)
    except Exception:
        stop(launched)
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
