"""Record package versions, hardware facts and effective vLLM settings for a run.

Package metadata is compared against the deployment lock. Hardware is queried
with ``nvidia-smi`` and the operating system, so recording never creates a
CUDA context. Effective serving settings come from worker startup logs, not
from the requested flags: block size, KV capacity, maximum model length,
prefix caching, extensible KV cache, ``max-num-batched-tokens`` and the UCX
transports NIXL selected (logged when ``UCX_PROTO_INFO=y``).

``capture`` writes ``env.json`` and ``topo.txt``. ``record_effective`` adds the
parsed worker settings to an existing ``env.json`` after workers have started.
``check_effective`` compares them with the resolved configuration.

    python -m deploy.capture_env RUN_DIR [--env NAME]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

from common.config import VERSIONS_LOCK, deployment_instances, instance_serve_args
from common.config import read_model_pin as read_model_pin
from common.util import git_commit

LOCK = VERSIONS_LOCK
REQUIRED_CONTEXT_TOKENS = 40960


def _run(cmd: list[str]) -> str | None:
    """Run.

    Args:
        cmd: Cmd.

    Returns:
        The computed result.
    """
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30).stdout
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def read_lock(path: Path = LOCK) -> dict[str, str]:
    """Read the package pins from the deployment lock.

    Args:
        path: Path.

    Returns:
        The computed result.
    """
    pins = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line:
            name, version = line.split("==", 1)
            pins[name.strip()] = version.strip()
    return pins


def installed(name: str) -> str | None:
    """Return the installed version or None for an unavailable package.

    Args:
        name: Name.

    Returns:
        The computed result.
    """
    if name == "python":
        return f"{sys.version_info.major}.{sys.version_info.minor}"

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _gpus() -> list[dict[str, str]]:
    """Handle the gpus.

    Returns:
        The computed result.
    """
    fields = [
        ("index", "index"),
        ("name", "name"),
        ("uuid", "uuid"),
        ("bus_id", "pci.bus_id"),
        ("memory", "memory.total"),
        ("driver", "driver_version"),
        ("compute_mode", "compute_mode"),
        ("pcie_gen", "pcie.link.gen.current"),
        ("pcie_width", "pcie.link.width.current"),
        ("pcie_gen_max", "pcie.link.gen.max"),
        ("pcie_width_max", "pcie.link.width.max"),
    ]

    smi = _run(["nvidia-smi", f"--query-gpu={','.join(q for _, q in fields)}", "--format=csv,noheader"])
    gpus = []
    for line in (smi or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == len(fields):
            gpus.append(dict(zip([key for key, _ in fields], parts, strict=True)))
    return gpus


def _cuda_driver_version() -> str | None:
    """Cuda driver version.

    Returns:
        The computed result.
    """
    header = _run(["nvidia-smi"]) or ""
    match = re.search(r"CUDA Version:\s*([\d.]+)", header)
    return match.group(1) if match else None


def _host_facts() -> dict[str, Any]:
    """Host facts.

    Returns:
        The computed result.
    """
    shm = shutil.disk_usage("/dev/shm") if Path("/dev/shm").exists() else None
    memory_bytes = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        match = re.search(r"MemTotal:\s+(\d+) kB", meminfo.read_text())
        memory_bytes = int(match.group(1)) * 1024 if match else None

    return {
        "vcpus": os.cpu_count(),
        "memory_bytes": memory_bytes,
        "dev_shm_bytes": shm.total if shm else None,
    }


def torch_cuda_version() -> str | None:
    """Return the CUDA version torch was built for, such as ``13.0``, without importing torch.

    Package metadata can omit the ``+cuXXX`` local version, so the value comes
    from ``torch/version.py``. Returns None when torch or the value is absent.

    Returns:
        The computed result.
    """
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.submodule_search_locations:
        return None
    path = Path(next(iter(spec.submodule_search_locations))) / "version.py"
    match = re.search(r"^cuda[^=]*=\s*'([\d.]+)'", path.read_text(), re.MULTILINE) if path.exists() else None
    return match.group(1) if match else None


def capture(run_dir: Path | None = None, env_name: str | None = None) -> dict[str, Any]:
    """Collect run provenance and optionally save it with the GPU topology.

    Args:
        run_dir: Directory for ``env.json`` and ``topo.txt``, or None to only return the record.
        env_name: Environment overlay used by the run, if any.

    Returns:
        Package versions and mismatches against the lock, GPU and host facts,
        and the cloud instance identifiers when present.
    """
    pins = read_lock()
    packages = {name: installed(name) for name in pins}
    mismatches = {n: {"pinned": v, "installed": packages[n]} for n, v in pins.items() if packages[n] != v}

    info: dict[str, Any] = {
        "env": env_name,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "runpod_pod_id": os.environ.get("RUNPOD_POD_ID"),
        "bench_image": os.environ.get("BENCH_IMAGE"),
        "git_commit": git_commit(),
    }

    info["packages"] = packages
    info["version_mismatches"] = mismatches

    info["nixl_variants"] = sorted(name for name in ("nixl-cu12", "nixl-cu13") if installed(name) is not None)

    info["torch_cuda"] = torch_cuda_version()

    info["cuda_driver_version"] = _cuda_driver_version()
    info["gpus"] = _gpus()
    info["host"] = _host_facts()
    if env_name in {"vastai", "vastai-2gpu"}:
        info["vastai_instance_id"] = os.environ.get("CONTAINER_ID") or None
        info["vastai_offer_id"] = os.environ.get("BENCH_VAST_OFFER_ID") or None
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)

        topo = _run(["nvidia-smi", "topo", "-m"])
        p2p = _run(["nvidia-smi", "topo", "-p2p", "r"])
        info["topology"] = {"topo_m": topo, "p2p_read": p2p}
        if topo or p2p:
            (run_dir / "topo.txt").write_text((topo or "") + "\n" + (p2p or ""))

        (run_dir / "env.json").write_text(json.dumps(info, indent=2) + "\n")

    return info


_ARG_PATTERNS = {
    "block_size": re.compile(r"'block_size': (\d+)"),
    "max_num_batched_tokens": re.compile(r"'max_num_batched_tokens': (\d+)"),
    "gpu_memory_utilization": re.compile(r"'gpu_memory_utilization': ([\d.]+)"),
    "enable_prefix_caching": re.compile(r"'enable_prefix_caching': (True|False)"),
    "enable_extensible_kv_cache": re.compile(r"'enable_extensible_kv_cache': (True|False)"),
}

_ENGINE_PATTERNS = {
    "max_model_len": re.compile(r"max_seq_len=(\d+)"),
    "enable_prefix_caching": re.compile(r"enable_prefix_caching=(True|False)"),
    "vllm_version": re.compile(r"Initializing a V1 LLM engine \(v([^)]+)\)"),
    "dtype": re.compile(r"dtype=torch\.(\w+)"),
}
_KV_CAPACITY = re.compile(r"GPU KV cache size: ([\d,]+) tokens")
_UCX_HEADER = re.compile(r"\|\s*(?:remote memory|active message|tagged|stream)[^|]*\|")

_UCX_ROW = re.compile(r"\|\s*[\d.]+(?:\.\.(?:inf|\d+))?\s*\|[^|]*\|\s*([a-z0-9_]+)/[^|\s]+\s*\|")


def _parse_value(text: str) -> bool | int | float:
    """Parse value.

    Args:
        text: Text.

    Returns:
        The computed result.
    """
    if text in ("True", "False"):
        return text == "True"
    return float(text) if "." in text else int(text)


def _ucx_transports(text: str) -> tuple[list[str], list[str]] | None:
    """Return sorted CUDA and all UCX transports, or none when no rows match.

    Args:
        text: Text.

    Returns:
        The computed result.
    """
    cuda_transports: set[str] = set()
    all_transports: set[str] = set()
    header = ""
    for line in text.splitlines():
        if _UCX_HEADER.search(line):
            header = line
        elif match := _UCX_ROW.search(line):
            all_transports.add(match.group(1))

            if "cuda" in header:
                cuda_transports.add(match.group(1))

    if not all_transports:
        return None
    return sorted(cuda_transports), sorted(all_transports)


def parse_worker_log(text: str) -> dict[str, Any]:
    """Extract effective serving settings from one vLLM worker log.

    Args:
        text: Combined stdout and stderr of a ``vllm serve`` process.

    Returns:
        Settings found in the log, with keys absent when not logged:
        ``block_size``, ``max_num_batched_tokens``, ``gpu_memory_utilization``,
        ``enable_prefix_caching``, ``enable_extensible_kv_cache``,
        ``max_model_len``, ``vllm_version``, ``dtype`` and ``kv_capacity_tokens``.
        ``ucx_transports`` lists the transports in UCX protocol tables that move
        CUDA memory, and ``ucx_all_transports`` lists every transport seen.
    """
    out: dict[str, Any] = {}
    args_line = next((line for line in text.splitlines() if "non-default args:" in line), "")
    for key, pattern in _ARG_PATTERNS.items():
        if match := pattern.search(args_line):
            out[key] = _parse_value(match.group(1))
    engine_line = next((line for line in text.splitlines() if "Initializing a V1 LLM engine" in line), "")

    for key, pattern in _ENGINE_PATTERNS.items():
        if key not in out and (match := pattern.search(engine_line)):
            out[key] = match.group(1) if key in ("vllm_version", "dtype") else _parse_value(match.group(1))
    if match := _KV_CAPACITY.search(text):
        out["kv_capacity_tokens"] = int(match.group(1).replace(",", ""))
    found = _ucx_transports(text)
    if found:
        out["ucx_transports"], out["ucx_all_transports"] = found

    return out


def effective_settings(run_dir: Path, names: list[str]) -> dict[str, dict[str, Any]]:
    """Parse ``logs/<name>.log`` for each named worker; missing logs give empty records.

    Args:
        run_dir: Run dir.
        names: Names.

    Returns:
        The computed result.
    """
    out = {}
    for name in names:
        path = run_dir / "logs" / f"{name}.log"
        out[name] = parse_worker_log(path.read_text(errors="replace")) if path.exists() else {}
    return out


def check_effective(cfg: dict[str, Any], effective: dict[str, dict[str, Any]]) -> list[str]:
    """Compare parsed worker settings with the resolved configuration.

    Args:
        cfg: Resolved configuration naming the active deployment.
        effective: Output of ``effective_settings`` for the deployment's workers.

    Returns:
        One message per mismatch or missing setting; empty when every worker
        matches the server settings and has at least 40,960 tokens of KV capacity.
    """
    problems = []
    for name, inst in deployment_instances(cfg).items():
        want = instance_serve_args(cfg, inst)
        got = effective.get(name) or {}

        expected = {
            "block_size": want.get("block-size"),
            "max_num_batched_tokens": want.get("max-num-batched-tokens"),
            "enable_prefix_caching": want.get("enable-prefix-caching"),
            "enable_extensible_kv_cache": want.get("enable-extensible-kv-cache"),
            "gpu_memory_utilization": want.get("gpu-memory-utilization"),
        }

        for key, value in expected.items():
            if value is None:
                continue
            if key not in got:
                problems.append(f"{name}: {key} not found in the startup log")

            elif got[key] != value:
                problems.append(f"{name}: {key} is {got[key]!r}, configured {value!r}")

        if got.get("max_model_len") != REQUIRED_CONTEXT_TOKENS:
            problems.append(f"{name}: max_model_len is {got.get('max_model_len')!r}, need {REQUIRED_CONTEXT_TOKENS}")

        capacity = got.get("kv_capacity_tokens")

        if capacity is None or capacity < REQUIRED_CONTEXT_TOKENS:
            problems.append(f"{name}: KV capacity {capacity!r} tokens is below {REQUIRED_CONTEXT_TOKENS}")

    return problems


def record_effective(run_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Add parsed worker settings and their check to ``env.json`` in ``run_dir``.

    Args:
        run_dir: Run dir.
        cfg: Cfg.

    Returns:
        The ``effective_vllm`` record: per-worker settings and ``problems``.
    """
    names = list(deployment_instances(cfg))
    effective = effective_settings(run_dir, names)
    record = {"workers": effective, "problems": check_effective(cfg, effective)}
    path = run_dir / "env.json"
    info = json.loads(path.read_text()) if path.exists() else {}
    info["effective_vllm"] = record
    path.write_text(json.dumps(info, indent=2) + "\n")
    return record


def main(argv: list[str] | None = None) -> int:
    """Print run provenance and warn about any package pin mismatches.

    Args:
        argv: Argv.

    Returns:
        The computed result.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", nargs="?", type=Path)
    parser.add_argument("--env", default=None, help="environment overlay name to record")
    args = parser.parse_args(argv)
    info = capture(args.run_dir, args.env)
    print(json.dumps(info, indent=2))

    if info["version_mismatches"]:
        print(f"WARNING: installed versions differ from {LOCK}: {info['version_mismatches']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
