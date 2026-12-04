"""Record the software and hardware a run used: package versions (checked
against deploy/versions.lock), driver, GPUs and the GPU topology.

Never imports torch or vllm (the GPUs are in Exclusive Process mode; a CUDA
context here would block vLLM). Versions come from package metadata and
hardware from nvidia-smi.

    python -m deploy.capture_env RUN_DIR
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

from common.config import VERSIONS_LOCK
from common.config import read_model_pin as read_model_pin
from common.util import git_commit

LOCK = VERSIONS_LOCK


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30).stdout
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def read_lock(path: Path = LOCK) -> dict[str, str]:
    pins = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line:
            name, version = line.split("==", 1)
            pins[name.strip()] = version.strip()
    return pins


def installed(name: str) -> str | None:
    if name == "python":
        return f"{sys.version_info.major}.{sys.version_info.minor}"
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def capture(run_dir: Path | None = None) -> dict[str, Any]:
    pins = read_lock()
    packages = {name: installed(name) for name in pins}
    mismatches = {n: {"pinned": v, "installed": packages[n]} for n, v in pins.items() if packages[n] != v}
    smi = _run(["nvidia-smi", "--query-gpu=index,name,uuid,pci.bus_id,memory.total,driver_version,compute_mode",
                "--format=csv,noheader"])
    gpus = []
    for line in (smi or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 7:
            gpus.append(dict(zip(["index", "name", "uuid", "bus_id", "memory", "driver", "compute_mode"], parts)))
    info: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "git_commit": git_commit(),
        "packages": packages,
        "version_mismatches": mismatches,
        "gpus": gpus,
    }
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "env.json").write_text(json.dumps(info, indent=2) + "\n")
        topo = _run(["nvidia-smi", "topo", "-m"])
        p2p = _run(["nvidia-smi", "topo", "-p2p", "r"])
        if topo or p2p:
            (run_dir / "topo.txt").write_text((topo or "") + "\n" + (p2p or ""))
    return info


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    run_dir = Path(args[0]) if args else None
    info = capture(run_dir)
    print(json.dumps(info, indent=2))
    if info["version_mismatches"]:
        print(f"WARNING: installed versions differ from {LOCK}: {info['version_mismatches']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
