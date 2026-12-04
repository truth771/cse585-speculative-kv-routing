"""Record package versions, GPU properties, and topology for a run.

Compare package metadata against the deployment lock. Query hardware with
``nvidia-smi`` so recording does not create a CUDA context.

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
    """Read the package pins from the deployment lock."""
    pins = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line:
            name, version = line.split("==", 1)
            pins[name.strip()] = version.strip()
    return pins


def installed(name: str) -> str | None:
    """Return the installed version or None for an unavailable package."""
    if name == "python":
        return f"{sys.version_info.major}.{sys.version_info.minor}"
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def capture(run_dir: Path | None = None) -> dict[str, Any]:
    """Collect run provenance and optionally save it with the GPU topology."""
    pins = read_lock()
    packages = {name: installed(name) for name in pins}
    mismatches = {n: {"pinned": v, "installed": packages[n]} for n, v in pins.items() if packages[n] != v}

    smi = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,pci.bus_id,memory.total,driver_version,compute_mode",
            "--format=csv,noheader",
        ]
    )
    gpus = []
    for line in (smi or "").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 7:
            keys = ["index", "name", "uuid", "bus_id", "memory", "driver", "compute_mode"]
            gpus.append(dict(zip(keys, parts, strict=True)))

    info: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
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
    """Print run provenance and warn about any package pin mismatches."""
    args = argv if argv is not None else sys.argv[1:]
    run_dir = Path(args[0]) if args else None
    info = capture(run_dir)
    print(json.dumps(info, indent=2))
    if info["version_mismatches"]:
        print(f"WARNING: installed versions differ from {LOCK}: {info['version_mismatches']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
