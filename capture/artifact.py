"""Own capture manifests, terminal reports, and private archive publication.

The runner calls these operations under the host and run locks. Archive
publication replaces the previous archive only after packing succeeds.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import yaml

from capture.ledger import write_json
from capture.tasks import BENCHMARKS
from common.config import REPO_ROOT
from common.util import git_commit, sha256_file
from deploy.capture_env import capture as capture_environment


def build_manifest(
    run_dir: Path,
    profile_path: Path,
    inputs: dict[str, Any],
    images: dict[str, str],
    sampling: dict[str, float | int],
    template_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Fingerprint capture inputs and the implementation that consumes them."""
    paths = sorted(
        path
        for directory in ("capture", "traces", "replayer", "common", "deploy")
        for path in (REPO_ROOT / directory).rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and "fixtures" not in path.parts
        and path.name != "artifacts.yaml"
        and path.suffix != ".pyc"
    )
    code_hash = hashlib.sha256()
    for path in paths:
        code_hash.update(f"{path.relative_to(REPO_ROOT)} {sha256_file(path)}\n".encode())

    return {
        "run_id": run_dir.name,
        "host_label": run_dir.parent.name,
        "profile_sha256": sha256_file(profile_path),
        "code_sha256": code_hash.hexdigest(),
        "git_commit": git_commit() or os.environ.get("CAPTURE_GIT_COMMIT"),
        "pins": inputs["pins"],
        "input_sha256": inputs["sha256"],
        "images": images,
        "task_list_sha256": {name: sha256_file(run_dir / "tasks" / f"{name}.json") for name in BENCHMARKS},
        "sampling": sampling,
        "chat_template_kwargs": template_kwargs,
        "uv_lock_sha256": sha256_file(REPO_ROOT / "uv.lock"),
    }


def verify_resume(run_dir: Path, manifest: dict[str, Any]) -> None:
    """Reject an incompatible resume before the ledger or artifacts change."""
    if json.loads((run_dir / "manifest.json").read_text()) != manifest:
        raise ValueError("run pins, profile, source or images changed since capture started")


def write_run_metadata(run_dir: Path, manifest: dict[str, Any], configs: dict[str, Any], host: dict[str, Any]) -> None:
    """Record the verified identity, host environment, and run-wide configs."""
    write_json(run_dir / "manifest.json", manifest)
    write_json(run_dir / "env.json", capture_environment() | host | {"git_commit": manifest["git_commit"]})

    for benchmark, config in configs.items():
        target = run_dir / "configs" / f"{benchmark}.yaml"
        target.parent.mkdir(exist_ok=True)
        target.write_text(yaml.safe_dump(config, sort_keys=False))


def _archive(run_dir: Path, host_label: str) -> Path:
    sums = run_dir / "SHA256SUMS"
    files = sorted(
        path
        for path in run_dir.rglob("*")
        if path.is_file()
        and path != sums
        and path.name not in {"run.lock", "archive_status.json"}
        and not path.name.endswith(".tmp")
    )
    sums.write_text("".join(f"{sha256_file(path)}  {path.relative_to(run_dir)}\n" for path in files))

    archive = run_dir.parent / f"cse585-traces-{host_label}-{run_dir.name}.tar.zst"
    tmp = archive.with_suffix(".tmp")
    try:
        subprocess.run(
            ["tar", "--zstd", "-cf", str(tmp), "-C", str(run_dir), "-T", "-"],
            input="".join(f"{path.relative_to(run_dir)}\n" for path in [*files, sums]),
            text=True,
            check=True,
        )
        tmp.replace(archive)
    finally:
        tmp.unlink(missing_ok=True)

    return archive


def finish(run_dir: Path, host_label: str, outcome: dict[str, Any], capture_error: BaseException | None = None) -> None:
    """Persist the capture outcome and separately record archive publication."""
    write_json(run_dir / "status.json", outcome)
    path = run_dir / "archive_status.json"
    write_json(path, {"status": "packing"})

    try:
        archive = _archive(run_dir, host_label)
    except (OSError, subprocess.SubprocessError) as error:
        write_json(path, {"status": "failed", "error": str(error)})
        if capture_error is None:
            raise
        capture_error.add_note(f"Archive publication failed: {error}")
    else:
        write_json(path, {"status": "published", "archive": archive.name})
        print(archive, flush=True)
