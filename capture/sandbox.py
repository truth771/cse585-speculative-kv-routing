"""Build and inspect capture sandboxes and own the retrieval service lifecycle.

Commands assume the caller holds the host-wide agent-box lock. Only the
retrieval service receives a host mount, and its index is mounted read-only.
The two task environments use the stock Docker execution path.

Run ``python -m capture.sandbox build``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx

from capture.pins import input_root
from capture.tasks import BCP
from common.util import sha256_file

NETWORK = "cse585-bcp"
BCP_IMAGE = "cse585-bcp-sandbox"
RETRIEVAL_IMAGE = "cse585-bcp-retrieval"
RETRIEVAL = "cse585-bcp-retrieval"
SANDBOX_FILES = Path(__file__).with_suffix("")
_BUILD_LABEL = "cse585.capture.build-inputs"
_EGRESS_PROBE = """
import errno
import socket

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as conn:
    conn.settimeout(2)
    try:
        conn.connect(("1.1.1.1", 443))
    except OSError as error:
        if not isinstance(error, TimeoutError) and error.errno not in {
            errno.ENETUNREACH, errno.EHOSTUNREACH, errno.EACCES, errno.EPERM,
        }:
            raise
        print("denied")
    else:
        print("connected")
"""


def docker(*args: str, check: bool = True) -> str:
    """Run Docker and return stdout.

    Args:
        *args: Docker subcommand and arguments, passed without a shell.
        check: Raise on nonzero exit; false allows probes for absent resources.

    Raises:
        RuntimeError: If Docker exits nonzero and checking is enabled.
    """
    result = subprocess.run(["docker", *args], capture_output=True, text=True, check=False)
    if check and result.returncode:
        raise RuntimeError(f"docker {args[0]} failed ({result.returncode}): {result.stderr.strip()}")
    return result.stdout


def _image_receipts(inputs: dict[str, Any]) -> dict[str, str]:
    task_context = SANDBOX_FILES / "bcp"
    task_files = {
        name: sha256_file(task_context / name) for name in ("Dockerfile", "constraints.txt", "search", "get_document")
    }
    receipt_inputs = {
        BCP: task_files,
        "retrieval": {
            "Dockerfile": sha256_file(SANDBOX_FILES / "retrieval" / "Dockerfile"),
            "constraints.txt": task_files["constraints.txt"],
            "code": inputs["pins"]["browsecomp_code"],
            "tokenizer": inputs["pins"]["snippet_tokenizer"],
            "tokenizer_snapshot": Path(inputs["paths"]["snippet_tokenizer"]).name,
            "tokenizer_sha256": inputs["sha256"]["snippet_tokenizer"],
        },
    }
    return {
        name: hashlib.sha256(json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        for name, receipt in receipt_inputs.items()
    }


def build(inputs: dict[str, Any]) -> dict[str, str]:
    """Build images from pinned inputs and verify the internal network.

    Args:
        inputs: Verified capture input inventory.

    Returns:
        Immutable local IDs for the BrowseComp-Plus task and retrieval images.
    """
    receipts = _image_receipts(inputs)
    if not docker("network", "ls", "--filter", f"name=^{NETWORK}$", "--format", "{{.Name}}").strip():
        docker("network", "create", "--internal", NETWORK)
    net = json.loads(docker("network", "inspect", NETWORK))[0]
    if not net["Internal"] or net["Driver"] != "bridge" or net.get("Containers"):
        raise ValueError(f"{NETWORK} must be an idle internal bridge")

    subprocess.run(
        ["docker", "build", "-t", BCP_IMAGE, "--label", f"{_BUILD_LABEL}={receipts[BCP]}", str(SANDBOX_FILES / "bcp")],
        check=True,
    )
    paths = inputs["paths"]
    with tempfile.TemporaryDirectory() as directory:
        context = Path(directory)
        shutil.copy2(SANDBOX_FILES / "retrieval" / "Dockerfile", context)
        shutil.copy2(SANDBOX_FILES / "bcp" / "constraints.txt", context)
        shutil.copytree(Path(paths["code"]) / "searcher", context / "searcher")
        tokenizer = Path(paths["snippet_tokenizer"])
        dest = context / "tokenizer"
        shutil.copytree(tokenizer, dest / "snapshots" / tokenizer.name)
        (dest / "refs").mkdir()
        (dest / "refs" / "main").write_text(tokenizer.name)
        label = f"{_BUILD_LABEL}={receipts['retrieval']}"
        subprocess.run(
            ["docker", "build", "-t", RETRIEVAL_IMAGE, "--label", label, str(context)],
            check=True,
        )
    return image_ids(inputs)


def image_ids(inputs: dict[str, Any]) -> dict[str, str]:
    """Return immutable local image IDs after matching their labels to verified build inputs."""
    receipts = _image_receipts(inputs)
    ids = {}
    for name, tag in ((BCP, BCP_IMAGE), ("retrieval", RETRIEVAL_IMAGE)):
        image = json.loads(docker("image", "inspect", tag))[0]
        labels = image["Config"].get("Labels") or {}
        if labels.get(_BUILD_LABEL) != receipts[name]:
            raise ValueError(
                f"{tag} does not match the capture build inputs; rebuild with python -m capture.sandbox build"
            )
        ids[name] = image["Id"]
    return ids


def swe_image(task_id: str) -> str:
    """Resolve the stock SWE-bench image tag to a registry manifest digest."""
    name = f"swebench/sweb.eval.x86_64.{task_id.replace('__', '_1776_')}".lower()
    # The registry reports the same manifest digest when buildx is unavailable.
    token = httpx.get(
        "https://auth.docker.io/token",
        params={"service": "registry.docker.io", "scope": f"repository:{name}:pull"},
    )
    token.raise_for_status()
    manifest = httpx.head(
        f"https://registry-1.docker.io/v2/{name}/manifests/latest",
        headers={
            "Authorization": f"Bearer {token.json()['token']}",
            "Accept": (
                "application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, "
                "application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json"
            ),
        },
    )
    manifest.raise_for_status()
    return f"docker.io/{name}@{manifest.headers['Docker-Content-Digest']}"


def swe_image_is_local(image: str) -> bool:
    """Return whether the pinned SWE-bench image is available locally."""
    return bool(docker("image", "inspect", "--format", "{{.Id}}", image, check=False).strip())


def prune_swe_image(image: str) -> None:
    """Remove a task image if possible; the caller owns selection and serialization."""
    docker("image", "rm", image, check=False)


def run_args(profile: dict[str, Any], benchmark: str, owner: str) -> list[str]:
    """Return sandbox resource and network arguments for the requested benchmark."""
    return [
        "--rm",
        "--network",
        profile["networks"][benchmark],
        "--cpus",
        str(profile["sandbox_cpus"]),
        "--memory",
        f"{profile['sandbox_gib']}g",
        "--security-opt",
        "no-new-privileges",
        "--label",
        f"cse585.capture={owner}",
    ]


def assert_isolated(
    inspect: dict[str, Any],
    benchmark: str,
    profile: dict[str, Any],
    expected_env: list[str],
) -> None:
    """Check that the task sandbox matches the configured isolation constraints.

    Args:
        inspect: Docker inspection of the running task container.
        benchmark: Capture benchmark that determines the expected network.
        profile: Validated profile supplying network, CPU, and memory settings.
        expected_env: Environment entries from the pinned image.

    Raises:
        ValueError: If the container has host access or differs from its configured
            network, resource limits, or image environment.
    """
    host = inspect["HostConfig"]
    network = profile["networks"][benchmark]
    if (
        inspect["Mounts"]
        or host["Privileged"]
        or host.get("Devices")
        or host.get("DeviceRequests")
        or host.get("Binds")
        or host.get("PortBindings")
        or host["NetworkMode"] != network
        or set(inspect["NetworkSettings"]["Networks"]) != {network}
        or sorted(inspect["Config"]["Env"] or []) != sorted(expected_env)
        or "no-new-privileges" not in (host["SecurityOpt"] or [])
        or host["Memory"] != profile["sandbox_gib"] * 1024**3
        or host["NanoCpus"] != profile["sandbox_cpus"] * 10**9
    ):
        raise ValueError("sandbox inspection failed the capture isolation contract")


@contextmanager
def retrieval(
    profile: dict[str, Any],
    index: Path,
    image: str,
    owner: str,
) -> Iterator[str]:
    """Start the shared retrieval service and remove its container on exit."""
    network = json.loads(docker("network", "inspect", NETWORK))[0]
    if not network["Internal"] or network.get("Containers"):
        raise ValueError(f"{NETWORK} must be empty and internal before retrieval starts")
    # Hub snapshots contain links into the blob cache. Materialize them so
    # only the index itself needs to be visible inside the retrieval container.
    with tempfile.TemporaryDirectory(dir=index.parent.parent) as directory:
        mount = Path(directory)
        for file in index.iterdir():
            os.link(file.resolve(), mount / file.name)
        container = docker(
            "run",
            "-d",
            "--network",
            NETWORK,
            "--network-alias",
            "retrieval",
            "--cpus",
            str(profile["retrieval_cpus"]),
            "--memory",
            f"{profile['retrieval_gib']}g",
            "--security-opt",
            "no-new-privileges",
            "--label",
            f"cse585.capture={owner}",
            # Pyserini imports its unused OpenAI encoder while loading BM25.
            "--env",
            "OPENAI_API_KEY=unused",
            "--mount",
            f"type=bind,source={mount},target=/index/bm25,readonly",
            image,
        ).strip()
        try:
            yield container
        finally:
            docker("rm", "-f", container, check=False)


def ensure_retrieval(container: str, image: str, queries: list[str], owner: str, profile: dict[str, Any]) -> None:
    """Warm up retrieval, compare sandbox commands with direct MCP and check egress."""
    if not queries:
        raise ValueError("retrieval preflight needs at least one warm-up query")

    probe = docker("run", "-d", *run_args(profile, BCP, owner), image, "sleep", "600").strip()
    direct = """
import asyncio, sys
from fastmcp import Client
async def main():
    async with Client("http://127.0.0.1:8080/mcp") as client:
        for item in await client.call_tool(sys.argv[1], {sys.argv[2]: sys.argv[3]}):
            print(item.text)
asyncio.run(main())
"""
    try:
        deadline = time.monotonic() + 180
        while True:
            try:
                hit = docker("exec", probe, "search", queries[0])
                break
            except RuntimeError as error:
                if time.monotonic() >= deadline or not docker("ps", "-q", "--filter", f"id={container}").strip():
                    logs = subprocess.run(
                        ["docker", "logs", container],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        check=False,
                    ).stdout
                    raise RuntimeError(f"retrieval failed to start:\n{logs}\n{error}") from error
                time.sleep(2)
        if hit != docker("exec", container, "python", "-c", direct, "search", "query", queries[0]):
            raise ValueError("sandbox search differs from direct retrieval")
        docid = str(json.loads(hit)[0]["docid"])
        if docker("exec", probe, "get_document", docid) != docker(
            "exec",
            container,
            "python",
            "-c",
            direct,
            "get_document",
            "docid",
            docid,
        ):
            raise ValueError("sandbox get_document differs from direct retrieval")
        for query in queries[1:]:
            docker("exec", probe, "search", query)

        try:
            egress = docker("exec", probe, "python", "-c", _EGRESS_PROBE).strip()
        except RuntimeError as error:
            raise RuntimeError(f"could not verify BrowseComp-Plus egress: {error}") from error
        if egress == "connected":
            raise ValueError("BrowseComp-Plus sandbox has internet egress")
        if egress != "denied":
            raise RuntimeError(f"unexpected BrowseComp-Plus egress probe output: {egress!r}")
    finally:
        docker("rm", "-f", probe, check=False)


def main() -> None:
    """Build the retrieval service and isolated task image from verified inputs."""
    from capture.pins import verify

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build"])
    parser.parse_args()
    print(json.dumps(build(verify(input_root())), indent=2))


if __name__ == "__main__":
    main()
