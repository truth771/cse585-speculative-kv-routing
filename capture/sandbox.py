"""Manage capture sandbox images, isolation checks, and the retrieval service.

The caller holds the host-wide agent-box lock. Task containers use the stock
Docker execution path without host mounts. BrowseComp-Plus tasks use the
internal Docker network to reach retrieval, whose only host mount is the
read-only index. Build labels tie local image IDs to their verified inputs.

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
from collections.abc import Generator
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
SANDBOX_FILES = Path(__file__).with_suffix("")
_BUILD_LABEL = "cse585.capture.build-inputs"

_DIRECT_RETRIEVAL_PROBE = """
import asyncio, sys
from fastmcp import Client
async def main():
    async with Client("http://127.0.0.1:8080/mcp") as client:
        for item in await client.call_tool(sys.argv[1], {sys.argv[2]: sys.argv[3]}):
            print(item.text)
asyncio.run(main())
"""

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


class RetrievalUnavailable(RuntimeError):
    """A known-good request to the shared retrieval service failed."""


def docker(*args: str, check: bool = True, timeout: float | None = None) -> str:
    """Run Docker and return stdout.

    Args:
        *args: Docker subcommand and arguments, passed without a shell.
        check: Whether to raise on nonzero exit; False allows probes for absent resources.
        timeout: Maximum seconds to wait, or None to wait for Docker.

    Returns:
        Docker stdout as emitted, including any trailing newline.

    Raises:
        RuntimeError: If Docker exits nonzero and checking is enabled.
    """
    result = subprocess.run(["docker", *args], capture_output=True, text=True, check=False, timeout=timeout)
    if check and result.returncode:
        raise RuntimeError(f"docker {args[0]} failed ({result.returncode}): {result.stderr.strip()}")
    return result.stdout


def check_retrieval(container: str) -> None:
    """Require the shared service to answer a known-good search within ten seconds.

    Args:
        container: Container.

    Raises:
        RetrievalUnavailable: Raised when this operation fails.
    """
    try:
        docker(
            "exec", container, "python", "-c", _DIRECT_RETRIEVAL_PROBE, "search", "query", "world history", timeout=10
        )

    except (RuntimeError, subprocess.TimeoutExpired) as error:
        raise RetrievalUnavailable(f"BrowseComp-Plus retrieval is unavailable: {error}") from error


def _image_receipts(inputs: dict[str, Any]) -> dict[str, str]:
    """Image receipts.

    Args:
        inputs: Inputs.

    Returns:
        The computed result.
    """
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

    Raises:
        ValueError: If the network is not an idle internal bridge or an image does not match the verified
            inputs after build.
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
        # Recreate the local Hub cache layout for offline tokenizer lookup.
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
    """Return immutable local image IDs whose build labels match the inputs.

    Args:
        inputs: Verified capture input inventory.

    Returns:
        Image IDs keyed by BrowseComp-Plus benchmark and ``retrieval``.

    Raises:
        ValueError: If either image label is missing or does not match the inputs.
    """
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
    """Resolve the stock SWE-bench image without pulling it.

    Args:
        task_id: Validated SWE-bench task identifier.

    Returns:
        Docker Hub image reference with the registry's manifest digest.
    """
    name = f"swebench/sweb.eval.x86_64.{task_id.replace('__', '_1776_')}".lower()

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
    """Check whether the pinned SWE-bench image is available locally.

    Args:
        image: Exact image reference from the frozen task list.

    Returns:
        Whether Docker reports a local image ID for the reference.
    """
    return bool(docker("image", "inspect", "--format", "{{.Id}}", image, check=False).strip())


def prune_swe_image(image: str) -> None:
    """Attempt to remove a task image, ignoring a nonzero Docker exit.

    Args:
        image: Exact image reference the caller has selected for removal after use.
    """
    docker("image", "rm", image, check=False)


def run_args(profile: dict[str, Any], benchmark: str, owner: str) -> list[str]:
    """Return Docker arguments for a task sandbox.

    Args:
        profile: Validated profile supplying network, CPU, and memory settings.
        benchmark: Capture benchmark that determines the network.
        owner: Run label used to identify containers for cleanup.

    Returns:
        Arguments for network, resource limits, cleanup, and privilege settings.
    """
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
        ValueError: If the container has host access or differs from its configured network, resource
            limits, or image environment.
    """
    host = inspect["HostConfig"]

    network = profile["networks"][benchmark]

    mounts_open = (
        inspect["Mounts"]
        or host["Privileged"]
        or host.get("Devices")
        or host.get("DeviceRequests")
        or host.get("Binds")
        or host.get("PortBindings")
    )

    network_open = host["NetworkMode"] != network or set(inspect["NetworkSettings"]["Networks"]) != {network}
    env_open = sorted(inspect["Config"]["Env"] or []) != sorted(expected_env)
    limits_open = "no-new-privileges" not in (host["SecurityOpt"] or [])
    limits_open = limits_open or host["Memory"] != profile["sandbox_gib"] * 1024**3
    limits_open = limits_open or host["NanoCpus"] != profile["sandbox_cpus"] * 10**9

    if mounts_open or network_open or env_open or limits_open:
        raise ValueError("sandbox inspection failed the capture isolation contract")


@contextmanager
def retrieval(
    profile: dict[str, Any],
    index: Path,
    image: str,
    owner: str,
) -> Generator[str, None, None]:
    """Start the shared retrieval service and remove its container on exit.

    Args:
        profile: Validated profile supplying retrieval CPU and memory limits.
        index: Verified pinned BM25 directory.
        image: Verified immutable retrieval image ID.
        owner: Run label used to identify containers for cleanup.

    Yields:
        The container ID before readiness checks.

    Raises:
        ValueError: If the internal network is misconfigured or in use.
    """
    network = json.loads(docker("network", "inspect", NETWORK))[0]
    if not network["Internal"] or network.get("Containers"):
        raise ValueError(f"{NETWORK} must be empty and internal before retrieval starts")
    # Hub snapshots contain links into the blob cache. Materialize them so
    # only the index itself needs to be visible inside the retrieval container.
    with tempfile.TemporaryDirectory(dir=index.parent.parent) as directory:
        mount = Path(directory)

        for file in index.iterdir():
            os.link(file.resolve(), mount / file.name)
        # Pyserini imports its unused OpenAI encoder while loading BM25.

        launch = [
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
        ]

        launch += [
            "--security-opt",
            "no-new-privileges",
            "--label",
            f"cse585.capture={owner}",
            "--env",
            "OPENAI_API_KEY=unused",
            "--mount",
            f"type=bind,source={mount},target=/index/bm25,readonly",
            image,
        ]

        container = docker(*launch).strip()

        try:
            yield container

        finally:
            docker("rm", "-f", container, check=False)


def _probe_retrieval(container: str, probe: str, queries: list[str]) -> None:
    """Wait for search to work from the task network and compare both MCP tools.

    Args:
        container: Container.
        probe: Probe.
        queries: Queries.

    Raises:
        RuntimeError: Raised when this operation fails.
        ValueError: Raised when this operation fails.
    """
    first_query = queries[0]
    deadline = time.monotonic() + 180

    while True:
        try:
            hit = docker("exec", probe, "search", first_query)

            break

        except RuntimeError as error:
            expired = time.monotonic() >= deadline

            if expired or not docker("ps", "-q", "--filter", f"id={container}").strip():
                log_cmd = ["docker", "logs", container]
                completed = subprocess.run(
                    log_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False
                )
                raise RuntimeError(f"retrieval failed to start:\n{completed.stdout}\n{error}") from error
            time.sleep(2)

    direct = ("exec", container, "python", "-c", _DIRECT_RETRIEVAL_PROBE)
    if hit != docker(*direct, "search", "query", first_query):
        raise ValueError("sandbox search differs from direct retrieval")
    docid = str(json.loads(hit)[0]["docid"])
    if docker("exec", probe, "get_document", docid) != docker(*direct, "get_document", "docid", docid):
        raise ValueError("sandbox get_document differs from direct retrieval")

    for query in queries[1:]:
        docker("exec", probe, "search", query)


def ensure_retrieval(container: str, image: str, queries: list[str], owner: str, profile: dict[str, Any]) -> None:
    """Check retrieval readiness and task network isolation from a disposable sandbox.

    Args:
        container: Running retrieval service container ID.
        image: Verified immutable BrowseComp-Plus task image ID.
        queries: Nonempty warm-up queries; the first also checks MCP parity.
        owner: Run label used to identify containers for cleanup.
        profile: Validated profile supplying task sandbox limits and network.

    Raises:
        RuntimeError: If retrieval startup or the egress probe cannot be verified.
        ValueError: If queries are missing, sandbox output differs from direct MCP output, or the sandbox
            can reach the internet probe.
    """
    if not queries:
        raise ValueError("retrieval preflight needs at least one warm-up query")
    probe = docker("run", "-d", *run_args(profile, BCP, owner), image, "sleep", "600").strip()

    try:
        _probe_retrieval(container, probe, queries)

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
