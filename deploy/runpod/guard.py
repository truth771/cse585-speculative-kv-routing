"""Policy-enforced RunPod pod provisioning and lifecycle CLI.

Validates pod creation requests against project invariants before calling the
RunPod REST v2 API. Enforces 2x A100 SXM4 80GB Secure Cloud, a digest-pinned image, an optional
`/workspace` network volume, SSH access, a 4-pod concurrency cap, and a boot-level
watchdog timer.

Usage:
    `uv run python -m deploy.runpod.guard {plan,create,status,stop,terminate}`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Any

import httpx

RUNPOD_API_BASE = "https://api.runpod.io/v2"
DEFAULT_ALLOWED_GPUS = ("NVIDIA A100-SXM4-80GB",)
DEFAULT_MAX_GPUS = 2
DEFAULT_MAX_CONCURRENT_PODS = 1
MAX_CONCURRENT_PODS_CAP = 4
DEFAULT_MAX_HOURS_CAP = 12.0
DEFAULT_MAX_IDLE_MINUTES = 60
DEFAULT_MAX_DISK_GB = 100


class PolicyError(ValueError):
    """Raised when a pod request violates safety or project policy."""


@dataclass(frozen=True)
class PodSpec:
    """Validated specification for a project RunPod pod."""

    name: str
    image: str
    network_volume_id: str | None = None
    volume_mount_path: str = "/workspace"
    gpu_id: str = "NVIDIA A100-SXM4-80GB"
    gpu_count: int = 2
    cloud_type: str = "SECURE"
    container_disk_gb: int = 50

    min_cuda_version: str = "12.8"
    max_hours: float = 4.0
    idle_minutes: int = 15
    action: str = "stop"
    ports: tuple[str, ...] = ("22/tcp",)
    allowed_gpus: tuple[str, ...] = DEFAULT_ALLOWED_GPUS
    max_gpus: int = DEFAULT_MAX_GPUS
    max_concurrent_pods: int = DEFAULT_MAX_CONCURRENT_PODS

    max_hours_cap: float = DEFAULT_MAX_HOURS_CAP
    max_idle_minutes: int = DEFAULT_MAX_IDLE_MINUTES
    max_disk_gb: int = DEFAULT_MAX_DISK_GB


def _validate_name_image(spec: PodSpec) -> None:
    """Reject a pod name, image, or volume path that breaks policy.

    Args:
        spec: Spec.

    Raises:
        PolicyError: Raised when this operation fails.
    """
    if not spec.name.strip():
        raise PolicyError("pod name must be non-empty")
    if "@sha256:" not in spec.image or spec.image.endswith(":latest"):
        raise PolicyError("image must be pinned by @sha256: digest (never :latest or mutable tag)")
    if spec.network_volume_id is not None and not spec.network_volume_id.strip():
        raise PolicyError("network_volume_id must be non-empty when given")

    if spec.volume_mount_path != "/workspace":
        raise PolicyError(f"volume_mount_path must be /workspace, got {spec.volume_mount_path!r}")


def _validate_gpu_policy(spec: PodSpec) -> None:
    """Reject a GPU, concurrency, cloud, or disk setting outside policy.

    Args:
        spec: Spec.

    Raises:
        PolicyError: Raised when this operation fails.
    """
    if spec.gpu_id not in spec.allowed_gpus:
        raise PolicyError(f"gpu_id {spec.gpu_id!r} not in allowed GPUs {spec.allowed_gpus}")
    if not 1 <= spec.gpu_count <= spec.max_gpus:
        raise PolicyError(f"gpu_count must be between 1 and {spec.max_gpus}, got {spec.gpu_count}")

    if not 1 <= spec.max_concurrent_pods <= MAX_CONCURRENT_PODS_CAP:
        raise PolicyError(
            f"max_concurrent_pods must be between 1 and {MAX_CONCURRENT_PODS_CAP}, got {spec.max_concurrent_pods}"
        )
    if spec.cloud_type != "SECURE":
        raise PolicyError(f"cloud_type must be SECURE, got {spec.cloud_type!r}")

    if not 1 <= spec.container_disk_gb <= spec.max_disk_gb:
        raise PolicyError(f"container_disk_gb must be between 1 and {spec.max_disk_gb}, got {spec.container_disk_gb}")


def _validate_lifetime(spec: PodSpec) -> None:
    """Reject a lifetime, idle limit, action, or port list outside policy.

    Args:
        spec: Spec.

    Raises:
        PolicyError: Raised when this operation fails.
    """
    if not 0 < spec.max_hours <= spec.max_hours_cap:
        raise PolicyError(f"max_hours must be in (0, {spec.max_hours_cap}], got {spec.max_hours}")
    if not 1 <= spec.idle_minutes <= spec.max_idle_minutes:
        raise PolicyError(f"idle_minutes must be between 1 and {spec.max_idle_minutes}, got {spec.idle_minutes}")
    if spec.action not in {"stop", "delete"}:
        raise PolicyError(f"action must be 'stop' or 'delete', got {spec.action!r}")

    if "22/tcp" not in spec.ports:
        raise PolicyError("ports must include '22/tcp' for SSH control channel")


def _validate_spec(spec: PodSpec) -> None:
    """Reject a pod spec that violates the RunPod launch policy.

    Args:
        spec: Spec.
    """
    _validate_name_image(spec)
    _validate_gpu_policy(spec)
    _validate_lifetime(spec)


def check_concurrency_limit(existing_pods: list[dict[str, Any]], max_pods: int = DEFAULT_MAX_CONCURRENT_PODS) -> None:
    """Reject pod creation when active (non-stopped, non-terminated) pods reach ``max_pods``.

    Args:
        existing_pods: Existing pods.
        max_pods: Max pods.

    Raises:
        PolicyError: Raised when this operation fails.
    """
    active = [p for p in existing_pods if str(p.get("status", "")).upper() not in {"EXITED", "TERMINATED"}]
    if len(active) >= max_pods:
        ids = ", ".join(str(p.get("id", "?")) for p in active)
        raise PolicyError(f"concurrency limit reached: {len(active)}/{max_pods} active pods ({ids})")


def validate_and_build_payload(spec: PodSpec) -> dict[str, Any]:
    """Validate ``spec`` against policy and return a RunPod REST v2 create-pod body.

    Args:
        spec: Spec.

    Returns:
        The computed result.
    """
    _validate_spec(spec)
    max_seconds = int(round(spec.max_hours * 3600))
    idle_seconds = spec.idle_minutes * 60
    # Inject a boot-level dead-man's switch before /start.sh so even an immediate
    # laptop/agent crash right after create-pod cannot leave a runaway pod.

    boot_cmd = (
        f"nohup sh -c 'sleep {max_seconds}; runpodctl pod {spec.action} $RUNPOD_POD_ID' "
        ">/dev/null 2>&1 < /dev/null & exec /start.sh"
    )

    watchdog_env = {
        "BENCH_IMAGE": spec.image,
        "HF_HOME": "/workspace/hf",
        "UV_CACHE_DIR": "/workspace/uv-cache",
        "VLLM_CACHE_ROOT": "/workspace/vllm-cache",
    }
    watchdog_env["WATCHDOG_MAX_SECONDS"] = str(max_seconds)
    watchdog_env["WATCHDOG_IDLE_SECONDS"] = str(idle_seconds)

    watchdog_env["WATCHDOG_ACTION"] = spec.action

    payload: dict[str, Any] = {
        "name": spec.name,
        "image": spec.image,
        "cloudType": spec.cloud_type,
        "gpu": {"id": spec.gpu_id, "count": spec.gpu_count},
        "minCudaVersion": spec.min_cuda_version,
        "disk": spec.container_disk_gb,
        "startSsh": True,
        "ports": list(spec.ports),
        "env": watchdog_env,
        "cmd": ["/bin/bash", "-c", boot_cmd],
    }

    if spec.network_volume_id is not None:
        payload["mounts"] = {"network": [{"volumeId": spec.network_volume_id, "path": spec.volume_mount_path}]}
    return payload


class RunPodClient:
    """Minimal RunPod REST v2 HTTP client.

    Initialize the client with a RunPod API bearer token.

    Args:
        api_key: Api key.
        base_url: Base url.
        timeout: Timeout.

    Raises:
        ValueError: Raised when this operation fails.
    """

    def __init__(self, api_key: str, base_url: str = RUNPOD_API_BASE, timeout: float = 30.0) -> None:
        if not api_key.strip():
            raise ValueError("RUNPOD_API_KEY must be non-empty")
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )

    def create_pod(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Create a pod and return the API response JSON.

        Args:
            payload: Payload.

        Returns:
            The computed result.
        """
        resp = self._client.post("/pods", json=payload)
        resp.raise_for_status()
        return resp.json()

    def list_pods(self) -> list[dict[str, Any]]:
        """List pods owned by the authenticated account.

        Returns:
            The computed result.
        """
        resp = self._client.get("/pods")
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, list) else data.get("pods", [])

    def stop_pod(self, pod_id: str) -> dict[str, Any]:
        """Stop a running pod.

        Args:
            pod_id: Pod id.

        Returns:
            The computed result.
        """
        resp = self._client.post(f"/pods/{pod_id}/action", json={"action": "stop"})
        resp.raise_for_status()
        return resp.json() if resp.content else {"id": pod_id, "action": "stop"}

    def delete_pod(self, pod_id: str) -> dict[str, Any]:
        """Terminate a pod permanently.

        Args:
            pod_id: Pod id.

        Returns:
            The computed result.
        """
        resp = self._client.delete(f"/pods/{pod_id}")
        resp.raise_for_status()
        return resp.json() if resp.content else {"id": pod_id, "action": "delete"}


def _spec_from_args(args: argparse.Namespace) -> PodSpec:
    """Spec from args.

    Args:
        args: Args.

    Returns:
        The computed result.
    """
    allowed = tuple(args.allow_gpu) if args.allow_gpu else DEFAULT_ALLOWED_GPUS

    return PodSpec(
        name=args.name,
        image=args.image,
        network_volume_id=args.network_volume_id,
        gpu_id=args.gpu_id,
        gpu_count=args.gpu_count,
        container_disk_gb=args.disk_gb,
        min_cuda_version=args.min_cuda,
        max_hours=args.max_hours,
        idle_minutes=args.idle_minutes,
        action=args.action,
        allowed_gpus=allowed,
        max_concurrent_pods=args.max_pods,
    )


def _add_pod_args(parser: argparse.ArgumentParser) -> None:
    """Add pod args.

    Args:
        parser: Parser.
    """
    parser.add_argument("--name", required=True, help="Pod name")
    parser.add_argument("--image", required=True, help="Digest-pinned container image (... @sha256:...)")
    parser.add_argument(
        "--network-volume-id", default=None, help="Network volume ID to mount at /workspace (default: none)"
    )
    parser.add_argument(
        "--gpu-id", default="NVIDIA A100-SXM4-80GB", help="GPU type ID (default: NVIDIA A100-SXM4-80GB)"
    )

    parser.add_argument("--gpu-count", type=int, default=2, help="Number of GPUs (default: 2)")
    parser.add_argument("--disk-gb", type=int, default=50, help="Container disk size in GB (default: 50)")
    parser.add_argument("--min-cuda", default="12.8", help="Minimum CUDA version (default: 12.8)")
    parser.add_argument("--max-hours", type=float, default=4.0, help="Hard runtime cap in hours (default: 4.0)")

    parser.add_argument("--idle-minutes", type=int, default=15, help="Idle timeout in minutes (default: 15)")
    parser.add_argument("--action", choices=("stop", "delete"), default="stop", help="Watchdog action (default: stop)")
    parser.add_argument(
        "--max-pods",
        type=int,
        default=DEFAULT_MAX_CONCURRENT_PODS,
        help=f"Max active pods (default: {DEFAULT_MAX_CONCURRENT_PODS}, cap: {MAX_CONCURRENT_PODS_CAP})",
    )

    parser.add_argument("--allow-gpu", action="append", default=None, help="Override allowed GPU IDs (repeatable)")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser.

    Returns:
        The computed result.
    """
    parser = argparse.ArgumentParser(description="Policy-guarded RunPod pod manager")
    sub = parser.add_subparsers(dest="command", required=True)
    plan_p = sub.add_parser("plan", help="Validate pod spec and print create-pod JSON payload")
    _add_pod_args(plan_p)
    create_p = sub.add_parser("create", help="Validate pod spec and create pod via RunPod REST v2")
    _add_pod_args(create_p)

    create_p.add_argument("--yes", action="store_true", help="Confirm billable pod creation")
    sub.add_parser("status", help="List active pods on the account")
    stop_p = sub.add_parser("stop", help="Stop a pod by ID")
    stop_p.add_argument("pod_id", help="Pod ID")
    term_p = sub.add_parser("terminate", help="Terminate a pod permanently by ID")
    term_p.add_argument("pod_id", help="Pod ID")
    return parser


def _require_api_key() -> str:
    """Require api key.

    Returns:
        The computed result.

    Raises:
        RuntimeError: Raised when this operation fails.
    """
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not key:
        raise RuntimeError("RUNPOD_API_KEY is not set")
    return key


def main(argv: list[str] | None = None, client_factory: type[RunPodClient] = RunPodClient) -> int:
    """Run the CLI entrypoint.

    Args:
        argv: Argv.
        client_factory: Client factory.

    Returns:
        The computed result.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "plan":
        payload = validate_and_build_payload(_spec_from_args(args))
        print(json.dumps(payload, indent=2))
        return 0
    if args.command == "create":
        spec = _spec_from_args(args)

        payload = validate_and_build_payload(spec)
        if not args.yes:
            print("Refusing to create billable pod without --yes. Validated payload:", file=sys.stderr)
            print(json.dumps(payload, indent=2))
            return 2
        client = client_factory(_require_api_key())
        check_concurrency_limit(client.list_pods(), spec.max_concurrent_pods)
        created = client.create_pod(payload)

        print(json.dumps(created, indent=2))
        return 0

    client = client_factory(_require_api_key())
    if args.command == "status":
        print(json.dumps(client.list_pods(), indent=2))
        return 0
    if args.command == "stop":
        print(json.dumps(client.stop_pod(args.pod_id), indent=2))
        return 0

    if args.command == "terminate":
        print(json.dumps(client.delete_pod(args.pod_id), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
