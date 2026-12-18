"""Run one microbenchmark sweep and write its CSV with provenance.

Every benchmark starts the P/D deployment of the chosen environment and
records ``config.yaml``, ``env.json`` with effective worker settings, and
``logs/``. Rows go to ``runs/micro/<machine>/<name>/<stem>.csv`` as each point
finishes. ``<stem>_meta.json`` lists the points, the excluded points and the
worker capacities. Each point runs 5 times; transfer points run 10 times.

Example:
    uv run python -m bench.micro interference --env runpod
    uv run python -m bench.micro transfer --env runpod --victims
    uv run python -m bench.micro resume --env runpod --retention
    uv run python -m bench.micro interference --env runpod --only b=16 --only append_tokens=4096,8192
    uv run python -m bench.micro resume --env runpod --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from bench.client import WorkerClient
from bench.micro.context import Context
from bench.micro.grids import (
    DEFAULT_REPEATS,
    TRANSFER_REPEATS,
    exclusion,
    interference_grid,
    prefill_grid,
    resume_grid,
    transfer_grid,
)
from bench.micro.resume import run_resume
from bench.micro.sweeps import run_interference, run_prefill, run_transfer
from common.config import REPO_ROOT, deployment_instances, instance_url, load_config, pd_worker_names
from deploy import launch
from deploy.capture_env import capture, record_effective

# Microbenchmarks wait at most 60 s, so a short worker TTL frees unread handles sooner.

MICRO_OVERRIDES = ["vllm.kv_transfer.kv_connector_extra_config.decoder_kv_blocks_ttl=150"]

# Transfer and resume pull KV from D back to P.
BIDIRECTIONAL_KV_OVERRIDE = "vllm.kv_transfer.kv_connector_extra_config.bidirectional_kv_xfer=true"

# Per overlay: the default output directory and the KV capacity a dry run assumes
# until vLLM reports the real allocation.
OVERLAYS: dict[str, tuple[Path, int]] = {
    "runpod": (Path("runs/micro/a100"), 626_000),
    "vastai": (Path("runs/micro/vastai-a100-40gb"), 250_000),
    "mock": (Path("runs/micro/mock"), 626_000),
}

BENCHMARKS: dict[str, tuple[Callable[..., list[dict[str, Any]]], Callable[..., Any], int]] = {
    "interference": (interference_grid, run_interference, DEFAULT_REPEATS),
    "prefill": (prefill_grid, run_prefill, DEFAULT_REPEATS),
    "transfer": (transfer_grid, run_transfer, TRANSFER_REPEATS),
    "resume": (resume_grid, run_resume, DEFAULT_REPEATS),
}


def grid_for(name: str, args: argparse.Namespace) -> list[dict[str, Any]]:
    """Return the grid for a benchmark and its flags.

    Args:
        name: Name.
        args: Args.

    Returns:
        The computed result.
    """
    grid_fn = BENCHMARKS[name][0]
    if name == "transfer":
        return grid_fn(args.victims)
    if name == "resume":
        return grid_fn(args.retention)
    return grid_fn()


def select_points(points: list[dict[str, Any]], filters: list[str]) -> list[dict[str, Any]]:
    """Keep the points whose fields match every ``KEY=V1,V2`` filter.

    Values are parsed as YAML scalars, so ``b=16`` matches the integer 16 and
    ``stage_mode=null`` matches None.

    Args:
        points: Points.
        filters: Filters.

    Returns:
        The computed result.

    Raises:
        ValueError: If a filter is malformed or names a field no point has.
    """
    for spec_text in filters:
        key, sep, values_text = spec_text.partition("=")
        if not sep or not key or not values_text:
            raise ValueError(f"--only expects KEY=V1,V2, got {spec_text!r}")
        if not any(key in point for point in points):
            raise ValueError(f"--only names unknown field {key!r}")
        values = [yaml.safe_load(value) for value in values_text.split(",")]
        points = [point for point in points if key in point and point[key] in values]

    return points


def output_name(name: str, args: argparse.Namespace) -> str:
    """Return the CSV stem: the benchmark name, with a suffix for variant sweeps.

    Args:
        name: Name.
        args: Args.

    Returns:
        The computed result.
    """
    if name == "transfer" and args.victims:
        return "transfer_victims"
    if name == "resume" and args.retention:
        return "retention"

    return name


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows as CSV with the union of their keys, appending to an existing file.

    Args:
        path: Path.
        rows: Rows.
    """
    if not rows:
        return
    existing: list[dict[str, Any]] = []
    if path.exists():
        with path.open(newline="") as f:
            existing = list(csv.DictReader(f))
    keys: list[str] = []

    for row in [*existing, *rows]:
        keys += [k for k in row if k not in keys]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows([*existing, *rows])


def capacities(run_dir: Path, fallback: int | None, prefill: str = "P", decode: str = "D") -> dict[str, int]:
    """Read each worker's KV capacity from the recorded effective settings.

    Args:
        run_dir: Run dir.
        fallback: Fallback.
        prefill: Prefill.
        decode: Decode.

    Returns:
        The computed result.
    """
    path = run_dir / "env.json"
    caps: dict[str, int] = {}
    if path.exists():
        workers = (json.loads(path.read_text()).get("effective_vllm") or {}).get("workers") or {}
        for role, name in (("P", prefill), ("D", decode)):
            if "kv_capacity_tokens" in workers.get(name, {}):
                caps[role] = workers[name]["kv_capacity_tokens"]

    if fallback is not None:
        caps = {"P": caps.get("P", fallback), "D": caps.get("D", fallback)}
    return caps


async def run_benchmark(
    name: str, ctx: Context, points: list[dict[str, Any]], repeats: int, csv_path: Path
) -> dict[str, Any]:
    """Run every point and repeat, appending rows to the CSV as each point finishes.

    Args:
        name: Name.
        ctx: Ctx.
        points: Points.
        repeats: Repeats.
        csv_path: Csv path.

    Returns:
        The computed result.
    """
    run = BENCHMARKS[name][1]
    errors = []
    for index, point in enumerate(points):
        rows = []

        for repeat in range(repeats):
            try:
                rows += await run(ctx, point, index, repeat)
            except Exception as exc:  # noqa: BLE001 - a failed repeat is reported and the sweep continues
                errors.append({"point": point, "repeat": repeat, "error": f"{type(exc).__name__}: {exc}"})
                print(f"[micro] {name} point {index} repeat {repeat} failed: {exc}", file=sys.stderr, flush=True)
        for row in rows:
            row["point"] = index

        write_rows(csv_path, rows)
        print(f"[micro] {name} point {index + 1}/{len(points)} {point}: {len(rows)} rows", flush=True)

    return {"errors": errors}


def require_idle_gpu() -> None:
    """Stop before launching workers when another task holds a GPU.

    Raises:
        RuntimeError: If ``nvidia-smi`` fails or lists a compute process.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,name,used_memory", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError("nvidia-smi could not show whether a GPU is busy") from exc

    if busy := [line.strip() for line in out.splitlines() if line.strip()]:
        raise RuntimeError(f"GPU is busy; not starting workers: {busy}")


def _micro_parser() -> argparse.ArgumentParser:
    """Build the microbenchmark command parser.

    Returns:
        The computed result.
    """
    parser = argparse.ArgumentParser(
        prog="python -m bench.micro", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("name", choices=sorted(BENCHMARKS))
    parser.add_argument("--env", default=None)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--victims", action="store_true", help="transfer: run b = 16 victims on D")

    parser.add_argument("--retention", action="store_true", help="resume: run the retention sweep")
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--max-points", type=int, default=None, help="run only the first N points")

    parser.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="KEY=V1,V2",
        help="keep points whose field matches one of the values; repeat to combine",
    )
    parser.add_argument("--out", type=Path, default=None, help="default runs/micro/<machine>/<name>")

    parser.add_argument("--assume-capacity", type=int, default=None, help="KV tokens when logs do not report it")
    parser.add_argument("--dry-run", action="store_true", help="print the grid and exclusions")
    return parser


def _print_micro_dry_run(
    name: str,
    points: list[dict[str, Any]],
    caps: dict[str, int],
    repeats: int,
    out: Path,
    stem: str,
    cfg: dict[str, Any],
) -> None:
    """Print the microbenchmark grid, exclusions, and worker commands.

    Args:
        name: Name.
        points: Points.
        caps: Caps.
        repeats: Repeats.
        out: Out.
        stem: Stem.
        cfg: Cfg.
    """
    excluded = [(p, why) for p in points if (why := exclusion(name, p, caps))]
    launch.up(cfg, Path("/dev/null"), dry_run=True)

    print(
        json.dumps(
            {
                "benchmark": name,
                "csv": str(out / f"{stem}.csv"),
                "repeats": repeats,
                "points": len(points),
                "excluded": len(excluded),
                "assumed_capacity": caps,
                "exclusions": [{"point": p, "reason": w} for p, w in excluded],
            },
            indent=2,
        )
    )


def _execute_micro(
    name: str,
    args: argparse.Namespace,
    cfg: dict[str, Any],
    points: list[dict[str, Any]],
    repeats: int,
    stem: str,
    out: Path,
    producer: str,
    primary: str,
) -> int:
    """Launch workers, run the selected points, and write the sweep metadata.

    Args:
        name: Name.
        args: Args.
        cfg: Cfg.
        points: Points.
        repeats: Repeats.
        stem: Stem.
        out: Out.
        producer: Producer.
        primary: Primary.

    Returns:
        The computed result.
    """
    if cfg["vllm"].get("launcher") != "mock":
        require_idle_gpu()
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    capture(out, cfg.get("env"))
    servers = launch.up(cfg, out, extra_env={"UCX_PROTO_INFO": "y"} if name == "transfer" else None)

    try:
        launch.wait_healthy(servers)

        if cfg["vllm"].get("launcher") != "mock":
            record_effective(out, cfg)
        caps = capacities(out, args.assume_capacity, producer, primary)
        caps["budget"] = int(cfg["vllm"]["serve_args"]["max-num-batched-tokens"])
        runnable = [p for p in points if not exclusion(name, p, caps)]
        excluded = [{"point": p, "reason": exclusion(name, p, caps)} for p in points if exclusion(name, p, caps)]
        model = cfg["model"]["served_name"]
        instances = deployment_instances(cfg)
        p_client, d_client = (WorkerClient(instance_url(cfg, instances[n]), model) for n in (producer, primary))

        ctx = Context(p_client, d_client, int(cfg["vllm"]["serve_args"]["block-size"]), caps)

        async def go() -> dict[str, Any]:
            """Run the benchmark and close both worker clients.

            Returns:
                The computed result.
            """
            try:
                return await run_benchmark(name, ctx, runnable, repeats, out / f"{stem}.csv")
            finally:
                await ctx.p.aclose()
                await ctx.d.aclose()

        result = asyncio.run(go())

    finally:
        launch.stop(servers)

        (out / "pids.json").unlink(missing_ok=True)

    meta = {
        "benchmark": name,
        "csv": f"{stem}.csv",
        "env": cfg.get("env"),
        "repeats": repeats,
        "capacities": caps,
        "points": runnable,
        "excluded": excluded,
        "errors": result["errors"],
        "finished_at": time.time(),
    }

    (out / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[micro] {name}: {len(runnable)} points, {len(excluded)} excluded, {len(result['errors'])} errors")
    return 0 if not result["errors"] else 1


def main(argv: list[str] | None = None) -> int:
    """Run one microbenchmark sweep.

    Args:
        argv: Argv.

    Returns:
        The computed result.
    """
    parser = _micro_parser()
    args = parser.parse_args(argv)
    if args.env not in OVERLAYS:
        parser.error(f"microbenchmarks run only with --env {' or '.join(OVERLAYS)}")
    micro_dir, dry_run_capacity = OVERLAYS[args.env]
    name = args.name
    overrides = ["deployment=pd", *MICRO_OVERRIDES]

    if name in {"transfer", "resume"}:
        overrides.append(BIDIRECTIONAL_KV_OVERRIDE)
    cfg = load_config(overrides=[*overrides, *args.set], env=args.env)
    # Calibrate one prefill-to-decode pair. The replay pilot uses the whole deployment.
    instances = deployment_instances(cfg)
    producer, decoders = pd_worker_names(instances)
    primary = "D" if "D" in decoders else decoders[0]

    cfg["deployments"]["pd"]["instances"] = {name: instances[name] for name in (producer, primary)}

    try:
        points = select_points(grid_for(name, args), args.only)[: args.max_points]
    except ValueError as exc:
        parser.error(str(exc))
    repeats = args.repeats or BENCHMARKS[name][2]
    stem = output_name(name, args)
    out = args.out or REPO_ROOT / micro_dir / name

    if args.dry_run:
        capacity = args.assume_capacity or dry_run_capacity
        caps = {"P": capacity, "D": capacity}
        _print_micro_dry_run(name, points, caps, repeats, out, stem, cfg)
        return 0
    return _execute_micro(name, args, cfg, points, repeats, stem, out, producer, primary)


if __name__ == "__main__":
    sys.exit(main())
