"""Deploy workers, replay sessions, and record a verified run.

Proxy runs use one producer and one or more consumers and record decisions in
``proxy.jsonl``. Direct runs send replay requests to one worker.

A timed run launches fresh workers and records their effective settings.
``deploy.workers.prepare_fresh`` then sends fixed warm-ups, waits for idle,
resets prefix caches and checks for empty KV usage. The replayer takes the
initial counters. After replay the run requires this run's ``proxy_drained``
event, waits for idle workers, takes final counters and stops the workers.
``--reuse-servers`` skips launch and warm-up, for functional work only.

Writes runs/<run_id>/: config.yaml, run_meta.json, env.json, topo.txt, logs/,
isolation.json, requests.jsonl, sessions.jsonl, replay_summary.json, metrics/,
analysis/ and run_status.json. ``run_status.json`` is written on success and
on failure. Its ``ok`` is true only when every check passed:

- replay had zero failures;
- the drain and both isolation steps passed;
- the serving versions and effective settings matched.

``uv run python -m deploy.run --env runpod --policy upstream_offload --sessions FILE --set replay.rate=0.2``
``uv run python -m deploy.run --env 4090 --policy reactive --sessions FILE --dry-run``
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from analysis.metrics import load_proxy_events, summarize_run
from common.config import get_dotted, load_config, resolve_path, resolve_runs_dir
from common.util import git_commit, now, sha256_file
from deploy import launch, workers
from deploy.capture_env import capture, record_effective
from proxy.policies import COST_POLICIES
from proxy.predictors import PREDICTORS
from proxy.server import create_app
from replayer.replay import ReplayOptions, build_plans, replay, snapshot_metrics
from replayer.session import SessionPlan

# Margin between the longest planned tool wait and D's held-block lifetime.

WORKER_TTL_MARGIN_S = 60.0


def make_run_id(cfg: dict[str, Any]) -> str:
    """Build the run directory name from the resolved configuration.

    Args:
        cfg: Cfg.

    Returns:
        The computed result.
    """
    r = cfg["replay"]
    label = cfg["proxy"]["policy"] if r.get("target", "proxy") == "proxy" else "direct"
    if (
        label == "predictive"
        and (pred_name := get_dotted(cfg, "predictor.name", "baseline_empirical"))
        and pred_name != "baseline_empirical"
    ):
        label = f"predictive-{pred_name}"

    return f"{time.strftime('%Y%m%d-%H%M%S')}-{cfg['deployment']}-{label}-ls{r.get('latency_scale')}-s{r.get('seed')}"


def check_handle_ttl(cfg: dict[str, Any], plans: list[SessionPlan]) -> dict[str, float]:
    """Check that D handle lifetimes cover the longest planned tool wait.

    The proxy TTL must cover the longest scaled wait, and the worker TTL must
    exceed that wait by ``WORKER_TTL_MARGIN_S``. The proxy separately requires
    its TTL to be shorter than the worker TTL.

    Args:
        cfg: Cfg.
        plans: Plans.

    Returns:
        The longest scaled wait and both TTLs, in seconds.

    Raises:
        ValueError: If either TTL is too short for the replay plan.
    """
    scale = float(get_dotted(cfg, "replay.latency_scale", 1.0))
    longest = max((turn.wait_s * scale for plan in plans for turn in plan.turns), default=0.0)
    worker_ttl = float(get_dotted(cfg, "vllm.kv_transfer.kv_connector_extra_config.decoder_kv_blocks_ttl", 480))
    proxy_ttl = get_dotted(cfg, "proxy.d_handle_ttl_s")
    proxy_ttl = float(proxy_ttl) if proxy_ttl is not None else max(0.0, worker_ttl - 30)

    if worker_ttl < longest + WORKER_TTL_MARGIN_S:
        raise ValueError(
            f"decoder_kv_blocks_ttl={worker_ttl:g}s must be at least the longest planned wait "
            f"({longest:.1f}s) plus {WORKER_TTL_MARGIN_S:g}s"
        )
    if proxy_ttl < longest:
        raise ValueError(f"proxy D-handle TTL {proxy_ttl:g}s is shorter than the longest planned wait {longest:.1f}s")

    return {"longest_wait_s": longest, "worker_ttl_s": worker_ttl, "proxy_ttl_s": proxy_ttl}


def input_digests(cfg: dict[str, Any], sessions_sha256: str) -> dict[str, str]:
    """Return SHA-256 digests of the input files this run applies.

    The sessions file always applies. The thresholds table applies to
    cost-based policies, and history or checkpoint files apply to ``predictive``
    runs.

    Args:
        cfg: Cfg.
        sessions_sha256: Sessions sha256.

    Returns:
        The computed result.
    """
    digests = {"sessions": sessions_sha256}
    if get_dotted(cfg, "replay.target", "proxy") != "proxy":
        return digests
    policy = get_dotted(cfg, "proxy.policy")
    if policy in COST_POLICIES and (path := resolve_path(get_dotted(cfg, "cost.thresholds_file"))):
        digests["thresholds"] = sha256_file(path)

    if policy == "predictive":
        if path := resolve_path(get_dotted(cfg, "predictor.history_file")):
            digests["history"] = sha256_file(path)
        if path := resolve_path(get_dotted(cfg, "predictor.checkpoint_file")):
            digests["checkpoint"] = sha256_file(path)
    return digests


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """Write json.

    Args:
        path: Path.
        data: Data.
    """
    path.write_text(json.dumps(data, indent=2, default=float) + "\n")


def _parser() -> argparse.ArgumentParser:
    """Parser.

    Returns:
        The computed result.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--env", default=None, help="overlay in deploy/env, such as 4090, runpod or vastai")
    p.add_argument("--deployment", default=None)
    p.add_argument("--policy", default=None)
    p.add_argument("--predictor", default=None, choices=sorted(PREDICTORS))

    p.add_argument("--target", choices=["proxy", "vllm"], default=None)

    p.add_argument("--sessions", default=None)

    p.add_argument("--run-id", default=None)
    p.add_argument("--experiment", default=None, help="experiment label recorded in run_meta.json")
    p.add_argument("--meta-file", default=None, help="JSON object merged into run_meta.json (for example, from a batch driver)")
    p.add_argument("--reuse-servers", action="store_true", help="functional runs only: reuse running workers")
    p.add_argument("--keep-up", action="store_true")

    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return p


def main(argv: list[str] | None = None) -> int:
    """Run the deployment CLI and return whether the run passed its checks.

    Args:
        argv: Argv.

    Returns:
        The computed result.

    Raises:
        BaseException: Raised when this operation fails.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    overrides = list(args.set)

    flagged = (
        (args.deployment, "deployment"),
        (args.policy, "proxy.policy"),
        (args.predictor, "predictor.name"),
        (args.target, "replay.target"),
        (args.sessions, "replay.sessions_file"),
    )

    for flag, key in flagged:
        if flag:
            overrides.append(f"{key}={flag}")
    cfg = load_config(args.config, overrides, env=args.env)
    is_proxy = cfg["replay"].get("target", "proxy") == "proxy"

    if is_proxy:
        # App construction validates policy inputs without opening worker clients.

        try:
            create_app(cfg)
        except (ValueError, OSError) as exc:
            parser.error(f"invalid proxy configuration: {exc}")

    run_id = args.run_id or make_run_id(cfg)
    cfg["run_id"] = run_id
    # Validate replay inputs and handle lifetimes before starting workers.
    opts = ReplayOptions.from_config(cfg, run_id)
    planned = build_plans(opts)
    report = planned[1]

    try:
        ttl = (
            check_handle_ttl(cfg, planned[0])
            if is_proxy and get_dotted(cfg, "vllm.kv_transfer.kv_connector_extra_config.bidirectional_kv_xfer", False)
            else None
        )
    except ValueError as exc:
        parser.error(str(exc))

    digests = input_digests(cfg, report["sessions_file_sha256"])
    print(
        f"[run] {run_id}: {report['n_planned']} sessions planned "
        f"({report['n_truncated']} truncated, {report['n_dropped']} dropped)",
        flush=True,
    )
    if args.dry_run:
        launch.up(cfg, Path("/dev/null"), dry_run=True)

        print(json.dumps({"plan": report, "handle_ttl": ttl, "input_digests": digests}, indent=2))
        return 0

    run_dir = resolve_runs_dir(cfg) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    config_path = run_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    extra_meta = json.loads(Path(args.meta_file).read_text()) if args.meta_file else {}

    _write_json(
        run_dir / "run_meta.json",
        {
            "run_id": run_id,
            "experiment": args.experiment,
            "env": cfg.get("env"),
            "argv": sys.argv,
            "started_at": now(),
            "git_commit": git_commit(),
            "reuse_servers": args.reuse_servers,
            "sessions_file_sha256": report["sessions_file_sha256"],
            "input_digests": digests,
            "handle_ttl": ttl,
            **extra_meta,
        },
    )

    env_info = capture(run_dir, cfg.get("env"))
    status: dict[str, Any] = {"run_id": run_id, "ok": False, "stage": "launch"}

    try:
        _execute(cfg, args, run_dir, config_path, opts, planned, status)
    except BaseException as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        status["version_mismatches"] = env_info["version_mismatches"]
        # Mock smoke runs have no serving stack installed; their versions are not checked.

        mock = cfg["vllm"].get("launcher") == "mock"

        status["ok"] = (
            status.get("stage") == "done"
            and status.get("n_failed") == 0
            and status.get("load_checkpoint", {}).get("ok", True)
            and (mock or not env_info["version_mismatches"])
            and not status.get("effective_problems")
            and all(check.get("ok") for check in status.get("isolation", {}).values())
            and (status.get("drained") is True or not is_proxy)
        )

        _write_json(run_dir / "run_status.json", status)

    print(f"[run] done: {run_dir} (ok={status['ok']})", flush=True)
    return 0 if status["ok"] else 1


def _replay_and_drain(
    cfg: dict[str, Any],
    run_dir: Path,
    config_path: Path,
    opts: ReplayOptions,
    planned: tuple[list[SessionPlan], dict[str, Any]],
    status: dict[str, Any],
) -> None:
    """Replay the planned sessions and require a graceful proxy drain.

    Args:
        cfg: Cfg.
        run_dir: Run dir.
        config_path: Config path.
        opts: Opts.
        planned: Planned.
        status: Status.

    Raises:
        RuntimeError: Raised when this operation fails.
    """
    run_id = cfg["run_id"]
    proxy_proc: launch.Launched | None = None
    status["stage"] = "replay"

    try:
        if opts.target == "proxy":
            proxy_proc = launch.start_proxy(config_path, run_dir, run_id)

            launch.wait_healthy([proxy_proc], timeout_s=60)

        summary = asyncio.run(replay(cfg, run_dir, run_id, planned, final_snapshot=False))
        status["n_failed"] = summary["n_failed"]
        status["n_sessions"] = summary.get("n_sessions")
        for key in ("n_scheduled", "n_started", "n_censored", "n_not_started", "load_checkpoint", "load_checks"):
            if key in summary:
                status[key] = summary[key]

    finally:
        if proxy_proc is not None:
            # Keep P and D up while the proxy drains any sent warm-ups.

            launch.stop([proxy_proc], grace_s=float(cfg["proxy"].get("upstream_timeout_s", 900)) + 30)

    status["stage"] = "drain"

    if proxy_proc is not None:
        # Uvicorn can re-raise SIGTERM even after a clean lifespan shutdown.
        if proxy_proc.proc is None or proxy_proc.proc.returncode not in (0, -signal.SIGTERM):
            raise RuntimeError(f"proxy did not exit gracefully; see {proxy_proc.log_path}")

        if not any(
            row["event"] == "proxy_drained" and row.get("run_id") == run_id for row in load_proxy_events(run_dir)
        ):
            raise RuntimeError(f"proxy did not confirm drain for {run_id}; see {proxy_proc.log_path}")
        status["drained"] = True


def _execute(
    cfg: dict[str, Any],
    args: argparse.Namespace,
    run_dir: Path,
    config_path: Path,
    opts: ReplayOptions,
    planned: tuple[list[SessionPlan], dict[str, Any]],
    status: dict[str, Any],
) -> None:
    """Launch or reuse workers, replay, verify the drain, and summarize into ``status``.

    Args:
        cfg: Cfg.
        args: Args.
        run_dir: Run dir.
        config_path: Config path.
        opts: Opts.
        planned: Planned.
        status: Status.

    Raises:
        RuntimeError: Raised when this operation fails.
    """
    servers: list[launch.Launched] = []
    isolation: dict[str, Any] = {}
    status["isolation"] = isolation

    try:
        if not args.reuse_servers:
            servers = launch.up(cfg, run_dir)

            launch.wait_healthy(servers)
            if cfg["vllm"].get("launcher") != "mock":
                status["effective_problems"] = record_effective(run_dir, cfg)["problems"]

        status["stage"] = "prepare"
        # A reused D can decline the reset until the previous run's handles expire; see deploy.workers.
        worker_ttl_s = float(get_dotted(cfg, "vllm.kv_transfer.kv_connector_extra_config.decoder_kv_blocks_ttl", 480))

        prepared = workers.prepare_fresh(
            cfg,
            warmup=not args.reuse_servers,
            require_empty=not args.reuse_servers,
            reset_timeout_s=worker_ttl_s + 30 if args.reuse_servers else 90.0,
        )
        isolation["prepare"] = prepared.to_dict()
        _write_json(run_dir / "isolation.json", isolation)

        if not prepared.ok:
            raise RuntimeError(f"worker preparation failed: {prepared.problems}")
        _replay_and_drain(cfg, run_dir, config_path, opts, planned, status)
        finished = workers.confirm_idle(cfg)
        isolation["finish"] = finished.to_dict()
        _write_json(run_dir / "isolation.json", isolation)
        if not finished.ok:
            raise RuntimeError(f"workers did not return to idle: {finished.problems}")

        asyncio.run(snapshot_metrics(opts.metrics_servers, run_dir / "metrics", "after"))

    finally:
        if servers and not args.keep_up:
            launch.stop(servers)

        if not args.keep_up:
            (run_dir / "pids.json").unlink(missing_ok=True)

    # Plotting selects a process-wide Matplotlib backend; dry runs do not need it.
    from analysis.plots import plot_run

    summary_path = run_dir / "analysis" / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    run_summary = summarize_run(run_dir)
    _write_json(summary_path, run_summary)
    plot_run(run_dir)
    status["run_checks"] = run_summary.get("run_checks")

    status["stage"] = "done"


if __name__ == "__main__":
    sys.exit(main())
