"""Deploy workers, replay sessions, and analyze the run.

Proxy runs use a producer/consumer pair and record decisions in
``proxy.jsonl``. Direct runs send replay requests to one worker.

Writes runs/<run_id>/: config.yaml, run_meta.json, env.json, topo.txt, logs/,
requests.jsonl, sessions.jsonl, metrics/, analysis/.

``uv run python -m deploy.run --deployment pd --policy upstream_offload --sessions FILE --set replay.rate=0.2``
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
from common.config import load_config, resolve_path
from common.util import git_commit, now
from deploy import launch
from deploy.capture_env import capture
from proxy.server import create_app
from replayer.replay import ReplayOptions, build_plans, replay, snapshot_metrics


def make_run_id(cfg: dict[str, Any]) -> str:
    """Build the run directory name from the resolved configuration."""
    r = cfg["replay"]
    label = cfg["proxy"]["policy"] if r.get("target", "proxy") == "proxy" else "direct"
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{cfg['deployment']}-{label}-ls{r.get('latency_scale')}-s{r.get('seed')}"


def main(argv: list[str] | None = None) -> int:
    """Run the deployment CLI and return whether replay succeeded."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--deployment", default=None)
    p.add_argument("--policy", default=None)
    p.add_argument("--target", choices=["proxy", "vllm"], default=None)
    p.add_argument("--sessions", default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--reuse-servers", action="store_true")
    p.add_argument("--keep-up", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    overrides = list(args.set)
    for flag, key in (
        (args.deployment, "deployment"),
        (args.policy, "proxy.policy"),
        (args.target, "replay.target"),
        (args.sessions, "replay.sessions_file"),
    ):
        if flag:
            overrides.append(f"{key}={flag}")
    cfg = load_config(args.config, overrides)
    if cfg["replay"].get("target", "proxy") == "proxy":
        # App construction validates policy inputs without opening worker clients.
        try:
            create_app(cfg)
        except (ValueError, OSError) as exc:
            p.error(f"invalid proxy configuration: {exc}")
    run_id = args.run_id or make_run_id(cfg)
    cfg["run_id"] = run_id

    # Plan first: a bad trace or an unfilled latency placeholder fails here,
    # before any GPU time is spent.
    opts = ReplayOptions.from_config(cfg, run_id)
    planned = build_plans(opts)
    print(
        f"[run] {run_id}: {planned[1]['n_planned']} sessions planned "
        f"({planned[1]['n_truncated']} truncated, {planned[1]['n_dropped']} dropped)",
        flush=True,
    )
    if args.dry_run:
        launch.up(cfg, Path("/dev/null"), dry_run=True)
        print(json.dumps(planned[1], indent=2))
        return 0

    run_dir = resolve_path(cfg["paths"]["runs_dir"]) / run_id  # type: ignore[operator]
    run_dir.mkdir(parents=True, exist_ok=False)
    config_path = run_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    (run_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "argv": sys.argv,
                "started_at": now(),
                "git_commit": git_commit(),
                "sessions_file_sha256": planned[1]["sessions_file_sha256"],
            },
            indent=2,
        )
        + "\n"
    )
    capture(run_dir)

    servers: list[launch.Launched] = []
    proxy_proc: launch.Launched | None = None
    try:
        if args.reuse_servers:
            launch.reset_prefix_caches(cfg)
        else:
            servers = launch.up(cfg, run_dir)
            launch.wait_healthy(servers)

        try:
            if opts.target == "proxy":
                proxy_proc = launch.start_proxy(config_path, run_dir, run_id)
                launch.wait_healthy([proxy_proc], timeout_s=60)
            summary = asyncio.run(replay(cfg, run_dir, run_id, planned, final_snapshot=proxy_proc is None))
        finally:
            if proxy_proc is not None:
                # Keep P and D up while the proxy drains any sent warm-ups.
                launch.stop([proxy_proc], grace_s=float(cfg["proxy"].get("upstream_timeout_s", 900)) + 30)

        if proxy_proc is not None:
            # Uvicorn can re-raise SIGTERM even after a clean lifespan shutdown.
            if proxy_proc.proc is None or proxy_proc.proc.returncode not in (0, -signal.SIGTERM):
                raise RuntimeError(f"proxy did not exit gracefully; see {proxy_proc.log_path}")
            if not any(
                row["event"] == "proxy_drained" and row.get("run_id") == run_id
                for row in load_proxy_events(run_dir)
            ):
                raise RuntimeError(f"proxy did not confirm drain for {run_id}; see {proxy_proc.log_path}")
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
    summary_path.write_text(json.dumps(summarize_run(run_dir), indent=2, default=float) + "\n")
    plot_run(run_dir)
    print(f"[run] done: {run_dir} (summary: {summary_path})", flush=True)
    return 0 if summary["n_failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
