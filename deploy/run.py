"""One command per run: deploy -> replay -> analysis.

    # Step 2: a disaggregated policy on the P/D deployment
    python -m deploy.run --deployment pd --policy baseline_disagg --sessions data/traces/swe.jsonl \\
        --set replay.rate=0.2
    # Colocated baseline (two plain servers, session affinity)
    python -m deploy.run --deployment colocated --policy colocated --sessions FILE --set replay.rate=0.2
    # Step 1: straight to one plain vLLM server, no router
    python -m deploy.run --deployment single --target vllm --sessions FILE --set replay.mode=closed

Options
    --reuse-servers   servers are already up (deploy/launch_pd.sh); reset their
                      prefix caches instead of relaunching
    --keep-up         leave the servers running afterwards
    --dry-run         print the launch commands and the plan report only

Writes runs/<run_id>/: config.yaml, run_meta.json, env.json, topo.txt, logs/,
requests.jsonl, sessions.jsonl, router.jsonl, metrics/, analysis/.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from common.config import deployment_instances, load_config, resolve_path
from common.util import git_commit, now
from deploy import launch
from deploy.capture_env import capture


def check_policy_deployment(cfg: dict[str, Any]) -> None:
    from router.policies import POLICIES

    if cfg["replay"].get("target", "router") != "router":
        return
    policy = cfg["router"]["policy"]
    if policy not in POLICIES:
        raise SystemExit(f"unknown policy {policy!r}; available: {sorted(POLICIES)}")
    roles = [inst.get("kv_role") for inst in deployment_instances(cfg).values()]
    has_pd = roles.count("kv_producer") == 1 and roles.count("kv_consumer") == 1
    if POLICIES[policy].needs_pd and not has_pd:
        raise SystemExit(f"policy {policy} needs the pd deployment (one kv_producer, one kv_consumer); "
                         f"deployment {cfg['deployment']!r} has roles {roles}")
    if not POLICIES[policy].needs_pd and any(roles):
        raise SystemExit(f"policy {policy} expects plain servers; deployment {cfg['deployment']!r} has kv roles {roles}")


def make_run_id(cfg: dict[str, Any]) -> str:
    r = cfg["replay"]
    label = cfg["router"]["policy"] if r.get("target", "router") == "router" else "direct"
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{cfg['deployment']}-{label}-ls{r.get('latency_scale')}-s{r.get('seed')}"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--deployment", default=None)
    p.add_argument("--policy", default=None)
    p.add_argument("--target", choices=["router", "vllm"], default=None)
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
    for flag, key in ((args.deployment, "deployment"), (args.policy, "router.policy"),
                      (args.target, "replay.target"), (args.sessions, "replay.sessions_file")):
        if flag:
            overrides.append(f"{key}={flag}")
    cfg = load_config(args.config, overrides)
    check_policy_deployment(cfg)
    run_id = args.run_id or make_run_id(cfg)
    cfg["run_id"] = run_id

    # Plan first: a bad trace or an unfilled latency placeholder fails here,
    # before any GPU time is spent.
    from replayer.replay import ReplayOptions, build_plans, replay

    planned = build_plans(ReplayOptions.from_config(cfg, run_id))
    print(f"[run] {run_id}: {planned[1]['n_planned']} sessions planned "
          f"({planned[1]['n_truncated']} truncated, {planned[1]['n_dropped']} dropped)", flush=True)
    if args.dry_run:
        launch.up(cfg, Path("/dev/null"), dry_run=True)
        print(json.dumps(planned[1], indent=2))
        return 0

    run_dir = resolve_path(cfg["paths"]["runs_dir"]) / run_id  # type: ignore[operator]
    run_dir.mkdir(parents=True, exist_ok=False)
    config_path = run_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    (run_dir / "run_meta.json").write_text(json.dumps({
        "run_id": run_id, "argv": sys.argv, "started_at": now(), "git_commit": git_commit(),
        "sessions_file_sha256": planned[1]["sessions_file_sha256"],
    }, indent=2) + "\n")
    capture(run_dir)

    servers: list[launch.Launched] = []
    router_proc: launch.Launched | None = None
    rc = 1
    try:
        if args.reuse_servers:
            launch.reset_prefix_caches(cfg)
        else:
            servers = launch.up(cfg, run_dir)
            launch.wait_healthy(servers)
        if cfg["replay"].get("target", "router") == "router":
            router_proc = launch.start_router(config_path, run_dir, run_id)
            launch.wait_healthy([router_proc], timeout_s=60)
        summary = asyncio.run(replay(cfg, run_dir, run_id, planned))
        rc = 0 if summary["n_failed"] == 0 else 1
    finally:
        if router_proc is not None:
            launch.stop([router_proc])
        if servers and not args.keep_up:
            launch.stop(servers)
        if not args.keep_up:
            (run_dir / "pids.json").unlink(missing_ok=True)

    from analysis.metrics import summarize_run
    from analysis.plots import plot_run

    summary_path = run_dir / "analysis" / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summarize_run(run_dir), indent=2, default=float) + "\n")
    plot_run(run_dir)
    print(f"[run] done: {run_dir} (summary: {summary_path})", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
