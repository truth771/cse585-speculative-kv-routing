"""Simulate one replay run and write it as a run directory.

The options mirror ``deploy.run``. To repeat an archived trial, pass its
resolved configuration:

    uv run python -m sim.run --config sim/reference/config.yaml --out runs/sim/RUN

or build a run from the base configuration and an environment overlay:

    uv run python -m sim.run --env vastai --policy oracle --set replay.max_in_flight=16

The run directory gets the same files as a live run plus ``plan_report.json``,
and ``analysis/summary.json`` from ``analysis.metrics``. Settings under
``sim`` are described in ``sim/defaults.yaml``.

Times are on the simulated clock, which starts at zero when the replay
starts. Analysis uses only differences and the arrival interval in
``replay_summary.json``, so it reads simulated and live runs the same way.
"""

from __future__ import annotations

import argparse
import json
import sys
import time as wall
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from vidur import BaseEvent, Cluster, ControllerEvent, Simulator

from analysis.metrics import summarize_run
from common.config import REPO_ROOT
from common.util import JsonlWriter, git_commit
from proxy.records import DecisionLog
from replayer.options import ReplayOptions
from replayer.planning import build_plans
from replayer.session import SessionPlan
from sim.config import SimSettings, build_settings, load_run_config
from sim.proxy import SimProxy
from sim.replay import SimReplayer


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Write indented JSON with a trailing newline.

    Args:
        path: Path whose write text is read.
        data: Data passed to dumps.
    """
    path.write_text(json.dumps(data, indent=2, default=float) + "\n")


class RunLog:
    """Own the open log files of one run.

    Create the directory and open every log.

    Attributes:
        run_dir: Output directory.
        requests: Replayer request rows (``requests.jsonl``).
        sessions: Replayer session rows (``sessions.jsonl``).
        proxy: Proxy decision log (``proxy.jsonl``).
        poll: Worker gauge samples (``metrics/poll.jsonl``).

    Args:
        run_dir: Filesystem path of the run directory.
        run_id: Run identifier passed to Decision Log.
        policy: Policy passed to Decision Log.
        clock: Clock passed to Decision Log.

    Raises:
        FileExistsError: If the directory already has a run's logs.
    """

    def __init__(self, run_dir: Path, run_id: str, policy: str, clock: Callable[[], float]) -> None:
        self.run_dir = run_dir
        if (run_dir / "requests.jsonl").exists():
            raise FileExistsError(f"{run_dir} already holds a run")
        (run_dir / "metrics").mkdir(parents=True, exist_ok=True)
        self.requests = JsonlWriter(run_dir / "requests.jsonl")
        self.sessions = JsonlWriter(run_dir / "sessions.jsonl")
        self.proxy = DecisionLog(run_dir / "proxy.jsonl", run_id, policy, clock)
        self.poll = JsonlWriter(run_dir / "metrics" / "poll.jsonl")

    def write_config(self, cfg: dict[str, Any]) -> None:
        """Save the resolved configuration as ``config.yaml``.

        Args:
            cfg: Configuration passed to safe dump.
        """
        (self.run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    def write_prometheus(self, server: str, tag: str, counters: dict[str, float]) -> None:
        """Save one worker's counters in the Prometheus text format that ``analysis.metrics`` parses.

        Args:
            server: Server text.
            tag: Tag text.
            counters: Counters used by this function.
        """
        lines = [f"{name} {value}" for name, value in sorted(counters.items())]
        (self.run_dir / "metrics" / f"{server}_{tag}.prom").write_text("\n".join(lines) + "\n")

    def close(self) -> None:
        """Close every log."""
        for writer in (self.requests, self.sessions, self.poll):
            writer.close()
        self.proxy.close()


def _every(interval: float, action: Any) -> ControllerEvent:
    """Compute the every.

    Args:
        interval: Interval as a number.
        action: Action used by this function.

    Returns:
        The Controller Event.
    """

    def tick(t: float) -> list[BaseEvent]:
        """Compute the tick.

        Args:
            t: T passed to action.

        Returns:
            The tick.
        """
        action(t)
        return [ControllerEvent(t + interval, tick)]

    return ControllerEvent(0.0, tick)


def _counters(cluster: Cluster, name: str) -> dict[str, float]:
    """Compute the counters.

    Args:
        cluster: Cluster whose replicas is read.
        name: Name text.

    Returns:
        Vllm:num preemptions total, vllm:nixl bytes transferred sum, and vllm:kv evicted blocks total.
    """
    scheduler = cluster.replicas[name]
    imported = sum(link.bytes_transferred for (_, dst), link in cluster.links.items() if dst == name)
    return {
        "vllm:num_preemptions_total": float(scheduler.num_preemptions),
        "vllm:nixl_bytes_transferred_sum": float(imported),
        "vllm:kv_evicted_blocks_total": float(scheduler.kv.num_evicted_blocks),
    }


def simulate(settings: SimSettings, opts: ReplayOptions, plans: list[SessionPlan], run_dir: Path) -> dict[str, Any]:
    """Run the simulation and write every run-directory log.

    Args:
        settings: Validated simulator settings.
        opts: Replay options from the same configuration.
        plans: Planned sessions in replay order.
        run_dir: Output directory without an earlier run's logs; it is created if needed.

    Returns:
        The replay summary, which is also written to ``replay_summary.json``.
    """
    duration = opts.duration_s
    assert duration is not None
    cluster = Cluster(settings.cluster)

    sim: Simulator | None = None
    log = RunLog(run_dir, opts.run_id, settings.policy, lambda: sim.time if sim is not None else 0.0)
    log.write_config(settings.cfg)
    try:
        proxy = SimProxy(settings, cluster, log.proxy)
        replayer = SimReplayer(opts, proxy, log.requests, log.sessions)
        sim = Simulator(cluster, proxy, time_limit=duration)

        def poll(t: float) -> None:
            """Record KV-cache and queue gauges for every replica.

            Args:
                t: Simulation time of this sample, in seconds.
            """
            for name, scheduler in cluster.replicas.items():
                log.poll.write(
                    {
                        "t": t,
                        "server": name,
                        "vllm:kv_cache_usage_perc": scheduler.kv.usage,
                        "vllm:num_requests_running": float(scheduler.num_running),
                        "vllm:num_requests_waiting": float(scheduler.num_waiting),
                        "vllm:num_preemptions_total": float(scheduler.num_preemptions),
                    }
                )

        for name in cluster.replicas:
            log.write_prometheus(name, "before", dict.fromkeys(_counters(cluster, name), 0.0))
        sim.add_events(replayer.schedule(plans))
        sim.add_events([_every(settings.load_log_s, proxy.sample_load), _every(settings.poll_s, poll)])
        sim.run()

        end = sim.time
        proxy.drain(end)
        for name in cluster.replicas:
            log.write_prometheus(name, "after", _counters(cluster, name))
    finally:
        log.close()

    interval = replayer.arrival_interval
    window = opts.measurement_window_s

    summary: dict[str, Any] = {
        "run_id": opts.run_id,
        "mode": opts.mode,
        "n_sessions": len(replayer.finished),
        "n_ok": len(replayer.finished),
        "n_failed": 0,
        "t_start": 0.0,
        "t_end": end,
        "duration_s": end,
        "arrival_interval": interval,
        "duration_limit_s": duration,
        "n_scheduled": interval["n_sessions"],
        "n_started": replayer.started,
        "n_censored": replayer.started - len(replayer.finished),
        "n_not_started": len(plans) - replayer.started,
    }

    if window is not None:
        start = interval["t_first"]
        complete = end >= start + window[1]
        summary["measurement_window"] = [start + bound for bound in window] if complete else None
    write_json(run_dir / "replay_summary.json", summary)
    return summary


def _parser() -> argparse.ArgumentParser:
    """Compute the parser.

    Returns:
        The p.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="base or archived run configuration (default deploy/config.yaml)")
    p.add_argument("--env", help="environment overlay under deploy/env")
    p.add_argument("--policy", help="proxy policy")
    p.add_argument("--sessions", help="session JSONL to replay")

    p.add_argument("--set", dest="overrides", action="append", default=[], help="KEY.PATH=VALUE override")
    p.add_argument("--run-id", help="run ID (default: timestamp, policy and seed)")
    p.add_argument("--out", type=Path, help="run directory (default runs/sim/RUN_ID)")
    p.add_argument("--plan-only", action="store_true", help="validate the settings and plan the sessions, then stop")
    return p


def main(argv: list[str] | None = None) -> int:
    """Simulate one run and summarize it.

    Args:
        argv: Command-line arguments passed to parse arguments.

    Returns:
        Zero.
    """
    args = _parser().parse_args(argv)
    overrides = list(args.overrides)
    if args.policy:
        overrides.append(f"proxy.policy={args.policy}")
    if args.sessions:
        overrides.append(f"replay.sessions_file={args.sessions}")

    cfg = load_run_config(args.config, overrides, args.env)
    settings = build_settings(cfg)
    seed = cfg["replay"].get("seed", 0)
    run_id = args.run_id or f"{datetime.now(UTC):%Y%m%d-%H%M%S}-sim-{settings.policy}-s{seed}"
    cfg["run_id"] = run_id
    opts = ReplayOptions.from_config(cfg, run_id)

    started = wall.monotonic()
    plans, report = build_plans(opts)
    print(f"planned {report['n_planned']} sessions in {wall.monotonic() - started:.1f} s", file=sys.stderr)
    if args.plan_only:
        print(json.dumps(report, indent=2, default=float))
        return 0

    run_dir = args.out or REPO_ROOT / "runs" / "sim" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "plan_report.json", report)
    write_json(
        run_dir / "run_meta.json",
        {"run_id": run_id, "simulated": True, "argv": sys.argv, "git_commit": git_commit(), "env": cfg.get("env")},
    )

    started = wall.monotonic()
    summary = simulate(settings, opts, plans, run_dir)
    elapsed = wall.monotonic() - started

    analysis_dir = run_dir / "analysis"
    analysis_dir.mkdir(exist_ok=True)
    write_json(analysis_dir / "summary.json", summarize_run(run_dir))
    write_json(run_dir / "run_status.json", {"ok": True, "simulated": True, "wall_s": elapsed})
    print(f"simulated {summary['duration_s']:.0f} s in {elapsed:.1f} s: {run_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
