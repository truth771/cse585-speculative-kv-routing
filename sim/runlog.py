"""Write a simulated run in the run-directory format of ``deploy.run``.

Times are on the simulated clock, which starts at zero when the replay
starts. Analysis uses only differences and the arrival interval in
``replay_summary.json``, so it reads simulated and live runs the same way.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from common.util import JsonlWriter
from proxy.records import DecisionLog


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
