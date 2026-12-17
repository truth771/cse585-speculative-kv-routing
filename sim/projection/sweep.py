"""Run simulated points: projected layouts, sensitivity variants and repeats of live trials.

Each run directory is ``runs/LABEL/VARIANT/cSESSIONS-POLICY-sSEED`` under the output
directory. A finished run keeps ``resumes.json``, the per-resume fields the analysis needs,
and ``analysis.json``, and is skipped when the sweep is repeated.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from analysis.metrics import summarize_run
from replayer.options import ReplayOptions
from replayer.planning import build_plans
from replayer.session import SessionPlan
from sim.config import build_settings, load_run_config
from sim.projection.build import RunInputs
from sim.run import simulate

BASE_VARIANT = "base"
# One session plan covers the whole trace and takes about 10 GB, so at most this many are held at once.
MAX_PLANS_IN_MEMORY = 4
_PLANS: dict[int, list[SessionPlan]] = {}


@dataclass(frozen=True)
class Point:
    """One simulated run.

    ``config`` is the run configuration the point starts from. ``inputs`` replaces its
    workers, calibration and routing table with a projected layout's; a repeat of a live
    trial has none and keeps the trial's own.
    """

    label: str
    variant: str
    config: Path
    sets: tuple[str, ...]
    sessions: int
    policy: str
    seed: int
    gpus: int

    inputs: RunInputs | None = None

    def run_dir(self, out: Path) -> Path:
        """Where the run writes its files.

        Args:
            out: Filesystem path of the out.

        Returns:
            The scaled value.
        """
        return out / "runs" / self.label / self.variant / f"c{self.sessions}-{self.policy}-s{self.seed}"


def run_config(point: Point) -> dict[str, Any]:
    """The point's run configuration.

    Args:
        point: Point whose policy is read.

    Returns:
        The configuration.
    """
    sets = [
        "paths.hf_home=null",
        f"proxy.policy={point.policy}",
        f"replay.max_in_flight={point.sessions}",
        f"replay.seed={point.seed}",
    ]

    inputs = point.inputs

    if inputs is not None:
        sets += [f"sim.calibration={inputs.calibration}", f"cost.thresholds_file={inputs.thresholds}"]

        if inputs.allreduce_bytes_per_s is not None:
            sets.append(f"sim.allreduce_bytes_per_s={inputs.allreduce_bytes_per_s:.6e}")

    cfg = load_run_config(point.config, [*sets, *point.sets])

    if inputs is None:
        return cfg

    layout = inputs.layout
    instances: dict[str, Any] = {}
    capacity: dict[str, int] = {}
    for i in range(layout.n_p):
        name = "P" if i == 0 else f"P{i + 1}"
        args = {"scheduling-policy": "priority", "tensor-parallel-size": layout.tp_p}
        instances[name] = {"kv_role": "kv_producer", "serve_args": args}
        capacity[name] = layout.cap_p

    for i in range(layout.n_d):
        name = "D" if i == 0 else f"D{i + 1}"
        instances[name] = {"kv_role": "kv_consumer", "serve_args": {"tensor-parallel-size": layout.tp_d}}
        capacity[name] = layout.cap_d
    cfg["deployments"]["pd"]["instances"] = instances
    cfg["sim"]["kv_capacity_tokens"] = capacity
    return cfg


def resume_rows(run_dir: Path) -> list[list[Any]]:
    """Per scored resume: session, turn, tool return from the start, TTFT, route, P and D phase times, P miss.

    Phase times run from sending to the worker to its first chunk; a resume without a
    prefill phase has a P phase time of zero. The P miss is the prefix, excluding the new
    tokens, that P had to compute; it is null without a prefill phase.

    Args:
        run_dir: Filesystem path of the run directory.

    Returns:
        The rows.
    """
    t0 = json.loads((run_dir / "replay_summary.json").read_text())["t_start"]
    returns = {}
    for line in (run_dir / "requests.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["request_kind"] == "resume" and r["error"] is None and r["t_tool_return"] is not None:
            key = (r["session_id"], r["turn_idx"])
            returns[key] = (r["t_tool_return"] - t0, r["t_first_token"] - r["t_tool_return"], r["new_tokens"])
    rows = []

    for line in (run_dir / "proxy.jsonl").read_text().splitlines():
        e = json.loads(line)
        key = (e.get("session_id"), e.get("turn_idx"))
        if e["event"] != "request" or e.get("request_kind") != "resume" or key not in returns:
            continue
        t_return, ttft, new_tokens = returns[key]
        prefill = [ph for ph in e["phases"] if ph["role"] == "prefill" and ph["t_first_chunk"] is not None]
        decode = e["phases"][-1]

        p_s = sum(ph["t_first_chunk"] - ph["t_send"] for ph in prefill)
        d_s = decode["t_first_chunk"] - decode["t_send"]
        miss = max(0, prefill[0]["prompt_tokens"] - new_tokens - prefill[0]["cached_tokens"]) if prefill else None
        rows.append([*key, t_return, ttft, e["route"], p_s, d_s, miss])
    return rows


def _job(args: tuple[Point, Path]) -> str:
    """Compute the job.

    Args:
        args: Arguments used by this function.

    Returns:
        The job.
    """
    point, out = args
    run_dir = point.run_dir(out)
    if (run_dir / "resumes.json").exists():
        return str(run_dir)
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    cfg = run_config(point)
    opts = ReplayOptions.from_config(cfg, run_dir.name)

    simulate(build_settings(cfg), opts, _PLANS[point.seed], run_dir)
    (run_dir / "analysis.json").write_text(json.dumps(summarize_run(run_dir), default=float))
    (run_dir / "resumes.json").write_text(json.dumps(resume_rows(run_dir)))
    return str(run_dir)


def run_points(points: list[Point], out: Path, processes: int) -> None:
    """Simulate every point not yet finished.

    Seeds run in groups small enough that their session plans fit in memory, and as large
    as the pool needs to stay busy. The forked workers share the plans. The largest runs
    start first so the pool drains evenly.

    Args:
        points: Points used by this function.
        out: Out passed to run directory.
        processes: Processes passed to Pool.
    """
    todo = [p for p in points if not (p.run_dir(out) / "resumes.json").exists()]
    done = len(points) - len(todo)
    seeds = sorted({p.seed for p in todo})
    per_seed = max(1, len(todo) // max(1, len(seeds)))
    group = min(MAX_PLANS_IN_MEMORY, max(1, processes // per_seed))
    for start in range(0, len(seeds), group):
        chosen = set(seeds[start : start + group])
        batch = sorted((p for p in todo if p.seed in chosen), key=lambda p: -p.sessions * p.gpus)

        _PLANS.clear()
        for seed in chosen:
            sample = next(p for p in batch if p.seed == seed)
            _PLANS[seed], _ = build_plans(ReplayOptions.from_config(run_config(sample), "plan"))
        with mp.get_context("fork").Pool(processes) as pool:
            for finished in pool.imap_unordered(_job, [(p, out) for p in batch]):
                done += 1
                print(f"{done}/{len(points)} {finished}", file=sys.stderr, flush=True)
