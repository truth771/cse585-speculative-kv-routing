"""Find the arrival rates that give each target mean decode batch under the baseline.

The sweep starts at the rate Little's law gives for ``start_b`` and multiplies
it by ``grid_factor`` until the highest target is bracketed or D fails its
capacity check. The rate for each target is interpolated log-linearly and
confirmed by one run within 10% of the target with a passing capacity check.
A noise check repeats one confirmed point at two more seeds and reports the
coefficient of variation of p90 resume TTFT.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from bench.matrix.cells import expand, run_cells
from bench.matrix.dryplan import dryplan, plan_inputs
from bench.matrix.inputs import experiment, resolve_workload
from common.config import REPO_ROOT, deployment_instances, load_config, pd_worker_names, resolve_path


def run_summary(runs_root: Path, exp: str, run_id: str) -> dict[str, Any]:
    """Load a finished run's summary.

    Args:
        runs_root: Runs root.
        exp: Exp.
        run_id: Run id.

    Returns:
        The computed result.
    """
    return json.loads((runs_root / exp / run_id / "analysis" / "summary.json").read_text())


def mean_b(summary: dict[str, Any]) -> float | None:
    """Return the middle-half mean decode batch of a run.

    Args:
        summary: Summary.

    Returns:
        The computed result.
    """
    return (summary.get("run_checks") or {}).get("mean_b_window")


def interpolate_rate(points: list[tuple[float, float]], target: float) -> float | None:
    """Interpolate the rate for a target mean b, log-linearly between bracketing points.

    Args:
        points: Points.
        target: Target.

    Returns:
        The computed result.
    """
    points = sorted(points)
    for (r0, b0), (r1, b1) in zip(points, points[1:], strict=False):
        if (b0 - target) * (b1 - target) <= 0 and b0 != b1:
            fraction = (target - b0) / (b1 - b0)
            return float(math.exp(math.log(r0) + fraction * (math.log(r1) - math.log(r0))))
    return None


def littles_law_rate(plans: list, target_b: float, decode_gap_s: float) -> float:
    """Estimate the arrival rate whose sessions keep ``target_b`` decodes active on D.

    Args:
        plans: Plans.
        target_b: Target b.
        decode_gap_s: Decode gap s.

    Returns:
        The computed result.
    """
    tokens = [sum(t.max_tokens for t in p.turns) + p.final_max_tokens for p in plans]
    return target_b / (float(np.mean(tokens)) * decode_gap_s)


def _pilot_cell(
    spec: dict[str, Any],
    exp_name: str,
    sweep_exp: dict[str, Any],
    plan: dict[str, Any],
    runs_root: Path,
    env: str | None,
    dry_run: bool,
    workload: str,
    label: str,
    rate: float,
    seed: int,
) -> tuple[str, dict[str, Any] | None]:
    """Run one pilot cell and return its run id and summary.

    Args:
        spec: Spec.
        exp_name: Exp name.
        sweep_exp: Sweep exp.
        plan: Plan.
        runs_root: Runs root.
        env: Env.
        dry_run: Dry run.
        workload: Workload.
        label: Label.
        rate: Rate.
        seed: Seed.

    Returns:
        The computed result.
    """
    spec_local = {
        **spec,
        "experiments": {exp_name: {**sweep_exp, "workloads": [workload], "rates": {label: rate}, "seeds": [seed]}},
    }
    [cell] = expand(spec_local, exp_name, plan, runs_root, allow_uncalibrated=True)
    [result] = run_cells([cell], env, plan, runs_root, dry_run=dry_run)
    if dry_run or not result["ok"]:
        return result["run_id"], None

    return result["run_id"], run_summary(runs_root, exp_name, result["run_id"])


def pilot(
    spec: dict[str, Any], exp_name: str, env: str | None, runs_root: Path, inputs_dir: Path, *, dry_run: bool
) -> dict[str, Any]:
    """Run the rate sweep, rate confirmation and noise check; write the load points file.

    Args:
        spec: Spec.
        exp_name: Exp name.
        env: Env.
        runs_root: Runs root.
        inputs_dir: Inputs dir.
        dry_run: Dry run.

    Returns:
        The computed result.
    """
    exp = experiment(spec, exp_name)
    targets = spec["targets"]
    plan = dryplan(spec, exp_name, inputs_dir, allow_uncalibrated=True)
    sweep_exp = {"policies": ["upstream_offload"], "workloads": exp["workloads"], "seeds": [0], "rates": {}}
    out: dict[str, Any] = {"experiment": exp_name, "workloads": {}, "noise": None}
    instances = deployment_instances(load_config(env=env, overrides=["deployment=pd"]))
    _, decoders = pd_worker_names(instances)

    for workload in exp["workloads"]:
        plans, _ = plan_inputs(
            spec, resolve_workload(spec, workload, inputs_dir), (spec.get("session_counts") or {}).get(workload)
        )
        rate = littles_law_rate(plans, exp.get("start_b", 4) * len(decoders), exp.get("decode_gap_s", 0.025))
        sweep: list[dict[str, Any]] = []
        wanted = [targets[lp] for lp in exp["load_points"]]

        for step in range(exp.get("max_rates", 6)):
            run_id, summary = _pilot_cell(
                spec, exp_name, sweep_exp, plan, runs_root, env, dry_run, workload, f"sweep{step}", rate, 0
            )
            checks = (summary or {}).get("run_checks") or {}

            sweep.append(
                {
                    "rate": rate,
                    "run_id": run_id,
                    "mean_b": mean_b(summary or {}),
                    "capacity_ok": checks.get("capacity_ok"),
                }
            )

            measured = [s["mean_b"] for s in sweep if s["mean_b"] is not None]
            if checks.get("capacity_ok") is False or (measured and max(measured) >= max(wanted)):
                break
            rate *= exp.get("grid_factor", 2.0)

        entry: dict[str, Any] = {"sweep": sweep, "session_count": (spec.get("session_counts") or {}).get(workload)}
        points = [(s["rate"], s["mean_b"]) for s in sweep if s["mean_b"] is not None]
        for load_point in exp["load_points"]:
            target = targets[load_point]
            rate_lp = interpolate_rate(points, target)
            if rate_lp is None:
                best = max(points, key=lambda p: p[1], default=(None, None))

                entry[load_point] = {
                    "rate": None,
                    "target_b": target,
                    "highest_verified": best[0],
                    "mean_b": best[1],
                    "confirmed": False,
                }
                continue

            run_id, summary = _pilot_cell(
                spec, exp_name, sweep_exp, plan, runs_root, env, dry_run, workload, load_point, rate_lp, 0
            )
            checks = (summary or {}).get("run_checks") or {}
            measured = mean_b(summary or {})
            confirmed = (
                measured is not None and abs(measured - target) <= 0.1 * target and bool(checks.get("capacity_ok"))
            )

            entry[load_point] = {
                "rate": rate_lp,
                "target_b": target,
                "mean_b": measured,
                "mean_b_full": checks.get("mean_b_full"),
                "d_kv_usage_peak": checks.get("d_kv_usage_peak"),
                "d_preemptions": checks.get("d_preemptions"),
                "sessions": ((summary or {}).get("sessions") or {}).get("n"),
                "run_id": run_id,
                "confirmed": confirmed,
            }

        out["workloads"][workload] = entry

    noise_wl, noise_lp = str(exp.get("noise_workload")), str(exp.get("noise_load_point"))
    noise_rate = ((out["workloads"].get(noise_wl) or {}).get(noise_lp) or {}).get("rate")
    if noise_rate is not None:
        p90 = []
        first = out["workloads"][noise_wl][noise_lp]["run_id"]
        runs = [first]

        for seed in exp.get("noise_seeds", [1, 2]):
            run_id, _ = _pilot_cell(
                spec, exp_name, sweep_exp, plan, runs_root, env, dry_run, noise_wl, noise_lp, noise_rate, seed
            )
            runs.append(run_id)
        if not dry_run:
            for run_id in runs:
                p90.append(run_summary(runs_root, exp_name, run_id)["resume_ttft_s"]["p90"])

        cv = float(np.std(p90, ddof=1) / np.mean(p90)) if len(p90) > 1 else None
        out["noise"] = {"runs": runs, "p90_resume_ttft_s": p90, "cv": cv, "above_5pct": cv is not None and cv > 0.05}

    return out


def write_load_points(spec: dict[str, Any], result: dict[str, Any]) -> Path:
    """Write the confirmed rates for the policy matrix to the load points file.

    Args:
        spec: Spec.
        result: Result.

    Returns:
        The computed result.
    """
    path = resolve_path(spec["load_points_file"]) or REPO_ROOT / "bench" / "load_points.yaml"
    data = {"generated_by": f"bench.matrix pilot {result['experiment']}", "time": time.time(), **result}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path
