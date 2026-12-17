"""Compare simulated runs with the archived live runs they repeat.

For each archived run directory, the simulator replays the run's own
``config.yaml`` and the archived ``summary.json`` is compared with the
simulated one. Runs that share a trace and seed reuse one session plan.

    uv run python -m sim.validate results/.../trials-c16/* --out runs/sim/validate

``--set`` applies to every run. Prints a Markdown table per run and writes
``validation.json`` under ``--out``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from analysis.metrics import summarize_run
from replayer.options import ReplayOptions
from replayer.planning import build_plans
from replayer.session import SessionPlan
from sim.config import build_settings, load_run_config
from sim.run import simulate
from sim.runlog import write_json

METRICS = (
    ("resume TTFT p50 (s)", ("resume_ttft_s", "p50")),
    ("resume TTFT p90 (s)", ("resume_ttft_s", "p90")),
    ("resume TTFT mean (s)", ("resume_ttft_s", "mean")),
    ("TPOT p50 (s)", ("tpot_s", "p50")),
    ("TPOT p90 (s)", ("tpot_s", "p90")),
    ("output tok/s", ("throughput_output_tok_s",)),
    ("requests", ("n_requests",)),
    ("mean decode batch", ("run_checks", "mean_b_window")),
)

METRICS += (
    ("decoder KV mean", ("run_checks", "d_kv_usage_avg")),
    ("decoder KV peak", ("run_checks", "d_kv_usage_peak")),
    ("decoder preemptions", ("run_checks", "d_preemptions")),
    ("resume prefix hit mean", ("prefix_hit_ratio_resume", "mean")),
)


def _get(summary: dict[str, Any], path: tuple[str, ...]) -> Any:
    """Return the value.

    Args:
        summary: Summary used by this function.
        path: Path walked one key at a time.

    Returns:
        The get.
    """
    value: Any = summary
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def compare(live: dict[str, Any], simulated: dict[str, Any]) -> dict[str, Any]:
    """Return the compared metrics, route counts and staging dispositions of both runs.

    Args:
        live: Live passed to get.
        simulated: Simulated passed to get.

    Returns:
        Metrics, routes, and staging.
    """
    rows = {}
    for label, path in METRICS:
        a, b = _get(live, path), _get(simulated, path)
        error = b / a - 1 if isinstance(a, int | float) and isinstance(b, int | float) and a else None
        rows[label] = {"live": a, "sim": b, "rel_error": error}

    return {
        "metrics": rows,
        "routes": {"live": live.get("routes"), "sim": simulated.get("routes")},
        "staging": {
            "live": _get(live, ("staging", "final_states")),
            "sim": _get(simulated, ("staging", "final_states")),
        },
    }


def _fmt(value: Any) -> str:
    """Compute the fmt.

    Args:
        value: Value used by this function.

    Returns:
        The formatted text.
    """
    if isinstance(value, float):
        return f"{value:.4g}"
    return "" if value is None else str(value)


def render(name: str, result: dict[str, Any]) -> str:
    """Return one run's comparison as Markdown.

    Args:
        name: Name text.
        result: Result used by this function.

    Returns:
        The sum.
    """
    lines = [f"### {name}", "", "| Metric | Live | Simulated | Relative error |", "|---|---:|---:|---:|"]
    for label, row in result["metrics"].items():
        error = f"{row['rel_error']:+.1%}" if row["rel_error"] is not None else ""
        lines.append(f"| {label} | {_fmt(row['live'])} | {_fmt(row['sim'])} | {error} |")
    lines.append(f"| routes | {result['routes']['live']} | {result['routes']['sim']} | |")

    lines.append(f"| staging | {result['staging']['live']} | {result['staging']['sim']} | |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Simulate each archived run and print the comparisons.

    Args:
        argv: Command-line arguments passed to parse arguments.

    Returns:
        Zero.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+", help="archived run directories with config.yaml and summary.json")
    p.add_argument("--set", dest="overrides", action="append", default=[], help="KEY.PATH=VALUE override")

    p.add_argument(
        "--out", type=Path, default=Path("runs/sim/validate"), help="output root; each run directory is replaced"
    )

    args = p.parse_args(argv)

    plans: dict[tuple[Any, ...], list[SessionPlan]] = {}
    results = {}
    for run in args.runs:
        live = json.loads((run / "summary.json").read_text())
        cfg = load_run_config(run / "config.yaml", args.overrides)
        cfg["run_id"] = run_id = f"sim-{run.name}"
        opts = ReplayOptions.from_config(cfg, run_id)

        key = (opts.sessions_file, opts.seed, opts.tokenizer, opts.max_model_len, opts.margin_tokens, opts.num_sessions)
        if key not in plans:
            plans[key], _ = build_plans(opts)

        run_dir = args.out / run.parent.name / run.name
        shutil.rmtree(run_dir, ignore_errors=True)
        simulate(build_settings(cfg), opts, plans[key], run_dir)
        simulated = summarize_run(run_dir)
        (run_dir / "analysis").mkdir(exist_ok=True)
        write_json(run_dir / "analysis" / "summary.json", simulated)
        write_json(run_dir / "run_status.json", {"ok": True, "simulated": True})

        write_json(run_dir / "run_meta.json", {"run_id": run_id, "simulated": True, "reference": str(run)})

        results[str(run)] = compare(live, simulated)
        print(render(f"{run.parent.name}/{run.name}", results[str(run)]))

    write_json(args.out / "validation.json", {"overrides": args.overrides, "runs": results})
    return 0


if __name__ == "__main__":
    sys.exit(main())
