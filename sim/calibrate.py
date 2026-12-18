"""Fit the simulator's free overheads to one archived live run.

The simulator takes every rate and size from the calibration JSON and the run
configuration. Its free parameters are the decode iteration overhead and the
per-token request overhead. This command simulates the reference run's
configuration over a grid of both, then scores each point by the mean absolute
relative error of the reference summary's resume TTFT and TPOT medians and means.

    uv run python -m sim.calibrate RUN --decode-overhead-s 0.006 0.008 --request-overhead-s-per-token 5e-6 1e-5

Sessions are planned once. Every grid point writes a run directory under
``--out`` so that its summary can be inspected.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from analysis.metrics import summarize_run
from common.util import write_json
from replayer.options import ReplayOptions
from replayer.planning import build_plans
from sim.config import build_settings, load_run_config
from sim.run import simulate

TARGETS = (("resume_ttft_s", "p50"), ("resume_ttft_s", "mean"), ("tpot_s", "p50"), ("tpot_s", "mean"))


def score(reference: dict[str, Any], simulated: dict[str, Any]) -> dict[str, float]:
    """Return each target's relative error and their mean absolute value as ``loss``.

    Args:
        reference: Reference used by this function.
        simulated: Simulated used by this function.

    Returns:
        Loss.
    """
    errors = {f"{metric}.{stat}": simulated[metric][stat] / reference[metric][stat] - 1 for metric, stat in TARGETS}
    return {**errors, "loss": sum(abs(e) for e in errors.values()) / len(errors)}


def main(argv: list[str] | None = None) -> int:
    """Simulate the grid and print the points sorted by loss.

    Args:
        argv: Command-line arguments passed to parse arguments.

    Returns:
        Zero.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference", type=Path, help="archived run directory with config.yaml and summary.json")
    p.add_argument("--decode-overhead-s", type=float, nargs="+", required=True)
    p.add_argument("--request-overhead-s-per-token", type=float, nargs="+", required=True)

    p.add_argument("--set", dest="overrides", action="append", default=[], help="KEY.PATH=VALUE override")
    p.add_argument(
        "--out",
        type=Path,
        default=Path("runs/sim/calibrate"),
        help="output root; each grid point directory is replaced",
    )
    args = p.parse_args(argv)

    summary_path = args.reference / "summary.json"
    if not summary_path.exists():
        summary_path = args.reference / "analysis" / "summary.json"
    reference = json.loads(summary_path.read_text())

    cfg = load_run_config(args.reference / "config.yaml", args.overrides)
    opts = ReplayOptions.from_config(cfg, "calibrate")
    plans, _ = build_plans(opts)

    rows = []

    for decode_s, per_token_s in itertools.product(args.decode_overhead_s, args.request_overhead_s_per_token):
        overrides = [*args.overrides, f"sim.decode_overhead_s={decode_s:.6e}"]

        # PyYAML reads exponents without a decimal point, such as 5e-06, as strings.
        overrides.append(f"sim.request_overhead_s_per_token={per_token_s:.6e}")
        point = load_run_config(args.reference / "config.yaml", overrides)

        run_dir = args.out / f"d{decode_s:g}-t{per_token_s:g}"
        shutil.rmtree(run_dir, ignore_errors=True)
        run_id = run_dir.name
        point["run_id"] = run_id
        simulate(build_settings(point), ReplayOptions.from_config(point, run_id), plans, run_dir)
        summary = summarize_run(run_dir)
        (run_dir / "analysis").mkdir(exist_ok=True)
        write_json(run_dir / "analysis" / "summary.json", summary)

        rows.append(
            {"decode_overhead_s": decode_s, "request_overhead_s_per_token": per_token_s, **score(reference, summary)}
        )

    rows.sort(key=lambda row: row["loss"])
    columns = list(rows[0])
    print("  ".join(f"{c:>28}" for c in columns))
    for row in rows:
        print("  ".join(f"{row[c]:>28.4g}" for c in columns))
    write_json(args.out / "grid.json", {"reference": str(args.reference), "rows": rows})
    return 0


if __name__ == "__main__":
    sys.exit(main())
