"""Run an experiment command: bundle, dryplan, plan, status, run or pilot.

``dryplan`` writes ``runs/<experiment>/dryplan.json``. ``run`` writes
``runs/<experiment>/matrix_status.json``. ``pilot`` writes the load points file.

Example:
    uv run python -m bench.matrix bundle swe --accepted ACCEPTED.jsonl --validation VALIDATION.json
    uv run python -m bench.matrix dryplan core
    uv run python -m bench.matrix plan core --env runpod
    uv run python -m bench.matrix pilot pilot --env runpod
    uv run python -m bench.matrix run core --env runpod
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from bench.environments import ENVIRONMENTS
from bench.matrix.cells import decide, expand, run_cells
from bench.matrix.dryplan import dryplan
from bench.matrix.inputs import EXPERIMENTS, load_experiments
from bench.matrix.pilot import pilot, write_load_points
from common.config import REPO_ROOT, load_config, resolve_path
from common.util import sha256_file


def bundle(args: argparse.Namespace, spec: dict[str, Any]) -> int:
    """Verify an accepted trace file and write the split bundle for one workload.

    Args:
        args: Args.
        spec: Spec.

    Returns:
        The computed result.

    Raises:
        SystemExit: Raised when this operation fails.
    """
    from analysis import _predictor_traces, predictor_split

    entry = spec["workloads"][args.workload]
    out_dir = resolve_path(entry["bundle"]) or Path(entry["bundle"])
    accepted_sha = sha256_file(args.accepted)
    validation = json.loads(args.validation.read_text())
    if validation.get("accepted_sha256") != accepted_sha:
        raise SystemExit(f"{args.accepted} does not match accepted_sha256 in {args.validation}")

    if args.sums is not None:
        listed = {line.split()[-1].lstrip("*"): line.split()[0] for line in args.sums.read_text().splitlines() if line}
        name = next((k for k in listed if k.endswith(f"accepted/{args.accepted.name}")), None)
        if name is None or listed[name] != accepted_sha:
            raise SystemExit(f"{args.accepted} is not listed with its digest in {args.sums}")
    out_dir.mkdir(parents=True, exist_ok=True)
    replay = spec["replay"]

    settings = _predictor_traces.ReplaySettings(
        max_model_len=replay["max_model_len"], margin_tokens=replay["margin_tokens"], filler_seed=replay["filler_seed"]
    )
    split = predictor_split.write_split(
        args.accepted, entry["benchmark"], out_dir, settings, eval_jsonl=out_dir / "eval.jsonl"
    )

    record = {
        "workload": args.workload,
        "benchmark": entry["benchmark"],
        "accepted": str(args.accepted),
        "source_sha256": split["source_sha256"],
        "validation": str(args.validation),
        "validation_sha256": sha256_file(args.validation),
        "sha256sums": str(args.sums) if args.sums else None,
        "train_sessions": len(split["train"]),
        "eval_sessions": len(split["eval"]),
    }

    (out_dir / "bundle.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    return 0


def _parser() -> argparse.ArgumentParser:
    """Build the matrix command parser.

    Returns:
        The computed result.
    """
    parser = argparse.ArgumentParser(
        prog="python -m bench.matrix", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--experiments", type=Path, default=EXPERIMENTS)
    parser.add_argument("--runs-root", type=Path, default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bundle", help="verify accepted traces and write a split bundle")

    b.add_argument("workload")
    b.add_argument("--accepted", type=Path, required=True)
    b.add_argument("--validation", type=Path, required=True)
    b.add_argument("--sums", type=Path, default=None, help="the archive's SHA256SUMS")
    for name in ("dryplan", "plan", "run", "pilot", "status"):
        p = sub.add_parser(name)
        p.add_argument("experiment")
        p.add_argument("--env", default=None)

        p.add_argument("--allow-uncalibrated", action="store_true", help="dry runs only")
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--max-cells", type=int, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run a matrix command.

    Args:
        argv: Argv.

    Returns:
        The computed result.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    spec = load_experiments(args.experiments)
    if args.cmd == "bundle":
        return bundle(args, spec)
    profile = ENVIRONMENTS.get(args.env)
    profile_runs = profile.runs_dir if profile else None
    default_runs = REPO_ROOT / (profile_runs or "runs")

    if profile_runs and args.experiments.resolve() == EXPERIMENTS:
        spec["thresholds"] = load_config(env=args.env)["cost"]["thresholds_file"]
        spec["load_points_file"] = str(default_runs / "load_points.yaml")
    runs_root = args.runs_root or default_runs
    inputs_dir = runs_root / args.experiment / "inputs"
    if args.cmd == "pilot":
        result = pilot(spec, args.experiment, args.env, runs_root, inputs_dir, dry_run=args.dry_run)

        if not args.dry_run:
            print(f"[matrix] wrote {write_load_points(spec, result)}")
        print(json.dumps(result, indent=2, default=str))
        return 0

    plan = dryplan(spec, args.experiment, inputs_dir, allow_uncalibrated=args.allow_uncalibrated)
    (runs_root / args.experiment).mkdir(parents=True, exist_ok=True)
    (runs_root / args.experiment / "dryplan.json").write_text(json.dumps(plan, indent=2, default=str) + "\n")
    if args.cmd == "dryplan":
        print(json.dumps(plan, indent=2, default=str))
        return 0

    cells = expand(spec, args.experiment, plan, runs_root, allow_uncalibrated=args.allow_uncalibrated)
    cells = cells[: args.max_cells]
    if args.cmd in ("plan", "status"):
        for cell in cells:
            d = decide(cell, args.env, plan, runs_root)
            label = "reuse" if d.reuse else f"run ({d.reason})"
            print(f"{d.run_id}\t{label}")
        print(f"[matrix] {len(cells)} cells")

        if args.cmd == "plan" and cells:
            first = decide(cells[0], args.env, plan, runs_root)
            print("# deploy.run command for the first cell:")
            print(
                f"uv run python -m deploy.run --config runs/{args.experiment}/.pending/{first.run_id}.yaml "
                f"--run-id {first.run_id} --experiment {args.experiment} "
                f"--meta-file runs/{args.experiment}/.pending/{first.run_id}.meta.json"
            )

        return 0

    results = run_cells(cells, args.env, plan, runs_root, dry_run=args.dry_run)
    (runs_root / args.experiment / "matrix_status.json").write_text(json.dumps(results, indent=2) + "\n")
    failed = [r for r in results if not r["ok"] and not args.dry_run]
    print(f"[matrix] {len(results)} cells, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
