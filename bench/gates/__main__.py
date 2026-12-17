"""Run one hardware gate from the command line.

Example:
    uv run python -m bench.gates bringup --env 4090
    uv run python -m bench.gates nixl_same_gpu --env 4090
    uv run python -m bench.gates pd_correctness --env 4090
    uv run python -m bench.gates output_equivalence --env 4090
    uv run python -m bench.gates functional_runs --env 4090 --sample swe=EVAL.jsonl
    uv run python -m bench.gates interference --micro-dir runs/micro/a100
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from bench.environments import ENVIRONMENTS, RUNPOD, BenchmarkEnvironment
from bench.gates.bringup import run_bringup, run_nixl_same_gpu
from bench.gates.deployment import gate_config
from bench.gates.pd_correctness import CHECKS, run_pd_correctness
from bench.gates.replays import run_functional_runs, run_output_equivalence
from bench.gates.scores import score_interference, score_link, score_retention, score_staging_gain
from bench.gates.verdict import RESULTS_DIR, overall, write_verdict
from common.config import REPO_ROOT, load_config, resolve_path
from deploy import launch

# Gates whose verdict is reported but never fails the command or blocks later work.

NONBLOCKING = frozenset({"output_equivalence", "staging_gain"})


def _samples(items: list[str]) -> dict[str, Path]:
    """Handle the samples.

    Args:
        items: Items.

    Returns:
        The computed result.

    Raises:
        SystemExit: Raised when this operation fails.
    """
    out = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep:
            raise SystemExit(f"--sample must look like NAME=PATH, got {item!r}")
        out[name] = Path(path)
    return out


def _parser() -> argparse.ArgumentParser:
    """Build the gate command parser.

    Returns:
        The computed result.
    """
    parser = argparse.ArgumentParser(
        prog="python -m bench.gates", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "gate",
        choices=[
            "bringup",
            "nixl_same_gpu",
            "pd_correctness",
            "output_equivalence",
            "functional_runs",
            "retention",
            "interference",
            "link",
            "staging_gain",
        ],
    )

    parser.add_argument("--env", default=None)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--checks", default=",".join(CHECKS), help="comma-separated P/D correctness checks")
    parser.add_argument("--run-root", type=Path, default=None, help="default runs/gates/<gate>-<time>")
    parser.add_argument("--results-dir", type=Path, default=None)

    parser.add_argument(
        "--sample", action="append", default=[], metavar="NAME=EVAL.jsonl", help="functional-run trace sample"
    )
    parser.add_argument("--sample-sessions", type=int, default=2)
    parser.add_argument(
        "--samples-only", action="store_true", help="functional_runs: skip the fixture runs validated on another host"
    )
    parser.add_argument("--micro-dir", type=Path, default=None)

    parser.add_argument("--thresholds", type=Path, default=None)
    parser.add_argument("--target-b", type=int, default=16)
    parser.add_argument("--transfer-checks", action="store_true", help="bringup: also run the P-to-D and D-to-P checks")
    parser.add_argument("--dry-run", action="store_true", help="print the worker commands and exit")
    return parser


def _print_dry_run(env: str | None, overrides: list[str]) -> None:
    """Print worker commands for the single-GPU and P/D gate deployments.

    Args:
        env: Env.
        overrides: Overrides.
    """
    for deployment in ("single", "pd"):
        print(f"## {deployment}")
        launch.up(gate_config(env, deployment, overrides), Path("/dev/null"), dry_run=True)


def _pd_payload(parser: argparse.ArgumentParser, args: argparse.Namespace, run_root: Path) -> tuple[str, dict]:
    """Run the selected P/D checks and return the overall verdict.

    Args:
        parser: Parser.
        args: Args.
        run_root: Run root.

    Returns:
        The computed result.
    """
    selected = set(args.checks.split(","))
    if unknown := selected - set(CHECKS):
        parser.error(f"unknown checks {sorted(unknown)}; choose from {', '.join(CHECKS)}")
    checks = run_pd_correctness(args.env, selected, run_root, args.set)
    payload = {"env": args.env, "run_root": run_root, "checks": checks}
    return overall(checks), payload


def _score_staging(parser: argparse.ArgumentParser, args: argparse.Namespace, micro: Path) -> tuple[str, dict]:
    """Score staging gain, or reject a run that has no thresholds table.

    Args:
        parser: Parser.
        args: Args.
        micro: Micro.

    Returns:
        The computed result.
    """
    thresholds = args.thresholds or resolve_path(load_config(env=args.env)["cost"]["thresholds_file"])
    if thresholds is None:
        parser.error("staging_gain requires a thresholds table")
    return score_staging_gain(micro / "resume" / "resume.csv", thresholds, args.target_b)


def _run_gate(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    run_root: Path,
    micro: Path,
    profile: BenchmarkEnvironment | None,
) -> tuple[str, dict]:
    """Run the selected gate and return its verdict and payload.

    Args:
        parser: Parser.
        args: Args.
        run_root: Run root.
        micro: Micro.
        profile: Profile.

    Returns:
        The computed result.
    """
    g = args.gate
    if g == "bringup":
        transfer_checks = args.transfer_checks or (profile is not None and profile.cross_gpu)
        return run_bringup(args.env, run_root, args.set, transfer_checks)
    if g == "nixl_same_gpu":
        verdict, payload = run_nixl_same_gpu(args.env, run_root, args.set)
        payload["env"] = args.env
        return verdict, payload

    if g == "pd_correctness":
        return _pd_payload(parser, args, run_root)
    if g == "output_equivalence":
        return run_output_equivalence(args.env, run_root, args.set)
    if g == "functional_runs":
        return run_functional_runs(
            args.env, run_root, args.set, _samples(args.sample), args.sample_sessions, samples_only=args.samples_only
        )

    if g == "retention":
        return score_retention(micro / "resume" / "retention.csv", 16)
    if g == "interference":
        return score_interference(micro / "interference" / "interference.csv")
    if g == "link":
        transfer_env = micro / "transfer" / "env.json"
        return score_link(micro / "link" / "link_probe.json", micro / "transfer" / "transfer.csv", transfer_env)
    return _score_staging(parser, args, micro)


def main(argv: list[str] | None = None) -> int:
    """Run one gate and return 0 on pass, probe, pending or a nonblocking gate's result.

    Args:
        argv: Argv.

    Returns:
        The computed result.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    run_root = args.run_root or REPO_ROOT / "runs" / "gates" / f"{args.gate}-{time.strftime('%Y%m%d-%H%M%S')}"
    if args.dry_run:
        _print_dry_run(args.env, args.set)
        return 0
    profile: BenchmarkEnvironment | None = ENVIRONMENTS.get(args.env)
    micro = args.micro_dir or REPO_ROOT / (profile or RUNPOD).micro_dir

    verdict, payload = _run_gate(parser, args, run_root, micro, profile)
    runs_dir = profile.runs_dir if profile else None
    default_results = REPO_ROOT / runs_dir / "gates" if runs_dir else RESULTS_DIR
    write_verdict(args.gate, verdict, payload, args.results_dir or default_results)
    return 0 if verdict in ("pass", "probe", "pending") or args.gate in NONBLOCKING else 1


if __name__ == "__main__":
    sys.exit(main())
