"""Run the projection study: ``python -m sim.projection STAGE --out DIR``.

``validate`` repeats the live trial pairs in ``study.yaml`` with every sweep seed. ``grid``
simulates every layout at every load, policy and seed. ``sensitivity`` simulates the
sensitivity points with each variant. These skip finished runs, so an interrupted sweep
resumes. ``analyze`` pairs and judges every finished point and writes ``validation.md``,
``report.md`` and their JSON. See sim/README.md#projections.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sim.projection.analyze import PointResult, analyze, judge, sensitivity_signs, write_report
from sim.projection.build import build_inputs
from sim.projection.study import POLICIES, STUDY_FILE, Study, load_study
from sim.projection.sweep import BASE_VARIANT, Point, run_points

LIVE_VARIANT = "live"


def validation_points(study: Study) -> list[Point]:
    """Each live trial pair with every sweep seed, from the trials' own configurations.

    Args:
        study: Study whose trials is read.

    Returns:
        The points.
    """
    points = []
    for trial in study.trials.values():
        for policy in POLICIES:
            run = trial.reactive if policy == "reactive" else trial.oracle
            for seed in study.seeds:
                config = run / "config.yaml"
                points.append(Point(trial.name, LIVE_VARIANT, config, (), trial.sessions, policy, seed, trial.gpus))
    return points


def grid_points(study: Study, inputs_dir: Path) -> list[Point]:
    """Every layout at every load, policy and seed.

    Args:
        study: Study whose layouts is read.
        inputs_dir: Inputs directory passed to build inputs.

    Returns:
        The points.
    """
    points = []
    for layout in study.layouts.values():
        inputs = build_inputs(study, layout, None, inputs_dir)
        for per_gpu in layout.loads_per_gpu:
            for policy in POLICIES:
                for seed in study.seeds:
                    sessions = per_gpu * layout.gpus

                    points.append(
                        Point(
                            layout.label,
                            BASE_VARIANT,
                            study.reference_config,
                            (),
                            sessions,
                            policy,
                            seed,
                            layout.gpus,
                            inputs,
                        )
                    )

    return points


def sensitivity_points(study: Study, inputs_dir: Path) -> list[Point]:
    """The sensitivity points with each variant.

    Args:
        study: Study whose sensitivity points is read.
        inputs_dir: Inputs directory passed to build inputs.

    Returns:
        The points.
    """
    points = []
    for label, per_gpu in study.sensitivity_points:
        layout = study.layouts[label]
        for variant in study.variants.values():
            inputs = build_inputs(study, layout, variant, inputs_dir)
            for policy in POLICIES:
                for seed in study.seeds:
                    sessions = per_gpu * layout.gpus

                    points.append(
                        Point(
                            label,
                            variant.name,
                            study.reference_config,
                            variant.sets,
                            sessions,
                            policy,
                            seed,
                            layout.gpus,
                            inputs,
                        )
                    )

    return points


def validation_report(study: Study, points: list[PointResult], out: Path) -> str:
    """Compare each trial's simulated staged-turn effect with the live one.

    Args:
        study: Study whose trials is read.
        points: Points used by this function.
        out: Filesystem path of the out.

    Returns:
        The sum.
    """
    rows = []

    lines = [
        "| Trial | Live staged-turn median ms (pairs) | Simulated median ms [95% CI] | Seed medians ms "
        "| Staged turns | Lost warm-ups | dP / dD ms |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]

    by_label = {p.layout: p for p in points if p.variant == LIVE_VARIANT}

    for trial in study.trials.values():
        p = by_label.get(trial.name)

        if p is None:
            continue

        seeds = ", ".join(f"{m:+.0f}" for m in p.turn_seed_medians_ms)

        rows.append(
            {"trial": trial.name, "live_ms": trial.staged_turn_median_ms, "sim_seed_medians_ms": p.turn_seed_medians_ms}
        )

        lines.append(
            f"| {trial.name} | {trial.staged_turn_median_ms:+.0f} ({trial.staged_turns}) "
            f"| {p.turn_median_ms:+.0f} [{p.turn_median_ci_ms[0]:+.0f}, {p.turn_median_ci_ms[1]:+.0f}] "
            f"| {seeds} | {p.turns} | {p.lost_share:.0%} "
            f"| {p.turn_p_phase_ms:+.0f} / {p.turn_d_phase_ms:+.0f} |"
        )

    (out / "validation_trials.json").write_text(json.dumps(rows, indent=1))
    return "\n".join(lines) + "\n"


def main() -> None:
    """Parse the command line and run one stage of the study."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("validate", "grid", "sensitivity", "analyze"))
    parser.add_argument("--out", type=Path, required=True, help="Study output directory")
    parser.add_argument("--study", type=Path, default=STUDY_FILE, help="Study specification")
    args = parser.parse_args()
    study = load_study(args.study)
    inputs_dir = args.out / "inputs"

    if args.stage == "validate":
        run_points(validation_points(study), args.out, study.processes)
    elif args.stage == "grid":
        run_points(grid_points(study, inputs_dir), args.out, study.processes)
    elif args.stage == "sensitivity":
        run_points(sensitivity_points(study, inputs_dir), args.out, study.processes)
    else:
        points = analyze(args.out / "runs", study.gpus_by_label(), study.window_s)

        judge(points, study.overload_factor, study.growing_factor, study.max_decoder_kv)
        live = [p for p in points if p.variant == LIVE_VARIANT]
        projected = [p for p in points if p.variant != LIVE_VARIANT]
        (args.out / "validation.md").write_text(validation_report(study, live, args.out))
        (args.out / "report.md").write_text(write_report(projected, args.out, "points"))

        (args.out / "sensitivity.json").write_text(json.dumps(sensitivity_signs(projected), indent=1))
        print((args.out / "validation.md").read_text())
        print((args.out / "report.md").read_text())


if __name__ == "__main__":
    main()
