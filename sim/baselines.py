"""Simulate and compare placement, policy, and P/D-split baselines over multiple seeds.

Runs Qwen3-8B on the calibrated four-A100 setup (``1p3d`` and rebalanced ``2p2d``)
across placement and routing policies (``decode_inline``, ``upstream_offload``,
``reactive``, ``oracle``, and online ``predictive`` predictors), reusing one session
plan per seed and summarizing both standalone metrics and paired comparisons against
``reactive`` and across P/D splits.

Example:
    uv run --locked python -m sim.baselines --out runs/sim/baselines \
        --archive results/sim-baselines-2026-12-17
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import shutil
import statistics as st
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from analysis.metrics import summarize_run
from common.config import REPO_ROOT
from common.util import git_commit
from replayer.options import ReplayOptions
from replayer.planning import build_plans
from replayer.session import SessionPlan
from sim.config import build_settings, load_run_config
from sim.projection.analyze import OFFLOADED, STAGED, load_resumes, pooled_interval, seed_interval
from sim.projection.sweep import MAX_PLANS_IN_MEMORY, resume_rows
from sim.run import simulate, write_json

DEFAULT_CONFIG = (
    REPO_ROOT
    / "results"
    / "copilot-vastai-8b-2026-12-05"
    / "trials-c16-same-route"
    / "20261206-052654-pd-oracle-ls1-s0"
    / "config.yaml"
)
DEFAULT_SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)
WINDOW_S = (180.0, 600.0)

LAYOUT_SETS: dict[str, tuple[str, ...]] = {
    "1p3d": (),
    "2p2d": (
        "deployments.pd.instances.D3.kv_role=kv_producer",
        "deployments.pd.instances.D3.serve_args.scheduling-policy=priority",
    ),
}

POLICY_SETS: dict[str, tuple[str, ...]] = {
    "decode_inline": ("proxy.policy=decode_inline",),
    "upstream_offload": ("proxy.policy=upstream_offload",),
    "reactive": ("proxy.policy=reactive",),
    "oracle": ("proxy.policy=oracle",),
    "predictive_empirical": ("proxy.policy=predictive", "predictor.name=baseline_empirical"),
    "predictive_gbdt": ("proxy.policy=predictive", "predictor.name=classic_gbdt"),
}

_PLANS: dict[int, list[SessionPlan]] = {}


@dataclass(frozen=True)
class BaselinePoint:
    """Identify one simulated baseline run."""

    layout: str
    policy: str
    seed: int
    sessions: int
    config: Path
    extra_sets: tuple[str, ...] = ()

    def run_dir(self, out: Path) -> Path:
        """Return the output directory for this run."""
        return out / "runs" / self.layout / f"c{self.sessions}-{self.policy}-s{self.seed}"


def build_point_config(point: BaselinePoint) -> dict[str, Any]:
    """Build the resolved simulator configuration for one baseline run.

    Args:
        point: Baseline run specification.

    Returns:
        Merged configuration dictionary ready for ``build_settings``.
    """
    sets = [
        "paths.hf_home=null",
        f"replay.max_in_flight={point.sessions}",
        f"replay.seed={point.seed}",
        *LAYOUT_SETS[point.layout],
        *POLICY_SETS[point.policy],
        *point.extra_sets,
    ]
    return load_run_config(point.config, sets)


def _run_job(args: tuple[BaselinePoint, Path]) -> str:
    """Execute one baseline run in a forked worker process."""
    point, out = args
    run_dir = point.run_dir(out)
    if (run_dir / "resumes.json").exists() and (run_dir / "analysis.json").exists():
        return str(run_dir)
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    cfg = build_point_config(point)
    opts = ReplayOptions.from_config(cfg, run_dir.name)
    simulate(build_settings(cfg), opts, _PLANS[point.seed], run_dir)
    (run_dir / "analysis.json").write_text(json.dumps(summarize_run(run_dir), default=float))
    (run_dir / "resumes.json").write_text(json.dumps(resume_rows(run_dir)))
    return str(run_dir)


def run_sweep(points: list[BaselinePoint], out: Path, processes: int) -> None:
    """Simulate every incomplete baseline point, sharing one session plan per seed.

    Args:
        points: Runs to simulate.
        out: Root directory for simulated run artifacts.
        processes: Worker pool size.
    """
    todo = [
        p
        for p in points
        if not ((p.run_dir(out) / "resumes.json").exists() and (p.run_dir(out) / "analysis.json").exists())
    ]
    done = len(points) - len(todo)
    if not todo:
        return
    seeds = sorted({p.seed for p in todo})
    per_seed = max(1, len(todo) // max(1, len(seeds)))
    group = min(MAX_PLANS_IN_MEMORY, max(1, processes // per_seed))
    for start in range(0, len(seeds), group):
        chosen = set(seeds[start : start + group])
        batch = [p for p in todo if p.seed in chosen]
        _PLANS.clear()
        for seed in sorted(chosen):
            sample = next(p for p in batch if p.seed == seed)
            _PLANS[seed], _ = build_plans(ReplayOptions.from_config(build_point_config(sample), "plan"))
        with mp.get_context("fork").Pool(min(processes, len(batch))) as pool:
            for finished in pool.imap_unordered(_run_job, [(p, out) for p in batch]):
                done += 1
                print(f"{done}/{len(points)} {finished}", file=sys.stderr, flush=True)


def _pair_runs(base_dir: Path, cand_dir: Path, window: tuple[float, float]) -> dict[str, Any]:
    """Pair scored resumes between a baseline run and candidate run on the same seed."""
    base = load_resumes(base_dir)
    cand = load_resumes(cand_dir)
    keys = sorted(k for k in base.keys() & cand.keys() if window[0] <= base[k].t_return < window[1])
    if not keys:
        return {"n_pairs": 0, "diffs_ms": [], "geo_change": math.nan, "mean_change": math.nan, "staged_turns": []}

    diffs_ms = [1000.0 * (cand[k].ttft - base[k].ttft) for k in keys]
    geo_change = math.exp(st.mean(math.log(cand[k].ttft / base[k].ttft) for k in keys)) - 1.0
    mean_change = st.mean(cand[k].ttft - base[k].ttft for k in keys) / st.mean(base[k].ttft for k in keys)
    staged_turns = [
        (
            1000.0 * (cand[k].ttft - base[k].ttft),
            1000.0 * (cand[k].p_s - base[k].p_s),
            1000.0 * (cand[k].d_s - base[k].d_s),
        )
        for k in keys
        if base[k].route == OFFLOADED and cand[k].route == STAGED
    ]
    return {
        "n_pairs": len(keys),
        "diffs_ms": diffs_ms,
        "geo_change": geo_change,
        "mean_change": mean_change,
        "staged_turns": staged_turns,
    }


def _funnel_counts(run_dir: Path) -> dict[str, int]:
    """Count tool-call staging decisions and skip reasons from ``proxy.jsonl``."""
    reasons: Counter[str] = Counter()
    log = run_dir / "proxy.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            event = json.loads(line)
            if event.get("event") == "tool_call":
                reasons[str(event.get("reason") or "unknown")] += 1
    staged = reasons["staged"]
    wait_short = reasons["wait_too_short"]
    p_busy = reasons["p_inflight_cap"]
    m_zero = reasons["m_zero"]
    skipped_above = wait_short + p_busy + m_zero
    return {
        "tool_calls_total": sum(reasons.values()),
        "tc_non_tool": reasons["non_tool"],
        "tc_below_threshold": reasons["below_threshold"],
        "tc_cold_start": reasons["cold_start"],
        "tc_above_threshold": staged + skipped_above,
        "tc_staged": staged,
        "tc_wait_too_short": wait_short,
        "tc_p_inflight_cap": p_busy,
        "tc_m_zero": m_zero,
    }


def _seed_metrics(run_dir: Path) -> dict[str, Any]:
    """Extract compact per-seed metrics from ``analysis.json`` and ``proxy.jsonl``."""
    s = json.loads((run_dir / "analysis.json").read_text())
    rc = s["run_checks"]
    res = s["resume_ttft_s"]
    tpot = s["tpot_s"]
    routes = s.get("routes") or {}
    st_summary = s.get("staging") or {}
    states = st_summary.get("final_states") or {}
    used = int(states.get("USED", 0))
    unused = int(states.get("UNUSED", 0))
    fallback = int(states.get("FALLBACK", 0))
    abandoned = int(states.get("ABANDONED", 0))
    dispatched = used + unused + fallback + abandoned
    return {
        "resume_ttft_p50_ms": float(res["p50"]) * 1000.0,
        "resume_ttft_mean_ms": float(res["mean"]) * 1000.0,
        "resume_ttft_p90_ms": float(res["p90"]) * 1000.0,
        "tpot_p50_ms": float(tpot["p50"]) * 1000.0,
        "tpot_p90_ms": float(tpot["p90"]) * 1000.0,
        "output_tok_s": float(s["throughput_output_tok_s"]),
        "mean_b_window": float(rc["mean_b_window"]),
        "d_kv_usage_avg": float(rc["d_kv_usage_avg"]),
        "d_kv_usage_peak": float(rc["d_kv_usage_peak"]),
        "d_preemptions": int(rc["d_preemptions"]),
        "routes_d": int(routes.get("D", 0)),
        "routes_p_d": int(routes.get("P>D", 0)),
        "routes_staged": int(routes.get("Pstaged>D", 0)),
        "warmups_dispatched": dispatched,
        "warmups_used": used,
        "warmups_unused": unused,
        "warmups_fallback": fallback,
        "warmups_abandoned": abandoned,
        "wasted_compute_tokens": int(st_summary.get("wasted_compute_tokens", 0)),
        **_funnel_counts(run_dir),
    }


def _aggregate_group(
    layout: str,
    policy: str,
    seeds: Sequence[int],
    sessions: int,
    out: Path,
    window: tuple[float, float],
) -> dict[str, Any]:
    """Summarize standalone metrics and paired differences vs ``reactive`` for one group."""
    per_seed = []
    paired_seeds = []
    for seed in seeds:
        cand_dir = BaselinePoint(layout, policy, seed, sessions, DEFAULT_CONFIG).run_dir(out)
        base_dir = BaselinePoint(layout, "reactive", seed, sessions, DEFAULT_CONFIG).run_dir(out)
        per_seed.append({"seed": seed, **_seed_metrics(cand_dir)})
        if policy != "reactive" and (base_dir / "resumes.json").exists():
            paired_seeds.append(_pair_runs(base_dir, cand_dir, window))

    row: dict[str, Any] = {
        "layout": layout,
        "policy": policy,
        "sessions": sessions,
        "seeds": len(seeds),
    }
    mean_keys = (
        "resume_ttft_p50_ms",
        "resume_ttft_mean_ms",
        "resume_ttft_p90_ms",
        "tpot_p50_ms",
        "tpot_p90_ms",
        "output_tok_s",
        "mean_b_window",
        "d_kv_usage_avg",
        "d_kv_usage_peak",
    )
    for key in mean_keys:
        vals = [float(r[key]) for r in per_seed]
        row[key] = st.mean(vals)
        row[f"{key}_ci"] = list(seed_interval(vals))

    sum_keys = (
        "d_preemptions",
        "routes_d",
        "routes_p_d",
        "routes_staged",
        "warmups_dispatched",
        "warmups_used",
        "warmups_unused",
        "warmups_fallback",
        "warmups_abandoned",
        "wasted_compute_tokens",
        "tool_calls_total",
        "tc_non_tool",
        "tc_below_threshold",
        "tc_cold_start",
        "tc_above_threshold",
        "tc_staged",
        "tc_wait_too_short",
        "tc_p_inflight_cap",
        "tc_m_zero",
    )
    for key in sum_keys:
        row[f"{key}_mean"] = st.mean(r[key] for r in per_seed)
        row[f"{key}_total"] = sum(r[key] for r in per_seed)

    skipped_above = row["tc_wait_too_short_total"] + row["tc_p_inflight_cap_total"] + row["tc_m_zero_total"]
    row["tc_wait_too_short_share_of_skipped"] = (
        row["tc_wait_too_short_total"] / skipped_above if skipped_above else None
    )
    row["tc_p_inflight_cap_share_of_skipped"] = (
        row["tc_p_inflight_cap_total"] / skipped_above if skipped_above else None
    )

    if paired_seeds:
        all_diffs = [d for p in paired_seeds for d in p["diffs_ms"]]
        staged = [t for p in paired_seeds for t in p["staged_turns"]]
        row["vs_reactive"] = {
            "pairs": sum(p["n_pairs"] for p in paired_seeds),
            "paired_median_ms": st.median(all_diffs) if all_diffs else math.nan,
            "paired_median_ci_ms": list(pooled_interval([p["diffs_ms"] for p in paired_seeds])),
            "geo_change": st.mean(p["geo_change"] for p in paired_seeds),
            "geo_change_ci": list(seed_interval([p["geo_change"] for p in paired_seeds])),
            "mean_change": st.mean(p["mean_change"] for p in paired_seeds),
            "mean_change_ci": list(seed_interval([p["mean_change"] for p in paired_seeds])),
            "staged_turns": len(staged),
            "staged_turn_median_ms": st.median(t[0] for t in staged) if staged else None,
            "staged_turn_median_ci_ms": (
                list(pooled_interval([[t[0] for t in p["staged_turns"]] for p in paired_seeds])) if staged else None
            ),
            "staged_turn_mean_ms": st.mean(t[0] for t in staged) if staged else None,
            "staged_turn_p_phase_ms": st.median(t[1] for t in staged) if staged else None,
            "staged_turn_d_phase_ms": st.median(t[2] for t in staged) if staged else None,
        }
    else:
        row["vs_reactive"] = None

    row["per_seed"] = per_seed
    return row


def _compare_splits(
    policies: Sequence[str],
    seeds: Sequence[int],
    sessions: int,
    out: Path,
    window: tuple[float, float],
) -> list[dict[str, Any]]:
    """Pair ``2p2d`` against ``1p3d`` for each policy on identical seeds."""
    rows = []
    for policy in policies:
        paired = []
        for seed in seeds:
            d1 = BaselinePoint("1p3d", policy, seed, sessions, DEFAULT_CONFIG).run_dir(out)
            d2 = BaselinePoint("2p2d", policy, seed, sessions, DEFAULT_CONFIG).run_dir(out)
            if (d1 / "resumes.json").exists() and (d2 / "resumes.json").exists():
                paired.append(_pair_runs(d1, d2, window))
        if not paired:
            continue
        all_diffs = [d for p in paired for d in p["diffs_ms"]]
        rows.append(
            {
                "policy": policy,
                "pairs": sum(p["n_pairs"] for p in paired),
                "paired_median_ms": st.median(all_diffs) if all_diffs else math.nan,
                "paired_median_ci_ms": list(pooled_interval([p["diffs_ms"] for p in paired])),
                "geo_change": st.mean(p["geo_change"] for p in paired),
                "geo_change_ci": list(seed_interval([p["geo_change"] for p in paired])),
                "mean_change": st.mean(p["mean_change"] for p in paired),
                "mean_change_ci": list(seed_interval([p["mean_change"] for p in paired])),
            }
        )
    return rows


def _write_csv(path: Path, groups: list[dict[str, Any]]) -> None:
    """Write a flat CSV table of aggregated group metrics."""
    fieldnames = [
        "layout",
        "policy",
        "sessions",
        "seeds",
        "resume_ttft_p50_ms",
        "resume_ttft_mean_ms",
        "resume_ttft_p90_ms",
        "tpot_p50_ms",
        "tpot_p90_ms",
        "output_tok_s",
        "mean_b_window",
        "d_kv_usage_avg",
        "d_kv_usage_peak",
        "d_preemptions_total",
        "routes_d_mean",
        "routes_p_d_mean",
        "routes_staged_mean",
        "warmups_dispatched_mean",
        "warmups_used_mean",
        "tc_above_threshold_mean",
        "tc_wait_too_short_mean",
        "tc_p_inflight_cap_mean",
        "tc_wait_too_short_share_of_skipped",
        "vs_reactive_geo_change",
        "vs_reactive_geo_ci_lo",
        "vs_reactive_geo_ci_hi",
        "vs_reactive_paired_median_ms",
        "vs_reactive_staged_turns",
        "vs_reactive_staged_median_ms",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for g in groups:
            vr = g.get("vs_reactive") or {}
            ci = vr.get("geo_change_ci") or [None, None]
            writer.writerow(
                {
                    "layout": g["layout"],
                    "policy": g["policy"],
                    "sessions": g["sessions"],
                    "seeds": g["seeds"],
                    "resume_ttft_p50_ms": round(g["resume_ttft_p50_ms"], 3),
                    "resume_ttft_mean_ms": round(g["resume_ttft_mean_ms"], 3),
                    "resume_ttft_p90_ms": round(g["resume_ttft_p90_ms"], 3),
                    "tpot_p50_ms": round(g["tpot_p50_ms"], 3),
                    "tpot_p90_ms": round(g["tpot_p90_ms"], 3),
                    "output_tok_s": round(g["output_tok_s"], 3),
                    "mean_b_window": round(g["mean_b_window"], 3),
                    "d_kv_usage_avg": round(g["d_kv_usage_avg"], 4),
                    "d_kv_usage_peak": round(g["d_kv_usage_peak"], 4),
                    "d_preemptions_total": g["d_preemptions_total"],
                    "routes_d_mean": round(g["routes_d_mean"], 2),
                    "routes_p_d_mean": round(g["routes_p_d_mean"], 2),
                    "routes_staged_mean": round(g["routes_staged_mean"], 2),
                    "warmups_dispatched_mean": round(g["warmups_dispatched_mean"], 2),
                    "warmups_used_mean": round(g["warmups_used_mean"], 2),
                    "tc_above_threshold_mean": round(g["tc_above_threshold_mean"], 2),
                    "tc_wait_too_short_mean": round(g["tc_wait_too_short_mean"], 2),
                    "tc_p_inflight_cap_mean": round(g["tc_p_inflight_cap_mean"], 2),
                    "tc_wait_too_short_share_of_skipped": (
                        round(g["tc_wait_too_short_share_of_skipped"], 4)
                        if g.get("tc_wait_too_short_share_of_skipped") is not None
                        else ""
                    ),
                    "vs_reactive_geo_change": round(vr["geo_change"], 5) if vr else "",
                    "vs_reactive_geo_ci_lo": round(ci[0], 5) if ci[0] is not None else "",
                    "vs_reactive_geo_ci_hi": round(ci[1], 5) if ci[1] is not None else "",
                    "vs_reactive_paired_median_ms": round(vr["paired_median_ms"], 3) if vr else "",
                    "vs_reactive_staged_turns": vr.get("staged_turns", "") if vr else "",
                    "vs_reactive_staged_median_ms": (
                        round(vr["staged_turn_median_ms"], 3)
                        if vr and vr.get("staged_turn_median_ms") is not None
                        else ""
                    ),
                }
            )


def _fmt_pct(val: float) -> str:
    """Format a fractional change as a signed percentage."""
    return f"{val * 100:+.1f}%"


def _fmt_ci_pct(ci: Sequence[float]) -> str:
    """Format a fractional 95% interval as signed percentages."""
    return f"[{ci[0] * 100:+.1f}%, {ci[1] * 100:+.1f}%]"


def _render_markdown(summary: dict[str, Any]) -> str:
    """Render a concise Markdown summary table for stdout or archival."""
    lines = [
        "| Layout | Policy | Resume TTFT p50 | Mean | p90 | TPOT p50"
        " | Output tok/s | D KV avg (peak) | Preempts | vs reactive geo [95% CI] |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for g in summary["groups"]:
        vr = g["vs_reactive"]
        vs_str = f"{_fmt_pct(vr['geo_change'])} {_fmt_ci_pct(vr['geo_change_ci'])}" if vr else "baseline"
        lines.append(
            f"| {g['layout']} | `{g['policy']}` | {g['resume_ttft_p50_ms']:.1f} ms | "
            f"{g['resume_ttft_mean_ms']:.1f} ms | {g['resume_ttft_p90_ms']:.1f} ms | "
            f"{g['tpot_p50_ms']:.2f} ms | {g['output_tok_s']:.1f} | "
            f"{g['d_kv_usage_avg'] * 100:.1f}% ({g['d_kv_usage_peak'] * 100:.1f}%) | "
            f"{g['d_preemptions_total']} | {vs_str} |"
        )
    if summary["split_2p2d_vs_1p3d"]:
        lines += [
            "",
            "### 2P:2D vs 1P:3D (same policy, paired over seeds)",
            "",
            "| Policy | Pairs | Paired TTFT median [95% CI]"
            " | All-resume geomean change [95% CI] | All-resume mean change [95% CI] |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in summary["split_2p2d_vs_1p3d"]:
            mci = row["paired_median_ci_ms"]
            lines.append(
                f"| `{row['policy']}` | {row['pairs']} | {row['paired_median_ms']:+.1f} ms "
                f"[{mci[0]:+.1f}, {mci[1]:+.1f}] | {_fmt_pct(row['geo_change'])} {_fmt_ci_pct(row['geo_change_ci'])} | "
                f"{_fmt_pct(row['mean_change'])} {_fmt_ci_pct(row['mean_change_ci'])} |"
            )
    return "\n".join(lines) + "\n"


def _parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="reference run configuration")
    p.add_argument("--layouts", nargs="+", choices=tuple(LAYOUT_SETS), default=list(LAYOUT_SETS))
    p.add_argument("--policies", nargs="+", choices=tuple(POLICY_SETS), default=list(POLICY_SETS))
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    p.add_argument("--sessions", type=int, default=16, help="replay.max_in_flight")
    p.add_argument("--processes", type=int, default=16, help="parallel worker processes")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "sim" / "baselines", help="run output directory")
    p.add_argument("--archive", type=Path, help="optional directory to copy compact summary.json and baselines.csv")
    p.add_argument("--set", dest="overrides", action="append", default=[], help="extra KEY.PATH=VALUE override")
    return p


def main(argv: list[str] | None = None) -> int:
    """Run the baseline sweep and write compact summary artifacts.

    Args:
        argv: Optional argument list.

    Returns:
        Exit status code (0 on success).
    """
    args = _parser().parse_args(argv)
    points = [
        BaselinePoint(layout, policy, seed, args.sessions, args.config, tuple(args.overrides))
        for layout in args.layouts
        for policy in args.policies
        for seed in args.seeds
    ]
    run_sweep(points, args.out, args.processes)

    groups = [
        _aggregate_group(layout, policy, args.seeds, args.sessions, args.out, WINDOW_S)
        for layout in args.layouts
        for policy in args.policies
    ]
    split_cmp = (
        _compare_splits(args.policies, args.seeds, args.sessions, args.out, WINDOW_S)
        if set(args.layouts) >= {"1p3d", "2p2d"}
        else []
    )
    summary: dict[str, Any] = {
        "git_commit": git_commit(),
        "config": str(args.config.relative_to(REPO_ROOT))
        if args.config.is_relative_to(REPO_ROOT)
        else str(args.config),
        "sessions": args.sessions,
        "seeds": list(args.seeds),
        "window_s": list(WINDOW_S),
        "layouts": list(args.layouts),
        "policies": list(args.policies),
        "groups": groups,
        "split_2p2d_vs_1p3d": split_cmp,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "summary.json", summary)
    _write_csv(args.out / "baselines.csv", groups)
    if args.archive is not None:
        args.archive.mkdir(parents=True, exist_ok=True)
        write_json(args.archive / "summary.json", summary)
        _write_csv(args.archive / "baselines.csv", groups)

    print(_render_markdown(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
