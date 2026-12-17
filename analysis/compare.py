"""Pair policy runs with their references and estimate differences with cluster-bootstrap intervals.

Each policy run is compared with a reference run of the same workload, load
point and seed:

| Reference | Compared policies |
|---|---|
| ``upstream_offload`` | every other policy |
| ``reactive`` | ``stage_always``, ``predictive``, ``oracle`` |
| ``stage_always`` | ``predictive`` |

- Per resume (resume TTFT): pairs keyed by (session copy, turn).
- Per session (completion time, mean TPOT): pairs keyed by session copy.
- Per run (victim-gap ratio, NIXL bytes, wasted staging): one value per seed.

Seeds are pooled within each workload and load point. The 95% intervals come
from a cluster bootstrap that resamples source sessions, so every copy, turn
and seed of a source session moves together. Per-seed point estimates are
reported alongside. Log ratios use only positive pairs, and every statistic
reports its pair count.

Runs whose ``run_status.json`` is not ok are not paired. Runs that failed the
capacity check are excluded from the primary comparison, and their lost pairs
are reported. The SLO-attainment extension uses each (workload, load point,
seed) ``upstream_offload`` run's p50 resume TTFT per append bucket and p50 TPOT.

``uv run python -m analysis.compare runs/core [--out runs/core-compare]``
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis.metrics import RESUME_KINDS, load_requests, load_sessions, run_config
from analysis.run_checks import load_window

REFERENCES: dict[str, list[str]] = {
    "upstream_offload": ["decode_inline", "reactive", "stage_always", "predictive", "oracle"],
    "reactive": ["stage_always", "predictive", "oracle"],
    "stage_always": ["predictive"],
}
SLO_FACTORS = (1.5, 2.0, 3.0)
BOOTSTRAP = 2000


@dataclass
class Run:
    """One completed run and its identifying cell.

    Attributes:
        run_dir: Run directory.
        workload: Workload key.
        load_point: Load point name.
        seed: Replay seed.
        policy: Policy name.
        ok: Whether ``run_status.json`` passed.
        capacity_ok: The capacity check, or None if not measured.
        summary: ``analysis/summary.json``.
    """

    run_dir: Path
    workload: str
    load_point: str
    seed: int

    policy: str
    ok: bool
    capacity_ok: bool | None
    summary: dict[str, Any]

    @property
    def group(self) -> tuple[str, str, int]:
        """Return the (workload, load point, seed) pairing key."""
        return (self.workload, self.load_point, self.seed)


def load_runs(exp_dir: Path) -> list[Run]:
    """Load every run directory with a status and summary; the newest attempt per cell wins.

    Args:
        exp_dir: Experiment directory whose glob is read.

    Returns:
        The loaded runs.
    """
    found: dict[tuple, Run] = {}
    for status_path in sorted(exp_dir.glob("*/run_status.json"), key=lambda p: p.stat().st_mtime):
        run_dir = status_path.parent
        meta = json.loads((run_dir / "run_meta.json").read_text())
        summary_path = run_dir / "analysis" / "summary.json"

        if not summary_path.exists():
            continue
        status = json.loads(status_path.read_text())
        summary = json.loads(summary_path.read_text())
        cell = meta.get("cell") or {}
        cfg = run_config(run_dir)

        run = Run(
            run_dir=run_dir,
            workload=cell.get("workload", "unknown"),
            load_point=cell.get("load_point", "unknown"),
            seed=int(cell.get("seed", cfg.get("replay", {}).get("seed", 0))),
            policy=cell.get("policy") or cfg.get("proxy", {}).get("policy"),
            ok=bool(status.get("ok")),
            capacity_ok=(summary.get("run_checks") or {}).get("capacity_ok"),
            summary=summary,
        )

        key = (*run.group, run.policy)

        if run.ok or key not in found:
            found[key] = run
    return list(found.values())


def source_session(replay_id: str) -> str:
    """Return the trace session of a replay copy (``id#k`` -> ``id``).

    Args:
        replay_id: Replay identifier text.

    Returns:
        The source session.
    """
    return str(replay_id).split("#", 1)[0]


def resume_frame(run_dir: Path) -> pd.DataFrame:
    """Return successful resumes, restricted to the measurement window for capped trials.

    Args:
        run_dir: Run directory passed to load requests.

    Returns:
        The resume frame.
    """
    req = load_requests(run_dir)
    if req.empty:
        return pd.DataFrame(columns=["session_id", "turn_idx", "resume_ttft_s", "new_tokens", "tpot_s"])
    ok = req[req["ok"] & req["request_kind"].isin(RESUME_KINDS)]
    replay = run_config(run_dir).get("replay", {})
    if replay.get("duration_s") is not None:
        window = load_window(run_dir)
        ok = ok[ok["t_tool_return"].between(*window)] if window else ok.iloc[:0]

        if window and replay.get("preroll_s"):
            summary = json.loads((run_dir / "replay_summary.json").read_text())
            warm_ids = summary["arrival_interval"]["preroll_session_ids"]
            ok = ok[~ok["session_id"].isin(warm_ids)]
    return ok[["session_id", "turn_idx", "resume_ttft_s", "new_tokens", "tpot_s"]].dropna(subset=["resume_ttft_s"])


def session_frame(run_dir: Path) -> pd.DataFrame:
    """Return completed sessions with completion time and mean TPOT over eligible requests.

    Args:
        run_dir: Run directory passed to run configuration.

    Returns:
        The session frame.
    """
    if run_config(run_dir).get("replay", {}).get("duration_s") is not None:
        # Finishing by a fixed deadline depends on the policy under test.
        return pd.DataFrame(columns=["session_id", "completion_s", "mean_tpot_s"])
    sess = load_sessions(run_dir)
    req = load_requests(run_dir)

    if sess.empty or req.empty:
        return pd.DataFrame(columns=["session_id", "completion_s", "mean_tpot_s"])
    done = sess[sess["status"] == "ok"].copy()
    done["session_id"] = done["replay_id"]
    done["completion_s"] = done["t_end"] - done["t_arrival"]
    tpot = req[req["ok"]].groupby("session_id")["tpot_s"].mean().rename("mean_tpot_s")

    return done[["session_id", "completion_s"]].merge(tpot, on="session_id", how="left")


def pair_frames(ref: pd.DataFrame, other: pd.DataFrame, keys: list[str], value: str) -> pd.DataFrame:
    """Join two runs on ``keys`` and add differences and log ratios of ``value``.

    Args:
        ref: Reference table.
        other: Other table.
        keys: Keys used by this function.
        value: Value text.

    Returns:
        The merged.
    """
    merged = ref[[*keys, value]].merge(other[[*keys, value]], on=keys, suffixes=("_ref", "_other")).dropna()
    merged["diff"] = merged[f"{value}_other"] - merged[f"{value}_ref"]
    positive = (merged[f"{value}_other"] > 0) & (merged[f"{value}_ref"] > 0)
    merged["log_ratio"] = np.where(
        positive,
        np.log(merged[f"{value}_other"].where(positive, 1) / merged[f"{value}_ref"].where(positive, 1)),
        np.nan,
    )

    merged["cluster"] = merged["session_id"].map(source_session)
    return merged


def _statistics(diff: np.ndarray, log_ratio: np.ndarray) -> dict[str, float | None]:
    """Summarize paired latency differences and log ratios.

    Args:
        diff: Numeric diff.
        log_ratio: Numeric log ratio.

    Returns:
        Median diff, p90 diff, p99 diff, and geomean ratio.
    """
    lr = log_ratio[np.isfinite(log_ratio)]
    return {
        "median_diff": float(np.median(diff)) if len(diff) else None,
        "p90_diff": float(np.percentile(diff, 90)) if len(diff) else None,
        "p99_diff": float(np.percentile(diff, 99)) if len(diff) else None,
        "geomean_ratio": float(np.exp(lr.mean())) if len(lr) else None,
    }


def cluster_bootstrap(pairs: pd.DataFrame, n_boot: int = BOOTSTRAP, seed: int = 0) -> dict[str, Any]:
    """Estimate paired statistics with 95% intervals by resampling source-session clusters.

    Args:
        pairs: Rows with ``diff``, ``log_ratio`` and ``cluster`` columns.
        n_boot: Bootstrap replicates.
        seed: Random seed for the resampling.

    Returns:
        Point estimates, ``[lo, hi]`` intervals, pair counts and the cluster count.
    """
    if pairs.empty:
        return {"n_pairs": 0, "n_log_pairs": 0, "n_clusters": 0}
    groups = {c: g for c, g in pairs.groupby("cluster")}
    names = list(groups)
    diffs = {c: g["diff"].to_numpy() for c, g in groups.items()}
    ratios = {c: g["log_ratio"].to_numpy() for c, g in groups.items()}
    point = _statistics(pairs["diff"].to_numpy(), pairs["log_ratio"].to_numpy())

    rng = np.random.default_rng(seed)

    samples: dict[str, list[float]] = {k: [] for k in point}

    for _ in range(n_boot):
        chosen = rng.choice(len(names), size=len(names), replace=True)

        d = np.concatenate([diffs[names[i]] for i in chosen])

        r = np.concatenate([ratios[names[i]] for i in chosen])

        for key, value in _statistics(d, r).items():
            if value is not None:
                samples[key].append(value)

    intervals = {
        key: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None for key, v in samples.items()
    }

    return {
        **point,
        "ci95": intervals,
        "n_pairs": int(len(pairs)),
        "n_log_pairs": int(np.isfinite(pairs["log_ratio"]).sum()),
        "n_clusters": len(names),
    }


def per_run_values(run: Run) -> dict[str, float | None]:
    """Return the per-run metrics compared once per seed.

    Args:
        run: Run whose summary is read.

    Returns:
        Victim gap ratio, nixl bytes, wasted compute tokens, and wasted transfer tokens.
    """
    s = run.summary
    staging = s.get("staging") or {}
    nbytes = s.get("bytes_transferred") or {}

    return {
        "victim_gap_ratio": (s.get("victim_gaps") or {}).get("ratio"),
        "nixl_bytes": float(sum(v for v in nbytes.values() if v)) if nbytes else None,
        "wasted_compute_tokens": staging.get("wasted_compute_tokens"),
        "wasted_transfer_tokens": staging.get("wasted_transfer_tokens"),
    }


def _diff(value: float | None, reference: float | None) -> float | None:
    """Return the signed difference of two optional measurements.

    Args:
        value: Value as a number.
        reference: Reference as a number.

    Returns:
        Nothing when the guard holds, otherwise the difference.
    """
    return None if value is None or reference is None else value - reference


def _pooled_comparisons(pools: dict[tuple, dict[str, Any]], n_boot: int) -> list[dict[str, Any]]:
    """Pool per-seed pair frames into one comparison per workload, load, and policy.

    Args:
        pools: Pair frames and per-seed values keyed by workload, load, reference, and policy.
        n_boot: Number of cluster-bootstrap resamples for each pooled metric.

    Returns:
        Comparison rows with bootstrap intervals and the seed-level estimates.
    """
    comparisons = []
    for (workload, load_point, reference, policy), pool in sorted(pools.items()):
        seeds = pool["per_seed"]
        per_run = {}
        for metric in seeds[0]["per_run"]:
            diffs = [s["per_run"][metric]["diff"] for s in seeds if s["per_run"][metric]["diff"] is not None]
            absolute = [s["per_run"][metric]["policy"] for s in seeds if s["per_run"][metric]["policy"] is not None]

            per_run[metric] = {
                "diff_by_seed": diffs,
                "min": min(diffs) if diffs else None,
                "max": max(diffs) if diffs else None,
                "absolute_by_seed": absolute,
            }

        comparisons.append(
            {
                "workload": workload,
                "load_point": load_point,
                "reference": reference,
                "policy": policy,
                "seeds": [s["seed"] for s in seeds],
                "resume_ttft_s": cluster_bootstrap(pd.concat(pool["resume"]), n_boot),
                "completion_s": cluster_bootstrap(pd.concat(pool["completion"]), n_boot),
                "mean_tpot_s": cluster_bootstrap(pd.concat(pool["tpot"]), n_boot),
                "per_run": per_run,
                "per_seed": seeds,
            }
        )

    return comparisons


def compare_runs(runs: list[Run], n_boot: int = BOOTSTRAP) -> dict[str, Any]:
    """Build every reference comparison, pooled per workload and load point, with per-seed results.

    Args:
        runs: Runs used by this function.
        n_boot: Number of bootstrap replicates passed to pooled comparisons.

    Returns:
        Comparisons, lost pairs, and excluded runs.
    """
    usable = [r for r in runs if r.ok]
    by_group: dict[tuple, dict[str, Run]] = {}
    for run in usable:
        by_group.setdefault(run.group, {})[run.policy] = run

    lost = []
    cache: dict[Path, tuple[pd.DataFrame, pd.DataFrame]] = {}

    def frames(run: Run) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Load and cache the resume and session frames for one run.

        Args:
            run: Run whose run directory is read.

        Returns:
            The frames.
        """
        if run.run_dir not in cache:
            cache[run.run_dir] = (resume_frame(run.run_dir), session_frame(run.run_dir))
        return cache[run.run_dir]

    pools: dict[tuple, dict[str, Any]] = {}
    for group, policies in sorted(by_group.items()):
        for reference, others in REFERENCES.items():
            for policy in others:
                if reference not in policies or policy not in policies:
                    continue
                ref, other = policies[reference], policies[policy]

                if ref.capacity_ok is False or other.capacity_ok is False:
                    lost.append(
                        {
                            "group": list(group),
                            "reference": reference,
                            "policy": policy,
                            "reason": "capacity check failed",
                        }
                    )
                    continue
                (ref_res, ref_sess), (oth_res, oth_sess) = frames(ref), frames(other)
                resume = pair_frames(ref_res, oth_res, ["session_id", "turn_idx"], "resume_ttft_s")
                completion = pair_frames(ref_sess, oth_sess, ["session_id"], "completion_s")
                tpot = pair_frames(ref_sess, oth_sess, ["session_id"], "mean_tpot_s")
                key = (group[0], group[1], reference, policy)

                pool = pools.setdefault(key, {"resume": [], "completion": [], "tpot": [], "per_seed": []})
                pool["resume"].append(resume.assign(seed=group[2]))
                pool["completion"].append(completion.assign(seed=group[2]))
                pool["tpot"].append(tpot.assign(seed=group[2]))
                ref_vals, oth_vals = per_run_values(ref), per_run_values(other)

                pool["per_seed"].append(
                    {
                        "seed": group[2],
                        "resume_ttft": _statistics(resume["diff"].to_numpy(), resume["log_ratio"].to_numpy()),
                        "n_resume_pairs": len(resume),
                        "n_resume_reference": len(ref_res),
                        "n_resume_policy": len(oth_res),
                        "per_run": {
                            k: {
                                "reference": ref_vals[k],
                                "policy": oth_vals[k],
                                "diff": _diff(oth_vals[k], ref_vals[k]),
                            }
                            for k in ref_vals
                        },
                    }
                )

    comparisons = _pooled_comparisons(pools, n_boot)
    return {"comparisons": comparisons, "lost_pairs": lost, "excluded_runs": [str(r.run_dir) for r in runs if not r.ok]}


def slo_attainment(runs: list[Run], cutoff_tokens: float | None) -> list[dict[str, Any]]:
    """Report the share of resumes meeting k x the baseline's p50 resume TTFT and TPOT.

    For each (workload, load point, seed), the thresholds are k times the
    ``upstream_offload`` run's p50 resume TTFT in the resume's append bucket and
    k times its p50 TPOT. Only resumes with both thresholds and measurements count.

    Args:
        runs: Runs walked one run at a time.
        cutoff_tokens: Cutoff tokens as a number.

    Returns:
        The slo attainment.
    """
    out = []
    by_group: dict[tuple, dict[str, Run]] = {}
    for run in runs:
        if run.ok:
            by_group.setdefault(run.group, {})[run.policy] = run
    for group, policies in sorted(by_group.items()):
        base = policies.get("upstream_offload")

        if base is None:
            continue
        ref = resume_frame(base.run_dir)
        bucket = (lambda n: n >= cutoff_tokens) if cutoff_tokens is not None else (lambda n: n == n)
        ref = ref.assign(long=ref["new_tokens"].map(bucket))
        ttft_p50 = ref.groupby("long")["resume_ttft_s"].median().to_dict()
        tpot_p50 = ref["tpot_s"].median()

        for policy, run in sorted(policies.items()):
            frame = resume_frame(run.run_dir)
            frame = frame.assign(long=frame["new_tokens"].map(bucket))
            for k in SLO_FACTORS:
                ttft_limit = frame["long"].map({b: k * v for b, v in ttft_p50.items()})
                eligible = frame[ttft_limit.notna() & frame["tpot_s"].notna() & np.isfinite(tpot_p50)]
                limits = ttft_limit[eligible.index]
                met = (eligible["resume_ttft_s"] <= limits) & (eligible["tpot_s"] <= k * tpot_p50)

                out.append(
                    {
                        "workload": group[0],
                        "load_point": group[1],
                        "seed": group[2],
                        "policy": policy,
                        "k": k,
                        "eligible": int(len(eligible)),
                        "attainment": float(met.mean()) if len(eligible) else None,
                    }
                )

    return out


def main(argv: list[str] | None = None) -> int:
    """Write ``compare.json`` and ``slo.csv`` for an experiment directory.

    Args:
        argv: Command-line arguments passed to parse arguments.

    Returns:
        Zero.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exp_dir", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    parser.add_argument("--bucket-tokens", type=float, default=None, help="append bucket cutoff for the SLO extension")
    args = parser.parse_args(argv)

    runs = load_runs(args.exp_dir)
    out = args.out or args.exp_dir / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    result = compare_runs(runs, args.bootstrap)
    (out / "compare.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    pd.DataFrame(slo_attainment(runs, args.bucket_tokens)).to_csv(out / "slo.csv", index=False)

    print(f"{len(result['comparisons'])} comparisons, {len(result['lost_pairs'])} lost pairs -> {out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
