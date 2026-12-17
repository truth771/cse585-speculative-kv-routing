"""Pair oracle with reactive runs and judge each projection point.

Resumes pair by (session, turn) within a seed; only tool returns inside the scoring window
count. For each point (layout, variant, sessions) the analysis reports:

- the reactive baseline's health: mean resume TTFT, its late-to-early ratio and mean decoder
  KV use, which decide whether the point is excluded;
- staged turns, the resumes that ``reactive`` offloads through P and ``oracle`` stages: the
  median TTFT change pooled over seeds with a 95% seed-bootstrap interval, and the median
  change of their P and D phases, which shows whether the gain comes from prefill as
  staging intends. This is the effect validated against the live trials
  (sim/README.md#validation);
- the mean TTFT change of staged turns with a seed-bootstrap interval, relative to their
  ``reactive`` TTFT, and the staged-turn median by how much prefix P was missing under
  ``reactive``. Most staged turns miss only a few hundred tokens and gain little; the
  few that miss thousands carry most of the return, so the mean is the return per turn;
- the share of staged turns whose warmed prefix was evicted before the resume arrived;
- the paired median TTFT change of resumes both runs sent through P, the geometric-mean
  TTFT ratio over all paired resumes, and the mean change. These show how much of the
  per-turn gain reaches all resumes and are reported, not judged.

A point's verdict is ``excluded`` when its baseline is unhealthy, ``gain`` or ``loss`` when
the staged-turn interval excludes zero, and ``no clear effect`` otherwise.
"""

from __future__ import annotations

import json
import math
import random
import statistics as st
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

STAGED = "Pstaged>D"
OFFLOADED = "P>D"
# A staged turn whose P still computed this many prefix tokens lost its warmed prefix.
LOST_PREFIX_TOKENS = 100
# Staged turns grouped by the prefix P was missing under ``reactive``, the work staging can save.
MISS_BUCKETS = (("<500", 0, 500), ("500-5k", 500, 5000), (">=5k", 5000, 10**9))
# Two-sided 95% t quantiles by degrees of freedom.

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


@dataclass(frozen=True)
class Resume:
    """One scored resume of one run."""

    t_return: float
    ttft: float
    route: str
    p_s: float
    d_s: float
    p_miss: int | None


def load_resumes(run_dir: Path) -> dict[tuple[str, int], Resume]:
    """The resumes a sweep run kept, keyed by session and turn.

    Args:
        run_dir: Filesystem path of the run directory.

    Returns:
        The loaded resumes.
    """
    rows = json.loads((run_dir / "resumes.json").read_text())
    return {(r[0], r[1]): Resume(*r[2:]) for r in rows}


def pooled_interval(
    per_seed: list[list[float]], stat: Callable[[list[float]], float] = st.median, draws: int = 2000
) -> tuple[float, float]:
    """95% interval of a statistic of the pooled values, resampling whole seeds with replacement.

    Seeds replay different sessions, so they are the independent units; turns within a
    seed share load and cache state.

    Args:
        per_seed: Per seed used by this function.
        stat: Stat used by this function.
        draws: Draws as a number.

    Returns:
        The math nan and the math nan.
    """
    groups = [g for g in per_seed if g]
    if len(groups) < 2:
        return (math.nan, math.nan)
    rng = random.Random(0)
    values = sorted(stat([x for _ in groups for x in rng.choice(groups)]) for _ in range(draws))
    return (values[int(0.025 * draws)], values[int(0.975 * draws) - 1])


def seed_interval(values: list[float]) -> tuple[float, float]:
    """95% t interval of the mean over seeds.

    Args:
        values: Values passed to stdev.

    Returns:
        The seed interval.
    """
    if len(values) < 2:
        return (math.nan, math.nan)
    half = T975[min(len(values) - 1, max(T975))] * st.stdev(values) / math.sqrt(len(values))
    return (st.mean(values) - half, st.mean(values) + half)


@dataclass
class SeedResult:
    """Paired statistics of one seed."""

    reactive_mean_s: float
    late_early: float
    decoder_kv: float
    p_routed_median_ms: float | None
    geo_change: float
    mean_change: float
    n_pairs: int
    staged_share: float

    turn_reactive_ttft: list[float]
    turns: list[tuple[float, float, float, bool, int]]


def pair_seed(reactive: Path, oracle: Path, window: tuple[float, float]) -> SeedResult:
    """Pair one seed's runs and return its statistics.

    Args:
        reactive: Reactive passed to load resumes.
        oracle: Oracle passed to load resumes.
        window: Window used by this function.

    Returns:
        The Seed Result.

    Raises:
        ValueError: No paired resumes in the window:.
    """
    rr, oo = load_resumes(reactive), load_resumes(oracle)
    keys = sorted(k for k in rr.keys() & oo.keys() if window[0] <= rr[k].t_return < window[1])
    if not keys:
        raise ValueError(f"no paired resumes in the window: {reactive}")

    mid = sum(window) / 2
    scored = [r for r in rr.values() if window[0] <= r.t_return < window[1]]
    early = [r.ttft for r in scored if r.t_return < mid]
    late = [r.ttft for r in scored if r.t_return >= mid]
    diffs = [oo[k].ttft - rr[k].ttft for k in keys]
    via_p = [oo[k].ttft - rr[k].ttft for k in keys if "P" in rr[k].route and "P" in oo[k].route]

    turns = [
        (
            oo[k].ttft - rr[k].ttft,
            oo[k].p_s - rr[k].p_s,
            oo[k].d_s - rr[k].d_s,
            (oo[k].p_miss or 0) >= LOST_PREFIX_TOKENS,
            rr[k].p_miss or 0,
        )
        for k in keys
        if rr[k].route == OFFLOADED and oo[k].route == STAGED
    ]

    summary = json.loads((reactive / "analysis.json").read_text())

    _fields_2 = {
        "reactive_mean_s": st.mean(r.ttft for r in scored),
        "late_early": st.mean(late) / st.mean(early) if early and late else math.nan,
        "decoder_kv": summary["run_checks"]["d_kv_usage_avg"],
        "p_routed_median_ms": 1000 * st.median(via_p) if via_p else None,
        "geo_change": math.exp(st.mean(math.log(oo[k].ttft / rr[k].ttft) for k in keys)) - 1,
    }

    _fields_2.update(
        {
            "mean_change": st.mean(diffs) / st.mean(rr[k].ttft for k in keys),
            "n_pairs": len(keys),
            "staged_share": sum(oo[k].route == STAGED for k in keys) / len(keys),
            "turn_reactive_ttft": [rr[k].ttft for k in keys if rr[k].route == OFFLOADED and oo[k].route == STAGED],
            "turns": turns,
        }
    )

    return SeedResult(**_fields_2)


@dataclass
class PointResult:
    """Judged statistics of one projection point."""

    layout: str
    variant: str
    sessions: int
    per_gpu: float
    seeds: int
    pairs: int
    reactive_mean_s: float
    late_early: float

    decoder_kv: float
    staged_share: float
    turns: int
    turn_median_ms: float
    turn_median_ci_ms: tuple[float, float]
    turn_seed_medians_ms: list[float]
    turn_p_phase_ms: float
    turn_d_phase_ms: float

    turn_mean_ms: float
    turn_mean_ci_ms: tuple[float, float]
    turn_mean_relative: float
    turn_miss_median_tokens: float
    turn_large_miss_share: float
    turn_median_by_miss_ms: dict[str, float | None]
    lost_share: float
    p_routed_median_ms: float

    geo_change: float
    geo_change_ci: tuple[float, float]
    mean_change: float
    mean_change_ci: tuple[float, float]
    excluded: str | None = None
    verdict: str = ""


def summarize_point(label: str, variant: str, sessions: int, gpus: int, seeds: list[SeedResult]) -> PointResult:
    """Combine a point's seeds: means of per-seed values with seed intervals, and pooled medians.

    Args:
        label: Label text.
        variant: Variant text.
        sessions: Sessions as a number.
        gpus: Gpus as a number.
        seeds: Seeds used by this function.

    Returns:
        The Point Result.
    """
    via_p = [s.p_routed_median_ms for s in seeds if s.p_routed_median_ms is not None]
    turns = [t for s in seeds for t in s.turns]
    turn_medians = [1000 * st.median(t[0] for t in s.turns) for s in seeds if s.turns]
    nan = math.nan

    _fields = {
        "layout": label,
        "variant": variant,
        "sessions": sessions,
        "per_gpu": sessions / gpus,
        "seeds": len(seeds),
        "pairs": sum(s.n_pairs for s in seeds),
        "reactive_mean_s": st.mean(s.reactive_mean_s for s in seeds),
        "late_early": max(s.late_early for s in seeds),
        "decoder_kv": st.mean(s.decoder_kv for s in seeds),
        "staged_share": st.mean(s.staged_share for s in seeds),
        "turns": len(turns),
    }

    _fields.update(
        {
            "turn_median_ms": 1000 * st.median(t[0] for t in turns) if turns else nan,
            "turn_median_ci_ms": pooled_interval([[1000 * t[0] for t in s.turns] for s in seeds]),
            "turn_seed_medians_ms": turn_medians,
            "turn_p_phase_ms": 1000 * st.median(t[1] for t in turns) if turns else nan,
            "turn_d_phase_ms": 1000 * st.median(t[2] for t in turns) if turns else nan,
        }
    )

    _fields.update(
        {
            "turn_mean_ms": 1000 * st.mean(t[0] for t in turns) if turns else nan,
            "turn_mean_ci_ms": pooled_interval([[1000 * t[0] for t in s.turns] for s in seeds], st.mean),
            "turn_mean_relative": st.mean(t[0] for t in turns) / st.mean(r for s in seeds for r in s.turn_reactive_ttft)
            if turns
            else nan,
            "turn_miss_median_tokens": st.median(t[4] for t in turns) if turns else nan,
        }
    )

    _fields.update(
        {
            "turn_large_miss_share": sum(t[4] >= MISS_BUCKETS[1][1] for t in turns) / len(turns) if turns else nan,
            "turn_median_by_miss_ms": {
                name: 1000 * st.median(b) if (b := [t[0] for t in turns if lo <= t[4] < hi]) else None
                for name, lo, hi in MISS_BUCKETS
            },
            "lost_share": sum(t[3] for t in turns) / len(turns) if turns else nan,
            "p_routed_median_ms": st.mean(via_p) if via_p else nan,
        }
    )

    _fields.update(
        {
            "geo_change": st.mean(s.geo_change for s in seeds),
            "geo_change_ci": seed_interval([s.geo_change for s in seeds]),
            "mean_change": st.mean(s.mean_change for s in seeds),
            "mean_change_ci": seed_interval([s.mean_change for s in seeds]),
        }
    )

    return PointResult(**_fields)


def judge(points: list[PointResult], overload_factor: float, growing_factor: float, max_decoder_kv: float) -> None:
    """Set each point's exclusion reason and verdict.

    Overload is judged against the lightest load of the same layout and variant.

    Args:
        points: Points walked one p at a time.
        overload_factor: Overload factor as a number.
        growing_factor: Growing factor as a number.
        max_decoder_kv: Max decoder kv as a number.
    """
    lightest: dict[tuple[str, str], PointResult] = {}
    for p in points:
        key = (p.layout, p.variant)
        if key not in lightest or p.sessions < lightest[key].sessions:
            lightest[key] = p
    for p in points:
        base = lightest[p.layout, p.variant].reactive_mean_s
        # The lightest load has no reference of its own, so growing queues alone exclude it.

        growing = p.late_early > growing_factor and (
            p.reactive_mean_s > growing_factor * base or p.reactive_mean_s == base
        )
        if p.reactive_mean_s > overload_factor * base or growing:
            p.excluded = "overloaded"
        elif p.decoder_kv > max_decoder_kv:
            p.excluded = "decoder KV"
        lo, hi = p.turn_median_ci_ms

        if p.excluded:
            p.verdict = "excluded"
        elif hi < 0:
            p.verdict = "gain"
        elif lo > 0:
            p.verdict = "loss"
        else:
            p.verdict = "no clear effect"


def analyze(runs: Path, gpus: dict[str, int], window: tuple[float, float]) -> list[PointResult]:
    """Pair every point under ``runs`` with both policies for at least two seeds.

    Args:
        runs: Directory of ``LABEL/VARIANT/cSESSIONS-POLICY-sSEED`` runs.
        gpus: GPUs of each label, for loads per GPU. Other labels are skipped.
        window: Tool returns scored, in seconds from the start.

    Returns:
        The points, unjudged.
    """
    groups: dict[tuple[str, str, int], dict[tuple[str, int], Path]] = defaultdict(dict)
    for run in runs.glob("*/*/c*-s*"):
        if not (run / "resumes.json").exists():
            continue
        sessions, policy, seed = run.name[1:].rsplit("-", 2)
        groups[run.parent.parent.name, run.parent.name, int(sessions)][policy, int(seed[1:])] = run

    points = []
    for (label, variant, sessions), found in sorted(groups.items()):
        seeds = sorted(s for p, s in found if p == "reactive" and ("oracle", s) in found)
        if len(seeds) < 2 or label not in gpus:
            continue
        results = [pair_seed(found["reactive", s], found["oracle", s], window) for s in seeds]
        points.append(summarize_point(label, variant, sessions, gpus[label], results))
    return points


def write_report(points: list[PointResult], out: Path, name: str) -> str:
    """Write ``NAME.json`` and return a Markdown table of the points.

    Args:
        points: Points walked one p at a time.
        out: Filesystem path of the out.
        name: Name text.

    Returns:
        The sum.
    """
    (out / f"{name}.json").write_text(json.dumps([asdict(p) for p in points], indent=1))

    def ci(values: tuple[float, float], scale: float = 1.0, fmt: str = "+.0f") -> str:
        """Compute the ci.

        Args:
            values: Values used by this function.
            scale: Scale as a number.
            fmt: Fmt text.

        Returns:
            The formatted text.
        """
        return f"[{values[0] * scale:{fmt}}, {values[1] * scale:{fmt}}]"

    lines = [
        "| Label | Variant | /GPU | Reactive mean (s) | Decoder KV | Staged share | Staged turns "
        "| Staged-turn median ms [CI] | Staged-turn mean ms [CI] | Mean / reactive TTFT "
        "| Median miss tokens | Miss >=500 | Median ms by miss <500 / 500-5k / >=5k | dP / dD ms | Lost warm-ups "
        "| P-routed median ms "
        "| Geomean change [CI] | Mean change [CI] | Verdict |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for p in points:
        verdict = p.verdict + (f" ({p.excluded})" if p.excluded else "")
        by_miss = " / ".join("-" if v is None else f"{v:+.0f}" for v in p.turn_median_by_miss_ms.values())

        row = f"| {p.layout} | {p.variant} | {p.per_gpu:g} | {p.reactive_mean_s:.2f} | {p.decoder_kv:.2f} "
        row += f"| {p.staged_share:.1%} | {p.turns} | {p.turn_median_ms:+.0f} {ci(p.turn_median_ci_ms)} "
        row += f"| {p.turn_mean_ms:+.0f} {ci(p.turn_mean_ci_ms)} | {p.turn_mean_relative:+.1%} "

        row += f"| {p.turn_miss_median_tokens:.0f} | {p.turn_large_miss_share:.0%} | {by_miss} "
        row += f"| {p.turn_p_phase_ms:+.0f} / {p.turn_d_phase_ms:+.0f} "
        row += f"| {p.lost_share:.0%} | {p.p_routed_median_ms:+.0f} "

        row += f"| {p.geo_change:+.1%} {ci(p.geo_change_ci, 100, '+.1f')} "
        row += f"| {p.mean_change:+.1%} {ci(p.mean_change_ci, 100, '+.1f')} | {verdict} |"
        lines.append(row)

    return "\n".join(lines) + "\n"


def sensitivity_signs(points: list[PointResult]) -> dict[str, Any]:
    """Per sensitivity point, the base verdict and the variants whose staged-turn median changes sign.

    Args:
        points: Points walked one p at a time.

    Returns:
        The sensitivity signs.
    """
    by_point: dict[tuple[str, int], dict[str, PointResult]] = defaultdict(dict)
    for p in points:
        by_point[p.layout, p.sessions][p.variant] = p
    out = {}
    for (layout, sessions), variants in sorted(by_point.items()):
        base = variants.get("base")
        if base is None or len(variants) < 2:
            continue

        flips = [
            v
            for v, p in variants.items()
            if v != "base" and math.copysign(1, p.turn_median_ms) != math.copysign(1, base.turn_median_ms)
        ]
        out[f"{layout}:{sessions}"] = {"base_verdict": base.verdict, "sign_flips": flips}
    return out
