"""Score the A100 gates from saved microbenchmark output, without starting workers.

Each scorer returns a verdict and its measured values. A missing input gives
``pending``. The staging-gain gate is nonblocking and can also give ``insufficient_coverage``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from common.util import sha256_file
from proxy.cost import CostModel


def score_interference(csv_path: Path) -> tuple[str, dict[str, Any]]:
    """Score the interference gate: victim gaps during long appends against matched no-append controls.

    Each row of the interference CSV with ``gate_point`` set holds one repeat's mean
    victim gap during the append's prefill and the matched control gap. A point
    passes when the mean gap is at least 1.2x the control mean and the mean
    paired difference exceeds 3 standard deviations of the control gaps.

    Args:
        csv_path: Csv path.

    Returns:
        The computed result.
    """
    if not csv_path.exists():
        return "pending", {"error": f"{csv_path} not found; run bench.micro interference --gate-points on the A100s"}

    df = pd.read_csv(csv_path)

    df = df[df["gate_point"].astype(bool)] if "gate_point" in df else df.iloc[0:0]

    points = {}

    ok = not df.empty
    for (b, a), group in df.groupby(["b", "append_tokens"]):
        gap, control = group["victim_gap_mean_s"].to_numpy(), group["control_gap_mean_s"].to_numpy()
        diff = gap - control
        sd = float(np.std(control, ddof=1)) if len(control) > 1 else math.nan
        ratio = float(gap.mean() / control.mean()) if control.mean() > 0 else math.nan
        passed = bool(ratio >= 1.2 and diff.mean() > 3 * sd)

        points[f"b{b}-A{a}"] = {
            "repeats": len(group),
            "victim_gap_mean_s": float(gap.mean()),
            "control_gap_mean_s": float(control.mean()),
            "ratio": ratio,
            "mean_paired_diff_s": float(diff.mean()),
            "control_sd_s": sd,
            "ok": passed,
        }

        ok &= passed

    return ("pass" if ok else "fail"), {"csv": csv_path, "points": points}


def score_link(link_json: Path, transfer_csv: Path, transfer_env: Path | None) -> tuple[str, dict[str, Any]]:
    """Score the link gate: valid link and NIXL measurements, identified transport, transfer CV below 10%.

    Args:
        link_json: Link json.
        transfer_csv: Transfer csv.
        transfer_env: Transfer env.

    Returns:
        The computed result.
    """
    if not link_json.exists() or not transfer_csv.exists():
        return "pending", {"error": "run bench.link_probe and bench.micro transfer on the A100s first"}
    link = json.loads(link_json.read_text())
    df = pd.read_csv(transfer_csv)
    df = df[~df.get("victims", pd.Series(False, index=df.index)).astype(bool)] if "victims" in df else df
    points = {}
    df["point"] = df["direction"].astype(str) + "-n" + df["n_tokens"].astype(str)

    for point, group in df.groupby("point"):
        xfer = group["xfer_time_s"].to_numpy(dtype=float)
        valid = bool(np.all(np.isfinite(xfer)) and np.all(xfer > 0))
        cv = float(np.std(xfer, ddof=1) / np.mean(xfer)) if valid and len(xfer) > 1 else math.nan
        points[str(point)] = {"repeats": len(xfer), "mean_s": float(np.mean(xfer)), "cv": cv, "valid": valid}
    transports: dict[str, Any] = {}

    if transfer_env is not None and transfer_env.exists():
        effective = json.loads(transfer_env.read_text()).get("effective_vllm") or {}
        transports = {k: v.get("ucx_transports") for k, v in (effective.get("workers") or {}).items()}
    directions = {key.split("-")[0] for key in points}

    ok = (
        bool(link.get("valid"))
        and {"p_to_d", "d_to_p"} <= directions
        and all(p["valid"] and p["cv"] < 0.10 for p in points.values())
        and any(transports.values())
    )
    return ("pass" if ok else "fail"), {"link": link, "points": points, "ucx_transports": transports}


def score_staging_gain(resume_csv: Path, thresholds: Path, target_b: int) -> tuple[str, dict[str, Any]]:
    """Score the staging-gain gate: staged offload beats unstaged offload where reactive would offload unstaged.

    Uses points whose append meets the calibrated unstaged cutoff for the
    measured prefix state and whose staged warm-up finished before tool return.
    Passes when staged offload improves median resume TTFT by more than 3
    standard deviations of repeat noise at any such point. Pull and recompute
    points are reported separately.

    Args:
        resume_csv: Resume csv.
        thresholds: Thresholds.
        target_b: Target b.

    Returns:
        The computed result.
    """
    if not resume_csv.exists():
        return "pending", {"error": f"{resume_csv} not found; run bench.micro resume on the A100s"}
    if not thresholds.exists():
        return "pending", {"error": f"{thresholds} not found; publish the calibrated routing table first"}
    model = CostModel.load(thresholds)
    df = pd.read_csv(resume_csv)
    df = df[~df.get("retention", pd.Series(False, index=df.index)).astype(bool)] if "retention" in df else df

    keys = ["append_tokens", "b", "m_h", "m_r", "wait_s"]
    points: dict[str, Any] = {"pull": {}, "recompute": {}}
    any_pass = False
    for key, group in df.groupby(keys):
        append, b, m_h, m_r, _ = cast(tuple, key)
        _, unstaged_cutoff = model.final_thresholds(target_b if b else 0, int(m_h), int(m_r))
        if append < unstaged_cutoff:
            continue

        unstaged = group[group["route"] == "pull_on_return"]
        for mode in ("pull", "recompute"):
            staged = group[(group["route"] == "staged") & (group["stage_mode"] == mode)]
            staged = staged[staged["ready_before_return"].astype(bool)]

            if staged.empty or unstaged.empty:
                continue

            gain = float(unstaged["resume_ttft_s"].median() - staged["resume_ttft_s"].median())

            noise = float(max(staged["resume_ttft_s"].std(ddof=1), unstaged["resume_ttft_s"].std(ddof=1)))

            passed = bool(gain > 3 * noise)
            any_pass |= passed
            points[mode]["-".join(str(v) for v in cast(tuple, key))] = {
                "unstaged_cutoff": unstaged_cutoff,
                "gain_s": gain,
                "noise_sd_s": noise,
                "ok": passed,
            }

    if not points["pull"] and not points["recompute"]:
        return "insufficient_coverage", {"points": points, "thresholds_sha256": sha256_file(thresholds)}
    verdict = "pass" if any_pass else "fail"
    return verdict, {"points": points, "thresholds_sha256": sha256_file(thresholds), "blocking": False}


def score_retention(resume_csv: Path, block: int) -> tuple[str, dict[str, Any]]:
    """Loaded retention: local hits cover the prefix minus B at W = 1 s and 10 s.

    Args:
        resume_csv: Resume csv.
        block: Block.

    Returns:
        The computed result.
    """
    if not resume_csv.exists():
        return "pending", {"error": f"{resume_csv} not found; run bench.micro resume --retention"}
    df = pd.read_csv(resume_csv)
    df = df[df["retention"].astype(bool)] if "retention" in df else df.iloc[0:0]
    points = {}
    ok = not df.empty
    for (loaded, wait), group in df.groupby(["loaded", "wait_s"]):
        need = group["prefix_tokens"] - block

        covered = bool((group["p_local_hit_tokens"] >= need).all())
        scored = bool(loaded) and float(wait) in (1.0, 10.0)

        points[f"{'loaded' if loaded else 'unloaded'}-W{wait:g}"] = {
            "repeats": len(group),
            "min_local_hit_tokens": int(group["p_local_hit_tokens"].min()),
            "prefix_tokens": int(group["prefix_tokens"].iloc[0]),
            "p_kv_usage_peak": float(group["p_kv_usage_peak"].max()),
            "covered": covered,
            "scored": scored,
        }

        if scored:
            ok &= covered

    return ("pass" if ok else "fail"), {"csv": resume_csv, "points": points}
