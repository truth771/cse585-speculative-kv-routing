"""Dry-plan an experiment's held-out sessions and report their coverage.

The dry plan uses the shared replay settings and fails when it drops a
session, plans none, or a bundle half lacks replayable tool turns or long
outputs. Long outputs are tool observations of at least 2,048 tokens in kept
turns, at most five per session. With a routing table, the report also counts
kept turns whose replayed append meets the staged cutoff at the highest
target load, and flags sparse buckets.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from bench.matrix.inputs import Workload, experiment, resolve_workload, staged_cutoff, verify_table
from common.config import load_config, resolve_path
from common.util import read_jsonl

# The capture coverage gate's long-output rule: tool observations of at least this many tokens.

LONG_OUTPUT_TOKENS = 2048
LONG_OUTPUTS_PER_SESSION = 5
SPARSE_BUCKET = 10


def plan_inputs(spec: dict[str, Any], workload: Workload, num_sessions: int | None, seed: int = 0) -> tuple[list, dict]:
    """Plan a workload's held-out sessions with the shared replay settings.

    Args:
        spec: Spec.
        workload: Workload.
        num_sessions: Num sessions.
        seed: Seed.

    Returns:
        The computed result.
    """
    from replayer.options import ReplayOptions
    from replayer.planning import build_plans

    replay = spec["replay"]

    overrides = [
        f"replay.sessions_file={workload.sessions}",
        f"replay.margin_tokens={replay['margin_tokens']}",
        f"replay.latency_scale={replay['latency_scale']}",
        f"replay.filler_seed={replay['filler_seed']}",
    ]

    overrides += [
        f"model.max_model_len={replay['max_model_len']}",
        f"replay.seed={seed}",
        f"replay.num_sessions={'null' if num_sessions is None else num_sessions}",
        f"replay.allow_repeat={'true' if num_sessions is not None else 'false'}",
    ]
    cfg = load_config(overrides=overrides)
    return build_plans(ReplayOptions.from_config(cfg, "dryplan"))


def coverage(plans: list, cutoff: float | None) -> dict[str, Any]:
    """Report kept turns, long outputs and positives at the staged cutoff.

    Long outputs follow the capture coverage rule: tool observations of at least
    2,048 delivered tokens in kept turns, at most five per session. Positives
    count kept tool turns whose replayed append meets ``cutoff``.

    Args:
        plans: Plans.
        cutoff: Cutoff.

    Returns:
        The computed result.
    """
    kept = sum(len(p.turns) for p in plans)
    tool_turns = sum(any(o["kind"] == "tool" for o in t.observations) for p in plans for t in p.turns)

    long_outputs = sum(
        min(
            LONG_OUTPUTS_PER_SESSION,
            sum(
                o["kind"] == "tool" and o["output_len_tokens"] >= LONG_OUTPUT_TOKENS
                for t in p.turns
                for o in t.observations
            ),
        )
        for p in plans
    )

    report: dict[str, Any] = {
        "planned_sessions": len(plans),
        "distinct_source_sessions": len({p.session_id for p in plans}),
        "kept_turns": kept,
        "kept_tool_turns": tool_turns,
        "long_outputs": long_outputs,
        "truncated_sessions": sum(p.truncated for p in plans),
        "longest_wait_s": max((t.wait_s for p in plans for t in p.turns), default=0.0),
    }

    if cutoff is not None and math.isfinite(cutoff):
        positives = [(p.session_id, len(t.segment_ids)) for p in plans for t in p.turns if len(t.segment_ids) >= cutoff]
        report.update(
            cutoff_tokens=cutoff,
            positives=len(positives),
            positive_sessions=len({sid for sid, _ in positives}),
            sparse=len(positives) < SPARSE_BUCKET,
        )

    return report


def handle_ttl(longest_wait_s: float) -> int:
    """Choose the worker TTL for a workload: the vLLM default or the longest wait plus 60 s.

    Args:
        longest_wait_s: Longest wait s.

    Returns:
        The computed result.
    """
    return max(480, math.ceil(longest_wait_s) + 60)


def dryplan(spec: dict[str, Any], exp_name: str, inputs_dir: Path, *, allow_uncalibrated: bool) -> dict[str, Any]:
    """Verify every workload of an experiment and dry-plan its held-out sessions.

    Args:
        spec: Spec.
        exp_name: Exp name.
        inputs_dir: Inputs dir.
        allow_uncalibrated: Allow uncalibrated.

    Returns:
        The computed result.

    Raises:
        ValueError: If a bundle fails verification, the dry plan drops a session or has none, or a half
            lacks replayable tool turns.
    """
    exp = experiment(spec, exp_name)
    table_path = resolve_path(exp.get("thresholds") or spec["thresholds"])
    cfg = load_config()
    require = bool(exp.get("require_calibrated")) and not allow_uncalibrated
    table = verify_table(table_path, cfg, require) if table_path else None
    targets = spec.get("targets") or {}
    out: dict[str, Any] = {"experiment": exp_name, "table": table, "workloads": {}}

    for name in exp["workloads"]:
        workload = resolve_workload(spec, name, inputs_dir)
        count = (spec.get("session_counts") or {}).get(name)
        plans, report = plan_inputs(spec, workload, count)
        if report["n_dropped"] or not plans:
            raise ValueError(f"{name}: dry plan dropped {report['n_dropped']} sessions, planned {len(plans)}")
        load_targets = [targets[lp] for lp in exp.get("load_points", []) if lp in targets]

        cutoff = staged_cutoff(table_path, max(load_targets)) if table_path and load_targets else None
        cov = coverage(plans, cutoff)

        entry: dict[str, Any] = {
            "inputs": {
                k: str(v) for k, v in vars(workload).items() if k in ("sessions", "history", "split") and v is not None
            },
            "digests": workload.digests,
            "plan": {k: report[k] for k in ("n_in_file", "n_planned", "n_dropped", "n_truncated", "turns_planned")},
            "coverage": cov,
            "decoder_kv_blocks_ttl": handle_ttl(cov["longest_wait_s"]),
        }

        if workload.history is not None:
            history_rows = sum(1 for _ in read_jsonl(workload.history)) - 1
            entry["train_history_turns"] = history_rows
            if history_rows <= 0 or cov["kept_tool_turns"] <= 0:
                raise ValueError(f"{name}: both halves need replayable tool turns")
            if cov["long_outputs"] <= 0:
                raise ValueError(f"{name}: the evaluation half retains no long outputs")
        out["workloads"][name] = entry

    return out
