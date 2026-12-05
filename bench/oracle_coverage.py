"""Screen the seeded SWE-bench trial with the live oracle policy."""

from __future__ import annotations

import argparse
import json
from math import isfinite

from common.config import load_config
from proxy.category import category_key
from proxy.cost import CostModel
from proxy.policies.base import OracleTruth, ToolEvent
from proxy.policies.oracle import Oracle
from replayer.options import ReplayOptions
from replayer.planning import build_plans
from replayer.replay import arrival_offsets

PREROLL_S = 240
DURATION_S = 840
WINDOW = (420, 720)


def main() -> int:
    """Estimate decode occupancy and oracle recompute coverage without D handles."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rate", type=float)
    parser.add_argument("seed", type=int)
    parser.add_argument("--decode-ms", type=float, default=16, help="assumed time per generated token")
    args = parser.parse_args()
    if any(not isfinite(value) or value <= 0 for value in (args.rate, args.decode_ms)):
        parser.error("rate and decode time must be finite and positive")

    cfg = load_config(
        overrides=[
            "replay.sessions_file=data/traces/swebench-verified.jsonl",
            "replay.num_sessions=null",
            "replay.margin_tokens=0",
            f"replay.seed={args.seed}",
        ]
    )
    opts = ReplayOptions.from_config(cfg, "oracle-coverage")
    plans, _ = build_plans(opts)
    table = CostModel.load("results/measure-first-2026-12-05/model/thresholds_a100.yaml")
    oracle = Oracle(table)
    preroll = scheduled = stageable = fitted = 0
    window_sessions = set()
    window_turns = 0
    decode_seconds = 0.0
    window_start, window_end = WINDOW

    def decode_overlap(start: float, end: float) -> float:
        return max(0.0, min(window_end, end) - max(window_start, start))

    for plan, offset in zip(plans, arrival_offsets(len(plans), args.rate, args.seed), strict=True):
        if offset >= DURATION_S:
            break
        scheduled += 1
        is_foreground = offset >= PREROLL_S
        preroll += not is_foreground
        prefix = len(plan.initial_ids)
        p_cached = prefix  # Initial P-to-D prefill, assuming its prefix stays resident.
        elapsed = float(offset)
        for turn in plan.turns:
            prefix += turn.max_tokens
            decode_end = elapsed + turn.max_tokens * args.decode_ms / 1_000
            decode_seconds += decode_overlap(elapsed, decode_end)
            elapsed = decode_end + turn.wait_s
            if elapsed >= DURATION_S:
                break
            event = ToolEvent(
                categories=tuple(category_key(plan.source, call) for call in turn.tool_calls),
                b=16,
                m_h=0,
                m_r=prefix - p_cached,
                mode="recompute",
                oracle=OracleTruth(len(turn.segment_ids), turn.wait_s),
                t_pred_s=0.05,
            )
            if oracle.decide_staging(event).stage:
                stageable += 1
                warmup, _ = table.staging_cost(event.b, event.m_h, event.m_r, event.mode)
                if warmup + event.t_pred_s <= turn.wait_s:
                    fitted += 1
                    p_cached = prefix
                    if is_foreground and window_start <= elapsed <= window_end:
                        window_turns += 1
                        window_sessions.add(plan.replay_id)
            prefix += len(turn.segment_ids)
        else:
            decode_seconds += decode_overlap(elapsed, elapsed + plan.final_max_tokens * args.decode_ms / 1_000)

    foreground_b = decode_seconds / (window_end - window_start)

    print(
        json.dumps(
            {
                "scheduled_sessions": scheduled,
                "warm_sessions": preroll,
                "estimated_aggregate_b_in_window": round(foreground_b, 2),
                "stageable_turns_across_scheduled_sessions": stageable,
                "full_wait_candidates_across_scheduled_sessions": fitted,
                "estimated_window_full_wait_candidates": window_turns,
                "estimated_window_sessions_with_full_wait_candidate": len(window_sessions),
                "reference": f"b=16, recompute on P, 50 ms launch delay, {args.decode_ms:g} ms/token",
            },
            indent=2,
        )
    )
    return 0 if window_turns else 1


if __name__ == "__main__":
    raise SystemExit(main())
