"""Screen the seeded SWE-bench trial with the live oracle policy."""

from __future__ import annotations

import argparse
import json

from common.config import load_config
from proxy.category import category_key
from proxy.cost import CostModel
from proxy.policies.base import OracleTruth, ToolEvent
from proxy.policies.oracle import Oracle
from replayer.options import ReplayOptions
from replayer.planning import build_plans
from replayer.replay import arrival_offsets


def main() -> int:
    """Report stageable turns in a reference recompute scenario."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rate", type=float)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    if args.rate <= 0:
        parser.error("rate must be positive")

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
    scheduled = stageable = fitted = 0
    window_sessions = set()
    window_turns = 0
    for plan, offset in zip(plans, arrival_offsets(len(plans), args.rate, args.seed), strict=True):
        if offset >= 900:
            break
        scheduled += 1
        prefix = len(plan.initial_ids)
        elapsed = float(offset)
        for turn in plan.turns:
            prefix += turn.max_tokens
            elapsed += turn.max_tokens * 0.025 + turn.wait_s
            missing = min(prefix // 16 * 16, 16_384)
            event = ToolEvent(
                categories=tuple(category_key(plan.source, call) for call in turn.tool_calls),
                b=16,
                m_h=0,
                m_r=missing,
                mode="recompute",
                oracle=OracleTruth(len(turn.segment_ids), turn.wait_s),
                t_pred_s=0.05,
            )
            if oracle.decide_staging(event).stage:
                stageable += 1
                warmup, _ = table.staging_cost(16, 0, missing, "recompute")
                if warmup + event.t_pred_s <= turn.wait_s:
                    fitted += 1
                    if 420 <= elapsed <= 780:
                        window_turns += 1
                        window_sessions.add(plan.replay_id)
            prefix += len(turn.segment_ids)

    print(
        json.dumps(
            {
                "scheduled_sessions": scheduled,
                "stageable_turns_across_scheduled_sessions": stageable,
                "full_wait_candidates_across_scheduled_sessions": fitted,
                "estimated_window_full_wait_candidates": window_turns,
                "estimated_window_sessions_with_full_wait_candidate": len(window_sessions),
                "reference": "b=16, recompute up to 16K, 50 ms launch delay, 25 ms/token for window placement",
            },
            indent=2,
        )
    )
    return 0 if window_turns else 1


if __name__ == "__main__":
    raise SystemExit(main())
