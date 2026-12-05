"""Export planned token counts per turn for held-out sessions, for offline cost-model replay.

Usage: python export_turns.py OUT.json EVAL.jsonl [EVAL.jsonl ...]
Run from the bench checkout root (needs the trace tokenizer).
"""
import json
import sys

from proxy import category
from replayer import session
from replayer import tokens
from traces import schema

out_path, *inputs = sys.argv[1:]
rows = []
for path in inputs:
    sessions = schema.load_sessions(path)
    from analysis import _predictor_traces as pt

    identity = pt._trace_tokenizer(sessions)
    tok = tokens.ChatTokenizer(identity["name"], None, 0, revision=identity["revision"],
                               chat_template_kwargs=identity["chat_template_kwargs"])
    for s in sessions:
        try:
            plan = session.plan_session(s, tok, 40960, 0)
        except session.DroppedSession:
            continue
        rows.append({
            "session_id": s.session_id,
            "benchmark": category.source_benchmark(s.source),
            "initial_tokens": len(plan.initial_ids),
            "final_max_tokens": plan.final_max_tokens,
            "truncated": plan.truncated,
            "turns": [
                {
                    "turn_idx": t.turn_idx,
                    "output_tokens": t.max_tokens,
                    "append_tokens": len(t.segment_ids),
                    "wait_s": t.wait_s,
                    "tools": [category.category_key(s.source, c) or (c.get("name") or "tool") for c in t.tool_calls],
                }
                for t in plan.turns
            ],
        })
json.dump(rows, open(out_path, "w"))
print(len(rows), "sessions,", sum(len(r["turns"]) for r in rows), "turns")
