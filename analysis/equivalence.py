"""Output-equivalence check across policies (handoff 6.3.1), run before any
timing run: replay ~5 sessions under each policy with greedy decoding, EOS
enabled and token IDs logged, then compare the generated tokens.

    python -m deploy.run --policy baseline_disagg ... \\
        --set replay.num_sessions=5 --set replay.ignore_eos=false --set replay.log_token_ids=true
    (same for colocated and always_offload)
    python -m analysis.equivalence RUN_A RUN_B [RUN_C ...]

A systematic mismatch from the first tokens of a resume request means KV
landed at the wrong positions. Rare late divergences can come from
numerics (different batch shapes on P and D) and are reported separately.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from common.util import read_jsonl


def load_outputs(run_dir: Path) -> dict[tuple[str, int], list[int]]:
    out: dict[tuple[str, int], list[int]] = {}
    for row in read_jsonl(Path(run_dir) / "requests.jsonl"):
        if row.get("output_token_ids") is None:
            continue
        out[(row["trace_session_id"], int(row["turn_idx"]))] = row["output_token_ids"]
    if not out:
        raise ValueError(f"{run_dir}: no output_token_ids logged; rerun with replay.log_token_ids=true")
    return out


def first_divergence(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(ref_dir: Path, other_dir: Path, early_tokens: int = 8) -> dict[str, Any]:
    ref, other = load_outputs(ref_dir), load_outputs(other_dir)
    sessions: dict[str, dict[str, Any]] = {}
    for (sid, turn) in sorted(set(ref) & set(other)):
        s = sessions.setdefault(sid, {"turns_compared": 0, "first_divergence": None})
        if s["first_divergence"] is not None:
            continue  # after a divergence the prompts differ; later turns are not comparable
        s["turns_compared"] += 1
        pos = first_divergence(ref[(sid, turn)], other[(sid, turn)])
        if pos is not None:
            s["first_divergence"] = {"turn_idx": turn, "token": pos, "early": pos < early_tokens}
    n_div = sum(s["first_divergence"] is not None for s in sessions.values())
    n_early = sum(bool(s["first_divergence"] and s["first_divergence"]["early"]) for s in sessions.values())
    return {
        "reference": str(ref_dir),
        "other": str(other_dir),
        "sessions": len(sessions),
        "identical": len(sessions) - n_div,
        "diverged": n_div,
        "diverged_in_first_tokens": n_early,
        "verdict": "FAIL: early divergence suggests misplaced KV" if n_early else ("ok" if not n_div else "check: late divergence only"),
        "per_session": sessions,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference")
    p.add_argument("others", nargs="+")
    p.add_argument("--early-tokens", type=int, default=8)
    args = p.parse_args(argv)
    failed = False
    for other in args.others:
        r = compare(Path(args.reference), Path(other), args.early_tokens)
        print(json.dumps(r, indent=2))
        failed |= r["diverged_in_first_tokens"] > 0
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
