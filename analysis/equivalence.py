"""Compare generated tokens across replay runs.

Inputs are ``requests.jsonl`` files with token IDs recorded for the same
nonempty set of successful requests. Policy labels come from each run's
resolved configuration when present. Early mismatches can indicate misplaced
KV; later mismatches can come from numeric differences.

``uv run python -m analysis.equivalence RUN_A RUN_B [RUN_C ...]``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from analysis.metrics import run_config, run_policy
from common.util import read_jsonl


def load_outputs(run_dir: Path) -> dict[tuple[str, int], list[int]]:
    """Load one token sequence per successful replay session and turn."""
    out: dict[tuple[str, int], list[int]] = {}
    for row in read_jsonl(Path(run_dir) / "requests.jsonl"):
        if row.get("error") is not None:
            continue

        session_id = row.get("session_id")
        if session_id is None:
            session_id = row["trace_session_id"]
        key = (session_id, int(row["turn_idx"]))
        if key in out:
            raise ValueError(f"{run_dir}: duplicate successful request {key!r}")

        tokens = row.get("output_token_ids")
        if tokens is None:
            raise ValueError(f"{run_dir}: no output_token_ids logged for {key!r}; use replay.log_token_ids=true")
        out[key] = tokens

    if not out:
        raise ValueError(f"{run_dir}: no successful requests to compare")
    return out


def first_divergence(a: list[int], b: list[int]) -> int | None:
    """Return the index of the first differing or missing token, if any."""
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(ref_dir: Path, other_dir: Path, early_tokens: int = 8) -> dict[str, Any]:
    """Compare first divergences after requiring exact successful request coverage."""
    ref, other = load_outputs(ref_dir), load_outputs(other_dir)
    if ref.keys() != other.keys():
        only_ref, only_other = ref.keys() - other.keys(), other.keys() - ref.keys()
        raise ValueError(
            "successful request coverage differs: "
            f"{len(only_ref)} only in {ref_dir}, {len(only_other)} only in {other_dir}; "
            f"{len(ref) - len(only_ref)} in both"
        )

    sessions: dict[str, dict[str, Any]] = {}
    for sid, turn in sorted(ref):
        s = sessions.setdefault(sid, {"turns_compared": 0, "first_divergence": None})
        if s["first_divergence"] is not None:
            continue  # after a divergence the prompts differ; later turns are not comparable

        s["turns_compared"] += 1
        pos = first_divergence(ref[(sid, turn)], other[(sid, turn)])
        if pos is not None:
            s["first_divergence"] = {"turn_idx": turn, "token": pos, "early": pos < early_tokens}

    n_div = sum(s["first_divergence"] is not None for s in sessions.values())
    n_early = sum(bool(s["first_divergence"] and s["first_divergence"]["early"]) for s in sessions.values())
    if n_early:
        verdict = "FAIL: early divergence suggests misplaced KV"
    else:
        verdict = "check: late divergence only" if n_div else "ok"

    return {
        "reference": str(ref_dir),
        "other": str(other_dir),
        "reference_policy": run_policy(run_config(ref_dir)),
        "other_policy": run_policy(run_config(other_dir)),
        "sessions": len(sessions),
        "identical": len(sessions) - n_div,
        "diverged": n_div,
        "diverged_in_first_tokens": n_early,
        "verdict": verdict,
        "per_session": sessions,
    }


def main(argv: list[str] | None = None) -> int:
    """Report each comparison and fail on invalid coverage or early divergence."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference")
    p.add_argument("others", nargs="+")
    p.add_argument("--early-tokens", type=int, default=8)
    args = p.parse_args(argv)
    failed = False
    for other in args.others:
        try:
            r = compare(Path(args.reference), Path(other), args.early_tokens)
        except (OSError, ValueError) as exc:
            print(f"{args.reference} vs {other}: {exc}", file=sys.stderr)
            failed = True
            continue
        print(json.dumps(r, indent=2))
        failed |= r["diverged_in_first_tokens"] > 0
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
