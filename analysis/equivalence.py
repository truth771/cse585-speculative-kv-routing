"""Compare generated tokens across replay runs.

Inputs are ``requests.jsonl`` files with token IDs recorded for the same
nonempty set of requests, with no logged failures. Policy labels come from each run's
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

from analysis import metrics
from common import util


def load_outputs(run_dir: Path) -> dict[tuple[str, int], list[int]]:
    """Load successful outputs keyed by replay session ID and turn index.

    Args:
        run_dir: Directory containing ``requests.jsonl``.

    Returns:
        One list of nonnegative integer token IDs per successful request.

    Raises:
        ValueError: If a request is invalid, failed, or duplicated, or the
            file has no successful requests.
    """
    path = Path(run_dir) / "requests.jsonl"
    outputs: dict[tuple[str, int], list[int]] = {}
    for row_index, row in enumerate(util.read_jsonl(path), 1):
        location = f"{path}: record {row_index}"
        if not isinstance(row, dict):
            raise ValueError(f"{location}: expected a request object")

        session_id = row.get("session_id")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError(f"{location}: session_id must be a nonempty string")

        turn_idx = row.get("turn_idx")
        if type(turn_idx) is not int or turn_idx < 0:
            raise ValueError(f"{location}: turn_idx must be a nonnegative integer")

        key = (session_id, turn_idx)
        if row.get("error") is not None:
            raise ValueError(f"{location}: failed request {key!r}: {row['error']!r}")
        if key in outputs:
            raise ValueError(f"{location}: duplicate successful request {key!r}")

        tokens = row.get("output_token_ids")
        if tokens is None:
            raise ValueError(f"{location}: no output_token_ids logged for {key!r}; use replay.log_token_ids=true")
        if not isinstance(tokens, list) or any(type(token) is not int or token < 0 for token in tokens):
            raise ValueError(f"{location}: output_token_ids must be a list of nonnegative integers for {key!r}")
        outputs[key] = tokens

    if not outputs:
        raise ValueError(f"{run_dir}: no successful requests to compare")
    return outputs


def first_divergence(a: list[int], b: list[int]) -> int | None:
    """Return the index of the first differing or missing token, if any.

    Args:
        a: A used by this function.
        b: B used by this function.

    Returns:
        The i.
    """
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(ref_dir: Path, other_dir: Path, early_tokens: int = 8) -> dict[str, Any]:
    """Compare the first token divergence per session.

    Args:
        ref_dir: Reference replay run directory.
        other_dir: Replay run directory to compare against the reference.
        early_tokens: Number of initial output positions counted as early.

    Returns:
        Run labels, aggregate counts, and per-session divergence details.

    Raises:
        ValueError: If either run is invalid, coverage differs, or the early
            token count is negative.
    """
    if early_tokens < 0:
        raise ValueError("early_tokens must be nonnegative")

    ref, other = load_outputs(ref_dir), load_outputs(other_dir)
    if ref.keys() != other.keys():
        only_ref, only_other = ref.keys() - other.keys(), other.keys() - ref.keys()
        raise ValueError(
            "successful request coverage differs: "
            f"{len(only_ref)} only in {ref_dir}, {len(only_other)} only in {other_dir}; "
            f"{len(ref) - len(only_ref)} in both"
        )

    sessions: dict[str, dict[str, Any]] = {}
    for session_id, turn_idx in sorted(ref):
        result = sessions.setdefault(session_id, {"turns_compared": 0, "first_divergence": None})
        if result["first_divergence"] is not None:
            # A generated divergence can change the prompt of every later turn.
            continue

        result["turns_compared"] += 1
        key = (session_id, turn_idx)
        position = first_divergence(ref[key], other[key])
        if position is not None:
            result["first_divergence"] = {"turn_idx": turn_idx, "token": position, "early": position < early_tokens}

    n_div = sum(s["first_divergence"] is not None for s in sessions.values())
    n_early = sum(bool(s["first_divergence"] and s["first_divergence"]["early"]) for s in sessions.values())
    if n_early:
        verdict = "FAIL: early divergence suggests misplaced KV"
    else:
        verdict = "check: late divergence only" if n_div else "ok"

    return {
        "reference": str(ref_dir),
        "other": str(other_dir),
        "reference_policy": metrics.run_policy(metrics.run_config(ref_dir)),
        "other_policy": metrics.run_policy(metrics.run_config(other_dir)),
        "sessions": len(sessions),
        "identical": len(sessions) - n_div,
        "diverged": n_div,
        "diverged_in_first_tokens": n_early,
        "verdict": verdict,
        "per_session": sessions,
    }


def main(argv: list[str] | None = None) -> int:
    """Report each comparison and fail on invalid runs or early divergence.

    Args:
        argv: Command-line arguments passed to parse arguments.

    Returns:
        One when the guard holds, otherwise zero.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("others", nargs="+", type=Path)
    parser.add_argument("--early-tokens", type=int, default=8)
    args = parser.parse_args(argv)

    failed = False
    for other in args.others:
        try:
            report = compare(args.reference, other, args.early_tokens)
        except (OSError, ValueError) as exc:
            print(f"{args.reference} vs {other}: {exc}", file=sys.stderr)
            failed = True
            continue

        print(json.dumps(report, indent=2))
        failed |= report["diverged_in_first_tokens"] > 0
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
