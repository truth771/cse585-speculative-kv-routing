"""Summarize the recorded lengths and outcomes in a session JSONL file.

Report session counts, token length quantiles, observation lengths, and
latency coverage. For exact replay lengths and truncation, use
``python -m replayer.replay --plan-only``.

Run ``python -m traces.stats FILE [--max-model-len 40960]``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from typing import Any

import numpy as np

from traces.schema import iter_sessions


def _q(values: list[float]) -> dict[str, float] | None:
    """Compute the q.

    Args:
        values: Values used by this function.

    Returns:
        N, p50, p90, p99, and max, or nothing when it is absent.
    """
    if not values:
        return None
    a = np.asarray(values, dtype=float)

    return {
        "n": int(len(a)),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }


def stats(path: str, max_model_len: int | None = None) -> dict[str, Any]:
    """Summarize recorded trace fields without constructing replay prompts.

    Args:
        path: Path passed to iter sessions.
        max_model_len: Max model len as a number.

    Returns:
        The fields.
    """
    n_sessions = 0
    sources: Counter[str] = Counter()
    tools: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    latency_sources: Counter[str] = Counter()

    turns, totals, outputs, assistants, latencies = [], [], [], [], []
    over = 0
    for s in iter_sessions(path):
        n_sessions += 1
        sources[s.source] += 1
        turns.append(len(s.turns))
        total = s.trace_tokens()
        totals.append(total)

        if max_model_len and total > max_model_len:
            over += 1
        for t in s.turns:
            assistants.append(t.assistant_len_tokens)
            for o in t.observations:
                kinds[o.kind] += 1
                if o.kind == "tool":
                    tools[o.name or "?"] += 1

                outputs.append(o.output_len_tokens)
                latency_sources[o.latency_source] += 1
                if o.latency_s is not None:
                    latencies.append(o.latency_s)

    _fields = {
        "file": path,
        "sessions": n_sessions,
        "sources": dict(sources),
        "turns_per_session": _q(turns),
        "trace_tokens_per_session": _q(totals),
        "sessions_over_max_model_len": over if max_model_len else None,
        "assistant_len_tokens": _q(assistants),
        "observation_output_len_tokens": _q(outputs),
        "observation_kinds": dict(kinds),
        "top_tools": dict(tools.most_common(20)),
    }

    _fields.update({"latency_sources": dict(latency_sources), "recorded_latency_s": _q(latencies)})

    return _fields


def main(argv: list[str] | None = None) -> int:
    """Print the trace summary as JSON.

    Args:
        argv: Command-line arguments passed to parse arguments.

    Returns:
        Zero.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path")
    p.add_argument("--max-model-len", type=int, default=None)
    args = p.parse_args(argv)
    print(json.dumps(stats(args.path, args.max_model_len), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
