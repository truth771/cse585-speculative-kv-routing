"""Measure staging outcomes, live predictor accuracy and victim gaps from decision logs.

The decision log is the proxy's ``proxy.jsonl``; request timing comes from the
replayer's ``requests.jsonl``. Both use the same host clock.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

# Victim-gap attribution considers D prefills of at least this many uncached tokens.
VICTIM_PREFILL_MIN_TOKENS = 256


def quantiles(values: pd.Series | np.ndarray) -> dict[str, float | int | None]:
    """Summarize numeric values with their count, mean, quantiles and maximum.

    Args:
        values: Numeric values.

    Returns:
        N, mean, p50, p90, p99, and max.
    """
    v = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy()
    if len(v) == 0:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "p99": None, "max": None}

    return {
        "n": int(len(v)),
        "mean": float(v.mean()),
        "p50": float(np.percentile(v, 50)),
        "p90": float(np.percentile(v, 90)),
        "p99": float(np.percentile(v, 99)),
        "max": float(v.max()),
    }


def staging_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize closed warm-ups and their unused work from staging records.

    Unused transfer is reported only when records attribute it; otherwise
    ``wasted_transfer_tokens`` is None and ``n_transfer_unattributed`` counts the gaps.

    Args:
        events: Events used by this function.

    Returns:
        The fields 2.
    """
    rows = [row for row in events if row["event"] == "staging"]
    transfer = [row.get("wasted_transfer_tokens") for row in rows]

    _fields_2 = {
        "n": len(rows),
        "final_states": dict(Counter(str(row.get("final_state")) for row in rows)),
        "modes": dict(Counter(str(row.get("mode")) for row in rows)),
        "wasted_compute_tokens": int(sum(row.get("wasted_compute_tokens") or 0 for row in rows)),
        "wasted_transfer_tokens": None if None in transfer else int(sum(v for v in transfer if v is not None)),
    }

    _fields_2.update(
        {
            "n_transfer_unattributed": sum(v is None for v in transfer),
            "p_lease_unused": sum(bool(row.get("p_lease_unused")) for row in rows),
            "late_wait_s": quantiles(
                pd.Series(
                    [row["late_wait_s"] for row in events if row["event"] == "request" and row.get("late_wait_s")]
                )
            ),
        }
    )

    return _fields_2


def _scores(tp: int, fp: int, fn: int, tn: int) -> dict[str, Any]:
    """Compute the scores.

    Args:
        tp: Tp as a number.
        fp: Fp as a number.
        fn: Function as a number.
        tn: Tn as a number.

    Returns:
        Tp, fp, fn, tn, precision, and recall.
    """
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def predictor_live(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Score live staging decisions against the actual append length.

    A tool event counts when its record has a finite cutoff and a known append
    length. A staging record with a worker dispatch time is a positive decision.
    The label uses the cutoff logged at tool time.

    Args:
        events: Events walked one row at a time.

    Returns:
        Overall and per-tool confusion counts with precision and recall, and the
        fraction of long resumes that reused a warm-up completed before tool return.
    """
    dispatched = {
        (row["session_id"], row["turn_idx"]): row
        for row in events
        if row["event"] == "staging" and row.get("t_send") is not None
    }
    resumes = {(row["session_id"], row.get("turn_idx")): row for row in events if row["event"] == "request"}

    per_tool: dict[str, list[int]] = {}
    overall = [0, 0, 0, 0]
    n_long = n_ready = 0
    for row in events:
        if row["event"] != "tool_call" or row.get("l_star_0") is None or row.get("truth_new_tokens") is None:
            continue
        key = (row["session_id"], row["turn_idx"])
        long = row["truth_new_tokens"] >= row["l_star_0"]

        staged = key in dispatched

        index = 0 if long and staged else 1 if staged else 2 if long else 3
        categories = row.get("categories") or []
        tool = str(categories[0]) if len(categories) == 1 else "multi"
        overall[index] += 1
        per_tool.setdefault(tool, [0, 0, 0, 0])[index] += 1

        if long:
            n_long += 1
            resume = resumes.get((row["session_id"], row["turn_idx"] + 1))
            stage = dispatched.get(key)

            if (
                stage is not None
                and resume is not None
                and resume.get("route") == "Pstaged>D"
                and stage.get("t_done") is not None
                and stage["t_done"] <= resume.get("t_recv", 0.0)
            ):
                n_ready += 1

    return {
        "overall": _scores(*overall),
        "per_tool": {tool: _scores(*counts) for tool, counts in sorted(per_tool.items())},
        "n_long": n_long,
        "long_reused_ready_fraction": n_ready / n_long if n_long else None,
    }


def _stream_times(row: pd.Series) -> list[float]:
    """Return a request's distinct absolute token timestamps in stream order.

    Args:
        row: Numeric row.

    Returns:
        The times.
    """
    rel = row.get("token_times")
    if not isinstance(rel, list) or pd.isna(row.get("t_send")):
        return []
    times = sorted({row["t_send"] + t for t in rel})
    return times


def victim_gaps(req: pd.DataFrame, events: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare client inter-chunk gaps that overlap estimated D prefills with other gaps.

    A D prefill is a resume routed ``D`` with at least ``VICTIM_PREFILL_MIN_TOKENS``
    appended tokens. Its interval runs from the proxy's D dispatch to the
    replayer's first generation-bearing chunk for that request. A victim gap is
    the time between two distinct chunk timestamps of another stream; chunks
    carrying several tokens count once. Gaps that overlap any interval are
    compared with the remaining gaps of the same streams.

    Args:
        req: Request whose empty is read.
        events: Events walked one row at a time.

    Returns:
        Counts, means and medians of both gap sets in seconds, their ratio, and
        ``coverage``: the fraction of qualifying prefills with an estimated interval.
    """
    if req.empty:
        return {"n_prefills": 0}
    first_token = {
        (sid, int(turn)): t
        for sid, turn, t in zip(req["session_id"], req["turn_idx"], req["t_first_token"], strict=True)
        if pd.notna(t)
    }
    intervals = []

    n_prefills = 0

    for row in events:
        if row["event"] != "request" or row.get("route") != "D" or (row.get("n") or 0) < VICTIM_PREFILL_MIN_TOKENS:
            continue

        n_prefills += 1

        decode = [phase for phase in row.get("phases") or [] if phase.get("role") == "decode"]

        end = first_token.get((row["session_id"], row.get("turn_idx")))

        if decode and decode[0].get("t_send") is not None and end is not None:
            intervals.append((decode[0]["t_send"], end, (row["session_id"], row.get("turn_idx"))))

    overlap: list[float] = []
    other: list[float] = []
    for _, row in req.iterrows():
        times = _stream_times(row)
        own = (row["session_id"], int(row["turn_idx"]))
        stream_overlap, stream_other = [], []
        for a, b in zip(times, times[1:], strict=False):
            hit = any(a < end and b > start for start, end, key in intervals if key != own)

            (stream_overlap if hit else stream_other).append(b - a)
        if stream_overlap:
            overlap += stream_overlap
            other += stream_other

    mean_overlap = float(np.mean(overlap)) if overlap else None
    mean_other = float(np.mean(other)) if other else None

    _fields = {
        "n_prefills": n_prefills,
        "n_intervals": len(intervals),
        "coverage": len(intervals) / n_prefills if n_prefills else None,
        "n_overlap_gaps": len(overlap),
        "n_other_gaps": len(other),
        "mean_overlap_gap_s": mean_overlap,
        "mean_other_gap_s": mean_other,
        "p50_overlap_gap_s": float(np.median(overlap)) if overlap else None,
    }

    _fields.update(
        {
            "p50_other_gap_s": float(np.median(other)) if other else None,
            "ratio": mean_overlap / mean_other if mean_overlap is not None and mean_other else None,
        }
    )

    return _fields


def bytes_transferred(deltas: dict[str, dict[str, float]]) -> dict[str, float | None]:
    """Return each worker's ``vllm:nixl_bytes_transferred_sum`` delta, or None if absent.

    Args:
        deltas: Deltas used by this function.

    Returns:
        The bytes transferred.
    """
    return {server: values.get("vllm:nixl_bytes_transferred_sum") for server, values in deltas.items()}
