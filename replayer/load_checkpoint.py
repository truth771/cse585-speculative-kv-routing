"""Evaluate the early load check using the proxy and worker logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from analysis.run_checks import time_average


def _complete_rows(path: Path) -> list[dict[str, Any]]:
    """Compute the complete rows.

    Args:
        path: Path whose exists is read.

    Returns:
        The complete rows.
    """
    if not path.exists():
        return []
    # The proxy may be writing the last line while this process reads.
    complete, _, _ = path.read_text().rpartition("\n")
    return [json.loads(line) for line in complete.splitlines()]


def assess_load(
    run_dir: Path, end: float, window_s: float, target_b: float | None, decode_workers: tuple[str, ...] = ("D",)
) -> dict[str, Any]:
    """Check recent mean decode load and capacity across all decode workers.

    Args:
        run_dir: Filesystem path of the run directory.
        end: End passed to time average.
        window_s: Window s as a number.
        target_b: Target b as a number.
        decode_workers: Decode workers used by this function.

    Returns:
        Ok, reasons, window s, target b, mean b, d kv peak, and d preemptions.
    """
    start = end - window_s
    rows = _complete_rows(run_dir / "proxy.jsonl")
    loads = [(row["t"], row["b"]) for row in rows if row.get("event") == "load" and start <= row["t"] <= end]
    polls = [row for row in _complete_rows(run_dir / "metrics" / "poll.jsonl") if start <= row["t"] <= end]
    d_polls = [row for row in polls if row["server"] in decode_workers]

    mean_b = time_average(loads, start, end)
    kv_samples = [row for row in d_polls if "vllm:kv_cache_usage_perc" in row]
    peak_kv = max((row["vllm:kv_cache_usage_perc"] for row in kv_samples), default=None)
    complete_workers = set(decode_workers) == {row["server"] for row in kv_samples}
    preemptions = [row.get("vllm:num_preemptions_total", row.get("vllm:num_preemptions", 0)) for row in d_polls]

    reasons = []

    if len(loads) < 2 or loads[0][0] > start + 5 or loads[-1][0] < end - 5 or peak_kv is None or not complete_workers:
        reasons.append("incomplete load telemetry")

    if target_b is not None and mean_b is not None and not 0.9 * target_b <= mean_b <= 1.1 * target_b:
        reasons.append("reactive decode load outside target band")

    if peak_kv is not None and peak_kv >= 0.90:
        reasons.append("D KV occupancy reached 90%")

    if any(preemptions):
        reasons.append("D preempted")

    return {
        "ok": not reasons,
        "reasons": reasons,
        "window_s": window_s,
        "target_b": target_b,
        "mean_b": mean_b,
        "d_kv_peak": peak_kv,
        "d_preemptions": max(preemptions, default=None),
    }
