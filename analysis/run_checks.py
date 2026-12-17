"""Check decode load and capacity from proxy load records and worker metric polls.

The mean decode batch ``b`` is a time average of the proxy's ``load`` records.
The load window is the middle half of the run's planned arrival interval, so
runs with the same seed, rate and session count share the window rule. The
full-run mean is reported separately. The capacity check passes when every
decoder's peak KV usage stays below 1.0 and no decoder reports preemptions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from common.util import read_jsonl


def consumer_names(cfg: dict[str, Any]) -> list[str]:
    """Return the names of all decode workers, or the single combined worker.

    Args:
        cfg: Configuration used by this function.

    Returns:
        Whether any condition holds.
    """
    deployment = (cfg.get("deployments") or {}).get(cfg.get("deployment")) or {}
    instances = deployment.get("instances") or {}
    consumers = [name for name, inst in instances.items() if inst.get("kv_role") == "kv_consumer"]
    return consumers or (list(instances) if len(instances) == 1 else [])


def load_window(run_dir: Path) -> tuple[float, float] | None:
    """Return the explicit scoring window or the middle half of the arrival interval.

    The replayer records the planned interval for open-loop runs, so runs with
    the same seed, rate and session count share the window rule.

    Args:
        run_dir: Run directory passed to replay summary.

    Returns:
        The load window.
    """
    return _load_window(_replay_summary(run_dir))


def _replay_summary(run_dir: Path) -> dict[str, Any]:
    """Compute the replay summary.

    Args:
        run_dir: Filesystem path of the run directory.

    Returns:
        The replay summary.
    """
    path = run_dir / "replay_summary.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def _load_window(summary: dict[str, Any]) -> tuple[float, float] | None:
    """Load the window.

    Args:
        summary: Summary used by this function.

    Returns:
        The sum and the sum, or nothing when it is absent.
    """
    if "measurement_window" in summary or "load_checkpoint" in summary:
        window = summary.get("measurement_window")
        return tuple(window) if window else None
    interval = summary.get("arrival_interval") or {}
    t_first, t_last = interval.get("t_first"), interval.get("t_last")
    if t_first is None or t_last is None or t_last <= t_first:
        return None
    span = t_last - t_first

    return t_first + span / 4, t_first + 3 * span / 4


def time_average(
    samples: list[tuple[float, float]], start: float | None = None, end: float | None = None
) -> float | None:
    """Average a step function that holds each sample's value until the next sample.

    Args:
        samples: ``(time, value)`` pairs in any order.
        start: Window start, defaulting to the first sample time.
        end: Window end, defaulting to the last sample time.

    Returns:
        The time-weighted mean over the window, or None when the window has no samples.
    """
    points = sorted(samples)
    if not points:
        return None
    start = points[0][0] if start is None else start
    end = points[-1][0] if end is None else end
    if end <= start:
        inside = [v for t, v in points if start <= t <= end] or [points[-1][1]]
        return float(np.mean(inside))

    total = 0.0
    for (t, value), (t_next, _) in zip(points, [*points[1:], (end, 0.0)], strict=True):
        lo, hi = max(t, start), min(t_next, end)
        if hi > lo:
            total += value * (hi - lo)
    # The last sample holds until the window end; nothing is known before the first sample.
    covered = end - max(start, points[0][0])
    return total / covered if covered > 0 else None


def _poll_series(run_dir: Path, server: str, metric: str) -> list[tuple[float, float]]:
    """Compute the poll series.

    Args:
        run_dir: Filesystem path of the run directory.
        server: Server text.
        metric: Metric text.

    Returns:
        The poll series.
    """
    path = Path(run_dir) / "metrics" / "poll.jsonl"
    if not path.exists():
        return []
    return [(row["t"], float(row[metric])) for row in read_jsonl(path) if row.get("server") == server and metric in row]


def table_max_b(cfg: dict[str, Any]) -> int | None:
    """Return the largest decode batch in the configured thresholds table, if it loads.

    Args:
        cfg: Configuration used by this function.

    Returns:
        The table max b, or nothing when it is absent.
    """
    from common.config import resolve_path
    from proxy.cost import CostModel

    path = resolve_path((cfg.get("cost") or {}).get("thresholds_file"))
    if path is None or not path.is_file():
        return None
    try:
        return CostModel.load(path).batch_sizes[-1]
    except (OSError, ValueError):
        return None


def run_checks(
    run_dir: Path, cfg: dict[str, Any], events: list[dict[str, Any]], deltas: dict[str, dict[str, float]]
) -> dict[str, Any]:
    """Compute decode load, D capacity, expiries and preemptions for one run.

    Args:
        run_dir: Run directory passed to replay summary.
        cfg: Configuration passed to table max b.
        events: Events used by this function.
        deltas: Deltas used by this function.

    Returns:
        ``mean_b_window`` (middle half of the arrival interval), ``mean_b_full``,
        ``share_above_table_b``, ``d_kv_usage_avg``, ``d_kv_usage_peak``,
        ``d_expired_reqs``, ``d_preemptions`` and ``capacity_ok``. Values the
        run did not record are None; ``capacity_ok`` is None without KV samples.
    """
    loads = [(row["t"], float(row["b"])) for row in events if row["event"] == "load"]
    replay_summary = _replay_summary(run_dir)
    window = _load_window(replay_summary)
    max_b = table_max_b(cfg)
    decisions = [row for row in events if row["event"] == "request"]

    decoders = consumer_names(cfg)
    usage = [_poll_series(run_dir, name, "vllm:kv_cache_usage_perc") for name in decoders]
    averages = [average for series in usage if (average := time_average(series)) is not None]
    decoder_deltas = [deltas.get(name, {}) for name in decoders]
    preemptions = sum(
        delta.get("vllm:num_preemptions_total", delta.get("vllm:num_preemptions", 0.0)) for delta in decoder_deltas
    )

    peak = max((v for series in usage for _, v in series), default=None)
    capacity_ok = None
    if peak is not None and (preemptions or peak >= 1.0):
        capacity_ok = False
    elif peak is not None and all(usage):
        capacity_ok = True

    checks = {
        "load_window": list(window) if window else None,
        "mean_b_window": time_average(loads, *window) if window and loads else None,
        "mean_b_full": time_average(loads) if loads else None,
        "n_load_samples": len(loads),
        "table_max_b": max_b,
        "share_above_table_b": float(np.mean([row.get("b", 0) > max_b for row in decisions]))
        if max_b is not None and decisions
        else None,
    }

    checks.update(
        {
            "d_instance": next(iter(decoders), None),
            "d_kv_usage_avg": float(np.mean(averages)) if averages else None,
            "d_kv_usage_peak": peak,
            "d_expired_reqs": sum(delta.get("vllm:nixl_num_kv_expired_reqs_total", 0.0) for delta in decoder_deltas),
            "d_preemptions": preemptions,
            "capacity_ok": capacity_ok,
        }
    )

    if len(decoders) > 1:
        checks["d_instances"] = decoders
    if (cfg.get("replay") or {}).get("duration_s") is not None:
        instances = cfg["deployments"][cfg["deployment"]]["instances"]
        queues = {name: _poll_series(run_dir, name, "vllm:num_requests_waiting") for name in instances}
        if window:
            checks["load_by_minute"] = _minute_load(*window, loads, queues)
        first = (replay_summary.get("arrival_interval") or {}).get("t_first")

        end = replay_summary.get("t_end")
        if first is not None and end is not None and end > first:
            end = min(end, first + cfg["replay"]["duration_s"])
            running = {name: _poll_series(run_dir, name, "vllm:num_requests_running") for name in instances}
            minutes = _minute_load(first, end, loads, queues)
            for row in minutes:
                start = first + row["offset_s"]
                stop = start + row["duration_s"]

                row["mean_running"] = {name: time_average(samples, start, stop) for name, samples in running.items()}
                per_worker = [avg for series in usage if (avg := time_average(series, start, stop)) is not None]
                row["d_kv_usage_avg"] = float(np.mean(per_worker)) if per_worker else None
                row["d_kv_usage_peak"] = max(
                    (value for series in usage for t, value in series if start <= t < stop), default=None
                )

                row["in_scoring_window"] = window is not None and window[0] <= start and stop <= window[1]
            checks["full_replay_load_by_minute"] = minutes
    return checks


def _minute_load(
    first: float, last: float, loads: list[tuple[float, float]], queues: dict[str, list[tuple[float, float]]]
) -> list[dict[str, Any]]:
    """Compute the minute load.

    Args:
        first: First as a number.
        last: Last as a number.
        loads: Loads passed to time average.
        queues: Queues used by this function.

    Returns:
        The rows.
    """
    rows = []
    for offset in range(0, int(np.ceil(last - first)), 60):
        start = first + offset
        end = min(start + 60, last)

        rows.append(
            {
                "offset_s": offset,
                "duration_s": end - start,
                "mean_b": time_average(loads, start, end),
                "mean_waiting": {name: time_average(samples, start, end) for name, samples in queues.items()},
            }
        )

    return rows
