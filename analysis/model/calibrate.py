"""Fit the cost model to one machine's microbenchmarks and check it on held-out points.

The fit uses three sweeps, each for the terms it isolates:

- ``prefill``: P's compute efficiency ``eta_p`` and the per-iteration overhead,
  from server-side TTFT, which excludes client and HTTP time.
- ``interference``: D's effective memory bandwidth from the no-append control
  gaps, then D's mixed-batch efficiency ``eta_d`` from victim gaps during
  inline appends.
- ``resume``: the offload round trip. It is fitted to the measured TTFT
  difference between offload with a ready prefix and inline on the same cell,
  so client request time, which both routes pay, cancels.
- ``resume`` and ``transfer``: the link rate from the staged pull warm-up, and
  the transfer overhead from the smallest ``transfer`` point.

Held-out checks compare predicted and measured staged recompute warm-ups and
unstaged offload TTFT, again as differences from inline where client time
would otherwise enter.

``uv run python -m analysis.model.calibrate results/measure-first-2026-12-05/a100 --out PARAMS.json``
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from analysis.model import cost, spec

K = 1024
SEED_GEN = 64
# bench.micro victims are 4k prompts that have decoded part of their output.
VICTIM_CONTEXT = 4 * K + 768

Cells = dict[tuple[int, int, int, int], dict[str, list[dict[str, str]]]]


@dataclass(frozen=True)
class Hardware:
    """Spec-sheet peaks for one GPU and the KV capacity the workers reported."""

    peak_flops_per_s: float
    memory_bytes_per_s: float
    p_capacity_tokens: int


A100_SXM_80GB = Hardware(312e12, 2.039e12, 626_624)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _median_by(rows: list[dict[str, str]], keys: tuple[str, ...], value) -> dict[tuple, float]:
    groups: dict[tuple, list[float]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(value(row))
    return {k: statistics.median(v) for k, v in groups.items()}


def _resume_prefix(m_h: int, m_r: int) -> int:
    """Return the session prefix that ``bench.micro.resume`` builds for a point."""
    if m_r == 0:
        return max(m_h, 4 * K) + SEED_GEN
    return m_h + SEED_GEN + m_r + SEED_GEN


def fit_prefill(p: cost.Parameters, rows: list[dict[str, str]]) -> tuple[float, float, float, float]:
    """Grid-fit ``eta_p``, the iteration overhead and a per-request constant to server prefill TTFT.

    The per-request constant covers scheduling and the first sampling step,
    which the iteration model does not price. It is reported, not used,
    because the offload round trip absorbs it.

    Returns:
        ``(eta_p, overhead_s, request_s, rms_relative_error)``.
    """
    points = _median_by(
        rows,
        ("context_tokens", "append_tokens"),
        lambda r: json.loads(r["server_metrics"])["time_to_first_token_ms"] / 1000,
    )
    measured = np.array(list(points.values()))
    best = (1.0, 0.0, 0.0, float("inf"))
    for eta in np.linspace(0.2, 1.0, 81):
        for overhead in np.linspace(0.0, 0.008, 33):
            q = replace(p, eta_p=float(eta), overhead_s=float(overhead))
            model = np.array([cost.prefill_s(q, int(n), int(x)) for (x, n) in points])
            request = max(0.0, float(np.mean(measured - model)))
            rms = float(np.sqrt(np.mean(np.square((model + request) / measured - 1))))
            if rms < best[3]:
                best = (float(eta), float(overhead), request, rms)
    return best


def fit_decode(p: cost.Parameters, rows: list[dict[str, str]]) -> tuple[float, float, float]:
    """Fit D's effective memory bandwidth to control gaps and ``eta_d`` to inline victim gaps.

    Returns:
        ``(memory_bytes_per_s, eta_d, rms_relative_error_of_victim_gaps)``.
    """
    b = int(rows[0]["b"])
    control = statistics.median(float(r["control_gap_mean_s"]) for r in rows)
    m = p.model
    memory_s = control - p.overhead_s
    if memory_s <= 0:
        raise ValueError("decode control gap is below the fitted iteration overhead")
    memory_bytes_per_s = (m.weight_bytes + m.kv_bytes_per_token * b * VICTIM_CONTEXT) / memory_s
    q = replace(p, memory_bytes_per_s=memory_bytes_per_s)

    gaps = _median_by(rows, ("prefix_tokens", "append_tokens"), lambda r: float(r["victim_gap_mean_s"]))
    best = (1.0, float("inf"))
    for eta in np.linspace(0.1, 1.0, 91):
        d = replace(q, eta_d=float(eta))
        errors = []
        for (x, n), measured in gaps.items():
            r = cost.Resume(int(n), int(x), b, VICTIM_CONTEXT)
            errors.append(cost.decode_slowdown(d, r) * cost.decode_s(d, r) / measured - 1)
        rms = float(np.sqrt(np.mean(np.square(errors))))
        if rms < best[1]:
            best = (float(eta), rms)
    return memory_bytes_per_s, best[0], best[1]


def fit_link(p: cost.Parameters, resume: list[dict[str, str]], transfer: list[dict[str, str]]) -> tuple[float, float]:
    """Return ``(transfer_overhead_s, link_bytes_per_s)`` from the smallest transfer and the 8k staged pull."""
    smallest = min(int(float(r["n_tokens"])) for r in transfer)
    overhead = statistics.median(float(r["xfer_time_s"]) for r in transfer if int(float(r["n_tokens"])) == smallest)
    pulls = [r for r in resume if r["route"] == "staged" and r["stage_mode"] == "pull" and r["warmup_s"]]
    pulled = statistics.median(int(float(r["m_h_actual"])) for r in pulls)
    warmup = statistics.median(float(r["warmup_s"]) for r in pulls)
    return overhead, p.model.kv_bytes_per_token * pulled / (warmup - overhead)


def _resume_cells(rows: list[dict[str, str]]) -> Cells:
    cells: Cells = defaultdict(lambda: defaultdict(list))
    for r in rows:
        route = r["route"] + (f"/{r['stage_mode']}" if r["stage_mode"] else "")
        cells[(int(r["m_h"]), int(r["m_r"]), int(r["append_tokens"]), int(r["b"]))][route].append(r)
    return cells


def _ttft(rows: list[dict[str, str]]) -> float:
    return statistics.median(float(r["resume_ttft_s"]) for r in rows)


def fit_round_trip(p: cost.Parameters, cells: Cells) -> tuple[float, list[dict[str, Any]]]:
    """Fit the offload round trip to (staged offload - inline) TTFT at ready prefixes."""
    pairs = []
    for (m_h, m_r, n, b), routes in cells.items():
        x = _resume_prefix(m_h, m_r)
        r = cost.Resume(n, x, b, VICTIM_CONTEXT)
        model_gap = cost.offload_cost(p, r).resume_s - p.round_trip_s - cost.inline_cost(p, r).resume_s
        for route in ("staged/pull", "staged/recompute"):
            if route in routes and "inline" in routes:
                measured_gap = _ttft(routes[route]) - _ttft(routes["inline"])
                pairs.append(
                    {"cell": (m_h, m_r, n), "route": route, "measured_gap_s": measured_gap, "model_gap_s": model_gap}
                )
    round_trip = max(0.0, statistics.median(pr["measured_gap_s"] - pr["model_gap_s"] for pr in pairs))
    return round_trip, pairs


def check(p: cost.Parameters, cells: Cells) -> list[dict[str, Any]]:
    """Compare predictions with held-out measurements."""
    out = []
    for (m_h, m_r, n, b), routes in sorted(cells.items()):
        x = _resume_prefix(m_h, m_r)
        r = cost.Resume(n, x, b, VICTIM_CONTEXT)
        inline = cost.inline_cost(p, r).resume_s
        if "staged/recompute" in routes and routes["staged/recompute"][0]["warmup_s"]:
            missing = m_h + m_r + (SEED_GEN if m_r else 0)
            work = cost.prefix_work(p, x, 0, missing)
            measured = statistics.median(float(q["warmup_s"]) for q in routes["staged/recompute"])
            out.append(
                {
                    "check": "recompute warm-up",
                    "cell": (m_h, m_r, n),
                    "model_s": work.recompute_s,
                    "measured_s": measured,
                }
            )
        if "pull_on_return" in routes and "inline" in routes:
            work = cost.prefix_work(p, x, m_h if m_r else m_h - 1, m_r + (SEED_GEN if m_r else 0))
            model_gap = cost.offload_cost(p, r, work.total_s, prefix_transfer_s=work.transfer_s).resume_s - inline
            measured_gap = _ttft(routes["pull_on_return"]) - _ttft(routes["inline"])
            out.append(
                {
                    "check": "unstaged offload - inline",
                    "cell": (m_h, m_r, n),
                    "model_s": model_gap,
                    "measured_s": measured_gap,
                }
            )
    for row in out:
        row["error"] = row["model_s"] / row["measured_s"] - 1
    return out


def calibrate(micro_dir: Path, hw: Hardware = A100_SXM_80GB) -> dict[str, Any]:
    """Fit parameters for one machine and return them with fit errors and held-out checks."""
    p = replace(
        spec.spec_parameters(),
        peak_flops_per_s=hw.peak_flops_per_s,
        memory_bytes_per_s=hw.memory_bytes_per_s,
        p_capacity_tokens=hw.p_capacity_tokens,
    )
    eta_p, overhead, request, prefill_rms = fit_prefill(p, _rows(micro_dir / "prefill/prefill.csv"))
    p = replace(p, eta_p=eta_p, overhead_s=overhead)
    memory, eta_d, decode_rms = fit_decode(p, _rows(micro_dir / "interference/interference.csv"))
    p = replace(p, memory_bytes_per_s=memory, eta_d=eta_d)

    resume = _rows(micro_dir / "resume/resume.csv") + _rows(micro_dir / "resume_recompute/resume.csv")
    transfer_overhead, link = fit_link(p, resume, _rows(micro_dir / "transfer/transfer.csv"))
    p = replace(p, transfer_overhead_s=transfer_overhead, link_bytes_per_s=link)
    cells = _resume_cells(resume)
    round_trip, pairs = fit_round_trip(p, cells)
    p = replace(p, round_trip_s=round_trip)

    params = asdict(p)
    params["model"] = asdict(p.model)
    return {
        "parameters": params,
        "fit": {
            "prefill_rms": prefill_rms,
            "prefill_request_s": request,
            "victim_gap_rms": decode_rms,
            "round_trip_pairs": pairs,
        },
        "checks": check(p, cells),
    }


def parameters_from(result: dict[str, Any]) -> cost.Parameters:
    """Rebuild ``cost.Parameters`` from a calibration result."""
    values = dict(result["parameters"])
    values["model"] = cost.Model(**values["model"])
    return cost.Parameters(**values)


def main() -> None:
    """Fit, print a summary and write the result JSON."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("micro_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    result = calibrate(args.micro_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, default=list) + "\n")

    p = result["parameters"]
    print(
        f"eta_p={p['eta_p']:.3f} overhead={p['overhead_s'] * 1e3:.2f} ms eta_d={p['eta_d']:.3f} "
        f"mem={p['memory_bytes_per_s'] / 1e9:.0f} GB/s link={p['link_bytes_per_s'] / 1e9:.1f} GB/s "
        f"xfer_overhead={p['transfer_overhead_s'] * 1e3:.2f} ms round_trip={p['round_trip_s'] * 1e3:.1f} ms"
    )
    fit = result["fit"]
    print(
        f"fit rms: prefill {fit['prefill_rms']:.1%} (+{fit['prefill_request_s'] * 1e3:.1f} ms per request), "
        f"victim gaps {fit['victim_gap_rms']:.1%}"
    )
    for pair in fit["round_trip_pairs"]:
        print(
            f"  round-trip pair {pair['cell']} {pair['route']}: "
            f"measured offload-inline {pair['measured_gap_s'] * 1e3:.0f} ms, "
            f"model without round trip {pair['model_gap_s'] * 1e3:.0f} ms"
        )
    for row in result["checks"]:
        print(
            f"  {row['check']:26} {row['cell']}: model {row['model_s'] * 1e3:6.0f} ms, "
            f"measured {row['measured_s'] * 1e3:6.0f} ms ({row['error']:+.0%})"
        )


if __name__ == "__main__":
    main()
