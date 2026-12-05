"""Define the microbenchmark grids and exclude points that cannot run.

k is 1,024 tokens, and prompt plus generated tokens stay within 40,960. A
point is excluded when its prompt and generation exceed that limit. It is also
excluded when a worker's KV capacity cannot hold the victims, the appending
session and any held handle blocks at once.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

K = 1024


CONTEXT_LIMIT = 40960


MAX_PROMPT = 39 * K


DEFAULT_REPEATS = 5


TRANSFER_REPEATS = 10


VICTIM_MAX_TOKENS = (768, 1536)


DECODE_MAX_TOKENS = 256


SEED_GEN = 64


# A40 estimate for dry runs: about 38 GB of KV at 114,688 bytes per token.
DRY_RUN_CAPACITY = 330_000


def decode_grid() -> list[dict[str, Any]]:
    """Return decode points: b streams at context c."""
    return [{"b": b, "context_tokens": c} for b in (1, 4, 16, 32, 64) for c in (2 * K, 8 * K, 32 * K)]


def interference_grid(gate_points_only: bool = False) -> list[dict[str, Any]]:
    """Return the long-append sweep (with the interference-gate points flagged) and the mixed-fit points."""
    points = []
    for b, a in itertools.product((0, 4, 16, 32, 64), (64, 256, K, 4 * K, 8 * K, 16 * K, 32 * K)):
        gate_point = b == 16 and a in (8 * K, 16 * K)
        points.append(
            {
                "b": b,
                "prefix_tokens": K,
                "victim_context_tokens": 4 * K,
                "append_tokens": a,
                "gate_point": gate_point,
                "fit": False,
            }
        )
    for x in (2 * K, 8 * K, 32 * K):
        for a in (64, 256, K, 2048 - 1):
            points.append(
                {
                    "b": 1,
                    "prefix_tokens": x,
                    "victim_context_tokens": x,
                    "append_tokens": a,
                    "gate_point": False,
                    "fit": True,
                }
            )
    return [p for p in points if p["gate_point"]] if gate_points_only else points


def prefill_grid() -> list[dict[str, Any]]:
    """Return prefill points with c + L within the 39k prompt limit."""
    out = []
    for c, length in itertools.product((0, 8 * K, 24 * K), (256, K, 2 * K, 8 * K, 16 * K, 32 * K)):
        if c + length <= MAX_PROMPT:
            out.append({"context_tokens": c, "append_tokens": length})
    return out


def transfer_grid(victims: bool = False) -> list[dict[str, Any]]:
    """Return transfer points; with victims, b = 16 at n in {8k, 32k}."""
    if victims:
        return [{"n_tokens": n, "b": 16, "victims": True} for n in (8 * K, 32 * K)]
    return [{"n_tokens": n, "b": 0, "victims": False} for n in (64, K, 4 * K, 8 * K, 16 * K, 32 * K, MAX_PROMPT)]


def resume_grid(retention: bool = False) -> list[dict[str, Any]]:
    """Return resume-by-route points, or retention points with ``retention``.

    The ``m_h`` sweep runs at ``m_r = 0``; the ``m_r`` sweep runs at ``m_h`` about
    1k. Only legal combinations are returned: the offload-ready route needs no
    missing prefix, and the context must fit the 39k prompt limit.
    """
    if retention:
        return [
            {"retention": True, "prefix_tokens": 16 * K, "wait_s": w, "loaded": loaded, "b": 16 if loaded else 0}
            for loaded in (False, True)
            for w in (1.0, 10.0, 60.0)
        ]
    states = [{"m_h": m, "m_r": 0} for m in (0, 8 * K, 32 * K)] + [{"m_h": K, "m_r": m} for m in (4 * K, 16 * K)]
    points: list[dict[str, Any]] = []
    for state, append, b in itertools.product(states, (64, K, 4 * K, 16 * K), (0, 16)):
        missing = state["m_h"] + state["m_r"]
        routes = ["inline", "offload_ready"] if missing == 0 else ["inline", "pull_on_return", "staged"]
        for route in routes:
            modes = ["pull", "recompute"] if route == "staged" else [None]
            for mode in modes:
                points.append(
                    {
                        "retention": False,
                        "route": route,
                        "stage_mode": mode,
                        "append_tokens": append,
                        "b": b,
                        "wait_s": 10.0,
                        **state,
                    }
                )
    return [p for p in points if resume_context(p) + int(p["append_tokens"]) <= MAX_PROMPT]


def resume_smoke_grid() -> list[dict[str, Any]]:
    """Return the resume points that decide whether staging beats the other routes.

    The subset keeps handle-covered prefixes of 8k and 32k, appends of 1k and 4k,
    and b in {0, 16}, with every route those states allow. It is a short check to
    run before the full sweep, not a calibration input.
    """
    return [
        p for p in resume_grid() if p["m_r"] == 0 and p["m_h"] in (8 * K, 32 * K) and p["append_tokens"] in (K, 4 * K)
    ]


def queue_grid() -> list[dict[str, Any]]:
    """Return target P utilizations from 0.2 to 0.9."""
    return [{"utilization": round(u, 1)} for u in np.arange(0.2, 0.95, 0.1)]


def resume_context(point: dict[str, Any]) -> int:
    """Return the session context before the append for a resume point."""
    if point.get("retention"):
        return point["prefix_tokens"]
    m_h, m_r = int(point["m_h"]), int(point["m_r"])
    seed = max(m_h, 4 * K) if m_r == 0 else m_h
    return seed + m_r + 2 * SEED_GEN


def victim_tokens(b: int, context: int) -> int:
    """Return the KV tokens b victims can hold at their longest."""
    return b * (context + VICTIM_MAX_TOKENS[1])


def exclusion(name: str, point: dict[str, Any], caps: dict[str, int]) -> str | None:
    """Return why a point cannot run within the token budget and capacities, or None.

    Args:
        name: Benchmark name.
        point: Grid point.
        caps: KV capacity in tokens for ``P`` and ``D``.
    """
    d_need = p_need = 0
    if name == "decode":
        d_need = point["b"] * (point["context_tokens"] + DECODE_MAX_TOKENS)
        prompt = point["context_tokens"] + DECODE_MAX_TOKENS
    elif name == "interference":
        prompt = point["prefix_tokens"] + point["append_tokens"] + 1
        d_need = victim_tokens(point["b"], point["victim_context_tokens"]) + prompt
        if point["victim_context_tokens"] + VICTIM_MAX_TOKENS[1] > CONTEXT_LIMIT:
            return "victim context exceeds 40,960 tokens"
    elif name == "prefill":
        prompt = point["context_tokens"] + point["append_tokens"] + 1
        p_need = prompt
    elif name == "transfer":
        prompt = point["n_tokens"] + 2
        d_need = victim_tokens(point["b"], 4 * K) + 2 * prompt
        p_need = 2 * prompt
    elif name == "resume":
        context = resume_context(point)
        append = point.get("append_tokens", 0)
        prompt = context + append + 8
        # The seed's held handle stays on D while the resume runs there.
        d_need = victim_tokens(point["b"], 4 * K) + 2 * prompt
        p_need = 2 * prompt + (8 * K if point.get("loaded") else 0)
    else:
        prompt = 16 * K
        p_need = prompt
    if prompt > CONTEXT_LIMIT:
        return f"prompt plus generation {prompt} exceeds {CONTEXT_LIMIT}"
    if d_need > caps.get("D", math.inf):
        return f"D needs {d_need} KV tokens, capacity {caps['D']}"
    if p_need > caps.get("P", math.inf):
        return f"P needs {p_need} KV tokens, capacity {caps['P']}"
    return None
