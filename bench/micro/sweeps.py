"""Measure interference, prefill and transfer on the workers.

Each function runs one repeat of one grid point and returns CSV rows. Inputs
are random ordinary token IDs with a distinct cache salt per repeat. Times are
in seconds on the client clock unless a column names the server.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from typing import Any

from bench.client import CounterDelta, random_prompt
from bench.micro.context import Context, VictimPool, mean_or_none, point_salt, with_victims
from bench.micro.grids import K

XFER_TIME = "vllm:nixl_xfer_time_seconds_sum"
BYTES = "vllm:nixl_bytes_transferred_sum"


async def run_interference(ctx: Context, point: dict[str, Any], index: int, repeat: int) -> list[dict[str, Any]]:
    """Measure victim gaps during an append's prefill and in a matched control window.

    Args:
        ctx: Ctx.
        point: Point.
        index: Index.
        repeat: Repeat.

    Returns:
        The computed result.
    """
    salt = point_salt("interference", index, repeat)
    seed = 20_000 * index + repeat
    prefix = random_prompt(point["prefix_tokens"], seed)
    prompt = prefix + random_prompt(point["append_tokens"], seed + 1)

    async def body(pool: VictimPool) -> dict[str, Any]:
        """Body.

        Args:
            pool: Pool.

        Returns:
            The computed result.
        """
        await ctx.d.complete(prefix, 1, stream=False, cache_salt=salt)
        result = await ctx.d.complete(prompt, 1, cache_salt=salt)
        start, end = result.t_send, result.t_first_token or result.t_done
        await asyncio.sleep(0.5)
        control_start = time.time()
        await asyncio.sleep(end - start)
        control_end = time.time()
        chunk = max(1, ctx.caps.get("budget", 2048) - point["b"])

        row = {
            "append_ttft_s": end - start,
            "server_metrics": json.dumps(result.server_metrics),
            "cached_tokens": result.cached_tokens,
            "victim_gap_mean_s": mean_or_none(pool.gaps(start, end)),
        }
        row["control_gap_mean_s"] = mean_or_none(pool.gaps(control_start, control_end))
        row["n_victim_gaps"] = len(pool.gaps(start, end))

        row["mixed_iteration_per_chunk_s"] = (end - start) / math.ceil(point["append_tokens"] / chunk)
        row["achieved_b"] = pool.achieved(start, end)
        return row

    measured = await with_victims(ctx, point["b"], point["victim_context_tokens"], seed + 7, body)
    return [{**point, "repeat": repeat, **measured}]


async def run_prefill(ctx: Context, point: dict[str, Any], index: int, repeat: int) -> list[dict[str, Any]]:
    """Measure TTFT of c + L on P after warming prefix c.

    Args:
        ctx: Ctx.
        point: Point.
        index: Index.
        repeat: Repeat.

    Returns:
        The computed result.
    """
    salt = point_salt("prefill", index, repeat)
    seed = 30_000 * index + repeat
    prefix = random_prompt(point["context_tokens"], seed) if point["context_tokens"] else []
    if prefix:
        await ctx.p.complete(prefix, 1, stream=False, cache_salt=salt)
    result = await ctx.p.complete(prefix + random_prompt(point["append_tokens"], seed + 1), 1, cache_salt=salt)

    return [
        {
            **point,
            "repeat": repeat,
            "client_ttft_s": result.ttft_s,
            "cached_tokens": result.cached_tokens,
            "prompt_tokens": result.prompt_tokens,
            "server_metrics": json.dumps(result.server_metrics),
        }
    ]


async def _transfer_pair(ctx: Context, n: int, salt: str, seed: int, pool: VictimPool | None) -> list[dict[str, Any]]:
    """Measure P-to-D, then D-to-P with the resulting handle, which also frees D's held blocks.

    Args:
        ctx: Ctx.
        n: N.
        salt: Salt.
        seed: Seed.
        pool: Pool.

    Returns:
        The computed result.
    """
    prompt = random_prompt(n, seed)
    rows = []
    d0 = await ctx.d.counters()
    result = await ctx.pair.p_to_d(prompt, 1, cache_salt=salt)
    d_delta = CounterDelta(d0, await ctx.d.counters())
    phase_s = result.decode.t_done - result.decode.t_send
    rows.append(_transfer_row("p_to_d", n, d_delta, phase_s, result.decode.t_send, result.decode.t_done, pool))

    if result.d_handle is None:
        return rows
    await ctx.p.reset_prefix_cache()
    p0 = await ctx.p.counters()
    pulled = await ctx.pair.prefill(prompt + result.decode.token_ids, pull_handle=result.d_handle, cache_salt=salt)
    p_delta = CounterDelta(p0, await ctx.p.counters())
    rows.append(_transfer_row("d_to_p", n, p_delta, pulled.t_done - pulled.t_send, pulled.t_send, pulled.t_done, pool))
    return rows


def _transfer_row(
    direction: str, n: int, delta: CounterDelta, phase_s: float, start: float, end: float, pool: VictimPool | None
) -> dict[str, Any]:
    """Transfer row.

    Args:
        direction: Direction.
        n: N.
        delta: Delta.
        phase_s: Phase s.
        start: Start.
        end: End.
        pool: Pool.

    Returns:
        The computed result.
    """
    xfer = delta.value(XFER_TIME)
    nbytes = delta.value(BYTES)
    tokens = delta.sources()["external_kv_transfer"]

    return {
        "direction": direction,
        "transferred_tokens": tokens,
        "xfer_time_s": xfer,
        "bytes": nbytes,
        "bytes_per_token": nbytes / tokens if tokens else None,
        "phase_s": phase_s,
        "handshake_s": phase_s - xfer,
        "failed_transfers": delta.value("vllm:nixl_num_failed_transfers_total"),
        "victim_gap_mean_s": mean_or_none(pool.gaps(start, end)) if pool else None,
        "achieved_b": pool.achieved(start, end) if pool else 0,
    }


async def run_transfer(ctx: Context, point: dict[str, Any], index: int, repeat: int) -> list[dict[str, Any]]:
    """Measure one transfer repeat in both directions, optionally with victims on D.

    Args:
        ctx: Ctx.
        point: Point.
        index: Index.
        repeat: Repeat.

    Returns:
        The computed result.
    """
    salt = point_salt("transfer", index, repeat)
    seed = 40_000 * index + repeat
    if point["b"]:
        rows = await with_victims(
            ctx, point["b"], 4 * K, seed + 7, lambda pool: _transfer_pair(ctx, point["n_tokens"], salt, seed, pool)
        )
    else:
        rows = await _transfer_pair(ctx, point["n_tokens"], salt, seed, None)

    return [{**point, "repeat": repeat, **row} for row in rows]
