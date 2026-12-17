"""Measure resume TTFT by route and the retention of staged prefixes on P.

A resume point seeds a session through P and D and shapes P's cache to the
point's missing prefix. After the tool wait it resumes by one route. The
routes are inline on D, offload with nothing missing, pull on return, and
staged during the wait. A retention point stages a 16k prefix on P and checks how much of it
P still reuses after the wait, with or without competing load.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

from analysis.metrics import prom_value
from bench.client import CounterDelta, random_prompt
from bench.micro.context import Context, VictimPool, mean_or_none, point_salt, with_victims
from bench.micro.grids import SEED_GEN, K


@dataclass
class ResumeState:
    """A seeded session ready to resume.

    Attributes:
        prompt: Stored prefix: every prompt and generated token so far.
        handle: D's newest handle, if any.
        m_h: Handle-covered tokens P lacks.
        m_r: Tokens P lacks that no handle covers.
    """

    prompt: list[int]

    handle: dict[str, Any] | None

    m_h: int

    m_r: int


async def build_state(ctx: Context, point: dict[str, Any], salt: str, seed: int) -> ResumeState:
    """Seed a session via P>D and shape P's cache to the point's ``m_h`` and ``m_r``.

    For the ``m_h`` sweep the seed covers the whole prefix and P keeps all but the
    last ``m_h`` tokens. For the ``m_r`` sweep a 1k seed is followed by a
    D-routed turn appending ``m_r`` tokens, and P's cache is cleared.

    Args:
        ctx: Ctx.
        point: Point.
        salt: Salt.
        seed: Seed.

    Returns:
        The computed result.
    """
    if point["m_r"] == 0:
        seed_len = max(point["m_h"], 4 * K)
        result = await ctx.pair.p_to_d(random_prompt(seed_len, seed), SEED_GEN, cache_salt=salt)
        prompt = random_prompt(seed_len, seed) + result.decode.token_ids
        await ctx.p.reset_prefix_cache()

        keep = len(prompt) - point["m_h"] if point["m_h"] else len(prompt)

        if keep > 0:
            await ctx.p.complete(prompt[:keep], 1, stream=False, cache_salt=salt)

        covered = len(prompt) - 1
        return ResumeState(prompt, result.d_handle, max(0, covered - keep), 0)

    seed_prompt = random_prompt(point["m_h"], seed)
    result = await ctx.pair.p_to_d(seed_prompt, SEED_GEN, cache_salt=salt)
    prompt = seed_prompt + result.decode.token_ids + random_prompt(point["m_r"], seed + 1)
    direct = await ctx.d.complete(prompt, SEED_GEN, cache_salt=salt)
    prompt += direct.token_ids
    await ctx.p.reset_prefix_cache()
    covered = len(seed_prompt) + SEED_GEN - 1

    return ResumeState(prompt, result.d_handle, covered, len(prompt) - covered)


async def _resume_route(
    ctx: Context, point: dict[str, Any], state: ResumeState, salt: str, seed: int, pool: VictimPool | None
) -> dict[str, Any]:
    """Resume route.

    Args:
        ctx: Ctx.
        point: Point.
        state: State.
        salt: Salt.
        seed: Seed.
        pool: Pool.

    Returns:
        The computed result.
    """
    route, wait_s = point["route"], point["wait_s"]
    resume = state.prompt + random_prompt(point["append_tokens"], seed + 2)
    t_tool = time.time()
    warmup: asyncio.Task | None = None
    if route == "staged":
        handle = state.handle if point["stage_mode"] == "pull" else None
        warmup = asyncio.create_task(ctx.pair.prefill(state.prompt, pull_handle=handle, cache_salt=salt))

    elif route == "offload_ready":
        await ctx.p.complete(state.prompt, 1, stream=False, cache_salt=salt)

    await asyncio.sleep(max(0.0, wait_s - (time.time() - t_tool)))
    p0 = await ctx.p.counters()
    t_return = time.time()
    if route == "inline":
        result = await ctx.d.complete(resume, 8, cache_salt=salt)
        first = result.t_first_token
    else:
        pull = state.handle if route == "pull_on_return" else None

        pd_result = await ctx.pair.p_to_d(resume, 8, pull_handle=pull, cache_salt=salt)
        first = pd_result.decode.t_first_token

    sources = CounterDelta(p0, await ctx.p.counters()).sources()
    end = first or time.time()
    warm_done = None
    if warmup is not None:
        warm = await warmup
        warm_done = warm.t_done

    row = {
        "resume_ttft_s": end - t_return,
        "p_local_compute_tokens": sources["local_compute"],
        "p_local_hit_tokens": sources["local_cache_hit"],
        "p_external_tokens": sources["external_kv_transfer"],
        "m_h_actual": state.m_h,
        "m_r_actual": state.m_r,
    }

    row["warmup_s"] = (warm_done - t_tool) if warm_done else None
    row["ready_before_return"] = bool(warm_done and warm_done <= t_return)
    row["victim_gap_mean_s"] = mean_or_none(pool.gaps(t_return, end)) if pool else None
    row["achieved_b"] = pool.achieved(t_return, end) if pool else 0
    return row


async def run_resume(ctx: Context, point: dict[str, Any], index: int, repeat: int) -> list[dict[str, Any]]:
    """Measure one resume by route, or one retention repeat.

    Args:
        ctx: Ctx.
        point: Point.
        index: Index.
        repeat: Repeat.

    Returns:
        The computed result.
    """
    if point.get("retention"):
        return await run_retention(ctx, point, index, repeat)
    salt = point_salt("resume", index, repeat)
    seed = 50_000 * index + repeat
    state = await build_state(ctx, point, salt, seed)

    if point["b"]:
        measured = await with_victims(
            ctx, point["b"], 4 * K, seed + 7, lambda pool: _resume_route(ctx, point, state, salt, seed, pool)
        )
    else:
        measured = await _resume_route(ctx, point, state, salt, seed, None)
    return [{**point, "repeat": repeat, **measured}]


async def _competing_prefills(ctx: Context, stop: asyncio.Event, seed: int, stats: dict[str, int]) -> None:
    """Send unique 4k prefills to P back to back until stopped.

    Args:
        ctx: Ctx.
        stop: Stop.
        seed: Seed.
        stats: Stats.
    """
    i = 0
    while not stop.is_set():
        await ctx.p.complete(random_prompt(4 * K, seed * 1000 + i), 1, stream=False, cache_salt=f"compete-{seed}-{i}")
        stats["requests"] += 1
        stats["tokens"] += 4 * K
        i += 1


async def run_retention(ctx: Context, point: dict[str, Any], index: int, repeat: int) -> list[dict[str, Any]]:
    """Stage a 16k prefix on P, wait W (optionally under load), then resume on P.

    Args:
        ctx: Ctx.
        point: Point.
        index: Index.
        repeat: Repeat.

    Returns:
        The computed result.
    """
    salt = point_salt("retention", index, repeat)
    seed = 60_000 * index + repeat
    prompt = random_prompt(point["prefix_tokens"], seed)
    seeded = await ctx.pair.p_to_d(prompt, SEED_GEN, cache_salt=salt)
    stored = prompt + seeded.decode.token_ids
    await ctx.p.reset_prefix_cache()
    await ctx.pair.prefill(stored, pull_handle=seeded.d_handle, cache_salt=salt)

    async def body(pool: VictimPool | None) -> dict[str, Any]:
        """Body.

        Args:
            pool: Pool.

        Returns:
            The computed result.
        """
        stop = asyncio.Event()
        stats = {"requests": 0, "tokens": 0}
        usage: list[float] = []
        competing = asyncio.create_task(_competing_prefills(ctx, stop, seed, stats)) if point["loaded"] else None
        deadline = time.time() + point["wait_s"]
        while time.time() < deadline:
            usage.append(prom_value(await ctx.p.counters(), "vllm:kv_cache_usage_perc") or 0.0)
            await asyncio.sleep(min(0.5, max(0.0, deadline - time.time())))

        stop.set()
        if competing is not None:
            await competing
        p0 = await ctx.p.counters()
        await ctx.pair.p_to_d(stored + random_prompt(64, seed + 3), 8, cache_salt=salt)
        sources = CounterDelta(p0, await ctx.p.counters()).sources()

        return {
            "prefix_tokens": len(stored),
            "p_local_hit_tokens": sources["local_cache_hit"],
            "p_external_tokens": sources["external_kv_transfer"],
            "p_local_compute_tokens": sources["local_compute"],
            "p_kv_usage_peak": max(usage, default=None),
            "competing_requests": stats["requests"],
            "competing_tokens": stats["tokens"],
            "achieved_b": pool.achieved(deadline - point["wait_s"], deadline) if pool else 0,
        }

    if point["b"]:
        measured = await with_victims(ctx, point["b"], 4 * K, seed + 7, body)
    else:
        measured = await body(None)
    return [{**point, "repeat": repeat, "route": "retention", **measured}]
