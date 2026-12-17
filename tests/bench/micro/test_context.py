"""Verify the microbenchmark context."""

from __future__ import annotations

import asyncio

import pytest

from bench.client import WorkerClient, WorkerError
from bench.micro import context


def test_victim_gaps_overlap_a_window() -> None:
    pool = context.VictimPool(WorkerClient("http://127.0.0.1:9", "qwen"), b=1, context_tokens=1, seed=0)
    pool.times = {0: [0.0, 0.1, 0.2, 0.5, 0.6]}

    assert pool.gaps(0.25, 0.45) == pytest.approx([0.3])
    assert pool.achieved(0.0, 0.3) == 1.0


def test_victim_pool_reports_a_finished_stream_and_a_startup_timeout() -> None:
    pool = context.VictimPool(WorkerClient("http://127.0.0.1:9", "qwen"), b=1, context_tokens=1, seed=0)

    async def broken(*_args: object, **_kwargs: object) -> None:
        raise WorkerError("decode failed")

    pool.client.complete = broken  # type: ignore[method-assign]
    try:
        with pytest.raises(WorkerError, match="decode failed"):
            asyncio.run(pool.start(min_tokens=1, timeout_s=5))
    finally:
        asyncio.run(_stop(pool))

    async def stalled(*_args: object, **_kwargs: object) -> None:
        await asyncio.sleep(5)

    pool = context.VictimPool(WorkerClient("http://127.0.0.1:9", "qwen"), b=1, context_tokens=1, seed=1)
    pool.client.complete = stalled  # type: ignore[method-assign]
    try:
        with pytest.raises(TimeoutError, match="steady decode"):
            asyncio.run(pool.start(min_tokens=1, timeout_s=0.05))
    finally:
        asyncio.run(_stop(pool))


async def _stop(pool: context.VictimPool) -> None:
    await pool.stop()
    await pool.client.aclose()
