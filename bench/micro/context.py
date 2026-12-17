"""Hold the workers of one benchmark run and keep victim decodes active on D.

A finished victim stream is replaced at once with a new prompt and cache
salt, so the target count stays active. Rows record the achieved mean count.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from bench.client import PDPair, WorkerClient, random_prompt
from bench.micro.grids import VICTIM_MAX_TOKENS


@dataclass
class VictimPool:
    """Keep b decode streams active on one worker and record their chunk times.

    Attributes:
        client: Worker that runs the victims (D).
        b: Target number of concurrent streams.
        context_tokens: Prompt length of each victim.
        seed: Seed for prompts and salts; each replacement stream gets a new salt.
        times: Chunk timestamps per stream, in arrival order.
        active: ``(time, count)`` samples of running streams.
    """

    client: WorkerClient

    b: int

    context_tokens: int

    seed: int

    times: dict[int, list[float]] = field(default_factory=dict)
    active: list[tuple[float, int]] = field(default_factory=list)
    _tasks: list[asyncio.Task] = field(default_factory=list)
    _running: int = 0
    _next: int = 0
    _stopping: bool = False

    async def start(self, min_tokens: int = 32, timeout_s: float = 600.0) -> None:
        """Start the streams and wait until each has produced ``min_tokens`` chunks.

        Args:
            min_tokens: Min tokens.
            timeout_s: Timeout s.

        Raises:
            TimeoutError: Raised when this operation fails.
            exc: Raised when this operation fails.
        """
        self._tasks = [asyncio.create_task(self._slot(i)) for i in range(self.b)]
        deadline = time.monotonic() + timeout_s
        while self.b and sum(len(t) >= min_tokens for t in self.times.values()) < self.b:
            if time.monotonic() > deadline:
                raise TimeoutError(f"victims did not reach steady decode in {timeout_s:.0f}s")
            for task in self._tasks:
                if task.done() and (exc := task.exception()) is not None:
                    raise exc

            await asyncio.sleep(0.05)

    async def _slot(self, slot: int) -> None:
        """Slot.

        Args:
            slot: Slot.
        """
        rng = np.random.default_rng([self.seed, slot])
        while not self._stopping:
            stream = self._next
            self._next += 1
            self.times[stream] = []
            prompt = random_prompt(self.context_tokens, self.seed * 100_003 + stream)
            max_tokens = int(rng.integers(*VICTIM_MAX_TOKENS))
            self._running += 1

            self.active.append((time.time(), self._running))

            try:
                await self.client.complete(
                    prompt,
                    max_tokens,
                    cache_salt=f"victim-{self.seed}-{stream}",
                    on_chunk=lambda t, n, s=stream: self.times[s].append(t),
                )

            finally:
                self._running -= 1

                self.active.append((time.time(), self._running))

    async def stop(self) -> None:
        """Cancel every stream."""
        self._stopping = True
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def resize(self, count: int) -> None:
        """Adjust the number of background slots without disturbing retained streams.

        Args:
            count: Count.
        """
        removed = self._tasks[count:]
        for task in removed:
            task.cancel()
        await asyncio.gather(*removed, return_exceptions=True)
        del self._tasks[count:]
        self._tasks.extend(asyncio.create_task(self._slot(i)) for i in range(len(self._tasks), count))

    def gaps(self, start: float, end: float) -> list[float]:
        """Return inter-chunk gaps of any stream that overlap ``[start, end]``.

        Args:
            start: Start.
            end: End.

        Returns:
            The computed result.
        """
        out = []
        for times in self.times.values():
            for a, b in zip(times, times[1:], strict=False):
                if a < end and b > start:
                    out.append(b - a)
        return out

    def achieved(self, start: float, end: float) -> float:
        """Return the mean number of streams that emitted a chunk inside the window.

        Args:
            start: Start.
            end: End.

        Returns:
            The computed result.
        """
        if end <= start:
            return 0.0
        return float(sum(any(start <= t <= end for t in times) for times in self.times.values()))


def mean_or_none(values: list[float]) -> float | None:
    """Return the mean of the values, or None when there are none.

    Args:
        values: Values.

    Returns:
        The computed result.
    """
    return float(np.mean(values)) if values else None


@dataclass
class Context:
    """Workers and capacities for one benchmark run.

    Attributes:
        p: Producer client.
        d: Consumer client.
        block: Worker block size in tokens.
        caps: KV capacity in tokens for ``P`` and ``D``.
    """

    p: WorkerClient
    d: WorkerClient
    block: int
    caps: dict[str, int]

    @property
    def pair(self) -> PDPair:
        """Return the P/D pair driver."""
        return PDPair(self.p, self.d)


async def with_victims(
    ctx: Context, b: int, context: int, seed: int, body: Callable[[VictimPool], Coroutine[Any, Any, Any]]
) -> Any:
    """Run ``body`` while b victims decode on D, then stop them.

    Args:
        ctx: Ctx.
        b: B.
        context: Context.
        seed: Seed.
        body: Body.

    Returns:
        The computed result.
    """
    pool = VictimPool(ctx.d, b, context, seed)
    await pool.start()

    try:
        return await body(pool)
    finally:
        await pool.stop()


def point_salt(name: str, point_index: int, repeat: int) -> str:
    """Return the cache salt that isolates one repeat of one grid point.

    Args:
        name: Name.
        point_index: Point index.
        repeat: Repeat.

    Returns:
        The computed result.
    """
    return f"micro-{name}-{point_index}-{repeat}"
