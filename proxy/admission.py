"""Reserve decode capacity for agentic completions before they reach a worker."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable

from pydantic import BaseModel, ConfigDict, PositiveInt, model_validator

# The live usage gauge changes without a local event, so waiters also poll it.
_POLL_S = 0.5


class AdmissionSettings(BaseModel):
    """Validate the decode budget, resume headroom and admission deadline."""

    model_config = ConfigDict(strict=True, extra="forbid")
    decode_capacity_tokens: PositiveInt
    resume_reserve_tokens: PositiveInt
    wait_timeout_s: PositiveInt = 90

    @model_validator(mode="after")
    def _check_reserve(self) -> AdmissionSettings:
        """Check reserve.

        Returns:
            Result of check reserve.

        Raises:
            ValueError: If the operation fails.
        """
        if self.resume_reserve_tokens >= self.decode_capacity_tokens:
            raise ValueError("resume_reserve_tokens must be smaller than decode_capacity_tokens")
        return self


class AdmissionUnavailable(Exception):
    """Indicate a request left the queue before reserving KV capacity."""


class Admission:
    """Prioritize resumes and hold token reservations through decode cleanup.

    The reservation budget covers active and dispatched work. Fresh sessions
    also check live cache occupancy, which includes completed NIXL leases.
    Resumes can use the reserved headroom and pull their previous D leases.

    Configure one worker budget and its live occupancy gauge.

    Args:
        settings: Proxy section of the config.
        read_usage: Read usage.
    """

    def __init__(
        self,
        settings: AdmissionSettings,
        read_usage: Callable[[], Awaitable[float | None]],
    ) -> None:
        self.capacity_tokens = settings.decode_capacity_tokens
        self.initial_limit_tokens = self.capacity_tokens - settings.resume_reserve_tokens
        self.timeout_s = settings.wait_timeout_s
        self._read_usage = read_usage

        self._starts: deque[object] = deque()
        self._resumes: deque[object] = deque()
        self._reserved_tokens = 0
        self._changed = asyncio.Event()

    def _notify(self) -> None:
        """Notify."""
        self._changed.set()
        self._changed = asyncio.Event()

    def _fits(self, ticket: object, tokens: int, resume: bool) -> bool:
        """Fits.

        Args:
            ticket: Ticket.
            tokens: Token ids.
            resume: Whether this request resumes an existing session.

        Returns:
            Result of fits.
        """
        queue = self._resumes or self._starts
        limit = self.capacity_tokens if resume else self.initial_limit_tokens
        return queue[0] is ticket and self._reserved_tokens + tokens <= limit

    async def acquire(
        self,
        tokens: int,
        *,
        resume: bool,
        disconnected: Callable[[], Awaitable[bool]],
    ) -> Callable[[], None]:
        """Queue a reservation and return its idempotent release callback.

        Args:
            tokens: Token ids.
            resume: Whether this request resumes an existing session.
            disconnected: Callback that reports a disconnected client.

        Returns:
            Result of acquire.

        Raises:
            AdmissionUnavailable: If the operation fails.
        """
        ticket = object()
        queue = self._resumes if resume else self._starts
        queue.append(ticket)
        self._notify()
        try:
            async with asyncio.timeout(self.timeout_s):
                while True:
                    changed = self._changed

                    if await disconnected():
                        raise AdmissionUnavailable("client disconnected while waiting for decode capacity")

                    if self._fits(ticket, tokens, resume) and await self._can_dispatch(tokens, resume):
                        # Reservations can change while the usage gauge is read.

                        if self._fits(ticket, tokens, resume):
                            self._reserved_tokens += tokens

                            break

                    try:
                        await asyncio.wait_for(changed.wait(), _POLL_S)
                    except TimeoutError:
                        pass
        except TimeoutError as exc:
            raise AdmissionUnavailable("timed out waiting for decode capacity") from exc
        finally:
            queue.remove(ticket)

            self._notify()

        released = False

        def release() -> None:
            """Release."""
            nonlocal released
            if not released:
                released = True
                self._reserved_tokens -= tokens
                self._notify()

        return release

    async def _can_dispatch(self, tokens: int, resume: bool) -> bool:
        """Can dispatch.

        Args:
            tokens: Token ids.
            resume: Whether this request resumes an existing session.

        Returns:
            Result of can dispatch.
        """
        if resume:
            return True
        used = await self._read_usage()
        if used is None:
            return False
        return self.capacity_tokens * used + self._reserved_tokens + tokens <= self.initial_limit_tokens
