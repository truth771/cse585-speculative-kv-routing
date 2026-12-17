"""Own committed session prefixes and the single-use decode handle.

The server advances turns on its event loop. P coverage is an estimate based
on the last successful P request, not a guarantee of worker cache residency.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from proxy.records import HandleState

if TYPE_CHECKING:
    # Staging uses session state at runtime; the reverse dependency is only a type annotation.
    from proxy.staging import Warmup


@dataclass(frozen=True)
class DHandle:
    """Represent a lease issued by D and usable at most once.

    Attributes:
        params: Worker transfer parameters with D's host.
        covered_tokens: Prefix length covered by the worker lease.
        t_issued: Local monotonic clock when the handle was received.
    """

    params: dict[str, Any]
    covered_tokens: int
    t_issued: float

    def worker_expired(self, now_s: float, ttl_s: float) -> bool:
        """Check the lease deadline on the worker and proxy's shared monotonic clock.

        Args:
            now_s: Current monotonic time.
            ttl_s: Lifetime in seconds.

        Returns:
            Result of worker expired.
        """
        expiry = self.params.get("remote_blocks_expiry_time")
        if isinstance(expiry, (int, float)) and self.t_issued < expiry <= self.t_issued + ttl_s:
            return now_s >= expiry
        return now_s >= self.t_issued + ttl_s


@dataclass(frozen=True)
class MatchedToolEvent:
    """Keep the observation data of one event matched to a committed turn.

    Attributes:
        received_at_s: Receipt time on the proxy's monotonic clock.
        categories: Predictor categories in observation order.
        observations: Observation kinds and names in the same order.
        tool_calls: Normalized tool metadata dictionaries in observation order.
        prefix_len: Accumulated prompt token length at tool-call time.
        source: Benchmark slug associated with the session.
        assistant_tokens: Assistant generation length for this turn, if known.
    """

    received_at_s: float
    categories: tuple[str | None, ...]
    observations: tuple[tuple[str, str | None], ...]

    tool_calls: tuple[dict[str, Any], ...] = ()
    prefix_len: int | None = None
    source: str = ""
    assistant_tokens: int | None = None


@dataclass
class Turn:
    """Track one response and the observation event that follows it.

    Attributes:
        idx: Zero-based request index.
        finalized: Signals completion, including failure.
        succeeded: Whether the response produced a reusable prefix.
        tool_event: The event accepted for the committed prefix, if any.
        staging: Warm-up for the following resume, if any.
        assistant_tokens: Assistant generation length produced by this turn.
    """

    idx: int
    finalized: asyncio.Event = field(default_factory=asyncio.Event)
    succeeded: bool = False
    tool_event: MatchedToolEvent | None = None
    staging: Warmup | None = None
    assistant_tokens: int | None = None


@dataclass
class SessionState:
    """Represent the latest turn of a single sequential agent session.

    Attributes:
        session_id: Client session ID.
        model: Model whose prefix state this session holds.
        cache_salt: Cache namespace used by the workers.
        turn: Most recent started request.
        source: Benchmark used to categorize observations.
        decode_worker: Decode endpoint that owns this session's cache.
        context_tokens: Prompt length of the most recent request, counted before its prefix commits.
        prefix: Most recent committed prompt plus generated tokens.
        p_len: Prefix length most recently materialized on P, by a prefill or a warm-up.
        prefill_len: Prefix length most recently materialized on P by a prefill, ignoring warm-ups. It gives the
            miss an unstaged policy would see.
        cache_epoch: Generation of the current prefix and cache namespace.
        d_handle: Latest unconsumed D handle, possibly expired.
        resuming_warmup: Previous turn's warm-up that a resume is waiting for.
        ended: Whether the session was removed.
    """

    session_id: str
    model: str
    cache_salt: str | None
    turn: Turn
    source: str = ""
    decode_worker: str = field(kw_only=True)
    context_tokens: int = field(default=0, kw_only=True)

    prefix: list[int] = field(default_factory=list)
    p_len: int = 0
    prefill_len: int = 0
    cache_epoch: int = 0
    d_handle: DHandle | None = None

    resuming_warmup: Warmup | None = None
    ended: bool = False

    def handle_state(self, now_s: float, ttl_s: float) -> HandleState:
        """Return validity using only the proxy's monotonic clock.

        Args:
            now_s: Current monotonic time.
            ttl_s: Lifetime in seconds.

        Returns:
            Result of handle state.
        """
        if self.d_handle is None:
            return HandleState.ABSENT
        if now_s - self.d_handle.t_issued >= ttl_s:
            return HandleState.EXPIRED
        return HandleState.VALID

    def take_handle(self, now_s: float, ttl_s: float) -> DHandle | None:
        """Transfer ownership of a valid handle to the caller.

        The session retains no handle after this call, even if the caller's
        worker request later fails. An expired or absent handle returns none.

        Args:
            now_s: Current monotonic time.
            ttl_s: Lifetime in seconds.

        Returns:
            Result of take handle.
        """
        handle = self.d_handle if self.handle_state(now_s, ttl_s) == HandleState.VALID else None
        self.d_handle = None
        return handle

    def invalidate_cache(self) -> None:
        """Drop prefix coverage and prevent older warm-ups from restoring it."""
        self.d_handle = None
        self.p_len = 0
        self.prefill_len = 0
        self.cache_epoch += 1

    def record_warmed_prefix(self, prefix: list[int], cache_epoch: int) -> None:
        """Update estimated P coverage if the warm-up still applies.

        The snapshot must share the session's current cache generation and
        match the start of its committed prefix. A later turn may have extended
        that prefix without invalidating the warmed blocks.

        Args:
            prefix: Prefix.
            cache_epoch: Cache epoch.
        """
        if not self.ended and cache_epoch == self.cache_epoch and self.prefix[: len(prefix)] == prefix:
            self.p_len = max(self.p_len, len(prefix))

    def missing(self, now_s: float, ttl_s: float, *, warmups: bool = True) -> tuple[int, int]:
        """Return missing prefix tokens split into handle and recompute shares.

        Args:
            now_s: Current monotonic time, for handle validity.
            ttl_s: Handle lifetime.
            warmups: Count P coverage added by warm-ups. False gives the miss an unstaged policy would see.

        Returns:
            Result of missing.
        """
        h = 0
        if self.d_handle is not None and self.handle_state(now_s, ttl_s) == HandleState.VALID:
            h = min(len(self.prefix), self.d_handle.covered_tokens)
        p_len = min(len(self.prefix), self.p_len if warmups else self.prefill_len)
        return max(0, h - p_len), len(self.prefix) - max(p_len, h)
