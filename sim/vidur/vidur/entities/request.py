"""Track one engine request through admission, computation, sampling and release.

A request's tokens are its prompt followed by its outputs. ``num_computed_tokens``
counts tokens whose KV exists on the worker. Each iteration computes some of the
remaining tokens; when none remain, the request samples one output token. Prefill
is the case of many remaining tokens and decode the case of one.
"""

from __future__ import annotations

from enum import StrEnum

from vidur.entities.base_entity import BaseEntity


class RequestState(StrEnum):
    """Identify where a request is in its worker's lifecycle."""

    WAITING = "waiting"
    WAITING_FOR_REMOTE_KV = "waiting_for_remote_kv"
    RUNNING = "running"
    FINISHED = "finished"
    ABORTED = "aborted"


class Request(BaseEntity):
    """Hold one request's token counts, worker state and output timestamps.

    Create an unsubmitted request.

    Attributes:
        id: Unique request ID.
        cache_key: Prefix-cache namespace; requests with the same key share their prefix.
        prompt_tokens: Prompt length.
        max_tokens: Output tokens to generate; generation never stops early.
        priority: Scheduling priority; lower values run first under the priority policy.
        kv_export: Hold the KV after finishing until a consumer imports it.
        kv_import: Exporting request whose KV this request imports before running.
        replica: Worker name, set on submission.
        arrived_at: Submission time.
        state: Lifecycle state.
        num_computed_tokens: Tokens with KV on the worker.
        num_cached_tokens: Local prefix-cache hit at first admission. Imported tokens are excluded.
        num_preemptions: Times the worker preempted this request.
        kv_received: Whether the import completed.
        token_times: Time of each sampled output token.
        finished_at: Time the last output token was sampled, or the abort time.

    Args:
        cache_key: Cache key text.
        prompt_tokens: Prompt tokens as a number.
        max_tokens: Max tokens as a number.
        priority: Priority as a number.
        kv_export: Whether kv export is enabled.
        kv_import: Kv import whose kv export is read.

    Raises:
        ValueError: If a count is not positive, or the import source does not export KV.
    """

    def __init__(
        self,
        *,
        cache_key: str,
        prompt_tokens: int,
        max_tokens: int,
        priority: int = 0,
        kv_export: bool = False,
        kv_import: Request | None = None,
    ) -> None:
        if type(prompt_tokens) is not int or prompt_tokens <= 0:
            raise ValueError("prompt_tokens must be a positive integer")
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        if kv_import is not None and not kv_import.kv_export:
            raise ValueError("an imported request must export its KV")

        self.id = Request.generate_id()
        self.cache_key = cache_key
        self.prompt_tokens = prompt_tokens
        self.max_tokens = max_tokens
        self.priority = priority
        self.kv_export = kv_export
        self.kv_import = kv_import

        self.replica: str | None = None
        self.arrived_at = 0.0
        self.state = RequestState.WAITING
        self.num_computed_tokens = 0
        self.num_cached_tokens: int | None = None
        self.num_preemptions = 0
        self.kv_received = False
        self.token_times: list[float] = []

        self.finished_at: float | None = None

    def __repr__(self) -> str:
        """Return a compact description for logs and test failures.

        Returns:
            The formatted text.
        """
        return (
            f"Request(id={self.id}, key={self.cache_key!r}, prompt={self.prompt_tokens}, "
            f"max={self.max_tokens}, state={self.state}, computed={self.num_computed_tokens})"
        )

    @property
    def num_output_tokens(self) -> int:
        """Return the number of sampled output tokens."""
        return len(self.token_times)

    @property
    def num_tokens(self) -> int:
        """Return the prompt plus sampled outputs."""
        return self.prompt_tokens + self.num_output_tokens

    @property
    def num_remaining_tokens(self) -> int:
        """Return the tokens that must be computed before the next sample."""
        return self.num_tokens - self.num_computed_tokens

    @property
    def first_token_at(self) -> float | None:
        """Return the time of the first output token, if sampled."""
        return self.token_times[0] if self.token_times else None

    @property
    def is_done(self) -> bool:
        """Return whether the request finished or was aborted."""
        return self.state in (RequestState.FINISHED, RequestState.ABORTED)

    def on_computed(self, num_tokens: int, time: float) -> bool:
        """Record computed tokens and sample when none remain.

        Args:
            num_tokens: Tokens computed in the iteration, at most the remaining count.
            time: Iteration end time.

        Returns:
            Whether the request sampled an output token.

        Raises:
            ValueError: Cannot compute tokens for.
        """
        if not 0 < num_tokens <= self.num_remaining_tokens:
            raise ValueError(f"cannot compute {num_tokens} tokens for {self!r}")
        self.num_computed_tokens += num_tokens
        if self.num_remaining_tokens:
            return False
        self.token_times.append(time)
        return True

    @property
    def wants_more_tokens(self) -> bool:
        """Return whether generation has not reached ``max_tokens``."""
        return self.num_output_tokens < self.max_tokens
