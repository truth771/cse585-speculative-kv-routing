"""Describe the work of one worker iteration."""

from __future__ import annotations

from dataclasses import dataclass

from vidur.entities.base_entity import BaseEntity
from vidur.entities.request import Request


@dataclass(frozen=True)
class BatchItem:
    """Hold one request's share of an iteration.

    Attributes:
        request: Scheduled request.
        num_tokens: Tokens computed for it in this iteration.
        num_context_tokens: Tokens with KV before this iteration, which its attention reads.
    """

    request: Request
    num_tokens: int
    num_context_tokens: int


class Batch(BaseEntity):
    """Group the requests computed together in one iteration.

    Create a nonempty batch.

    Attributes:
        id: Unique batch ID.
        replica: Worker name.
        items: Scheduled requests in schedule order.
        scheduled_at: Iteration start time.

    Args:
        replica: Replica text.
        items: Items used by this function.
        scheduled_at: Scheduled at as a number.

    Raises:
        ValueError: A batch needs at least one request.
    """

    def __init__(self, replica: str, items: list[BatchItem], scheduled_at: float) -> None:
        if not items:
            raise ValueError("a batch needs at least one request")
        self.id = Batch.generate_id()
        self.replica = replica
        self.items = items
        self.scheduled_at = scheduled_at

    @property
    def num_tokens(self) -> int:
        """Return the tokens computed in this iteration."""
        return sum(item.num_tokens for item in self.items)
