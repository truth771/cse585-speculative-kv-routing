"""Order and dispatch simulated events.

Events at the same time run in ``EventType`` order, then in creation order.
Engine milestones and controller actions come before new submissions, and
scheduling runs last, so an iteration sees every request that arrived at its
start time, as in upstream Vidur.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import IntEnum
from itertools import count
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from vidur.simulator import Simulator


class EventType(IntEnum):
    """Rank events that share a timestamp; lower values run first."""

    KV_TRANSFER_END = 1
    BATCH_END = 2
    CONTROLLER = 3
    REQUEST_ARRIVAL = 4
    REPLICA_SCHEDULE = 5


class BaseEvent(ABC):
    """Represent one timed action that may create further events.

    Stamp the event with its time and creation order.

    Attributes:
        time: Simulated time in seconds.
        event_type: Rank among events at the same time.

    Args:
        time: Time as a number.
    """

    event_type: ClassVar[EventType]
    _ids: ClassVar[count] = count()

    def __init__(self, time: float) -> None:
        self.time = time
        self._id = next(BaseEvent._ids)

    def sort_key(self) -> tuple[float, int, int]:
        """Return the priority-queue key.

        Returns:
            The time, the event type, and the id.
        """
        return self.time, self.event_type, self._id

    @abstractmethod
    def handle(self, sim: Simulator) -> list[BaseEvent]:
        """Apply the event and return the events it causes.

        Args:
            sim: Sim used by this function.

        Returns:
            Nothing.
        """
