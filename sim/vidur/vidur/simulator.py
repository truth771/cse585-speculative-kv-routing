"""Run the event loop of one simulation."""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable

from vidur.entities.cluster import Cluster
from vidur.events.base_event import BaseEvent
from vidur.scheduler.global_scheduler import BaseGlobalScheduler


class Simulator:
    """Process events in time order until none remain or the time limit passes.

    Create an empty event queue at time zero.

    Attributes:
        cluster: Workers and links.
        controller: Receiver of engine milestones.
        time_limit: Last simulated time to process; later events are dropped.
        time: Time of the event being processed, or of the time limit once reached.

    Args:
        cluster: Cluster used by this function.
        controller: Controller used by this function.
        time_limit: Time limit as a number.

    Raises:
        ValueError: Time_limit must be positive.
    """

    def __init__(self, cluster: Cluster, controller: BaseGlobalScheduler, time_limit: float = math.inf) -> None:
        if not time_limit > 0:
            raise ValueError("time_limit must be positive")
        self.cluster = cluster
        self.controller = controller
        self.time_limit = time_limit
        self.time = 0.0
        self._queue: list[tuple[tuple[float, int, int], BaseEvent]] = []

    def add_events(self, events: Iterable[BaseEvent]) -> None:
        """Queue events; none may precede the current time.

        Args:
            events: Events walked one event at a time.

        Raises:
            ValueError: At precedes the clock at.
        """
        for event in events:
            if event.time < self.time:
                raise ValueError(f"{type(event).__name__} at {event.time} precedes the clock at {self.time}")
            heapq.heappush(self._queue, (event.sort_key(), event))

    def run(self) -> None:
        """Process events until the queue is empty or the next event is past the time limit."""
        while self._queue:
            _, event = self._queue[0]
            if event.time > self.time_limit:
                self.time = self.time_limit
                return
            heapq.heappop(self._queue)
            self.time = event.time
            self.add_events(event.handle(self))
