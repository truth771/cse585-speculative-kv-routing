"""Advance workers and links: submission, scheduling, iteration end and transfer end."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from vidur.entities.batch import Batch
from vidur.entities.request import Request
from vidur.events.base_event import BaseEvent, EventType

if TYPE_CHECKING:
    from vidur.simulator import Simulator


class RequestArrivalEvent(BaseEvent):
    """Submit a request to a worker's waiting queue."""

    event_type = EventType.REQUEST_ARRIVAL

    def __init__(self, time: float, replica: str, request: Request) -> None:
        """Target ``request`` at worker ``replica``."""
        super().__init__(time)
        self.replica = replica
        self.request = request

    def handle(self, sim: Simulator) -> list[BaseEvent]:
        """Queue the request and wake the worker."""
        sim.cluster.replicas[self.replica].submit(self.request, self.time)
        return [ReplicaScheduleEvent(self.time, self.replica)]


class ReplicaScheduleEvent(BaseEvent):
    """Start a worker's next iteration and any KV imports it admits."""

    event_type = EventType.REPLICA_SCHEDULE

    def __init__(self, time: float, replica: str) -> None:
        """Target worker ``replica``."""
        super().__init__(time)
        self.replica = replica

    def handle(self, sim: Simulator) -> list[BaseEvent]:
        """Do nothing if the worker is busy; otherwise schedule and time its iteration."""
        scheduler = sim.cluster.replicas[self.replica]
        plan = scheduler.schedule(self.time)

        events: list[BaseEvent] = []
        for request, num_tokens in plan.imports:
            assert request.kv_import is not None and request.kv_import.replica is not None
            end = sim.cluster.link(request.kv_import.replica, self.replica).start(self.time, num_tokens)
            events.append(KvTransferEndEvent(end, request))
        if plan.batch is not None:
            events.append(BatchEndEvent(self.time + plan.duration_s, self.replica, plan.batch))
        return events


class BatchEndEvent(BaseEvent):
    """Apply an iteration's results, notify the controller and schedule the next iteration."""

    event_type = EventType.BATCH_END

    def __init__(self, time: float, replica: str, batch: Batch) -> None:
        """Target the running ``batch`` of worker ``replica``."""
        super().__init__(time)
        self.replica = replica
        self.batch = batch

    def handle(self, sim: Simulator) -> list[BaseEvent]:
        """Advance the batch's requests and report their milestones."""
        outcome = sim.cluster.replicas[self.replica].on_batch_end(self.batch, self.time)

        events: list[BaseEvent] = []
        for request in outcome.first_tokens:
            events += sim.controller.on_first_token(request, self.time)
        for request in outcome.finished:
            events += sim.controller.on_request_finished(request, self.time)
        events.append(ReplicaScheduleEvent(self.time, self.replica))
        return events


class KvTransferEndEvent(BaseEvent):
    """Complete an import: the source frees its KV and the consumer becomes runnable."""

    event_type = EventType.KV_TRANSFER_END

    def __init__(self, time: float, request: Request) -> None:
        """Target the importing ``request``."""
        super().__init__(time)
        self.request = request

    def handle(self, sim: Simulator) -> list[BaseEvent]:
        """Release the exporter's blocks and wake both workers."""
        source = self.request.kv_import
        assert source is not None and source.replica is not None and self.request.replica is not None

        sim.cluster.replicas[source.replica].release_export(source)
        sim.cluster.replicas[self.request.replica].on_kv_received(self.request)
        return [
            ReplicaScheduleEvent(self.time, source.replica),
            ReplicaScheduleEvent(self.time, self.request.replica),
        ]


class ControllerEvent(BaseEvent):
    """Run a controller action at a given time, such as a client request or a timeout."""

    event_type = EventType.CONTROLLER

    def __init__(self, time: float, action: Callable[[float], list[BaseEvent]]) -> None:
        """Run ``action(time)`` when the event fires."""
        super().__init__(time)
        self.action = action

    def handle(self, sim: Simulator) -> list[BaseEvent]:
        """Return the events the action creates."""
        return self.action(self.time)
