"""Discrete-event simulator for LLM serving, forked from Microsoft Vidur.

The fork simulates one model on independent single-GPU workers with vLLM v1
scheduling, prefix caching and NIXL-style KV transfer between workers. A
controller, such as a routing proxy, submits requests and reacts to their
progress. ``sim/vidur/README.md`` records what changed from upstream.
"""

from vidur.config import ClusterConfig, LinkConfig, ModelConfig, ReplicaConfig, RooflineConfig, SchedulingPolicy
from vidur.entities import Cluster, Request, RequestState
from vidur.events import BaseEvent, ControllerEvent, ReplicaScheduleEvent, RequestArrivalEvent
from vidur.scheduler import BaseGlobalScheduler
from vidur.simulator import Simulator

__all__ = [
    "BaseEvent",
    "BaseGlobalScheduler",
    "Cluster",
    "ClusterConfig",
    "ControllerEvent",
    "LinkConfig",
    "ModelConfig",
    "ReplicaConfig",
    "ReplicaScheduleEvent",
    "Request",
    "RequestArrivalEvent",
    "RequestState",
    "RooflineConfig",
    "SchedulingPolicy",
    "Simulator",
]
