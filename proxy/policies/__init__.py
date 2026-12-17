"""Register the supported proxy policies and check their dependencies."""

from __future__ import annotations

from proxy.cost import CostModel
from proxy.policies.base import Policy, StagingPolicy
from proxy.policies.decode_inline import DecodeInline
from proxy.policies.oracle import Oracle
from proxy.policies.predictive import Predictive
from proxy.policies.reactive import Reactive
from proxy.policies.stage_always import StageAlways
from proxy.policies.upstream_offload import UpstreamOffload
from proxy.predictor import PredictorProtocol

POLICIES: dict[str, type[Policy]] = {
    cls.name: cls for cls in (UpstreamOffload, DecodeInline, Reactive, Predictive, StageAlways, Oracle)
}
STAGING_POLICIES = frozenset(name for name, cls in POLICIES.items() if issubclass(cls, StagingPolicy))
COST_POLICIES = STAGING_POLICIES | {Reactive.name}


def make_policy(
    name: str,
    cost: CostModel | None = None,
    predictor: PredictorProtocol | None = None,
    *,
    preserve_reactive_routing: bool = False,
) -> Policy:
    """Construct a registered policy with its runtime inputs.

    Args:
        name: Registered policy name.
        cost: Loaded thresholds, required by threshold-based policies.
        predictor: Initialized history, required by the predictive policy.
        preserve_reactive_routing: Keep the unstaged ``l_star_m`` offload cutoff when staging.

    Returns:
        A pure routing policy.

    Raises:
        ValueError: If the policy is unknown or required inputs are absent.
    """
    cls = POLICIES.get(name)
    if cls is None:
        raise ValueError(f"unknown policy: {name}")

    if name not in COST_POLICIES:
        return cls()
    if cost is None:
        raise ValueError(f"{name} requires a cost model")

    if cls is Predictive:
        if predictor is None:
            raise ValueError("predictive requires a predictor")
        return cls(cost, predictor, preserve_reactive_routing=preserve_reactive_routing)
    if issubclass(cls, StagingPolicy):
        return cls(cost, preserve_reactive_routing=preserve_reactive_routing)
    if cls is Reactive:
        return cls(cost)

    raise ValueError(f"{name} has no configured policy constructor")
