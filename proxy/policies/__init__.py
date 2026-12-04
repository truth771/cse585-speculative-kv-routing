"""Register the supported proxy policies and check their dependencies."""

from __future__ import annotations

from proxy.cost import CostModel
from proxy.policies.base import Policy
from proxy.policies.decode_inline import DecodeInline
from proxy.policies.oracle import Oracle
from proxy.policies.predictive import Predictive
from proxy.policies.reactive import Reactive
from proxy.policies.stage_always import StageAlways
from proxy.policies.upstream_offload import UpstreamOffload
from proxy.predictor import Predictor

POLICIES: dict[str, type[Policy]] = {
    cls.name: cls for cls in (UpstreamOffload, DecodeInline, Reactive, Predictive, StageAlways, Oracle)
}
STAGING_POLICIES = frozenset({Predictive.name, StageAlways.name, Oracle.name})
COST_POLICIES = STAGING_POLICIES | {Reactive.name}


def make_policy(name: str, cost: CostModel | None = None, predictor: Predictor | None = None) -> Policy:
    """Construct a registered policy with its runtime inputs.

    Args:
        name: Registered policy name.
        cost: Loaded thresholds, required by threshold-based policies.
        predictor: Initialized history, required by the predictive policy.

    Returns:
        A pure routing policy.

    Raises:
        ValueError: If the policy is unknown or required inputs are absent.
    """
    if name not in POLICIES:
        raise ValueError(f"unknown policy: {name}")
    if name == UpstreamOffload.name:
        return UpstreamOffload()
    if name == DecodeInline.name:
        return DecodeInline()
    if cost is None:
        raise ValueError(f"{name} requires a cost model")
    if name == Predictive.name:
        if predictor is None:
            raise ValueError("predictive requires a predictor")
        return Predictive(cost, predictor)
    if name == Reactive.name:
        return Reactive(cost)
    if name == StageAlways.name:
        return StageAlways(cost)
    return Oracle(cost)
