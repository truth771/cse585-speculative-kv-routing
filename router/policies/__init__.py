"""Routing policies. Step 2: colocated, baseline_disagg, always_offload.
Steps 4-5 add reactive and the speculative policies on the same hooks."""

from __future__ import annotations

from router.policies.always_offload import AlwaysOffloadPolicy
from router.policies.base import Policy
from router.policies.baseline_disagg import BaselineDisaggPolicy
from router.policies.colocated import ColocatedPolicy

POLICIES: dict[str, type[Policy]] = {
    ColocatedPolicy.name: ColocatedPolicy,
    BaselineDisaggPolicy.name: BaselineDisaggPolicy,
    AlwaysOffloadPolicy.name: AlwaysOffloadPolicy,
}


def make_policy(name: str, cfg: dict) -> Policy:
    if name not in POLICIES:
        raise KeyError(f"unknown policy {name!r}; available: {sorted(POLICIES)}")
    return POLICIES[name](cfg)
