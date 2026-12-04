"""Build and publish the pinned spec routing table consumed by the proxy."""

from __future__ import annotations

from math import ceil
from pathlib import Path
from typing import TypedDict

import yaml

from analysis.model import cost, spec
from analysis.model.paths import publish_output, stage_outputs
from analysis.model.solver import exact_thresholds

WORKED_PREFIX_CASES = ((0, 0), (8192, 0), (0, 8192))


class _TransferRow(TypedDict):
    """Describe the transfer inputs read by the proxy."""

    tau_x_s: float
    b_x_bytes_per_s: float
    kappa_bytes_per_token: int
    theta_r_tokens: int


class _RecomputeRow(TypedDict):
    """Describe the linear recompute fit read by the proxy."""

    t_rc0_s_per_token: float
    t_rc1_s_per_token_per_context_token: float


class _LoadRow(TypedDict):
    """Describe the thresholds and waste coefficients at one D load."""

    b: int
    l_star_tokens: list[int]
    c_w_x: float
    c_w_rc: float


class RoutingTable(TypedDict):
    """Describe the routing YAML consumed by the proxy."""

    objective: str
    params: str
    model_revision: str
    x_eval_tokens: int
    transfer: _TransferRow
    recompute: _RecomputeRow
    t_miss_grid_s: list[float]
    by_b: list[_LoadRow]


def build_routing_table(p: cost.Parameters, model_revision: str) -> RoutingTable:
    """Build the routing table for the pinned, uncalibrated serving setup.

    The spec cost assumes zero D transfer slowdown, so exposed prefix time in
    seconds is also the added objective cost. Staging waste uses separate load
    assumptions about P and link utilization.

    Args:
        p: Validated parameters for the pinned serving point.
        model_revision: Revision from the same model snapshot.

    Returns:
        The proxy table with thresholds in tokens aligned to the sorted exposure
        grid in seconds. The context limit encodes an unreachable crossing and
        is above every append that leaves an output slot at the fixed prefix.

    Raises:
        ValueError: If the pinned inputs are invalid or cannot encode the sentinel.
    """
    x = spec.X_EVAL_TOKENS
    limit = p.context_limit_tokens
    if not 0 < x < limit or cost.max_append_tokens(p, x) < 1:
        raise ValueError("the spec evaluation prefix must leave room for an append and its first output token")
    if p.transfer_slowdown != 0:
        raise ValueError("the spec routing grid requires zero transfer slowdown")

    rc0, rc1 = cost.recompute_fit(p)
    # Cover both the exact recompute cost and the proxy's linear approximation.
    max_miss = max(
        cost.prefill_s(p, limit, 0),
        limit * max(rc0 + rc1 * x, p.model.kv_bytes_per_token / p.link_bytes_per_s) + p.transfer_overhead_s,
    )
    grid = sorted(
        set(
            [i / 1000 for i in range(0, ceil(max_miss * 1000), 5)]
            + [max_miss]
            + [cost.prefix_work(p, x, h, m).total_s for h, m in WORKED_PREFIX_CASES]
        )
    )
    by_b: list[_LoadRow] = []
    for victims in spec.LOADS:
        cw_x, cw_rc = spec.staging_waste_coefficients(victims)
        crossings = exact_thresholds(p, victims, x, x, grid)
        by_b.append(
            {
                "b": victims,
                "l_star_tokens": [limit if crossing is None else crossing for crossing in crossings],
                "c_w_x": cw_x,
                "c_w_rc": cw_rc,
            }
        )
    return {
        "objective": "completion_time",
        "params": "spec",
        "model_revision": model_revision,
        "x_eval_tokens": x,
        "transfer": {
            "tau_x_s": p.transfer_overhead_s,
            "b_x_bytes_per_s": p.link_bytes_per_s,
            "kappa_bytes_per_token": p.model.kv_bytes_per_token,
            "theta_r_tokens": p.recompute_threshold_tokens,
        },
        "recompute": {
            "t_rc0_s_per_token": rc0,
            "t_rc1_s_per_token_per_context_token": rc1,
        },
        "t_miss_grid_s": grid,
        "by_b": by_b,
    }


def table_yaml(table: RoutingTable) -> str:
    """Serialize a routing table with the published section order and spacing.

    Args:
        table: Routing fields and load rows in their published order.

    Returns:
        YAML text with a trailing newline.
    """
    sections = {"transfer", "recompute", "t_miss_grid_s", "by_b"}

    return "".join(
        ("\n" if key in sections else "") + yaml.safe_dump({key: value}, sort_keys=False)
        for key, value in table.items()
    )


def publish_table(destination: Path, table: RoutingTable) -> None:
    """Atomically publish a routing table, preserving existing permissions.

    Args:
        destination: YAML output path, distinct from any input or other output.
        table: Routing table to serialize and publish.

    Raises:
        OSError: If the table cannot be written or replaced.
        ValueError: If the destination exists and is not a regular file.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)

    with stage_outputs(destination.parent) as directory:
        staged = directory / destination.name
        staged.write_text(table_yaml(table), encoding="utf-8", newline="\n")
        publish_output(staged, destination)
