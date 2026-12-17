"""Own the spec routing-table schema and publisher.

The solver supplies token thresholds. This module aligns them to the exposure
grid and writes the proxy's YAML format.
"""

from __future__ import annotations

from math import ceil, inf
from pathlib import Path
from typing import TypedDict

import yaml

from analysis.model import cost, spec
from analysis.model.paths import publish_output, stage_outputs
from analysis.model.solver import exact_thresholds

WORKED_PREFIX_CASES = ((0, 0), (8192, 0), (0, 8192))

# Publish every integer decode batch up to the largest modeled load, so the
# proxy never interpolates between rows for an observed b.
ROUTING_LOADS = tuple(range(max(spec.LOADS) + 1))


class _TransferRow(TypedDict):
    """Describe the prefix transfer cost and cutoff.

    Attributes:
        tau_x_s: Fixed cost of a nonempty transfer.
        b_x_bytes_per_s: Effective link bandwidth.
        kappa_bytes_per_token: KV size per token.
        theta_r_tokens: Minimum missing coverage worth pulling.
    """

    tau_x_s: float
    b_x_bytes_per_s: float
    kappa_bytes_per_token: int
    theta_r_tokens: int


class _RecomputeRow(TypedDict):
    """Describe the context-dependent per-token recompute fit.

    Attributes:
        t_rc0_s_per_token: Recompute time per token at zero context.
        t_rc1_s_per_token_per_context_token: Increase in per-token cost for
            each token already in context.
    """

    t_rc0_s_per_token: float
    t_rc1_s_per_token_per_context_token: float


class LoadRow(TypedDict):
    """Describe the thresholds and waste coefficients at one D load.

    Attributes:
        b: Number of active decode victims.
        l_star_tokens: Threshold at each exposure in the table's grid, or
            infinity where offload never pays.
        c_w_x: Objective seconds charged per second of unused transfer.
        c_w_rc: Objective seconds charged per second of unused recompute.
    """

    b: int
    l_star_tokens: list[int | float]
    c_w_x: float
    c_w_rc: float


class RoutingTable(TypedDict):
    """Describe the routing YAML consumed by the proxy.

    Attributes:
        objective: Cost objective used to compute the thresholds.
        params: Source of the serving parameters.
        model_revision: Revision of the model snapshot.
        x_eval_tokens: Fixed evaluation context in tokens.
        transfer: Prefix transfer parameters.
        recompute: Linear approximation for prefix recompute.
        t_miss_grid_s: Sorted prefix exposure points in seconds.
        by_b: Load rows with thresholds aligned to the exposure grid.
    """

    objective: str
    params: str
    model_revision: str
    x_eval_tokens: int
    transfer: _TransferRow
    recompute: _RecomputeRow

    t_miss_grid_s: list[float]
    by_b: list[LoadRow]


def build_routing_table(
    p: cost.Parameters,
    model_revision: str,
    *,
    params: str = "spec",
    waste: spec.WasteAssumptions = spec.SPEC_WASTE,
    max_load: int = ROUTING_LOADS[-1],
) -> RoutingTable:
    """Build the routing table for the pinned serving setup.

    The routing grid assumes zero D transfer slowdown, so exposed prefix time in
    seconds is also the added objective cost. Staging waste uses separate load
    assumptions about P and link utilization.

    Args:
        p: Validated parameters for the pinned serving point.
        model_revision: Revision from the same model snapshot.
        params: Source label of ``p``, such as ``spec`` or a calibrated machine label.
        waste: Load assumptions that price wasted staging.
        max_load: Largest decode batch to publish. The proxy clamps larger
            batches to this row, so deployments whose decoders run more
            requests than the modeled loads need a larger value.

    Returns:
        The proxy table with thresholds in tokens aligned to the sorted exposure
        grid in seconds. Rows cover every integer decode batch from zero to
        ``max_load``. Infinity encodes an unreachable crossing.

    Raises:
        ValueError: If the pinned inputs are invalid.
    """
    x = spec.X_EVAL_TOKENS
    limit = p.context_limit_tokens
    if not 0 < x < limit or cost.max_append_tokens(p, x) < 1:
        raise ValueError("the spec evaluation prefix must leave room for an append and its first output token")
    if p.transfer_slowdown != 0:
        raise ValueError("the routing grid requires zero transfer slowdown")
    if max_load < 0:
        raise ValueError("max_load must be nonnegative")

    rc0, rc1 = cost.recompute_fit(p)
    # The proxy prices each missing token as a transfer or a linear-fit
    # recompute at its position, so neither can exceed the larger per-token
    # rate. Also cover the exact full recompute.
    transfer_s_per_token = p.model.kv_bytes_per_token / p.link_bytes_per_s
    max_proxy_s = p.transfer_overhead_s + limit * (max(transfer_s_per_token, rc0) + rc1 * limit / 2)
    max_miss = max(cost.prefill_s(p, limit, 0), max_proxy_s)

    grid = sorted(
        set(
            [i / 1000 for i in range(0, ceil(max_miss * 1000), 5)]
            + [max_miss]
            + [cost.prefix_work(p, x, h, m).total_s for h, m in WORKED_PREFIX_CASES]
        )
    )

    by_b: list[LoadRow] = []
    for victims in range(max_load + 1):
        cw_x, cw_rc = spec.staging_waste_coefficients(victims, waste)
        crossings = exact_thresholds(p, victims, x, x, grid)

        by_b.append(
            {
                "b": victims,
                "l_star_tokens": [inf if crossing is None else crossing for crossing in crossings],
                "c_w_x": cw_x,
                "c_w_rc": cw_rc,
            }
        )

    return {
        "objective": "completion_time",
        "params": params,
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


def _space_grid_values(text: str, item_prefix: str) -> str:
    # Group the exposure and threshold grids at the same offsets.
    """Compute the space grid values.

    Args:
        text: Text whose splitlines is read.
        item_prefix: Item prefix passed to startswith.

    Returns:
        The space grid values.
    """
    lines = []
    values = 0
    for line in text.splitlines(keepends=True):
        if line.startswith(item_prefix):
            if values and values % 24 == 0:
                lines.append("\n")
            values += 1
        lines.append(line)

    return "".join(lines)


def table_yaml(table: RoutingTable) -> str:
    """Serialize a routing table with the published section order and spacing.

    Args:
        table: Routing fields and load rows in their published order.

    Returns:
        YAML text with a trailing newline.
    """
    sections = []

    for key, value in table.items():
        if key == "by_b" and table["by_b"]:
            rows = (yaml.safe_dump([row], sort_keys=False) for row in table["by_b"])

            text = "by_b:\n" + "\n".join(_space_grid_values(row, "  - ") for row in rows)
        else:
            text = yaml.safe_dump({key: value}, sort_keys=False)

            if key == "t_miss_grid_s":
                text = _space_grid_values(text, "- ")

        if key in {"transfer", "recompute", "t_miss_grid_s", "by_b"}:
            sections.append("\n")
        sections.append(text)
    return "".join(sections)


def publish_table(destination: Path, table: RoutingTable) -> None:
    """Atomically publish a routing table, preserving existing permissions.

    Args:
        destination: YAML output path, distinct from any input or other output.
        table: Routing table to serialize and publish.

    """
    destination.parent.mkdir(parents=True, exist_ok=True)

    with stage_outputs(destination.parent) as directory:
        staged = directory / destination.name
        staged.write_text(table_yaml(table), encoding="utf-8", newline="\n")
        publish_output(staged, destination)
