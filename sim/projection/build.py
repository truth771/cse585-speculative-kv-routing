"""Calibrations and routing tables for each projected layout and sensitivity variant.

A projected model keeps the reference fit's efficiencies, fixed overheads and link fit,
and takes its shape from the study and its rates from the GPU's spec sheet. The routing
table publishes a row for every decode batch the sweep can reach, so the proxy never
clamps the load it routes on.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from analysis.model import calibrate, routing_table, spec
from sim.projection.study import Layout, Study, Variant

# Per-layer fixed cost of the two all-reduces, added to the routing model's iteration overhead.
ALLREDUCE_LATENCY_S = 1e-5


@dataclass(frozen=True)
class RunInputs:
    """Files and capacities one layout and variant run with."""

    layout: Layout
    calibration: Path
    thresholds: Path
    allreduce_bytes_per_s: float | None


def _model_calibration(study: Study, layout: Layout) -> dict[str, Any]:
    """The simulator calibration: the reference fit with the projected model and GPU.

    Args:
        study: Study whose reference calibration is read.
        layout: Layout whose model is read.

    Returns:
        The model calibration.
    """
    result = json.loads(study.reference_calibration.read_text())
    if layout.model is None:
        return result
    m = layout.model
    gpu = study.gpus[m.gpu]

    shape: dict[str, Any] = {
        "parameters": int(m.parameters),
        "layers": m.layers,
        "query_heads": m.query_heads,
        "kv_heads": m.kv_heads,
        "head_dim": m.head_dim,
        "element_bytes": 2,
        "hidden_size": m.hidden_size,
        "weight_element_bytes": m.weight_bytes,
    }

    if m.experts:
        shape.update(expert_parameters=int(m.expert_parameters), experts=m.experts, active_experts=m.active_experts)
    result["label"] = f"projection-{m.gpu}-{m.name}"

    result["parameters"].update(
        model=shape,
        peak_flops_per_s=gpu.fp8_flops_per_s if m.weight_bytes == 1 else gpu.bf16_flops_per_s,
        attention_flops_per_s=gpu.bf16_flops_per_s,
        memory_bytes_per_s=gpu.memory_bytes_per_s,
    )

    return result


def _routing_calibration(study: Study, layout: Layout, sim: dict[str, Any]) -> dict[str, Any]:
    """Express a projected layout in the routing cost model's single set of rates.

    The cost model has one rate per role and no tensor parallelism, experts or FP8, so the
    table uses decode-group units: P's smaller group shows up as a lower prefill efficiency,
    all-reduce time folds into efficiency and overhead, and FP8 weights and experts enter as
    active 16-bit-equivalent parameters with the same per-token linear time.

    Args:
        study: Study whose gpus is read.
        layout: Layout whose model is read.
        sim: Sim passed to deepcopy.

    Returns:
        The table.

    Raises:
        ValueError: : would need efficiency > 1 in table units.
    """
    table = copy.deepcopy(sim)
    q = table["parameters"]
    if layout.model is None:
        return table

    m = layout.model
    gpu = study.gpus[m.gpu]
    linear_peak = q["peak_flops_per_s"]

    q["model"] = {
        "parameters": int(m.active_parameters * m.weight_bytes / 2),
        "layers": m.layers,
        "query_heads": m.query_heads,
        "kv_heads": m.kv_heads,
        "head_dim": m.head_dim,
        "element_bytes": 2,
    }

    q.pop("attention_flops_per_s")
    q["peak_flops_per_s"] = gpu.bf16_flops_per_s * layout.tp_d
    q["memory_bytes_per_s"] = q["memory_bytes_per_s"] * layout.tp_d
    q["link_bytes_per_s"] *= min(layout.tp_p, layout.tp_d)
    for key, tp in (("eta_p", layout.tp_p), ("eta_d", layout.tp_d)):
        real = 2 * m.active_parameters / (q[key] * linear_peak * tp)
        if tp > 1:
            real += 2 * m.layers * 2 * (tp - 1) / tp * m.hidden_size * 2 / gpu.allreduce_bytes_per_s

        eta = 2 * q["model"]["parameters"] / (q["peak_flops_per_s"] * real)
        if eta > 1:
            raise ValueError(f"{layout.label}: {key} would need efficiency {eta:.2f} > 1 in table units")
        q[key] = eta
    if layout.tp_d > 1:
        q["overhead_s"] += 2 * m.layers * ALLREDUCE_LATENCY_S
    return table


def _publish(calibration: dict[str, Any], path: Path, max_load: int) -> None:
    """Write the calibrated routing table for this layout.

    Args:
        calibration: Calibration passed to parameters from.
        path: Path passed to publish table.
        max_load: Max load passed to build routing table.
    """
    _, revision = spec.load_spec()
    table = routing_table.build_routing_table(
        calibrate.parameters_from(calibration),
        revision,
        params=calibration["label"],
        waste=calibrate.waste_from(calibration),
        max_load=max_load,
    )

    routing_table.publish_table(path, table)


def build_inputs(study: Study, layout: Layout, variant: Variant | None, out: Path) -> RunInputs:
    """Write the calibration and routing table for one layout and variant.

    Args:
        study: The validated study.
        layout: Layout to build for.
        variant: Changed assumption, or None for the base case.
        out: Directory for the written files.

    Returns:
        The written files and the layout.
    """
    name = layout.label + (f"-{variant.name}" if variant else "")

    sim = _model_calibration(study, layout)
    for key, factor in (variant.calibration if variant else {}).items():
        sim["parameters"][key] *= factor
    sim["label"] = f"{sim['label']}-{name}"
    # The reference keeps its fitted P capacity; projected layouts use their computed one.
    if layout.model is not None:
        sim["parameters"]["p_capacity_tokens"] = layout.cap_p

    out.mkdir(parents=True, exist_ok=True)
    calibration = out / f"calibration-{name}.json"
    calibration.write_text(json.dumps(sim, indent=1))
    thresholds = out / f"thresholds-{name}.yaml"
    # Never publish fewer rows than the live routing table, so the reference layout runs it unchanged.
    max_load = max(study.max_load(layout), routing_table.ROUTING_LOADS[-1])
    _publish(_routing_calibration(study, layout, sim), thresholds, max_load)

    allreduce = study.gpus[layout.model.gpu].allreduce_bytes_per_s if layout.model else None
    return RunInputs(layout, calibration, thresholds, allreduce)
