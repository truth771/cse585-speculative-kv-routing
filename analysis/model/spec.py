"""Own the pinned model input and uncalibrated hardware and serving assumptions.

Validate the checked-in Qwen snapshot before deriving the dense BF16 runtime
shape. The cost model receives validated parameters without needing a network
or GPU. Comparison points vary the model shape and hardware while holding
the other serving settings constant.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path

from analysis.model.cost import Model, Parameters, waste_coefficients

MODEL_SNAPSHOT = Path(__file__).with_name("qwen3_1_7b.json")
X_EVAL_TOKENS = 16_384
LOADS = (4, 16)
EXPERIMENT_POINT = "Qwen3-1.7B / A100 SXM"


@dataclass(frozen=True)
class WasteAssumptions:
    """Load assumptions that price wasted staging work.

    Attributes:
        transfer_slowdown: Fractional slowdown of D's decodes while a staging pull reads D, in [0, 1].
        link_utilization: Link utilization from critical-path transfers that staged bytes delay.
        utilization: P utilization in the M/G/1 queueing term.
        service_cv: Coefficient of variation of P's service time.
    """

    transfer_slowdown: float
    link_utilization: float
    utilization: float
    service_cv: float


SPEC_WASTE = WasteAssumptions(transfer_slowdown=0.046, link_utilization=0.02, utilization=0.2, service_cv=1.0)

SPEC_HANDLE_TTL_S = 450.0


def staging_waste_coefficients(victims: int, waste: WasteAssumptions = SPEC_WASTE) -> tuple[float, float]:
    """Price wasted staging under load assumptions.

    Args:
        victims: Nonnegative integer count of other decodes on D.
        waste: Load assumptions; the spec values by default.

    Returns:
        Transfer and recompute weights, in objective seconds per second of work.

    """
    return waste_coefficients(
        victims, waste.transfer_slowdown, waste.link_utilization, waste.utilization, waste.service_cv
    )


def _positive_dimension(config: dict[str, object], name: str) -> int:
    """Compute the positive dimension.

    Args:
        config: Configuration used by this function.
        name: Name text.

    Returns:
        The positive dimension.

    Raises:
        ValueError: Must be a positive integer in the Qwen snapshot.
    """
    value = config.get(name)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer in the Qwen snapshot")
    return value


def _model_shape(config: dict[str, object]) -> tuple[Model, int]:
    """Compute the model shape.

    Args:
        config: Configuration passed to positive dimension.

    Returns:
        The Model and the context limit tokens.

    Raises:
        ValueError: The Qwen snapshot must declare tied BF16 weights and bias-free attention.
    """
    if (
        config.get("tie_word_embeddings") is not True
        or config.get("attention_bias") is not False
        or config.get("torch_dtype") != "bfloat16"
    ):
        raise ValueError("the Qwen snapshot must declare tied BF16 weights and bias-free attention")

    hidden = _positive_dimension(config, "hidden_size")
    intermediate = _positive_dimension(config, "intermediate_size")
    layers = _positive_dimension(config, "num_hidden_layers")

    head_dim = _positive_dimension(config, "head_dim")
    heads = _positive_dimension(config, "num_attention_heads")
    kv_heads = _positive_dimension(config, "num_key_value_heads")

    vocab_size = _positive_dimension(config, "vocab_size")
    context_limit_tokens = _positive_dimension(config, "max_position_embeddings")

    # Count the tied embedding and LM head once and include the Q/K and RMS norms.
    attention = 2 * hidden * (heads + kv_heads) * head_dim
    mlp = 3 * hidden * intermediate
    norms = 2 * hidden + 2 * head_dim

    parameters = layers * (attention + mlp + norms) + vocab_size * hidden + hidden
    return Model(parameters, layers, heads, kv_heads, head_dim), context_limit_tokens


def load_spec() -> tuple[Parameters, str]:
    """Load the pinned Qwen3-1.7B snapshot for the uncalibrated A100 SXM serving point.

    Returns:
        Validated serving parameters (rates in SI units, context in tokens) and
        their model snapshot revision.

    Raises:
        ValueError: If the snapshot is malformed or violates the model assumptions.
    """
    config = json.loads(MODEL_SNAPSHOT.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("the Qwen snapshot must be a JSON object")

    revision = config.get("model_revision")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("model_revision must be a full lowercase Git commit hash in the Qwen snapshot")
    model, context_limit_tokens = _model_shape(config)

    # Use dense BF16 throughput, HBM bandwidth and per-direction NVLink 3 bandwidth between
    # the two GPUs of one A100 SXM4 80GB HGX board. KV capacity is the reported size at
    # gpu-memory-utilization 0.90.

    parameters = Parameters(
        model=model,
        peak_flops_per_s=312e12,
        memory_bytes_per_s=2.039e12,
        link_bytes_per_s=300e9,
        overhead_s=0.003,
        round_trip_s=0.0075,
        budget_tokens=2048,
        context_limit_tokens=context_limit_tokens,
        block_tokens=16,
        recompute_threshold_tokens=64,
        p_capacity_tokens=626_000,
        transfer_slowdown=0.0,
    )

    return parameters, revision


def spec_parameters() -> Parameters:
    """Load the reference serving parameters for cost calculations.

    Returns:
        Validated serving parameters with rates in SI units and context in tokens.

    """
    parameters, _ = load_spec()
    return parameters


def llama_h100_parameters(base: Parameters) -> Parameters:
    """Use the Llama-3.1-8B shape and H100 rates at the base serving settings.

    Args:
        base: Serving point supplying settings such as the chunk and context limits.

    Returns:
        The comparison point with H100 compute, memory and link rates.
    """
    # Provision one 400 Gbit/s NIC per GPU.
    return replace(
        base,
        model=Model(7_500_000_000, 32, 32, 8, 128),
        peak_flops_per_s=989e12,
        memory_bytes_per_s=3.35e12,
        link_bytes_per_s=50e9,
    )


def a40_parameters(base: Parameters, model: Model) -> Parameters:
    """Use an A40 pair joined by PCIe Gen4 at the base serving settings.

    Args:
        base: Serving point supplying settings such as the chunk and context limits.
        model: Model shape served on the A40s.

    Returns:
        The comparison point with A40 compute, memory and per-direction PCIe rates.
    """
    return replace(
        base,
        model=model,
        peak_flops_per_s=149.7e12,
        memory_bytes_per_s=696e9,
        link_bytes_per_s=32e9,
        p_capacity_tokens=350_000,
    )


def comparison_points(base: Parameters) -> dict[str, Parameters]:
    """Return the experiment point and the uncalibrated comparison points.

    Args:
        base: Validated reference serving parameters (Qwen3-1.7B on A100 SXM).

    Returns:
        Serving parameters keyed by model and hardware display name. The
        experiment point is keyed by ``EXPERIMENT_POINT``.
    """
    return {
        "Qwen3-0.6B / A40": a40_parameters(base, Model(600_000_000, 28, 16, 8, 128)),
        "Qwen3-1.7B / A40": a40_parameters(base, base.model),
        "Qwen3-4B / A40": a40_parameters(base, Model(4_020_000_000, 36, 32, 8, 128)),
        "Qwen3-8B / A40": a40_parameters(base, Model(7_570_000_000, 36, 32, 8, 128)),
        EXPERIMENT_POINT: base,
        "Llama-3.1-8B / H100": llama_h100_parameters(base),
    }
