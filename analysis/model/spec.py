"""Own the pinned model input and uncalibrated hardware and serving assumptions.

Load the checked-in model shape locally; no network or GPU is needed. The
comparison points hold serving parameters constant to isolate model and hardware.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from analysis.model.cost import Model, Parameters

MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
X_EVAL_TOKENS = 16_384
LOADS = (4, 16)
SPEC_UTILIZATION = 0.2
SPEC_WASTE_SLOWDOWN = 0.046
SPEC_LINK_UTILIZATION = 0.02
SPEC_SERVICE_CV = 1.0
SPEC_HANDLE_TTL_S = 450.0


def spec_parameters() -> Parameters:
    """Load the Qwen3-1.7B runtime shape and return the A40 spec point."""
    # https://huggingface.co/Qwen/Qwen3-1.7B/blob/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/config.json
    config = json.loads(Path(__file__).with_name("qwen3_1_7b.json").read_text())
    hidden, intermediate = config["hidden_size"], config["intermediate_size"]
    layers, head_dim = config["num_hidden_layers"], config["head_dim"]
    heads, kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
    if not config["tie_word_embeddings"] or config["attention_bias"] or config["torch_dtype"] != "bfloat16":
        raise ValueError("the spec point requires tied BF16 weights and bias-free attention")

    # Count the embedding/LM-head matrix once, and include the Q/K and RMS norms.
    attention = 2 * hidden * (heads + kv_heads) * head_dim
    mlp = 3 * hidden * intermediate
    norms = 2 * hidden + 2 * head_dim
    parameters = layers * (attention + mlp + norms) + config["vocab_size"] * hidden + hidden
    model = Model(parameters, layers, heads, kv_heads, head_dim)

    # https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a40/proviz-print-nvidia-a40-datasheet-us-nvidia-1469713-r8-web.pdf
    return Parameters(model, 149.7e12, 696e9, 32e9, context_limit_tokens=config["max_position_embeddings"])


def comparison_points() -> dict[str, Parameters]:
    """Return the five section 1.3 rooflines, including the uncalibrated experiment point."""
    p = spec_parameters()
    # https://huggingface.co/Qwen/Qwen3-{0.6B,4B,8B}/tree/main
    # https://huggingface.co/meta-llama/Llama-3.1-8B/blob/main/config.json
    # 01_math_model.md section 1.3: Use NanoFlow Table 1 for the H100 and one 400G NIC per GPU.
    return {
        "Qwen3-0.6B / A40": replace(p, model=Model(600_000_000, 28, 16, 8, 128)),
        "Qwen3-1.7B / A40": p,
        "Qwen3-4B / A40": replace(p, model=Model(4_020_000_000, 36, 32, 8, 128)),
        "Qwen3-8B / A40": replace(p, model=Model(7_570_000_000, 36, 32, 8, 128)),
        "Llama-3.1-8B / H100": replace(
            p,
            model=Model(7_500_000_000, 32, 32, 8, 128),
            peak_flops_per_s=989e12,
            memory_bytes_per_s=3.35e12,
            link_bytes_per_s=50e9,
        ),
    }
