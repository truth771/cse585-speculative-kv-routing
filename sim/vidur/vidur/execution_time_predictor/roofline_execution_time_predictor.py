"""Time iterations with a compute and memory roofline.

This extends the per-iteration equation of the project's cost model
(``plan/01_math_model.md``) from one resume plus identical decode victims to
any mix of requests. For request ``i`` computing ``n_i`` tokens on ``c_i``
tokens of existing KV:

- compute FLOPs: ``2 P sum(n_i) + a sum(n_i (c_i + n_i / 2))``, where ``P`` is
  the active parameters, ``a`` is the attention cost of one query-key pair and
  the second term counts causal attention within the new tokens once. The two
  terms run at the linear and attention peak rates;
- memory bytes: the weights the iteration touches (all of a dense model, the
  used experts of a mixture-of-experts model), plus every scheduled request's
  KV after the iteration, ``kappa sum(c_i + n_i)``.

The iteration takes its fixed overhead plus the larger of compute time at
``eta`` of peak and memory time at the effective bandwidth.

A tensor-parallel group of ``g`` GPUs splits weights, KV and FLOPs evenly, so
compute and memory time divide by ``g``. Each layer then adds two all-reduces
of the scheduled tokens' hidden states, as in Megatron-style tensor
parallelism. A ring all-reduce of ``S`` bytes takes ``2 (g - 1) / g * S`` over
the bus bandwidth plus a fixed latency. vLLM runs them on the critical path,
so they add to the iteration instead of overlapping it.
"""

from __future__ import annotations

from vidur.config import ModelConfig, RooflineConfig
from vidur.entities.batch import Batch
from vidur.execution_time_predictor.base_execution_time_predictor import BaseExecutionTimePredictor


class RooflineExecutionTimePredictor(BaseExecutionTimePredictor):
    """Apply one worker's roofline parameters to a model shape.

    Bind the model shape and the worker's rates.

    Args:
        model: Model used by this function.
        timing: Timing used by this function.
    """

    def __init__(self, model: ModelConfig, timing: RooflineConfig) -> None:
        self._model = model
        self._timing = timing

    def batch_time_s(self, batch: Batch) -> float:
        """Return the roofline iteration time of a batch.

        Args:
            batch: Batch whose number tokens is read.

        Returns:
            The sum.
        """
        m, t = self._model, self._timing
        tokens = batch.num_tokens
        pairs = sum(item.num_tokens * (item.num_context_tokens + item.num_tokens / 2) for item in batch.items)
        kv_tokens = sum(item.num_context_tokens + item.num_tokens for item in batch.items)

        g = t.tensor_parallel
        attention_peak = t.attention_flops_per_s or t.peak_flops_per_s
        linear_s = 2 * m.active_parameters * tokens / t.peak_flops_per_s
        attention_s = m.attention_flops_per_pair * pairs / attention_peak
        compute_s = (linear_s + attention_s) / (g * t.eta)
        memory_s = (m.weight_bytes_read(tokens) + m.kv_bytes_per_token * kv_tokens) / (g * t.memory_bytes_per_s)
        return t.overhead_s + max(compute_s, memory_s) + self._allreduce_s(tokens)

    def _allreduce_s(self, tokens: int) -> float:
        """Compute the allreduce s.

        Args:
            tokens: Tokens as a number.

        Returns:
            The allreduce s.
        """
        m, t = self._model, self._timing
        g = t.tensor_parallel
        if g == 1:
            return 0.0
        assert t.allreduce_bytes_per_s is not None
        size = tokens * m.residual_width * m.element_bytes
        per_call = t.allreduce_latency_s + 2 * (g - 1) / g * size / t.allreduce_bytes_per_s
        return 2 * m.layers * per_call
