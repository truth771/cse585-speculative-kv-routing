"""Validate the static description of a simulated cluster.

Construction is the validation boundary: a config object that exists has
positive dimensions, positive rates and consistent links, so the simulator
does not check them again. Times are in seconds, sizes in tokens or bytes.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite


def _require_positive_ints(**values: int) -> None:
    """Reject invalid require positive ints.

    Args:
        **values: Extra keyword arguments accepted by this function.

    Raises:
        ValueError: Must be a positive integer.
    """
    for name, value in values.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")


def _require_positive(**values: float) -> None:
    """Reject invalid require positive.

    Args:
        **values: Extra keyword arguments accepted by this function.

    Raises:
        ValueError: Must be a positive finite number.
    """
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int | float) or not isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive finite number")


def _require_nonnegative(**values: float) -> None:
    """Reject invalid require nonnegative.

    Args:
        **values: Extra keyword arguments accepted by this function.

    Raises:
        ValueError: Must be a nonnegative finite number.
    """
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int | float) or not isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a nonnegative finite number")


@dataclass(frozen=True)
class ModelConfig:
    """Describe a decoder-only transformer, dense or with routed experts.

    A mixture-of-experts model routes each token to ``active_experts`` of
    ``experts`` per layer. Its FLOPs count only the active experts. The weights
    read in one iteration count each expert that at least one scheduled token
    uses; with uniform routing, a layer's expert is untouched by ``T`` tokens
    with probability ``(1 - active_experts / experts) ** T``.

    Attributes:
        parameters: Weight elements a forward pass can read, including the LM head and every expert.
        layers: Layers that hold KV.
        query_heads: Query heads per layer.
        kv_heads: KV heads per layer.
        head_dim: Elements per head.
        element_bytes: Bytes per KV element.
        hidden_size: Width of the residual stream, which tensor-parallel all-reduces carry.
            None means ``query_heads * head_dim``.
        weight_element_bytes: Bytes per weight element, for example 1 for FP8 weights.
            None means ``element_bytes``.
        expert_parameters: Weight elements in routed experts, over all layers; zero for a dense model.
        experts: Routed experts per layer.
        active_experts: Routed experts each token uses per layer.
    """

    parameters: int
    layers: int
    query_heads: int
    kv_heads: int
    head_dim: int
    element_bytes: int = 2
    hidden_size: int | None = None
    weight_element_bytes: float | None = None

    expert_parameters: int = 0
    experts: int = 0
    active_experts: int = 0

    def __post_init__(self) -> None:
        """Reject nonpositive dimensions and uneven head grouping.

        Raises:
            ValueError: Query_heads must be a multiple of kv_heads.
        """
        _require_positive_ints(
            parameters=self.parameters,
            layers=self.layers,
            query_heads=self.query_heads,
            kv_heads=self.kv_heads,
            head_dim=self.head_dim,
            element_bytes=self.element_bytes,
        )

        if self.query_heads % self.kv_heads:
            raise ValueError("query_heads must be a multiple of kv_heads")

        if self.hidden_size is not None:
            _require_positive_ints(hidden_size=self.hidden_size)

        if self.weight_element_bytes is not None:
            _require_positive(weight_element_bytes=self.weight_element_bytes)

        if self.expert_parameters or self.experts or self.active_experts:
            _require_positive_ints(
                expert_parameters=self.expert_parameters, experts=self.experts, active_experts=self.active_experts
            )

            if self.active_experts > self.experts or self.expert_parameters >= self.parameters:
                raise ValueError("experts must satisfy active_experts <= experts and expert_parameters < parameters")

    @property
    def active_parameters(self) -> float:
        """Return the weight elements one token multiplies by."""
        if not self.experts:
            return float(self.parameters)
        return self.parameters - self.expert_parameters * (1 - self.active_experts / self.experts)

    def weight_bytes_read(self, num_tokens: int) -> float:
        """Return the expected weight bytes one iteration of ``num_tokens`` tokens reads.

        Args:
            num_tokens: Number tokens as a number.

        Returns:
            The scaled value.
        """
        elements = float(self.parameters)
        if self.experts:
            untouched = (1 - self.active_experts / self.experts) ** max(num_tokens, 1)
            elements -= self.expert_parameters * untouched
        return elements * (self.weight_element_bytes or self.element_bytes)

    @property
    def residual_width(self) -> int:
        """Return the hidden size, defaulting to the attention width."""
        return self.hidden_size if self.hidden_size is not None else self.query_heads * self.head_dim

    @property
    def weight_bytes(self) -> float:
        """Return the bytes of all weights, which a worker holds in memory."""
        return self.parameters * (self.weight_element_bytes or self.element_bytes)

    @property
    def kv_bytes_per_token(self) -> int:
        """Return the bytes of keys and values for one token."""
        return 2 * self.layers * self.kv_heads * self.head_dim * self.element_bytes

    @property
    def attention_flops_per_pair(self) -> int:
        """Return the attention FLOPs for one query-key pair."""
        return 4 * self.layers * self.query_heads * self.head_dim


@dataclass(frozen=True)
class RooflineConfig:
    """Set the hardware rates and fixed cost of one worker's iterations.

    A worker is one GPU or a tensor-parallel group of GPUs. Rates are per GPU.

    Attributes:
        peak_flops_per_s: Peak dense FLOP/s of one GPU for the weight matrix multiplies, at the
            weights' precision.
        attention_flops_per_s: Peak FLOP/s for attention, which runs at the KV precision.
            None means ``peak_flops_per_s``.
        memory_bytes_per_s: Effective memory bandwidth of one GPU.
        eta: Achieved fraction of peak compute, in (0, 1].
        overhead_s: Fixed cost per iteration: launches, scheduling, sampling and output processing.
        tensor_parallel: GPUs in the worker's tensor-parallel group.
        allreduce_bytes_per_s: All-reduce bus bandwidth within the group. Required when
            ``tensor_parallel`` is above one.
        allreduce_latency_s: Fixed cost of one all-reduce.
    """

    peak_flops_per_s: float
    memory_bytes_per_s: float
    eta: float
    overhead_s: float
    tensor_parallel: int = 1
    allreduce_bytes_per_s: float | None = None
    allreduce_latency_s: float = 0.0
    attention_flops_per_s: float | None = None

    def __post_init__(self) -> None:
        """Reject nonpositive rates, an efficiency above one and a negative overhead.

        Raises:
            ValueError: Eta must be at most one.
        """
        _require_positive(peak_flops_per_s=self.peak_flops_per_s, memory_bytes_per_s=self.memory_bytes_per_s)
        _require_positive(eta=self.eta)
        _require_nonnegative(overhead_s=self.overhead_s)
        if self.eta > 1:
            raise ValueError("eta must be at most one")
        _require_positive_ints(tensor_parallel=self.tensor_parallel)
        if self.attention_flops_per_s is not None:
            _require_positive(attention_flops_per_s=self.attention_flops_per_s)

        _require_nonnegative(allreduce_latency_s=self.allreduce_latency_s)
        if self.tensor_parallel > 1:
            if self.allreduce_bytes_per_s is None:
                raise ValueError("tensor parallelism requires allreduce_bytes_per_s")
            _require_positive(allreduce_bytes_per_s=self.allreduce_bytes_per_s)


class SchedulingPolicy(StrEnum):
    """Order waiting requests as vLLM's ``--scheduling-policy`` does."""

    FCFS = "fcfs"
    PRIORITY = "priority"


@dataclass(frozen=True)
class ReplicaConfig:
    """Describe one single-GPU serving worker.

    Attributes:
        name: Unique worker name.
        num_blocks: KV cache blocks on the GPU.
        block_size: Tokens per KV block.
        max_num_batched_tokens: Token budget of one iteration.
        timing: Iteration cost parameters.
        max_num_seqs: Maximum running requests.
        scheduling_policy: Order of the waiting queue.
    """

    name: str
    num_blocks: int
    block_size: int
    max_num_batched_tokens: int
    timing: RooflineConfig
    max_num_seqs: int = 256
    scheduling_policy: SchedulingPolicy = SchedulingPolicy.FCFS

    def __post_init__(self) -> None:
        """Reject an empty name and nonpositive limits.

        Raises:
            ValueError: Replica name must be nonempty.
        """
        if not self.name:
            raise ValueError("replica name must be nonempty")
        _require_positive_ints(
            num_blocks=self.num_blocks,
            block_size=self.block_size,
            max_num_batched_tokens=self.max_num_batched_tokens,
            max_num_seqs=self.max_num_seqs,
        )

        if not isinstance(self.scheduling_policy, SchedulingPolicy):
            raise ValueError("scheduling_policy must be a SchedulingPolicy")

    @property
    def kv_capacity_tokens(self) -> int:
        """Return the KV capacity in tokens."""
        return self.num_blocks * self.block_size


@dataclass(frozen=True)
class LinkConfig:
    """Describe one directed KV transfer path between workers.

    Attributes:
        src: Worker that exports KV.
        dst: Worker that imports KV.
        overhead_s: Fixed cost of one transfer request.
        bytes_per_s: Effective transfer rate.
    """

    src: str
    dst: str
    overhead_s: float
    bytes_per_s: float

    def __post_init__(self) -> None:
        """Reject a loop and invalid costs.

        Raises:
            ValueError: A link must join two different workers.
        """
        if self.src == self.dst:
            raise ValueError("a link must join two different workers")
        _require_nonnegative(overhead_s=self.overhead_s)
        _require_positive(bytes_per_s=self.bytes_per_s)


@dataclass(frozen=True)
class ClusterConfig:
    """Combine the model, its workers and the links between them.

    Attributes:
        model: Model served by every worker.
        replicas: Workers, each with a unique name.
        links: Directed links; at most one per ordered pair of known workers.
    """

    model: ModelConfig
    replicas: tuple[ReplicaConfig, ...]
    links: tuple[LinkConfig, ...] = ()

    def __post_init__(self) -> None:
        """Reject duplicate workers and links to unknown or duplicate endpoints.

        Raises:
            ValueError: Replica names must be unique and nonempty.
        """
        names = [replica.name for replica in self.replicas]
        if not names or len(set(names)) != len(names):
            raise ValueError("replica names must be unique and nonempty")

        pairs = [(link.src, link.dst) for link in self.links]
        if len(set(pairs)) != len(pairs):
            raise ValueError("each ordered worker pair may have at most one link")
        if unknown := {name for pair in pairs for name in pair} - set(names):
            raise ValueError(f"links name unknown workers: {sorted(unknown)}")
