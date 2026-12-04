"""Own the per-resume cost equations for disaggregated serving.

All times are in seconds, sizes in tokens or bytes, and hardware rates in SI
units. The functions perform no I/O. Model shapes and parameters are supplied
by the caller; a zero-token operation has no launch or transfer cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf, isfinite


@dataclass(frozen=True)
class Model:
    """Represent the runtime shape of a dense decoder-only transformer.

    Attributes:
        parameters: Unique runtime weight elements, including the LM head.
        layers: Layers containing KV.
        query_heads: Query heads per layer.
        kv_heads: KV heads per layer.
        head_dim: Elements per head.
        element_bytes: Bytes per weight or KV element.
    """

    parameters: int
    layers: int
    query_heads: int
    kv_heads: int
    head_dim: int
    element_bytes: int = 2

    def __post_init__(self) -> None:
        """Reject nonpositive model dimensions."""
        if min(self.parameters, self.layers, self.query_heads, self.kv_heads, self.head_dim, self.element_bytes) <= 0:
            raise ValueError("model dimensions must be positive")

    @property
    def weight_bytes(self) -> int:
        """Return the bytes of weights read per iteration."""
        return self.parameters * self.element_bytes

    @property
    def kv_bytes_per_token(self) -> int:
        """Return the bytes of keys and values for one token."""
        return 2 * self.layers * self.kv_heads * self.head_dim * self.element_bytes

    @property
    def attention_flops_per_pair(self) -> int:
        """Return the attention FLOPs for one query-key pair."""
        return 4 * self.layers * self.query_heads * self.head_dim


@dataclass(frozen=True)
class Parameters:
    """Represent one serving point with positive rates and a finite context.

    Attributes:
        model: Runtime shape.
        peak_flops_per_s: Peak dense BF16 FLOP/s of one GPU.
        memory_bytes_per_s: GPU memory bandwidth.
        link_bytes_per_s: Per-direction link bandwidth; infinity models a free link.
        eta_p: P's fraction of peak compute throughput, in (0, 1].
        eta_d: D's fraction of peak compute throughput, in (0, 1].
        overhead_s: Fixed engine iteration cost.
        round_trip_s: Extra offload proxy cost.
        transfer_overhead_s: Fixed cost of a nonempty transfer.
        transfer_slowdown: Fractional D slowdown during a transfer.
        queue_s: Mean P queueing delay per offload.
        budget_tokens: Iteration token budget.
        context_limit_tokens: Maximum supported context.
        block_tokens: Reusable P cache block size.
        recompute_threshold_tokens: Recompute handle coverage below this size.
        p_capacity_tokens: Cache capacity in P, in tokens.
    """

    model: Model
    peak_flops_per_s: float
    memory_bytes_per_s: float
    link_bytes_per_s: float
    eta_p: float = 1.0
    eta_d: float = 1.0
    overhead_s: float = 0.003
    round_trip_s: float = 0.0075
    transfer_overhead_s: float = 0.0
    transfer_slowdown: float = 0.0
    queue_s: float = 0.0
    budget_tokens: int = 2048
    context_limit_tokens: int = 40960
    block_tokens: int = 16
    recompute_threshold_tokens: int = 64
    p_capacity_tokens: int = 350_000

    def __post_init__(self) -> None:
        """Reject hardware and serving parameters outside their valid ranges."""
        rates = (self.peak_flops_per_s, self.memory_bytes_per_s)
        if any(not isfinite(rate) or rate <= 0 for rate in rates) or not self.link_bytes_per_s > 0:
            raise ValueError("hardware rates must be positive; only the link may be infinite")
        if not (0 < self.eta_p <= 1 and 0 < self.eta_d <= 1):
            raise ValueError("compute efficiencies must be in (0, 1]")
        times = (self.overhead_s, self.round_trip_s, self.transfer_overhead_s, self.queue_s)
        if any(not isfinite(value) or value < 0 for value in times) or not 0 <= self.transfer_slowdown <= 1:
            raise ValueError("times must be finite and nonnegative; transfer slowdown must be in [0, 1]")
        if min(self.budget_tokens, self.context_limit_tokens, self.block_tokens) <= 0:
            raise ValueError("token budget, context limit and block size must be positive")
        if min(self.recompute_threshold_tokens, self.p_capacity_tokens) < 0:
            raise ValueError("threshold and cache capacity must be nonnegative")


@dataclass(frozen=True)
class Resume:
    """Represent the size and load of one resume; the cost model checks the serving limits.

    Attributes:
        append_tokens: New tokens after the tool return.
        prefix_tokens: Session context before the append.
        victims: Decodes on D, excluding the resuming session.
        victim_context_tokens: Mean context of those decodes.
    """

    append_tokens: int
    prefix_tokens: int
    victims: int
    victim_context_tokens: float

    def __post_init__(self) -> None:
        """Reject negative dimensions and nonfinite victim context."""
        if min(self.append_tokens, self.prefix_tokens, self.victims) < 0:
            raise ValueError("token counts and victims must be nonnegative")
        if not isfinite(self.victim_context_tokens) or self.victim_context_tokens < 0:
            raise ValueError("victim context must be finite and nonnegative")


@dataclass(frozen=True)
class Cost:
    """Represent the two additive parts of the completion-time objective.

    Attributes:
        resume_s: TTFT after tool return.
        victim_s: Total delay across the other decodes.
    """

    resume_s: float
    victim_s: float

    @property
    def total_s(self) -> float:
        """Return section 2.6's completion-time cost."""
        return self.resume_s + self.victim_s


@dataclass(frozen=True)
class PrefixWork:
    """Represent the serial transfer and recompute needed to refresh P.

    Attributes:
        pulled_tokens: Handle-covered tokens actually transferred.
        transfer_s: D-to-P transfer duration.
        recompute_s: P recompute duration.
    """

    pulled_tokens: int
    transfer_s: float
    recompute_s: float

    @property
    def total_s(self) -> float:
        """Return the elapsed refresh time on the critical path."""
        return self.transfer_s + self.recompute_s


def _validate_resume(p: Parameters, r: Resume) -> None:
    if r.victims >= p.budget_tokens or max(r.prefix_tokens + r.append_tokens, r.victim_context_tokens) > (
        p.context_limit_tokens
    ):
        raise ValueError("resume exceeds the context limit or leaves no room in the prefill budget")


def _iteration(p: Parameters, n: int, x: int, b: int, mean_x: float, eta: float) -> float:
    # 01_math_model.md section 2.1: Keep the resuming session in the memory term even at n = 0.
    m = p.model
    compute = (2 * m.parameters * (n + b) + m.attention_flops_per_pair * n * (x + n / 2)) / (eta * p.peak_flops_per_s)
    memory = (m.weight_bytes + m.kv_bytes_per_token * (b * mean_x + x + n)) / p.memory_bytes_per_s
    return p.overhead_s + max(compute, memory)


def iteration_s(p: Parameters, r: Resume, *, on_prefill: bool = False) -> float:
    """Return one iteration's roofline, rejecting work outside the iteration budget.

    Use a resume with zero victims for a pure P iteration. Zero append tokens
    on D give the decode baseline at the original session prefix.
    """
    _validate_resume(p, r)
    if (on_prefill and r.victims) or r.append_tokens + r.victims > p.budget_tokens:
        raise ValueError("iteration exceeds its budget or schedules decode victims on P")
    eta = p.eta_p if on_prefill else p.eta_d
    return _iteration(p, r.append_tokens, r.prefix_tokens, r.victims, r.victim_context_tokens, eta)


def decode_s(p: Parameters, r: Resume) -> float:
    """Return the baseline decode time at the resume's original prefix."""
    _validate_resume(p, r)
    return _iteration(p, 0, r.prefix_tokens, r.victims, r.victim_context_tokens, p.eta_d)


def free_tokens(p: Parameters, r: Resume) -> float:
    """Estimate the prefill tokens absorbed before D becomes compute-bound."""
    # 01_math_model.md section 2.1: Linearize the compute term at the original prefix.
    headroom = p.eta_d * p.peak_flops_per_s * (decode_s(p, r) - p.overhead_s) - 2 * p.model.parameters * r.victims
    return max(0.0, headroom / (2 * p.model.parameters + p.model.attention_flops_per_pair * r.prefix_tokens))


def _chunks(p: Parameters, n: int, x: int, b: int, mean_x: float, eta: float) -> list[float]:
    budget = p.budget_tokens - b
    return [_iteration(p, min(n - offset, budget), x + offset, b, mean_x, eta) for offset in range(0, n, budget)]


def inline_cost(p: Parameters, r: Resume) -> Cost:
    """Return inline TTFT and the summed incremental delay to the victims."""
    # 01_math_model.md section 2.2: Hold the D baseline fixed across chunks.
    baseline = decode_s(p, r)
    chunks = _chunks(p, r.append_tokens, r.prefix_tokens, r.victims, r.victim_context_tokens, p.eta_d)
    return Cost(sum(chunks) if chunks else baseline, r.victims * sum(t - baseline for t in chunks))


def decode_slowdown(p: Parameters, r: Resume) -> float:
    """Return the mean inline chunk slowdown relative to the decode baseline."""
    baseline = decode_s(p, r)
    chunks = _chunks(p, r.append_tokens, r.prefix_tokens, r.victims, r.victim_context_tokens, p.eta_d)
    return sum(chunks) / (len(chunks) * baseline) if chunks else 1.0


def transfer_s(p: Parameters, tokens: int) -> float:
    """Return transfer duration for a nonnegative token count."""
    if tokens < 0:
        raise ValueError("transfer tokens must be nonnegative")
    return p.transfer_overhead_s + p.model.kv_bytes_per_token * tokens / p.link_bytes_per_s if tokens else 0.0


def prefill_s(p: Parameters, tokens: int, prefix_tokens: int) -> float:
    """Return chunked prefill time on P for a valid context extension."""
    _validate_resume(p, Resume(tokens, prefix_tokens, 0, 0))
    return sum(_chunks(p, tokens, prefix_tokens, 0, 0, p.eta_p))


def recompute_fit(p: Parameters) -> tuple[float, float]:
    """Return the intercept and context slope of P's per-token roofline fit."""
    # 01_math_model.md section 2.3: Amortize launch overhead over a full P chunk.
    compute = p.eta_p * p.peak_flops_per_s
    return 2 * p.model.parameters / compute + p.overhead_s / p.budget_tokens, p.model.attention_flops_per_pair / compute


def prefix_work(
    p: Parameters, prefix_tokens: int, handle_tokens: int, recompute_tokens: int, *, force_recompute: bool = False
) -> PrefixWork:
    """Price the missing suffix of a prefix, moving subthreshold pulls into recompute.

    The nonnegative missing parts must sum to at most the prefix length. Pull
    coverage precedes the recomputed suffix. ``force_recompute`` models a warm-up
    that does not read the handle.
    """
    # 01_math_model.md section 2.3: Recompute the suffix at its actual context position.
    if min(handle_tokens, recompute_tokens) < 0 or handle_tokens + recompute_tokens > prefix_tokens:
        raise ValueError("missing tokens must be nonnegative and fit inside the prefix")
    pulled = handle_tokens if not force_recompute and handle_tokens >= p.recompute_threshold_tokens else 0
    recomputed = recompute_tokens + handle_tokens - pulled
    return PrefixWork(pulled, transfer_s(p, pulled), prefill_s(p, recomputed, prefix_tokens - recomputed))


def offload_cost(p: Parameters, r: Resume, exposed_s: float = 0.0, *, prefix_transfer_s: float = 0.0) -> Cost:
    """Return offload cost with nonnegative exposed prefix time and transfer duration.

    Prefix transfers affect victims even if they finished during the tool wait.
    A recompute or a fully free prefix does not pay that transfer externality.
    """
    # 01_math_model.md section 2.4: Charge D's first step and both actual transfers.
    if any(not isfinite(t) or t < 0 for t in (exposed_s, prefix_transfer_s)):
        raise ValueError("exposure and prefix transfer must be finite and nonnegative")
    baseline = decode_s(p, r)
    xfer = transfer_s(p, r.append_tokens)
    ttft = p.round_trip_s + p.queue_s + exposed_s + prefill_s(p, r.append_tokens, r.prefix_tokens) + xfer + baseline
    return Cost(ttft, r.victims * p.transfer_slowdown * (prefix_transfer_s + xfer))


def staging_exposure_s(work: PrefixWork, wait_s: float, prediction_s: float = 0.0) -> float:
    """Return the nonnegative part of warm-up time exposed after tool return."""
    if any(not isfinite(t) or t < 0 for t in (wait_s, prediction_s)):
        raise ValueError("wait and prediction time must be finite and nonnegative")
    return max(0.0, prediction_s + work.total_s - wait_s) if work.total_s else 0.0


def staging_gain_s(
    p: Parameters, r: Resume, reactive: PrefixWork, stage: PrefixWork, wait_s: float, prediction_s: float = 0.0
) -> float:
    """Return the benefit of staged offload over the cheaper reactive route."""
    # 01_math_model.md section 7.2: A reactive turn may prefer to stay inline.
    return (
        min(
            inline_cost(p, r).total_s,
            offload_cost(p, r, reactive.total_s, prefix_transfer_s=reactive.transfer_s).total_s,
        )
        - offload_cost(
            p, r, staging_exposure_s(stage, wait_s, prediction_s), prefix_transfer_s=stage.transfer_s
        ).total_s
    )


def waste_coefficients(
    victims: int, transfer_slowdown: float, link_utilization: float, utilization: float, service_cv: float
) -> tuple[float, float]:
    """Return stage waste per second of transfer and recompute at stable utilization."""
    # 01_math_model.md section 2.5: The recompute coefficient is the M/G/1 queue sensitivity.
    if (
        victims < 0
        or not 0 <= transfer_slowdown <= 1
        or not 0 <= link_utilization <= 1
        or not 0 <= utilization < 1
        or not isfinite(service_cv)
        or service_cv < 0
    ):
        raise ValueError("invalid load, slowdown or service variation")
    return victims * transfer_slowdown + link_utilization, utilization * (1 + service_cv**2) / (
        2 * (1 - utilization) ** 2
    )


def staging_waste_s(
    work: PrefixWork,
    transfer_weight: float,
    recompute_weight: float,
    eviction_probability: float = 0.0,
    evicted_prefix_s: float = 0.0,
) -> float:
    """Return work's priced externalities plus the expected cost of an eviction."""
    if (
        any(not isfinite(v) or v < 0 for v in (transfer_weight, recompute_weight, evicted_prefix_s))
        or not 0 <= eviction_probability <= 1
    ):
        raise ValueError("invalid staging waste coefficients or eviction risk")
    return (
        transfer_weight * work.transfer_s
        + recompute_weight * work.recompute_s
        + eviction_probability * evicted_prefix_s
    )


def queue_delay_s(arrival_per_s: float, mean_service_s: float, mean_service_squared_s2: float) -> float:
    """Return M/G/1 mean queue delay, or infinity if the queue is unstable."""
    # 01_math_model.md section 2.6: Use service moments, not the variance alone.
    if (
        any(not isfinite(v) or v < 0 for v in (arrival_per_s, mean_service_s, mean_service_squared_s2))
        or mean_service_squared_s2 < mean_service_s**2
    ):
        raise ValueError("invalid arrival rate or service moments")
    utilization = arrival_per_s * mean_service_s
    return arrival_per_s * mean_service_squared_s2 / (2 * (1 - utilization)) if utilization < 1 else inf


def offload_advantages(p: Parameters, prefix_tokens: int, victims: int, victim_context_tokens: float) -> list[float]:
    """Return exact inline minus ready-offload cost for each legal positive append.

    Index zero is the one-token append. Only the current partial chunk changes
    between adjacent append sizes; previous full chunks are charged once.
    """
    # 01_math_model.md section 7.1: Evaluate both chunked curves without assuming a monotone difference.
    baseline = decode_s(p, Resume(0, prefix_tokens, victims, victim_context_tokens))
    d_budget, p_budget = p.budget_tokens - victims, p.budget_tokens
    d_full = p_full = 0.0
    d_offset = p_offset = d_count = 0
    fixed_off = p.round_trip_s + p.queue_s + baseline
    advantages = []
    for append in range(1, p.context_limit_tokens - prefix_tokens + 1):
        d_chunk = _iteration(p, append - d_offset, prefix_tokens + d_offset, victims, victim_context_tokens, p.eta_d)
        p_chunk = _iteration(p, append - p_offset, prefix_tokens + p_offset, 0, 0, p.eta_p)
        inline = (1 + victims) * (d_full + d_chunk) - victims * (d_count + 1) * baseline
        offload = fixed_off + p_full + p_chunk + (1 + victims * p.transfer_slowdown) * transfer_s(p, append)
        advantages.append(inline - offload)
        if append - d_offset == d_budget:
            d_full += d_chunk
            d_offset = append
            d_count += 1
        if append - p_offset == p_budget:
            p_full += p_chunk
            p_offset = append
    return advantages
