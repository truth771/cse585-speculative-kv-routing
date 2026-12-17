"""Own the per-resume cost equations for disaggregated serving.

All times are in seconds, sizes in tokens or bytes, and hardware rates in SI
units. The functions perform no I/O. Model shapes and parameters are supplied
by the caller. A zero-token prefill or transfer costs nothing, but a decode
iteration still has a baseline cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf, isclose, isfinite
from numbers import Real


def _require_counts(minimum: int, **counts: int) -> None:
    """Reject invalid require counts.

    Args:
        minimum: Minimum as a number.
        **counts: Extra keyword arguments accepted by this function.

    Raises:
        ValueError: Must be an integer >=.
    """
    for name, count in counts.items():
        if not isinstance(count, int) or isinstance(count, bool) or count < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")


def _is_real_number(value: object, *, allow_positive_infinity: bool = False) -> bool:
    """Return whether this is real number.

    Args:
        value: Value used by this function.
        allow_positive_infinity: Whether allow positive infinity is enabled.

    Returns:
        The is real number.
    """
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    try:
        return isfinite(value) or (allow_positive_infinity and value == inf)
    except OverflowError:
        return False


def is_nonnegative_seconds(value: float) -> bool:
    """Check that a duration or objective cost is finite and nonnegative.

    Args:
        value: Candidate value in seconds.

    Returns:
        Whether the value is a real number in the valid range, excluding booleans.
    """
    return _is_real_number(value) and value >= 0


@dataclass(frozen=True)
class Model:
    """Represent a dense decoder-only transformer with positive integer dimensions.

    Attributes:
        parameters: Unique runtime weight elements, including the LM head.
        layers: Layers containing KV.
        query_heads: Query heads per layer.
        kv_heads: KV heads per layer; must divide the number of query heads.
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
        """Validate the positive integer dimensions and attention head grouping.

        Raises:
            ValueError: Query_heads must be a multiple of kv_heads.
        """
        _require_counts(
            1,
            parameters=self.parameters,
            layers=self.layers,
            query_heads=self.query_heads,
            kv_heads=self.kv_heads,
            head_dim=self.head_dim,
            element_bytes=self.element_bytes,
        )

        if self.query_heads % self.kv_heads:
            raise ValueError("query_heads must be a multiple of kv_heads")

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
    """Represent one serving point with positive rates and integer token limits.

    Attributes:
        model: Runtime shape.
        peak_flops_per_s: Peak dense BF16 FLOP/s of one GPU.
        memory_bytes_per_s: GPU memory bandwidth.
        link_bytes_per_s: Per-direction link bandwidth; positive infinity removes
            the per-byte cost but leaves transfer overhead in place.
        eta_p: P's fraction of peak compute throughput, in (0, 1].
        eta_d: D's fraction of peak compute throughput, in (0, 1].
        overhead_s: Finite nonnegative engine iteration overhead in seconds.
        round_trip_s: Finite nonnegative extra offload proxy time in seconds.
        transfer_overhead_s: Finite nonnegative overhead in seconds for a nonempty transfer.
        transfer_slowdown: Fractional D slowdown during a transfer, in [0, 1].
        queue_s: Finite nonnegative mean P queueing delay per offload in seconds.
        budget_tokens: Positive iteration token budget.
        context_limit_tokens: Positive maximum context in tokens.
        block_tokens: Positive reusable P cache block size in tokens.
        recompute_threshold_tokens: Nonnegative transfer cutoff in tokens; smaller pulls are recomputed.
        p_capacity_tokens: Nonnegative cache capacity in P in tokens.
    """

    model: Model
    peak_flops_per_s: float
    memory_bytes_per_s: float
    link_bytes_per_s: float

    overhead_s: float
    round_trip_s: float

    budget_tokens: int
    context_limit_tokens: int
    block_tokens: int
    recompute_threshold_tokens: int
    p_capacity_tokens: int

    eta_p: float = 1.0
    eta_d: float = 1.0
    transfer_overhead_s: float = 0.0
    transfer_slowdown: float = 0.0
    queue_s: float = 0.0

    def __post_init__(self) -> None:
        """Validate rates, durations, fractions and token limits.

        Raises:
            ValueError: Model must be a Model.
        """
        if not isinstance(self.model, Model):
            raise ValueError("model must be a Model")

        for name in ("peak_flops_per_s", "memory_bytes_per_s", "link_bytes_per_s"):
            rate = getattr(self, name)
            if not _is_real_number(rate, allow_positive_infinity=name == "link_bytes_per_s") or rate <= 0:
                raise ValueError(f"{name} must be positive; only link_bytes_per_s may be infinite")

        for name in ("eta_p", "eta_d"):
            efficiency = getattr(self, name)
            if not _is_real_number(efficiency) or not 0 < efficiency <= 1:
                raise ValueError(f"{name} must be in (0, 1]")

        if not _is_real_number(self.transfer_slowdown) or not 0 <= self.transfer_slowdown <= 1:
            raise ValueError("transfer_slowdown must be in [0, 1]")

        for name in ("overhead_s", "round_trip_s", "transfer_overhead_s", "queue_s"):
            duration = getattr(self, name)
            if not _is_real_number(duration) or duration < 0:
                raise ValueError(f"{name} must be finite and nonnegative")

        _require_counts(
            1,
            budget_tokens=self.budget_tokens,
            context_limit_tokens=self.context_limit_tokens,
            block_tokens=self.block_tokens,
        )

        _require_counts(
            0, recompute_threshold_tokens=self.recompute_threshold_tokens, p_capacity_tokens=self.p_capacity_tokens
        )


@dataclass(frozen=True)
class Resume:
    """Represent one resume with nonnegative counts and finite mean victim context.

    Pricing functions check serving limits against the supplied parameters.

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
        """Validate counts and mean victim context before checking serving limits.

        Raises:
            ValueError: Victim context must be finite and nonnegative.
        """
        _require_counts(0, append_tokens=self.append_tokens, prefix_tokens=self.prefix_tokens, victims=self.victims)
        if not _is_real_number(self.victim_context_tokens) or self.victim_context_tokens < 0:
            raise ValueError("victim context must be finite and nonnegative")


@dataclass(frozen=True)
class Cost:
    """Represent the two finite additive parts of the completion-time objective.

    Attributes:
        resume_s: TTFT after tool return.
        victim_s: Total delay across the other decodes.
    """

    resume_s: float
    victim_s: float

    def __post_init__(self) -> None:
        """Validate the two objective components in seconds.

        Raises:
            ValueError: Cost components must be finite real numbers.
        """
        if not all(_is_real_number(value) for value in (self.resume_s, self.victim_s)):
            raise ValueError("cost components must be finite real numbers")

    @property
    def total_s(self) -> float:
        """Return resume latency plus total victim delay, in seconds."""
        return self.resume_s + self.victim_s


@dataclass(frozen=True)
class PrefixWork:
    """Represent serial work to refresh P with finite nonnegative durations.

    Attributes:
        pulled_tokens: Handle-covered tokens actually transferred.
        transfer_s: D-to-P transfer duration in seconds.
        recompute_s: P recompute duration in seconds.
    """

    pulled_tokens: int
    transfer_s: float
    recompute_s: float

    def __post_init__(self) -> None:
        """Validate prefix work before it can enter the staging calculations.

        Raises:
            ValueError: Prefix work durations must be finite and nonnegative.
        """
        _require_counts(0, pulled_tokens=self.pulled_tokens)
        if any(not _is_real_number(value) or value < 0 for value in (self.transfer_s, self.recompute_s)):
            raise ValueError("prefix work durations must be finite and nonnegative")

    @property
    def total_s(self) -> float:
        """Return the elapsed refresh time on the critical path."""
        return self.transfer_s + self.recompute_s


def _validate_context(p: Parameters, context_tokens: float) -> None:
    """Reject invalid validate context.

    Args:
        p: P whose context limit tokens is read.
        context_tokens: Context tokens as a number.

    Raises:
        ValueError: Context exceeds the serving limit.
    """
    if context_tokens > p.context_limit_tokens:
        raise ValueError("context exceeds the serving limit")


def max_append_tokens(p: Parameters, prefix_tokens: int) -> int:
    """Return the largest append that leaves one slot for the first output token.

    Args:
        p: Serving point that sets the context limit.
        prefix_tokens: Nonnegative integer prefix length in tokens.

    Returns:
        Maximum append length in tokens, or -1 if a full-context prefix
        leaves no room even for the first output token.

    """
    _require_counts(0, prefix_tokens=prefix_tokens)
    _validate_context(p, prefix_tokens)
    return p.context_limit_tokens - prefix_tokens - 1


def _validate_work_context(p: Parameters, r: Resume) -> None:
    """Validate the work context.

    Args:
        p: P passed to validate context.
        r: R whose prefix tokens is read.
    """
    _validate_context(p, max(r.prefix_tokens + r.append_tokens, r.victim_context_tokens))


def _validate_ttft_context(p: Parameters, r: Resume) -> None:
    """Reject invalid validate ttft context.

    Args:
        p: P passed to max append tokens.
        r: R whose append tokens is read.

    Raises:
        ValueError: Resume context must leave room for the first output token.
    """
    if r.append_tokens > max_append_tokens(p, r.prefix_tokens):
        raise ValueError("resume context must leave room for the first output token")
    _validate_context(p, r.victim_context_tokens)


def _require_prefill_room(p: Parameters, victims: int) -> None:
    """Reject invalid require prefill room.

    Args:
        p: P whose budget tokens is read.
        victims: Victims as a number.

    Raises:
        ValueError: Decode victims leave no room in the inline prefill budget.
    """
    if victims == p.budget_tokens:
        raise ValueError("decode victims leave no room in the inline prefill budget")


def _iteration(p: Parameters, n: int, x: int, b: int, mean_x: float, eta: float) -> float:
    """Compute the iteration.

    Args:
        p: P whose model is read.
        n: Number of.
        x: X as a number.
        b: B as a number.
        mean_x: Mean x as a number.
        eta: Eta as a number.

    Returns:
        The sum.
    """
    m = p.model
    compute = (2 * m.parameters * (n + b) + m.attention_flops_per_pair * n * (x + n / 2)) / (eta * p.peak_flops_per_s)

    # The decode baseline still reads the resuming session's KV cache.
    memory = (m.weight_bytes + m.kv_bytes_per_token * (b * mean_x + x + n)) / p.memory_bytes_per_s

    return p.overhead_s + max(compute, memory)


def iteration_s(p: Parameters, r: Resume, *, on_prefill: bool = False) -> float:
    """Return the roofline time for one iteration.

    Args:
        p: Serving point that sets the context and iteration limits.
        r: Work for this iteration; append tokens and victims share the budget.
            No output slot is reserved when pricing an isolated iteration.
        on_prefill: Use P throughput. A P iteration cannot have decode victims.

    Returns:
        Iteration time in seconds. Zero append tokens still incur a baseline
        on either engine; use ``prefill_s`` to price an empty prefill as zero.

    Raises:
        ValueError: If the context or budget is exceeded, or P has decode victims.
    """
    _validate_work_context(p, r)
    if (on_prefill and r.victims) or r.append_tokens + r.victims > p.budget_tokens:
        raise ValueError("iteration exceeds its budget or schedules decode victims on P")
    eta = p.eta_p if on_prefill else p.eta_d
    return _iteration(p, r.append_tokens, r.prefix_tokens, r.victims, r.victim_context_tokens, eta)


def _decode_baseline_s(p: Parameters, r: Resume) -> float:
    """Decode the baseline s.

    Args:
        p: P whose budget tokens is read.
        r: R whose victims is read.

    Returns:
        The iteration.

    Raises:
        ValueError: Decode victims exceed the iteration budget.
    """
    if r.victims > p.budget_tokens:
        raise ValueError("decode victims exceed the iteration budget")
    return _iteration(p, 0, r.prefix_tokens, r.victims, r.victim_context_tokens, p.eta_d)


def decode_s(p: Parameters, r: Resume) -> float:
    """Return the baseline decode time at the resume's original prefix.

    Args:
        p: Serving point that sets the context and iteration limits.
        r: Resume whose prefix and victims set the baseline. Its full context
            extension must fit, but the append does not consume decode budget.
            This baseline does not reserve an output slot.

    Returns:
        Baseline iteration time in seconds.

    """
    _validate_work_context(p, r)
    return _decode_baseline_s(p, r)


def free_tokens(p: Parameters, r: Resume) -> float:
    """Estimate the roofline crossover before D becomes compute-bound.

    Args:
        p: Serving point.
        r: Resume whose prefix and victims set the decode baseline.

    Returns:
        Nonnegative estimate in tokens, not capped by the remaining iteration budget.

    """
    # Linearize attention compute at the original prefix.
    headroom = p.eta_d * p.peak_flops_per_s * (decode_s(p, r) - p.overhead_s) - 2 * p.model.parameters * r.victims
    return max(0.0, headroom / (2 * p.model.parameters + p.model.attention_flops_per_pair * r.prefix_tokens))


def _chunks(p: Parameters, n: int, x: int, b: int, mean_x: float, eta: float) -> list[float]:
    """Compute the chunks.

    Args:
        p: P whose budget tokens is read.
        n: Number of.
        x: X as a number.
        b: B passed to iteration.
        mean_x: Mean x passed to iteration.
        eta: Eta passed to iteration.

    Returns:
        The chunks.
    """
    budget = p.budget_tokens - b
    return [_iteration(p, min(n - offset, budget), x + offset, b, mean_x, eta) for offset in range(0, n, budget)]


def _inline_chunks(p: Parameters, r: Resume) -> list[float]:
    """Compute the inline chunks.

    Args:
        p: P whose eta d is read.
        r: R whose append tokens is read.

    Returns:
        The chunks.
    """
    if not r.append_tokens:
        return []
    _require_prefill_room(p, r.victims)
    return _chunks(p, r.append_tokens, r.prefix_tokens, r.victims, r.victim_context_tokens, p.eta_d)


def inline_cost(p: Parameters, r: Resume) -> Cost:
    """Return inline TTFT and the summed incremental delay to the victims.

    Args:
        p: Serving point.
        r: Resume whose append runs on D alongside the victims and leaves an
            output slot.

    Returns:
        TTFT and total victim delay in seconds. With no append, TTFT is
        the decode baseline and there is no victim delay.

    """
    # Use one decode baseline so the growing prefix counts toward victim delay.
    _validate_ttft_context(p, r)
    baseline = _decode_baseline_s(p, r)
    chunks = _inline_chunks(p, r)
    return Cost(sum(chunks) if chunks else baseline, r.victims * sum(t - baseline for t in chunks))


def decode_slowdown(p: Parameters, r: Resume) -> float:
    """Return the mean inline chunk slowdown relative to the decode baseline.

    Args:
        p: Serving point.
        r: Work whose append runs on D alongside the victims. No output slot
            is needed for this prefill slowdown.

    Returns:
        Dimensionless slowdown, or 1.0 when there is no append.

    """
    baseline = decode_s(p, r)
    chunks = _inline_chunks(p, r)
    return sum(chunks) / (len(chunks) * baseline) if chunks else 1.0


def _transfer_s(p: Parameters, tokens: int) -> float:
    """Compute the transfer s.

    Args:
        p: P whose transfer overhead s is read.
        tokens: Tokens as a number.

    Returns:
        The sum when the guard holds, otherwise zero.
    """
    return p.transfer_overhead_s + p.model.kv_bytes_per_token * tokens / p.link_bytes_per_s if tokens else 0.0


def transfer_s(p: Parameters, tokens: int) -> float:
    """Return the duration of a KV transfer.

    Args:
        p: Serving point that sets bandwidth and transfer overhead.
        tokens: Nonnegative number of tokens to transfer.

    Returns:
        Transfer time in seconds, zero for an empty transfer.

    """
    _require_counts(0, tokens=tokens)
    return _transfer_s(p, tokens)


def _prefill_s(p: Parameters, tokens: int, prefix_tokens: int) -> float:
    """Compute the prefill s.

    Args:
        p: P whose eta p is read.
        tokens: Tokens passed to chunks.
        prefix_tokens: Prefix tokens passed to chunks.

    Returns:
        The prefill s.
    """
    return sum(_chunks(p, tokens, prefix_tokens, 0, 0, p.eta_p))


def prefill_s(p: Parameters, tokens: int, prefix_tokens: int) -> float:
    """Return chunked prefill time on P for a context extension.

    Args:
        p: Serving point that sets the context limit and chunk budget.
        tokens: Nonnegative number of new tokens.
        prefix_tokens: Nonnegative number of tokens already in context.

    Returns:
        Prefill time in seconds, zero for an empty append.

    """
    _require_counts(0, tokens=tokens, prefix_tokens=prefix_tokens)
    _validate_context(p, prefix_tokens + tokens)
    return _prefill_s(p, tokens, prefix_tokens)


def recompute_fit(p: Parameters) -> tuple[float, float]:
    """Return P's per-token recompute roofline fit.

    Args:
        p: Serving point that sets P throughput and the full chunk size.

    Returns:
        ``(intercept, slope)`` in seconds per new token and seconds per new
        token per context token, respectively.
    """
    # Amortize launch overhead over a full prefill chunk.
    compute = p.eta_p * p.peak_flops_per_s
    return 2 * p.model.parameters / compute + p.overhead_s / p.budget_tokens, p.model.attention_flops_per_pair / compute


def prefix_work(
    p: Parameters, prefix_tokens: int, handle_tokens: int, recompute_tokens: int, *, force_recompute: bool = False
) -> PrefixWork:
    """Price the missing suffix of a prefix, moving subthreshold pulls into recompute.

    Handle coverage precedes the recomputed suffix.

    Args:
        p: Serving point that sets the context limit and transfer cutoff.
        prefix_tokens: Total prefix length in tokens, within the serving context limit.
        handle_tokens: Nonnegative number of missing tokens covered by the handle.
        recompute_tokens: Nonnegative number of missing tokens not covered by the handle.
        force_recompute: Recompute all missing tokens without reading the handle.

    Returns:
        Actual pulled token count and the serial transfer and recompute durations in seconds.

    Raises:
        ValueError: If counts are not nonnegative integers, the missing parts
            do not fit the prefix, or the prefix exceeds the serving context limit.
    """
    # Start recomputation at the suffix's original position to price attention correctly.
    _require_counts(0, prefix_tokens=prefix_tokens, handle_tokens=handle_tokens, recompute_tokens=recompute_tokens)
    _validate_context(p, prefix_tokens)
    if handle_tokens + recompute_tokens > prefix_tokens:
        raise ValueError("missing tokens must fit inside the prefix")

    pulled = handle_tokens if not force_recompute and handle_tokens >= p.recompute_threshold_tokens else 0
    recomputed = recompute_tokens + handle_tokens - pulled
    return PrefixWork(pulled, _transfer_s(p, pulled), _prefill_s(p, recomputed, prefix_tokens - recomputed))


def offload_cost(
    p: Parameters,
    r: Resume,
    exposed_s: float = 0.0,
    *,
    prefix_transfer_s: float = 0.0,
    prefill_tail_tokens: int = 0,
) -> Cost:
    """Return offload TTFT and the summed transfer delay to the victims.

    Prefix transfers affect victims even if they finished during the tool wait.

    Args:
        p: Serving point.
        r: Resume whose append runs on P. Both context and D's iteration
            budget must leave a slot for the first output token.
        exposed_s: Finite nonnegative prefix refresh time on the critical path, in seconds.
        prefix_transfer_s: Finite nonnegative total duration of the prefix transfer, in seconds.
        prefill_tail_tokens: Number of trailing prefix tokens recomputed with the append on P.
            Only the append is transferred back to D. Prefill costs at least as much
            as with a fully cached prefix.

    Returns:
        TTFT and total victim delay in seconds.

    Raises:
        ValueError: If context or D's budget has no first-token slot, either
            duration is not a finite nonnegative real number, or the tail is
            not a nonnegative integer within the prefix.
    """
    if not (is_nonnegative_seconds(exposed_s) and is_nonnegative_seconds(prefix_transfer_s)):
        raise ValueError("exposure and prefix transfer must be finite and nonnegative")
    _require_counts(0, prefill_tail_tokens=prefill_tail_tokens)
    if prefill_tail_tokens > r.prefix_tokens:
        raise ValueError("prefill_tail_tokens must fit inside the prefix")

    _validate_ttft_context(p, r)
    if r.victims >= p.budget_tokens:
        raise ValueError("D iteration budget must leave room for the first output token")
    baseline_s = _decode_baseline_s(p, r)
    append_transfer_s = _transfer_s(p, r.append_tokens)
    prefill_time_s = _prefill_s(p, r.append_tokens, r.prefix_tokens)

    if prefill_tail_tokens:
        # Rechunking can shift attention work into a memory-bound iteration.
        # A cache miss must not receive that saving over the fully cached baseline.

        with_tail_s = _prefill_s(p, r.append_tokens + prefill_tail_tokens, r.prefix_tokens - prefill_tail_tokens)
        prefill_time_s = max(prefill_time_s, with_tail_s)

    ttft_s = p.round_trip_s + p.queue_s + exposed_s + prefill_time_s + append_transfer_s + baseline_s
    victim_delay_s = r.victims * p.transfer_slowdown * (prefix_transfer_s + append_transfer_s)
    return Cost(ttft_s, victim_delay_s)


def staging_exposure_s(work: PrefixWork, wait_s: float, prediction_s: float = 0.0) -> float:
    """Return how much warm-up remains exposed after tool return.

    Args:
        work: Prefix transfer and recompute for the warm-up.
        wait_s: Finite nonnegative tool wait in seconds.
        prediction_s: Finite nonnegative delay before the warm-up can start, in seconds.

    Returns:
        Nonnegative exposed time in seconds, zero when there is no prefix work.

    Raises:
        ValueError: If the wait or prediction delay is negative or nonfinite.
    """
    # With no staging work, prediction cannot delay the resume.
    if not (is_nonnegative_seconds(wait_s) and is_nonnegative_seconds(prediction_s)):
        raise ValueError("wait and prediction time must be finite and nonnegative")
    return max(0.0, prediction_s + work.total_s - wait_s) if work.total_s else 0.0


def waste_coefficients(
    victims: int, transfer_slowdown: float, link_utilization: float, utilization: float, service_cv: float
) -> tuple[float, float]:
    """Return the transfer and recompute waste coefficients.

    Args:
        victims: Nonnegative count of other D decodes.
        transfer_slowdown: Fractional D slowdown during a transfer, in [0, 1].
        link_utilization: Fraction of link service in use, in [0, 1].
        utilization: Fraction of P service in use, in [0, 1).
        service_cv: Finite nonnegative coefficient of variation of P service times.

    Returns:
        ``(transfer_weight, recompute_weight)``, each in seconds of objective
        cost per second of the corresponding staging work.

    Raises:
        ValueError: If a count or coefficient is outside its stated range.
    """
    # The recompute coefficient is the M/G/1 queue sensitivity to added work.
    _require_counts(0, victims=victims)

    if (
        not (_is_real_number(transfer_slowdown) and 0 <= transfer_slowdown <= 1)
        or not (_is_real_number(link_utilization) and 0 <= link_utilization <= 1)
        or not (_is_real_number(utilization) and 0 <= utilization < 1)
        or not (_is_real_number(service_cv) and service_cv >= 0)
    ):
        raise ValueError("invalid load, slowdown or service variation")

    return victims * transfer_slowdown + link_utilization, utilization * (1 + service_cv**2) / (
        2 * (1 - utilization) ** 2
    )


def staging_waste_s(work: PrefixWork, transfer_weight: float, recompute_weight: float) -> float:
    """Return the priced transfer and recompute costs of unused staging.

    Args:
        work: Transfer and recompute spent on an unnecessary warm-up.
        transfer_weight: Finite nonnegative objective seconds per transfer second.
        recompute_weight: Finite nonnegative objective seconds per recompute second.

    Returns:
        Expected waste in seconds of completion-time cost.

    Raises:
        ValueError: If a weight is outside its stated range.
    """
    if any(not _is_real_number(weight) or weight < 0 for weight in (transfer_weight, recompute_weight)):
        raise ValueError("invalid staging waste coefficients")
    return transfer_weight * work.transfer_s + recompute_weight * work.recompute_s


def queue_delay_s(arrival_per_s: float, mean_service_s: float, mean_service_squared_s2: float) -> float:
    """Return the M/G/1 mean delay spent waiting for service.

    Args:
        arrival_per_s: Finite nonnegative arrival rate per second.
        mean_service_s: Finite nonnegative mean service duration in seconds.
        mean_service_squared_s2: Finite nonnegative second raw moment in
            seconds squared, at least the squared mean up to roundoff and
            zero if the mean is zero.

    Returns:
        Mean waiting time in seconds, or infinity if utilization is at least one.

    Raises:
        ValueError: If a rate or moment is outside its stated range.
    """
    if any(
        not _is_real_number(value) or value < 0 for value in (arrival_per_s, mean_service_s, mean_service_squared_s2)
    ):
        raise ValueError("arrival rate and service moments must be finite and nonnegative")
    if mean_service_s == 0 and mean_service_squared_s2 != 0:
        raise ValueError("zero mean service requires a zero second moment")

    squared_mean_s2 = mean_service_s * mean_service_s
    if mean_service_squared_s2 < squared_mean_s2 and not isclose(
        mean_service_squared_s2, squared_mean_s2, rel_tol=1e-15
    ):
        raise ValueError("invalid arrival rate or service moments")

    utilization = arrival_per_s * mean_service_s
    return arrival_per_s * mean_service_squared_s2 / (2 * (1 - utilization)) if utilization < 1 else inf


def offload_advantages(p: Parameters, prefix_tokens: int, victims: int, victim_context_tokens: float) -> list[float]:
    """Return exact inline minus ready-offload cost for each legal positive append.

    Only the current partial chunk changes between adjacent append sizes;
    previous full chunks are charged once.

    Args:
        p: Serving point.
        prefix_tokens: Nonnegative prefix length in tokens, within the context limit.
        victims: Nonnegative count of other D decodes.
        victim_context_tokens: Finite nonnegative mean context of the victims in tokens,
            within the context limit.

    Returns:
        Completion-time differences in seconds, starting at an append of one token.
        Each append leaves one slot for the first output token. The list is
        empty if no positive append fits.

    """
    # P and D can start chunks at different lengths, making their cost difference nonmonotone.
    append_limit_tokens = max_append_tokens(p, prefix_tokens)
    baseline_s = decode_s(p, Resume(0, prefix_tokens, victims, victim_context_tokens))
    if append_limit_tokens < 1:
        return []

    _require_prefill_room(p, victims)
    d_budget_tokens, p_budget_tokens = p.budget_tokens - victims, p.budget_tokens

    d_full_s = p_full_s = 0.0
    d_offset_tokens = p_offset_tokens = d_count = 0
    fixed_offload_s = p.round_trip_s + p.queue_s + baseline_s

    advantages_s = []
    for append_tokens in range(1, append_limit_tokens + 1):
        d_chunk_tokens = append_tokens - d_offset_tokens
        p_chunk_tokens = append_tokens - p_offset_tokens
        d_chunk_s = _iteration(
            p, d_chunk_tokens, prefix_tokens + d_offset_tokens, victims, victim_context_tokens, p.eta_d
        )
        p_chunk_s = _iteration(p, p_chunk_tokens, prefix_tokens + p_offset_tokens, 0, 0, p.eta_p)

        inline_s = (1 + victims) * (d_full_s + d_chunk_s) - victims * (d_count + 1) * baseline_s
        transfer_s = _transfer_s(p, append_tokens)
        offload_s = fixed_offload_s + p_full_s + p_chunk_s + (1 + victims * p.transfer_slowdown) * transfer_s
        advantages_s.append(inline_s - offload_s)

        if d_chunk_tokens == d_budget_tokens:
            d_full_s += d_chunk_s
            d_offset_tokens = append_tokens
            d_count += 1
        if p_chunk_tokens == p_budget_tokens:
            p_full_s += p_chunk_s
            p_offset_tokens = append_tokens

    return advantages_s
