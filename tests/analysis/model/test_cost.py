"""Verify serving costs, worked projections, and limit cases."""

from __future__ import annotations

from dataclasses import replace
from math import inf, nan

import pytest

from analysis.model import cost, spec


@pytest.fixture(scope="module")
def p() -> cost.Parameters:
    return spec.comparison_points(spec.spec_parameters())["Qwen3-1.7B / A40"]


def _at_spec_context(append_tokens: int, victims: int) -> cost.Resume:
    return cost.Resume(append_tokens, spec.X_EVAL_TOKENS, victims, spec.X_EVAL_TOKENS)


@pytest.mark.parametrize(("victims", "expected_ms"), [(4, 21), (16, 54)])
def test_spec_decode_baseline(p: cost.Parameters, victims: int, expected_ms: float) -> None:
    assert cost.decode_s(p, _at_spec_context(0, victims)) * 1000 == pytest.approx(expected_ms, abs=0.5)


@pytest.mark.parametrize(("victims", "expected_ms"), [(4, 105), (16, 104)])
def test_spec_full_chunk_iteration(p: cost.Parameters, victims: int, expected_ms: float) -> None:
    r = _at_spec_context(p.budget_tokens - victims, victims)
    assert cost.iteration_s(p, r) * 1000 == pytest.approx(expected_ms, abs=0.5)


@pytest.mark.parametrize(("victims", "expected_tokens"), [(4, 380), (16, 1050)])
def test_spec_free_prefill_budget(p: cost.Parameters, victims: int, expected_tokens: int) -> None:
    assert cost.free_tokens(p, _at_spec_context(0, victims)) == pytest.approx(expected_tokens, abs=2)


@pytest.mark.parametrize(("victims", "expected_slowdown"), [(4, 5.4), (16, 2.2)])
def test_spec_decode_slowdown(p: cost.Parameters, victims: int, expected_slowdown: float) -> None:
    r = _at_spec_context(spec.X_EVAL_TOKENS, victims)
    assert cost.decode_slowdown(p, r) == pytest.approx(expected_slowdown, abs=0.05)


@pytest.mark.parametrize(("victims", "expected_s"), [(4, 0.85), (16, 0.58)])
def test_spec_stall_per_victim(p: cost.Parameters, victims: int, expected_s: float) -> None:
    r = _at_spec_context(spec.X_EVAL_TOKENS, victims)
    assert cost.inline_cost(p, r).victim_s / victims == pytest.approx(expected_s, abs=0.005)


@pytest.mark.parametrize(("victims", "saving_ms"), [(4, 5), (16, 36)])
def test_spec_short_append_saving(p: cost.Parameters, victims: int, saving_ms: float) -> None:
    r = _at_spec_context(512, victims)
    saving_s = cost.offload_cost(p, r).total_s - cost.inline_cost(p, r).total_s
    assert saving_s * 1000 == pytest.approx(saving_ms, abs=0.5)


@pytest.mark.parametrize(
    ("handle_tokens", "recompute_tokens", "miss_ms", "staged_ms"),
    [(8192, 0, 29, 207), (32768, 0, 117, 365), (0, 8192, 252, 207), (0, 32768, 1624, 365)],
)
def test_spec_staging_projection(
    p: cost.Parameters, handle_tokens: int, recompute_tokens: int, miss_ms: float, staged_ms: float
) -> None:
    r = cost.Resume(4096, handle_tokens + recompute_tokens, 4, 16384)
    work = cost.prefix_work(p, r.prefix_tokens, handle_tokens, recompute_tokens)
    ready = cost.offload_cost(p, r)
    reactive = cost.offload_cost(p, r, work.total_s)

    assert work.total_s * 1000 == pytest.approx(miss_ms, abs=0.5)
    assert ready.resume_s * 1000 == pytest.approx(staged_ms, abs=0.5)
    assert reactive.resume_s - ready.resume_s == pytest.approx(work.total_s)


def test_stage_waste_worked_values() -> None:
    assert cost.waste_coefficients(4, 0.046, 0.02, 0.2, 1) == pytest.approx((0.204, 0.3125))
    assert cost.waste_coefficients(16, 0.046, 0.02, 0.2, 1) == pytest.approx((0.756, 0.3125))
    assert cost.waste_coefficients(16, 0.046, 0.02, 0.5, 1)[1] == pytest.approx(2)


def test_stable_queue_worked_value() -> None:
    assert cost.queue_delay_s(2, 0.2, 0.04 + 0.01) == pytest.approx(1 / 12)


def test_unstable_queue_has_infinite_delay() -> None:
    assert cost.queue_delay_s(5, 0.2, 0.041) == inf


def test_deterministic_queue_accepts_roundoff_in_second_moment() -> None:
    assert cost.queue_delay_s(2, 0.2, 0.04) == pytest.approx(1 / 15)


def test_queue_rejects_second_moment_below_squared_mean() -> None:
    with pytest.raises(ValueError, match="service moments"):
        cost.queue_delay_s(2, 0.2, 0.039)


def test_queue_rejects_nonzero_second_moment_at_zero_mean() -> None:
    with pytest.raises(ValueError, match="zero second moment"):
        cost.queue_delay_s(2.0, 0.0, 0.04)


def test_free_link_makes_reactive_equal_bound(p: cost.Parameters) -> None:
    p = replace(p, link_bytes_per_s=inf, transfer_overhead_s=0, transfer_slowdown=0.05)
    for append_tokens in (128, 4096):
        r = cost.Resume(append_tokens, 16384, 16, 16384)
        missing = cost.prefix_work(p, r.prefix_tokens, 8192, 0)
        reactive = cost.offload_cost(p, r, missing.total_s, prefix_transfer_s=missing.transfer_s)

        assert min(cost.inline_cost(p, r).total_s, reactive.total_s) == min(
            cost.inline_cost(p, r).total_s, cost.offload_cost(p, r).total_s
        )


def test_infinite_link_bandwidth_keeps_fixed_transfer_overhead(p: cost.Parameters) -> None:
    p = replace(p, link_bytes_per_s=inf, transfer_overhead_s=0.001)
    assert cost.transfer_s(p, 0) == 0
    assert cost.transfer_s(p, 8192) == p.transfer_overhead_s


def test_chunked_cost_is_nondecreasing_in_append_at_fixed_prefix(p: cost.Parameters) -> None:
    appends_tokens = (1, 128, 1000, 2032, 2033, 2048, 2049, 4096, 16384)
    resumes = [cost.Resume(tokens, 16384, 16, 16384) for tokens in appends_tokens]
    for price in (cost.inline_cost, cost.offload_cost):
        times_s = [price(p, resume).total_s for resume in resumes]
        assert times_s == sorted(times_s)


def test_prefix_cost_is_nondecreasing_within_each_refresh_branch(p: cost.Parameters) -> None:

    _group = (
        [(h, 0) for h in (0, 1, 31, 63)],
        [(h, 8) for h in (64, 128, 4096)],
        [(128, m) for m in (0, 1, 2048, 2049, 8192)],
    )

    for parts in _group:
        times_s = [
            cost.prefix_work(p, 16384, handle_tokens, recompute_tokens).total_s
            for handle_tokens, recompute_tokens in parts
        ]

        assert times_s == sorted(times_s)


@pytest.mark.parametrize(
    ("handle_tokens", "force_recompute", "expected_pulled_tokens"),
    [(63, False, 0), (64, False, 64), (64, True, 0)],
)
def test_prefix_refresh_splits_pull_and_recompute(
    p: cost.Parameters, handle_tokens: int, force_recompute: bool, expected_pulled_tokens: int
) -> None:
    p = replace(p, transfer_overhead_s=0.001)
    expected_recompute_tokens = 512 + handle_tokens - expected_pulled_tokens
    work = cost.prefix_work(p, 8192, handle_tokens, 512, force_recompute=force_recompute)

    assert work.pulled_tokens == expected_pulled_tokens
    assert work.transfer_s == cost.transfer_s(p, expected_pulled_tokens)
    assert work.recompute_s == cost.prefill_s(p, expected_recompute_tokens, 8192 - expected_recompute_tokens)


@pytest.mark.parametrize("invalid", [True, False, "0.5", nan, inf, -inf, 10**400])
@pytest.mark.parametrize("index", range(4))
def test_waste_coefficients_reject_invalid_numbers(invalid: float, index: int) -> None:
    coefficients = [0.046, 0.02, 0.2, 1.0]
    coefficients[index] = invalid
    with pytest.raises(ValueError, match="load, slowdown or service variation"):
        cost.waste_coefficients(4, *coefficients)


@pytest.mark.parametrize("invalid", [-0.5, True, False, "0.5", nan, inf, -inf, 10**400])
@pytest.mark.parametrize("index", range(2))
def test_staging_waste_rejects_invalid_numbers(invalid: float, index: int) -> None:
    coefficients = [0.2, 0.4]
    coefficients[index] = invalid
    with pytest.raises(ValueError, match="invalid staging waste coefficients"):
        cost.staging_waste_s(cost.PrefixWork(0, 0.0, 0.1), *coefficients)


@pytest.mark.parametrize("invalid", [True, False, "0.5", nan, inf, -inf, 10**400])
@pytest.mark.parametrize("index", range(3))
def test_queue_rejects_invalid_numbers(invalid: float, index: int) -> None:
    inputs = [2.0, 0.2, 0.05]
    inputs[index] = invalid
    with pytest.raises(ValueError, match="arrival rate and service moments"):
        cost.queue_delay_s(*inputs)


def test_staging_exposure_hides_only_time_available_after_prediction(p: cost.Parameters) -> None:
    work = cost.prefix_work(p, 16384, 0, 8192)
    assert cost.staging_exposure_s(work, 0.3, 0.1) == pytest.approx(work.total_s - 0.2)
    assert cost.staging_exposure_s(work, 1, 0.1) == 0


def test_prefix_transfers_charge_victim_delay_even_when_hidden(p: cost.Parameters) -> None:
    p = replace(p, transfer_slowdown=0.046)
    r = cost.Resume(4096, 16384, 16, 16384)
    pull_s = cost.transfer_s(p, 8192)
    staged = cost.offload_cost(p, r, prefix_transfer_s=pull_s)
    ready = cost.offload_cost(p, r)
    assert staged.resume_s == ready.resume_s
    assert staged.victim_s - ready.victim_s == pytest.approx(r.victims * p.transfer_slowdown * pull_s)


def test_offload_prefills_tail_and_append_across_chunk_boundary(p: cost.Parameters) -> None:
    p = replace(p, transfer_overhead_s=0.001, transfer_slowdown=0.046)
    append_tokens = p.budget_tokens
    r = cost.Resume(append_tokens, p.context_limit_tokens - append_tokens - 1, 16, spec.X_EVAL_TOKENS)
    tail_tokens = 13
    exposed_s = 0.1
    pull_s = cost.transfer_s(p, 8192)
    common_s = p.round_trip_s + p.queue_s + exposed_s + cost.transfer_s(p, append_tokens) + cost.decode_s(p, r)

    first = cost.Resume(append_tokens, r.prefix_tokens - tail_tokens, 0, 0)
    second = cost.Resume(tail_tokens, first.prefix_tokens + first.append_tokens, 0, 0)
    prefill_s = cost.iteration_s(p, first, on_prefill=True) + cost.iteration_s(p, second, on_prefill=True)
    without_tail = cost.offload_cost(p, r, exposed_s, prefix_transfer_s=pull_s)

    offloaded = cost.offload_cost(p, r, exposed_s, prefix_transfer_s=pull_s, prefill_tail_tokens=tail_tokens)

    assert without_tail.resume_s == pytest.approx(common_s + cost.prefill_s(p, append_tokens, r.prefix_tokens))
    assert offloaded.resume_s == pytest.approx(common_s + prefill_s)
    assert offloaded.resume_s > without_tail.resume_s
    expected_victim_s = r.victims * p.transfer_slowdown * (pull_s + cost.transfer_s(p, append_tokens))
    assert offloaded.victim_s == without_tail.victim_s == expected_victim_s


def test_offload_can_prefill_entire_prefix_without_transferring_any_tokens(p: cost.Parameters) -> None:
    p = replace(p, transfer_overhead_s=0.001, transfer_slowdown=0.046)
    r = cost.Resume(0, 13, 16, spec.X_EVAL_TOKENS)
    offloaded = cost.offload_cost(p, r, prefill_tail_tokens=r.prefix_tokens)

    assert offloaded.resume_s - cost.offload_cost(p, r).resume_s == pytest.approx(cost.prefill_s(p, r.prefix_tokens, 0))
    assert offloaded.victim_s == 0


def test_offload_tail_never_costs_less_than_a_fully_cached_prefix(p: cost.Parameters) -> None:
    r = cost.Resume(28_709, 6_844, 4, spec.X_EVAL_TOKENS)
    tail_tokens = r.prefix_tokens % p.block_tokens
    ready_prefill_s = cost.prefill_s(p, r.append_tokens, r.prefix_tokens)
    rechunked_s = cost.prefill_s(p, r.append_tokens + tail_tokens, r.prefix_tokens - tail_tokens)

    assert rechunked_s < ready_prefill_s
    assert cost.offload_cost(p, r, prefill_tail_tokens=tail_tokens) == cost.offload_cost(p, r)


@pytest.mark.parametrize("tail_tokens", [-1, 1.5, True, 14])
def test_offload_rejects_invalid_prefix_tail(p: cost.Parameters, tail_tokens: int | float) -> None:
    r = cost.Resume(1, 13, 16, spec.X_EVAL_TOKENS)
    with pytest.raises(ValueError, match="prefill_tail_tokens"):
        cost.offload_cost(p, r, prefill_tail_tokens=tail_tokens)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("duration", [True, False, nan, inf, -inf, -0.5, 10**400])
def test_offload_rejects_invalid_durations(p: cost.Parameters, duration: float) -> None:
    r = _at_spec_context(512, 4)
    with pytest.raises(ValueError, match="exposure and prefix transfer"):
        cost.offload_cost(p, r, duration)
    with pytest.raises(ValueError, match="exposure and prefix transfer"):
        cost.offload_cost(p, r, prefix_transfer_s=duration)


@pytest.mark.parametrize("transfer_slowdown", [0.0, 0.046])
def test_accumulated_chunks_match_scalar_costs(p: cost.Parameters, transfer_slowdown: float) -> None:
    p = replace(p, transfer_slowdown=transfer_slowdown)
    prefix_tokens, victims = 16384, 16
    curve_s = cost.offload_advantages(p, prefix_tokens, victims, prefix_tokens)
    append_limit_tokens = cost.max_append_tokens(p, prefix_tokens)
    assert len(curve_s) == append_limit_tokens
    for append_tokens in (1, 2032, 2033, 2048, 2049, 16384, append_limit_tokens):
        r = cost.Resume(append_tokens, prefix_tokens, victims, prefix_tokens)

        assert curve_s[append_tokens - 1] == pytest.approx(
            cost.inline_cost(p, r).total_s - cost.offload_cost(p, r).total_s
        )


def test_only_ttft_bearing_costs_reserve_the_first_output_slot(p: cost.Parameters) -> None:
    prefix_tokens = p.context_limit_tokens - 2
    assert cost.max_append_tokens(p, prefix_tokens) == 1
    assert cost.max_append_tokens(p, prefix_tokens + 1) == 0
    assert cost.max_append_tokens(p, p.context_limit_tokens) == -1

    last_legal_resume = cost.Resume(1, prefix_tokens, 4, p.context_limit_tokens)
    prefill_to_limit = replace(last_legal_resume, append_tokens=2)
    no_append_at_limit = replace(last_legal_resume, append_tokens=0, prefix_tokens=p.context_limit_tokens)
    for price in (cost.inline_cost, cost.offload_cost):
        assert price(p, last_legal_resume).resume_s > 0

        assert price(p, replace(last_legal_resume, append_tokens=0, prefix_tokens=prefix_tokens + 1)).resume_s > 0
        for r in (prefill_to_limit, no_append_at_limit):
            with pytest.raises(ValueError, match="room for the first output token"):
                price(p, r)

    assert cost.decode_s(p, no_append_at_limit) > 0
    assert cost.decode_slowdown(p, prefill_to_limit) >= 1
    prefill_s = cost.prefill_s(p, 2, prefix_tokens)
    assert prefill_s > 0
    assert cost.iteration_s(p, cost.Resume(2, prefix_tokens, 0, 0), on_prefill=True) == prefill_s
    assert cost.prefix_work(p, p.context_limit_tokens, 0, 2).recompute_s == prefill_s


@pytest.mark.parametrize("prefix_tokens", [-1, True, 1.5, 40961])
def test_max_append_rejects_invalid_prefixes(p: cost.Parameters, prefix_tokens: int | float) -> None:
    with pytest.raises(ValueError, match="prefix_tokens|context exceeds"):
        cost.max_append_tokens(p, prefix_tokens)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("r", [cost.Resume(2, 40959, 4, 16384), cost.Resume(2, 0, 2048, 16384)])
def test_inline_rejects_work_outside_serving_limits(p: cost.Parameters, r: cost.Resume) -> None:
    with pytest.raises(ValueError):
        cost.inline_cost(p, r)


def test_full_decode_budget_allows_zero_append(p: cost.Parameters) -> None:
    r = cost.Resume(0, 0, p.budget_tokens, 0)
    baseline_s = cost.decode_s(p, r)
    assert cost.iteration_s(p, r) == baseline_s
    assert cost.inline_cost(p, r) == cost.Cost(baseline_s, 0.0)
    assert cost.decode_slowdown(p, r) == 1.0


@pytest.mark.parametrize("append_tokens", [0, 1])
def test_offload_requires_first_decode_slot_even_when_p_can_prefill(p: cost.Parameters, append_tokens: int) -> None:
    r = cost.Resume(append_tokens, 0, p.budget_tokens, 0)
    with pytest.raises(ValueError, match="D iteration budget must leave room for the first output token"):
        cost.offload_cost(p, r)

    assert cost.decode_s(p, r) > 0
    assert cost.prefill_s(p, append_tokens, 0) >= 0
    assert cost.offload_cost(p, replace(r, victims=r.victims - 1)).resume_s > 0


@pytest.mark.parametrize("invalid_count", [nan, 2.5, True, -1])
def test_resume_rejects_invalid_append_count(invalid_count: int | float) -> None:
    with pytest.raises(ValueError, match="append_tokens"):
        cost.Resume(invalid_count, 0, 4, 0)  # ty: ignore[invalid-argument-type]


def test_model_rejects_nonfinite_layer_count(p: cost.Parameters) -> None:
    with pytest.raises(ValueError, match="layers"):
        replace(p.model, layers=nan)  # type: ignore[arg-type]


@pytest.mark.parametrize("query_heads", [3, 10])
def test_model_requires_whole_query_head_groups(p: cost.Parameters, query_heads: int) -> None:
    with pytest.raises(ValueError, match="query_heads must be a multiple of kv_heads"):
        replace(p.model, query_heads=query_heads)


def test_serving_point_requires_a_model(p: cost.Parameters) -> None:
    with pytest.raises(ValueError, match="model must be a Model"):
        replace(p, model=None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "field",
    [
        "peak_flops_per_s",
        "memory_bytes_per_s",
        "link_bytes_per_s",
        "eta_p",
        "eta_d",
        "overhead_s",
        "round_trip_s",
        "transfer_overhead_s",
        "queue_s",
        "transfer_slowdown",
    ],
)
@pytest.mark.parametrize("value", [True, False, nan, -inf])
def test_serving_point_rejects_invalid_numeric_fields(p: cost.Parameters, field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        replace(p, **{field: value})


@pytest.mark.parametrize(
    "field",
    [
        "peak_flops_per_s",
        "memory_bytes_per_s",
        "eta_p",
        "eta_d",
        "overhead_s",
        "round_trip_s",
        "transfer_overhead_s",
        "queue_s",
        "transfer_slowdown",
    ],
)
def test_only_link_bandwidth_accepts_positive_infinity(p: cost.Parameters, field: str) -> None:
    with pytest.raises(ValueError, match=field):
        replace(p, **{field: inf})


def test_serving_point_rejects_fractional_budget(p: cost.Parameters) -> None:
    with pytest.raises(ValueError, match="budget_tokens"):
        replace(p, budget_tokens=64.5)  # type: ignore[arg-type]


@pytest.mark.parametrize("victim_context_tokens", [True, False, nan, inf, -inf])
def test_resume_rejects_invalid_victim_context(victim_context_tokens: float) -> None:
    with pytest.raises(ValueError, match="victim context"):
        cost.Resume(0, 0, 4, victim_context_tokens)


@pytest.mark.parametrize("value", [True, False, nan, inf, -inf])
def test_cost_rejects_invalid_objective_components(value: float) -> None:
    with pytest.raises(ValueError, match="cost components"):
        cost.Cost(0, value)
    with pytest.raises(ValueError, match="cost components"):
        cost.Cost(value, 0)


@pytest.mark.parametrize("transfer_s", [True, False, nan, inf, -inf, -0.1])
def test_prefix_work_rejects_invalid_duration(transfer_s: float) -> None:
    with pytest.raises(ValueError, match="durations"):
        cost.PrefixWork(0, transfer_s, 0)


def test_prefix_work_rejects_noninteger_missing_handle_count(p: cost.Parameters) -> None:
    with pytest.raises(ValueError, match="handle_tokens"):
        cost.prefix_work(p, 1024, 64.5, 0)  # ty: ignore[invalid-argument-type]
