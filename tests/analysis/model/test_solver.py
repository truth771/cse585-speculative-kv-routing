"""Verify exact threshold crossings against the cost model."""

from __future__ import annotations

from dataclasses import replace
from math import inf, nan, ulp

import pytest

from analysis.model import cost, solver, spec


@pytest.fixture(scope="module")
def p() -> cost.Parameters:
    return replace(
        spec.spec_parameters(),
        peak_flops_per_s=149.7e12,
        memory_bytes_per_s=696e9,
        link_bytes_per_s=32e9,
        p_capacity_tokens=350_000,
    )


@pytest.mark.parametrize(("victims", "worked_tokens"), [(4, [537, 690, 2691]), (16, [1115, 1152, 1559])])
def test_spec_exact_thresholds(p: cost.Parameters, victims: int, worked_tokens: list[int]) -> None:
    prefix_tokens = spec.X_EVAL_TOKENS

    exposures_s = [
        0.0,
        cost.prefix_work(p, prefix_tokens, 8192, 0).total_s,
        cost.prefix_work(p, prefix_tokens, 0, 8192).total_s,
    ]

    assert solver.exact_thresholds(p, victims, prefix_tokens, prefix_tokens, exposures_s) == worked_tokens

    for crossing_tokens, t_miss_s in zip(worked_tokens, exposures_s, strict=True):
        r = cost.Resume(crossing_tokens, prefix_tokens, victims, prefix_tokens)

        assert cost.inline_cost(p, r).total_s >= cost.offload_cost(p, r, t_miss_s).total_s

        r = replace(r, append_tokens=crossing_tokens - 1)

        assert cost.inline_cost(p, r).total_s < cost.offload_cost(p, r, t_miss_s).total_s


def test_zero_victims_equal_gpus_have_no_crossing_at_zero_prefix(p: cost.Parameters) -> None:
    assert solver.exact_thresholds(p, 0, 0, 0, [0.0]) == [None]


def test_threshold_does_not_precede_a_cheaper_inline_region(
    monkeypatch: pytest.MonkeyPatch, p: cost.Parameters
) -> None:
    p = replace(p, context_limit_tokens=7)
    monkeypatch.setattr(cost, "offload_advantages", lambda *_: [-1.0, 1.0, 2.0, -1.0, 1.0, 2.0])
    assert solver.exact_thresholds(p, 4, 0, 0, [0.0, 1.5, 3.0, 2.0]) == [5, 6, None, 6]


@pytest.mark.parametrize("free_slots", [0, 1])
def test_threshold_has_no_crossing_without_room_for_append_and_output(p: cost.Parameters, free_slots: int) -> None:
    assert solver.exact_thresholds(p, p.budget_tokens, p.context_limit_tokens - free_slots, 0, [0.0]) == [None]


def test_sustained_crossing_ignores_context_filling_append(p: cost.Parameters) -> None:
    prefix_tokens, victims, exposure_s = 38_911, 4, 0.5792
    crossing_tokens = 2045
    assert solver.exact_thresholds(p, victims, prefix_tokens, spec.X_EVAL_TOKENS, [exposure_s]) == [crossing_tokens]
    curve_s = cost.offload_advantages(p, prefix_tokens, victims, spec.X_EVAL_TOKENS)
    assert len(curve_s) == 2048
    assert curve_s[crossing_tokens - 2] < exposure_s <= min(curve_s[crossing_tokens - 1 :])


def test_threshold_and_scalar_cost_agree_to_machine_precision_at_tie(p: cost.Parameters) -> None:
    x, b, append = spec.X_EVAL_TOKENS, 4, 539
    exposure_s = cost.offload_advantages(p, x, b, x)[append - 1]

    assert solver.exact_thresholds(p, b, x, x, [exposure_s]) == [append]

    r = cost.Resume(append, x, b, x)
    inline_s = cost.inline_cost(p, r).total_s
    offload_s = cost.offload_cost(p, r, exposure_s).total_s
    assert abs(inline_s - offload_s) <= 4 * ulp(inline_s)


@pytest.mark.parametrize("exposure_s", [nan, inf, -inf, -0.5, True, False, 10**400, [0.0], "0.5"])
def test_threshold_rejects_invalid_exposures(p: cost.Parameters, exposure_s: float | list[float] | str) -> None:
    with pytest.raises(ValueError, match="exposures"):
        solver.exact_thresholds(p, 4, 0, 0, [exposure_s])  # ty: ignore[invalid-argument-type]
