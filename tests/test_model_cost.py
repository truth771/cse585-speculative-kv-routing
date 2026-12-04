"""Verify the spec model, its limit cases, and the published routing contract."""

from __future__ import annotations

from dataclasses import replace
from math import inf
from pathlib import Path

import numpy as np
import pytest
import yaml

from analysis.model import cost, spec, thresholds


@pytest.fixture(scope="module")
def p() -> cost.Parameters:
    return spec.spec_parameters()


def test_pinned_runtime_shape_matches_unique_checkpoint_weights(p):
    stored_elements = 4_063_479_808 // 2
    duplicate_tied_head_elements = 151_936 * 2_048
    assert p.model.parameters == stored_elements - duplicate_tied_head_elements
    assert p.model.kv_bytes_per_token == 114_688
    assert p.model.attention_flops_per_pair == 229_376


@pytest.mark.parametrize(
    ("b", "decode_ms", "chunk_ms", "free_n", "slowdown", "stall_s", "saving_ms"),
    [(4, 21, 105, 380, 5.4, 0.85, 5), (16, 54, 104, 1050, 2.2, 0.58, 36)],
)
def test_section_3_decode_projection(p, b, decode_ms, chunk_ms, free_n, slowdown, stall_s, saving_ms):
    x = spec.X_EVAL_TOKENS
    long = cost.Resume(x, x, b, x)
    short = replace(long, append_tokens=512)
    assert cost.decode_s(p, long) * 1000 == pytest.approx(decode_ms, abs=0.5)
    assert cost.iteration_s(p, replace(long, append_tokens=p.budget_tokens - b)) * 1000 == pytest.approx(
        chunk_ms, abs=0.5
    )
    assert cost.free_tokens(p, long) == pytest.approx(free_n, abs=2)
    assert cost.decode_slowdown(p, long) == pytest.approx(slowdown, abs=0.05)
    assert cost.inline_cost(p, long).victim_s / b == pytest.approx(stall_s, abs=0.005)
    saving_s = cost.offload_cost(p, short).total_s - cost.inline_cost(p, short).total_s
    assert saving_s * 1000 == pytest.approx(saving_ms, abs=0.5)


@pytest.mark.parametrize(
    ("h", "m", "miss_ms", "staged_ms"),
    [(8192, 0, 29, 207), (32768, 0, 117, 365), (0, 8192, 252, 207), (0, 32768, 1624, 365)],
)
def test_section_3_staging_projection(p, h, m, miss_ms, staged_ms):
    r = cost.Resume(4096, h + m, 4, 16384)
    work = cost.prefix_work(p, r.prefix_tokens, h, m)
    ready = cost.offload_cost(p, r)
    reactive = cost.offload_cost(p, r, work.total_s)
    assert work.total_s * 1000 == pytest.approx(miss_ms, abs=0.5)
    assert ready.resume_s * 1000 == pytest.approx(staged_ms, abs=0.5)
    assert reactive.resume_s - ready.resume_s == pytest.approx(work.total_s)


@pytest.mark.parametrize(("b", "worked"), [(4, [537, 690, 2691]), (16, [1115, 1152, 1559])])
def test_section_7_exact_thresholds(p, b, worked):
    x = spec.X_EVAL_TOKENS
    exposures = [0.0, cost.prefix_work(p, x, 8192, 0).total_s, cost.prefix_work(p, x, 0, 8192).total_s]
    assert thresholds.exact_thresholds(p, b, x, x, exposures) == worked
    for l_star, t_miss_s in zip(worked, exposures, strict=True):
        r = cost.Resume(l_star, x, b, x)
        assert cost.inline_cost(p, r).total_s >= cost.offload_cost(p, r, t_miss_s).total_s
        r = replace(r, append_tokens=l_star - 1)
        assert cost.inline_cost(p, r).total_s < cost.offload_cost(p, r, t_miss_s).total_s


def test_waste_and_queue_worked_values():
    assert cost.waste_coefficients(4, 0.046, 0.02, 0.2, 1) == pytest.approx((0.204, 0.3125))
    assert cost.waste_coefficients(16, 0.046, 0.02, 0.2, 1) == pytest.approx((0.756, 0.3125))
    assert cost.waste_coefficients(16, 0.046, 0.02, 0.5, 1)[1] == pytest.approx(2)
    assert cost.queue_delay_s(2, 0.2, 0.04 + 0.01) == pytest.approx(1 / 12)
    assert cost.queue_delay_s(5, 0.2, 0.041) == inf


def test_free_link_makes_reactive_equal_bound(p):
    p = replace(p, link_bytes_per_s=inf, transfer_overhead_s=0, transfer_slowdown=0.05)
    for n in (128, 4096):
        r = cost.Resume(n, 16384, 16, 16384)
        missing = cost.prefix_work(p, r.prefix_tokens, 8192, 0)
        reactive = cost.offload_cost(p, r, missing.total_s, prefix_transfer_s=missing.transfer_s)
        assert min(cost.inline_cost(p, r).total_s, reactive.total_s) == min(
            cost.inline_cost(p, r).total_s, cost.offload_cost(p, r).total_s
        )


def test_zero_victims_equal_gpus_have_no_crossing(p):
    assert thresholds.exact_thresholds(p, 0, 16384, 16384, [0.0]) == [p.context_limit_tokens]


def test_chunked_cost_is_nondecreasing_in_append_at_fixed_prefix(p):
    n = (1, 128, 1000, 2032, 2033, 2048, 2049, 4096, 16384)
    r = [cost.Resume(append, 16384, 16, 16384) for append in n]
    for price in (cost.inline_cost, cost.offload_cost):
        times = [price(p, resume).total_s for resume in r]
        assert times == sorted(times)


def test_prefix_cost_is_nondecreasing_within_each_refresh_branch(p):
    for parts in (
        [(h, 0) for h in (0, 1, 31, 63)],
        [(h, 8) for h in (64, 128, 4096)],
        [(128, m) for m in (0, 1, 2048, 2049, 8192)],
    ):
        times = [cost.prefix_work(p, 16384, h, m).total_s for h, m in parts]
        assert times == sorted(times)


def test_subthreshold_handle_is_recomputed_and_not_transferred(p):
    p = replace(p, transfer_overhead_s=0.001)
    short = cost.prefix_work(p, 8192, 63, 512)
    assert short.pulled_tokens == 0
    assert short.transfer_s == 0
    assert short.recompute_s == cost.prefill_s(p, 575, 8192 - 575)
    pull = cost.prefix_work(p, 8192, 64, 512)
    assert pull.pulled_tokens == 64
    assert pull.transfer_s == cost.transfer_s(p, 64)
    assert pull.recompute_s == cost.prefill_s(p, 512, 8192 - 512)
    assert cost.prefix_work(p, 8192, 64, 512, force_recompute=True).transfer_s == 0


def test_staging_exposure_hides_only_time_available_after_prediction(p):
    work = cost.prefix_work(p, 16384, 0, 8192)
    assert cost.staging_exposure_s(work, 0.3, 0.1) == pytest.approx(work.total_s - 0.2)
    assert cost.staging_exposure_s(work, 1, 0.1) == 0
    ready = cost.Resume(8192, 16384, 16, 16384)
    assert cost.staging_gain_s(p, ready, work, work, 0.3, 0.1) == pytest.approx(0.2)


def test_prefix_transfers_charge_victim_delay_even_when_hidden(p):
    p = replace(p, transfer_slowdown=0.046)
    r = cost.Resume(4096, 16384, 16, 16384)
    pull_s = cost.transfer_s(p, 8192)
    staged = cost.offload_cost(p, r, prefix_transfer_s=pull_s)
    ready = cost.offload_cost(p, r)
    assert staged.resume_s == ready.resume_s
    assert staged.victim_s - ready.victim_s == pytest.approx(r.victims * p.transfer_slowdown * pull_s)


def test_accumulated_chunks_match_scalar_costs(p):
    x, b = 16384, 16
    curve = cost.offload_advantages(p, x, b, x)
    for n in (1, 2032, 2033, 2048, 2049, 16384, p.context_limit_tokens - x):
        r = cost.Resume(n, x, b, x)
        assert curve[n - 1] == pytest.approx(cost.inline_cost(p, r).total_s - cost.offload_cost(p, r).total_s)


def test_threshold_does_not_precede_a_cheaper_inline_region(monkeypatch, p):
    monkeypatch.setattr(cost, "offload_advantages", lambda *_: [-1.0, 1.0, 2.0, -1.0, 1.0, 2.0])
    assert thresholds.exact_thresholds(p, 4, 0, 0, [0.0, 1.5, 3.0]) == [5, 6, p.context_limit_tokens]


def test_published_yaml_matches_spec_and_covers_proxy_interpolator(p):
    path = Path(__file__).parents[1] / "analysis/model/thresholds.yaml"
    published = yaml.safe_load(path.read_text())
    assert published == thresholds.routing_table(p)
    assert published["objective"] == "completion_time"
    assert published["model_revision"] in (path.parents[2] / "deploy/versions.lock").read_text()
    grid = published["t_miss_grid_s"]
    t0, t1 = cost.recompute_fit(p)
    assert grid[0] == 0
    assert np.all(np.diff(grid) > 0)
    assert grid[-1] >= max(
        cost.prefill_s(p, p.context_limit_tokens, 0), p.context_limit_tokens * (t0 + t1 * published["x_eval_tokens"])
    )
    for row in published["by_b"]:
        assert len(row["l_star_tokens"]) == len(grid)
        assert row["l_star_tokens"] == sorted(row["l_star_tokens"])
        assert all(type(n) is int and n > 0 for n in row["l_star_tokens"])


@pytest.mark.parametrize("r", [cost.Resume(2, 40959, 4, 16384), cost.Resume(2, 0, 2048, 16384)])
def test_inline_rejects_work_outside_serving_limits(p, r):
    with pytest.raises(ValueError):
        cost.inline_cost(p, r)
