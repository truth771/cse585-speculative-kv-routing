"""Verify replay state transitions and the pointwise optimal bound."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from analysis.model import cost, gap, spec
from analysis.model.tracelab import ReplayWindow, ToolResume


def _window(*turns: tuple[int, int, float], prefix_tokens: int = 8192, start_s: float = 0.0) -> ReplayWindow:
    resumes = []
    for append_tokens, output_tokens, wait_s in turns:
        resumes.append(ToolResume(prefix_tokens, append_tokens, output_tokens, wait_s, ("Read",)))
        prefix_tokens += append_tokens + output_tokens
    return ReplayWindow("test", start_s, tuple(resumes))


@pytest.mark.parametrize("policy", gap.POLICIES)
def test_policy_costs_decompose_above_bound(policy):
    p = replace(spec.spec_parameters(), transfer_slowdown=0.03, queue_s=0.01)
    window = _window((700, 72, 0.4), (6500, 100, 0.02), (240, 66, 3), (6200, 33, 1))
    rows = gap.replay(p, (window,), 4, policy)
    assert len(rows) == 4
    assert (rows["cost_s"] >= rows["bound_s"]).all()
    np.testing.assert_allclose(rows["cost_s"] - rows["bound_s"], rows[list(gap.LOSSES)].sum(axis=1), atol=1e-12)


def test_inline_turns_accumulate_recompute_without_extending_handle():
    p = spec.spec_parameters()
    window = _window((6500, 100, 1), (64, 144, 1), (6500, 33, 1))
    rows = gap.replay(p, (window,), 4, "reactive")
    assert rows["offload"].tolist() == [True, False, True]
    assert rows["handle_tokens"].iloc[2] == 100 + ((8192 + 6500) % p.block_tokens)
    assert rows["recompute_tokens"].iloc[2] == 64 + 144


def test_handle_expiry_moves_coverage_into_recompute():
    p = spec.spec_parameters()
    window = _window((4096, 100, 1), (4096, 32, spec.SPEC_HANDLE_TTL_S))
    second = gap.replay(p, (window,), 4, "upstream_offload").iloc[1]
    assert second["handle_tokens"] == 0
    assert second["recompute_tokens"] == 100


def test_late_staging_charges_only_unfinished_refresh():
    p = spec.spec_parameters()
    window = _window((4096, 32, 0.03))
    row = gap.replay(p, (window,), 4, "oracle", prediction_s=0.01).iloc[0]
    assert row["staged_used"]
    assert row["exposed_s"] == pytest.approx(cost.prefill_s(p, 8192, 0) - 0.02)


def test_wasted_staging_populates_cache_and_consumes_pull_handle():
    p = spec.spec_parameters()
    window = _window((4096, 96, 1), (64, 32, 1), (4096, 32, 1))
    rows = gap.replay(p, (window,), 4, "stage_always")
    assert rows["staged_used"].tolist() == [True, False, True]
    assert rows.iloc[1]["wasted_s"] > 0
    next_turn = rows.iloc[2]
    assert next_turn["handle_tokens"] == next_turn["recompute_tokens"] == 0


def test_recompute_warmup_does_not_consume_handle():
    p = spec.spec_parameters()
    window = _window((4096, 100, 1), (64, 32, 1))
    pulled = gap.replay(p, (window,), 4, "stage_always").iloc[1]
    recomputed = gap.replay(p, (window,), 4, "stage_always", force_recompute=True).iloc[1]
    assert pulled["handle_tokens"] == 0
    assert recomputed["handle_tokens"] == 100 % p.block_tokens


def test_interleaved_stage_evicts_older_prefix():
    p = replace(spec.spec_parameters(), p_capacity_tokens=8192)
    first = _window((4096, 32, 3))
    other = _window((4096, 32, 1), start_s=1)
    rows = gap.replay(p, (first, other), 4, "stage_always").set_index("window")
    assert rows.loc[0, "staged"]
    assert not rows.loc[0, "staged_used"]
    assert rows.loc[0, "recompute_tokens"] == 8192
    assert rows.loc[1, "staged_used"]


def test_reference_predictor_learns_only_after_tool_return():
    p = spec.spec_parameters()
    windows = tuple(_window((4096, 32, 1), start_s=10 * i) for i in range(22))
    rows = gap.replay(p, windows, 4, "predictive")
    assert rows["staged"].tolist() == [False] * 21 + [True]


def test_replay_rejects_discontinuous_token_prefix():
    p = spec.spec_parameters()
    window = _window((4096, 32, 1), (256, 32, 1))
    bad = replace(window, resumes=(window.resumes[0], replace(window.resumes[1], prefix_tokens=100)))
    with pytest.raises(ValueError, match="contiguous"):
        gap.replay(p, (bad,), 4, "reactive")
