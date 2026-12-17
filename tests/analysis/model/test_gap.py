"""Verify replay state transitions and the pointwise optimal bound."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from math import inf
from pathlib import Path

import numpy as np
import pandas as pd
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
def test_policy_costs_decompose_above_bound(policy: str) -> None:
    p = replace(spec.spec_parameters(), transfer_slowdown=0.03, queue_s=0.01)
    window = _window((700, 72, 0.4), (6500, 100, 0.02), (240, 66, 3), (6200, 33, 1))
    rows = gap.replay(p, (window,), 4, policy)
    assert len(rows) == 4
    assert (rows["cost_s"] >= rows["bound_s"]).all()
    np.testing.assert_allclose(rows["cost_s"] - rows["bound_s"], rows[list(gap.LOSSES)].sum(axis=1), atol=1e-12)


def test_inline_turns_accumulate_recompute_without_extending_handle() -> None:
    p = spec.spec_parameters()
    window = _window((6500, 100, 1), (64, 144, 1), (6500, 33, 1))
    rows = gap.replay(p, (window,), 4, "reactive")
    assert rows["offload"].tolist() == [True, False, True]
    assert rows["handle_tokens"].iloc[2] == 100 + ((8192 + 6500) % p.block_tokens)
    assert rows["recompute_tokens"].iloc[2] == 64 + 144


def test_handle_expiry_moves_coverage_into_recompute() -> None:
    p = spec.spec_parameters()
    window = _window((4096, 100, 1), (4096, 32, spec.SPEC_HANDLE_TTL_S))
    second = gap.replay(p, (window,), 4, "upstream_offload").iloc[1]
    assert second["handle_tokens"] == 0
    assert second["recompute_tokens"] == 100


@pytest.mark.parametrize("policy", ["oracle", "stage_always", "reactive"])
def test_launch_waits_for_prefix_readiness(policy: str) -> None:
    p = spec.spec_parameters()
    window = _window((4096, 32, 0.030))
    window = replace(window, resumes=(replace(window.resumes[0], prefix_ready_offset_s=0.025),))
    row = gap.replay(p, (window,), 4, policy, prediction_s=0.010).iloc[0]

    refresh_s = cost.prefill_s(p, 8192, 0)
    if policy == "reactive":
        assert row["counterfactual_gain_s"] == pytest.approx(0.005)
    else:
        assert row["staged_used"]
        assert row["exposed_s"] == pytest.approx(refresh_s - 0.005)


@pytest.mark.parametrize(("prediction_s", "hidden_s"), [(0.01, 0.002), (0.099, 0.001)])
def test_continuation_counts_only_wait_after_modeled_response_completion(prediction_s: float, hidden_s: float) -> None:
    p = spec.spec_parameters()
    window = _window((4096, 96, 1), (4096, 32, 0.100))
    first, second = window.resumes
    window = replace(window, resumes=(first, replace(second, prefix_ready_offset_s=0.098)))

    r = cost.Resume(4096, 8192, 4, spec.X_EVAL_TOKENS)
    end = cost.Resume(0, second.prefix_tokens, 4, spec.X_EVAL_TOKENS)
    completion_s = first.wait_s + cost.offload_cost(p, r).resume_s + (first.output_tokens - 1) * cost.decode_s(p, end)
    probe = _window((64, 32, 0), prefix_tokens=0, start_s=completion_s + 0.004)

    rows = gap.replay(p, (window, probe), 4, "stage_always", prediction_s=prediction_s, force_recompute=True)

    assert rows["window"].tolist() == [0, 0, 1]
    continuation = rows.iloc[1]
    assert continuation["staged_used"]
    assert continuation["handle_tokens"] == first.output_tokens
    refresh_s = cost.prefill_s(p, first.output_tokens, second.prefix_tokens - first.output_tokens)
    assert continuation["exposed_s"] == pytest.approx(refresh_s - hidden_s)


@pytest.mark.parametrize("wait_s", [0.0001, 1.0], ids=["inflight", "ready"])
def test_staged_tail_is_prefilled_with_append_in_both_paths(wait_s: float) -> None:
    p = spec.spec_parameters()
    tail = p.block_tokens - 1
    r = cost.Resume(4096, 8192 + tail, 4, spec.X_EVAL_TOKENS)
    window = _window((r.append_tokens, 32, wait_s), prefix_tokens=r.prefix_tokens)
    work = cost.prefix_work(p, 8192, 0, 8192)
    expected = cost.offload_cost(p, r, max(0, work.total_s - wait_s), prefill_tail_tokens=tail)

    staged = gap.replay(p, (window,), 4, "stage_always").iloc[0]
    reactive = gap.replay(p, (window,), 4, "reactive").iloc[0]

    assert staged["staged_used"]
    assert staged["cost_s"] == pytest.approx(expected.total_s, abs=1e-12)
    assert staged["bound_s"] == pytest.approx(cost.offload_cost(p, r).total_s, abs=1e-12)
    assert reactive["counterfactual_effect_s"] == pytest.approx(reactive["cost_s"] - expected.total_s, abs=1e-12)


@pytest.mark.parametrize(("wait_s", "ready_s"), [(0.01, 0.0), (0.4, 0.39)])
def test_oracle_skips_recompute_when_wait_cannot_beat_an_available_pull(wait_s: float, ready_s: float) -> None:
    p = spec.spec_parameters()
    window = _window((4096, 8000, 1), (4096, 32, wait_s))
    first, second = window.resumes
    window = replace(window, resumes=(first, replace(second, prefix_ready_offset_s=ready_s)))

    oracle = gap.replay(p, (window,), 4, "oracle", force_recompute=True).iloc[1]
    reactive = gap.replay(p, (window,), 4, "reactive", force_recompute=True).iloc[1]

    assert oracle["long"]
    assert not oracle["staged"]
    assert oracle["cost_s"] == pytest.approx(reactive["cost_s"])
    assert reactive["counterfactual_gain_s"] < 0
    assert reactive["counterfactual_effect_s"] == reactive["counterfactual_gain_s"]


def test_counterfactual_prices_launch_handle_against_return_recompute() -> None:
    p = replace(spec.spec_parameters(), transfer_slowdown=0.03)
    output_tokens = 96
    window = _window((4096, output_tokens, 1), (4096, 32, spec.SPEC_HANDLE_TTL_S + 1))

    row = gap.replay(p, (window,), 4, "reactive").iloc[1]
    turn = window.resumes[1]
    launch_work = cost.prefix_work(p, turn.prefix_tokens, output_tokens, 0)
    staged = cost.offload_cost(
        p,
        cost.Resume(turn.append_tokens, turn.prefix_tokens, 4, spec.X_EVAL_TOKENS),
        prefix_transfer_s=launch_work.transfer_s,
    )

    transfer_weight = 4 * spec.SPEC_WASTE.transfer_slowdown + spec.SPEC_WASTE.link_utilization

    assert row["handle_tokens"] == 0
    assert row["recompute_tokens"] == output_tokens
    assert row["counterfactual_gain_s"] == pytest.approx(row["cost_s"] - staged.total_s)
    assert row["counterfactual_waste_s"] == pytest.approx(launch_work.transfer_s * transfer_weight)


def test_counterfactual_charges_waste_when_classifier_positive_work_goes_unused() -> None:
    window = _window((600, 32, 1))
    p = spec.comparison_points(spec.spec_parameters())["Qwen3-1.7B / A40"]
    reactive = gap.replay(p, (window,), 4, "reactive").iloc[0]
    staged = gap.replay(p, (window,), 4, "stage_always").iloc[0]

    assert reactive["predictor_target"] and not reactive["long"]
    assert staged["staged"] and not staged["staged_used"]
    assert reactive["counterfactual_gain_s"] == 0
    assert reactive["counterfactual_effect_s"] == -staged["wasted_s"] < 0
    assert reactive["counterfactual_effect_s"] == pytest.approx(reactive["cost_s"] - staged["cost_s"])


def test_wasted_staging_populates_cache_and_consumes_pull_handle() -> None:
    p = spec.spec_parameters()
    window = _window((4096, 96, 1), (64, 32, 1), (4096, 32, 1))
    rows = gap.replay(p, (window,), 4, "stage_always")
    assert rows["staged_used"].tolist() == [True, False, True]
    assert rows.iloc[1]["wasted_s"] > 0
    next_turn = rows.iloc[2]
    assert next_turn["handle_tokens"] == next_turn["recompute_tokens"] == 0


def test_equal_time_replay_uses_source_order_independent_of_future_turns() -> None:
    p = replace(spec.spec_parameters(), p_capacity_tokens=8192)
    first = replace(_window((4096, 32, 1), (6200, 32, 1)), source_order=3)
    second = replace(_window((4096, 32, 1), (4096, 32, 1)), source_order=7)
    changed = replace(_window((4096, 32, 1), (64, 32, 1)), source_order=3)

    forward = gap.replay(p, (first, second), 4, "stage_always")
    reverse = gap.replay(p, (second, first), 4, "stage_always")
    alternate = gap.replay(p, (changed, second), 4, "stage_always")

    assert forward["window"].iloc[:2].tolist() == [0, 1]
    assert forward["staged_used"].iloc[:2].tolist() == [False, True]
    pd.testing.assert_frame_equal(forward, reverse)
    pd.testing.assert_frame_equal(forward.iloc[:2], alternate.iloc[:2])


@pytest.mark.parametrize(("prefix_tokens", "capacity_tokens"), [(8, 8192), (8192, 4096)])
def test_stage_requires_a_reusable_prefix_that_fits_cache(prefix_tokens: int, capacity_tokens: int) -> None:
    p = replace(spec.spec_parameters(), p_capacity_tokens=capacity_tokens)
    window = _window((4096, 32, 1), prefix_tokens=prefix_tokens)

    staged = gap.replay(p, (window,), 4, "stage_always").iloc[0]
    reactive = gap.replay(p, (window,), 4, "reactive").iloc[0]

    assert not staged["staged"]
    assert reactive["counterfactual_gain_s"] == reactive["counterfactual_waste_s"] == 0


@pytest.mark.parametrize(("evict_offset_s", "joins"), [(0.0001, False), (0.00025, True)])
def test_inflight_stage_requires_its_launch_cache_hit_until_join(evict_offset_s: float, joins: bool) -> None:
    p = replace(spec.spec_parameters(), p_capacity_tokens=12384)
    window = _window((4096, 96, 1), (4096, 32, 0.0002))
    first = gap.replay(p, (window,), 4, "stage_always").iloc[0]
    decode_s = cost.decode_s(p, cost.Resume(0, 12384, 4, spec.X_EVAL_TOKENS))
    second_launch_s = 1 + first["resume_s"] + 95 * decode_s
    other_start_s = second_launch_s + evict_offset_s - cost.prefill_s(p, 4096, 0)

    other = _window((4096, 32, 1), prefix_tokens=4096, start_s=other_start_s)

    rows = gap.replay(p, (window, other), 4, "stage_always")
    second = rows.loc[(rows["window"] == 0) & (rows["turn"] == 1)].iloc[0]

    assert second["staged_used"] == joins
    if not joins:
        assert second["recompute_tokens"] == 12384
        assert second["wasted_s"] > 0


def test_predictor_prices_recompute_against_an_available_reactive_pull() -> None:
    p = spec.spec_parameters()
    history = tuple(_window((4096, 32, 0.05), start_s=10 * i) for i in range(21))
    probe = _window((8176, 8192, 0.05), (4096, 32, 0.05), start_s=210, prefix_tokens=16)

    pull = gap.replay(p, (*history, probe), 4, "predictive").iloc[-1]
    recompute = gap.replay(p, (*history, probe), 4, "predictive", force_recompute=True).iloc[-1]

    assert pull["staged_used"]
    assert not recompute["staged"]
    assert recompute["offload"]
    assert recompute["handle_tokens"] == 8192


def test_predictor_scores_history_without_seeing_the_current_outcome() -> None:
    p = spec.spec_parameters()
    history = tuple(_window((4096, 32, 1.0), start_s=10 * i) for i in range(21))
    short = _window((100, 32, 0.1), start_s=210)
    long = _window((4096, 32, 1.0), start_s=210)

    short_result = gap.replay(p, (*history, short), 4, "predictive").iloc[-1]
    long_result = gap.replay(p, (*history, long), 4, "predictive").iloc[-1]

    assert short_result["staged"] and long_result["staged"]
    assert not short_result["staged_used"] and long_result["staged_used"]


def test_reference_predictor_only_uses_tool_names_visible_at_launch() -> None:
    p = spec.spec_parameters()
    short = tuple(_window((64, 32, 1), start_s=10 * i) for i in range(21))
    examples = (_window((4096, 32, 1), start_s=10 * i) for i in range(21, 42))
    long = tuple(replace(w, resumes=(replace(w.resumes[0], tools=("Late",)),)) for w in examples)
    probe = _window((4096, 32, 1), start_s=420)

    probe = replace(
        probe,
        resumes=(replace(probe.resumes[0], tools=("Read", "Late"), tool_emission_offsets_s=(0.0, 0.5)),),
    )

    before = gap.replay(p, (*short, *long, probe), 4, "predictive", prediction_s=0.25)
    at = gap.replay(p, (*short, *long, probe), 4, "predictive", prediction_s=0.5)
    delayed = replace(probe, resumes=(replace(probe.resumes[0], prefix_ready_offset_s=0.5),))
    after_readiness = gap.replay(p, (*short, *long, delayed), 4, "predictive", prediction_s=0.25)

    assert not before.iloc[-1]["staged"]
    assert at.iloc[-1]["staged_used"]
    assert after_readiness.iloc[-1]["staged_used"]


def test_replay_reserves_one_output_slot_at_the_caller_context_limit() -> None:
    p = replace(spec.spec_parameters(), context_limit_tokens=20_000)
    fits = _window((1, 1, 1), prefix_tokens=19_998)
    fills_context = _window((1, 0, 1), prefix_tokens=19_999)

    assert len(gap.replay(p, (fits,), 4, "reactive")) == 1
    with pytest.raises(ValueError, match="context-fitting"):
        gap.replay(p, (fills_context,), 4, "reactive")


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"prefix_tokens": -1}, "token counts"),
        ({"append_tokens": 1.5}, "token counts"),
        ({"output_tokens": True}, "token counts"),
        ({"wait_s": float("inf")}, "tool waits"),
        ({"wait_s": -1}, "tool waits"),
        ({"prefix_ready_offset_s": inf}, "prefix readiness offsets"),
        ({"prefix_ready_offset_s": "1"}, "prefix readiness offsets"),
        ({"tools": ("",)}, "tool names"),
    ],
)
def test_replay_rejects_invalid_resume_fields(update: dict, message: str) -> None:
    window = _window((4096, 32, 1))
    bad = replace(window, resumes=(replace(window.resumes[0], **update),))
    with pytest.raises(ValueError, match=message):
        gap.replay(spec.spec_parameters(), (bad,), 4, "reactive")


def test_cli_writes_all_reference_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trace = tmp_path / "reference.jsonl"

    _built = []

    for index, prompt_tokens in enumerate((8160, 12288, 12448)):
        _fields = {"provider": "test", "session_id": "test", "round_index": index, "output_tokens": 32}

        _fields["input_tokens_total"] = prompt_tokens
        _fields["current_tool_result_count"] = int(index > 0)
        _fields["current_user_message_count"] = 0

        _fields["tools"] = [
            {
                "tool_name": "Read",
                "tool_call_id": f"call-{index}",
                "emitted_at": f"2026-01-01T00:00:0{index}Z",
                "result_at": f"2026-01-01T00:00:0{index + 1}Z",
            }
        ]

        _fields.update(
            {"timing_events": [{"event_type": "tool_result", "tool_call_id": f"call-{index - 1}"}] if index else []}
        )

        _built.append(_fields)

    rows = _built

    trace.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    out = tmp_path / "reports"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gap",
            "--tracelab",
            str(trace),
            "--output-dir",
            str(out),
            "--stage-mode",
            "recompute",
            "--prediction-s",
            "0.5",
        ],
    )

    exact_thresholds = gap.exact_thresholds
    computed = {}

    def track(p: cost.Parameters, b: int, *args) -> list[int | None]:
        assert b not in computed
        result = exact_thresholds(p, b, *args)
        computed[b] = result[0]
        return result

    monkeypatch.setattr(gap, "exact_thresholds", track)

    write_reports = gap.gap_reports.write_reports

    def check_thresholds(*args, reference_thresholds: dict[int, int | None], **kwargs) -> None:
        assert reference_thresholds == computed
        write_reports(*args, reference_thresholds=reference_thresholds, **kwargs)

    monkeypatch.setattr(gap.gap_reports, "write_reports", check_thresholds)

    gap.main()

    assert tuple(computed) == spec.LOADS

    assert {file.name for file in out.iterdir()} == {
        "resumes_tracelab.csv",
        "gap_tracelab.csv",
        "F-M1_workload.png",
        "F-M4_win_region.png",
        "F-M5_policy_gaps.png",
        "predictor_requirement_tracelab.csv",
        "F-M6_predictor_requirement.png",
    }
