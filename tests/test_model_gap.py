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
from analysis.model.tracelab import ReplayWindow, ToolResume, TraceLab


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


def test_late_staging_charges_only_unfinished_refresh() -> None:
    p = spec.spec_parameters()
    window = _window((4096, 32, 0.03))
    row = gap.replay(p, (window,), 4, "oracle", prediction_s=0.01).iloc[0]
    assert row["staged_used"]
    assert row["exposed_s"] == pytest.approx(cost.prefill_s(p, 8192, 0) - 0.02)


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


def test_oracle_does_not_launch_if_unaligned_tail_erases_inline_savings() -> None:
    p = spec.spec_parameters()
    tail = p.block_tokens - 1
    r = cost.Resume(4096, 8192 + tail, 4, spec.X_EVAL_TOKENS)
    window = _window((r.append_tokens, 32, 1), prefix_tokens=r.prefix_tokens)
    ready_s = cost.offload_cost(p, r).total_s
    tail_s = cost.offload_cost(p, r, prefill_tail_tokens=tail).total_s - ready_s
    ideal_savings = cost.inline_cost(p, r).total_s - ready_s
    p = replace(p, round_trip_s=p.round_trip_s + ideal_savings - tail_s / 2)

    oracle = gap.replay(p, (window,), 4, "oracle").iloc[0]
    staged = gap.replay(p, (window,), 4, "stage_always").iloc[0]

    assert oracle["long"] and not oracle["offload"]
    assert not oracle["staged"]
    assert staged["staged_used"]
    assert staged["cost_s"] - oracle["cost_s"] == pytest.approx(tail_s / 2, abs=1e-12)


def test_oracle_skips_recompute_when_wait_cannot_beat_an_available_pull() -> None:
    p = spec.spec_parameters()
    window = _window((4096, 8000, 1), (4096, 32, 0.01))
    oracle = gap.replay(p, (window,), 4, "oracle", force_recompute=True).iloc[1]
    reactive = gap.replay(p, (window,), 4, "reactive", force_recompute=True).iloc[1]
    assert oracle["long"]
    assert not oracle["staged"]
    assert oracle["cost_s"] == pytest.approx(reactive["cost_s"])
    assert reactive["counterfactual_gain_s"] < 0
    assert reactive["counterfactual_effect_s"] == reactive["counterfactual_gain_s"]


@pytest.mark.parametrize("prediction_s", [0.01, 1.0])
def test_no_counterfactual_gain_or_waste_if_prediction_is_too_late(prediction_s: float) -> None:
    window = _window((4096, 32, 0.01), (64, 32, 0.01))
    rows = gap.replay(spec.spec_parameters(), (window,), 4, "reactive", prediction_s=prediction_s)
    assert (rows[["counterfactual_gain_s", "counterfactual_waste_s", "counterfactual_effect_s"]] == 0).all().all()


def test_no_counterfactual_gain_or_waste_if_there_is_no_work_at_launch() -> None:
    window = _window((64, 32, 1), prefix_tokens=0)
    row = gap.replay(spec.spec_parameters(), (window,), 4, "reactive").iloc[0]
    assert row["counterfactual_gain_s"] == row["counterfactual_waste_s"] == row["counterfactual_effect_s"] == 0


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
    transfer_weight = 4 * spec.SPEC_WASTE_SLOWDOWN + spec.SPEC_LINK_UTILIZATION
    assert row["handle_tokens"] == 0
    assert row["recompute_tokens"] == output_tokens
    assert row["counterfactual_gain_s"] == pytest.approx(row["cost_s"] - staged.total_s)
    assert row["counterfactual_waste_s"] == pytest.approx(launch_work.transfer_s * transfer_weight)


def test_counterfactual_does_not_consume_a_live_return_handle() -> None:
    p = spec.spec_parameters()
    window = _window((4096, 96, 1), (4096, 32, 1))

    row = gap.replay(p, (window,), 4, "reactive").iloc[1]

    assert row["handle_tokens"] == 96
    assert row["recompute_tokens"] == 0
    assert row["counterfactual_gain_s"] == pytest.approx(cost.transfer_s(p, 96))


def test_counterfactual_charges_waste_when_classifier_positive_work_goes_unused() -> None:
    window = _window((600, 32, 1))
    p = spec.spec_parameters()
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


def test_recompute_warmup_does_not_consume_handle() -> None:
    p = spec.spec_parameters()
    window = _window((4096, 100, 1), (64, 32, 1))
    pulled = gap.replay(p, (window,), 4, "stage_always").iloc[1]
    recomputed = gap.replay(p, (window,), 4, "stage_always", force_recompute=True).iloc[1]
    assert pulled["handle_tokens"] == 0
    assert recomputed["handle_tokens"] == 100 % p.block_tokens


@pytest.mark.parametrize("policy", ["stage_always", "oracle"])
def test_interleaved_stage_evicts_older_prefix(policy: str) -> None:
    p = replace(spec.spec_parameters(), p_capacity_tokens=8192)
    first = _window((4096, 32, 3))
    other = _window((4096, 32, 1), start_s=1)
    rows = gap.replay(p, (first, other), 4, policy).set_index("window")
    assert rows.loc[0, "staged"]
    assert not rows.loc[0, "staged_used"]
    assert rows.loc[0, "recompute_tokens"] == 8192
    assert rows.loc[1, "staged_used"]


def test_equal_time_replay_is_stable_under_window_permutation() -> None:
    p = replace(spec.spec_parameters(), p_capacity_tokens=8192)
    first = _window((4096, 32, 1))
    second = _window((6200, 32, 1))

    forward = gap.replay(p, (first, second), 4, "stage_always")
    reverse = gap.replay(p, (second, first), 4, "stage_always")

    assert forward["window"].tolist() == [0, 1]
    assert reverse["window"].tolist() == [1, 0]
    assert forward["staged_used"].tolist() == [False, True]
    pd.testing.assert_frame_equal(forward.drop(columns="window"), reverse.drop(columns="window"))


def test_equal_time_cache_update_is_visible_at_tool_return() -> None:
    p = replace(spec.spec_parameters(), p_capacity_tokens=8192)
    first = _window((4096, 32, 1 + cost.prefill_s(p, 4096, 0)))
    second = _window((4096, 32, 1), prefix_tokens=4096, start_s=1)

    rows = gap.replay(p, (first, second), 4, "stage_always")

    assert rows["staged_used"].tolist() == [False, True]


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


def test_zero_duration_pull_refreshes_cache_before_handle_expires() -> None:
    p = replace(spec.spec_parameters(), link_bytes_per_s=inf)
    window = _window((4096, 96, 1), (4096, 32, spec.SPEC_HANDLE_TTL_S + 1))

    staged = gap.replay(p, (window,), 4, "stage_always").iloc[1]
    reactive = gap.replay(p, (window,), 4, "reactive").iloc[1]

    assert staged["staged_used"]
    assert staged["recompute_tokens"] == 0
    assert reactive["counterfactual_gain_s"] > 0


def test_predictor_does_not_credit_short_wait_history_to_long_outputs() -> None:
    history = gap._History(1000)
    for _ in range(11):
        history.observe(_window((1000, 32, 0.01)).resumes[0])
        history.observe(_window((100, 32, 1.0)).resumes[0])
    assert not history.decide(("Read",), stage_s=1, prediction_s=0, waste_s=0.2)


def test_predictor_target_is_distinct_from_actual_prefix_route() -> None:
    p = spec.spec_parameters()
    rows = gap.replay(p, (_window((600, 32, 1)),), 4, "reactive")
    assert rows.iloc[0]["predictor_target"]
    assert not rows.iloc[0]["long"]


def test_reference_predictor_learns_only_after_tool_return() -> None:
    p = spec.spec_parameters()
    windows = tuple(_window((4096, 32, 1), start_s=10 * i) for i in range(22))
    rows = gap.replay(p, windows, 4, "predictive")
    assert rows["staged"].tolist() == [False] * 21 + [True]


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

    assert not before.iloc[-1]["staged"]
    assert at.iloc[-1]["staged_used"]


def test_equal_time_tool_return_is_visible_to_predictor_launch() -> None:
    p = spec.spec_parameters()
    history = tuple(_window((4096, 32, 1), start_s=10 * i) for i in range(21))
    probe = _window((4096, 32, 1), start_s=201)

    rows = gap.replay(p, (probe, *history), 4, "predictive")

    assert rows["staged"].tolist() == [False] * 21 + [True]


def test_reference_predictor_never_stages_if_long_threshold_is_unreachable() -> None:
    p = spec.spec_parameters()
    windows = tuple(_window((4096, 32, 1), start_s=10 * i) for i in range(22))
    rows = gap.replay(p, windows, 0, "predictive")
    assert not rows["staged"].any()


def test_replay_rejects_discontinuous_token_prefix() -> None:
    p = spec.spec_parameters()
    window = _window((4096, 32, 1), (256, 32, 1))
    bad = replace(window, resumes=(window.resumes[0], replace(window.resumes[1], prefix_tokens=100)))
    with pytest.raises(ValueError, match="contiguous"):
        gap.replay(p, (bad,), 4, "reactive")


@pytest.mark.parametrize(
    "field, value",
    [
        ("prefix_tokens", -1),
        ("append_tokens", 0),
        ("append_tokens", 1.5),
        ("output_tokens", float("nan")),
        ("output_tokens", 0.5),
        ("output_tokens", True),
    ],
)
def test_replay_rejects_invalid_token_counts(field: str, value: int | float) -> None:
    window = _window((4096, 32, 1))
    bad = replace(window, resumes=(replace(window.resumes[0], **{field: value}),))
    with pytest.raises(ValueError, match="token counts"):
        gap.replay(spec.spec_parameters(), (bad,), 4, "reactive")


@pytest.mark.parametrize("wait_s", ["1", True, float("inf"), -1])
def test_replay_rejects_invalid_tool_waits(wait_s: object) -> None:
    window = _window((4096, 32, 1))
    bad = replace(window, resumes=(replace(window.resumes[0], wait_s=wait_s),))
    with pytest.raises(ValueError, match="tool waits"):
        gap.replay(spec.spec_parameters(), (bad,), 4, "reactive")


def test_replay_rejects_empty_tool_names() -> None:
    window = _window((4096, 32, 1))
    bad = replace(window, resumes=(replace(window.resumes[0], tools=("",)),))
    with pytest.raises(ValueError, match="tool names"):
        gap.replay(spec.spec_parameters(), (bad,), 4, "reactive")


@pytest.mark.parametrize("offsets", [[0.0, 0.5], (0.0,), (0.0, 2.0), (0.0, inf), (False, 0.5), (-0.5, 0.0), (0.1, 0.5)])
def test_replay_rejects_invalid_tool_emission_offsets(offsets: object) -> None:
    window = _window((4096, 32, 1))
    turn = replace(window.resumes[0], tools=("Read", "Late"), tool_emission_offsets_s=offsets)
    bad = replace(window, resumes=(turn,))
    with pytest.raises(ValueError, match="tool emission offsets"):
        gap.replay(spec.spec_parameters(), (bad,), 4, "predictive")


@pytest.mark.parametrize("linked", [False, True])
def test_cli_rejects_a_report_that_would_overwrite_the_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linked: bool
) -> None:
    destination = tmp_path / "resumes_tracelab.csv"
    trace = tmp_path / "reference.jsonl" if linked else destination
    original = b'{"sentinel": true}\n'
    trace.write_bytes(original)
    if linked:
        destination.hardlink_to(trace)

    def unexpected_read(*_: object) -> None:
        pytest.fail("the CLI read the trace before rejecting the output collision")

    monkeypatch.setattr(gap, "read_tracelab", unexpected_read)
    monkeypatch.setattr(sys, "argv", ["gap", "--tracelab", str(trace), "--output-dir", str(tmp_path)])

    with pytest.raises(SystemExit) as exc:
        gap.main()

    assert exc.value.code == 2
    assert trace.read_bytes() == original
    assert set(tmp_path.iterdir()) == {trace, destination}


def test_cli_rejects_a_report_that_would_overwrite_the_model_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = tmp_path / "model.json"
    snapshot.write_text("model")
    destination = tmp_path / "resumes_tracelab.csv"
    destination.hardlink_to(snapshot)
    monkeypatch.setattr(spec, "MODEL_SNAPSHOT", snapshot)
    trace = tmp_path / "trace.jsonl"
    monkeypatch.setattr(sys, "argv", ["gap", "--tracelab", str(trace), "--output-dir", str(tmp_path)])

    with pytest.raises(SystemExit) as exc:
        gap.main()

    assert exc.value.code == 2
    assert snapshot.read_text() == "model"


def test_cli_report_generation_failure_does_not_publish_partial_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = tmp_path / "reports"
    out.mkdir()
    previous = out / "resumes_tracelab.csv"
    previous.write_text("previous")
    monkeypatch.setattr(gap, "read_tracelab", lambda *_: TraceLab((), (), (_window((4096, 32, 1)),)))
    monkeypatch.setattr(sys, "argv", ["gap", "--tracelab", str(tmp_path / "trace.jsonl"), "--output-dir", str(out)])

    def fail(staged: Path, *_: object, **__: object) -> None:
        (staged / previous.name).write_text("new")
        raise RuntimeError("report generation failed")

    monkeypatch.setattr(gap.gap_reports, "write_reports", fail)

    with pytest.raises(RuntimeError, match="report generation failed"):
        gap.main()

    assert previous.read_text() == "previous"
    assert set(out.iterdir()) == {previous}


def test_cli_writes_all_reference_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trace = tmp_path / "reference.jsonl"
    rows = [
        {
            "provider": "test",
            "session_id": "test",
            "round_index": index,
            "input_tokens_total": prompt_tokens,
            "output_tokens": 32,
            "current_tool_result_count": int(index > 0),
            "current_user_message_count": 0,
            "tools": [{"tool_name": "Read", "emitted_at": "2026-01-01T00:00:00Z", "result_at": "2026-01-01T00:00:01Z"}],
        }
        for index, prompt_tokens in enumerate((8160, 12288, 12448))
    ]
    trace.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    out = tmp_path / "reports"
    monkeypatch.setattr(sys, "argv", ["gap", "--tracelab", str(trace), "--output-dir", str(out)])

    gap.main()

    assert {file.name for file in out.iterdir()} == {
        "resumes_tracelab.csv",
        "gap_tracelab.csv",
        "F-M1_workload.png",
        "F-M4_win_region.png",
        "F-M5_policy_gaps.png",
        "predictor_requirement_tracelab.csv",
        "F-M6_predictor_requirement.png",
    }
