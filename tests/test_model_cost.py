"""Verify the spec model, its limit cases, and the published routing contract."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from math import inf, nan
from pathlib import Path
from stat import S_IMODE

import pytest
import yaml

from analysis.model import cost, solver, spec, thresholds
from deploy.capture_env import read_model_pin

ROOT = Path(__file__).parents[1]
PUBLISHED_TABLE = ROOT / "analysis/model/thresholds.yaml"
MODEL_SNAPSHOT = ROOT / "analysis/model/qwen3_1_7b.json"


@pytest.fixture(scope="module")
def p() -> cost.Parameters:
    return spec.spec_parameters()


def test_pinned_runtime_shape_matches_unique_checkpoint_weights(p: cost.Parameters) -> None:
    stored_elements = 4_063_479_808 // 2
    duplicate_tied_head_elements = 151_936 * 2_048

    assert p.model.parameters == stored_elements - duplicate_tied_head_elements
    assert p.model.kv_bytes_per_token == 114_688
    assert p.model.attention_flops_per_pair == 229_376


@pytest.mark.parametrize(
    ("victims", "decode_ms", "chunk_ms", "free_tokens", "slowdown", "stall_s", "saving_ms"),
    [(4, 21, 105, 380, 5.4, 0.85, 5), (16, 54, 104, 1050, 2.2, 0.58, 36)],
)
def test_section_3_decode_projection(
    p: cost.Parameters,
    victims: int,
    decode_ms: float,
    chunk_ms: float,
    free_tokens: int,
    slowdown: float,
    stall_s: float,
    saving_ms: float,
) -> None:
    prefix_tokens = spec.X_EVAL_TOKENS
    long = cost.Resume(prefix_tokens, prefix_tokens, victims, prefix_tokens)
    short = replace(long, append_tokens=512)

    assert cost.decode_s(p, long) * 1000 == pytest.approx(decode_ms, abs=0.5)
    assert cost.iteration_s(p, replace(long, append_tokens=p.budget_tokens - victims)) * 1000 == pytest.approx(
        chunk_ms, abs=0.5
    )
    assert cost.free_tokens(p, long) == pytest.approx(free_tokens, abs=2)
    assert cost.decode_slowdown(p, long) == pytest.approx(slowdown, abs=0.05)
    assert cost.inline_cost(p, long).victim_s / victims == pytest.approx(stall_s, abs=0.005)

    saving_s = cost.offload_cost(p, short).total_s - cost.inline_cost(p, short).total_s
    assert saving_s * 1000 == pytest.approx(saving_ms, abs=0.5)


@pytest.mark.parametrize(
    ("handle_tokens", "recompute_tokens", "miss_ms", "staged_ms"),
    [(8192, 0, 29, 207), (32768, 0, 117, 365), (0, 8192, 252, 207), (0, 32768, 1624, 365)],
)
def test_section_3_staging_projection(
    p: cost.Parameters, handle_tokens: int, recompute_tokens: int, miss_ms: float, staged_ms: float
) -> None:
    r = cost.Resume(4096, handle_tokens + recompute_tokens, 4, 16384)
    work = cost.prefix_work(p, r.prefix_tokens, handle_tokens, recompute_tokens)
    ready = cost.offload_cost(p, r)
    reactive = cost.offload_cost(p, r, work.total_s)

    assert work.total_s * 1000 == pytest.approx(miss_ms, abs=0.5)
    assert ready.resume_s * 1000 == pytest.approx(staged_ms, abs=0.5)
    assert reactive.resume_s - ready.resume_s == pytest.approx(work.total_s)


@pytest.mark.parametrize(("victims", "worked_tokens"), [(4, [537, 690, 2691]), (16, [1115, 1152, 1559])])
def test_section_7_exact_thresholds(p: cost.Parameters, victims: int, worked_tokens: list[int]) -> None:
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


def test_zero_victims_equal_gpus_have_no_crossing_at_zero_prefix(p: cost.Parameters) -> None:
    assert solver.exact_thresholds(p, 0, 0, 0, [0.0]) == [None]


def test_chunked_cost_is_nondecreasing_in_append_at_fixed_prefix(p: cost.Parameters) -> None:
    appends_tokens = (1, 128, 1000, 2032, 2033, 2048, 2049, 4096, 16384)
    resumes = [cost.Resume(tokens, 16384, 16, 16384) for tokens in appends_tokens]
    for price in (cost.inline_cost, cost.offload_cost):
        times_s = [price(p, resume).total_s for resume in resumes]
        assert times_s == sorted(times_s)


def test_prefix_cost_is_nondecreasing_within_each_refresh_branch(p: cost.Parameters) -> None:
    for parts in (
        [(h, 0) for h in (0, 1, 31, 63)],
        [(h, 8) for h in (64, 128, 4096)],
        [(128, m) for m in (0, 1, 2048, 2049, 8192)],
    ):
        times_s = [
            cost.prefix_work(p, 16384, handle_tokens, recompute_tokens).total_s
            for handle_tokens, recompute_tokens in parts
        ]
        assert times_s == sorted(times_s)


def test_subthreshold_handle_is_recomputed_and_not_transferred(p: cost.Parameters) -> None:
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


def test_staging_exposure_hides_only_time_available_after_prediction(p: cost.Parameters) -> None:
    work = cost.prefix_work(p, 16384, 0, 8192)
    assert cost.staging_exposure_s(work, 0.3, 0.1) == pytest.approx(work.total_s - 0.2)
    assert cost.staging_exposure_s(work, 1, 0.1) == 0


def test_staging_gain_includes_work_hidden_after_prediction(p: cost.Parameters) -> None:
    work = cost.prefix_work(p, 16384, 0, 8192)
    ready = cost.Resume(8192, 16384, 16, 16384)
    assert cost.staging_gain_s(p, ready, work, work, 0.3, 0.1) == pytest.approx(0.2)


def test_prefix_transfers_charge_victim_delay_even_when_hidden(p: cost.Parameters) -> None:
    p = replace(p, transfer_slowdown=0.046)
    r = cost.Resume(4096, 16384, 16, 16384)
    pull_s = cost.transfer_s(p, 8192)
    staged = cost.offload_cost(p, r, prefix_transfer_s=pull_s)
    ready = cost.offload_cost(p, r)
    assert staged.resume_s == ready.resume_s
    assert staged.victim_s - ready.victim_s == pytest.approx(r.victims * p.transfer_slowdown * pull_s)


@pytest.mark.parametrize("transfer_slowdown", [0.0, 0.046])
def test_accumulated_chunks_match_scalar_costs(p: cost.Parameters, transfer_slowdown: float) -> None:
    p = replace(p, transfer_slowdown=transfer_slowdown)
    prefix_tokens, victims = 16384, 16
    curve_s = cost.offload_advantages(p, prefix_tokens, victims, prefix_tokens)
    for append_tokens in (1, 2032, 2033, 2048, 2049, 16384, p.context_limit_tokens - prefix_tokens):
        r = cost.Resume(append_tokens, prefix_tokens, victims, prefix_tokens)
        assert curve_s[append_tokens - 1] == pytest.approx(
            cost.inline_cost(p, r).total_s - cost.offload_cost(p, r).total_s
        )


def test_threshold_does_not_precede_a_cheaper_inline_region(
    monkeypatch: pytest.MonkeyPatch, p: cost.Parameters
) -> None:
    p = replace(p, context_limit_tokens=6)
    monkeypatch.setattr(cost, "offload_advantages", lambda *_: [-1.0, 1.0, 2.0, -1.0, 1.0, 2.0])
    assert solver.exact_thresholds(p, 4, 0, 0, [0.0, 1.5, 3.0, 2.0]) == [5, 6, None, 6]


def test_threshold_has_no_crossing_when_prefix_fills_context(p: cost.Parameters) -> None:
    assert solver.exact_thresholds(p, 4, p.context_limit_tokens, 0, [0.0]) == [None]


@pytest.mark.parametrize("exposure_s", [nan, inf, -0.5, True, [0.0], "0.5"])
def test_threshold_rejects_invalid_exposures(p: cost.Parameters, exposure_s: float | list[float] | str) -> None:
    with pytest.raises(ValueError, match="exposures"):
        solver.exact_thresholds(p, 4, 0, 0, [exposure_s])  # type: ignore[list-item]


def test_published_yaml_matches_spec() -> None:
    assert yaml.safe_load(PUBLISHED_TABLE.read_text(encoding="utf-8")) == thresholds.routing_table()


def test_published_yaml_labels_the_pinned_spec_point() -> None:
    published = yaml.safe_load(PUBLISHED_TABLE.read_text(encoding="utf-8"))
    assert set(published) == {
        "objective",
        "params",
        "model_revision",
        "x_eval_tokens",
        "transfer",
        "recompute",
        "t_miss_grid_s",
        "by_b",
    }
    assert published["objective"] == "completion_time"
    assert published["params"] == "spec"
    assert ("Qwen/Qwen3-1.7B", published["model_revision"]) == read_model_pin(ROOT / "deploy/versions.lock")


def test_published_yaml_exposure_grid_covers_legal_proxy_inputs(p: cost.Parameters) -> None:
    published = yaml.safe_load(PUBLISHED_TABLE.read_text(encoding="utf-8"))
    grid_s = published["t_miss_grid_s"]
    transfer, recompute = published["transfer"], published["recompute"]
    assert grid_s[0] == 0
    assert all(upper_s > lower_s for lower_s, upper_s in zip(grid_s, grid_s[1:], strict=False))
    recompute_s_per_token = (
        recompute["t_rc0_s_per_token"] + recompute["t_rc1_s_per_token_per_context_token"] * published["x_eval_tokens"]
    )
    transfer_s_per_token = transfer["kappa_bytes_per_token"] / transfer["b_x_bytes_per_s"]
    assert grid_s[-1] >= max(
        cost.prefill_s(p, p.context_limit_tokens, 0),
        p.context_limit_tokens * max(recompute_s_per_token, transfer_s_per_token) + transfer["tau_x_s"],
    )


def test_published_yaml_threshold_rows_align_with_the_exposure_grid() -> None:
    published = yaml.safe_load(PUBLISHED_TABLE.read_text(encoding="utf-8"))
    assert [row["b"] for row in published["by_b"]] == sorted(set(spec.LOADS))
    for row in published["by_b"]:
        assert set(row) == {"b", "l_star_tokens", "c_w_x", "c_w_rc"}
        assert len(row["l_star_tokens"]) == len(published["t_miss_grid_s"])
        assert row["l_star_tokens"] == sorted(row["l_star_tokens"])
        assert all(type(tokens) is int and tokens > 0 for tokens in row["l_star_tokens"])


def test_routing_table_encodes_unreachable_as_context_limit(
    p: cost.Parameters, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(thresholds, "exact_thresholds", lambda *args: [None] * len(args[-1]))
    table = thresholds.routing_table()
    assert table["x_eval_tokens"] > 0
    assert all(tokens == p.context_limit_tokens for row in table["by_b"] for tokens in row["l_star_tokens"])


def test_routing_table_rejects_nonzero_transfer_slowdown(p: cost.Parameters, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(spec, "spec_parameters", lambda: replace(p, transfer_slowdown=0.5))
    with pytest.raises(ValueError, match="zero transfer slowdown"):
        thresholds.routing_table()


@pytest.mark.parametrize("with_trace", [False, True])
def test_cli_publishes_identical_yaml_with_or_without_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_trace: bool
) -> None:
    out = tmp_path / "reports"
    destination = tmp_path / "routing" / "thresholds.yaml"
    argv = ["thresholds", "--thresholds", str(destination), "--output-dir", str(out)]
    if with_trace:
        trace = tmp_path / "reference.jsonl"
        trace.write_text('{"newly_append_tokens": 128}\n', encoding="utf-8")
        argv.extend(("--tracelab", str(trace)))
    monkeypatch.setattr(sys, "argv", argv)

    thresholds.main()

    assert destination.read_bytes() == PUBLISHED_TABLE.read_bytes()
    if with_trace:
        assert {file.name for file in out.iterdir()} == {
            "F-M2_phi.png",
            "F-M3_exposure.png",
            "T-M2_constants.csv",
            "T-M4_grid.yaml",
            "T-M4_thresholds.csv",
            "projected_decode.csv",
            "projected_staging.csv",
            "tracelab_append_buckets.csv",
        }
    else:
        assert not out.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_snapshot_publication_preserves_existing_permissions(tmp_path: Path) -> None:
    destination = tmp_path / "thresholds.yaml"
    destination.write_text("old")
    destination.chmod(0o640)
    thresholds._publish_table(destination, thresholds.routing_table())
    assert S_IMODE(destination.stat().st_mode) == 0o640


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("hidden_size", None),
        ("intermediate_size", -1),
        ("vocab_size", 32.5),
        ("max_position_embeddings", True),
        ("tie_word_embeddings", "true"),
        ("attention_bias", 0),
        ("torch_dtype", "float32"),
    ],
)
def test_spec_rejects_malformed_snapshot_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, invalid_value: object
) -> None:
    snapshot = json.loads(MODEL_SNAPSHOT.read_text(encoding="utf-8"))
    if invalid_value is None:
        del snapshot[field]
    else:
        snapshot[field] = invalid_value
    (tmp_path / MODEL_SNAPSHOT.name).write_text(json.dumps(snapshot), encoding="utf-8")
    monkeypatch.setattr(spec, "__file__", str(tmp_path / "spec.py"))

    with pytest.raises(
        ValueError,
        match=field if field not in {"tie_word_embeddings", "attention_bias", "torch_dtype"} else "tied BF16",
    ):
        spec.spec_parameters()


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


def test_full_decode_budget_leaves_prefill_on_p_available(p: cost.Parameters) -> None:
    r = cost.Resume(1, 0, p.budget_tokens, 0)
    assert cost.offload_cost(p, r).resume_s > cost.decode_s(p, r)


@pytest.mark.parametrize("invalid_count", [nan, 2.5, True, -1])
def test_resume_rejects_invalid_append_count(invalid_count: int | float) -> None:
    with pytest.raises(ValueError, match="append_tokens"):
        cost.Resume(invalid_count, 0, 4, 0)  # type: ignore[arg-type]


def test_model_rejects_nonfinite_layer_count(p: cost.Parameters) -> None:
    with pytest.raises(ValueError, match="layers"):
        replace(p.model, layers=nan)  # type: ignore[arg-type]


def test_serving_point_rejects_fractional_budget(p: cost.Parameters) -> None:
    with pytest.raises(ValueError, match="budget_tokens"):
        replace(p, budget_tokens=64.5)  # type: ignore[arg-type]


@pytest.mark.parametrize("transfer_s", [nan, inf, -0.1])
def test_prefix_work_rejects_invalid_duration(transfer_s: float) -> None:
    with pytest.raises(ValueError, match="durations"):
        cost.PrefixWork(0, transfer_s, 0)


def test_prefix_work_rejects_noninteger_missing_handle_count(p: cost.Parameters) -> None:
    with pytest.raises(ValueError, match="handle_tokens"):
        cost.prefix_work(p, 1024, 64.5, 0)  # type: ignore[arg-type]
