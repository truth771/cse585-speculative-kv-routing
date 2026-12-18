"""Verify the proxy's published threshold and empirical staging calculations."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest

from analysis.model import cost as model_cost
from analysis.model import routing_table, spec
from common.config import REPO_ROOT
from proxy.cost import CostModel, StageInputs, warmup_admission_reason
from proxy.policies.base import OracleTruth, ToolEvent, ValidatedRequest
from proxy.policies.oracle import Oracle
from proxy.records import Reason, StageState, stage_progress

_SMALL_TABLE = """\
objective: completion_time
params: spec
model_revision: 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
x_eval_tokens: 16384
transfer:
  tau_x_s: 0.0
  b_x_bytes_per_s: 3.2e10
  kappa_bytes_per_token: 114688
  theta_r_tokens: 64
recompute:
  t_rc0_s_per_token: 2.45e-5
  t_rc1_s_per_token_per_context_token: 1.53e-9
t_miss_grid_s: [0.0, 0.029, 0.252]
by_b:
  - b: 0
"""

_SMALL_TABLE += """\
    l_star_tokens: [.inf, .inf, .inf]
    c_w_x: 0.02
    c_w_rc: 0.31
  - b: 4
    l_star_tokens: [540, 690, 2690]
    c_w_x: 0.20
    c_w_rc: 0.31
  - b: 16
    l_star_tokens: [1120, 1150, 1560]
    c_w_x: 0.76
    c_w_rc: 0.31
"""

_TRANSFER_S_PER_TOKEN = 114688 / 3.2e10
_PUBLISHED_TABLE = REPO_ROOT / "analysis" / "model" / "thresholds.yaml"


def _recompute_s(tokens: int, prefix_tokens: int = 16384) -> float:
    return tokens * (2.45e-5 + 1.53e-9 * (prefix_tokens - tokens / 2))


def _load(tmp_path: Path, text: str) -> CostModel:
    path = tmp_path / "thresholds.yaml"
    path.write_text(text, encoding="utf-8")
    return CostModel.load(path)


@pytest.fixture(scope="module")
def cost() -> CostModel:
    return CostModel.load(_PUBLISHED_TABLE)


@pytest.mark.parametrize(
    ("b", "staged", "pulled", "recomputed"),
    [(4, 452, 485, 2542), (16, 810, 819, 1273)],
)
def test_worked_thresholds(cost: CostModel, b: int, staged: int, pulled: int, recomputed: int) -> None:
    assert cost.theta_r_tokens == 64
    assert cost.final_thresholds(b, 0, 0) == (staged, staged)
    assert cost.final_thresholds(b, 8192, 0) == (staged, pulled)
    assert cost.final_thresholds(b, 0, 8192) == (staged, recomputed)


@pytest.mark.parametrize(("handle_tokens", "recompute_tokens"), routing_table.WORKED_PREFIX_CASES)
def test_missing_prefix_time_matches_the_published_exact_cost(
    cost: CostModel, handle_tokens: int, recompute_tokens: int
) -> None:
    p, _ = spec.load_spec()
    exact_s = model_cost.prefix_work(p, spec.X_EVAL_TOKENS, handle_tokens, recompute_tokens).total_s
    assert cost.staging_cost(4, handle_tokens, recompute_tokens)[0] == pytest.approx(exact_s, rel=1e-12)


def test_missing_span_longer_than_the_reference_prefix_extends_it(cost: CostModel) -> None:
    p, _ = spec.load_spec()
    exact_s = model_cost.prefix_work(p, 24576, 0, 24576).total_s
    assert cost.staging_cost(4, 0, 24576)[0] == pytest.approx(exact_s, rel=1e-12)


def test_published_rows_define_low_load_and_clamp_above(cost: CostModel) -> None:
    assert cost.batch_sizes == tuple(range(17))
    assert cost.final_thresholds(0, 8192, 0) == (math.inf, math.inf)
    assert [cost.final_thresholds(b, 0, 0)[0] for b in (1, 2, 3)] == [764, 516, 460]
    assert cost.final_thresholds(32, 8192, 0) == (810, 819)
    assert not cost.should_stage(StageInputs(0, 8192, 0, 1, (1.0,)))[0]


def test_infinite_threshold_stays_infinite_between_grid_points(tmp_path: Path) -> None:
    text = _SMALL_TABLE.replace("0.029", str(8192 * _TRANSFER_S_PER_TOKEN)).replace(
        "[540, 690, 2690]", "[540, 690, .inf]"
    )
    cost = _load(tmp_path, text)

    assert cost.final_thresholds(0, 0, 0) == (math.inf, math.inf)
    assert cost.final_thresholds(2, 0, 0) == (math.inf, math.inf)
    assert cost.final_thresholds(4, 0, 0) == (540, 540)
    assert cost.final_thresholds(4, 8192, 0) == (540, 690)
    assert cost.final_thresholds(4, 8193, 0) == (540, math.inf)
    assert cost.final_thresholds(16, 0, 0) == (1120, 1120)


def test_staging_cost_interpolates_waste_and_respects_the_recompute_cutoff(tmp_path: Path) -> None:
    cost = _load(tmp_path, _SMALL_TABLE.replace("tau_x_s: 0.0", "tau_x_s: 0.001"))
    rc_s = _recompute_s(64)
    assert cost.staging_cost(10, 0, 0) == (0.0, 0.0)
    assert cost.staging_cost(10, 63, 1) == pytest.approx((rc_s, 0.31 * rc_s))

    pull_s = 0.001 + 64 * _TRANSFER_S_PER_TOKEN
    assert cost.staging_cost(10, 64, 64) == pytest.approx((pull_s + rc_s, 0.48 * pull_s + 0.31 * rc_s))
    both_s = _recompute_s(128)
    assert cost.staging_cost(10, 64, 64, "recompute") == pytest.approx((both_s, 0.31 * both_s))


@pytest.mark.parametrize(
    ("b", "m_h", "m_r", "limit"),
    [(4, 8192, 0, 0.17), (16, 8192, 0, 0.43), (4, 0, 8192, 0.24), (16, 0, 8192, 0.24)],
)
def test_worked_staging_conditions(cost: CostModel, b: int, m_h: int, m_r: int, limit: float) -> None:
    inputs = StageInputs(b, m_h, m_r, limit - 0.01, (1.0,))
    assert cost.should_stage(inputs) == (False, "below_threshold")
    assert cost.should_stage(replace(inputs, p_long=limit + 0.01)) == (True, "staged")

    stage_s, waste_s = cost.staging_cost(b, m_h, m_r)
    exact_limit = waste_s / (waste_s + stage_s)
    assert not cost.should_stage(replace(inputs, p_long=exact_limit))[0]


def test_staging_uses_partial_wait_coverage_and_predictor_delay(cost: CostModel) -> None:
    stage_s, _ = cost.staging_cost(4, 8192, 0)
    inputs = StageInputs(4, 8192, 0, 0.25, (0.0, 1.5 * stage_s), t_pred_s=0.5 * stage_s)
    assert cost.should_stage(inputs) == (False, "wait_too_short")
    assert cost.should_stage(replace(inputs, p_long=0.30)) == (True, "staged")
    assert cost.should_stage(replace(inputs, waits_s=())) == (False, "cold_start")
    assert cost.should_stage(replace(inputs, m_h=0)) == (False, "m_zero")


def test_recompute_warmup_must_beat_the_faster_reactive_pull(cost: CostModel) -> None:
    pull_s, _ = cost.staging_cost(4, 8192, 0)
    recompute_s, _ = cost.staging_cost(4, 8192, 0, "recompute")
    inputs = StageInputs(4, 8192, 0, 1.0, (recompute_s - 2 * pull_s,), mode="recompute")
    assert cost.should_stage(inputs) == (False, "wait_too_short")
    assert cost.should_stage(replace(inputs, waits_s=(recompute_s - 0.5 * pull_s,))) == (True, "staged")

    assert cost.should_stage(replace(inputs, waits_s=(recompute_s,), p_long=0.5)) == (False, "below_threshold")


def test_oracle_stages_at_staged_threshold_with_exposed_warmup(cost: CostModel) -> None:
    oracle = Oracle(cost)
    m_h = 8192
    expected_threshold = 452
    staged, unstaged = cost.final_thresholds(4, m_h, 0)
    assert staged == expected_threshold < unstaged

    stage_s, _ = cost.staging_cost(4, m_h, 0)
    truth = OracleTruth(expected_threshold, stage_s / 2)
    event = ToolEvent(categories=("cat",), b=4, m_h=m_h, m_r=0, mode="pull", oracle=truth)

    # At the staged break-even length, exposed warm-up favors inline decode,
    # but the specified heuristic compares staging against unstaged offload.
    decision = oracle.decide_staging(event)
    assert decision.stage and decision.reason == "staged"
    assert decision.p_long == 1 and decision.wait_cover_prob == 0
    req = ValidatedRequest("resume", truth.new_tokens, m_h=m_h, b=4)
    assert oracle.route(req).label == "D"

    assert oracle.route(replace(req, staging_state=StageState.INFLIGHT)).label == "Pstaged>D"


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("completion_time", "resume_time", "objective"),
        ("[0.0, 0.029, 0.252]", "[0.0, 0.029, 0.029]", "strictly increasing"),
        ("[0.0, 0.029, 0.252]", "[0.001, 0.029, 0.252]", "start at zero"),
        ("[540, 690, 2690]", "[540, 690]", "match t_miss_grid_s"),
        ("  - b: 0\n    l_star_tokens: [.inf, .inf, .inf]\n    c_w_x: 0.02\n    c_w_rc: 0.31\n", "", "start at b=0"),
        ("[540, 690, 2690]", "[540, .nan, 2690]", "l_star_tokens"),
        ("[540, 690, 2690]", "{540: a, 690: b, 2690: c}", "l_star_tokens must be a sequence"),
        ("[0.0, 0.029, 0.252]", "{0.0: a, 0.029: b, 0.252: c}", "t_miss_grid_s must be a sequence"),
        ("by_b:\n  - b: 0", "by_b:\n  - 0\n  - b: 0", "by_b must be a sequence of mappings"),
        ("b_x_bytes_per_s: 3.2e10", "b_x_bytes_per_s: 0", "must be positive"),
    ],
)
def test_rejects_invalid_cost_table(tmp_path: Path, old: str, new: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        _load(tmp_path, _SMALL_TABLE.replace(old, new))


def test_staging_validates_waits_before_returning_no_missing_prefix(cost: CostModel) -> None:
    with pytest.raises(ValueError, match="waits_s"):
        cost.should_stage(StageInputs(b=0, m_h=0, m_r=0, p_long=0.5, waits_s=(-1.0,)))


def test_warmup_admission_counts_reservations_and_missing_tokens() -> None:
    assert warmup_admission_reason(0, 1, 10, 0, reserved=1) is Reason.P_INFLIGHT_CAP
    assert warmup_admission_reason(1, 1, 10, 0) is Reason.P_INFLIGHT_CAP
    assert warmup_admission_reason(0, 1, 0, 0) is Reason.M_ZERO
    assert warmup_admission_reason(0, 1, 4, 0) is None


def test_stage_progress_follows_worker_status() -> None:
    assert stage_progress(None) is StageState.INFLIGHT
    assert stage_progress("ready") is StageState.READY
    assert stage_progress("failed") is StageState.FAILED
    assert stage_progress("skipped") is StageState.SKIPPED
    assert stage_progress("cancelled") is StageState.SKIPPED
