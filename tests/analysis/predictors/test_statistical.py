"""Unit tests for Family A statistical and session-state predictors."""

from __future__ import annotations

import math

import numpy as np
import pytest

from analysis.predictors.base import LabeledTurn, TurnFeatures
from analysis.predictors.statistical import (
    BaselineEmpiricalPredictor,
    BetaShrinkagePredictor,
    EwmaRecencyPredictor,
    LogNormalPredictor,
    SessionMarkovPredictor,
)
from proxy.predictor import Estimate, Predictor


def _turn(
    categories: tuple[str | None, ...],
    *,
    session_id: str = "sess-0",
    turn_idx: int = 0,
    benchmark: str = "swebench-verified",
) -> TurnFeatures:
    return TurnFeatures(
        session_id=session_id,
        turn_idx=turn_idx,
        benchmark=benchmark,
        categories=categories,
        tool_calls=(),
    )


def test_baseline_empirical_parity_with_proxy_predictor() -> None:
    baseline = BaselineEmpiricalPredictor(min_history=20, default_p_long=0.0)
    proxy = Predictor(min_history=20, default_p_long=0.0)

    probes = [
        _turn(("bash",)),
        _turn(("git",)),
        _turn(("unknown",)),
        _turn(("bash", "git")),
        _turn(("git", "bash")),
        _turn(("bash", "bash")),
        _turn(("bash", None)),
        _turn((None,)),
    ]

    thresholds = (10.0, 100.0, 500.0, float("inf"))

    def assert_parity() -> None:
        for probe in probes:
            for threshold in thresholds:
                assert baseline.predict(probe, threshold) == proxy.predict(list(probe.categories), threshold)

    assert_parity()

    # Non-tool turns add to global waits only and keep n_global at zero.
    baseline.update(_turn((None,)), append_tokens=999, wait_s=0.2)
    proxy.update([None], append_tokens=999, wait_s=0.2)
    assert_parity()

    # Build 20 global tool observations (19 bash + 1 git); cold-start stays active at <= 20.
    for idx in range(19):
        turn = _turn(("bash",), turn_idx=idx)
        length = 50 if idx % 2 == 0 else 600
        wait = 0.5 + 0.1 * idx
        baseline.update(turn, append_tokens=length, wait_s=wait)
        proxy.update(["bash"], append_tokens=length, wait_s=wait)

    baseline.update(_turn(("git",), turn_idx=19), append_tokens=80, wait_s=2.5)
    proxy.update(["git"], append_tokens=80, wait_s=2.5)
    assert baseline.predict(_turn(("bash",)), 100.0) == Estimate(0.0, (), "default", 20)
    assert_parity()

    # Turn 21 is multi-tool: increments global history to 21, unlocking global fallback.
    multi_turn = _turn(("bash", "git"), turn_idx=20)
    baseline.update(multi_turn, append_tokens=700, wait_s=1.25)
    proxy.update(["bash", "git"], append_tokens=700, wait_s=1.25)

    est_global = baseline.predict(_turn(("bash",)), 100.0)
    assert est_global.source == "global"
    assert est_global.history_n == 21
    assert baseline.predict(_turn((None,)), 100.0) == Estimate(0.0, (), "default", 21)
    assert_parity()

    # Mixed (tool, None) turns also update global only and never category histories.
    baseline.update(_turn(("bash", None), turn_idx=21), append_tokens=900, wait_s=3.0)
    proxy.update(["bash", None], append_tokens=900, wait_s=3.0)
    assert_parity()

    # 20th single-tool bash turn still uses global; 21st transitions bash to category.
    baseline.update(_turn(("bash",), turn_idx=22), append_tokens=20, wait_s=0.4)
    proxy.update(["bash"], append_tokens=20, wait_s=0.4)
    assert baseline.predict(_turn(("bash",)), 100.0).source == "global"
    assert_parity()

    baseline.update(_turn(("bash",), turn_idx=23), append_tokens=800, wait_s=0.9)
    proxy.update(["bash"], append_tokens=800, wait_s=0.9)
    assert baseline.predict(_turn(("bash",)), 100.0).source == "category"
    assert baseline.predict(_turn(("git",)), 100.0).source == "global"
    assert_parity()


def test_baseline_empirical_ignores_invalid_waits_and_fit_offline() -> None:
    predictor = BaselineEmpiricalPredictor(min_history=1, default_p_long=0.25)
    assert predictor.predict(_turn(("cat",)), 100.0) == Estimate(0.25, (), "default", 0)

    turns = [
        LabeledTurn(_turn(("cat",), turn_idx=0), append_tokens=200, wait_s=None),
        LabeledTurn(_turn(("cat",), turn_idx=1), append_tokens=50, wait_s=-1.0),
        LabeledTurn(_turn(("cat",), turn_idx=2), append_tokens=300, wait_s=float("nan")),
        LabeledTurn(_turn(("cat",), turn_idx=3), append_tokens=400, wait_s=1.5),
    ]
    predictor.fit_offline(turns)

    est = predictor.predict(_turn(("cat",)), 100.0)
    assert est == Estimate(0.75, (1.5,), "category", 4)


def test_beta_shrinkage_smooth_below_min_history_and_category_ordering() -> None:
    predictor = BetaShrinkagePredictor(prior_strength=5.0, min_cat_waits=3, default_p_long=0.0)
    assert predictor.predict(_turn(("long_cmd",)), 500.0) == Estimate(0.0, (), "default", 0)

    # Even below min_history=20, predictions smoothly track global and category rates.
    for idx in range(6):
        predictor.update(_turn(("long_cmd",), turn_idx=idx), append_tokens=1200, wait_s=2.0)
        predictor.update(_turn(("short_cmd",), turn_idx=idx), append_tokens=30, wait_s=0.2)

    assert predictor.predict(_turn((None,)), 500.0) == Estimate(0.0, (), "default", 12)

    est_long = predictor.predict(_turn(("long_cmd",)), 500.0)
    est_short = predictor.predict(_turn(("short_cmd",)), 500.0)
    est_unseen = predictor.predict(_turn(("unseen",)), 500.0)

    assert est_long.source == "category"
    assert est_short.source == "category"
    assert est_unseen.source == "global"
    assert est_long.history_n == 6
    assert est_unseen.history_n == 12
    assert 0.0 < est_short.p_long < est_unseen.p_long < est_long.p_long < 1.0

    # Verify smooth convergence across small sample sizes (< 20) as category counts grow.
    prev_p = est_unseen.p_long
    for step in range(1, 15):
        predictor.update(_turn(("growing",), turn_idx=step), append_tokens=1000, wait_s=1.0)
        cur_p = predictor.predict(_turn(("growing",)), 500.0).p_long
        assert cur_p > prev_p
        prev_p = cur_p


def test_beta_shrinkage_wait_fallback_uses_min_cat_waits() -> None:
    predictor = BetaShrinkagePredictor(prior_strength=5.0, min_cat_waits=3)
    for idx in range(3):
        predictor.update(_turn(("other",), turn_idx=idx), append_tokens=50, wait_s=9.0)

    predictor.update(_turn(("cmd",), turn_idx=0), append_tokens=100, wait_s=1.0)
    predictor.update(_turn(("cmd",), turn_idx=1), append_tokens=100, wait_s=2.0)
    predictor.update(_turn(("cmd",), turn_idx=2), append_tokens=100, wait_s=None)

    est_before = predictor.predict(_turn(("cmd",)), 50.0)
    assert est_before.source == "category"
    assert est_before.history_n == 3
    assert est_before.waits_s == (9.0, 9.0, 9.0, 1.0, 2.0)

    predictor.update(_turn(("cmd",), turn_idx=3), append_tokens=100, wait_s=3.0)
    est_after = predictor.predict(_turn(("cmd",)), 50.0)
    assert est_after.waits_s == (1.0, 2.0, 3.0)


def test_ewma_recency_outweighs_stale_observations_after_shift() -> None:
    stale_to_long = EwmaRecencyPredictor(gamma=0.85, window_size=64, prior_weight=2.0)
    long_to_stale = EwmaRecencyPredictor(gamma=0.85, window_size=64, prior_weight=2.0)

    assert stale_to_long.predict(_turn(("bash",)), 500.0) == Estimate(0.0, (), "default", 0)

    for idx in range(40):
        stale_to_long.update(_turn(("bash",), turn_idx=idx), append_tokens=20, wait_s=0.1)
    for idx in range(10):
        stale_to_long.update(_turn(("bash",), turn_idx=40 + idx), append_tokens=1500, wait_s=1.5)

    for idx in range(10):
        long_to_stale.update(_turn(("bash",), turn_idx=idx), append_tokens=1500, wait_s=1.5)
    for idx in range(40):
        long_to_stale.update(_turn(("bash",), turn_idx=10 + idx), append_tokens=20, wait_s=0.1)

    est_recent_long = stale_to_long.predict(_turn(("bash",)), 500.0)
    est_recent_short = long_to_stale.predict(_turn(("bash",)), 500.0)

    # Unweighted empirical rate is 10/50 = 0.20 in both; EWMA separates them strongly.
    assert est_recent_long.p_long > 0.55
    assert est_recent_short.p_long < 0.15
    assert est_recent_long.p_long > est_recent_short.p_long

    # Bounded window_size drops observations older than the sliding capacity.
    bounded = EwmaRecencyPredictor(gamma=0.9, window_size=8, prior_weight=1.0)
    for idx in range(20):
        bounded.update(_turn(("bash",), turn_idx=idx), append_tokens=1000 if idx >= 12 else 10, wait_s=0.5)
    est_bounded = bounded.predict(_turn(("bash",)), 500.0)
    assert est_bounded.history_n == 8
    assert est_bounded.p_long > 0.9


def test_lognormal_monotonicity_and_convergence_to_empirical_moments() -> None:
    predictor = LogNormalPredictor(prior_strength=5.0, var_floor=0.25)
    assert predictor.predict(_turn(("bash",)), 500.0) == Estimate(0.0, (), "default", 0)

    # Seed global history with short calls so the category must overcome a low prior.
    for idx in range(10):
        predictor.update(_turn(("other",), turn_idx=idx), append_tokens=5, wait_s=0.1)

    rng = np.random.default_rng(7)
    raw_logs = rng.normal(loc=6.4, scale=0.95, size=600)
    samples = [max(0, round(math.expm1(val))) for val in raw_logs]

    early_p: float | None = None
    for idx, length in enumerate(samples):
        predictor.update(_turn(("bash",), turn_idx=idx), append_tokens=length, wait_s=0.5)
        if idx == 4:
            early_p = predictor.predict(_turn(("bash",)), 600.0).p_long

    assert early_p is not None

    # Verify monotonicity across zero, finite thresholds, and infinity.
    grid = (0.0, 1.0, 16.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, float("inf"))

    probs = [predictor.predict(_turn(("bash",)), threshold).p_long for threshold in grid]

    assert probs[0] == 1.0

    assert probs[-1] == 0.0

    for idx in range(len(probs) - 1):
        assert probs[idx] >= probs[idx + 1]

    for idx in range(1, len(probs) - 2):
        assert probs[idx] > probs[idx + 1]

    # Verify convergence toward the empirical log-space mean and variance.
    log_vals = np.log1p(np.asarray(samples, dtype=np.float64))
    emp_mu = float(np.mean(log_vals))
    emp_std = float(np.sqrt(max(0.25, float(np.var(log_vals)))))

    for threshold in (100.0, 300.0, 600.0, 1500.0, 3000.0):
        z = (math.log1p(threshold) - emp_mu) / emp_std
        expected_tail = 0.5 * math.erfc(z / math.sqrt(2.0))
        actual_tail = predictor.predict(_turn(("bash",)), threshold).p_long
        assert actual_tail == pytest.approx(expected_tail, abs=0.015)

    # At the empirical geometric median threshold, probability is close to 0.5 and well above early shrinkage.
    median_threshold = math.expm1(emp_mu)
    assert predictor.predict(_turn(("bash",)), median_threshold).p_long == pytest.approx(0.5, abs=0.02)
    assert predictor.predict(_turn(("bash",)), 600.0).p_long > early_p


def test_session_markov_isolation_and_within_session_momentum() -> None:
    pred_a = SessionMarkovPredictor(session_decay=0.7, session_prior_weight=1.5, same_cat_boost=2.0)
    pred_b = SessionMarkovPredictor(session_decay=0.7, session_prior_weight=1.5, same_cat_boost=2.0)

    # Initialize both predictors with identical cross-session history.
    for pred in (pred_a, pred_b):
        for idx in range(6):
            length = 20 if idx % 2 == 0 else 1200
            pred.update(_turn(("bash",), session_id="baseline", turn_idx=idx), append_tokens=length, wait_s=0.5)

    # Swap which session gets long vs short turns so cross-session counts stay identical.
    for idx in range(4):
        pred_a.update(_turn(("bash",), session_id="s1", turn_idx=idx), append_tokens=1500, wait_s=0.5)
        pred_a.update(_turn(("bash",), session_id="s2", turn_idx=idx), append_tokens=20, wait_s=0.5)

        pred_b.update(_turn(("bash",), session_id="s1", turn_idx=idx), append_tokens=20, wait_s=0.5)
        pred_b.update(_turn(("bash",), session_id="s2", turn_idx=idx), append_tokens=1500, wait_s=0.5)

    unseen_a = pred_a.predict(_turn(("bash",), session_id="s3"), 500.0)
    unseen_b = pred_b.predict(_turn(("bash",), session_id="s3"), 500.0)
    assert unseen_a == unseen_b

    s1_a = pred_a.predict(_turn(("bash",), session_id="s1"), 500.0).p_long
    s2_a = pred_a.predict(_turn(("bash",), session_id="s2"), 500.0).p_long
    s1_b = pred_b.predict(_turn(("bash",), session_id="s1"), 500.0).p_long
    s2_b = pred_b.predict(_turn(("bash",), session_id="s2"), 500.0).p_long

    assert s1_a > unseen_a.p_long > s2_a
    assert s2_b > unseen_b.p_long > s1_b

    # Within-session momentum grows monotonically with consecutive long turns.
    momentum = SessionMarkovPredictor()
    for idx in range(4):
        momentum.update(_turn(("bash",), session_id="seed", turn_idx=idx), append_tokens=20, wait_s=0.1)

    p_traj = [momentum.predict(_turn(("bash",), session_id="active"), 500.0).p_long]
    for idx in range(3):
        momentum.update(_turn(("bash",), session_id="active", turn_idx=idx), append_tokens=1500, wait_s=1.0)
        p_traj.append(momentum.predict(_turn(("bash",), session_id="active"), 500.0).p_long)

    assert p_traj[0] < p_traj[1] < p_traj[2] < p_traj[3]

    # Same-category prior turns get boosted more than different-category turns.
    same_cat_p = momentum.predict(_turn(("bash",), session_id="active"), 500.0).p_long
    diff_cat_p = momentum.predict(_turn(("git",), session_id="active"), 500.0).p_long
    assert same_cat_p > diff_cat_p


def test_session_markov_decay_and_lru_eviction() -> None:
    pred_recent = SessionMarkovPredictor(session_decay=0.5, max_sessions=2)
    pred_stale = SessionMarkovPredictor(session_decay=0.5, max_sessions=2)

    for idx, length in enumerate((20, 20, 1500)):
        pred_recent.update(_turn(("bash",), session_id="s1", turn_idx=idx), append_tokens=length, wait_s=0.5)
    for idx, length in enumerate((1500, 20, 20)):
        pred_stale.update(_turn(("bash",), session_id="s1", turn_idx=idx), append_tokens=length, wait_s=0.5)

    assert (
        pred_recent.predict(_turn(("bash",), session_id="s1"), 500.0).p_long
        > pred_stale.predict(_turn(("bash",), session_id="s1"), 500.0).p_long
    )

    # Touching s1 before adding s3 causes s2 (LRU) to be evicted instead of s1.
    lru = SessionMarkovPredictor(max_sessions=2)
    lru.update(_turn(("bash",), session_id="s1"), append_tokens=1500, wait_s=1.0)
    lru.update(_turn(("bash",), session_id="s2"), append_tokens=1500, wait_s=1.0)
    lru.update(_turn(("bash",), session_id="s1"), append_tokens=1500, wait_s=1.0)
    lru.update(_turn(("bash",), session_id="s3"), append_tokens=20, wait_s=0.1)

    p_s1 = lru.predict(_turn(("bash",), session_id="s1"), 500.0).p_long
    p_s2_evicted = lru.predict(_turn(("bash",), session_id="s2"), 500.0).p_long
    p_unseen = lru.predict(_turn(("bash",), session_id="unseen"), 500.0).p_long
    assert p_s1 > p_unseen
    assert p_s2_evicted == p_unseen
