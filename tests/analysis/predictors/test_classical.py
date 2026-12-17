"""Tests for the classical length predictors."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from analysis.predictors.base import NUM_LENGTH_BINS, BasePredictor
from analysis.predictors.classical import (
    NUM_CLASSICAL_FEATURES,
    GbdtResidualPredictor,
    KnnTfidfPredictor,
    NaiveBayesArgPredictor,
    PrequentialFeatureTracker,
    RandomForestBinsPredictor,
    RidgeLogLengthPredictor,
)
from tests.analysis.predictor_helpers import arg_separable_dataset, make_turn


def _all_classical_factories() -> list[Callable[[], BasePredictor]]:
    return [
        NaiveBayesArgPredictor,
        RidgeLogLengthPredictor,
        GbdtResidualPredictor,
        RandomForestBinsPredictor,
        KnnTfidfPredictor,
    ]


_MODEL_IDS = ["naive_bayes", "ridge_loglen", "gbdt", "random_forest", "knn_tfidf"]


def test_prequential_feature_tracker_causal_non_mutating_and_bounded() -> None:
    tracker = PrequentialFeatureTracker(max_sessions=4)
    t0 = make_turn("s0", 0, "bash", "bash", "pytest tests/", 500, 40)
    non_tool = make_turn("s0", 1, None, "", "", 500, 40)

    x_before = tracker.extract(t0)
    assert x_before.shape == (NUM_CLASSICAL_FEATURES,)
    assert x_before.dtype == np.float64
    assert np.all(np.isfinite(x_before))
    assert np.array_equal(tracker.extract(t0), x_before)
    assert len(tracker._sessions) == 0

    # Non-tool turns do not alter session or category length statistics.
    tracker.update(non_tool, 9999)
    assert len(tracker._sessions) == 0
    assert tracker._global_count == 0

    tracker.update(t0, 4096)
    x_after = tracker.extract(make_turn("s0", 1, "bash", "bash", "pytest tests/", 600, 45))
    assert x_after[48] > x_before[48]
    assert x_after[49] > x_before[49]
    assert x_after[50] > x_before[50]
    assert x_after[51] > x_before[51]
    assert x_after[53] > 0.0

    # Session dictionary remains capped at max_sessions via LRU eviction.
    for sid in range(10):
        tracker.update(make_turn(f"evict-{sid}", 0, "bash", "bash", "ls"), 64)
    assert len(tracker._sessions) == 4
    assert "s0" not in tracker._sessions
    assert list(tracker._sessions.keys()) == ["evict-6", "evict-7", "evict-8", "evict-9"]

    snap_sessions = {k: list(v) for k, v in tracker._sessions.items()}
    _ = tracker.extract(make_turn("evict-6", 1, "bash", "bash", "ls"))
    assert list(tracker._sessions.keys()) == ["evict-6", "evict-7", "evict-8", "evict-9"]
    assert {k: list(v) for k, v in tracker._sessions.items()} == snap_sessions


@pytest.mark.parametrize("factory", _all_classical_factories(), ids=_MODEL_IDS)
def test_offline_fit_separates_arg_signal(factory: Callable[[], BasePredictor]) -> None:
    model = factory()
    turns, test_short, test_long = arg_separable_dataset(n_sessions=40)
    model.fit_offline(turns)

    short_est = model.predict(test_short, 512.0)
    long_est = model.predict(test_long, 512.0)
    assert short_est.p_long < 0.25
    assert long_est.p_long > 0.75
    assert long_est.p_long > short_est.p_long


def test_naive_bayes_predict_bin_probs_contract() -> None:
    model = NaiveBayesArgPredictor(dim=1024, alpha=0.5, temp=0.35)
    probe_long = make_turn("eval", 0, "bash", "bash", "pytest tests/ -vv --full-trace")
    probe_short = make_turn("eval", 0, "bash", "bash", "cat README.md | head -n 5")

    cold_probs = model.predict_bin_probs(probe_long)
    assert cold_probs.shape == (NUM_LENGTH_BINS,)
    assert cold_probs.dtype == np.float64
    assert float(cold_probs.sum()) == pytest.approx(1.0)

    turns, _, _ = arg_separable_dataset(n_sessions=25)
    model.fit_offline(turns)
    token_snap = model._token_counts.copy()
    class_snap = model._class_counts.copy()

    p_long = model.predict_bin_probs(probe_long)
    p_short = model.predict_bin_probs(probe_short)
    assert p_long.shape == (NUM_LENGTH_BINS,)
    assert p_short.shape == (NUM_LENGTH_BINS,)
    assert float(p_long.sum()) == pytest.approx(1.0)
    assert float(p_short.sum()) == pytest.approx(1.0)
    assert np.all(p_long >= 0.0) and np.all(p_short >= 0.0)

    assert np.array_equal(model._token_counts, token_snap)
    assert np.array_equal(model._class_counts, class_snap)

    expected_bin_long = float(np.dot(np.arange(NUM_LENGTH_BINS), p_long))
    expected_bin_short = float(np.dot(np.arange(NUM_LENGTH_BINS), p_short))
    assert expected_bin_long > expected_bin_short + 3.0


def test_gbdt_fit_matrix_xor() -> None:
    rng = np.random.default_rng(17)
    n_rows = 600
    x_all = rng.uniform(-1.0, 1.0, size=(n_rows, 2))
    xor_high = (x_all[:, 0] > 0.0) ^ (x_all[:, 1] > 0.0)
    y_log = np.where(xor_high, 7.5, 2.5) + rng.normal(0.0, 0.15, size=n_rows)

    gbdt = GbdtResidualPredictor(n_trees=35, max_depth=3, lr=0.15, min_leaf=15, seed=17)
    gbdt.fit_matrix(x_all, y_log)

    assert len(gbdt._residuals) == n_rows
    assert gbdt._residuals == sorted(gbdt._residuals)
    assert gbdt.predict_log_mean(np.array([0.6, -0.6])) > 6.8
    assert gbdt.predict_log_mean(np.array([0.6, 0.6])) < 3.2


def test_knn_tfidf_cold_start_nearest_neighbor_and_wraparound() -> None:
    knn = KnnTfidfPredictor(proj_dim=128, max_items=8, k=3, seed=17)

    long_ex = make_turn("s1", 0, "bash", "bash", "pytest tests/test_alpha.py -vv --full-trace")
    short_ex = make_turn("s1", 1, "bash", "bash", "echo ok")
    knn.update(long_ex, 3500, 2.5)
    knn.update(short_ex, 12, 0.05)

    # Identical and near-identical queries should match the long neighbor strongly.
    identical = make_turn("eval", 0, "bash", "bash", "pytest tests/test_alpha.py -vv --full-trace")
    near = make_turn("eval", 1, "bash", "bash", "pytest tests/test_beta.py -vv --full-trace")
    short_q = make_turn("eval", 2, "bash", "bash", "echo ok")
    unseen_q = make_turn("eval", 3, "other_tool", "other_tool", "zzq_completely_novel_action")

    assert knn.predict(identical, 512.0).p_long > 0.70
    assert knn.predict(near, 512.0).p_long > 0.65
    assert knn.predict(short_q, 512.0).p_long < 0.30

    # Unseen tokens shrink smoothly toward the Beta prior rather than extrapolating.
    unseen_p = knn.predict(unseen_q, 512.0).p_long
    assert 0.30 <= unseen_p <= 0.70

    # Circular buffer wraps cleanly without exceeding max_items.
    for idx in range(20):
        knn.update(make_turn(f"wrap-{idx}", 0, "bash", "bash", f"ls dir_{idx}"), 40, 0.1)
    assert knn._size == 8
    assert len(knn.predict(short_q, 512.0).waits_s) <= 512
