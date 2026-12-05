from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

from analysis.predictors.base import NUM_LENGTH_BINS, BasePredictor, LabeledTurn, TurnFeatures
from analysis.predictors.classical import (
    NUM_CLASSICAL_FEATURES,
    GbdtResidualPredictor,
    KnnTfidfPredictor,
    NaiveBayesArgPredictor,
    PrequentialFeatureTracker,
    RandomForestBinsPredictor,
    RidgeLogLengthPredictor,
)
from proxy.predictor import Estimate


def _make_turn(
    session_id: str,
    turn_idx: int,
    category: str | None,
    name: str,
    command: str,
    prefix_tokens: int = 200,
    assistant_tokens: int = 40,
) -> TurnFeatures:
    categories = (category,)
    tool_calls = ({"name": name, "args": {"command": command}},) if category is not None else ()
    return TurnFeatures(
        session_id=session_id,
        turn_idx=turn_idx,
        benchmark="synthetic",
        categories=categories,
        tool_calls=tool_calls,
        prefix_tokens=prefix_tokens,
        assistant_tokens=assistant_tokens,
    )


def _arg_separable_dataset(n_sessions: int = 40) -> tuple[list[LabeledTurn], TurnFeatures, TurnFeatures]:
    # Share the same base category so predictors must rely on tool arguments.
    turns: list[LabeledTurn] = []
    for sess_idx in range(n_sessions):
        for turn_idx in range(4):
            short_turn = _make_turn(
                f"short-{sess_idx}",
                turn_idx,
                "bash",
                "bash",
                f"cat src/mod_{turn_idx}.py | head -n 10",
                prefix_tokens=150 + turn_idx,
                assistant_tokens=20,
            )
            long_turn = _make_turn(
                f"long-{sess_idx}",
                turn_idx,
                "bash",
                "bash",
                f"pytest tests/test_mod_{turn_idx}.py -vv --full-trace",
                prefix_tokens=3200 + turn_idx,
                assistant_tokens=110,
            )
            turns.append(LabeledTurn(short_turn, 28, 0.15))
            turns.append(LabeledTurn(long_turn, 3200, 2.4))

    test_short = _make_turn("eval-short", 0, "bash", "bash", "cat src/mod_0.py | head -n 10", 160, 22)
    test_long = _make_turn("eval-long", 0, "bash", "bash", "pytest tests/test_mod_0.py -vv --full-trace", 3300, 115)
    return turns, test_short, test_long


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
    t0 = _make_turn("s0", 0, "bash", "bash", "pytest tests/", 500, 40)
    non_tool = _make_turn("s0", 1, None, "", "", 500, 40)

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
    x_after = tracker.extract(_make_turn("s0", 1, "bash", "bash", "pytest tests/", 600, 45))
    assert x_after[48] > x_before[48]
    assert x_after[49] > x_before[49]
    assert x_after[50] > x_before[50]
    assert x_after[51] > x_before[51]
    assert x_after[53] > 0.0

    # Session dictionary remains capped at max_sessions via LRU eviction.
    for sid in range(10):
        tracker.update(_make_turn(f"evict-{sid}", 0, "bash", "bash", "ls"), 64)
    assert len(tracker._sessions) == 4
    assert "s0" not in tracker._sessions
    assert list(tracker._sessions.keys()) == ["evict-6", "evict-7", "evict-8", "evict-9"]

    snap_sessions = {k: list(v) for k, v in tracker._sessions.items()}
    _ = tracker.extract(_make_turn("evict-6", 1, "bash", "bash", "ls"))
    assert list(tracker._sessions.keys()) == ["evict-6", "evict-7", "evict-8", "evict-9"]
    assert {k: list(v) for k, v in tracker._sessions.items()} == snap_sessions


@pytest.mark.parametrize("factory", _all_classical_factories(), ids=_MODEL_IDS)
def test_bounds_monotonicity_and_non_tool_behavior(factory: Callable[[], BasePredictor]) -> None:
    model = factory()
    assert model.family == "classical"
    assert model.supports_args is True

    turns, test_short, test_long = _arg_separable_dataset(n_sessions=30)
    cold = model.predict(test_long, 512.0)
    assert cold == Estimate(0.0, (), "default", 0)

    model.fit_offline(turns)
    non_tool = _make_turn("eval-none", 0, None, "", "", 100, 10)
    assert model.predict(non_tool, 512.0).source == "default"
    assert model.predict(non_tool, 512.0).p_long == 0.0

    thresholds = [0.0, 1.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0, math.inf]
    for probe in (test_short, test_long):
        probs: list[float] = []
        for threshold in thresholds:
            est = model.predict(probe, threshold)
            assert 0.0 <= est.p_long <= 1.0
            assert math.isfinite(est.p_long)
            probs.append(est.p_long)

        assert probs[0] == pytest.approx(1.0)
        assert probs[-1] == 0.0
        for idx in range(len(probs) - 1):
            assert probs[idx] >= probs[idx + 1]


def _snapshot_state(model: BasePredictor) -> dict[str, object]:
    if isinstance(model, NaiveBayesArgPredictor):
        return {
            "n": model._n_seen,
            "cc": model._class_counts.copy(),
            "tc": model._token_counts.copy(),
            "tt": model._total_tokens.copy(),
        }
    if isinstance(model, RidgeLogLengthPredictor):
        return {
            "n": model.n_seen,
            "xtx": model.XtX.copy(),
            "xty": model.Xty.copy(),
            "beta": None if model.beta is None else model.beta.copy(),
            "rv": model.resid_var,
            "sess": list(model._tracker._sessions.keys()),
        }
    if isinstance(model, GbdtResidualPredictor):
        return {
            "n": model._n_seen,
            "bias": model._ewma_bias,
            "res": list(model._residuals),
            "sess": list(model._tracker._sessions.keys()),
        }
    if isinstance(model, RandomForestBinsPredictor):
        return {
            "n": model._n_seen,
            "n_trees": len(model._trees),
            "sess": list(model._tracker._sessions.keys()),
        }
    assert isinstance(model, KnnTfidfPredictor)
    return {
        "n_docs": model._n_docs,
        "size": model._size,
        "cursor": model._cursor,
        "df": model._df.copy(),
        "vecs": model._vecs.copy(),
        "lens": model._lengths.copy(),
    }


@pytest.mark.parametrize("factory", _all_classical_factories(), ids=_MODEL_IDS)
def test_predict_does_not_mutate_state_and_waits_are_bounded(factory: Callable[[], BasePredictor]) -> None:
    model = factory()
    turns, test_short, test_long = _arg_separable_dataset(n_sessions=20)
    model.fit_offline(turns)

    for idx in range(600):
        turn = _make_turn(f"stream-{idx % 12}", idx, "bash", "bash", "git status", 400, 30)
        model.update(turn, 100 + (idx % 50), 0.25 + 0.001 * idx)

    snap = _snapshot_state(model)
    first_long = model.predict(test_long, 512.0)
    first_short = model.predict(test_short, 512.0)
    assert len(first_long.waits_s) <= 512
    assert len(first_short.waits_s) <= 512

    for _ in range(5):
        assert model.predict(test_long, 512.0) == first_long
        assert model.predict(test_short, 512.0) == first_short

    after = _snapshot_state(model)
    assert after.keys() == snap.keys()
    for key, before_val in snap.items():
        after_val = after[key]
        if isinstance(before_val, np.ndarray):
            assert isinstance(after_val, np.ndarray)
            assert np.array_equal(after_val, before_val)
        else:
            assert after_val == before_val


def test_cold_start_transition_milestones() -> None:
    turns, _, _ = _arg_separable_dataset(n_sessions=140)

    ridge = RidgeLogLengthPredictor(l2=10.0, online_refit_every=64)
    for t in turns[:31]:
        ridge.update(t.features, t.append_tokens, t.wait_s)
    assert ridge.beta is None

    ridge.update(turns[31].features, turns[31].append_tokens, turns[31].wait_s)
    assert ridge.beta is not None
    beta_at_32 = ridge.beta.copy()

    for t in turns[32:64]:
        ridge.update(t.features, t.append_tokens, t.wait_s)
    assert not np.array_equal(ridge.beta, beta_at_32)

    gbdt = GbdtResidualPredictor(seed=17)
    rf = RandomForestBinsPredictor(seed=17)
    for t in turns[:255]:
        gbdt.update(t.features, t.append_tokens, t.wait_s)
        rf.update(t.features, t.append_tokens, t.wait_s)
    assert gbdt._fitted is False
    assert rf._fitted is False

    gbdt.update(turns[255].features, turns[255].append_tokens, turns[255].wait_s)
    rf.update(turns[255].features, turns[255].append_tokens, turns[255].wait_s)
    assert gbdt._fitted is True
    assert rf._fitted is True
    assert len(gbdt._trees) == 35
    assert len(rf._trees) == 20


@pytest.mark.parametrize("factory", _all_classical_factories(), ids=_MODEL_IDS)
def test_offline_fit_separates_arg_signal(factory: Callable[[], BasePredictor]) -> None:
    model = factory()
    turns, test_short, test_long = _arg_separable_dataset(n_sessions=40)
    model.fit_offline(turns)

    short_est = model.predict(test_short, 512.0)
    long_est = model.predict(test_long, 512.0)
    assert short_est.p_long < 0.25
    assert long_est.p_long > 0.75
    assert long_est.p_long > short_est.p_long


@pytest.mark.parametrize("factory", _all_classical_factories(), ids=_MODEL_IDS)
def test_online_cold_start_convergence(factory: Callable[[], BasePredictor]) -> None:
    model = factory()
    turns, test_short, test_long = _arg_separable_dataset(n_sessions=140)
    assert len(turns) == 1120

    # Verify early cold-start predictions remain valid before crossing fit cutoffs.
    for turn in turns[:20]:
        est = model.predict(turn.features, 512.0)
        assert 0.0 <= est.p_long <= 1.0
        model.update(turn.features, turn.append_tokens, turn.wait_s)

    for turn in turns[20:]:
        model.update(turn.features, turn.append_tokens, turn.wait_s)

    short_est = model.predict(test_short, 512.0)
    long_est = model.predict(test_long, 512.0)
    assert long_est.p_long > 0.75
    assert short_est.p_long < 0.25
    assert long_est.p_long > short_est.p_long


def test_naive_bayes_predict_bin_probs_contract() -> None:
    model = NaiveBayesArgPredictor(dim=1024, alpha=0.5, temp=0.35)
    probe_long = _make_turn("eval", 0, "bash", "bash", "pytest tests/ -vv --full-trace")
    probe_short = _make_turn("eval", 0, "bash", "bash", "cat README.md | head -n 5")

    cold_probs = model.predict_bin_probs(probe_long)
    assert cold_probs.shape == (NUM_LENGTH_BINS,)
    assert cold_probs.dtype == np.float64
    assert float(cold_probs.sum()) == pytest.approx(1.0)

    turns, _, _ = _arg_separable_dataset(n_sessions=25)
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


def test_gbdt_fit_matrix_custom_dim_and_val_mask() -> None:
    rng = np.random.default_rng(17)
    n_rows = 600
    n_features = 60
    x_all = rng.uniform(-1.0, 1.0, size=(n_rows, n_features))

    step_signal = 2.0 + 3.0 * (x_all[:, 0] > 0.1) + 2.5 * ((x_all[:, 1] > -0.1) & (x_all[:, 2] < 0.3))
    y_log = step_signal + rng.normal(0.0, 0.15, size=n_rows)
    val_mask = np.zeros(n_rows, dtype=bool)
    val_mask[-100:] = True

    gbdt = GbdtResidualPredictor(n_trees=35, max_depth=3, lr=0.15, min_leaf=15, seed=17)
    gbdt.fit_matrix(x_all, y_log, val_mask=val_mask)

    assert len(gbdt._residuals) == 100
    assert gbdt._residuals == sorted(gbdt._residuals)

    x_hi = np.zeros(n_features, dtype=np.float64)
    x_hi[0], x_hi[1], x_hi[2] = 0.5, 0.5, -0.5
    x_lo = np.zeros(n_features, dtype=np.float64)
    x_lo[0], x_lo[1], x_lo[2] = -0.5, -0.5, 0.6

    mu_hi = gbdt.predict_log_mean(x_hi)
    mu_lo = gbdt.predict_log_mean(x_lo)
    assert mu_hi > 6.8
    assert mu_lo < 2.8

    # Cutoff around exp(4.8) - 1 (~120 tokens) separates high and low regimes.
    cutoff = math.expm1(4.8)
    p_hi = gbdt.tail_prob_from_x(x_hi, cutoff)
    p_lo = gbdt.tail_prob_from_x(x_lo, cutoff)
    assert p_hi > 0.9
    assert p_lo < 0.1

    cutoffs = [0.0, 10.0, 100.0, cutoff, 1000.0, 10000.0, math.inf]
    tail_probs = [gbdt.tail_prob_from_x(x_hi, c) for c in cutoffs]
    assert tail_probs[0] == 1.0
    assert tail_probs[-1] == 0.0
    for idx in range(len(tail_probs) - 1):
        assert tail_probs[idx] >= tail_probs[idx + 1]


def test_gbdt_ewma_bias_tracks_online_shift() -> None:
    turns, _, test_long = _arg_separable_dataset(n_sessions=20)
    gbdt = GbdtResidualPredictor(seed=17)
    gbdt.fit_offline(turns)
    x_probe = gbdt._tracker.extract(test_long)
    mu_before = gbdt.predict_log_mean(x_probe)

    for idx in range(40):
        shift_turn = _make_turn(f"shift-{idx}", 0, "bash", "bash", "pytest tests/test_mod_0.py -vv --full-trace")
        gbdt.update(shift_turn, 20_000, 3.0)

    assert gbdt._ewma_bias > 0.5
    assert gbdt.predict_log_mean(gbdt._tracker.extract(test_long)) > mu_before + 0.4


def test_knn_tfidf_cold_start_nearest_neighbor_and_wraparound() -> None:
    knn = KnnTfidfPredictor(proj_dim=128, max_items=8, k=3, seed=17)

    long_ex = _make_turn("s1", 0, "bash", "bash", "pytest tests/test_alpha.py -vv --full-trace")
    short_ex = _make_turn("s1", 1, "bash", "bash", "echo ok")
    knn.update(long_ex, 3500, 2.5)
    knn.update(short_ex, 12, 0.05)

    # Identical and near-identical queries should match the long neighbor strongly.
    identical = _make_turn("eval", 0, "bash", "bash", "pytest tests/test_alpha.py -vv --full-trace")
    near = _make_turn("eval", 1, "bash", "bash", "pytest tests/test_beta.py -vv --full-trace")
    short_q = _make_turn("eval", 2, "bash", "bash", "echo ok")
    unseen_q = _make_turn("eval", 3, "other_tool", "other_tool", "zzq_completely_novel_action")

    assert knn.predict(identical, 512.0).p_long > 0.70
    assert knn.predict(near, 512.0).p_long > 0.65
    assert knn.predict(short_q, 512.0).p_long < 0.30

    # Unseen tokens shrink smoothly toward the Beta prior rather than extrapolating.
    unseen_p = knn.predict(unseen_q, 512.0).p_long
    assert 0.30 <= unseen_p <= 0.70

    # Circular buffer wraps cleanly without exceeding max_items.
    for idx in range(20):
        knn.update(_make_turn(f"wrap-{idx}", 0, "bash", "bash", f"ls dir_{idx}"), 40, 0.1)
    assert knn._size == 8
    assert len(knn.predict(short_q, 512.0).waits_s) <= 512
