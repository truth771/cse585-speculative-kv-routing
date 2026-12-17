"""Tests for the neural length predictors."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import cast

import numpy as np
import pytest

from analysis.predictors.base import BasePredictor, LabeledTurn, TurnFeatures
from analysis.predictors.neural import (
    CharCnnPredictor,
    FeatureMlpPredictor,
    SessionGruPredictor,
    TextEmbedMlpPredictor,
    _BatchNeuralBase,
)
from proxy.predictor import Estimate


def _make_turn(
    session_id: str,
    turn_idx: int,
    category: str | None,
    name: str,
    command: str,
    prefix_tokens: int,
    assistant_tokens: int,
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


def _sample_turns() -> list[TurnFeatures]:
    return [
        _make_turn("s1", 0, "bash", "bash", "pytest tests/ -q --maxfail=1", 120, 30),
        _make_turn("s1", 1, "bash", "bash", "cat README.md | head -n 20", 250, 45),
        _make_turn("s1", 2, "bash", "bash", "ls -la src/ && python -m unittest", 310, 55),
        _make_turn("s2", 0, "edit", "str_replace_editor", "str_replace", 400, 60),
        _make_turn("s2", 1, "bash", "bash", "grep -rn TODO src/ && git diff --stat", 600, 80),
    ]


def _synthetic_dataset(n_sessions: int = 12) -> tuple[list[LabeledTurn], TurnFeatures, TurnFeatures]:
    turns: list[LabeledTurn] = []
    for s in range(n_sessions):
        for i in range(3):
            short_turn = _make_turn(f"short-{s}", i, "edit", "str_replace_editor", "str_replace", 120 + i, 15)
            long_turn = _make_turn(f"long-{s}", i, "bash", "bash", "pytest tests/ -vv --full-trace", 3800 + i, 120)
            turns.append(LabeledTurn(short_turn, 24, 0.1))
            turns.append(LabeledTurn(long_turn, 3000, 2.0))

    test_short = _make_turn("eval-short", 0, "edit", "str_replace_editor", "str_replace", 130, 18)
    test_long = _make_turn("eval-long", 0, "bash", "bash", "pytest tests/ -vv --full-trace", 3900, 130)
    return turns, test_short, test_long


def _assert_finite_diff_matches(
    loss_and_grads: Callable[[], tuple[float, dict[str, np.ndarray]]],
    params: dict[str, np.ndarray],
    *,
    skip_row0_keys: set[str] | None = None,
    max_samples: int = 16,
    eps: float = 1e-6,
    rel_tol: float = 1e-4,
    seed: int = 7,
) -> dict[str, float]:
    base_loss, grads = loss_and_grads()
    assert math.isfinite(base_loss)
    assert set(grads.keys()) == set(params.keys())

    rng = np.random.default_rng(seed)
    max_rel_errors: dict[str, float] = {}
    skip = skip_row0_keys or set()

    for key, arr in params.items():
        g_analytic = grads[key]
        assert g_analytic.shape == arr.shape

        active = np.argwhere(np.abs(g_analytic) > 1e-5)
        if key in skip:
            assert np.all(g_analytic[0] == 0.0)
            active = active[active[:, 0] != 0]

        assert len(active) > 0, f"expected nonzero active gradients for parameter {key}"
        chosen = active[rng.choice(len(active), size=min(max_samples, len(active)), replace=False)]

        worst_rel = 0.0
        for coord in chosen:
            idx = tuple(int(v) for v in coord)
            orig = float(arr[idx])

            arr[idx] = orig + eps
            loss_plus, _ = loss_and_grads()
            arr[idx] = orig - eps
            loss_minus, _ = loss_and_grads()
            arr[idx] = orig

            g_numeric = (loss_plus - loss_minus) / (2.0 * eps)
            g_exact = float(g_analytic[idx])
            rel_err = abs(g_exact - g_numeric) / max(abs(g_exact), abs(g_numeric))
            assert rel_err < rel_tol, f"{key}{idx}: analytic={g_exact}, numeric={g_numeric}, rel={rel_err}"
            worst_rel = max(worst_rel, rel_err)

        max_rel_errors[key] = worst_rel

    return max_rel_errors


def test_feature_mlp_finite_difference_gradients() -> None:
    model = FeatureMlpPredictor(seed=17)
    x_batch = np.stack([model._encode_turn(turn) for turn in _sample_turns()])
    y_batch = np.array([10, 2, 7, 0, 8], dtype=np.int64)

    errors = _assert_finite_diff_matches(lambda: model.batch_loss_and_grads(x_batch, y_batch), model.params)
    assert set(errors.keys()) == {"W1", "b1", "W2", "b2", "W3", "b3"}


def test_text_embed_mlp_finite_difference_gradients() -> None:
    model = TextEmbedMlpPredictor(seed=17)
    x_batch = np.stack([model._encode_turn(turn) for turn in _sample_turns()])
    y_batch = np.array([10, 2, 7, 0, 8], dtype=np.int64)

    errors = _assert_finite_diff_matches(
        lambda: model.batch_loss_and_grads(x_batch, y_batch),
        model.params,
        skip_row0_keys={"E"},
    )
    assert set(errors.keys()) == {"E", "W1", "b1", "W2", "b2"}

    used_ids = set(np.unique(x_batch).tolist())
    unused_id = next(idx for idx in range(1, model.params["E"].shape[0]) if idx not in used_ids)
    _, grads = model.batch_loss_and_grads(x_batch, y_batch)
    assert np.all(grads["E"][unused_id] == 0.0)


def test_char_cnn_finite_difference_gradients() -> None:
    model = CharCnnPredictor(seed=17)
    x_batch = np.stack([model._encode_turn(turn) for turn in _sample_turns()])
    y_batch = np.array([10, 2, 7, 0, 8], dtype=np.int64)

    errors = _assert_finite_diff_matches(
        lambda: model.batch_loss_and_grads(x_batch, y_batch),
        model.params,
        skip_row0_keys={"E"},
    )
    assert set(errors.keys()) == {"E", "Wc3", "bc3", "Wc5", "bc5", "W1", "b1", "W2", "b2"}


def test_session_gru_finite_difference_gradients() -> None:
    turns = _sample_turns()
    labeled = [
        LabeledTurn(turns[0], 1200, 1.5),
        LabeledTurn(turns[1], 350, 0.2),
        LabeledTurn(turns[2], 25, 0.1),
        LabeledTurn(turns[3], 800, 0.8),
        LabeledTurn(turns[4], 2400, 2.5),
    ]

    model = SessionGruPredictor(seed=17, hidden_dim=8)
    seqs = model._build_session_sequences(labeled)
    assert [len(seq) for seq in seqs] == [3, 2]

    max_t = max(len(seq) for seq in seqs)
    b_size = len(seqs)
    tool_ids = np.zeros((b_size, max_t), dtype=np.int64)
    nums = np.zeros((b_size, max_t, 6), dtype=np.float64)
    targets = np.zeros((b_size, max_t), dtype=np.int64)
    mask = np.zeros((b_size, max_t), dtype=np.float64)

    for i, seq in enumerate(seqs):
        for t, (tid, num, tgt) in enumerate(seq):
            tool_ids[i, t] = tid
            nums[i, t] = num
            targets[i, t] = tgt
            mask[i, t] = 1.0

    errors = _assert_finite_diff_matches(
        lambda: model.sequence_loss_and_grads(tool_ids, nums, targets, mask),
        model.params,
    )

    assert set(errors.keys()) == {
        "E_tool",
        "W_xz",
        "W_hz",
        "b_z",
        "W_xr",
        "W_hr",
        "b_r",
        "W_xn",
        "W_hn",
        "b_n",
        "W_out",
        "b_out",
    }


def _all_model_factories() -> list[Callable[[], BasePredictor]]:
    return [
        lambda: FeatureMlpPredictor(seed=17, epochs=35, lr=1e-2),
        lambda: TextEmbedMlpPredictor(seed=17, epochs=35, lr=1e-2),
        lambda: CharCnnPredictor(seed=17, epochs=35, lr=1e-2),
        lambda: SessionGruPredictor(seed=17, hidden_dim=16, epochs=40, lr=1e-2),
    ]


@pytest.mark.parametrize(
    "factory", _all_model_factories(), ids=["feature_mlp", "text_embed", "char_cnn", "session_gru"]
)
def test_predict_bounds_and_monotonicity(factory: Callable[[], BasePredictor]) -> None:
    model = factory()
    turns, _, test_long = _synthetic_dataset()

    cold = model.predict(test_long, 512.0)
    assert cold == Estimate(0.0, (), "default", 0)

    model.fit_offline(turns)
    non_tool = _make_turn("eval-none", 0, None, "", "", 100, 10)
    assert model.predict(non_tool, 512.0).source == "default"
    assert model.predict(non_tool, 512.0).p_long == 0.0

    thresholds = [0.0, 1.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0, math.inf]
    probs: list[float] = []
    for threshold in thresholds:
        est = model.predict(test_long, threshold)
        assert 0.0 <= est.p_long <= 1.0
        probs.append(est.p_long)

    assert probs[0] == pytest.approx(1.0)
    assert probs[-1] == 0.0
    for i in range(len(probs) - 1):
        assert probs[i] >= probs[i + 1]
    assert probs[2] > probs[-2]


@pytest.mark.parametrize(
    "factory",
    [
        lambda: FeatureMlpPredictor(seed=17, epochs=20),
        lambda: TextEmbedMlpPredictor(seed=17, epochs=20),
        lambda: CharCnnPredictor(seed=17, epochs=20),
    ],
    ids=["feature_mlp", "text_embed", "char_cnn"],
)
def test_batch_predictors_predict_does_not_mutate_state(factory: Callable[[], _BatchNeuralBase]) -> None:
    model = factory()
    turns, test_short, test_long = _synthetic_dataset()
    model.fit_offline(turns)

    for item in turns[:6]:
        model.update(item.features, item.append_tokens, item.wait_s)

    assert model.opt is not None
    params_snap = model.state_dict()
    n_seen_snap = model.n_seen
    buf_snap = list(model._online_buf)

    global_waits_snap = list(model.waits.global_waits)
    cat_waits_snap = {k: list(v) for k, v in model.waits.cat_waits.items()}
    opt_t_snap = model.opt.t
    opt_m_snap = {k: v.copy() for k, v in model.opt.m.items()}

    first = model.predict(test_long, 512.0)
    for _ in range(4):
        assert model.predict(test_long, 512.0) == first
        model.predict(test_short, 256.0)

    for key, arr in params_snap.items():
        assert np.array_equal(model.params[key], arr)

    assert model.n_seen == n_seen_snap

    assert list(model._online_buf) == buf_snap

    assert list(model.waits.global_waits) == global_waits_snap

    assert {k: list(v) for k, v in model.waits.cat_waits.items()} == cat_waits_snap

    assert model.opt.t == opt_t_snap

    for key, arr in opt_m_snap.items():
        assert np.array_equal(model.opt.m[key], arr)


def test_session_gru_predict_does_not_mutate_hidden_state() -> None:
    model = SessionGruPredictor(seed=17, hidden_dim=16, epochs=20)
    turns, test_short, test_long = _synthetic_dataset()
    model.fit_offline(turns)

    active_turn_0 = _make_turn("active-session", 0, "bash", "bash", "pytest tests/", 1200, 40)
    active_turn_1 = _make_turn("active-session", 1, "edit", "str_replace_editor", "str_replace", 1800, 50)
    model.update(active_turn_0, 2200, 1.8)
    model.update(active_turn_1, 40, 0.2)

    params_snap = {k: v.copy() for k, v in model.params.items()}
    sessions_order_snap = list(model._sessions.keys())
    n_seen_snap = model.n_seen

    active_state = model._sessions["active-session"]
    h_snap = active_state["h"].copy()
    prev_len_snap = active_state["prev_len"]
    prev_wait_snap = active_state["prev_wait"]
    seq_snap = [(tid, num.copy(), tgt) for tid, num, tgt in active_state["seq"]]

    assert np.any(h_snap != 0.0)
    probe_active = _make_turn("active-session", 2, "bash", "bash", "git diff", 1900, 60)
    first_active = model.predict(probe_active, 512.0)

    for _ in range(5):
        assert model.predict(probe_active, 512.0) == first_active
        model.predict(test_short, 512.0)
        model.predict(test_long, 512.0)

    assert "eval-short" not in model._sessions
    assert "eval-long" not in model._sessions
    assert list(model._sessions.keys()) == sessions_order_snap
    assert model.n_seen == n_seen_snap

    after_state = model._sessions["active-session"]
    assert np.array_equal(after_state["h"], h_snap)
    assert after_state["prev_len"] == prev_len_snap
    assert after_state["prev_wait"] == prev_wait_snap
    assert len(after_state["seq"]) == len(seq_snap)

    for (tid_a, num_a, tgt_a), (tid_b, num_b, tgt_b) in zip(after_state["seq"], seq_snap, strict=True):
        assert tid_a == tid_b and tgt_a == tgt_b and np.array_equal(num_a, num_b)
    for key, arr in params_snap.items():
        assert np.array_equal(model.params[key], arr)


def _gru_tensors(
    model: SessionGruPredictor, turns: list[LabeledTurn]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    seqs = model._build_session_sequences(turns)
    max_t = max(len(seq) for seq in seqs)
    b_size = len(seqs)
    tool_ids = np.zeros((b_size, max_t), dtype=np.int64)
    nums = np.zeros((b_size, max_t, 6), dtype=np.float64)
    targets = np.zeros((b_size, max_t), dtype=np.int64)
    mask = np.zeros((b_size, max_t), dtype=np.float64)

    for i, seq in enumerate(seqs):
        for t, (tid, num, tgt) in enumerate(seq):
            tool_ids[i, t] = tid
            nums[i, t] = num
            targets[i, t] = tgt
            mask[i, t] = 1.0

    return tool_ids, nums, targets, mask


@pytest.mark.parametrize(
    "factory", _all_model_factories(), ids=["feature_mlp", "text_embed", "char_cnn", "session_gru"]
)
def test_fit_offline_decreases_loss_and_separates_short_vs_long(factory: Callable[[], BasePredictor]) -> None:
    model = factory()
    turns, test_short, test_long = _synthetic_dataset()

    if isinstance(model, SessionGruPredictor):
        tool_ids, nums, targets, mask = _gru_tensors(model, turns)
        loss_before, _ = model.sequence_loss_and_grads(tool_ids, nums, targets, mask)
        model.fit_offline(turns)
        loss_after, _ = model.sequence_loss_and_grads(tool_ids, nums, targets, mask)
    else:
        batch_model = cast(_BatchNeuralBase, model)
        x_all = np.stack([batch_model._encode_turn(t.features) for t in turns])

        y_all = np.array([0 if t.append_tokens < 100 else 9 for t in turns], dtype=np.int64)
        loss_before, _ = batch_model.batch_loss_and_grads(x_all, y_all)
        batch_model.fit_offline(turns)
        loss_after, _ = batch_model.batch_loss_and_grads(x_all, y_all)

    assert loss_after < loss_before

    short_est = model.predict(test_short, 512.0)
    long_est = model.predict(test_long, 512.0)
    assert short_est.p_long < 0.25
    assert long_est.p_long > 0.75
    assert long_est.p_long > short_est.p_long


def test_load_state_dict_rejects_an_incompatible_parameter() -> None:
    model = FeatureMlpPredictor()
    original = model.params["W1"].copy()
    state = model.state_dict()
    state["W1"] = np.zeros((1, 1))

    with pytest.raises(ValueError, match="incompatible parameter W1"):
        model.load_state_dict(state)

    assert model.params["W1"].shape == original.shape
    assert np.array_equal(model.params["W1"], original)
