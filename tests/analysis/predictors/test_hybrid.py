"""Unit tests for Family F hybrid and pretrained hashed linear predictors."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from analysis.predictors.base import BasePredictor, LabeledTurn, TurnFeatures
from analysis.predictors.hybrid import (
    ArgSessionLinearPredictor,
    GbdtTextStackPredictor,
    LinearSessionBayesPredictor,
    OnlineHedgeEnsemblePredictor,
    PretrainedHashedLinearPredictor,
)


def _bash_turn(
    command: str,
    *,
    session_id: str = "sess-0",
    turn_idx: int = 0,
    category: str | None = "bash",
    name: str = "bash",
    prefix_tokens: int | None = 512,
    assistant_tokens: int | None = 32,
    assistant_text: str | None = None,
) -> TurnFeatures:
    categories: tuple[str | None, ...] = (category,) if category is not None else (None,)
    tool_calls = ({"name": name, "args": {"command": command}, "input_chars": len(command)},) if category else ()

    return TurnFeatures(
        session_id=session_id,
        turn_idx=turn_idx,
        benchmark="synthetic",
        categories=categories,
        tool_calls=tool_calls,
        prefix_tokens=prefix_tokens,
        assistant_tokens=assistant_tokens,
        assistant_text=assistant_text,
    )


def _arg_signal_corpus(n_rounds: int = 35, *, seed: int = 11) -> list[LabeledTurn]:
    rng = np.random.default_rng(seed)
    turns: list[LabeledTurn] = []
    for idx in range(n_rounds):
        sid = f"arg-{idx}"

        short_turn = _bash_turn(
            "ls -la src/ | head -n 5",
            session_id=sid,
            turn_idx=0,
            assistant_text="Run a brief directory check.",
        )

        long_turn = _bash_turn(
            "pytest tests/ -vv --full-trace",
            session_id=sid,
            turn_idx=1,
            assistant_text="Inspect the full verbose test suite trace and logs.",
        )
        if int(rng.integers(0, 2)) == 0:
            turns.append(LabeledTurn(short_turn, 28, 0.1))

            turns.append(LabeledTurn(long_turn, 3200, 1.8))
        else:
            turns.append(LabeledTurn(long_turn, 3200, 1.8))
            turns.append(LabeledTurn(short_turn, 28, 0.1))
    return turns


def _assert_valid_monotone_probabilities(predictor: BasePredictor, probe: TurnFeatures) -> None:
    thresholds = (0.0, 32.0, 128.0, 512.0, 1024.0, 2048.0, 8192.0, float("inf"))
    probs: list[float] = []
    for threshold in thresholds:
        est = predictor.predict(probe, threshold)
        assert 0.0 <= est.p_long <= 1.0
        assert math.isfinite(est.p_long)
        assert len(est.waits_s) <= 512
        probs.append(est.p_long)

    for idx in range(len(probs) - 1):
        assert probs[idx] >= probs[idx + 1] - 1e-12


def test_all_hybrid_predictors_bounds_monotonicity_and_waits_cap() -> None:
    predictors: list[BasePredictor] = [
        ArgSessionLinearPredictor(),
        LinearSessionBayesPredictor(),
        GbdtTextStackPredictor(),
        PretrainedHashedLinearPredictor(),
        OnlineHedgeEnsemblePredictor(),
    ]
    corpus = _arg_signal_corpus(n_rounds=15)

    probe = _bash_turn("pytest tests/ -vv", session_id="probe-sess", turn_idx=2)

    for predictor in predictors:
        cold = predictor.predict(probe, 1024.0)
        assert cold.p_long == 0.0
        assert cold.source == "default"
        assert cold.waits_s == ()

        for turn in corpus:
            predictor.update(turn.features, turn.append_tokens, turn.wait_s)
        _assert_valid_monotone_probabilities(predictor, probe)

        # Feed invalid waits and > 512 valid waits to confirm bounded deque cap.
        for idx in range(600):
            bad_wait: float | None = None if idx % 3 == 0 else (-1.0 if idx % 3 == 1 else float("nan"))
            predictor.update(_bash_turn("ls -la", session_id=f"w-{idx}", turn_idx=0), 30, bad_wait)
            predictor.update(_bash_turn("ls -la", session_id=f"w-{idx}", turn_idx=1), 30, 0.25)

        est = predictor.predict(_bash_turn("ls -la", session_id="eval-w", turn_idx=0), 512.0)
        assert len(est.waits_s) <= 512
        assert all(w >= 0.0 and math.isfinite(w) for w in est.waits_s)


def test_arg_session_linear_learns_args_assistant_text_and_session_causality() -> None:
    pred = ArgSessionLinearPredictor(dim=2048, lr=0.22, max_sessions=4)
    corpus = _arg_signal_corpus(n_rounds=30)
    pred.fit_offline(corpus)

    # Check non-mutation of model weights, accumulators, and session order on predict.
    w_before = pred._model.weights.copy()
    b_before = pred._model.bias.copy()
    acc_before = pred._model.acc_w.copy()
    sess_keys_before = list(pred._sessions.keys())

    short_probe = _bash_turn(
        "ls -la src/ | head -n 5",
        session_id="unseen",
        turn_idx=0,
        assistant_text="Run a brief directory check.",
    )

    long_probe = _bash_turn(
        "pytest tests/ -vv --full-trace",
        session_id="unseen",
        turn_idx=0,
        assistant_text="Inspect the full verbose test suite trace and logs.",
    )

    short_est = pred.predict(short_probe, 512.0)
    long_est = pred.predict(long_probe, 512.0)

    assert np.array_equal(pred._model.weights, w_before)
    assert np.array_equal(pred._model.bias, b_before)
    assert np.array_equal(pred._model.acc_w, acc_before)
    assert list(pred._sessions.keys()) == sess_keys_before
    assert short_est.p_long < 0.2
    assert long_est.p_long > 0.8

    # Train session persistence signal with identical tool commands.
    sess_pred = ArgSessionLinearPredictor(dim=2048, lr=0.25, max_sessions=3)
    ambiguous = _bash_turn("cat data.log", session_id="s-long", turn_idx=1)
    for round_idx in range(15):
        s_long = f"pers-long-{round_idx}"
        s_short = f"pers-short-{round_idx}"
        for t_idx in range(3):
            sess_pred.update(_bash_turn("cat data.log", session_id=s_long, turn_idx=t_idx), 3200, 1.0)

            sess_pred.update(_bash_turn("cat data.log", session_id=s_short, turn_idx=t_idx), 25, 0.1)

    # Active sessions ending long vs short separate on the same ambiguous command.
    sess_pred.fit_offline(
        [
            LabeledTurn(_bash_turn("cat data.log", session_id="live-long", turn_idx=0), 3200, 1.0),
            LabeledTurn(_bash_turn("cat data.log", session_id="live-short", turn_idx=0), 25, 0.1),
        ]
    )
    p_live_long = sess_pred.predict(_bash_turn("cat data.log", session_id="live-long", turn_idx=1), 1024.0).p_long

    p_live_short = sess_pred.predict(_bash_turn("cat data.log", session_id="live-short", turn_idx=1), 1024.0).p_long
    assert p_live_long > p_live_short

    # Verify max_sessions LRU cap evicts stale sessions cleanly.
    sess_pred.update(_bash_turn("cat data.log", session_id="extra-1", turn_idx=0), 30, 0.1)
    sess_pred.update(_bash_turn("cat data.log", session_id="extra-2", turn_idx=0), 30, 0.1)
    assert len(sess_pred._sessions) <= 3
    assert ambiguous.session_id not in sess_pred._sessions


def test_linear_session_bayes_consistency_gating_and_non_mutation() -> None:
    consistent = LinearSessionBayesPredictor(dim=1024, lr=0.2, max_sessions=3)
    oscillating = LinearSessionBayesPredictor(dim=1024, lr=0.2, max_sessions=3)

    # Feed 10 sessions with identical commands: consistent stays constant, oscillating flips.
    for s_idx in range(10):
        c_sid = f"c-{s_idx}"
        o_sid = f"o-{s_idx}"
        is_long = s_idx % 2 == 0
        for t_idx in range(4):
            c_len = 2500 if is_long else 30
            o_len = 2500 if (t_idx % 2 == 0) else 30

            consistent.update(_bash_turn("cat file.txt", session_id=c_sid, turn_idx=t_idx), c_len, 0.5)
            oscillating.update(_bash_turn("cat file.txt", session_id=o_sid, turn_idx=t_idx), o_len, 0.5)

    # Seed one long turn in a fresh eval session for both predictors.
    eval_turn_0 = _bash_turn("cat file.txt", session_id="eval-s", turn_idx=0)
    consistent.update(eval_turn_0, 3000, 1.0)
    oscillating.update(eval_turn_0, 3000, 1.0)

    eval_turn_1 = _bash_turn("cat file.txt", session_id="eval-s", turn_idx=1)
    w_before = consistent._linear._model.weights.copy()
    sess_order_before = list(consistent._sessions.keys())

    p_cons = consistent.predict(eval_turn_1, 1024.0).p_long
    p_osc = oscillating.predict(eval_turn_1, 1024.0).p_long

    assert np.array_equal(consistent._linear._model.weights, w_before)
    assert list(consistent._sessions.keys()) == sess_order_before
    assert p_cons > p_osc
    _assert_valid_monotone_probabilities(consistent, eval_turn_1)


def test_gbdt_text_stack_cold_start_refit_and_offline_oof() -> None:
    stack = GbdtTextStackPredictor(n_trees=15, max_depth=3, lr=0.15, seed=17)
    short_probe = _bash_turn("ls -la src/ | head -n 5", session_id="eval", turn_idx=0)
    long_probe = _bash_turn("pytest tests/ -vv --full-trace", session_id="eval", turn_idx=1)

    # Warm up below 256 turns and verify cold-start blend path.
    warmup = _arg_signal_corpus(n_rounds=30)
    for labeled in warmup:
        stack.update(labeled.features, labeled.append_tokens, labeled.wait_s)
    assert stack._stage2_ready is False
    assert stack._n_seen == 60

    cold_short = stack.predict(short_probe, 512.0).p_long
    cold_long = stack.predict(long_probe, 512.0).p_long
    assert cold_long > cold_short

    # Continue streaming past 256 turns to trigger online Stage-2 GBDT fitting.
    more = _arg_signal_corpus(n_rounds=105, seed=99)
    for labeled in more:
        stack.update(labeled.features, labeled.append_tokens, labeled.wait_s)
    assert stack._n_seen == 270
    assert stack._stage2_ready is True

    bias_before = stack._ewma_bias
    lin_w_before = stack._stage1_linear._model.weights.copy()
    stage2_short = stack.predict(short_probe, 512.0).p_long
    stage2_long = stack.predict(long_probe, 512.0).p_long

    assert stack._ewma_bias == bias_before
    assert np.array_equal(stack._stage1_linear._model.weights, lin_w_before)
    assert stage2_short < 0.25
    assert stage2_long > 0.75
    _assert_valid_monotone_probabilities(stack, long_probe)

    # Verify offline fit with N >= 100 uses val mask and separates short vs long.
    offline_stack = GbdtTextStackPredictor(n_trees=20, max_depth=3, lr=0.12, seed=17)
    offline_stack.fit_offline(_arg_signal_corpus(n_rounds=75, seed=5))
    assert offline_stack._stage2_ready is True
    assert offline_stack.predict(short_probe, 512.0).p_long < 0.25
    assert offline_stack.predict(long_probe, 512.0).p_long > 0.75


def test_pretrained_hashed_linear_save_load_zeroshot_and_adapt(tmp_path: Path) -> None:
    pre = PretrainedHashedLinearPredictor(dim=1024, lr=0.25, online_adapt=True)
    assert pre.family == "pretrain"
    assert pre.name == "hybrid_pretrained_hashed_linear"

    pretrain_turns = _arg_signal_corpus(n_rounds=30, seed=3)
    pre.fit_pretrain(pretrain_turns, epochs=2)

    ckpt = tmp_path / "hashed_pretrain.npz"
    pre.save(ckpt)
    assert ckpt.exists()

    with np.load(ckpt, allow_pickle=False) as archive:
        for key in ("weights", "bias", "dim", "lr", "l2"):
            assert key in archive.files

    loaded = PretrainedHashedLinearPredictor(checkpoint_path=ckpt, online_adapt=True)
    probe_ls = _bash_turn(
        "ls -la src/ | head -n 5",
        session_id="eval",
        turn_idx=0,
        assistant_text="Run a brief directory check.",
    )

    probe_pytest = _bash_turn(
        "pytest tests/ -vv --full-trace",
        session_id="eval",
        turn_idx=1,
        assistant_text="Inspect the full verbose test suite trace and logs.",
    )

    for probe in (probe_ls, probe_pytest):
        for thr in (128.0, 512.0, 2048.0):
            assert loaded.predict(probe, thr).p_long == pytest.approx(pre.predict(probe, thr).p_long)
    assert loaded.predict(probe_ls, 512.0).p_long < 0.25
    assert loaded.predict(probe_pytest, 512.0).p_long > 0.75

    # Zero-shot clone freezes weights and ignores label flip during fit_offline and update.
    frozen = loaded.clone_fresh(online_adapt=False)
    frozen_w = frozen._model.weights.copy()
    frozen_b = frozen._model.bias.copy()
    p_before = frozen.predict(probe_ls, 512.0).p_long

    flipped_target = [LabeledTurn(probe_ls, 4096, 1.5) for _ in range(25)]
    frozen.fit_offline(flipped_target[:5])
    for labeled in flipped_target:
        frozen.update(labeled.features, labeled.append_tokens, labeled.wait_s)

    assert np.array_equal(frozen._model.weights, frozen_w)
    assert np.array_equal(frozen._model.bias, frozen_b)
    assert frozen.predict(probe_ls, 512.0).p_long == p_before
    assert len(frozen.predict(probe_ls, 512.0).waits_s) == 25

    # Online-adapt clone recalibrates rapidly on flipped target distribution.
    adaptive = loaded.clone_fresh(online_adapt=True)
    assert float(adaptive._model.acc_w[0, 0]) == pytest.approx(0.25)
    assert float(adaptive._model.acc_b[0]) == pytest.approx(0.05)

    for labeled in flipped_target:
        adaptive.update(labeled.features, labeled.append_tokens, labeled.wait_s)
    assert adaptive.predict(probe_ls, 512.0).p_long > p_before + 0.4

    # Reset restores exact pretrained predictions and clears target waits.
    adaptive.reset_to_pretrained()
    reset_est = adaptive.predict(probe_ls, 512.0)
    assert reset_est.p_long == pytest.approx(p_before)
    assert reset_est.waits_s == ()

    # Without pretrained weights, fit_offline trains from scratch.
    scratch = PretrainedHashedLinearPredictor(dim=1024, lr=0.25)
    scratch.fit_offline(pretrain_turns)
    assert scratch.predict(probe_ls, 512.0).p_long < scratch.predict(probe_pytest, 512.0).p_long


def test_online_hedge_ensemble_shifts_weight_toward_dominant_expert() -> None:
    # Build a synthetic stream where tool args are identical and session persistence dominates.
    hedge = OnlineHedgeEnsemblePredictor(eta=0.25, min_weight=0.02, ref_threshold=1024.0)
    weights_init = hedge.expert_weights
    assert len(weights_init) == 5
    assert sum(weights_init.values()) == pytest.approx(1.0)

    for sess_idx in range(30):
        sid = f"rep-{sess_idx}"
        length = 3000 if sess_idx % 2 == 0 else 25
        for t_idx in range(6):
            turn = _bash_turn("cat workspace/notes.txt", session_id=sid, turn_idx=t_idx)
            hedge.update(turn, length, 0.5)

    weights_after = hedge.expert_weights
    gbdt_name = hedge._experts[4].name
    nb_name = hedge._experts[3].name
    assert sum(weights_after.values()) == pytest.approx(1.0)
    assert weights_after["session_markov"] > weights_after["arg_hashed_linear"]
    assert weights_after["session_markov"] + weights_after[gbdt_name] > 0.5

    # Check non-mutation of expert weights and predictions.
    probe = _bash_turn("cat workspace/notes.txt", session_id="rep-28", turn_idx=6)
    est = hedge.predict(probe, 1024.0)
    assert hedge.expert_weights == weights_after
    assert est.p_long > 0.5
    _assert_valid_monotone_probabilities(hedge, probe)

    # On an arg-dominated stream with unique sessions, Hedge shifts > 0.5 to arg experts.
    arg_hedge = OnlineHedgeEnsemblePredictor(eta=0.25, min_weight=0.02, ref_threshold=1024.0)
    for idx in range(120):
        is_long = idx % 2 == 0
        cmd = "pytest tests/ -vv --full-trace" if is_long else "ls -la src/ | head -n 5"
        arg_hedge.update(_bash_turn(cmd, session_id=f"uniq-{idx}", turn_idx=0), 3200 if is_long else 25, 0.5)

    arg_weights = arg_hedge.expert_weights
    arg_experts_sum = arg_weights["arg_hashed_linear"] + arg_weights["arg_subcommand_hierarchy"] + arg_weights[nb_name]
    assert sum(arg_weights.values()) == pytest.approx(1.0)
    assert arg_experts_sum > 0.5
    assert arg_weights["session_markov"] < 0.15


def test_online_hedge_ensemble_fit_offline_calibrates_weights() -> None:
    corpus = _arg_signal_corpus(n_rounds=75, seed=21)
    hedge = OnlineHedgeEnsemblePredictor(eta=0.2, min_weight=0.02, ref_threshold=1024.0)
    hedge.fit_offline(corpus)

    weights = hedge.expert_weights
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["session_markov"] < 0.25

    short_probe = _bash_turn("ls -la src/ | head -n 5", session_id="eval", turn_idx=0)
    long_probe = _bash_turn("pytest tests/ -vv --full-trace", session_id="eval", turn_idx=1)
    assert hedge.predict(short_probe, 1024.0).p_long < 0.25
    assert hedge.predict(long_probe, 1024.0).p_long > 0.75
