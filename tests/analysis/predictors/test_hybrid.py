"""Unit tests for Family F hybrid and pretrained hashed linear predictors."""

from __future__ import annotations

import numpy as np
import pytest

from analysis.predictors.base import LabeledTurn, TurnFeatures
from analysis.predictors.hybrid import (
    ArgSessionLinearPredictor,
    GbdtTextStackPredictor,
    OnlineHedgeEnsemblePredictor,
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

    # Verify offline fit with N >= 100 uses val mask and separates short vs long.
    offline_stack = GbdtTextStackPredictor(n_trees=20, max_depth=3, lr=0.12, seed=17)
    offline_stack.fit_offline(_arg_signal_corpus(n_rounds=75, seed=5))
    assert offline_stack._stage2_ready is True
    assert offline_stack.predict(short_probe, 512.0).p_long < 0.25
    assert offline_stack.predict(long_probe, 512.0).p_long > 0.75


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
