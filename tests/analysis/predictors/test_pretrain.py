"""Tests for predictors pretrained on external corpora."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from analysis.predictors.base import LabeledTurn, TurnFeatures
from analysis.predictors.pretrain import (
    PretrainedMultiCorpusMlpPredictor,
    PretrainedTextNnPredictor,
    PretrainedTraceLabPriorPredictor,
)


def _make_turn(
    session_id: str,
    turn_idx: int,
    category: str,
    name: str,
    command: str,
    prefix_tokens: int,
    assistant_tokens: int,
) -> TurnFeatures:
    return TurnFeatures(
        session_id=session_id,
        turn_idx=turn_idx,
        benchmark="synthetic",
        categories=(category,),
        tool_calls=({"name": name, "args": {"command": command}},),
        prefix_tokens=prefix_tokens,
        assistant_tokens=assistant_tokens,
    )


def _pretrain_corpus(n_sessions: int = 12) -> list[LabeledTurn]:
    turns: list[LabeledTurn] = []
    for s in range(n_sessions):
        sid = f"pre-{s}"
        turns.append(LabeledTurn(_make_turn(sid, 0, "bash", "bash", "ls -la src/", 100, 15), 20, 0.1))
        turns.append(LabeledTurn(_make_turn(sid, 1, "edit", "str_replace_editor", "str_replace", 150, 20), 25, 0.05))
        turns.append(
            LabeledTurn(_make_turn(sid, 2, "bash", "bash", "pytest tests/ -vv --full-trace", 3500, 120), 3000, 2.0)
        )

        turns.append(
            LabeledTurn(_make_turn(sid, 3, "bash", "bash", "grep -rn class analysis/ | cat", 4000, 140), 3500, 2.5)
        )
    return turns


def _target_shift_turns(count: int = 24) -> list[LabeledTurn]:
    return [
        LabeledTurn(_make_turn(f"tgt-{i}", 0, "bash", "bash", "ls -la src/", 100, 15), 4096, 3.0) for i in range(count)
    ]


def test_tracelab_prior_save_load_roundtrip(tmp_path: Path) -> None:
    prior = PretrainedTraceLabPriorPredictor(prior_strength=6.0, adapt_strength=10.0, online_adapt=True)
    prior.fit_pretrain(_pretrain_corpus())

    save_path = tmp_path / "tracelab_prior.json"
    prior.save(save_path)
    loaded = PretrainedTraceLabPriorPredictor.load(save_path, online_adapt=True)
    loaded_frozen = PretrainedTraceLabPriorPredictor.load(save_path, online_adapt=False)

    probes = [
        _make_turn("eval", 0, "bash", "bash", "ls -la src/", 100, 15),
        _make_turn("eval", 1, "bash", "bash", "pytest tests/ -vv --full-trace", 3500, 120),
        _make_turn("eval", 2, "bash", "bash", "ls -la src/ | head -n 5", 100, 15),
        _make_turn("eval", 3, "search", "web_search", "python docs", 200, 30),
    ]

    for probe in probes:
        for threshold in (64.0, 512.0, 2048.0):
            expected = prior.predict(probe, threshold)

            assert loaded.predict(probe, threshold) == expected

            assert loaded_frozen.predict(probe, threshold) == expected

    assert loaded.predict(probes[0], 512.0).p_long < loaded.predict(probes[1], 512.0).p_long
    assert loaded.predict(probes[3], 512.0).source == "global"


def test_tracelab_prior_online_adapt_and_zero_shot() -> None:
    corpus = _pretrain_corpus()
    probe_ls = _make_turn("eval", 0, "bash", "bash", "ls -la src/", 100, 15)
    shift_turns = _target_shift_turns(18)

    frozen = PretrainedTraceLabPriorPredictor(online_adapt=False)
    frozen.fit_pretrain(corpus)
    frozen_before = frozen.predict(probe_ls, 512.0)

    frozen.fit_offline(shift_turns[:4])
    for turn in shift_turns:
        frozen.update(turn.features, turn.append_tokens, turn.wait_s)

    frozen_after = frozen.predict(probe_ls, 512.0)
    assert frozen_after.p_long == frozen_before.p_long
    assert frozen_after.history_n == frozen_before.history_n
    assert frozen_after.source == frozen_before.source

    adaptive = frozen.clone_fresh(online_adapt=True)
    p_start = adaptive.predict(probe_ls, 512.0).p_long
    for turn in shift_turns:
        adaptive.update(turn.features, turn.append_tokens, turn.wait_s)

    after_adapt = adaptive.predict(probe_ls, 512.0)
    assert after_adapt.p_long > p_start
    assert after_adapt.history_n == len(corpus) + len(shift_turns)


def test_tracelab_prior_clone_fresh_isolates_target_state() -> None:
    base = PretrainedTraceLabPriorPredictor(online_adapt=True)
    base.fit_pretrain(_pretrain_corpus())
    probe_ls = _make_turn("eval", 0, "bash", "bash", "ls -la src/", 100, 15)
    base_est = base.predict(probe_ls, 512.0)

    clone_a = base.clone_fresh(online_adapt=True)
    clone_b = base.clone_fresh(online_adapt=False)

    for turn in _target_shift_turns(12):
        clone_a.update(turn.features, turn.append_tokens, turn.wait_s)

    assert base.predict(probe_ls, 512.0) == base_est
    assert clone_b.predict(probe_ls, 512.0) == base_est
    assert clone_a.predict(probe_ls, 512.0).p_long > base_est.p_long

    reset_clone = clone_a.clone_fresh()
    assert reset_clone.predict(probe_ls, 512.0) == base_est


def test_pretrained_text_nn_save_load_reset_roundtrip(tmp_path: Path) -> None:
    model = PretrainedTextNnPredictor(seed=17, epochs=30, online_adapt=True, online_lr=5e-3)
    model.fit_pretrain(_pretrain_corpus())

    ckpt = tmp_path / "text_nn.npz"
    model.save(ckpt)
    assert ckpt.exists()

    loaded = PretrainedTextNnPredictor(seed=99, epochs=30, online_adapt=True, online_lr=5e-3)
    loaded.load(ckpt)

    probe_ls = _make_turn("eval", 0, "bash", "bash", "ls -la src/", 100, 15)
    probe_pytest = _make_turn("eval", 1, "bash", "bash", "pytest tests/ -vv --full-trace", 3500, 120)

    for key, arr in model.net.state_dict().items():
        assert np.array_equal(loaded.net.params[key], arr)
    for probe in (probe_ls, probe_pytest):
        for threshold in (128.0, 512.0, 2048.0):
            assert loaded.predict(probe, threshold).p_long == pytest.approx(model.predict(probe, threshold).p_long)

    pre_est = loaded.predict(probe_ls, 512.0)
    for turn in _target_shift_turns(20):
        loaded.update(turn.features, turn.append_tokens, turn.wait_s)
    assert loaded.predict(probe_ls, 512.0).p_long > pre_est.p_long

    loaded.reset_to_pretrained()
    reset_est = loaded.predict(probe_ls, 512.0)
    assert reset_est.p_long == pre_est.p_long
    assert reset_est.waits_s == ()
    assert reset_est.source == pre_est.source
    for key, arr in model.net.state_dict().items():
        assert np.array_equal(loaded.net.params[key], arr)

    assert loaded.clone_fresh().predict(probe_ls, 512.0) == pre_est


def test_pretrained_text_nn_online_adapt_modes_and_clone(tmp_path: Path) -> None:
    model = PretrainedTextNnPredictor(seed=17, epochs=30, online_adapt=True, online_lr=5e-3)
    model.fit_pretrain(_pretrain_corpus())
    ckpt = tmp_path / "text_nn_modes.npz"
    model.save(ckpt)

    frozen = PretrainedTextNnPredictor(seed=17, epochs=30, online_adapt=False, online_lr=5e-3)
    frozen.load(ckpt)
    probe_ls = _make_turn("eval", 0, "bash", "bash", "ls -la src/", 100, 15)
    p_frozen = frozen.predict(probe_ls, 512.0).p_long
    weights_frozen = frozen.net.state_dict()

    shift_turns = _target_shift_turns(20)
    frozen.fit_offline(shift_turns[:4])
    for turn in shift_turns:
        frozen.update(turn.features, turn.append_tokens, turn.wait_s)

    assert frozen.predict(probe_ls, 512.0).p_long == p_frozen
    for key, arr in weights_frozen.items():
        assert np.array_equal(frozen.net.params[key], arr)

    adaptive = frozen.clone_fresh(online_adapt=True)
    for turn in shift_turns:
        adaptive.update(turn.features, turn.append_tokens, turn.wait_s)
    assert adaptive.predict(probe_ls, 512.0).p_long > p_frozen
    assert frozen.predict(probe_ls, 512.0).p_long == p_frozen

    adaptive.reset_to_pretrained(online_adapt=False)
    assert adaptive.online_adapt is False
    assert adaptive.net.online_lr == 0.0
    assert adaptive.predict(probe_ls, 512.0).p_long == p_frozen


def test_pretrained_multicorpus_mlp_roundtrip_and_online_adapt(tmp_path: Path) -> None:
    model = PretrainedMultiCorpusMlpPredictor(seed=17, epochs=35, online_adapt=True, online_lr=5e-3)
    model.fit_pretrain(_pretrain_corpus())

    ckpt = tmp_path / "lodo_mlp.npz"
    model.save(ckpt)
    assert ckpt.exists()

    loaded = PretrainedMultiCorpusMlpPredictor(seed=99, epochs=35, online_adapt=True, online_lr=5e-3)
    loaded.load(ckpt)

    probe_ls = _make_turn("eval", 0, "bash", "bash", "ls -la src/", 100, 15)
    probe_pytest = _make_turn("eval", 1, "bash", "bash", "pytest tests/ -vv --full-trace", 3500, 120)

    for key, arr in model.net.state_dict().items():
        assert np.array_equal(loaded.net.params[key], arr)
    for probe in (probe_ls, probe_pytest):
        assert loaded.predict(probe, 512.0).p_long == pytest.approx(model.predict(probe, 512.0).p_long)

    pre_est = loaded.predict(probe_ls, 512.0)
    pre_est_weights = loaded.net.state_dict()
    shift_turns = _target_shift_turns(24)

    frozen = loaded.clone_fresh(online_adapt=False)
    frozen.fit_offline(shift_turns[:4])
    for turn in shift_turns:
        frozen.update(turn.features, turn.append_tokens, turn.wait_s)
    assert frozen.predict(probe_ls, 512.0).p_long == pre_est.p_long
    for key, arr in pre_est_weights.items():
        assert np.array_equal(frozen.net.params[key], arr)

    for turn in shift_turns:
        loaded.update(turn.features, turn.append_tokens, turn.wait_s)
    assert loaded.predict(probe_ls, 512.0).p_long > pre_est.p_long

    loaded.reset_to_pretrained()
    reset_est = loaded.predict(probe_ls, 512.0)
    assert reset_est.p_long == pre_est.p_long
    assert reset_est.waits_s == ()
    assert reset_est.source == pre_est.source
    for key, arr in pre_est_weights.items():
        assert np.array_equal(loaded.net.params[key], arr)

    assert loaded.clone_fresh().predict(probe_ls, 512.0) == pre_est
