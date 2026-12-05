"""Unit tests for all registered live proxy predictors and pretraining CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from common.util import write_jsonl
from proxy.predictor import Estimate, Predictor, TurnContext
from proxy.predictors import PREDICTORS, make_predictor
from proxy.predictors.base import LabeledTurn
from proxy.predictors.hybrid import OnlineHedgeEnsemblePredictor
from proxy.predictors.pretrain import load_pretrain_turns
from proxy.predictors.pretrain import main as pretrain_main

ALL_PREDICTOR_NAMES = tuple(sorted(PREDICTORS.keys()))
ARG_AWARE_NAMES = (
    "arg_subcommand_hierarchy",
    "arg_hashed_linear",
    "classic_knn_tfidf",
    "classic_gbdt",
    "nn_feature_mlp",
    "hybrid_arg_session_linear",
    "hybrid_gbdt_with_text_oof",
    "hybrid_online_hedge_ensemble",
)


def _bash_turn(
    command: str,
    *,
    session_id: str = "s0",
    turn_idx: int = 0,
    benchmark: str = "swebench-verified",
    prefix_tokens: int | None = 512,
    assistant_tokens: int | None = 64,
    assistant_text: str | None = None,
) -> TurnContext:
    return TurnContext(
        session_id=session_id,
        turn_idx=turn_idx,
        benchmark=benchmark,
        categories=("bash",),
        tool_calls=(
            {
                "kind": "tool",
                "name": "bash",
                "args": {"command": command},
                "args_raw": json.dumps({"command": command}),
                "input_chars": len(command),
            },
        ),
        prefix_tokens=prefix_tokens,
        assistant_tokens=assistant_tokens,
        assistant_text=assistant_text,
    )


def _make_arg_dataset(n_pairs: int = 60, *, wait_s: float = 2.0) -> list[LabeledTurn]:
    turns: list[LabeledTurn] = []
    for idx in range(n_pairs):
        sid = f"s{idx % 12}"
        short_cmd = "git status" if idx % 2 == 0 else "ls -a"
        long_cmd = "cat logs/full_trace.log" if idx % 2 == 0 else "pytest -vv tests/integration/"
        turns.append(
            LabeledTurn(
                features=_bash_turn(
                    short_cmd,
                    session_id=sid,
                    turn_idx=2 * (idx // 12),
                    assistant_text="check quick status",
                ),
                append_tokens=40 + (idx % 20),
                wait_s=wait_s,
            )
        )
        turns.append(
            LabeledTurn(
                features=_bash_turn(
                    long_cmd,
                    session_id=sid,
                    turn_idx=2 * (idx // 12) + 1,
                    assistant_text="inspect full log and run verbose tests",
                ),
                append_tokens=2048 + (idx % 128),
                wait_s=wait_s + 1.0,
            )
        )
    return turns


def _write_history_jsonl(
    path: Path,
    turns: list[LabeledTurn],
    *,
    include_extended: bool = True,
) -> None:
    session_ids = list(dict.fromkeys(t.features.session_id for t in turns))
    header: dict[str, Any] = {
        "benchmark": turns[0].features.benchmark if turns else "swebench-verified",
        "source_sha256": "a" * 64,
        "train_session_ids": session_ids,
    }
    rows: list[dict[str, Any]] = [header]
    for labeled in turns:
        row: dict[str, Any] = {
            "session_id": labeled.features.session_id,
            "turn_idx": labeled.features.turn_idx,
            "wait_s": 1.0 if labeled.wait_s is None else labeled.wait_s,
            "append_tokens": labeled.append_tokens,
            "categories": list(labeled.features.categories),
        }
        if include_extended:
            row["tool_calls"] = [dict(call) for call in labeled.features.tool_calls]
            row["prefix_len"] = labeled.features.prefix_tokens
            row["assistant_tokens"] = labeled.features.assistant_tokens
            row["assistant_text"] = labeled.features.assistant_text
        rows.append(row)
    write_jsonl(path, rows)


def test_registry_and_factory_validation() -> None:
    expected = {
        "baseline_empirical",
        "session_markov",
        "arg_subcommand_hierarchy",
        "arg_hashed_linear",
        "classic_knn_tfidf",
        "classic_gbdt",
        "nn_feature_mlp",
        "hybrid_arg_session_linear",
        "hybrid_gbdt_with_text_oof",
        "hybrid_online_hedge_ensemble",
    }
    assert set(PREDICTORS.keys()) == expected

    with pytest.raises(ValueError, match="unknown predictor"):
        make_predictor("does_not_exist")
    with pytest.raises(ValueError, match="min_history"):
        make_predictor("arg_hashed_linear", min_history=-1)
    with pytest.raises(ValueError, match="default_p_long"):
        make_predictor("arg_hashed_linear", default_p_long=1.5)


@pytest.mark.parametrize("name", ALL_PREDICTOR_NAMES)
def test_cold_start_bounds_monotonicity_and_non_mutation(name: str) -> None:
    predictor = make_predictor(name, min_history=3, default_p_long=0.15)
    probe = _bash_turn("cat logs/full_trace.log", session_id="eval", turn_idx=0)
    non_tool = TurnContext(session_id="eval", turn_idx=1, benchmark="swebench-verified", categories=(None,))

    assert predictor.predict_turn(probe, 512.0) == Estimate(0.15, (), "default", 0)
    assert predictor.predict_turn(non_tool, 512.0) == Estimate(0.15, (), "default", 0)

    for idx in range(3):
        predictor.update_turn(_bash_turn("ls -a", session_id="t", turn_idx=idx), 64, 1.5)
    assert predictor.predict_turn(probe, 512.0).source == "default"

    predictor.update_turn(_bash_turn("cat logs/full_trace.log", session_id="t", turn_idx=3), 2048, 2.5)
    assert predictor.predict_turn(non_tool, 512.0).source == "default"

    thresholds = (0.0, 32.0, 128.0, 512.0, 1024.0, 2048.0, 8192.0, float("inf"))
    probs: list[float] = []
    for thr in thresholds:
        est = predictor.predict_turn(probe, thr)
        assert est.source in ("category", "global")
        assert 0.0 <= est.p_long <= 1.0
        assert all(w >= 0.0 and math.isfinite(w) for w in est.waits_s)
        probs.append(est.p_long)

    for earlier, later in zip(probs, probs[1:], strict=False):
        assert earlier >= later - 1e-9

    # Repeated predict_turn calls must not mutate predictor state.
    first = predictor.predict_turn(probe, 512.0)
    for _ in range(3):
        assert predictor.predict_turn(probe, 512.0) == first


@pytest.mark.parametrize("name", ALL_PREDICTOR_NAMES)
def test_category_only_api_and_input_validation(name: str) -> None:
    predictor = make_predictor(name, min_history=0, default_p_long=0.0)
    for idx in range(5):
        predictor.update(["search"], 1200 if idx % 2 == 0 else 60, 1.25)

    est = predictor.predict(["search"], 512.0)
    assert 0.0 <= est.p_long <= 1.0
    assert est.source in ("category", "global")
    assert len(est.waits_s) == 5

    before = predictor.predict(["search"], 512.0)
    with pytest.raises(ValueError, match="nonempty list"):
        predictor.update([], 10, 1.0)
    with pytest.raises(ValueError, match="append_tokens"):
        predictor.update(["search"], -5, 1.0)
    with pytest.raises(ValueError, match="wait_s"):
        predictor.update(["search"], 10, float("nan"))

    assert predictor.predict(["search"], 512.0) == before


@pytest.mark.parametrize("name", [n for n in ALL_PREDICTOR_NAMES if n != "baseline_empirical"])
def test_wait_buffers_are_bounded(name: str) -> None:
    predictor = make_predictor(name, min_history=0)
    for idx in range(600):
        turn = _bash_turn("ls", session_id=f"s{idx % 10}", turn_idx=idx // 10)
        predictor.update_turn(turn, 100, 1.0 + (idx % 3))

    est = predictor.predict_turn(_bash_turn("ls", session_id="eval", turn_idx=0), 512.0)
    assert 0 < len(est.waits_s) <= 512


def test_baseline_empirical_parity_with_core_predictor(tmp_path: Path) -> None:
    core = Predictor(min_history=2, default_p_long=0.1)
    wrapped = make_predictor("baseline_empirical", min_history=2, default_p_long=0.1)

    events = [
        (["cat"], 50, 1.0),
        (["cat"], 1500, 2.0),
        (["git"], 20, 0.5),
        (["cat", "git"], 900, 3.0),
        ([None], 4000, 4.0),
        (["cat"], 2000, 2.5),
    ]
    for cats, tokens, wait_s in events:
        core.update(cats, tokens, wait_s)
        wrapped.update(cats, tokens, wait_s)
        for query in (["cat"], ["git"], ["unknown"], ["cat", "git"], [None]):
            for thr in (100.0, 1000.0, float("inf")):
                assert wrapped.predict(query, thr) == core.predict(query, thr)

    hist_path = tmp_path / "hist.jsonl"
    _write_history_jsonl(hist_path, _make_arg_dataset(n_pairs=5), include_extended=False)
    assert wrapped.preload(hist_path, latency_scale=0.5) == core.preload(hist_path, latency_scale=0.5)
    assert wrapped.predict(["bash"], 512.0) == core.predict(["bash"], 512.0)


def test_session_markov_tracks_session_autocorrelation() -> None:
    predictor = make_predictor("session_markov", min_history=0)
    for idx in range(20):
        predictor.update_turn(
            TurnContext(session_id=f"bg{idx}", turn_idx=0, benchmark="b", categories=("bash",)),
            50 if idx % 2 == 0 else 2048,
            1.0,
        )

    for t in range(4):
        predictor.update_turn(
            TurnContext(session_id="long_s", turn_idx=t, benchmark="b", categories=("bash",)), 2048, 2.0
        )
        predictor.update_turn(
            TurnContext(session_id="short_s", turn_idx=t, benchmark="b", categories=("bash",)), 30, 2.0
        )

    p_long_sess = predictor.predict_turn(
        TurnContext(session_id="long_s", turn_idx=4, benchmark="b", categories=("bash",)), 512.0
    ).p_long
    p_short_sess = predictor.predict_turn(
        TurnContext(session_id="short_s", turn_idx=4, benchmark="b", categories=("bash",)), 512.0
    ).p_long
    assert p_long_sess > p_short_sess + 0.35


@pytest.mark.parametrize("name", ARG_AWARE_NAMES)
def test_arg_aware_predictors_separate_short_vs_long_commands(name: str) -> None:
    predictor = make_predictor(name, min_history=0)
    turns = _make_arg_dataset(n_pairs=70, wait_s=2.0)
    predictor.fit_offline(turns)

    short_probe = _bash_turn("git status", session_id="eval_s", turn_idx=0, assistant_text="check quick status")
    long_probe = _bash_turn(
        "cat logs/full_trace.log",
        session_id="eval_l",
        turn_idx=0,
        assistant_text="inspect full log and run verbose tests",
    )

    short_est = predictor.predict_turn(short_probe, 512.0)
    long_est = predictor.predict_turn(long_probe, 512.0)
    assert long_est.p_long > short_est.p_long + 0.35


def test_hedge_ensemble_weights_stay_valid_and_adapt() -> None:
    ensemble = OnlineHedgeEnsemblePredictor(min_history=0, min_weight=0.02)
    turns = _make_arg_dataset(n_pairs=70)
    ensemble.fit_offline(turns)

    min_after_renorm = 0.02 / (1.0 + 4.0 * 0.02)
    weights = ensemble.expert_weights
    assert len(weights) == 5
    assert sum(weights.values()) == pytest.approx(1.0)
    assert all(w >= min_after_renorm - 1e-9 for w in weights.values())

    for idx in range(15):
        ensemble.update_turn(_bash_turn("git status", session_id="live", turn_idx=idx), 25, 1.0)
    weights_after = ensemble.expert_weights
    assert sum(weights_after.values()) == pytest.approx(1.0)
    assert all(w >= min_after_renorm - 1e-9 for w in weights_after.values())


@pytest.mark.parametrize("name", ALL_PREDICTOR_NAMES)
def test_checkpoint_roundtrip_latency_scale_and_freeze_semantics(name: str, tmp_path: Path) -> None:
    turns = _make_arg_dataset(n_pairs=65, wait_s=2.0)
    model = make_predictor(name, min_history=0)
    model.fit_offline(turns)

    probes = (
        _bash_turn("git status", session_id="eval_a", turn_idx=0),
        _bash_turn("cat logs/full_trace.log", session_id="eval_b", turn_idx=0),
    )

    ckpt_path = tmp_path / f"{name}.npz"
    model.save_checkpoint(ckpt_path)

    # Frozen checkpoint preserves exact predictions and scales waits.
    frozen = make_predictor(name, min_history=0, online_adapt=False)
    frozen.load_checkpoint(ckpt_path, online_adapt=False, latency_scale=1.0)
    for probe in probes:
        for thr in (128.0, 512.0, 2048.0):
            orig = model.predict_turn(probe, thr)
            restored = frozen.predict_turn(probe, thr)
            assert restored.p_long == pytest.approx(orig.p_long, abs=1e-9)
            assert restored.waits_s == pytest.approx(orig.waits_s, abs=1e-9)

    scaled = make_predictor(name, min_history=0, online_adapt=False)
    scaled.load_checkpoint(ckpt_path, online_adapt=False, latency_scale=2.5)
    orig_est = model.predict_turn(probes[0], 512.0)
    scaled_est = scaled.predict_turn(probes[0], 512.0)
    assert scaled_est.waits_s == pytest.approx([w * 2.5 for w in orig_est.waits_s], abs=1e-9)

    # Frozen predictor ignores live updates (both predictions and waits stay immutable).
    before = frozen.predict_turn(probes[0], 512.0)
    for idx in range(5):
        frozen.update_turn(_bash_turn("git status", session_id="eval_a", turn_idx=idx), 4096, 99.0)
    assert frozen.predict_turn(probes[0], 512.0) == before

    # Frozen predictor still validates bad updates.
    with pytest.raises(ValueError, match="append_tokens"):
        frozen.update_turn(probes[0], -1, 1.0)

    # Online adaptation after loading checkpoint shifts predictions on a shifted target.
    adaptive = make_predictor(name, min_history=0, online_adapt=True)
    adaptive.load_checkpoint(ckpt_path, online_adapt=True, latency_scale=1.0)
    p_before = adaptive.predict_turn(probes[0], 512.0).p_long
    for idx in range(40):
        adaptive.update_turn(_bash_turn("git status", session_id=f"shift_{idx % 4}", turn_idx=idx // 4), 4096, 1.5)
    p_after = adaptive.predict_turn(probes[0], 512.0).p_long
    assert p_after > p_before


@pytest.mark.parametrize("name", ALL_PREDICTOR_NAMES)
def test_online_adapt_false_freezes_without_checkpoint(name: str) -> None:
    model = make_predictor(name, min_history=0, online_adapt=False)
    model.fit_offline(_make_arg_dataset(n_pairs=20, wait_s=1.0))
    probe = _bash_turn("git status", session_id="eval", turn_idx=0)
    before = model.predict_turn(probe, 512.0)

    for idx in range(5):
        model.update_turn(_bash_turn("git status", session_id="eval", turn_idx=idx), 4096, 50.0)
    assert model.predict_turn(probe, 512.0) == before


@pytest.mark.parametrize("name", ALL_PREDICTOR_NAMES)
def test_checkpoint_rejects_missing_corrupt_and_wrong_predictor(name: str, tmp_path: Path) -> None:
    model = make_predictor(name, min_history=0)

    with pytest.raises(ValueError, match="checkpoint not found"):
        model.load_checkpoint(tmp_path / "missing.npz")

    corrupt = tmp_path / "corrupt.npz"
    corrupt.write_bytes(b"not a valid npz archive")
    with pytest.raises(ValueError, match="invalid checkpoint"):
        model.load_checkpoint(corrupt)

    other_name = "session_markov" if name != "session_markov" else "arg_hashed_linear"
    other = make_predictor(other_name, min_history=0)
    other.fit_offline(_make_arg_dataset(n_pairs=10))
    other_ckpt = tmp_path / f"{other_name}.npz"
    other.save_checkpoint(other_ckpt)

    with pytest.raises(ValueError, match="expected checkpoint"):
        model.load_checkpoint(other_ckpt)


@pytest.mark.parametrize("name", ALL_PREDICTOR_NAMES)
def test_preload_history_jsonl_and_atomic_error(name: str, tmp_path: Path) -> None:
    good_path = tmp_path / "good_history.jsonl"
    _write_history_jsonl(good_path, _make_arg_dataset(n_pairs=15, wait_s=2.0), include_extended=True)

    model = make_predictor(name, min_history=0)
    provenance = model.preload(good_path, latency_scale=0.5)
    assert provenance["n_turns"] == 30
    assert provenance["latency_scale"] == 0.5
    est = model.predict_turn(_bash_turn("git status", session_id="eval", turn_idx=0), 512.0)
    assert est.source in ("category", "global")

    bad_path = tmp_path / "bad_history.jsonl"
    write_jsonl(
        bad_path,
        [
            {"benchmark": "b", "source_sha256": "a" * 64, "train_session_ids": ["s0"]},
            {"session_id": "s0", "turn_idx": 0, "wait_s": 1.0, "append_tokens": 100, "categories": ["bash"]},
            {"session_id": "s0", "turn_idx": 1, "wait_s": -2.0, "append_tokens": 100, "categories": ["bash"]},
        ],
    )
    fresh = make_predictor(name, min_history=0)
    with pytest.raises(ValueError, match="wait_s"):
        fresh.preload(bad_path)
    assert fresh.predict_turn(_bash_turn("git status"), 512.0).source == "default"


def test_pretrain_cli_single_all_and_formats(tmp_path: Path) -> None:
    turns = _make_arg_dataset(n_pairs=15, wait_s=2.0)
    hist_path = tmp_path / "history.jsonl"
    _write_history_jsonl(hist_path, turns, include_extended=True)

    norm_path = tmp_path / "normalized.jsonl"
    write_jsonl(
        norm_path,
        [
            {
                "session_id": "norm_s0",
                "benchmark": "openhands",
                "initial_tokens": 128,
                "final_tokens": 2500,
                "turns": [
                    {
                        "features": {
                            "session_id": "norm_s0",
                            "turn_idx": 0,
                            "benchmark": "openhands",
                            "categories": ["bash"],
                            "tool_calls": [{"kind": "tool", "name": "bash", "args": {"command": "ls"}}],
                            "prefix_tokens": 200,
                            "assistant_tokens": 40,
                            "assistant_text": "list files",
                        },
                        "append_tokens": 48,
                        "wait_s": 1.0,
                    },
                    {
                        "features": {
                            "session_id": "norm_s0",
                            "turn_idx": 1,
                            "benchmark": "openhands",
                            "categories": ["bash"],
                            "tool_calls": [{"kind": "tool", "name": "bash", "args": {"command": "cat big.log"}}],
                            "prefix_tokens": 288,
                            "assistant_tokens": 35,
                            "assistant_text": "read log",
                        },
                        "append_tokens": 2200,
                        "wait_s": 3.0,
                    },
                ],
            }
        ],
    )

    loaded = load_pretrain_turns([hist_path, norm_path], latency_scale=0.5)
    assert len(loaded) == 32
    assert loaded[-1].wait_s == pytest.approx(1.5)

    subsampled = load_pretrain_turns([hist_path, norm_path], max_turns=10)
    assert len(subsampled) == 10

    single_ckpt = tmp_path / "single" / "arg_hashed_linear.npz"
    rc = pretrain_main(
        [
            "--predictor",
            "arg_hashed_linear",
            "--input",
            str(hist_path),
            str(norm_path),
            "--out",
            str(single_ckpt),
        ]
    )
    assert rc == 0
    assert single_ckpt.is_file()
    restored = make_predictor("arg_hashed_linear", min_history=0)
    restored.load_checkpoint(single_ckpt)
    assert restored.predict_turn(_bash_turn("cat logs/full_trace.log"), 512.0).p_long > 0.5

    all_dir = tmp_path / "all_ckpts"
    rc_all = pretrain_main(["--all", "--input", str(hist_path), "--out-dir", str(all_dir)])
    assert rc_all == 0
    for name in ALL_PREDICTOR_NAMES:
        ckpt = all_dir / f"{name}.npz"
        assert ckpt.is_file()
        pred = make_predictor(name, min_history=0)
        pred.load_checkpoint(ckpt)
        est = pred.predict_turn(_bash_turn("git status"), 512.0)
        assert 0.0 <= est.p_long <= 1.0
