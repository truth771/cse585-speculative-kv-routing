"""Verify session partitioning and replay-planned training artifacts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from analysis import _predictor_traces
from analysis._predictor_traces import ReplaySettings, replay_turns
from analysis.predictor_split import is_training_session, partition_sessions, write_split
from analysis.predictor_split import main as split_main
from common.config import load_config, resolve_path
from common.util import read_jsonl, sha256_file
from proxy.predictor import Estimate, Predictor
from traces.schema import Observation, Session, Turn, load_sessions, write_sessions


class SyntheticTokenizer:
    def __init__(self, _name: str, *_args: object, **_kwargs: object) -> None:
        pass

    def initial_prompt_ids(self, session: Session) -> list[int]:
        return [1] * (session.initial_len_tokens or 10)

    def observation_segment_ids(self, observations: list[Observation], _key: object) -> tuple[list[int], list[int]]:
        lengths = [observation.output_len_tokens for observation in observations]
        return [1] * (sum(lengths) + 5), lengths


def synthetic_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, max_model_len: int = 1024) -> ReplaySettings:
    monkeypatch.setattr(_predictor_traces, "ChatTokenizer", SyntheticTokenizer)
    latency = tmp_path / "latency.yaml"
    latency.write_text("default: {dist: constant, value_s: 2}\n", encoding="utf-8")
    return ReplaySettings(max_model_len=max_model_len, margin_tokens=0, latency_model=latency)


def synthetic_session(benchmark: str, training: bool, turns: list[Turn]) -> Session:
    session_id = next(candidate for i in range(100) if is_training_session(candidate := f"{benchmark}:{i}") == training)
    return Session(
        session_id=session_id,
        source=f"{benchmark}/synthetic",
        tokenizer="synthetic",
        initial_len_tokens=10,
        final_len_tokens=1,
        turns=turns,
        meta={"benchmark": benchmark},
    )


def test_hash_is_stable_across_processes() -> None:
    ids = ["alpha", "beta", "gamma", "delta", "ε"]
    expected = [True, False, True, False, True]
    script = (
        "import json, sys; from analysis.predictor_split import is_training_session;"
        " print(json.dumps([is_training_session(s) for s in sys.argv[1:]]))"
    )
    for seed in ("12", "99"):
        output = subprocess.check_output(
            [sys.executable, "-c", script, *ids], env={**os.environ, "PYTHONHASHSEED": seed}, text=True
        )
        assert json.loads(output) == expected


def test_split_rejects_a_mislabeled_workload(tmp_path: Path) -> None:
    session = synthetic_session("browsecomp-plus", True, []).model_copy(update={"meta": {}})
    traces = tmp_path / "traces.jsonl"
    write_sessions(traces, [session])

    with pytest.raises(ValueError, match="does not belong to swebench-verified"):
        partition_sessions(traces, "swebench-verified")


def test_artifacts_keep_the_complete_split_but_only_replayable_train_tools(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    benchmark = "swebench-verified"
    settings = synthetic_settings(monkeypatch, tmp_path, max_model_len=64)
    tool = Observation(name="shell", args={"command": "cd /work && /bin/cat a"}, output_len_tokens=6)
    non_tool = Observation(kind="scaffold", name="format_error", output_len_tokens=8)
    train = synthetic_session(
        benchmark,
        True,
        [
            Turn(turn_idx=0, assistant_len_tokens=1, observations=[tool, non_tool]),
            Turn(turn_idx=1, assistant_len_tokens=1, observations=[non_tool], wait_s=3),
            Turn(turn_idx=2, assistant_len_tokens=1, observations=[tool], wait_s=5),
            Turn(turn_idx=3, assistant_len_tokens=1, observations=[tool], wait_s=99),
        ],
    )
    dropped = train.model_copy(update={"session_id": train.session_id + ":drop", "initial_len_tokens": 70})
    while not is_training_session(dropped.session_id):
        dropped.session_id += "x"
    evaluation = synthetic_session(
        benchmark, False, [Turn(turn_idx=0, assistant_len_tokens=1, observations=[tool], wait_s=100)]
    )
    traces, output = tmp_path / "traces.jsonl", tmp_path / benchmark
    write_sessions(traces, [evaluation, dropped, train])
    split = write_split(traces, benchmark, output, settings)

    assert split == json.loads((output / "split.json").read_text())
    assert split["train"] == sorted([dropped.session_id, train.session_id])
    assert split["eval"] == [evaluation.session_id]
    assert not set(split["train"]) & set(split["eval"])
    assert set(split["train"]) | set(split["eval"]) == {train.session_id, dropped.session_id, evaluation.session_id}
    header, *rows = read_jsonl(output / "history.jsonl")
    assert header["train_session_ids"] == split["train"]
    assert header["source_sha256"] == split["source_sha256"] == sha256_file(traces)
    assert header["benchmark"] == split["benchmark"] == benchmark
    assert split["history_sha256"] == sha256_file(output / "history.jsonl")
    assert split["planner"] == {
        "max_model_len": 64,
        "margin_tokens": 0,
        "seed": 0,
        "filler_seed": 0,
        "latency_model_sha256": sha256_file(settings.latency_model),
        "filler_corpus_sha256": None,
        "tokenizer": {"name": "synthetic", "revision": None, "chat_template_kwargs": None},
    }
    assert [(row["session_id"], row["turn_idx"], row["category"], row["wait_s"]) for row in rows] == [
        (train.session_id, 0, "cat", 4),
        (train.session_id, 2, "cat", 5),
    ]
    assert header["non_tool_turn_waits"] == [{"session_id": train.session_id, "turn_idx": 1, "wait_s": 3.0}]
    predictor = Predictor(min_history=0)
    predictor.preload(output / "history.jsonl")
    assert predictor.predict(["cat"], 6) == Estimate(1, (5,), "category", 2)
    assert sorted(predictor.predict(["unknown"], 6).waits_s) == [3, 4, 5]


def test_replay_defaults_match_shipped_config() -> None:
    config = load_config()
    replay = config["replay"]
    assert ReplaySettings() == ReplaySettings(
        max_model_len=config["model"]["max_model_len"],
        margin_tokens=replay["margin_tokens"],
        latency_model=resolve_path(replay["latency_model"]),
        seed=replay["seed"],
        filler_seed=replay["filler_seed"],
        filler_corpus=resolve_path(replay["filler_corpus"]),
    )


def test_cli_exports_full_held_out_sessions_in_source_order(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    benchmark = "browsecomp-plus"
    settings = synthetic_settings(monkeypatch, tmp_path)
    train = synthetic_session(benchmark, True, [])
    held_out_ids = [sid for i in reversed(range(10)) if not is_training_session(sid := f"held-out:{i}")]
    first, second = [
        synthetic_session(benchmark, False, []).model_copy(
            update={"session_id": session_id, "initial_len_tokens": 99_999}
        )
        for session_id in held_out_ids[:2]
    ]
    traces, output, filtered = tmp_path / "source.jsonl", tmp_path / "split", tmp_path / "held-out" / "eval.jsonl"
    write_sessions(traces, [first, train, second])
    args = [
        str(traces),
        "--benchmark",
        benchmark,
        "--latency-model",
        str(settings.latency_model),
        "--output-dir",
        str(output),
        "--eval-jsonl",
    ]

    assert split_main([*args, str(filtered)]) == 0
    assert load_sessions(filtered) == [first, second]
    with pytest.raises(SystemExit) as exc:
        split_main([*args, str(traces)])
    assert exc.value.code == 2
    assert load_sessions(traces) == [first, train, second]


def test_cli_reports_unsupported_tokenizer_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class LegacyTokenizer:
        def __init__(self, _name: str, _filler_corpus: Path | None, _filler_seed: int) -> None:
            pytest.fail("unsupported tokenizer options must be rejected before construction")

    monkeypatch.setattr(_predictor_traces, "ChatTokenizer", LegacyTokenizer)
    benchmark = "swebench-verified"
    session = synthetic_session(benchmark, True, [])
    session.meta["tokenizer_revision"] = "pinned"
    traces = tmp_path / "traces.jsonl"
    write_sessions(traces, [session])

    with pytest.raises(SystemExit) as exc:
        split_main([str(traces), "--benchmark", benchmark, "--output-dir", str(tmp_path / "split")])
    assert exc.value.code == 2
    message = capsys.readouterr().err
    assert "revision" in message and "does not support these options" in message
    assert not (tmp_path / "split").exists()


def test_replay_forwards_tokenizer_options_when_supported(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class FutureSession(Session):
        chat_template_kwargs: dict[str, bool]

    class FutureTokenizer(SyntheticTokenizer):
        def __init__(self, _name: str, *_args: object, revision: str, chat_template_kwargs: dict[str, bool]) -> None:
            received.append((revision, chat_template_kwargs))

    benchmark = "swebench-verified"
    settings = synthetic_settings(monkeypatch, tmp_path)
    received = []
    monkeypatch.setattr(_predictor_traces, "ChatTokenizer", FutureTokenizer)
    session = synthetic_session(benchmark, True, [])
    session.meta["tokenizer_revision"] = "pinned"
    future = FutureSession(**{**session.model_dump(), "chat_template_kwargs": {"enable_thinking": False}})

    provenance = _predictor_traces.planner_provenance([future], settings)
    list(replay_turns(benchmark, [future], settings))
    assert provenance["tokenizer"] == {
        "name": "synthetic",
        "revision": "pinned",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    assert received == [("pinned", {"enable_thinking": False})]
