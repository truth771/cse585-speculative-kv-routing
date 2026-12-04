"""Verify session partitioning and replay-planned training artifacts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from analysis import _predictor_traces
from analysis._predictor_traces import ReplaySettings
from analysis.predictor_split import is_training_session, partition_sessions, write_split
from common.util import read_jsonl, sha256_file
from proxy.predictor import Estimate, Predictor
from traces.schema import Observation, Session, Turn, write_sessions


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
    assert [(row["session_id"], row["turn_idx"], row["category"], row["wait_s"]) for row in rows] == [
        (train.session_id, 0, "cat", 4),
        (train.session_id, 2, "cat", 5),
    ]
    assert header["non_tool_turn_waits"] == [{"session_id": train.session_id, "turn_idx": 1, "wait_s": 3.0}]
    predictor = Predictor(min_history=0)
    predictor.preload(output / "history.jsonl")
    assert predictor.predict(["cat"], 6) == Estimate(1, (5,), "category", 2)
    assert sorted(predictor.predict(["unknown"], 6).waits_s) == [3, 4, 5]
