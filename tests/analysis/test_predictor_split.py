"""Verify session partitioning and replay-planned training artifacts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from analysis import _predictor_traces, predictor_split
from common import util
from proxy import predictor
from proxy.predictors import make_predictor
from replayer import tokens
from tests.analysis import predictor_helpers as helpers
from traces import schema


def test_hash_is_stable_across_processes() -> None:
    ids = ["alpha", "beta", "gamma", "delta", "ε"]

    expected = [False, False, False, False, True]

    script = (
        "import json, sys; from analysis import predictor_split;"
        " print(json.dumps([predictor_split.is_training_session(s) for s in sys.argv[1:]]))"
    )

    for seed in ("12", "99"):
        output = subprocess.check_output(
            [sys.executable, "-c", script, *ids], env={**os.environ, "PYTHONHASHSEED": seed}, text=True
        )

        assert json.loads(output) == expected


def test_train_percent_sets_the_training_share() -> None:
    ids = [f"session-{i}" for i in range(2000)]
    for percent in (25, 50):
        share = sum(predictor_split.is_training_session(s, percent) for s in ids) / len(ids)
        assert abs(share - percent / 100) < 0.04
    assert all(predictor_split.is_training_session(s, 25) <= predictor_split.is_training_session(s, 50) for s in ids)
    with pytest.raises(ValueError, match="train_percent"):
        predictor_split.is_training_session("alpha", 0)


@pytest.mark.parametrize(("parallel", "first_wait_s"), [(False, 4), (True, 2)])
def test_artifacts_keep_the_complete_split_but_only_replayable_train_turns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, parallel: bool, first_wait_s: float
) -> None:
    benchmark = "swebench-verified"
    settings = helpers.synthetic_settings(monkeypatch, max_model_len=64)

    tool = schema.Observation(
        name="shell",
        args={"command": "cd /work && /bin/cat a"},
        output_len_tokens=6,
        latency_s=2,
        latency_source="recorded",
    )

    non_tool = schema.Observation(
        kind="scaffold",
        name="format_error",
        output_len_tokens=8,
        latency_s=2,
        latency_source="recorded",
    )

    train = helpers.synthetic_session(
        benchmark,
        True,
        [
            schema.Turn(turn_idx=0, assistant_len_tokens=1, observations=[tool, non_tool], parallel=parallel),
            schema.Turn(turn_idx=1, assistant_len_tokens=1, observations=[non_tool], wait_s=3),
            schema.Turn(turn_idx=2, assistant_len_tokens=1, observations=[tool], wait_s=5),
            schema.Turn(turn_idx=3, assistant_len_tokens=1, observations=[tool], wait_s=99),
        ],
    )

    dropped = train.model_copy(update={"session_id": train.session_id + ":drop", "initial_len_tokens": 70})
    while not predictor_split.is_training_session(dropped.session_id):
        dropped.session_id += "x"
    evaluation = helpers.synthetic_session(
        benchmark, False, [schema.Turn(turn_idx=0, assistant_len_tokens=1, observations=[tool], wait_s=100)]
    )

    traces, output = tmp_path / "traces.jsonl", tmp_path / benchmark
    schema.write_sessions(traces, [evaluation, dropped, train])

    split = predictor_split.write_split(traces, benchmark, output, settings)

    assert split == json.loads((output / "split.json").read_text(encoding="utf-8"))
    assert split["train"] == sorted([dropped.session_id, train.session_id])
    assert split["eval"] == [evaluation.session_id]
    assert not set(split["train"]) & set(split["eval"])
    assert set(split["train"]) | set(split["eval"]) == {train.session_id, dropped.session_id, evaluation.session_id}

    header, *rows = util.read_jsonl(output / "history.jsonl")
    assert header["train_session_ids"] == split["train"]
    assert header["source_sha256"] == split["source_sha256"] == util.sha256_file(traces)
    assert header["benchmark"] == split["benchmark"] == benchmark
    assert split["history_sha256"] == util.sha256_file(output / "history.jsonl")
    assert "eval_sha256" not in split

    assert split["planner"] == {
        "category_source": "session.source",
        "max_model_len": 64,
        "margin_tokens": 0,
        "filler_seed": 0,
        "filler_corpus_sha256": None,
        "tokenizer": {"name": "synthetic", "revision": None, "chat_template_kwargs": None},
    }

    # The synthetic tokenizer appends five template tokens to the outputs.
    assert rows == [
        {
            "session_id": train.session_id,
            "turn_idx": turn_idx,
            "wait_s": wait_s,
            "append_tokens": append_tokens,
            "categories": categories,
        }
        for turn_idx, wait_s, append_tokens, categories in [
            (0, first_wait_s, 6 + 8 + 5, ["cat", None]),
            (1, 3, 8 + 5, [None]),
            (2, 5, 6 + 5, ["cat"]),
        ]
    ]

    estimator = make_predictor("baseline_empirical", min_history=0)
    estimator.preload(output / "history.jsonl")
    cat, unknown = (predictor.TurnContext("s", 0, benchmark, (name,)) for name in ("cat", "unknown"))
    assert estimator.predict_turn(cat, 11) == predictor.Estimate(1, (5,), "category", 1)
    assert estimator.predict_turn(unknown, 12) == predictor.Estimate(1 / 2, (first_wait_s, 3, 5), "global", 2)


def test_cli_exports_full_held_out_sessions_in_source_order(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    benchmark = "browsecomp-plus"
    helpers.synthetic_settings(monkeypatch)
    train = helpers.synthetic_session(benchmark, True, [])
    held_out_ids = [sid for i in reversed(range(10)) if not predictor_split.is_training_session(sid := f"held-out:{i}")]

    first, second = [
        helpers.synthetic_session(benchmark, False, []).model_copy(
            update={
                "session_id": session_id,
                "initial_len_tokens": 99_999,
            }
        )
        for session_id in held_out_ids[:2]
    ]

    traces, output, filtered = tmp_path / "source.jsonl", tmp_path / "split", tmp_path / "held-out" / "eval.jsonl"
    schema.write_sessions(traces, [first, train, second])

    args = [
        str(traces),
        "--benchmark",
        benchmark,
        "--output-dir",
        str(output),
        "--eval-jsonl",
    ]

    assert predictor_split.main([*args, str(filtered)]) == 0
    assert schema.load_sessions(filtered) == [first, second]
    split = json.loads((output / "split.json").read_text(encoding="utf-8"))
    assert split["eval_sha256"] == util.sha256_file(filtered)


def test_replay_forwards_trace_tokenizer_options(monkeypatch: pytest.MonkeyPatch) -> None:
    class RecordingTokenizer(helpers.SyntheticTokenizer):
        def __init__(self, _name: str, *_args: object, revision: str, chat_template_kwargs: dict[str, bool]) -> None:
            received.append((revision, chat_template_kwargs))

    benchmark = "swebench-verified"
    settings = helpers.synthetic_settings(monkeypatch)
    received = []
    monkeypatch.setattr(tokens, "ChatTokenizer", RecordingTokenizer)
    session = helpers.synthetic_session(benchmark, True, [])
    session.meta["tokenizer_revision"] = "pinned"
    session.chat_template_kwargs = {"enable_thinking": False}

    provenance = _predictor_traces.planner_provenance([session], settings)
    list(_predictor_traces.replay_turns([session], settings))
    assert provenance["tokenizer"] == {
        "name": "synthetic",
        "revision": "pinned",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    assert received == [("pinned", {"enable_thinking": False})]
