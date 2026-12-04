"""Verify session partitioning and replay-planned training artifacts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from analysis import _predictor_traces, predictor_split
from common import config, util
from proxy import predictor
from replayer import tokens
from tests import predictor_helpers as helpers
from traces import schema


def test_hash_is_stable_across_processes() -> None:
    ids = ["alpha", "beta", "gamma", "delta", "ε"]
    expected = [True, False, True, False, True]
    script = (
        "import json, sys; from analysis import predictor_split;"
        " print(json.dumps([predictor_split.is_training_session(s) for s in sys.argv[1:]]))"
    )
    for seed in ("12", "99"):
        output = subprocess.check_output(
            [sys.executable, "-c", script, *ids], env={**os.environ, "PYTHONHASHSEED": seed}, text=True
        )
        assert json.loads(output) == expected


def test_split_rejects_a_mislabeled_workload(tmp_path: Path) -> None:
    session = helpers.synthetic_session("browsecomp-plus", True, []).model_copy(update={"meta": {}})
    traces = tmp_path / "traces.jsonl"
    schema.write_sessions(traces, [session])

    with pytest.raises(ValueError, match="does not belong to swebench-verified"):
        predictor_split.partition_sessions(traces, "swebench-verified")


def test_artifacts_keep_the_complete_split_but_only_replayable_train_turns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    benchmark = "swebench-verified"
    settings = helpers.synthetic_settings(monkeypatch, tmp_path, max_model_len=64)

    tool = schema.Observation(name="shell", args={"command": "cd /work && /bin/cat a"}, output_len_tokens=6)
    non_tool = schema.Observation(kind="scaffold", name="format_error", output_len_tokens=8)
    train = helpers.synthetic_session(
        benchmark,
        True,
        [
            schema.Turn(turn_idx=0, assistant_len_tokens=1, observations=[tool, non_tool]),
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
        "seed": 0,
        "filler_seed": 0,
        "latency_model_sha256": util.sha256_file(settings.latency_model),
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
            (0, 4, 6 + 8 + 5, ["cat", None]),
            (1, 3, 8 + 5, [None]),
            (2, 5, 6 + 5, ["cat"]),
        ]
    ]

    estimator = predictor.Predictor(min_history=0)
    estimator.preload(output / "history.jsonl")
    assert estimator.predict(["cat"], 11) == predictor.Estimate(1, (5,), "category", 1)
    assert estimator.predict(["unknown"], 12) == predictor.Estimate(1 / 2, (4, 3, 5), "global", 2)


def test_replay_defaults_match_shipped_config() -> None:
    settings = config.load_config()
    replay = settings["replay"]

    assert _predictor_traces.ReplaySettings() == _predictor_traces.ReplaySettings(
        max_model_len=settings["model"]["max_model_len"],
        margin_tokens=replay["margin_tokens"],
        latency_model=config.require_path(replay["latency_model"], key="replay.latency_model"),
        seed=replay["seed"],
        filler_seed=replay["filler_seed"],
        filler_corpus=config.resolve_path(replay["filler_corpus"]),
    )


def test_cli_exports_full_held_out_sessions_in_source_order(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    benchmark = "browsecomp-plus"
    settings = helpers.synthetic_settings(monkeypatch, tmp_path)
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
        "--latency-model",
        str(settings.latency_model),
        "--output-dir",
        str(output),
        "--eval-jsonl",
    ]

    assert predictor_split.main([*args, str(filtered)]) == 0
    assert schema.load_sessions(filtered) == [first, second]
    split = json.loads((output / "split.json").read_text(encoding="utf-8"))
    assert split["eval_sha256"] == util.sha256_file(filtered)

    with pytest.raises(SystemExit) as exc:
        predictor_split.main([*args, str(traces)])
    assert exc.value.code == 2
    assert schema.load_sessions(traces) == [first, train, second]


def test_cli_reports_unsupported_tokenizer_revision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class LegacyTokenizer:
        def __init__(self, _name: str, _filler_corpus: Path | None, _filler_seed: int) -> None:
            pytest.fail("unsupported tokenizer options must be rejected before construction")

    monkeypatch.setattr(tokens, "ChatTokenizer", LegacyTokenizer)
    benchmark = "swebench-verified"
    session = helpers.synthetic_session(benchmark, True, [])
    session.meta["tokenizer_revision"] = "pinned"
    traces = tmp_path / "traces.jsonl"
    schema.write_sessions(traces, [session])

    with pytest.raises(SystemExit) as exc:
        predictor_split.main([str(traces), "--benchmark", benchmark, "--output-dir", str(tmp_path / "split")])
    assert exc.value.code == 2
    message = capsys.readouterr().err
    assert "revision" in message and "does not support these options" in message
    assert not (tmp_path / "split").exists()


def test_replay_forwards_tokenizer_options_when_supported(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class FutureSession(schema.Session):
        chat_template_kwargs: dict[str, bool]

    class FutureTokenizer(helpers.SyntheticTokenizer):
        def __init__(self, _name: str, *_args: object, revision: str, chat_template_kwargs: dict[str, bool]) -> None:
            received.append((revision, chat_template_kwargs))

    benchmark = "swebench-verified"
    settings = helpers.synthetic_settings(monkeypatch, tmp_path)
    received = []
    monkeypatch.setattr(tokens, "ChatTokenizer", FutureTokenizer)
    session = helpers.synthetic_session(benchmark, True, [])
    session.meta["tokenizer_revision"] = "pinned"
    future = FutureSession.model_validate({**session.model_dump(), "chat_template_kwargs": {"enable_thinking": False}})

    provenance = _predictor_traces.planner_provenance([future], settings)
    list(_predictor_traces.replay_turns([future], settings))
    assert provenance["tokenizer"] == {
        "name": "synthetic",
        "revision": "pinned",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    assert received == [("pinned", {"enable_thinking": False})]


@pytest.mark.parametrize(("source", "expected"), [("swe-bench/swe-agent", "cat"), ("custom/swe-agent", "shell")])
def test_training_categories_follow_trace_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, source: str, expected: str
) -> None:
    benchmark = "swebench-verified"
    settings = helpers.synthetic_settings(monkeypatch, tmp_path)
    tool = schema.Observation(name="shell", args={"command": "/bin/cat a"}, output_len_tokens=6)
    train = helpers.synthetic_session(
        benchmark, True, [schema.Turn(turn_idx=0, assistant_len_tokens=1, observations=[tool], wait_s=1)]
    ).model_copy(update={"source": source})
    traces, output = tmp_path / "source.jsonl", tmp_path / "split"
    schema.write_sessions(traces, [train])

    predictor_split.write_split(traces, benchmark, output, settings)

    _, row = util.read_jsonl(output / "history.jsonl")
    assert row["categories"] == [expected]


@pytest.mark.parametrize("value", ["-1", ".inf", ".nan"])
def test_invalid_modeled_wait_prevents_split_artifacts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str
) -> None:
    benchmark = "swebench-verified"
    settings = helpers.synthetic_settings(monkeypatch, tmp_path)
    settings.latency_model.write_text(f"default: {{dist: constant, value_s: {value}}}\n", encoding="utf-8")
    tool = schema.Observation(name="shell", output_len_tokens=4)
    train = helpers.synthetic_session(
        benchmark, True, [schema.Turn(turn_idx=0, assistant_len_tokens=1, observations=[tool])]
    )
    traces, output, evaluation = (tmp_path / name for name in ("source.jsonl", "split", "eval.jsonl"))
    schema.write_sessions(traces, [train])

    with pytest.raises(ValueError, match=r"turn 0: wait_s must be finite and nonnegative"):
        predictor_split.write_split(traces, benchmark, output, settings, eval_jsonl=evaluation)

    assert not output.exists()
    assert not evaluation.exists()


@pytest.mark.parametrize("filename", ["history.jsonl", "split.json", "eval.jsonl"])
@pytest.mark.parametrize("target_name", ["source", "latency", "corpus"])
@pytest.mark.parametrize("link_method", ["symlink_to", "hardlink_to"])
def test_rejects_output_aliases_of_inputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, filename: str, target_name: str, link_method: str
) -> None:
    benchmark = "swebench-verified"
    settings = helpers.synthetic_settings(monkeypatch, tmp_path)
    traces, corpus, output = tmp_path / "source.jsonl", tmp_path / "corpus.txt", tmp_path / "split"
    schema.write_sessions(traces, [helpers.synthetic_session(benchmark, True, [])])
    corpus.write_text("filler", encoding="utf-8")
    settings = replace(settings, filler_corpus=corpus)
    protected = {"source": traces, "latency": settings.latency_model, "corpus": corpus}
    original = {path: path.read_bytes() for path in protected.values()}
    output.mkdir()

    alias = output / filename
    getattr(alias, link_method)(protected[target_name])

    with pytest.raises(ValueError, match="output path .* conflicts"):
        predictor_split.write_split(traces, benchmark, output, settings, eval_jsonl=output / "eval.jsonl")

    assert {path: path.read_bytes() for path in original} == original
    assert list(output.iterdir()) == [alias]


@pytest.mark.parametrize("link_method", ["symlink_to", "hardlink_to"])
def test_rejects_aliased_split_artifacts(tmp_path: Path, link_method: str) -> None:
    traces, history, manifest = (tmp_path / name for name in ("source.jsonl", "history.jsonl", "split.json"))
    history.write_text("previous history", encoding="utf-8")
    getattr(manifest, link_method)(history)

    with pytest.raises(ValueError, match=r"split\.json conflicts with .*history\.jsonl"):
        predictor_split.write_split(traces, "swebench-verified", tmp_path)

    assert history.read_text(encoding="utf-8") == "previous history"


@pytest.mark.parametrize("export", ["dangling_alias", "nested_file"])
def test_rejects_export_conflicts_with_missing_artifacts(tmp_path: Path, export: str) -> None:
    output = tmp_path / "split"
    history = output / "history.jsonl"
    evaluation = history / "eval.jsonl" if export == "nested_file" else tmp_path / "eval.jsonl"
    if export == "dangling_alias":
        evaluation.symlink_to(history)

    with pytest.raises(ValueError, match=r"eval\.jsonl conflicts with .*history\.jsonl"):
        predictor_split.write_split(tmp_path / "source.jsonl", "swebench-verified", output, eval_jsonl=evaluation)

    assert not output.exists()


def test_does_not_overwrite_export_with_case_aliased_history(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    benchmark = "swebench-verified"
    settings = helpers.synthetic_settings(monkeypatch, tmp_path)
    held_out = helpers.synthetic_session(benchmark, False, [])
    traces, output = tmp_path / "source.jsonl", tmp_path / "split"
    schema.write_sessions(traces, [held_out])
    if not traces.with_name("SOURCE.JSONL").exists():
        pytest.skip("requires a case-insensitive filesystem")

    evaluation = output / "HISTORY.JSONL"
    with pytest.raises(ValueError, match=r"history\.jsonl conflicts with .*HISTORY\.JSONL"):
        predictor_split.write_split(traces, benchmark, output, settings, eval_jsonl=evaluation)

    assert schema.load_sessions(evaluation) == [held_out]
    assert not (output / "split.json").exists()


def test_export_failure_does_not_publish_manifest(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    benchmark = "swebench-verified"
    settings = helpers.synthetic_settings(monkeypatch, tmp_path)
    traces, output = tmp_path / "source.jsonl", tmp_path / "split"
    schema.write_sessions(traces, [helpers.synthetic_session(benchmark, False, [])])

    def fail_export(*_args: object) -> None:
        raise OSError("export failed")

    monkeypatch.setattr(schema, "write_sessions", fail_export)
    with pytest.raises(OSError, match="export failed"):
        predictor_split.write_split(traces, benchmark, output, settings, eval_jsonl=tmp_path / "eval.jsonl")

    assert not (output / "split.json").exists()
