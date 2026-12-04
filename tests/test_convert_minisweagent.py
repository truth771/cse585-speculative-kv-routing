"""Test conversion of synthetic raw attempts without Docker or vLLM."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from common.util import write_jsonl
from traces.convert_base import SkipSession
from traces.convert_minisweagent import MiniSweAgentConverter, RawAttempt
from traces.schema import Observation, Session


class SyntheticTokenizer:
    """Provide deterministic counts for synthetic capture and conversion tests."""

    chat_template_kwargs = {"enable_thinking": False}

    def count_text_tokens(self, text: str) -> int:
        return len(text.split())

    def initial_prompt_ids(self, session: Session) -> list[int]:
        assert session.initial_len_tokens is not None
        return [1] * session.initial_len_tokens

    def observation_segment_ids(
        self, observations: Sequence[Observation], _key: Sequence[object]
    ) -> tuple[list[int], list[int]]:
        [observation] = observations
        length = observation.output_len_tokens
        return [1] * (length + 5), [length]


@pytest.fixture
def converter(monkeypatch: pytest.MonkeyPatch) -> MiniSweAgentConverter:
    converter = MiniSweAgentConverter.__new__(MiniSweAgentConverter)
    monkeypatch.setattr(converter, "tok", SyntheticTokenizer(), raising=False)
    converter.source = "swebench-verified/mini-swe-agent/linux-4090"
    converter.tokenizer_name = "Qwen/Qwen3-1.7B"
    converter.revision = "revision"
    converter.eot_ids = {99}
    converter.think_tokens = 4
    converter.malformed_wrapper_tokens = 9
    converter.manifest = {
        "sampling": {"seed": 17},
        "pins": {"chat_template_sha256": "hash", "vllm_version": "0.34.0", "harness": "2.4.6", "seed": 17},
    }
    return converter


@pytest.fixture
def attempt(tmp_path: Path) -> RawAttempt:
    return RawAttempt(
        path=tmp_path,
        start={
            "host_label": "linux-4090",
            "benchmark": "swebench-verified",
            "task_id": "task",
            "attempt_id": "a0",
            "run_id": "run",
            "stage": "smoke",
        },
        requests=[
            {
                "content": "ls",
                "error": None,
                "call_index": 0,
                "t_send": 0,
                "t_done": 1_000_000_000,
                "token_ids": [1, 99],
                "prompt_token_ids": [1],
                "usage": {"prompt_tokens": 10},
                "finish_reason": "stop",
            },
            {
                "content": "",
                "error": None,
                "call_index": 1,
                "t_send": 4_000_000_000,
                "t_done": 5_000_000_000,
                "token_ids": [99],
                "prompt_token_ids": [1],
                "usage": {"prompt_tokens": 14},
                "finish_reason": "stop",
            },
        ],
        tools={
            0: {
                "command": "ls -l",
                "t_start": 2_000_000_000,
                "t_end": 3_000_000_000,
                "returncode": 0,
                "exception_info": None,
            },
            1: {"command": "echo done", "t_start": 6_000_000_000, "t_end": 7_000_000_000, "raw_output": "done"},
        },
        observations={0: {"kind": "tool", "content": "full tool output"}},
        sandbox=[],
        messages=[{"role": "system", "content": "system"}, {"role": "user", "content": "task"}],
        result={"termination": "submitted", "submission": "done"},
    )


@pytest.mark.parametrize(("trailing_output", "trailing_tokens"), [(None, 1), ("full trailing output", 3)])
def test_uses_delivered_output_and_records_trailing_execution(
    converter: MiniSweAgentConverter, attempt: RawAttempt, trailing_output: str | None, trailing_tokens: int
) -> None:
    if trailing_output is not None:
        trailing = {"kind": "tool", "content": trailing_output}
        attempt = replace(attempt, observations=attempt.observations | {1: trailing})

    session = converter.convert_one(attempt)
    [turn] = session.turns
    [observation] = turn.observations

    assert (observation.role, observation.name, observation.output_len_tokens) == ("user", "ls", 3)
    assert observation.latency_s == 1.0
    assert turn.wait_s == 3.0
    assert session.meta["trailing_observation"] == {
        "name": "echo",
        "output_len_tokens": trailing_tokens,
        "latency_s": 1.0,
    }
    assert session.final_len_tokens == session.meta["n_clamped_empty_turns"] == 1


def test_format_error_becomes_scaffold(converter: MiniSweAgentConverter, attempt: RawAttempt) -> None:
    attempt = replace(attempt, observations={0: {"kind": "format_error", "content": "format error"}})
    session = converter.convert_one(attempt)
    observation = session.turns[0].observations[0]

    assert (observation.kind, observation.name, observation.latency_s) == ("scaffold", "format_error", 0.0)
    assert session.meta["context_drift"]["format_errors"] == 10


def test_skips_interrupted_attempt_without_trajectory(tmp_path: Path) -> None:
    (tmp_path / "result.json").write_text('{"termination":"interrupted"}')
    with pytest.raises(SkipSession, match="interrupted"):
        RawAttempt.read(tmp_path)


def test_terminal_event_must_match_result_before_conversion(tmp_path: Path) -> None:
    result = {"termination": "submitted", "exit_status": "Submitted", "submission": "original"}
    (tmp_path / "result.json").write_text(json.dumps(result))
    write_jsonl(
        tmp_path / "events.jsonl",
        [
            {"event": "attempt_start", "event_version": 1},
            result | {"event": "attempt_end", "event_version": 1, "submission": "different"},
        ],
    )

    with pytest.raises(ValueError, match="terminal event differs from result"):
        RawAttempt.read(tmp_path)


def test_conversion_reports_malformed_attempt_and_keeps_good_one(
    converter: MiniSweAgentConverter, attempt: RawAttempt, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "result.json").write_text("{")
    good = tmp_path / "good"
    read_attempt = RawAttempt.read

    def read_test_attempt(path: Path) -> RawAttempt:
        return attempt if path == good else read_attempt(path)

    monkeypatch.setattr(RawAttempt, "read", read_test_attempt)
    monkeypatch.setattr(converter, "iter_raw", lambda _: iter([bad, good]))

    output = tmp_path / "converted.jsonl"
    report = converter.run([], output)
    assert report.n_written == 1
    assert set(report.invalid) == {str(bad)}
    original = output.read_bytes()
    converter.run([], output)
    assert output.read_bytes() == original


def test_conversion_preserves_previous_files_if_input_scan_aborts(
    converter: MiniSweAgentConverter, attempt: RawAttempt, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_input(_inputs: list[Path]) -> Iterator[RawAttempt]:
        yield attempt
        raise ValueError("unreadable ledger")

    output = tmp_path / "converted.jsonl"
    output.write_text("previous\n")
    report_path = output.with_suffix(".report.json")
    report_path.write_text('{"n_written":3}\n')

    monkeypatch.setattr(converter, "iter_raw", broken_input)
    with pytest.raises(ValueError, match="unreadable ledger"):
        converter.run([], output)

    assert output.read_text() == "previous\n"
    assert report_path.read_text() == '{"n_written":3}\n'
