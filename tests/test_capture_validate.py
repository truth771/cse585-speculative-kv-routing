"""Exercise the raw-to-accepted capture handoff with synthetic attempts."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from capture.coverage import report as coverage_report
from capture.ledger import Ledger
from common.util import sha256_file, write_jsonl
from replayer import replay
from tests.test_convert_minisweagent import SyntheticTokenizer
from traces.convert_minisweagent import MiniSweAgentConverter, RawAttempt
from traces.schema import load_sessions, write_sessions

BENCHMARK = "swebench-verified"
HOST = "linux-4090"
TEMPLATE = "synthetic capture template"


@pytest.fixture
def validator():
    pytest.importorskip("minisweagent")
    from capture import validate

    return validate


@pytest.fixture
def converter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, validator) -> MiniSweAgentConverter:
    class CaptureTokenizer(SyntheticTokenizer):
        hf = SimpleNamespace(chat_template=TEMPLATE)

    tok = CaptureTokenizer()
    converter = MiniSweAgentConverter.__new__(MiniSweAgentConverter)
    converter.tok = tok
    converter.benchmark = BENCHMARK
    converter.source = f"{BENCHMARK}/mini-swe-agent/{HOST}"
    converter.tokenizer_name = "synthetic"
    converter.revision = "revision"
    converter.eot_ids = {99}
    converter.think_tokens = 4
    converter.malformed_wrapper_tokens = 9
    converter.manifest = {
        "run_id": tmp_path.name,
        "host_label": HOST,
        "sampling": {"seed": 17},
        "chat_template_kwargs": tok.chat_template_kwargs,
        "pins": {
            "chat_template_sha256": sha256(TEMPLATE.encode()).hexdigest(),
            "vllm_version": "0.34.0",
            "harness": "2.4.6",
            "seed": 17,
        },
    }
    monkeypatch.setattr(validator, "assert_isolated", lambda *_: None)
    monkeypatch.setattr(replay, "ChatTokenizer", lambda *_, **__: tok)
    return converter


def _record_attempt(
    ledger: Ledger,
    converter: MiniSweAgentConverter,
    task: str,
    *,
    last_output_tokens: int = 2048,
    final_generation_tokens: int = 1,
    termination: str = "step_limit",
) -> Path:
    from capture.instrumented import message_hash

    record = ledger.start(BENCHMARK, task, "pilot")
    path = ledger.attempt_path(record)
    start = {key: value for key, value in record.items() if key != "event"} | {
        "host_label": HOST,
        "run_id": ledger.root.name,
    }
    events = [{"event": "attempt_start", **start}, {"event": "sandbox", "inspect": {}, "image_env": []}]
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}]
    request = {
        "sampling": converter.manifest["sampling"],
        "chat_template_kwargs": converter.manifest["chat_template_kwargs"],
    }
    output_lengths = [2048, 2048, last_output_tokens, 5]
    prompt_tokens = 1
    for idx, length in enumerate(output_lengths):
        t = 10 * idx
        generation_tokens = final_generation_tokens if idx == len(output_lengths) - 1 else 1
        request = request | {
            "event": "model_request",
            "call_index": idx,
            "request_attempt": 1,
            "t_send": t,
            "t_first_token": t + 1,
            "t_done": t + 2,
            "http_status": 200,
            "error": None,
            "content": "ls",
            "finish_reason": "stop",
            "token_ids": [1] * generation_tokens + [99],
            "prompt_token_ids": [1] * prompt_tokens,
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": generation_tokens + 1},
            "messages_sha256": message_hash([{k: v for k, v in msg.items() if k != "extra"} for msg in messages]),
        }
        events.append(request)
        messages.append({"role": "assistant", "content": "ls", "extra": {"actions": [{"command": "ls -l"}]}})
        output = "word " * (length - 2)
        extra = {"raw_output": output, "returncode": 0, "exception_info": None}
        content = f"<output>\n{output}</output>"
        events.extend(
            [
                {
                    "event": "tool_exec",
                    **extra,
                    "call_index": idx,
                    "command": "ls -l",
                    "t_start": t + 3,
                    "t_end": t + 4,
                    "submitted": False,
                    "timed_out": False,
                },
                {"event": "observation", "kind": "tool", "content": content, "t_ready": t + 5, "call_index": idx},
            ]
        )
        messages.append({"role": "user", "content": content, "extra": extra})
        prompt_tokens = length + 5

    exit_status = "LimitsExceeded"
    if termination == "context_exhausted":
        exit_status = "ContextWindowExceededError"
        events.append(
            request
            | {
                "call_index": len(output_lengths),
                "http_status": 400,
                "error": f"{exit_status}: maximum context length",
                "content": "",
                "finish_reason": None,
                "token_ids": None,
                "prompt_token_ids": None,
                "usage": None,
                "t_send": 40,
                "t_first_token": None,
                "t_done": 41,
                "messages_sha256": message_hash([{k: v for k, v in msg.items() if k != "extra"} for msg in messages]),
            }
        )
    exit_extra = {"exit_status": exit_status, "submission": ""}
    messages.append({"role": "exit", "content": exit_status, "extra": exit_extra})
    result = {"termination": termination, **exit_extra}
    events.append({"event": "attempt_end", **result})
    write_jsonl(path / "events.jsonl", (row | {"event_version": 1} for row in events))
    (path / "traj.json").write_text(json.dumps({"messages": messages}))
    (path / "result.json").write_text(json.dumps(result))
    ledger.end(record, termination)
    return path


def _candidate_path(root: Path) -> Path:
    return root / "converted" / f"{BENCHMARK}.jsonl"


def _accepted_path(root: Path) -> Path:
    return root / "accepted" / f"{BENCHMARK}.jsonl"


def test_accepted_file_and_coverage_share_the_same_plans(tmp_path, validator, converter):
    candidate = _candidate_path(tmp_path)
    accepted = _accepted_path(tmp_path)
    with Ledger(tmp_path) as ledger:
        _record_attempt(ledger, converter, "accepted", last_output_tokens=36844)
        _record_attempt(ledger, converter, "overflow", last_output_tokens=37842)
        _record_attempt(ledger, converter, "context", last_output_tokens=37842, termination="context_exhausted")
        _record_attempt(ledger, converter, "dropped", final_generation_tokens=40960)
        conversion = converter.run([tmp_path], candidate)
        acceptance, plans = validator.validate(tmp_path, BENCHMARK, ledger, {}, converter, conversion.invalid)

    ids = {task: f"{HOST}:{BENCHMARK}:{task}:a0" for task in ("accepted", "context", "dropped", "overflow")}
    assert [s.session_id for s in load_sessions(candidate)] == list(ids.values())
    assert [s.session_id for s in load_sessions(accepted)] == [ids["accepted"], ids["context"]]
    assert acceptance["accepted_session_ids"] == [ids["accepted"], ids["context"]]
    assert acceptance["candidate_sha256"] == sha256_file(candidate)
    assert acceptance["accepted_sha256"] == sha256_file(accepted)
    assert acceptance == json.loads((tmp_path / "validation" / f"{BENCHMARK}.json").read_text())
    assert acceptance["budget_tokens"] == acceptance["replay"]["budget_tokens"] == 40960
    assert acceptance["replay"]["margin_tokens"] == 0
    assert acceptance["errors"] == [
        {
            "session_id": ids["dropped"],
            "error": "initial prompt (1) + final (40960) > budget 40960",
            "required_tokens": 47123,
        },
        {
            "session_id": ids["overflow"],
            "error": "unexpected replay truncation",
            "required_tokens": 41958,
            "planned_tokens": 4110,
        },
    ]
    assert {plan.session_id: plan.truncated for plan in plans} == {ids["accepted"]: False, ids["context"]: True}

    coverage = coverage_report(tmp_path, BENCHMARK, plans)
    assert coverage["replayable_sessions"] == 1
    assert coverage["long_outputs"] == 5


@pytest.mark.parametrize("failure", ["empty", "malformed", "template"])
def test_invalid_snapshot_clears_previous_accepted_file(tmp_path, validator, converter, failure):
    candidate = _candidate_path(tmp_path)
    accepted = _accepted_path(tmp_path)
    with Ledger(tmp_path) as ledger:
        _record_attempt(ledger, converter, "task")
        converter.run([tmp_path], candidate)
        validator.validate(tmp_path, BENCHMARK, ledger, {}, converter, {})
        assert accepted.stat().st_size
        if failure == "empty":
            candidate.write_text("")
        elif failure == "malformed":
            candidate.write_text("{\n")
        else:
            converter.tok.hf.chat_template = "locally changed template"
        report, plans = validator.validate(tmp_path, BENCHMARK, ledger, {}, converter, {})

    assert not plans and accepted.read_bytes() == b""
    assert report["n_invalid"] > 0
    assert report["candidate_sha256"] == sha256_file(candidate)
    assert report["accepted_sha256"] == sha256(b"").hexdigest()


def test_failed_accepted_write_preserves_previous_snapshot(tmp_path, validator, converter, monkeypatch):
    candidate = _candidate_path(tmp_path)
    accepted = _accepted_path(tmp_path)
    with Ledger(tmp_path) as ledger:
        _record_attempt(ledger, converter, "task")
        converter.run([tmp_path], candidate)
        validator.validate(tmp_path, BENCHMARK, ledger, {}, converter, {})
        original = accepted.read_bytes()

        def partial_write(path, _sessions):
            path.write_text("partial")
            raise OSError("disk write failed")

        monkeypatch.setattr(validator, "write_sessions", partial_write)
        with pytest.raises(OSError, match="disk write failed"):
            validator.validate(tmp_path, BENCHMARK, ledger, {}, converter, {})

    assert accepted.read_bytes() == original
    assert sorted(accepted.parent.iterdir()) == [accepted]


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("wait_s", "converted wait_s differs"),
        ("observations", "converted observations differs"),
        ("meta", "converted metadata termination differs"),
        ("tokenizer", "converted tokenizer differs"),
    ],
)
def test_candidate_must_match_raw_events(tmp_path, validator, converter, field, message):
    candidate = _candidate_path(tmp_path)
    with Ledger(tmp_path) as ledger:
        _record_attempt(ledger, converter, "task")
        _record_attempt(ledger, converter, "good")
        converter.run([tmp_path], candidate)
        good, session = load_sessions(candidate)
        if field == "wait_s":
            session.turns[0].wait_s = 1
        elif field == "observations":
            session.turns[0].observations[0].args_raw = "other command"
        elif field == "meta":
            session.meta["termination"] = "context_exhausted"
        else:
            session.tokenizer = "foreign tokenizer"
        write_sessions(candidate, [good, session])
        report, plans = validator.validate(tmp_path, BENCHMARK, ledger, {}, converter, {})

    assert [plan.session_id for plan in plans] == [good.session_id]
    assert load_sessions(_accepted_path(tmp_path)) == [good]
    assert message in report["errors"][0]["error"]


def test_timing_and_terminal_evidence_across_retries(tmp_path, validator, converter):
    with Ledger(tmp_path) as ledger:
        path = _record_attempt(ledger, converter, "task", termination="context_exhausted")
    raw = RawAttempt.read(path)
    retry = raw.requests[1] | {
        "error": "RuntimeError: vLLM stream error",
        "t_send": 6,
        "t_first_token": 7,
        "t_done": 8,
    }
    raw.requests[1]["request_attempt"] = 2
    raw.requests.insert(1, retry)
    validator._requests(raw, converter.manifest)

    # The first attempt, not just its successful retry, follows observation delivery.
    retry["t_send"] = 4
    with pytest.raises(ValueError, match="preceding turn times reversed"):
        validator._requests(raw, converter.manifest)
    retry["t_send"] = 6
    retry["call_index"] = 2
    with pytest.raises(ValueError, match="transport retries are out of order"):
        validator._requests(raw, converter.manifest)
    retry["call_index"] = 1

    raw.requests[-1]["http_status"] = 500
    with pytest.raises(ValueError, match="invalid terminal context rejection"):
        validator._requests(raw, converter.manifest)
    raw.requests.pop()
    with pytest.raises(ValueError, match="terminal model request does not match"):
        validator._requests(raw, converter.manifest)


def test_empty_stream_content_has_no_first_timestamp(tmp_path, validator):
    from capture.instrumented import AttemptEvents, InstrumentedTextModel
    from common.util import read_jsonl

    events = AttemptEvents(tmp_path / "events.jsonl")
    model = InstrumentedTextModel(api_base="http://capture.example", events=events, model_name="hosted_vllm/test")
    model.client.close()
    sse = (
        'data: {"prompt_token_ids":[1],"choices":'
        '[{"delta":{"content":""},"token_ids":[99],"finish_reason":"stop"}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":1}}\n\n'
        "data: [DONE]\n\n"
    )
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, text=sse))) as client:
        model.client = client
        try:
            model._query([{"role": "user", "content": "test"}])
        finally:
            events.close()

    [request] = read_jsonl(tmp_path / "events.jsonl")
    assert request["content"] == ""
    assert request["t_first_token"] is None
