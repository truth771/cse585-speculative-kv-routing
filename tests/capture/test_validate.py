"""Exercise the raw-to-accepted capture handoff with synthetic attempts."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from jinja2 import StrictUndefined, Template

from capture.coverage import report as coverage_report
from capture.ledger import Ledger, write_json
from common.util import sha256_file, write_jsonl
from replayer import planning
from tests.support.tokenizers import SyntheticCaptureTokenizer
from traces.convert_minisweagent import MiniSweAgentConverter, RawAttempt
from traces.schema import load_sessions, write_sessions

BENCHMARK = "swebench-verified"
HOST = "linux-4090"
TEMPLATE = "synthetic capture template"


@pytest.fixture
def validator() -> ModuleType:
    pytest.importorskip("minisweagent")
    from capture import validate

    return validate


@pytest.fixture
def converter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, validator: ModuleType) -> MiniSweAgentConverter:
    class CaptureTokenizer(SyntheticCaptureTokenizer):
        hf = SimpleNamespace(chat_template=TEMPLATE)

    tok = CaptureTokenizer()
    converter = MiniSweAgentConverter.__new__(MiniSweAgentConverter)
    monkeypatch.setattr(converter, "tok", tok, raising=False)

    converter.run_dir = tmp_path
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
    monkeypatch.setattr(planning, "ChatTokenizer", lambda *_, **__: tok)
    write_json(
        tmp_path / "configs" / f"{BENCHMARK}.yaml",
        {"model": {"observation_template": "<output>\n{{ output.output }}</output>"}},
    )
    return converter


def _record_attempt(
    ledger: Ledger,
    converter: MiniSweAgentConverter,
    task: str,
    *,
    last_output_tokens: int = 2048,
    trailing_output_tokens: int = 5,
    final_generation_tokens: int = 1,
    termination: str = "step_limit",
) -> Path:
    from capture.instrumented import message_hash

    record = ledger.start(BENCHMARK, task, "pilot")
    assert record is not None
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
    output_lengths = [2048, 2048, last_output_tokens, trailing_output_tokens]
    prompt_tokens = 1
    for idx, length in enumerate(output_lengths):
        t = 10 * idx

        generation_tokens = final_generation_tokens if idx == len(output_lengths) - 1 else 1

        _fields = {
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
        }

        _fields.update(
            {"messages_sha256": message_hash([{k: v for k, v in msg.items() if k != "extra"} for msg in messages])}
        )

        request = request | _fields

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


def test_accepted_file_and_coverage_share_the_same_plans(
    tmp_path: Path, validator: ModuleType, converter: MiniSweAgentConverter
) -> None:
    candidate = _candidate_path(tmp_path)
    accepted = _accepted_path(tmp_path)
    with Ledger(tmp_path) as ledger:
        _record_attempt(ledger, converter, "accepted", last_output_tokens=36844)
        _record_attempt(ledger, converter, "overflow", last_output_tokens=37842)
        _record_attempt(ledger, converter, "context", last_output_tokens=37842, termination="context_exhausted")

        _record_attempt(ledger, converter, "dropped", final_generation_tokens=40960)
        conversion = converter.run(candidate)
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


def test_trailing_tool_counts_only_in_descriptive_coverage(
    tmp_path: Path, validator: ModuleType, converter: MiniSweAgentConverter
) -> None:
    with Ledger(tmp_path) as ledger:
        _record_attempt(ledger, converter, "task", trailing_output_tokens=8192)
        converter.run(_candidate_path(tmp_path))
        _, plans = validator.validate(tmp_path, BENCHMARK, ledger, {}, converter, {})

    coverage = coverage_report(tmp_path, BENCHMARK, plans)
    assert coverage["thresholds"]["8192"] == {"outputs": 1, "sessions": 1}
    assert coverage["long_outputs"] == 3
    assert coverage["dropped_long_outputs"] == 0


def test_full_render_allows_literal_elision_marker_but_rejects_an_extra_wrapper(validator: ModuleType) -> None:
    from capture.attempt import merged_config
    from capture.pins import load_pins

    source = merged_config(BENCHMARK, load_pins())["model"]["observation_template"]
    template = Template(source, undefined=StrictUndefined)

    output = {"output": "literal <elided_chars> marker\n", "returncode": -1, "exception_info": "timed out"}
    content = template.render(output=output)
    extra = {"raw_output": output["output"], "returncode": -1, "exception_info": "timed out"}
    tool = extra | {"timed_out": True}
    message = {"role": "user", "content": content, "extra": extra | {"exception_type": "TimeoutExpired"}}

    validator._tool_observation(0, message, {"content": content}, tool, template)

    malformed = "<output>truncated</output>\n" + content
    with pytest.raises(ValueError, match="differs from the full rendered observation"):
        validator._tool_observation(0, message | {"content": malformed}, {"content": malformed}, tool, template)


@pytest.mark.parametrize("failure", ["empty", "malformed", "template"])
def test_invalid_snapshot_clears_previous_accepted_file(
    tmp_path: Path,
    validator: ModuleType,
    converter: MiniSweAgentConverter,
    failure: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = _candidate_path(tmp_path)

    accepted = _accepted_path(tmp_path)

    with Ledger(tmp_path) as ledger:
        _record_attempt(ledger, converter, "task")

        converter.run(candidate)

        validator.validate(tmp_path, BENCHMARK, ledger, {}, converter, {})

        assert accepted.stat().st_size

        if failure == "empty":
            candidate.write_text("")

        elif failure == "malformed":
            candidate.write_text("{\n")
        else:
            monkeypatch.setattr(converter.tok.hf, "chat_template", "locally changed template")

        report, plans = validator.validate(tmp_path, BENCHMARK, ledger, {}, converter, {})

    assert not plans and accepted.read_bytes() == b""
    assert report["n_invalid"] > 0
    assert report["candidate_sha256"] == sha256_file(candidate)
    assert report["accepted_sha256"] == sha256(b"").hexdigest()


def test_failed_accepted_write_preserves_previous_snapshot(
    tmp_path: Path, validator: ModuleType, converter: MiniSweAgentConverter, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidate = _candidate_path(tmp_path)
    accepted = _accepted_path(tmp_path)
    with Ledger(tmp_path) as ledger:
        _record_attempt(ledger, converter, "task")
        converter.run(candidate)
        validator.validate(tmp_path, BENCHMARK, ledger, {}, converter, {})
        original = accepted.read_bytes()

        def partial_write(path: Path, _sessions: object) -> None:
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
def test_candidate_must_match_raw_events(
    tmp_path: Path, validator: ModuleType, converter: MiniSweAgentConverter, field: str, message: str
) -> None:
    candidate = _candidate_path(tmp_path)
    with Ledger(tmp_path) as ledger:
        _record_attempt(ledger, converter, "task")
        _record_attempt(ledger, converter, "good")
        converter.run(candidate)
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


def test_timing_and_terminal_evidence_across_retries(
    tmp_path: Path, validator: ModuleType, converter: MiniSweAgentConverter
) -> None:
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
