"""Check the raw event joins, token continuity and replay acceptance contract.

Validation reports errors per attempt and keeps the raw data for investigation.
Coverage consumes only the plans that pass both raw and replay checks.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from capture.instrumented import message_hash
from capture.ledger import Ledger, write_json
from capture.sandbox import assert_isolated
from common.config import load_config
from replayer.replay import ReplayOptions, build_plans
from replayer.session import SessionPlan
from traces.convert_base import SkipSession
from traces.convert_minisweagent import MiniSweAgentConverter, RawAttempt
from traces.schema import Session, load_sessions


def _require(predicate: bool, message: str) -> None:
    if not predicate:
        raise ValueError(message)


def _trajectory(attempt: RawAttempt) -> None:
    messages = attempt.messages
    cursor = 2
    hashes = {}
    for call in attempt.calls:
        idx = call["call_index"]
        hashes[idx] = message_hash(
            [{key: value for key, value in message.items() if key != "extra"} for message in messages[:cursor]]
        )
        message = messages[cursor]
        cursor += 1
        extra = message.get("extra", {})
        observation = attempt.observations.get(idx)
        tool = attempt.tools.get(idx)
        if observation and observation["kind"] == "format_error":
            _require(
                message["role"] == "user"
                and extra.get("interrupt_type") == "FormatError"
                and extra.get("model_response") == call["content"]
                and message["content"] == observation["content"]
                and tool is None,
                f"call {idx}: format error does not match trajectory",
            )
            continue
        _require(
            message["role"] == "assistant" and message["content"] == call["content"],
            f"call {idx}: response does not match trajectory",
        )
        actions = extra["actions"]
        _require(
            len(actions) == 1
            and tool is not None
            and actions[0]["command"] == tool["command"]
            and isinstance(tool["returncode"], int)
            and isinstance(tool["raw_output"], str),
            f"call {idx}: tool event does not match the action",
        )
        if tool["submitted"]:
            _require(
                observation is None and messages[cursor]["role"] == "exit",
                f"call {idx}: submitted command has a delivered observation",
            )
            continue
        _require(observation is not None and observation["kind"] == "tool", f"call {idx}: missing observation")
        message = messages[cursor]
        cursor += 1
        content = observation["content"]
        _require(
            message["role"] == "user" and message["content"] == content,
            f"call {idx}: tool observation does not match trajectory",
        )
        _require("<elided_chars>" not in content, f"call {idx}: observation elided output")
        expected_body = f"<output>\n{tool['raw_output']}</output>"
        _require(content.endswith(expected_body), f"call {idx}: delivered tool output differs from raw output")
    if cursor < len(messages):
        _require(cursor + 1 == len(messages) and messages[-1]["role"] == "exit", "unmatched trajectory messages")
    if any(request["call_index"] == len(attempt.calls) for request in attempt.requests):
        hashes[len(attempt.calls)] = message_hash(
            [{key: value for key, value in message.items() if key != "extra"} for message in messages[:cursor]]
        )
    for request in attempt.requests:
        _require(
            request["messages_sha256"] == hashes[request["call_index"]],
            f"call {request['call_index']}: request message hash differs from trajectory",
        )


def _requests(attempt: RawAttempt, manifest: dict[str, Any]) -> None:
    retries: dict[int, int] = defaultdict(int)
    previous_done = 0
    calls = attempt.calls
    for request in attempt.requests:
        idx = request["call_index"]
        retries[idx] += 1
        _require(retries[idx] == request["request_attempt"], f"call {idx}: transport retries are out of order")
        _require(
            request["sampling"] == manifest["sampling"]
            and request["chat_template_kwargs"] == manifest["chat_template_kwargs"],
            f"call {idx}: request did not use capture sampling",
        )
        _require(previous_done <= request["t_send"] <= request["t_done"], f"call {idx}: request times reversed")
        previous_done = request["t_done"]
        if request["error"] is not None:
            continue
        usage = request["usage"]
        ids = request["token_ids"]
        _require(
            request["http_status"] == 200
            and request["finish_reason"]
            and ids is not None
            and usage["completion_tokens"] == len(ids)
            and request["prompt_token_ids"] is not None
            and usage["prompt_tokens"] == len(request["prompt_token_ids"]),
            f"call {idx}: missing or inconsistent streamed usage and token IDs",
        )
        times = [request["t_send"], request["t_first_token"], request["t_done"]]
        if tool := attempt.tools.get(idx):
            times.extend([tool["t_start"], tool["t_end"]])
        if observation := attempt.observations.get(idx):
            times.append(observation["t_ready"])
        if idx + 1 < len(calls):
            times.append(calls[idx + 1]["t_send"])
        _require(all(a <= b for a, b in zip(times, times[1:], strict=False)), f"call {idx}: turn times reversed")
    for records in (attempt.tools, attempt.observations):
        _require(set(records).issubset(range(len(calls))), "event without a successful model call")


def _continuity(attempt: RawAttempt, session: Session, converter: MiniSweAgentConverter) -> None:
    tok = converter.tok
    calls = attempt.calls
    _require(tok.initial_prompt_ids(session) == calls[0]["prompt_token_ids"], "initial prompt IDs differ")
    format_errors = think_blocks = 0
    drift = session.meta["context_drift_by_call"]
    for idx, turn in enumerate(session.turns):
        segment, _ = tok.observation_segment_ids(turn.observations, (session.session_id, idx))
        _require(
            calls[idx + 1]["prompt_token_ids"][-len(segment) :] == segment,
            f"call {idx + 1}: live prompt suffix differs from replay segment",
        )
        _require(
            turn.assistant_len_tokens == converter.assistant_tokens(calls[idx])[0],
            f"call {idx}: assistant length differs from recorded IDs",
        )
        for obs in turn.observations:
            _require(
                tok.count_text_tokens(obs.output_text) == obs.output_len_tokens,
                f"call {idx}: observation length differs",
            )
        if turn.observations[0].kind == "scaffold":
            format_errors += turn.assistant_len_tokens + converter.malformed_wrapper_tokens
        else:
            think_blocks += 4
        _require(
            (drift[idx + 1]["think_blocks"], drift[idx + 1]["format_errors"]) == (think_blocks, format_errors),
            f"call {idx + 1}: context drift terms differ from the expected template overhead",
        )
    _require(session.final_len_tokens == converter.assistant_tokens(calls[-1])[0], "final generation length differs")
    _require(
        session.meta["chat_template_sha256"] == converter.manifest["pins"]["chat_template_sha256"],
        "chat template digest does not match the pin",
    )


def validate(
    run_dir: Path,
    benchmark: str,
    ledger: Ledger,
    profile: dict[str, Any],
    converter: MiniSweAgentConverter,
    conversion_errors: dict[str, str],
) -> tuple[dict[str, Any], list[SessionPlan]]:
    """Check closed attempts and plan the converted file with the normal replay planner.

    Args:
        run_dir: Directory containing the converted candidates and raw attempts.
        benchmark: Capture benchmark whose attempts to validate.
        ledger: Locked ledger containing this benchmark's attempt histories.
        profile: Validated profile that supplied the sandbox constraints.
        converter: Converter configured with this run's tokenizer and manifest.
        conversion_errors: Diagnostics keyed by the raw attempt paths used in conversion.

    Returns:
        The validation report and plans that passed all attempt and replay checks.
    """
    path = run_dir / "converted" / f"{benchmark}.jsonl"
    errors: list[dict[str, str]] = []
    plans: list[SessionPlan] = []

    candidates = load_sessions(path)
    sessions = {session.session_id: session for session in candidates}
    duplicate_ids = {key for key, count in Counter(s.session_id for s in candidates).items() if count > 1}

    if duplicate_ids:
        errors.append({"error": "converted file contains duplicate session IDs"})

    attempted_ids = set()
    accepted_ids = set()

    for history in ledger.histories(benchmark):
        for record in history:
            attempt_path = ledger.attempt_path(record)
            try:
                if error := conversion_errors.get(str(attempt_path)):
                    raise ValueError(error)
                _require("termination" in record, "ledger start has no end")
                raw = RawAttempt.read(attempt_path)

                _require(raw.result["termination"] == record["termination"], "ledger and result termination differ")
                for key in ("benchmark", "task_id", "attempt_id", "stage"):
                    _require(raw.start[key] == record[key], f"ledger and event identity differ for {key}")

                session_id = ":".join(raw.start[key] for key in ("host_label", "benchmark", "task_id", "attempt_id"))
                attempted_ids.add(session_id)

                _require(len(raw.sandbox) == 1, "expected one sandbox inspection")
                assert_isolated(raw.sandbox[0]["inspect"], benchmark, profile, raw.sandbox[0]["image_env"])
                _trajectory(raw)
                _requests(raw, converter.manifest)
                _continuity(raw, sessions[session_id], converter)
                accepted_ids.add(session_id)
            except SkipSession as skip:
                if record is history[-1] and record["termination"] != "interrupted":
                    errors.append({"attempt": str(attempt_path.relative_to(run_dir)), "error": str(skip)})
            except (ValueError, OSError, KeyError, TypeError, IndexError) as error:
                errors.append({"attempt": str(attempt_path.relative_to(run_dir)), "error": str(error)})

    replay: dict[str, Any] = {}
    if sessions:
        cfg = load_config(
            None,
            [
                f"model.tokenizer={converter.tokenizer_name}",
                "model.max_model_len=40960",
                f"replay.sessions_file={path}",
                "replay.num_sessions=null",
            ],
        )
        plans, replay = build_plans(ReplayOptions.from_config(cfg, run_dir.name))

        for session_id, error in replay["dropped"].items():
            accepted_ids.discard(session_id)
            errors.append({"session_id": session_id, "error": error})

        for plan in plans:
            if plan.truncated and plan.meta["termination"] != "context_exhausted":
                accepted_ids.discard(plan.session_id)
                errors.append({"session_id": plan.session_id, "error": "unexpected replay truncation"})
            if any(turn.wait_source != "recorded" for turn in plan.turns):
                accepted_ids.discard(plan.session_id)
                errors.append({"session_id": plan.session_id, "error": "missing recorded wait"})
    else:
        errors.append({"error": "converted file contains no sessions"})

    if sessions.keys() != attempted_ids:
        errors.append({"error": "converted sessions differ from replayable closed attempts"})

    accepted_ids.difference_update(duplicate_ids)
    accepted_plans = [plan for plan in plans if plan.session_id in accepted_ids]
    report = {
        "n_sessions": len(sessions),
        "n_invalid": len(errors),
        "accepted_session_ids": sorted({plan.session_id for plan in accepted_plans}),
        "errors": errors,
        "replay": replay,
    }
    write_json(run_dir / "validation" / f"{benchmark}.json", report)
    return report, accepted_plans
