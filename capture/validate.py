"""Check the raw event joins, token continuity and replay acceptance contract.

Validation keeps candidates for audit and publishes only sessions that pass
both raw and replay checks. Coverage consumes plans for those same sessions.
"""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any

import yaml
from jinja2 import StrictUndefined, Template, TemplateError

from capture.instrumented import message_hash
from capture.ledger import Ledger, write_json
from capture.sandbox import assert_isolated
from common.config import load_config
from common.util import sha256_file
from replayer.options import ReplayOptions
from replayer.planning import build_plans
from replayer.session import SessionPlan
from traces.convert_base import SkipSession
from traces.convert_minisweagent import MiniSweAgentConverter, RawAttempt
from traces.schema import Session, load_sessions, write_sessions

_MAX_MODEL_LEN = 40960
_MARGIN_TOKENS = 0
_EXIT_STATUS = {
    "submitted": "Submitted",
    "step_limit": "LimitsExceeded",
    "format_errors": "RepeatedFormatError",
    "context_exhausted": "ContextWindowExceededError",
}


def _require(predicate: bool, message: str) -> None:
    if not predicate:
        raise ValueError(message)


def _tool_observation(
    idx: int, message: dict[str, Any], observation: dict[str, Any], tool: dict[str, Any], template: Template
) -> None:
    content = observation["content"]
    extra = message["extra"]
    _require(
        message["role"] == "user"
        and message["content"] == content
        and extra["raw_output"] == tool["raw_output"]
        and extra["returncode"] == tool["returncode"]
        and (extra["exception_info"] or None) == tool["exception_info"]
        and tool["timed_out"] is (extra.get("exception_type") == "TimeoutExpired"),
        f"call {idx}: tool observation does not match trajectory",
    )

    raw_output = tool["raw_output"]
    expected = template.render(
        output={"output": raw_output, "returncode": tool["returncode"], "exception_info": tool["exception_info"]},
    )
    _require(
        content == expected and expected.endswith(f"<output>\n{raw_output}</output>"),
        f"call {idx}: delivered tool output differs from the full rendered observation",
    )


def _trajectory_exit(attempt: RawAttempt, message: dict[str, Any], last_idx: int) -> None:
    termination = attempt.result["termination"]
    exit_status = _EXIT_STATUS.get(termination)
    extra = message["extra"]
    _require(
        exit_status is not None
        and attempt.result["exit_status"] == extra["exit_status"] == exit_status
        and attempt.result["submission"] == extra["submission"]
        and (termination == "submitted" or extra["submission"] == ""),
        "trajectory exit differs from the terminal result",
    )

    if termination == "submitted":
        _require(attempt.tools.get(last_idx, {}).get("submitted") is True, "submission is missing its terminal tool")
    if termination == "format_errors":
        _require(
            attempt.observations.get(last_idx, {}).get("kind") == "format_error",
            "format-error termination is missing its terminal observation",
        )


def _trajectory(attempt: RawAttempt, observation_template: Template) -> None:
    messages = attempt.messages
    calls = attempt.calls
    cursor = 2
    hashes = {}

    for call in calls:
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
        if (
            tool is None
            or len(actions) != 1
            or actions[0]["command"] != tool["command"]
            or type(tool["returncode"]) is not int
            or not isinstance(tool["raw_output"], str)
            or not isinstance(tool["submitted"], bool)
        ):
            raise ValueError(f"call {idx}: tool event does not match the action")

        if tool["submitted"]:
            lines = tool["raw_output"].lstrip().splitlines(keepends=True)
            _require(
                idx == len(calls) - 1
                and attempt.result["termination"] == "submitted"
                and tool["returncode"] == 0
                and observation is None
                and bool(lines)
                and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
                and "".join(lines[1:]) == attempt.result["submission"],
                f"call {idx}: submitted command does not match the terminal outcome",
            )
            continue

        if observation is None or observation["kind"] != "tool":
            raise ValueError(f"call {idx}: missing observation")
        _tool_observation(idx, messages[cursor], observation, tool, observation_template)
        cursor += 1

    _require(
        cursor + 1 == len(messages) and messages[cursor]["role"] == "exit", "expected one terminal trajectory exit"
    )
    _trajectory_exit(attempt, messages[cursor], len(calls) - 1)

    if attempt.requests[-1]["call_index"] == len(calls):
        hashes[len(calls)] = message_hash(
            [{key: value for key, value in message.items() if key != "extra"} for message in messages[:cursor]]
        )
    for request in attempt.requests:
        _require(
            request["messages_sha256"] == hashes[request["call_index"]],
            f"call {request['call_index']}: request message hash differs from trajectory",
        )


def _requests(attempt: RawAttempt, manifest: dict[str, Any]) -> None:
    idx = 0
    retry = 1
    previous_done = 0
    context_rejected = False

    for request in attempt.requests:
        _require(
            (request["call_index"], request["request_attempt"]) == (idx, retry),
            f"call {idx}: transport retries are out of order",
        )
        _require(
            request["sampling"] == manifest["sampling"]
            and request["chat_template_kwargs"] == manifest["chat_template_kwargs"],
            f"call {idx}: request did not use capture sampling",
        )

        sent, first, done = (request[key] for key in ("t_send", "t_first_token", "t_done"))
        content = request["content"]
        _require(
            isinstance(content, str)
            and (first is not None) == bool(content)
            and (first is None or sent <= first <= done),
            f"call {idx}: invalid first-content timestamp",
        )
        _require(previous_done <= sent <= done, f"call {idx}: request or preceding turn times reversed")
        previous_done = done

        if (error := request["error"]) is not None:
            if error.startswith("ContextWindowExceededError:"):
                _require(
                    request is attempt.requests[-1] and request["http_status"] == 400 and not content,
                    f"call {idx}: invalid terminal context rejection",
                )
                context_rejected = True
            retry += 1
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

        if tool := attempt.tools.get(idx):
            _require(previous_done <= tool["t_start"] <= tool["t_end"], f"call {idx}: tool times reversed")
            previous_done = tool["t_end"]
        if observation := attempt.observations.get(idx):
            _require(previous_done <= observation["t_ready"], f"call {idx}: observation time precedes its producer")
            previous_done = observation["t_ready"]

        idx += 1
        retry = 1

    _require(
        context_rejected == (attempt.result["termination"] == "context_exhausted") and (retry == 1 or context_rejected),
        "terminal model request does not match the recorded outcome",
    )
    for records in (attempt.tools, attempt.observations):
        _require(set(records).issubset(range(idx)), "event without a successful model call")


def _continuity(attempt: RawAttempt, session: Session, converter: MiniSweAgentConverter) -> int:
    """Verify the raw-to-candidate joins and return the untruncated replay length."""
    expected = converter.convert_one(attempt)
    for field in sorted(Session.model_fields.keys() - {"turns", "meta"}):
        _require(getattr(session, field) == getattr(expected, field), f"converted {field} differs from raw attempt")
    _require(len(session.turns) == len(expected.turns), "converted turns differ from successful model calls")
    for actual, wanted in zip(session.turns, expected.turns, strict=True):
        for field in type(actual).model_fields:
            _require(
                getattr(actual, field) == getattr(wanted, field), f"call {wanted.turn_idx}: converted {field} differs"
            )
    for key in sorted(session.meta.keys() | expected.meta.keys()):
        _require(
            key in session.meta and key in expected.meta and session.meta[key] == expected.meta[key],
            f"converted metadata {key} differs from raw attempt",
        )

    tok = converter.tok
    calls = attempt.calls
    _require(tok.initial_prompt_ids(session) == calls[0]["prompt_token_ids"], "initial prompt IDs differ")
    for idx, turn in enumerate(session.turns):
        segment, _ = tok.observation_segment_ids(turn.observations, (session.session_id, idx))
        _require(
            calls[idx + 1]["prompt_token_ids"][-len(segment) :] == segment,
            f"call {idx + 1}: live prompt suffix differs from replay segment",
        )
    return calls[-1]["usage"]["prompt_tokens"] + session.meta["context_drift"]["total"] + session.final_len_tokens


def _plan_candidates(
    candidate_path: Path,
    tokenizer: str,
    run_id: str,
    full_lengths: dict[str, int],
    errors: list[dict[str, Any]],
) -> tuple[list[SessionPlan], dict[str, Any]]:
    if not full_lengths:
        return [], {}

    try:
        cfg = load_config(
            None,
            [
                f"model.tokenizer={tokenizer}",
                f"model.max_model_len={_MAX_MODEL_LEN}",
                f"replay.margin_tokens={_MARGIN_TOKENS}",
                f"replay.sessions_file={candidate_path}",
                "replay.num_sessions=null",
            ],
        )
        plans, replay = build_plans(ReplayOptions.from_config(cfg, run_id), session_ids=set(full_lengths))
    except (ValueError, OSError) as error:
        errors.append({"error": str(error)})
        return [], {}

    for session_id, error in replay.get("dropped", {}).items():
        errors.append({"session_id": session_id, "error": error, "required_tokens": full_lengths[session_id]})

    accepted = []
    for plan in plans:
        if plan.truncated and plan.meta["termination"] != "context_exhausted":
            errors.append(
                {
                    "session_id": plan.session_id,
                    "error": "unexpected replay truncation",
                    "required_tokens": full_lengths[plan.session_id],
                    "planned_tokens": plan.total_tokens,
                }
            )
        elif any(turn.wait_source != "recorded" for turn in plan.turns):
            errors.append({"session_id": plan.session_id, "error": "missing recorded wait"})
        else:
            accepted.append(plan)

    return accepted, replay


def validate(
    run_dir: Path,
    benchmark: str,
    ledger: Ledger,
    profile: dict[str, Any],
    converter: MiniSweAgentConverter,
    conversion_errors: dict[str, str],
) -> tuple[dict[str, Any], list[SessionPlan]]:
    """Validate the candidate snapshot and atomically replace its accepted JSONL.

    The accepted file is replaced before the report is written. The report
    records both file digests so consumers can verify the handoff.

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
    candidate_path = run_dir / "converted" / f"{benchmark}.jsonl"
    accepted_path = run_dir / "accepted" / candidate_path.name
    errors: list[dict[str, Any]] = []
    budget = _MAX_MODEL_LEN - _MARGIN_TOKENS
    candidate_sha256 = None
    candidates: list[Session] = []
    candidate_valid = False
    observation_template = None
    try:
        candidate_sha256 = sha256_file(candidate_path)
        candidates = load_sessions(candidate_path)
        if candidates:
            template = converter.tok.hf.chat_template
            _require(
                isinstance(template, str)
                and sha256(template.encode()).hexdigest() == converter.manifest["pins"]["chat_template_sha256"],
                "loaded chat template digest does not match the pin",
            )
            config = yaml.safe_load((run_dir / "configs" / f"{benchmark}.yaml").read_text())
            observation_template = Template(config["model"]["observation_template"], undefined=StrictUndefined)
        candidate_valid = True
    except (ValueError, OSError, AttributeError, KeyError, TypeError, TemplateError, yaml.YAMLError) as error:
        errors.append({"error": str(error)})

    sessions = {session.session_id: session for session in candidates}
    duplicate_ids = {key for key, count in Counter(s.session_id for s in candidates).items() if count > 1}
    histories = ledger.histories(benchmark) if candidate_valid else []

    if duplicate_ids:
        errors.append({"error": "converted file contains duplicate session IDs"})

    attempted_ids = set()
    full_lengths: dict[str, int] = {}

    for history in histories:
        for record in history:
            attempt_path = ledger.attempt_path(record)
            label = str(attempt_path.relative_to(run_dir))
            try:
                if error := conversion_errors.get(str(attempt_path)):
                    raise ValueError(error)
                _require("termination" in record, "ledger start has no end")
                raw = RawAttempt.read(attempt_path)

                _require(raw.result["termination"] == record["termination"], "ledger and result termination differ")
                for key in ("benchmark", "task_id", "attempt_id", "stage"):
                    _require(raw.start[key] == record[key], f"ledger and event identity differ for {key}")
                for key in ("run_id", "host_label"):
                    _require(raw.start[key] == converter.manifest[key], f"manifest and event identity differ for {key}")

                session_id = ":".join(raw.start[key] for key in ("host_label", "benchmark", "task_id", "attempt_id"))
                attempted_ids.add(session_id)

                _require(len(raw.sandbox) == 1, "expected one sandbox inspection")
                assert_isolated(raw.sandbox[0]["inspect"], benchmark, profile, raw.sandbox[0]["image_env"])
                _requests(raw, converter.manifest)
                if observation_template is None:
                    raise ValueError("missing observation template")
                _trajectory(raw, observation_template)
                _require(session_id in sessions, "replayable closed attempt has no converted session")
                full_lengths[session_id] = _continuity(raw, sessions[session_id], converter)
            except SkipSession as skip:
                reason = str(skip)
                if reason in {"interrupted", "infra_failed"} and reason != record["termination"]:
                    errors.append({"attempt": label, "error": "ledger and result termination differ"})
                elif record is history[-1] and record["termination"] != "interrupted":
                    errors.append({"attempt": label, "error": reason})
            except (ValueError, OSError, KeyError, TypeError, IndexError, AttributeError, TemplateError) as error:
                errors.append({"attempt": label, "error": str(error)})

    eligible_lengths = {key: length for key, length in full_lengths.items() if key not in duplicate_ids}
    accepted_plans, replay = _plan_candidates(
        candidate_path, converter.tokenizer_name, run_dir.name, eligible_lengths, errors
    )

    if candidate_valid and not sessions:
        errors.append({"error": "converted file contains no sessions"})

    if candidate_valid and sessions.keys() - attempted_ids:
        errors.append({"error": "converted sessions differ from replayable closed attempts"})

    accepted_ids = {plan.session_id for plan in accepted_plans}
    temp = accepted_path.with_suffix(".jsonl.tmp")
    try:
        write_sessions(temp, (session for session in candidates if session.session_id in accepted_ids))
        temp.replace(accepted_path)
    finally:
        temp.unlink(missing_ok=True)

    report = {
        "n_sessions": len(sessions),
        "n_invalid": len(errors),
        "accepted_session_ids": sorted(accepted_ids),
        "candidate_sha256": candidate_sha256,
        "accepted_sha256": sha256_file(accepted_path),
        "budget_tokens": budget,
        "errors": errors,
        "replay": replay,
    }
    write_json(run_dir / "validation" / f"{benchmark}.json", report)
    return report, accepted_plans
