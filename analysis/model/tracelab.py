"""Own the reference-only adapter for TraceLab v0.0.1 sanitized rounds.

Bucket shares use raw append accounting as in TraceLab Figure 2. Replay uses
only adjacent tool-return rounds with matching call and result IDs, positive
net growth, and complete tool timings that fit the serving context. Duplicate
round indices and overlapping tool waits break replay windows without
affecting raw counts. Neither view replaces project traces.
"""

from __future__ import annotations

import gzip
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

APPEND_EDGES_TOKENS = (10, 100, 1_000, 10_000, 40_961)
MICROSECONDS_PER_SECOND = 1_000_000
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class ToolResume:
    """Represent one adjacent tool-only resume observed in the reference trace.

    Attributes:
        prefix_tokens: Previous prompt plus the previous assistant output.
        append_tokens: Current prompt growth beyond that prefix.
        output_tokens: Current assistant output.
        wait_s: Span from first tool emission to last tool result.
        tools: Tool names, without arguments or identity metadata.
        tool_emission_offsets_s: Emission times in seconds relative to the start
            of the wait, aligned with ``tools``. Empty means all names are known
            at the start of the wait.
        prefix_ready_offset_s: Lower bound on response readiness in seconds
            from the start of the wait. TraceLab uses the latest observed tool
            emission or timestamped assistant text or reasoning. This is not a
            response-finalization timestamp.
    """

    prefix_tokens: int
    append_tokens: int
    output_tokens: int
    wait_s: float
    tools: tuple[str, ...]
    tool_emission_offsets_s: tuple[float, ...] = ()
    prefix_ready_offset_s: float = 0.0

    def tools_at(self, elapsed_s: float) -> tuple[str, ...]:
        """Return the tools visible at the given time.

        Args:
            elapsed_s: Time in seconds relative to the first emission.

        Returns:
            Names in trace order, including tools emitted exactly at that time.
        """
        if not self.tool_emission_offsets_s:
            return self.tools if elapsed_s >= 0 else ()
        return tuple(
            name
            for name, offset_s in zip(self.tools, self.tool_emission_offsets_s, strict=True)
            if offset_s <= elapsed_s
        )


@dataclass(frozen=True)
class ReplayWindow:
    """Represent a contiguous append-only portion of a TraceLab session.

    Attributes:
        provider: Trace provider.
        start_s: Timestamp of the first tool call in Unix seconds.
        resumes: Ordered, context-fitting resumes.
        source_order: Opaque ordinal in sorted provider, session, and round
            order. None means no source ordinal was supplied.
        start_us: Exact Unix microseconds, if available. ``start_s`` is then
            the corresponding projection to seconds.
    """

    provider: str
    start_s: float
    resumes: tuple[ToolResume, ...]
    source_order: int | None = None
    start_us: int | None = field(default=None, kw_only=True)


@dataclass(frozen=True)
class TraceLab:
    """Represent reference aggregates and replay windows from one input release.

    Attributes:
        bucket_counts: Round counts per append bucket, followed by out-of-range rounds.
        bucket_tokens: Append-token sums in the same order as ``bucket_counts``.
        windows: Context-fitting replay windows.
    """

    bucket_counts: tuple[int, ...]
    bucket_tokens: tuple[int, ...]
    windows: tuple[ReplayWindow, ...]


@dataclass(frozen=True)
class _ToolTiming:
    """Track Tool Timing state."""

    name: str
    call_id: str | None
    emitted_us: int
    result_us: int


@dataclass(frozen=True)
class _Round:
    """Track Round state."""

    index: int
    prompt_tokens: int | None
    output_tokens: int | None
    tool_results: int | None
    user_messages: int | None

    calls: tuple[_ToolTiming, ...]
    tool_result_ids: tuple[str | None, ...]
    last_assistant_output_us: int | None


def nonneg_int(value: object) -> int | None:
    """Return ``value`` if it is a nonnegative integer, else ``None``.

    Booleans and floats are rejected.
    """
    return value if type(value) is int and value >= 0 else None


def _tool_id(value: object) -> str | None:
    """Compute the tool id.

    Args:
        value: Value used by this function.

    Returns:
        The tool identifier.
    """
    return value if isinstance(value, str) and value else None


def _timestamp_us(value: object) -> int | None:
    """Compute the timestamp us.

    Args:
        value: Value passed to fromisoformat.

    Returns:
        The sum, or nothing when it is absent.
    """
    if not isinstance(value, str):
        return None
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    if timestamp.tzinfo is None:
        return None

    elapsed = timestamp - _EPOCH
    return (elapsed.days * 86_400 + elapsed.seconds) * MICROSECONDS_PER_SECOND + elapsed.microseconds


def _round_events(events: object) -> tuple[tuple[str | None, ...], int | None]:
    """Extract tool result IDs and the latest available assistant text or reasoning time.

    Args:
        events: Events walked one event at a time.

    Returns:
        The round events.
    """
    if not isinstance(events, list):
        return (), None
    result_ids = []
    latest_us = None
    for event in events:
        if not isinstance(event, dict):
            continue
        kind = event.get("event_type")

        if kind == "tool_result":
            result_ids.append(_tool_id(event.get("tool_call_id")))
        elif kind in ("text", "reasoning"):
            timestamp_us = _timestamp_us(event.get("timestamp"))
            if timestamp_us is not None and (latest_us is None or timestamp_us > latest_us):
                latest_us = timestamp_us
    return tuple(result_ids), latest_us


def _calls(tools: object) -> tuple[_ToolTiming, ...]:
    """Compute the calls.

    Args:
        tools: Tools walked one tool at a time.

    Returns:
        The calls.
    """
    if not isinstance(tools, list):
        return ()

    calls = []

    for tool in tools:
        if not isinstance(tool, dict):
            return ()

        name = tool.get("tool_name")

        if not isinstance(name, str) or not name:
            return ()

        emitted_us = _timestamp_us(tool.get("emitted_at"))
        result_us = _timestamp_us(tool.get("result_at"))
        if emitted_us is None or result_us is None or result_us < emitted_us:
            return ()
        calls.append(_ToolTiming(name, _tool_id(tool.get("tool_call_id")), emitted_us, result_us))
    return tuple(calls)


def _resume_candidate(prev: _Round, current: _Round, context_limit_tokens: int) -> tuple[int, int, ToolResume] | None:
    """Build a timed candidate before checking the call and result identities.

    Args:
        prev: Previous whose index is read.
        current: Current whose index is read.
        context_limit_tokens: Context limit tokens as a number.

    Returns:
        The first emission us, the last result us, and the resume, or nothing when it is absent.
    """
    _flag = (
        current.index != prev.index + 1
        or current.user_messages != 0
        or not current.tool_results
        or current.tool_results != len(prev.calls)
        or prev.prompt_tokens is None
        or prev.output_tokens is None
        or current.prompt_tokens is None
        or current.output_tokens is None
    )

    if _flag:
        return None

    prefix_tokens = prev.prompt_tokens + prev.output_tokens
    append_tokens = current.prompt_tokens - prefix_tokens
    if append_tokens <= 0 or current.prompt_tokens + max(1, current.output_tokens) > context_limit_tokens:
        return None

    first_emission_us = min(call.emitted_us for call in prev.calls)
    last_result_us = max(call.result_us for call in prev.calls)
    ready_us = max(call.emitted_us for call in prev.calls)
    if prev.last_assistant_output_us is not None:
        ready_us = max(ready_us, prev.last_assistant_output_us)

    resume = ToolResume(
        prefix_tokens,
        append_tokens,
        current.output_tokens,
        (last_result_us - first_emission_us) / MICROSECONDS_PER_SECOND,
        tuple(call.name for call in prev.calls),
        tuple((call.emitted_us - first_emission_us) / MICROSECONDS_PER_SECOND for call in prev.calls),
        prefix_ready_offset_s=(ready_us - first_emission_us) / MICROSECONDS_PER_SECOND,
    )

    return first_emission_us, last_result_us, resume


def _tool_ids_match(calls: tuple[_ToolTiming, ...], result_ids: tuple[str | None, ...]) -> bool:
    """Return whether every required condition holds.

    Args:
        calls: Calls used by this function.
        result_ids: Result ids used by this function.

    Returns:
        Whether every required condition holds.
    """
    call_ids = {call.call_id for call in calls}
    return None not in call_ids and len(call_ids) == len(calls) == len(result_ids) and call_ids == set(result_ids)


def _build_windows(groups: dict[tuple[str, str], list[_Round]], context_limit_tokens: int) -> tuple[ReplayWindow, ...]:
    """Build the windows.

    Args:
        groups: Groups used by this function.
        context_limit_tokens: Context limit tokens passed to resume candidate.

    Returns:
        The built windows.
    """
    windows = []

    for (provider, _), rounds in sorted(groups.items()):
        rounds.sort(key=lambda row: row.index)
        index_counts = Counter(row.index for row in rounds)
        resumes: list[ToolResume] = []
        start_us = 0
        last_result_us: int | None = None

        for prev, current in pairwise(rounds):
            # A duplicate index makes both neighboring pairs ambiguous.
            unambiguous = index_counts[prev.index] == index_counts[current.index] == 1
            observed = _resume_candidate(prev, current, context_limit_tokens) if unambiguous else None
            if observed is not None and not _tool_ids_match(prev.calls, current.tool_result_ids):
                observed = None

            if last_result_us is not None and (observed is None or observed[0] < last_result_us):
                windows.append(_window(provider, start_us, resumes, len(windows)))
                resumes = []
                last_result_us = None
            if observed is None:
                continue

            first_emission_us, last_result_us, resume = observed
            if not resumes:
                start_us = first_emission_us
            resumes.append(resume)

        if resumes:
            windows.append(_window(provider, start_us, resumes, len(windows)))

    return tuple(windows)


def _window(provider: str, start_us: int, resumes: list[ToolResume], source_order: int) -> ReplayWindow:
    """Compute the window.

    Args:
        provider: Provider passed to Replay Window.
        start_us: Start us passed to Replay Window.
        resumes: Resumes used by this function.
        source_order: Source order passed to Replay Window.

    Returns:
        The Replay Window.
    """
    return ReplayWindow(provider, start_us / MICROSECONDS_PER_SECOND, tuple(resumes), source_order, start_us=start_us)


def _group_round(row: dict[str, object], groups: dict[tuple[str, str], list[_Round]]) -> None:
    """Group the round.

    Args:
        row: Row used by this function.
        groups: Groups used by this function.
    """
    index = nonneg_int(row.get("round_index"))
    provider, session = row.get("provider"), row.get("session_id")
    if index is None or not isinstance(provider, str) or not provider or not isinstance(session, str) or not session:
        return

    result_ids, last_output_us = _round_events(row.get("timing_events"))

    groups[provider, session].append(
        _Round(
            index=index,
            prompt_tokens=nonneg_int(row.get("input_tokens_total")),
            output_tokens=nonneg_int(row.get("output_tokens")),
            tool_results=nonneg_int(row.get("current_tool_result_count")),
            user_messages=nonneg_int(row.get("current_user_message_count")),
            calls=_calls(row.get("tools")),
            tool_result_ids=result_ids,
            last_assistant_output_us=last_output_us,
        )
    )


def _validate_tracelab_inputs(path: Path, context_limit_tokens: int, include_windows: bool) -> None:
    """Reject a trace path or limit that the reader cannot interpret.

    Args:
        path: Trace file to open.
        context_limit_tokens: Maximum prompt plus output size, in tokens.
        include_windows: Whether replay windows will be built.

    Raises:
        ValueError: If the path type, token limit, or flag is not usable.
    """
    if not isinstance(path, Path):
        raise ValueError("trace path must be a Path")
    if type(context_limit_tokens) is not int or context_limit_tokens <= 0:
        raise ValueError("context limit must be a positive integer token count")
    if type(include_windows) is not bool:
        raise ValueError("include_windows must be a boolean")


def read_tracelab(path: Path, context_limit_tokens: int, *, include_windows: bool = True) -> TraceLab:
    """Read TraceLab v0.0.1 JSONL or JSONL.gz, validating records before modeling them.

    Args:
        path: Path to the sanitized release or a file with the same schema.
        context_limit_tokens: Positive integer maximum prompt plus output size
            for an eligible round. Replay reserves one output slot even if
            the trace reports zero output tokens.
        include_windows: Build replay windows. If false, return empty windows
            and only populate the raw append aggregates.

    Returns:
        Counts and token sums for nonnegative integer ``newly_append_tokens``
        values, including zero and out-of-range appends, regardless of replay
        eligibility. Replay windows omit session identifiers. Invalid timing
        or token fields, duplicate indices and unmatched tool IDs break windows.

    Raises:
        ValueError: If the input options are invalid, or if a nonblank input
            line is not a JSON object. Record errors include the line number.
    """
    _validate_tracelab_inputs(path, context_limit_tokens, include_windows)
    bucket_counts = [0] * len(APPEND_EDGES_TOKENS)
    bucket_tokens = [0] * len(APPEND_EDGES_TOKENS)
    groups: dict[tuple[str, str], list[_Round]] = defaultdict(list)

    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        for line_num, line in enumerate(source, 1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_num}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_num}: expected a JSON object")

            append_tokens = nonneg_int(row.get("newly_append_tokens"))
            if append_tokens is not None:
                bucket = bisect_right(APPEND_EDGES_TOKENS, append_tokens) - 1
                if bucket < 0:
                    bucket = len(bucket_counts) - 1
                bucket_counts[bucket] += 1
                bucket_tokens[bucket] += append_tokens

            if include_windows:
                _group_round(row, groups)

    windows = _build_windows(groups, context_limit_tokens) if include_windows else ()
    return TraceLab(tuple(bucket_counts), tuple(bucket_tokens), windows)
