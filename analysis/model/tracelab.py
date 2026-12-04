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
from datetime import datetime
from itertools import pairwise
from pathlib import Path

APPEND_EDGES_TOKENS = (10, 100, 1_000, 10_000, 40_961)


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
            from the start of the wait. TraceLab uses the last tool emission;
            the release does not provide a reliable response-finalization event.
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
    """

    provider: str
    start_s: float
    resumes: tuple[ToolResume, ...]
    source_order: int | None = None


@dataclass(frozen=True)
class TraceLab:
    """Represent reference aggregates and replay windows from one input release.

    Attributes:
        bucket_counts: Round counts per append bucket, followed by out-of-range rounds.
        bucket_tokens: Append-token sums in the same order as ``bucket_counts``.
        windows: Context-fitting replay windows.
        unmatched_pairs_by_provider: Otherwise eligible round pairs excluded
            for unresolved tool identity. Providers with no exclusions are omitted.
    """

    bucket_counts: tuple[int, ...]
    bucket_tokens: tuple[int, ...]
    windows: tuple[ReplayWindow, ...]
    unmatched_pairs_by_provider: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _ToolTiming:
    name: str
    call_id: str | None
    emitted: datetime
    result: datetime


@dataclass(frozen=True)
class _Round:
    index: int
    prompt_tokens: int | None
    output_tokens: int | None
    tool_results: int | None
    user_messages: int | None
    calls: tuple[_ToolTiming, ...]
    tool_result_ids: tuple[str | None, ...]


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _tool_id(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _tool_result_ids(events: object) -> tuple[str | None, ...]:
    if not isinstance(events, list):
        return ()
    return tuple(
        _tool_id(event.get("tool_call_id"))
        for event in events
        if isinstance(event, dict) and event.get("event_type") == "tool_result"
    )


def _calls(tools: object) -> tuple[_ToolTiming, ...]:
    if not isinstance(tools, list):
        return ()
    calls = []
    for tool in tools:
        if not isinstance(tool, dict):
            return ()
        name = tool.get("tool_name")
        if not isinstance(name, str) or not name:
            return ()

        try:
            emitted = datetime.fromisoformat(tool["emitted_at"])
            result = datetime.fromisoformat(tool["result_at"])
        except (KeyError, TypeError, ValueError):
            return ()
        if emitted.tzinfo is None or result.tzinfo is None or result < emitted:
            return ()
        calls.append(_ToolTiming(name, _tool_id(tool.get("tool_call_id")), emitted, result))
    return tuple(calls)


def _resume_candidate(
    prev: _Round, current: _Round, context_limit_tokens: int
) -> tuple[datetime, datetime, ToolResume] | None:
    """Build a timed candidate before checking the call and result identities."""
    if (
        current.index != prev.index + 1
        or current.user_messages != 0
        or not current.tool_results
        or current.tool_results != len(prev.calls)
        or prev.prompt_tokens is None
        or prev.output_tokens is None
        or current.prompt_tokens is None
        or current.output_tokens is None
    ):
        return None

    prefix_tokens = prev.prompt_tokens + prev.output_tokens
    append_tokens = current.prompt_tokens - prefix_tokens
    if append_tokens <= 0 or current.prompt_tokens + max(1, current.output_tokens) > context_limit_tokens:
        return None

    first_emission = min(call.emitted for call in prev.calls)
    last_result = max(call.result for call in prev.calls)
    emission_offsets_s = tuple((call.emitted - first_emission).total_seconds() for call in prev.calls)
    resume = ToolResume(
        prefix_tokens,
        append_tokens,
        current.output_tokens,
        (last_result - first_emission).total_seconds(),
        tuple(call.name for call in prev.calls),
        emission_offsets_s,
        prefix_ready_offset_s=max(emission_offsets_s),
    )
    return first_emission, last_result, resume


def _tool_ids_match(calls: tuple[_ToolTiming, ...], result_ids: tuple[str | None, ...]) -> bool:
    call_ids = {call.call_id for call in calls}
    return None not in call_ids and len(call_ids) == len(calls) == len(result_ids) and call_ids == set(result_ids)


def _build_windows(
    groups: dict[tuple[str, str], list[_Round]], context_limit_tokens: int
) -> tuple[tuple[ReplayWindow, ...], dict[str, int]]:
    windows = []
    unmatched_pairs: Counter[str] = Counter()

    for (provider, _), rounds in sorted(groups.items()):
        rounds.sort(key=lambda row: row.index)
        index_counts = Counter(row.index for row in rounds)
        resumes: list[ToolResume] = []
        start_s = 0.0
        last_result: datetime | None = None

        for prev, current in pairwise(rounds):
            # A duplicate index makes both neighboring pairs ambiguous.
            unambiguous = index_counts[prev.index] == index_counts[current.index] == 1
            observed = _resume_candidate(prev, current, context_limit_tokens) if unambiguous else None
            if observed is not None and not _tool_ids_match(prev.calls, current.tool_result_ids):
                unmatched_pairs[provider] += 1
                observed = None

            if last_result is not None and (observed is None or observed[0] < last_result):
                windows.append(ReplayWindow(provider, start_s, tuple(resumes), source_order=len(windows)))
                resumes = []
                last_result = None
            if observed is None:
                continue

            first_emission, last_result, resume = observed
            if not resumes:
                start_s = first_emission.timestamp()
            resumes.append(resume)

        if resumes:
            windows.append(ReplayWindow(provider, start_s, tuple(resumes), source_order=len(windows)))

    return tuple(windows), dict(unmatched_pairs)


def read_tracelab(path: Path, context_limit_tokens: int, *, include_windows: bool = True) -> TraceLab:
    """Read TraceLab v0.0.1 JSONL or JSONL.gz, validating records before modeling them.

    Args:
        path: Path to the sanitized release or a file with the same schema.
        context_limit_tokens: Positive integer maximum prompt plus output size
            for an eligible round. A resume must have room for a first token.
        include_windows: Build replay windows and count tool ID exclusions.
            If false, return only raw append aggregates.

    Returns:
        Counts and token sums for nonnegative integer ``newly_append_tokens``
        values, including zero and out-of-range appends, regardless of replay
        eligibility. Replay windows omit session identifiers.
        Missing or inconsistent timing or token fields and duplicate round
        indices break windows but do not discard valid raw append counts.
        Otherwise eligible pairs with unresolved tool IDs also break windows.

    Raises:
        ValueError: If the input options are invalid, or if a nonblank input
            line is not a JSON object. Record errors include the line number.
        OSError: If the trace cannot be opened or read.
    """
    if not isinstance(path, Path):
        raise ValueError("trace path must be a Path")
    if type(context_limit_tokens) is not int or context_limit_tokens <= 0:
        raise ValueError("context limit must be a positive integer token count")
    if type(include_windows) is not bool:
        raise ValueError("include_windows must be a boolean")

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

            append_tokens = _count(row.get("newly_append_tokens"))
            if append_tokens is not None:
                bucket = bisect_right(APPEND_EDGES_TOKENS, append_tokens) - 1
                if bucket < 0:
                    bucket = len(bucket_counts) - 1
                bucket_counts[bucket] += 1
                bucket_tokens[bucket] += append_tokens

            if include_windows:
                index = _count(row.get("round_index"))
                provider, session = row.get("provider"), row.get("session_id")
                if (
                    index is not None
                    and isinstance(provider, str)
                    and isinstance(session, str)
                    and provider
                    and session
                ):
                    groups[provider, session].append(
                        _Round(
                            index,
                            _count(row.get("input_tokens_total")),
                            _count(row.get("output_tokens")),
                            _count(row.get("current_tool_result_count")),
                            _count(row.get("current_user_message_count")),
                            _calls(row.get("tools")),
                            _tool_result_ids(row.get("timing_events")),
                        )
                    )

    windows, unmatched_pairs = _build_windows(groups, context_limit_tokens)
    return TraceLab(tuple(bucket_counts), tuple(bucket_tokens), windows, unmatched_pairs)
