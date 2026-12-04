"""Own the reference-only adapter for TraceLab v0.0.1 sanitized rounds.

Bucket shares use raw append accounting as in TraceLab Figure 2. Replay uses
only adjacent tool-return rounds with positive net growth and complete tool
timings that fit the serving context. Duplicate round indices and overlapping
tool waits break replay windows without affecting raw counts. Neither view
replaces project traces.
"""

from __future__ import annotations

import gzip
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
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
    """

    prefix_tokens: int
    append_tokens: int
    output_tokens: int
    wait_s: float
    tools: tuple[str, ...]
    tool_emission_offsets_s: tuple[float, ...] = ()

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
    """

    provider: str
    start_s: float
    resumes: tuple[ToolResume, ...]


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
    name: str
    emitted_s: float
    result_s: float


@dataclass(frozen=True)
class _Round:
    index: int
    prompt_tokens: int | None
    output_tokens: int | None
    tool_results: int | None
    user_messages: int | None
    calls: tuple[_ToolTiming, ...]


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _calls(tools: object) -> tuple[_ToolTiming, ...]:
    if not isinstance(tools, list):
        return ()
    calls = []
    for tool in tools:
        if not isinstance(tool, dict) or not isinstance(tool.get("tool_name"), str) or not tool["tool_name"]:
            return ()
        try:
            emitted = datetime.fromisoformat(tool["emitted_at"])
            result = datetime.fromisoformat(tool["result_at"])
        except (KeyError, TypeError, ValueError):
            return ()
        if emitted.tzinfo is None or result.tzinfo is None or result < emitted:
            return ()
        calls.append(_ToolTiming(tool["tool_name"], emitted.timestamp(), result.timestamp()))
    return tuple(calls)


def _resume(prev: _Round, current: _Round, context_limit_tokens: int) -> tuple[float, float, ToolResume] | None:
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
    if append_tokens <= 0 or current.prompt_tokens + current.output_tokens > context_limit_tokens:
        return None

    emitted_s = min(call.emitted_s for call in prev.calls)
    result_s = max(call.result_s for call in prev.calls)
    resume = ToolResume(
        prefix_tokens,
        append_tokens,
        current.output_tokens,
        result_s - emitted_s,
        tuple(call.name for call in prev.calls),
        tuple(call.emitted_s - emitted_s for call in prev.calls),
    )
    return emitted_s, result_s, resume


def _build_windows(groups: dict[tuple[str, str], list[_Round]], context_limit_tokens: int) -> tuple[ReplayWindow, ...]:
    windows = []

    for (provider, _), rounds in sorted(groups.items()):
        rounds.sort(key=lambda row: row.index)
        index_counts = Counter(row.index for row in rounds)
        resumes: list[ToolResume] = []
        start_s = 0.0
        last_result_s = 0.0

        for prev, current in pairwise(rounds):
            # A duplicate index makes both neighboring pairs ambiguous.
            unambiguous = index_counts[prev.index] == index_counts[current.index] == 1
            observed = _resume(prev, current, context_limit_tokens) if unambiguous else None

            if resumes and (observed is None or observed[0] < last_result_s):
                windows.append(ReplayWindow(provider, start_s, tuple(resumes)))
                resumes = []
            if observed is None:
                continue

            emitted_s, last_result_s, resume = observed
            if not resumes:
                start_s = emitted_s
            resumes.append(resume)

        if resumes:
            windows.append(ReplayWindow(provider, start_s, tuple(resumes)))

    return tuple(windows)


def read_tracelab(path: Path, context_limit_tokens: int, *, include_windows: bool = True) -> TraceLab:
    """Read TraceLab v0.0.1 JSONL or JSONL.gz, validating records before modeling them.

    Args:
        path: Path to the sanitized release or a file with the same schema.
        context_limit_tokens: Positive integer maximum prompt plus output size
            for an eligible round.
        include_windows: Build replay windows. If false, return an empty windows tuple.

    Returns:
        Counts and token sums for nonnegative integer ``newly_append_tokens``
        values, including zero and out-of-range appends, regardless of replay
        eligibility. Replay windows omit session identifiers.
        Missing or inconsistent timing or token fields and duplicate round
        indices break windows but do not discard valid raw append counts.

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
                        )
                    )

    windows = _build_windows(groups, context_limit_tokens)
    return TraceLab(tuple(bucket_counts), tuple(bucket_tokens), windows)
