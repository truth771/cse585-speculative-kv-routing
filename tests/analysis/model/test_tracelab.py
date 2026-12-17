"""Verify the TraceLab reference adapter with sanitized, local fixtures."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from analysis.model.tracelab import read_tracelab


def _round(
    index: int,
    prompt_tokens: int,
    output_tokens: int,
    append_tokens: int,
    *,
    emitted_second: int = 0,
    call_ids: tuple[str | None, str | None] | None = None,
    result_ids: tuple[str | None, ...] | None = None,
) -> dict[str, object]:
    if call_ids is None:
        call_ids = (f"read-{index}", f"search-{index}")
    if result_ids is None:
        result_ids = (f"search-{index - 1}", f"read-{index - 1}") if index else ()

    _fields = {
        "provider": "claude",
        "session_id": "test",
        "round_index": index,
        "input_tokens_total": prompt_tokens,
        "output_tokens": output_tokens,
        "newly_append_tokens": append_tokens,
        "current_tool_result_count": 2 if index else 0,
        "current_user_message_count": 0,
        "timing_events": [{"event_type": "tool_result", "tool_call_id": result_id} for result_id in result_ids],
    }

    _fields.update(
        {
            "tools": [
                {
                    "tool_name": "Read",
                    "tool_call_id": call_ids[0],
                    "emitted_at": f"2026-01-01T00:00:{emitted_second + 1:02}Z",
                    "result_at": f"2026-01-01T00:00:{emitted_second + 3:02}Z",
                },
                {
                    "tool_name": "Search",
                    "tool_call_id": call_ids[1],
                    "emitted_at": f"2026-01-01T00:00:{emitted_second:02}Z",
                    "result_at": f"2026-01-01T00:00:{emitted_second + 2:02}Z",
                },
            ]
        }
    )

    return _fields


def test_adapter_uses_adjacent_net_growth_and_wall_span(tmp_path: Path) -> None:
    rows = (_round(0, 1000, 50, 1000), _round(1, 1500, 10, 530, emitted_second=3), _round(2, 2000, 100, 520))
    path = tmp_path / "test.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as file:
        file.writelines(json.dumps(row) + "\n" for row in reversed(rows))

    trace = read_tracelab(path, 40960)
    (window,) = trace.windows

    assert window.provider == "claude"
    assert window.source_order == 0
    assert [(r.prefix_tokens, r.append_tokens, r.wait_s) for r in window.resumes] == [(1050, 450, 3), (1510, 490, 3)]
    for resume in window.resumes:
        assert resume.tool_emission_offsets_s == (1.0, 0.0)
        assert resume.prefix_ready_offset_s == 1.0
        assert resume.tools_at(0.0) == resume.tools_at(0.99) == ("Search",)
        assert resume.tools_at(1.0) == resume.tools_at(3.0) == ("Read", "Search")


def test_adapter_subtracts_integer_microseconds_before_converting_to_seconds(tmp_path: Path) -> None:
    prev = _round(0, 1000, 50, 1000)
    tools = prev["tools"]
    assert isinstance(tools, list)
    tools[0].update(emitted_at="2026-01-01T01:00:00.000001+01:00", result_at="2026-01-01T00:00:00.000005Z")
    tools[1].update(emitted_at="2025-12-31T23:59:59.999999Z", result_at="2026-01-01T00:00:00.000004Z")
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(map(json.dumps, (prev, _round(1, 1500, 10, 450)))), encoding="utf-8")

    (window,) = read_tracelab(path, 40960).windows
    (resume,) = window.resumes

    assert window.start_us == 1767225599999999
    assert resume.wait_s == 6e-6
    assert resume.tool_emission_offsets_s == (2e-6, 0.0)
    assert resume.prefix_ready_offset_s == 2e-6
    assert resume.tools_at(1.999e-6) == ("Search",)
    assert resume.tools_at(2e-6) == ("Read", "Search")


def test_prefix_readiness_uses_only_previous_round_assistant_output_times(tmp_path: Path) -> None:
    first = _round(0, 1000, 50, 1000)
    first["timing_events"] = [
        {"event_type": "text", "timestamp": "2026-01-01T00:00:02.500001Z"},
        {"event_type": "reasoning", "timestamp": "2025-12-31T23:59:59Z"},
        {"event_type": "user_message", "timestamp": "2026-01-01T00:00:10Z"},
    ]
    second = _round(1, 1500, 10, 450, emitted_second=5)
    third = _round(2, 2000, 100, 490, emitted_second=15)

    _group = (
        (second, {"event_type": "reasoning", "timestamp": "2026-01-01T01:00:12.000001+01:00"}),
        (third, {"event_type": "text", "timestamp": "2026-01-01T00:00:19Z"}),
    )

    for row, event in _group:
        events = row["timing_events"]
        assert isinstance(events, list)
        events.append(event)

    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(map(json.dumps, (first, second, third))), encoding="utf-8")
    (window,) = read_tracelab(path, 40960).windows

    assert [(r.wait_s, r.prefix_ready_offset_s) for r in window.resumes] == [(3.0, 2.500001), (3.0, 7.000001)]


def test_adapter_splits_overlapping_waits_without_dropping_resumes(tmp_path: Path) -> None:
    rows = (
        _round(0, 1000, 50, 1000),
        _round(1, 1500, 10, 450, emitted_second=2),
        _round(2, 2000, 100, 490, emitted_second=5),
        _round(3, 2500, 50, 400),
    )
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    first, second = read_tracelab(path, 40960).windows

    assert second.start_s - first.start_s == 2.0
    assert (first.source_order, second.source_order) == (0, 1)
    assert [[r.append_tokens for r in w.resumes] for w in (first, second)] == [[450], [490, 400]]


@pytest.mark.parametrize(
    ("call_ids", "result_ids"),
    [
        (None, ()),
        (None, (None, "search-0")),
        (None, ("read-0", "read-0")),
        (None, ("read-0", "search-0", "search-0")),
        ((None, "search-0"), (None, "search-0")),
        (("read-0", "read-0"), ("read-0", "read-0")),
    ],
)
def test_adapter_requires_one_to_one_nonempty_tool_ids(
    tmp_path: Path, call_ids: tuple[str | None, str | None] | None, result_ids: tuple[str | None, ...]
) -> None:
    rows = (_round(0, 1000, 50, 1000, call_ids=call_ids), _round(1, 1500, 10, 450, result_ids=result_ids))
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    trace = read_tracelab(path, 40960)

    assert trace.windows == ()


def test_adapter_splits_windows_at_round_gaps(tmp_path: Path) -> None:
    rows = (
        _round(0, 1000, 50, 1000),
        _round(1, 1500, 10, 530),
        _round(3, 2000, 100, 490),
        _round(4, 2500, 50, 400),
    )
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    trace = read_tracelab(path, 40960)

    assert [[r.append_tokens for r in w.resumes] for w in trace.windows] == [[450], [400]]
