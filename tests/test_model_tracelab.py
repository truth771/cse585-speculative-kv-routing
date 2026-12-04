"""Verify the TraceLab reference adapter with sanitized, local fixtures."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from analysis.model.tracelab import ToolResume, read_tracelab


def _round(
    index: int, prompt_tokens: int, output_tokens: int, append_tokens: int, *, emitted_second: int = 0
) -> dict[str, object]:
    return {
        "provider": "claude",
        "session_id": "test",
        "round_index": index,
        "input_tokens_total": prompt_tokens,
        "output_tokens": output_tokens,
        "newly_append_tokens": append_tokens,
        "current_tool_result_count": 2,
        "current_user_message_count": 0,
        "tools": [
            {
                "tool_name": "Read",
                "emitted_at": f"2026-01-01T00:00:{emitted_second + 1:02}Z",
                "result_at": f"2026-01-01T00:00:{emitted_second + 3:02}Z",
            },
            {
                "tool_name": "Search",
                "emitted_at": f"2026-01-01T00:00:{emitted_second:02}Z",
                "result_at": f"2026-01-01T00:00:{emitted_second + 2:02}Z",
            },
        ],
    }


def test_adapter_uses_adjacent_net_growth_and_wall_span(tmp_path: Path) -> None:
    rows = (_round(0, 1000, 50, 1000), _round(1, 1500, 10, 530, emitted_second=3), _round(2, 2000, 100, 520))
    path = tmp_path / "test.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as file:
        file.writelines(json.dumps(row) + "\n" for row in reversed(rows))

    trace = read_tracelab(path, 40960)
    (window,) = trace.windows

    assert window.provider == "claude"
    assert [(r.prefix_tokens, r.append_tokens, r.wait_s) for r in window.resumes] == [(1050, 450, 3), (1510, 490, 3)]
    for resume in window.resumes:
        assert resume.tool_emission_offsets_s == (1.0, 0.0)
        assert resume.tools_at(0.0) == resume.tools_at(0.99) == ("Search",)
        assert resume.tools_at(1.0) == resume.tools_at(3.0) == ("Read", "Search")


def test_manually_constructed_resume_defaults_to_names_known_at_wait_start() -> None:
    resume = ToolResume(1050, 450, 10, 3.0, ("Read", "Read"))

    assert resume.tool_emission_offsets_s == ()
    assert resume.tools_at(0.0) == resume.tools_at(3.0) == ("Read", "Read")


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
    assert [[r.append_tokens for r in w.resumes] for w in (first, second)] == [[450], [490, 400]]


def test_adapter_window_order_is_independent_of_jsonl_order(tmp_path: Path) -> None:
    rows = [
        dict(row, provider=provider, session_id=session)
        for provider, session, emitted_second, append_tokens in (
            ("openai", "a", 0, 100),
            ("claude", "b", 10, 200),
            ("claude", "a", 20, 300),
        )
        for row in (
            _round(0, 1000, 50, 1000, emitted_second=emitted_second),
            _round(1, 1050 + append_tokens, 10, append_tokens),
        )
    ]
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    trace = read_tracelab(path, 40960)

    path.write_text("\n".join(map(json.dumps, reversed(rows))), encoding="utf-8")

    assert read_tracelab(path, 40960) == trace
    assert [(w.provider, w.resumes[0].append_tokens) for w in trace.windows] == [
        ("claude", 300),
        ("claude", 200),
        ("openai", 100),
    ]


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


def test_adapter_skips_resumes_whose_output_overflows_context(tmp_path: Path) -> None:
    rows = (_round(0, 1000, 50, 1000), _round(1, 40960, 1, 39910))
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    assert not read_tracelab(path, 40960).windows


@pytest.mark.parametrize("reverse_duplicates", [False, True])
def test_duplicate_round_indices_break_windows_without_discarding_raw_counts(
    tmp_path: Path, reverse_duplicates: bool
) -> None:
    duplicates = (_round(2, 2000, 50, 490), _round(2, 2200, 50, 690))
    rows = (
        _round(0, 1000, 50, 1000),
        _round(1, 1500, 10, 450),
        *(reversed(duplicates) if reverse_duplicates else duplicates),
        _round(3, 2500, 50, 400),
        _round(4, 3000, 50, 450),
    )
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    trace = read_tracelab(path, 40960)
    assert [[r.append_tokens for r in w.resumes] for w in trace.windows] == [[450], [450]]
    assert sum(trace.bucket_counts) == len(rows)


def test_raw_bucket_shares_include_out_of_range_rows_in_denominator(tmp_path: Path) -> None:
    lengths = [0, 9, 10, 99, 100, 999, 1000, 9999, 10000, 40960, 40961]
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(json.dumps({"newly_append_tokens": n}) for n in lengths), encoding="utf-8")
    trace = read_tracelab(path, 40960)
    assert trace.bucket_counts == (2, 2, 2, 2, 3)
    assert sum(trace.bucket_tokens) == sum(lengths)


@pytest.mark.parametrize("context_limit_tokens", [0, -1, 40960.5, float("nan"), True])
def test_adapter_rejects_invalid_context_limit(tmp_path: Path, context_limit_tokens: int | float) -> None:
    with pytest.raises(ValueError, match="positive integer token count"):
        read_tracelab(tmp_path / "unused.jsonl", context_limit_tokens)


def test_invalid_record_reports_jsonl_line(tmp_path: Path) -> None:
    path = tmp_path / "test.jsonl"
    path.write_text("{}\nnot-json\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"test\.jsonl:2: invalid JSON"):
        read_tracelab(path, 40960)
