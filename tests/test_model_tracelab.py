"""Verify the TraceLab reference adapter with sanitized, local fixtures."""

from __future__ import annotations

import gzip
import json

import pytest

from analysis.model.tracelab import read_tracelab


def _round(index: int, prompt: int, output: int, append: int, *, results: int = 2) -> dict:
    return {
        "provider": "claude",
        "session_id": "test",
        "round_index": index,
        "input_tokens_total": prompt,
        "output_tokens": output,
        "newly_append_tokens": append,
        "current_tool_result_count": results,
        "current_user_message_count": 0,
        "tools": [
            {"tool_name": "Read", "emitted_at": "2026-01-01T00:00:00Z", "result_at": "2026-01-01T00:00:01Z"},
            {"tool_name": "Read", "emitted_at": "2026-01-01T00:00:01Z", "result_at": "2026-01-01T00:00:03Z"},
        ],
    }


def test_adapter_uses_adjacent_net_growth_and_wall_span(tmp_path):
    rows = (_round(0, 1000, 50, 1000), _round(1, 1500, 10, 530), _round(2, 2000, 100, 520))
    path = tmp_path / "test.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as file:
        file.writelines(json.dumps(row) + "\n" for row in reversed(rows))
    trace = read_tracelab(path, 40960)
    (window,) = trace.windows
    assert window.provider == "claude"
    assert [(r.prefix_tokens, r.append_tokens, r.wait_s) for r in window.resumes] == [(1050, 450, 3), (1510, 490, 3)]


def test_adapter_splits_windows_at_gap_and_skips_over_context(tmp_path):
    rows = (
        _round(0, 1000, 50, 1000),
        _round(1, 1500, 10, 530),
        _round(3, 2000, 100, 520),
        _round(4, 42000, 50, 40000),
        _round(5, 8000, 50, 100),
        _round(6, 10000, 50, 2000),
    )
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    trace = read_tracelab(path, 40960)
    assert [[r.append_tokens for r in w.resumes] for w in trace.windows] == [[450], [1950]]


def test_raw_bucket_shares_include_out_of_range_rows_in_denominator(tmp_path):
    lengths = [0, 9, 10, 99, 100, 999, 1000, 9999, 10000, 40960, 40961]
    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(json.dumps({"newly_append_tokens": n}) for n in lengths))
    trace = read_tracelab(path, 40960)
    assert trace.bucket_counts == (2, 2, 2, 2, 3)
    assert sum(trace.bucket_tokens) == sum(lengths)


def test_invalid_record_reports_jsonl_line(tmp_path):
    path = tmp_path / "test.jsonl"
    path.write_text("{}\nnot-json\n")
    with pytest.raises(ValueError, match=r"test\.jsonl:2: invalid JSON"):
        read_tracelab(path, 40960)
