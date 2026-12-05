"""Verify window construction, policy summaries and the replay command."""

from __future__ import annotations

import json
from math import isfinite

import pandas as pd
import pytest

from analysis.model import gap, project_replay, spec


def _session(session_id: str, benchmark: str = "swebench-verified") -> dict:
    return {
        "session_id": session_id,
        "benchmark": benchmark,
        "initial_tokens": 8000,
        "final_max_tokens": 50,
        "truncated": False,
        "turns": [
            {"turn_idx": 0, "output_tokens": 100, "append_tokens": 200, "wait_s": 1.0, "tools": ["grep"]},
            {"turn_idx": 1, "output_tokens": 120, "append_tokens": 6000, "wait_s": 2.0, "tools": []},
            {"turn_idx": 2, "output_tokens": 80, "append_tokens": 300, "wait_s": 0.5, "tools": ["ls", "cat"]},
        ],
    }


def test_windows_prefixes_are_contiguous() -> None:
    (window,) = project_replay.windows([_session("a")], "swebench-verified", wait_scale=2.0)
    resumes = window.resumes

    assert resumes[0].prefix_tokens == 8000 + 100
    assert [r.output_tokens for r in resumes] == [120, 80, 50]
    for previous, current in zip(resumes, resumes[1:], strict=False):
        assert current.prefix_tokens == previous.prefix_tokens + previous.append_tokens + previous.output_tokens
    assert [r.wait_s for r in resumes] == [2.0, 4.0, 1.0]
    assert resumes[1].tools == ("tool",)
    assert resumes[2].tools == ("ls", "cat")


def test_windows_select_benchmark_and_space_starts() -> None:
    sessions = [_session("a"), _session("b", "browsecomp-plus"), _session("c"), {**_session("d"), "turns": []}]
    selected = project_replay.windows(sessions, "swebench-verified", spacing_s=60.0)

    assert [w.source_order for w in selected] == [0, 1]
    assert selected[1].start_s - selected[0].start_s == 60.0


def test_windows_reject_malformed_rows() -> None:
    row = _session("bad")
    del row["final_max_tokens"]

    with pytest.raises(ValueError, match="bad"):
        project_replay.windows([row], "swebench-verified")
    with pytest.raises(ValueError):
        project_replay.windows([_session("a")], "swebench-verified", wait_scale=0.0)


def test_replay_policies_cover_policies_and_handle_variants() -> None:
    ws = project_replay.windows([_session("a"), _session("b")], "swebench-verified")
    rows = project_replay.replay_policies(spec.spec_parameters(), ws, 4, prediction_s=0.05)

    expected = [*gap.POLICIES, *(f"{name}+handles" for name in project_replay.HANDLE_POLICIES)]
    assert [r["policy"] for r in rows] == expected
    for row in rows:
        assert set(project_replay.SUMMARY_COLUMNS) <= set(row)
        assert isfinite(row["cost_s"]) and row["cost_s"] >= 0
        assert row["n_sessions"] == 2


def test_run_command_writes_csv(tmp_path) -> None:
    turns = tmp_path / "turns.json"
    out = tmp_path / "out.csv"
    turns.write_text(json.dumps([_session("a"), _session("b", "browsecomp-plus")]))

    project_replay.main(["run", str(turns), "--out", str(out), "--b", "4", "--wait-scale", "1", "2"])

    table = pd.read_csv(out)
    assert list(table.columns) == [*project_replay.KEY_COLUMNS, *project_replay.SUMMARY_COLUMNS]
    assert set(table["benchmark"]) == {"swebench-verified", "browsecomp-plus"}
    assert set(table["wait_scale"]) == {1.0, 2.0}
    assert set(table["setup"]) == set(spec.comparison_points(spec.spec_parameters()))
    assert table["cost_s"].map(isfinite).all()
