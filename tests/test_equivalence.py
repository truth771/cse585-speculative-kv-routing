"""Verify token comparison and compatibility with legacy replay logs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from analysis import equivalence, metrics
from common import util


def _request(session_id: str = "trace", turn_idx: int = 0, **overrides: Any) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "trace_session_id": "trace",
        "turn_idx": turn_idx,
        "output_token_ids": [1],
        "error": None,
        **overrides,
    }


def _run(path: Path, rows: list[Any], config: dict[str, Any] | None = None) -> Path:
    util.write_jsonl(path / "requests.jsonl", rows)
    if config is not None:
        (path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_repeated_trace_copies_are_compared_independently(tmp_path: Path) -> None:
    base = _request()
    copy = _request("trace#1")
    ref = _run(tmp_path / "ref", [base, copy])
    other = _run(tmp_path / "other", [copy | {"output_token_ids": [2]}, base])

    report = equivalence.compare(ref, other)

    assert report["sessions"] == 2
    assert report["identical"] == 1
    assert report["per_session"]["trace"]["first_divergence"] is None
    assert report["per_session"]["trace#1"]["first_divergence"] == {"turn_idx": 0, "token": 0, "early": True}


def test_duplicate_successful_replay_turn_is_rejected(tmp_path: Path) -> None:
    row = _request()
    ref = _run(tmp_path / "ref", [row, row])
    other = _run(tmp_path / "other", [row])

    with pytest.raises(ValueError, match="duplicate successful request"):
        equivalence.compare(ref, other)


@pytest.mark.parametrize(
    ("other_rows", "message"),
    [
        ([_request("trace#1")], "0 in both"),
        ([_request(), _request(turn_idx=1)], "successful request coverage differs"),
        ([], "no successful requests"),
    ],
)
def test_rejects_empty_or_inexact_successful_request_coverage(
    tmp_path: Path, other_rows: list[dict[str, Any]], message: str
) -> None:
    ref = _run(tmp_path / "ref", [_request()])
    other = _run(tmp_path / "other", other_rows)

    with pytest.raises(ValueError, match=message):
        equivalence.compare(ref, other)


@pytest.mark.parametrize("failed_in", ["reference", "other", "both"])
def test_logged_failure_prevents_equivalence_even_with_matching_successes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], failed_in: str
) -> None:
    success = _request(turn_idx=1)
    failed = {"trace_session_id": "trace", "turn_idx": 1, "output_token_ids": [1], "error": "length_mismatch"}
    ref = _run(tmp_path / "ref", [_request(), failed if failed_in in ("reference", "both") else success])
    other = _run(tmp_path / "other", [_request(), failed if failed_in in ("other", "both") else success])

    assert equivalence.main([str(ref), str(other)]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert "failed request ('trace', 1): 'length_mismatch'" in captured.err


def test_coverage_includes_turns_after_first_divergence(tmp_path: Path) -> None:
    ref = _run(tmp_path / "ref", [_request(), _request(turn_idx=1)])
    other = _run(tmp_path / "other", [_request(output_token_ids=[2]), _request(turn_idx=2)])

    with pytest.raises(ValueError, match="successful request coverage differs"):
        equivalence.compare(ref, other)


def test_successful_request_requires_token_ids_even_if_missing_in_both_runs(tmp_path: Path) -> None:
    rows = [_request(), _request(turn_idx=1, output_token_ids=None)]
    ref = _run(tmp_path / "ref", rows)
    other = _run(tmp_path / "other", rows)

    with pytest.raises(ValueError, match="no output_token_ids logged"):
        equivalence.compare(ref, other)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ([], "expected a request object"),
        ({}, "trace_session_id must be a nonempty string"),
        (_request() | {"session_id": "", "trace_session_id": "valid"}, "session_id must be a nonempty string"),
        (_request() | {"session_id": ["trace"]}, "session_id must be a nonempty string"),
        (_request() | {"session_id": None, "trace_session_id": 1}, "trace_session_id must be a nonempty string"),
        ({"session_id": "trace"}, "turn_idx must be a nonnegative integer"),
        (_request() | {"turn_idx": "0"}, "turn_idx must be a nonnegative integer"),
        (_request() | {"turn_idx": 0.5}, "turn_idx must be a nonnegative integer"),
        (_request() | {"turn_idx": False}, "turn_idx must be a nonnegative integer"),
        (_request(turn_idx=-1), "turn_idx must be a nonnegative integer"),
    ],
)
def test_cli_rejects_malformed_successful_request_identity(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], row: Any, message: str
) -> None:
    ref = _run(tmp_path / "ref", [row])
    other = _run(tmp_path / "other", [_request()])

    assert equivalence.main([str(ref), str(other)]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert message in captured.err


@pytest.mark.parametrize("tokens", ["123", {"token": 1}, 1, [True], [1.0], ["1"], [-1], [[1]]])
def test_rejects_non_integer_token_lists_even_when_both_runs_agree(tmp_path: Path, tokens: Any) -> None:
    rows = [_request(output_token_ids=tokens)]
    ref = _run(tmp_path / "ref", rows)
    other = _run(tmp_path / "other", rows)

    with pytest.raises(ValueError, match="output_token_ids must be a list of nonnegative integers"):
        equivalence.compare(ref, other)


@pytest.mark.parametrize(
    ("token", "verdict", "status"),
    [(7, "FAIL: early divergence suggests misplaced KV", 1), (8, "check: late divergence only", 0)],
)
def test_labelled_first_divergence_and_cli_status(tmp_path: Path, token: int, verdict: str, status: int) -> None:
    prefix = list(range(token))
    ref = _run(
        tmp_path / "ref",
        [_request(output_token_ids=prefix + [1]), _request(turn_idx=1)],
        {"replay": {"target": "router"}, "router": {"policy": "baseline_disagg"}},
    )
    other = _run(
        tmp_path / "other",
        [_request(turn_idx=1, output_token_ids=[2]), _request(output_token_ids=prefix)],
        {"replay": {"target": "proxy"}, "proxy": {"policy": "decode_inline"}},
    )

    report = equivalence.compare(ref, other)

    assert report["verdict"] == verdict
    assert (report["reference_policy"], report["other_policy"]) == ("baseline_disagg", "decode_inline")
    assert report["per_session"]["trace"] == {
        "first_divergence": {"turn_idx": 0, "token": token, "early": bool(status)},
        "turns_compared": 1,
    }
    assert equivalence.main([str(ref), str(other)]) == status


@pytest.mark.parametrize("legacy_override", [{}, {"session_id": None}])
def test_trace_id_fallback_and_empty_token_lists(tmp_path: Path, legacy_override: dict[str, None]) -> None:
    legacy_row = {"trace_session_id": "trace", "turn_idx": 0, "output_token_ids": [], **legacy_override}
    ref = _run(tmp_path / "ref", [legacy_row])
    other = _run(tmp_path / "other", [_request(output_token_ids=[])])

    assert equivalence.compare(ref, other)["verdict"] == "ok"


def test_saved_policy_labels_are_read_only(tmp_path: Path) -> None:
    config = {
        "replay": {"target": "vllm"},
        "proxy": {"policy": "decode_inline"},
        "router": {"policy": "baseline_disagg"},
    }
    assert metrics.run_policy(config) == "direct"
    assert metrics.run_policy({}) is None

    config["replay"]["target"] = "router"
    run_dir = _run(tmp_path / "legacy", [], config)
    path = run_dir / "config.yaml"
    original = path.read_bytes()

    assert metrics.summarize_run(run_dir)["policy"] == "baseline_disagg"
    assert path.read_bytes() == original
