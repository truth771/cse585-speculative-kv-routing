from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from analysis.equivalence import compare, main
from analysis.metrics import run_policy, summarize_run
from common.util import write_jsonl


def _request(session_id: str = "trace", turn_idx: int = 0, **overrides) -> dict:
    return {
        "session_id": session_id,
        "trace_session_id": "trace",
        "turn_idx": turn_idx,
        "output_token_ids": [1],
        "error": None,
        **overrides,
    }


def _run(path: Path, rows: list[dict], config: dict | None = None) -> Path:
    write_jsonl(path / "requests.jsonl", rows)
    if config is not None:
        (path / "config.yaml").write_text(yaml.safe_dump(config))
    return path


def test_repeated_trace_copies_are_compared_independently(tmp_path):
    base = _request()
    copy = _request("trace#1")
    ref = _run(tmp_path / "ref", [base, copy])
    other = _run(tmp_path / "other", [copy | {"output_token_ids": [2]}, base])

    report = compare(ref, other)

    assert report["sessions"] == 2
    assert report["identical"] == 1
    assert report["per_session"]["trace"]["first_divergence"] is None
    assert report["per_session"]["trace#1"]["first_divergence"] == {"turn_idx": 0, "token": 0, "early": True}


def test_duplicate_successful_replay_turn_is_rejected(tmp_path):
    row = _request()
    ref = _run(tmp_path / "ref", [row, row])
    other = _run(tmp_path / "other", [row])

    with pytest.raises(ValueError, match="duplicate successful request"):
        compare(ref, other)


@pytest.mark.parametrize(
    ("other_rows", "message"),
    [
        ([_request("trace#1")], "0 in both"),
        ([_request(), _request(turn_idx=1)], "successful request coverage differs"),
        ([_request(error="length_mismatch")], "no successful requests"),
        ([], "no successful requests"),
    ],
)
def test_rejects_empty_or_inexact_successful_request_coverage(tmp_path, other_rows, message):
    ref = _run(tmp_path / "ref", [_request()])
    other = _run(tmp_path / "other", other_rows)

    with pytest.raises(ValueError, match=message):
        compare(ref, other)


def test_failed_request_with_tokens_does_not_count_toward_coverage(tmp_path, capsys):
    ref = _run(tmp_path / "ref", [_request(), _request(turn_idx=1)])
    other = _run(tmp_path / "other", [_request(), _request(turn_idx=1, error="length_mismatch")])

    assert main([str(ref), str(other)]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert "successful request coverage differs" in captured.err


def test_coverage_includes_turns_after_first_divergence(tmp_path):
    ref = _run(tmp_path / "ref", [_request(), _request(turn_idx=1)])
    other = _run(tmp_path / "other", [_request(output_token_ids=[2]), _request(turn_idx=2)])

    with pytest.raises(ValueError, match="successful request coverage differs"):
        compare(ref, other)


def test_successful_request_requires_token_ids_even_if_missing_in_both_runs(tmp_path):
    rows = [_request(), _request(turn_idx=1, output_token_ids=None)]
    ref = _run(tmp_path / "ref", rows)
    other = _run(tmp_path / "other", rows)

    with pytest.raises(ValueError, match="no output_token_ids logged"):
        compare(ref, other)


@pytest.mark.parametrize(
    ("token", "verdict", "status"),
    [(7, "FAIL: early divergence suggests misplaced KV", 1), (8, "check: late divergence only", 0)],
)
def test_labelled_first_divergence_and_cli_status(tmp_path, token, verdict, status):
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

    report = compare(ref, other)

    assert report["verdict"] == verdict
    assert (report["reference_policy"], report["other_policy"]) == ("baseline_disagg", "decode_inline")
    assert report["per_session"]["trace"] == {
        "first_divergence": {"turn_idx": 0, "token": token, "early": bool(status)},
        "turns_compared": 1,
    }
    assert main([str(ref), str(other)]) == status


def test_trace_id_fallback_and_empty_token_lists(tmp_path):
    ref = _run(tmp_path / "ref", [{"trace_session_id": "trace", "turn_idx": 0, "output_token_ids": []}])
    other = _run(tmp_path / "other", [_request(output_token_ids=[])])

    assert compare(ref, other)["verdict"] == "ok"


def test_saved_policy_labels_are_read_only(tmp_path):
    config = {
        "replay": {"target": "vllm"},
        "proxy": {"policy": "decode_inline"},
        "router": {"policy": "baseline_disagg"},
    }
    assert run_policy(config) == "direct"
    assert run_policy({}) is None

    config["replay"]["target"] = "router"
    run_dir = _run(tmp_path / "legacy", [], config)
    path = run_dir / "config.yaml"
    original = path.read_bytes()

    assert summarize_run(run_dir)["policy"] == "baseline_disagg"
    assert path.read_bytes() == original
