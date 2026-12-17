from __future__ import annotations

from proxy.records import validate_row


def test_decision_log_rows_validate_against_the_schema() -> None:
    row = {"event": "load", "t": 1.0, "run_id": "r", "policy": "reactive", "session_id": None, "b": 2, "p_inflight": 0}

    assert validate_row(row) == []
    assert validate_row({**row, "extra": 1}) == ["load: unexpected ['extra']"]

    assert (
        "not a StageState"
        in validate_row(
            {
                **row,
                "event": "staging",
                **{k: None for k in ("staging_id", "turn_idx", "mode", "t_decide")},
                "t_send": None,
                "t_done": None,
                "status": None,
                "final_state": "BOGUS",
                "http_status": None,
                "error": None,
                "prompt_tokens": None,
                "cached_tokens": None,
                "handle_consumed": False,
                "p_lease_unused": False,
                "wasted_compute_tokens": 0,
                "wasted_transfer_tokens": 0,
                "b": None,
                "p_inflight": None,
            }
        )[-1]
    )
