"""Tests for prefetch decision metrics."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from analysis import decision_metrics
from tests.support.runs import proxy_event


def test_live_predictor_scores_use_the_cutoff_logged_at_tool_time() -> None:
    def tool(sid: str, n: int, cutoff: float | None) -> dict[str, Any]:
        return {
            **proxy_event("tool_call", turn_idx=0, truth_new_tokens=n, l_star_0=cutoff, categories=["grep"]),
            "session_id": sid,
        }

    events = [
        tool("tp", 900, 500),
        tool("fp", 10, 500),
        tool("fn", 900, 500),
        tool("tn", 10, 500),
        tool("skip", 900, None),
        {**proxy_event("staging", turn_idx=0, t_send=1.0, t_done=2.0), "session_id": "tp"},
        {**proxy_event("staging", turn_idx=0, t_send=1.0, t_done=2.0), "session_id": "fp"},
        {**proxy_event("request", turn_idx=1, route="Pstaged>D", t_recv=3.0), "session_id": "tp"},
    ]

    live = decision_metrics.predictor_live(events)

    assert live["overall"] == {"tp": 1, "fp": 1, "fn": 1, "tn": 1, "precision": 0.5, "recall": 0.5}
    assert live["per_tool"]["grep"]["tp"] == 1
    assert live["long_reused_ready_fraction"] == 0.5


def test_victim_gaps_compare_overlapping_gaps_with_the_rest_of_the_stream() -> None:
    req = pd.DataFrame(
        [
            {
                "session_id": "victim",
                "turn_idx": 0,
                "t_send": 0.0,
                "t_first_token": 0.1,
                "token_times": [0.1, 0.2, 0.3, 0.6, 0.7, 0.8],
            },
            {"session_id": "app", "turn_idx": 1, "t_send": 0.25, "t_first_token": 0.6, "token_times": [0.35, 0.6]},
        ]
    )

    events = [
        {
            **proxy_event("request", turn_idx=1, route="D", n=4096, phases=[{"role": "decode", "t_send": 0.3}]),
            "session_id": "app",
        }
    ]

    gaps = decision_metrics.victim_gaps(req, events)

    assert gaps["coverage"] == 1.0 and gaps["n_overlap_gaps"] == 1
    assert gaps["mean_overlap_gap_s"] == pytest.approx(0.3)
    assert gaps["ratio"] == pytest.approx(3.0)


def test_staging_summary_reports_unattributed_transfer_as_null() -> None:
    events = [
        proxy_event("staging", final_state="UNUSED", mode="pull", wasted_compute_tokens=5, wasted_transfer_tokens=None),
        proxy_event("staging", final_state="USED", mode="pull", wasted_compute_tokens=0, wasted_transfer_tokens=0),
    ]

    summary = decision_metrics.staging_summary(events)

    assert summary["wasted_compute_tokens"] == 5
    assert summary["wasted_transfer_tokens"] is None and summary["n_transfer_unattributed"] == 1
