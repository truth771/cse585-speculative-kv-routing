"""Verify that only accepted replay plans contribute to capture coverage."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from capture.coverage import report as coverage_report
from capture.ledger import Ledger
from replayer.session import SessionPlan, TurnPlan
from traces.schema import Observation, Session, Turn, write_sessions


def test_unexpected_truncation_cannot_contribute_to_coverage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("minisweagent")
    from capture import validate as validator

    benchmark = "swebench-verified"
    ids = {task: f"linux-4090:{benchmark}:{task}:a0" for task in ("accepted", "truncated")}

    sessions = [
        Session(
            session_id=session_id,
            source=benchmark,
            tokenizer="synthetic",
            initial_len_tokens=1,
            final_len_tokens=1,
            turns=[
                Turn(
                    turn_idx=idx,
                    assistant_len_tokens=1,
                    observations=[
                        Observation(name="ls", output_len_tokens=2048, latency_s=0.1, latency_source="recorded")
                    ],
                    wait_s=0.1,
                )
                for idx in range(3)
            ],
            meta={
                "termination": "step_limit",
                "n_format_error_turns": 0,
                "n_length_finishes": 0,
                "context_drift": {"total": 0},
            },
        )
        for session_id in ids.values()
    ]

    turn = TurnPlan(0, 1, [], [], [], 0.1, "recorded", None)
    plans = [
        SessionPlan(
            s.session_id,
            s.session_id,
            s.source,
            [1],
            [turn] * 3,
            1,
            3,
            s.session_id == ids["truncated"],
            10,
            meta=s.meta,
        )
        for s in sessions
    ]
    write_sessions(tmp_path / "converted" / f"{benchmark}.jsonl", sessions)

    def raw(path: Path) -> SimpleNamespace:
        return SimpleNamespace(
            result={"termination": "step_limit"},
            start={
                "host_label": "linux-4090",
                "benchmark": benchmark,
                "task_id": path.parent.name,
                "attempt_id": path.name,
                "stage": "pilot",
            },
            sandbox=[{"inspect": {}, "image_env": []}],
        )

    monkeypatch.setattr(validator.RawAttempt, "read", raw)
    for check in ("assert_isolated", "_trajectory", "_requests", "_continuity"):
        monkeypatch.setattr(validator, check, lambda *_: None)
    monkeypatch.setattr(validator, "build_plans", lambda _: (plans, {"dropped": {}}))

    with Ledger(tmp_path) as ledger:
        for task in ids:
            ledger.end(ledger.start(benchmark, task, "pilot"), "step_limit")
        converter = SimpleNamespace(tokenizer_name="synthetic", manifest={})
        acceptance, accepted_plans = validator.validate(tmp_path, benchmark, ledger, {}, converter, {})

    assert acceptance["accepted_session_ids"] == [ids["accepted"]]
    assert acceptance["n_invalid"] == 1

    coverage = coverage_report(tmp_path, benchmark, accepted_plans)
    assert coverage["replayable_sessions"] == 1
    assert coverage["long_outputs"] == 3
