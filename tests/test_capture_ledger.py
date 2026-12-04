"""Test durable attempt allocation and resume without a capture host."""

from __future__ import annotations

from pathlib import Path

import pytest

from capture.ledger import Ledger
from common.util import read_jsonl


def test_resume_closes_torn_attempt_and_preserves_closed_attempt(tmp_path: Path) -> None:
    with Ledger(tmp_path) as ledger:
        closed = ledger.start("swebench-verified", "done", "smoke")
        assert closed is not None
        ledger.end(closed, "submitted")
        ledger.start("swebench-verified", "open", "smoke")
        with ledger.path.open("ab") as output:
            output.write(b'{"event":"en')

    with Ledger(tmp_path, resume=True) as ledger:
        assert ledger.start("swebench-verified", "done", "smoke") is None
        retry = ledger.start("swebench-verified", "open", "smoke")
        assert retry is not None
        assert retry["attempt_id"] == "a1"
        ledger.end(retry, "step_limit")

    assert [row["termination"] for row in read_jsonl(ledger.path) if row["event"] == "end"] == [
        "submitted",
        "interrupted",
        "step_limit",
    ]


def test_infrastructure_retry_budget_is_three_attempts(tmp_path: Path) -> None:
    with Ledger(tmp_path) as ledger:
        for i in range(3):
            attempt = ledger.start("browsecomp-plus", "task", "pilot")
            assert attempt is not None
            assert attempt["attempt_id"] == f"a{i}"
            ledger.end(attempt, "infra_failed")
        assert ledger.start("browsecomp-plus", "task", "pilot") is None


def test_second_runner_cannot_acquire_run_lock(tmp_path: Path) -> None:
    with Ledger(tmp_path):
        with pytest.raises(BlockingIOError), Ledger(tmp_path, resume=True):
            pytest.fail("acquired the run lock twice")


def test_rejected_resume_does_not_recover_open_attempt(tmp_path: Path) -> None:
    with Ledger(tmp_path) as ledger:
        attempt = ledger.start("swebench-verified", "task", "pilot")
        assert attempt is not None
        result = ledger.attempt_path(attempt) / "result.json"
        original = ledger.path.read_bytes()

    def reject() -> None:
        raise ValueError("manifest mismatch")

    with pytest.raises(ValueError, match="manifest mismatch"), Ledger(tmp_path, resume=True, verify_resume=reject):
        pytest.fail("accepted incompatible resume")

    assert ledger.path.read_bytes() == original
    assert not result.exists()


def test_resume_after_runner_is_killed(tmp_path: Path) -> None:
    import signal
    import subprocess
    import sys

    child = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import os
import signal
import sys
from pathlib import Path

from capture.ledger import Ledger

with Ledger(Path(sys.argv[1])) as ledger:
    ledger.start("browsecomp-plus", "task", "smoke")
    os.kill(os.getpid(), signal.SIGKILL)
""",
            str(tmp_path),
        ],
        check=False,
    )
    assert child.returncode == -signal.SIGKILL
    with Ledger(tmp_path, resume=True) as ledger:
        retry = ledger.start("browsecomp-plus", "task", "smoke")
        assert retry is not None
        assert retry["attempt_id"] == "a1"
        assert ledger.histories("browsecomp-plus")[0][0]["termination"] == "interrupted"
        ledger.end(retry, "submitted")
