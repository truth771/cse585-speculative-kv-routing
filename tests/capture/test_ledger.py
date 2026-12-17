"""Test durable attempt allocation and resume without a capture host."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from capture.artifact import verify_resume
from capture.ledger import Ledger, write_json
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


def test_invalid_end_does_not_change_journal(tmp_path: Path) -> None:
    with Ledger(tmp_path) as ledger:
        attempt = ledger.start("swebench-verified", "task", "smoke")
        assert attempt is not None
        original = ledger.path.read_bytes()
        snapshot = ledger.histories("swebench-verified")[0][0]

        for invalid in (attempt, snapshot):
            invalid["attempt_id"] = "a1"
            with pytest.raises(ValueError, match="without a unique open start"):
                ledger.end(invalid, "submitted")
            assert ledger.path.read_bytes() == original

        attempt = ledger.histories("swebench-verified")[0][0]
        ledger.end(attempt, "submitted")
        original = ledger.path.read_bytes()
        with pytest.raises(ValueError, match="without a unique open start"):
            ledger.end(attempt, "infra_failed")
        assert ledger.path.read_bytes() == original

    with Ledger(tmp_path, resume=True) as ledger:
        assert ledger.start("swebench-verified", "task", "smoke") is None
        assert [row.get("termination") for row in read_jsonl(ledger.path)] == [None, "submitted"]


def test_resume_rejects_complete_end_without_termination(tmp_path: Path) -> None:
    with Ledger(tmp_path) as ledger:
        attempt = ledger.start("swebench-verified", "task", "smoke")
        assert attempt is not None
        result = ledger.attempt_path(attempt) / "result.json"
        with ledger.path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(attempt | {"event": "end"}) + "\n")
        original = ledger.path.read_bytes()

    with pytest.raises(ValueError, match="attempt end missing termination"), Ledger(tmp_path, resume=True):
        pytest.fail("accepted malformed end row")

    assert ledger.path.read_bytes() == original
    assert not result.exists()


def test_resume_preserves_result_committed_before_ledger_end(tmp_path: Path) -> None:
    with Ledger(tmp_path) as ledger:
        attempt = ledger.start("swebench-verified", "done", "smoke")
        assert attempt is not None
        path = ledger.attempt_path(attempt) / "result.json"
        write_json(path, {"termination": "submitted", "submission": "preserve this"})
        original = path.read_bytes()

    with Ledger(tmp_path, resume=True) as ledger:
        assert ledger.start("swebench-verified", "done", "smoke") is None
        assert ledger.histories("swebench-verified")[0][0]["termination"] == "submitted"
        assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("failure", "message", "recovered"),
    [
        ("short", "short ledger write", "interrupted"),
        ("write", "injected write failure", "interrupted"),
        ("fsync", "injected fsync failure", "infra_failed"),
    ],
)
def test_failed_append_blocks_further_writes_until_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, message: str, recovered: str
) -> None:
    write = os.write

    def partial_write(fd: int, payload: bytes) -> int:
        count = write(fd, payload[:-1])
        if failure == "write":
            raise OSError("injected write failure")
        return count

    def fail_fsync(_fd: int) -> None:
        raise OSError("injected fsync failure")

    with Ledger(tmp_path) as ledger:
        attempt = ledger.start("swebench-verified", "task", "smoke")
        assert attempt is not None
        with monkeypatch.context() as patch:
            if failure == "fsync":
                patch.setattr(os, "fsync", fail_fsync)
            else:
                patch.setattr(os, "write", partial_write)

            with pytest.raises(OSError, match=message):
                ledger.end(attempt, "infra_failed")

        original = ledger.path.read_bytes()
        with pytest.raises(OSError, match="reopen with --resume"):
            ledger.start("swebench-verified", "another-task", "smoke")
        with pytest.raises(OSError, match="reopen with --resume"):
            ledger.end(attempt, "infra_failed")
        assert ledger.path.read_bytes() == original
        assert "termination" not in ledger.histories("swebench-verified")[0][0]

    with Ledger(tmp_path, resume=True) as ledger:
        retry = ledger.start("swebench-verified", "task", "smoke")
        assert retry is not None
        assert retry["attempt_id"] == "a1"
        ledger.end(retry, "submitted")

    assert [(row["attempt_id"], row.get("termination")) for row in read_jsonl(ledger.path)] == [
        ("a0", None),
        ("a0", recovered),
        ("a1", None),
        ("a1", "submitted"),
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
    write_json(tmp_path / "manifest.json", {"code_sha256": "original"})
    with Ledger(tmp_path) as ledger:
        attempt = ledger.start("swebench-verified", "task", "pilot")
        assert attempt is not None
        result = ledger.attempt_path(attempt) / "result.json"
        original = ledger.path.read_bytes()

    def check_manifest() -> None:
        verify_resume(tmp_path, {"code_sha256": "changed"})

    _context = pytest.raises(ValueError, match="source or images changed")

    _context_2 = Ledger(tmp_path, resume=True, verify_resume=check_manifest)

    with _context, _context_2:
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
