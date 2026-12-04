"""Persist attempt state and serialize ownership of each capture run.

An attempt ID is allocated before any attempt work starts. Only a complete,
fsynced end record closes it. On resume, a torn final write is removed before
open attempts are closed as interrupted.
"""

from __future__ import annotations

import fcntl
import json
import os
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from threading import Lock
from types import TracebackType
from typing import Any


def write_json(path: Path, value: Any) -> None:
    """Atomically replace a JSON artifact with a flushed complete value."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        json.dump(value, out, indent=2, ensure_ascii=False, sort_keys=True)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)


class Ledger:
    """Own a run directory while its advisory lock is held.

    Starts and ends are serialized within the process. The ledger owns
    attempt numbering and the retry budget for infrastructure failures.

    Attributes:
        root: Run directory containing the ledger and attempt artifacts.
        path: Append-only journal under the run directory.
        resume: Whether entry may recover attempts from an existing run.
    """

    def __init__(self, root: Path, *, resume: bool = False, verify_resume: Callable[[], None] | None = None) -> None:
        """Prepare a ledger without acquiring the run lock yet.

        Args:
            root: Directory for this run's artifacts.
            resume: Recover an existing journal on context entry.
            verify_resume: Optional check called under the lock before recovery.
                If it raises, no attempt records are changed.
        """
        self.root = root
        self.path = root / "ledger.jsonl"
        self.resume = resume
        self._verify_resume = verify_resume
        self._guard = Lock()
        self._attempts: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self._append_failed = False

    def __enter__(self) -> Ledger:
        """Lock the run directory and recover open attempts on resume."""
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = (self.root / "run.lock").open("a")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.resume:
                if self._verify_resume is not None:
                    self._verify_resume()
                self._recover()
            elif self.path.exists():
                raise ValueError(f"{self.path} already exists; use --resume")
        except BaseException:
            self._lock.close()
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release ownership of the run directory."""
        self._lock.close()

    def _append(self, row: dict[str, Any]) -> None:
        if self._append_failed:
            raise OSError("ledger state is uncertain after an append failure; reopen with --resume")

        self._validate_transition(row)
        payload = (json.dumps(row, separators=(",", ":")) + "\n").encode()
        fd = os.open(self.path, os.O_APPEND | os.O_WRONLY | os.O_CREAT, 0o600)
        try:
            # A failed write or sync can leave bytes that only replay can reconcile.
            self._append_failed = True
            if os.write(fd, payload) != len(payload):
                raise OSError("short ledger write")
            os.fsync(fd)
        finally:
            os.close(fd)
        self._apply(row)
        self._append_failed = False

    def _validate_transition(self, row: dict[str, Any]) -> None:
        history = self._attempts.get((row["benchmark"], row["task_id"]), [])
        if row["event"] == "start":
            if row["attempt_id"] != f"a{len(history)}" or (history and "termination" not in history[-1]):
                raise ValueError("invalid attempt start order")
        elif row["event"] == "end":
            if not history or history[-1]["attempt_id"] != row["attempt_id"] or "termination" in history[-1]:
                raise ValueError("attempt end without a unique open start")
        else:
            raise ValueError(f"unknown ledger event {row['event']!r}")

    def _apply(self, row: dict[str, Any]) -> None:
        history = self._attempts[row["benchmark"], row["task_id"]]
        if row["event"] == "start":
            history.append(row)
        else:
            history[-1] = history[-1] | {k: v for k, v in row.items() if k != "event"}

    def _recover(self) -> None:
        self._attempts.clear()
        if self.path.exists():
            with self.path.open("r+b") as stream:
                while line := stream.readline():
                    if not line.endswith(b"\n"):
                        stream.truncate(stream.tell() - len(line))
                        break
                    row = json.loads(line)
                    self._validate_transition(row)
                    self._apply(row)
                # Complete rows can survive an append whose original sync failed.
                os.fsync(stream.fileno())
        self._append_failed = False

        for history in self._attempts.values():
            attempt = history[-1]
            if "termination" not in attempt:
                write_json(self.attempt_path(attempt) / "result.json", {"termination": "interrupted"})
                self.end(attempt, "interrupted")

    def attempt_path(self, attempt: dict[str, Any]) -> Path:
        """Return the artifact directory for a numbered attempt."""
        return self.root / "attempts" / attempt["benchmark"] / attempt["task_id"] / attempt["attempt_id"]

    def start(self, benchmark: str, task_id: str, stage: str) -> dict[str, Any] | None:
        """Allocate and persist an attempt, unless the task cannot start again.

        An open attempt, a terminal agent outcome, or three infrastructure
        failures prevent another start. Interrupted attempts do not consume
        the retry budget.
        """
        with self._guard:
            history = self._attempts.get((benchmark, task_id), [])
            reasons = [attempt.get("termination") for attempt in history]
            if (
                any(reason not in {"interrupted", "infra_failed"} for reason in reasons)
                or reasons.count("infra_failed") >= 3
            ):
                return None

            row = {
                "event": "start",
                "benchmark": benchmark,
                "task_id": task_id,
                "stage": stage,
                "attempt_id": f"a{len(history)}",
            }
            self._append(row)
            return row.copy()

    def end(self, attempt: dict[str, Any], termination: str) -> None:
        """Close an attempt after its result file has been written."""
        with self._guard:
            self._append(attempt | {"event": "end", "termination": termination})

    def histories(self, benchmark: str) -> list[list[dict[str, Any]]]:
        """Return a snapshot of each task's attempt records for a benchmark."""
        with self._guard:
            return [
                [attempt.copy() for attempt in history]
                for (name, _), history in self._attempts.items()
                if name == benchmark
            ]
