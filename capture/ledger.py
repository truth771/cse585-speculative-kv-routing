"""Persist attempt state and serialize ownership of each capture run.

The runner opens the ledger to acquire exclusive ownership of the run
directory. An attempt starts with a durable allocation and closes with an
end row after its result is written. On resume, the ledger replays complete
rows, discards a torn final write, and closes open attempts as interrupted.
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

_OUTCOMES = {"submitted", "step_limit", "format_errors", "context_exhausted", "infra_failed", "interrupted"}


def write_json(path: Path, value: Any) -> None:
    """Atomically replace a JSON artifact with a flushed complete value.

    Args:
        path: Destination owned by the caller, which must serialize writers.
        value: JSON-serializable artifact contents.
    """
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

    Prepare a ledger without acquiring the run lock yet.

    Args:
        root: Directory for this run's artifacts.
        resume: Recover an existing journal on context entry.
        verify_resume: Optional check called under the lock before recovery. If it raises, no attempt
            records are changed.

    Attributes:
        root: Run directory containing the ledger and attempt artifacts.
        path: Append-only journal under the run directory.
        resume: Whether entry may recover attempts from an existing run.
    """

    def __init__(self, root: Path, *, resume: bool = False, verify_resume: Callable[[], None] | None = None) -> None:
        self.root = root

        self.path = root / "ledger.jsonl"
        self.resume = resume

        self._verify_resume = verify_resume

        self._guard = Lock()

        self._attempts: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

        self._append_failed = False

    def __enter__(self) -> Ledger:
        """Lock the run directory and recover open attempts on resume.

        Returns:
            The ledger with the run lock held.

        Raises:
            BaseException: Raised when this operation fails.
            ValueError: If a journal already exists without resume enabled, or resume validation rejects it.
        """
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
        """Release ownership of the run directory.

        Args:
            exc_type: Exc type.
            exc: Exc.
            traceback: Traceback.
        """
        self._lock.close()

    def _append(self, row: dict[str, Any]) -> None:
        """Append.

        Args:
            row: Row.

        Raises:
            OSError: Raised when this operation fails.
        """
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
        """Validate transition.

        Args:
            row: Row.

        Raises:
            ValueError: Raised when this operation fails.
        """
        history = self._attempts.get((row["benchmark"], row["task_id"]), [])
        if row["event"] == "start":
            if row["attempt_id"] != f"a{len(history)}" or (history and "termination" not in history[-1]):
                raise ValueError("invalid attempt start order")
        elif row["event"] == "end":
            if "termination" not in row:
                raise ValueError("attempt end missing termination")

            if not history or history[-1]["attempt_id"] != row["attempt_id"] or "termination" in history[-1]:
                raise ValueError("attempt end without a unique open start")

        else:
            raise ValueError(f"unknown ledger event {row['event']!r}")

    def _apply(self, row: dict[str, Any]) -> None:
        """Apply.

        Args:
            row: Row.
        """
        history = self._attempts[row["benchmark"], row["task_id"]]
        if row["event"] == "start":
            history.append(row)
        else:
            history[-1] = history[-1] | {k: v for k, v in row.items() if k != "event"}

    def _recover(self) -> None:
        """Recover.

        Raises:
            ValueError: Raised when this operation fails.
        """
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
                path = self.attempt_path(attempt) / "result.json"

                try:
                    # The attempt may have committed its result just before the runner died.

                    termination = json.loads(path.read_text())["termination"]

                except FileNotFoundError:
                    termination = "interrupted"

                    write_json(path, {"termination": termination})

                if termination not in _OUTCOMES:
                    raise ValueError(f"{path}: invalid attempt termination {termination!r}")
                self.end(attempt, termination)

    def attempt_path(self, attempt: dict[str, Any]) -> Path:
        """Return the artifact directory for a numbered attempt.

        Args:
            attempt: Record allocated by this ledger.

        Returns:
            Path to the attempt's artifacts, whether or not they exist yet.
        """
        return self.root / "attempts" / attempt["benchmark"] / attempt["task_id"] / attempt["attempt_id"]

    def start(self, benchmark: str, task_id: str, stage: str) -> dict[str, Any] | None:
        """Allocate and persist an attempt, unless the task cannot start again.

        An open attempt, a terminal agent outcome, or three infrastructure
        failures prevent another start. Interrupted attempts do not consume
        the retry budget.

        Args:
            benchmark: Benchmark owning the frozen task.
            task_id: Validated identifier from the frozen task list.
            stage: Capture stage that is starting this attempt.

        Returns:
            A copy of the durable start record, or None if no attempt may start.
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
        """Close an attempt after its result file has been written.

        Args:
            attempt: Record for the currently open attempt.
            termination: Outcome already recorded in the attempt's result.
        """
        with self._guard:
            self._append(attempt | {"event": "end", "termination": termination})

    def histories(self, benchmark: str) -> list[list[dict[str, Any]]]:
        """Return a snapshot of each task's attempt records for a benchmark.

        Args:
            benchmark: Benchmark whose task histories to include.

        Returns:
            A copy of each task history, in attempt order within each task.
        """
        with self._guard:
            return [
                [attempt.copy() for attempt in history]
                for (name, _), history in self._attempts.items()
                if name == benchmark
            ]
