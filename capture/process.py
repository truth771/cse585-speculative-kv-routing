"""Identify Linux processes and recover only subprocesses owned by this run."""

from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

OWNER_ENV = "CSE585_CAPTURE_OWNER"

_PROC = Path("/proc")


def _stat(pid: int) -> list[str]:
    # The comm field can contain both spaces and parentheses.
    """Stat.

    Args:
        pid: Pid.

    Returns:
        The computed result.
    """
    return (_PROC / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()


def process_identity(pid: int) -> dict[str, Any]:
    """Return a PID identity that changes on reuse or reboot.

    Args:
        pid: Pid.

    Returns:
        The computed result.
    """
    return {
        "pid": pid,
        "start_ticks": int(_stat(pid)[19]),
        "boot_id": (_PROC / "sys/kernel/random/boot_id").read_text().strip(),
    }


def signal_process(identity: dict[str, Any], sig: signal.Signals) -> bool:
    """Signal the recorded process if it still exists, without a PID reuse race.

    Args:
        identity: Identity.
        sig: Sig.

    Returns:
        The computed result.

    Raises:
        NotImplementedError: Raised when this operation fails.
    """
    if sys.platform != "linux":
        raise NotImplementedError("capture process control requires Linux")
    pid = identity["pid"]

    try:
        fd = os.pidfd_open(pid)

        try:
            if process_identity(pid) != identity:
                return False

            signal.pidfd_send_signal(fd, sig)
            return True

        finally:
            os.close(fd)

    except (FileNotFoundError, ProcessLookupError):
        return False


def _owned_pids(owner: str) -> list[int]:
    """Owned pids.

    Args:
        owner: Owner.

    Returns:
        The computed result.
    """
    marker = f"{OWNER_ENV}={owner}".encode()
    pids = []
    for path in _PROC.iterdir():
        if not path.name.isdecimal():
            continue

        try:
            if marker in (path / "environ").read_bytes().split(b"\0"):
                pids.append(int(path.name))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue

    return pids


def _signal_owned(pid: int, owner: str, sig: signal.Signals) -> None:
    """Signal owned.

    Args:
        pid: Pid.
        owner: Owner.
        sig: Sig.

    Raises:
        NotImplementedError: Raised when this operation fails.
    """
    if sys.platform != "linux":
        raise NotImplementedError("capture process control requires Linux")

    try:
        fd = os.pidfd_open(pid)

        try:
            # Recheck ownership after opening the stable handle.

            env = (_PROC / str(pid) / "environ").read_bytes().split(b"\0")
            if f"{OWNER_ENV}={owner}".encode() in env:
                signal.pidfd_send_signal(fd, sig)

        finally:
            os.close(fd)

    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass


def reap_owned_processes(owner: str) -> None:
    """Stop subprocesses with the exact persisted owner token.

    Args:
        owner: Owner.

    Raises:
        RuntimeError: Raised when this operation fails.
    """
    for sig, timeout in ((signal.SIGTERM, 15), (signal.SIGKILL, 10)):
        deadline = time.monotonic() + timeout
        signalled = set()
        while pids := _owned_pids(owner):
            for pid in set(pids) - signalled:
                _signal_owned(pid, owner, sig)
                signalled.add(pid)

            if time.monotonic() >= deadline:
                break
            time.sleep(0.25)

        else:
            return

    raise RuntimeError("some subprocesses owned by the interrupted run did not exit")
