"""Small helpers: JSONL I/O, stable hashing, file hashes, git info."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import threading
import time
from collections.abc import Generator, Iterable
from pathlib import Path
from types import TracebackType
from typing import Any

from common.config import REPO_ROOT


def now() -> float:
    """Return wall-clock seconds for timestamps shared on the same host.

    The proxy and replayer run on one node, so their timestamps are directly
    comparable.

    Returns:
        Result of now.
    """
    return time.time()


def stable_hash(*parts: Any) -> int:
    """64-bit hash that is stable across processes (unlike ``hash``).

    Args:
        *parts: Positional arguments.

    Returns:
        Result of stable hash.
    """
    h = hashlib.blake2b(digest_size=8)
    for part in parts:
        h.update(repr(part).encode())
        h.update(b"\x1f")
    return int.from_bytes(h.digest(), "big")


def sha256_file(path: str | Path) -> str:
    """Return the hexadecimal SHA-256 digest of a file read in chunks.

    Args:
        path: Path to the file.

    Returns:
        Result of sha256 file.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str | None:
    """Return the commit with a dirty-tree suffix, or None if Git is unavailable.

    Returns:
        Result of git commit.
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

        return out + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def read_jsonl(path: str | Path) -> Generator[dict[str, Any], None, None]:
    """Yield JSONL rows, closing the file when the generator is closed.

    Args:
        path: Path to the file.

    Yields:
        Value yielded by read jsonl.

    Raises:
        ValueError: If the operation fails.
    """
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()

            if not line:
                continue

            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: bad JSON: {e}") from e


def write_json(path: str | Path, data: Any) -> None:
    """Replace a JSON file with indented text and a trailing newline.

    Args:
        path: Path to replace.
        data: Value passed to ``json.dumps``.
    """
    Path(path).write_text(json.dumps(data, indent=2, default=float) + "\n")


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    """Replace the JSONL file and return the number of rows written.

    Args:
        path: Path to the file.
        rows: Table rows.

    Returns:
        Result of write jsonl.
    """
    n = 0
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
            n += 1
    return n


class JsonlWriter:
    """Append-only JSONL log, safe to call from asyncio tasks and threads.

    Open a line-buffered append log, or disable writing when path is None.

    Args:
        path: Path to the file.
    """

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._f = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._f = open(self.path, "a", buffering=1)

    def write(self, row: dict[str, Any]) -> None:
        """Append a serialized row under the writer's thread lock.

        Args:
            row: Table row.
        """
        if self._f is None:
            return
        line = json.dumps(row, separators=(",", ":"), default=str)
        with self._lock:
            self._f.write(line + "\n")

    def close(self) -> None:
        """Close the log and make subsequent writes no-ops."""
        if self._f is not None:
            with self._lock:
                self._f.close()
                self._f = None

    def __enter__(self) -> JsonlWriter:
        """Return the open writer.

        Returns:
            Result of enter.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the log when the caller leaves the block, including on failure.

        Args:
            exc_type: Exc type.
            exc: Error being recorded.
            traceback: Traceback.
        """
        self.close()


_PROM_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)")


def prom_parse(text: str) -> dict[str, float]:
    """Sum each Prometheus metric over its label sets, skipping histogram buckets.

    Args:
        text: Prometheus text-exposition payload.

    Returns:
        Mapping from metric name to summed float value.
    """
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE.match(line)
        if not m:
            continue
        name, value = m.group(1), m.group(3)
        if name.endswith("_bucket") or name.endswith("_created"):
            continue
        try:
            out[name] = out.get(name, 0.0) + float(value)
        except ValueError:
            continue
    return out
