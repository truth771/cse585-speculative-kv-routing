"""Protect report inputs and outputs from referring to the same file."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from stat import S_ISDIR


def validate_output_paths(source: Path | None, outputs: Iterable[Path]) -> None:
    """Reject conflicting file paths before a report command writes anything.

    Args:
        source: Trace input, or ``None`` for a trace-free command.
        outputs: Paths the command intends to write.

    Raises:
        ValueError: If paths alias or any file path is also a directory.
        OSError: If a path cannot be resolved or inspected.
    """
    seen: dict[Path, Path] = {}
    existing: dict[tuple[int, int], Path] = {}
    paths = tuple(outputs)
    if source is not None:
        paths = (source, *paths)

    for path in paths:
        try:
            resolved = path.resolve()
        except RuntimeError as exc:
            raise ValueError(f"{path} cannot be resolved") from exc
        if resolved in seen:
            raise ValueError(f"{path} and {seen[resolved]} refer to the same file")
        if any(previous in resolved.parents or resolved in previous.parents for previous in seen):
            raise ValueError(f"{path} conflicts with a directory needed by another file")
        seen[resolved] = path

        try:
            info = resolved.stat()
        except FileNotFoundError:
            continue

        if S_ISDIR(info.st_mode):
            raise ValueError(f"{path} is a directory, not a file")

        identity = (info.st_dev, info.st_ino)
        if identity in existing:
            raise ValueError(f"{path} and {existing[identity]} refer to the same file")
        existing[identity] = path
