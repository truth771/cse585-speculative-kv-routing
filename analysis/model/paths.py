"""Validate output paths and stage files for atomic replacement."""

from __future__ import annotations

from collections.abc import Generator, Iterable
from contextlib import contextmanager
from pathlib import Path
from stat import S_IMODE, S_ISDIR, S_ISREG
from tempfile import TemporaryDirectory
from unicodedata import normalize


def validate_output_paths(sources: Iterable[Path], outputs: Iterable[Path]) -> None:
    """Reject conflicting file paths before a report command writes anything.

    Existing outputs must be regular files. No output may alias an input or
    another output, or occupy a directory needed by either. Resolved path
    names are compared without case or Unicode normalization differences
    even when they do not exist yet, on all filesystems.

    Args:
        sources: Input paths the command must not overwrite.
        outputs: Paths the command intends to write.

    Raises:
        OSError: If a path cannot be resolved or inspected.
        ValueError: If a path is a directory, an output is not regular, paths
            conflict, or a symbolic link loop prevents resolution.
    """
    seen: dict[tuple[str, ...], Path] = {}
    existing: dict[tuple[int, int], Path] = {}
    protected = tuple(sources)

    for index, path in enumerate((*protected, *outputs)):
        output = index >= len(protected)
        try:
            resolved = path.resolve()
        except RuntimeError as exc:
            raise ValueError(f"{path} cannot be resolved") from exc

        parts = tuple(normalize("NFC", normalize("NFD", part).casefold()) for part in resolved.parts)
        if output:
            if parts in seen:
                raise ValueError(f"{path} and {seen[parts]} refer to the same file")
            if any(previous[: len(parts)] == parts or parts[: len(previous)] == previous for previous in seen):
                raise ValueError(f"{path} conflicts with a directory needed by another file")
        seen[parts] = path

        try:
            info = resolved.stat()
        except FileNotFoundError:
            pass
        else:
            if S_ISDIR(info.st_mode):
                raise ValueError(f"{path} is a directory, not a file")

            identity = (info.st_dev, info.st_ino)
            if output and identity in existing:
                raise ValueError(f"{path} and {existing[identity]} refer to the same file")
            existing[identity] = path

        if output:
            _output_mode(path)


def _output_mode(path: Path) -> int | None:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return None
    if not S_ISREG(mode):
        raise ValueError(f"{path} is not a regular file")
    return S_IMODE(mode)


@contextmanager
def stage_outputs(output_dir: Path) -> Generator[Path, None, None]:
    """Provide temporary storage on the destination filesystem.

    Args:
        output_dir: Validated directory for the final files. It need not exist.

    Yields:
        Temporary directory that is removed on exit. The caller publishes
        completed files and creates the final directory when ready.

    Raises:
        OSError: If the temporary directory cannot be created or removed.
    """
    parent = output_dir.resolve()
    while not parent.is_dir():
        parent = parent.parent

    with TemporaryDirectory(dir=parent) as directory:
        yield Path(directory)


def publish_output(staged: Path, destination: Path) -> None:
    """Atomically replace one output with a staged file on the same filesystem.

    Args:
        staged: Fully written temporary file.
        destination: Validated output path in an existing directory.

    Raises:
        OSError: If permissions cannot be preserved or the file cannot be moved.
        ValueError: If the destination exists and is not a regular file.
    """
    mode = _output_mode(destination)
    if mode is not None:
        staged.chmod(mode)

    staged.replace(destination)
