"""Validate output paths and stage files for atomic replacement."""

from __future__ import annotations

from collections.abc import Generator, Iterable
from contextlib import contextmanager
from pathlib import Path
from stat import S_IMODE, S_ISDIR, S_ISREG
from tempfile import TemporaryDirectory
from unicodedata import normalize


def _reject_output_name_conflict(path: Path, parts: tuple[str, ...], seen: dict[tuple[str, ...], Path]) -> None:
    """Reject an output whose normalized path aliases an earlier path.

    Args:
        path: Output path being checked.
        parts: Case-folded, Unicode-normalized path parts.
        seen: Normalized parts already claimed by an input or output.

    Raises:
        ValueError: If this path aliases a file or a parent directory.
    """
    if parts in seen:
        raise ValueError(f"{path} and {seen[parts]} refer to the same file")
    if any(previous[: len(parts)] == parts or parts[: len(previous)] == previous for previous in seen):
        raise ValueError(f"{path} conflicts with a directory needed by another file")


def _record_existing_output(
    path: Path, st_mode: int, st_dev: int, st_ino: int, output: bool, existing: dict[tuple[int, int], Path]
) -> None:
    """Reject directories and aliased existing outputs, then remember the inode.

    Args:
        path: Path that exists on disk.
        st_mode: Stat mode of the resolved path.
        st_dev: Device id of the resolved path.
        st_ino: Inode of the resolved path.
        output: Whether this path is an intended output.
        existing: Inodes already claimed by an earlier path.

    Raises:
        ValueError: If the path is a directory or duplicates an existing output.
    """
    if S_ISDIR(st_mode):
        raise ValueError(f"{path} is a directory, not a file")

    identity = (st_dev, st_ino)
    if output and identity in existing:
        raise ValueError(f"{path} and {existing[identity]} refer to the same file")
    existing[identity] = path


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
            _reject_output_name_conflict(path, parts, seen)
        seen[parts] = path

        try:
            info = resolved.stat()
        except FileNotFoundError:
            pass
        else:
            _record_existing_output(path, info.st_mode, info.st_dev, info.st_ino, output, existing)

        if output:
            _output_mode(path)


def _output_mode(path: Path) -> int | None:
    """Return the permission bits of a regular output file.

    Args:
        path: Path whose lstat is read.

    Returns:
        The output mode, or nothing when it is absent.

    Raises:
        ValueError: The value is not a regular file.
    """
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

    """
    mode = _output_mode(destination)
    if mode is not None:
        staged.chmod(mode)

    staged.replace(destination)
