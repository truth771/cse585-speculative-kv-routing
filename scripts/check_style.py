"""Check formatting, layout, and writing in Git-managed repository files.

Run ``uv run --locked python -m scripts.check_style [PATH ...]``.
"""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

from scripts import check_density, check_layout, check_python, check_writing

_ROOT = Path(__file__).resolve().parents[1]
_EXCLUDED_DIRS = ("proxy/upstream/", "plan/nanoflow/", "plan/tracelab/", "results/")
_EXCLUDED_FILES = {"uv.lock"}
_CONFIG_SUFFIXES = {".sh", ".toml", ".yaml", ".yml"}
_DATA_SUFFIXES = {".json", ".jsonl"}
_PYTHON_TOOLS = {"capture/sandbox/bcp/search", "capture/sandbox/bcp/get_document"}
_CHECKS = ("format", "layout", "writing", "code")


def _kind(name: str) -> str | None:
    """Classify one repository-relative path.

    Args:
        name: Path relative to the repository root.

    Returns:
        ``python``, ``markdown``, ``config``, ``data``, or None when the file is not maintained.
    """
    path = _ROOT / name
    if name in _EXCLUDED_FILES or name.startswith(_EXCLUDED_DIRS) or not path.is_file() or path.is_symlink():
        return None

    if path.suffix == ".py" or name in _PYTHON_TOOLS:
        return "python"
    if path.suffix == ".md":
        return "markdown"

    if path.suffix in _CONFIG_SUFFIXES or path.name in {"Dockerfile", "constraints.txt", "versions.lock"}:
        return "config"
    if path.suffix in _DATA_SUFFIXES or path.name in {".gitignore", ".python-version"}:
        return "data"
    return None


def _files(pathspecs: list[str]) -> Iterator[tuple[str, Path, str]]:
    """Yield maintained files selected by the Git pathspecs.

    Args:
        pathspecs: Repository-relative paths. An empty list selects every maintained file.

    Yields:
        The repository-relative name, absolute path, and kind (``python``, ``markdown``, ``config``, or ``data``).
    """
    listing = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *pathspecs],
        cwd=_ROOT,
    )
    names = sorted(set(os.fsdecode(listing).split("\0")) - {""})

    for name in names:
        kind = _kind(name)
        if kind is not None:
            yield name, _ROOT / name, kind


def _ruff_once(command: list[str], python_paths: list[str], python_tools: list[str]) -> int:
    """Run one Ruff command on files and extensionless tools.

    Args:
        command: Ruff invocation without the file arguments.
        python_paths: Repository-relative Python files passed to Ruff.
        python_tools: Extensionless Python tools checked through Ruff's stdin.

    Returns:
        A non-zero status when Ruff reports a finding.
    """
    status = 0
    if python_paths:
        status |= subprocess.run([*command, "--", *python_paths], cwd=_ROOT, check=False).returncode

    for name in python_tools:
        source = (_ROOT / name).read_bytes()
        result = subprocess.run([*command, "--stdin-filename", name, "-"], input=source, cwd=_ROOT, check=False)
        status |= result.returncode
    return status


def _ruff(python_paths: list[str], python_tools: list[str]) -> int:
    """Run Ruff lint and format checks.

    Args:
        python_paths: Repository-relative Python files passed to Ruff.
        python_tools: Extensionless Python tools checked through Ruff's stdin.

    Returns:
        A non-zero status when either Ruff command reports a finding.
    """
    status = 0
    for args in (["check"], ["format", "--check"]):
        command = [sys.executable, "-m", "ruff", *args]
        status |= _ruff_once(command, python_paths, python_tools)
    return status


def _density(path: Path) -> Iterator[check_layout.Finding]:
    """Report blocks that exceed the line or character limit.

    Args:
        path: Python file to split into blocks.

    Yields:
        ``LAY004`` findings for blocks over 8 lines or 400 non-whitespace characters.
    """
    for block in check_density.code_blocks(path):
        if block.is_dense(check_density.DEFAULT_MAX_LINES, check_density.DEFAULT_MAX_CHARS):
            message = f"{block.lines} lines, {block.chars} characters without a blank line"
            yield block.start, "LAY004", message


def _python_findings(source: str, path: Path, name: str, checks: set[str]) -> Iterator[check_layout.Finding]:
    """Collect layout, writing, and annotation findings for one Python file.

    Args:
        source: File text.
        path: Absolute path, used by the density check.
        name: Repository-relative path.
        checks: Selected pass names.

    Yields:
        Line number, rule id, and message for each finding.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        if "format" not in checks:
            yield error.lineno or 1, "PY001", error.msg
        return

    if "layout" in checks:
        yield from check_layout.python_layout(source, tree)
        yield from check_layout.python_test_placement(tree, name)
        yield from _density(path)

    if "writing" in checks:
        yield from check_writing.python_writing(source, tree)

    if "code" in checks:
        yield from check_python.public_annotations(tree)
        yield from check_python.local_paths(tree)


def _findings(source: str, path: Path, name: str, kind: str, checks: set[str]) -> Iterator[check_layout.Finding]:
    """Collect custom findings for one maintained file.

    Args:
        source: File text.
        path: Absolute path, used by the density check.
        name: Repository-relative path.
        kind: One of ``python``, ``markdown``, ``config``, or ``data``.
        checks: Selected pass names.

    Yields:
        Line number, rule id, and message for each finding.
    """
    if "format" in checks and kind != "python":
        yield from check_layout.whitespace(source, markdown=kind == "markdown")

    if kind == "python" and checks & {"layout", "writing", "code"}:
        yield from _python_findings(source, path, name, checks)
        return

    if kind == "config" and "layout" in checks:
        yield from check_layout.text_layout(source)
    if kind == "config" and "writing" in checks:
        yield from check_writing.hash_comment_writing(source)
    if kind == "markdown" and "writing" in checks:
        yield from check_writing.markdown_writing(source)


def _report(path: Path, name: str, kind: str, checks: set[str]) -> int:
    """Print findings for one file.

    Args:
        path: Absolute path.
        name: Repository-relative path.
        kind: File kind.
        checks: Selected pass names.

    Returns:
        The number of findings printed. An unreadable file counts as one finding.
    """
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        print(f"{name}:1: IO001 {error}")
        return 1

    count = 0
    for line, rule, message in sorted(_findings(source, path, name, kind, checks)):
        print(f"{name}:{line}: {rule} {message}")
        count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    """Run the selected checks and fail if any report a finding.

    Args:
        argv: Arguments to parse, or None to read the process command line.

    Returns:
        1 when a check reports a finding, otherwise 0.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", metavar="PATH", help="Repository-relative paths or Git pathspecs.")
    parser.add_argument("--only", action="append", choices=_CHECKS, help="Run one pass. Repeat to select several.")
    args = parser.parse_args(argv)

    checks = set(args.only or _CHECKS)
    files = list(_files(args.paths))
    if not files:
        parser.error("no maintained files match the selected paths")

    count = sum(_report(path, name, kind, checks) for name, path, kind in files)
    print(f"Scanned {len(files)} maintained files. {count} custom findings.", flush=True)
    if "format" in checks:
        python_paths = [name for name, _, kind in files if kind == "python" and name not in _PYTHON_TOOLS]
        python_tools = [name for name, _, kind in files if kind == "python" and name in _PYTHON_TOOLS]
        if _ruff(python_paths, python_tools):
            return 1
    return int(count > 0)


if __name__ == "__main__":
    sys.exit(main())
