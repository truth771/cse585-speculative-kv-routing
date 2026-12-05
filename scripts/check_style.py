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

from scripts import check_layout, check_python, check_writing

_ROOT = Path(__file__).resolve().parents[1]
_EXCLUDED_DIRS = ("proxy/upstream/", "plan/nanoflow/", "plan/tracelab/", "results/")
_EXCLUDED_FILES = {"uv.lock"}
_CONFIG_SUFFIXES = {".sh", ".toml", ".yaml", ".yml"}
_DATA_SUFFIXES = {".json", ".jsonl"}
_PYTHON_TOOLS = {"capture/sandbox/bcp/search", "capture/sandbox/bcp/get_document"}
_CHECKS = ("format", "layout", "writing", "code")


def _files(pathspecs: list[str]) -> Iterator[tuple[str, Path, str]]:
    listing = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *pathspecs],
        cwd=_ROOT,
    )
    for name in sorted(set(os.fsdecode(listing).split("\0")) - {""}):
        if name in _EXCLUDED_FILES or name.startswith(_EXCLUDED_DIRS):
            continue
        path = _ROOT / name
        if not path.is_file() or path.is_symlink():
            continue
        if path.suffix == ".py" or name in _PYTHON_TOOLS:
            yield name, path, "python"
        elif path.suffix == ".md":
            yield name, path, "markdown"
        elif path.suffix in _CONFIG_SUFFIXES or path.name in {"Dockerfile", "constraints.txt", "versions.lock"}:
            yield name, path, "config"
        elif path.suffix in _DATA_SUFFIXES or path.name in {".gitignore", ".python-version"}:
            yield name, path, "data"


def _ruff(python_paths: list[str], python_tools: list[str]) -> int:
    status = 0
    for args in (["check"], ["format", "--check"]):
        command = [sys.executable, "-m", "ruff", *args]
        if python_paths:
            status |= subprocess.run([*command, "--", *python_paths], cwd=_ROOT, check=False).returncode
        for name in python_tools:
            source = (_ROOT / name).read_bytes()
            status |= subprocess.run(
                [*command, "--stdin-filename", name, "-"], input=source, cwd=_ROOT, check=False
            ).returncode
    return status


def _findings(source: str, name: str, kind: str, checks: set[str]) -> Iterator[check_layout.Finding]:
    if "format" in checks and kind != "python":
        yield from check_layout.whitespace(source, markdown=kind == "markdown")

    if kind == "python" and checks & {"layout", "writing", "code"}:
        try:
            tree = ast.parse(source)
        except SyntaxError as error:
            if "format" not in checks:
                yield error.lineno or 1, "PY001", error.msg
            return
        if "layout" in checks:
            yield from check_layout.python_layout(source, tree)
            yield from check_layout.python_test_placement(tree, name)
        if "writing" in checks:
            yield from check_writing.python_writing(source, tree)
        if "code" in checks:
            yield from check_python.public_annotations(tree)
            yield from check_python.local_paths(tree)
    elif kind == "config":
        if "layout" in checks:
            yield from check_layout.text_layout(source)
        if "writing" in checks:
            yield from check_writing.hash_comment_writing(source)
    elif kind == "markdown" and "writing" in checks:
        yield from check_writing.markdown_writing(source)


def main(argv: list[str] | None = None) -> int:
    """Run the selected checks and fail if any report a finding."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", metavar="PATH", help="Repository-relative paths or Git pathspecs.")
    parser.add_argument("--only", action="append", choices=_CHECKS, help="Run one pass. Repeat to select several.")
    args = parser.parse_args(argv)
    checks = set(args.only or _CHECKS)
    files = list(_files(args.paths))
    if not files:
        parser.error("no maintained files match the selected paths")

    count = 0
    for name, path, kind in files:
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            print(f"{name}:1: IO001 {error}")
            count += 1
            continue
        for line, rule, message in sorted(_findings(source, name, kind, checks)):
            print(f"{name}:{line}: {rule} {message}")
            count += 1

    print(f"Scanned {len(files)} maintained files. {count} custom findings.", flush=True)
    if "format" in checks:
        python_paths = [name for name, _, kind in files if kind == "python" and name not in _PYTHON_TOOLS]
        python_tools = [name for name, _, kind in files if kind == "python" and name in _PYTHON_TOOLS]
        if _ruff(python_paths, python_tools):
            return 1
    return int(count > 0)


if __name__ == "__main__":
    sys.exit(main())
