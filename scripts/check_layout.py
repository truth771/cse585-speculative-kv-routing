"""Find dense blocks and whitespace problems in maintained source files."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from itertools import groupby

Finding = tuple[int, str, str]
MAX_ADJACENT_STATEMENTS = 7
MAX_TEXT_BLOCK_LINES = 30


def python_layout(source: str, tree: ast.Module) -> Iterator[Finding]:
    """Flag adjacent Python statements that may benefit from a blank line.

    Args:
        source: Python source whose blank lines separate statement runs.
        tree: Parsed module used to walk each statement body.

    Yields:
        LAY001 findings for runs longer than the adjacent-statement limit.
    """
    lines = source.splitlines()
    for node in ast.walk(tree):
        for _, body in ast.iter_fields(node):
            if not isinstance(body, list) or not body or not isinstance(body[0], ast.stmt):
                continue

            run: list[ast.stmt] = []
            for statement in body:
                if isinstance(statement, (ast.Import, ast.ImportFrom)) or (
                    isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
                ):
                    yield from _statement_block(run)
                    run = []
                    continue

                if run and any(
                    not line.strip() for line in lines[run[-1].end_lineno or run[-1].lineno : statement.lineno - 1]
                ):
                    yield from _statement_block(run)
                    run = []
                run.append(statement)

            yield from _statement_block(run)


def python_test_placement(tree: ast.Module, name: str) -> Iterator[Finding]:
    """Locate module-level test functions declared outside the test directory.

    Args:
        tree: Parsed module whose top-level functions are scanned.
        name: Repo-relative path used to skip files already under tests/.

    Yields:
        LAY003 findings for module-level functions whose names start with test_.
    """
    if name.startswith("tests/"):
        return
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            yield node.lineno, "LAY003", "Keep test functions under tests/."


def _statement_block(run: list[ast.stmt]) -> Iterator[Finding]:
    """Report one run of adjacent statements when it exceeds the limit.

    Args:
        run: Consecutive statements with no blank line between them.

    Yields:
        A LAY001 finding at the first statement when the run is too long.
    """
    if len(run) > MAX_ADJACENT_STATEMENTS:
        yield (
            run[0].lineno,
            "LAY001",
            (f"{len(run)} adjacent statements in one block. Group related steps with blank lines."),
        )


def text_layout(source: str) -> Iterator[Finding]:
    """Flag long uninterrupted runs in configuration and shell text.

    Args:
        source: Configuration or shell text split into lines.

    Yields:
        LAY002 findings for nonempty runs longer than the text-block limit.
    """
    for nonempty, group in groupby(enumerate(source.splitlines(), 1), key=lambda row: bool(row[1].strip())):
        if not nonempty:
            continue

        lines = list(group)

        if len(lines) > MAX_TEXT_BLOCK_LINES:
            yield (
                lines[0][0],
                "LAY002",
                (f"{len(lines)} lines without a blank line. Review where the block changes topic."),
            )


def whitespace(source: str, *, markdown: bool) -> Iterator[Finding]:
    """Check for stray trailing whitespace and a terminal newline.

    Args:
        source: File text to scan line by line.
        markdown: When true, allow the two trailing spaces Markdown uses for a break.

    Yields:
        FMT001 for trailing whitespace and FMT002 when the file omits a final newline.
    """
    for number, line in enumerate(source.splitlines(), 1):
        clean = line.rstrip(" \t")
        if clean != line and (not markdown or not clean or line != clean + "  "):
            yield number, "FMT001", "Remove trailing whitespace."
    if source and not source.endswith("\n"):
        yield len(source.splitlines()), "FMT002", "End the file with a newline."
