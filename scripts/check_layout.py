"""Find dense blocks and whitespace problems in maintained source files."""

from __future__ import annotations

import ast
from collections.abc import Iterator
from itertools import groupby

Finding = tuple[int, str, str]
MAX_ADJACENT_STATEMENTS = 7
MAX_TEXT_BLOCK_LINES = 30


def python_layout(source: str, tree: ast.Module) -> Iterator[Finding]:
    """Flag adjacent Python statements that may benefit from a blank line."""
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
    """Locate module-level test functions declared outside the test directory."""
    if name.startswith("tests/"):
        return
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            yield node.lineno, "LAY003", "Keep test functions under tests/."


def _statement_block(run: list[ast.stmt]) -> Iterator[Finding]:
    if len(run) > MAX_ADJACENT_STATEMENTS:
        yield (
            run[0].lineno,
            "LAY001",
            (f"{len(run)} adjacent statements in one block. Group related steps with blank lines."),
        )


def text_layout(source: str) -> Iterator[Finding]:
    """Flag long uninterrupted runs in configuration and shell text."""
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
    """Check for stray trailing whitespace and a terminal newline."""
    for number, line in enumerate(source.splitlines(), 1):
        clean = line.rstrip(" \t")
        if clean != line and (not markdown or not clean or line != clean + "  "):
            yield number, "FMT001", "Remove trailing whitespace."
    if source and not source.endswith("\n"):
        yield len(source.splitlines()), "FMT002", "End the file with a newline."
