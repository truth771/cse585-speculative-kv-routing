"""Report Python code blocks that run too long without a blank line.

A block is a maximal run of consecutive non-blank lines. Docstrings and ``def`` or ``class`` headers end a block and
are not counted. Their syntax already sets them apart. Blocks of only import statements are exempt, because an import
section is one step.

A block is reported in either case:

- it has more than ``--max-chars`` non-whitespace characters;
- it has more than ``--max-lines`` lines and more than one statement.

A single statement, such as a dict literal with one entry per line, cannot be split by blank lines. Only its character
count is limited.

To fix a block, separate its steps with blank lines or move a step into a named function.

Run ``python -m scripts.check_density PATH ...``. Archived results, the vendored proxy, extracted reference trees, and
local run output are skipped. The command exits with status 1 when any block is reported.
"""

from __future__ import annotations

import argparse
import ast
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MAX_LINES = 8
DEFAULT_MAX_CHARS = 400

_SCOPES = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
_DEFINITIONS = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
_SKIP_PARTS = {".venv", "__pycache__", "results", "runs"}
_SKIP_PAIRS = {("proxy", "upstream"), ("plan", "nanoflow"), ("plan", "tracelab")}


@dataclass(frozen=True)
class Block:
    """A run of consecutive non-blank code lines.

    Attributes:
        path: File that contains the block.
        start: First line number, 1-based.
        lines: Number of physical lines.
        chars: Number of non-whitespace characters.
        statements: Number of statements that start in the block.
    """

    path: Path
    start: int
    lines: int
    chars: int
    statements: int

    def is_dense(self, max_lines: int, max_chars: int) -> bool:
        """Check the block against the limits.

        Args:
            max_lines: Largest allowed number of lines for a multi-statement block.
            max_chars: Largest allowed number of non-whitespace characters.

        Returns:
            Whether the block exceeds either limit.
        """
        return self.chars > max_chars or (self.statements > 1 and self.lines > max_lines)


def _span(node: ast.stmt) -> range:
    """Return the line numbers a statement occupies.

    Args:
        node: Parsed statement.

    Returns:
        Its first through last line, inclusive.
    """
    return range(node.lineno, (node.end_lineno or node.lineno) + 1)


def _docstring_lines(tree: ast.Module) -> set[int]:
    """Collect the lines of module, class, and function docstrings.

    Args:
        tree: Parsed module.

    Returns:
        Line numbers occupied by docstrings.
    """
    lines: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, _SCOPES) or not node.body:
            continue

        first = node.body[0]
        is_string = (
            isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)
        )
        if is_string:
            lines.update(_span(first))
    return lines


def _header_lines(tree: ast.Module) -> set[int]:
    """Collect the lines of ``def`` and ``class`` headers, including multi-line signatures.

    Args:
        tree: Parsed module.

    Returns:
        Line numbers from each definition's first line up to its body.
    """
    lines: set[int] = set()
    for node in ast.walk(tree):
        if not isinstance(node, _DEFINITIONS):
            continue

        if not node.body:
            continue
        header_start = min([node.lineno, *(item.lineno for item in node.decorator_list)])
        lines.update(range(header_start, node.body[0].lineno))
    return lines


def _import_lines(tree: ast.Module) -> set[int]:
    """Collect the lines of import statements.

    Args:
        tree: Parsed module.

    Returns:
        Line numbers occupied by ``import`` and ``from ... import`` statements.
    """
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            lines.update(_span(node))
    return lines


def _statement_starts(tree: ast.Module) -> set[int]:
    """Collect the first line of every statement.

    Args:
        tree: Parsed module.

    Returns:
        Line numbers where a statement begins.
    """
    return {node.lineno for node in ast.walk(tree) if isinstance(node, ast.stmt)}


def _skipped(path: Path) -> bool:
    """Return whether a path is outside the maintained source tree.

    Args:
        path: File or directory being considered.

    Returns:
        True for virtual environments, caches, archived results, local run output, the vendored proxy, and extracted
        references.
    """
    parts = path.parts
    if any(part in _SKIP_PARTS for part in parts):
        return True
    return any(pair in _SKIP_PAIRS for pair in zip(parts, parts[1:], strict=False))


def code_blocks(path: Path) -> list[Block]:
    """Split a Python file into blocks of consecutive non-blank code lines.

    Args:
        path: Python source file.

    Returns:
        Every block that is not made only of imports and comments, in file order.
    """
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    boundaries = _docstring_lines(tree) | _header_lines(tree)
    imports = _import_lines(tree)
    starts = _statement_starts(tree)

    blocks: list[Block] = []
    current: list[tuple[int, str]] = []

    def close() -> None:
        """End the current block and keep it if it holds code that is not only imports."""
        code = [number for number, text in current if not text.lstrip().startswith("#")]
        if code and not all(number in imports for number in code):
            chars = sum(len("".join(text.split())) for _, text in current)
            statements = sum(number in starts for number, _ in current)
            blocks.append(Block(path, current[0][0], len(current), chars, statements))
        current.clear()

    for number, text in enumerate(source.splitlines(), start=1):
        if not text.strip() or number in boundaries:
            close()
        else:
            current.append((number, text))
    close()
    return blocks


def dense_blocks(paths: list[Path], max_lines: int, max_chars: int) -> list[Block]:
    """Find blocks that exceed either limit in the given files and directories.

    Args:
        paths: Python files, or directories searched recursively for ``*.py``.
        max_lines: Largest allowed number of physical lines in a block.
        max_chars: Largest allowed number of non-whitespace characters in a block.

    Returns:
        The offending blocks, ordered by file and line.
    """
    files = sorted(
        {found for path in paths for found in ([path] if path.is_file() else path.rglob("*.py")) if not _skipped(found)}
    )
    return [block for path in files for block in code_blocks(path) if block.is_dense(max_lines, max_chars)]


def main(argv: list[str] | None = None) -> int:
    """Run the check from the command line.

    Args:
        argv: Arguments to parse, or None to read the process command line.

    Returns:
        0 if no block exceeds the limits, else 1. A path that does not exist exits with status 2 through argparse.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--max-lines", type=int, default=DEFAULT_MAX_LINES)
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    args = parser.parse_args(argv)

    missing = [str(path) for path in args.paths if not path.exists()]
    if missing:
        parser.error(f"paths do not exist: {', '.join(missing)}")

    found = dense_blocks(args.paths, args.max_lines, args.max_chars)
    for block in found:
        print(f"{block.path}:{block.start}: {block.lines} lines, {block.chars} characters without a blank line")
    if found:
        print(f"{len(found)} dense blocks (limits: {args.max_lines} lines, {args.max_chars} characters)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
