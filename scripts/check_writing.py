"""Check comments, Google docstring sections, and prose readability."""

from __future__ import annotations

import ast
import io
import re
import tokenize
from collections.abc import Iterable, Iterator

from scripts.check_layout import Finding

MAX_PARAGRAPH_WORDS = 100
MAX_SENTENCE_WORDS = 35
MAX_INLINE_COMMENT_WORDS = 5

_WORD = re.compile(r"[\w]+(?:[-'][\w]+)*")
_SENTENCE_END = re.compile(r"[.!?](?=\s+[A-Z]|$)")
_INLINE_MARKUP = re.compile(r"`+[^`]+\`+|\$[^$]+\$|https?://\S+|\]\([^)]*\)")

_TODO = re.compile(r"\b(?:TODO|FIXME)\b", re.IGNORECASE)
_OWNED_TODO = re.compile(r"(?:TODO|FIXME)\([\w.-]+\):\s*\S")
_DIRECTIVE = re.compile(
    r"(?:[!]|(?:type|noqa|ruff|fmt|isort|pylint|pragma|pyright|ty|coding|syntax|"
    r"SPDX-License-Identifier|SPDX-FileCopyrightText)\b\s*[:=])"
)

_FENCE = re.compile(r"^\s*(`{3,}|~{3,}|\$\$)")
_LIST_ITEM = re.compile(r"^\s*(?:[-+*]|\d+[.)])\s+")
_DECORATIVE_LIST_ITEM = re.compile(r"^[•‣◦▪]\s+")
_MARKDOWN_STRUCTURE = re.compile(r"^\s*(?:#(?:\s|#)|\||(?:-\s*){3,}$|(?:\*\s*){3,}$|(?:_\s*){3,}$|!?\[[^\]]+\]:)")

_SECTION = re.compile(r"^(Args|Returns|Yields|Raises|Example|Examples|Attributes):\s*$")
_SECTION_ORDER = {"Args": 0, "Returns": 1, "Yields": 1, "Raises": 2, "Example": 3, "Examples": 3}
_DOC_FIELD = re.compile(r"^ {4}\S[^:]*:\s")


def _long_prose(text: str, line: int) -> Iterator[Finding]:
    """Flag a paragraph or sentence that exceeds the writing limits.

    Args:
        text: Prose block with inline markup still present.
        line: Source line where the block starts.

    Yields:
        WRT001 when the paragraph is too long and WRT002 when a sentence is.
    """
    prose = _INLINE_MARKUP.sub(" ", text)
    count = len(_WORD.findall(prose))
    if count > MAX_PARAGRAPH_WORDS:
        yield line, "WRT001", f"Paragraph has {count} words. Consider splitting it by topic."

    longest = max((len(_WORD.findall(sentence)) for sentence in _SENTENCE_END.split(prose)), default=0)
    if longest > MAX_SENTENCE_WORDS:
        yield line, "WRT002", f"A sentence in this block has about {longest} words. Consider shortening it."


def _closed_region(line: str, fence: str, in_comment: bool) -> tuple[bool, str, bool]:
    """Advance fenced-code and HTML-comment state, and say whether the line is hidden.

    Args:
        line: Stripped Markdown line.
        fence: Active fence marker, or an empty string when none is open.
        in_comment: Whether an HTML comment is still open.

    Returns:
        Whether the line is inside a skipped region, the fence marker, and the comment flag.
    """
    if fence:
        if line.startswith(fence) and not line.strip(fence[0]).strip():
            fence = ""

        return True, fence, in_comment

    if in_comment:
        return True, fence, "-->" not in line

    return False, fence, in_comment


def _open_skip_region(line: str, marker: re.Match[str] | None) -> tuple[bool, str, bool]:
    """Open a fence or HTML comment when this line starts one.

    Args:
        line: Stripped Markdown line.
        marker: Fence match, or None when the line is not a fence.

    Returns:
        Whether the line was consumed, the fence marker, and the comment flag.
    """
    if marker and not (marker[1] == "$$" and line.endswith("$$") and len(line) > 4):
        return True, marker[1], False

    if line.startswith("<!--"):
        return True, "", "-->" not in line

    return False, "", False


def markdown_writing(source: str) -> Iterator[Finding]:
    """Check Markdown prose blocks while skipping markup, tables, and fences.

    Args:
        source: Markdown text to scan.

    Yields:
        Writing findings for prose that exceeds the length limits.
    """
    paragraph: list[str] = []

    start = 1

    fence = ""

    in_comment = False

    for number, raw in enumerate(source.splitlines(), 1):
        line = raw.strip().lstrip(">").strip()

        marker = _FENCE.match(line)
        skip, fence, in_comment = _closed_region(line, fence, in_comment)
        if skip:
            continue

        item = _LIST_ITEM.match(line)
        if decorative := _DECORATIVE_LIST_ITEM.match(line):
            yield number, "WRT003", "Use a standard Markdown list marker."
            item = decorative

        boundary = not line or marker or item or _MARKDOWN_STRUCTURE.match(line) or line.startswith("<!--")
        if boundary and paragraph:
            yield from _long_prose(" ".join(paragraph), start)
            paragraph = []

        opened, opened_fence, opened_comment = _open_skip_region(line, marker)
        if opened:
            fence, in_comment = opened_fence, opened_comment
            continue

        if item:
            start = number

            paragraph = [line[item.end() :]]

        elif not boundary and (len(raw) - len(raw.lstrip()) < 4 or paragraph):
            if not paragraph:
                start = number

            paragraph.append(line)

    if paragraph:
        yield from _long_prose(" ".join(paragraph), start)


def _looks_like_code(text: str) -> bool:
    """Return whether a comment body parses as commented-out Python.

    Args:
        text: Comment text with the leading hash already removed.

    Returns:
        True when the text is an assignment, import, or call, or a def or class header.
    """
    try:
        body = ast.parse(text).body
    except SyntaxError:
        return bool(re.match(r"(?:async\s+)?(?:def|class)\s+\w+.*:\s*$", text))

    return bool(body) and all(
        isinstance(statement, (ast.Assign, ast.AnnAssign, ast.Import, ast.ImportFrom))
        or isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        for statement in body
    )


def _comments(rows: Iterable[tuple[int, int, bool, str]], *, python: bool) -> Iterator[Finding]:
    """Check comment paragraphs, TODOs, and comments that look like code.

    Args:
        rows: Line, column, inline flag, and comment text.
        python: When true, also flag comments that parse as Python statements.

    Yields:
        CMT001 through CMT004 findings, plus length findings for standalone comments.
    """
    paragraph: list[str] = []
    previous = (0, 0)
    for line, column, inline, text in rows:
        directive = not text or _DIRECTIVE.match(text) or not any(char.isalnum() for char in text)
        follow_up = _TODO.match(text)
        if paragraph and (directive or follow_up or inline or previous != (line - 1, column)):
            yield from _comment_paragraph(paragraph, previous[0] - len(paragraph) + 1)
            paragraph = []

        if directive:
            continue

        if follow_up:
            if not _OWNED_TODO.match(text):
                yield line, "CMT001", "Name an owner and action with TODO(owner): action."

        elif python and _looks_like_code(text):
            yield line, "CMT002", "Review this possible commented-out Python code."

        elif inline:
            if len(_WORD.findall(text)) > MAX_INLINE_COMMENT_WORDS:
                yield line, "CMT003", "Move this explanation above the statement."
        else:
            paragraph.append(text)

            previous = (line, column)

    if paragraph:
        yield from _comment_paragraph(paragraph, previous[0] - len(paragraph) + 1)


def _comment_paragraph(lines: list[str], start: int) -> Iterator[Finding]:
    """Require a standalone comment paragraph to be a complete, short sentence.

    Args:
        lines: Consecutive comment lines that form one paragraph.
        start: Source line of the first comment in the paragraph.

    Yields:
        CMT004 when the paragraph does not end with sentence punctuation, then length findings.
    """
    text = " ".join(lines)
    if text[-1] not in ".?!":
        yield start, "CMT004", "Use a complete sentence for this standalone comment."
    yield from _long_prose(text, start)


def python_writing(source: str, tree: ast.Module) -> Iterator[Finding]:
    """Check actual Python comments and the writing in docstrings.

    Args:
        source: Python source, tokenized so comment text can be separated from code.
        tree: Parsed module whose module, class, and function docstrings are scanned.

    Yields:
        Comment findings and docstring section-order or length findings.
    """
    comments = (
        (token.start[0], token.start[1], bool(token.line[: token.start[1]].strip()), token.string[1:].strip())
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
    )
    yield from _comments(comments, python=True)

    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            yield from _docstring(node)


def _docstring(node: ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[Finding]:
    """Check docstring prose length and Google section order.

    Args:
        node: Module, class, or function that may carry a docstring.

    Yields:
        DOC001 when a section is out of order, and length findings for the prose.
    """
    doc = ast.get_docstring(node)
    if not doc:
        return

    raw = ast.get_docstring(node, clean=False) or ""
    leading_blanks = len(raw.splitlines()) - len(raw.lstrip("\n \t").splitlines())
    start = node.body[0].lineno + leading_blanks
    order = -1

    paragraph = []
    paragraph_start = start
    name = ""
    for offset, line in enumerate(doc.splitlines()):
        section = _SECTION.fullmatch(line)
        field = _DOC_FIELD.match(line) if name in {"Args", "Raises", "Attributes"} else None
        if (not line.strip() or section or field) and paragraph:
            yield from _long_prose(" ".join(paragraph), paragraph_start)

            paragraph = []
        if section:
            name = section[1]
            if (section_order := _SECTION_ORDER.get(name)) is not None:
                if section_order <= order:
                    yield start + offset, "DOC001", "Use Args, Returns or Yields, Raises, then Example."
                order = max(order, section_order)
            continue

        if line.strip() and name not in {"Example", "Examples"}:
            if not paragraph:
                paragraph_start = start + offset
            paragraph.append(line.strip())
    if paragraph:
        yield from _long_prose(" ".join(paragraph), paragraph_start)


def hash_comment_writing(source: str) -> Iterator[Finding]:
    """Check standalone hash comments in configuration and shell files.

    Args:
        source: Configuration or shell text whose hash comments are scanned.

    Yields:
        The same comment findings used for Python, without the commented-out-code check.
    """
    rows = (
        (number, len(line) - len(line.lstrip()), False, line.lstrip()[1:].strip())
        for number, line in enumerate(source.splitlines(), 1)
        if line.lstrip().startswith("#")
    )
    yield from _comments(rows, python=False)
