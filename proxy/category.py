"""Map tool observations to the category shared by online and offline prediction."""

from __future__ import annotations

import re
import shlex
from collections.abc import Mapping
from posixpath import basename
from typing import Any

BENCHMARKS = ("swebench-verified", "browsecomp-plus")

# Match one shell word without expanding it, including quoted paths or values.
_WORD_PART = r"""(?:'[^']*'|"(?:\\.|[^"\\])*"|\\.|[^\s;&|'"\\])"""
_CD = re.compile(rf"cd\s+{_WORD_PART}+\s*(?:&&|;)\s*")
_ASSIGNMENTS = re.compile(rf"(?:[A-Za-z_][A-Za-z0-9_]*={_WORD_PART}*(?:\s+|$))+")


def _initial_word(command: str) -> str:
    """Remove shell quoting from the first word only.

    Args:
        command: Shell command text.

    Returns:
        Result of initial word.
    """
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        return lexer.get_token() or ""
    except ValueError:
        return ""


def source_benchmark(source: str) -> str:
    """Return the benchmark prefix of a trace source.

    Args:
        source: Benchmark or request source.

    Returns:
        Result of source benchmark.
    """
    return source.partition("/")[0]


def category_key(benchmark: str, observation: Mapping[str, Any]) -> str | None:
    """Return a tool's category, or ``None`` for a non-tool or unnamed tool.

    Recognized SWE-bench sources use the executable basename after ignoring
    directory changes and environment assignments and removing quoting from the
    first word. Commands are never expanded or run. Other sources use the tool name.

    Args:
        benchmark: Benchmark slug or slash-delimited trace source.
        observation: Observation kind, name, and optional tool arguments.

    Returns:
        The executable basename or tool name, or none for a non-tool or unnamed tool.
    """
    if observation.get("kind") != "tool":
        return None

    name = observation.get("name")
    fallback = name if isinstance(name, str) and name else None
    if source_benchmark(benchmark) != "swebench-verified":
        return fallback

    args = observation.get("args")
    command = args.get("command") if isinstance(args, Mapping) else None
    if not isinstance(command, str):
        return fallback

    command = command.lstrip()
    while match := _CD.match(command):
        command = command[match.end() :]
    if match := _ASSIGNMENTS.match(command):
        command = command[match.end() :]
    return basename(_initial_word(command)) or fallback
