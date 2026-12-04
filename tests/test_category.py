"""Exercise category rules with synthetic observations."""

from __future__ import annotations

import pytest

from proxy.category import category_key


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("  cd /work && cd 'with spaces; and symbols'; /usr/bin/python3 -m pytest", "python3"),
        ('cd "work && tree"&&cd escaped\\ path;/bin/cat a.txt', "cat"),
        ('DEBUG=1 EMPTY= LABEL="test suite" /usr/local/bin/pytest -q', "pytest"),
        ("cd /work && envvar=foo git diff", "git"),
        ('"/usr/bin/python3" -m pytest', "python3"),
        ("cd '/repo'; LABEL='test suite' '/opt/my tools/test runner' -q", "test runner"),
        (r"/opt/my\ tools/test\ runner -q", "test runner"),
        ("'/usr/'bin/pyt\"hon\"3 -m pytest", "python3"),
        (r'"/opt/bin/test\runner" -q', r"test\runner"),
        ('"$TOOL" --version', "$TOOL"),
        ('"$(printf cat)" --version', "$(printf cat)"),
        ('"/bin/cat"<file', "cat"),
        ('"/bin/cat"; ls', "cat"),
        ('"/bin/cat" "unterminated', "cat"),
        ('/bin/ca"unterminated', "shell"),
        ('"" --version', "shell"),
        ("cd /work", "cd"),
        ("cd /work &&", "shell"),
        ("", "shell"),
        (None, "shell"),
    ],
)
def test_swebench_category(command: str | None, expected: str) -> None:
    observation = {"kind": "tool", "name": "shell", "args": {"command": command} if command is not None else None}
    assert category_key("swebench-verified", observation) == expected


@pytest.mark.parametrize("name", ["search", "get_document"])
def test_browsecomp_uses_tool_name(name: str) -> None:
    assert category_key("browsecomp-plus", {"kind": "tool", "name": name, "args": {"command": "ignored"}}) == name


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("swebench-verified/mini-swe-agent/host", "cat"),
        ("swe-bench/swe-agent", "cat"),
        ("swe-bench/another-agent", "shell"),
        ("other", "shell"),
    ],
)
def test_trace_source_selects_category_rule(source: str, expected: str) -> None:
    observation = {"kind": "tool", "name": "shell", "args": {"command": "cd /work && /bin/cat a"}}
    assert category_key(source, observation) == expected


@pytest.mark.parametrize("kind", ["scaffold", "user"])
def test_non_tool_has_no_key(kind: str) -> None:
    assert category_key("swebench-verified", {"kind": kind, "name": "shell", "args": {"command": "cat file"}}) is None
