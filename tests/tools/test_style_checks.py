"""Verify how the repository style checks handle source and markup."""

from __future__ import annotations

import ast
from pathlib import Path

from scripts import check_layout, check_python, check_writing
from scripts.check_density import code_blocks


def test_python_layout_counts_statements_and_respects_blank_lines() -> None:
    assignments = [f"step_{i} = call(\n    {i},\n)" for i in range(8)]
    dense = "\n".join(assignments)
    findings = list(check_layout.python_layout(dense, ast.parse(dense)))
    assert [(line, rule) for line, rule, _ in findings] == [(1, "LAY001")]

    grouped = "\n   \n".join(("\n".join(assignments[:4]), "\n".join(assignments[4:])))
    assert list(check_layout.python_layout(grouped, ast.parse(grouped))) == []


def test_whitespace_respects_markdown_hard_breaks() -> None:
    assert list(check_layout.whitespace("Markdown hard break.  \nNext line.\n", markdown=True)) == []
    findings = list(check_layout.whitespace("Markdown stray space. \nNext line.", markdown=True))
    assert [(line, rule) for line, rule, _ in findings] == [(1, "FMT001"), (2, "FMT002")]


def test_layout_reports_top_level_tests_outside_the_test_directory() -> None:
    tree = ast.parse("def test_parser() -> None: pass\n")
    findings = list(check_layout.python_test_placement(tree, "proxy/server.py"))
    assert [(line, rule) for line, rule, _ in findings] == [(1, "LAY003")]
    assert list(check_layout.python_test_placement(tree, "tests/test_server.py")) == []


def test_markdown_checks_prose_outside_fences_and_tables() -> None:
    prose = " ".join(["word"] * 101) + "."
    source = f"# Heading\n\n~~~python\n{prose}\n~~~\n\n| {prose} |\n\n$$x + y$$\n\n{prose}\n"
    findings = list(check_writing.markdown_writing(source))
    assert [(line, rule) for line, rule, _ in findings] == [(11, "WRT001"), (11, "WRT002")]


def test_markdown_list_markers_inside_code_are_preserved() -> None:
    source = "- Standard item.\n• Decorative item.\n\n```text\n• Literal text.\n```\n"
    findings = list(check_writing.markdown_writing(source))
    assert [(line, rule) for line, rule, _ in findings] == [(2, "WRT003")]


def test_python_writing_uses_tokens_and_checks_comment_rules() -> None:
    source = (
        'text = """# TODO this is part of a string"""\n'
        "# TODO(team): Add routing examples.\n"
        "# TODO add a follow-up\n"
        "# skipped = call()\n"
        "# This is an unfinished comment\n"
        "value = 42  # count\n"
        "other = 42  # This needs a full explanation above the statement.\n"
        "ignored = 42  # ruff: noqa\n"
    )

    findings = list(check_writing.python_writing(source, ast.parse(source)))
    assert sorted((line, rule) for line, rule, _ in findings) == [
        (3, "CMT001"),
        (4, "CMT002"),
        (5, "CMT004"),
        (7, "CMT003"),
    ]


def test_spdx_directives_are_not_prose_comments() -> None:
    source = "# SPDX-License-Identifier: Apache-2.0\n# SPDX-FileCopyrightText: Copyright contributors\n"

    assert list(check_writing.python_writing(source, ast.parse(source))) == []


def test_docstring_reports_section_order_at_the_source_line() -> None:
    source = (
        "def example(value):\n"
        '    """\n'
        "    Return the value.\n"
        "\n"
        "    Returns:\n"
        "        The given value.\n"
        "\n"
        "    Args:\n"
        "        value: The value to return.\n"
        '    """\n'
        "    return value\n"
    )

    findings = list(check_writing.python_writing(source, ast.parse(source)))
    assert [(line, rule) for line, rule, _ in findings] == [(8, "DOC001")]


def test_docstring_checks_each_argument_description_independently() -> None:
    description = " ".join(["word"] * 30)

    source = (
        "def example(first, second):\n"
        '    """Return both values.\n'
        "\n"
        "    Args:\n"
        f"        first: {description}.\n"
        f"        second: {description}.\n"
        '    """\n'
        "    return first, second\n"
    )

    assert list(check_writing.python_writing(source, ast.parse(source))) == []


def test_annotation_check_distinguishes_method_receivers_and_parameters() -> None:
    tree = ast.parse(
        "class Reader:\n"
        "    def run(self, count: int, *, limit) -> None: pass\n"
        "    @staticmethod\n"
        "    def parse(text): pass\n"
        "    def _helper(self, value): pass\n"
        "def read(source: str, /, *args: int, **kwargs: str) -> None: pass\n"
    )

    findings = list(check_python.public_annotations(tree))
    assert [(line, rule) for line, rule, _ in findings] == [(2, "PY002"), (4, "PY002"), (4, "PY003")]


def test_portability_check_flags_home_literals_and_allows_repo_relative_paths() -> None:
    tree = ast.parse(
        'FIXTURE = Path("/Users/example/project/case.json")\n'
        'ARCHIVE = Path(f"/home/example/archive/{filename}")\n'
        'FIXTURE = Path(__file__).with_name("case.json")\n'
    )
    findings = list(check_python.local_paths(tree))
    assert [(line, rule) for line, rule, _ in findings] == [(1, "PY004"), (2, "PY004")]


def test_density_limits_long_blocks_and_exempts_imports_and_single_statements(tmp_path: Path) -> None:
    dense = tmp_path / "dense.py"
    dense.write_text("\n".join(f"value_{i} = {i}" for i in range(9)) + "\n")
    blocks = code_blocks(dense)
    assert [(block.lines, block.statements) for block in blocks] == [(9, 9)]
    assert blocks[0].is_dense(8, 400)

    split = tmp_path / "split.py"
    first = "\n".join(f"value_{i} = {i}" for i in range(4))
    second = "\n".join(f"other_{i} = {i}" for i in range(4))
    split.write_text(f"{first}\n\n{second}\n")
    assert all(not block.is_dense(8, 400) for block in code_blocks(split))

    imports = tmp_path / "imports.py"
    imports.write_text("\n".join(f"import module_{i}" for i in range(12)) + "\n")
    assert code_blocks(imports) == []

    literal = tmp_path / "literal.py"
    rows = ["values = {", *[f"    {i}: {i}," for i in range(20)], "}"]
    literal.write_text("\n".join(rows) + "\n")
    [only] = code_blocks(literal)
    assert only.statements == 1
    assert not only.is_dense(8, 400)

    huge = tmp_path / "huge.py"
    huge.write_text("value = '" + ("x" * 401) + "'\n")
    assert code_blocks(huge)[0].is_dense(8, 400)

    decorated = tmp_path / "decorated.py"

    decorated.write_text(
        "import pytest\n\n"
        "@pytest.mark.parametrize(\n"
        '    ("value", "expected"),\n' + "".join(f"    ({i}, {i}),\n" for i in range(12)) + ")\n"
        "def test_values(value: int, expected: int) -> None:\n"
        "    assert value == expected\n"
    )

    assert all(not block.is_dense(8, 400) for block in code_blocks(decorated))
