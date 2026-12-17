"""Check visible Python interfaces and machine-local path literals."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator

from scripts.check_layout import Finding

_HOME_PATH = re.compile(r"^/(?:Users|home)/[\w.-]+/")
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def public_annotations(tree: ast.Module) -> Iterator[Finding]:
    """Report missing annotations on public functions and methods.

    Args:
        tree: Parsed module whose public functions and classes are scanned.

    Yields:
        PY002 for an unannotated parameter and PY003 for a missing return annotation.
    """
    for statement in tree.body:
        if isinstance(statement, _FUNCTIONS):
            yield from _annotations(statement)
        elif isinstance(statement, ast.ClassDef):
            yield from _public_methods(statement)


def _public_methods(node: ast.ClassDef) -> Iterator[Finding]:
    """Report missing annotations on public methods, including nested classes.

    Args:
        node: Class whose methods and nested classes are scanned.

    Yields:
        Annotation findings for public methods. Private classes are skipped.
    """
    if node.name.startswith("_"):
        return
    for member in node.body:
        if isinstance(member, _FUNCTIONS):
            yield from _annotations(member, method=True)
        elif isinstance(member, ast.ClassDef):
            yield from _public_methods(member)


def _annotations(node: ast.FunctionDef | ast.AsyncFunctionDef, *, method: bool = False) -> Iterator[Finding]:
    """Report parameters and a return that a public function left unannotated.

    Args:
        node: Function or method to inspect.
        method: When true, skip the implicit self or cls parameter unless the function is static.

    Yields:
        PY002 for each unannotated parameter and PY003 when the return is unannotated.
    """
    if node.name.startswith("_"):
        return

    args = node.args
    positional = [*args.posonlyargs, *args.args]

    static = any(
        isinstance(decorator, ast.Name)
        and decorator.id == "staticmethod"
        or isinstance(decorator, ast.Attribute)
        and decorator.attr == "staticmethod"
        for decorator in node.decorator_list
    )

    if method and not static:
        positional = positional[1:]

    for arg in [*positional, *args.kwonlyargs, args.vararg, args.kwarg]:
        if arg is not None and arg.annotation is None:
            yield arg.lineno, "PY002", f"Add an annotation for {node.name} parameter {arg.arg}."
    if node.returns is None:
        yield node.lineno, "PY003", f"Add a return annotation for {node.name}."


def local_paths(tree: ast.Module) -> Iterator[Finding]:
    """Flag path literals tied to a specific home directory for review.

    Args:
        tree: Parsed module whose string constants are scanned.

    Yields:
        PY004 findings for absolute /Users or /home paths.
    """
    lines = {
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and _HOME_PATH.match(node.value)
    }
    for line in sorted(lines):
        yield line, "PY004", "Review this absolute home-directory path for portability."
