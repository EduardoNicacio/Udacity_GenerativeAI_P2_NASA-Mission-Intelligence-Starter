#!/usr/bin/env python3
"""Check that every name used in a Python annotation is imported or defined.

Python 3.8-3.13 evaluates annotations at function-definition time, so a
missing typing import (for example ``Tuple`` used in a return annotation but
not imported) raises ``NameError`` as soon as the module is imported. Python
3.14 defers evaluation, but ``typing.get_type_hints`` still fails for the same
reason.

This lightweight check is a version-independent analogue of Pyflakes'
undefined-name rule for annotations.  It scans every ``*.py`` file in the
repository root and in ``scripts/`` and exits non-zero when an undefined
annotation name is found.

Usage::

    python scripts/check_annotation_imports.py
"""

import ast
import builtins
import sys
from pathlib import Path


def _annotation_nodes(tree: ast.AST):
    """Yield every annotation expression found in *tree*."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.returns is not None:
                yield node.returns
            arguments = (
                list(getattr(node.args, "posonlyargs", []))
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            )
            if node.args.vararg:
                arguments.append(node.args.vararg)
            if node.args.kwarg:
                arguments.append(node.args.kwarg)
            for argument in arguments:
                if argument.annotation is not None:
                    yield argument.annotation
        elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
            yield node.annotation


def check_file(path: Path):
    """Return a list of ``filename:line: name`` problems for one module."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    imported = set()
    defined = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported.add(alias.asname or alias.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            defined.add(node.id)

    known = imported | defined | set(dir(builtins))
    problems = []
    for annotation in _annotation_nodes(tree):
        for name_node in ast.walk(annotation):
            if isinstance(name_node, ast.Name) and name_node.id not in known:
                problems.append(
                    f"{path.name}:{name_node.lineno}: undefined annotation name "
                    f"{name_node.id!r}"
                )
    return problems


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    files = sorted(root.glob("*.py")) + sorted((root / "scripts").glob("*.py"))
    print(f"scanned {len(files)} files")
    for path in files:
        print(f"  - {path.relative_to(root)}")

    problems = []
    for path in files:
        problems.extend(check_file(path))

    if problems:
        print("\nFAIL: undefined annotation names")
        for problem in problems:
            print(f"  {problem}")
        return 1

    print("\nPASS: every annotation name is imported or defined")
    return 0


if __name__ == "__main__":
    sys.exit(main())
