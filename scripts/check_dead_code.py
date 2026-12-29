"""Lightweight CI dead-code gate: fail on unused imports in runtime/test files."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def iter_files() -> list[Path]:
    files = [ROOT / "app.py"]
    files.extend(sorted((ROOT / "report_agent").rglob("*.py")))
    files.extend(sorted((ROOT / "tests").rglob("*.py")))
    return [
        path
        for path in files
        if path.name != "__init__.py"
        and "__pycache__" not in path.parts
    ]


def unused_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported[alias.asname or alias.name.split(".")[0]] = node.lineno
        elif isinstance(node, ast.ImportFrom):
            if node.module == "__future__":
                continue
            for alias in node.names:
                if alias.name != "*":
                    imported[alias.asname or alias.name] = node.lineno
    used_names = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    return [
        f"{path.relative_to(ROOT)}:{line}: unused import {name}"
        for name, line in sorted(imported.items(), key=lambda item: item[1])
        if name not in used_names
    ]


def main() -> int:
    problems: list[str] = []
    for path in iter_files():
        problems.extend(unused_imports(path))
    if problems:
        for problem in problems:
            print(problem)
        return 1
    print("dead-code check passed: no unused imports")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
