"""Hermetic regression tests for the AST dead-code/unused-import gate."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_dead_code.py"


def _load_gate_module():
    spec = importlib.util.spec_from_file_location("check_dead_code_gate", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_unused_imports_respects_dunder_all_and_flags_other_imports(tmp_path, monkeypatch):
    gate = _load_gate_module()
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    path = tmp_path / "facade.py"
    path.write_text(
        "from package import exported, genuinely_unused\n"
        "__all__ = ('exported',)\n",
        encoding="utf-8",
    )
    problems = gate.unused_imports(path)
    assert problems == ["facade.py:1: unused import genuinely_unused"]


def test_unused_imports_handles_annotated_dunder_all_reexports(tmp_path, monkeypatch):
    gate = _load_gate_module()
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    path = tmp_path / "facade.py"
    path.write_text(
        "from package import helper as exported\n"
        "__all__: tuple[str, ...] = ('exported',)\n",
        encoding="utf-8",
    )
    assert gate.unused_imports(path) == []
