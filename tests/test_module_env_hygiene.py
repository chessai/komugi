"""KOM-1241: no test module may write ``os.environ`` just by being imported.

Seven modules used to run ``os.environ.setdefault("GUNGI_MODE", "advanced")``
at module scope, before importing the engine. That write only changed
``Game._START_MODE`` in-process when the writing module happened to be the
first importer of :mod:`komugi.engine.game` (``_env_mode`` is read once, at
that module's own import); otherwise it did nothing in-process but stayed in
``os.environ`` for the rest of the pytest process, and every subprocess
spawned afterwards inherited it. The fix moved the pin from the environment
to ``Game.set_start_mode`` inside a module-scoped autouse fixture, which both
tests here exist to keep true: no test module writes the process environment
merely by being imported, and loading any of the seven leaves both
``GUNGI_MODE`` and ``Game._START_MODE`` exactly as it found them.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import sys
from pathlib import Path

import pytest

from komugi.engine.game import Game

_REPO_ROOT: Path = Path(__file__).resolve().parent.parent
_TESTS_DIR: Path = _REPO_ROOT / "tests"

#: The method names an ``os.environ.<name>(...)`` call writes through.
_ENVIRON_WRITE_METHODS = frozenset(
    {"setdefault", "update", "pop", "popitem", "clear", "__setitem__", "__delitem__"}
)

#: The ``os.<name>(...)`` functions that write the process environment directly.
_OS_WRITE_FUNCS = frozenset({"putenv", "unsetenv"})

#: Recurse into these top-level control-flow statements, never into a
#: function or class body.
_RECURSE_INTO = (ast.If, ast.Try, ast.With, ast.For)


def _is_os_environ(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def _is_os_name(node: ast.AST, name: str) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == name
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def _is_environ_write_call(call: ast.Call) -> bool:
    func = call.func
    if isinstance(func, ast.Attribute) and _is_os_environ(func.value):
        return func.attr in _ENVIRON_WRITE_METHODS
    return isinstance(func, ast.Attribute) and func.attr in _OS_WRITE_FUNCS and _is_os_name(
        func, func.attr
    )


def _is_environ_subscript(node: ast.AST) -> bool:
    return isinstance(node, ast.Subscript) and _is_os_environ(node.value)


def _stmt_writes_environ(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        return _is_environ_write_call(stmt.value)
    if isinstance(stmt, ast.Assign):
        return any(_is_environ_subscript(target) for target in stmt.targets)
    if isinstance(stmt, (ast.AugAssign, ast.AnnAssign)):
        return _is_environ_subscript(stmt.target)
    if isinstance(stmt, ast.Delete):
        return any(_is_environ_subscript(target) for target in stmt.targets)
    return False


def _toplevel_environ_writes(stmts: list[ast.stmt]) -> list[int]:
    """file-relative line numbers of every top-level ``os.environ`` write in *stmts*.

    Recurses into ``if``/``try``/``with``/``for`` bodies (a write guarded by
    one of those is still a module-import-time write), but never into a
    function or class body -- a write there only happens when the function is
    called, which importing the module does not do.
    """
    lines = []
    for stmt in stmts:
        if _stmt_writes_environ(stmt):
            lines.append(stmt.lineno)
            continue
        if isinstance(stmt, ast.If):
            lines.extend(_toplevel_environ_writes(stmt.body))
            lines.extend(_toplevel_environ_writes(stmt.orelse))
        elif isinstance(stmt, ast.For):
            lines.extend(_toplevel_environ_writes(stmt.body))
            lines.extend(_toplevel_environ_writes(stmt.orelse))
        elif isinstance(stmt, ast.With):
            lines.extend(_toplevel_environ_writes(stmt.body))
        elif isinstance(stmt, ast.Try):
            lines.extend(_toplevel_environ_writes(stmt.body))
            for handler in stmt.handlers:
                lines.extend(_toplevel_environ_writes(handler.body))
            lines.extend(_toplevel_environ_writes(stmt.orelse))
            lines.extend(_toplevel_environ_writes(stmt.finalbody))
    return lines


def test_no_test_module_writes_os_environ_at_import() -> None:
    violations = []
    for path in sorted(_TESTS_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for lineno in _toplevel_environ_writes(tree.body):
            violations.append(f"{path.relative_to(_REPO_ROOT)}:{lineno}")
    assert violations == [], (
        "top-level os.environ writes found at import time: " + ", ".join(violations)
    )


#: The modules KOM-1241 moved off ``os.environ.setdefault`` and onto the
#: ``Game.set_start_mode`` fixture that live in this repository, relative to
#: the repo root (two more of the original seven are not public).
_FORMERLY_LEAKY_MODULES = (
    Path("tests/search/unit/test_gumbel_root_win_positions.py"),
    Path("tests/search/match/test_kom239_repetition_history.py"),
    Path("tests/search/unit/test_gumbel_discovery_real.py"),
    Path("tests/selfplay/unit/test_tactical_provider.py"),
    Path("tests/search/unit/test_gumbel_proof_real.py"),
)


@pytest.mark.parametrize(
    "relative_path", _FORMERLY_LEAKY_MODULES, ids=lambda p: p.stem
)
def test_loading_the_module_leaves_gungi_mode_and_the_start_mode_alone(
    relative_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GUNGI_MODE", raising=False)
    previous_start_mode = Game._START_MODE  # noqa: SLF001
    path = _REPO_ROOT / relative_path
    monkeypatch.syspath_prepend(str(path.parent))
    module_name = f"_kom1241_env_hygiene_probe_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(module_name, None)
    assert "GUNGI_MODE" not in os.environ
    assert Game._START_MODE == previous_start_mode  # noqa: SLF001
