"""No module under tests/ or tools/ changes the environment when it is imported.

pytest imports every test module, and the helpers they import, during
collection -- before the first test runs. A module-level
``os.environ.setdefault("GUNGI_MODE", "advanced")`` therefore does not set up
that module's tests: it changes the environment of every test in the session
and of every process those tests spawn. ``komugi.engine.game`` reads
``GUNGI_MODE`` once, at import, so the pytest process keeps the start mode it
first imported the engine with while its children (the v1 bridge's stub peer,
spawned self-play workers) start from another one. The tests that compare the
two sides then fail far from the module that set the variable, and only in a
run that collected it: the full suite failed 22 tests in the eval and
self-play behaviour suites that pass when run alone.

So this reads the source: code that runs at import (outside function bodies
and outside an ``if __name__ == "__main__":`` block) may not assign, delete or
update ``os.environ`` or call ``os.putenv``/``os.unsetenv``. Scope a variable to
a test with ``monkeypatch.setenv`` or a fixture instead.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest

_REPO: Final[Path] = Path(__file__).resolve().parents[1]

#: The ``testpaths`` in pyproject.toml: what a plain ``pytest`` collects.
_ROOTS: Final[tuple[str, ...]] = ("tests", "tools")

#: ``os.environ`` methods that change it.
_ENVIRON_MUTATORS: Final[frozenset[str]] = frozenset(
    {"setdefault", "update", "pop", "popitem", "clear", "__setitem__", "__delitem__"}
)

#: ``os`` functions that change the process environment directly.
_OS_MUTATORS: Final[frozenset[str]] = frozenset({"putenv", "unsetenv"})


def _is_environ(node: ast.expr) -> bool:
    """``os.environ``, or a bare ``environ`` from ``from os import environ``."""
    if isinstance(node, ast.Attribute):
        return (
            node.attr == "environ"
            and isinstance(node.value, ast.Name)
            and node.value.id == "os"
        )
    return isinstance(node, ast.Name) and node.id == "environ"


def _is_main_guard(node: ast.AST) -> bool:
    """``if __name__ == "__main__":`` -- runs as a script, never on import."""
    return (
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "__name__"
    )


def _import_time_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """Every node under *node* that executes when the module is imported."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if _is_main_guard(child):
            continue
        yield child
        yield from _import_time_nodes(child)


def _is_mutation(node: ast.AST) -> bool:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        func = node.func
        if func.attr in _ENVIRON_MUTATORS and _is_environ(func.value):
            return True
        if (
            func.attr in _OS_MUTATORS
            and isinstance(func.value, ast.Name)
            and func.value.id == "os"
        ):
            return True
    targets: list[ast.expr] = []
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
        targets = [node.target]
    elif isinstance(node, ast.Delete):
        targets = node.targets
    return any(
        isinstance(target, ast.Subscript) and _is_environ(target.value)
        for target in targets
    )


def import_time_environ_writes(source: str, name: str = "<source>") -> list[str]:
    """``"name:line: code"`` for each environment write *source* makes on import."""
    tree = ast.parse(source, filename=name)
    lines = source.splitlines()
    return [
        f"{name}:{node.lineno}: {lines[node.lineno - 1].strip()}"
        for node in _import_time_nodes(tree)
        if _is_mutation(node) and isinstance(node, (ast.stmt, ast.expr))
    ]


@pytest.mark.parametrize(
    "source",
    [
        'import os\nos.environ.setdefault("GUNGI_MODE", "advanced")\n',
        'import os\nos.environ["GUNGI_MODE"] = "advanced"\n',
        'import os\nos.environ.update({"GUNGI_MODE": "advanced"})\n',
        'import os\nos.environ.pop("GUNGI_MODE", None)\n',
        'import os\ndel os.environ["GUNGI_MODE"]\n',
        'import os\nos.putenv("GUNGI_MODE", "advanced")\n',
        'from os import environ\nenviron["GUNGI_MODE"] = "advanced"\n',
        'import os\ntry:\n    os.environ["A"] = "1"\nexcept KeyError:\n    pass\n',
        'import os\nclass Rig:\n    os.environ["A"] = "1"\n',
    ],
)
def test_the_scan_flags_an_import_time_write(source: str) -> None:
    """Each form of write, at module or class level, is reported."""
    assert len(import_time_environ_writes(source)) == 1


@pytest.mark.parametrize(
    "source",
    [
        'import os\nMODE = os.environ.get("GUNGI_MODE", "intro")\n',
        'import os\ndef f() -> None:\n    os.environ["A"] = "1"\n',
        'import os\nclass Rig:\n    def f(self) -> None:\n'
        '        os.environ.setdefault("A", "1")\n',
        'import os\nif __name__ == "__main__":\n    os.environ["A"] = "1"\n',
        'import os\nRESTORE = lambda: os.environ.pop("A", None)\n',
    ],
)
def test_the_scan_passes_reads_and_deferred_writes(source: str) -> None:
    """Reads, and writes that only run when called or run as a script, pass."""
    assert import_time_environ_writes(source) == []


def test_no_collected_module_writes_the_environment_on_import() -> None:
    """The suite itself: no module under the testpaths writes on import."""
    found: list[str] = []
    for root in _ROOTS:
        for path in sorted((_REPO / root).rglob("*.py")):
            name = str(path.relative_to(_REPO))
            found += import_time_environ_writes(path.read_text("utf-8"), name)
    assert found == [], (
        "these run during collection and change the environment of every "
        "later test and every process it spawns; use monkeypatch.setenv or a "
        "fixture:\n" + "\n".join(found)
    )
