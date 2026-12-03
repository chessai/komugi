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

So this reads the source. Code that runs at import may not assign, delete or
update ``os.environ`` (or ``os.environb``), rebind it, or call
``os.putenv``/``os.unsetenv`` -- whatever name ``os`` or those members are
imported or assigned under. "Runs at import" is everything except the body of
a def or a lambda and the body of an exact ``if __name__ == "__main__":``; a
def's decorators and default values, class bodies and the guard's ``else`` all
run on import. Scope a variable to a test with ``monkeypatch.setenv`` or a
fixture instead.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import pytest

_REPO: Final[Path] = Path(__file__).resolve().parents[1]

#: The ``testpaths`` in pyproject.toml: what a plain ``pytest`` collects.
_ROOTS: Final[tuple[str, ...]] = ("tests", "tools")

#: ``os`` attributes that are the environment as a mapping (str and bytes).
_ENVIRON_ATTRS: Final[frozenset[str]] = frozenset({"environ", "environb"})

#: Mapping methods that change ``os.environ`` in place.
_ENVIRON_MUTATORS: Final[frozenset[str]] = frozenset(
    {
        "setdefault",
        "update",
        "pop",
        "popitem",
        "clear",
        "__setitem__",
        "__delitem__",
        "__ior__",
    }
)

#: ``os`` functions that change the process environment directly.
_OS_MUTATORS: Final[frozenset[str]] = frozenset({"putenv", "unsetenv"})


@dataclass
class _Names:
    """The names a module binds to ``os``, to its environment and to its setters."""

    #: ``os`` itself: ``import os``, ``import os as o``, ``import os.path``.
    os: set[str] = field(default_factory=lambda: {"os"})
    #: ``os.environ``/``os.environb``: ``from os import environ as e``,
    #: ``E = os.environ``.
    environ: set[str] = field(default_factory=set)
    #: ``os.putenv``/``os.unsetenv``: ``from os import putenv``.
    functions: set[str] = field(default_factory=set)

    def is_environ(self, node: ast.expr) -> bool:
        """*node* evaluates to ``os.environ`` or ``os.environb``."""
        if isinstance(node, ast.Attribute):
            return (
                node.attr in _ENVIRON_ATTRS
                and isinstance(node.value, ast.Name)
                and node.value.id in self.os
            )
        return isinstance(node, ast.Name) and node.id in self.environ


def _is_main_guard(node: ast.AST) -> bool:
    """Exactly ``if __name__ == "__main__":``, either way round."""
    if not (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)):
        return False
    test = node.test
    if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
        return False
    sides = (test.left, test.comparators[0])
    return any(
        isinstance(name, ast.Name)
        and name.id == "__name__"
        and isinstance(main, ast.Constant)
        and main.value == "__main__"
        for name, main in (sides, sides[::-1])
    )


def _import_time_nodes(node: ast.AST) -> Iterator[ast.AST]:
    """Every node under *node* that executes when the module is imported.

    Only one field is ever skipped: the ``body`` of a def, an async def or a
    lambda, which runs when called, and the ``body`` of an exact main guard,
    which runs only as a script. A def's decorators, default values and
    annotations run when it is defined, and a guard's ``else`` runs on import,
    so those are walked like any other module-level code.
    """
    deferred = (
        "body"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        or _is_main_guard(node)
        else None
    )
    for name, value in ast.iter_fields(node):
        if name == deferred:
            continue
        for child in value if isinstance(value, list) else [value]:
            if isinstance(child, ast.AST):
                yield child
                yield from _import_time_nodes(child)


def _bindings(nodes: list[ast.AST]) -> _Names:
    """What the module's import-time *nodes* bind ``os`` and its parts to."""
    names = _Names()
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os":
                    names.os.add(alias.asname or "os")
                elif alias.name.startswith("os.") and alias.asname is None:
                    names.os.add("os")  # `import os.path` binds `os`
        elif isinstance(node, ast.ImportFrom) and node.module == "os":
            if node.level:  # `from .os import ...` is a sibling, not the stdlib
                continue
            for alias in node.names:
                bound = alias.asname or alias.name
                if alias.name == "*":
                    names.environ |= _ENVIRON_ATTRS
                    names.functions |= _OS_MUTATORS
                elif alias.name in _ENVIRON_ATTRS:
                    names.environ.add(bound)
                elif alias.name in _OS_MUTATORS:
                    names.functions.add(bound)
    # `E = os.environ` and `o = os`, chains included, until nothing new binds.
    targets: list[ast.expr]
    while True:
        before = (len(names.os), len(names.environ))
        for node in nodes:
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = [node.target], node.value
            else:
                continue
            aliases = {target.id for target in targets if isinstance(target, ast.Name)}
            if names.is_environ(value):
                names.environ |= aliases
            elif isinstance(value, ast.Name) and value.id in names.os:
                names.os |= aliases
        if (len(names.os), len(names.environ)) == before:
            return names


def _flatten(target: ast.expr) -> Iterator[ast.expr]:
    """The single targets in *target*: ``a, (b, *c) = ...`` gives a, b and c."""
    if isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _flatten(element)
    elif isinstance(target, ast.Starred):
        yield from _flatten(target.value)
    else:
        yield target


def _is_write(node: ast.AST, names: _Names) -> bool:
    """*node* changes the process environment (or rebinds ``os.environ``)."""
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute):
            if func.attr in _ENVIRON_MUTATORS and names.is_environ(func.value):
                return True
            return (
                func.attr in _OS_MUTATORS
                and isinstance(func.value, ast.Name)
                and func.value.id in names.os
            )
        return isinstance(func, ast.Name) and func.id in names.functions
    targets: list[ast.expr]
    if isinstance(node, ast.AugAssign):
        # `os.environ |= {...}`, or `E |= {...}` on an alias: in place.
        targets = [node.target]
        in_place = names.is_environ(node.target)
    elif isinstance(node, (ast.Assign, ast.Delete)):
        targets, in_place = node.targets, False
    elif isinstance(node, ast.AnnAssign) and node.value is not None:
        targets, in_place = [node.target], False
    else:
        return False
    return in_place or any(
        (isinstance(single, ast.Subscript) and names.is_environ(single.value))
        # Rebinding or deleting the module attribute itself: `os.environ = {}`.
        or (isinstance(single, ast.Attribute) and names.is_environ(single))
        for target in targets
        for single in _flatten(target)
    )


def import_time_environ_writes(source: str, name: str = "<source>") -> list[str]:
    """``"name:line: code"`` for each environment write *source* makes on import."""
    tree = ast.parse(source, filename=name)
    lines = source.splitlines()
    nodes = list(_import_time_nodes(tree))
    names = _bindings(nodes)
    return [
        f"{name}:{node.lineno}: {lines[node.lineno - 1].strip()}"
        for node in nodes
        if isinstance(node, (ast.stmt, ast.expr)) and _is_write(node, names)
    ]


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            'import os\nos.environ.setdefault("GUNGI_MODE", "advanced")\n',
            id="setdefault",
        ),
        pytest.param('import os\nos.environ["GUNGI_MODE"] = "advanced"\n', id="item"),
        pytest.param(
            'import os\nos.environ.update({"GUNGI_MODE": "advanced"})\n', id="update"
        ),
        pytest.param('import os\nos.environ.pop("GUNGI_MODE", None)\n', id="pop"),
        pytest.param('import os\ndel os.environ["GUNGI_MODE"]\n', id="del-item"),
        pytest.param('import os\nos.putenv("GUNGI_MODE", "advanced")\n', id="putenv"),
        pytest.param(
            'from os import environ\nenviron["GUNGI_MODE"] = "advanced"\n',
            id="from-os-environ",
        ),
        pytest.param(
            'import os\ntry:\n    os.environ["A"] = "1"\nexcept KeyError:\n    pass\n',
            id="try-body",
        ),
        pytest.param(
            'import os\nclass Rig:\n    os.environ["A"] = "1"\n', id="class-body"
        ),
        # A guard that is not exactly `__name__ == "__main__"` runs on import.
        pytest.param(
            'import os\nif __name__ != "__main__":\n    os.environ["A"] = "1"\n',
            id="guard-not-equal",
        ),
        pytest.param(
            'import os\nif __name__ == "komugi":\n    os.environ["A"] = "1"\n',
            id="guard-other-name",
        ),
        pytest.param(
            'import os\nif __name__ == "__main__" or True:\n'
            '    os.environ["A"] = "1"\n',
            id="guard-or",
        ),
        pytest.param(
            'import os\nif __name__ == "__main__":\n    pass\n'
            'else:\n    os.environ["A"] = "1"\n',
            id="guard-else",
        ),
        # In-place operators and rebinding the mapping itself.
        pytest.param(
            'import os\nos.environ |= {"GUNGI_MODE": "advanced"}\n', id="ior"
        ),
        pytest.param(
            'from os import environ\nenviron |= {"GUNGI_MODE": "advanced"}\n',
            id="ior-from-os",
        ),
        pytest.param(
            'import os\nos.environ.__ior__({"GUNGI_MODE": "advanced"})\n',
            id="ior-dunder",
        ),
        pytest.param(
            'import os\nos.environ = dict(os.environ, GUNGI_MODE="advanced")\n',
            id="rebind",
        ),
        pytest.param('import os\nos.environb[b"A"] = b"1"\n', id="environb"),
        # `os` and its members under other names.
        pytest.param('import os as o\no.environ["A"] = "1"\n', id="import-os-as"),
        pytest.param('import os as o\no.putenv("A", "1")\n', id="import-os-as-putenv"),
        pytest.param(
            'from os import environ as e\ne["A"] = "1"\n', id="from-os-environ-as"
        ),
        pytest.param(
            'from os import environ as e\ne.setdefault("A", "1")\n',
            id="from-os-environ-as-method",
        ),
        pytest.param('from os import putenv\nputenv("A", "1")\n', id="from-os-putenv"),
        pytest.param(
            'from os import unsetenv as u\nu("A")\n', id="from-os-unsetenv-as"
        ),
        pytest.param('from os import *\nputenv("A", "1")\n', id="from-os-star"),
        pytest.param(
            'import os\nENV = os.environ\nENV["A"] = "1"\n', id="assigned-alias"
        ),
        # What a def or a lambda evaluates when it is defined, not called.
        pytest.param(
            'import os\nimport pytest\n'
            '@pytest.mark.parametrize("mode", [os.environ.setdefault("A", "1")])\n'
            "def test_mode(mode: str) -> None:\n    pass\n",
            id="decorator",
        ),
        pytest.param(
            'import os\ndef f(mode: str = os.environ.setdefault("A", "1")) -> None:\n'
            "    pass\n",
            id="default",
        ),
        pytest.param(
            'import os\nasync def f(*, mode: str = os.environ.setdefault("A", "1"))'
            " -> None:\n    pass\n",
            id="kw-default-async",
        ),
        pytest.param(
            'import os\nf = lambda mode=os.environ.setdefault("A", "1"): mode\n',
            id="lambda-default",
        ),
        pytest.param(
            'import os\nimport pytest\n'
            '@pytest.mark.usefixtures(os.environ.setdefault("A", "1"))\n'
            "class TestRig:\n    pass\n",
            id="class-decorator",
        ),
    ],
)
def test_the_scan_flags_an_import_time_write(source: str) -> None:
    """Each form of write that runs on import is reported, once."""
    assert len(import_time_environ_writes(source)) == 1


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            'import os\nMODE = os.environ.get("GUNGI_MODE", "intro")\n', id="read"
        ),
        pytest.param(
            'import os\ndef f() -> None:\n    os.environ["A"] = "1"\n', id="def-body"
        ),
        pytest.param(
            'import os\nclass Rig:\n    def f(self) -> None:\n'
            '        os.environ.setdefault("A", "1")\n',
            id="method-body",
        ),
        pytest.param(
            'import os\nif __name__ == "__main__":\n    os.environ["A"] = "1"\n',
            id="main-guard",
        ),
        pytest.param(
            'import os\nif "__main__" == __name__:\n    os.environ["A"] = "1"\n',
            id="main-guard-reversed",
        ),
        pytest.param(
            'import os\nRESTORE = lambda: os.environ.pop("A", None)\n',
            id="lambda-body",
        ),
        pytest.param(
            'import os as o\ndef f() -> None:\n    o.environ["A"] = "1"\n',
            id="alias-in-def-body",
        ),
        pytest.param(
            'import os\nenviron = dict(os.environ)\nenviron["A"] = "1"\n',
            id="copy-named-environ",
        ),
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
