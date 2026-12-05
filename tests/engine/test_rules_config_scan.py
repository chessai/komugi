"""KOM-1136 acceptance #7: every rules-bearing config construction is threaded.

The ``Game(`` scan (``test_rules_profile_default.py``, KOM-1130) proves every
*engine* construction names its rules profile or is on a dated allowlist. This
is the same guard one level up the stack, over the three configs design
section 6.7/6.8 named: :class:`~komugi.eval.arena.ArenaConfig`,
:class:`~komugi.config.SelfPlayConfig` and
:class:`~komugi.campaign.gauntlet.ShardRequest`. A construction site that
passes none of them its ``engine_rules`` plays (or configures a match to
play) the engine's historical rules by silent default, which is exactly the
failure mode KOM-1130's scan exists to catch one layer down.

Every site this build accepts without the keyword is listed below with the
reason LEGACY is correct there, for now:

* ``eval/arena.py`` -- :data:`~komugi.eval.arena._PRODUCTION`, a
  ``SelfPlayConfig`` read only for its search budgets
  (:data:`~komugi.eval.arena.DEFAULT_M`/:data:`~komugi.eval.arena.DEFAULT_N`).
  It names no campaign; the rules an arena match actually plays under come
  from its own ``ArenaConfig.engine_rules`` (KOM-1136), not from this.
* ``eval/ladder.py``, ``eval/r5.py``, ``eval/pool_run.py`` (twice) -- eval
  tools' own ``ArenaConfig`` construction. LEGACY until U10 (design PHASE 2,
  KOM-1135): none of these reads a campaign's ``engine_rules``, by design
  question Q3.

``campaign/gauntlet.py`` is deliberately NOT listed: KOM-1136 threads
``engine_rules=request.engine_rules`` through ``run_shard``'s ``ArenaConfig``
and ``engine_rules=engine_rules`` through ``_shard_requests``'s
``ShardRequest``, so neither construction site is unthreaded any more.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path
from typing import Final

import komugi

#: The installed package root -- ``<repo>/src/komugi`` in a dev checkout.
PACKAGE_ROOT: Final[Path] = Path(komugi.__file__).resolve().parent

#: The keyword a threaded construction site must pass.
ENGINE_RULES_KEYWORD: Final[str] = "engine_rules"

#: The three rules-bearing configs this scan watches.
_WATCHED_NAMES: Final[tuple[str, ...]] = (
    "ArenaConfig",
    "SelfPlayConfig",
    "ShardRequest",
)

#: Package-relative path -> how many unthreaded construction calls it may
#: hold. Every entry is justified in this module's docstring.
DEFAULT_LEGACY_SITES: Final[dict[str, int]] = {
    "eval/arena.py": 1,
    "eval/ladder.py": 1,
    "eval/r5.py": 1,
    "eval/pool_run.py": 2,
}


def _names_the_rules(call: ast.Call) -> bool:
    """True iff `call` passes ``engine_rules=`` explicitly.

    A ``**kwargs`` splat (``arg is None``) does NOT count, the same rule the
    ``Game(`` scan applies: what a splatted mapping holds is not visible here.
    """
    return any(keyword.arg == ENGINE_RULES_KEYWORD for keyword in call.keywords)


def _is_watched_call(call: ast.Call) -> bool:
    """True iff `call` constructs one of :data:`_WATCHED_NAMES`.

    Both spellings the codebase can produce: a bare name after
    ``from ... import X`` (an ``ast.Name``) and a qualified one after a module
    import (an ``ast.Attribute``). A name that merely ENDS in a watched one --
    some future ``BridgedArenaConfig`` -- is a different class and is not
    matched.
    """
    func = call.func
    if isinstance(func, ast.Name):
        return func.id in _WATCHED_NAMES
    if isinstance(func, ast.Attribute):
        return func.attr in _WATCHED_NAMES
    return False


def unthreaded_config_sites() -> list[tuple[str, int]]:
    """Return every watched construction call that names no ``engine_rules``.

    ``(package-relative path, line number)`` pairs, in file order. Parsed with
    :mod:`ast` rather than grepped so a mention inside a docstring, a comment
    or a string literal is not a site.
    """
    sites: list[tuple[str, int]] = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _is_watched_call(node):
                if not _names_the_rules(node):
                    relative = path.relative_to(PACKAGE_ROOT).as_posix()
                    sites.append((relative, node.lineno))
    return sites


def test_every_watched_config_site_names_its_rules_or_is_listed() -> None:
    """No new unthreaded ``ArenaConfig(``/``SelfPlayConfig(``/``ShardRequest(``
    construction may appear unexamined.

    The failure message names the offending file and line: the fix is either
    to pass ``engine_rules=`` at the new site, or to add it to
    :data:`DEFAULT_LEGACY_SITES` with its reason in this module's docstring.
    """
    found = Counter(path for path, _ in unthreaded_config_sites())

    assert dict(found) == DEFAULT_LEGACY_SITES, (
        f"the unthreaded config construction sites in {PACKAGE_ROOT} are "
        f"{dict(found)}, expected {DEFAULT_LEGACY_SITES}. Sites found: "
        f"{unthreaded_config_sites()}. Either pass engine_rules= at the new "
        f"site, or list it in DEFAULT_LEGACY_SITES with the reason LEGACY is "
        f"correct there (KOM-1136)"
    )


def test_gauntlets_own_construction_sites_are_threaded() -> None:
    """``campaign/gauntlet.py`` is not allowlisted, and must not need to be.

    ``run_shard``'s ``ArenaConfig`` and ``_shard_requests``'s ``ShardRequest``
    are the two sites KOM-1136 threads; a regression there would silently
    rebuild either config at the engine's LEGACY default regardless of what
    ``ShardRequest.engine_rules`` (or the campaign) asked for.
    """
    assert "campaign/gauntlet.py" not in DEFAULT_LEGACY_SITES
    assert all(
        path != "campaign/gauntlet.py" for path, _ in unthreaded_config_sites()
    ), "a config construction in campaign/gauntlet.py stopped passing engine_rules="


def test_a_new_unthreaded_arena_config_call_fails_the_scan() -> None:
    """Non-vacuity, over a synthetic module rather than real source.

    A guard that found no sites would pass the allowlist check the day the
    allowlist emptied and every day after, including the day somebody added
    an unthreaded construction. This also exercises the matcher directly: a
    bare name, a qualified attribute, an explicit ``engine_rules=`` and a
    same-named-but-unrelated class are told apart.
    """
    module = ast.parse(
        "ArenaConfig()\n"
        "ArenaConfig(engine_rules='ligungi')\n"
        "arena.ArenaConfig()\n"
        "SelfPlayConfig()\n"
        "ShardRequest()\n"
        "BridgedArenaConfig()\n"
    )
    calls = [node for node in ast.walk(module) if isinstance(node, ast.Call)]
    matched = [call for call in calls if _is_watched_call(call)]

    assert len(matched) == 5, (
        "ArenaConfig(), ArenaConfig(engine_rules=...), arena.ArenaConfig(), "
        "SelfPlayConfig() and ShardRequest() -- not BridgedArenaConfig()"
    )
    assert [_names_the_rules(call) for call in matched] == [
        False,
        True,
        False,
        False,
        False,
    ]

    # And the real scan finds something at all, which is only a claim about
    # the allowlist test above if the scan is not vacuously empty.
    assert unthreaded_config_sites(), "the scan found no watched call anywhere"
