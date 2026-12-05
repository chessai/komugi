"""KOM-1130: LEGACY is the default EVERYWHERE, and a new site cannot change that.

This module is the ``rules=`` sibling of ``test_repetition_rule_default.py``
(KOM-141), applying the same two-halved guard to KOM-1129's
:class:`~komugi.engine.rules.RulesProfile` instead of
:class:`~komugi.engine.repetition.RepetitionRule`:

1. **The defaults themselves.** ``Game()`` and ``SelfPlayConfig`` default to
   :attr:`RulesProfile.LEGACY`, the engine's historical rule set -- nothing
   flips silently (design PHASE 1, KOM-1130 D3).
2. **A source scan.** Every ``Game(`` call in ``src/komugi`` must either pass
   an explicit ``rules=`` keyword or be one of the sites listed in
   :data:`DEFAULT_LEGACY_SITES` below, each with the reason LEGACY is correct
   (for now) at that site.

The listed sites, and why LEGACY is right for each, for now:

* ``eval/pool_books.py`` -- replays a training book's prefix to check it
  reaches a live position. Not threaded by this ticket: KOM-1130's scope is
  self-play config threading, and ``pool_books.py`` is an eval tool with no
  ``engine_rules`` knob of its own to read.

``selfplay/worker.py`` and ``selfplay/book.py`` are deliberately NOT listed:
KOM-1130 threads ``rules=`` through ``Worker._new_game`` (which is also the
seed-openings replay and pre-flight's only ``Game`` construction) and through
``build_book``/``_draw_candidate``, so neither has a default-LEGACY site left
to list. ``eval/arena.py`` (``new_arena_game``) and ``campaign/loop.py``
(``validate_book``'s replay of a recorded book entry) are likewise no longer
listed: KOM-1136 threads ``ArenaConfig.engine_rules`` and the campaign's
``engine_rules`` through them respectively, so both now pass ``rules=``
explicitly.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path
from typing import Final

import komugi
from komugi.engine.game import Game
from komugi.engine.rules import RulesProfile

#: The installed package root -- ``<repo>/src/komugi`` in a dev checkout.
PACKAGE_ROOT: Final[Path] = Path(komugi.__file__).resolve().parent

#: The keyword a threaded construction site must pass.
RULES_KEYWORD: Final[str] = "rules"

#: Package-relative path -> how many default-LEGACY ``Game(`` calls it may hold.
#: Every entry is justified in this module's docstring. Adding one here is a
#: decision; forgetting to is a failure.
DEFAULT_LEGACY_SITES: Final[dict[str, int]] = {
    "eval/pool_books.py": 1,
    "net/onnx_export.py": 1,  # export-parity sample positions only; torch and ONNX see the same tensors, so the rules profile cannot change the parity verdict
}


def _names_the_rules(call: ast.Call) -> bool:
    """True iff `call` passes ``rules=`` explicitly.

    A ``**kwargs`` splat (``arg is None``) does NOT count: what the mapping
    holds is not visible here, so a site that splatted its way to a profile
    would be indistinguishable from one that never set it.
    """
    return any(keyword.arg == RULES_KEYWORD for keyword in call.keywords)


def _is_game_call(call: ast.Call) -> bool:
    """True iff `call` constructs the engine's ``Game``.

    Both spellings the codebase can produce: ``Game(...)`` after a
    ``from ... import Game`` (an ``ast.Name``) and ``game.Game(...)`` after a
    module import (an ``ast.Attribute``). Names that merely END in ``Game`` --
    ``BridgedGame``, ``R5Game`` -- are different classes and are not matched.
    """
    func = call.func
    if isinstance(func, ast.Name):
        return func.id == "Game"
    if isinstance(func, ast.Attribute):
        return func.attr == "Game"
    return False


def default_rules_game_sites() -> list[tuple[str, int]]:
    """Return every ``Game(`` call in the package that names no rules profile.

    ``(package-relative path, line number)`` pairs, in file order. Parsed with
    :mod:`ast` rather than grepped so a mention inside a docstring, a comment
    or a string literal is not a site.
    """
    sites: list[tuple[str, int]] = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _is_game_call(node):
                if not _names_the_rules(node):
                    relative = path.relative_to(PACKAGE_ROOT).as_posix()
                    sites.append((relative, node.lineno))
    return sites


# ---------------------------------------------------------------------------
# (i) The defaults
# ---------------------------------------------------------------------------


def test_a_bare_game_is_refereed_under_the_legacy_rules() -> None:
    """The engine's own default: every pseudo-legal move is legal (KOM-1129)."""
    assert Game().rules is RulesProfile.LEGACY


def test_a_self_play_config_defaults_to_the_legacy_rules() -> None:
    """Training is LEGACY until a run declares otherwise (design PHASE 1)."""
    from komugi.config import SelfPlayConfig

    config = SelfPlayConfig(workers=1, process_batch_size=1)
    assert config.engine_rules == "legacy"
    assert RulesProfile(config.engine_rules) is RulesProfile.LEGACY


# ---------------------------------------------------------------------------
# (ii) The source scan
# ---------------------------------------------------------------------------


def test_every_game_construction_site_names_its_rules_or_is_listed() -> None:
    """No new default-LEGACY ``Game(`` may appear unexamined.

    The failure message names the offending file and line, because the fix is
    a choice between two specific edits: thread the caller's rules profile
    through, or add the site to :data:`DEFAULT_LEGACY_SITES` with its reason
    in the module docstring.
    """
    found = Counter(path for path, _ in default_rules_game_sites())
    unexpected = [
        (path, line)
        for path, line in default_rules_game_sites()
        if found[path] > DEFAULT_LEGACY_SITES.get(path, 0)
    ]

    assert dict(found) == DEFAULT_LEGACY_SITES, (
        f"the default-LEGACY Game() sites in {PACKAGE_ROOT} are "
        f"{dict(found)}, expected {DEFAULT_LEGACY_SITES}. Sites involved: "
        f"{unexpected or [(p, l) for p, l in default_rules_game_sites()]}. "
        f"Either pass rules= at the new site, or list it in "
        f"DEFAULT_LEGACY_SITES with the reason LEGACY is correct there "
        f"(KOM-1130)"
    )


def test_the_engine_itself_threads_the_rules_through_every_copy() -> None:
    """``engine/game.py`` is not allowlisted, and must not need to be.

    ``clone()``, the mirror symmetry and ``_unpickle_game`` each rebuild a
    Game from its parts and each must carry the rules profile of the game it
    is copying (KOM-1129 D3). A default there would silently re-referee a
    LIGUNGI game under LEGACY at the first clone -- which a search does
    constantly.
    """
    assert "engine/game.py" not in DEFAULT_LEGACY_SITES
    assert all(
        path != "engine/game.py" for path, _ in default_rules_game_sites()
    ), "a Game( in engine/game.py stopped passing rules="


def test_the_scan_can_actually_see_a_default_site() -> None:
    """Non-vacuity: the scanner is not returning nothing by construction.

    A guard that found no sites would pass the allowlist check the day the
    allowlist emptied and every day after, including the day somebody added
    an unthreaded referee. So the two helpers are exercised against source
    this test writes itself, one site of each kind.
    """
    module = ast.parse(
        "Game()\nGame(rules=profile)\ngame.Game()\nBridgedGame()\n"
    )
    calls = [node for node in ast.walk(module) if isinstance(node, ast.Call)]
    matched = [call for call in calls if _is_game_call(call)]

    assert len(matched) == 3, "Game(), Game(rules=...) and game.Game()"
    assert [_names_the_rules(call) for call in matched] == [False, True, False]

    # And the real scan finds exactly the listed sites, which is only a claim
    # if the scan finds something at all.
    assert default_rules_game_sites(), "the scan found no Game( call anywhere"
