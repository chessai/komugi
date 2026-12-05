"""KOM-1149 (KOM-1136 review F2): loop.py's engine_rules threading.

Three call sites, none pinned before this ticket:

1. ``_run_gauntlet`` (loop.py:2302) -> ``run_gauntlet``'s ``engine_rules=``
   keyword. Dropping it is LOUD: ``run_gauntlet`` falls back to its own
   ``"legacy"`` default, which mismatches a ligungi pin and raises
   ``ValueError`` (``test_run_gauntlet_refuses_a_rules_mismatch`` in
   ``test_gauntlet_rules.py`` already pins that refusal) -- but nothing
   until this ticket pinned that the keyword, and not a coincidental
   agreement, is what carries ``selfplay.engine_rules`` across that hop.
   Tested here with a spy on ``gauntlet_module.run_gauntlet``, called
   through ``_run_gauntlet`` directly (the pattern
   ``test_boundary.py``'s gauntlet-outcome tests already use), rather than
   through a full ``run_campaign``: ``_run_gauntlet`` is a plain function
   with no training/self-play side effects, so it is cheap to call directly
   and the spy observes the kwarg AT THIS HOP.
2. ``run_campaign`` -> ``book_for_iteration`` (loop.py:2778-2784).
3. ``run_campaign`` -> ``build_next_book`` (loop.py:2956-2958).

Both drop silently under review F2: a dropped ``rules=`` keyword there falls
back to ``book_for_iteration``'s / ``build_next_book``'s own
``RulesProfile.LEGACY`` default, producing a book built and validated under
LEGACY for a campaign whose workers play LIGUNGI -- no exception, just a
book every worker's own replay check would (eventually, and separately)
reject. Driving a spy for these two through a real ``run_campaign`` was
considered and rejected: unlike ``_run_gauntlet``, the book calls live
inline in ``run_campaign``'s own body, so reaching them would mean running a
real (if tiny) two-iteration campaign -- training, a spawned self-play
orchestrator, the works -- the way
``tests/campaign/behavior/campaign_rig.py`` does, at a wall measured in
minutes rather than this module's milliseconds. The ticket's own fallback
applies: an AST test over ``run_campaign``'s source asserting each call
passes a ``rules=`` keyword whose value is exactly
``RulesProfile(selfplay.engine_rules)`` -- derived from the same config
field the other two threading points use, not a hardcoded profile. Removing
the keyword, or hardcoding it to ``RulesProfile.LEGACY``, both make the
assertion fail: the keyword is gone in the first case, and the unparsed
source does not match in the second.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import Any

import pytest

from komugi.campaign import boundary
from komugi.campaign import gauntlet as gauntlet_module
from komugi.campaign import loop as campaign_loop
from komugi.config import SelfPlayConfig

# ---------------------------------------------------------------------------
# _run_gauntlet -> run_gauntlet (loop.py:2302)
# ---------------------------------------------------------------------------


class _RunGauntletCalled(Exception):
    """Raised by the spy once ``run_gauntlet`` is called: no game is played."""


def test_run_gauntlet_is_called_with_the_selfplay_engine_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_run_gauntlet`` threads ``selfplay.engine_rules`` into
    ``run_gauntlet``'s ``engine_rules=`` keyword.

    RED if that keyword is dropped from the call site: the spy's
    ``engine_rules`` parameter is keyword-only with no default, so a call
    that no longer passes it raises ``TypeError`` instead of reaching
    ``pytest.raises(_RunGauntletCalled)`` -- the test fails either way, but
    by construction it can only pass if the real call site names this
    keyword explicitly with the value this test set up (``"ligungi"``), not
    by falling through to ``run_gauntlet``'s own ``"legacy"`` default.
    """
    campaign = campaign_loop.CampaignConfig(
        iterations=4,
        run_seed=11,
        root=str(tmp_path),
        steps_per_iteration=4,
        batch_size=2,
        lr=1e-3,
        workers=1,
        games_per_worker=1,
    )
    selfplay = SelfPlayConfig(
        workers=1, process_batch_size=1, engine_rules="ligungi"
    )
    pin = gauntlet_module.AnchorPin(
        generation=0,
        pinned_at_iteration=0,
        path=str(tmp_path / "anchor.pt"),
        name_digest="0" * 16,
        weight_sha256="a" * 64,
        bn_sha256="b" * 64,
        m=2,
        n=2,
        games=4,
        floor=0.35,
        draw_score=0.2,
        engine_rules="ligungi",
    )

    class _Challenger:
        """The newest EMA, as much of it as ``_run_gauntlet`` reads."""

        path = tmp_path / "ema.pt"
        step = 8

    monkeypatch.setattr(campaign_loop, "_anchor_for", lambda *a, **k: pin)
    monkeypatch.setattr(campaign_loop, "load_checkpoint", lambda _d: _Challenger())

    seen: list[str] = []

    def spy(*args: Any, engine_rules: str, **kwargs: Any) -> Any:
        seen.append(engine_rules)
        raise _RunGauntletCalled

    monkeypatch.setattr(gauntlet_module, "run_gauntlet", spy)

    with pytest.raises(_RunGauntletCalled):
        campaign_loop._run_gauntlet(
            tmp_path, campaign, selfplay, 3, ("w",), [], boundary.BoundaryOutcome(), {}
        )

    assert seen == ["ligungi"]


# ---------------------------------------------------------------------------
# run_campaign -> book_for_iteration (loop.py:2778-2784) and
# run_campaign -> build_next_book (loop.py:2956-2958)
# ---------------------------------------------------------------------------


def _calls_named(tree: ast.AST, name: str) -> list[ast.Call]:
    """Every ``ast.Call`` in `tree` whose callee is the bare name `name`."""
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
    ]


def _rules_keyword_source(call: ast.Call) -> str | None:
    """The unparsed source of `call`'s ``rules=`` keyword value, or ``None``."""
    for keyword in call.keywords:
        if keyword.arg == "rules":
            return ast.unparse(keyword.value)
    return None


def _run_campaign_ast() -> ast.FunctionDef:
    """Parse ``run_campaign``'s own source into its function AST node.

    ``inspect.getsource`` rather than reading ``loop.py`` by path: this is a
    statement about the function this test module imported, not about
    whatever file happens to sit at a hard-coded path.
    """
    source = inspect.getsource(campaign_loop.run_campaign)
    (node,) = ast.parse(source).body
    assert isinstance(node, ast.FunctionDef)
    return node


def test_run_campaign_threads_selfplay_engine_rules_into_book_for_iteration() -> None:
    """``run_campaign`` calls ``book_for_iteration`` with
    ``rules=RulesProfile(selfplay.engine_rules)``.

    RED if the ``rules=`` keyword is dropped (``_rules_keyword_source``
    returns ``None``) or hardcoded to a fixed profile such as
    ``RulesProfile.LEGACY`` (the unparsed source would then read
    ``"RulesProfile.LEGACY"``, not ``"RulesProfile(selfplay.engine_rules)"``)
    -- both silently book LEGACY for a campaign whose workers play LIGUNGI.
    """
    calls = _calls_named(_run_campaign_ast(), "book_for_iteration")
    assert len(calls) == 1, (
        f"expected exactly one book_for_iteration call in run_campaign, "
        f"found {len(calls)}"
    )
    assert _rules_keyword_source(calls[0]) == "RulesProfile(selfplay.engine_rules)"


def test_run_campaign_threads_selfplay_engine_rules_into_build_next_book() -> None:
    """``run_campaign`` calls ``build_next_book`` with
    ``rules=RulesProfile(selfplay.engine_rules)``.

    RED under the same two mutants as the ``book_for_iteration`` test above,
    at the OTHER book call site (the primary build, after training, rather
    than the fallback build before self-play).
    """
    calls = _calls_named(_run_campaign_ast(), "build_next_book")
    assert len(calls) == 1, (
        f"expected exactly one build_next_book call in run_campaign, "
        f"found {len(calls)}"
    )
    assert _rules_keyword_source(calls[0]) == "RulesProfile(selfplay.engine_rules)"
