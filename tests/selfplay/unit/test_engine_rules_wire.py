"""KOM-1130: ``SelfPlayConfig.engine_rules``, validated, appended last, wired.

The field half of design section 6.7's acceptance #1: a campaign declares
which legality/terminal rules its games are refereed under
(:class:`~komugi.engine.rules.RulesProfile`, named by value so this leaf
config module need not import the (numpy-dependent) module that defines the
enum -- see :data:`komugi.config._ENGINE_RULES_VALUES`), and that declaration
has to survive the same transport crossing every other knob here does: a
parent process pickles the config into a spawned worker, and a worker
respawned after a code update unpickles an OLD payload with NEW code.

This file is deliberately narrow -- the config object alone, on
``tmp_path``-free fixtures, no engine construction. The *runtime* claim (a
worker, the seed pre-flight and the book builder actually construct every
``Game`` under the declared rules) is
``tests/campaign/unit/test_rules_census.py``'s.
"""

from __future__ import annotations

import dataclasses
import pickle
from typing import Any

import pytest

from komugi.config import SelfPlayConfig, _config_getstate


def _selfplay(**overrides: object) -> SelfPlayConfig:
    """The smallest valid config, one field at a time varied."""
    fields: dict[str, object] = {"workers": 1, "process_batch_size": 1}
    fields.update(overrides)
    return SelfPlayConfig(**fields)  # type: ignore[arg-type]


def test_the_default_is_legacy_appended_last() -> None:
    """Every construction before this field existed meant ``"legacy"``.

    Field ORDER is the transport contract, not a style choice (the config
    travels to a spawned worker as a positional tuple): a field inserted
    anywhere but the end would silently re-assign every value past it in a
    payload built by a parent running older code. ``engine_rules`` was the
    last field at KOM-1130; KOM-1224's ``virtual_loss_batch_full`` is
    appended after it in its turn, by the same rule.
    """
    config = _selfplay()
    assert config.engine_rules == "legacy"
    names = [f.name for f in dataclasses.fields(SelfPlayConfig)]
    assert names[-18] == "engine_rules"
    assert names[-17] == "virtual_loss_batch_full"


def test_an_explicit_ligungi_constructs() -> None:
    """The configuration KOM-1130 exists to let a campaign declare."""
    assert _selfplay(engine_rules="ligungi").engine_rules == "ligungi"


def test_an_unknown_engine_rules_is_refused_naming_the_field_and_value() -> None:
    """A value nobody can referee under is refused where the run is configured.

    Named the same way every other validated knob in this config is (review
    F4): the message shows both the field and the value it was given, so an
    operator is not sent back to a launcher to find which of several places
    set it.
    """
    with pytest.raises(ValueError, match=r"\bengine_rules\b") as refusal:
        _selfplay(engine_rules="ligungi-io")
    assert "'ligungi-io'" in str(refusal.value)


def test_a_pickle_round_trip_preserves_ligungi() -> None:
    """The ordinary transport: this build's bytes, read by this build."""
    config = _selfplay(engine_rules="ligungi")
    restored = pickle.loads(pickle.dumps(config))
    assert restored == config
    assert restored.engine_rules == "ligungi"


def test_a_28_field_payload_round_trips_ligungi() -> None:
    """A pre-KOM-1224 payload is the newest LEGACY shape now, and still reads.

    Built by truncating ``_config_getstate``'s current (40-field) output
    rather than written out as a literal: the prefix a pre-KOM-1224 parent
    actually sent is identical to this build's own values for those same
    fields, so the truncation IS that era's payload.
    """
    source = _selfplay(engine_rules="ligungi")
    payload = _config_getstate(source)[:28]
    assert len(payload) == 28, "the pre-KOM-1224 shape is now a legacy arm"
    assert payload[-1] == "ligungi", "engine_rules was the last positional slot"

    config = SelfPlayConfig.__new__(SelfPlayConfig)
    config.__setstate__(payload)
    assert config == source
    assert config.engine_rules == "ligungi"
    assert config.virtual_loss_batch_full == 0


def test_a_29_field_payload_round_trips_ligungi() -> None:
    """A pre-KOM-1296 (29-field) payload is a LEGACY arm now, and still reads.

    Built by truncating ``_config_getstate``'s current (40-field) output to
    its first 29 values: the prefix a pre-KOM-1296 parent actually sent is
    identical to this build's own values for those fields, so the truncation
    IS that era's payload, restored with the random-opening knobs at their
    defaults.
    """
    source = _selfplay(engine_rules="ligungi", virtual_loss_batch_full=8)
    payload = _config_getstate(source)[:29]
    assert len(payload) == 29, "the pre-KOM-1296 shape is now a legacy arm"
    assert payload[-2] == "ligungi", "engine_rules is the second-to-last slot"
    assert payload[-1] == 8, "virtual_loss_batch_full is the last positional slot"

    config = SelfPlayConfig.__new__(SelfPlayConfig)
    config.__setstate__(payload)
    assert config == source
    assert config.engine_rules == "ligungi"
    assert config.virtual_loss_batch_full == 8


@pytest.mark.parametrize("n", [19, 21, 25, 27, 28])
def test_a_legacy_length_payload_restores_legacy(n: int) -> None:
    """A payload from before this field existed is read as the rules it played.

    ``_LEGACY_STATE_FIELDS`` (19), ``_KOM223_STATE_FIELDS`` (21),
    ``_KOM249_STATE_FIELDS`` (25), ``_KOM254_STATE_FIELDS`` (27) and
    ``_KOM1224_PRE_STATE_FIELDS`` (28) are every length a parent predating
    ``virtual_loss_batch_full`` could have pickled -- each restored as
    ``"legacy"``/``0``, which is the only rules and width such a run could
    have played (design PHASE 1: nothing before this ticket could select
    LIGUNGI or batch a leaf).

    Truncating a real, fully-populated payload rather than hand-typing one:
    the prefix of field values a parent at that era actually sent is
    identical to this build's own values for those same fields, so the
    truncation IS a legacy payload of that length.
    """
    source = _selfplay()
    full = _config_getstate(source)
    truncated = full[:n]

    config = SelfPlayConfig.__new__(SelfPlayConfig)
    config.__setstate__(truncated)
    assert config.engine_rules == "legacy"
    assert config.virtual_loss_batch_full == 0
    assert config == source, (
        "every field the truncated payload DID carry survives transport "
        "unchanged, and every field it predates is restored at the default "
        "`source` already carries"
    )


def test_a_payload_of_an_unknown_length_is_refused_naming_every_arm() -> None:
    """The message names all five legacy arms and the current one.

    Pinned because it is what an operator reads when a respawn fails: the
    numbers in it ARE the whole transport contract.
    """
    config = SelfPlayConfig.__new__(SelfPlayConfig)
    with pytest.raises(
        ValueError,
        match=r"45 field values \(or the legacy 42, 41, 40, 39, 34, 29, 28, 27, 25, 21 or 19\), got 26",
    ):
        config.__setstate__(_config_getstate(_selfplay())[:26])


# ---------------------------------------------------------------------------
# KOM-1224: virtual_loss_batch_full, appended after engine_rules in its turn.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [1, -2, 2.5, True, "8"])
def test_an_invalid_virtual_loss_batch_full_is_refused(bad: Any) -> None:
    """A batch of one leaf is not a second algorithm (KOM-1224 design §5, F15).

    ``True`` is refused despite ``bool`` being a subclass of ``int``, and ``2.5``
    despite being integral-valued: the rule is ``type(b) is int``, not
    ``isinstance``.
    """
    with pytest.raises(ValueError, match="virtual_loss_batch"):
        _selfplay(virtual_loss_batch_full=bad)


def test_the_run_level_identity_carries_the_full_moves_token() -> None:
    """``SelfPlayConfig.search_identity`` is the RUN-level identity (§5): a
    nonzero ``virtual_loss_batch_full`` suffixes both ids with ``_vl1full{B}``,
    never ``_vl1b{B}`` -- that spelling is the per-search identity only."""
    off = _selfplay()
    assert off.search_identity.decision_id == "gumbel_sh_survivor_v1"
    assert off.virtual_loss_batch_full == 0

    on = _selfplay(virtual_loss_batch_full=8)
    assert on.search_identity.decision_id == "gumbel_sh_survivor_v1_vl1full8"
    assert on.search_identity.target_id == "completed_q_full_legal_v1_vl1full8"
    assert on.search_identity.virtual_loss_batch == 8
    assert on.search_identity.virtual_loss_scope == "full_moves"
