"""Loader for the owner-supplied ligungi oracle fixtures (KOM-1125 O1/O1b).

Two goldens live under ``tests/engine/goldens/``:

- ``ligungi_oracle.json`` (schema ``ligungi-oracle/1``): positions with a
  Komugi FEN plus the komugi-vs-ligungi legal-move divergence, each move
  spelled in the canonical form documented by the file's own
  ``canonicalMoveFormat`` field (``M:<from>><to>:<move|stack|capture>[^tiers]``
  for board moves, ``D:<role>@<square>[^tiers][+done]`` for drops).
- ``rules_c_sample.json`` (schema ``rules-c-sample/1``): real campaign
  play-phase positions with pseudo/kept/valid-mask move counts.

Both are pinned by sha256 so a silent regeneration upstream fails loudly
instead of quietly changing what the tests assert against.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, cast

from komugi.engine.action_encoding import (
    A0_START,
    A1_START,
    B_START,
    C_START,
    PIECE_TYPES,
    sel_from_captured,
    sq_index,
)
from komugi.engine.fen import parse_fen

GOLDENS_DIR = Path(__file__).parent / "goldens"

LIGUNGI_ORACLE_PATH = GOLDENS_DIR / "ligungi_oracle.json"
LIGUNGI_ORACLE_SHA256 = (
    "602d2f32cbd7520a2ad373c697db20bb494367362ea323736e7eeeae83b91010"
)

RULES_C_SAMPLE_PATH = GOLDENS_DIR / "rules_c_sample.json"
RULES_C_SAMPLE_SHA256 = (
    "08c56114eaf76c032c9b32a1ab6a73a32e58688eb3881ba6bb7d6f9c6e0fa4f5"
)


def _load_pinned(path: Path, expected_sha256: str) -> Any:
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    assert actual == expected_sha256, (
        f"{path.name} sha256 mismatch: expected {expected_sha256}, got {actual} "
        "(fixture was regenerated without updating the pin)"
    )
    return json.loads(raw)


def load_ligungi_oracle() -> dict[str, Any]:
    """Return the parsed, sha256-verified ``ligungi_oracle.json``."""
    return cast(
        "dict[str, Any]", _load_pinned(LIGUNGI_ORACLE_PATH, LIGUNGI_ORACLE_SHA256)
    )


def load_rules_c_sample() -> dict[str, Any]:
    """Return the parsed, sha256-verified ``rules_c_sample.json``."""
    return cast(
        "dict[str, Any]",
        _load_pinned(RULES_C_SAMPLE_PATH, RULES_C_SAMPLE_SHA256),
    )


def targeted_archer_records() -> list[dict[str, Any]]:
    """Return the oracle records whose id contains ``targeted-archer``.

    These are the 18 positions built specifically to exercise ligungi rule
    (2) (archer diagonal blocking): a tier-2 archer against a 3-high tower
    at the (2,2) checkpoint, both colours and both lateral signs.
    """
    oracle = load_ligungi_oracle()
    records = cast("list[dict[str, Any]]", oracle["records"])
    return [r for r in records if "targeted-archer" in r["id"]]


def targeted_betrayal_records() -> list[dict[str, Any]]:
    """Return the oracle records whose id contains ``targeted-betrayal``.

    These are the 32 positions built specifically to exercise ligungi rule
    (3) (betrayal all-or-nothing): a tactician tsuke onto a tower holding
    one or two enemy types, with the mover's hand holding enough of some
    but not all of them.
    """
    oracle = load_ligungi_oracle()
    records = cast("list[dict[str, Any]]", oracle["records"])
    return [r for r in records if "targeted-betrayal" in r["id"]]


def self_exposure_checkmate_claim_records() -> list[dict[str, Any]]:
    """Return the oracle records classified ``self_exposure_checkmate_claim`` (34).

    Each is a ``kind == "position"`` record whose ``komugi.komugiOnly`` list
    (LEGACY-legal moves absent from ``ligungi.legal``) names at least one move
    that leaves the mover's own marshal attacked after being played -- rule
    (1)'s self-exposure filter -- in a position where LEGACY's own escape
    check could be fooled into calling a resulting position a checkmate claim
    (KOM-1109's false-mate class; see ``tests/engine/test_false_mate.py``).
    KOM-1129 AC5 uses them to show the claim id is absent from the LIGUNGI
    mask, that playing it raises, and that the opponent can capture the
    marshal afterward.
    """
    oracle = load_ligungi_oracle()
    records = cast("list[dict[str, Any]]", oracle["records"])
    return [r for r in records if "self_exposure_checkmate_claim" in r["classes"]]


def exact_match_position_records() -> list[dict[str, Any]]:
    """Return oracle ``kind == "position"`` records usable for an exact
    legal-set match against rules=2.

    A record qualifies iff its divergence ``classes`` are a subset of
    ``{"archer_blocking", "betrayal_partial"}`` (the empty list, "none",
    included) — i.e. none of its komugi/ligungi divergence comes from a
    rule this unit (or U1) does not implement (self_exposure, repetition_key,
    false_checkmate, stalemate_scoring, insufficient_material are all rules
    1/4/5, not rule 2/3). Mixing one of those in would make the oracle's
    ``ligungi.legal`` list diverge from rules=2 for a reason this unit
    cannot fix, which is exactly the kind of gap an observed-count pin would
    paper over instead of excluding (KOM-1106 lesson).
    """
    oracle = load_ligungi_oracle()
    records = cast("list[dict[str, Any]]", oracle["records"])
    allowed = {"archer_blocking", "betrayal_partial"}
    return [
        r
        for r in records
        if r["kind"] == "position" and set(r["classes"]) <= allowed
    ]


def sequence_records() -> list[dict[str, Any]]:
    """Return the oracle's 34 ``kind == "sequence"`` records.

    KOM-1129's rule-(5) proof (design 1.4): each record is a starting
    ``komugiFen`` plus a ``moves`` list of canonical move strings (``M:``
    board moves and, in general, ``D:`` drops with an optional ``+done`` --
    the same two forms ``canonical_move_to_action_id`` already decodes --
    though none of the 34 records happen to use a drop) that replay to a
    fourfold-repetition terminal at ``ligungi.terminalPly``.
    """
    oracle = load_ligungi_oracle()
    records = cast("list[dict[str, Any]]", oracle["records"])
    return [r for r in records if r["kind"] == "sequence"]


def play_phase_positions() -> list[dict[str, Any]]:
    """Return the ``rows`` of real campaign play-phase positions."""
    sample = load_rules_c_sample()
    return cast("list[dict[str, Any]]", sample["rows"])


def all_position_records() -> list[dict[str, Any]]:
    """Return every oracle ``kind == "position"`` record, unfiltered.

    KOM-1129 AC2 needs every position record (1408), not the rules=1 differential's eligible
    subset (:func:`rule1_oracle_position_records` excludes the
    ``standaloneDone`` records) -- a terminal verdict is a property of the
    position regardless of whether U3b's legal-set differential could use it.
    """
    oracle = load_ligungi_oracle()
    records = cast("list[dict[str, Any]]", oracle["records"])
    return [r for r in records if r["kind"] == "position"]


def rule1_oracle_position_records() -> list[dict[str, Any]]:
    """Return oracle ``kind == "position"`` records usable for the rules=1
    exact legal-set differential (KOM-1128, U3b; design 4.3): every record
    EXCEPT those whose ``ligungi.standaloneDone`` flag is set (KOM-1105 m1
    non-goal -- draft-finish-standalone positions this unit does not model).
    Unlike ``exact_match_position_records`` (U1's rules=2 comparison, which
    must additionally exclude every unimplemented-rule divergence class),
    this is NOT filtered by ``classes``: the draft positions among these
    records are included on purpose (rule (1) never applies during the
    draft, so their ``ligungi.legal`` must equal the unfiltered pseudo set --
    the "draft unfiltered" acceptance item), and any record whose only
    divergence class is ``repetition_key`` has 0 single-position legal-set
    diffs anyway (repetition does not affect move legality).
    """
    oracle = load_ligungi_oracle()
    records = cast("list[dict[str, Any]]", oracle["records"])
    return [
        r
        for r in records
        if r["kind"] == "position" and not r["ligungi"]["standaloneDone"]
    ]


def oracle_play_positions() -> list[dict[str, Any]]:
    """Return every non-draft ``ligungi_oracle.json`` record as ``{id, fen}``.

    1408 records are ``kind == "position"`` (93 of them in the draft
    phase) and 34 are ``kind == "sequence"`` (none drafting) — 1349
    non-draft records in total (KOM-1140 review F1b/F5: the twin and the
    mask==record parity test must see every play-phase oracle position,
    not just rules_c_sample).
    """
    oracle = load_ligungi_oracle()
    records = cast("list[dict[str, Any]]", oracle["records"])
    out: list[dict[str, Any]] = []
    for r in records:
        fen = cast(str, r["komugiFen"])
        drafting = parse_fen(fen)["drafting"]
        if drafting["b"] or drafting["w"]:
            continue
        out.append({"id": r["id"], "fen": fen})
    return out


# ---------------------------------------------------------------------------
# Canonical move string -> cymovegen action id
#
# The board-move ``M:`` form (KOM-1125/1126/1140) plus the drop ``D:`` form
# (KOM-1128, U3b: the rules=1 oracle differential's legal set includes
# arata, not just board moves). Unparsed forms raise ValueError rather than
# guess at an encoding.
# ---------------------------------------------------------------------------

_CANONICAL_MOVE_RE = re.compile(
    r"^M:(\d-\d)>(\d-\d):(move|capture|stack)(?:\^(\d+))?$"
)
_CANONICAL_DROP_RE = re.compile(
    r"^D:([a-z_]+)@(\d-\d)(?:\^(\d+))?(\+done)?$"
)


def canonical_move_to_action_id(move: str) -> int:
    """Convert a canonical ``M:<from>><to>:<kind>[^tiers]`` or
    ``D:<role>@<square>[^tiers][+done]`` string to an action id.

    ``move`` and ``capture`` share the no-stack block (A0) regardless of
    which one fired, matching ``action_encoding.encode_cython_move``.  A
    bare ``stack`` (no ``^tiers``) is the plain tsuke, selector 0; a
    ``stack^<tiers>`` selects the tower tiers named (1-based digits) as the
    betrayed set. A drop's only convertible enemy sits at tier 1 (the target
    tower is empty or friendly on top), so ``^1`` is the only tier suffix a
    drop can carry and always means ``bsel = 1``; ``+done`` selects block C
    (draft-finish) over block B.
    """
    dm = _CANONICAL_DROP_RE.match(move)
    if dm is not None:
        role, sq_s, tiers, done = dm.groups()
        piece_idx = _ORACLE_ROLE_NAMES.index(role)
        to_sq = sq_index(sq_s)
        bsel = 1 if tiers else 0
        plane = piece_idx * 2 + bsel
        start = C_START if done else B_START
        return start + plane * 81 + to_sq

    m = _CANONICAL_MOVE_RE.match(move)
    if m is None:
        raise ValueError(f"unparsed canonical move form: {move!r}")
    from_sq_s, to_sq_s, kind, tiers = m.groups()
    from_sq = sq_index(from_sq_s)
    to_sq = sq_index(to_sq_s)

    if kind in ("move", "capture"):
        return A0_START + from_sq * 81 + to_sq

    sel = 0
    if tiers:
        for digit in tiers:
            sel |= 1 << (int(digit) - 1)
    return A1_START + (from_sq * 4 + sel) * 81 + to_sq


# ---------------------------------------------------------------------------
# Engine move -> canonical move string (the inverse direction of
# ``canonical_move_to_action_id``, needed for KOM-1126's exact legal-set
# comparisons against the oracle's ``ligungi.legal``/``komugi.komugiOnly``
# string lists). Two encoders, one per engine: cymovegen's move-record dict
# (int fields, 0-based ranks/files) and move_gen.py's move dict (string
# fields, 1-based ranks/files baked into "r-f[-tier]" strings).
# ---------------------------------------------------------------------------

#: Move-type codes, mirrored from cymovegen's ``MT_*`` / action_encoding's
#: ``_MT_*`` (both hardcode the same ints with a "must match" comment; this
#: is the same mirror, one level further out).
_MT_ROUTE, _MT_TSUKE, _MT_CAPTURE, _MT_BETRAY, _MT_ARATA = 0, 1, 2, 3, 4

#: The oracle's drop "role" names, in ``PIECE_TYPES`` (Komugi type-index)
#: order. This is NOT ``komugi.engine.utils.piece``'s English naming (which
#: calls index 2/3/4 "lieutenant_general"/"major_general"/"warrior") — the
#: ligungi reference names them "lieutenant"/"major"/"samurai"
#: instead, confirmed against every role string the oracle actually emits.
_ORACLE_ROLE_NAMES: list[str] = [
    "marshal",
    "general",
    "lieutenant",
    "major",
    "samurai",
    "lancer",
    "rider",
    "spy",
    "fortress",
    "soldier",
    "cannon",
    "archer",
    "musketeer",
    "tactician",
]
_KANJI_TO_ORACLE_ROLE: dict[str, str] = dict(zip(PIECE_TYPES, _ORACLE_ROLE_NAMES))


def _tier_digits(sel: int) -> str:
    """Ascending tier digits ("", "1", "2" or "12") for a conversion selector."""
    return "".join(str(bit + 1) for bit in range(2) if sel & (1 << bit))


def cython_record_to_canonical(move: dict[str, Any]) -> str:
    """Encode a cymovegen move-record dict into the oracle's canonical form.

    Mirrors the oracle's ``canonicalMoveFormat``: ``M:<from>><to>:<move|
    stack|capture>[^tiers]`` for board moves, ``D:<role>@<square>[^tiers]
    [+done]`` for drops.
    """
    mt = move["move_type"]
    to_r, to_f = move["to_r"] + 1, move["to_f"] + 1

    if mt == _MT_ARATA:
        role = _ORACLE_ROLE_NAMES[move["piece_type_index"]]
        sel = sel_from_captured(move["captured"])
        suffix = f"^{_tier_digits(sel)}" if sel else ""
        done = "+done" if move["draft_finished"] else ""
        return f"D:{role}@{to_r}-{to_f}{suffix}{done}"

    from_r, from_f = move["from_r"] + 1, move["from_f"] + 1
    if mt == _MT_ROUTE:
        kind = "move"
    elif mt == _MT_CAPTURE:
        kind = "capture"
    else:
        kind = "stack"
    sel = sel_from_captured(move["captured"]) if mt == _MT_BETRAY else 0
    suffix = f"^{_tier_digits(sel)}" if sel else ""
    return f"M:{from_r}-{from_f}>{to_r}-{to_f}:{kind}{suffix}"


def move_gen_move_to_canonical(move: dict[str, Any]) -> str:
    """Encode a ``move_gen.py`` move dict into the oracle's canonical form.

    See ``cython_record_to_canonical`` for the format; this is the same
    encoding over move_gen's string-keyed move dict instead of cymovegen's
    int-keyed record.
    """
    mt = move["type"]
    to_r, to_f = (int(p) for p in move["to"].split("-")[:2])

    if mt == "arata":
        role = _KANJI_TO_ORACLE_ROLE[move["piece"]]
        sel = sel_from_captured(move["captured"])
        suffix = f"^{_tier_digits(sel)}" if sel else ""
        done = "+done" if move["draftFinished"] else ""
        return f"D:{role}@{to_r}-{to_f}{suffix}{done}"

    from_r, from_f = (int(p) for p in move["from"].split("-")[:2])
    if mt == "route":
        kind = "move"
    elif mt == "capture":
        kind = "capture"
    else:
        kind = "stack"
    sel = sel_from_captured(move["captured"]) if mt == "betray" else 0
    suffix = f"^{_tier_digits(sel)}" if sel else ""
    return f"M:{from_r}-{from_f}>{to_r}-{to_f}:{kind}{suffix}"
