"""KOM-1419 (KOM-1410 design revision 4, section 2): short-term value targets under a separate draft net.

With ``draft_value_routed`` a draft row's search value is the draft net's, so a ``short_term_value`` lookup whose row
``h`` plies later is still in the draft takes the game's result ``z`` instead, exactly as a lookup past the end does.
Off (the default) is today's behaviour byte for byte.

Fixture: ten rows, White wins. Rows 0-5 are in the draft (movers W B W B W W: Black finished first, so White placed
twice); rows 6-9 are past it (B W B W). Root values are exact in float32 (two repeat: -0.25 and 0.125).
A second, 80-row fixture (rows 0-69 in the draft) reaches in-range draft rows at h = 16 and h = 64 (KOM-1419 review finding 1).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch

from komugi.selfplay.records import SHORT_TERM_HORIZONS
from komugi.selfplay.worker import PendingRow, finalize_rows

from test_worker_unit import _empty_control, _pending

_TO_PLAY: tuple[int, ...] = (0, 1, 0, 1, 0, 0, 1, 0, 1, 0)
_ROOT: tuple[float, ...] = (0.125, -0.25, 0.375, -0.5, 0.625, 0.75, -0.875, 0.5, -0.25, 0.125)
_DRAFT_ROWS: int = 6

_OFF_H4: tuple[float, ...] = (0.625, -0.75, 0.875, -0.5, 0.25, 0.125, -1.0, 1.0, -1.0, 1.0)
"""h = 4 today: rows 0-5 read row i+4 (flipped when its mover differs); rows 6-9 are past the end, so z."""
_ON_H4: tuple[float, ...] = (1.0, -1.0, 0.875, -0.5, 0.25, 0.125, -1.0, 1.0, -1.0, 1.0)
"""h = 4 routed: rows 0 and 1 land on draft rows 4 and 5, so they take z (+1 for White's row 0, -1 for Black's row 1)."""
_Z: tuple[float, ...] = (1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
"""h = 16 and 64: every lookup is past the end, so z, routed or not."""


def _rows(*, draft: bool = True) -> list[PendingRow]:
    return [
        _pending(i, _TO_PLAY[i], root_value=_ROOT[i], in_draft=draft and i < _DRAFT_ROWS)
        for i in range(len(_TO_PLAY))
    ]


def _white_wins() -> npt.NDArray[np.uint8]:
    return np.array([1, 0, 0], dtype=np.uint8)


def _stv(samples: list[dict[str, torch.Tensor]], slot: int) -> list[float]:
    return [float(s["short_term_value"][slot]) for s in samples]


def test_the_horizons_are_4_16_64() -> None:
    """The fixture's literals assume these horizons."""
    assert tuple(SHORT_TERM_HORIZONS) == (4, 16, 64)


def test_off_is_todays_lookup_literal() -> None:
    """Default: h = 4 reads the row four plies on, draft or not."""
    samples = finalize_rows(_rows(), _white_wins(), _empty_control(), 10, 0)
    assert _stv(samples, 0) == list(_OFF_H4)
    assert _stv(samples, 1) == list(_Z)
    assert _stv(samples, 2) == list(_Z)


def test_routed_lookups_landing_on_draft_rows_take_the_result_literal() -> None:
    """Routed: rows 0 and 1 land on draft rows and take z; rows landing past the draft keep the lookup."""
    samples = finalize_rows(_rows(), _white_wins(), _empty_control(), 10, 0, draft_value_routed=True)
    assert _stv(samples, 0) == list(_ON_H4)
    assert _stv(samples, 1) == list(_Z)
    assert _stv(samples, 2) == list(_Z)


def test_routed_takes_the_result_in_each_rows_own_frame_when_black_wins() -> None:
    """Black wins: the substituted z is -1 for White's row 0 and +1 for Black's row 1."""
    samples = finalize_rows(
        _rows(), np.array([0, 1, 0], dtype=np.uint8), _empty_control(), 10, 0, draft_value_routed=True
    )
    assert _stv(samples, 0)[:2] == [-1.0, 1.0]
    assert _stv(samples, 0)[2:6] == list(_OFF_H4[2:6])


def test_routed_changes_only_short_term_value() -> None:
    """Every other column is identical with the flag on and off."""
    off = finalize_rows(_rows(), _white_wins(), _empty_control(), 10, 0)
    on = finalize_rows(_rows(), _white_wins(), _empty_control(), 10, 0, draft_value_routed=True)
    assert len(on) == len(off)
    for a, b in zip(off, on, strict=True):
        assert set(a) == set(b)
        for key in a:
            if key != "short_term_value":
                assert torch.equal(a[key], b[key]), key


def test_off_default_is_byte_identical_to_an_explicit_false() -> None:
    """The keyword's default changes nothing."""
    base = finalize_rows(_rows(), _white_wins(), _empty_control(), 10, 0)
    off = finalize_rows(_rows(), _white_wins(), _empty_control(), 10, 0, draft_value_routed=False)
    for a, b in zip(base, off, strict=True):
        for key in a:
            assert torch.equal(a[key], b[key]), key


def test_routed_without_draft_rows_is_identical() -> None:
    """A game whose rows are all past the draft is unchanged by the flag."""
    off = finalize_rows(_rows(draft=False), _white_wins(), _empty_control(), 10, 0)
    on = finalize_rows(_rows(draft=False), _white_wins(), _empty_control(), 10, 0, draft_value_routed=True)
    for a, b in zip(off, on, strict=True):
        for key in a:
            assert torch.equal(a[key], b[key]), key


_LONG_N, _LONG_DRAFT = 80, 70
_LONG_TO_PLAY: tuple[int, ...] = tuple((i + (i >= 6)) % 2 for i in range(_LONG_N))
_LONG_ROOT: tuple[float, ...] = tuple(((i + 1) / 128.0) * (-1) ** i for i in range(_LONG_N))


def _long_rows() -> list[PendingRow]:
    return [
        _pending(i, _LONG_TO_PLAY[i], root_value=_LONG_ROOT[i], in_draft=i < _LONG_DRAFT)
        for i in range(_LONG_N)
    ]


def test_routed_reaches_in_range_draft_rows_at_h16_and_h64_literal() -> None:
    """Review finding 1: h = 16 row 53 lands on draft row 69 (z = +1, White's row) and row 54 on row 70 (lookup, same mover:
    +71/128); h = 64 row 5 lands on draft row 69 (z = -1, Black's row) and row 6 on row 70 (lookup, same mover: +71/128)."""
    samples = finalize_rows(_long_rows(), _white_wins(), _empty_control(), _LONG_N, 0, draft_value_routed=True)
    assert float(samples[53]["short_term_value"][1]) == 1.0
    assert float(samples[54]["short_term_value"][1]) == 0.5546875
    assert float(samples[5]["short_term_value"][2]) == -1.0
    assert float(samples[6]["short_term_value"][2]) == 0.5546875
    off = finalize_rows(_long_rows(), _white_wins(), _empty_control(), _LONG_N, 0)
    assert float(off[53]["short_term_value"][1]) == -0.546875
    assert float(off[5]["short_term_value"][2]) == 0.546875


def test_routed_substitutes_zero_on_a_draw() -> None:
    """Review finding 2: the substituted value is the game's value, 0 on a draw, not a win/loss sign."""
    samples = finalize_rows(_rows(), np.array([0, 0, 1], dtype=np.uint8), _empty_control(), 10, 0, draft_value_routed=True)
    assert _stv(samples, 0)[:2] == [0.0, 0.0]
    assert _stv(samples, 0)[2:6] == list(_OFF_H4[2:6])
