"""KOM-1356, Change A: the draft-end lambda-return ``G`` in ``draft_outcome``.

The design (section 2, ``docs/design/draft-study-20261212/stage2/design.md``)
and the ticket's fixture (``tickets/KOM-1356.md``): seven rows, White wins.
Rows 0-2 are in the draft (``to_play`` 0, 1, 0); rows 3-6 are past it
(``to_play`` 1, 0, 1, 0), each carrying its own searched ``root_wdl`` (mover
frame). At the default ``draft_return_half_life`` (``H``) ``0.0``,
``draft_outcome`` stays the copy of ``wdl_target`` it is today, byte for
byte; at ``H > 0`` and not excluded, every draft row's ``draft_outcome``
becomes the draft-end lambda-return instead.

``PendingRow`` and ``finalize_rows`` fixtures are shared with
``test_worker_unit`` (the plain-row builder) and ``test_early_finish_worker``
(the worker harness, for the one end-to-end node) rather than copied, by the
precedent of ``test_kom245_adjudication.py``.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import torch

from komugi.config import SelfPlayConfig, _config_getstate
from komugi.search.gumbel import GumbelSearch
from komugi.selfplay import worker as worker_module
from komugi.selfplay.early_finish import recompute_early_finish
from komugi.selfplay.inference import NetEval
from komugi.selfplay.worker import CapAdjudication, PendingRow, finalize_rows

import test_early_finish_worker as _efw
from test_early_finish_worker import _RUN_SEED, _knobs, _play
from test_worker_unit import _empty_control, _pending

_ROOT_WDLS: tuple[tuple[float, float, float], ...] = (
    (0.2, 0.3, 0.5),
    (0.6, 0.2, 0.2),
    (0.1, 0.1, 0.8),
    (0.9, 0.05, 0.05),
)
"""``root_wdl`` of rows 3-6, mover frame (the ticket's fixture)."""

_G_WHITE_H1: tuple[float, float, float] = (0.61875, 0.215625, 0.165625)
_G_WHITE_H16: tuple[float, float, float] = (0.9510634, 0.0265881, 0.0223485)


def _seven_rows() -> list[PendingRow]:
    """The U1 fixture: 3 draft rows then 4 post-draft rows, White wins."""
    rows = [
        _pending(0, 0, in_draft=True),
        _pending(1, 1, in_draft=True),
        _pending(2, 0, in_draft=True),
        _pending(3, 1, in_draft=False),
        _pending(4, 0, in_draft=False),
        _pending(5, 1, in_draft=False),
        _pending(6, 0, in_draft=False),
    ]
    for offset, wdl in enumerate(_ROOT_WDLS):
        rows[3 + offset] = dataclasses.replace(
            rows[3 + offset], root_wdl=np.array(wdl, dtype=np.float32)
        )
    return rows


def _white_wins() -> npt.NDArray[np.uint8]:
    return np.array([1, 0, 0], dtype=np.uint8)


def test_draft_return_h1_literal() -> None:
    """``H=1``: the lambda-return is almost all its most recent term."""
    rows = _seven_rows()
    samples = finalize_rows(
        rows, _white_wins(), _empty_control(), len(rows), 0,
        draft_return_half_life=1.0,
    )  # fmt: skip
    for i in (0, 2):
        assert samples[i]["draft_outcome"].numpy().tolist() == pytest.approx(
            _G_WHITE_H1, abs=1e-6
        )
    assert samples[1]["draft_outcome"].numpy().tolist() == pytest.approx(
        _G_WHITE_H1[::-1], abs=1e-6
    )
    for i in range(3, 7):
        assert samples[i]["draft_outcome"].numpy().tolist() == [0.0, 0.0, 0.0]
    assert [samples[i]["wdl_target"].numpy().tolist() for i in range(7)] == [
        [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0],
    ]  # fmt: skip


def test_draft_return_h16_literal() -> None:
    """``H=16``: the lambda-return leans on the whole post-draft tail."""
    rows = _seven_rows()
    samples = finalize_rows(
        rows, _white_wins(), _empty_control(), len(rows), 0,
        draft_return_half_life=16.0,
    )  # fmt: skip
    for i in (0, 2):
        assert samples[i]["draft_outcome"].numpy().tolist() == pytest.approx(
            _G_WHITE_H16, abs=1e-6
        )
    assert samples[1]["draft_outcome"].numpy().tolist() == pytest.approx(
        _G_WHITE_H16[::-1], abs=1e-6
    )


def test_draft_return_off_is_copy() -> None:
    """``H=0`` (the default) is byte-identical to a call with no new kwargs."""
    rows = _seven_rows()
    outcome, control = _white_wins(), _empty_control()
    baseline = finalize_rows(rows, outcome, control, len(rows), 0)
    off = finalize_rows(
        rows, outcome, control, len(rows), 0,
        draft_return_half_life=0.0, draft_return_excluded=False,
    )  # fmt: skip
    assert len(off) == len(baseline)
    for a, b in zip(baseline, off, strict=True):
        assert set(a) == set(b)
        for key in a:
            assert torch.equal(a[key], b[key]), key


def test_draft_return_excluded_is_copy() -> None:
    """An excluded game keeps the copy however large ``H`` is."""
    rows = _seven_rows()
    samples = finalize_rows(
        rows, _white_wins(), _empty_control(), len(rows), 0,
        draft_return_half_life=16.0, draft_return_excluded=True,
    )  # fmt: skip
    for i, row in enumerate(rows):
        if row.in_draft:
            assert torch.equal(samples[i]["draft_outcome"], samples[i]["wdl_target"])


def test_draft_return_nan_refused() -> None:
    """A non-finite ``root_wdl`` past the draft end is refused only at ``H>0``."""
    rows = _seven_rows()
    rows[4] = dataclasses.replace(
        rows[4], root_wdl=np.array([float("nan"), 0.0, 0.0], dtype=np.float32)
    )
    with pytest.raises(ValueError):
        finalize_rows(
            rows, _white_wins(), _empty_control(), len(rows), 0,
            draft_return_half_life=16.0,
        )  # fmt: skip
    finalize_rows(
        rows, _white_wins(), _empty_control(), len(rows), 0,
        draft_return_half_life=0.0,
    )  # fmt: skip


def test_draft_return_missing_root_wdl_refused() -> None:
    """A missing ``root_wdl`` past the draft end is refused, naming its ply."""
    rows = _seven_rows()
    rows[5] = dataclasses.replace(rows[5], root_wdl=None)
    with pytest.raises(ValueError, match="ply 5"):
        finalize_rows(
            rows, _white_wins(), _empty_control(), len(rows), 0,
            draft_return_half_life=16.0,
        )  # fmt: skip
    samples = finalize_rows(
        rows, _white_wins(), _empty_control(), len(rows), 0,
        draft_return_half_life=0.0,
    )  # fmt: skip
    for i, row in enumerate(rows):
        if row.in_draft:
            assert torch.equal(samples[i]["draft_outcome"], samples[i]["wdl_target"])


def test_draft_return_game_ends_in_draft() -> None:
    """``m=0`` gives ``G=Z`` exactly: the game's whole record is draft rows."""
    rows = _seven_rows()[:3]
    samples = finalize_rows(
        rows, _white_wins(), _empty_control(), len(rows), 0,
        draft_return_half_life=16.0,
    )  # fmt: skip
    for sample in samples:
        assert torch.equal(sample["draft_outcome"], sample["wdl_target"])


def test_draft_return_row0_black_literal() -> None:
    """F1 (kom1356-impl-review): the White-frame swap must fire on Z even when
    row 0 is Black's move (a random-opening or odd-length book prefix)."""
    rows = [
        _pending(1, 1, in_draft=True),
        _pending(2, 0, in_draft=True),
        _pending(3, 0, in_draft=False),
        _pending(4, 1, in_draft=False),
    ]
    root_wdls = ((0.2, 0.3, 0.5), (0.6, 0.2, 0.2))
    for offset, wdl in enumerate(root_wdls):
        rows[2 + offset] = dataclasses.replace(
            rows[2 + offset], root_wdl=np.array(wdl, dtype=np.float32)
        )
    samples = finalize_rows(
        rows, np.array([1, 0, 0], dtype=np.uint8), _empty_control(), 5, 0,
        draft_return_half_life=1.0,
    )  # fmt: skip
    want_white = (0.4, 0.2, 0.4)
    assert samples[1]["draft_outcome"].numpy().tolist() == pytest.approx(
        want_white, abs=1e-6
    )
    assert samples[0]["draft_outcome"].numpy().tolist() == pytest.approx(
        want_white[::-1], abs=1e-6
    )


def test_draft_return_cap_adjudicated_literal() -> None:
    """F2 (kom1356-impl-review): Z must carry the soft cap-adjudication label,
    not the raw draw one-hot."""
    rows = [_pending(0, 0, in_draft=True), _pending(1, 1, in_draft=False)]
    rows[1] = dataclasses.replace(
        rows[1], root_wdl=np.array((0.3, 0.4, 0.3), dtype=np.float32)
    )
    samples = finalize_rows(
        rows, np.array([0, 0, 1], dtype=np.uint8), _empty_control(), 2, 0,
        cap_adjudication=CapAdjudication(mode="material", p_max=0.8, d_full=8),
        final_material=(10, 5), capped=True, draft_return_half_life=1.0,
    )  # fmt: skip
    assert samples[0]["wdl_target"].numpy().tolist() == pytest.approx(
        (0.5, 0.5, 0.0), abs=1e-6
    )
    assert samples[0]["draft_outcome"].numpy().tolist() == pytest.approx(
        (0.4, 0.45, 0.15), abs=1e-6
    )


def test_draft_return_state_fields() -> None:
    """``SelfPlayConfig.draft_return_half_life``: default, transport, range."""
    default = SelfPlayConfig(workers=1, process_batch_size=1)
    assert default.draft_return_half_life == 0.0

    source = SelfPlayConfig(
        workers=1, process_batch_size=1, draft_return_half_life=16.0
    )
    payload = _config_getstate(source)
    assert len(payload) == 45

    pre = SelfPlayConfig.__new__(SelfPlayConfig)
    pre.__setstate__(payload[:40])
    assert pre.draft_return_half_life == 0.0

    restored = SelfPlayConfig.__new__(SelfPlayConfig)
    restored.__setstate__(payload)
    assert restored.draft_return_half_life == 16.0
    assert restored == source

    for bad in (-1.0, 0.5, 65.0, float("nan")):
        with pytest.raises(ValueError, match="draft_return_half_life"):
            SelfPlayConfig(
                workers=1, process_batch_size=1, draft_return_half_life=bad
            )


def test_worker_draft_return_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker wiring: ``root_wdl`` capture and the ``excluded`` call site.

    One drafted game, the same seeds, ``H=0`` vs ``H=16``: every column the
    search and the play loop decide stays identical, and only the draft rows'
    ``draft_outcome`` moves -- and moves away from ``wdl_target`` (T10): a
    worker that silently ignored ``H`` would pass every assertion below but
    the last two.
    """
    off = _play(tmp_path / "h0", _knobs(draft_return_half_life=0.0), monkeypatch)
    on = _play(tmp_path / "h16", _knobs(draft_return_half_life=16.0), monkeypatch)

    for key in ("action", "policy_target", "wdl_target", "root_value"):
        off_values = [row[key].numpy().tolist() for row in off]
        on_values = [row[key].numpy().tolist() for row in on]
        assert off_values == on_values, key

    def _draft_indices(rows: list[dict[str, torch.Tensor]]) -> set[int]:
        return {
            i
            for i, row in enumerate(rows)
            if float(row["draft_outcome"].sum().item()) > 0.5
        }

    off_draft = _draft_indices(off)
    on_draft = _draft_indices(on)
    assert off_draft == on_draft
    assert off_draft, "the fixture game must have at least one draft row"

    for i in on_draft:
        total = float(on[i]["draft_outcome"].sum().item())
        assert total == pytest.approx(1.0, abs=1e-5)
        diff = float((on[i]["draft_outcome"] - on[i]["wdl_target"]).abs().max())
        assert diff > 0.01

    g = next(
        g
        for g in range(64)
        if recompute_early_finish(_RUN_SEED, 1, 0, g, prob=0.25) is not None
    )
    planned = _play(
        tmp_path / "plan",
        _knobs(draft_return_half_life=16.0, early_finish_prob=0.25),
        monkeypatch,
        g,
    )
    for row in planned:
        if float(row["draft_outcome"].sum().item()) > 0.5:
            assert torch.equal(row["draft_outcome"], row["wdl_target"])


def test_worker_draft_return_captures_root_wdl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F3 (kom1356-impl-review): the worker's captured ``root_wdl`` is pinned
    to each ply's own ``SearchResult.root_wdl``, mover frame -- not a
    different readout and not the opposite frame."""

    class _Asym(_efw._ShuBoostEvaluator):
        def evaluate(
            self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
        ) -> NetEval:
            e = super().evaluate(obs, legal)
            rows = int(obs.shape[0])
            return NetEval(
                policy_logits=e.policy_logits,
                wdl=np.tile(
                    np.asarray((0.5, 0.2, 0.3), dtype=np.float32), (rows, 1)
                ),
                moves_left=e.moves_left,
            )

    monkeypatch.setattr(_efw, "_ShuBoostEvaluator", _Asym)

    results: list[Any] = []
    real_search = GumbelSearch.search

    def _spy_search(self: Any, state: Any) -> Any:
        result = real_search(self, state)
        results.append(result)
        return result

    monkeypatch.setattr(GumbelSearch, "search", _spy_search)

    captured_rows: list[list[PendingRow]] = []
    real_finalize = worker_module.finalize_rows

    def _spy_finalize(
        rows: list[PendingRow], *args: Any, **kwargs: Any
    ) -> list[dict[str, torch.Tensor]]:
        captured_rows.append(list(rows))
        return real_finalize(rows, *args, **kwargs)

    monkeypatch.setattr(worker_module, "finalize_rows", _spy_finalize)

    _play(tmp_path, _knobs(draft_return_half_life=16.0), monkeypatch)

    assert len(captured_rows) == 1
    rows = captured_rows[0]
    assert len(rows) == len(results)
    for row, result in zip(rows, results, strict=True):
        assert row.root_wdl is not None
        assert row.root_wdl.tobytes() == result.root_wdl.tobytes()

    nonvacuous = False
    for result in results:
        root = np.asarray(result.root_wdl, dtype=np.float64)
        played = np.asarray(result.played_wdl, dtype=np.float64)
        reversed_root = root[::-1]
        if (
            not np.array_equal(root, played)
            and not np.array_equal(root, reversed_root)
            and float(np.max(np.abs(root - reversed_root))) > 1e-4
        ):
            nonvacuous = True
    assert nonvacuous, "the fixture must exercise at least one asymmetric root_wdl"


def test_worker_passes_float_half_life(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F4 (kom1356-impl-review): the worker's ``finalize_rows`` call site casts
    an int ``draft_return_half_life`` (one the config accepts) to float."""
    received: list[Any] = []
    real_finalize = worker_module.finalize_rows

    def _spy_finalize(
        *args: Any, **kwargs: Any
    ) -> list[dict[str, torch.Tensor]]:
        received.append(kwargs["draft_return_half_life"])
        return real_finalize(*args, **kwargs)

    monkeypatch.setattr(worker_module, "finalize_rows", _spy_finalize)

    _play(tmp_path, _knobs(draft_return_half_life=16), monkeypatch)

    assert received
    for value in received:
        assert type(value) is float
        assert value == 16.0
