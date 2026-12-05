"""KOM-1237, T2: the survey wave through the REAL `make_wave_evaluator` seam.

``test_survey_wave.py`` pins the change at the search level, against the
golden obs-hash stub. This file is the other half: a real
:class:`~komugi.selfplay.worker.SelfPlayWorker`, wired to a real
:func:`~komugi.selfplay.adapter.make_wave_evaluator` seam over a FAKE
``submit_wave`` client that refuses an empty wave -- exactly the shape of the
production :class:`~komugi.selfplay.inference.SlotClient` -- with discovery
on and the engine's turn cap shortened to a few plies.

The turn cap is shortened by patching
:data:`komugi.engine.observation.MAX_TURNS`, as
``tests/search/golden/recorder.py``'s own real-worker golden does, rather
than by subclassing :class:`~komugi.engine.game.Game` the way
``test_selfplay_search_modes.py``'s ``_ShortGame`` does: ``Game.clone()``
(``game.py``) always builds a plain ``Game``, so a subclass override of
``max_turns()`` is read by the persistent root but NOT by the clones the
search makes for the survey and for sequential halving -- which is exactly
where this ticket's empty-wave guard (D2) lives. Patching the module
constant instead is what ``Game.max_turns()``'s own default implementation
reads (``return observation.MAX_TURNS``), so every clone -- the search's
included -- sees the same shortened cap.

The regression this guards (design review B1): at ply ``MAX_TURNS - 1``
every child of every initial candidate is a cap draw, so the whole survey is
terminal and an unguarded implementation would call the wave evaluator with
zero states. The production wave seam refuses that
(``make_wave_evaluator``'s ``answers`` closure, before the client is even
reached) and a worker that raised there exits non-zero, which restarts the
whole shard (``orchestrate.py``). Playing a real game all the way to the cap,
through the real adapter seam, with no exception, is the end-to-end claim
that the in-process search tests cannot make on their own.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final, cast

import numpy as np
import numpy.typing as npt
import pytest

import komugi.engine.observation as observation_mod
from komugi.config import SelfPlayConfig
from komugi.selfplay.adapter import make_wave_evaluator
from komugi.selfplay.inference import NetEval, SlotClient
from komugi.selfplay.records import SCHEMA, num_actions
from komugi.selfplay.worker import SelfPlayWorker, WorkerConfig
from komugi.train.shards import ShardWriter

_SHORT_GAME_PLIES: Final[int] = 6
"""The shortened turn cap, patched into :data:`observation_mod.MAX_TURNS`."""

_RUN_SEED: Final[int] = 20261125

_DISCOVERY_MODES: Final[tuple[str, ...]] = ("root_marshal_v1", "root_win_v1")


class _StubBatchEvaluator:
    """A deterministic :class:`~komugi.selfplay.inference.BatchEvaluator`.

    Used for the worker's scalar seam -- the root, and the forced-move path
    -- exactly as ``test_selfplay_search_modes.py``'s own ``_StubEvaluator``.
    """

    def __init__(self, actions: int) -> None:
        self._actions = actions

    def evaluate(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> NetEval:
        """Return one evaluation per row of `obs`."""
        rows = int(obs.shape[0])
        return NetEval(
            policy_logits=np.zeros((rows, self._actions), dtype=np.float32),
            wdl=np.tile(np.asarray((0.4, 0.2, 0.4), dtype=np.float32), (rows, 1)),
            moves_left=np.zeros(rows, dtype=np.float32),
        )


class _EmptyRefusingWaveClient:
    """A fake `SlotClient`, refusing an empty wave like the real one does.

    ``make_wave_evaluator``'s own ``answers`` closure already refuses an
    empty wave before this client is reached (``adapter.py``), so this
    client's own refusal is a second, independent tripwire: if the search
    ever called the wave seam with zero states, SOMETHING between here and
    the search raises, regardless of which layer's guard is doing the
    catching.
    """

    def __init__(self, actions: int) -> None:
        self._actions = actions
        self.calls = 0
        self.max_wave_seen = 0

    def submit_wave(
        self, obs_rows: npt.NDArray[np.float32], legal_rows: npt.NDArray[np.bool_]
    ) -> list[NetEval]:
        """Answer every row in `obs_rows`, refusing an empty call."""
        n = int(obs_rows.shape[0])
        if n == 0:
            raise ValueError(
                "a wave must carry at least one state: an empty wave would "
                "ring the seam's doorbell for an answer nobody could write"
            )
        self.calls += 1
        self.max_wave_seen = max(self.max_wave_seen, n)
        return [
            NetEval(
                policy_logits=np.zeros(self._actions, dtype=np.float32),
                wdl=np.asarray((0.4, 0.2, 0.4), dtype=np.float32),
                moves_left=np.asarray(0.0, dtype=np.float32),
            )
            for _ in range(n)
        ]


def _play_capped_game(
    directory: Path, discovery_mode: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[int, _EmptyRefusingWaveClient]:
    """Play one game to :data:`_SHORT_GAME_PLIES` through the real adapter seam.

    Returns ``(rows_written, wave_client)``: `rows_written` is one per
    searched ply (``SelfPlayWorker.play_game``'s own contract), so
    ``rows_written == _SHORT_GAME_PLIES`` is exactly "the game reached the
    cap" -- no booking, no seeded prefix, no draft here to shift the count.
    """
    monkeypatch.setattr(observation_mod, "MAX_TURNS", _SHORT_GAME_PLIES)
    directory.mkdir(parents=True, exist_ok=True)
    selfplay = SelfPlayConfig(
        workers=1,
        process_batch_size=1,
        gumbel_m_full=4,
        gumbel_n_full=4,
        gumbel_m_fast=2,
        gumbel_n_fast=2,
        prob_fast=0.5,
        draw_score=0.2,
        games_in_flight=1,
        proof_mode="interval_v1",
        discovery_mode=discovery_mode,
    )
    actions = num_actions()
    writer = ShardWriter(directory, SCHEMA)
    wave_client = _EmptyRefusingWaveClient(actions)
    wave_evaluator = make_wave_evaluator(
        cast(SlotClient, wave_client), selfplay, with_wdl=True
    )
    worker = SelfPlayWorker(
        _StubBatchEvaluator(actions),
        selfplay,
        WorkerConfig(
            worker_id=1,
            incarnation=0,
            run_seed=_RUN_SEED,
            games=1,
            shard_dir=str(directory),
        ),
        writer,
        wave_evaluator,
    )
    try:
        rows = worker.play_game(0)
    finally:
        worker._writer.close()
    return rows, wave_client


@pytest.mark.parametrize("discovery_mode", _DISCOVERY_MODES)
def test_survey_wave_through_the_real_adapter_reaches_the_turn_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, discovery_mode: str
) -> None:
    """A real wave-evaluated, discovery-on game runs to the cap without error.

    The capped final ply makes every survey candidate a turn-cap draw --
    exactly B1's all-terminal case -- and the fake client would raise if the
    search sent it an empty wave there. It never does (D2), so the game
    finishes with no exception and every searched ply wrote its row.
    """
    rows, wave_client = _play_capped_game(
        tmp_path / discovery_mode, discovery_mode, monkeypatch
    )

    assert rows == _SHORT_GAME_PLIES, (
        f"the game did not reach the cap: wrote {rows} rows, expected "
        f"{_SHORT_GAME_PLIES}"
    )
    assert wave_client.calls > 0, "the wave seam was never exercised"
