"""KOM-1359, Change B': the draft-phase Q-gain cap (``draft_c_scale``).

Design section 3.1 item 5 (``docs/design/draft-study-20261212/stage2/
design.md``, unit U4): ``SelfPlayConfig.draft_c_scale`` (default ``1.0``) is
threaded through :meth:`~komugi.selfplay.worker.SelfPlayWorker._gumbel_config`
as :attr:`~komugi.search.gumbel.GumbelConfig.c_scale` while **the mover** is
drafting, and ``1.0`` otherwise -- the same ``in_draft`` bit
:meth:`~komugi.selfplay.worker.SelfPlayWorker._scale_for` reads, never the
disjunction. At the default the composed config is bit-identical to the one
built before the field was threaded at all.

CPU-only, in-process: a stub evaluator, no spawned worker, no GPU. None of the
four tests below plays a move or constructs a :class:`~komugi.engine.game.Game`,
so none needs the advanced-start fixture.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pytest

from komugi.config import SelfPlayConfig, _config_getstate
from komugi.search import gumbel
from komugi.search.gumbel import GumbelConfig, GumbelSearch
from komugi.selfplay.early_finish import EarlyFinish
from komugi.selfplay.inference import NetEval
from komugi.selfplay.records import SCHEMA, num_actions
from komugi.selfplay.worker import SelfPlayWorker, WorkerConfig
from komugi.train.shards import ShardWriter

import komugi.selfplay.worker as wmod
import test_early_finish_worker as h

_RUN_SEED: Final[int] = 20261213


class _StubEvaluator:
    """A deterministic batch evaluator: uniform logits, fixed (w, d, l)."""

    def __init__(self, actions: int) -> None:
        self.actions = actions

    def evaluate(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> NetEval:
        """Return one evaluation per row of `obs`."""
        rows = int(obs.shape[0])
        return NetEval(
            policy_logits=np.zeros((rows, self.actions), dtype=np.float32),
            wdl=np.tile(np.asarray((0.4, 0.2, 0.4), dtype=np.float32), (rows, 1)),
            moves_left=np.zeros(rows, dtype=np.float32),
        )


def _worker(directory: Path, draft_c_scale: float) -> SelfPlayWorker:
    """A worker whose only interesting property is its draft Q-gain cap."""
    directory.mkdir(parents=True, exist_ok=True)
    return SelfPlayWorker(
        _StubEvaluator(num_actions()),
        SelfPlayConfig(
            workers=1,
            process_batch_size=1,
            prob_fast=0.75,
            draw_score=0.2,
            draft_c_scale=draft_c_scale,
        ),
        WorkerConfig(
            worker_id=1,
            incarnation=0,
            run_seed=_RUN_SEED,
            games=1,
            shard_dir=str(directory),
        ),
        ShardWriter(directory, SCHEMA),
    )


def test_gumbel_config_draft_scale(tmp_path: Path) -> None:
    """With ``draft_c_scale`` 0.5, ``c_scale`` is 0.5 in draft, 1.0 otherwise."""
    worker = _worker(tmp_path / "half", 0.5)
    drafting = worker._gumbel_config(False, True, 7)  # noqa: SLF001
    not_drafting = worker._gumbel_config(False, False, 7)  # noqa: SLF001
    assert drafting.c_scale == 0.5
    assert not_drafting.c_scale == 1.0


def test_default_config_unchanged(tmp_path: Path) -> None:
    """At the default, ``GumbelConfig`` is bit-identical to the pre-field build,
    for draft and not, fast and full."""
    worker = _worker(tmp_path / "default", 1.0)
    for fast in (False, True):
        for in_draft in (False, True):
            built = worker._gumbel_config(fast, in_draft, 11)  # noqa: SLF001
            assert built == GumbelConfig(
                num_actions=built.num_actions, m=built.m, n=built.n, seed=11
            )


def test_sigma_literal() -> None:
    """sigma(c_visit=50, max_visits=10, c_scale=0.5, q=0.2) == 6.0."""
    config = GumbelConfig(
        num_actions=2, m=1, n=0, seed=0, c_visit=50.0, c_scale=0.5
    )
    q = np.asarray([0.2], dtype=np.float64)
    sigma = gumbel._sigma(q, 10, config)  # noqa: SLF001
    assert sigma[0] == pytest.approx(6.0)


def test_state_fields() -> None:
    """A 41-field state restores 1.0; 45 keeps 0.5; 0, -0.1, 1.5 and nan refused."""
    source = SelfPlayConfig(workers=1, process_batch_size=1, draft_c_scale=0.5)
    payload = _config_getstate(source)
    assert len(payload) == 45

    pre = SelfPlayConfig.__new__(SelfPlayConfig)
    pre.__setstate__(payload[:41])
    assert pre.draft_c_scale == 1.0

    restored = SelfPlayConfig.__new__(SelfPlayConfig)
    restored.__setstate__(payload)
    assert restored.draft_c_scale == 0.5

    for bad in (0.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="draft_c_scale"):
            SelfPlayConfig(workers=1, process_batch_size=1, draft_c_scale=bad)


def test_gumbel_config_draft_scale_fast(tmp_path: Path) -> None:
    """F1: the cap applies to FAST draft searches too (kills full_only)."""
    worker = _worker(tmp_path / "half", 0.5)
    assert worker._gumbel_config(True, True, 7).c_scale == 0.5
    assert worker._gumbel_config(True, False, 7).c_scale == 1.0


@pytest.mark.parametrize("n", [41, 40, 39, 34, 29, 28, 27, 25, 21, 19])
def test_every_legacy_arm_restores_draft_c_scale_one(n: int) -> None:
    """F2: every legacy length pads draft_c_scale = 1.0 (kills pad40_half)."""
    source = SelfPlayConfig(workers=1, process_batch_size=1, draft_c_scale=0.5)
    payload = _config_getstate(source)
    pre = SelfPlayConfig.__new__(SelfPlayConfig)
    pre.__setstate__(payload[:n])
    assert pre.draft_c_scale == 1.0


def test_play_game_searches_receive_the_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F3: every search play_game runs gets c_scale 0.5 iff the mover drafts.

    White finishes early (EarlyFinish(0, 3)), so Black drafts alone on later plies
    (mover in, other out); prob_fast 0.5 reaches fast and full draft plies.
    Kills full_only, callsite_cscale_other_side and callsite_cap_dropped.
    """
    seen: list[tuple[bool, bool, float]] = []

    class Spy(GumbelSearch):
        def __init__(self, evaluator: Any, config: Any, **kw: Any) -> None:
            super().__init__(evaluator, config, **kw)
            self._spy_config = config

        def search(self, state: Any) -> Any:
            seen.append((
                bool(state.in_draft()),
                bool(state.game.in_draft(1 - state.to_play())),
                float(self._spy_config.c_scale),
            ))
            return super().search(state)

    monkeypatch.setattr(wmod, "GumbelSearch", Spy)
    h._force(monkeypatch, EarlyFinish(0, 3))
    config = h._knobs(
        draft_c_scale=0.5, early_finish_prob=0.25, prob_fast=0.5,
        gumbel_m_fast=2, gumbel_n_fast=2, gumbel_m_full=4, gumbel_n_full=8,
    )
    fast_flags: list[bool] = []
    real_cfg = wmod.SelfPlayWorker._gumbel_config

    def cfg_spy(worker: Any, fast: bool, in_draft: bool, seed: int) -> Any:
        fast_flags.append(bool(fast))
        return real_cfg(worker, fast, in_draft, seed)

    monkeypatch.setattr(wmod.SelfPlayWorker, "_gumbel_config", cfg_spy)
    h._play(tmp_path, config, monkeypatch)

    assert len(seen) == len(fast_flags) > 0
    for mover, _other, c_scale in seen:
        assert c_scale == (0.5 if mover else 1.0)
    lone = [s for s in seen if s[0] and not s[1]]
    assert lone, "no ply where the mover drafts alone: the fixture is void"
    draft_fast = [f for s, f in zip(seen, fast_flags) if s[0] and f]
    draft_full = [f for s, f in zip(seen, fast_flags) if s[0] and not f]
    assert draft_fast and draft_full, "need fast and full draft plies"
    assert any(not s[0] for s in seen), "need a post-draft ply"


def test_declared_default_is_one() -> None:
    """N1: the declared default is 1.0, with no ``draft_c_scale`` kwarg."""
    config = SelfPlayConfig(workers=1, process_batch_size=1)
    assert config.draft_c_scale == 1.0
