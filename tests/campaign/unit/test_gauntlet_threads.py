"""Unit suite for KOM-1240 U5a's gauntlet shard thread pin.

``run_gauntlet(shard_threads=)`` and ``_shard_pool`` (gauntlet.py). The pool
construction itself needs no anchor file or real games: every test here
either validates `shard_threads` before anything is touched, stubs
``verify_anchor``/``_shard_pool`` to prove `run_gauntlet` forwards the value,
or drives ``_shard_pool`` directly with a real (tiny) spawned pool.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from komugi.campaign import gauntlet as gauntlet_module
from komugi.campaign.gauntlet import AnchorPin, run_gauntlet

M = 1
N = 0
_KEYS: tuple[str, ...] = ("w",)


def report_threads() -> tuple[int, int]:
    """Module-level (picklable under spawn): a shard's own torch thread counts."""
    import torch

    return torch.get_num_threads(), torch.get_num_interop_threads()


def _minimal_pin(**overrides: Any) -> AnchorPin:
    """An ``AnchorPin`` shaped for the default legacy/off/off/legacy-rules path.

    Never actually verified in these tests (either `verify_anchor` is stubbed,
    or the test never gets past the `shard_threads` guard), so the digests and
    path are placeholders.
    """
    fields: dict[str, Any] = {
        "generation": 0,
        "pinned_at_iteration": 0,
        "path": "/fake/anchor.pt",
        "name_digest": "deadbeef",
        "weight_sha256": "a" * 64,
        "bn_sha256": "b" * 64,
        "m": M,
        "n": N,
        "games": 8,
        "floor": 0.35,
        "draw_score": 0.0,
    }
    fields.update(overrides)
    return AnchorPin(**fields)


# ---------------------------------------------------------------------------
# 1. shard_threads validation, before anything else runs
# ---------------------------------------------------------------------------


class _Sentinel(Exception):
    """Raised by a stand-in ``verify_anchor`` once `run_gauntlet` reaches it."""


def test_shard_threads_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pin = _minimal_pin()

    for bad in (0, -1):
        with pytest.raises(ValueError, match="shard_threads"):
            run_gauntlet(
                tmp_path,
                "/fake/challenger.pt",
                "challenger",
                pin,
                _KEYS,
                seed=1,
                min_decisive=0,
                shard_threads=bad,
            )

    def fake_verify_anchor(*args: Any, **kwargs: Any) -> Any:
        raise _Sentinel

    monkeypatch.setattr(gauntlet_module, "verify_anchor", fake_verify_anchor)

    for ok in (None, 1, 2):
        with pytest.raises(_Sentinel):
            run_gauntlet(
                tmp_path,
                "/fake/challenger.pt",
                "challenger",
                pin,
                _KEYS,
                seed=1,
                min_decisive=0,
                shard_threads=ok,
            )


# ---------------------------------------------------------------------------
# 2. _shard_pool itself
# ---------------------------------------------------------------------------


def test_a_pinned_pool_runs_each_shard_single_threaded() -> None:
    executor = gauntlet_module._shard_pool(1, 1)
    try:
        future = executor.submit(report_threads)
        assert future.result(timeout=60.0) == (1, 1)
    finally:
        executor.shutdown(wait=True)


def test_an_unpinned_pool_installs_no_initializer() -> None:
    executor = gauntlet_module._shard_pool(1, None)
    try:
        assert executor._initializer is None
    finally:
        executor.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 3. run_gauntlet forwards shard_threads to the pool
# ---------------------------------------------------------------------------


class _PoolRequested(Exception):
    """Raised by the ``_shard_pool`` recorder once `run_gauntlet` reaches it."""


def test_run_gauntlet_forwards_shard_threads_to_the_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pin = _minimal_pin()
    anchor_path = tmp_path / "anchor.pt"

    monkeypatch.setattr(
        gauntlet_module, "verify_anchor", lambda *a, **k: anchor_path
    )

    seen: list[tuple[int, int | None]] = []

    def recorder(workers: int, shard_threads: int | None) -> Any:
        seen.append((workers, shard_threads))
        raise _PoolRequested

    monkeypatch.setattr(gauntlet_module, "_shard_pool", recorder)

    with pytest.raises(_PoolRequested):
        run_gauntlet(
            tmp_path,
            "/fake/challenger.pt",
            "challenger",
            pin,
            _KEYS,
            seed=1,
            min_decisive=0,
            shard_threads=3,
        )

    assert seen == [(4, 3)], (
        "4 shards (the default), and this run's own shard_threads=3 -- "
        "forwarded, not substituted or dropped"
    )
