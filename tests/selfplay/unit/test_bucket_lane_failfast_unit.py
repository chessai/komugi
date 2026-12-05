"""Unit tests for the bucket-lane fail-fast path (KOM-1243).

Before this fix, a lane that raised inside :func:`~komugi.selfplay.worker._run_bucket_lane`
(in production: :class:`~komugi.selfplay.inference.InferenceTimeout`) stored its
error and returned, but its siblings never noticed: a sibling parked in
:func:`~komugi.selfplay.worker._await_bucket` stays parked until the
orchestrator's own `stop` fires, which in production it cannot, because the
dead lane's unfinished bucket is exactly what is keeping the trainer's gate
shut. These tests drive :func:`~komugi.selfplay.worker._run_bucket_lanes`
directly (never a spawned process) with a real, shortened engine and a
deterministic stub evaluator -- the same recipe ``test_bucket_lane_unit.py``
uses -- and a monkeypatched ``_play_bucket`` to make exactly one lane fail on
demand.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest

from komugi.config import SelfPlayConfig
from komugi.engine.game import Game
from komugi.selfplay import worker as worker_module
from komugi.selfplay.asyncloop import (
    BucketPlan,
    BucketSpec,
    read_lane_dones,
    write_bucket_spec,
)
from komugi.selfplay.inference import InferenceConfig, NetEval
from komugi.selfplay.records import num_actions
from komugi.selfplay.worker import (
    LaneSpec,
    LaneStopped,
    SelfPlayWorker,
    lane_game_index_base,
)
from komugi.train.shards import ShardWriter

_SHORT_GAME_PLIES: Final[int] = 6
"""Turn cap for the in-test engine subclass -- a whole game in a few plies."""


class _ShortGame(Game):
    """The real engine, adjudicating a draw after :data:`_SHORT_GAME_PLIES`."""

    @staticmethod
    def max_turns() -> int:
        """Return the shortened turn cap."""
        return _SHORT_GAME_PLIES


class _StubEvaluator:
    """A deterministic :class:`~komugi.selfplay.inference.BatchEvaluator`.

    Copied from ``test_bucket_lane_unit.py`` rather than imported: uniform
    policy logits and a fixed win/draw/loss vector, standing in directly for
    the client :func:`worker_module._lane_client` would otherwise build.
    """

    def __init__(
        self,
        actions: int,
        wdl: tuple[float, float, float] = (0.4, 0.2, 0.4),
        logit: float = 0.0,
    ) -> None:
        self.actions = actions
        self.wdl = wdl
        self.logit = logit
        self.calls = 0

    def evaluate(
        self, obs: npt.NDArray[np.float32], legal: npt.NDArray[np.bool_]
    ) -> NetEval:
        """Return one evaluation per row of `obs`."""
        rows = int(obs.shape[0])
        self.calls += 1
        return NetEval(
            policy_logits=np.full((rows, self.actions), self.logit, dtype=np.float32),
            wdl=np.tile(np.asarray(self.wdl, dtype=np.float32), (rows, 1)),
            moves_left=np.zeros(rows, dtype=np.float32),
        )

    def close(self) -> None:
        """Nothing is attached; nothing to detach."""


def _selfplay_config(games_in_flight: int) -> SelfPlayConfig:
    """A two-simulation config: the loop's structure without its cost."""
    return SelfPlayConfig(
        workers=1,
        process_batch_size=1,
        gumbel_m_full=2,
        gumbel_n_full=2,
        gumbel_m_fast=2,
        gumbel_n_fast=2,
        prob_fast=0.0,
        draw_score=0.2,
        games_in_flight=games_in_flight,
    )


def _inference_config() -> InferenceConfig:
    """A seam config at ``max_wave=1`` -- no wave evaluator is built."""
    return InferenceConfig(
        in_planes=Game.observation_size()[0],
        num_actions=num_actions(),
        max_batch=8,
        max_wave=1,
    )


def _patch_lane_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every lane's ``_lane_client`` call return its own stub evaluator."""

    def fake_lane_client(
        spec: LaneSpec, selfplay: SelfPlayConfig, inference: InferenceConfig
    ) -> _StubEvaluator:
        return _StubEvaluator(num_actions())

    monkeypatch.setattr(worker_module, "_lane_client", fake_lane_client)


def _placeholder_shard_dir(tmp_path: Path, leaf: str) -> str:
    """Return a path whose ``.name`` is `leaf` -- never read from, never written to."""
    return str(tmp_path / "placeholder" / leaf)


def _three_lane_failure_scenario(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[threading.Thread, threading.Event, dict[str, BaseException], Path, int]:
    """Start ``_run_bucket_lanes`` with 3 lanes over buckets ``[b, b+2)``.

    Bucket b's spec is written; bucket b+1's never is, so a lane that is not
    stopped would park at its gate forever. Lane 1's ``_play_bucket`` call
    raises ``RuntimeError("boom")`` at once; lanes 0 and 2 run the real
    (patched-short) engine and finish bucket b normally, then park at b+1's
    gate. Returns the already-started thread running the call, the
    orchestrator `stop`, the dict the thread's own exception lands in under
    key ``"error"``, `root`, and `b`.
    """
    monkeypatch.setattr(worker_module, "Game", _ShortGame)
    _patch_lane_client(monkeypatch)
    root = tmp_path / "root"
    b = 0
    write_bucket_spec(
        str(root), BucketSpec(bucket=b, run_seed=1, book_path="", book_fraction=0.0)
    )
    plan = BucketPlan(
        root=str(root),
        start_bucket=b,
        end_bucket=b + 2,
        heartbeat_root=str(tmp_path / "hb"),
        gate_poll_s=0.02,
    )
    games_per_lane = 1
    lanes = tuple(
        LaneSpec(
            lane=lane,
            slot_id=lane,
            shm_name=f"shm-{lane}",
            shard_dir=_placeholder_shard_dir(tmp_path, f"worker_0_l{lane}"),
            games=games_per_lane,
        )
        for lane in range(3)
    )
    base_to_lane = {
        lane_game_index_base(lane, games_per_lane): lane for lane in range(3)
    }
    real_play_bucket = worker_module._play_bucket

    def patched_play_bucket(
        worker: SelfPlayWorker,
        writer: ShardWriter,
        games: int,
        index_base: int,
        heartbeat: Path,
    ) -> tuple[int, int, tuple[float, ...]]:
        if base_to_lane[index_base] == 1:
            raise RuntimeError("boom")
        return real_play_bucket(worker, writer, games, index_base, heartbeat)

    monkeypatch.setattr(worker_module, "_play_bucket", patched_play_bucket)

    stop = threading.Event()
    result: dict[str, BaseException] = {}

    def run() -> None:
        try:
            worker_module._run_bucket_lanes(
                lanes,
                0,
                0,
                plan,
                _selfplay_config(games_in_flight=3),
                _inference_config(),
                stop,
            )
        except BaseException as exc:  # noqa: BLE001 -- captured for the assertion
            result["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, stop, result, root, b


# --------------------------------------------------------------------------
# 1. A failed lane stops its parked siblings and the call raises at once
# --------------------------------------------------------------------------


def test_a_failed_lane_stops_parked_siblings_and_the_worker_raises_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lane's error wakes its parked siblings, and the call raises promptly.

    On the base (no fail-fast flag), lanes 0 and 2 park at bucket b+1's gate
    forever, since the trainer never opens it and `stop` never fires -- this
    call is still parked after the 10 s join below.
    """
    thread, stop, result, root, b = _three_lane_failure_scenario(tmp_path, monkeypatch)
    try:
        thread.join(timeout=10.0)
        assert not thread.is_alive(), "_run_bucket_lanes never returned"
        assert isinstance(result.get("error"), RuntimeError)
        assert str(result["error"]) == "boom"
        assert read_lane_dones(str(root), b + 1) == ()
    finally:
        # A failing run must never leak parked threads past this test.
        stop.set()
        thread.join(timeout=5.0)


# --------------------------------------------------------------------------
# 2. A mid-game sibling stops cleanly, writing no done marker
# --------------------------------------------------------------------------


def test_a_mid_game_sibling_stops_without_a_done_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sibling stopped mid-game raises ``LaneStopped`` and marks nothing done."""
    monkeypatch.setattr(worker_module, "Game", _ShortGame)
    _patch_lane_client(monkeypatch)
    root = tmp_path / "root"
    b = 0
    write_bucket_spec(
        str(root), BucketSpec(bucket=b, run_seed=1, book_path="", book_fraction=0.0)
    )
    plan = BucketPlan(
        root=str(root),
        start_bucket=b,
        end_bucket=b + 1,
        heartbeat_root=str(tmp_path / "hb"),
        gate_poll_s=0.02,
    )
    games_per_lane = 1
    lanes = tuple(
        LaneSpec(
            lane=lane,
            slot_id=lane,
            shm_name=f"shm-{lane}",
            shard_dir=_placeholder_shard_dir(tmp_path, f"worker_0_l{lane}"),
            games=games_per_lane,
        )
        for lane in range(2)
    )
    base_to_lane = {
        lane_game_index_base(lane, games_per_lane): lane for lane in range(2)
    }

    def patched_play_bucket(
        worker: SelfPlayWorker,
        writer: ShardWriter,
        games: int,
        index_base: int,
        heartbeat: Path,
    ) -> tuple[int, int, tuple[float, ...]]:
        if base_to_lane[index_base] == 0:
            # Lane 0's own combined stop signal: set the instant lane 1's
            # error is recorded, well before `_run_bucket_lanes` joins.
            stop_signal = worker._stop
            assert stop_signal is not None
            deadline = time.time() + 10.0
            while not stop_signal.is_set() and time.time() < deadline:
                time.sleep(0.01)
            raise LaneStopped("stopped mid-game")
        raise RuntimeError("boom")

    monkeypatch.setattr(worker_module, "_play_bucket", patched_play_bucket)

    stop = threading.Event()
    result: dict[str, BaseException] = {}

    def run() -> None:
        try:
            worker_module._run_bucket_lanes(
                lanes,
                0,
                0,
                plan,
                _selfplay_config(games_in_flight=2),
                _inference_config(),
                stop,
            )
        except BaseException as exc:  # noqa: BLE001 -- captured for the assertion
            result["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    try:
        thread.start()
        thread.join(timeout=10.0)
        assert not thread.is_alive(), "_run_bucket_lanes never returned"
        assert isinstance(result.get("error"), RuntimeError)
        assert str(result["error"]) == "boom"
        assert read_lane_dones(str(root), b) == ()
    finally:
        stop.set()
        thread.join(timeout=5.0)


# --------------------------------------------------------------------------
# 3. The failing lane's traceback reaches stderr
# --------------------------------------------------------------------------


def test_the_failing_lane_traceback_reaches_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """The failing lane's header and traceback are written to stderr and flushed."""
    thread, stop, result, root, b = _three_lane_failure_scenario(tmp_path, monkeypatch)
    try:
        thread.join(timeout=10.0)
        assert not thread.is_alive(), "_run_bucket_lanes never returned"
        assert isinstance(result.get("error"), RuntimeError)
    finally:
        stop.set()
        thread.join(timeout=5.0)
    captured = capfd.readouterr()
    assert "boom" in captured.err
    assert "lane 1" in captured.err
    assert "Traceback" in captured.err
