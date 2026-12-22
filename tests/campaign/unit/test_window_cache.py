"""KOM-1234 U1: the in-process cache of decoded, retained window sources.

:class:`~komugi.campaign.loop.WindowSourceCache` lets ``run_campaign`` reuse a
previous build's decoded iterations instead of re-reading and re-decoding
every shard of every window member on every training iteration. The whole
point of the design is that this changes nothing a trainer can observe:

* :func:`test_cached_and_uncached_training_is_bitwise_identical` is the
  design's primary claim -- the same refs, the same quotas, the same stacked
  batches (sha256 and ``torch.equal``), the same per-step losses
  (``float.hex``) and the same final model and optimiser bytes, whether or
  not a cache is in play, run back to back over the same shard tree.
* The rest pin the mechanism that makes the claim safe: a changed shard set
  is never served stale (:func:`test_a_changed_shard_set_is_never_served_stale`),
  eviction keeps exactly what the next walk can use
  (:func:`test_eviction_keeps_only_what_the_next_walk_can_use`), a transient
  read failure recovers on the next build rather than being cached forever
  (:func:`test_a_transiently_skipped_shard_is_retried_on_the_next_build`), a
  permanently corrupt directory keeps warning on every build rather than
  going silent after the first
  (:func:`test_an_all_corrupt_worker_dir_warns_on_every_build`),
  ``run_campaign`` really does pass one cache across iterations
  (:func:`test_run_campaign_passes_one_cache_across_iterations`), and
  ``window_floor`` cannot change what the walk visits or caches
  (:func:`test_window_floor_does_not_change_the_cached_walk`).
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest
import torch

from komugi.campaign import loop as campaign_loop
from komugi.campaign import probe as probe_module
from komugi.campaign.factory import (
    CHECKPOINT_ENV,
    IN_PLANES,
    NET_ENV,
    NUM_ACTIONS,
    POLICY_PLANES,
    SMALL_NET,
)
from komugi.campaign.game_stats import EMPTY as EMPTY_STATS
from komugi.campaign.loop import (
    CampaignConfig,
    WindowSourceCache,
    campaign_window_refs,
    iteration_source,
    shard_root,
)
from komugi.config import SelfPlayConfig
from komugi.engine.action_encoding import ACTION_SIZE
from komugi.engine.game import Game
from komugi.engine.observation import PLANE_MAP_VERSION
from komugi.modes import MODE_FULL
from komugi.net import HeadsConfig, KomugiNet, NetConfig, TrunkConfig
from komugi.selfplay.adapter import GameState
from komugi.selfplay.orchestrate import RunSummary
from komugi.selfplay.records import SCHEMA as SELFPLAY_SCHEMA
from komugi.selfplay.records import ConcatSource
from komugi.selfplay.worker import mover_relative_control
from komugi.terminations import TERMINATION_DECISIVE
from komugi.train import shards as shards_module
from komugi.train.checkpoint import save_checkpoint
from komugi.train.digest import parameter_keys
from komugi.train.losses import LossAssembler
from komugi.train.shards import FieldSpec, Schema, ShardReader, ShardWarning, ShardWriter
from komugi.train.step import TOTAL_KEY, ExtraRows, StepConfig, TrainStep, training_iteration
from komugi.train.window import IterationRef, RecencyWindow, SampleSource, WindowConfig
from komugi.train.wiring import P0A_RECIPE

# ---------------------------------------------------------------------------
# the unit-scale campaign root (section 6.2, M3)
# ---------------------------------------------------------------------------

_PLANES: Final[int] = 4
_ACTIONS: Final[int] = 81

_SCHEMA: Final[Schema] = Schema(
    fields=(
        FieldSpec(name="observation", dtype="float32", shape=(_PLANES, 9, 9)),
        FieldSpec(name="policy_target", dtype="float32", shape=(_ACTIONS,)),
        FieldSpec(name="wdl_target", dtype="float32", shape=(3,)),
        FieldSpec(name="policy_kl", dtype="float32", shape=()),
        FieldSpec(name="search_mode", dtype="int64", shape=()),
        FieldSpec(name="termination", dtype="int64", shape=()),
        FieldSpec(name="ply", dtype="int64", shape=()),
        FieldSpec(name="mlh_target", dtype="float32", shape=()),
        FieldSpec(name="plane_map_version", dtype="int64", shape=()),
    )
)
"""Every field :class:`~komugi.train.step.TrainStep.run` reads
(``tests/train/test_step_unit.py::_sample``'s shape) plus
``plane_map_version``, which :class:`~komugi.selfplay.records.ConcatSource`
checks on every row regardless of schema."""

_ROWS_PER_WORKER: Final[dict[int, tuple[int, int]]] = {
    0: (3, 2),
    1: (2, 4),
    2: (4, 2),
    4: (3, 3),
    5: (2, 3),
    6: (4, 2),
    7: (3, 4),
}
"""Row counts for each of two workers per iteration, iterations 0..7 with 3
missing (the empty iteration the window must slide past). Uneven between
workers and between iterations, and small enough that most iterations hold
more than one shard at ``samples_per_shard=2`` below."""


def _sample(row: int) -> dict[str, torch.Tensor]:
    """One :data:`_SCHEMA`-shaped row, a deterministic function of `row`."""
    generator = torch.Generator().manual_seed(2000 + row)
    policy = torch.rand(_ACTIONS, generator=generator) + 0.05
    wdl = torch.zeros(3)
    wdl[row % 3] = 1.0
    return {
        "observation": torch.rand(
            (_PLANES, 9, 9), generator=generator, dtype=torch.float32
        ),
        "policy_target": policy / policy.sum(),
        "wdl_target": wdl,
        "policy_kl": torch.tensor(0.5 * row, dtype=torch.float32),
        "search_mode": torch.tensor(MODE_FULL, dtype=torch.int64),
        "termination": torch.tensor(TERMINATION_DECISIVE, dtype=torch.int64),
        "ply": torch.tensor(row, dtype=torch.int64),
        "mlh_target": torch.tensor(0.25 * (row + 1), dtype=torch.float32),
        "plane_map_version": torch.tensor(PLANE_MAP_VERSION, dtype=torch.int64),
    }


def _tiny_net(seed: int = 7) -> KomugiNet:
    """A one-block, 81-action net -- the ``tests/train`` trainer fixture."""
    trunk = TrunkConfig(in_planes=_PLANES, channels=8, blocks=1, gpool_every=3, seed=seed)
    heads = HeadsConfig(channels=8, num_actions=_ACTIONS, policy_planes=1, seed=seed)
    return KomugiNet(NetConfig(trunk=trunk, heads=heads))


def _write_iteration(root: Path, iteration: int) -> None:
    """Write iteration `iteration`'s two worker directories under the
    campaign's own layout, with uneven row counts split into small shards."""
    rows_a, rows_b = _ROWS_PER_WORKER[iteration]
    directory = shard_root(root, iteration)
    written = 0
    for worker, rows in enumerate((rows_a, rows_b)):
        with ShardWriter(
            directory / f"worker_{worker}_r0", _SCHEMA, samples_per_shard=2
        ) as writer:
            for _ in range(rows):
                writer.append(_sample(written))
                written += 1


def _build_root(tmp_path: Path) -> Path:
    """A campaign-shaped shard tree for iterations 0..7, iteration 3 empty."""
    root = tmp_path / "root"
    for iteration in range(8):
        if iteration == 3:
            continue  # the empty iteration the window must slide past
        _write_iteration(root, iteration)
    return root


# ---------------------------------------------------------------------------
# training byte-identity (section 6.2, M3/M4)
# ---------------------------------------------------------------------------

_RUN_SEED: Final[int] = 4242
_STEPS_PER_ITERATION: Final[int] = 5
_BATCH_SIZE: Final[int] = 4
_TRAIN_ITERATIONS: Final[tuple[int, ...]] = (5, 6, 7)


class _RecordingTrainStep(TrainStep):
    """A real :class:`TrainStep` that also records every batch it trained on."""

    def __init__(self, net: KomugiNet) -> None:
        super().__init__(
            net, LossAssembler(P0A_RECIPE), StepConfig(batch_size=_BATCH_SIZE, lr=1e-3)
        )
        self.batches: list[dict[str, torch.Tensor]] = []
        self.losses: list[dict[str, float]] = []

    def run(
        self, batch: Mapping[str, torch.Tensor], extra: ExtraRows | None = None
    ) -> dict[str, float]:
        """Record a clone of `batch`, then train on it for real."""
        self.batches.append({name: tensor.clone() for name, tensor in batch.items()})
        result = super().run(batch, extra)
        self.losses.append(result)
        return result


def _run_path(
    root: Path, cache: WindowSourceCache | None
) -> tuple[
    list[tuple[int, ...]],
    list[tuple[int, ...]],
    list[int],
    list[dict[str, torch.Tensor]],
    list[dict[str, float]],
    KomugiNet,
    _RecordingTrainStep,
]:
    """Train iterations 5, 6, 7 consecutively, building each window exactly
    as :func:`~komugi.campaign.loop.run_campaign` does."""
    net = _tiny_net()
    step = _RecordingTrainStep(net)
    config = WindowConfig()
    refs_seen: list[tuple[int, ...]] = []
    quotas_seen: list[tuple[int, ...]] = []
    lens_seen: list[int] = []
    for iteration in _TRAIN_ITERATIONS:
        refs = campaign_window_refs(root, iteration, config, cache=cache)
        window = RecencyWindow(
            refs, config, seed=campaign_loop.iteration_seed(_RUN_SEED, iteration)
        )
        source = campaign_loop.WindowSource(window)
        refs_seen.append(tuple(ref.iteration for ref in refs))
        quotas_seen.append(source.quotas)
        lens_seen.append(len(source))
        training_iteration(
            net,
            source,
            step,
            steps=_STEPS_PER_ITERATION,
            rng_seed=campaign_loop.iteration_seed(_RUN_SEED, iteration),
            global_step_base=iteration * _STEPS_PER_ITERATION,
        )
    return refs_seen, quotas_seen, lens_seen, step.batches, step.losses, net, step


def _assert_tensor_trees_equal(a: object, b: object, path: str = "state") -> None:
    """Recursively assert two optimiser/state-dict-shaped trees are equal.

    Handles the three shapes :meth:`torch.optim.Optimizer.state_dict` and
    :meth:`torch.nn.Module.state_dict` are built from: tensors (compared with
    ``torch.equal``), mappings and sequences (compared key-for-key /
    index-for-index), and everything else (compared with ``==``).
    """
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor), path
        assert torch.equal(a, b), f"{path}: tensors differ"
    elif isinstance(a, Mapping):
        assert isinstance(b, Mapping), path
        assert set(a) == set(b), f"{path}: keys differ, {set(a)} vs {set(b)}"
        for key in a:
            _assert_tensor_trees_equal(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)), path
        assert len(a) == len(b), f"{path}: length differs"
        for index, (left, right) in enumerate(zip(a, b, strict=True)):
            _assert_tensor_trees_equal(left, right, f"{path}[{index}]")
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


@pytest.mark.parametrize("threads", [1, 4])
def test_cached_and_uncached_training_is_bitwise_identical(
    tmp_path: Path, threads: int
) -> None:
    """The ticket's claim: `cache=None` and a shared cache train identically,
    whether the cache's misses decode serially (`threads=1`) or in parallel
    (`threads=4`, KOM-1234 design, U2)."""
    root = _build_root(tmp_path)

    refs_a, quotas_a, lens_a, batches_a, losses_a, net_a, step_a = _run_path(
        root, cache=None
    )

    cache = WindowSourceCache(threads=threads)
    refs_b, quotas_b, lens_b, batches_b, losses_b, net_b, step_b = _run_path(
        root, cache=cache
    )

    assert refs_a == refs_b, "the two paths must build the same refs"
    assert quotas_a == quotas_b, "the two paths must build the same quotas"
    assert lens_a == lens_b, "the two paths must build the same source length"

    expected_steps = len(_TRAIN_ITERATIONS) * _STEPS_PER_ITERATION
    assert len(batches_a) == len(batches_b) == expected_steps
    for step_index, (batch_a, batch_b) in enumerate(zip(batches_a, batches_b, strict=True)):
        assert set(batch_a) == set(batch_b)
        for key in batch_a:
            tensor_a = batch_a[key]
            tensor_b = batch_b[key]
            assert torch.equal(tensor_a, tensor_b), f"step {step_index} field {key!r}"
            digest_a = hashlib.sha256(tensor_a.numpy().tobytes()).hexdigest()
            digest_b = hashlib.sha256(tensor_b.numpy().tobytes()).hexdigest()
            assert digest_a == digest_b, (
                f"step {step_index} field {key!r} sha256 differs between paths"
            )

    assert len(losses_a) == len(losses_b) == expected_steps
    for step_index, (loss_a, loss_b) in enumerate(zip(losses_a, losses_b, strict=True)):
        assert set(loss_a) == set(loss_b)
        for key in loss_a:
            assert float.hex(loss_a[key]) == float.hex(loss_b[key]), (
                f"step {step_index} loss {key!r} differs between paths"
            )

    state_a = net_a.state_dict()
    state_b = net_b.state_dict()
    assert set(state_a) == set(state_b)
    for key in state_a:
        assert torch.equal(state_a[key], state_b[key]), f"parameter {key!r} differs"

    _assert_tensor_trees_equal(step_a.optimizer.state_dict(), step_b.optimizer.state_dict())

    # Iteration 5's walk visits 5..0 (6 misses, iteration 3 empty); 6's visits
    # 6..1 (1 miss, 5 hits); 7's visits 7..2 (1 miss, 5 hits).
    assert cache.misses == 8, f"expected 8 misses, saw {cache.misses}"
    assert cache.hits == 10, f"expected 10 hits, saw {cache.hits}"


# ---------------------------------------------------------------------------
# a changed shard set is never served stale (section 7)
# ---------------------------------------------------------------------------


def _one_worker_root(
    tmp_path: Path, name: str, *, rows: int, samples_per_shard: int
) -> Path:
    """A one-iteration, one-worker root, for the mutation tests below."""
    root = tmp_path / name
    worker_dir = shard_root(root, 0) / "worker_0_r0"
    with ShardWriter(worker_dir, _SCHEMA, samples_per_shard=samples_per_shard) as writer:
        for row in range(rows):
            writer.append(_sample(row))
    return root


def _rows_of(source: ConcatSource) -> list[dict[str, torch.Tensor]]:
    return [source[index] for index in range(len(source))]


def _assert_rows_equal(
    a: list[dict[str, torch.Tensor]], b: list[dict[str, torch.Tensor]]
) -> None:
    assert len(a) == len(b)
    for row_a, row_b in zip(a, b, strict=True):
        assert set(row_a) == set(row_b)
        for key in row_a:
            assert torch.equal(row_a[key], row_b[key])


def test_a_changed_shard_set_is_never_served_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Delete, truncate, replace or add a shard: each forces a fresh decode."""
    calls: list[int] = []
    real_iteration_source = campaign_loop.iteration_source

    def spy(
        root: str | os.PathLike[str],
        iteration: int,
        *,
        retain_arrays: bool = True,
        threads: int = 1,
    ) -> ConcatSource:
        calls.append(iteration)
        return real_iteration_source(
            root, iteration, retain_arrays=retain_arrays, threads=threads
        )

    monkeypatch.setattr(campaign_loop, "iteration_source", spy)

    # (a) delete.
    root = _one_worker_root(tmp_path, "delete", rows=4, samples_per_shard=2)
    cache = WindowSourceCache()
    cache.source(root, 0)
    calls.clear()
    (shard_root(root, 0) / "worker_0_r0" / "shard-000000.npz").unlink()
    deleted = cache.source(root, 0)
    assert calls == [0], "a deleted shard must force a miss"
    _assert_rows_equal(_rows_of(deleted), _rows_of(iteration_source(root, 0)))

    # (b) truncate.
    root = _one_worker_root(tmp_path, "truncate", rows=4, samples_per_shard=2)
    cache = WindowSourceCache()
    cache.source(root, 0)
    calls.clear()
    shard_path = shard_root(root, 0) / "worker_0_r0" / "shard-000000.npz"
    with shard_path.open("r+b") as handle:
        handle.truncate(4)
    with warnings.catch_warnings(record=True) as cached_record:
        warnings.simplefilter("always")
        truncated = cache.source(root, 0)
    assert calls == [0], "a truncated shard must force a miss"
    with warnings.catch_warnings(record=True) as fresh_record:
        warnings.simplefilter("always")
        fresh = iteration_source(root, 0)
    _assert_rows_equal(_rows_of(truncated), _rows_of(fresh))
    cached_messages = [
        str(w.message) for w in cached_record if issubclass(w.category, ShardWarning)
    ]
    fresh_messages = [
        str(w.message) for w in fresh_record if issubclass(w.category, ShardWarning)
    ]
    assert cached_messages == fresh_messages
    assert len(cached_messages) == 1

    # (c) replace with a different valid shard, via os.replace.
    root = _one_worker_root(tmp_path, "replace", rows=4, samples_per_shard=2)
    cache = WindowSourceCache()
    cache.source(root, 0)
    calls.clear()
    replacement_dir = tmp_path / "replace-src"
    with ShardWriter(replacement_dir, _SCHEMA, samples_per_shard=2) as writer:
        writer.append(_sample(100))
        writer.append(_sample(101))
    shard_path = shard_root(root, 0) / "worker_0_r0" / "shard-000000.npz"
    os.replace(replacement_dir / "shard-000000.npz", shard_path)
    replaced = cache.source(root, 0)
    assert calls == [0], "a replaced shard must force a miss"
    _assert_rows_equal(_rows_of(replaced), _rows_of(iteration_source(root, 0)))

    # (d) add a shard.
    root = _one_worker_root(tmp_path, "add", rows=4, samples_per_shard=2)
    cache = WindowSourceCache()
    cache.source(root, 0)
    calls.clear()
    worker_dir = shard_root(root, 0) / "worker_0_r0"
    with ShardWriter(worker_dir, _SCHEMA, samples_per_shard=2) as writer:
        writer.append(_sample(200))
        writer.append(_sample(201))
    added = cache.source(root, 0)
    assert calls == [0], "an added shard must force a miss"
    _assert_rows_equal(_rows_of(added), _rows_of(iteration_source(root, 0)))


def test_eviction_keeps_only_what_the_next_walk_can_use(tmp_path: Path) -> None:
    """After a walk, the cache holds exactly what it visited -- no more."""
    root = _build_root(tmp_path)
    cache = WindowSourceCache()
    config = WindowConfig()

    campaign_window_refs(root, 5, config, cache=cache)
    assert set(cache._entries) == {0, 1, 2, 3, 4, 5}

    misses_before = cache.misses
    campaign_window_refs(root, 6, config, cache=cache)
    assert cache.misses == misses_before + 1, "the newest-first walk for 6 must miss once"
    assert set(cache._entries) == {1, 2, 3, 4, 5, 6}


def test_a_transiently_skipped_shard_is_retried_on_the_next_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A one-shot `OSError` is not cached as a skip: the next build recovers."""
    root = _one_worker_root(tmp_path, "transient", rows=4, samples_per_shard=2)
    cache = WindowSourceCache()
    target = shard_root(root, 0) / "worker_0_r0" / "shard-000000.npz"

    real_load = shards_module._load_shard_arrays
    raised = {"done": False}

    def flaky(path: Path) -> dict[str, Any]:
        if not raised["done"] and path == target:
            raised["done"] = True
            raise OSError(5, "input/output error")
        return real_load(path)

    monkeypatch.setattr(shards_module, "_load_shard_arrays", flaky)

    first = cache.source(root, 0)
    assert len(first) == 2, "shard-000000 must be skipped (and not cached) on the first build"

    second = cache.source(root, 0)
    fresh = iteration_source(root, 0)
    assert [(0, len(second))] == [(0, len(fresh))]
    assert len(second) == 4, "the retried build must pick up both shards"


def test_an_all_corrupt_worker_dir_warns_on_every_build(tmp_path: Path) -> None:
    """A permanently corrupt directory warns every time, never only the first."""
    root = _one_worker_root(tmp_path, "all-corrupt", rows=2, samples_per_shard=10)
    shard_path = shard_root(root, 0) / "worker_0_r0" / "shard-000000.npz"
    with shard_path.open("r+b") as handle:
        handle.truncate(4)

    cache = WindowSourceCache()
    with warnings.catch_warnings(record=True) as first_record:
        warnings.simplefilter("always")
        first = cache.source(root, 0)
    assert len(first) == 0

    with warnings.catch_warnings(record=True) as second_record:
        warnings.simplefilter("always")
        second = cache.source(root, 0)
    assert len(second) == 0

    with warnings.catch_warnings(record=True) as fresh_record:
        warnings.simplefilter("always")
        iteration_source(root, 0)

    second_messages = [
        str(w.message) for w in second_record if issubclass(w.category, ShardWarning)
    ]
    fresh_messages = [
        str(w.message) for w in fresh_record if issubclass(w.category, ShardWarning)
    ]
    assert second_messages == fresh_messages
    assert len(second_messages) == 1


# ---------------------------------------------------------------------------
# parallel decode on every miss (section 9, U2)
# ---------------------------------------------------------------------------


def test_parallel_decode_matches_serial_row_for_row(tmp_path: Path) -> None:
    """``threads=4`` must build the same reader order, ``len``, rows and
    ``skipped`` as ``threads=1`` (KOM-1234 design, 5.2, 5.4): same sorted
    directory order, assembled from completed futures rather than completion
    order."""
    root = _build_root(tmp_path)
    for iteration in (0, 1, 2, 4, 5, 6, 7):
        serial = iteration_source(root, iteration, threads=1)
        parallel = iteration_source(root, iteration, threads=4)
        assert len(parallel) == len(serial), iteration

        serial_readers = [m for m in serial.sources if isinstance(m, ShardReader)]
        parallel_readers = [m for m in parallel.sources if isinstance(m, ShardReader)]
        assert len(serial_readers) == len(serial.sources), iteration
        assert len(parallel_readers) == len(parallel.sources), iteration
        assert [r.directory for r in parallel_readers] == [
            r.directory for r in serial_readers
        ], iteration
        assert [r.skipped for r in parallel_readers] == [
            r.skipped for r in serial_readers
        ], iteration

        _assert_rows_equal(_rows_of(parallel), _rows_of(serial))


def test_a_parallel_decode_with_any_skip_is_redone_serially(tmp_path: Path) -> None:
    """One corrupt shard: the threaded attempt is discarded and the iteration
    is rebuilt serially, so the ``ShardWarning`` messages of the ``threads=4``
    path equal those of ``threads=1``, in order, from one serial rebuild --
    never from the discarded threaded attempt, which built with
    ``warn_skipped=False`` (KOM-1234 design, 5.2)."""
    root = _one_worker_root(tmp_path, "parallel-skip", rows=4, samples_per_shard=2)
    shard_path = shard_root(root, 0) / "worker_0_r0" / "shard-000000.npz"
    with shard_path.open("r+b") as handle:
        handle.truncate(4)

    with warnings.catch_warnings(record=True) as serial_record:
        warnings.simplefilter("always")
        serial = iteration_source(root, 0, threads=1)
    with warnings.catch_warnings(record=True) as parallel_record:
        warnings.simplefilter("always")
        parallel = iteration_source(root, 0, threads=4)

    serial_messages = [
        str(w.message) for w in serial_record if issubclass(w.category, ShardWarning)
    ]
    parallel_messages = [
        str(w.message) for w in parallel_record if issubclass(w.category, ShardWarning)
    ]
    assert parallel_messages == serial_messages
    assert len(parallel_messages) == 1, (
        "exactly one warning, from the serial redo -- the discarded threaded "
        f"attempt must never warn: {parallel_messages}"
    )
    _assert_rows_equal(_rows_of(parallel), _rows_of(serial))


# ---------------------------------------------------------------------------
# run_campaign wiring (section 9, U1)
# ---------------------------------------------------------------------------


def _campaign(root: Path, *, steps_per_iteration: int = 4) -> CampaignConfig:
    """A minimal valid campaign rooted at `root`."""
    return CampaignConfig(
        iterations=1,
        run_seed=11,
        root=str(root),
        steps_per_iteration=steps_per_iteration,
        batch_size=2,
        lr=1e-3,
        workers=1,
        games_per_worker=1,
    )


def _fake_run_selfplay(
    net_factory: object,
    orchestrator_config: object,
    selfplay_config: object,
    seam: object,
) -> RunSummary:
    """Stand in for the real orchestrator: write one worker's census rows.

    Mirrors ``tests/campaign/unit/test_window_floor.py``'s helper of the same
    name: enough for ``game_stats`` and for the window to see non-empty data.
    """
    worker_dir = Path(orchestrator_config.shard_root) / "worker_0_r0"  # type: ignore[attr-defined]
    worker_dir.mkdir(parents=True, exist_ok=True)
    schema = Schema(
        fields=tuple(
            FieldSpec(name=name, dtype=dtype, shape=())
            for name, dtype in (
                ("game_id", "int64"),
                ("ply", "int64"),
                ("mlh_target", "float32"),
                ("termination", "int64"),
            )
        )
    )
    rows = 3
    with ShardWriter(worker_dir, schema, samples_per_shard=4) as writer:
        for ply in range(rows):
            writer.append(
                {
                    "game_id": torch.tensor(0, dtype=torch.int64),
                    "ply": torch.tensor(ply, dtype=torch.int64),
                    "mlh_target": torch.tensor(0.1, dtype=torch.float32),
                    "termination": torch.tensor(
                        TERMINATION_DECISIVE, dtype=torch.int64
                    ),
                }
            )
    return RunSummary(
        games_completed=1,
        rows_written=rows,
        shard_dirs=(str(worker_dir),),
        restarts=0,
        worker_incarnations=(0,),
    )


def _fake_training_iteration(
    net: torch.nn.Module,
    source: object,
    step: object,
    *,
    steps: int,
    rng_seed: int,
    checkpoint_dir: Path | str | None = None,
    journal_path: Path | str | None = None,
    iteration: int = 0,
    global_step_base: int = 0,
) -> list[dict[str, float]]:
    """Stand in for the real trainer: publish a checkpoint, never read `source`."""
    assert checkpoint_dir is not None, "run_campaign always passes a checkpoint_dir"
    save_checkpoint(
        checkpoint_dir,
        global_step_base + steps,
        net.state_dict(),
        {},
        {"iteration": iteration},
    )
    return [{TOTAL_KEY: 1.0}, {TOTAL_KEY: 0.9}]


def test_run_campaign_passes_one_cache_across_iterations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``run_campaign`` must own one cache and pass it, not ``None``."""
    root = tmp_path / "root"
    seen: list[WindowSourceCache | None] = []
    real_campaign_window_refs = campaign_loop.campaign_window_refs

    def recording(
        root_arg: Path,
        through: int,
        config: WindowConfig,
        *,
        floor: int | None = None,
        cache: WindowSourceCache | None = None,
    ) -> tuple[IterationRef, ...]:
        seen.append(cache)
        return real_campaign_window_refs(
            root_arg, through, config, floor=floor, cache=cache
        )

    monkeypatch.setattr(campaign_loop, "campaign_window_refs", recording)
    monkeypatch.setattr(campaign_loop, "run_selfplay", _fake_run_selfplay)
    monkeypatch.setattr(campaign_loop, "training_iteration", _fake_training_iteration)
    monkeypatch.setattr(campaign_loop, "_probe_set", lambda root, campaign: (None, ""))
    monkeypatch.setenv(CHECKPOINT_ENV, "")  # registers the key: teardown undoes publish_to_server's write
    monkeypatch.delenv(CHECKPOINT_ENV)

    campaign = _campaign(root)
    selfplay = SelfPlayConfig(workers=1, process_batch_size=1, games_in_flight=1)

    with contextlib.suppress(Exception):
        campaign_loop.run_campaign(campaign, selfplay)

    assert len(seen) == 1
    assert isinstance(seen[0], WindowSourceCache), (
        f"run_campaign must pass its own WindowSourceCache; saw {seen!r}"
    )


def test_window_floor_does_not_change_the_cached_walk(tmp_path: Path) -> None:
    """A floor filters the result, never the walk, the cache or eviction."""
    root = _build_root(tmp_path)
    config = WindowConfig()

    cache_a = WindowSourceCache()
    refs_a = campaign_window_refs(root, 7, config, cache=cache_a)

    cache_b = WindowSourceCache()
    refs_b = campaign_window_refs(root, 7, config, floor=6, cache=cache_b)

    assert set(cache_a._entries) == set(cache_b._entries), (
        "a floor must not change which iterations the walk visits or caches"
    )
    assert [ref.iteration for ref in refs_b] == [
        ref.iteration for ref in refs_a if ref.iteration >= 6
    ]


# ---------------------------------------------------------------------------
# U1b: the boundary's fresh probe uses the window's retained source (section 9)
# ---------------------------------------------------------------------------

_U1B_STEPS_PER_ITERATION: Final[int] = 4
_U1B_DRAW_SCORE: Final[float] = 0.20


def _small_net(seed: int) -> KomugiNet:
    """A ``SMALL_CONFIG``-shaped net at `seed`: real `IN_PLANES`/`NUM_ACTIONS`,
    a shrunk trunk, like ``new_net()`` builds under ``NET_ENV=SMALL_NET``
    (``SMALL_CONFIG`` itself is pinned at seed 0).

    Unlike this module's ``_tiny_net`` (a toy shape for the trainer-path
    tests above, which never reaches a net's ``forward``), `_disagreement`
    runs real nets over the probe's observations, so the shapes have to be
    the ones a real net is actually built with.
    """
    return KomugiNet(
        NetConfig(
            trunk=TrunkConfig(
                in_planes=IN_PLANES, channels=16, blocks=2, gpool_every=3, seed=seed
            ),
            heads=HeadsConfig(
                channels=16,
                num_actions=NUM_ACTIONS,
                policy_planes=POLICY_PLANES,
                seed=seed,
            ),
        )
    )


def _probe_row(index: int) -> dict[str, torch.Tensor]:
    """One row of the real self-play schema, from the initial position.

    Built the way ``tests/campaign/unit/test_probe_unit.py`` builds its own:
    a real :class:`~komugi.engine.game.Game`'s legal mask and observation,
    so a real net's forward pass sees the shapes it was actually built for.
    """
    state = GameState(Game(), _U1B_DRAW_SCORE)
    legal = np.flatnonzero(np.asarray(state.legal_mask(), dtype=np.bool_))
    target = np.zeros(ACTION_SIZE, dtype=np.float32)
    target[legal] = np.float32(1.0) / np.float32(legal.size)
    return {
        "observation": torch.from_numpy(
            np.asarray(state.observation(), dtype=np.float32)
        ),
        "policy_target": torch.from_numpy(target),
        "wdl_target": torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32),
        "mlh_target": torch.tensor(20.0, dtype=torch.float32),
        "policy_kl": torch.tensor(0.0, dtype=torch.float32),
        "root_value": torch.tensor(0.0, dtype=torch.float32),
        "search_mode": torch.tensor(0, dtype=torch.int64),
        "to_play": torch.tensor(state.to_play(), dtype=torch.int64),
        "ply": torch.tensor(index, dtype=torch.int64),
        "game_id": torch.tensor(index, dtype=torch.int64),
        "sims_used": torch.tensor(2, dtype=torch.int64),
        "plane_map_version": torch.tensor(PLANE_MAP_VERSION, dtype=torch.int64),
        "final_control": torch.from_numpy(
            mover_relative_control(
                state.final_control(), state.to_play()
            ).astype(np.int64)
        ),
        "action": torch.tensor(int(legal[0]), dtype=torch.int64),
        "termination": torch.tensor(0, dtype=torch.int64),
        "short_term_value": torch.tensor([-0.25, -0.5, -1.0], dtype=torch.float32),
        "draft_outcome": torch.zeros(3, dtype=torch.float32),
    }


def _write_probe_iteration(
    root: Path, iteration: int, rows_by_worker: tuple[int, ...]
) -> None:
    """Write `iteration`'s shard tree at the real self-play schema, split into
    `samples_per_shard=2`-sized shards per worker."""
    directory = shard_root(root, iteration)
    written = 0
    for worker, rows in enumerate(rows_by_worker):
        with ShardWriter(
            directory / f"worker_{worker}_r0", SELFPLAY_SCHEMA, samples_per_shard=2
        ) as writer:
            for _ in range(rows):
                writer.append(_probe_row(written))
                written += 1


def _publish_at(directory: Path, step: int) -> None:
    """Publish a verifying checkpoint of a ``SMALL_CONFIG``-shaped net at
    `step` -- the gates this exercises read only the step numbering."""
    save_checkpoint(
        directory,
        step,
        _small_net(0).state_dict(),
        {},
        {"iteration": step, "role": "ema"},
    )


def _spy_iteration_source(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, bool]]:
    """Record every ``(iteration, retain_arrays)`` passed to ``iteration_source``."""
    calls: list[tuple[int, bool]] = []
    real = campaign_loop.iteration_source

    def spy(
        root_arg: str | os.PathLike[str],
        iteration_arg: int,
        *,
        retain_arrays: bool = True,
    ) -> ConcatSource:
        calls.append((iteration_arg, retain_arrays))
        return real(root_arg, iteration_arg, retain_arrays=retain_arrays)

    monkeypatch.setattr(campaign_loop, "iteration_source", spy)
    return calls


def test_boundary_fresh_probe_rows_equal_a_fresh_unretained_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """U1b's claim (design §4.6): the window's retained source serves the
    exact rows a fresh unretained decode would, and so does `_disagreement`'s
    output computed from either one."""
    root = tmp_path / "root"
    _write_probe_iteration(root, 0, (3, 2))
    _write_probe_iteration(root, 5, (2, 3))
    monkeypatch.setenv(NET_ENV, SMALL_NET)
    campaign = _campaign(root)

    reference_probe = probe_module.sample_probe(
        iteration_source(root, 0, retain_arrays=False),
        probe_module.PROBE_SIZE,
        probe_module.probe_seed(campaign.run_seed, probe_module.PROBE_DOMAIN),
    )
    ema_state = _small_net(1).state_dict()
    trained = _small_net(2)

    retained = iteration_source(root, 5, retain_arrays=True)
    seed = probe_module.probe_seed(campaign.run_seed, probe_module.OOD_DOMAIN, 5)
    from_cache = probe_module.sample_probe(retained, probe_module.PROBE_SIZE, seed)
    from_decode = probe_module.sample_probe(
        iteration_source(root, 5, retain_arrays=False), probe_module.PROBE_SIZE, seed
    )
    assert torch.equal(from_cache.observation, from_decode.observation)
    assert torch.equal(from_cache.legal, from_decode.legal)

    measured_cached, aliased_cached = campaign_loop._disagreement(
        root,
        campaign,
        5,
        reference_probe,
        trained,
        ema_state,
        None,
        fresh_source=retained,
    )
    measured_decoded, aliased_decoded = campaign_loop._disagreement(
        root,
        campaign,
        5,
        reference_probe,
        trained,
        ema_state,
        None,
        fresh_source=None,
    )
    assert aliased_cached == aliased_decoded
    assert set(measured_cached) == set(measured_decoded)
    for key in measured_cached:
        assert float.hex(measured_cached[key]) == float.hex(measured_decoded[key]), (
            f"{key}: {measured_cached[key]!r} != {measured_decoded[key]!r}"
        )


def _u1b_boundary_rig(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, CampaignConfig, SelfPlayConfig]:
    """Iteration 0's boundary, plantable like
    ``test_loop_unit.py``'s/``test_window_floor.py``'s ``_close_a_planted_boundary``,
    but with a real (unmocked) ``_probe_set`` -- the frozen probe is warmed to
    disk here, before any test installs a spy, so a later call inside
    `_close_iteration` loads it back rather than decoding anything."""
    root = tmp_path / "root"
    _write_probe_iteration(root, 0, (3, 2))
    monkeypatch.setenv(NET_ENV, SMALL_NET)
    monkeypatch.setattr(
        campaign_loop, "reconcile_ema", lambda *args, **kwargs: None
    )
    monkeypatch.setenv(CHECKPOINT_ENV, "")  # registers the key: teardown undoes publish_to_server's write
    monkeypatch.delenv(CHECKPOINT_ENV)
    campaign = _campaign(root, steps_per_iteration=_U1B_STEPS_PER_ITERATION)
    selfplay = SelfPlayConfig(workers=1, process_batch_size=1, games_in_flight=1)
    _publish_at(campaign_loop.checkpoint_dir(root), _U1B_STEPS_PER_ITERATION)
    _publish_at(campaign_loop.ema_dir(root), _U1B_STEPS_PER_ITERATION)
    campaign_loop._probe_set(root, campaign)
    return root, campaign, selfplay


def _close_u1b_boundary(
    root: Path,
    campaign: CampaignConfig,
    selfplay: SelfPlayConfig,
    *,
    fresh_source: SampleSource | None,
) -> None:
    """Close iteration 0's boundary over :func:`_u1b_boundary_rig`'s root."""
    campaign_loop._close_iteration(
        root,
        campaign,
        selfplay,
        0,
        parameter_keys(_small_net(2)),
        served="",
        resume=None,
        trained=_small_net(2),
        history=[{TOTAL_KEY: 1.0}, {TOTAL_KEY: 0.9}],
        games=1,
        rows=4,
        stats=EMPTY_STATS,
        mutes={},
        previous_bn=None,
        pending_mute=None,
        results=[],
        fresh_source=fresh_source,
    )


def test_close_iteration_does_not_redecode_when_given_the_window_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Given the window's own source, `_close_iteration` decodes nothing more."""
    root, campaign, selfplay = _u1b_boundary_rig(tmp_path, monkeypatch)
    refs = campaign_window_refs(root, 0, WindowConfig())
    fresh_source = campaign_loop._boundary_fresh_source(root, 0, refs)
    assert fresh_source is not None, "an intact tree must be skip-free"

    calls = _spy_iteration_source(monkeypatch)
    _close_u1b_boundary(root, campaign, selfplay, fresh_source=fresh_source)

    assert calls == [], (
        f"iteration_source must not be called when fresh_source is given: {calls}"
    )


def test_boundary_redecodes_when_the_window_source_skipped_a_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A corrupt newest-iteration shard: the window source is not skip-free,
    so the boundary falls back to today's fresh unretained decode."""
    root, campaign, selfplay = _u1b_boundary_rig(tmp_path, monkeypatch)
    corrupt = shard_root(root, 0) / "worker_0_r0" / "shard-000001.npz"
    with corrupt.open("r+b") as handle:
        handle.truncate(4)

    refs = campaign_window_refs(root, 0, WindowConfig())
    fresh_source = campaign_loop._boundary_fresh_source(root, 0, refs)
    assert fresh_source is None, "a shard the window's decode skipped must not be reused"

    calls = _spy_iteration_source(monkeypatch)
    _close_u1b_boundary(root, campaign, selfplay, fresh_source=fresh_source)

    assert calls == [(0, False)], (
        f"a skip-free failure must fall back to today's fresh decode: {calls}"
    )
