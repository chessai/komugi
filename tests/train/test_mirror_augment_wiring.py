"""KOM-1294: the mirror-augmentation hook in :func:`training_iteration`.

Contracts pinned here:

* at ``mirror_augment_prob`` 0.0 nothing in :mod:`komugi.train.mirror` is
  called, and batches, history and every parameter equal the pre-mirror
  trainer's (one ``SeedSequence(rng_seed)`` index stream, nothing else);
* at 1.0 the trainer sees exactly the prob-0 rows, every one mirrored (the
  index stream is untouched by the flag stream);
* at 0.5 the flags are the successive ``mirror_flags(mirror_rng(seed), B, p)``
  draws, reproducibly;
* ``StepConfig.mirror_augment_prob`` is the LAST field, defaults to 0.0 and is
  validated in ``[0, 1]`` (NaN and inf refused);
* the journal extras (floats) and checkpoint meta (float, int) carry the prob
  and the iteration's flipped-row total at every prob.

The toy 81-action fixtures of ``test_step_unit.py`` are rejected by
``mirror_rows``, so the net here has the real 37341-action heads.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import torch

import komugi.train.step as step_module
from komugi.engine.action_encoding import ACTION_SIZE
from komugi.modes import MODE_FULL
from komugi.net import HeadsConfig, KomugiNet, NetConfig, TrunkConfig
from komugi.telemetry.journal import read_records
from komugi.telemetry.records import IterationMetrics
from komugi.terminations import TERMINATION_DECISIVE
from komugi.train.checkpoint import load_checkpoint
from komugi.train.losses import LossAssembler
from komugi.train.mirror import mirror_flags, mirror_rng, mirror_rows
from komugi.train.shards import stack_samples
from komugi.train.step import StepConfig, TrainStep, training_iteration
from komugi.train.wiring import MLH4_RECIPE

_ROWS = 24
_BATCH = 8
_STEPS = 3
_LR = 5e-3
_SEED = 1294

Batch = dict[str, torch.Tensor]


def _real_net(seed: int = 7) -> KomugiNet:
    """A one-block net with the real 37341-action / 461-plane heads."""
    return KomugiNet(
        NetConfig(
            trunk=TrunkConfig(in_planes=4, channels=8, blocks=1, gpool_every=3, seed=seed),
            heads=HeadsConfig(channels=8, seed=seed),
        )
    )


def _real_row(i: int) -> Batch:
    """One real-shaped training row, deterministic in `i`."""
    g = np.random.default_rng(2000 + i)
    observation = g.random((4, 9, 9)).astype(np.float32)
    ids = g.integers(0, ACTION_SIZE, size=5)
    policy = np.zeros(ACTION_SIZE, dtype=np.float32)
    policy[ids] = g.random(5).astype(np.float32) + 0.05
    policy /= policy.sum()
    final_control = g.integers(0, 3, size=(81,)).astype(np.int64)
    wdl = np.zeros(3, dtype=np.float32)
    wdl[i % 3] = 1.0
    return {
        "observation": torch.from_numpy(observation),
        "policy_target": torch.from_numpy(policy),
        "final_control": torch.from_numpy(final_control),
        "action": torch.tensor(int(ids[0]), dtype=torch.int64),
        "wdl_target": torch.from_numpy(wdl),
        "mlh_target": torch.tensor(0.25 * (i % 4), dtype=torch.float32),
        "policy_kl": torch.tensor(0.0, dtype=torch.float32),
        "ply": torch.tensor(i, dtype=torch.int64),
        "search_mode": torch.tensor(MODE_FULL, dtype=torch.int64),
        "termination": torch.tensor(TERMINATION_DECISIVE, dtype=torch.int64),
    }


def _source() -> list[Batch]:
    return [_real_row(i) for i in range(_ROWS)]


def _trainer(prob: float | None) -> tuple[KomugiNet, TrainStep]:
    """A fresh net and production-recipe step; `None` leaves the field unset."""
    net = _real_net()
    if prob is None:
        config = StepConfig(batch_size=_BATCH, lr=_LR)
    else:
        config = StepConfig(batch_size=_BATCH, lr=_LR, mirror_augment_prob=prob)
    return net, TrainStep(net, LossAssembler(MLH4_RECIPE), config)


def _capture(monkeypatch: pytest.MonkeyPatch, step: TrainStep) -> list[Batch]:
    """Record a clone of every batch `step.run` sees, then run it."""
    seen: list[Batch] = []
    original: Callable[[Mapping[str, torch.Tensor]], dict[str, float]] = step.run

    def rec(batch: Mapping[str, torch.Tensor]) -> dict[str, float]:
        seen.append({k: v.clone() for k, v in batch.items()})
        return original(batch)

    monkeypatch.setattr(step, "run", rec)
    return seen


def _run(
    monkeypatch: pytest.MonkeyPatch, prob: float | None, **kwargs: Any
) -> tuple[KomugiNet, list[dict[str, float]], list[Batch]]:
    net, step = _trainer(prob)
    seen = _capture(monkeypatch, step)
    history = training_iteration(
        net, _source(), step, steps=_STEPS, rng_seed=_SEED, **kwargs
    )
    return net, history, seen


def _reference_flags(prob: float) -> list[npt.NDArray[np.bool_]]:
    g = mirror_rng(_SEED)
    return [mirror_flags(g, _BATCH, prob) for _ in range(_STEPS)]


def _assert_batch_equal(got: Mapping[str, torch.Tensor], want: Mapping[str, torch.Tensor]) -> None:
    assert set(got) == set(want)
    for key in want:
        assert torch.equal(got[key], want[key]), key


def test_prob_zero_draws_nothing_and_matches_the_pre_mirror_trainer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At 0.0 no mirror function is called and the trainer is the old one."""

    def boom(*args: object, **kwargs: object) -> Any:
        raise AssertionError("a mirror function was called at prob 0.0")

    for name in ("mirror_rng", "mirror_flags", "mirror_rows"):
        monkeypatch.setattr(step_module, name, boom)

    net, step = _trainer(None)
    assert step.config.mirror_augment_prob == 0.0
    seen = _capture(monkeypatch, step)
    history = training_iteration(net, _source(), step, steps=_STEPS, rng_seed=_SEED)

    # The pre-ticket trainer: one index generator, created once.
    ref_net, ref_step = _trainer(None)
    source = _source()
    g = np.random.default_rng(np.random.SeedSequence(_SEED))
    ref_batches: list[Batch] = []
    ref_history: list[dict[str, float]] = []
    for _ in range(_STEPS):
        rows = g.integers(0, _ROWS, size=_BATCH)
        batch = stack_samples([source[int(r)] for r in rows])
        ref_batches.append({k: v.clone() for k, v in batch.items()})
        ref_history.append(ref_step.run(batch))

    assert len(seen) == _STEPS
    for got, want in zip(seen, ref_batches, strict=True):
        _assert_batch_equal(got, want)
    assert history == ref_history
    ref_params = dict(ref_net.named_parameters())
    for name, param in net.named_parameters():
        assert torch.equal(param, ref_params[name]), name

    _, explicit_history, _ = _run(monkeypatch, 0.0)
    assert explicit_history == history


def test_prob_one_trains_on_the_prob_zero_rows_mirrored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The index stream is untouched: prob 1 = the prob-0 rows, all mirrored."""
    _, _, b0 = _run(monkeypatch, 0.0)
    _, history, b1 = _run(monkeypatch, 1.0)
    assert len(b0) == len(b1) == _STEPS
    everything = torch.ones(_BATCH, dtype=torch.bool)
    for got, base in zip(b1, b0, strict=True):
        _assert_batch_equal(got, mirror_rows(base, everything))
        assert torch.equal(got["observation"], base["observation"].flip(-1))
        assert not torch.equal(got["observation"], base["observation"])
    assert all(math.isfinite(v) for record in history for v in record.values())


def test_prob_half_flags_follow_the_mirror_stream_and_reproduce(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At 0.5 the flags are the mirror stream's successive draws, reproducibly."""
    _, _, b0 = _run(monkeypatch, 0.0)
    _, history, bh = _run(monkeypatch, 0.5)
    flags = _reference_flags(0.5)
    for got, base, f in zip(bh, b0, flags, strict=True):
        _assert_batch_equal(got, mirror_rows(base, torch.from_numpy(f)))
    every = np.concatenate(flags)
    assert every.any() and not every.all()

    _, history2, bh2 = _run(monkeypatch, 0.5)
    for got, again in zip(bh, bh2, strict=True):
        _assert_batch_equal(again, got)
    assert history2 == history


def test_step_config_validates_mirror_augment_prob() -> None:
    """Refused outside [0, 1] (NaN, inf too); the field is last, default 0.0."""
    for bad in (-0.1, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="mirror_augment_prob"):
            StepConfig(batch_size=_BATCH, lr=_LR, mirror_augment_prob=bad)
    for good in (0.0, 0.5, 1.0):
        assert StepConfig(batch_size=_BATCH, lr=_LR, mirror_augment_prob=good).mirror_augment_prob == good
    last = dataclasses.fields(StepConfig)[-1]
    assert last.name == "mirror_augment_prob"
    assert last.default == 0.0


@pytest.mark.parametrize("prob", [0.0, 0.5, 1.0])
def test_iteration_stamps_prob_and_flipped_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, prob: float
) -> None:
    """Meta: prob (float) + flipped-row total (int); journal: both as floats."""
    journal = tmp_path / "telemetry.jsonl"
    _run(
        monkeypatch,
        prob,
        checkpoint_dir=str(tmp_path / "ckpt"),
        journal_path=str(journal),
    )
    if prob == 0.0:
        expected = 0
    elif prob == 1.0:
        expected = _STEPS * _BATCH
    else:
        expected = int(np.concatenate(_reference_flags(prob)).sum())

    checkpoint = load_checkpoint(tmp_path / "ckpt")
    assert checkpoint is not None
    assert checkpoint.meta["mirror_augment_prob"] == prob
    flipped = checkpoint.meta["mirror_flipped_rows"]
    assert type(flipped) is int
    assert flipped == expected

    read = read_records(journal, IterationMetrics)
    assert read.ok
    assert len(read.records) == 1
    extras = read.records[0].extras
    assert type(extras["mirror_augment_prob"]) is float
    assert extras["mirror_augment_prob"] == prob
    assert type(extras["mirror_flipped_rows"]) is float
    assert extras["mirror_flipped_rows"] == float(expected)
