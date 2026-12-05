"""Self-test for :mod:`bucket_rig` (KOM-1240 U5r, contract §6A).

Every test here plants a ``bucket.json`` gate with
:func:`~komugi.selfplay.asyncloop.write_bucket_spec` and drives
:class:`bucket_rig.FakeSupervisor` directly -- no campaign loop involved, and
nothing here imports ``komugi.campaign.bucket_loop`` (that module does not
exist until U5c).
"""

from __future__ import annotations

import types
from pathlib import Path

import bucket_rig
import campaign_rig
import pytest
import torch

from komugi.selfplay.asyncloop import (
    BucketSpec,
    bucket_dir,
    bucket_shard_root,
    is_closed,
    read_swap_acks,
    write_bucket_spec,
)
from komugi.selfplay.orchestrate import OrchestratorConfig, SupervisorConfig
from komugi.selfplay.records import SCHEMA
from komugi.train.checkpoint import load_checkpoint_file, save_checkpoint
from komugi.train.digest import canonical_digest, parameter_keys
from komugi.train.shards import ShardReader


def _linear_net() -> torch.nn.Module:
    """A buffer-free module: parameter keys are exactly ``weight``/``bias``."""
    return torch.nn.Linear(3, 2)


def _bn_net() -> torch.nn.Module:
    """A module with BatchNorm buffers (``running_mean``/``running_var``/
    ``num_batches_tracked``) alongside its ``weight``/``bias`` parameters --
    the shape the U5r verifier finding needs to be caught at all (section 6A)."""
    return torch.nn.BatchNorm2d(4)


def _config(root: Path, first: int, end: int, workers: int) -> SupervisorConfig:
    """A real :class:`SupervisorConfig` over `root`, at this suite's tiny sizes."""
    orchestrator = OrchestratorConfig(
        run_seed=1,
        workers=workers,
        games_per_worker=1,
        shard_root=str(root / "unused_shard_root"),
        **campaign_rig.orchestrator_overrides(),
    )
    return SupervisorConfig(
        root=str(root), first_bucket=first, end_bucket=end, orchestrator=orchestrator
    )


def _save_checkpoint(directory: Path, step: int, net: torch.nn.Module) -> Path:
    """Write `net`'s state dict as a real, verifiable checkpoint file."""
    return save_checkpoint(
        directory, step, dict(net.state_dict()), {}, {"iteration": step, "role": "test"}
    )


def test_fake_closes_every_granted_bucket_with_unique_game_ids(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_bucket_spec(root, BucketSpec(bucket=0, run_seed=1, book_path="", book_fraction=0.0))
    write_bucket_spec(root, BucketSpec(bucket=1, run_seed=1, book_path="", book_fraction=0.0))
    config = _config(root, first=0, end=2, workers=2)
    selfplay = campaign_rig.tiny_selfplay_config(games_in_flight=2)
    inference = campaign_rig.inference_config(shards=1)
    sup = bucket_rig.FakeSupervisor(
        _linear_net, config, selfplay, inference, rows_per_lane=3
    )
    sup.start()
    status = sup.poll()

    assert status.closed == (0, 1)
    assert not status.running
    assert is_closed(root, 0)
    assert is_closed(root, 1)

    game_ids: list[int] = []
    for bucket in (0, 1):
        for directory in sorted(bucket_shard_root(root, bucket).glob("worker_*")):
            reader = ShardReader(directory, schema=SCHEMA)
            game_ids.extend(int(reader[i]["game_id"]) for i in range(len(reader)))
    # 2 buckets * 2 workers * 2 lanes * 3 rows_per_lane.
    assert len(game_ids) == 24
    assert len(game_ids) == len(set(game_ids))


def test_fake_hold_partial_leaves_the_bucket_open_with_half_its_rows(tmp_path: Path) -> None:
    root = tmp_path / "root"
    write_bucket_spec(root, BucketSpec(bucket=0, run_seed=1, book_path="", book_fraction=0.0))
    config = _config(root, first=0, end=1, workers=1)
    selfplay = campaign_rig.tiny_selfplay_config(games_in_flight=1)
    inference = campaign_rig.inference_config(shards=1)
    sup = bucket_rig.FakeSupervisor(
        _linear_net,
        config,
        selfplay,
        inference,
        rows_per_lane=4,
        hold_partial=frozenset({0}),
    )
    sup.start()
    status = sup.poll()

    assert not is_closed(root, 0)
    assert status.running
    assert status.closed == ()

    directories = list(bucket_shard_root(root, 0).glob("worker_*"))
    assert len(directories) == 1
    reader = ShardReader(directories[0], schema=SCHEMA)
    assert len(reader) == 2


def test_fake_publish_acks_every_shard_with_the_file_digest(tmp_path: Path) -> None:
    root = tmp_path / "root"
    config = _config(root, first=0, end=1, workers=1)
    selfplay = campaign_rig.tiny_selfplay_config(games_in_flight=1)
    inference = campaign_rig.inference_config(shards=3)
    sup = bucket_rig.FakeSupervisor(_linear_net, config, selfplay, inference)
    sup.start()

    path = _save_checkpoint(tmp_path / "ckpt", 10, _linear_net())
    count = sup.publish(str(path))
    assert count == 1

    checkpoint = load_checkpoint_file(path)
    assert checkpoint is not None
    expected = canonical_digest(checkpoint.model_state, parameter_keys(_linear_net())).sha256

    acks = read_swap_acks(sup.poll().ack_dir)
    assert set(acks) == {0, 1, 2}
    for shard in range(3):
        shard_acks = acks[shard]
        assert len(shard_acks) == 1
        ack = shard_acks[0]
        assert ack.ok
        assert ack.sha256 == expected
        assert ack.publish == 1
        assert ack.ema_step == checkpoint.step

    # A second publish increments the count and acks again.
    path2 = _save_checkpoint(tmp_path / "ckpt", 20, _linear_net())
    assert sup.publish(str(path2)) == 2
    acks2 = read_swap_acks(sup.poll().ack_dir)
    assert len(acks2[0]) == 2
    assert acks2[0][1].publish == 2


def test_fake_drop_wrong_digest_and_refuse_knobs(tmp_path: Path) -> None:
    root = tmp_path / "root"
    config = _config(root, first=0, end=1, workers=1)
    selfplay = campaign_rig.tiny_selfplay_config(games_in_flight=1)
    inference = campaign_rig.inference_config(shards=3)
    sup = bucket_rig.FakeSupervisor(
        _linear_net,
        config,
        selfplay,
        inference,
        drop_acks=frozenset({0}),
        wrong_digest=frozenset({1}),
        refuse=frozenset({2}),
    )
    sup.start()

    path = _save_checkpoint(tmp_path / "ckpt", 1, _linear_net())
    sup.publish(str(path))
    checkpoint = load_checkpoint_file(path)
    assert checkpoint is not None
    expected = canonical_digest(checkpoint.model_state, parameter_keys(_linear_net())).sha256

    acks = read_swap_acks(sup.poll().ack_dir)
    assert 0 not in acks

    wrong = acks[1][0]
    assert wrong.ok
    assert wrong.sha256 is not None
    assert wrong.sha256 != expected

    refused = acks[2][0]
    assert not refused.ok
    assert refused.error is not None
    assert refused.sha256 is None


def test_fake_fatal_when_and_running_false_after_the_last_bucket(tmp_path: Path) -> None:
    selfplay = campaign_rig.tiny_selfplay_config(games_in_flight=1)
    inference = campaign_rig.inference_config(shards=1)

    def _fatal(sup: bucket_rig.FakeSupervisor) -> str | None:
        return "planted: fatal_when fired" if sup.closed else None

    fatal_root = tmp_path / "fatal"
    write_bucket_spec(
        fatal_root, BucketSpec(bucket=0, run_seed=1, book_path="", book_fraction=0.0)
    )
    fatal_config = _config(fatal_root, first=0, end=1, workers=1)
    fatal_sup = bucket_rig.FakeSupervisor(
        _linear_net, fatal_config, selfplay, inference, fatal_when=_fatal
    )
    fatal_sup.start()
    fatal_status = fatal_sup.poll()
    assert fatal_status.fatal == "planted: fatal_when fired"
    assert not fatal_status.running
    # Latched: a second poll does not change the message.
    assert fatal_sup.poll().fatal == fatal_status.fatal

    clean_root = tmp_path / "clean"
    write_bucket_spec(
        clean_root, BucketSpec(bucket=0, run_seed=1, book_path="", book_fraction=0.0)
    )
    clean_config = _config(clean_root, first=0, end=1, workers=1)
    clean_sup = bucket_rig.FakeSupervisor(_linear_net, clean_config, selfplay, inference)
    clean_sup.start()
    clean_status = clean_sup.poll()
    assert clean_status.fatal is None
    assert clean_status.closed == (0,)
    assert not clean_status.running


def test_fake_start_resets_open_buckets(tmp_path: Path) -> None:
    root = tmp_path / "root"
    directory = bucket_dir(root, 0)
    (directory / "shards" / "worker_0_r0").mkdir(parents=True)
    (directory / "shards" / "worker_0_r0" / "stray.npz").write_bytes(b"stray")
    (directory / "lanes").mkdir(parents=True)
    (directory / "lanes" / "worker_0_l0.json").write_text("{}")

    config = _config(root, first=0, end=1, workers=1)
    selfplay = campaign_rig.tiny_selfplay_config(games_in_flight=1)
    inference = campaign_rig.inference_config(shards=1)
    sup = bucket_rig.FakeSupervisor(_linear_net, config, selfplay, inference)
    sup.start()

    assert not (directory / "shards").exists()
    assert not (directory / "lanes").exists()


def test_fake_ack_digest_matches_the_trainer_on_a_net_with_buffers(tmp_path: Path) -> None:
    root = tmp_path / "root"
    config = _config(root, first=0, end=1, workers=1)
    selfplay = campaign_rig.tiny_selfplay_config(games_in_flight=1)
    inference = campaign_rig.inference_config(shards=1)
    sup = bucket_rig.FakeSupervisor(_bn_net, config, selfplay, inference)
    sup.start()

    path = _save_checkpoint(tmp_path / "ckpt", 1, _bn_net())
    sup.publish(str(path))

    checkpoint = load_checkpoint_file(path)
    assert checkpoint is not None
    state = checkpoint.model_state
    trainer_digest = canonical_digest(state, parameter_keys(_bn_net())).sha256
    buggy_digest = canonical_digest(state, tuple(sorted(state.keys()))).sha256
    assert trainer_digest != buggy_digest, "fixture has no buffers to distinguish on"

    ack = read_swap_acks(sup.poll().ack_dir)[0][0]
    assert ack.ok
    assert ack.sha256 == trainer_digest
    assert ack.sha256 != buggy_digest


def test_install_fast_trainer_patches_training_iteration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The installed stand-in moves every parameter and publishes a checkpoint."""
    loop_module = types.ModuleType("bucket_rig_fake_loop_module")
    setattr(loop_module, "training_iteration", None)  # patched target must pre-exist
    history = ({"total": 1.0},)
    bucket_rig.install_fast_trainer(monkeypatch, loop_module, history=history)

    net = _linear_net()
    before = {name: tensor.clone() for name, tensor in net.named_parameters()}
    checkpoint_dir = tmp_path / "ckpt"

    class _Optimizer:
        def state_dict(self) -> dict[str, object]:
            return {}

    class _Step:
        optimizer = _Optimizer()

    result = loop_module.training_iteration(
        net,
        None,
        _Step(),
        steps=5,
        rng_seed=0,
        checkpoint_dir=checkpoint_dir,
        iteration=0,
        global_step_base=0,
    )

    assert result == [dict(entry) for entry in history]
    for name, tensor in net.named_parameters():
        assert not torch.equal(tensor, before[name])
    refs = list(checkpoint_dir.glob("checkpoint-*.pt"))
    assert len(refs) == 1
