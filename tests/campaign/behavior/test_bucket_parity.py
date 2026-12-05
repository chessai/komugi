"""Sync/async training parity: one real iteration, one real bucket (KOM-1240 U5d).

Moved here from U5c (review R5, contract section 7). The claim under test is
that ``bucket_loop._trainer_for``'s net-load and ``TrainStep``/``StepConfig``
construction, and ``run_bucket_campaign``'s ``training_iteration`` call
(contract section 6.1 step 6, items 6 and 7), are field-for-field what the
sync loop (``run_campaign``, loop.py:3298-3354) builds -- not merely "close
enough", which a drifted copy could still satisfy by accident. Both sides
call the *real* ``komugi.train.step.training_iteration`` (no fast-trainer
stand-in, unlike every other test in this module): the claim is specifically
about what gets handed to it, so the spy below records the call and then
lets it run for real.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import bucket_rig
import campaign_rig
import pytest

from komugi.campaign import bucket_loop

WALL_S: Final[float] = 600.0
_MIRROR_PROB: Final[float] = 0.5


def _spy(monkeypatch: pytest.MonkeyPatch, module: Any, captured: dict[str, Any]) -> None:
    """Wrap `module.training_iteration`: record the call, then run it for real."""
    real = module.training_iteration

    def spy_training_iteration(net: Any, source: Any, step: Any, **kwargs: Any) -> Any:
        captured["step_config"] = step.config
        captured["kwargs"] = {
            key: value
            for key, value in kwargs.items()
            # Both roots differ on purpose; the claim is about everything else.
            if key not in ("checkpoint_dir", "journal_path")
        }
        return real(net, source, step, **kwargs)

    monkeypatch.setattr(module, "training_iteration", spy_training_iteration)


def test_the_bucket_trainer_builds_run_campaigns_step_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both loops build one StepConfig and hand training_iteration one call.

    Both campaigns run at ``mirror_augment_prob = 0.5`` (KOM-1310) rather than
    the default: equality at a non-default value proves each builder forwards
    the campaign's field, and still implies equality of every other field.
    """
    sync_root = tmp_path / "sync"
    async_root = tmp_path / "async"
    sync_captured: dict[str, Any] = {}
    async_captured: dict[str, Any] = {}

    campaign_loop = campaign_rig.campaign_loop()
    _spy(monkeypatch, campaign_loop, sync_captured)

    def sync_call() -> object:
        with campaign_rig.small_net_env():
            return campaign_loop.run_campaign(
                campaign_rig.campaign_config(
                    sync_root, 1, mirror_augment_prob=_MIRROR_PROB
                ),
                campaign_rig.tiny_selfplay_config(),
                orchestrator_overrides=campaign_rig.orchestrator_overrides(),
                inference=campaign_rig.inference_config(),
            )

    sync_results = campaign_rig.walled(sync_call, WALL_S, "sync-parity").unwrap()
    assert sync_results, "the sync campaign never reached training_iteration"

    monkeypatch.setattr(bucket_rig.FakeSupervisor, "instances", [])
    monkeypatch.setattr(bucket_loop, "SelfPlaySupervisor", bucket_rig.FakeSupervisor)
    _spy(monkeypatch, bucket_loop, async_captured)

    def call() -> object:
        with campaign_rig.small_net_env():
            return bucket_loop.run_bucket_campaign(
                campaign_rig.campaign_config(
                    async_root, 1, mirror_augment_prob=_MIRROR_PROB
                ),
                campaign_rig.tiny_selfplay_config(),
                orchestrator_overrides=campaign_rig.orchestrator_overrides(),
                inference=campaign_rig.inference_config(),
                async_config=bucket_loop.AsyncLoopConfig(closed_poll_s=0.01),
            )

    async_results = campaign_rig.walled(call, WALL_S, "async-parity").unwrap()
    assert async_results, "the bucket loop never reached training_iteration"

    assert "step_config" in sync_captured and "step_config" in async_captured
    assert sync_captured["step_config"].mirror_augment_prob == _MIRROR_PROB
    assert sync_captured["step_config"] == async_captured["step_config"], (
        f"StepConfig drifted between the two loops:\n"
        f"sync:  {sync_captured['step_config']}\n"
        f"async: {async_captured['step_config']}"
    )

    sync_kwargs = sync_captured["kwargs"]
    async_kwargs = async_captured["kwargs"]
    assert sync_kwargs.keys() == async_kwargs.keys(), (sync_kwargs.keys(), async_kwargs.keys())
    for key in sync_kwargs:
        assert sync_kwargs[key] == async_kwargs[key], (
            f"training_iteration's {key!r} kwarg drifted: "
            f"sync={sync_kwargs[key]!r} async={async_kwargs[key]!r}"
        )
