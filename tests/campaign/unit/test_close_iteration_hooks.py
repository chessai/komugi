"""KOM-1240 U4b: ``_close_iteration(hooks=)`` and ``_run_gauntlet(shard_threads=)``.

Fixtures mirror ``test_window_floor.py``'s ``_close_a_planted_boundary``: a
real iteration-0 boundary over a planted root, never a reimplementation of
``_close_iteration``. The one addition here is ``CHECKPOINT_ENV`` set to the
planted EMA file (rather than left unset), so ``record_fingerprints`` writes a
``SELF_PLAY`` record and the swap gate has a real fingerprint to be handed.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from komugi.campaign import boundary as boundary_checks
from komugi.campaign import gauntlet as gauntlet_module
from komugi.campaign import loop as campaign_loop
from komugi.campaign import pause
from komugi.campaign import pinned
from komugi.campaign.factory import CHECKPOINT_ENV, SMALL_CONFIG
from komugi.campaign.game_stats import game_stats
from komugi.campaign.loop import (
    CampaignConfig,
    checkpoint_dir,
    ema_dir,
    shard_root,
)
from komugi.config import SelfPlayConfig
from komugi.net import KomugiNet
from komugi.selfplay.asyncloop import SwapAck
from komugi.train.checkpoint import load_checkpoint, load_checkpoint_file, save_checkpoint
from komugi.train.digest import canonical_digest, parameter_keys
from komugi.train.step import TOTAL_KEY

_BOUNDARY_STEPS = 8

_RUN_CAMPAIGN_SHA256 = (
    "1220289119337a1e1bb0237c329080c206ad79d70fb91f65ae74404e2a6feb42"
)
"""sha256 of ``inspect.getsource(run_campaign)`` with the KOM-1423 block below
removed.

Re-pinned by KOM-1357 (StepConfig gained draft_bootstrap_beta and
draft_value_weight from the campaign).
Re-pinned by KOM-1317 (StepConfig gained surprise_alpha from the campaign).
Re-pinned by KOM-1310 (StepConfig gained mirror_augment_prob); first pinned
at 06d17c68 by U4b.

U4b's contract (docs/design/kom1240-u4-u6-contracts.md §3.4) pins this so no
unit, including this one, can edit ``run_campaign`` while adding the hook.
"""

# KOM-1423: the one block run_campaign has gained since the U4b baseline. The
# pin removes exactly this block and checks the rest is still the baseline, so
# any other edit to run_campaign still fails it; it also pins the block's place,
# right after campaign_lane_fit and before apply_startup_state can archive or
# consume a PAUSED/ACK (KOM-1427, KOM-1423 review finding 4).
_KOM1423_AFTER = "    campaign_lane_fit(campaign, selfplay)\n"
_KOM1423_DRAFT_NET_REFUSAL = """\
    if selfplay.draft_net is not None:
        # KOM-1423: only run_bucket_campaign's supervisor serves a separate
        # draft net (KOM-1410 S); refused before the root is touched.
        raise ValueError(
            f"run_campaign serves one net, but selfplay.draft_net is "
            f"{selfplay.draft_net!r}: a separate draft net is served only by "
            f"run_bucket_campaign"
        )
"""


def _campaign(root: Path) -> CampaignConfig:
    """A minimal valid single-iteration campaign rooted at `root`."""
    return CampaignConfig(
        iterations=1,
        run_seed=11,
        root=str(root),
        steps_per_iteration=_BOUNDARY_STEPS,
        batch_size=2,
        lr=1e-3,
        workers=1,
        games_per_worker=1,
    )


def _publish_at(directory: Path, step: int) -> None:
    """Publish a verifying checkpoint of the small net at `step` under `directory`."""
    save_checkpoint(
        directory,
        step,
        KomugiNet(SMALL_CONFIG).state_dict(),
        {},
        {"iteration": step, "role": "ema"},
    )


def _close_a_hooked_boundary(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    hooks: boundary_checks.BoundaryHooks | None,
    history: Sequence[Mapping[str, float]] = ({TOTAL_KEY: 1.0}, {TOTAL_KEY: 0.9}),
) -> Path:
    """Run iteration 0's real boundary over a planted root; return the served EMA path.

    Same two stand-ins ``test_window_floor.py``'s twin uses (a planted EMA
    publish, a skipped probe), plus ``CHECKPOINT_ENV`` pointed at the planted
    EMA file so a ``SELF_PLAY`` fingerprint exists for the swap gate to be
    handed (KOM-1240 U4b §3.4 fixture).
    """
    root.mkdir(parents=True, exist_ok=True)
    campaign = _campaign(root)
    _publish_at(checkpoint_dir(root), _BOUNDARY_STEPS)
    _publish_at(ema_dir(root), _BOUNDARY_STEPS)
    served = load_checkpoint(ema_dir(root))
    assert served is not None
    monkeypatch.setenv(CHECKPOINT_ENV, str(served.path))

    def already_published(*args: object, **kwargs: object) -> tuple[int, ...]:
        return ()

    def no_probe(*args: object, **kwargs: object) -> tuple[None, str]:
        return (None, "")

    monkeypatch.setattr(campaign_loop, "reconcile_ema", already_published)
    monkeypatch.setattr(campaign_loop, "_probe_set", no_probe)

    campaign_loop._close_iteration(
        root,
        campaign,
        SelfPlayConfig(workers=1, process_batch_size=1, games_in_flight=1),
        0,
        parameter_keys(KomugiNet(SMALL_CONFIG)),
        served=str(served.path),
        resume=None,
        trained=KomugiNet(SMALL_CONFIG),
        history=list(history),
        games=1,
        rows=4,
        stats=game_stats(shard_root(root, 0)),
        mutes={},
        previous_bn=None,
        pending_mute=None,
        results=[],
        hooks=hooks,
    )
    return served.path


def _passing_evidence() -> boundary_checks.SwapEvidence:
    """Nothing published: ``evaluate_swap_acks`` step 1's trivial pass."""
    return boundary_checks.SwapEvidence(
        iteration=0,
        publish=0,
        path="",
        published_at=0.0,
        expected_sha256="",
        shards=1,
        bound_s=120.0,
        acks={},
        collected_at=0.0,
        health=boundary_checks.SelfPlayHealth(fatal=None, finished=False),
    )


def _stalled_evidence() -> boundary_checks.SwapEvidence:
    """One shard, no ack at all, well past a zero bound: the stall branch fires."""
    return boundary_checks.SwapEvidence(
        iteration=0,
        publish=1,
        path="ema.pt",
        published_at=0.0,
        expected_sha256="",
        shards=1,
        bound_s=0.0,
        acks={},
        collected_at=1.0,
        health=boundary_checks.SelfPlayHealth(fatal=None, finished=False),
    )


def _refused_and_wrong_digest_evidence() -> boundary_checks.SwapEvidence:
    """Shard 0 refused the publish; shard 1 acked it under the wrong digest.

    Refusal fires ``SWAP_STALLED`` at once (U4a decision 2), so shard 1's
    digest mismatch -- which would otherwise be ``CROSS_ROLE`` -- is never
    reached.
    """
    now = 10.0
    return boundary_checks.SwapEvidence(
        iteration=0,
        publish=1,
        path="ema.pt",
        published_at=0.0,
        expected_sha256="cafebabe",
        shards=2,
        bound_s=120.0,
        acks={
            0: (
                SwapAck(
                    shard=0,
                    publish=1,
                    path="ema.pt",
                    ema_step=None,
                    sha256=None,
                    param_count=None,
                    data_ptr_stable=True,
                    ok=False,
                    error="load failed",
                    applied_at=now,
                    pid=111,
                ),
            ),
            1: (
                SwapAck(
                    shard=1,
                    publish=1,
                    path="ema.pt",
                    ema_step=8,
                    sha256="deadbeef",
                    param_count=10,
                    data_ptr_stable=True,
                    ok=True,
                    error=None,
                    applied_at=now,
                    pid=222,
                ),
            ),
        },
        collected_at=now,
        health=boundary_checks.SelfPlayHealth(fatal=None, finished=False),
    )


# --------------------------------------------------------------------------- #
# _close_iteration(hooks=)
# --------------------------------------------------------------------------- #


def test_an_unhooked_boundary_never_consults_the_swap_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``hooks=None`` (the default) must not reach ``evaluate_swap_acks``."""

    def _boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("evaluate_swap_acks must not run when hooks is None")

    monkeypatch.setattr(boundary_checks, "evaluate_swap_acks", _boom)
    _close_a_hooked_boundary(tmp_path / "root", monkeypatch, hooks=None)


def test_a_stalled_swap_pauses_after_the_campaign_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stalled swap gate pauses, with the campaign record already written."""
    root = tmp_path / "root"
    hooks = boundary_checks.BoundaryHooks(swap_gate=lambda i, sha: _stalled_evidence())

    with pytest.raises(pause.CampaignPaused):
        _close_a_hooked_boundary(root, monkeypatch, hooks=hooks)

    assert campaign_loop.boundary_committed(root, 0)
    record = pause.read_pause(root)
    assert record is not None
    assert record.tripwire == pinned.SWAP_STALLED


def test_swap_stalled_outranks_cross_role_in_one_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refusal alongside a wrong-digest ack fires ``SWAP_STALLED``, not ``CROSS_ROLE``."""
    root = tmp_path / "root"
    hooks = boundary_checks.BoundaryHooks(
        swap_gate=lambda i, sha: _refused_and_wrong_digest_evidence()
    )

    with pytest.raises(pause.CampaignPaused):
        _close_a_hooked_boundary(root, monkeypatch, hooks=hooks)

    record = pause.read_pause(root)
    assert record is not None
    assert record.tripwire == pinned.SWAP_STALLED


def test_a_diverged_boundary_still_pauses_on_its_divergence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-finite loss, plus a stalled swap gate, pauses on the divergence.

    ``BoundaryOutcome.fire`` keeps the first armed tripwire: the loss bound
    runs before the swap gate, so a NaN total must win even though the swap
    gate also fires.
    """
    root = tmp_path / "root"
    hooks = boundary_checks.BoundaryHooks(swap_gate=lambda i, sha: _stalled_evidence())

    with pytest.raises(pause.CampaignPaused):
        _close_a_hooked_boundary(
            root, monkeypatch, hooks=hooks, history=[{TOTAL_KEY: float("nan")}]
        )

    record = pause.read_pause(root)
    assert record is not None
    assert record.tripwire == pinned.NON_FINITE_LOSS


def test_the_swap_gate_is_handed_the_self_play_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``hooks.swap_gate`` is called with ``(iteration, served_sha256(fingerprints))``."""
    root = tmp_path / "root"
    seen: list[tuple[int, str]] = []

    def record_gate(iteration: int, served_sha256: str) -> boundary_checks.SwapEvidence:
        seen.append((iteration, served_sha256))
        return _passing_evidence()

    hooks = boundary_checks.BoundaryHooks(swap_gate=record_gate)
    served_path = _close_a_hooked_boundary(root, monkeypatch, hooks=hooks)

    served_checkpoint = load_checkpoint_file(served_path)
    assert served_checkpoint is not None
    expected = canonical_digest(
        served_checkpoint.model_state, parameter_keys(KomugiNet(SMALL_CONFIG))
    ).sha256
    assert seen == [(0, expected)]


# --------------------------------------------------------------------------- #
# _run_gauntlet(shard_threads=)
# --------------------------------------------------------------------------- #


class _RunGauntletCalled(Exception):
    """Raised by the spy once ``run_gauntlet`` is called: no game is played."""


def test_gauntlet_threads_reach_run_gauntlet_only_when_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_run_gauntlet`` forwards ``shard_threads`` iff it was given one.

    Driven directly, as ``test_rules_threading_loop.py``'s
    ``test_run_gauntlet_is_called_with_the_selfplay_engine_rules`` does:
    ``_run_gauntlet`` is a plain function with no training/self-play side
    effects.
    """
    campaign = campaign_loop.CampaignConfig(
        iterations=4,
        run_seed=11,
        root=str(tmp_path),
        steps_per_iteration=4,
        batch_size=2,
        lr=1e-3,
        workers=1,
        games_per_worker=1,
    )
    selfplay = SelfPlayConfig(workers=1, process_batch_size=1)
    pin = gauntlet_module.AnchorPin(
        generation=0,
        pinned_at_iteration=0,
        path=str(tmp_path / "anchor.pt"),
        name_digest="0" * 16,
        weight_sha256="a" * 64,
        bn_sha256="b" * 64,
        m=2,
        n=2,
        games=4,
        floor=0.35,
        draw_score=0.2,
        engine_rules="legacy",
    )

    class _Challenger:
        """The newest EMA, as much of it as ``_run_gauntlet`` reads."""

        path = tmp_path / "ema.pt"
        step = 8

    monkeypatch.setattr(campaign_loop, "_anchor_for", lambda *a, **k: pin)
    monkeypatch.setattr(campaign_loop, "load_checkpoint", lambda _d: _Challenger())

    _absent = object()
    seen: list[object] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("shard_threads", _absent))
        raise _RunGauntletCalled

    monkeypatch.setattr(gauntlet_module, "run_gauntlet", spy)

    with pytest.raises(_RunGauntletCalled):
        campaign_loop._run_gauntlet(
            tmp_path,
            campaign,
            selfplay,
            3,
            ("w",),
            [],
            boundary_checks.BoundaryOutcome(),
            {},
        )
    with pytest.raises(_RunGauntletCalled):
        campaign_loop._run_gauntlet(
            tmp_path,
            campaign,
            selfplay,
            3,
            ("w",),
            [],
            boundary_checks.BoundaryOutcome(),
            {},
            shard_threads=4,
        )

    assert seen == [_absent, 4]


# --------------------------------------------------------------------------- #
# run_campaign stays untouched
# --------------------------------------------------------------------------- #


def test_run_campaign_never_passes_boundary_hooks() -> None:
    """``run_campaign``'s source names no ``hooks=`` keyword and no ``BoundaryHooks``."""
    source = inspect.getsource(campaign_loop.run_campaign)
    tree = ast.parse(source)
    (node,) = tree.body
    assert isinstance(node, ast.FunctionDef)

    for call in ast.walk(node):
        if isinstance(call, ast.Call):
            for keyword in call.keywords:
                assert keyword.arg != "hooks", "run_campaign must pass no hooks="

    names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    assert "BoundaryHooks" not in names


def test_run_campaign_source_is_unchanged() -> None:
    """``run_campaign``'s source is the pinned U4b baseline plus exactly the KOM-1423 draft-net refusal."""
    source = inspect.getsource(campaign_loop.run_campaign)
    assert source.count(_KOM1423_DRAFT_NET_REFUSAL) == 1
    assert source.count(_KOM1423_AFTER + _KOM1423_DRAFT_NET_REFUSAL) == 1
    baseline = source.replace(_KOM1423_DRAFT_NET_REFUSAL, "")
    assert hashlib.sha256(baseline.encode()).hexdigest() == _RUN_CAMPAIGN_SHA256
