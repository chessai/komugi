"""KOM-1423 (KOM-1410 S): the campaign hands every self-play server the separate draft net, and every path that cannot serve it refuses.

serving_draft_route builds the pinned net (sha256, meta kind, seam checked); draft_factory_for binds it with functools.partial in the
campaign's process after verifying the pin and refusing surprise_alpha > 0; SelfPlaySupervisor forwards it to _launch, which gives it to
every server shard; run_campaign, serial_debug and run_selfplay (via _launch) refuse a draft net. No process is spawned here.

KOM-1427 (the KOM-1423 review's probes): the bucket campaign's hand-off, every relaunch, every shard, the refusals' place before
startup state, the False seam, the plane map, a partial of a closure, and a file swapped between hashing and loading.
"""

from __future__ import annotations

import functools
import multiprocessing
import hashlib
import pickle
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from komugi.campaign import bucket_loop
from komugi.campaign import factory as factory_module
from komugi.campaign.bucket_loop import draft_factory_for, run_bucket_campaign
from komugi.campaign.factory import (
    DEVICE_ENV,
    IN_PLANES,
    NET_ENV,
    NUM_ACTIONS,
    SMALL_CONFIG,
    SMALL_NET,
    serving_draft_route,
    small_serving_net,
)
from komugi.campaign.loop import CampaignConfig, run_campaign
from komugi.campaign.pause import INTERRUPT_CLASS, PauseRecord, write_pause
from komugi.config import SelfPlayConfig
from komugi.net import KomugiNet
from komugi.selfplay import orchestrate
from komugi.selfplay.inference import DraftRoute, InferenceConfig, serve_shard
from komugi.selfplay.orchestrate import (
    OrchestratorConfig,
    SelfPlaySupervisor,
    SupervisorConfig,
    require_module_level_factory,
    serial_debug,
)
from komugi.train.checkpoint import CheckpointWarning, load_checkpoint_file, save_checkpoint

_SEAM = 0.19287


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_dn(directory: Path, meta: dict[str, Any]) -> tuple[Path, KomugiNet]:
    torch.manual_seed(7)
    net = KomugiNet(SMALL_CONFIG)
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.01)
    return save_checkpoint(directory, 22000, net.state_dict(), {}, meta), net


@pytest.fixture
def dn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, KomugiNet]:
    monkeypatch.setenv(NET_ENV, SMALL_NET)
    monkeypatch.delenv(DEVICE_ENV, raising=False)
    return _write_dn(tmp_path / "dn", {"kind": "draft_net", "draft_seam": _SEAM})


def _no_supervisor(*_args: Any, **_kwargs: Any) -> Any:
    """Stands in for bucket_loop.SelfPlaySupervisor where a refusal is expected first: a regression fails fast, spawning nothing."""
    raise AssertionError("SelfPlaySupervisor was reached: the refusal did not happen first")


def _sp(path: Path | None = None, sha: str | None = None, seam: float = 0.0) -> SelfPlayConfig:
    if path is None:
        return SelfPlayConfig(workers=1, process_batch_size=1)
    return SelfPlayConfig(workers=1, process_batch_size=1, draft_net=str(path), draft_net_sha256=sha, draft_seam=seam)


def _campaign(root: Path, **overrides: Any) -> CampaignConfig:
    fields: dict[str, Any] = {"iterations": 3, "run_seed": 11, "root": str(root), "steps_per_iteration": 4, "batch_size": 2,
                              "lr": 1e-3, "workers": 1, "games_per_worker": 1}
    fields.update(overrides)
    return CampaignConfig(**fields)


def _inference() -> InferenceConfig:
    return InferenceConfig(in_planes=IN_PLANES, num_actions=NUM_ACTIONS)


def test_serving_draft_route_builds_the_pinned_net(dn: tuple[Path, KomugiNet]) -> None:
    path, saved = dn
    route = serving_draft_route(str(path), _sha(path), _SEAM)
    assert isinstance(route, DraftRoute)
    assert route.seam == _SEAM
    assert not route.net.training, "served nets are in eval mode"
    got, want = route.net.state_dict(), saved.state_dict()
    assert got.keys() == want.keys()
    assert all(torch.equal(got[k], want[k]) for k in want), "the weights are the file's"


def test_a_wrong_sha256_is_refused(dn: tuple[Path, KomugiNet]) -> None:
    path, _ = dn
    with pytest.raises(ValueError, match="sha256"):
        serving_draft_route(str(path), "0" * 64, _SEAM)


def test_a_main_net_checkpoint_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(NET_ENV, SMALL_NET)
    path, _ = _write_dn(tmp_path / "main", {"draft_seam": _SEAM})
    with pytest.raises(ValueError, match="kind"):
        serving_draft_route(str(path), _sha(path), _SEAM)


@pytest.mark.parametrize("recorded", [0.2, None, True, "0.19287"])
def test_a_seam_the_file_does_not_record_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: object) -> None:
    monkeypatch.setenv(NET_ENV, SMALL_NET)
    meta: dict[str, Any] = {"kind": "draft_net"}
    if recorded is not None:
        meta["draft_seam"] = recorded
    path, _ = _write_dn(tmp_path / "dn", meta)
    with pytest.raises(ValueError, match="draft_seam"):
        serving_draft_route(str(path), _sha(path), _SEAM)


def test_a_missing_or_unverifiable_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        serving_draft_route(str(tmp_path / "absent.pt"), "0" * 64, _SEAM)
    junk = tmp_path / "junk.pt"
    junk.write_bytes(b"not a checkpoint")
    with pytest.raises(FileNotFoundError):
        serving_draft_route(str(junk), _sha(junk), _SEAM)


def test_draft_factory_for_binds_a_partial_that_pickles(tmp_path: Path, dn: tuple[Path, KomugiNet]) -> None:
    path, saved = dn
    factory = draft_factory_for(_campaign(tmp_path / "root"), _sp(path, _sha(path), _SEAM))
    assert isinstance(factory, functools.partial)
    assert factory.func is serving_draft_route
    assert factory.args == (str(path), _sha(path), _SEAM)
    require_module_level_factory(factory)
    route = pickle.loads(pickle.dumps(factory))()
    assert route.seam == _SEAM
    got, want = route.net.state_dict(), saved.state_dict()
    assert all(torch.equal(got[k], want[k]) for k in want), "the unpickled factory builds the pinned weights"


def test_no_draft_net_gives_no_factory(tmp_path: Path) -> None:
    assert draft_factory_for(_campaign(tmp_path), _sp()) is None


def test_draft_factory_for_refuses_a_bad_pin_and_surprise_alpha(tmp_path: Path, dn: tuple[Path, KomugiNet]) -> None:
    path, _ = dn
    with pytest.raises(ValueError, match="sha256"):
        draft_factory_for(_campaign(tmp_path), _sp(path, "f" * 64, _SEAM))
    with pytest.raises(ValueError, match="surprise_alpha"):
        draft_factory_for(_campaign(tmp_path, surprise_alpha=0.5), _sp(path, _sha(path), _SEAM))
    assert draft_factory_for(_campaign(tmp_path, surprise_alpha=0.0), _sp(path, _sha(path), _SEAM)) is not None


class _Spawned(Exception):
    """Raised by the fake context's first Process.start(), after recording it."""


class _FakeProcess:
    def __init__(self, record: list[dict[str, Any]], **kwargs: Any) -> None:
        self._record, self._kwargs = record, kwargs

    def start(self) -> None:
        self._record.append(self._kwargs)
        raise _Spawned


class _FakeContext:
    """A spawn context whose shared values are real and whose processes never start."""

    def __init__(self, record: list[dict[str, Any]]) -> None:
        self._real = multiprocessing.get_context("spawn")
        self._record = record

    def RawValue(self, *args: Any) -> Any:  # noqa: N802 -- multiprocessing's name
        return self._real.RawValue(*args)

    def Process(self, **kwargs: Any) -> _FakeProcess:  # noqa: N802 -- multiprocessing's name
        return _FakeProcess(self._record, **kwargs)


def _token() -> str:
    """A run token of its own per launch: segment names derive from it, so a segment leaked by a killed run cannot collide."""
    return f"t{uuid.uuid4().hex[:10]}"


def _launch_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selfplay: SelfPlayConfig,
                 draft_factory: Callable[[], DraftRoute] | None) -> dict[str, Any]:
    record: list[dict[str, Any]] = []
    monkeypatch.setattr(orchestrate, "get_context", lambda method: _FakeContext(record))
    config = OrchestratorConfig(run_seed=1, workers=1, games_per_worker=1, shard_root=str(tmp_path / "shards"))
    with pytest.raises(_Spawned):
        orchestrate._launch(small_serving_net, 0, config, selfplay, _inference(), _token(), draft_factory=draft_factory)
    (server,) = record
    assert server["target"] is serve_shard
    return server


def test_launch_hands_every_server_the_draft_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     dn: tuple[Path, KomugiNet]) -> None:
    path, _ = dn
    factory = functools.partial(serving_draft_route, str(path), _sha(path), _SEAM)
    on = _launch_once(tmp_path / "on", monkeypatch, _sp(path, _sha(path), _SEAM), factory)
    assert on["kwargs"]["draft_factory"] is factory
    off = _launch_once(tmp_path / "off", monkeypatch, _sp(), None)
    assert off["kwargs"] == {}, "one net: the server's kwargs are exactly today's"


def test_launch_refuses_a_draft_net_without_a_factory_and_the_reverse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                     dn: tuple[Path, KomugiNet]) -> None:
    path, _ = dn
    factory = functools.partial(serving_draft_route, str(path), _sha(path), _SEAM)
    record: list[dict[str, Any]] = []
    monkeypatch.setattr(orchestrate, "get_context", lambda method: _FakeContext(record))
    config = OrchestratorConfig(run_seed=1, workers=1, games_per_worker=1, shard_root=str(tmp_path / "shards"))
    with pytest.raises(ValueError, match="draft_factory"):
        orchestrate._launch(small_serving_net, 0, config, _sp(path, _sha(path), _SEAM), _inference(), _token())
    with pytest.raises(ValueError, match="draft_factory"):
        orchestrate._launch(small_serving_net, 0, config, _sp(), _inference(), _token(), draft_factory=factory)
    assert record == [], "refused before any process was made"
    assert not (tmp_path / "shards").exists(), "refused before anything was created"


def _supervisor_config(root: Path) -> SupervisorConfig:
    orch = OrchestratorConfig(run_seed=1, workers=1, games_per_worker=1, shard_root=str(root / "shards"))
    return SupervisorConfig(str(root), 0, 1, orch)


def test_the_supervisor_refuses_a_mismatched_or_unpicklable_draft_factory(tmp_path: Path, dn: tuple[Path, KomugiNet]) -> None:
    path, _ = dn
    on = _sp(path, _sha(path), _SEAM)
    factory = functools.partial(serving_draft_route, str(path), _sha(path), _SEAM)
    with pytest.raises(ValueError, match="draft_factory"):
        SelfPlaySupervisor(small_serving_net, _supervisor_config(tmp_path), on, _inference())
    with pytest.raises(ValueError, match="draft_factory"):
        SelfPlaySupervisor(small_serving_net, _supervisor_config(tmp_path), _sp(), _inference(), draft_factory=factory)
    with pytest.raises(TypeError):
        SelfPlaySupervisor(small_serving_net, _supervisor_config(tmp_path), on, _inference(),
                           draft_factory=lambda: serving_draft_route(str(path), _sha(path), _SEAM))
    SelfPlaySupervisor(small_serving_net, _supervisor_config(tmp_path), on, _inference(), draft_factory=factory)


def test_the_supervisor_forwards_its_draft_factory_to_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                             dn: tuple[Path, KomugiNet]) -> None:
    path, _ = dn
    factory = functools.partial(serving_draft_route, str(path), _sha(path), _SEAM)
    seen: list[object] = []

    def _spy(*_args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("draft_factory", "absent"))
        raise _Spawned

    monkeypatch.setattr(orchestrate, "_launch", _spy)
    supervisor = SelfPlaySupervisor(small_serving_net, _supervisor_config(tmp_path), _sp(path, _sha(path), _SEAM), _inference(),
                                    draft_factory=factory)
    supervisor.start()
    deadline = time.monotonic() + 30.0
    while supervisor.poll().fatal is None and time.monotonic() < deadline:
        time.sleep(0.05)
    supervisor.stop(timeout_s=5.0)
    assert seen == [factory]


def test_serial_debug_refuses_a_draft_net(tmp_path: Path, dn: tuple[Path, KomugiNet]) -> None:
    path, _ = dn
    with pytest.raises(ValueError, match="draft_net"):
        serial_debug(small_serving_net, 1, 0, 0, 0, str(tmp_path / "out"), _sp(path, _sha(path), _SEAM), _inference())
    assert not (tmp_path / "out").exists()


def test_run_campaign_refuses_a_draft_net_before_touching_the_root(tmp_path: Path, dn: tuple[Path, KomugiNet]) -> None:
    path, _ = dn
    root = tmp_path / "root"
    with pytest.raises(ValueError, match="run_bucket_campaign"):
        run_campaign(_campaign(root), _sp(path, _sha(path), _SEAM))
    assert not root.exists()


def test_run_bucket_campaign_refuses_a_bad_pin_before_touching_the_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                        dn: tuple[Path, KomugiNet]) -> None:
    path, _ = dn
    root = tmp_path / "root"
    monkeypatch.setattr(bucket_loop, "SelfPlaySupervisor", _no_supervisor)
    with pytest.raises(ValueError, match="sha256"):
        run_bucket_campaign(_campaign(root), _sp(path, "e" * 64, _SEAM))
    with pytest.raises(ValueError, match="surprise_alpha"):
        run_bucket_campaign(_campaign(root, surprise_alpha=1.0), _sp(path, _sha(path), _SEAM))
    assert not root.exists()


def test_run_bucket_campaign_hands_the_supervisor_the_bound_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                    dn: tuple[Path, KomugiNet]) -> None:
    """KOM-1423 review F1: the one production hand-off -- a partial of serving_draft_route bound to (path, sha, seam), beside the
    same draft-net config."""
    path, _ = dn
    seen: dict[str, Any] = {}

    def _recorder(*args: Any, **kwargs: Any) -> Any:
        seen["args"], seen["kwargs"] = args, kwargs
        raise _Spawned

    monkeypatch.setattr(bucket_loop, "SelfPlaySupervisor", _recorder)
    with pytest.raises(_Spawned):
        run_bucket_campaign(_campaign(tmp_path / "root"), _sp(path, _sha(path), _SEAM))
    factory = seen["kwargs"].get("draft_factory")
    assert isinstance(factory, functools.partial)
    assert factory.func is serving_draft_route
    assert factory.args == (str(path), _sha(path), _SEAM)
    assert seen["args"][2].draft_net == str(path)


def test_every_supervisor_relaunch_gets_the_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    dn: tuple[Path, KomugiNet]) -> None:
    """KOM-1423 review F2: the first launch and each relaunch after a shard crash get the same factory."""
    path, _ = dn
    factory = functools.partial(serving_draft_route, str(path), _sha(path), _SEAM)
    seen: list[object] = []

    def _spy(*_args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("draft_factory", "absent"))
        if len(seen) >= 3:
            raise _Spawned
        return object()

    monkeypatch.setattr(orchestrate, "_launch", _spy)
    monkeypatch.setattr(orchestrate, "_poll_shard", lambda incarnation, orch: orchestrate._Poll(False, "test crash"))
    monkeypatch.setattr(orchestrate, "_teardown", lambda *args, **kwargs: None)
    monkeypatch.setattr(orchestrate, "_advance_closures", lambda *args, **kwargs: ())
    orch = OrchestratorConfig(run_seed=1, workers=1, games_per_worker=1, shard_root=str(tmp_path / "shards"), max_shard_restarts=10)
    supervisor = SelfPlaySupervisor(small_serving_net, SupervisorConfig(str(tmp_path), 0, 1, orch), _sp(path, _sha(path), _SEAM),
                                    _inference(), draft_factory=factory)
    supervisor.start()
    deadline = time.monotonic() + 30.0
    while supervisor.poll().fatal is None and time.monotonic() < deadline:
        time.sleep(0.05)
    supervisor.stop(timeout_s=5.0)
    assert seen == [factory, factory, factory]


class _ServerStartingProcess(_FakeProcess):
    """Records every process; server processes 'start', the first other process raises _Spawned."""

    def start(self) -> None:
        self._record.append(self._kwargs)
        if self._kwargs["target"] is not serve_shard:
            raise _Spawned

    def is_alive(self) -> bool:
        return False

    def join(self, *_args: Any) -> None:
        return None

    def kill(self) -> None:
        return None


class _ServerStartingContext(_FakeContext):
    def Process(self, **kwargs: Any) -> _FakeProcess:  # noqa: N802 -- multiprocessing's name
        return _ServerStartingProcess(self._record, **kwargs)


def test_every_server_shard_gets_the_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dn: tuple[Path, KomugiNet]) -> None:
    """KOM-1423 review F3: with two shards, both server processes are handed the factory."""
    path, _ = dn
    record: list[dict[str, Any]] = []
    monkeypatch.setattr(orchestrate, "get_context", lambda method: _ServerStartingContext(record))
    factory = functools.partial(serving_draft_route, str(path), _sha(path), _SEAM)
    config = OrchestratorConfig(run_seed=1, workers=2, games_per_worker=1, shard_root=str(tmp_path / "shards"))
    with pytest.raises(_Spawned):
        orchestrate._launch(small_serving_net, 0, config, _sp(path, _sha(path), _SEAM),
                            InferenceConfig(in_planes=IN_PLANES, num_actions=NUM_ACTIONS, shards=2), _token(), draft_factory=factory)
    servers = [entry for entry in record if entry["target"] is serve_shard]
    assert len(servers) == 2
    assert all(server["kwargs"].get("draft_factory") is factory for server in servers)


def _snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _interrupted_root(root: Path) -> dict[str, bytes]:
    root.mkdir(parents=True)
    write_pause(root, PauseRecord(pause_class=INTERRUPT_CLASS, paused_at_iteration=0, tripwire="interrupt", detail="test"))
    return _snapshot(root)


def test_the_refusals_leave_an_interrupted_root_as_it_was(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         dn: tuple[Path, KomugiNet]) -> None:
    """KOM-1423 review F4: both refusals come before apply_startup_state, which would archive or consume the interrupt marker."""
    path, _ = dn
    monkeypatch.setattr(bucket_loop, "SelfPlaySupervisor", _no_supervisor)
    one_net = tmp_path / "one_net"
    before = _interrupted_root(one_net)
    with pytest.raises(ValueError, match="run_bucket_campaign"):
        run_campaign(_campaign(one_net), _sp(path, _sha(path), _SEAM))
    assert _snapshot(one_net) == before
    bucket = tmp_path / "bucket"
    before = _interrupted_root(bucket)
    with pytest.raises(ValueError, match="sha256"):
        run_bucket_campaign(_campaign(bucket), _sp(path, "e" * 64, _SEAM))
    assert _snapshot(bucket) == before


def test_a_false_seam_in_the_file_is_refused_against_a_zero_seam(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """KOM-1423 review F5: False == 0.0, so only the bool guard refuses a file that records draft_seam False."""
    monkeypatch.setenv(NET_ENV, SMALL_NET)
    path, _ = _write_dn(tmp_path / "dn", {"kind": "draft_net", "draft_seam": False})
    with pytest.raises(ValueError, match="draft_seam"):
        serving_draft_route(str(path), _sha(path), 0.0)


def test_a_draft_net_for_another_plane_map_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """KOM-1423 review F6: serving_draft_route checks the plane map (the check KOM-1418's review delegated to this loader)."""
    monkeypatch.setenv(NET_ENV, SMALL_NET)
    path, _ = _write_dn(tmp_path / "dn", {"kind": "draft_net", "draft_seam": _SEAM, "plane_map_version": 999})
    with pytest.raises(ValueError, match="plane"):
        serving_draft_route(str(path), _sha(path), _SEAM)


def _closure_factory() -> Callable[..., Any]:
    def _closure(path: str, sha: str, seam: float) -> Any:
        return serving_draft_route(path, sha, seam)

    return _closure


def test_a_partial_of_a_closure_is_refused_at_construction(tmp_path: Path, dn: tuple[Path, KomugiNet]) -> None:
    """KOM-1423 review F7: a partial is unwrapped, so a partial of a closure is refused where it is passed, not at Process.start."""
    path, _ = dn
    bad = functools.partial(_closure_factory(), str(path), _sha(path), _SEAM)
    with pytest.raises(TypeError, match="module-level"):
        require_module_level_factory(bad)
    with pytest.raises(TypeError, match="module-level"):
        require_module_level_factory(functools.partial(bad))
    with pytest.raises(TypeError, match="module-level"):
        SelfPlaySupervisor(small_serving_net, _supervisor_config(tmp_path), _sp(path, _sha(path), _SEAM), _inference(), draft_factory=bad)
    require_module_level_factory(functools.partial(serving_draft_route, str(path), _sha(path), _SEAM))


def test_a_file_swapped_between_hashing_and_loading_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                               dn: tuple[Path, KomugiNet]) -> None:
    """KOM-1423 review (checked fine, now pinned): the checkpoint name's digest binds the bytes, so a swap after the sha256 check
    is refused."""
    path, _ = dn
    pinned = _sha(path)
    other_path, _ = _write_dn(tmp_path / "other", {"kind": "draft_net", "draft_seam": _SEAM, "note": "a different file"})
    real = load_checkpoint_file

    def _swap_then_load(target: Any) -> Any:
        other_path.replace(path)
        return real(target)

    monkeypatch.setattr(factory_module, "load_checkpoint_file", _swap_then_load)
    with pytest.warns(CheckpointWarning, match="digest"), pytest.raises(FileNotFoundError):
        serving_draft_route(str(path), pinned, _SEAM)
