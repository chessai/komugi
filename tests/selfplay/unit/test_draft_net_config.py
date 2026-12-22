"""KOM-1420 (KOM-1410 S, design revision 4, section 4): SelfPlayConfig's draft-net triple and the worker's use of it.

``draft_net`` (a checkpoint path), ``draft_net_sha256`` (that file's sha256) and ``draft_seam`` are appended last; ``None, None, 0.0``
is off -- one net, the configuration every run before these fields existed played. The triple is validated purely (no file I/O: this runs on
every unpickle); the file is checked where it is loaded. The worker tells ``finalize_rows`` that short-term value lookups landing on
draft rows must take the result exactly when a draft net is configured.
"""

from __future__ import annotations

import dataclasses
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from komugi.config import SelfPlayConfig, _config_getstate
from komugi.selfplay import worker as worker_module
from komugi.selfplay.worker import finalize_rows as _REAL_FINALIZE

from test_early_finish_worker import _knobs, _play

_SHA = "ab" * 32
_PATH = "/nets/draft-net.pt"


def _sp(**overrides: Any) -> SelfPlayConfig:
    return SelfPlayConfig(workers=1, process_batch_size=1, **overrides)


def test_the_triple_is_appended_last_and_off_by_default() -> None:
    names = [f.name for f in dataclasses.fields(SelfPlayConfig)]
    assert names[-3:] == ["draft_net", "draft_net_sha256", "draft_seam"]
    config = _sp()
    assert (config.draft_net, config.draft_net_sha256, config.draft_seam) == (None, None, 0.0)


def test_a_full_triple_constructs_and_survives_pickle() -> None:
    config = _sp(draft_net=_PATH, draft_net_sha256=_SHA, draft_seam=0.19287)
    assert pickle.loads(pickle.dumps(config)) == config
    payload = _config_getstate(config)
    assert len(payload) == 45
    assert payload[-3:] == (_PATH, _SHA, 0.19287)


def test_a_pre_kom1420_payload_restores_one_net() -> None:
    """A 42-field payload (the parent predates the triple) restores None, None, 0.0 and keeps every other field."""
    source = _sp(draft_c_scale=0.5, draft_return_half_life=16.0)
    payload = _config_getstate(source)
    pre = SelfPlayConfig.__new__(SelfPlayConfig)
    pre.__setstate__(payload[:42])
    assert pre == source
    assert (pre.draft_net, pre.draft_net_sha256, pre.draft_seam) == (None, None, 0.0)


@pytest.mark.parametrize("n", [41, 40, 39, 34, 29, 28, 27, 25, 21, 19])
def test_every_older_arm_restores_one_net(n: int) -> None:
    payload = _config_getstate(_sp())
    pre = SelfPlayConfig.__new__(SelfPlayConfig)
    pre.__setstate__(payload[:n])
    assert (pre.draft_net, pre.draft_net_sha256, pre.draft_seam) == (None, None, 0.0)


@pytest.mark.parametrize("n", [43, 44, 46])
def test_a_payload_of_an_unknown_length_is_refused(n: int) -> None:
    payload = (*_config_getstate(_sp()), None, None, 0.0)[:n]
    config = SelfPlayConfig.__new__(SelfPlayConfig)
    with pytest.raises(ValueError, match=r"expects 45 field values \(or the legacy 42, 41, "):
        config.__setstate__(payload)


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(draft_net="", draft_net_sha256=_SHA), "draft_net must be None or a non-empty path"),
        (dict(draft_net=_PATH), "given together or not at all"),
        (dict(draft_net_sha256=_SHA), "given together or not at all"),
        (dict(draft_net=_PATH, draft_net_sha256=_SHA.upper()), "64 lowercase hex"),
        (dict(draft_net=_PATH, draft_net_sha256=_SHA[:63]), "64 lowercase hex"),
        (dict(draft_net=_PATH, draft_net_sha256=_SHA[:63] + "g"), "64 lowercase hex"),
        (dict(draft_net=_PATH, draft_net_sha256=_SHA, draft_seam=float("nan")), "draft_seam must be finite"),
        (dict(draft_net=_PATH, draft_net_sha256=_SHA, draft_seam=1.0), "draft_seam must be finite"),
        (dict(draft_net=_PATH, draft_net_sha256=_SHA, draft_seam=-1.0), "draft_seam must be finite"),
        (dict(draft_net=_PATH, draft_net_sha256=_SHA, draft_seam=True), "draft_seam must be finite"),
        (dict(draft_seam=0.1), "draft_seam must be 0.0 without a draft_net"),
    ],
)
def test_a_bad_triple_is_refused(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _sp(**overrides)


def test_a_bad_triple_is_refused_on_unpickle() -> None:
    """Arriving over a pipe is not an exemption: __setstate__ validates."""
    payload = (*_config_getstate(_sp())[:42], _PATH, None, 0.0)
    config = SelfPlayConfig.__new__(SelfPlayConfig)
    with pytest.raises(ValueError, match="given together or not at all"):
        config.__setstate__(payload)


def _routed_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: SelfPlayConfig) -> list[bool]:
    received: list[bool] = []

    def _spy(*args: Any, **kwargs: Any) -> list[dict[str, torch.Tensor]]:
        received.append(kwargs["draft_value_routed"])
        return _REAL_FINALIZE(*args, **kwargs)

    monkeypatch.setattr(worker_module, "finalize_rows", _spy)
    _play(tmp_path, config, monkeypatch)
    return received


def test_the_worker_routes_short_term_values_exactly_when_a_draft_net_is_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    off = _routed_flags(tmp_path / "off", monkeypatch, _knobs())
    on = _routed_flags(
        tmp_path / "on", monkeypatch, _knobs(draft_net=_PATH, draft_net_sha256=_SHA, draft_seam=0.19287)
    )
    assert off == [False]
    assert on == [True]
    zero_seam = _routed_flags(
        tmp_path / "zero", monkeypatch, _knobs(draft_net=_PATH, draft_net_sha256=_SHA, draft_seam=0.0)
    )
    assert zero_seam == [True], "KOM-1420 review finding 2: the flag follows draft_net, not a non-zero seam"


def test_a_zero_seam_with_a_net_is_legal() -> None:
    """KOM-1420 review finding 2: a draft net measured at seam 0 is a legal triple, and it survives pickle."""
    config = _sp(draft_net=_PATH, draft_net_sha256=_SHA, draft_seam=0.0)
    assert pickle.loads(pickle.dumps(config)) == config


@pytest.mark.parametrize("seam", [0, -0.0, 0.0, np.float64(0.0)])
def test_the_seam_is_one_float(seam: object) -> None:
    """KOM-1420 review finding 4: an int, numpy or negative zero seam is stored as the float 0.0, with and without a net."""
    for config in (_sp(draft_seam=seam), _sp(draft_net=_PATH, draft_net_sha256=_SHA, draft_seam=seam)):
        assert type(config.draft_seam) is float
        assert config.draft_seam == 0.0 and math.copysign(1.0, config.draft_seam) == 1.0
        assert pickle.loads(pickle.dumps(config)) == config


def test_an_overflowing_seam_is_a_value_error() -> None:
    """KOM-1420 review finding 4: an int too large for a float is refused like any other bad seam."""
    with pytest.raises(ValueError, match="draft_seam"):
        _sp(draft_net=_PATH, draft_net_sha256=_SHA, draft_seam=10**400)
