"""Played-move temperature config (KOM-1298, KOM-1292 Phase 2b, unit a).

:class:`~komugi.config.SelfPlayConfig` carries KOM-1297's
:class:`~komugi.selfplay.play_temperature.TemperatureSchedule` as five
appended ``play_temp_*`` knobs, field for field. These nodes pin:

* every knob is validated ALWAYS, on the schedule's own bounds (restated in
  config.py, not imported), and every value the schedule refuses the config
  refuses too, naming the field;
* ``play_temp_floor`` may not exceed ``play_temp_opening``;
* a schedule that is not off (``TemperatureSchedule.is_off``'s rule) is refused
  unless ``proof_mode == "interval_v1"`` -- at construction and on unpickle;
* the knobs travel through the current 40-field pickle arm, and every legacy
  arm (34, 29, 28, 27, 25, 21, 19) restores them as the off schedule.
"""

from __future__ import annotations

import dataclasses
import pickle
from typing import Any, Final

import pytest

from komugi.config import SelfPlayConfig, _config_getstate
from komugi.selfplay import play_temperature
from komugi.selfplay.play_temperature import TemperatureSchedule

_NAMES: Final[tuple[str, ...]] = (
    "play_temp_draft",
    "play_temp_opening",
    "play_temp_opening_plies",
    "play_temp_halflife",
    "play_temp_floor",
)
_OFF: Final[tuple[object, ...]] = (0.0, 0.0, 0, 0, 0.0)


def _config(**overrides: Any) -> SelfPlayConfig:
    """The smallest valid config with `overrides` applied."""
    fields: dict[str, Any] = {"workers": 1, "process_batch_size": 1}
    fields.update(overrides)
    return SelfPlayConfig(**fields)


def _knobs(config: SelfPlayConfig) -> tuple[object, ...]:
    return tuple(getattr(config, name) for name in _NAMES)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("play_temp_draft", -0.1),
        ("play_temp_draft", 2.01),
        ("play_temp_draft", float("nan")),
        ("play_temp_draft", float("inf")),
        ("play_temp_opening", -0.1),
        ("play_temp_opening", 2.01),
        ("play_temp_opening", float("nan")),
        ("play_temp_floor", -0.1),
        ("play_temp_floor", 2.01),
        ("play_temp_opening_plies", -1),
        ("play_temp_opening_plies", 401),
        ("play_temp_opening_plies", True),
        ("play_temp_opening_plies", 2.5),
        ("play_temp_halflife", -1),
        ("play_temp_halflife", 401),
        ("play_temp_halflife", True),
        ("play_temp_halflife", 2.5),
    ],
)
def test_play_temperature_config_validation(field: str, value: object) -> None:
    """Each bad value raises naming its field, and the schedule refuses it too."""
    with pytest.raises(ValueError, match=field):
        _config(proof_mode="interval_v1", **{field: value})
    schedule_kwargs: dict[str, Any] = {field.removeprefix("play_temp_"): value}
    with pytest.raises(ValueError):
        TemperatureSchedule(**schedule_kwargs)


def test_floor_above_opening_is_refused_like_the_schedule() -> None:
    """Floor > opening is refused by both; the bounds' edges construct."""
    with pytest.raises(
        ValueError,
        match=r"play_temp_floor \(0\.5\) must not exceed play_temp_opening \(0\.4\)",
    ):
        _config(proof_mode="interval_v1", play_temp_opening=0.4, play_temp_floor=0.5)
    with pytest.raises(ValueError):
        TemperatureSchedule(opening=0.4, floor=0.5)

    edge = _config(
        proof_mode="interval_v1",
        play_temp_draft=2.0,
        play_temp_opening=2.0,
        play_temp_opening_plies=400,
        play_temp_halflife=400,
        play_temp_floor=2.0,
    )
    assert _knobs(edge) == (2.0, 2.0, 400, 400, 2.0)
    assert play_temperature.MAX_TEMPERATURE == 2.0
    assert play_temperature.MAX_PLIES == 400
    assert _knobs(_config()) == _OFF


@pytest.mark.parametrize(
    ("draft", "opening", "plies"),
    [(1.0, 0.0, 0), (0.0, 1.0, 5), (0.0, 1.0, 0), (0.0, 0.0, 5), (0.5, 1.0, 5)],
)
def test_a_schedule_that_is_not_off_needs_interval_v1(
    draft: float, opening: float, plies: int
) -> None:
    """Refused under proof "off" exactly when the schedule is not off."""
    knobs: dict[str, Any] = {
        "play_temp_draft": draft,
        "play_temp_opening": opening,
        "play_temp_opening_plies": plies,
    }
    is_off = TemperatureSchedule(
        draft=draft, opening=opening, opening_plies=plies
    ).is_off
    if is_off:
        assert _knobs(_config(proof_mode="off", **knobs))[:3] == (draft, opening, plies)
    else:
        with pytest.raises(
            ValueError, match=r"needs proof_mode 'interval_v1', got 'off'"
        ):
            _config(proof_mode="off", **knobs)
    config = _config(proof_mode="interval_v1", **knobs)
    assert _knobs(config)[:3] == (draft, opening, plies)


def test_pickle_arms_carry_play_temperature_knobs() -> None:
    """40 fields round-trip; every legacy arm restores the off schedule."""
    source = _config(
        proof_mode="interval_v1",
        play_temp_draft=1.5,
        play_temp_opening=1.0,
        play_temp_opening_plies=4,
        play_temp_halflife=2,
        play_temp_floor=0.25,
    )
    assert pickle.loads(pickle.dumps(source)) == source

    payload = _config_getstate(source)
    assert len(payload) == 45
    restored = SelfPlayConfig.__new__(SelfPlayConfig)
    restored.__setstate__(payload)
    assert restored == source
    assert _knobs(restored) == (1.5, 1.0, 4, 2, 0.25)

    pre = SelfPlayConfig.__new__(SelfPlayConfig)
    pre.__setstate__(payload[:34])
    assert _knobs(pre) == _OFF
    assert type(pre.play_temp_opening_plies) is int
    assert type(pre.play_temp_halflife) is int
    assert pre.proof_mode == "interval_v1"
    assert pre == dataclasses.replace(
        source,
        play_temp_draft=0.0,
        play_temp_opening=0.0,
        play_temp_opening_plies=0,
        play_temp_halflife=0,
        play_temp_floor=0.0,
    )

    for n in (29, 28, 27, 25, 21, 19):
        legacy = SelfPlayConfig.__new__(SelfPlayConfig)
        legacy.__setstate__(payload[:n])
        assert _knobs(legacy) == _OFF, f"length {n}"
        assert type(legacy.play_temp_opening_plies) is int
        assert type(legacy.play_temp_halflife) is int

    bad = SelfPlayConfig.__new__(SelfPlayConfig)
    with pytest.raises(
        ValueError,
        match=r"expects 45 field values \(or the legacy 42, 41, 40, 39, 34, 29, 28, 27, "
        r"25, 21 or 19\), got 26",
    ):
        bad.__setstate__(payload[:26])

    names = [f.name for f in dataclasses.fields(SelfPlayConfig)]
    unproven = list(payload)
    unproven[names.index("proof_mode")] = "off"
    refused = SelfPlayConfig.__new__(SelfPlayConfig)
    with pytest.raises(
        ValueError, match=r"needs proof_mode 'interval_v1', got 'off'"
    ):
        refused.__setstate__(tuple(unproven))
