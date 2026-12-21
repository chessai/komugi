"""KOM-1420 (KOM-1410 S): search profile schema 4 records the separate draft net by its file's sha256 and its seam.

An older line (schema 1-3) is read as one net (None, 0.0): the build that wrote it served one net. A current line missing either key
is damaged, not old. A relaunch with no draft net is not a profile switch; one with a draft net is.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from komugi.campaign.loop import CampaignConfig
from komugi.campaign.search_profile import (
    PROFILE_FILENAME,
    PROFILE_SCHEMA,
    canonical_json,
    profile_of,
    read_profiles,
    static_digest,
)
from komugi.config import SelfPlayConfig

_SHA = "ab" * 32
_PATH = "/nets/draft-net.pt"


def _sp(**overrides: object) -> SelfPlayConfig:
    fields: dict[str, object] = {"workers": 1, "process_batch_size": 1}
    fields.update(overrides)
    return SelfPlayConfig(**fields)  # type: ignore[arg-type]


def _on() -> SelfPlayConfig:
    return _sp(draft_net=_PATH, draft_net_sha256=_SHA, draft_seam=0.19287)


def _campaign(root: Path) -> CampaignConfig:
    return CampaignConfig(
        iterations=3, run_seed=11, root=str(root), steps_per_iteration=4, batch_size=2, lr=1e-3, workers=1, games_per_worker=1
    )


def _write(root: Path, payload: dict[str, object]) -> None:
    (root / PROFILE_FILENAME).write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def test_the_schema_is_4() -> None:
    assert PROFILE_SCHEMA == 4


def test_profile_of_records_the_draft_net_by_digest_and_seam(tmp_path: Path) -> None:
    on = profile_of(_on(), _campaign(tmp_path), 0)
    assert (on.draft_net_sha256, on.draft_seam) == (_SHA, 0.19287)
    off = profile_of(_sp(), _campaign(tmp_path), 0)
    assert (off.draft_net_sha256, off.draft_seam) == (None, 0.0)
    assert _PATH not in canonical_json(on), "the path is not identity: a moved file is the same search"


@pytest.mark.parametrize("schema", [1, 2, 3])
def test_an_older_line_decodes_as_one_net(tmp_path: Path, schema: int) -> None:
    profile = profile_of(_sp(engine_rules="ligungi"), _campaign(tmp_path), 0)
    payload = dataclasses.asdict(profile)
    del payload["draft_net_sha256"]
    del payload["draft_seam"]
    payload["schema"] = schema
    _write(tmp_path, payload)
    (decoded,) = read_profiles(tmp_path)
    assert (decoded.draft_net_sha256, decoded.draft_seam) == (None, 0.0)
    assert decoded.schema == schema


@pytest.mark.parametrize("key", ["draft_net_sha256", "draft_seam"])
def test_a_current_line_missing_a_schema_4_key_is_damaged_not_old(tmp_path: Path, key: str) -> None:
    payload = json.loads(canonical_json(profile_of(_on(), _campaign(tmp_path), 0)))
    assert payload["schema"] == 4
    del payload[key]
    _write(tmp_path, payload)
    with pytest.raises(ValueError) as refusal:
        read_profiles(tmp_path)
    assert key in str(refusal.value)


def test_a_schema_4_line_round_trips(tmp_path: Path) -> None:
    profile = profile_of(_on(), _campaign(tmp_path), 7)
    (tmp_path / PROFILE_FILENAME).write_text(canonical_json(profile) + "\n", encoding="utf-8")
    assert read_profiles(tmp_path) == (profile,)


def test_no_draft_net_is_not_a_switch_and_a_draft_net_is(tmp_path: Path) -> None:
    """The digest of an S-off profile equals a migrated schema-3 line's; S on changes it, as does another seam or net."""
    off = profile_of(_sp(), _campaign(tmp_path), 0)
    payload = dataclasses.asdict(off)
    del payload["draft_net_sha256"]
    del payload["draft_seam"]
    payload["schema"] = 3
    _write(tmp_path, payload)
    (old,) = read_profiles(tmp_path)
    assert static_digest(old) == static_digest(off)
    on = profile_of(_on(), _campaign(tmp_path), 0)
    assert static_digest(on) != static_digest(off)
    other_seam = profile_of(dataclasses.replace(_on(), draft_seam=0.077), _campaign(tmp_path), 0)
    other_net = profile_of(dataclasses.replace(_on(), draft_net_sha256="0" * 64), _campaign(tmp_path), 0)
    assert len({static_digest(on), static_digest(other_seam), static_digest(other_net)}) == 3


@pytest.mark.parametrize("seam", [0, -0.0])
def test_a_zero_seam_spelled_otherwise_is_not_a_switch(tmp_path: Path, seam: object) -> None:
    """KOM-1420 review finding 4: an int 0 or a -0.0 seam has the S-off profile digest."""
    assert static_digest(profile_of(_sp(draft_seam=seam), _campaign(tmp_path), 0)) == static_digest(
        profile_of(_sp(), _campaign(tmp_path), 0)
    )
