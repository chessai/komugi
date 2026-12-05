"""KOM-1142: launch record + changelog gate (komugi.campaign.launch_record)."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from komugi.campaign import launch_record as lr
from komugi.campaign.loop import CampaignConfig
from komugi.config import SelfPlayConfig
from komugi.engine.repetition import RepetitionRule
from komugi.selfplay.inference import InferenceConfig

SO_SUFFIX = ".cpython-312-x86_64-linux-gnu.so"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def env(tmp_path: Path) -> dict[str, Any]:
    repo = tmp_path / "repo"
    engine = repo / "src" / "komugi" / "engine"
    engine.mkdir(parents=True)
    for name in lr.ENGINE_MODULES:
        (engine / (name + SO_SUFFIX)).write_bytes(f"fake {name} so".encode())
        (engine / (name + ".pyx")).write_text("# source\n")
    launcher = repo / "launch.py"
    launcher.write_text("print('launch')\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    root = tmp_path / "runs" / "camp"
    seeds = tmp_path / "seeds.jsonl"
    seeds.write_text('{"seed": 1}\n')
    camp = CampaignConfig(
        iterations=10, run_seed=7, root=str(root), steps_per_iteration=300,
        batch_size=128, lr=3e-4, workers=2, games_per_worker=3, window_floor=5,
    )
    sp = SelfPlayConfig(
        workers=2, process_batch_size=1, book_path=str(tmp_path / "missing-book.json"),
        seed_openings_path=str(seeds), seed_openings_prob=0.04,
        repetition_rule=RepetitionRule.PLACEMENT,
    )
    inf = InferenceConfig(in_planes=10, num_actions=20, max_batch=8, sparse_policy=True)
    return {
        "repo": repo, "engine": engine, "launcher": launcher, "root": root, "seeds": seeds,
        "camp": camp, "sp": sp, "inf": inf, "overrides": {"liveness_timeout_s": 1800.0},
        "tmp": tmp_path,
    }


def _build(env: dict[str, Any], **changes: Any) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "camp": env["camp"], "sp": env["sp"], "inf": env["inf"],
        "overrides": env["overrides"], "switch_iteration": 1650,
    }
    kw.update(changes)
    return lr.build_launch_record(
        kw["camp"], kw["sp"], kw["inf"],
        switch_iteration=kw["switch_iteration"],
        launcher_path=env["launcher"],
        repo_root=env["repo"],
        orchestrator_overrides=kw["overrides"],
    )


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_fields_present(env: dict[str, Any]) -> None:
    rec = _build(env)
    assert set(rec) >= {
        "schema", "utc", "switch_iteration", "git", "engine_so", "launcher", "configs",
        "orchestrator_overrides", "seed_file", "book", "config_hash", "attempt_id",
    }
    assert rec["schema"] == "launch-record/1"
    assert rec["switch_iteration"] == 1650
    assert rec["utc"].endswith("Z")
    head = subprocess.run(
        ["git", "-C", str(env["repo"]), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    assert rec["git"] == {"head": head, "dirty": False, "dirty_paths": []}
    assert rec["engine_so"] == {
        name: _sha(f"fake {name} so".encode()) for name in lr.ENGINE_MODULES
    }
    assert rec["launcher"] == {"path": str(env["launcher"]), "sha256": _sha(env["launcher"].read_bytes())}
    assert rec["configs"]["campaign"] == dataclasses.asdict(env["camp"])
    assert rec["configs"]["inference"] == dataclasses.asdict(env["inf"])
    assert rec["configs"]["selfplay"]["repetition_rule"] == "placement"
    assert rec["configs"]["selfplay"]["seed_openings_prob"] == 0.04
    assert rec["orchestrator_overrides"] == {"liveness_timeout_s": 1800.0}
    assert rec["seed_file"] == {"path": str(env["seeds"]), "sha256": _sha(env["seeds"].read_bytes())}
    assert rec["book"] == {"path": str(env["tmp"] / "missing-book.json"), "sha256": None}
    assert len(rec["config_hash"]) == 64 and int(rec["config_hash"], 16) >= 0
    assert len(rec["attempt_id"]) == 32
    # The whole record is strict JSON.
    assert json.loads(json.dumps(rec, allow_nan=False)) == rec


def test_book_sha_when_present(env: dict[str, Any], tmp_path: Path) -> None:
    book = tmp_path / "book.json"
    book.write_text("{}")
    rec = _build(env, sp=dataclasses.replace(env["sp"], book_path=str(book)))
    assert rec["book"] == {"path": str(book), "sha256": _sha(b"{}")}


def test_missing_seed_file_refused(env: dict[str, Any], tmp_path: Path) -> None:
    sp = dataclasses.replace(env["sp"], seed_openings_path=str(tmp_path / "nope.jsonl"))
    with pytest.raises(FileNotFoundError):
        _build(env, sp=sp)


def test_missing_so_refused(env: dict[str, Any]) -> None:
    (env["engine"] / ("cyengine" + SO_SUFFIX)).unlink()
    with pytest.raises(FileNotFoundError, match="cyengine"):
        _build(env)


def test_hash_stable_across_utc_attempt_and_git_dirt(env: dict[str, Any]) -> None:
    a = _build(env)
    (env["repo"] / "untracked.txt").write_text("dirt\n")
    (env["engine"] / "cyboard.pyx").write_text("# edited source\n")
    b = _build(env)
    assert b["git"]["dirty"] is True
    assert sorted(b["git"]["dirty_paths"]) == ["src/komugi/engine/cyboard.pyx", "untracked.txt"]
    assert a["attempt_id"] != b["attempt_id"]
    assert a["config_hash"] == b["config_hash"]
    # Committing the dirt moves HEAD; the hash still does not move.
    _git(env["repo"], "add", "-A")
    _git(env["repo"], "commit", "-q", "-m", "more")
    c = _build(env)
    assert c["git"]["head"] != a["git"]["head"]
    assert c["config_hash"] == a["config_hash"]
    # Different switch iteration (a later attempt of the same config) is not identity either.
    assert _build(env, switch_iteration=1651)["config_hash"] == a["config_hash"]


def test_dirty_paths_capped(env: dict[str, Any]) -> None:
    for i in range(60):
        (env["repo"] / f"d{i:02d}.txt").write_text("x")
    rec = _build(env)
    assert rec["git"]["dirty"] is True
    assert len(rec["git"]["dirty_paths"]) == lr.MAX_DIRTY_PATHS


def _every_field_change(cfg: Any) -> list[Any]:
    out = []
    for f in dataclasses.fields(cfg):
        v = getattr(cfg, f.name)
        if isinstance(v, bool):
            nv: Any = not v
        elif isinstance(v, RepetitionRule):
            nv = RepetitionRule.FULL if v is RepetitionRule.PLACEMENT else RepetitionRule.PLACEMENT
        elif isinstance(v, int):
            nv = v + 1
        elif isinstance(v, float):
            nv = v + 0.125
        elif isinstance(v, str):
            nv = v + "x"
        elif v is None:
            nv = 3
        else:
            raise AssertionError(f"unhandled field type {f.name}={v!r}")
        out.append((f.name, nv))
    return out


@pytest.mark.parametrize("which", ["camp", "sp", "inf"])
def test_hash_changes_with_every_config_field(env: dict[str, Any], which: str) -> None:
    base = _build(env)["config_hash"]
    cfg = env[which]
    changes = _every_field_change(cfg)
    assert changes
    for name, nv in changes:
        if which == "sp" and name == "seed_openings_path":
            seeds2 = env["tmp"] / "seeds2.jsonl"
            seeds2.write_bytes(env["seeds"].read_bytes())
            nv = str(seeds2)
        # Bypass __post_init__ validation: the record must see EVERY field,
        # including values a config would refuse (no field may be skipped).
        changed = copy.copy(cfg)
        object.__setattr__(changed, name, nv)
        assert _build(env, **{which: changed})["config_hash"] != base, (which, name)


def test_hash_changes_with_overrides(env: dict[str, Any]) -> None:
    base = _build(env)["config_hash"]
    assert _build(env, overrides={"liveness_timeout_s": 900.0})["config_hash"] != base
    assert _build(env, overrides={})["config_hash"] != base
    assert _build(env, overrides=None)["config_hash"] == _build(env, overrides={})["config_hash"]


def test_hash_changes_with_launcher_bytes(env: dict[str, Any]) -> None:
    base = _build(env)["config_hash"]
    env["launcher"].write_text("print('launch')  # edited\n")
    assert _build(env)["config_hash"] != base


@pytest.mark.parametrize("module", lr.ENGINE_MODULES)
def test_hash_changes_with_so(env: dict[str, Any], module: str) -> None:
    base = _build(env)["config_hash"]
    (env["engine"] / (module + SO_SUFFIX)).write_bytes(b"rebuilt")
    assert _build(env)["config_hash"] != base


def test_hash_matches_documented_payload(env: dict[str, Any]) -> None:
    rec = _build(env)
    payload = {
        "configs": rec["configs"],
        "orchestrator_overrides": rec["orchestrator_overrides"],
        "launcher_sha256": rec["launcher"]["sha256"],
        "engine_so": rec["engine_so"],
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    assert rec["config_hash"] == _sha(canon.encode())


def _write_changes(path: Path, entries: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(e) + "\n" for e in entries) + "\n")


def test_changelog_gate_passes_with_match(env: dict[str, Any], tmp_path: Path) -> None:
    rec = _build(env)
    changes = tmp_path / "changes.jsonl"
    entry = {"id": "TC-0154", "summary": "rules restart", "config_hash": rec["config_hash"]}
    _write_changes(changes, [{"id": "TC-0001", "summary": "old"}, {"id": "TC-0153", "config_hash": "0" * 64}, entry])
    assert lr.require_changelog_entry(rec["config_hash"], changes) == entry
    assert lr.apply_changelog_gate(rec, changes) == entry
    assert rec["changelog_id"] == "TC-0154"
    assert "unlogged" not in rec


def test_changelog_gate_refuses_without_match(env: dict[str, Any], tmp_path: Path) -> None:
    rec = _build(env)
    changes = tmp_path / "changes.jsonl"
    _write_changes(changes, [{"id": "TC-0153", "config_hash": "0" * 64}])
    with pytest.raises(SystemExit, match=rec["config_hash"]):
        lr.require_changelog_entry(rec["config_hash"], changes)
    with pytest.raises(SystemExit, match=rec["config_hash"]):
        lr.require_changelog_entry(rec["config_hash"], tmp_path / "absent.jsonl")
    with pytest.raises(SystemExit):
        lr.apply_changelog_gate(rec, changes)
    assert "unlogged" not in rec and "changelog_id" not in rec


def test_allow_unlogged_marks_record(env: dict[str, Any], tmp_path: Path) -> None:
    rec = _build(env)
    changes = tmp_path / "changes.jsonl"
    _write_changes(changes, [{"id": "TC-0153", "config_hash": "0" * 64}])
    assert lr.require_changelog_entry(rec["config_hash"], changes, allow_unlogged=True) is None
    assert lr.apply_changelog_gate(rec, changes, allow_unlogged=True) is None
    assert rec["unlogged"] is True
    assert "changelog_id" not in rec


def test_append_one_line_per_call(env: dict[str, Any]) -> None:
    root = env["root"]
    recs = [_build(env), _build(env, switch_iteration=1651)]
    for i, rec in enumerate(recs, start=1):
        path = lr.append_launch_record(root, rec)
        assert Path(path) == root / "launches.jsonl"
        lines = Path(path).read_text().splitlines()
        assert len(lines) == i
        assert json.loads(lines[-1]) == rec
    raw = (root / "launches.jsonl").read_bytes()
    assert raw.endswith(b"\n") and raw.count(b"\n") == 2


def test_append_refuses_unserialisable_without_writing(env: dict[str, Any]) -> None:
    root = env["root"]
    lr.append_launch_record(root, {"a": 1})
    with pytest.raises((TypeError, ValueError)):
        lr.append_launch_record(root, {"a": float("nan")})
    with pytest.raises(TypeError):
        lr.append_launch_record(root, {"a": object()})
    assert (root / "launches.jsonl").read_text() == '{"a":1}\n'


def test_not_imported_by_src() -> None:
    src = Path(lr.__file__).resolve().parents[1]
    hits = [
        p for p in src.rglob("*.py")
        if p.name != "launch_record.py" and "launch_record" in p.read_text(encoding="utf-8")
    ]
    assert hits == []
