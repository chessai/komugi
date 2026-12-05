"""Launch record and changelog gate for a campaign relaunch (KOM-1142).

A relaunch is the one moment a long campaign's configuration can change, and
``docs/training/changes.jsonl`` is where every such change is supposed to be
written down *at launch time*. Nothing enforced that, so the record drifted
(``docs/training/GAPS.md`` gaps 1, 2 and 4). This module makes the launcher
enforce it:

1. :func:`build_launch_record` captures what this launch is -- git HEAD and
   dirt, the compiled engine ``.so`` digests, the launcher's bytes, the three
   configs, the orchestrator overrides, the seed file and book -- and derives
   :func:`config_hash`, a digest of exactly the inputs that change what
   training *does* (not the time, the attempt, or uncommitted dirt).
2. :func:`require_changelog_entry` refuses the launch unless
   ``changes.jsonl`` carries an entry whose ``config_hash`` is that digest, so
   the entry has to be written before the run can start.
3. :func:`append_launch_record` appends the record, one JSON line, to
   ``<root>/launches.jsonl``.

The launcher calls them in that order before ``run_campaign``; its
``--check`` mode prints the hash so the changelog entry can be written first.
Stdlib only, and imported by nothing in ``src``.
"""

from __future__ import annotations

import dataclasses
import datetime
import enum
import hashlib
import json
import os
import subprocess
import uuid
from collections.abc import Mapping
from typing import Any

SCHEMA = "launch-record/1"

#: The compiled engine modules whose bytes are part of a launch's identity.
ENGINE_MODULES: tuple[str, ...] = ("cyboard", "cyengine", "cymovegen")

#: How many dirty paths a record lists; the ``dirty`` flag is exact regardless.
MAX_DIRTY_PATHS = 50

LAUNCHES_FILE = "launches.jsonl"


def _sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_safe(value: Any) -> Any:
    """Return `value` as plain JSON types, refusing anything it cannot map."""
    if isinstance(value, enum.Enum):
        return _json_safe(value.value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _json_safe(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(f"non-string key {k!r} is not JSON-safe")
            out[k] = _json_safe(v)
        return out
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_json_safe(v) for v in value)
    raise TypeError(f"{type(value).__name__} value {value!r} is not JSON-safe")


def canonical_json(value: Any) -> str:
    """One line, sorted keys, no whitespace, no NaN/Infinity."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _git(repo_root: str | os.PathLike[str], *args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", os.fspath(repo_root), *args],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def git_state(repo_root: str | os.PathLike[str]) -> dict[str, Any]:
    """``{head, dirty, dirty_paths}`` of `repo_root`; ``head`` is ``None`` without a commit."""
    head_out = _git(repo_root, "rev-parse", "HEAD")
    head = head_out.strip() if head_out else None
    status = _git(repo_root, "status", "--porcelain", "--untracked-files=all")
    if status is None:
        return {"head": head, "dirty": None, "dirty_paths": []}
    paths = [line[3:] for line in status.splitlines() if line.strip()]
    return {"head": head, "dirty": bool(paths), "dirty_paths": paths[:MAX_DIRTY_PATHS]}


def engine_so_digests(repo_root: str | os.PathLike[str]) -> dict[str, str]:
    """sha256 of each compiled engine module under ``src/komugi/engine``.

    Raises:
        FileNotFoundError: a module has no compiled ``.so``.
        ValueError: a module has more than one (which one runs is ambiguous).
    """
    engine_dir = os.path.join(os.fspath(repo_root), "src", "komugi", "engine")
    names = sorted(os.listdir(engine_dir)) if os.path.isdir(engine_dir) else []
    digests: dict[str, str] = {}
    for module in ENGINE_MODULES:
        matches = [
            n for n in names
            if n.endswith(".so") and (n == module + ".so" or n.startswith(module + "."))
        ]
        if not matches:
            raise FileNotFoundError(f"no compiled {module} .so under {engine_dir}")
        if len(matches) > 1:
            raise ValueError(f"ambiguous compiled {module}: {matches} under {engine_dir}")
        digests[module] = _sha256_file(os.path.join(engine_dir, matches[0]))
    return digests


def _file_ref(path: str, *, required: bool) -> dict[str, Any]:
    if not path:
        return {"path": None, "sha256": None}
    if os.path.isfile(path):
        return {"path": path, "sha256": _sha256_file(path)}
    if required:
        raise FileNotFoundError(f"launch record: {path} does not exist")
    return {"path": path, "sha256": None}


def config_hash(
    configs: Mapping[str, Any],
    orchestrator_overrides: Mapping[str, Any],
    launcher_sha256: str,
    engine_so: Mapping[str, str],
) -> str:
    """sha256 of the canonical JSON of everything that changes what training does."""
    payload = {
        "configs": _json_safe(configs),
        "orchestrator_overrides": _json_safe(orchestrator_overrides),
        "launcher_sha256": launcher_sha256,
        "engine_so": _json_safe(engine_so),
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def build_launch_record(
    camp: Any,
    sp: Any,
    inf: Any,
    *,
    switch_iteration: int,
    launcher_path: str | os.PathLike[str],
    repo_root: str | os.PathLike[str],
    orchestrator_overrides: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Describe this launch; see the module docstring.

    `camp`, `sp` and `inf` are the launcher's ``CampaignConfig``,
    ``SelfPlayConfig`` and ``InferenceConfig`` dataclass instances.
    """
    configs = {
        "campaign": _json_safe(dataclasses.asdict(camp)),
        "selfplay": _json_safe(dataclasses.asdict(sp)),
        "inference": _json_safe(dataclasses.asdict(inf)),
    }
    overrides = _json_safe(dict(orchestrator_overrides or {}))
    launcher = {"path": os.fspath(launcher_path), "sha256": _sha256_file(launcher_path)}
    engine_so = engine_so_digests(repo_root)
    return {
        "schema": SCHEMA,
        "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "switch_iteration": int(switch_iteration),
        "git": git_state(repo_root),
        "engine_so": engine_so,
        "launcher": launcher,
        "configs": configs,
        "orchestrator_overrides": overrides,
        "seed_file": _file_ref(str(getattr(sp, "seed_openings_path", "") or ""), required=True),
        "book": _file_ref(str(getattr(sp, "book_path", "") or ""), required=False),
        "config_hash": config_hash(configs, overrides, launcher["sha256"], engine_so),
        "attempt_id": uuid.uuid4().hex,
    }


def require_changelog_entry(
    config_hash: str,
    changes_path: str | os.PathLike[str],
    *,
    allow_unlogged: bool = False,
) -> dict[str, Any] | None:
    """Return the ``changes.jsonl`` entry whose ``config_hash`` is `config_hash`.

    Raises:
        SystemExit: no entry carries the hash (or the file is missing), unless
            `allow_unlogged`, in which case ``None`` is returned and the caller
            marks the record (:func:`apply_changelog_gate` does both).
    """
    if os.path.isfile(changes_path):
        with open(changes_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                entry = json.loads(line)
                if isinstance(entry, dict) and entry.get("config_hash") == config_hash:
                    return entry
    if allow_unlogged:
        return None
    raise SystemExit(
        f"refusing to launch: no entry in {os.fspath(changes_path)} has config_hash {config_hash}; "
        "write the launch-time changelog entry first (docs/training/README.md)"
    )


def apply_changelog_gate(
    record: dict[str, Any],
    changes_path: str | os.PathLike[str],
    *,
    allow_unlogged: bool = False,
) -> dict[str, Any] | None:
    """Run :func:`require_changelog_entry` on `record` and annotate it.

    A matching entry's ``id`` lands in ``record["changelog_id"]``; an allowed
    unlogged launch sets ``record["unlogged"] = True``.
    """
    entry = require_changelog_entry(record["config_hash"], changes_path, allow_unlogged=allow_unlogged)
    if entry is None:
        record["unlogged"] = True
    else:
        record["changelog_id"] = entry.get("id")
    return entry


def append_launch_record(root: str | os.PathLike[str], record: Mapping[str, Any]) -> str:
    """Append `record` as one JSON line to ``<root>/launches.jsonl`` and fsync it.

    The line is serialised before the file is opened and written with a single
    ``O_APPEND`` write, so a failure never leaves a partial line. Returns the path.
    """
    line = (canonical_json(_json_safe(record)) + "\n").encode("utf-8")
    os.makedirs(root, exist_ok=True)
    path = os.path.join(os.fspath(root), LAUNCHES_FILE)
    created = not os.path.exists(path)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        written = os.write(fd, line)
        if written != len(line):
            raise OSError(f"short write to {path}: {written} of {len(line)} bytes")
        os.fsync(fd)
    finally:
        os.close(fd)
    if created:
        dfd = os.open(os.fspath(root), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    return path
