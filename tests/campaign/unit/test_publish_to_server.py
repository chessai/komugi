"""KOM-1240 U4a: :func:`~komugi.campaign.factory.publish_to_server`.

``docs/design/kom1240-u4-u6-contracts.md`` section 1.1 is the specification:
the environment is written before the publisher is called (so a restart
reloads it even if the publisher never returns), and the durable log is a
side channel the swap-ack reader must never see.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from komugi.campaign.factory import (
    CHECKPOINT_ENV,
    PUBLISH_LOG_NAME,
    PublishRecord,
    publish_to_server,
    read_publish_log,
)
from komugi.selfplay.asyncloop import read_swap_acks


class _FakePublisher:
    """Records every call, and -- on request -- asserts the environment first."""

    def __init__(self, *, assert_env: str | None = None) -> None:
        self.calls: list[str] = []
        self._assert_env = assert_env

    def publish(self, path: str) -> int:
        if self._assert_env is not None:
            assert os.environ.get(CHECKPOINT_ENV) == self._assert_env
        self.calls.append(path)
        return len(self.calls)


def test_the_environment_is_written_before_the_cell_is_bumped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(CHECKPOINT_ENV, "")  # registers the key: teardown undoes publish_to_server's write
    monkeypatch.delenv(CHECKPOINT_ENV)
    publisher = _FakePublisher(assert_env="/root/ema/checkpoint-100")

    record = publish_to_server(publisher, "/root/ema/checkpoint-100")

    assert publisher.calls == ["/root/ema/checkpoint-100"]
    assert record.count == 1
    assert record.path == "/root/ema/checkpoint-100"
    assert os.environ[CHECKPOINT_ENV] == "/root/ema/checkpoint-100"


def test_the_publish_is_logged_durably_and_read_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CHECKPOINT_ENV, "")  # registers the key: teardown undoes publish_to_server's write
    monkeypatch.delenv(CHECKPOINT_ENV)
    publisher = _FakePublisher()
    log_dir = tmp_path / "swap_acks"

    first = publish_to_server(publisher, "ckptA", log_dir=log_dir)
    second = publish_to_server(publisher, "ckptB", log_dir=log_dir)

    assert (log_dir / PUBLISH_LOG_NAME).is_file()
    records = read_publish_log(log_dir)
    # The logged line never carries `published_mono` (U4c): a monotonic
    # reading means nothing once read back in a different process.
    assert records == (first._replace(published_mono=None), second._replace(published_mono=None))
    assert all(isinstance(r, PublishRecord) for r in records)
    assert all(r.published_mono is None for r in records)
    assert [r.count for r in records] == [1, 2]
    assert [r.path for r in records] == ["ckptA", "ckptB"]


def test_publish_to_server_records_a_monotonic_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """U4c: `published_mono` is `time.monotonic()`, taken at the same point as
    `published_at` -- the stall bound's clock-safe pair."""
    monkeypatch.setenv(CHECKPOINT_ENV, "")  # registers the key: teardown undoes publish_to_server's write
    monkeypatch.delenv(CHECKPOINT_ENV)
    publisher = _FakePublisher()

    before = time.monotonic()
    record = publish_to_server(publisher, "/root/ema/checkpoint-7")
    after = time.monotonic()

    assert record.published_mono is not None
    assert before <= record.published_mono <= after


def test_an_empty_path_is_refused_and_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CHECKPOINT_ENV, "/untouched")
    publisher = _FakePublisher()
    log_dir = tmp_path / "swap_acks"

    with pytest.raises(ValueError):
        publish_to_server(publisher, "", log_dir=log_dir)

    assert os.environ[CHECKPOINT_ENV] == "/untouched"
    assert publisher.calls == []
    assert not log_dir.exists()


def test_the_publish_log_is_invisible_to_read_swap_acks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CHECKPOINT_ENV, "")  # registers the key: teardown undoes publish_to_server's write
    monkeypatch.delenv(CHECKPOINT_ENV)
    publisher = _FakePublisher()
    ack_dir = tmp_path / "swap_acks"

    publish_to_server(publisher, "ckpt", log_dir=ack_dir)

    assert (ack_dir / PUBLISH_LOG_NAME).is_file()
    assert read_swap_acks(ack_dir) == {}


def test_read_publish_log_skips_a_torn_final_line(tmp_path: Path) -> None:
    log_dir = tmp_path / "log"
    log_dir.mkdir()
    path = log_dir / PUBLISH_LOG_NAME
    path.write_text(
        '{"count": 1, "path": "a", "published_at": 1.0}\n'
        '{"count": 2, "path": "b", "published_at'
    )

    records = read_publish_log(log_dir)

    assert records == (PublishRecord(count=1, path="a", published_at=1.0),)


def test_read_publish_log_of_a_missing_directory_is_empty(tmp_path: Path) -> None:
    assert read_publish_log(tmp_path / "nope") == ()
