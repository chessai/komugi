"""KOM-1240 U6a: :class:`DeferredPause`, the ``STOP`` helpers, and the
``SWAP_STALLED`` recovery text in :func:`~komugi.campaign.pause._unacked_message`.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from komugi.campaign.pause import (
    CRASH_CLASS,
    CRASH_TRIPWIRE,
    STOP_NAME,
    TRIPWIRE_CLASS,
    CampaignPaused,
    DeferredPause,
    PauseRecord,
    apply_startup_state,
    consume_stop,
    pause_path,
    read_pause,
    stop_path,
    stop_requested,
    write_pause,
)
from komugi.campaign.pinned import SWAP_STALLED


def _crash_record(detail: str = "selfplay: planted") -> PauseRecord:
    return PauseRecord(
        pause_class=CRASH_CLASS,
        paused_at_iteration=3,
        tripwire=CRASH_TRIPWIRE,
        detail=detail,
    )


def test_first_offer_wins_and_later_offers_are_refused() -> None:
    deferred = DeferredPause()
    first = _crash_record("first")
    second = _crash_record("second")

    assert deferred.offer(first) is True
    assert deferred.offer(second) is False
    assert deferred.pending == first


def test_an_offer_from_another_thread_is_applied_by_the_owner(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    deferred = DeferredPause()
    record = _crash_record()
    taken: list[bool] = []

    thread = threading.Thread(target=lambda: taken.append(deferred.offer(record)))
    thread.start()
    thread.join()

    assert taken == [True]
    assert deferred.pending == record

    with pytest.raises(CampaignPaused) as raised:
        deferred.apply(root, ["one iteration result"])

    assert raised.value.results == ("one iteration result",)
    assert str(record.paused_at_iteration) in str(raised.value)
    assert record.tripwire in str(raised.value)
    on_disk = read_pause(root)
    assert on_disk == record
    assert deferred.pending is None


def test_apply_from_a_foreign_thread_is_refused_and_writes_nothing(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    deferred = DeferredPause()
    deferred.offer(_crash_record())
    errors: list[BaseException] = []

    def _try_apply() -> None:
        try:
            deferred.apply(root, [])
        except BaseException as exc:  # noqa: BLE001 - captured across a thread
            errors.append(exc)

    thread = threading.Thread(target=_try_apply)
    thread.start()
    thread.join()

    assert len(errors) == 1
    assert isinstance(errors[0], RuntimeError)
    assert not pause_path(root).exists()
    assert deferred.pending is not None


def test_apply_writes_paused_before_it_raises(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    deferred = DeferredPause()
    record = _crash_record()
    deferred.offer(record)

    with pytest.raises(CampaignPaused):
        deferred.apply(root, [])

    assert pause_path(root).is_file()
    assert read_pause(root) == record


def test_apply_with_nothing_pending_is_a_no_op(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    deferred = DeferredPause()

    deferred.apply(root, ["untouched"])

    assert not pause_path(root).exists()


def test_only_crash_records_may_be_deferred() -> None:
    deferred = DeferredPause()
    tripwire_record = PauseRecord(
        pause_class=TRIPWIRE_CLASS,
        paused_at_iteration=1,
        tripwire=SWAP_STALLED,
        detail="planted",
    )

    with pytest.raises(ValueError, match="CRASH_CLASS|crash"):
        deferred.offer(tripwire_record)

    assert deferred.pending is None


def test_discard_returns_and_clears() -> None:
    deferred = DeferredPause()
    record = _crash_record()
    deferred.offer(record)

    assert deferred.discard() == record
    assert deferred.pending is None
    assert deferred.discard() is None


def test_stop_requested_and_consume_stop(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()

    assert stop_requested(root) is False

    stop_path(root).write_text("", encoding="utf-8")
    assert stop_requested(root) is True

    consumed = consume_stop(root, 7)
    assert consumed == root / f"{STOP_NAME}.7.consumed"
    assert consumed.is_file()
    assert stop_requested(root) is False

    with pytest.raises(FileNotFoundError):
        consume_stop(root, 7)


def test_a_stop_file_does_not_change_the_startup_state(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    stop_path(root).write_text("", encoding="utf-8")

    state = apply_startup_state(root)

    assert state.running is True
    assert state.mutes == {}
    assert state.applied is None
    assert state.cleared_interrupt is False
    assert stop_path(root).is_file()


def test_a_swap_stalled_pause_prints_relaunch_not_rollback(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    write_pause(
        root,
        PauseRecord(
            pause_class=TRIPWIRE_CLASS,
            paused_at_iteration=5,
            tripwire=SWAP_STALLED,
            detail="shard 0 never acked publish 2",
        ),
    )

    with pytest.raises(CampaignPaused) as raised:
        apply_startup_state(root)

    message = str(raised.value)
    assert "relaunch" in message
    assert "no rollback is needed" in message
    assert "fork the root" not in message
    assert "last_good_checkpoint" not in message
    assert f"rm {pause_path(root)}" in message
