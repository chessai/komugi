"""tools/check_release_pt.py: a release ``.pt`` passes only as a ``torch.save``
zip archive whose pickle names nothing beyond tensors and plain data.

Accepted files are written by ``torch.save`` itself (a payload shaped like
``release_model.release_payload_bytes``'s, and that function's own output);
refused ones are hand-built archives and pickles.
"""

from __future__ import annotations

import io
import os
import pickle
import re
import struct
import zipfile
from collections import OrderedDict
from pathlib import Path

import pytest
import torch

import check_release_pt
import release_model

from komugi.campaign import factory
from komugi.net import KomugiNet


def _release_like_payload() -> dict[str, object]:
    """The shape of ``release_model.release_payload_bytes``'s payload: float32
    weights plus an int64 BatchNorm counter, metadata as plain values."""
    model = {
        "trunk.conv.weight": torch.randn(4, 3, 3, 3),
        "trunk.bn.running_mean": torch.zeros(4),
        "trunk.bn.num_batches_tracked": torch.tensor(7, dtype=torch.int64),
    }
    return {
        "format_version": 1, "step": 100, "meta_json": '{"role":"release"}',
        "model": model, "optim": {},
    }


def _save(tmp_path: Path, obj: object) -> Path:
    path = tmp_path / "model.pt"
    torch.save(obj, path)
    return path


def _archive(tmp_path: Path, members: dict[str, bytes]) -> Path:
    """A zip archive with exactly `members` (ZipFile allows duplicate names
    through repeated writestr calls, so `members` may not express those)."""
    path = tmp_path / "model.pt"
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def _refused(path: Path, capsys: pytest.CaptureFixture[str]) -> str:
    assert check_release_pt.main([str(path)]) == 1
    return capsys.readouterr().err


def test_torch_save_of_a_release_shaped_payload_passes(tmp_path: Path) -> None:
    assert check_release_pt.main([str(_save(tmp_path, _release_like_payload()))]) == 0


def test_release_payload_bytes_output_passes(tmp_path: Path) -> None:
    state = KomugiNet(factory.SMALL_CONFIG).state_dict()
    data = release_model.release_payload_bytes(
        step=100, model_state=state, in_planes=factory.SMALL_CONFIG.trunk.in_planes,
        source_name="checkpoint-000000100-0123456789abcdef.pt", source_sha256="c" * 64,
    )
    path = tmp_path / "release.pt"
    path.write_bytes(data)
    assert check_release_pt.main([str(path)]) == 0


def test_a_pickle_naming_os_system_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _archive(tmp_path, {"archive/data.pkl": pickle.dumps(os.system, protocol=2)})
    assert re.search(r"global '(posix|nt) system'", _refused(path, capsys))


def test_a_torch_save_of_another_object_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _save(tmp_path, {"weights": torch.zeros(2), "hooks": OrderedDict(a=1), "cls": io.StringIO})
    assert re.search(r"global '_?io StringIO'", _refused(path, capsys))


def test_stack_global_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _archive(tmp_path, {"archive/data.pkl": pickle.dumps(OrderedDict, protocol=4)})
    assert "opcode STACK_GLOBAL" in _refused(path, capsys)


def test_build_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # PROTO 2, EMPTY_DICT, EMPTY_DICT, BUILD, STOP: BUILD calls __setstate__.
    path = _archive(tmp_path, {"archive/data.pkl": b"\x80\x02}}b."})
    assert "opcode BUILD" in _refused(path, capsys)


def test_an_unexpected_member_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = pickle.dumps({"step": 1}, protocol=2)
    path = _archive(tmp_path, {"archive/data.pkl": data, "archive/extra.pkl": data})
    assert "unexpected member 'archive/extra.pkl'" in _refused(path, capsys)


def test_two_top_level_directories_are_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = pickle.dumps({"step": 1}, protocol=2)
    path = _archive(tmp_path, {"a/data.pkl": data, "b/data.pkl": data})
    assert "2 top-level directories" in _refused(path, capsys)


def test_duplicate_member_names_are_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "model.pt"
    with pytest.warns(UserWarning, match="Duplicate name"):
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("archive/data.pkl", pickle.dumps({"step": 1}, protocol=2))
            archive.writestr("archive/data.pkl", pickle.dumps(os.system, protocol=2))
    assert "duplicate member names" in _refused(path, capsys)


def test_a_missing_data_pkl_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _archive(tmp_path, {"archive/version": b"3\n"})
    assert "no 'archive/data.pkl'" in _refused(path, capsys)


def test_a_file_that_is_not_a_zip_archive_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "model.pt"
    path.write_bytes(pickle.dumps({"step": 1}, protocol=2))
    assert "not a zip archive" in _refused(path, capsys)


def test_a_truncated_pickle_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _archive(tmp_path, {"archive/data.pkl": pickle.dumps({"step": 1}, protocol=2)[:-1]})
    assert "not a well-formed pickle" in _refused(path, capsys)


#: PROTO 2, GLOBAL builtins print, BINUNICODE "PWNED", TUPLE1, REDUCE, STOP:
#: unpickling it calls print, standing in for any callable.
_CALLS_PRINT = b"\x80\x02cbuiltins\nprint\nX\x05\x00\x00\x00PWNED\x85R."
_HARMLESS = pickle.dumps({"step": 1}, protocol=2)


def _zip_bytes(data_pkl: bytes, extra_first: bool = False) -> bytes:
    """A stored, non-zip64 archive of archive/data.pkl, byteorder and version
    (preceded by archive/.format_version when `extra_first`)."""
    members = [("archive/data.pkl", data_pkl), ("archive/byteorder", b"little"), ("archive/version", b"3\n")]
    if extra_first:
        members.insert(0, ("archive/.format_version", b"1"))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as archive:
        for name, data in members:
            archive.writestr(zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0)), data)
    return buf.getvalue()


def _split(raw: bytes) -> tuple[bytes, bytes, int]:
    """(local headers and data, central directory, entry count) of a non-zip64 archive."""
    eocd = raw.rindex(b"PK\x05\x06")
    count, size, offset = struct.unpack("<HII", raw[eocd + 10:eocd + 20])
    return raw[:offset], raw[offset:offset + size], count


def _directory_records(directory: bytes) -> list[bytes]:
    records = []
    pos = 0
    while pos < len(directory):
        assert directory[pos:pos + 4] == b"PK\x01\x02"
        name_len, extra_len, comment_len = struct.unpack("<HHH", directory[pos + 28:pos + 34])
        end = pos + 46 + name_len + extra_len + comment_len
        records.append(directory[pos:end])
        pos = end
    return records


def _eocd(count: int, size: int, offset: int) -> bytes:
    return b"PK\x05\x06" + struct.pack("<HHHHIIH", 0, 0, count, count, size, offset, 0)


def test_a_pickle_prefixed_to_a_zip_archive_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    # torch.load only takes its zip path when the first 4 bytes are a local
    # file header; otherwise it unpickles the file from byte 0. Python's
    # zipfile skips the prefix and sees a harmless archive.
    path = tmp_path / "model.pt"
    path.write_bytes(_CALLS_PRINT + _zip_bytes(_HARMLESS))
    assert zipfile.ZipFile(path).read("archive/data.pkl") == _HARMLESS
    assert "not a zip archive" in _refused(path, capsys)


def test_a_central_directory_offset_differential_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    # Archive A (data.pkl calls print), then archive B (harmless), then one
    # end record whose central-directory offset is A's. torch's reader uses
    # that offset as is and reads A; zipfile adds its "concat" correction
    # (end record position - directory size - offset) to every offset and
    # reads B, whose offsets are rebased for it.
    a_local, a_dir, count = _split(_zip_bytes(_CALLS_PRINT + b"\x00" * 256))
    b_local, b_dir, b_count = _split(_zip_bytes(_HARMLESS))
    assert count == b_count and len(a_dir) == len(b_dir)
    concat = len(a_dir) + len(b_local)
    rebased = bytearray()
    for record in _directory_records(b_dir):
        entry = bytearray(record)
        (offset,) = struct.unpack("<I", entry[42:46])
        struct.pack_into("<I", entry, 42, len(a_local) + len(a_dir) + offset - concat)
        rebased += entry
    path = tmp_path / "model.pt"
    path.write_bytes(a_local + a_dir + b_local + bytes(rebased) + _eocd(count, len(a_dir), len(a_local)))
    assert zipfile.ZipFile(path).read("archive/data.pkl") == _HARMLESS
    assert torch._C.PyTorchFileReader(str(path)).get_record("data.pkl").startswith(_CALLS_PRINT)
    assert "does not end where the end records begin" in _refused(path, capsys)


def test_trailing_data_after_the_end_record_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "model.pt"
    path.write_bytes(_zip_bytes(_HARMLESS) + b"trailing")
    assert zipfile.ZipFile(path).read("archive/data.pkl") == _HARMLESS
    assert "end of central directory record is not the last 22 bytes" in _refused(path, capsys)


def test_a_local_entry_missing_from_the_central_directory_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    # The first local entry is left out of the central directory, so the
    # directory's first member does not start at byte 0.
    local, directory, count = _split(_zip_bytes(_HARMLESS, extra_first=True))
    kept = b"".join(_directory_records(directory)[1:])
    path = tmp_path / "model.pt"
    path.write_bytes(local + kept + _eocd(count - 1, len(kept), len(local)))
    assert zipfile.ZipFile(path).read("archive/data.pkl") == _HARMLESS
    assert "first member" in _refused(path, capsys)


def test_an_end_record_entry_count_that_disagrees_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    local, directory, count = _split(_zip_bytes(_HARMLESS))
    path = tmp_path / "model.pt"
    path.write_bytes(local + directory + _eocd(count + 1, len(directory), len(local)))
    assert zipfile.ZipFile(path).read("archive/data.pkl") == _HARMLESS
    assert "entries" in _refused(path, capsys)


def test_a_zip64_locator_that_points_elsewhere_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    # torch.save writes zip64 end records; the locator must point at the
    # zip64 end record just before it, which is where zipfile assumes it is.
    path = _save(tmp_path, _release_like_payload())
    data = bytearray(path.read_bytes())
    locator = len(data) - 22 - 20
    assert data[locator:locator + 4] == b"PK\x06\x07"
    (eocd64,) = struct.unpack("<Q", data[locator + 8:locator + 16])
    struct.pack_into("<Q", data, locator + 8, eocd64 - 1)
    path.write_bytes(bytes(data))
    assert "zip64 locator does not point at a zip64 end record just before it" in _refused(path, capsys)


def test_zipfile_reading_another_central_directory_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Consistency check behind read_end_records: zipfile must read the
    # directory where the end records put it. Simulated by moving the
    # parsed offset, since the end-record checks rule it out for real files.
    real = check_release_pt.read_end_records

    def shifted(data: bytes) -> check_release_pt.CentralDirectory:
        found = real(data)
        return check_release_pt.CentralDirectory(offset=found.offset + 1, size=found.size, entries=found.entries)

    monkeypatch.setattr(check_release_pt, "read_end_records", shifted)
    path = _save(tmp_path, _release_like_payload())
    assert "zipfile reads the central directory at byte" in _refused(path, capsys)
