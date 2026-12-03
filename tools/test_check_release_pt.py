"""tools/check_release_pt.py: a release ``.pt`` passes only as a ``torch.save``
zip archive whose pickle names nothing beyond tensors and plain data, read
both by Python's zipfile (the zip layer) and by torch's own zip reader (the
torch layer).

Accepted files are written by ``torch.save`` itself (a payload shaped like
``release_model.release_payload_bytes``'s, that function's own output, a
64 MiB tensor, more members than the 16-bit end record count, an unseekable
writer); refused ones are hand-built archives and pickles, among them every
known way to make zipfile and torch read different contents, which each
layer must refuse on its own.
"""

from __future__ import annotations

import io
import os
import pickle
import re
import struct
import sys
import zipfile
import zlib
from typing import IO, Callable, cast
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


def _directory_offset_differential(a_pickle: bytes = _CALLS_PRINT) -> bytes:
    """Archive A (data.pkl is `a_pickle`, by default one that calls print),
    then archive B (harmless), then one end record whose central-directory
    offset is A's. torch's reader uses that offset as is and reads A; zipfile
    adds its "concat" correction (end record position - directory size -
    offset) to every offset and reads B, whose offsets are rebased for it."""
    a_local, a_dir, count = _split(_zip_bytes(a_pickle + b"\x00" * 256))
    b_local, b_dir, b_count = _split(_zip_bytes(_HARMLESS))
    assert count == b_count and len(a_dir) == len(b_dir)
    concat = len(a_dir) + len(b_local)
    rebased = bytearray()
    for record in _directory_records(b_dir):
        entry = bytearray(record)
        (offset,) = struct.unpack("<I", entry[42:46])
        struct.pack_into("<I", entry, 42, len(a_local) + len(a_dir) + offset - concat)
        rebased += entry
    return a_local + a_dir + b_local + bytes(rebased) + _eocd(count, len(a_dir), len(a_local))


def test_a_central_directory_offset_differential_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "model.pt"
    path.write_bytes(_directory_offset_differential())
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


def _calls_print(tag: bytes) -> bytes:
    return b"\x80\x02cbuiltins\nprint\nX" + struct.pack("<I", len(tag)) + tag + b"\x85R."


def _unicode_path(name: bytes, raw: bytes) -> bytes:
    """An Info-ZIP Unicode Path extra field (0x7075) renaming `raw` to `name`."""
    body = struct.pack("<BI", 1, zlib.crc32(raw)) + name
    return struct.pack("<HH", 0x7075, len(body)) + body


def _raw_zip(entries: list[dict[str, bytes]], zip64: bool = False, base: int = 0) -> bytes:
    """A stored archive built byte by byte, with every offset shifted by
    `base` (for placing it after `base` bytes of other data). Each entry has
    `raw` (the name) and `data`, optionally `cd_extra` (also written to the
    local header) and `lh_name` (a different local header name)."""
    out = bytearray()
    directory = bytearray()
    for entry in entries:
        raw, data = entry["raw"], entry["data"]
        lh_name = entry.get("lh_name", raw)
        extra = entry.get("cd_extra", b"")
        crc = zlib.crc32(data)
        offset = base + len(out)
        out += struct.pack("<4sHHHHHIIIHH", b"PK\x03\x04", 20, 0, 0, 0, 0x21, crc, len(data), len(data), len(lh_name), len(extra))
        out += lh_name + extra + data
        directory += struct.pack(
            "<4sHHHHHHIIIHHHHHII", b"PK\x01\x02", 20, 20, 0, 0, 0, 0x21, crc, len(data), len(data),
            len(raw), len(extra), 0, 0, 0, 0, offset,
        )
        directory += raw + extra
    directory_offset = base + len(out)
    out += directory
    count = len(entries)
    if zip64:
        zip64_offset = base + len(out)
        out += struct.pack("<4sQHHIIQQQQ", b"PK\x06\x06", 44, 45, 45, 0, 0, count, count, len(directory), directory_offset)
        out += struct.pack("<4sIQI", b"PK\x06\x07", 0, zip64_offset, 1)
        out += struct.pack("<4sHHHHIIH", b"PK\x05\x06", 0, 0, 0xFFFF, 0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0)
    else:
        out += struct.pack("<4sHHHHIIH", b"PK\x05\x06", 0, 0, count, count, len(directory), directory_offset, 0)
    return bytes(out)


_BOOKKEEPING = [{"raw": b"archive/version", "data": b"3\n"}, {"raw": b"archive/byteorder", "data": b"little"}]


def _unicode_path_differential(zip64: bool, raw_pickle: bytes = _calls_print(b"PWNED_UPATH")) -> bytes:
    """zipfile (3.12+) renames each entry to its Unicode Path name when the
    CRC matches: the raw archive/data.pkl (`raw_pickle`, by default one that
    calls print) becomes archive/data/0, and a harmless entry becomes
    archive/data.pkl. Torch's reader ignores the field and unpickles the raw
    archive/data.pkl."""
    return _raw_zip([
        {"raw": b"archive/data.pkl", "data": raw_pickle,
         "cd_extra": _unicode_path(b"archive/data/0", b"archive/data.pkl")},
        {"raw": b"archive/zzzzzzzz", "data": _HARMLESS,
         "cd_extra": _unicode_path(b"archive/data.pkl", b"archive/zzzzzzzz")},
        *_BOOKKEEPING,
    ], zip64=zip64)


def _zipfile_applies_unicode_path() -> bool:
    """Whether this Python's zipfile renames an entry to its Info-ZIP Unicode
    Path name (Python 3.12 and later)."""
    probe = _raw_zip([{"raw": b"a", "data": b"", "cd_extra": _unicode_path(b"b", b"a")}])
    return zipfile.ZipFile(io.BytesIO(probe)).namelist() == ["b"]


_ZIPFILE_APPLIES_UNICODE_PATH = _zipfile_applies_unicode_path()
#: For cases that only differ between the readers because zipfile applies the
#: Unicode Path field.
_NEEDS_UNICODE_PATH_RENAME = pytest.mark.skipif(
    not _ZIPFILE_APPLIES_UNICODE_PATH,
    reason="zipfile applies Info-ZIP Unicode Path fields only from Python 3.12; before that it reads the raw "
    "names, as torch does, so these files are no differential (the zip layer still refuses the field)",
)


@pytest.mark.parametrize("zip64", [False, True], ids=["zip32", "zip64"])
def test_a_unicode_path_rename_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], zip64: bool,
) -> None:
    path = tmp_path / "model.pt"
    path.write_bytes(_unicode_path_differential(zip64))
    assert torch._C.PyTorchFileReader(str(path)).get_record("data.pkl").startswith(_calls_print(b"PWNED_UPATH")[:20])
    if _ZIPFILE_APPLIES_UNICODE_PATH:
        # zipfile reads a harmless member under the name torch unpickles.
        assert zipfile.ZipFile(path).read("archive/data.pkl") == _HARMLESS
        assert "zipfile reads the member named 'archive/data.pkl' as 'archive/data/0'" in _refused(path, capsys)
    else:
        # zipfile reads the raw names, as torch does; the field itself is refused.
        assert zipfile.ZipFile(path).read("archive/data.pkl").startswith(_calls_print(b"PWNED_UPATH")[:20])
        assert "central directory extra fields ['0x7075']" in _refused(path, capsys)


def test_a_local_header_name_mismatch_is_refused_not_a_crash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "model.pt"
    path.write_bytes(_raw_zip([{"raw": b"archive/data.pkl", "lh_name": b"archive/data.pkx", "data": _HARMLESS}, *_BOOKKEEPING]))
    assert "refused" in _refused(path, capsys)


_OTHER_HARMLESS = pickle.dumps({"step": 2}, protocol=2)


def _legacy_prefixed_zip() -> bytes:
    legacy = io.BytesIO()
    torch.save({"step": 3}, legacy, _use_new_zipfile_serialization=False)
    prefix = legacy.getvalue()
    return prefix + _raw_zip([{"raw": b"archive/data.pkl", "data": _HARMLESS}, *_BOOKKEEPING], base=len(prefix))


#: Files on which torch's reader and zipfile disagree (or zipfile fails),
#: each of which both layers must refuse on their own.
_READER_DIFFERENTIALS: dict[str, Callable[[], bytes]] = {
    "prefix_polyglot": lambda: _CALLS_PRINT + _zip_bytes(_HARMLESS),
    # The same with offsets that count the prefix, so torch's reader can open
    # it too; torch.load still unpickles it from byte 0.
    "prefix_polyglot_absolute": lambda: _CALLS_PRINT + _raw_zip(
        [{"raw": b"archive/data.pkl", "data": _HARMLESS}, *_BOOKKEEPING], base=len(_CALLS_PRINT),
    ),
    "directory_offset": _directory_offset_differential,
    "unicode_path": lambda: _unicode_path_differential(zip64=False),
    "unicode_path_zip64": lambda: _unicode_path_differential(zip64=True),
    # zipfile cuts a name at NUL; torch's lookup compares the whole raw name.
    "nul_in_name": lambda: _raw_zip([
        {"raw": b"archive/data.pkl\x00x", "data": _HARMLESS},
        {"raw": b"archive/data.pkl", "data": _calls_print(b"PWNED_NUL")},
        *_BOOKKEEPING,
    ]),
    # torch's record lookup ignores case.
    "name_case": lambda: _raw_zip([{"raw": b"archive/DATA.PKL", "data": _calls_print(b"PWNED_CASE")}, *_BOOKKEEPING]),
    "duplicate_name": lambda: _raw_zip([
        {"raw": b"archive/data.pkl", "data": _HARMLESS},
        {"raw": b"archive/data.pkl", "data": _calls_print(b"PWNED_DUP")},
        *_BOOKKEEPING,
    ]),
    # The same differentials with only harmless pickles: each torch-layer
    # check must hold without the pickle policy or torch.load behind it.
    "directory_offset_harmless": lambda: _directory_offset_differential(_OTHER_HARMLESS),
    "unicode_path_harmless": lambda: _unicode_path_differential(zip64=False, raw_pickle=_OTHER_HARMLESS),
    "duplicate_name_identical": lambda: _raw_zip([
        {"raw": b"archive/data.pkl", "data": _HARMLESS}, {"raw": b"archive/data.pkl", "data": _HARMLESS}, *_BOOKKEEPING,
    ]),
    # A legacy (non-zip) torch.save file followed by a zip archive whose
    # offsets count it: torch.load reads the legacy part, not the zip.
    "legacy_prefix": lambda: _legacy_prefixed_zip(),
    # zipfile refuses to read a member whose local header names another file.
    "local_header_name": lambda: _raw_zip([
        {"raw": b"archive/data.pkl", "lh_name": b"archive/data.pkx", "data": _HARMLESS}, *_BOOKKEEPING,
    ]),
}


@pytest.mark.parametrize("case", sorted(_READER_DIFFERENTIALS))
def test_the_zip_layer_alone_refuses_a_reader_differential(tmp_path: Path, case: str) -> None:
    path = tmp_path / "model.pt"
    path.write_bytes(_READER_DIFFERENTIALS[case]())
    with pytest.raises(check_release_pt.PtCheckError):
        check_release_pt.check_zip_layer(path.read_bytes())


@pytest.mark.parametrize("case", [
    pytest.param(case, marks=_NEEDS_UNICODE_PATH_RENAME) if case == "unicode_path_harmless" else case
    for case in sorted(_READER_DIFFERENTIALS)
])
def test_the_torch_layer_alone_refuses_a_reader_differential(tmp_path: Path, case: str) -> None:
    path = tmp_path / "model.pt"
    path.write_bytes(_READER_DIFFERENTIALS[case]())
    with pytest.raises(check_release_pt.PtCheckError):
        check_release_pt.check_torch_layer(path)


class _UnseekableWriter:
    def __init__(self) -> None:
        self.data = bytearray()

    def write(self, chunk: bytes) -> int:
        self.data += chunk
        return len(chunk)

    def flush(self) -> None:
        pass


def _saved_unseekable(tmp_path: Path) -> Path:
    writer = _UnseekableWriter()
    torch.save({"model": {"w": torch.zeros(5)}}, cast(IO[bytes], writer))  # write and flush only
    path = tmp_path / "model.pt"
    path.write_bytes(bytes(writer.data))
    return path


@pytest.mark.parametrize("case", ["release_shaped", "tensor_64mib", "members_70000", "unseekable_writer"])
def test_real_torch_save_output_passes_both_layers(tmp_path: Path, case: str) -> None:
    if case == "release_shaped":
        path = _save(tmp_path, _release_like_payload())
    elif case == "tensor_64mib":
        path = _save(tmp_path, {"model": {"w": torch.randn(16 * 1024 * 1024)}, "step": 1})
        assert path.stat().st_size > 64 * 1024 * 1024
    elif case == "members_70000":
        # More members than the 16-bit end record count holds: only the
        # zip64 record has the real count.
        path = _save(tmp_path, {"model": OrderedDict((f"t{i}", torch.zeros(1)) for i in range(70000))})
        assert path.read_bytes()[-12:-10] == b"\xff\xff"
    else:
        path = _saved_unseekable(tmp_path)
    assert check_release_pt.main([str(path)]) == 0  # both layers


def test_without_torch_the_check_fails_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _save(tmp_path, _release_like_payload())
    monkeypatch.setitem(sys.modules, "torch", None)
    assert "torch is not importable" in _refused(path, capsys)


def test_a_central_directory_extra_field_other_than_zip64_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    extra = struct.pack("<HH", 0x5455, 5) + b"\x01\x00\x00\x00\x00"  # extended timestamp
    path = tmp_path / "model.pt"
    path.write_bytes(_raw_zip([{"raw": b"archive/data.pkl", "data": _HARMLESS, "cd_extra": extra}, *_BOOKKEEPING]))
    assert "only zip64 (0x0001) is allowed" in _refused(path, capsys)


def test_a_member_name_with_a_nul_is_refused_by_the_zip_layer(tmp_path: Path) -> None:
    # One harmless member whose raw name zipfile cuts at the NUL.
    path = tmp_path / "model.pt"
    path.write_bytes(_raw_zip([{"raw": b"archive/data.pkl\x00x", "data": _HARMLESS}, *_BOOKKEEPING]))
    assert zipfile.ZipFile(path).namelist()[0] == "archive/data.pkl"
    with pytest.raises(check_release_pt.PtCheckError, match="reads the member named"):
        check_release_pt.check_zip_layer(path.read_bytes())


def test_the_torch_layer_applies_the_pickle_policy_to_torchs_data_pkl(tmp_path: Path) -> None:
    # A float16 tensor: weights_only=True accepts torch.HalfStorage, the
    # release policy does not.
    path = _save(tmp_path, {"w": torch.zeros(2, dtype=torch.float16)})
    with pytest.raises(check_release_pt.PtCheckError, match="global 'torch HalfStorage'"):
        check_release_pt.check_torch_layer(path)


def test_the_torch_layer_requires_torch_load_to_succeed(tmp_path: Path) -> None:
    # The pickle refers to a tensor storage record that is missing.
    saved = _save(tmp_path, {"w": torch.zeros(2)})
    with zipfile.ZipFile(saved) as source:
        members = {info.filename: source.read(info) for info in source.infolist() if not info.filename.endswith("/data/0")}
    path = _archive(tmp_path, members)
    with pytest.raises(check_release_pt.PtCheckError, match=r"torch\.load\(weights_only=True\) fails"):
        check_release_pt.check_torch_layer(path)


@pytest.mark.parametrize(("case", "message"), [
    ("directory_offset_harmless", "read different bytes for 'data.pkl'"),
    pytest.param("unicode_path_harmless", "disagree on the members", marks=_NEEDS_UNICODE_PATH_RENAME),
    ("duplicate_name_identical", "lists duplicate records"),
    ("legacy_prefix", "would not read the file as a zip archive"),
])
def test_the_torch_layer_refuses_harmless_differentials(tmp_path: Path, case: str, message: str) -> None:
    path = tmp_path / "model.pt"
    path.write_bytes(_READER_DIFFERENTIALS[case]())
    with pytest.raises(check_release_pt.PtCheckError, match=re.escape(message)):
        check_release_pt.check_torch_layer(path)
