#!/usr/bin/env python3
"""check_release_pt.py -- check that a model release's ``.pt`` holds only
tensors and plain data, read both as Python's zipfile and as torch reads it.

A release ``.pt`` (``release_model.release_payload_bytes``) is a
``torch.save`` zip archive whose ``data.pkl`` is a pickle, and unpickling can
call any Python callable the pickle names. The engine never reads the
``.pt``; it is there for Python users. What protects them is loading it with
``torch.load(path, weights_only=True)`` (the default since torch 2.6). This
check is defence in depth for releases. It refuses the file unless both of
its layers pass:

1. The zip layer (:func:`check_zip_layer`, standard library only) reads the
   archive with Python's zipfile. It refuses any read error, and the layouts
   known to make zip readers disagree: no local file header at byte 0
   (torch.load unpickles such a file from byte 0); end records that do not
   close the file (the end of central directory record must be the last 22
   bytes, a zip64 locator must point at the zip64 record just before it, and
   the central directory must end where those records begin, so that
   zipfile's offset correction is zero); an entry count other than the
   recorded one; a first member not at byte 0; a member zipfile renames (NUL
   truncation, an Info-ZIP Unicode Path field); and central directory extra
   fields other than zip64 (0x0001). It then refuses duplicate names, more
   than one top-level directory, and members other than ``data.pkl`` and the
   bookkeeping and storage members ``torch.save`` writes, and checks
   zipfile's ``data.pkl`` with :func:`check_pickle`.
2. The torch layer (:func:`check_torch_layer`) reads the archive with torch's
   own zip reader, the one ``torch.load`` uses, so it does not depend on
   matching that reader by hand. ``torch.load`` must take its zip path for
   the file; the reader's records must equal zipfile's members one for one,
   in name and bytes, with unique names and a ``data.pkl``; that ``data.pkl``,
   as torch reads it, must pass :func:`check_pickle`; and
   ``torch.load(path, weights_only=True)`` must succeed. Without torch the
   check fails.

:func:`check_pickle` refuses a pickle unless every opcode builds plain data
(:data:`ALLOWED_OPCODES`: no ``INST``, ``OBJ``, ``NEWOBJ``, ``BUILD``,
``STACK_GLOBAL`` or extension codes) and every ``GLOBAL`` it names is in
:data:`ALLOWED_GLOBALS` (``OrderedDict``, the tensor rebuild function, the
float32 and int64 storage types), a subset of what
``torch.load(..., weights_only=True)`` accepts.

Run by ci/release/verify-model-release.sh inside ``nix develop .#test``.

Usage: check_release_pt.py PT_PATH
"""

from __future__ import annotations

import io
import pickletools
import re
import struct
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Sequence

#: The only callables the pickle may name.
ALLOWED_GLOBALS: Final[frozenset[str]] = frozenset({
    "collections OrderedDict",
    "torch._utils _rebuild_tensor_v2",
    "torch FloatStorage",
    "torch LongStorage",
})
#: Opcodes that build plain data, plus GLOBAL (checked against
#: :data:`ALLOWED_GLOBALS`), REDUCE (which can only call what a GLOBAL
#: pushed) and BINPERSID (torch's storage records).
ALLOWED_OPCODES: Final[frozenset[str]] = frozenset({
    "PROTO", "FRAME", "STOP", "MARK", "POP", "POP_MARK", "DUP",
    "BINPUT", "LONG_BINPUT", "MEMOIZE", "BINGET", "LONG_BINGET",
    "NONE", "NEWTRUE", "NEWFALSE", "BININT", "BININT1", "BININT2", "LONG1",
    "LONG4", "BINFLOAT", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8",
    "BINBYTES", "SHORT_BINBYTES", "BINBYTES8",
    "EMPTY_LIST", "APPEND", "APPENDS", "LIST",
    "EMPTY_TUPLE", "TUPLE", "TUPLE1", "TUPLE2", "TUPLE3",
    "EMPTY_DICT", "DICT", "SETITEM", "SETITEMS",
    "GLOBAL", "REDUCE", "BINPERSID",
})
#: Members ``torch.save`` writes under the archive's top-level directory.
MEMBER_RE: Final[re.Pattern[str]] = re.compile(
    r"data\.pkl|version|byteorder|\.format_version|\.storage_alignment"
    r"|\.data/serialization_id|\.data/version|data/[0-9]+"
)


LOCAL_HEADER_SIG: Final[bytes] = b"PK\x03\x04"
EOCD_SIG: Final[bytes] = b"PK\x05\x06"
ZIP64_LOCATOR_SIG: Final[bytes] = b"PK\x06\x07"
ZIP64_EOCD_SIG: Final[bytes] = b"PK\x06\x06"
EOCD_SIZE: Final[int] = 22
ZIP64_LOCATOR_SIZE: Final[int] = 20
ZIP64_EOCD_SIZE: Final[int] = 56


class PtCheckError(Exception):
    """The file is not a weights-only release ``.pt``."""


@dataclass(frozen=True)
class CentralDirectory:
    """Where the end records put the central directory."""

    offset: int
    size: int
    entries: int


def _agree(narrow: int, wide: int, sentinel: int) -> bool:
    return narrow in (wide, sentinel)


def read_end_records(data: bytes) -> CentralDirectory:
    """The central directory's offset, size and entry count from the end
    records, refusing unless they close the file and the directory ends
    exactly where they begin."""
    if len(data) < EOCD_SIZE or data[-EOCD_SIZE:-EOCD_SIZE + 4] != EOCD_SIG:
        raise PtCheckError(
            "the end of central directory record is not the last 22 bytes (an archive comment or trailing data)"
        )
    _, disk, dir_disk, disk_entries, entries, size, offset, comment_len = struct.unpack(
        "<4sHHHHIIH", data[-EOCD_SIZE:]
    )
    if disk or dir_disk or disk_entries != entries or comment_len:
        raise PtCheckError("the end of central directory record describes several disks or a comment")
    records_start = len(data) - EOCD_SIZE
    locator = records_start - ZIP64_LOCATOR_SIZE
    if locator >= 0 and data[locator:locator + 4] == ZIP64_LOCATOR_SIG:
        _, locator_disk, zip64_offset, disks = struct.unpack("<4sIQI", data[locator:records_start])
        if locator_disk or disks > 1:
            raise PtCheckError("the zip64 locator describes several disks")
        if zip64_offset != locator - ZIP64_EOCD_SIZE or zip64_offset < 0:
            raise PtCheckError("the zip64 locator does not point at a zip64 end record just before it")
        record = data[zip64_offset:locator]
        if record[:4] != ZIP64_EOCD_SIG:
            raise PtCheckError("there is no zip64 end of central directory record where the zip64 locator points")
        (_, record_size, _, _, disk64, dir_disk64, disk_entries64, entries64, size64, offset64) = struct.unpack(
            "<4sQHHIIQQQQ", record
        )
        if record_size != ZIP64_EOCD_SIZE - 12 or disk64 or dir_disk64 or disk_entries64 != entries64:
            raise PtCheckError("the zip64 end of central directory record has extra data or describes several disks")
        if not (
            _agree(entries, entries64, 0xFFFF) and _agree(size, size64, 0xFFFFFFFF)
            and _agree(offset, offset64, 0xFFFFFFFF)
        ):
            raise PtCheckError("the end of central directory record and the zip64 record disagree")
        entries, size, offset = entries64, size64, offset64
        records_start = zip64_offset
    if offset + size != records_start:
        raise PtCheckError(
            f"the central directory (byte {offset}, {size} bytes) does not end where the end records "
            f"begin (byte {records_start})"
        )
    return CentralDirectory(offset=offset, size=size, entries=entries)


def check_pickle(data: bytes) -> None:
    """Refuse `data` unless every opcode and GLOBAL is allowed."""
    try:
        for opcode, arg, pos in pickletools.genops(data):
            if opcode.name not in ALLOWED_OPCODES:
                raise PtCheckError(f"data.pkl: opcode {opcode.name} at byte {pos} is not allowed")
            if opcode.name == "GLOBAL" and arg not in ALLOWED_GLOBALS:
                raise PtCheckError(f"data.pkl: global {arg!r} at byte {pos} is not allowed")
    except PtCheckError:
        raise
    except Exception as exc:  # pickletools raises ValueError and others on malformed input
        raise PtCheckError(f"data.pkl: not a well-formed pickle ({exc})") from exc


#: Central directory extra field types a member may carry: zip64 only.
ALLOWED_EXTRA_FIELDS: Final[frozenset[int]] = frozenset({0x0001})


def _extra_field_types(extra: bytes) -> list[int]:
    kinds = []
    pos = 0
    while pos < len(extra):
        if pos + 4 > len(extra):
            raise PtCheckError("a central directory extra field is truncated")
        kind, size = struct.unpack("<HH", extra[pos:pos + 4])
        pos += 4 + size
        if pos > len(extra):
            raise PtCheckError("a central directory extra field is truncated")
        kinds.append(kind)
    return kinds


@dataclass(frozen=True)
class ZipfileView:
    """The archive as Python's zipfile reads it, in central directory order."""

    start_dir: int
    infos: list[zipfile.ZipInfo]
    contents: list[bytes]


def read_with_zipfile(data: bytes) -> ZipfileView:
    """Every member and its bytes (CRC checked) as zipfile reads them; any
    error zipfile raises becomes a refusal."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            contents = [archive.read(info) for info in infos]
            return ZipfileView(start_dir=archive.start_dir, infos=infos, contents=contents)
    except Exception as exc:  # BadZipFile, RuntimeError, UnicodeDecodeError, ValueError, NotImplementedError, ...
        raise PtCheckError(f"zipfile cannot read the archive ({type(exc).__name__}: {exc})") from exc


def check_zip_layer(data: bytes) -> None:
    """The zip layer: refuse `data` unless zipfile reads it as a ``torch.save``
    archive in the layout described above, with an allowed ``data.pkl``."""
    if not data.startswith(LOCAL_HEADER_SIG):
        raise PtCheckError("not a zip archive: it does not start with a local file header")
    directory = read_end_records(data)
    view = read_with_zipfile(data)
    if view.start_dir != directory.offset:
        raise PtCheckError(
            f"zipfile reads the central directory at byte {view.start_dir}, "
            f"the end records put it at byte {directory.offset}"
        )
    if len(view.infos) != directory.entries:
        raise PtCheckError(
            f"the central directory holds {len(view.infos)} entries, the end records say {directory.entries}"
        )
    if not view.infos or view.infos[0].header_offset != 0:
        raise PtCheckError("the central directory's first member does not start at byte 0")
    for info in view.infos:
        if info.filename != info.orig_filename:
            raise PtCheckError(f"zipfile reads the member named {info.orig_filename!r} as {info.filename!r}")
        others = sorted(f"0x{kind:04x}" for kind in _extra_field_types(info.extra) if kind not in ALLOWED_EXTRA_FIELDS)
        if others:
            raise PtCheckError(f"member {info.filename!r} has central directory extra fields {others}; only zip64 (0x0001) is allowed")
    names = [info.filename for info in view.infos]
    if len(set(names)) != len(names):
        raise PtCheckError("zip archive has duplicate member names")
    prefixes = {name.split("/", 1)[0] for name in names}
    if len(prefixes) != 1:
        raise PtCheckError(f"zip archive has {len(prefixes)} top-level directories, expected 1")
    (prefix,) = prefixes
    for name in names:
        rest = name[len(prefix) + 1:] if name.startswith(prefix + "/") else ""
        if MEMBER_RE.fullmatch(rest) is None:
            raise PtCheckError(f"zip archive has an unexpected member {name!r}")
    pickle_name = f"{prefix}/data.pkl"
    if pickle_name not in names:
        raise PtCheckError(f"zip archive has no {pickle_name!r}")
    check_pickle(view.contents[names.index(pickle_name)])


def check_torch_layer(path: Path) -> None:
    """The torch layer: refuse `path` unless torch's own zip reader reads the
    same members and bytes as zipfile, its ``data.pkl`` passes
    :func:`check_pickle`, and ``torch.load(path, weights_only=True)`` works."""
    try:
        import torch
    except ImportError as exc:
        raise PtCheckError("torch is not importable, so its own zip reader cannot check the file") from exc
    try:
        with path.open("rb") as handle:
            takes_zip_path = torch.serialization._is_zipfile(handle)
    except Exception as exc:
        raise PtCheckError(f"torch cannot tell whether the file is a zip archive ({type(exc).__name__}: {exc})") from exc
    if not takes_zip_path:
        raise PtCheckError("torch.load would not read the file as a zip archive (it would unpickle it from byte 0)")
    try:
        reader = torch._C.PyTorchFileReader(str(path))
        records = list(reader.get_all_records())
        torch_contents = [bytes(reader.get_record(name)) for name in records]
    except Exception as exc:  # RuntimeError from miniz, UnicodeDecodeError on names, ...
        raise PtCheckError(f"torch's zip reader cannot read the archive ({type(exc).__name__}: {exc})") from exc
    if len(set(records)) != len(records):
        raise PtCheckError("torch's zip reader lists duplicate records")
    view = read_with_zipfile(path.read_bytes())
    zip_names = [info.filename for info in view.infos]
    prefix = zip_names[0].split("/", 1)[0] if zip_names else ""
    torch_names = [f"{prefix}/{name}" for name in records]
    if torch_names != zip_names:
        mismatch = next(
            (f"{t!r} where zipfile reads {z!r}" for t, z in zip(torch_names, zip_names) if t != z),
            f"{len(torch_names)} records where zipfile reads {len(zip_names)} members",
        )
        raise PtCheckError(f"torch's zip reader and zipfile disagree on the members: torch reads {mismatch}")
    for name, torch_bytes, zip_bytes in zip(records, torch_contents, view.contents):
        if torch_bytes != zip_bytes:
            raise PtCheckError(f"torch's zip reader and zipfile read different bytes for {name!r}")
    if "data.pkl" not in records:
        raise PtCheckError("torch's zip reader finds no data.pkl record")
    check_pickle(torch_contents[records.index("data.pkl")])
    try:
        torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise PtCheckError(f"torch.load(weights_only=True) fails ({type(exc).__name__}: {exc})") from exc


def check_pt(path: Path) -> None:
    """Refuse `path` unless both layers pass."""
    check_zip_layer(path.read_bytes())
    check_torch_layer(path)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: check_release_pt.py PT_PATH", file=sys.stderr)
        return 2
    path = Path(args[0])
    try:
        check_pt(path)
    except OSError as exc:
        print(f"check_release_pt: cannot read {path.name}: {exc}", file=sys.stderr)
        return 1
    except PtCheckError as exc:
        print(f"check_release_pt: refused {path.name}: {exc}", file=sys.stderr)
        return 1
    print(f"check_release_pt: ok {path.name}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
