#!/usr/bin/env python3
"""check_release_pt.py -- check that a model release's ``.pt`` holds only
tensors and plain data.

A release ``.pt`` (``release_model.release_payload_bytes``) is a
``torch.save`` zip archive whose ``data.pkl`` is a pickle, and unpickling can
call any Python callable the pickle names. The engine never reads the
``.pt``; it is there for Python users. What protects them is loading it with
``torch.load(path, weights_only=True)`` (the default since torch 2.6). This
check is defence in depth: it reads the archive the way Python's zipfile
does, so it first refuses the layouts known to let another zip reader, such
as torch's, read different contents. It refuses the file unless:

* it starts with a zip local file header (torch.load unpickles any other
  file from byte 0), and its end records close the file: the end of central
  directory record is the last 22 bytes (no comment, no trailing data), a
  zip64 locator points at the zip64 record just before it, and the central
  directory ends where those records begin. Torch's reader uses the
  recorded directory offset as is while zipfile corrects it by any gap it
  finds, so the two read the same directory only when that gap is zero;
* the central directory holds the number of entries the end records state,
  and its first member starts at byte 0;
* its member names are unique, all under one top-level directory, and
  limited to ``data.pkl`` and the bookkeeping and tensor storage members
  ``torch.save`` writes;
* every opcode in ``data.pkl`` builds plain data (:data:`ALLOWED_OPCODES`:
  no ``INST``, ``OBJ``, ``NEWOBJ``, ``BUILD``, ``STACK_GLOBAL`` or extension
  codes);
* every ``GLOBAL`` it names is in :data:`ALLOWED_GLOBALS` (``OrderedDict``,
  the tensor rebuild function, the float32 and int64 storage types), a
  subset of what ``torch.load(..., weights_only=True)`` accepts.

Standard library only (no torch). Run by ci/release/verify-model-release.sh.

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


def check_pt(path: Path) -> None:
    """Refuse `path` unless it is a zip archive laid out as described above,
    of the expected members, whose ``data.pkl`` passes :func:`check_pickle`."""
    data = path.read_bytes()
    if not data.startswith(LOCAL_HEADER_SIG):
        raise PtCheckError("not a zip archive: it does not start with a local file header")
    directory = read_end_records(data)
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, OSError) as exc:
        raise PtCheckError(f"not a zip archive ({exc})") from exc
    with archive:
        if archive.start_dir != directory.offset:
            raise PtCheckError(
                f"zipfile reads the central directory at byte {archive.start_dir}, "
                f"the end records put it at byte {directory.offset}"
            )
        infos = archive.infolist()
        if len(infos) != directory.entries:
            raise PtCheckError(
                f"the central directory holds {len(infos)} entries, the end records say {directory.entries}"
            )
        if not infos or infos[0].header_offset != 0:
            raise PtCheckError("the central directory's first member does not start at byte 0")
        names = archive.namelist()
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
        check_pickle(archive.read(pickle_name))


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
