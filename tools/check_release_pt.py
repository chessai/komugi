#!/usr/bin/env python3
"""check_release_pt.py -- check that a model release's ``.pt`` holds only
tensors and plain data.

A release ``.pt`` (``release_model.release_payload_bytes``) is a
``torch.save`` zip archive whose ``data.pkl`` is a pickle, and unpickling can
call any Python callable the pickle names. The engine never reads the
``.pt``; it is there for Python users. This refuses the file unless:

* it is a zip archive whose member names are unique, all under one top-level
  directory, and limited to ``data.pkl`` and the bookkeeping and tensor
  storage members ``torch.save`` writes;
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

import pickletools
import re
import sys
import zipfile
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


class PtCheckError(Exception):
    """The file is not a weights-only release ``.pt``."""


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
    """Refuse `path` unless it is a zip archive of the expected members whose
    ``data.pkl`` passes :func:`check_pickle`."""
    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise PtCheckError(f"not a zip archive ({exc})") from exc
    with archive:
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
    except PtCheckError as exc:
        print(f"check_release_pt: refused {path.name}: {exc}", file=sys.stderr)
        return 1
    print(f"check_release_pt: ok {path.name}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
