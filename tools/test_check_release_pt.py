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
