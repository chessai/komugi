"""KOM-1223 unit 2a-i: the validator mutant must turn the differential red.

Run (not collected by pytest -- no ``test_`` prefix), from the repo root:

    python tests/engine/kom1223_validator_mutant.py

Copies src/ to a temporary directory, applies ONE mutant to the copy's
``validate_single_move`` (the betrayal selector's qualifying_mask check is
skipped), builds the extensions IN THE COPY, and runs
tests/engine/test_kom1223_decode_direct.py with PYTHONPATH at the copy.
Exits 0 printing ``validator mutant killed`` only if pytest exits 1 with a
``FAILED tests/engine/test_kom1223_decode_direct.py::`` line; any other
outcome (the mutant survives, the build fails, the find-text is not unique,
the run imports the wrong tree) exits non-zero.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST = "tests/engine/test_kom1223_decode_direct.py"
TARGET = Path("komugi/engine/cymovegen.pyx")
FIND = (
    "    if (sel & ~_qualifying_tier_mask(b, sr, sf, color, drop_ti)) != 0:\n"
    "        return False\n"
)
REPLACE = (
    "    if False:  # MUTANT: qualifying_mask check skipped\n"
    "        return False\n"
)


def _fail(msg: str) -> int:
    print(f"validator mutant NOT killed: {msg}")
    return 1


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="decode_direct_mutant_"))
    try:
        src = tmp / "src"
        shutil.copytree(ROOT / "src", src,
                        ignore=shutil.ignore_patterns("__pycache__"))
        pyx = src / TARGET
        text = pyx.read_text()
        if text.count(FIND) != 1:
            return _fail(f"find-text occurs {text.count(FIND)} times, expected 1")
        pyx.write_text(text.replace(FIND, REPLACE))
        # Force the mutated module to be regenerated and recompiled.
        for stale in pyx.parent.glob("cymovegen*"):
            if stale.suffix in (".c", ".so"):
                stale.unlink()

        build = subprocess.run(
            [sys.executable, str(src / "komugi/build_ext.py"), "build_ext",
             "--inplace", "--build-temp", str(tmp / "build-temp")],
            cwd=tmp, capture_output=True, text=True,
        )
        if build.returncode != 0:
            print(build.stdout[-4000:], build.stderr[-4000:])
            return _fail(f"build in the copy exited {build.returncode}")

        env = dict(os.environ, PYTHONPATH=str(src), KOMUGI_GATE_SANDBOX="1")
        where = subprocess.run(
            [sys.executable, "-B", "-c",
             "import komugi.engine.cymovegen as m; print(m.__file__)"],
            cwd=ROOT, env=env, capture_output=True, text=True,
        )
        if not where.stdout.strip().startswith(str(src)):
            return _fail(f"run imports {where.stdout.strip()!r}, not the copy")

        run = subprocess.run(
            [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider",
             "-m", "not sandbox_unsafe", TEST],
            cwd=ROOT, env=env, capture_output=True, text=True,
        )
        out = run.stdout + run.stderr
        print(out[-3000:])
        if run.returncode == 1 and f"FAILED {TEST}::" in out:
            print("validator mutant killed")
            return 0
        return _fail(f"pytest exited {run.returncode}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
