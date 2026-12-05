"""KOM-1223 unit 0 (design section 3, addendum N8): the mutation proof.

A harness whose mutation proof cannot fail is not shipped. This script
applies each of five mutants -- one float operation in the softmax, the
improved-policy floor, the observation encoder, the decode, and the
summation order of the GATHERED visited-children subset in
``_completed_q`` (the N4 risk) -- to its own temporary COPY of
``src/komugi``, runs ``test_golden.py`` against the mutated copy (by
pointing ``PYTHONPATH`` at it; the test harness itself, under ``tests/``,
is untouched), and exits non-zero unless **every** mutant turns the golden
test red.

A mutant counts as killed only if the golden test's ``pytest`` subprocess
exits with code 1 AND its combined output contains the literal string
``FAILED tests/search/golden/test_golden.py::`` -- a real assertion failure
naming this module, not merely a non-zero exit. Any other outcome (a
collection error, a usage error, no tests collected, a different exit code)
is a HARNESS error, not a kill, and also makes this script exit non-zero: a
mutant that "survived" because the harness itself broke is indistinguishable
from one that was never actually caught.

Run:
  nix develop .#test -c bash -c \
    'export PYTHONPATH=$PWD/src; python tests/search/golden/mutation_proof.py'
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC = REPO_ROOT / "src"
TEST_GOLDEN = Path(__file__).resolve().parent / "test_golden.py"


class Mutant:
    def __init__(self, name: str, rel_path: str, find: str, replace: str) -> None:
        self.name = name
        self.rel_path = rel_path
        self.find = find
        self.replace = replace


MUTANTS: tuple[Mutant, ...] = (
    Mutant(
        # KOM-1223 unit 1 relocation: every node's softmax now runs through
        # `_softmax_compact` (the old `_masked_softmax` is kept only for the
        # proof layer's one-time dense use), so the normaliser mutant moves
        # to the compact function's denominator -- the equivalent single
        # float operation in the new code.
        "masked_softmax_denominator",
        "komugi/search/gumbel.py",
        "return exp_c / total",
        "return exp_c / (total + 1e-6)",
    ),
    Mutant(
        # KOM-1223 unit 1 relocation: the root's policy target is now built
        # by `_as_policy_target_compact` (the old dense `_as_policy_target`
        # is kept but unused on this path), so the floor mutant moves there.
        "improved_policy_floor",
        "komugi/search/gumbel.py",
        (
            "    tiny = float(np.finfo(np.float32).tiny)\n"
            "    floored_c = np.maximum(improved_c, tiny)\n"
        ),
        (
            "    tiny = float(np.finfo(np.float32).tiny) * 2.0\n"
            "    floored_c = np.maximum(improved_c, tiny)\n"
        ),
    ),
    Mutant(
        # KOM-1223 unit 4 relocation: observation_from_cyboard is now a thin
        # dispatcher onto cyobservation.observation_from_cyboard_cy, so the
        # single-float plane-115 write this mutant always targeted moves to
        # the .pyx's equivalent line.
        "observation_encoder_turn_clock",
        "komugi/engine/cyobservation.pyx",
        "    obs[115, :, :] = turn_clock_num / max_turns\n",
        "    obs[115, :, :] = turn_clock_num / max_turns + 1e-6\n",
    ),
    Mutant(
        # KOM-1223 unit 2a-ii relocation: Game.play_action now calls
        # decode_cython_action_direct, not the old decode_cython_action, so
        # the from/to swap moves to the equivalent A0 route-block arithmetic
        # in _direct_candidate -- the same single divmod this mutant always
        # targeted, just on the direct decoder's route.
        "decode_cython_action_swap",
        "komugi/engine/action_encoding.py",
        "            from_idx, to_idx = divmod(action_id - A0_START, 81)\n",
        "            to_idx, from_idx = divmod(action_id - A0_START, 81)\n",
    ),
    Mutant(
        # KOM-1223 unit 1 relocation: `_completed_q`'s gathered-visited-subset
        # sum now reads the node's compact `_c` arrays; same find, renamed.
        "completed_q_gathered_sum_order",
        "komugi/search/gumbel.py",
        "        weighted = float((node.prior_c[visited] * q_c[visited]).sum())\n",
        "        weighted = float((node.prior_c[visited] * q_c[visited])[::-1].sum())\n",
    ),
)


#: The literal pytest reports on a real assertion failure IN this module --
#: never printed on a collection error, a usage error, or a run that
#: collected zero tests (N8: those are harness errors, not kills).
_FAILED_MARKER = "FAILED tests/search/golden/test_golden.py::"


def _apply_mutant(mutated_src: Path, mutant: Mutant) -> None:
    target = mutated_src / mutant.rel_path
    text = target.read_text(encoding="utf-8")
    count = text.count(mutant.find)
    if count != 1:
        raise RuntimeError(
            f"mutant {mutant.name!r}: find-text must occur exactly once in "
            f"{mutant.rel_path}, found {count}"
        )
    target.write_text(text.replace(mutant.find, mutant.replace), encoding="utf-8")


def _build_extensions(mutated_root: Path) -> subprocess.CompletedProcess[str]:
    """Build the Cython extensions inside a mutated copy, the same way
    ci/check.sh does (section 3, review F6) -- required for any mutant whose
    rel_path ends in ``.pyx``, since the golden test's PYTHONPATH points at
    this copy and a fresh copy's .so files are never present (they are
    gitignored, so shutil.copytree never copies them)."""
    with tempfile.TemporaryDirectory(prefix="kom1223_mutant_build_") as build_tmp:
        return subprocess.run(
            [
                sys.executable, "src/komugi/build_ext.py",
                "build_ext", "--inplace", "--build-temp", build_tmp,
            ],
            cwd=str(mutated_root),
            capture_output=True,
            text=True,
            timeout=300,
        )


def _run_golden_test(pythonpath: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = pythonpath
    env["KOMUGI_GATE_SANDBOX"] = "1"
    return subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-m", "not sandbox_unsafe", str(TEST_GOLDEN)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def main() -> int:
    failures: list[str] = []
    harness_errors: list[str] = []
    for mutant in MUTANTS:
        with tempfile.TemporaryDirectory(prefix="kom1223_mutant_") as tmp:
            mutated_root = Path(tmp) / "mutated"
            shutil.copytree(SRC, mutated_root / "src")
            _apply_mutant(mutated_root / "src", mutant)
            if mutant.rel_path.endswith(".pyx"):
                build_proc = _build_extensions(mutated_root)
                if build_proc.returncode != 0:
                    harness_errors.append(mutant.name)
                    print(
                        f"HARNESS ERROR for mutant {mutant.name!r}: building the "
                        f"mutated extension failed (exit {build_proc.returncode}):\n"
                        f"{build_proc.stdout + build_proc.stderr}"
                    )
                    continue
            proc = _run_golden_test(str(mutated_root / "src"))
        output = proc.stdout + proc.stderr
        killed = proc.returncode == 1 and _FAILED_MARKER in output
        if killed:
            print(f"mutant killed the golden test as expected: {mutant.name}")
        elif proc.returncode == 0:
            failures.append(mutant.name)
            print(f"MUTANT SURVIVED (did not redden the golden test): {mutant.name}")
        else:
            harness_errors.append(mutant.name)
            print(
                f"HARNESS ERROR for mutant {mutant.name!r}: pytest exited "
                f"{proc.returncode} without a {_FAILED_MARKER!r} line:\n{output}"
            )

    if failures or harness_errors:
        if failures:
            print(f"{len(failures)}/{len(MUTANTS)} mutant(s) survived: {failures}")
        if harness_errors:
            print(
                f"{len(harness_errors)}/{len(MUTANTS)} mutant(s) hit a harness "
                f"error rather than a real kill: {harness_errors}"
            )
        return 1
    print(f"all {len(MUTANTS)} mutants turned the golden test red")
    return 0


if __name__ == "__main__":
    sys.exit(main())
