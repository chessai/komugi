#!/usr/bin/env bash
# komugi CI baseline (KOM-024).
#
# Run from the repo root, inside a dev shell. CI (.github/workflows/ci.yml)
# uses the CPU-only test shell:
#     nix develop .#test -c bash ci/check.sh
set -euo pipefail

# src layout: nothing is pip-installed, so the compiled extension and the
# package itself are found through PYTHONPATH. Absolute, because the
# spawn-based tests hand their environment to fresh interpreters.
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"

echo "==> cython build (in place)"
# --build-temp keeps the object-file scratch inside src/ (ignored there)
# instead of dropping an untracked build/ at the repo root.
python src/komugi/build_ext.py build_ext --inplace --build-temp src/build

echo "==> mypy (strict; config in pyproject.toml)"
mypy

# KOM-236: the gate sandbox sets KOMUGI_GATE_SANDBOX=1 to say it is running
# inside the sandbox -- single-threaded BLAS, no room for spawned
# subprocesses or for whole played games. The tests that cannot pass there carry the
# sandbox_unsafe marker (registered in pyproject.toml) and are deselected only
# in that case. KOMUGI_SKIP_TIMING=1 likewise deselects the timing_sensitive
# tests, which compare the wall time of two runs sharing the machine (CI sets
# it). With neither variable set the invocation below is unchanged.
deselect=()
if [[ "${KOMUGI_GATE_SANDBOX:-}" == "1" ]]; then
  deselect+=("not sandbox_unsafe")
fi
if [[ "${KOMUGI_SKIP_TIMING:-}" == "1" ]]; then
  deselect+=("not timing_sensitive")
fi
if [[ ${#deselect[@]} -gt 0 ]]; then
  expr="${deselect[0]}"
  for term in "${deselect[@]:1}"; do
    expr+=" and $term"
  done
  echo "==> pytest (deselecting: $expr)"
  python -m pytest -q -m "$expr"
else
  echo "==> pytest"
  python -m pytest -q
fi

echo "==> stubtest: hand-written stubs vs. the compiled modules"
# MYPYPATH=src so stubtest finds the .pyi files that sit next to their .pyx;
# the allowlist covers Cython's generated module attributes, and
# --ignore-unused-allowlist keeps entries for artifacts a given .pyx happens
# not to emit from failing the run.
MYPYPATH=src python -m mypy.stubtest \
  komugi._probe \
  komugi.engine.cyboard \
  komugi.engine.cymovegen \
  komugi.engine.cyengine \
  komugi.engine.cyobservation \
  --allowlist ci/stubtest_allowlist.txt \
  --ignore-unused-allowlist

echo "==> all checks passed"
