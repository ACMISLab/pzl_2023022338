#!/usr/bin/env bash
set -euo pipefail

folder="build-fastllm"

mkdir -p "$folder"
cd "$folder"

cmake .. "$@"

JOBS=1
if command -v nproc >/dev/null 2>&1; then
  JOBS="$(nproc)"
elif command -v getconf >/dev/null 2>&1; then
  JOBS="$(getconf _NPROCESSORS_ONLN)"
elif command -v sysctl >/dev/null 2>&1; then
  JOBS="$(sysctl -n hw.ncpu)"
fi

if cmake --build . --help 2>&1 | grep -q -- '--parallel'; then
  cmake --build . --parallel "${JOBS}"
else
  cmake --build . -- -j"${JOBS}"
fi

cd tools
if command -v python3 >/dev/null 2>&1; then
  python3 -m pip install . || true
elif command -v python >/dev/null 2>&1; then
  python -m pip install . || true
elif command -v pip >/dev/null 2>&1; then
  pip install . || true
else
  echo "[simple_install.sh] pip not found, skip python tools install." >&2
fi

