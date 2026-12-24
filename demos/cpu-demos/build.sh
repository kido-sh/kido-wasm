#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${1:-${SCRIPT_DIR}/build}"
mkdir -p "${OUT_DIR}"

CC="${CC:-xcrun clang}"
CFLAGS="-arch arm64 -mcpu=apple-a10 -O2 -Wall -Wextra -std=c11 -pthread"
LDFLAGS="-lm -pthread"

for name in kido-raytrace kido-mandelbrot kido-fluid kido-soft3d kido-llm-cpu; do
  echo "[cpu-demos] building ${name}..."
  ${CC} ${CFLAGS} -o "${OUT_DIR}/${name}" "${SCRIPT_DIR}/${name}.c" ${LDFLAGS}
done

ls -lh "${OUT_DIR}/kido-raytrace" "${OUT_DIR}/kido-mandelbrot" "${OUT_DIR}/kido-fluid" "${OUT_DIR}/kido-soft3d" "${OUT_DIR}/kido-llm-cpu"
