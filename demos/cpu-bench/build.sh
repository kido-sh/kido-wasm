#!/usr/bin/env bash
# Copyright (c) 2026 The kido authors
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${1:-${SCRIPT_DIR}/build}"
mkdir -p "${OUT_DIR}"

echo "[cpu-bench] compiling kido-bench.c -> arm64 Mach-O kido-bench..."
xcrun -sdk macosx clang \
  -arch arm64 \
  -mcpu=apple-a10 \
  -mmacosx-version-min=15.0 \
  -std=c11 \
  -O2 \
  -Wall -Wextra -Werror \
  -pthread \
  "${SCRIPT_DIR}/kido-bench.c" \
  -o "${OUT_DIR}/kido-bench"

chmod 0755 "${OUT_DIR}/kido-bench"
ls -lh "${OUT_DIR}/kido-bench"
