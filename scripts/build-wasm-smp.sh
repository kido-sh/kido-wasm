#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# 1. Stable single-threaded Wasm binary (100% compatible everywhere, no SharedArrayBuffer required)
echo "[build-wasm] building single-threaded kido_wasm_entry.wasm (stable)..."
cargo build \
  --manifest-path "${REPO_ROOT}/Cargo.toml" \
  --target wasm32-unknown-unknown \
  --release \
  -p kido-wasm-entry

cp "${REPO_ROOT}/target/wasm32-unknown-unknown/release/kido_wasm_entry.wasm" \
   "${REPO_ROOT}/web/public/kido_wasm_entry.wasm"

# 2. Nightly multi-vCPU SMP Wasm binary (SharedArrayBuffer + Wasm atomics + SIMD128 + tail-call)
# Allow up to 4 GiB (65536 x 64 KiB pages) linear memory; JS adaptively reserves 4/2/1 GiB per browser.
echo "[build-wasm] building multi-vCPU kido_wasm_entry_smp.wasm (nightly +atomics)..."
SMP_RUSTFLAGS=(
  "-C" "target-feature=+atomics,+bulk-memory,+mutable-globals,+simd128,+tail-call"
  "-C" "link-arg=--shared-memory"
  "-C" "link-arg=--import-memory"
  "-C" "link-arg=--max-memory=4294967296"
  "-C" "link-arg=--export-table"
  "-C" "link-arg=--growable-table"
  "-C" "link-arg=--export=__wasm_init_tls"
  "-C" "link-arg=--export=__tls_size"
  "-C" "link-arg=--export=__tls_align"
  "-C" "link-arg=--export=__stack_pointer"
)

RUSTFLAGS="${SMP_RUSTFLAGS[*]}" \
  cargo +nightly build \
    --manifest-path "${REPO_ROOT}/Cargo.toml" \
    -Z build-std=std,panic_abort \
    --target wasm32-unknown-unknown \
    --release \
    -p kido-wasm-entry \
    --target-dir "${REPO_ROOT}/target/wasm32-smp"

cp "${REPO_ROOT}/target/wasm32-smp/wasm32-unknown-unknown/release/kido_wasm_entry.wasm" \
   "${REPO_ROOT}/web/public/kido_wasm_entry_smp.wasm"

# 3. Nightly multi-vCPU Wasm64 SMP binary (Memory64 + SharedArrayBuffer up to 16 GiB + atomics + SIMD128 + tail-call)
echo "[build-wasm] building multi-vCPU kido_wasm_entry_smp64.wasm (nightly wasm64 +atomics)..."
SMP64_RUSTFLAGS=(
  "-C" "target-feature=+atomics,+bulk-memory,+mutable-globals,+simd128,+tail-call"
  "-C" "link-arg=--shared-memory"
  "-C" "link-arg=--import-memory"
  "-C" "link-arg=--max-memory=17179869184"
  "-C" "link-arg=--export-table"
  "-C" "link-arg=--growable-table"
  "-C" "link-arg=--export=__wasm_init_tls"
  "-C" "link-arg=--export=__tls_size"
  "-C" "link-arg=--export=__tls_align"
  "-C" "link-arg=--export=__stack_pointer"
)

RUSTFLAGS="${SMP64_RUSTFLAGS[*]}" \
  cargo +nightly build \
    --manifest-path "${REPO_ROOT}/Cargo.toml" \
    -Z build-std=std,panic_abort \
    --target wasm64-unknown-unknown \
    --release \
    -p kido-wasm-entry \
    --target-dir "${REPO_ROOT}/target/wasm64-smp"

cp "${REPO_ROOT}/target/wasm64-smp/wasm64-unknown-unknown/release/kido_wasm_entry.wasm" \
   "${REPO_ROOT}/web/public/kido_wasm_entry_smp64.wasm"

# 4. Dedicated Wasm-SIMD128 LZ4 snapshot codec module (~55 KiB, zero-atomics private scratch per codec worker)
echo "[build-wasm] building Wasm-SIMD128 kido_lz4_simd.wasm..."
RUSTFLAGS="-C target-feature=+simd128,+bulk-memory" \
  cargo build \
    --manifest-path "${REPO_ROOT}/Cargo.toml" \
    --target wasm32-unknown-unknown \
    --release \
    -p kido-lz4-simd \
    --features wasm-exports \
    --target-dir "${REPO_ROOT}/target/wasm32-simd"

cp "${REPO_ROOT}/target/wasm32-simd/wasm32-unknown-unknown/release/kido_lz4_simd.wasm" \
   "${REPO_ROOT}/web/public/kido_lz4_simd.wasm"

# 5. Standalone pure-Rust Kirito compiler Wasm binary for the off-vCPU compiler worker
echo "[build-wasm] building standalone kido_kirito_compiler.wasm (stable)..."
cargo build \
  --manifest-path "${REPO_ROOT}/Cargo.toml" \
  --target wasm32-unknown-unknown \
  --release \
  -p kido-kirito-wasm

cp "${REPO_ROOT}/target/wasm32-unknown-unknown/release/kido_kirito_wasm.wasm" \
   "${REPO_ROOT}/web/public/kido_kirito_compiler.wasm"

ls -lh \
  "${REPO_ROOT}/web/public/kido_wasm_entry.wasm" \
  "${REPO_ROOT}/web/public/kido_wasm_entry_smp.wasm" \
  "${REPO_ROOT}/web/public/kido_wasm_entry_smp64.wasm" \
  "${REPO_ROOT}/web/public/kido_lz4_simd.wasm" \
  "${REPO_ROOT}/web/public/kido_kirito_compiler.wasm"
