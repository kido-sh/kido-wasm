#!/usr/bin/env bash
# Stage an ultra-trimmed Elixir + EMLX arm64 Darwin rootfs overlay, pack sparse
# disk chunks, and bake a warm snapshot that boots straight into live iex(1)>.
#
# Usage:
#   scripts/build-emlx-assets.sh \
#     --base-image-dir /tmp/emlx-wasm-build/image-base \
#     --accelerate-dir /path/to/arm64/Accelerate.framework \
#     --emlx-build-dir /path/to/emlx/_build/dev/lib \
#     --elixir-dir /path/to/elixir \
#     --metallib /path/to/mlx-play-demo.metallib \
#     --out-dir /tmp/emlx-wasm-build/assets
#
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

OTP_VERSION="29.1.3"
OTP_URL="https://github.com/cocoa-xu/otp-build/releases/download/v${OTP_VERSION}/otp-arm64-apple-darwin.tar.gz"
OTP_SHA_URL="${OTP_URL}.sha256"

BASE_IMAGE_DIR=""
STAGED_IMAGE_DIR=""
ACCELERATE_DIR=""
EMLX_BUILD_DIR=""
ELIXIR_DIR=""
METALLIB_PATH=""
WORK_DIR="${TMPDIR:-/tmp}/emlx-wasm-build"
OUT_DIR=""
RAM_MIB="512"
DISK_PARTITION_OFFSET=""
DISK_PARTITION_INDEX="2"
COMPRESSION="deflate"
SMP_CPUS="0"
GUEST_NAME="Darwin 25.5.0 (Elixir 1.20.5 + EMLX)"
WISP_URL="wss://wisp.play.kido.sh/"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-image-dir) BASE_IMAGE_DIR="$2"; shift 2 ;;
    --staged-image-dir) STAGED_IMAGE_DIR="$2"; shift 2 ;;
    --accelerate-dir) ACCELERATE_DIR="$2"; shift 2 ;;
    --emlx-build-dir) EMLX_BUILD_DIR="$2"; shift 2 ;;
    --elixir-dir) ELIXIR_DIR="$2"; shift 2 ;;
    --metallib) METALLIB_PATH="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --ram-mib) RAM_MIB="$2"; shift 2 ;;
    --partition-offset) DISK_PARTITION_OFFSET="$2"; shift 2 ;;
    --partition-index) DISK_PARTITION_INDEX="$2"; shift 2 ;;
    --compression) COMPRESSION="$2"; shift 2 ;;
    --smp-cpus) SMP_CPUS="$2"; shift 2 ;;
    --guest-name) GUEST_NAME="$2"; shift 2 ;;
    --wisp-url) WISP_URL="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

WORK_DIR="${WORK_DIR%/}"
if [[ -z "$OUT_DIR" ]]; then
  OUT_DIR="$WORK_DIR/assets"
fi

probe_gpt_partition_offset() {
  local disk_path="$1"
  local part_idx="$2"
  python3 - "$disk_path" "$part_idx" <<'PY'
import struct, sys

disk_path = sys.argv[1]
part_idx = int(sys.argv[2])
if part_idx < 1:
    sys.exit("partition index must be >= 1")

with open(disk_path, "rb") as f:
    f.seek(512)
    hdr = f.read(92)
    if len(hdr) < 92 or hdr[:8] != b"EFI PART":
        sys.exit(f"missing GPT header in {disk_path}")
    part_lba, num_parts, entry_sz = struct.unpack_from("<QII", hdr, 72)
    if entry_sz < 128 or part_idx > num_parts:
        sys.exit(f"GPT partition {part_idx} out of range (num_parts={num_parts})")
    f.seek(part_lba * 512 + (part_idx - 1) * entry_sz)
    ent = f.read(entry_sz)
    type_guid, _, start_lba, _ = struct.unpack_from("<16s16sQQ", ent, 0)
    if type_guid == b"\x00" * 16 or start_lba == 0:
        sys.exit(f"GPT partition {part_idx} is empty in {disk_path}")
    print(start_lba * 512)
PY
}

if ! [[ "${SMP_CPUS}" =~ ^[0-9]+$ ]] || { [[ "${SMP_CPUS}" -ne 0 ]] && { [[ "${SMP_CPUS}" -lt 2 ]] || [[ "${SMP_CPUS}" -gt 16 ]]; }; }; then
  echo "Invalid --smp-cpus '${SMP_CPUS}' (expected 0 or 2..=16)" >&2
  exit 2
fi

if [[ -n "$STAGED_IMAGE_DIR" ]]; then
  for req in kernel initrd.cpio disk.img; do
    if [[ ! -r "$STAGED_IMAGE_DIR/$req" ]]; then
      echo "Missing readable staged image file: $STAGED_IMAGE_DIR/$req" >&2
      exit 2
    fi
  done
  IMAGE_DIR="$STAGED_IMAGE_DIR"
  mkdir -p "$OUT_DIR"
else
  for req in BASE_IMAGE_DIR ACCELERATE_DIR EMLX_BUILD_DIR ELIXIR_DIR METALLIB_PATH; do
    if [[ -z "${!req}" ]]; then
      echo "Missing required flag for $req" >&2
      exit 2
    fi
  done
  IMAGE_DIR="$WORK_DIR/test-image"
  mkdir -p "$WORK_DIR/downloads" "$WORK_DIR/runtime" "$WORK_DIR/test-image" "$OUT_DIR"
fi

if [[ -z "$STAGED_IMAGE_DIR" ]]; then
# 1. Fetch and verify relocatable arm64 OTP release from cocoa-xu/otp-build
OTP_TAR="$WORK_DIR/downloads/otp-arm64-apple-darwin.tar.gz"
OTP_SHA="$WORK_DIR/downloads/otp-arm64-apple-darwin.tar.gz.sha256"
if [[ ! -f "$OTP_TAR" ]]; then
  curl -fsSL "$OTP_URL" -o "$OTP_TAR"
fi
if [[ ! -f "$OTP_SHA" ]]; then
  curl -fsSL "$OTP_SHA_URL" -o "$OTP_SHA"
fi
(cd "$WORK_DIR/downloads" && shasum -a 256 -c "$(basename "$OTP_SHA")")

# 2. Extract and trim OTP strictly to apps needed by iex + Nx + EMLX
rm -rf "$WORK_DIR/otp-full" "$WORK_DIR/runtime"
mkdir -p "$WORK_DIR/otp-full" "$WORK_DIR/runtime/erlang/lib" "$WORK_DIR/runtime/elixir/lib" "$WORK_DIR/runtime/deps"
tar -xzf "$OTP_TAR" -C "$WORK_DIR/otp-full"

ERTS_DIR="$(find "$WORK_DIR/otp-full" -maxdepth 1 -type d -name 'erts-*' | head -n 1)"
ERTS_NAME="$(basename "$ERTS_DIR")"
cp -R "$WORK_DIR/otp-full/bin" "$WORK_DIR/runtime/erlang/bin"
cp -R "$WORK_DIR/otp-full/releases" "$WORK_DIR/runtime/erlang/releases"
mkdir -p "$WORK_DIR/runtime/erlang/$ERTS_NAME/bin"
for b in beam.smp erlexec erl_child_setup inet_gethost; do
  if [[ -f "$ERTS_DIR/bin/$b" ]]; then
    cp "$ERTS_DIR/bin/$b" "$WORK_DIR/runtime/erlang/$ERTS_NAME/bin/"
  fi
done
for app in erts kernel stdlib compiler crypto; do
  SRC_APP="$(find "$WORK_DIR/otp-full/lib" -maxdepth 1 -type d -name "${app}-*" | head -n 1)"
  cp -R "$SRC_APP" "$WORK_DIR/runtime/erlang/lib/"
done
rm -f "$WORK_DIR/runtime/erlang/lib"/crypto-*/priv/lib/otp_test_engine.so

# 3. Trim Elixir to elixir + iex + logger
mkdir -p "$WORK_DIR/runtime/elixir/bin"
cp "$ELIXIR_DIR/bin/elixir" "$ELIXIR_DIR/bin/iex" "$ELIXIR_DIR/bin/elixirc" "$WORK_DIR/runtime/elixir/bin/"
for app in elixir iex logger; do
  cp -R "$ELIXIR_DIR/lib/$app" "$WORK_DIR/runtime/elixir/lib/"
done

# 4. Stage Nx + EMLX + PlayDemo beams and subset mlx.metallib
for dep in nx complex telemetry fine emlx; do
  mkdir -p "$WORK_DIR/runtime/deps/$dep"
  cp -R "$EMLX_BUILD_DIR/$dep/ebin" "$WORK_DIR/runtime/deps/$dep/"
done
if [[ -d "$EMLX_BUILD_DIR/../consolidated" ]]; then
  cp -R "$EMLX_BUILD_DIR/../consolidated" "$WORK_DIR/runtime/deps/emlx/consolidated"
fi
mkdir -p "$WORK_DIR/runtime/deps/emlx/priv/mlx/lib"
cp "$EMLX_BUILD_DIR/emlx/priv/libemlx.so" "$WORK_DIR/runtime/deps/emlx/priv/"
cp "$EMLX_BUILD_DIR/emlx/priv/mlx/lib/libmlx.dylib" "$WORK_DIR/runtime/deps/emlx/priv/mlx/lib/"
cp "$METALLIB_PATH" "$WORK_DIR/runtime/deps/emlx/priv/mlx/lib/mlx.metallib"

# Strip unused runtime apps from emlx.app so inets/ssl/public_key are not required
python3 - "$WORK_DIR/runtime/deps/emlx/ebin/emlx.app" <<'PY'
import re, sys
p = sys.argv[1]
s = open(p).read()
s = re.sub(r"\{applications,\[[^\]]+\]\}", "{applications,[kernel,stdlib,elixir,logger,crypto,nx,telemetry]}", s)
open(p, "w").write(s)
PY

# Train compact MicroGPT f16 weights if missing, then compile PlayDemo
mkdir -p "$WORK_DIR/runtime/deps/play_demo/ebin" "$WORK_DIR/runtime/deps/play_demo/priv"
export ERL_ROOTDIR="$WORK_DIR/runtime/erlang"
export PATH="$WORK_DIR/runtime/elixir/bin:$WORK_DIR/runtime/erlang/bin:$PATH"
if [[ ! -f "$WORK_DIR/runtime/deps/play_demo/priv/microgpt.bin" ]]; then
  elixir \
    -pa "$WORK_DIR/runtime/deps/nx/ebin" \
    -pa "$WORK_DIR/runtime/deps/complex/ebin" \
    -pa "$WORK_DIR/runtime/deps/telemetry/ebin" \
    -pa "$WORK_DIR/runtime/deps/fine/ebin" \
    -pa "$WORK_DIR/runtime/deps/emlx/ebin" \
    -pa "$WORK_DIR/runtime/deps/emlx/consolidated" \
    "$REPO_ROOT/demos/emlx-play/train_microgpt.exs" \
    "$WORK_DIR/runtime/deps/play_demo/priv/microgpt.bin"
fi
elixirc -o "$WORK_DIR/runtime/deps/play_demo/ebin" \
  -pa "$WORK_DIR/runtime/deps/nx/ebin" \
  -pa "$WORK_DIR/runtime/deps/complex/ebin" \
  -pa "$WORK_DIR/runtime/deps/telemetry/ebin" \
  -pa "$WORK_DIR/runtime/deps/fine/ebin" \
  -pa "$WORK_DIR/runtime/deps/emlx/ebin" \
  -pa "$WORK_DIR/runtime/deps/emlx/consolidated" \
  "$REPO_ROOT/demos/emlx-play/play_demo.ex"

# Strip debug chunks from all BEAM files
chmod -R u+w "$WORK_DIR/runtime"
erl -noshell -eval "
  Beams = filelib:wildcard(\"$WORK_DIR/runtime/**/*.beam\"),
  {ok, _} = beam_lib:strip_files(Beams),
  halt(0).
"

# 5. Copy base Darwin image and inject Accelerate.framework + /usr/local/emlx
cp "$BASE_IMAGE_DIR/kernel" "$WORK_DIR/test-image/kernel"
cp "$BASE_IMAGE_DIR/initrd.cpio" "$WORK_DIR/test-image/initrd.cpio"
cp "$BASE_IMAGE_DIR/disk.img" "$WORK_DIR/test-image/disk.img"

if [[ -z "$DISK_PARTITION_OFFSET" ]]; then
  DISK_PARTITION_OFFSET="$(probe_gpt_partition_offset "$WORK_DIR/test-image/disk.img" "$DISK_PARTITION_INDEX")"
fi

docker run --rm --privileged \
  -v "$WORK_DIR:/work" \
  -v "$ACCELERATE_DIR:/accel:ro" \
  alpine:latest sh -eu -c "
    mkdir -p /mnt/root
    mount -o loop,offset=${DISK_PARTITION_OFFSET} /work/test-image/disk.img /mnt/root
    trap 'umount /mnt/root' EXIT
    rm -rf /mnt/root/System/Library/Frameworks/Accelerate.framework
    cp -a /accel /mnt/root/System/Library/Frameworks/Accelerate.framework
    rm -rf /mnt/root/usr/local/emlx
    mkdir -p /mnt/root/usr/local/bin /mnt/root/var/root
    cp -a /work/runtime /mnt/root/usr/local/emlx
    ln -sf /usr/local/emlx/elixir/bin/elixir /mnt/root/usr/local/bin/elixir
    ln -sf /usr/local/emlx/elixir/bin/iex /mnt/root/usr/local/bin/iex
    cat > /mnt/root/usr/local/bin/erl <<'EOF'
#!/bin/sh
export ERL_ROOTDIR=/usr/local/emlx/erlang
exec /usr/local/emlx/erlang/bin/erl \"\$@\"
EOF
    chmod 0755 /mnt/root/usr/local/bin/erl
    cat > /mnt/root/usr/local/bin/emlx-iex <<'EOF'
#!/bin/sh
if [ -x /usr/local/bin/tty-utf8 ]; then
  /usr/local/bin/tty-utf8 2>/dev/null || true
else
  stty -istrip -parenb cs8 2>/dev/null || true
fi
export HOME=/var/root
export LANG=en_US.UTF-8
export LC_ALL=en_US.UTF-8
export TERM=xterm-256color
export ERL_ROOTDIR=/usr/local/emlx/erlang
export PATH=/usr/local/emlx/elixir/bin:/usr/local/emlx/erlang/bin:/usr/local/bin:/usr/bin:/bin
export MLX_DISABLE_COMPILE=1
export ERL_FLAGS=\"+SDio 1 +sbwt none +sbwtdcpu none +sbwtdio none +JMsingle true\"
cd /var/root
exec /usr/local/emlx/elixir/bin/iex \\
  -pa /usr/local/emlx/deps/nx/ebin \\
  -pa /usr/local/emlx/deps/complex/ebin \\
  -pa /usr/local/emlx/deps/telemetry/ebin \\
  -pa /usr/local/emlx/deps/fine/ebin \\
  -pa /usr/local/emlx/deps/emlx/ebin \\
  -pa /usr/local/emlx/deps/emlx/consolidated \\
  -pa /usr/local/emlx/deps/play_demo/ebin \\
  --dot-iex /var/root/.iex.exs \\
  \"\$@\"
EOF
    chmod 0755 /mnt/root/usr/local/bin/emlx-iex
    cat > /mnt/root/var/root/.iex.exs <<'EOF'
{:ok, _} = Application.ensure_all_started(:nx)
Code.ensure_loaded!(EMLX)
Code.ensure_loaded!(EMLX.Backend)
Code.ensure_loaded!(EMLX.NIF)
Code.ensure_loaded!(PlayDemo)
Code.ensure_loaded!(PlayDemo.Backend)
Nx.global_default_backend(PlayDemo.Backend)
IEx.configure(colors: [enabled: true])
PlayDemo.help()
EOF
    sync
  "
fi

# 6. Build kido-wasm-run, pack sparse chunks, and bake warm iex(1)> snapshot(s)
(cd "$REPO_ROOT" && cargo build --release -p kido-wasm-cli)
CLI="$REPO_ROOT/target/release/kido-wasm-run"

rm -rf "$OUT_DIR/chunks" "$OUT_DIR/disk.manifest.json" "$OUT_DIR/snapshot.kwsn" "$OUT_DIR/snapshot-smp.kwsn"
cp "$IMAGE_DIR/kernel" "$OUT_DIR/kernel"
chmod 0644 "$OUT_DIR/kernel"
gzip -c -9 "$IMAGE_DIR/initrd.cpio" > "$OUT_DIR/initrd.cpio.gz"

"$CLI" --pack-disk "$OUT_DIR" --disk "$IMAGE_DIR/disk.img" --chunk-size 262144 --chunk-compression "$COMPRESSION"
"$CLI" \
  --kernel "$IMAGE_DIR/kernel" \
  --initrd "$IMAGE_DIR/initrd.cpio" \
  --packed-disk "$OUT_DIR" \
  --memory "$RAM_MIB" \
  --gpu \
  --boot-args "serial=3 rd=disk0s2 kido_rtc_delay=0 kido_ip=10.0.2.15 kido_mask=255.255.255.0 kido_gw=10.0.2.2 kido_dns=10.0.2.3" \
  --max-steps 15000000000 \
  --stop-on-undef \
  --input-wait "# " \
  --input-send $'/usr/local/bin/emlx-iex\n' \
  --save-snapshot "$OUT_DIR/snapshot.kwsn" \
  --snapshot-wait "iex(1)>" \
  --snapshot-settle 8000000 \
  --snapshot-compression "$COMPRESSION"

SMP_SNAP_BYTES=0
SMP_SNAP_SHA=""
if [[ "${SMP_CPUS}" -ge 2 ]]; then
  echo "[build-emlx-assets] capturing ${SMP_CPUS}-vCPU SMP v2 iex(1)> snapshot -> ${OUT_DIR}/snapshot-smp.kwsn..."
  "$CLI" \
    --cpus "$SMP_CPUS" \
    --kernel "$IMAGE_DIR/kernel" \
    --initrd "$IMAGE_DIR/initrd.cpio" \
    --packed-disk "$OUT_DIR" \
    --memory "$RAM_MIB" \
    --gpu \
    --boot-args "serial=3 rd=disk0s2 kido_rtc_delay=0 kido_ip=10.0.2.15 kido_mask=255.255.255.0 kido_gw=10.0.2.2 kido_dns=10.0.2.3" \
    --max-steps 40000000000 \
    --stop-on-undef \
    --input-wait "# " \
    --input-send $'/usr/local/bin/emlx-iex\n' \
    --save-snapshot "$OUT_DIR/snapshot-smp.kwsn" \
    --snapshot-wait "iex(1)>" \
    --snapshot-settle 8000000 \
    --snapshot-compression "$COMPRESSION"
  SMP_SNAP_BYTES=$(wc -c < "$OUT_DIR/snapshot-smp.kwsn" | tr -d ' ')
  SMP_SNAP_SHA=$(shasum -a 256 "$OUT_DIR/snapshot-smp.kwsn" | awk '{print $1}')
fi

SNAP_BYTES=$(wc -c < "$OUT_DIR/snapshot.kwsn" | tr -d ' ')
SNAP_SHA=$(shasum -a 256 "$OUT_DIR/snapshot.kwsn" | awk '{print $1}')
KERN_BYTES=$(wc -c < "$OUT_DIR/kernel" | tr -d ' ')
INITRD_BYTES=$(wc -c < "$OUT_DIR/initrd.cpio.gz" | tr -d ' ')

python3 - "$OUT_DIR" "$RAM_MIB" "$COMPRESSION" "$SNAP_BYTES" "$SNAP_SHA" "$SMP_CPUS" "$SMP_SNAP_BYTES" "$SMP_SNAP_SHA" "$KERN_BYTES" "$INITRD_BYTES" "$GUEST_NAME" "$WISP_URL" <<'PY'
import json, os, sys
(
    out_dir,
    ram_mib,
    comp,
    snap_b,
    snap_sha,
    smp_cpus,
    smp_snap_b,
    smp_snap_sha,
    kern_b,
    initrd_b,
    guest_name,
    wisp_url,
) = sys.argv[1:]
manifest = {
    "version": 1,
    "profile": "emlx",
    "guest": {
        "name": guest_name,
        "arch": "arm64",
    },
    "snapshot": {
        "path": "snapshot.kwsn",
        "bytes": int(snap_b),
        "compression": comp,
        "ramMib": int(ram_mib),
        "prompt": "iex(1)> ",
        "sha256": snap_sha,
    },
    "coldBoot": {
        "kernelPath": "kernel",
        "kernelBytes": int(kern_b),
        "initrdPath": "initrd.cpio.gz",
        "initrdBytes": int(initrd_b),
        "initrdGzip": True,
        "ramMib": int(ram_mib),
        "bootArgs": "serial=3 rd=disk0s2 kido_rtc_delay=0 kido_ip=10.0.2.15 kido_mask=255.255.255.0 kido_gw=10.0.2.2 kido_dns=10.0.2.3",
        "autoCommand": "/usr/local/bin/emlx-iex",
    },
    "diskManifest": "disk.manifest.json",
}
if wisp_url:
    manifest["wispUrl"] = wisp_url
if int(smp_cpus) >= 2 and int(smp_snap_b) > 0:
    manifest["smpSnapshot"] = {
        "path": "snapshot-smp.kwsn",
        "bytes": int(smp_snap_b),
        "cpus": int(smp_cpus),
        "compression": comp,
        "ramMib": int(ram_mib),
        "prompt": "iex(1)> ",
        "sha256": smp_snap_sha,
    }
with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")
PY

echo "Built EMLX browser assets in $OUT_DIR"
OUT_FILES=("$OUT_DIR/snapshot.kwsn" "$OUT_DIR/kernel" "$OUT_DIR/initrd.cpio.gz" "$OUT_DIR/disk.manifest.json" "$OUT_DIR/manifest.json")
if [[ "${SMP_CPUS}" -ge 2 ]]; then
  OUT_FILES+=("$OUT_DIR/snapshot-smp.kwsn")
fi
ls -lh "${OUT_FILES[@]}"
