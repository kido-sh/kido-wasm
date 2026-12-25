#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

IMAGE_DIR="${HOME}/.kido/images/darwin/latest"
OUT_DIR="${REPO_ROOT}/demo-assets"
MEMORY_MIB=512
CHUNK_SIZE=262144
COMPRESSION="deflate"
BOOT_ARGS="serial=3 rd=disk0s2 kido_rtc_delay=0 kido_ip=10.0.2.15 kido_mask=255.255.255.0 kido_gw=10.0.2.2 kido_dns=10.0.2.3"
ENABLE_GPU=0
GPU_SHM_MIB=64
SNAPSHOT_WAIT="# "
INPUT_WAIT=""
INPUT_SEND=""
CLEAN_HISTORY=1
WISP_URL=""
GUEST_NAME="Darwin 25.5.0"
METAL3D_DEMO=0
SMP_CPUS=0
COLD_AUTO_COMMAND=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image-dir) IMAGE_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --memory) MEMORY_MIB="$2"; shift 2 ;;
    --chunk-size) CHUNK_SIZE="$2"; shift 2 ;;
    --compression) COMPRESSION="$2"; shift 2 ;;
    --boot-args) BOOT_ARGS="$2"; shift 2 ;;
    --gpu) ENABLE_GPU=1; shift ;;
    --gpu-shm-mib) GPU_SHM_MIB="$2"; shift 2 ;;
    --metal3d) METAL3D_DEMO=1; shift ;;
    --smp-cpus) SMP_CPUS="$2"; shift 2 ;;
    --cold-auto-command) COLD_AUTO_COMMAND="$2"; shift 2 ;;
    --snapshot-wait) SNAPSHOT_WAIT="$2"; shift 2 ;;
    --input-wait) INPUT_WAIT="$2"; shift 2 ;;
    --input-send) INPUT_SEND="$2"; shift 2 ;;
    --clean-history) CLEAN_HISTORY=1; shift ;;
    --no-clean-history) CLEAN_HISTORY=0; shift ;;
    --wisp-url) WISP_URL="$2"; shift 2 ;;
    --guest-name) GUEST_NAME="$2"; shift 2 ;;
    -h|--help)
      echo "usage: $0 [--image-dir PATH] [--out-dir PATH] [--memory MIB] [--chunk-size BYTES] [--compression deflate|lz4] [--boot-args STR] [--gpu] [--gpu-shm-mib MIB] [--metal3d] [--smp-cpus 0|2..16] [--cold-auto-command STR] [--input-wait STR] [--input-send STR] [--clean-history|--no-clean-history] [--snapshot-wait STR] [--wisp-url URL]"
      exit 0
      ;;
    *)
      echo "unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if ! [[ "${SMP_CPUS}" =~ ^[0-9]+$ ]] || { [[ "${SMP_CPUS}" -ne 0 ]] && { [[ "${SMP_CPUS}" -lt 2 ]] || [[ "${SMP_CPUS}" -gt 16 ]]; }; }; then
  echo "invalid --smp-cpus '${SMP_CPUS}' (expected 0 or 2..=16)" >&2
  exit 2
fi

for req in kernel initrd.cpio disk.img; do
  if [[ ! -r "${IMAGE_DIR}/${req}" ]]; then
    echo "missing readable image file: ${IMAGE_DIR}/${req}" >&2
    exit 1
  fi
done

mkdir -p "${OUT_DIR}"

echo "[build-demo-assets] building release kido-wasm-run..."
cargo build --manifest-path "${REPO_ROOT}/Cargo.toml" --release -p kido-wasm-cli
CLI="${REPO_ROOT}/target/release/kido-wasm-run"

echo "[build-demo-assets] packing sparse disk chunks -> ${OUT_DIR}..."
"${CLI}" \
  --pack-disk "${OUT_DIR}" \
  --disk "${IMAGE_DIR}/disk.img" \
  --chunk-size "${CHUNK_SIZE}" \
  --chunk-compression "${COMPRESSION}"

echo "[build-demo-assets] capturing warm snapshot -> ${OUT_DIR}/snapshot.kwsn..."
GPU_ARGS=()
if [[ "${ENABLE_GPU}" -eq 1 ]]; then
  GPU_ARGS=(--gpu --gpu-shm-mib "${GPU_SHM_MIB}")
fi
INPUT_ARGS=()
SNAPSHOT_WAIT_ARGS=(--snapshot-wait "${SNAPSHOT_WAIT}")
if [[ -n "${INPUT_WAIT}" ]]; then
  INPUT_ARGS+=(--input-wait "${INPUT_WAIT}")
fi
if [[ -n "${INPUT_SEND}" ]]; then
  EFFECTIVE_INPUT_SEND="${INPUT_SEND}"
  if [[ "${CLEAN_HISTORY}" -eq 1 ]]; then
    # Replace the setup shell with a fresh /bin/sh after --input-send so
    # internal setup commands never leak into the frozen shell's history.
    CLEAN_CMD="${INPUT_SEND}"
    while [[ "${CLEAN_CMD}" == *'\r' || "${CLEAN_CMD}" == *'\n' || "${CLEAN_CMD}" == *$'\r' || "${CLEAN_CMD}" == *$'\n' ]]; do
      CLEAN_CMD="${CLEAN_CMD%\\r}"
      CLEAN_CMD="${CLEAN_CMD%\\n}"
      CLEAN_CMD="${CLEAN_CMD%$'\r'}"
      CLEAN_CMD="${CLEAN_CMD%$'\n'}"
    done
    CLEAN_CMD="${CLEAN_CMD%;}"
    EFFECTIVE_INPUT_SEND="${CLEAN_CMD} ; unset HISTFILE SHLVL; SAVEHIST=0; rm -f /var/root/.sh_history /var/root/.zsh_history /.sh_history /.zsh_history; exec /bin/sh\r"
    if [[ "${SNAPSHOT_WAIT}" != "# " ]]; then
      SNAPSHOT_WAIT_ARGS+=(--snapshot-wait "# ")
    fi
  fi
  INPUT_ARGS+=(--input-send "${EFFECTIVE_INPUT_SEND}")
fi
"${CLI}" \
  --kernel "${IMAGE_DIR}/kernel" \
  --initrd "${IMAGE_DIR}/initrd.cpio" \
  --disk "${IMAGE_DIR}/disk.img" \
  --memory "${MEMORY_MIB}" \
  --boot-args "${BOOT_ARGS}" \
  ${GPU_ARGS[@]+"${GPU_ARGS[@]}"} \
  ${INPUT_ARGS[@]+"${INPUT_ARGS[@]}"} \
  --max-steps 5000000000 \
  --save-snapshot "${OUT_DIR}/snapshot.kwsn" \
  "${SNAPSHOT_WAIT_ARGS[@]}" \
  --snapshot-compression "${COMPRESSION}" \
  > /dev/null

SMP_SNAP_BYTES=0
SMP_SNAP_SHA=""
if [[ "${SMP_CPUS}" -ge 2 ]]; then
  echo "[build-demo-assets] capturing ${SMP_CPUS}-vCPU SMP v2 snapshot -> ${OUT_DIR}/snapshot-smp.kwsn..."
  "${CLI}" \
    --cpus "${SMP_CPUS}" \
    --kernel "${IMAGE_DIR}/kernel" \
    --initrd "${IMAGE_DIR}/initrd.cpio" \
    --disk "${IMAGE_DIR}/disk.img" \
    --memory "${MEMORY_MIB}" \
    --boot-args "${BOOT_ARGS}" \
    ${GPU_ARGS[@]+"${GPU_ARGS[@]}"} \
    ${INPUT_ARGS[@]+"${INPUT_ARGS[@]}"} \
    --max-steps 15000000000 \
    --save-snapshot "${OUT_DIR}/snapshot-smp.kwsn" \
    "${SNAPSHOT_WAIT_ARGS[@]}" \
    --snapshot-compression "${COMPRESSION}" \
    > /dev/null
  SMP_SNAP_BYTES=$(wc -c < "${OUT_DIR}/snapshot-smp.kwsn" | tr -d ' ')
  SMP_SNAP_SHA=$(shasum -a 256 "${OUT_DIR}/snapshot-smp.kwsn" | awk '{print $1}')
else
  rm -f "${OUT_DIR}/snapshot-smp.kwsn"
fi

echo "[build-demo-assets] exporting cold-boot kernel and compressed initrd..."
cp "${IMAGE_DIR}/kernel" "${OUT_DIR}/kernel"
chmod 0644 "${OUT_DIR}/kernel"
gzip -c -6 "${IMAGE_DIR}/initrd.cpio" > "${OUT_DIR}/initrd.cpio.gz"

SNAP_BYTES=$(wc -c < "${OUT_DIR}/snapshot.kwsn" | tr -d ' ')
SNAP_SHA=$(shasum -a 256 "${OUT_DIR}/snapshot.kwsn" | awk '{print $1}')
KERN_BYTES=$(wc -c < "${OUT_DIR}/kernel" | tr -d ' ')
INITRD_GZ_BYTES=$(wc -c < "${OUT_DIR}/initrd.cpio.gz" | tr -d ' ')
INITRD_RAW_BYTES=$(wc -c < "${IMAGE_DIR}/initrd.cpio" | tr -d ' ')

python3 - "${OUT_DIR}" "${MEMORY_MIB}" "${COMPRESSION}" "${BOOT_ARGS}" "${SNAP_BYTES}" "${SNAP_SHA}" "${SMP_CPUS}" "${SMP_SNAP_BYTES}" "${SMP_SNAP_SHA}" "${KERN_BYTES}" "${INITRD_GZ_BYTES}" "${INITRD_RAW_BYTES}" "${WISP_URL}" "${METAL3D_DEMO}" "${COLD_AUTO_COMMAND}" "${GUEST_NAME}" <<'PY'
import json, os, sys
(
    out_dir,
    mem_mib,
    comp,
    boot_args,
    snap_b,
    snap_sha,
    smp_cpus,
    smp_snap_b,
    smp_snap_sha,
    kern_b,
    initrd_gz_b,
    initrd_raw_b,
    wisp_url,
    metal3d_demo,
    cold_auto_cmd,
    guest_name,
) = sys.argv[1:]
with open(os.path.join(out_dir, "disk.manifest.json"), "r", encoding="utf-8") as f:
    disk = json.load(f)
cold_boot = {
    "kernelPath": "kernel",
    "kernelBytes": int(kern_b),
    "initrdPath": "initrd.cpio.gz",
    "initrdBytes": int(initrd_gz_b),
    "initrdUncompressedBytes": int(initrd_raw_b),
    "initrdGzip": True,
    "bootArgs": boot_args,
    "ramMib": int(mem_mib),
}
if cold_auto_cmd:
    cold_boot["autoCommand"] = cold_auto_cmd
manifest = {
    "version": 1,
    "guest": {
        "name": guest_name,
        "arch": "arm64",
        "ramMib": int(mem_mib),
    },
    "snapshot": {
        "path": "snapshot.kwsn",
        "bytes": int(snap_b),
        "compression": comp,
        "prompt": "# ",
        "sha256": snap_sha,
    },
    "coldBoot": cold_boot,
    "disk": {
        "manifestPath": "disk.manifest.json",
        "totalBytes": disk["totalBytes"],
        "chunkSize": disk["chunkSize"],
        "totalChunks": disk["totalChunks"],
        "presentCount": disk["presentCount"],
        "packedBytes": disk["packedBytes"],
        "compression": disk["compression"],
    },
}
if int(smp_cpus) >= 2 and int(smp_snap_b) > 0:
    manifest["smpSnapshot"] = {
        "path": "snapshot-smp.kwsn",
        "bytes": int(smp_snap_b),
        "cpus": int(smp_cpus),
        "compression": comp,
        "prompt": "# ",
        "sha256": smp_snap_sha,
    }
if wisp_url:
    manifest["wispUrl"] = wisp_url
if metal3d_demo == "1":
    manifest["demos"] = {"metal3d": True}
with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)
    f.write("\n")
PY

echo "[build-demo-assets] done -> ${OUT_DIR}/manifest.json"
OUT_FILES=("${OUT_DIR}/manifest.json" "${OUT_DIR}/snapshot.kwsn" "${OUT_DIR}/kernel" "${OUT_DIR}/initrd.cpio.gz" "${OUT_DIR}/disk.manifest.json")
if [[ "${SMP_CPUS}" -ge 2 ]]; then
  OUT_FILES+=("${OUT_DIR}/snapshot-smp.kwsn")
fi
ls -lh "${OUT_FILES[@]}"
