/**
 * End-to-end parallel Wasm-SIMD128 LZ4 snapshot save & restore pipeline.
 *
 * Bridges Rust's `vm_snapshot_prepare_parallel_state` / `vm_restore_snapshot_parallel_*`
 * transactional FFI (monotonic `tx_id` tokens) with `Lz4CodecPool` and `opfs-stream.js`,
 * streaming chunks directly between GuestRam (`SharedArrayBuffer`) and OPFS
 * `FileSystemSyncAccessHandle` with zero full-snapshot gigabyte copies.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

import { toPtr } from "../wasm64-abi.js";
import {
  KLZ4_SUBHEADER_LEN,
  KWSN_COMPRESSION_LZ4_CHUNKED,
  KWSN_HEADER_LEN,
  PAGE_SIZE,
  SnapshotCorruptionError,
  crc32Bytes,
  crc32Combine,
  encodeKlz4Directory,
  encodeKlz4Subheader,
  encodeKwsnHeader,
  parseKlz4Directory,
  parseKlz4Subheader,
  parseKwsnHeader,
} from "./format.js";
import { openOpfsAtomicStreamWriter, openOpfsStreamReader } from "./opfs-stream.js";

const SNAPSHOT_ERR_METAL_BUSY = -2;
const SNAPSHOT_ERR_CORRUPT = -3;

function isSharedArrayBuffer(buf) {
  return typeof SharedArrayBuffer === "function" && buf instanceof SharedArrayBuffer;
}

function makeCancelledError(message = "Snapshot operation cancelled") {
  const err = new Error(message);
  err.code = "cancelled";
  return err;
}

function copyIntoWasmAlloc(wasmExports, wasmMemory, bytes) {
  const ptr = toPtr(wasmExports.wasm_alloc(bytes.byteLength));
  if (!ptr) {
    throw new Error(`wasm_alloc failed for ${bytes.byteLength} bytes`);
  }
  new Uint8Array(wasmMemory.buffer, ptr, bytes.byteLength).set(bytes);
  return ptr;
}

/**
 * Wrap an in-memory `Uint8Array` as a slice reader matching `openOpfsStreamReader`.
 * Copies slices out when backed by a `SharedArrayBuffer` to prevent TOCTOU races
 * between header/CRC validation and decode.
 */
export function createMemorySliceReader(bytes) {
  const src = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const sharedBacked = isSharedArrayBuffer(src.buffer);
  return {
    isSyncStreaming: false,
    size: src.byteLength,
    async readAt(offset, len) {
      if (
        !Number.isSafeInteger(offset) ||
        !Number.isSafeInteger(len) ||
        offset < 0 ||
        len < 0 ||
        offset + len > src.byteLength
      ) {
        throw new Error(`memory slice readAt out of bounds (${offset}+${len} > ${src.byteLength})`);
      }
      const view = src.subarray(offset, offset + len);
      return sharedBacked ? view.slice() : view;
    },
    async close() {},
  };
}

/**
 * Check whether the active Wasm instance exposes the parallel snapshot FFI.
 */
export function hasParallelSnapshotFfi(wasmExports) {
  return Boolean(
    wasmExports &&
      typeof wasmExports.vm_snapshot_prepare_parallel_state === "function" &&
      typeof wasmExports.vm_snapshot_parallel_meta === "function" &&
      typeof wasmExports.vm_restore_snapshot_parallel_begin === "function" &&
      typeof wasmExports.vm_restore_snapshot_parallel_commit === "function" &&
      typeof wasmExports.vm_restore_snapshot_parallel_abort === "function",
  );
}

/**
 * Capture a live VM snapshot using the Wasm-SIMD128 LZ4 codec pool.
 *
 * When `opfsTarget = { dir, finalName, tmpName }` is given, streams compressed chunks
 * directly into OPFS via `FileSystemSyncAccessHandle` and commits atomically (zero
 * full-snapshot JS heap allocation). Checks `checkCancelled` before OPFS open, per-chunk,
 * and immediately prior to `writer.commit()`.
 */
export async function captureParallelSnapshot({
  wasmExports,
  wasmMemory,
  codecPool,
  readLastError,
  chunkPages = 0,
  opfsTarget = null,
  checkCancelled = null,
}) {
  if (checkCancelled && checkCancelled()) {
    throw makeCancelledError();
  }
  const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
  const rc = wasmExports.vm_snapshot_prepare_parallel_state(chunkPages >>> 0) | 0;
  if (rc === SNAPSHOT_ERR_METAL_BUSY) {
    const err = new Error(readLastError());
    err.code = "metal-busy";
    throw err;
  }
  if (rc !== 0) {
    throw new Error(readLastError());
  }

  let version = 2;
  let flags = 0;
  let ramPtr = 0;
  let ramBase = 0n;
  let ramSize = 0;
  let actualChunkPages = 512;
  let numChunks = 0;
  let stateCodec = 0;
  let stateUncompressedLen = 0;
  let stateStoredLen = 0;
  let stateUncompressedCrc32 = 0;
  let stateStored = null;

  const metaPtr = toPtr(wasmExports.wasm_alloc(12 * 8));
  if (!metaPtr) {
    wasmExports.vm_snapshot_clear?.();
    throw new Error("wasm_alloc failed for parallel snapshot metadata");
  }
  try {
    const metaRc = wasmExports.vm_snapshot_parallel_meta(metaPtr) | 0;
    if (metaRc !== 0) {
      throw new Error("vm_snapshot_parallel_meta failed");
    }
    const meta = new BigUint64Array(wasmMemory.buffer, metaPtr, 12);
    version = Number(meta[0]);
    flags = Number(meta[1]) >>> 0;
    ramPtr = Number(meta[2]);
    ramBase = meta[3];
    ramSize = Number(meta[4]);
    actualChunkPages = Number(meta[5]);
    numChunks = Number(meta[6]);
    stateCodec = Number(meta[7]) >>> 0;
    stateUncompressedLen = Number(meta[8]) >>> 0;
    stateStoredLen = Number(meta[9]) >>> 0;
    stateUncompressedCrc32 = Number(meta[10]) >>> 0;
    const stateStoredPtr = Number(meta[11]);

    if (!stateStoredPtr || stateStoredLen === 0 || !ramPtr || ramSize === 0) {
      throw new Error("vm_snapshot_prepare_parallel_state returned invalid coordinates");
    }
    stateStored = new Uint8Array(stateStoredLen);
    stateStored.set(new Uint8Array(wasmMemory.buffer, stateStoredPtr, stateStoredLen));
  } finally {
    wasmExports.wasm_dealloc(metaPtr, 12 * 8);
    wasmExports.vm_snapshot_clear?.();
  }

  if (checkCancelled && checkCancelled()) {
    throw makeCancelledError();
  }

  const sub = {
    chunkPages: actualChunkPages,
    numChunks,
    stateCodec,
    stateUncompressedLen,
    stateStoredLen,
    stateUncompressedCrc32,
  };
  const subBytes = encodeKlz4Subheader(sub);
  const dirByteLen = numChunks * 24;
  const stateOffset = KWSN_HEADER_LEN + KLZ4_SUBHEADER_LEN + dirByteLen;
  const chunksStartOffset = stateOffset + stateStoredLen;

  const dirEntries = new Array(numChunks);
  const collectedChunks = opfsTarget ? null : [];
  let writer = null;
  let chunkCursor = chunksStartOffset;
  let writeMs = 0;

  try {
    if (opfsTarget) {
      writer = await openOpfsAtomicStreamWriter(
        opfsTarget.dir,
        opfsTarget.finalName,
        opfsTarget.tmpName,
      );
      if (checkCancelled && checkCancelled()) {
        throw makeCancelledError();
      }
      const tw0 = typeof performance !== "undefined" ? performance.now() : Date.now();
      await writer.writeAt(stateOffset, stateStored);
      writeMs += (typeof performance !== "undefined" ? performance.now() : Date.now()) - tw0;
    }

    const poolStats = await codecPool.compressChunksFromMemory({
      memoryBuffer: wasmMemory.buffer,
      getMemoryBuffer: () => wasmMemory.buffer,
      ramPtr,
      ramSize,
      chunkPages: actualChunkPages,
      onChunkReady: async (chunkIdx, res) => {
        if (checkCancelled && checkCancelled()) {
          throw makeCancelledError();
        }
        dirEntries[chunkIdx] = {
          codec: res.codec,
          presentPages: res.presentPages,
          bitmapLen: res.bitmapLen,
          storedLen: res.storedLen,
          rawCrc32: res.rawCrc32,
          storedCrc32: res.storedCrc32,
        };
        if (res.storedLen > 0 && res.storedBytes) {
          if (writer) {
            const tw0 = typeof performance !== "undefined" ? performance.now() : Date.now();
            await writer.writeAt(chunkCursor, res.storedBytes);
            writeMs += (typeof performance !== "undefined" ? performance.now() : Date.now()) - tw0;
          } else {
            collectedChunks.push(res.storedBytes);
          }
          chunkCursor += res.storedLen;
        }
      },
    });

    if (checkCancelled && checkCancelled()) {
      throw makeCancelledError();
    }

    const dirBytes = encodeKlz4Directory(dirEntries);
    let totalUncompBytes = stateUncompressedLen;
    let combinedUncompCrc = stateUncompressedCrc32;
    let combinedCompCrc = crc32Bytes(subBytes);
    combinedCompCrc = crc32Combine(combinedCompCrc, crc32Bytes(dirBytes), dirBytes.byteLength);
    combinedCompCrc = crc32Combine(combinedCompCrc, crc32Bytes(stateStored), stateStored.byteLength);

    for (let i = 0; i < numChunks; i++) {
      const e = dirEntries[i];
      const rawBytes = e.presentPages * PAGE_SIZE;
      totalUncompBytes += rawBytes;
      if (rawBytes > 0) {
        combinedUncompCrc = crc32Combine(combinedUncompCrc, e.rawCrc32, rawBytes);
      }
      if (e.storedLen > 0) {
        combinedCompCrc = crc32Combine(combinedCompCrc, e.storedCrc32, e.storedLen);
      }
    }

    const totalBytes = chunkCursor;
    const compressedLen = totalBytes - KWSN_HEADER_LEN;
    const hdrBytes = encodeKwsnHeader({
      version,
      flags,
      compression: KWSN_COMPRESSION_LZ4_CHUNKED,
      ramBase,
      ramSize,
      uncompressedLen: totalUncompBytes,
      compressedLen,
      compressedCrc32: combinedCompCrc,
      uncompressedCrc32: combinedUncompCrc,
    });

    let outBytes = null;
    if (writer) {
      const tw0 = typeof performance !== "undefined" ? performance.now() : Date.now();
      const front = new Uint8Array(KWSN_HEADER_LEN + KLZ4_SUBHEADER_LEN + dirBytes.byteLength);
      front.set(hdrBytes, 0);
      front.set(subBytes, KWSN_HEADER_LEN);
      front.set(dirBytes, KWSN_HEADER_LEN + KLZ4_SUBHEADER_LEN);
      await writer.writeAt(0, front);
      if (checkCancelled && checkCancelled()) {
        throw makeCancelledError();
      }
      await writer.commit(checkCancelled);
      writeMs += (typeof performance !== "undefined" ? performance.now() : Date.now()) - tw0;
    } else {
      outBytes = new Uint8Array(totalBytes);
      outBytes.set(hdrBytes, 0);
      outBytes.set(subBytes, KWSN_HEADER_LEN);
      outBytes.set(dirBytes, KWSN_HEADER_LEN + KLZ4_SUBHEADER_LEN);
      outBytes.set(stateStored, stateOffset);
      let off = chunksStartOffset;
      for (const blob of collectedChunks) {
        outBytes.set(blob, off);
        off += blob.byteLength;
      }
    }

    const totalMs = Math.max(
      0.001,
      (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0,
    );
    return {
      bytes: outBytes,
      totalBytes,
      totalMs,
      writeMs,
      codecMs: poolStats.elapsedMs,
      throughputMiBs: poolStats.throughputMiBs,
      workerCount: poolStats.workerCount,
      simdActive: poolStats.simdActive,
      presentPages: poolStats.totalPresentPages,
      totalPages: ramSize / PAGE_SIZE,
      numChunks,
      compression: "lz4-chunked",
      isSyncStreaming: Boolean(writer?.isSyncStreaming),
    };
  } catch (err) {
    if (writer) {
      await writer.abort().catch(() => {});
    }
    throw err;
  }
}

/**
 * Restore a `KLZ4` chunked snapshot from any random-access reader (OPFS `SyncAccessHandle`
 * or in-memory slice) directly into `GuestRam` via the Wasm-SIMD128 codec pool.
 *
 * Returns `{ handled: false, header }` when the input is a legacy `.kwsn` v1/v2 stream
 * (`Raw`, `Lz4`, `Deflate`, `Zstd`) or `KWSB`, allowing seamless legacy fallback.
 */
export async function restoreParallelSnapshotFromReader({
  reader,
  wasmExports,
  wasmMemory,
  codecPool,
  readLastError,
  checkCancelled = null,
}) {
  const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
  if (reader.size < KWSN_HEADER_LEN) {
    throw new SnapshotCorruptionError(
      `Snapshot file truncated (${reader.size} < ${KWSN_HEADER_LEN} bytes)`,
    );
  }
  const hdrBytes = await reader.readAt(0, KWSN_HEADER_LEN);
  const hdr = parseKwsnHeader(hdrBytes, reader.size);
  if (!hdr.valid) {
    // Let legacy KWSB bundles pass through; reject corrupt KWSN headers loudly.
    if (
      hdrBytes[0] === 0x4b &&
      hdrBytes[1] === 0x57 &&
      hdrBytes[2] === 0x53 &&
      hdrBytes[3] === 0x42
    ) {
      return { handled: false, header: null };
    }
    throw new SnapshotCorruptionError(`Invalid snapshot header: ${hdr.reason}`);
  }
  if (hdr.compression !== KWSN_COMPRESSION_LZ4_CHUNKED) {
    return { handled: false, header: hdr };
  }

  const subBytes = await reader.readAt(KWSN_HEADER_LEN, KLZ4_SUBHEADER_LEN);
  const sub = parseKlz4Subheader(subBytes, hdr);
  const dirAndStateLen = sub.dirBytes + sub.stateStoredLen;
  const dirAndState = await reader.readAt(KWSN_HEADER_LEN + KLZ4_SUBHEADER_LEN, dirAndStateLen);
  const dirBytes = dirAndState.subarray(0, sub.dirBytes);
  const stateBytes = dirAndState.subarray(sub.dirBytes);
  const directory = parseKlz4Directory(dirBytes, sub, hdr);

  let prefixCrc = crc32Bytes(subBytes);
  prefixCrc = crc32Combine(prefixCrc, crc32Bytes(dirBytes), dirBytes.byteLength);
  prefixCrc = crc32Combine(prefixCrc, crc32Bytes(stateBytes), stateBytes.byteLength);

  if (checkCancelled && checkCancelled()) {
    return { handled: true, cancelled: true };
  }

  let hdrPtr = 0;
  let subPtr = 0;
  let statePtr = 0;
  let outMetaPtr = 0;
  let ramPtr = 0;
  let ramSize = 0;
  let ramReused = false;
  let numVcpus = 1;
  let txId = 0;

  try {
    hdrPtr = copyIntoWasmAlloc(wasmExports, wasmMemory, hdrBytes);
    subPtr = copyIntoWasmAlloc(wasmExports, wasmMemory, subBytes);
    statePtr = copyIntoWasmAlloc(wasmExports, wasmMemory, stateBytes);
    outMetaPtr = toPtr(wasmExports.wasm_alloc(7 * 8));
    if (!outMetaPtr) {
      throw new Error("wasm_alloc failed for parallel restore metadata");
    }

    const rc =
      wasmExports.vm_restore_snapshot_parallel_begin(
        hdrPtr,
        hdrBytes.byteLength,
        subPtr,
        subBytes.byteLength,
        statePtr,
        stateBytes.byteLength,
        outMetaPtr,
      ) | 0;
    if (rc !== 0) {
      const msg = `vm_restore_snapshot_parallel_begin failed: ${readLastError()}`;
      if (rc === SNAPSHOT_ERR_CORRUPT) {
        throw new SnapshotCorruptionError(msg);
      }
      throw new Error(msg);
    }

    const meta = new BigUint64Array(wasmMemory.buffer, outMetaPtr, 7);
    ramPtr = Number(meta[0]);
    ramSize = Number(meta[1]);
    ramReused = meta[2] !== 0n;
    numVcpus = Number(meta[3]);
    txId = Number(meta[6]) >>> 0;
  } finally {
    if (hdrPtr) wasmExports.wasm_dealloc(hdrPtr, hdrBytes.byteLength);
    if (subPtr) wasmExports.wasm_dealloc(subPtr, subBytes.byteLength);
    if (statePtr) wasmExports.wasm_dealloc(statePtr, stateBytes.byteLength);
    if (outMetaPtr) wasmExports.wasm_dealloc(outMetaPtr, 7 * 8);
  }

  try {
    if (txId === 0) {
      throw new Error("vm_restore_snapshot_parallel_begin returned invalid txId 0");
    }
    if (ramSize !== hdr.ramSize) {
      throw new SnapshotCorruptionError(
        `parallel restore GuestRam size mismatch (${ramSize} != ${hdr.ramSize})`,
      );
    }
    if (checkCancelled && checkCancelled()) {
      wasmExports.vm_restore_snapshot_parallel_abort(txId);
      txId = 0;
      return { handled: true, cancelled: true };
    }

    const poolStats = await codecPool.decompressChunksIntoMemory({
      memoryBuffer: wasmMemory.buffer,
      getMemoryBuffer: () => wasmMemory.buffer,
      ramPtr,
      ramSize,
      chunkPages: sub.chunkPages,
      ramReused,
      directory,
      readChunkBytes: (_chunkIdx, fileOffset, storedLen) => reader.readAt(fileOffset, storedLen),
    });

    if (checkCancelled && checkCancelled()) {
      wasmExports.vm_restore_snapshot_parallel_abort(txId);
      txId = 0;
      return { handled: true, cancelled: true };
    }

    const totalCompCrc = crc32Combine(
      prefixCrc,
      poolStats.chunksCombinedStoredCrc,
      poolStats.totalStoredBytes,
    );
    if ((totalCompCrc >>> 0) !== (hdr.compressedCrc32 >>> 0)) {
      throw new SnapshotCorruptionError(
        `KLZ4 compressed CRC32 mismatch: got 0x${totalCompCrc.toString(16)}, expected 0x${hdr.compressedCrc32.toString(16)}`,
      );
    }

    const commitRc = wasmExports.vm_restore_snapshot_parallel_commit(txId) | 0;
    if (commitRc !== 0) {
      throw new Error(`vm_restore_snapshot_parallel_commit failed: ${readLastError()}`);
    }
    txId = 0;

    const totalMs = Math.max(
      0.001,
      (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0,
    );
    return {
      handled: true,
      cancelled: false,
      header: hdr,
      ramReused,
      numVcpus,
      snapshotBytes: reader.size,
      totalMs,
      codecMs: poolStats.elapsedMs,
      throughputMiBs: poolStats.throughputMiBs,
      workerCount: poolStats.workerCount,
      simdActive: poolStats.simdActive,
    };
  } catch (err) {
    if (txId !== 0) {
      wasmExports.vm_restore_snapshot_parallel_abort(txId);
      txId = 0;
    }
    throw err;
  }
}

/**
 * Open an OPFS file (or consume an already-open reader), stream-restore if `Lz4Chunked`,
 * and always close the handle.
 */
export async function restoreParallelSnapshotFromOpfs({
  dir,
  fileName,
  existingReader = null,
  wasmExports,
  wasmMemory,
  codecPool,
  readLastError,
  checkCancelled = null,
}) {
  const reader = existingReader || (await openOpfsStreamReader(dir, fileName));
  try {
    return await restoreParallelSnapshotFromReader({
      reader,
      wasmExports,
      wasmMemory,
      codecPool,
      readLastError,
      checkCancelled,
    });
  } finally {
    await reader.close();
  }
}
