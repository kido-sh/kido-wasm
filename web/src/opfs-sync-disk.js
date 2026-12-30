/**
 * Writable 40+ GiB OPFS `FileSystemSyncAccessHandle` block backend for VirtIO-Blk.
 *
 * Streams reads/writes directly through a Worker `FileSystemSyncAccessHandle` using a
 * reusable non-shared scratch buffer (avoiding Chrome's SharedArrayBuffer rejection and
 * eliminating Wasm-heap dirty-page maps). Supports direct OPFS images as well as
 * demand-paged sparse CoW overlays backed by a local BYO `File` (`FileReaderSync`) or
 * localhost HTTP `Range` source.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

import { toPtr } from "./wasm64-abi.js";

export const OPFS_SYNC_BLOCK_SIZE = 65536; // 64 KiB demand-fill granule (80 KiB bitmap for 40 GiB)
export const OPFS_SYNC_SCRATCH_BYTES = 1024 * 1024; // 1 MiB reusable non-shared bounce buffer

export function offsetFromBigInt(rawOffset) {
  if (typeof rawOffset === "bigint") {
    return Number(BigInt.asUintN(64, rawOffset));
  }
  const n = Number(rawOffset);
  return Number.isFinite(n) && n >= 0 ? Math.trunc(n) : -1;
}

/**
 * Create a synchronous base-image reader backed by a user-selected local `File`
 * using `FileReaderSync` inside a Dedicated Worker (zero network upload).
 */
export function createLocalFileBaseReader(file) {
  if (!file || typeof file.slice !== "function") {
    throw new Error("createLocalFileBaseReader requires a File/Blob");
  }
  if (typeof FileReaderSync !== "function") {
    throw new Error("FileReaderSync is unavailable in this Worker");
  }
  const reader = new FileReaderSync();
  const fileSize = Number(file.size || 0);
  return {
    totalBytes: fileSize,
    readExact(offset, dst) {
      const end = Math.min(fileSize, offset + dst.byteLength);
      if (offset >= fileSize || end <= offset) {
        dst.fill(0);
        return true;
      }
      const ab = reader.readAsArrayBuffer(file.slice(offset, end));
      const src = new Uint8Array(ab);
      dst.set(src, 0);
      if (src.byteLength < dst.byteLength) {
        dst.fill(0, src.byteLength);
      }
      return true;
    },
  };
}

/**
 * Direct zero-copy-to-OPFS read-only disk backed by a local BYO `File` via `FileReaderSync`.
 * Ideal for large read-only `.iso` installers (`win11.iso`, `virtio-win.iso`) so zero OPFS
 * storage quota is consumed and mounting is instantaneous.
 */
export class ReadOnlyLocalFileDisk {
  constructor(file) {
    const reader = createLocalFileBaseReader(file);
    const aligned = Math.floor(Number(reader.totalBytes || 0) / 512) * 512;
    if (aligned <= 0) {
      throw new Error("ReadOnlyLocalFileDisk requires a file >= 512 bytes");
    }
    this.reader = reader;
    this.totalBytes = aligned;
    this.readOnly = true;
    this.scratch = new Uint8Array(OPFS_SYNC_SCRATCH_BYTES);
    this.closed = false;
    this.stats = {
      totalBytes: this.totalBytes,
      blockSize: 2048,
      readOps: 0,
      writeOps: 0,
      flushOps: 0,
      readBytes: 0,
      writeBytes: 0,
      readMs: 0,
      writeMs: 0,
      flushMs: 0,
      opfsCacheHits: 0,
      baseFills: 0,
      baseFillBytes: 0,
      baseFillMs: 0,
    };
  }

  readIntoWasm(rawOffset, wasmMemBuffer, rawDstPtr, rawLen) {
    if (this.closed || !wasmMemBuffer) return -1;
    const offset = offsetFromBigInt(rawOffset);
    const dstPtr = toPtr(rawDstPtr);
    const len = rawLen >>> 0;
    if (len === 0) return 0;
    if (offset < 0 || offset + len > this.totalBytes) return -2;
    const t0 = performance.now();
    let done = 0;
    while (done < len) {
      const take = Math.min(len - done, this.scratch.byteLength);
      const view = this.scratch.subarray(0, take);
      if (!this.reader.readExact(offset + done, view)) return -3;
      new Uint8Array(wasmMemBuffer, dstPtr + done, take).set(view);
      done += take;
    }
    this.stats.readOps++;
    this.stats.readBytes += len;
    this.stats.readMs += performance.now() - t0;
    return 0;
  }

  readIntoUint8Array(offset, dst, len) {
    if (this.closed) return -1;
    if (len === 0) return 0;
    if (offset < 0 || offset + len > this.totalBytes) return -2;
    const t0 = performance.now();
    let done = 0;
    while (done < len) {
      const take = Math.min(len - done, this.scratch.byteLength);
      const view = this.scratch.subarray(0, take);
      if (!this.reader.readExact(offset + done, view)) return -3;
      dst.set(view, done);
      done += take;
    }
    this.stats.readOps++;
    this.stats.readBytes += len;
    this.stats.readMs += performance.now() - t0;
    return 0;
  }

  writeFromUint8Array() {
    return -5;
  }

  writeFromWasm() {
    return -5;
  }

  flush() {
    return this.closed ? -1 : 0;
  }

  getStats() {
    return { ...this.stats };
  }

  close() {
    this.closed = true;
  }
}

/**
 * Create a synchronous base-image reader backed by HTTP `Range: bytes=start-end`
 * requests against a local dev server (strictly localhost / same-origin).
 */
export function createHttpRangeBaseReader(url, totalBytes) {
  const size = Math.floor(Number(totalBytes) || 0);
  if (!url || size <= 0) {
    throw new Error("createHttpRangeBaseReader requires a valid url and totalBytes");
  }
  return {
    totalBytes: size,
    readExact(offset, dst) {
      const want = dst.byteLength;
      if (offset >= size) {
        dst.fill(0);
        return true;
      }
      const endInclusive = Math.min(size - 1, offset + want - 1);
      const xhr = new XMLHttpRequest();
      xhr.open("GET", url, false);
      xhr.responseType = "arraybuffer";
      xhr.setRequestHeader("Range", `bytes=${offset}-${endInclusive}`);
      xhr.send(null);
      const expectedLen = endInclusive - offset + 1;
      const raw = new Uint8Array(xhr.response || new ArrayBuffer(0));
      if (xhr.status === 206) {
        if (raw.byteLength < expectedLen) {
          return false;
        }
        dst.set(raw.subarray(0, expectedLen), 0);
        if (expectedLen < want) {
          dst.fill(0, expectedLen);
        }
        return true;
      }
      if (xhr.status === 200) {
        if (raw.byteLength < offset + expectedLen) {
          return false;
        }
        dst.set(raw.subarray(offset, offset + expectedLen), 0);
        if (expectedLen < want) {
          dst.fill(0, expectedLen);
        }
        return true;
      }
      return false;
    },
  };
}

/**
 * Writable OPFS `FileSystemSyncAccessHandle` disk with optional sparse demand-fill base reader.
 */
export class OpfsSyncDisk {
  constructor(accessHandle, totalBytes, options = {}) {
    if (
      !accessHandle ||
      typeof accessHandle.read !== "function" ||
      typeof accessHandle.write !== "function" ||
      typeof accessHandle.flush !== "function"
    ) {
      throw new Error("OpfsSyncDisk requires a valid FileSystemSyncAccessHandle");
    }
    const aligned = Math.floor(Number(totalBytes || 0) / 512) * 512;
    if (aligned <= 0) {
      throw new Error("OpfsSyncDisk totalBytes must be >= 512");
    }
    this.handle = accessHandle;
    this.totalBytes = aligned;
    this.readOnly = Boolean(options.readOnly);
    this.baseReader = options.baseReader || null;
    this.blockSize = Math.max(4096, Number(options.blockSize) || OPFS_SYNC_BLOCK_SIZE);
    this.totalBlocks = Math.ceil(this.totalBytes / this.blockSize);
    this.bitmap = this.baseReader ? new Uint8Array(Math.ceil(this.totalBlocks / 8)) : null;
    this.bitmapHandle = options.bitmapHandle || null;
    this.bitmapDirty = Boolean(this.bitmap);
    this.coalesceFills = Boolean(options.coalesceFills);
    const maxRunBytes = Math.min(OPFS_SYNC_SCRATCH_BYTES, 512 * 1024);
    const reqAhead = Math.max(1, Math.trunc(Number(options.readAheadBlocks) || 1));
    this.readAheadBlocks = this.coalesceFills
      ? Math.max(1, Math.min(reqAhead, Math.floor(maxRunBytes / this.blockSize) || 1))
      : 1;
    this._lastMissEndBlk = -1;
    if (this.bitmap && options.initialBitmap instanceof Uint8Array) {
      this.bitmap.set(options.initialBitmap.subarray(0, this.bitmap.byteLength));
    } else if (this.bitmap && options.allPresent) {
      this.bitmap.fill(0xff);
    }
    this.scratch = new Uint8Array(OPFS_SYNC_SCRATCH_BYTES);
    this.fillScratch = new Uint8Array(this.blockSize * this.readAheadBlocks);
    this.closed = false;

    this.stats = {
      totalBytes: this.totalBytes,
      blockSize: this.blockSize,
      readOps: 0,
      writeOps: 0,
      flushOps: 0,
      readBytes: 0,
      writeBytes: 0,
      readMs: 0,
      writeMs: 0,
      flushMs: 0,
      opfsCacheHits: 0,
      baseFills: 0,
      baseFillBytes: 0,
      baseFillMs: 0,
    };
  }

  _isBlockPresent(blkIdx) {
    if (!this.bitmap) return true;
    return (this.bitmap[blkIdx >>> 3] & (1 << (blkIdx & 7))) !== 0;
  }

  _markBlockPresent(blkIdx) {
    if (!this.bitmap) return;
    const byteIdx = blkIdx >>> 3;
    const bit = 1 << (blkIdx & 7);
    if ((this.bitmap[byteIdx] & bit) === 0) {
      this.bitmap[byteIdx] |= bit;
      this.bitmapDirty = true;
    }
  }

  _fillBlockRun(startBlk, blockCount) {
    const runOff = startBlk * this.blockSize;
    const runEnd = Math.min(this.totalBytes, (startBlk + blockCount) * this.blockSize);
    const validLen = runEnd - runOff;
    if (validLen <= 0) return true;
    const view =
      validLen === this.fillScratch.byteLength
        ? this.fillScratch
        : this.fillScratch.subarray(0, validLen);
    const t0 = performance.now();
    const ok = this.baseReader.readExact(runOff, view);
    if (!ok) return false;
    const written = this.handle.write(view, { at: runOff });
    if (written !== validLen) return false;
    for (let i = 0; i < blockCount; i++) {
      this._markBlockPresent(startBlk + i);
    }
    this._lastMissEndBlk = startBlk + blockCount;
    this.stats.baseFills++;
    this.stats.baseFillBytes += validLen;
    this.stats.baseFillMs += performance.now() - t0;
    return true;
  }

  _ensureBlockPresent(blkIdx) {
    if (this._isBlockPresent(blkIdx)) {
      this.stats.opfsCacheHits++;
      return true;
    }
    return this._fillBlockRun(blkIdx, 1);
  }

  _ensureRangePresent(offset, len) {
    if (!this.bitmap || len <= 0) return true;
    const firstBlk = Math.floor(offset / this.blockSize);
    const lastBlk = Math.floor((offset + len - 1) / this.blockSize);
    if (!this.coalesceFills) {
      for (let b = firstBlk; b <= lastBlk; b++) {
        if (!this._ensureBlockPresent(b)) {
          return false;
        }
      }
      return true;
    }
    let b = firstBlk;
    while (b <= lastBlk) {
      if (this._isBlockPresent(b)) {
        this.stats.opfsCacheHits++;
        b++;
        continue;
      }
      let runEnd = b + 1;
      const reqMax = Math.min(lastBlk + 1, b + this.readAheadBlocks);
      while (runEnd < reqMax && !this._isBlockPresent(runEnd)) {
        runEnd++;
      }
      const demandedRun = runEnd - b;
      // Extend sequential or multi-block demand fills up to readAheadBlocks (512 KiB) in one Range GET.
      if (
        runEnd === lastBlk + 1 &&
        (b === this._lastMissEndBlk || demandedRun >= 2) &&
        this.readAheadBlocks > 1
      ) {
        const aheadMax = Math.min(this.totalBlocks, b + this.readAheadBlocks);
        while (runEnd < aheadMax && !this._isBlockPresent(runEnd)) {
          runEnd++;
        }
      }
      const extendedRun = runEnd - b;
      if (!this._fillBlockRun(b, extendedRun)) {
        // Speculative read-ahead or coalesced fetch failed: retry exact demanded range,
        // then fall back to individual single-block fetches so valid reads never fail.
        if (extendedRun > demandedRun && this._fillBlockRun(b, demandedRun)) {
          b += demandedRun;
          continue;
        }
        for (let k = 0; k < demandedRun; k++) {
          if (!this._fillBlockRun(b + k, 1)) {
            return false;
          }
        }
        b += demandedRun;
        continue;
      }
      b = runEnd;
    }
    return true;
  }

  readIntoWasm(rawOffset, wasmMemBuffer, rawDstPtr, rawLen) {
    if (this.closed || !wasmMemBuffer) return -1;
    const offset = offsetFromBigInt(rawOffset);
    const dstPtr = toPtr(rawDstPtr);
    const len = rawLen >>> 0;
    if (len === 0) return 0;
    if (offset < 0 || offset + len > this.totalBytes) return -2;

    const t0 = performance.now();
    if (!this._ensureRangePresent(offset, len)) {
      return -3;
    }

    let done = 0;
    while (done < len) {
      const take = Math.min(len - done, this.scratch.byteLength);
      const view = this.scratch.subarray(0, take);
      const n = this.handle.read(view, { at: offset + done });
      if (n !== take) {
        return -4;
      }
      new Uint8Array(wasmMemBuffer, dstPtr + done, take).set(view);
      done += take;
    }
    this.stats.readOps++;
    this.stats.readBytes += len;
    this.stats.readMs += performance.now() - t0;
    return 0;
  }

  readIntoUint8Array(offset, dst, len) {
    if (this.closed) return -1;
    if (len === 0) return 0;
    if (offset < 0 || offset + len > this.totalBytes) return -2;
    const t0 = performance.now();
    if (!this._ensureRangePresent(offset, len)) return -3;
    let done = 0;
    while (done < len) {
      const take = Math.min(len - done, this.scratch.byteLength);
      const view = this.scratch.subarray(0, take);
      const n = this.handle.read(view, { at: offset + done });
      if (n !== take) return -4;
      dst.set(view, done);
      done += take;
    }
    this.stats.readOps++;
    this.stats.readBytes += len;
    this.stats.readMs += performance.now() - t0;
    return 0;
  }

  writeFromUint8Array(offset, src, len) {
    if (this.closed) return -1;
    if (this.readOnly) return -5;
    if (len === 0) return 0;
    if (offset < 0 || offset + len > this.totalBytes) return -2;
    const t0 = performance.now();
    let firstBlk = 0;
    let lastBlk = -1;
    if (this.bitmap) {
      firstBlk = Math.floor(offset / this.blockSize);
      lastBlk = Math.floor((offset + len - 1) / this.blockSize);
      const firstPartial = offset % this.blockSize !== 0;
      const lastEnd = offset + len;
      const lastBlkEnd = Math.min(this.totalBytes, (lastBlk + 1) * this.blockSize);
      const lastPartial = lastEnd < lastBlkEnd;
      if (firstPartial && !this._ensureBlockPresent(firstBlk)) return -3;
      if (lastPartial && lastBlk !== firstBlk && !this._ensureBlockPresent(lastBlk)) return -3;
      if (lastPartial && lastBlk === firstBlk && !firstPartial && !this._ensureBlockPresent(firstBlk)) {
        return -3;
      }
    }
    let done = 0;
    while (done < len) {
      const take = Math.min(len - done, this.scratch.byteLength);
      const view = this.scratch.subarray(0, take);
      view.set(src.subarray(done, done + take));
      const n = this.handle.write(view, { at: offset + done });
      if (n !== take) return -4;
      done += take;
    }
    if (this.bitmap) {
      for (let b = firstBlk; b <= lastBlk; b++) {
        this._markBlockPresent(b);
      }
    }
    this.stats.writeOps++;
    this.stats.writeBytes += len;
    this.stats.writeMs += performance.now() - t0;
    return 0;
  }

  writeFromWasm(rawOffset, wasmMemBuffer, rawSrcPtr, rawLen) {
    if (this.closed || !wasmMemBuffer) return -1;
    if (this.readOnly) return -5;
    const offset = offsetFromBigInt(rawOffset);
    const srcPtr = toPtr(rawSrcPtr);
    const len = rawLen >>> 0;
    if (len === 0) return 0;
    if (offset < 0 || offset + len > this.totalBytes) return -2;

    const t0 = performance.now();
    let firstBlk = 0;
    let lastBlk = -1;
    if (this.bitmap) {
      firstBlk = Math.floor(offset / this.blockSize);
      lastBlk = Math.floor((offset + len - 1) / this.blockSize);
      const firstPartial = offset % this.blockSize !== 0;
      const lastEnd = offset + len;
      const lastBlkEnd = Math.min(this.totalBytes, (lastBlk + 1) * this.blockSize);
      const lastPartial = lastEnd < lastBlkEnd;
      if (firstPartial && !this._ensureBlockPresent(firstBlk)) {
        return -3;
      }
      if (lastPartial && lastBlk !== firstBlk && !this._ensureBlockPresent(lastBlk)) {
        return -3;
      }
      // Also handle a partial write strictly inside a single block.
      if (lastPartial && lastBlk === firstBlk && !firstPartial && !this._ensureBlockPresent(firstBlk)) {
        return -3;
      }
    }

    let done = 0;
    while (done < len) {
      const take = Math.min(len - done, this.scratch.byteLength);
      const view = this.scratch.subarray(0, take);
      view.set(new Uint8Array(wasmMemBuffer, srcPtr + done, take));
      const n = this.handle.write(view, { at: offset + done });
      if (n !== take) {
        return -4;
      }
      done += take;
    }
    if (this.bitmap) {
      for (let b = firstBlk; b <= lastBlk; b++) {
        this._markBlockPresent(b);
      }
    }
    this.stats.writeOps++;
    this.stats.writeBytes += len;
    this.stats.writeMs += performance.now() - t0;
    return 0;
  }

  flush() {
    if (this.closed) return -1;
    const t0 = performance.now();
    try {
      this.handle.flush();
      if (this.bitmap && this.bitmapHandle && this.bitmapDirty) {
        const written = this.bitmapHandle.write(this.bitmap, { at: 0 });
        if (written !== this.bitmap.byteLength) {
          return -4;
        }
        this.bitmapHandle.flush();
        this.bitmapDirty = false;
      }
    } catch {
      return -9;
    }
    this.stats.flushOps++;
    this.stats.flushMs += performance.now() - t0;
    return 0;
  }

  getStats() {
    return { ...this.stats };
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    try {
      this.handle.flush();
    } catch {
      // Ignore flush errors on close.
    }
    try {
      this.handle.close();
    } catch {
      // Ignore close errors.
    }
    if (this.bitmapHandle) {
      try {
        if (this.bitmap) {
          this.bitmapHandle.write(this.bitmap, { at: 0 });
          this.bitmapHandle.flush();
        }
        this.bitmapHandle.close();
      } catch {
        // Ignore bitmap close errors.
      }
      this.bitmapHandle = null;
    }
  }
}

export const OPFS_SYNC_DISK_DIR = "kido-sync-disks-v1";

/**
 * Return true only if `bitmapBytes` marks all `totalBlocks` blocks as present.
 * Prevents incomplete sparse CoW overlays from being opened or resumed without
 * their base image (which would silently serve zeroed sectors).
 */
export function isOpfsBitmapComplete(bitmapBytes, totalBlocks) {
  const blocks = Math.floor(Number(totalBlocks) || 0);
  if (blocks <= 0) return false;
  const neededBytes = Math.ceil(blocks / 8);
  if (!(bitmapBytes instanceof Uint8Array) || bitmapBytes.byteLength < neededBytes) {
    return false;
  }
  const fullBytes = blocks >>> 3;
  for (let i = 0; i < fullBytes; i++) {
    if (bitmapBytes[i] !== 0xff) return false;
  }
  const remBits = blocks & 7;
  if (remBits > 0) {
    const mask = (1 << remBits) - 1;
    if ((bitmapBytes[fullBytes] & mask) !== mask) return false;
  }
  return true;
}

/**
 * List persisted self-contained OPFS disk images inside `kido-sync-disks-v1/`
 * (excluding `.bmp` sidecars and incomplete sparse CoW overlays).
 * Safe to call from the main UI thread or a Worker.
 */
export async function listOpfsSyncDisks(
  storageObj = globalThis.navigator?.storage,
  options = {},
) {
  if (!storageObj || typeof storageObj.getDirectory !== "function") {
    return [];
  }
  try {
    const root = await storageObj.getDirectory();
    const dir = await root.getDirectoryHandle(OPFS_SYNC_DISK_DIR, { create: false });
    if (typeof dir.entries !== "function") {
      return [];
    }
    const entriesByName = new Map();
    for await (const [name, handle] of dir.entries()) {
      if (handle.kind === "file") {
        entriesByName.set(name, handle);
      }
    }
    const includeIncomplete = Boolean(options?.includeIncompleteOverlays);
    const items = [];
    for (const [name, handle] of entriesByName.entries()) {
      if (name.endsWith(".bmp")) continue;
      try {
        const file = await handle.getFile();
        if (file.size < 512) continue;
        let incompleteOverlay = false;
        const bmpHandle = entriesByName.get(`${name}.bmp`);
        if (bmpHandle) {
          try {
            const bmpFile = await bmpHandle.getFile();
            const bmpBytes = new Uint8Array(await bmpFile.arrayBuffer());
            const totalBlocks = Math.ceil(file.size / OPFS_SYNC_BLOCK_SIZE);
            incompleteOverlay = !isOpfsBitmapComplete(bmpBytes, totalBlocks);
          } catch {
            // If the sidecar bitmap cannot be inspected, assume overlay is incomplete.
            incompleteOverlay = true;
          }
        }
        if (incompleteOverlay && !includeIncomplete) {
          continue;
        }
        items.push({
          fileName: name,
          sizeBytes: file.size,
          lastModified: file.lastModified || 0,
          ...(incompleteOverlay ? { incompleteOverlay: true } : {}),
        });
      } catch {
        // Skip locked or unreadable entries.
      }
    }
    items.sort((a, b) => (b.lastModified || 0) - (a.lastModified || 0));
    return items;
  } catch {
    return [];
  }
}

/**
 * Remove a persisted OPFS disk image and its optional `.bmp` bitmap sidecar.
 */
export async function removeOpfsSyncDisk(fileName, storageObj = globalThis.navigator?.storage) {
  if (!fileName || !storageObj || typeof storageObj.getDirectory !== "function") {
    return false;
  }
  const safeName = String(fileName).replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 80);
  if (!safeName) return false;
  try {
    const root = await storageObj.getDirectory();
    const dir = await root.getDirectoryHandle(OPFS_SYNC_DISK_DIR, { create: false });
    await dir.removeEntry(safeName);
    try {
      await dir.removeEntry(`${safeName}.bmp`);
    } catch {
      // Sidecar bitmap may not exist.
    }
    return true;
  } catch {
    return false;
  }
}

/**
 * Open or create an OPFS `FileSystemSyncAccessHandle` inside `kido-sync-disks-v1/`
 * and truncate it to `totalBytes` (instant sparse allocation in Chrome OPFS).
 */
export async function openOpfsSyncDisk({
  fileName = "disk.img",
  totalBytes,
  readOnly = false,
  baseReader = null,
  reset = false,
  blockSize = OPFS_SYNC_BLOCK_SIZE,
  storageObj = globalThis.navigator?.storage,
} = {}) {
  if (!storageObj || typeof storageObj.getDirectory !== "function") {
    throw new Error("OPFS (navigator.storage.getDirectory) is unavailable in this browser");
  }
  const aligned = Math.floor(Number(totalBytes || 0) / 512) * 512;
  if (aligned <= 0) {
    throw new Error("openOpfsSyncDisk requires totalBytes >= 512");
  }
  const safeName = String(fileName).replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 80) || "disk.img";
  const effectiveBlockSize = Math.max(4096, Number(blockSize) || OPFS_SYNC_BLOCK_SIZE);
  const totalBlocks = Math.ceil(aligned / effectiveBlockSize);
  const root = await storageObj.getDirectory();
  const dir = await root.getDirectoryHandle(OPFS_SYNC_DISK_DIR, { create: true });
  const fh = await dir.getFileHandle(safeName, { create: true });
  if (typeof fh.createSyncAccessHandle !== "function") {
    throw new Error("FileSystemSyncAccessHandle is unavailable in this Worker");
  }
  const handle = await fh.createSyncAccessHandle();
  let bitmapHandle = null;
  let initialBitmap = null;
  const didReset = reset || handle.getSize() !== aligned;
  try {
    if (didReset) {
      handle.truncate(0);
      handle.truncate(aligned);
      handle.flush();
      if (!baseReader) {
        try {
          await dir.removeEntry(`${safeName}.bmp`);
        } catch {
          // No stale bitmap sidecar present.
        }
      }
    }
    if (baseReader) {
      const bmpBytes = Math.ceil(totalBlocks / 8);
      const bmpFh = await dir.getFileHandle(`${safeName}.bmp`, { create: true });
      bitmapHandle = await bmpFh.createSyncAccessHandle();
      if (didReset || bitmapHandle.getSize() !== bmpBytes) {
        bitmapHandle.truncate(0);
        bitmapHandle.truncate(bmpBytes);
        bitmapHandle.flush();
      } else {
        initialBitmap = new Uint8Array(bmpBytes);
        bitmapHandle.read(initialBitmap, { at: 0 });
      }
    } else if (!didReset) {
      let existingBmpFh = null;
      try {
        existingBmpFh = await dir.getFileHandle(`${safeName}.bmp`, { create: false });
      } catch {
        existingBmpFh = null;
      }
      if (existingBmpFh) {
        let bmpData = null;
        if (typeof existingBmpFh.getFile === "function") {
          try {
            const bmpFile = await existingBmpFh.getFile();
            bmpData = new Uint8Array(await bmpFile.arrayBuffer());
          } catch {
            bmpData = null;
          }
        }
        if (!bmpData && typeof existingBmpFh.createSyncAccessHandle === "function") {
          const tmpBmp = await existingBmpFh.createSyncAccessHandle();
          try {
            const sz = tmpBmp.getSize();
            bmpData = new Uint8Array(sz);
            if (sz > 0) tmpBmp.read(bmpData, { at: 0 });
          } finally {
            tmpBmp.close();
          }
        }
        if (!bmpData || !isOpfsBitmapComplete(bmpData, totalBlocks)) {
          throw new Error(
            `OPFS disk "${safeName}" is an incomplete sparse overlay and requires its original .img file or manifest.`,
          );
        }
        try {
          await dir.removeEntry(`${safeName}.bmp`);
        } catch {
          // Ignore cleanup error once bitmap is verified complete.
        }
      }
    }
  } catch (err) {
    try {
      handle.close();
    } catch {
      // Ignore close error.
    }
    if (bitmapHandle) {
      try {
        bitmapHandle.close();
      } catch {
        // Ignore close error.
      }
    }
    throw err;
  }
  return new OpfsSyncDisk(handle, aligned, {
    readOnly,
    baseReader,
    blockSize,
    allPresent: !baseReader,
    bitmapHandle,
    initialBitmap,
    coalesceFills: Boolean(baseReader),
    readAheadBlocks: baseReader ? 8 : 1,
  });
}

export const OPFS_SAB_CTRL_STATE = 0;
export const OPFS_SAB_CTRL_OP = 1;
export const OPFS_SAB_CTRL_LEN = 2;
export const OPFS_SAB_CTRL_RC = 3;
export const OPFS_SAB_CTRL_LOCK = 4;
export const OPFS_SAB_OFFSET_U64_INDEX = 4; // byte offset 32
export const OPFS_SAB_DATA_OFFSET = 64;
export const OPFS_SAB_MAX_XFER = OPFS_SYNC_SCRATCH_BYTES; // 1 MiB
export const OPFS_SAB_MAILBOX_BYTES = OPFS_SAB_DATA_OFFSET + OPFS_SAB_MAX_XFER;

export const OPFS_SAB_STATE_IDLE = 0;
export const OPFS_SAB_STATE_REQ = 1;
export const OPFS_SAB_STATE_RESP = 2;
export const OPFS_SAB_STATE_SHUTDOWN = 3;
export const OPFS_SAB_STATE_CLOSED = 4;

export const OPFS_SAB_OP_READ = 1;
export const OPFS_SAB_OP_WRITE = 2;
export const OPFS_SAB_OP_FLUSH = 3;
export const OPFS_SAB_OP_GET_STATS = 4;

const sabTextDecoder = new TextDecoder();

/**
 * Synchronous SharedArrayBuffer RPC client for a dedicated `opfs-disk-worker.js`.
 * Safe to call from Worker 0 and all secondary SMP vCPU workers without lock inversions.
 */
export class SabOpfsSyncDiskClient {
  constructor(sab, onClose = null) {
    this.sab = sab;
    this.ctrl = new Int32Array(sab, 0, 8);
    this.args64 = new BigUint64Array(sab, 0, 8);
    this.data = new Uint8Array(sab, OPFS_SAB_DATA_OFFSET);
    this.onClose = typeof onClose === "function" ? onClose : null;
    this.closed = false;
  }

  _acquireLock() {
    while (Atomics.compareExchange(this.ctrl, OPFS_SAB_CTRL_LOCK, 0, 1) !== 0) {
      Atomics.wait(this.ctrl, OPFS_SAB_CTRL_LOCK, 1);
    }
  }

  _releaseLock() {
    Atomics.store(this.ctrl, OPFS_SAB_CTRL_LOCK, 0);
    Atomics.notify(this.ctrl, OPFS_SAB_CTRL_LOCK, 1);
  }

  _transact(op, offset, len) {
    Atomics.store(this.ctrl, OPFS_SAB_CTRL_OP, op);
    Atomics.store(this.ctrl, OPFS_SAB_CTRL_LEN, len | 0);
    Atomics.store(this.args64, OPFS_SAB_OFFSET_U64_INDEX, BigInt(offset));
    if (
      Atomics.compareExchange(
        this.ctrl,
        OPFS_SAB_CTRL_STATE,
        OPFS_SAB_STATE_IDLE,
        OPFS_SAB_STATE_REQ,
      ) !== OPFS_SAB_STATE_IDLE
    ) {
      return -1;
    }
    Atomics.notify(this.ctrl, OPFS_SAB_CTRL_STATE, Infinity);
    while (true) {
      const state = Atomics.load(this.ctrl, OPFS_SAB_CTRL_STATE);
      if (state === OPFS_SAB_STATE_RESP) break;
      if (state === OPFS_SAB_STATE_SHUTDOWN || state === OPFS_SAB_STATE_CLOSED) return -1;
      Atomics.wait(this.ctrl, OPFS_SAB_CTRL_STATE, state);
    }
    const rc = Atomics.load(this.ctrl, OPFS_SAB_CTRL_RC) | 0;
    Atomics.compareExchange(
      this.ctrl,
      OPFS_SAB_CTRL_STATE,
      OPFS_SAB_STATE_RESP,
      OPFS_SAB_STATE_IDLE,
    );
    return rc;
  }

  readIntoWasm(rawOffset, wasmMemBuffer, rawDstPtr, rawLen) {
    if (this.closed || !wasmMemBuffer) return -1;
    const offset = offsetFromBigInt(rawOffset);
    const dstPtr = toPtr(rawDstPtr);
    const len = rawLen >>> 0;
    if (len === 0) return 0;
    if (offset < 0) return -2;

    this._acquireLock();
    try {
      let done = 0;
      while (done < len) {
        const take = Math.min(len - done, this.data.byteLength);
        const rc = this._transact(OPFS_SAB_OP_READ, offset + done, take);
        if (rc !== 0) return rc;
        new Uint8Array(wasmMemBuffer, dstPtr + done, take).set(this.data.subarray(0, take));
        done += take;
      }
      return 0;
    } finally {
      this._releaseLock();
    }
  }

  writeFromWasm(rawOffset, wasmMemBuffer, rawSrcPtr, rawLen) {
    if (this.closed || !wasmMemBuffer) return -1;
    const offset = offsetFromBigInt(rawOffset);
    const srcPtr = toPtr(rawSrcPtr);
    const len = rawLen >>> 0;
    if (len === 0) return 0;
    if (offset < 0) return -2;

    this._acquireLock();
    try {
      let done = 0;
      while (done < len) {
        const take = Math.min(len - done, this.data.byteLength);
        this.data.set(new Uint8Array(wasmMemBuffer, srcPtr + done, take), 0);
        const rc = this._transact(OPFS_SAB_OP_WRITE, offset + done, take);
        if (rc !== 0) return rc;
        done += take;
      }
      return 0;
    } finally {
      this._releaseLock();
    }
  }

  flush() {
    if (this.closed) return -1;
    this._acquireLock();
    try {
      return this._transact(OPFS_SAB_OP_FLUSH, 0, 0);
    } finally {
      this._releaseLock();
    }
  }

  getStats() {
    if (this.closed) return null;
    this._acquireLock();
    try {
      const rc = this._transact(OPFS_SAB_OP_GET_STATS, 0, 0);
      if (rc !== 0) return null;
      const n = Atomics.load(this.ctrl, OPFS_SAB_CTRL_LEN) >>> 0;
      const copy = new Uint8Array(n);
      copy.set(this.data.subarray(0, n));
      return JSON.parse(sabTextDecoder.decode(copy));
    } catch {
      return null;
    } finally {
      this._releaseLock();
    }
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    try {
      const prev = Atomics.exchange(this.ctrl, OPFS_SAB_CTRL_STATE, OPFS_SAB_STATE_SHUTDOWN);
      Atomics.notify(this.ctrl, OPFS_SAB_CTRL_STATE, Infinity);
      if (this.onClose && prev !== OPFS_SAB_STATE_CLOSED) {
        const deadline = performance.now() + 2000;
        while (Atomics.load(this.ctrl, OPFS_SAB_CTRL_STATE) !== OPFS_SAB_STATE_CLOSED) {
          const rem = deadline - performance.now();
          if (rem <= 0) break;
          const cur = Atomics.load(this.ctrl, OPFS_SAB_CTRL_STATE);
          if (cur === OPFS_SAB_STATE_CLOSED) break;
          const wr = Atomics.wait(this.ctrl, OPFS_SAB_CTRL_STATE, cur, Math.min(rem, 50));
          if (wr === "timed-out" && performance.now() >= deadline) break;
        }
      }
    } catch {
      // Ignore shutdown notify/wait errors.
    }
    if (this.onClose) {
      try {
        this.onClose();
      } catch {
        // Ignore worker termination errors.
      }
    }
  }
}
