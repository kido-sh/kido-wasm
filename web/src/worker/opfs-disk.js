/* OPFS disk chunk cache, synchronous CoW OPFS block store, and asset fetching. */

import { toUnsharedBytes } from "../mips-hud.js";
import { OPFS_SAB_MAILBOX_BYTES, SabOpfsSyncDiskClient } from "../opfs-sync-disk.js";
import { createJspiChunkFetcher } from "../wasm-features.js";
import {
  CHUNK_TEMPLATE_RE,
  COMPRESSION_ID,
  MAX_TOTAL_CHUNKS,
  OPFS_DISK_CACHE_ENTRY_BYTES,
  OPFS_DISK_CACHE_HEADER_BYTES,
  OPFS_DISK_CACHE_MAGIC,
  OPFS_DISK_CACHE_MAX_CHUNKS,
  OPFS_DISK_CACHE_VERSION,
  copyIntoWasm,
  crc32Bytes,
  hashTagHex,
  readLastError,
  safeJoinUrl,
  st,
} from "./state.js";

export class OpfsDiskChunkCache {
  constructor(handle, totalChunks, chunkSize, offsets, lens, crcs, nextWriteOffset, cachedCount) {
    this.handle = handle;
    this.totalChunks = totalChunks;
    this.chunkSize = chunkSize;
    this.offsets = offsets;
    this.lens = lens;
    this.crcs = crcs;
    this.nextWriteOffset = nextWriteOffset;
    this.cachedCount = cachedCount;
    // Non-shared scratch buffers (Safari WebIDL requires non-shared views for SyncAccessHandle).
    this.scratch = new Uint8Array(Math.max(chunkSize + 64, 4096));
    this.entryBuf = new Uint8Array(OPFS_DISK_CACHE_ENTRY_BYTES);
    this.entryView = new DataView(this.entryBuf.buffer);
    this.headerBuf = new Uint8Array(OPFS_DISK_CACHE_HEADER_BYTES);
    this.headerView = new DataView(this.headerBuf.buffer);
    this.closed = false;
  }

  readSync(chunkIdx, dstCap) {
    if (this.closed || chunkIdx >= this.totalChunks) return null;
    const off = this.offsets[chunkIdx];
    const len = this.lens[chunkIdx];
    if (off === 0n || len === 0 || len > dstCap || len > this.scratch.byteLength) {
      return null;
    }
    const target = this.scratch.subarray(0, len);
    const n = this.handle.read(target, { at: Number(off) });
    if (n !== len) return null;
    if (crc32Bytes(target) !== this.crcs[chunkIdx]) {
      // Corrupt / torn entry: invalidate in-memory slot so XHR refreshes it cleanly.
      this.offsets[chunkIdx] = 0n;
      this.lens[chunkIdx] = 0;
      this.crcs[chunkIdx] = 0;
      return null;
    }
    return target;
  }

  writeSync(chunkIdx, data) {
    if (this.closed || chunkIdx >= this.totalChunks) return;
    const len = data.byteLength;
    if (len === 0 || len > this.scratch.byteLength) return;
    // Copy into non-shared scratch if needed for strict Safari WebIDL compliance.
    const writeView = this.scratch.subarray(0, len);
    writeView.set(data);
    const crc = crc32Bytes(writeView);
    const off = this.nextWriteOffset;
    const written = this.handle.write(writeView, { at: off });
    if (written !== len) return;

    const wasAbsent = this.offsets[chunkIdx] === 0n;
    const nextOff = off + len;
    this.entryView.setBigUint64(0, BigInt(off), true);
    this.entryView.setUint32(8, len >>> 0, true);
    this.entryView.setUint32(12, crc >>> 0, true);
    const dirPos = OPFS_DISK_CACHE_HEADER_BYTES + chunkIdx * OPFS_DISK_CACHE_ENTRY_BYTES;
    if (this.handle.write(this.entryBuf, { at: dirPos }) !== OPFS_DISK_CACHE_ENTRY_BYTES) {
      return;
    }

    const newCount = wasAbsent ? this.cachedCount + 1 : this.cachedCount;
    this.headerView.setUint32(0, OPFS_DISK_CACHE_MAGIC, true);
    this.headerView.setUint32(4, OPFS_DISK_CACHE_VERSION, true);
    this.headerView.setUint32(8, this.totalChunks >>> 0, true);
    this.headerView.setUint32(12, this.chunkSize >>> 0, true);
    this.headerView.setBigUint64(16, BigInt(nextOff), true);
    this.headerView.setUint32(24, newCount >>> 0, true);
    this.headerView.setUint32(28, 0, true);
    this.handle.write(this.headerBuf, { at: 0 });

    this.offsets[chunkIdx] = BigInt(off);
    this.lens[chunkIdx] = len >>> 0;
    this.crcs[chunkIdx] = crc >>> 0;
    this.nextWriteOffset = nextOff;
    this.cachedCount = newCount;
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    try {
      this.handle.flush();
    } catch {
      // Ignore flush errors on teardown.
    }
    try {
      this.handle.close();
    } catch {
      // Ignore close errors on teardown.
    }
  }
}

export function closeOpfsDiskCache() {
  if (st.opfsDiskCache) {
    st.opfsDiskCache.close();
    st.opfsDiskCache = null;
  }
}

export async function pruneOldDiskCaches(dir, keepName) {
  try {
    if (typeof dir.entries !== "function") return;
    const stale = [];
    for await (const [name] of dir.entries()) {
      if (name.startsWith("disk-chunks-") && name.endsWith(".kdc") && name !== keepName) {
        stale.push(name);
      }
    }
    // Keep at most 1 other cache file (e.g. default + EMLX profiles) so switching profiles stays warm.
    if (stale.length > 1) {
      for (const oldName of stale.slice(0, stale.length - 1)) {
        try {
          await dir.removeEntry(oldName);
        } catch {
          // Ignore if another tab/worker holds a lock on an older cache file.
        }
      }
    }
  } catch {
    // Best-effort cleanup only.
  }
}

export async function openOpfsDiskChunkCache(baseUrl, diskManifest, manifestEtag) {
  closeOpfsDiskCache();
  const totalChunks = Number(diskManifest.totalChunks || 0);
  const chunkSize = Number(diskManifest.chunkSize || 0);
  if (
    !Number.isInteger(totalChunks) ||
    totalChunks <= 0 ||
    totalChunks > OPFS_DISK_CACHE_MAX_CHUNKS ||
    !Number.isInteger(chunkSize) ||
    chunkSize <= 0
  ) {
    return null;
  }
  try {
    const dir = await openOpfsRoot();
    if (!dir) return null;
    const identity = [
      baseUrl.pathname,
      diskManifest.totalBytes,
      chunkSize,
      totalChunks,
      diskManifest.presentCount || 0,
      diskManifest.packedBytes || 0,
      diskManifest.compression || "",
      diskManifest.sha256 || "",
      manifestEtag || "",
    ].join("|");
    const fileName = `disk-chunks-${hashTagHex(identity)}.kdc`;
    const fh = await dir.getFileHandle(fileName, { create: true });
    if (typeof fh.createSyncAccessHandle !== "function") {
      return null;
    }
    const handle = await fh.createSyncAccessHandle();
    const dirBytes = totalChunks * OPFS_DISK_CACHE_ENTRY_BYTES;
    const dataStart = OPFS_DISK_CACHE_HEADER_BYTES + dirBytes;
    const offsets = new BigUint64Array(totalChunks);
    const lens = new Uint32Array(totalChunks);
    const crcs = new Uint32Array(totalChunks);
    let nextWriteOffset = dataStart;
    let cachedCount = 0;

    const fileSize = handle.getSize();
    let validExisting = false;
    if (fileSize >= dataStart) {
      const hdr = new Uint8Array(OPFS_DISK_CACHE_HEADER_BYTES);
      if (handle.read(hdr, { at: 0 }) === OPFS_DISK_CACHE_HEADER_BYTES) {
        const hv = new DataView(hdr.buffer);
        const magic = hv.getUint32(0, true);
        const ver = hv.getUint32(4, true);
        const fChunks = hv.getUint32(8, true);
        const fChunkSize = hv.getUint32(12, true);
        const fNext = Number(hv.getBigUint64(16, true));
        const fCount = hv.getUint32(24, true);
        if (
          magic === OPFS_DISK_CACHE_MAGIC &&
          ver === OPFS_DISK_CACHE_VERSION &&
          fChunks === totalChunks &&
          fChunkSize === chunkSize &&
          fNext >= dataStart &&
          fNext <= fileSize
        ) {
          const dirBuf = new Uint8Array(dirBytes);
          if (handle.read(dirBuf, { at: OPFS_DISK_CACHE_HEADER_BYTES }) === dirBytes) {
            const dv = new DataView(dirBuf.buffer);
            for (let i = 0; i < totalChunks; i++) {
              const base = i * OPFS_DISK_CACHE_ENTRY_BYTES;
              const off = dv.getBigUint64(base, true);
              const len = dv.getUint32(base + 8, true);
              const crc = dv.getUint32(base + 12, true);
              if (off >= BigInt(dataStart) && Number(off) + len <= fNext && len > 0) {
                offsets[i] = off;
                lens[i] = len;
                crcs[i] = crc;
              }
            }
            nextWriteOffset = fNext;
            cachedCount = fCount;
            validExisting = true;
          }
        }
      }
    }

    if (!validExisting) {
      handle.truncate(0);
      const initBuf = new Uint8Array(dataStart);
      const hv = new DataView(initBuf.buffer);
      hv.setUint32(0, OPFS_DISK_CACHE_MAGIC, true);
      hv.setUint32(4, OPFS_DISK_CACHE_VERSION, true);
      hv.setUint32(8, totalChunks >>> 0, true);
      hv.setUint32(12, chunkSize >>> 0, true);
      hv.setBigUint64(16, BigInt(dataStart), true);
      hv.setUint32(24, 0, true);
      hv.setUint32(28, 0, true);
      handle.write(initBuf, { at: 0 });
      handle.flush();
      nextWriteOffset = dataStart;
      cachedCount = 0;
    }

    st.opfsDiskCache = new OpfsDiskChunkCache(
      handle,
      totalChunks,
      chunkSize,
      offsets,
      lens,
      crcs,
      nextWriteOffset,
      cachedCount,
    );
    void pruneOldDiskCaches(dir, fileName);
    return st.opfsDiskCache;
  } catch {
    // Clean fallback to XHR if OPFS is unavailable or locked by another worker/tab.
    st.opfsDiskCache = null;
    return null;
  }
}

export function fetchUrlSyncArrayBuffer(url) {
  const xhr = new XMLHttpRequest();
  xhr.open("GET", url, false);
  xhr.responseType = "arraybuffer";
  xhr.send(null);
  if (xhr.status < 200 || xhr.status >= 300 || !xhr.response) {
    return null;
  }
  return new Uint8Array(xhr.response);
}

export function hostSyncDiskRead(rawOffset, rawDstPtr, rawLen) {
  if (!st.opfsSyncDisk || !st.wasmMemory) return -1;
  try {
    return st.opfsSyncDisk.readIntoWasm(rawOffset, st.wasmMemory.buffer, rawDstPtr, rawLen);
  } catch {
    return -9;
  }
}

export function hostSyncDiskWrite(rawOffset, rawSrcPtr, rawLen) {
  if (!st.opfsSyncDisk || !st.wasmMemory) return -1;
  try {
    return st.opfsSyncDisk.writeFromWasm(rawOffset, st.wasmMemory.buffer, rawSrcPtr, rawLen);
  } catch {
    return -9;
  }
}

export function hostSyncDiskFlush() {
  if (!st.opfsSyncDisk) return -1;
  try {
    return st.opfsSyncDisk.flush();
  } catch {
    return -9;
  }
}

export function hostExtraDiskRead(diskId, rawOffset, rawDstPtr, rawLen) {
  const disk = st.opfsExtraDisks.get(diskId >>> 0);
  if (!disk || !st.wasmMemory) return -1;
  try {
    return disk.readIntoWasm(rawOffset, st.wasmMemory.buffer, rawDstPtr, rawLen);
  } catch {
    return -9;
  }
}

export function hostExtraDiskWrite(diskId, rawOffset, rawSrcPtr, rawLen) {
  const disk = st.opfsExtraDisks.get(diskId >>> 0);
  if (!disk || !st.wasmMemory) return -1;
  try {
    return disk.writeFromWasm(rawOffset, st.wasmMemory.buffer, rawSrcPtr, rawLen);
  } catch {
    return -9;
  }
}

export function hostExtraDiskFlush(diskId) {
  const disk = st.opfsExtraDisks.get(diskId >>> 0);
  if (!disk) return -1;
  try {
    return disk.flush();
  } catch {
    return -9;
  }
}

export function closeOpfsSyncDisk() {
  if (st.opfsSyncDisk) {
    st.opfsSyncDisk.close();
    st.opfsSyncDisk = null;
  }
  if (st.opfsDiskWorker) {
    try {
      st.opfsDiskWorker.terminate();
    } catch {
      // Ignore worker terminate errors.
    }
    st.opfsDiskWorker = null;
  }
  st.opfsDiskSab = null;
  for (const extraDisk of st.opfsExtraDisks.values()) {
    try {
      extraDisk.close();
    } catch {
      // Ignore extra disk close errors.
    }
  }
  st.opfsExtraDisks.clear();
  for (const extraWorker of st.opfsExtraDiskWorkers) {
    try {
      extraWorker.terminate();
    } catch {
      // Ignore extra disk worker terminate errors.
    }
  }
  st.opfsExtraDiskWorkers.length = 0;
  st.opfsExtraDiskSabs.length = 0;
}

export async function openSmpOpfsSyncDisk({
  fileName,
  totalBytes,
  readOnly,
  diskFile,
  diskUrl,
  reset,
  directLocalFile = false,
}) {
  const sab = new SharedArrayBuffer(OPFS_SAB_MAILBOX_BYTES);
  const w = new Worker(new URL("../opfs-disk-worker.js", import.meta.url), {
    type: "module",
  });
  await new Promise((resolve, reject) => {
    const onMsg = (ev) => {
      const m = ev.data;
      if (m?.type === "ready") {
        w.removeEventListener("message", onMsg);
        w.removeEventListener("error", onErr);
        resolve();
      } else if (m?.type === "error") {
        w.removeEventListener("message", onMsg);
        w.removeEventListener("error", onErr);
        reject(new Error(m.message || "opfs-disk-worker init failed"));
      }
    };
    const onErr = (err) => {
      w.removeEventListener("message", onMsg);
      w.removeEventListener("error", onErr);
      reject(new Error(err.message || "opfs-disk-worker crashed"));
    };
    w.addEventListener("message", onMsg);
    w.addEventListener("error", onErr);
    w.postMessage({
      type: "init",
      diskSab: sab,
      fileName,
      totalBytes,
      readOnly: Boolean(readOnly),
      diskFile: diskFile || null,
      diskUrl: diskUrl || null,
      reset: Boolean(reset),
      directLocalFile: Boolean(directLocalFile),
    });
  });
  st.opfsDiskWorker = w;
  st.opfsDiskSab = sab;
  return new SabOpfsSyncDiskClient(sab, () => {
    if (st.opfsDiskWorker === w) {
      try {
        w.terminate();
      } catch {
        // Ignore terminate error.
      }
      st.opfsDiskWorker = null;
      st.opfsDiskSab = null;
    }
  });
}

export async function openSmpExtraOpfsSyncDisk({
  diskId,
  fileName,
  totalBytes,
  readOnly,
  diskFile,
  diskUrl,
  reset,
  directLocalFile = false,
}) {
  const sab = new SharedArrayBuffer(OPFS_SAB_MAILBOX_BYTES);
  const w = new Worker(new URL("../opfs-disk-worker.js", import.meta.url), {
    type: "module",
  });
  await new Promise((resolve, reject) => {
    const onMsg = (ev) => {
      const m = ev.data;
      if (m?.type === "ready") {
        w.removeEventListener("message", onMsg);
        w.removeEventListener("error", onErr);
        resolve();
      } else if (m?.type === "error") {
        w.removeEventListener("message", onMsg);
        w.removeEventListener("error", onErr);
        reject(new Error(m.message || "opfs-disk-worker init failed"));
      }
    };
    const onErr = (err) => {
      w.removeEventListener("message", onMsg);
      w.removeEventListener("error", onErr);
      reject(new Error(err.message || "opfs-disk-worker crashed"));
    };
    w.addEventListener("message", onMsg);
    w.addEventListener("error", onErr);
    w.postMessage({
      type: "init",
      diskSab: sab,
      fileName,
      totalBytes,
      readOnly: Boolean(readOnly),
      diskFile: diskFile || null,
      diskUrl: diskUrl || null,
      reset: Boolean(reset),
      directLocalFile: Boolean(directLocalFile),
    });
  });
  st.opfsExtraDiskWorkers.push(w);
  st.opfsExtraDiskSabs.push({ diskId: diskId >>> 0, sab });
  const client = new SabOpfsSyncDiskClient(sab, () => {
    try {
      w.terminate();
    } catch {
      // Ignore extra disk worker terminate error.
    }
  });
  st.opfsExtraDisks.set(diskId >>> 0, client);
  return client;
}

export async function fetchUrlAsyncBytes(url) {
  const res = await fetch(url);
  if (!res.ok) return null;
  return new Uint8Array(await res.arrayBuffer());
}

export const hostFetchDiskChunk = createJspiChunkFetcher({
  readCacheSync: (chunkIdx, dstCap) => (st.opfsDiskCache ? st.opfsDiskCache.readSync(chunkIdx, dstCap) : null),
  writeCacheSync: (chunkIdx, data) => {
    if (st.opfsDiskCache) st.opfsDiskCache.writeSync(chunkIdx, data);
  },
  resolveUrl: (chunkIdx) => {
    if (!st.diskBaseUrl) return null;
    const rel = st.chunkPathTemplate.replace("{idx}", String(chunkIdx));
    return safeJoinUrl(st.diskBaseUrl, rel);
  },
  fetchAsync: fetchUrlAsyncBytes,
  fetchSync: fetchUrlSyncArrayBuffer,
  getMemoryBuffer: () => (st.wasmMemory ? st.wasmMemory.buffer : null),
  canSuspend: () => st.jspiEnabled && st.stepInFlight,
  onCacheHit: (_len, elapsedMs) => {
    st.opfsDiskHits++;
    st.opfsHitTotalMs += elapsedMs;
  },
  onNetworkMiss: (_len, elapsedMs, viaJspi) => {
    st.opfsDiskMisses++;
    st.xhrMissTotalMs += elapsedMs;
    if (viaJspi) st.jspiDiskMisses++;
  },
});

export async function openOpfsRoot() {
  try {
    if (!self.navigator?.storage?.getDirectory) return null;
    const root = await self.navigator.storage.getDirectory();
    return await root.getDirectoryHandle("kido-wasm-cache-v1", { create: true });
  } catch {
    return null;
  }
}

export async function readOpfsAsset(key, expectedBytes) {
  try {
    const dir = await openOpfsRoot();
    if (!dir) return null;
    const fh = await dir.getFileHandle(key);
    const file = await fh.getFile();
    if (expectedBytes > 0 && file.size !== expectedBytes) {
      return null;
    }
    return new Uint8Array(await file.arrayBuffer());
  } catch {
    return null;
  }
}

export async function writeOpfsAsset(key, bytes) {
  try {
    const dir = await openOpfsRoot();
    if (!dir) return;
    const safeBytes = toUnsharedBytes(bytes);
    const fh = await dir.getFileHandle(key, { create: true });
    if (typeof fh.createSyncAccessHandle === "function") {
      const access = await fh.createSyncAccessHandle();
      try {
        access.truncate(0);
        access.write(safeBytes, { at: 0 });
        access.flush();
      } finally {
        access.close();
      }
      return;
    }
    if (typeof fh.createWritable === "function") {
      const w = await fh.createWritable();
      await w.write(safeBytes);
      await w.close();
    }
  } catch {
    // OPFS caching is best-effort.
  }
}

export async function fetchBinaryWithProgress(url, cacheKey, expectedBytes, label, options = {}) {
  const awaitCacheWrite = Boolean(options?.awaitCacheWrite);
  if (cacheKey) {
    const cached = await readOpfsAsset(cacheKey, expectedBytes);
    if (cached) {
      self.postMessage({
        type: "progress",
        label,
        loaded: cached.byteLength,
        total: cached.byteLength,
        cached: true,
      });
      return { bytes: cached, cached: true };
    }
  }

  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${url}`);
  }
  const hasContentEncoding = Boolean(res.headers.get("content-encoding"));
  const headerLen = hasContentEncoding ? 0 : Number(res.headers.get("content-length") || 0);
  let total = Math.max(headerLen, expectedBytes || 0);

  if (!res.body) {
    const buf = new Uint8Array(await res.arrayBuffer());
    self.postMessage({
      type: "progress",
      label,
      loaded: buf.byteLength,
      total: Math.max(total, buf.byteLength),
      cached: false,
    });
    if (cacheKey) {
      if (awaitCacheWrite) {
        await writeOpfsAsset(cacheKey, buf);
      } else {
        void writeOpfsAsset(cacheKey, buf);
      }
    }
    return { bytes: buf, cached: false };
  }

  const reader = res.body.getReader();
  // Pre-allocate a single buffer when Content-Length (or expected uncompressed size
  // for Content-Encoding: gzip assets) is known so large downloads avoid doubling peak heap.
  const initialCap = expectedBytes > 0 ? Math.max(headerLen, expectedBytes) : headerLen;
  let prealloc = initialCap > 0 ? new Uint8Array(initialCap) : null;
  let chunks = prealloc ? null : [];
  let loaded = 0;
  let lastEmit = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (prealloc) {
      if (loaded + value.byteLength <= prealloc.byteLength) {
        prealloc.set(value, loaded);
      } else {
        chunks = [prealloc.subarray(0, loaded), value];
        prealloc = null;
      }
    } else {
      chunks.push(value);
    }
    loaded += value.byteLength;
    if (loaded > total) {
      total = loaded;
    }
    const now = performance.now();
    if (now - lastEmit >= 50 || (total > 0 && loaded >= total)) {
      lastEmit = now;
      self.postMessage({
        type: "progress",
        label,
        loaded,
        total: total || loaded,
        cached: false,
      });
    }
  }

  let merged;
  if (prealloc) {
    merged = loaded === prealloc.byteLength ? prealloc : prealloc.slice(0, loaded);
    prealloc = null;
  } else {
    merged = new Uint8Array(loaded);
    let off = 0;
    for (const c of chunks) {
      merged.set(c, off);
      off += c.byteLength;
    }
    chunks.length = 0;
  }
  self.postMessage({
    type: "progress",
    label,
    loaded,
    total: total || loaded,
    cached: false,
  });
  if (cacheKey) {
    if (awaitCacheWrite) {
      await writeOpfsAsset(cacheKey, merged);
    } else {
      void writeOpfsAsset(cacheKey, merged);
    }
  }
  return { bytes: merged, cached: false };
}

export async function configureDiskFromManifest(diskManifest, baseUrl, manifestEtag = "") {
  st.diskBaseUrl = baseUrl;
  st.opfsDiskHits = 0;
  st.opfsDiskMisses = 0;
  st.opfsHitTotalMs = 0;
  st.xhrMissTotalMs = 0;
  const tpl = diskManifest.chunkPathTemplate || "chunks/{idx}.bin";
  if (
    typeof tpl !== "string" ||
    !CHUNK_TEMPLATE_RE.test(tpl) ||
    tpl.startsWith("/") ||
    tpl.includes("..")
  ) {
    throw new Error(`Invalid chunkPathTemplate '${tpl}'`);
  }
  // Probe template with index 0 to ensure safeJoinUrl accepts it.
  safeJoinUrl(baseUrl, tpl.replace("{idx}", "0"));
  st.chunkPathTemplate = tpl;

  const compId = COMPRESSION_ID[diskManifest.compression];
  if (compId === undefined) {
    throw new Error(`Unsupported disk chunk compression '${diskManifest.compression}'`);
  }
  const totalChunks = Number(diskManifest.totalChunks);
  if (!Number.isInteger(totalChunks) || totalChunks <= 0 || totalChunks > MAX_TOTAL_CHUNKS) {
    throw new Error(`Invalid totalChunks ${diskManifest.totalChunks}`);
  }
  await openOpfsDiskChunkCache(baseUrl, diskManifest, manifestEtag);

  const bitmapLen = Math.ceil(totalChunks / 8);
  const bitmap = new Uint8Array(bitmapLen);
  const presentList = Array.isArray(diskManifest.presentChunks) ? diskManifest.presentChunks : [];
  for (const idx of presentList) {
    if (!Number.isInteger(idx) || idx < 0 || idx >= totalChunks) {
      throw new Error(`Invalid chunk index ${idx} in disk manifest`);
    }
    bitmap[idx >>> 3] |= 1 << (idx & 7);
  }
  const bmpPtr = copyIntoWasm(bitmap);
  try {
    const rc = st.wasmExports.vm_configure_disk(
      BigInt(diskManifest.totalBytes),
      diskManifest.chunkSize >>> 0,
      compId >>> 0,
      bmpPtr,
      bitmap.byteLength,
    );
    if (rc !== 0) {
      throw new Error(`vm_configure_disk failed: ${readLastError()}`);
    }
  } finally {
    st.wasmExports.wasm_dealloc(bmpPtr, bitmap.byteLength);
  }
}
