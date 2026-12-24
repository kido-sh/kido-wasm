/**
 * Content-Addressed 64 KiB RAM Chunk Pool & Versioned Boot Bundle Cache in OPFS (`kido-ram-cas-v1`).
 *
 * Uses a single open `FileSystemSyncAccessHandle` slab (`cas-pool.bin`) plus compact
 * binary index (`cas-index.bin`) so synchronous demand-paging faults (`host_fetch_ram_chunk`)
 * can read cached 64 KiB compressed chunks from local OPFS in ~0.03 ms with zero network I/O,
 * while deduplicating identical chunks across all CPU counts (1c..16c) and RAM sizes (512M..2G).
 *
 * SPDX-License-Identifier: Apache-2.0
 */

import { toUnsharedBytes } from "./mips-hud.js";

export const OPFS_RAM_CAS_DIR = "kido-ram-cas-v1";
const CAS_INDEX_MAGIC = 0x3143524b; // "KRC1"
const CAS_INDEX_HEADER_BYTES = 16;
const CAS_INDEX_ENTRY_BYTES = 24; // hash16 (16) + offset_u32 (4) + len_u32 (4)
const MAX_POOL_BYTES = 192 * 1024 * 1024; // 192 MiB bounded OPFS slab across all configs
const MAX_MEM_LRU_BYTES = 24 * 1024 * 1024; // 24 MiB in-worker hot compressed cache
const MAX_BOOT_BUNDLES = 8;
const BOOT_FILE_PREFIX = "boot-";
const BOOT_FILE_SUFFIX = ".kwsb";

const HEX_CHARS = "0123456789abcdef";

export function bytes16ToHex(bytes, offset = 0) {
  let out = "";
  for (let i = 0; i < 16; i++) {
    const b = bytes[offset + i];
    out += HEX_CHARS[b >> 4] + HEX_CHARS[b & 0x0f];
  }
  return out;
}

export function hexToBytes16(hex) {
  if (typeof hex !== "string" || hex.length !== 32) return null;
  const out = new Uint8Array(16);
  for (let i = 0; i < 16; i++) {
    const hi = parseInt(hex[i * 2], 16);
    const lo = parseInt(hex[i * 2 + 1], 16);
    if (Number.isNaN(hi) || Number.isNaN(lo)) return null;
    out[i] = (hi << 4) | lo;
  }
  return out;
}

/**
 * Decode a serialized Rust `CasChunkEntry` table (24 bytes/entry: `chunk_idx: u32, hash16: [u8;16], comp_bytes: u32`).
 *
 * @param {Uint8Array} bytes
 * @returns {Array<{ chunkIdx: number, hashHex: string, compBytes: number }>}
 */
export function decodeCasTable(bytes) {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength < 24) return [];
  const count = Math.floor(bytes.byteLength / 24);
  const view = new DataView(bytes.buffer, bytes.byteOffset, count * 24);
  const entries = new Array(count);
  for (let i = 0; i < count; i++) {
    const off = i * 24;
    const chunkIdx = view.getUint32(off, true);
    const hashHex = bytes16ToHex(bytes, off + 4);
    const compBytes = view.getUint32(off + 20, true);
    entries[i] = { chunkIdx, hashHex, compBytes };
  }
  return entries;
}

export class OpfsRamCasPool {
  constructor() {
    this.dir = null;
    this.poolHandle = null;
    this.indexHandle = null;
    this.index = new Map(); // hashHex -> { off: number, len: number }
    this.nextOffset = 0;
    this.dirtyEntries = 0;
    this.memLru = new Map(); // hashHex -> Uint8Array
    this.memLruBytes = 0;
    this.ready = false;
  }

  async open(storageOverride = null) {
    if (this.ready) return true;
    try {
      const storage =
        storageOverride ||
        (typeof globalThis !== "undefined" ? globalThis.navigator?.storage : null);
      if (!storage || typeof storage.getDirectory !== "function") {
        return false;
      }
      const root = await storage.getDirectory();
      this.dir = await root.getDirectoryHandle(OPFS_RAM_CAS_DIR, { create: true });

      const poolFh = await this.dir.getFileHandle("cas-pool.bin", { create: true });
      const idxFh = await this.dir.getFileHandle("cas-index.bin", { create: true });
      if (
        typeof poolFh.createSyncAccessHandle !== "function" ||
        typeof idxFh.createSyncAccessHandle !== "function"
      ) {
        this.dir = null;
        return false;
      }
      this.poolHandle = await poolFh.createSyncAccessHandle();
      this.indexHandle = await idxFh.createSyncAccessHandle();
      this._loadIndexSync();
      this.ready = true;
      return true;
    } catch {
      this.close();
      return false;
    }
  }

  _loadIndexSync() {
    this.index.clear();
    this.nextOffset = 0;
    this.dirtyEntries = 0;
    if (!this.poolHandle || !this.indexHandle) return;

    const poolSize = this.poolHandle.getSize();
    const idxSize = this.indexHandle.getSize();
    if (idxSize < CAS_INDEX_HEADER_BYTES) {
      this.poolHandle.truncate(0);
      this.indexHandle.truncate(0);
      return;
    }
    const raw = new Uint8Array(idxSize);
    let readOff = 0;
    while (readOff < idxSize) {
      const n = this.indexHandle.read(raw.subarray(readOff), { at: readOff });
      if (!(n > 0)) break;
      readOff += n;
    }
    if (readOff < CAS_INDEX_HEADER_BYTES) {
      this._resetPoolSync();
      return;
    }
    const view = new DataView(raw.buffer, raw.byteOffset, readOff);
    const magic = view.getUint32(0, true);
    const count = view.getUint32(4, true);
    const recordedEnd = view.getUint32(8, true);
    const expectedSize = CAS_INDEX_HEADER_BYTES + count * CAS_INDEX_ENTRY_BYTES;
    if (
      magic !== CAS_INDEX_MAGIC ||
      expectedSize > readOff ||
      recordedEnd > poolSize ||
      recordedEnd > MAX_POOL_BYTES
    ) {
      this._resetPoolSync();
      return;
    }
    let maxEnd = 0;
    for (let i = 0; i < count; i++) {
      const pos = CAS_INDEX_HEADER_BYTES + i * CAS_INDEX_ENTRY_BYTES;
      const hashHex = bytes16ToHex(raw, pos);
      const off = view.getUint32(pos + 16, true);
      const len = view.getUint32(pos + 20, true);
      if (len === 0 || len > 80 * 1024 || off + len > poolSize) {
        continue;
      }
      this.index.set(hashHex, { off, len });
      if (off + len > maxEnd) maxEnd = off + len;
    }
    this.nextOffset = maxEnd;
  }

  _resetPoolSync() {
    this.index.clear();
    this.nextOffset = 0;
    this.dirtyEntries = 0;
    try {
      this.poolHandle?.truncate(0);
      this.indexHandle?.truncate(0);
    } catch {
      // Ignore reset errors.
    }
  }

  _memPut(hashHex, bytes) {
    if (this.memLru.has(hashHex)) return;
    while (this.memLruBytes + bytes.byteLength > MAX_MEM_LRU_BYTES && this.memLru.size > 0) {
      const oldestKey = this.memLru.keys().next().value;
      const oldestVal = this.memLru.get(oldestKey);
      this.memLru.delete(oldestKey);
      this.memLruBytes -= oldestVal ? oldestVal.byteLength : 0;
    }
    this.memLru.set(hashHex, bytes);
    this.memLruBytes += bytes.byteLength;
  }

  /**
   * Synchronously read a compressed 64 KiB RAM chunk by 32-hex SHA-256 prefix.
   * Returns `Uint8Array` or `null` on miss.
   */
  getSync(hashHex) {
    const memHit = this.memLru.get(hashHex);
    if (memHit) return memHit;

    if (!this.ready || !this.poolHandle) return null;
    const entry = this.index.get(hashHex);
    if (!entry) return null;
    try {
      const buf = new Uint8Array(entry.len);
      let off = 0;
      while (off < entry.len) {
        const n = this.poolHandle.read(buf.subarray(off), { at: entry.off + off });
        if (!(n > 0)) return null;
        off += n;
      }
      this._memPut(hashHex, buf);
      return buf;
    } catch {
      return null;
    }
  }

  /**
   * Synchronously store a compressed 64 KiB RAM chunk into the OPFS CAS slab.
   */
  putSync(hashHex, rawBytes) {
    const safe = toUnsharedBytes(
      rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes),
    );
    if (safe.byteLength === 0 || safe.byteLength > 80 * 1024) return false;
    this._memPut(hashHex, safe);

    if (!this.ready || !this.poolHandle) return false;
    if (this.index.has(hashHex)) return true;

    if (this.nextOffset + safe.byteLength > MAX_POOL_BYTES) {
      this._resetPoolSync();
    }
    try {
      const startOff = this.nextOffset;
      let written = 0;
      while (written < safe.byteLength) {
        const n = this.poolHandle.write(safe.subarray(written), { at: startOff + written });
        if (!(n > 0)) return false;
        written += n;
      }
      this.index.set(hashHex, { off: startOff, len: safe.byteLength });
      this.nextOffset = startOff + safe.byteLength;
      this.dirtyEntries += 1;
      if (this.dirtyEntries >= 64) {
        this.flushIndexSync();
      }
      return true;
    } catch {
      return false;
    }
  }

  flushIndexSync() {
    if (!this.ready || !this.indexHandle || this.dirtyEntries === 0) return;
    try {
      const count = this.index.size;
      const buf = new Uint8Array(CAS_INDEX_HEADER_BYTES + count * CAS_INDEX_ENTRY_BYTES);
      const view = new DataView(buf.buffer);
      view.setUint32(0, CAS_INDEX_MAGIC, true);
      view.setUint32(4, count, true);
      view.setUint32(8, this.nextOffset, true);
      view.setUint32(12, 0, true);
      let pos = CAS_INDEX_HEADER_BYTES;
      for (const [hashHex, entry] of this.index) {
        const h16 = hexToBytes16(hashHex);
        if (!h16) continue;
        buf.set(h16, pos);
        view.setUint32(pos + 16, entry.off, true);
        view.setUint32(pos + 20, entry.len, true);
        pos += CAS_INDEX_ENTRY_BYTES;
      }
      this.indexHandle.truncate(0);
      let off = 0;
      while (off < pos) {
        const n = this.indexHandle.write(buf.subarray(off, pos), { at: off });
        if (!(n > 0)) break;
        off += n;
      }
      this.poolHandle?.flush();
      this.indexHandle.flush();
      this.dirtyEntries = 0;
    } catch {
      // Best-effort index flush.
    }
  }

  /**
   * Read a versioned `boot-*.kwsb` bundle from local OPFS cache (<2 ms).
   */
  async readBootBundle(cacheKey) {
    if (!this.dir) return null;
    const fileName = `${BOOT_FILE_PREFIX}${String(cacheKey).replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 64)}${BOOT_FILE_SUFFIX}`;
    try {
      const fh = await this.dir.getFileHandle(fileName);
      if (typeof fh.createSyncAccessHandle === "function") {
        const access = await fh.createSyncAccessHandle();
        try {
          const size = access.getSize();
          if (!(size > 0)) return null;
          const out = new Uint8Array(size);
          let off = 0;
          while (off < size) {
            const n = access.read(out.subarray(off), { at: off });
            if (!(n > 0)) break;
            off += n;
          }
          return off === size ? out : null;
        } finally {
          access.close();
        }
      }
      const f = await fh.getFile();
      return new Uint8Array(await f.arrayBuffer());
    } catch {
      return null;
    }
  }

  /**
   * Save a versioned `boot-*.kwsb` bundle into OPFS and prune older boot bundles beyond MAX_BOOT_BUNDLES.
   */
  async writeBootBundle(cacheKey, rawBytes) {
    if (!this.dir) return false;
    const safe = toUnsharedBytes(
      rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes),
    );
    const fileName = `${BOOT_FILE_PREFIX}${String(cacheKey).replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 64)}${BOOT_FILE_SUFFIX}`;
    try {
      const fh = await this.dir.getFileHandle(fileName, { create: true });
      if (typeof fh.createSyncAccessHandle === "function") {
        const access = await fh.createSyncAccessHandle();
        try {
          access.truncate(0);
          let off = 0;
          while (off < safe.byteLength) {
            const n = access.write(safe.subarray(off), { at: off });
            if (!(n > 0)) break;
            off += n;
          }
          access.flush();
        } finally {
          access.close();
        }
      }
      await this._pruneOldBootBundles(fileName);
      return true;
    } catch {
      return false;
    }
  }

  async _pruneOldBootBundles(keepName) {
    try {
      if (!this.dir || typeof this.dir.entries !== "function") return;
      const bundles = [];
      for await (const [name] of this.dir.entries()) {
        if (name.startsWith(BOOT_FILE_PREFIX) && name.endsWith(BOOT_FILE_SUFFIX)) {
          bundles.push(name);
        }
      }
      if (bundles.length <= MAX_BOOT_BUNDLES) return;
      let toDrop = bundles.length - MAX_BOOT_BUNDLES;
      for (const name of bundles) {
        if (toDrop <= 0) break;
        if (name === keepName) continue;
        try {
          await this.dir.removeEntry(name);
          toDrop -= 1;
        } catch {
          // Ignore locked entry.
        }
      }
    } catch {
      // Best-effort pruning.
    }
  }

  stats() {
    return {
      ready: this.ready,
      cachedChunks: this.index.size,
      poolBytes: this.nextOffset,
    };
  }

  close() {
    this.flushIndexSync();
    try {
      this.poolHandle?.close();
    } catch {
      // Ignore close error.
    }
    try {
      this.indexHandle?.close();
    } catch {
      // Ignore close error.
    }
    this.poolHandle = null;
    this.indexHandle = null;
    this.ready = false;
  }
}
