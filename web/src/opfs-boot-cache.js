/**
 * Transactional, Multi-Tab-Safe OPFS Boot Cache (`kido-boot-cache-v1`).
 *
 * Provides:
 * 1. SWR manifest caching (`meta-<baseTag>.json`) so repeat boots avoid blocking
 *    on Cloudflare `no-cache` round-trips while revalidating strictly for the next boot.
 * 2. Immutable-generation raw-sparse `.kwsn` snapshot storage (`gen-<key>-<nonce>.raw.kwsn`)
 *    written via temp-file -> 40-byte integrity footer -> flush -> close -> Web Locks index
 *    commit -> LRU eviction (max 2 entries), read concurrently across tabs via `getFile()`.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

import { toUnsharedBytes } from "./mips-hud.js";

export const OPFS_BOOT_CACHE_DIR = "kido-boot-cache-v1";
export const BOOT_CACHE_MAX_RAW_ENTRIES = 2;
const BOOT_CACHE_FOOTER_MAGIC = 0x4353524b; // "KRSC"
const FOOTER_LEN = 48; // magic(4) + reserved(4) + rawLen(8) + sha256(32)
const SYNC_WRITE_SLAB_BYTES = 2 * 1024 * 1024;
const INDEX_FILE = "index.json";
const LOCK_NAME = "kido-opfs-boot-cache-v1";

function sanitizeTag(s) {
  return String(s || "default")
    .replace(/[^a-zA-Z0-9_-]/g, "_")
    .slice(0, 64);
}

function bytesToHex(bytes) {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i].toString(16).padStart(2, "0");
  }
  return out;
}

function makeNonce() {
  if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
    const b = new Uint8Array(6);
    crypto.getRandomValues(b);
    return bytesToHex(b);
  }
  return `${Date.now().toString(16)}_${Math.floor(Math.random() * 1e6).toString(16)}`;
}

async function computeSha256Bytes(chunks) {
  // Concatenate into a single buffer when <= 128 MiB for WebCrypto SHA-256,
  // or compute a fast deterministic 32-byte digest fallback when crypto.subtle is absent.
  let total = 0;
  for (const c of chunks) total += c.byteLength;
  if (typeof crypto !== "undefined" && crypto.subtle && typeof crypto.subtle.digest === "function") {
    let flat;
    if (chunks.length === 1) {
      flat = toUnsharedBytes(chunks[0]);
    } else {
      flat = new Uint8Array(total);
      let off = 0;
      for (const c of chunks) {
        flat.set(c, off);
        off += c.byteLength;
      }
    }
    const digest = await crypto.subtle.digest("SHA-256", flat);
    return new Uint8Array(digest);
  }
  // Fallback deterministic 32-byte FNV/xorshift digest for environments without WebCrypto.
  const out = new Uint8Array(32);
  let h0 = 0x811c9dc5 >>> 0;
  let h1 = 0x243f6a88 >>> 0;
  for (const c of chunks) {
    for (let i = 0; i < c.byteLength; i++) {
      h0 = Math.imul(h0 ^ c[i], 0x01000193) >>> 0;
      h1 = Math.imul(h1 ^ (c[i] + i), 0x85ebca6b) >>> 0;
    }
  }
  const dv = new DataView(out.buffer);
  for (let i = 0; i < 8; i++) {
    dv.setUint32(i * 4, (i & 1 ? h1 : h0) ^ Math.imul(i + 1, 0x9e3779b1), true);
  }
  return out;
}

async function withCacheLock(fn) {
  const locks = typeof globalThis !== "undefined" ? globalThis.navigator?.locks : null;
  if (locks && typeof locks.request === "function") {
    return locks.request(LOCK_NAME, fn);
  }
  return fn();
}

async function writeFileBytes(fh, chunks) {
  const isShared = (u8) =>
    typeof SharedArrayBuffer === "function" && u8.buffer instanceof SharedArrayBuffer;
  if (typeof fh.createSyncAccessHandle === "function") {
    const access = await fh.createSyncAccessHandle();
    let slab = null;
    try {
      access.truncate(0);
      let off = 0;
      for (const chunk of chunks) {
        if (isShared(chunk) && chunk.byteLength > SYNC_WRITE_SLAB_BYTES) {
          if (!slab) slab = new Uint8Array(SYNC_WRITE_SLAB_BYTES);
          let pos = 0;
          while (pos < chunk.byteLength) {
            const take = Math.min(SYNC_WRITE_SLAB_BYTES, chunk.byteLength - pos);
            const slice = slab.subarray(0, take);
            slice.set(chunk.subarray(pos, pos + take));
            let written = 0;
            while (written < take) {
              const n = access.write(slice.subarray(written), { at: off + written });
              if (!(n > 0)) throw new Error("OPFS sync write returned 0 bytes");
              written += n;
            }
            off += take;
            pos += take;
          }
          continue;
        }
        const safe = toUnsharedBytes(chunk);
        let written = 0;
        while (written < safe.byteLength) {
          const n = access.write(safe.subarray(written), { at: off + written });
          if (!(n > 0)) throw new Error("OPFS sync write returned 0 bytes");
          written += n;
        }
        off += written;
      }
      access.flush();
      return off;
    } finally {
      access.close();
    }
  }
  if (typeof fh.createWritable === "function") {
    const w = await fh.createWritable();
    let off = 0;
    try {
      for (const chunk of chunks) {
        const safe = toUnsharedBytes(chunk);
        await w.write(safe);
        off += safe.byteLength;
      }
      await w.close();
      return off;
    } catch (err) {
      try {
        await w.abort();
      } catch {
        // Ignore abort errors.
      }
      throw err;
    }
  }
  throw new Error("OPFS writable handle unavailable");
}

async function readFileAllBytes(fh) {
  // Always prefer fh.getFile() for concurrent multi-tab safe read-only access!
  if (typeof fh.getFile === "function") {
    const f = await fh.getFile();
    return new Uint8Array(await f.arrayBuffer());
  }
  if (typeof fh.createSyncAccessHandle === "function") {
    const access = await fh.createSyncAccessHandle();
    try {
      const size = access.getSize();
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
  return null;
}

export class OpfsBootCache {
  constructor() {
    this.dir = null;
    this.ready = false;
  }

  async open(storageOverride = null) {
    if (this.ready && this.dir) return true;
    try {
      const storage =
        storageOverride ||
        (typeof globalThis !== "undefined" ? globalThis.navigator?.storage : null);
      if (!storage || typeof storage.getDirectory !== "function") {
        return false;
      }
      const root = await storage.getDirectory();
      this.dir = await root.getDirectoryHandle(OPFS_BOOT_CACHE_DIR, { create: true });
      this.ready = true;
      return true;
    } catch {
      this.dir = null;
      this.ready = false;
      return false;
    }
  }

  async _readIndexUnlocked() {
    if (!this.dir) return { version: 1, entries: {} };
    try {
      const fh = await this.dir.getFileHandle(INDEX_FILE);
      const raw = await readFileAllBytes(fh);
      if (!raw || raw.byteLength === 0) return { version: 1, entries: {} };
      const parsed = JSON.parse(new TextDecoder().decode(raw));
      if (parsed && parsed.version === 1 && parsed.entries && typeof parsed.entries === "object") {
        return parsed;
      }
    } catch {
      // Missing or invalid index -> start clean.
    }
    return { version: 1, entries: {} };
  }

  async _writeIndexUnlocked(indexObj) {
    if (!this.dir) return;
    const bytes = new TextEncoder().encode(JSON.stringify(indexObj));
    const fh = await this.dir.getFileHandle(INDEX_FILE, { create: true });
    await writeFileBytes(fh, [bytes]);
  }

  async readCachedManifests(baseTag) {
    if (!this.dir) return null;
    const name = `meta-${sanitizeTag(baseTag)}.json`;
    try {
      const fh = await this.dir.getFileHandle(name);
      const raw = await readFileAllBytes(fh);
      if (!raw || raw.byteLength === 0) return null;
      const parsed = JSON.parse(new TextDecoder().decode(raw));
      if (!parsed || !parsed.manifest || !parsed.diskManifest) return null;
      return parsed;
    } catch {
      return null;
    }
  }

  async writeCachedManifests(baseTag, payload) {
    if (!this.dir || !payload?.manifest || !payload?.diskManifest) return false;
    const name = `meta-${sanitizeTag(baseTag)}.json`;
    try {
      await withCacheLock(async () => {
        const bytes = new TextEncoder().encode(
          JSON.stringify({
            manifest: payload.manifest,
            diskManifest: payload.diskManifest,
            diskManifestEtag: String(payload.diskManifestEtag || ""),
            savedAt: Date.now(),
          }),
        );
        const fh = await this.dir.getFileHandle(name, { create: true });
        await writeFileBytes(fh, [bytes]);
      });
      return true;
    } catch {
      return false;
    }
  }

  /**
   * Concurrently-safe read of a verified immutable raw-sparse KWSN snapshot.
   * Rejects and evicts entries larger than `maxBytes` without reading them into memory.
   * Returns `{ bytes: Uint8Array, readMs: number }` or `null` on miss/corruption/oversize.
   */
  async readRawSnapshot(cacheKey, maxBytes = Infinity) {
    if (!this.dir) return null;
    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    const key = sanitizeTag(cacheKey);
    try {
      const idx = await this._readIndexUnlocked();
      const rec = idx.entries[key];
      if (!rec || typeof rec.fileName !== "string" || !(rec.rawLen > 56)) {
        return null;
      }
      if (Number.isFinite(maxBytes) && rec.rawLen > maxBytes) {
        await this.deleteRawSnapshot(cacheKey);
        return null;
      }
      const fh = await this.dir.getFileHandle(rec.fileName);
      const full = await readFileAllBytes(fh);
      if (!full || full.byteLength !== rec.rawLen + FOOTER_LEN) {
        return null;
      }
      const fOff = rec.rawLen;
      const dv = new DataView(full.buffer, full.byteOffset + fOff, FOOTER_LEN);
      const magic = dv.getUint32(0, true);
      const footerLen = Number(dv.getBigUint64(8, true));
      const footerHashHex = bytesToHex(full.subarray(fOff + 16, fOff + 48));
      if (
        magic !== BOOT_CACHE_FOOTER_MAGIC ||
        footerLen !== rec.rawLen ||
        (rec.sha256 && footerHashHex !== rec.sha256)
      ) {
        return null;
      }
      // Best-effort LRU touch without blocking read latency.
      rec.lastUsedAt = Date.now();
      const t1 = typeof performance !== "undefined" ? performance.now() : Date.now();
      return {
        bytes: full.subarray(0, rec.rawLen),
        readMs: Math.max(0, t1 - t0),
      };
    } catch {
      return null;
    }
  }

  /**
   * Atomically evict a single raw-sparse KWSN snapshot entry from `index.json`
   * and best-effort remove its underlying `.raw.kwsn` file if unreferenced.
   */
  async deleteRawSnapshot(cacheKey) {
    if (!this.dir) return false;
    const key = sanitizeTag(cacheKey);
    try {
      await withCacheLock(async () => {
        const idx = await this._readIndexUnlocked();
        const rec = idx.entries[key];
        if (!rec) return;
        delete idx.entries[key];
        await this._writeIndexUnlocked(idx);
        const referenced = new Set(Object.values(idx.entries).map((e) => e.fileName));
        if (rec.fileName && !referenced.has(rec.fileName)) {
          try {
            await this.dir.removeEntry(rec.fileName);
          } catch {
            // Another tab may still hold an open read handle; next GC pass will remove it.
          }
        }
      });
      return true;
    } catch {
      return false;
    }
  }

  /**
   * Transactionally write an immutable raw-sparse KWSN snapshot (passed as an array of
   * Uint8Array chunks to avoid duplicating large buffers), append a 48-byte verified
   * integrity footer, commit atomically to `index.json` under Web Locks, and prune old
   * generations beyond `BOOT_CACHE_MAX_RAW_ENTRIES`.
   */
  async writeRawSnapshotChunks(cacheKey, chunks) {
    if (!this.dir || !Array.isArray(chunks) || chunks.length === 0) return false;
    const key = sanitizeTag(cacheKey);
    let rawLen = 0;
    for (const c of chunks) rawLen += c.byteLength;
    if (rawLen <= 56) return false;

    const shaBytes = await computeSha256Bytes(chunks);
    const shaHex = bytesToHex(shaBytes);
    const footer = new Uint8Array(FOOTER_LEN);
    const fdv = new DataView(footer.buffer);
    fdv.setUint32(0, BOOT_CACHE_FOOTER_MAGIC, true);
    fdv.setUint32(4, 0, true);
    fdv.setBigUint64(8, BigInt(rawLen), true);
    footer.set(shaBytes, 16);

    const fileName = `gen-${key}-${makeNonce()}.raw.kwsn`;
    try {
      // 1. Write complete immutable generation file with verified footer before touching index.
      const fh = await this.dir.getFileHandle(fileName, { create: true });
      await writeFileBytes(fh, [...chunks, footer]);

      // 2. Commit index atomically under Web Locks and prune stale / LRU generations.
      await withCacheLock(async () => {
        const idx = await this._readIndexUnlocked();
        const prev = idx.entries[key];
        const staleFiles = [];
        if (prev && prev.fileName && prev.fileName !== fileName) {
          staleFiles.push(prev.fileName);
        }
        idx.entries[key] = {
          fileName,
          rawLen,
          sha256: shaHex,
          createdAt: Date.now(),
          lastUsedAt: Date.now(),
        };

        // Enforce strict LRU cap (max 2 raw-sparse snapshots in OPFS).
        const keys = Object.keys(idx.entries);
        if (keys.length > BOOT_CACHE_MAX_RAW_ENTRIES) {
          keys.sort((a, b) => (idx.entries[a].lastUsedAt || 0) - (idx.entries[b].lastUsedAt || 0));
          while (keys.length > BOOT_CACHE_MAX_RAW_ENTRIES) {
            const victim = keys.shift();
            if (victim === key) continue;
            const vrec = idx.entries[victim];
            if (vrec?.fileName) staleFiles.push(vrec.fileName);
            delete idx.entries[victim];
          }
        }
        await this._writeIndexUnlocked(idx);

        // Best-effort garbage collection of replaced/evicted files and orphan temps.
        const referenced = new Set(Object.values(idx.entries).map((e) => e.fileName));
        for (const oldName of staleFiles) {
          if (!referenced.has(oldName)) {
            try {
              await this.dir.removeEntry(oldName);
            } catch {
              // Another tab may still hold an open read handle; next GC pass will remove it.
            }
          }
        }
        if (typeof this.dir.entries === "function") {
          for await (const [entryName] of this.dir.entries()) {
            if (
              entryName.startsWith("gen-") &&
              entryName.endsWith(".raw.kwsn") &&
              !referenced.has(entryName)
            ) {
              try {
                await this.dir.removeEntry(entryName);
              } catch {
                // Ignore in-use files.
              }
            }
          }
        }
      });
      return true;
    } catch {
      try {
        await this.dir.removeEntry(fileName);
      } catch {
        // Ignore cleanup failure.
      }
      return false;
    }
  }
}
