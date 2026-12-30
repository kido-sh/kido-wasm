/**
 * Streaming OPFS `FileSystemSyncAccessHandle` reader & atomic writer.
 *
 * Eliminates full-snapshot gigabyte `Uint8Array` copies inside Workers by writing
 * and reading chunks directly via `SyncAccessHandle` with reusable staging buffers,
 * per-save unique `.tmp.<nonce>` staging names, optional `navigator.locks` commit
 * serialization, atomic 2-arg/1-arg `move()` commit, and positioned `createWritable()`
 * fallback when `SyncAccessHandle` is unavailable.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

import { toUnsharedBytes } from "../mips-hud.js";

const SYNC_IO_SLAB_BYTES = 2 * 1024 * 1024;
let tempNonceSeq = 1;
const activeTempFiles = new Set();

function isSharedView(u8) {
  return typeof SharedArrayBuffer === "function" && u8.buffer instanceof SharedArrayBuffer;
}

/**
 * Generate a collision-free per-save temp filename derived from `baseTmpName`.
 */
export function makeUniqueTempFileName(baseTmpName) {
  const seq = tempNonceSeq++;
  let rand = "";
  try {
    if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
      rand = crypto.randomUUID().slice(0, 8);
    }
  } catch {
    // Fallback below.
  }
  if (!rand) {
    rand = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
  }
  return `${baseTmpName}.${seq}-${rand}`;
}

/**
 * Return `true` if `name` is currently owned by an in-flight atomic writer in this worker.
 */
export function isActiveTempFile(name) {
  return activeTempFiles.has(name);
}

/**
 * Acquire a per-temp-file exclusive Web Lock (`kido-opfs-tmp:${tmpName}`) held for the
 * lifetime of an atomic writer (automatically released by the browser if the tab dies).
 * Returns an idempotent `release()` handle.
 */
export async function acquireTempFileLock(tmpName) {
  activeTempFiles.add(tmpName);
  let releaseLock = null;
  let released = false;
  const locks = typeof navigator !== "undefined" ? navigator?.locks : null;
  if (locks && typeof locks.request === "function") {
    await new Promise((resolveAcquired) => {
      try {
        void locks
          .request(`kido-opfs-tmp:${tmpName}`, { mode: "exclusive" }, () => {
            return new Promise((resolveHold) => {
              releaseLock = resolveHold;
              resolveAcquired();
              if (released) resolveHold();
            });
          })
          .catch(() => {
            resolveAcquired();
          });
      } catch {
        resolveAcquired();
      }
    });
  }
  return () => {
    if (released) return;
    released = true;
    activeTempFiles.delete(tmpName);
    if (releaseLock) {
      const fn = releaseLock;
      releaseLock = null;
      fn();
    }
  };
}

/**
 * Attempt to prune an orphaned `.tmp` file across tabs using non-blocking Web Locks.
 * Returns `true` if the lock was acquired and `removeFn()` ran, `false` if another live
 * tab owns the temp file or Web Locks are unavailable.
 */
export async function tryPruneOrphanTempFile(tmpName, removeFn) {
  if (activeTempFiles.has(tmpName)) return false;
  const locks = typeof navigator !== "undefined" ? navigator?.locks : null;
  if (!locks || typeof locks.request !== "function") {
    return false;
  }
  return await locks.request(
    `kido-opfs-tmp:${tmpName}`,
    { mode: "exclusive", ifAvailable: true },
    async (lock) => {
      if (!lock) return false;
      await removeFn();
      return true;
    },
  );
}

async function removeEmptyFinalUnderLock(dir, finalName) {
  await withOpfsCommitLock(finalName, async () => {
    try {
      const fh = await dir.getFileHandle(finalName, { create: false });
      const file = await fh.getFile();
      if (Number(file.size || 0) === 0) {
        await dir.removeEntry(finalName);
      }
    } catch {
      // Ignore missing or busy file.
    }
  }).catch(() => {});
}

/**
 * Serialize cross-tab OPFS commits targeting `lockName` via Web Locks API when available.
 */
export async function withOpfsCommitLock(lockName, fn) {
  const locks = typeof navigator !== "undefined" ? navigator?.locks : null;
  if (locks && typeof locks.request === "function") {
    return await locks.request(`kido-opfs:${lockName}`, { mode: "exclusive" }, fn);
  }
  return await fn();
}

function assertSafeRange(offset, len, maxEnd, label) {
  if (
    !Number.isSafeInteger(offset) ||
    !Number.isSafeInteger(len) ||
    offset < 0 ||
    len < 0 ||
    (maxEnd !== null && offset + len > maxEnd)
  ) {
    throw new Error(
      `${label} out of bounds (${offset}+${len}${maxEnd !== null ? ` > ${maxEnd}` : ""})`,
    );
  }
}

/**
 * Open a streaming atomic writer targeting `finalName` inside OPFS directory `dir`.
 * Writes to a unique per-save `tmpName` first, flushes, closes, and atomically commits
 * into `finalName` under a per-target commit lock.
 */
export async function openOpfsAtomicStreamWriter(dir, finalName, baseTmpName) {
  const tmpName = makeUniqueTempFileName(baseTmpName || `${finalName}.tmp`);
  const releaseTempTracking = await acquireTempFileLock(tmpName);

  let tmpFh = null;
  let closed = false;
  let committed = false;

  try {
    tmpFh = await dir.getFileHandle(tmpName, { create: true });
  } catch (err) {
    releaseTempTracking();
    throw err;
  }

  if (typeof tmpFh.createSyncAccessHandle === "function") {
    let access = null;
    try {
      access = await tmpFh.createSyncAccessHandle();
      access.truncate(0);
    } catch (err) {
      if (access) {
        try {
          access.close();
        } catch {
          // Ignore close error.
        }
      }
      await dir.removeEntry(tmpName).catch(() => {});
      releaseTempTracking();
      throw err;
    }

    let maxWrittenEnd = 0;
    let unsharedScratch = null;

    const writeSliceAt = (offset, bytes) => {
      if (closed) throw new Error("OPFS stream writer already closed");
      const src = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
      assertSafeRange(offset, src.byteLength, null, "OPFS writeAt");
      if (src.byteLength === 0) return 0;

      let pos = 0;
      while (pos < src.byteLength) {
        const take = Math.min(src.byteLength - pos, SYNC_IO_SLAB_BYTES);
        let chunk;
        if (isSharedView(src)) {
          if (!unsharedScratch || unsharedScratch.byteLength < take) {
            unsharedScratch = new Uint8Array(Math.min(SYNC_IO_SLAB_BYTES, Math.max(take, 65536)));
          }
          chunk = unsharedScratch.subarray(0, take);
          chunk.set(src.subarray(pos, pos + take));
        } else {
          chunk = src.subarray(pos, pos + take);
        }
        let written = 0;
        while (written < chunk.byteLength) {
          const n = access.write(chunk.subarray(written), { at: offset + pos + written });
          if (!(n > 0)) {
            throw new Error("OPFS SyncAccessHandle short write");
          }
          written += n;
        }
        pos += take;
      }
      const end = offset + src.byteLength;
      if (end > maxWrittenEnd) maxWrittenEnd = end;
      return src.byteLength;
    };

    return {
      isSyncStreaming: true,
      tmpName,
      get size() {
        return maxWrittenEnd;
      },
      async writeAt(offset, bytes) {
        return writeSliceAt(offset, bytes);
      },
      async commit(checkCancelled = null) {
        if (closed) return maxWrittenEnd;
        try {
          access.flush();
        } finally {
          closed = true;
          try {
            access.close();
          } catch {
            // Ignore close error.
          }
        }
        try {
          await withOpfsCommitLock(finalName, async () => {
            if (typeof checkCancelled === "function" && checkCancelled()) {
              const err = new Error("Snapshot operation cancelled");
              err.code = "cancelled";
              throw err;
            }
            // Atomic rename via Safari-required 2-arg move(dir, finalName) -> 1-arg move(finalName).
            let moved = false;
            if (typeof tmpFh.move === "function") {
              try {
                await tmpFh.move(dir, finalName);
                moved = true;
              } catch {
                try {
                  await tmpFh.move(finalName);
                  moved = true;
                } catch {
                  moved = false;
                }
              }
            }
            if (!moved) {
              const tmpReader = await openOpfsStreamReader(dir, tmpName);
              try {
                const finalFh = await dir.getFileHandle(finalName, { create: true });
                const w = await finalFh.createWritable();
                let wClosed = false;
                try {
                  let off = 0;
                  while (off < tmpReader.size) {
                    const take = Math.min(SYNC_IO_SLAB_BYTES, tmpReader.size - off);
                    const slab = await tmpReader.readAt(off, take);
                    await w.write(slab);
                    off += slab.byteLength;
                  }
                  if (typeof checkCancelled === "function" && checkCancelled()) {
                    const err = new Error("Snapshot operation cancelled");
                    err.code = "cancelled";
                    throw err;
                  }
                  await w.close();
                  wClosed = true;
                } finally {
                  if (!wClosed && typeof w.abort === "function") {
                    await w.abort().catch(() => {});
                  }
                }
              } finally {
                await tmpReader.close();
                await dir.removeEntry(tmpName).catch(() => {});
              }
            }
          });
          committed = true;
          return maxWrittenEnd;
        } catch (err) {
          await dir.removeEntry(tmpName).catch(() => {});
          throw err;
        } finally {
          releaseTempTracking();
        }
      },
      async abort() {
        if (!closed) {
          closed = true;
          try {
            access.close();
          } catch {
            // Ignore close error.
          }
        }
        if (!committed) {
          await dir.removeEntry(tmpName).catch(() => {});
        }
        releaseTempTracking();
      },
    };
  }

  // Fallback for main-thread / environments lacking FileSystemSyncAccessHandle:
  // stream positioned writes directly into `finalFh.createWritable()` (which itself
  // stages to an engine-managed swap file and replaces atomically on `close()`).
  let finalFh = null;
  let writable = null;
  try {
    await dir.removeEntry(tmpName).catch(() => {});
    finalFh = await dir.getFileHandle(finalName, { create: true });
    if (typeof finalFh.createWritable !== "function") {
      await removeEmptyFinalUnderLock(dir, finalName);
      throw new Error("OPFS handle supports neither SyncAccessHandle nor Writable");
    }
    writable = await finalFh.createWritable();
  } catch (err) {
    if (finalFh && !writable) {
      await removeEmptyFinalUnderLock(dir, finalName);
    }
    releaseTempTracking();
    throw err;
  }

  let maxWrittenEnd = 0;

  return {
    isSyncStreaming: false,
    tmpName,
    get size() {
      return maxWrittenEnd;
    },
    async writeAt(offset, bytes) {
      if (closed) throw new Error("OPFS stream writer already closed");
      const raw = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
      assertSafeRange(offset, raw.byteLength, null, "OPFS writable writeAt");
      if (raw.byteLength === 0) return 0;
      const safe = toUnsharedBytes(raw);
      await writable.write({ type: "write", position: offset, data: safe });
      const end = offset + safe.byteLength;
      if (end > maxWrittenEnd) maxWrittenEnd = end;
      return safe.byteLength;
    },
    async commit(checkCancelled = null) {
      if (closed) return maxWrittenEnd;
      closed = true;
      try {
        await withOpfsCommitLock(finalName, async () => {
          if (typeof checkCancelled === "function" && checkCancelled()) {
            const err = new Error("Snapshot operation cancelled");
            err.code = "cancelled";
            throw err;
          }
          await writable.close();
        });
        committed = true;
        return maxWrittenEnd;
      } catch (err) {
        if (typeof writable.abort === "function") {
          await writable.abort().catch(() => {});
        }
        await removeEmptyFinalUnderLock(dir, finalName);
        throw err;
      } finally {
        releaseTempTracking();
      }
    },
    async abort() {
      if (!closed) {
        closed = true;
        if (typeof writable.abort === "function") {
          await writable.abort().catch(() => {});
        }
      }
      if (!committed) {
        await removeEmptyFinalUnderLock(dir, finalName);
      }
      releaseTempTracking();
    },
  };
}

/**
 * Open a streaming random-access OPFS reader using `FileSystemSyncAccessHandle`
 * when available (zero full-file copy), falling back to `File.slice()` otherwise.
 */
export async function openOpfsStreamReader(dir, fileName) {
  const fh = await dir.getFileHandle(fileName);
  let closed = false;

  if (typeof fh.createSyncAccessHandle === "function") {
    const access = await fh.createSyncAccessHandle();
    let size;
    try {
      size = access.getSize();
      if (!Number.isSafeInteger(size) || size < 0) {
        throw new Error("OPFS SyncAccessHandle returned invalid file size");
      }
    } catch (err) {
      try {
        access.close();
      } catch {
        // Ignore close error.
      }
      throw err;
    }
    return {
      isSyncStreaming: true,
      size,
      async readAt(offset, len) {
        if (closed) throw new Error("OPFS stream reader already closed");
        assertSafeRange(offset, len, size, "OPFS readAt");
        const out = new Uint8Array(len);
        let pos = 0;
        while (pos < len) {
          const n = access.read(out.subarray(pos), { at: offset + pos });
          if (!(n > 0)) {
            throw new Error("OPFS SyncAccessHandle short read");
          }
          pos += n;
        }
        return out;
      },
      async close() {
        if (closed) return;
        closed = true;
        try {
          access.close();
        } catch {
          // Ignore close error.
        }
      },
    };
  }

  const file = await fh.getFile();
  const size = Number(file.size || 0);
  if (!Number.isSafeInteger(size) || size < 0) {
    throw new Error("OPFS File returned invalid size");
  }
  return {
    isSyncStreaming: false,
    size,
    async readAt(offset, len) {
      if (closed) throw new Error("OPFS stream reader already closed");
      assertSafeRange(offset, len, size, "OPFS File readAt");
      if (len === 0) return new Uint8Array(0);
      if (typeof file.slice === "function") {
        const ab = await file.slice(offset, offset + len).arrayBuffer();
        const u8 = new Uint8Array(ab);
        if (u8.byteLength !== len) {
          throw new Error("OPFS File.slice short read");
        }
        return u8;
      }
      const all = new Uint8Array(await file.arrayBuffer());
      if (offset + len > all.byteLength) {
        throw new Error("OPFS File short read");
      }
      return all.slice(offset, offset + len);
    },
    async close() {
      closed = true;
    },
  };
}
