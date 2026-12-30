/**
 * OPFS Local Private Darwin Workspace persistence (`kido-workspace-v1`).
 *
 * Persists a complete live `.kwsn` snapshot (guest RAM + vCPUs + dirty VirtioBlk
 * CoW disk blocks + live VirtioMetal/WebGPU checkpoint) atomically into OPFS per
 * Playground profile (`minimal` / `emlx`) and manifest tag, enabling <100-300 ms
 * local reload resume with zero corruption on interrupted writes and graceful
 * degradation when OPFS is unavailable.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

import { toUnsharedBytes } from "./mips-hud.js";
import {
  KWSN_COMPRESSION_LZ4_CHUNKED,
  KWSN_HEADER_LEN,
  KWSN_MAGIC_U32,
  parseKwsnHeader,
} from "./snapshot/format.js";
import {
  acquireTempFileLock,
  isActiveTempFile,
  makeUniqueTempFileName,
  openOpfsStreamReader,
  tryPruneOrphanTempFile,
  withOpfsCommitLock,
} from "./snapshot/opfs-stream.js";

export const OPFS_WS_DIR = "kido-workspace-v1";
export { KWSN_MAGIC_U32, KWSN_HEADER_LEN };
export const WS_META_VERSION = 1;
const MAX_WS_META_BYTES = 512 * 1024;
const MAX_SCREEN_TEXT_CHARS = 32768;
const MAX_VT_SNAPSHOT_BYTES = 256 * 1024;

const textEnc = new TextEncoder();
const textDec = new TextDecoder();

function encodeBytesBase64(bytes) {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength === 0) return "";
  if (typeof Buffer !== "undefined") {
    return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString("base64");
  }
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.byteLength; i += chunk) {
    bin += String.fromCharCode(...bytes.subarray(i, Math.min(bytes.byteLength, i + chunk)));
  }
  return btoa(bin);
}

function decodeBytesBase64(b64) {
  if (typeof b64 !== "string" || b64.length === 0) return null;
  try {
    if (typeof Buffer !== "undefined") {
      const buf = Buffer.from(b64, "base64");
      return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength).slice();
    }
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  } catch {
    return null;
  }
}

export function normalizeWsProfile(raw) {
  const s = String(raw || "minimal")
    .trim()
    .toLowerCase();
  return s === "emlx" ? "emlx" : "minimal";
}

export function sanitizeWsTag(raw) {
  const cleaned = String(raw || "default")
    .replace(/[^a-zA-Z0-9_-]/g, "_")
    .slice(0, 48);
  return cleaned || "default";
}

export function buildWorkspaceFileNames(profile, manifestTag) {
  const p = normalizeWsProfile(profile);
  const t = sanitizeWsTag(manifestTag);
  const stem = `kido-ws-${p}-${t}`;
  return {
    profile: p,
    manifestTag: t,
    prefix: `kido-ws-${p}-`,
    dataFile: `${stem}.kwsn`,
    tmpFile: `${stem}.kwsn.tmp`,
    metaFile: `${stem}.meta.json`,
    metaTmpFile: `${stem}.meta.json.tmp`,
  };
}

/**
 * Fast header sanity check for `.kwsn` v1/v2 snapshots before handing to Wasm.
 *
 * @param {Uint8Array} bytes
 * @returns {{ valid: boolean, version?: number, flags?: number, compressedLen?: number, reason?: string }}
 */
export function validateKwsnHeader(bytes) {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength < KWSN_HEADER_LEN) {
    return { valid: false, reason: "truncated KWSN header" };
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, KWSN_HEADER_LEN);
  const magic = view.getUint32(0, true);
  if (magic !== KWSN_MAGIC_U32) {
    return { valid: false, reason: "invalid KWSN magic" };
  }
  const version = view.getUint32(4, true);
  if (version !== 1 && version !== 2) {
    return { valid: false, reason: `unsupported KWSN version ${version}` };
  }
  const flags = view.getUint32(8, true);
  const compressedLen = Number(view.getBigUint64(40, true));
  const payloadLen = bytes.byteLength - KWSN_HEADER_LEN;
  if (!Number.isSafeInteger(compressedLen) || compressedLen !== payloadLen) {
    return {
      valid: false,
      reason: `KWSN length mismatch (header=${compressedLen}, actual=${payloadLen})`,
    };
  }
  return { valid: true, version, flags, compressedLen };
}

export async function openWorkspaceDir(storageOverride = null) {
  try {
    const storage =
      storageOverride ||
      (typeof globalThis !== "undefined" ? globalThis.navigator?.storage : null);
    if (!storage || typeof storage.getDirectory !== "function") {
      return null;
    }
    const root = await storage.getDirectory();
    if (!root || typeof root.getDirectoryHandle !== "function") {
      return null;
    }
    return await root.getDirectoryHandle(OPFS_WS_DIR, { create: true });
  } catch {
    return null;
  }
}

async function writeHandleBytes(fh, safeBytes) {
  if (typeof fh.createSyncAccessHandle === "function") {
    const access = await fh.createSyncAccessHandle();
    try {
      access.truncate(0);
      let off = 0;
      while (off < safeBytes.byteLength) {
        const n = access.write(safeBytes.subarray(off), { at: off });
        if (!(n > 0)) {
          throw new Error("OPFS sync access short write");
        }
        off += n;
      }
      access.flush();
    } finally {
      try {
        access.close();
      } catch {
        // Ignore close error on teardown.
      }
    }
    return;
  }
  if (typeof fh.createWritable === "function") {
    const writable = await fh.createWritable();
    let closed = false;
    try {
      await writable.write(safeBytes);
      await writable.close();
      closed = true;
    } finally {
      if (!closed && typeof writable.abort === "function") {
        await writable.abort().catch(() => {});
      }
    }
    return;
  }
  throw new Error("OPFS file handle supports neither SyncAccessHandle nor Writable");
}

/**
 * Atomically write `bytes` into `finalName` using a `.tmp` staging file + `move()`
 * (preferring the 2-argument `move(dir, finalName)` form required by Safari WebKit
 * and supported by Chromium, with 1-arg `move(finalName)` and `createWritable()` fallbacks).
 */
export async function atomicWriteOpfsFile(dir, finalName, baseTmpName, bytes) {
  const safeBytes = toUnsharedBytes(bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes));
  const tmpName = makeUniqueTempFileName(baseTmpName || `${finalName}.tmp`);
  const releaseTempLock = await acquireTempFileLock(tmpName);
  let moved = false;

  try {
    const tmpFh = await dir.getFileHandle(tmpName, { create: true });
    if (typeof tmpFh.move === "function") {
      await writeHandleBytes(tmpFh, safeBytes);
      await withOpfsCommitLock(finalName, async () => {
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
      });
      if (moved) return;
    }

    // Fallback for engines where FileSystemFileHandle.move() is absent or fails:
    // FileSystemWritableFileStream itself stages to a swap file and replaces atomically on close.
    await withOpfsCommitLock(finalName, async () => {
      const finalFh = await dir.getFileHandle(finalName, { create: true });
      if (typeof finalFh.createWritable === "function") {
        const w = await finalFh.createWritable();
        let closed = false;
        try {
          await w.write(safeBytes);
          await w.close();
          closed = true;
        } finally {
          if (!closed && typeof w.abort === "function") {
            await w.abort().catch(() => {});
          }
        }
      } else {
        await writeHandleBytes(finalFh, safeBytes);
      }
    });
  } finally {
    if (!moved) {
      try {
        await dir.removeEntry(tmpName);
      } catch {
        // Best-effort cleanup of temp file on fallback or write failure.
      }
    }
    releaseTempLock();
  }
}

export async function readOpfsFileFast(dir, fileName, maxBytes = null) {
  let fh;
  try {
    fh = await dir.getFileHandle(fileName);
  } catch {
    return null;
  }
  if (typeof fh.createSyncAccessHandle === "function") {
    const access = await fh.createSyncAccessHandle();
    try {
      const size = access.getSize();
      if (!Number.isSafeInteger(size) || size < 0) return null;
      if (maxBytes !== null && size > maxBytes) return null;
      const buf = new Uint8Array(size);
      let off = 0;
      while (off < size) {
        const n = access.read(buf.subarray(off), { at: off });
        if (!(n > 0)) break;
        off += n;
      }
      return off === size ? buf : null;
    } finally {
      try {
        access.close();
      } catch {
        // Ignore close error.
      }
    }
  }
  const file = await fh.getFile();
  const size = Number(file.size || 0);
  if (!Number.isSafeInteger(size) || size < 0) return null;
  if (maxBytes !== null && size > maxBytes) return null;
  return new Uint8Array(await file.arrayBuffer());
}

async function pruneStaleProfileWorkspaces(dir, prefix, keepSet) {
  try {
    if (typeof dir.entries !== "function") return;
    const toRemove = [];
    const orphanTmps = [];
    for await (const [name] of dir.entries()) {
      if (!name.startsWith(prefix) || keepSet.has(name) || isActiveTempFile(name)) {
        continue;
      }
      if (name.includes(".tmp")) {
        orphanTmps.push(name);
      } else {
        toRemove.push(name);
      }
    }
    for (const stale of toRemove) {
      try {
        await dir.removeEntry(stale);
      } catch {
        // Ignore if another tab holds a lock.
      }
    }
    // Cross-tab safe orphan .tmp cleanup: only delete when exclusive non-blocking Web Lock succeeds.
    for (const tmp of orphanTmps) {
      try {
        await tryPruneOrphanTempFile(tmp, () => dir.removeEntry(tmp));
      } catch {
        // Ignore if locked or already moved.
      }
    }
  } catch {
    // Best-effort cleanup only.
  }
}

/**
 * Atomically persist a live workspace snapshot + metadata into OPFS.
 */
export async function saveOpfsWorkspace({
  profile,
  manifestTag,
  snapshotBytes,
  meta = {},
  storage = null,
}) {
  const bytes = snapshotBytes instanceof Uint8Array ? snapshotBytes : new Uint8Array(snapshotBytes);
  const check = validateKwsnHeader(bytes);
  if (!check.valid) {
    throw new Error(`refusing to persist invalid workspace snapshot: ${check.reason}`);
  }
  const dir = await openWorkspaceDir(storage);
  if (!dir) {
    return { ok: false, available: false, writeMs: 0, bytes: 0, fileName: "" };
  }
  const names = buildWorkspaceFileNames(profile, manifestTag);
  const t0 = performance.now();
  await atomicWriteOpfsFile(dir, names.dataFile, names.tmpFile, bytes);

  const rawScreen = typeof meta.screenText === "string" ? meta.screenText : "";
  const trimmedScreen =
    rawScreen.length > MAX_SCREEN_TEXT_CHARS
      ? rawScreen.slice(rawScreen.length - MAX_SCREEN_TEXT_CHARS)
      : rawScreen;
  const rawVtSnap =
    meta.vtSnapshot instanceof Uint8Array &&
    meta.vtSnapshot.byteLength > 0 &&
    meta.vtSnapshot.byteLength <= MAX_VT_SNAPSHOT_BYTES
      ? meta.vtSnapshot
      : null;
  const metaPayload = {
    version: WS_META_VERSION,
    profile: names.profile,
    manifestTag: names.manifestTag,
    savedAt: Number(meta.savedAt) || Date.now(),
    bytes: bytes.byteLength,
    dirtyBlocks: Math.max(0, Number(meta.dirtyBlocks) || 0),
    hasGpu: Boolean(meta.hasGpu),
    prompt: typeof meta.prompt === "string" ? meta.prompt.slice(0, 128) : "# ",
    screenText: trimmedScreen,
    vtSnapshotB64: rawVtSnap ? encodeBytesBase64(rawVtSnap) : "",
  };
  const metaBytes = textEnc.encode(JSON.stringify(metaPayload));
  try {
    await atomicWriteOpfsFile(dir, names.metaFile, names.metaTmpFile, metaBytes);
  } catch {
    // Metadata sidecar is optional; snapshot itself is already atomically committed.
  }
  const writeMs = performance.now() - t0;
  void pruneStaleProfileWorkspaces(dir, names.prefix, new Set([names.dataFile, names.metaFile]));
  return {
    ok: true,
    available: true,
    writeMs,
    bytes: bytes.byteLength,
    fileName: names.dataFile,
    savedAt: metaPayload.savedAt,
  };
}

/**
 * Atomically persist the `.meta.json` sidecar and prune stale workspace files after a
 * streaming parallel snapshot write commits `names.dataFile` directly into `dir`.
 */
export async function writeWorkspaceMetaSidecar({
  dir,
  profile,
  manifestTag,
  bytesLen,
  meta = {},
}) {
  const names = buildWorkspaceFileNames(profile, manifestTag);
  const rawScreen = typeof meta.screenText === "string" ? meta.screenText : "";
  const trimmedScreen =
    rawScreen.length > MAX_SCREEN_TEXT_CHARS
      ? rawScreen.slice(rawScreen.length - MAX_SCREEN_TEXT_CHARS)
      : rawScreen;
  const rawVtSnap =
    meta.vtSnapshot instanceof Uint8Array &&
    meta.vtSnapshot.byteLength > 0 &&
    meta.vtSnapshot.byteLength <= MAX_VT_SNAPSHOT_BYTES
      ? meta.vtSnapshot
      : null;
  const metaPayload = {
    version: WS_META_VERSION,
    profile: names.profile,
    manifestTag: names.manifestTag,
    savedAt: Number(meta.savedAt) || Date.now(),
    bytes: Math.max(0, Number(bytesLen) || 0),
    dirtyBlocks: Math.max(0, Number(meta.dirtyBlocks) || 0),
    hasGpu: Boolean(meta.hasGpu),
    prompt: typeof meta.prompt === "string" ? meta.prompt.slice(0, 128) : "# ",
    screenText: trimmedScreen,
    vtSnapshotB64: rawVtSnap ? encodeBytesBase64(rawVtSnap) : "",
  };
  const metaBytes = textEnc.encode(JSON.stringify(metaPayload));
  try {
    await atomicWriteOpfsFile(dir, names.metaFile, names.metaTmpFile, metaBytes);
  } catch {
    // Metadata sidecar is optional; snapshot itself is already atomically committed.
  }
  void pruneStaleProfileWorkspaces(dir, names.prefix, new Set([names.dataFile, names.metaFile]));
  return {
    savedAt: metaPayload.savedAt,
    fileName: names.dataFile,
  };
}

async function readWorkspaceMetaSidecar(dir, metaFile) {
  try {
    const metaBytes = await readOpfsFileFast(dir, metaFile, MAX_WS_META_BYTES);
    if (metaBytes && metaBytes.byteLength > 0 && metaBytes.byteLength <= MAX_WS_META_BYTES) {
      const parsed = JSON.parse(textDec.decode(metaBytes));
      if (parsed && typeof parsed === "object") {
        if (typeof parsed.vtSnapshotB64 === "string" && parsed.vtSnapshotB64.length > 0) {
          const decodedVt = decodeBytesBase64(parsed.vtSnapshotB64);
          if (decodedVt && decodedVt.byteLength > 0 && decodedVt.byteLength <= MAX_VT_SNAPSHOT_BYTES) {
            parsed.vtSnapshot = decodedVt;
          }
        }
        return parsed;
      }
    }
  } catch {
    // Optional metadata sidecar.
  }
  return null;
}

function isOpfsNotFoundError(err) {
  return err?.name === "NotFoundError" || err?.code === "ENOENT";
}

function isOpfsLockBusyError(err) {
  return (
    err?.name === "NoModificationAllowedError" ||
    err?.name === "InvalidStateError" ||
    err?.code === "EBUSY"
  );
}

/**
 * Shared OPFS snapshot probe used by both workspace and branch snapshot loaders.
 * Keeps `Lz4Chunked` files streaming (optionally keeping the opened handle alive for
 * TOCTOU-free restore via `keepReaderOpen: true`), returns full `bytes` for legacy v1/v2
 * snapshots, distinguishes lock-busy from missing files, and removes only truly corrupt files.
 */
async function probeOpfsSnapshotFile({
  storage = null,
  dataFile,
  cleanupFiles,
  metaFile = null,
  keepReaderOpen = false,
}) {
  const dir = await openWorkspaceDir(storage);
  if (!dir) {
    return { found: false, available: false, corrupted: false, locked: false, readMs: 0 };
  }
  const t0 = performance.now();
  let reader = null;
  try {
    reader = await openOpfsStreamReader(dir, dataFile);
  } catch (err) {
    if (isOpfsLockBusyError(err)) {
      return {
        found: false,
        available: true,
        corrupted: false,
        locked: true,
        reason: err instanceof Error ? err.message : "OPFS file locked",
        readMs: performance.now() - t0,
      };
    }
    if (isOpfsNotFoundError(err)) {
      return {
        found: false,
        available: true,
        corrupted: false,
        locked: false,
        readMs: performance.now() - t0,
      };
    }
    return {
      found: false,
      available: true,
      corrupted: false,
      locked: false,
      reason: err instanceof Error ? err.message : String(err),
      readMs: performance.now() - t0,
    };
  }

  let handOffReader = false;
  try {
    if (reader.size < KWSN_HEADER_LEN) {
      await reader.close();
      for (const bad of cleanupFiles) {
        await dir.removeEntry(bad).catch(() => {});
      }
      return {
        found: false,
        available: true,
        corrupted: true,
        locked: false,
        reason: "truncated KWSN header",
        readMs: performance.now() - t0,
      };
    }

    const hdrBytes = await reader.readAt(0, KWSN_HEADER_LEN);
    const fullCheck = parseKwsnHeader(hdrBytes, reader.size);
    if (hdrBytes[12] === KWSN_COMPRESSION_LZ4_CHUNKED) {
      if (!fullCheck.valid) {
        await reader.close();
        for (const bad of cleanupFiles) {
          await dir.removeEntry(bad).catch(() => {});
        }
        return {
          found: false,
          available: true,
          corrupted: true,
          locked: false,
          reason: fullCheck.reason,
          readMs: performance.now() - t0,
        };
      }
      const size = reader.size;
      if (!keepReaderOpen) {
        await reader.close();
      } else {
        handOffReader = true;
      }
      const meta = metaFile ? await readWorkspaceMetaSidecar(dir, metaFile) : null;
      return {
        found: true,
        available: true,
        corrupted: false,
        locked: false,
        streaming: true,
        dir,
        fileName: dataFile,
        size,
        header: fullCheck,
        meta,
        reader: handOffReader ? reader : null,
        readMs: performance.now() - t0,
      };
    }

    // Legacy v1/v2 snapshot: validate header bounds BEFORE reading full payload into JS heap.
    if (!fullCheck.valid) {
      await reader.close();
      for (const bad of cleanupFiles) {
        await dir.removeEntry(bad).catch(() => {});
      }
      return {
        found: false,
        available: true,
        corrupted: true,
        locked: false,
        reason: fullCheck.reason,
        readMs: performance.now() - t0,
      };
    }
    const bytes = await reader.readAt(0, reader.size);
    await reader.close();
    const meta = metaFile ? await readWorkspaceMetaSidecar(dir, metaFile) : null;
    return {
      found: true,
      available: true,
      corrupted: false,
      locked: false,
      streaming: false,
      dir,
      fileName: dataFile,
      size: bytes.byteLength,
      bytes,
      meta,
      reader: null,
      readMs: performance.now() - t0,
    };
  } catch (err) {
    if (!handOffReader) {
      await reader.close().catch(() => {});
    }
    return {
      found: false,
      available: true,
      corrupted: false,
      locked: isOpfsLockBusyError(err),
      reason: err instanceof Error ? err.message : String(err),
      readMs: performance.now() - t0,
    };
  }
}

/**
 * Probe a saved OPFS workspace without reading multi-hundred-MiB payloads into JS heap
 * when stored in `Lz4Chunked` streaming format.
 */
export async function probeOpfsWorkspace({
  profile,
  manifestTag,
  storage = null,
  keepReaderOpen = false,
}) {
  const names = buildWorkspaceFileNames(profile, manifestTag);
  return await probeOpfsSnapshotFile({
    storage,
    dataFile: names.dataFile,
    cleanupFiles: [names.dataFile, names.tmpFile, names.metaFile, names.metaTmpFile],
    metaFile: names.metaFile,
    keepReaderOpen,
  });
}

/**
 * Probe a persisted Fork Tree branch snapshot for zero-copy streaming restore.
 */
export async function probeOpfsBranchSnapshot({
  profile,
  manifestTag,
  storageKey,
  storage = null,
  keepReaderOpen = false,
}) {
  const names = buildBranchFileNames(profile, manifestTag, storageKey);
  return await probeOpfsSnapshotFile({
    storage,
    dataFile: names.dataFile,
    cleanupFiles: [names.dataFile, names.tmpFile],
    metaFile: null,
    keepReaderOpen,
  });
}

/**
 * Load and validate a saved OPFS workspace snapshot for `(profile, manifestTag)`.
 * Corrupt/truncated files are cleanly removed and reported as `{ found: false, corrupted: true }`.
 */
export async function loadOpfsWorkspace({ profile, manifestTag, storage = null }) {
  const dir = await openWorkspaceDir(storage);
  if (!dir) {
    return { found: false, available: false, corrupted: false, readMs: 0 };
  }
  const names = buildWorkspaceFileNames(profile, manifestTag);
  const t0 = performance.now();
  let bytes = null;
  try {
    bytes = await readOpfsFileFast(dir, names.dataFile);
  } catch {
    bytes = null;
  }
  if (!bytes) {
    return { found: false, available: true, corrupted: false, readMs: performance.now() - t0 };
  }
  const check = validateKwsnHeader(bytes);
  if (!check.valid) {
    for (const bad of [names.dataFile, names.tmpFile, names.metaFile, names.metaTmpFile]) {
      try {
        await dir.removeEntry(bad);
      } catch {
        // Ignore cleanup errors.
      }
    }
    return {
      found: false,
      available: true,
      corrupted: true,
      reason: check.reason,
      readMs: performance.now() - t0,
    };
  }

  let meta = null;
  try {
    const metaBytes = await readOpfsFileFast(dir, names.metaFile, MAX_WS_META_BYTES);
    if (metaBytes && metaBytes.byteLength > 0 && metaBytes.byteLength <= MAX_WS_META_BYTES) {
      const parsed = JSON.parse(textDec.decode(metaBytes));
      if (parsed && typeof parsed === "object") {
        if (typeof parsed.vtSnapshotB64 === "string" && parsed.vtSnapshotB64.length > 0) {
          const decodedVt = decodeBytesBase64(parsed.vtSnapshotB64);
          if (decodedVt && decodedVt.byteLength > 0 && decodedVt.byteLength <= MAX_VT_SNAPSHOT_BYTES) {
            parsed.vtSnapshot = decodedVt;
          }
        }
        meta = parsed;
      }
    }
  } catch {
    meta = null;
  }

  const readMs = performance.now() - t0;
  return {
    found: true,
    available: true,
    corrupted: false,
    bytes,
    meta,
    readMs,
    fileName: names.dataFile,
  };
}

/**
 * Delete all saved OPFS workspace files for a given Playground profile (`minimal` or `emlx`).
 */
export async function clearOpfsWorkspace({ profile, storage = null }) {
  const dir = await openWorkspaceDir(storage);
  if (!dir) {
    return { ok: false, available: false, removed: 0 };
  }
  const p = normalizeWsProfile(profile);
  const prefix = `kido-ws-${p}-`;
  let removed = 0;
  try {
    if (typeof dir.entries === "function") {
      const targets = [];
      for await (const [name] of dir.entries()) {
        if (name.startsWith(prefix)) {
          targets.push(name);
        }
      }
      for (const name of targets) {
        try {
          await dir.removeEntry(name);
          removed++;
        } catch {
          // Ignore individual remove errors.
        }
      }
    }
  } catch {
    return { ok: false, available: true, removed };
  }
  return { ok: true, available: true, removed };
}

export function buildBranchFileNames(profile, manifestTag, storageKey) {
  const p = normalizeWsProfile(profile);
  const t = sanitizeWsTag(manifestTag);
  const k = sanitizeWsTag(storageKey);
  const stem = `kido-br-${p}-${t}-${k}`;
  return {
    profile: p,
    manifestTag: t,
    storageKey: k,
    prefix: `kido-br-${p}-`,
    dataFile: `${stem}.kwsn`,
    tmpFile: `${stem}.kwsn.tmp`,
  };
}

/**
 * Atomically persist a named branch `.kwsn` snapshot in OPFS.
 */
export async function saveOpfsBranchSnapshot({
  profile,
  manifestTag,
  storageKey,
  snapshotBytes,
  storage = null,
}) {
  const bytes = snapshotBytes instanceof Uint8Array ? snapshotBytes : new Uint8Array(snapshotBytes);
  const check = validateKwsnHeader(bytes);
  if (!check.valid) {
    throw new Error(`refusing to persist invalid branch snapshot: ${check.reason}`);
  }
  const dir = await openWorkspaceDir(storage);
  if (!dir) {
    return { ok: false, available: false, writeMs: 0, bytes: 0, fileName: "" };
  }
  const names = buildBranchFileNames(profile, manifestTag, storageKey);
  const t0 = performance.now();
  await atomicWriteOpfsFile(dir, names.dataFile, names.tmpFile, bytes);
  const writeMs = performance.now() - t0;
  return {
    ok: true,
    available: true,
    writeMs,
    bytes: bytes.byteLength,
    fileName: names.dataFile,
  };
}

/**
 * Load and validate a persisted branch `.kwsn` snapshot from OPFS.
 */
export async function loadOpfsBranchSnapshot({
  profile,
  manifestTag,
  storageKey,
  storage = null,
}) {
  const dir = await openWorkspaceDir(storage);
  if (!dir) {
    return { found: false, available: false, corrupted: false, readMs: 0 };
  }
  const names = buildBranchFileNames(profile, manifestTag, storageKey);
  const t0 = performance.now();
  let bytes = null;
  try {
    bytes = await readOpfsFileFast(dir, names.dataFile);
  } catch {
    bytes = null;
  }
  if (!bytes) {
    return { found: false, available: true, corrupted: false, readMs: performance.now() - t0 };
  }
  const check = validateKwsnHeader(bytes);
  if (!check.valid) {
    for (const bad of [names.dataFile, names.tmpFile]) {
      try {
        await dir.removeEntry(bad);
      } catch {
        // Ignore cleanup errors.
      }
    }
    return {
      found: false,
      available: true,
      corrupted: true,
      reason: check.reason,
      readMs: performance.now() - t0,
    };
  }
  return {
    found: true,
    available: true,
    corrupted: false,
    bytes,
    readMs: performance.now() - t0,
    fileName: names.dataFile,
  };
}

/**
 * Delete a single persisted branch `.kwsn` snapshot from OPFS.
 */
export async function deleteOpfsBranchSnapshot({
  profile,
  manifestTag,
  storageKey,
  storage = null,
}) {
  const dir = await openWorkspaceDir(storage);
  if (!dir) {
    return { ok: false, available: false, removed: 0 };
  }
  const names = buildBranchFileNames(profile, manifestTag, storageKey);
  let removed = 0;
  for (const fileName of [names.dataFile, names.tmpFile]) {
    try {
      await dir.removeEntry(fileName);
      removed++;
    } catch {
      // Ignore missing entries.
    }
  }
  return { ok: true, available: true, removed };
}

/**
 * Delete persisted branch `.kwsn` files without touching saved workspace files.
 * When `sessionPrefix` is provided, only deletes files belonging to that browser
 * tab session (across all profiles), preventing cross-tab collisions.
 */
export async function clearOpfsBranches({ profile = null, sessionPrefix = "", storage = null } = {}) {
  const dir = await openWorkspaceDir(storage);
  if (!dir) {
    return { ok: false, available: false, removed: 0 };
  }
  const cleanSession =
    typeof sessionPrefix === "string" && sessionPrefix.trim().length > 0
      ? sanitizeWsTag(sessionPrefix)
      : "";
  const profilePrefix = cleanSession ? "kido-br-" : `kido-br-${normalizeWsProfile(profile)}-`;
  const sessionToken = cleanSession ? `-${cleanSession}-` : "";
  let removed = 0;
  try {
    if (typeof dir.entries === "function") {
      const targets = [];
      for await (const [name] of dir.entries()) {
        if (!name.startsWith(profilePrefix)) continue;
        if (sessionToken && !name.includes(sessionToken)) continue;
        targets.push(name);
      }
      for (const name of targets) {
        try {
          await dir.removeEntry(name);
          removed++;
        } catch {
          // Ignore individual remove errors.
        }
      }
    }
  } catch {
    return { ok: false, available: true, removed };
  }
  return { ok: true, available: true, removed };
}
