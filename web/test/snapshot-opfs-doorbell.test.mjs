import assert from "node:assert/strict";
import test from "node:test";

import {
  buildWorkspaceFileNames,
  probeOpfsWorkspace,
  saveOpfsWorkspace,
  writeWorkspaceMetaSidecar,
} from "../src/opfs-workspace.js";
import {
  KLZ4_STATE_CODEC_RAW,
  KWSN_COMPRESSION_LZ4,
  KWSN_COMPRESSION_LZ4_CHUNKED,
  KWSN_HEADER_LEN,
  PAGE_SIZE,
  RAM_BASE_EXPECTED,
  SnapshotCorruptionError,
  crc32Bytes,
  encodeKwsnHeader,
} from "../src/snapshot/format.js";
import { Lz4CodecPool } from "../src/snapshot/lz4-pool.js";
import {
  acquireTempFileLock,
  isActiveTempFile,
  openOpfsAtomicStreamWriter,
  openOpfsStreamReader,
  tryPruneOrphanTempFile,
} from "../src/snapshot/opfs-stream.js";
import {
  captureParallelSnapshot,
  createMemorySliceReader,
  restoreParallelSnapshotFromOpfs,
  restoreParallelSnapshotFromReader,
} from "../src/snapshot/parallel-pipeline.js";
import {
  ResumeDoorbellHost,
  ResumeDoorbellWorker,
} from "../src/snapshot/resume-doorbell.js";

/**
 * In-memory OPFS mock supporting both `SyncAccessHandle` + `move()` and positioned
 * `createWritable({ type: "write", position, data })` + injected lock errors.
 */
function createMockOpfs({
  supportSyncAccess = true,
  supportMove = true,
  lockFiles = new Set(),
} = {}) {
  const dirs = new Map();
  function getDir(name) {
    if (!dirs.has(name)) {
      const files = new Map();
      const dir = {
        _files: files,
        async getFileHandle(fileName, { create = false } = {}) {
          if (!files.has(fileName)) {
            if (!create) {
              const e = new Error(`NotFoundError: ${fileName}`);
              e.name = "NotFoundError";
              throw e;
            }
            files.set(fileName, new Uint8Array(0));
          }
          let curName = fileName;
          return {
            get name() {
              return curName;
            },
            ...(supportSyncAccess
              ? {
                  async createSyncAccessHandle() {
                    if (lockFiles.has(curName)) {
                      const e = new Error(`Locked: ${curName}`);
                      e.name = "NoModificationAllowedError";
                      throw e;
                    }
                    let buf = files.get(curName) || new Uint8Array(0);
                    let closed = false;
                    return {
                      getSize: () => buf.byteLength,
                      truncate(sz) {
                        const next = new Uint8Array(sz);
                        next.set(buf.subarray(0, Math.min(sz, buf.byteLength)));
                        buf = next;
                        files.set(curName, buf);
                      },
                      write(u8, { at = 0 } = {}) {
                        if (closed) throw new Error("closed");
                        const end = at + u8.byteLength;
                        if (end > buf.byteLength) {
                          const next = new Uint8Array(end);
                          next.set(buf);
                          buf = next;
                        }
                        buf.set(u8, at);
                        files.set(curName, buf);
                        return u8.byteLength;
                      },
                      read(dst, { at = 0 } = {}) {
                        if (closed) throw new Error("closed");
                        const take = Math.min(dst.byteLength, Math.max(0, buf.byteLength - at));
                        dst.set(buf.subarray(at, at + take));
                        return take;
                      },
                      flush() {},
                      close() {
                        closed = true;
                      },
                    };
                  },
                  ...(supportMove
                    ? {
                        async move(_targetDir, newName) {
                          const dest = typeof newName === "string" ? newName : _targetDir;
                          const data = files.get(curName);
                          if (!data) throw new Error("missing source for move");
                          files.delete(curName);
                          files.set(dest, data);
                          curName = dest;
                        },
                      }
                    : {}),
                }
              : {}),
            async createWritable() {
              let staging = new Uint8Array(0);
              let cursor = 0;
              return {
                async write(chunk) {
                  if (chunk && typeof chunk === "object" && chunk.type === "write") {
                    const pos = chunk.position ?? cursor;
                    const data = chunk.data instanceof Uint8Array ? chunk.data : new Uint8Array(chunk.data);
                    const end = pos + data.byteLength;
                    if (end > staging.byteLength) {
                      const next = new Uint8Array(end);
                      next.set(staging);
                      staging = next;
                    }
                    staging.set(data, pos);
                    cursor = end;
                    return;
                  }
                  const data = chunk instanceof Uint8Array ? chunk : new Uint8Array(chunk);
                  const end = cursor + data.byteLength;
                  if (end > staging.byteLength) {
                    const next = new Uint8Array(end);
                    next.set(staging);
                    staging = next;
                  }
                  staging.set(data, cursor);
                  cursor = end;
                },
                async close() {
                  files.set(curName, staging);
                },
                async abort() {},
              };
            },
            async getFile() {
              const data = files.get(curName) || new Uint8Array(0);
              return {
                size: data.byteLength,
                slice(a, b) {
                  const sub = data.slice(a, b);
                  return { arrayBuffer: async () => sub.buffer };
                },
                arrayBuffer: async () => data.slice().buffer,
              };
            },
          };
        },
        async removeEntry(fileName) {
          files.delete(fileName);
        },
        async *entries() {
          for (const [k, v] of files.entries()) yield [k, v];
        },
      };
      dirs.set(name, dir);
    }
    return dirs.get(name);
  }
  return {
    getDirectory: async () => ({
      getDirectoryHandle: async (name) => getDir(name),
    }),
    getDir,
  };
}

/**
 * Mock Wasm transactional FFI mirroring Rust's monotonic `tx_id` behavior.
 */
function createMockParallelVm({
  ramSize = 256 * 1024,
  chunkPages = 16,
  badRamSizeOnBegin = null,
  beginErrorCode = 0,
} = {}) {
  const memBuf = new SharedArrayBuffer(ramSize + 512 * 1024);
  const wasmMemory = { buffer: memBuf };
  const ramPtr = 128 * 1024;
  let bumpPtr = ramPtr + ramSize;
  const stateBlob = new TextEncoder().encode("MOCK_VM_STATE_V2");
  const statePtr = 64 * 1024;
  new Uint8Array(memBuf, statePtr, stateBlob.byteLength).set(stateBlob);

  let nextTxId = 1;
  let pendingTxId = 0;
  let committedCount = 0;
  let abortedCount = 0;

  const wasmExports = {
    wasm_alloc(sz) {
      const p = bumpPtr;
      bumpPtr = (bumpPtr + sz + 15) & ~15;
      return p;
    },
    wasm_dealloc() {},
    vm_snapshot_clear() {},
    vm_snapshot_prepare_parallel_state() {
      return 0;
    },
    vm_snapshot_parallel_meta(ptr) {
      const u64 = new BigUint64Array(memBuf, ptr, 12);
      u64[0] = 2n;
      u64[1] = 0n;
      u64[2] = BigInt(ramPtr);
      u64[3] = RAM_BASE_EXPECTED;
      u64[4] = BigInt(ramSize);
      u64[5] = BigInt(chunkPages);
      u64[6] = BigInt(ramSize / PAGE_SIZE / chunkPages);
      u64[7] = BigInt(KLZ4_STATE_CODEC_RAW);
      u64[8] = BigInt(stateBlob.byteLength);
      u64[9] = BigInt(stateBlob.byteLength);
      u64[10] = BigInt(crc32Bytes(stateBlob));
      u64[11] = BigInt(statePtr);
      return 0;
    },
    vm_restore_snapshot_parallel_begin(_hp, _hl, _sp, _sl, _stp, _stl, outMetaPtr) {
      if (beginErrorCode !== 0) return beginErrorCode;
      const txId = nextTxId++;
      pendingTxId = txId;
      const u64 = new BigUint64Array(memBuf, outMetaPtr, 7);
      u64[0] = BigInt(ramPtr);
      u64[1] = BigInt(badRamSizeOnBegin ?? ramSize);
      u64[2] = 1n;
      u64[3] = 4n;
      u64[4] = 0n;
      u64[5] = 2n;
      u64[6] = BigInt(txId);
      return 0;
    },
    vm_restore_snapshot_parallel_commit(txId) {
      if (txId === 0 || txId !== pendingTxId) return -1;
      pendingTxId = 0;
      committedCount++;
      return 0;
    },
    vm_restore_snapshot_parallel_abort(txId) {
      if (txId === 0 || txId !== pendingTxId) return 0;
      pendingTxId = 0;
      abortedCount++;
      return 1;
    },
  };

  return {
    wasmExports,
    wasmMemory,
    ramPtr,
    ramSize,
    getState: () => ({ pendingTxId, committedCount, abortedCount }),
  };
}

test("transactional tx_id, save checkCancelled before commit, SAB reader copy, and ramSize mismatch", async () => {
  const opfs = createMockOpfs({ supportSyncAccess: true });
  const dir = await (await opfs.getDirectory()).getDirectoryHandle("kido-workspace-v1");
  const vm = createMockParallelVm();
  const ramView = new Uint8Array(vm.wasmMemory.buffer, vm.ramPtr, vm.ramSize);
  ramView.subarray(0, PAGE_SIZE).fill(0x41);
  ramView.subarray(vm.ramSize - PAGE_SIZE, vm.ramSize).fill(0x52);

  const pool = new Lz4CodecPool({ forceSingleThreaded: true });

  // 1. Save cancelled mid-stream must NOT commit finalName and must remove temp file!
  let chunkCalls = 0;
  await assert.rejects(
    () =>
      captureParallelSnapshot({
        wasmExports: vm.wasmExports,
        wasmMemory: vm.wasmMemory,
        codecPool: pool,
        readLastError: () => "err",
        opfsTarget: { dir, finalName: "cancelled.kwsn", tmpName: "cancelled.kwsn.tmp" },
        checkCancelled: () => ++chunkCalls >= 3,
      }),
    (err) => err.code === "cancelled" && !err.isCorruption,
  );
  assert.equal(dir._files.has("cancelled.kwsn"), false, "cancelled save must not commit");
  assert.equal(dir._files.size, 0, "cancelled save must clean up unique .tmp file");

  // 2. Normal streaming save + restore succeeds, restores GuestRam bit-exact, and commits txId.
  const expectedRam = ramView.slice();
  const cap = await captureParallelSnapshot({
    wasmExports: vm.wasmExports,
    wasmMemory: vm.wasmMemory,
    codecPool: pool,
    readLastError: () => "err",
    opfsTarget: { dir, finalName: "ok.kwsn", tmpName: "ok.kwsn.tmp" },
  });
  assert.equal(dir._files.has("ok.kwsn"), true);
  assert.equal(cap.totalBytes, dir._files.get("ok.kwsn").byteLength);

  ramView.fill(0xee);
  const okRestore = await restoreParallelSnapshotFromOpfs({
    dir,
    fileName: "ok.kwsn",
    wasmExports: vm.wasmExports,
    wasmMemory: vm.wasmMemory,
    codecPool: pool,
    readLastError: () => "err",
  });
  assert.equal(okRestore.handled, true);
  assert.equal(okRestore.cancelled, false);
  assert.equal(vm.getState().committedCount, 1);
  assert.equal(vm.getState().pendingTxId, 0);
  assert.deepEqual(ramView, expectedRam);

  // 2b. Environment error (-1) from begin must NOT be tagged as SnapshotCorruptionError,
  // whereas distinct corruption code (-3) MUST throw SnapshotCorruptionError.
  const envErrVm = createMockParallelVm({ beginErrorCode: -1 });
  await assert.rejects(
    () =>
      restoreParallelSnapshotFromOpfs({
        dir,
        fileName: "ok.kwsn",
        wasmExports: envErrVm.wasmExports,
        wasmMemory: envErrVm.wasmMemory,
        codecPool: pool,
        readLastError: () => "WebGPU unavailable",
      }),
    (err) => !(err instanceof SnapshotCorruptionError) && !err.isCorruption,
  );
  const corruptErrVm = createMockParallelVm({ beginErrorCode: -3 });
  await assert.rejects(
    () =>
      restoreParallelSnapshotFromOpfs({
        dir,
        fileName: "ok.kwsn",
        wasmExports: corruptErrVm.wasmExports,
        wasmMemory: corruptErrVm.wasmMemory,
        codecPool: pool,
        readLastError: () => "corrupt state CRC",
      }),
    (err) => err instanceof SnapshotCorruptionError && err.isCorruption === true,
  );

  // 3. Mismatched ramSize returned by begin must abort cleanly with SnapshotCorruptionError.
  const badVm = createMockParallelVm({ badRamSizeOnBegin: vm.ramSize / 2 });
  await assert.rejects(
    () =>
      restoreParallelSnapshotFromOpfs({
        dir,
        fileName: "ok.kwsn",
        wasmExports: badVm.wasmExports,
        wasmMemory: badVm.wasmMemory,
        codecPool: pool,
        readLastError: () => "err",
      }),
    (err) => err instanceof SnapshotCorruptionError && /size mismatch/i.test(err.message),
  );
  assert.equal(badVm.getState().abortedCount, 1);
  assert.equal(badVm.getState().pendingTxId, 0);

  // 4. createMemorySliceReader copies slices when backed by a SharedArrayBuffer.
  const rawSaved = dir._files.get("ok.kwsn");
  const sabSnap = new SharedArrayBuffer(rawSaved.byteLength);
  new Uint8Array(sabSnap).set(rawSaved);
  const sabReader = createMemorySliceReader(new Uint8Array(sabSnap));
  const slice = await sabReader.readAt(0, KWSN_HEADER_LEN);
  assert.equal(slice.buffer instanceof SharedArrayBuffer, false, "SAB slice must be copied");

  // 5. Legacy .kwsn v2 (Lz4=1) returns handled: false without misreporting success.
  const legacyPayload = new Uint8Array(64);
  const legacyHdr = encodeKwsnHeader({
    version: 2,
    flags: 0,
    compression: KWSN_COMPRESSION_LZ4,
    ramBase: RAM_BASE_EXPECTED,
    ramSize: 4096 * 16,
    uncompressedLen: 64,
    compressedLen: 64,
    compressedCrc32: crc32Bytes(legacyPayload),
    uncompressedCrc32: crc32Bytes(legacyPayload),
  });
  const legacyFile = new Uint8Array(KWSN_HEADER_LEN + 64);
  legacyFile.set(legacyHdr, 0);
  legacyFile.set(legacyPayload, KWSN_HEADER_LEN);
  const legRes = await restoreParallelSnapshotFromReader({
    reader: createMemorySliceReader(legacyFile),
    wasmExports: vm.wasmExports,
    wasmMemory: vm.wasmMemory,
    codecPool: pool,
    readLastError: () => "err",
  });
  assert.equal(legRes.handled, false);

  // 6. Truncated file throws SnapshotCorruptionError.
  await assert.rejects(
    () =>
      restoreParallelSnapshotFromReader({
        reader: createMemorySliceReader(new Uint8Array(12)),
        wasmExports: vm.wasmExports,
        wasmMemory: vm.wasmMemory,
        codecPool: pool,
        readLastError: () => "err",
      }),
    (err) => err instanceof SnapshotCorruptionError && err.isCorruption === true,
  );
  pool.dispose();
});

test("unique .tmp nonce, positioned writable fallback, lock-busy safety, and oversized sidecar rejection", async () => {
  // 1. Concurrent atomic writers get distinct .tmp nonces and are protected by isActiveTempFile.
  const syncOpfs = createMockOpfs({ supportSyncAccess: true });
  const dir = await (await syncOpfs.getDirectory()).getDirectoryHandle("kido-workspace-v1");
  const w1 = await openOpfsAtomicStreamWriter(dir, "ws.kwsn", "ws.kwsn.tmp");
  const w2 = await openOpfsAtomicStreamWriter(dir, "ws.kwsn", "ws.kwsn.tmp");
  assert.notEqual(w1.tmpName, w2.tmpName, "concurrent saves must use distinct temp names");
  assert.equal(isActiveTempFile(w1.tmpName), true);
  assert.equal(isActiveTempFile(w2.tmpName), true);

  // NaN / negative offset rejected cleanly.
  await assert.rejects(() => w1.writeAt(NaN, new Uint8Array(4)), /out of bounds/);
  await assert.rejects(() => w1.writeAt(-1, new Uint8Array(4)), /out of bounds/);

  await w1.writeAt(0, new Uint8Array([1, 2, 3, 4]));
  await w2.writeAt(0, new Uint8Array([9, 8, 7, 6]));
  await w1.commit();
  await w2.commit();
  assert.equal(isActiveTempFile(w1.tmpName), false);
  assert.equal(isActiveTempFile(w2.tmpName), false);
  assert.deepEqual(dir._files.get("ws.kwsn"), new Uint8Array([9, 8, 7, 6]));

  // Reader rejects NaN offset.
  const rd = await openOpfsStreamReader(dir, "ws.kwsn");
  await assert.rejects(() => rd.readAt(NaN, 2), /out of bounds/);
  await rd.close();

  // 2. Positioned createWritable fallback writes at arbitrary offsets, supports checkCancelled
  // inside commit(), and removes newly created empty files on abort().
  const writableOpfs = createMockOpfs({ supportSyncAccess: false });
  const wDir = await (await writableOpfs.getDirectory()).getDirectoryHandle("kido-workspace-v1");
  const ww = await openOpfsAtomicStreamWriter(wDir, "pos.bin", "pos.bin.tmp");
  await ww.writeAt(10, new Uint8Array([0xaa, 0xbb]));
  await ww.writeAt(0, new Uint8Array([0x11, 0x22, 0x33]));
  await ww.commit();
  const posResult = wDir._files.get("pos.bin");
  assert.equal(posResult.byteLength, 12);
  assert.deepEqual(posResult.subarray(0, 3), new Uint8Array([0x11, 0x22, 0x33]));
  assert.deepEqual(posResult.subarray(10, 12), new Uint8Array([0xaa, 0xbb]));

  const wwAbort = await openOpfsAtomicStreamWriter(wDir, "aborted-new.bin", "aborted-new.bin.tmp");
  await wwAbort.writeAt(0, new Uint8Array([1, 2, 3]));
  await wwAbort.abort();
  assert.equal(wDir._files.has("aborted-new.bin"), false, "aborted 0-byte writable file must be removed");

  // Concurrent writer commits non-empty bytes to `shared.bin` while Tab A aborts a writable-only
  // handle opened when `shared.bin` did not yet exist: abort() must NOT delete Tab B's data!
  const tabA = await openOpfsAtomicStreamWriter(wDir, "shared.bin", "shared.bin.tmp");
  const tabB = await openOpfsAtomicStreamWriter(wDir, "shared.bin", "shared.bin.tmp");
  await tabB.writeAt(0, new Uint8Array([0xde, 0xad, 0xbe, 0xef]));
  await tabB.commit();
  await tabA.writeAt(0, new Uint8Array([1, 2]));
  await tabA.abort();
  assert.deepEqual(
    wDir._files.get("shared.bin"),
    new Uint8Array([0xde, 0xad, 0xbe, 0xef]),
    "writable-only abort() must preserve non-empty data committed by a concurrent writer",
  );

  const wCancel = await openOpfsAtomicStreamWriter(dir, "cancel-in-lock.kwsn", "cancel-in-lock.kwsn.tmp");
  await wCancel.writeAt(0, new Uint8Array([5, 6, 7, 8]));
  await assert.rejects(() => wCancel.commit(() => true), (err) => err.code === "cancelled");
  assert.equal(dir._files.has("cancel-in-lock.kwsn"), false, "cancelled commit must not publish");
  assert.equal(dir._files.has(wCancel.tmpName), false, "cancelled commit must unlink tmp");

  // SyncAccessHandle slab-copy fallback (!moved) must re-check checkCancelled() right before w.close()
  // and leave any existing committed finalName untouched.
  const noMoveOpfs = createMockOpfs({ supportSyncAccess: true, supportMove: false });
  const nmDir = await (await noMoveOpfs.getDirectory()).getDirectoryHandle("kido-workspace-v1");
  nmDir._files.set("nomove.kwsn", new Uint8Array([0xca, 0xfe]));
  const nmWriter = await openOpfsAtomicStreamWriter(nmDir, "nomove.kwsn", "nomove.kwsn.tmp");
  await nmWriter.writeAt(0, new Uint8Array([0x10, 0x20, 0x30, 0x40]));
  let cancelCalls = 0;
  await assert.rejects(
    () => nmWriter.commit(() => ++cancelCalls >= 2),
    (err) => err.code === "cancelled",
  );
  assert.equal(nmDir._files.has(nmWriter.tmpName), false, "cancelled slab-copy must clean up tmp");
  assert.deepEqual(
    nmDir._files.get("nomove.kwsn"),
    new Uint8Array([0xca, 0xfe]),
    "cancelled slab-copy must preserve prior committed finalName",
  );

  // Without navigator.locks, foreign .tmp.<nonce> files are safely skipped during pruning.
  const origNavDesc = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const foreignTmp = "kido-ws-minimal-other.kwsn.tmp.99-deadbeef";
  dir._files.set(foreignTmp, new Uint8Array([1, 2, 3]));
  try {
    Object.defineProperty(globalThis, "navigator", {
      value: {},
      configurable: true,
      writable: true,
    });
    await writeWorkspaceMetaSidecar({
      dir,
      profile: "minimal",
      manifestTag: "tag1",
      bytesLen: 4,
      meta: { screenText: "ok" },
    });
    await new Promise((r) => setTimeout(r, 10));
    assert.equal(dir._files.has(foreignTmp), true, "foreign .tmp.<nonce> skipped without Web Locks");
  } finally {
    if (origNavDesc) {
      Object.defineProperty(globalThis, "navigator", origNavDesc);
    } else {
      delete globalThis.navigator;
    }
  }

  // With navigator.locks available (real runtime LockManager or deterministic mock):
  // live-locked .tmp survives pruning, abandoned unlocked .tmp IS pruned, and releasing
  // the lock lets subsequent pruning clean up the orphaned .tmp.
  const heldLocks = new Set();
  const mockLocks = {
    async request(name, opts, cb) {
      const handler = typeof opts === "function" ? opts : cb;
      const ifAvailable = typeof opts === "object" && Boolean(opts?.ifAvailable);
      if (heldLocks.has(name)) {
        if (ifAvailable) return await handler(null);
        throw new Error(`unexpected contention on ${name}`);
      }
      heldLocks.add(name);
      try {
        return await handler({ name, mode: "exclusive" });
      } finally {
        heldLocks.delete(name);
      }
    },
  };
  const locksImpl =
    typeof globalThis.navigator?.locks?.request === "function"
      ? globalThis.navigator.locks
      : mockLocks;
  try {
    if (locksImpl === mockLocks) {
      Object.defineProperty(globalThis, "navigator", {
        value: { locks: mockLocks },
        configurable: true,
        writable: true,
      });
    }
    const liveTmp = "kido-ws-minimal-live.kwsn.tmp.101-aaaaaaaa";
    const orphanTmp = "kido-ws-minimal-dead.kwsn.tmp.102-bbbbbbbb";
    dir._files.set(liveTmp, new Uint8Array([1, 2]));
    dir._files.set(orphanTmp, new Uint8Array([3, 4]));
    // Simulate another tab holding the exclusive Web Lock for liveTmp (not in local activeTempFiles).
    let releaseRemoteLock;
    let remoteLockAcquired;
    const remoteAcquiredPromise = new Promise((res) => {
      remoteLockAcquired = res;
    });
    const remoteLockHeld = new Promise((res) => {
      releaseRemoteLock = res;
    });
    const remoteLockDone = locksImpl.request(`kido-opfs-tmp:${liveTmp}`, { mode: "exclusive" }, () => {
      remoteLockAcquired();
      return remoteLockHeld;
    });
    await remoteAcquiredPromise;
    // Also verify acquireTempFileLock holds the lock and blocks tryPruneOrphanTempFile.
    const localTmp = "kido-ws-minimal-local.kwsn.tmp.103-cccccccc";
    dir._files.set(localTmp, new Uint8Array([5, 6]));
    const releaseLocal = await acquireTempFileLock(localTmp);
    assert.equal(await tryPruneOrphanTempFile(localTmp, () => dir.removeEntry(localTmp)), false);

    await writeWorkspaceMetaSidecar({
      dir,
      profile: "minimal",
      manifestTag: "tag1",
      bytesLen: 4,
      meta: { screenText: "ok" },
    });
    await new Promise((r) => setTimeout(r, 15));
    assert.equal(dir._files.has(liveTmp), true, "remotely Web-Locked .tmp must survive pruning");
    assert.equal(dir._files.has(localTmp), true, "locally Web-Locked .tmp must survive pruning");
    assert.equal(dir._files.has(orphanTmp), false, "abandoned unlocked .tmp must be pruned");
    assert.equal(dir._files.has(foreignTmp), false, "previously skipped unlocked .tmp now prunes");

    // Once locks release (e.g. crashed tab), next prune removes both safely.
    releaseLocal();
    releaseRemoteLock();
    await remoteLockDone;
    assert.equal(await tryPruneOrphanTempFile(liveTmp, () => dir.removeEntry(liveTmp)), true);
    assert.equal(dir._files.has(liveTmp), false, "released orphan .tmp must prune cleanly");
    assert.equal(await tryPruneOrphanTempFile(localTmp, () => dir.removeEntry(localTmp)), true);
    assert.equal(dir._files.has(localTmp), false, "released local .tmp must prune cleanly");
  } finally {
    if (locksImpl === mockLocks) {
      if (origNavDesc) {
        Object.defineProperty(globalThis, "navigator", origNavDesc);
      } else {
        delete globalThis.navigator;
      }
    }
  }

  // 3. probeOpfsWorkspace distinguishes lock-busy from missing and NEVER deletes locked files,
  // and rejects >512 KiB metadata sidecar without crashing.
  const names = buildWorkspaceFileNames("minimal", "tag1");
  const lockedSet = new Set([names.dataFile]);
  const lockOpfs = createMockOpfs({ supportSyncAccess: true, lockFiles: lockedSet });
  const lDir = lockOpfs.getDir("kido-workspace-v1");
  const validPayload = new Uint8Array(64);
  const validHdr = encodeKwsnHeader({
    version: 2,
    flags: 0,
    compression: KWSN_COMPRESSION_LZ4_CHUNKED,
    ramBase: RAM_BASE_EXPECTED,
    ramSize: 64 * 1024,
    uncompressedLen: 64,
    compressedLen: 64,
    compressedCrc32: crc32Bytes(validPayload),
    uncompressedCrc32: crc32Bytes(validPayload),
  });
  const validSnap = new Uint8Array(KWSN_HEADER_LEN + 64);
  validSnap.set(validHdr, 0);
  validSnap.set(validPayload, KWSN_HEADER_LEN);
  lDir._files.set(names.dataFile, validSnap);

  const lockedProbe = await probeOpfsWorkspace({
    profile: "minimal",
    manifestTag: "tag1",
    storage: lockOpfs,
  });
  assert.equal(lockedProbe.found, false);
  assert.equal(lockedProbe.locked, true, "NoModificationAllowedError must report locked: true");
  assert.equal(lockedProbe.corrupted, false);
  assert.equal(lDir._files.has(names.dataFile), true, "locked file must NOT be deleted");

  // Unlock file, add oversized >512 KiB sidecar -> probe still succeeds with meta: null.
  lockedSet.clear();
  lDir._files.set(names.metaFile, new Uint8Array(600 * 1024));
  const unlockedProbe = await probeOpfsWorkspace({
    profile: "minimal",
    manifestTag: "tag1",
    storage: lockOpfs,
    keepReaderOpen: true,
  });
  assert.equal(unlockedProbe.found, true);
  assert.equal(unlockedProbe.streaming, true);
  assert.equal(unlockedProbe.meta, null, "oversized >512 KiB sidecar must be ignored");
  assert.ok(unlockedProbe.reader, "keepReaderOpen: true keeps reader open for TOCTOU-free restore");
  await unlockedProbe.reader.close();

  // Normal sidecar round-trip.
  await writeWorkspaceMetaSidecar({
    dir: lDir,
    profile: "minimal",
    manifestTag: "tag1",
    bytesLen: validSnap.byteLength,
    meta: { screenText: "ready", dirtyBlocks: 3, hasGpu: false },
  });
  const withMeta = await probeOpfsWorkspace({
    profile: "minimal",
    manifestTag: "tag1",
    storage: lockOpfs,
  });
  assert.equal(withMeta.meta?.screenText, "ready");
});

test("ResumeDoorbell handles park -> re-park -> wake cleanly and guards missing SharedArrayBuffer", async () => {
  const host = new ResumeDoorbellHost();
  assert.equal(host.isAvailable(), true);
  host.resetForFreshSpawn(1, 3);

  const w1 = new ResumeDoorbellWorker(host.buffer, 1);
  const w2 = new ResumeDoorbellWorker(host.buffer, 2);
  const mask = (1 << 1) | (1 << 2);

  // Park workers once.
  const park1 = host.parkWorkers({ secondaryMask: mask, timeoutMs: 500 });
  const w1Loop = w1.parkAndWaitNextGeneration(() => false);
  const w2Loop = w2.parkAndWaitNextGeneration(() => false);
  assert.equal(await park1, true);

  // Issue a SECOND parkWorkers() while workers are ALREADY parked:
  // workers must re-assert PARKED_MASK promptly instead of timing out for 1500 ms.
  const tRepark0 = performance.now();
  const park2 = await host.parkWorkers({ secondaryMask: mask, timeoutMs: 500 });
  const reparkMs = performance.now() - tRepark0;
  assert.equal(park2, true, "re-parking already-parked workers must succeed immediately");
  assert.ok(reparkMs < 250, `re-park must not stall (${reparkMs.toFixed(1)} ms)`);

  // Wake for generation 2.
  const wakeRes = await host.wakeForGeneration({
    generation: 2,
    activeVcpus: 3,
    secondaryMask: mask,
    timeoutMs: 500,
  });
  assert.equal(wakeRes.ok, true);
  assert.deepEqual(await w1Loop, { action: "run", generation: 2, activeVcpus: 3 });
  assert.deepEqual(await w2Loop, { action: "run", generation: 2, activeVcpus: 3 });

  // Park again and verify shutdown wakes parked workers cleanly.
  const park3 = host.parkWorkers({ secondaryMask: 1 << 1, timeoutMs: 500 });
  const w1Exit = w1.parkAndWaitNextGeneration(() => false);
  assert.equal(await park3, true);
  host.shutdown();
  assert.deepEqual(await w1Exit, { action: "shutdown" });

  // Verify no ReferenceError when SharedArrayBuffer is unavailable.
  const origSab = globalThis.SharedArrayBuffer;
  try {
    globalThis.SharedArrayBuffer = undefined;
    const noSabHost = new ResumeDoorbellHost(null);
    const noSabWorker = new ResumeDoorbellWorker(null, 1);
    assert.equal(noSabHost.isAvailable(), false);
    assert.equal(noSabWorker.isAvailable(), false);
  } finally {
    globalThis.SharedArrayBuffer = origSab;
  }
});

test("ingress handlers defer all guest mutations while pausedForSnapshot is true and drain on resume", async () => {
  const { st } = await import("../src/worker/state.js");
  const {
    flushPendingIngressToWasm,
    pushConsoleInputBytes,
    pushVirtioInputEvent,
    setPageVisibility,
    stepChannel,
  } = await import("../src/worker/loop.js");
  const {
    drainWispTx,
    getStreamRxRoom,
    pollNetworkClock,
    pushWispFrameToWasm,
  } = await import("../src/worker/wisp-net.js");
  const { pushInputBytesToWasm } = await import("../src/worker/metal-host.js");

  const calls = [];
  const savedExports = st.wasmExports;
  const savedMemory = st.wasmMemory;
  const savedRunning = st.running;
  const savedPaused = st.pausedForSnapshot;
  const savedStep = st.stepInFlight;
  const savedHidden = st.pageHidden;

  try {
    st.wasmMemory = { buffer: new ArrayBuffer(65536) };
    let allocOff = 1024;
    st.wasmExports = {
      wasm_alloc: (n) => {
        const p = allocOff;
        allocOff += n;
        return p;
      },
      wasm_dealloc: () => {},
      vm_net_poll: () => calls.push("net_poll"),
      vm_net_push_wisp: () => calls.push("net_push"),
      vm_net_drain_wisp: () => {
        calls.push("net_drain");
        return 0;
      },
      vm_net_stream_rx_room: () => 65536,
      vm_push_console_input: () => calls.push("console"),
      vm_metal_push_input_events: () => {
        calls.push("gpu_input");
        return 1;
      },
      vm_virtio_input_key: () => calls.push("virtio_key"),
      vm_virtio_input_pointer_abs: () => calls.push("virtio_pointer"),
      vm_virtio_input_scroll: () => calls.push("virtio_scroll"),
      vm_smp_set_hidden: (v) => calls.push(`hidden:${v}`),
      vm_smp_wake_all: () => calls.push("wake_all"),
    };
    st.running = true;
    st.stepInFlight = false;
    st.pausedForSnapshot = true;
    st.pageHidden = false;
    st.pendingConsoleInputChunks.length = 0;
    st.pendingWispIngressFrames.length = 0;
    st.pendingGpuInputChunks.length = 0;
    st.pendingVirtioInputEvents.length = 0;
    st.pendingVisibilitySync = false;

    // Fire every ingress path while pausedForSnapshot === true.
    pollNetworkClock(1000, true);
    pushWispFrameToWasm(new Uint8Array([1, 2, 3]));
    drainWispTx();
    assert.equal(getStreamRxRoom(1), 0, "rx room must report 0 while pausedForSnapshot=true");
    pushConsoleInputBytes(new Uint8Array([0x61]));
    pushInputBytesToWasm(new Uint8Array(64));
    pushVirtioInputEvent({ kind: "key", linuxCode: 30, pressed: 1 });
    pushVirtioInputEvent({ kind: "pointer", xAbs: 100, yAbs: 200, buttonCode: 0, buttonState: 0 });
    pushVirtioInputEvent({ kind: "scroll", dx: 0, dy: 1 });
    setPageVisibility(true);

    // ZERO guest Wasm mutators may execute during snapshot capture!
    assert.deepEqual(calls, [], "no guest mutators may run while pausedForSnapshot=true");
    assert.equal(st.pendingWispIngressFrames.length, 1);
    assert.equal(st.pendingConsoleInputChunks.length, 1);
    assert.equal(st.pendingGpuInputChunks.length, 1);
    assert.equal(st.pendingVirtioInputEvents.length, 3);
    assert.equal(st.pendingVisibilitySync, true);

    // Release snapshot pause and drain: every queued event executes cleanly in order.
    st.pausedForSnapshot = false;
    flushPendingIngressToWasm();
    assert.ok(calls.includes("hidden:1"));
    assert.ok(calls.includes("console"));
    assert.ok(calls.includes("net_push"));
    assert.ok(calls.includes("gpu_input"));
    assert.ok(calls.includes("virtio_key"));
    assert.ok(calls.includes("virtio_pointer"));
    assert.ok(calls.includes("virtio_scroll"));
    assert.equal(st.pendingWispIngressFrames.length, 0);
    assert.equal(st.pendingConsoleInputChunks.length, 0);
    assert.equal(st.pendingGpuInputChunks.length, 0);
    assert.equal(st.pendingVirtioInputEvents.length, 0);

    // Fill VirtIO queue to capacity while paused and verify key-release evicts pointer move instead of dropping!
    st.pausedForSnapshot = true;
    pushVirtioInputEvent({ kind: "pointer", xAbs: 10, yAbs: 20, buttonCode: 0, buttonState: 0 });
    for (let i = 0; i < 2050; i++) {
      pushVirtioInputEvent({ kind: "scroll", dx: 0, dy: 1 });
    }
    pushVirtioInputEvent({ kind: "key", linuxCode: 30, pressed: 0 });
    assert.ok(
      st.pendingVirtioInputEvents.some((e) => e.kind === "key" && e.linuxCode === 30 && e.pressed === 0),
      "key release must be preserved even when VirtIO input queue is full",
    );
    st.pausedForSnapshot = false;
    st.pendingVirtioInputEvents.length = 0;
  } finally {
    st.wasmExports = savedExports;
    st.wasmMemory = savedMemory;
    st.running = savedRunning;
    st.pausedForSnapshot = savedPaused;
    st.stepInFlight = savedStep;
    st.pageHidden = savedHidden;
    st.pendingConsoleInputChunks.length = 0;
    st.pendingWispIngressFrames.length = 0;
    st.pendingGpuInputChunks.length = 0;
    st.pendingVirtioInputEvents.length = 0;
    st.pendingVisibilitySync = false;
    stepChannel?.port1?.close?.();
    stepChannel?.port2?.close?.();
  }
});
