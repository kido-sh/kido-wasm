import test from "node:test";
import assert from "node:assert/strict";
import {
  OPFS_SAB_CTRL_STATE,
  OPFS_SAB_MAILBOX_BYTES,
  OPFS_SAB_STATE_SHUTDOWN,
  OPFS_SYNC_BLOCK_SIZE,
  OPFS_SYNC_DISK_DIR,
  OpfsSyncDisk,
  SabOpfsSyncDiskClient,
  createHttpRangeBaseReader,
  isOpfsBitmapComplete,
  listOpfsSyncDisks,
  offsetFromBigInt,
  openOpfsSyncDisk,
} from "../src/opfs-sync-disk.js";
import { hostSyncDiskFlush, hostSyncDiskRead, hostSyncDiskWrite } from "../src/worker/opfs-disk.js";
import { st as workerState } from "../src/worker/state.js";

function createMockSyncAccessHandle(sizeBytes) {
  const backing = new Uint8Array(sizeBytes);
  let flushes = 0;
  let closed = false;
  return {
    backing,
    get flushes() {
      return flushes;
    },
    get closed() {
      return closed;
    },
    getSize() {
      return backing.byteLength;
    },
    truncate() {},
    read(view, { at = 0 } = {}) {
      if (view.buffer instanceof SharedArrayBuffer) {
        throw new TypeError("The provided ArrayBufferView value must not be shared.");
      }
      view.set(backing.subarray(at, at + view.byteLength));
      return view.byteLength;
    },
    write(view, { at = 0 } = {}) {
      if (view.buffer instanceof SharedArrayBuffer) {
        throw new TypeError("The provided ArrayBufferView value must not be shared.");
      }
      backing.set(view, at);
      return view.byteLength;
    },
    flush() {
      flushes++;
    },
    close() {
      closed = true;
    },
  };
}

test("OpfsSyncDisk bounces SharedArrayBuffer safely, demand-fills base blocks, and writes directly to OPFS", () => {
  const diskSize = 256 * 1024;
  const baseImage = new Uint8Array(diskSize);
  for (let i = 0; i < diskSize; i++) {
    baseImage[i] = (i * 31 + 7) & 0xff;
  }

  let baseReads = 0;
  const baseReader = {
    totalBytes: diskSize,
    readExact(offset, dst) {
      baseReads++;
      dst.set(baseImage.subarray(offset, offset + dst.byteLength));
      return true;
    },
  };

  const handle = createMockSyncAccessHandle(diskSize);
  const disk = new OpfsSyncDisk(handle, diskSize, {
    blockSize: 16384,
    baseReader,
  });

  // Simulate Wasm64 SharedArrayBuffer linear memory
  const sab = new SharedArrayBuffer(64 * 1024);
  const sabU8 = new Uint8Array(sab);

  // 1. Read across two blocks: triggers 2 base fills into OPFS handle, then reads via non-shared scratch
  assert.equal(disk.readIntoWasm(16000n, sab, 1024, 1024), 0);
  assert.equal(baseReads, 2);
  assert.deepEqual(sabU8.subarray(1024, 2048), baseImage.subarray(16000, 17024));

  // 2. Second read of same range hits OPFS cache directly (0 extra base fills)
  assert.equal(disk.readIntoWasm(16000n, sab, 4096, 1024), 0);
  assert.equal(baseReads, 2);
  assert.deepEqual(sabU8.subarray(4096, 5120), baseImage.subarray(16000, 17024));

  // 3. Partial write to uncached block 4 (offset 65536 + 512) preserves surrounding base bytes
  const payload = new TextEncoder().encode("APFS-OPFS-WRITE-OK");
  sabU8.set(payload, 8192);
  assert.equal(disk.writeFromWasm(66048n, sab, 8192, payload.byteLength), 0);
  assert.equal(baseReads, 3);
  assert.equal(disk.flush(), 0);
  assert.equal(handle.flushes, 1);

  // Verify surrounding bytes and written bytes directly in OPFS backing and via readIntoWasm
  assert.equal(disk.readIntoWasm(65536n, sab, 16384, 1024), 0);
  assert.deepEqual(sabU8.subarray(16384, 16384 + 512), baseImage.subarray(65536, 65536 + 512));
  assert.deepEqual(
    sabU8.subarray(16384 + 512, 16384 + 512 + payload.byteLength),
    payload,
  );
  assert.deepEqual(
    sabU8.subarray(16384 + 512 + payload.byteLength, 16384 + 1024),
    baseImage.subarray(65536 + 512 + payload.byteLength, 65536 + 1024),
  );

  // 4. Out-of-bounds rejected cleanly
  assert.equal(disk.readIntoWasm(BigInt(diskSize), sab, 0, 512), -2);
  assert.equal(disk.writeFromWasm(BigInt(diskSize - 256), sab, 0, 512), -2);

  // 5. Stats and close
  const stats = disk.getStats();
  assert.equal(stats.readOps, 3);
  assert.equal(stats.writeOps, 1);
  assert.equal(stats.flushOps, 1);
  assert.equal(stats.baseFills, 3);
  assert.equal(stats.opfsCacheHits > 0, true);
  disk.close();
  assert.equal(handle.closed, true);
  assert.equal(offsetFromBigInt(42949672960n), 42949672960);
});

test("OpfsSyncDisk.flush propagates bitmap write errors and short writes", () => {
  const diskSize = 64 * 1024;
  const handle = createMockSyncAccessHandle(diskSize);
  const baseReader = {
    totalBytes: diskSize,
    readExact(_offset, dst) {
      dst.fill(0xaa);
      return true;
    },
  };
  const shortBmpHandle = {
    write() {
      return 0;
    },
    flush() {},
    close() {},
  };
  const diskShort = new OpfsSyncDisk(handle, diskSize, {
    blockSize: 4096,
    baseReader,
    bitmapHandle: shortBmpHandle,
  });
  assert.equal(diskShort.flush(), -4);

  const throwingBmpHandle = {
    write() {
      throw new Error("QuotaExceededError");
    },
    flush() {},
    close() {},
  };
  const diskThrow = new OpfsSyncDisk(handle, diskSize, {
    blockSize: 4096,
    baseReader,
    bitmapHandle: throwingBmpHandle,
  });
  assert.equal(diskThrow.flush(), -9);
});

test("SabOpfsSyncDiskClient does not overwrite SHUTDOWN state during _transact", () => {
  const sab = new SharedArrayBuffer(OPFS_SAB_MAILBOX_BYTES);
  const ctrl = new Int32Array(sab, 0, 8);
  Atomics.store(ctrl, OPFS_SAB_CTRL_STATE, OPFS_SAB_STATE_SHUTDOWN);
  const client = new SabOpfsSyncDiskClient(sab);
  assert.equal(client.flush(), -1);
  assert.equal(Atomics.load(ctrl, OPFS_SAB_CTRL_STATE), OPFS_SAB_STATE_SHUTDOWN);
});

test("createHttpRangeBaseReader slices 200 responses at offset and rejects short 206 replies", () => {
  const prevXhr = globalThis.XMLHttpRequest;
  const full = new Uint8Array(4096);
  for (let i = 0; i < full.length; i++) full[i] = i & 0xff;
  let mockStatus = 200;
  let mockBody = full.buffer;
  globalThis.XMLHttpRequest = class {
    open() {}
    setRequestHeader() {}
    send() {
      this.status = mockStatus;
      this.response = mockBody;
    }
  };
  try {
    const reader = createHttpRangeBaseReader("http://127.0.0.1/disk.img", full.byteLength);
    const dst = new Uint8Array(512);
    assert.equal(reader.readExact(1024, dst), true);
    assert.deepEqual(dst, full.subarray(1024, 1536));

    // Short 206 response must fail rather than silently zero-filling.
    mockStatus = 206;
    mockBody = new Uint8Array(128).buffer;
    assert.equal(reader.readExact(1024, dst), false);

    // Exact 206 response succeeds.
    mockBody = full.slice(1024, 1536).buffer;
    assert.equal(reader.readExact(1024, dst), true);
    assert.deepEqual(dst, full.subarray(1024, 1536));
  } finally {
    globalThis.XMLHttpRequest = prevXhr;
  }
});

test("worker hostSyncDisk callbacks catch exceptions and return -9 without unwinding", () => {
  const prevDisk = workerState.opfsSyncDisk;
  const prevMem = workerState.wasmMemory;
  workerState.wasmMemory = { buffer: new ArrayBuffer(4096) };
  workerState.opfsSyncDisk = {
    readIntoWasm() {
      throw new Error("boom-read");
    },
    writeFromWasm() {
      throw new Error("boom-write");
    },
    flush() {
      throw new Error("boom-flush");
    },
  };
  try {
    assert.equal(hostSyncDiskRead(0n, 0, 512), -9);
    assert.equal(hostSyncDiskWrite(0n, 0, 512), -9);
    assert.equal(hostSyncDiskFlush(), -9);
  } finally {
    workerState.opfsSyncDisk = prevDisk;
    workerState.wasmMemory = prevMem;
  }
});

test("OpfsSyncDisk coalesces multi-block fills with sequential read-ahead and skips clean bitmap flushes", () => {
  const blockSize = 16384;
  const diskSize = blockSize * 16;
  const baseImage = new Uint8Array(diskSize);
  for (let i = 0; i < diskSize; i++) baseImage[i] = (i * 17 + 3) & 0xff;

  const baseCalls = [];
  const baseReader = {
    totalBytes: diskSize,
    readExact(offset, dst) {
      baseCalls.push({ offset, len: dst.byteLength });
      dst.set(baseImage.subarray(offset, offset + dst.byteLength));
      return true;
    },
  };
  let bmpWrites = 0;
  const bmpHandle = {
    write(view) {
      bmpWrites++;
      return view.byteLength;
    },
    flush() {},
    close() {},
  };

  const handle = createMockSyncAccessHandle(diskSize);
  const disk = new OpfsSyncDisk(handle, diskSize, {
    blockSize,
    baseReader,
    bitmapHandle: bmpHandle,
    coalesceFills: true,
    readAheadBlocks: 4,
  });
  const out = new Uint8Array(blockSize * 2);

  // Multi-block read across blocks 0..1 coalesces and reads ahead 4 blocks (64 KiB) in 1 base call.
  assert.equal(disk.readIntoUint8Array(0, out, blockSize * 2), 0);
  assert.equal(baseCalls.length, 1);
  assert.deepEqual(baseCalls[0], { offset: 0, len: blockSize * 4 });
  assert.deepEqual(out, baseImage.subarray(0, blockSize * 2));

  // Subsequent reads in blocks 2..3 hit OPFS cache with zero base calls.
  assert.equal(disk.readIntoUint8Array(blockSize * 2, out, blockSize * 2), 0);
  assert.equal(baseCalls.length, 1);
  assert.deepEqual(out, baseImage.subarray(blockSize * 2, blockSize * 4));

  // First flush writes bitmap; second flush with no new bitmap mutations skips bitmap write.
  assert.equal(disk.flush(), 0);
  assert.equal(bmpWrites, 1);
  assert.equal(disk.flush(), 0);
  assert.equal(bmpWrites, 1);

  // Reading a new uncached block 4 sequentially triggers read-ahead (4 blocks) and dirties bitmap again.
  assert.equal(disk.readIntoUint8Array(blockSize * 4, out, blockSize), 0);
  assert.equal(baseCalls.length, 2);
  assert.deepEqual(baseCalls[1], { offset: blockSize * 4, len: blockSize * 4 });
  assert.equal(disk.flush(), 0);
  assert.equal(bmpWrites, 2);
  disk.close();
});

test("OpfsSyncDisk falls back cleanly when speculative read-ahead exceeds server range limit", () => {
  const blockSize = 16384;
  const diskSize = blockSize * 8;
  const baseImage = new Uint8Array(diskSize);
  for (let i = 0; i < diskSize; i++) baseImage[i] = (i * 29 + 7) & 0xff;

  const baseCalls = [];
  const baseReader = {
    totalBytes: diskSize,
    readExact(offset, dst) {
      baseCalls.push({ offset, len: dst.byteLength });
      // Reject speculative fetches larger than 32 KiB (2 blocks).
      if (dst.byteLength > blockSize * 2) return false;
      dst.set(baseImage.subarray(offset, offset + dst.byteLength));
      return true;
    },
  };
  const handle = createMockSyncAccessHandle(diskSize);
  const disk = new OpfsSyncDisk(handle, diskSize, {
    blockSize,
    baseReader,
    coalesceFills: true,
    readAheadBlocks: 8,
  });

  // Prime block 0, then request block 1 sequentially (triggers 7-block read-ahead -> fails -> retries 1 block).
  const out = new Uint8Array(blockSize);
  assert.equal(disk.readIntoUint8Array(0, out, 512), 0);
  assert.deepEqual(out.subarray(0, 512), baseImage.subarray(0, 512));
  assert.equal(disk.readIntoUint8Array(blockSize, out, 512), 0);
  assert.deepEqual(out.subarray(0, 512), baseImage.subarray(blockSize, blockSize + 512));
  assert.equal(baseCalls.some((c) => c.len > blockSize * 2), true);
  assert.equal(baseCalls.at(-1).len, blockSize);
  disk.close();
});

function createMockOpfsStorage(initialFiles = {}) {
  const files = new Map();
  for (const [name, data] of Object.entries(initialFiles)) {
    const bytes = data instanceof Uint8Array ? new Uint8Array(data) : new Uint8Array(data);
    files.set(name, { bytes, lastModified: 1000 });
  }
  const makeHandle = (name) => ({
    kind: "file",
    name,
    async getFile() {
      const rec = files.get(name);
      if (!rec) throw new Error(`NotFound: ${name}`);
      return {
        size: rec.bytes.byteLength,
        lastModified: rec.lastModified,
        async arrayBuffer() {
          return rec.bytes.slice().buffer;
        },
      };
    },
    async createSyncAccessHandle() {
      let rec = files.get(name);
      if (!rec) {
        rec = { bytes: new Uint8Array(0), lastModified: Date.now() };
        files.set(name, rec);
      }
      let closed = false;
      return {
        getSize() {
          return rec.bytes.byteLength;
        },
        truncate(newSize) {
          const next = new Uint8Array(newSize);
          next.set(rec.bytes.subarray(0, Math.min(rec.bytes.byteLength, newSize)));
          rec.bytes = next;
        },
        read(view, { at = 0 } = {}) {
          const slice = rec.bytes.subarray(at, at + view.byteLength);
          view.set(slice);
          return slice.byteLength;
        },
        write(view, { at = 0 } = {}) {
          if (at + view.byteLength > rec.bytes.byteLength) {
            const next = new Uint8Array(at + view.byteLength);
            next.set(rec.bytes);
            rec.bytes = next;
          }
          rec.bytes.set(view, at);
          return view.byteLength;
        },
        flush() {},
        close() {
          closed = true;
        },
        get closed() {
          return closed;
        },
      };
    },
  });
  const diskDir = {
    async *entries() {
      for (const name of files.keys()) {
        yield [name, makeHandle(name)];
      }
    },
    async getFileHandle(name, { create = false } = {}) {
      if (!files.has(name)) {
        if (!create) throw new Error(`NotFound: ${name}`);
        files.set(name, { bytes: new Uint8Array(0), lastModified: Date.now() });
      }
      return makeHandle(name);
    },
    async removeEntry(name) {
      if (!files.delete(name)) throw new Error(`NotFound: ${name}`);
    },
  };
  return {
    files,
    storage: {
      async getDirectory() {
        return {
          async getDirectoryHandle(name) {
            if (name !== OPFS_SYNC_DISK_DIR) throw new Error(`NotFoundDir: ${name}`);
            return diskDir;
          },
        };
      },
    },
  };
}

test("isOpfsBitmapComplete validates full and partial trailing block bits accurately", () => {
  assert.equal(isOpfsBitmapComplete(new Uint8Array([0xff]), 8), true);
  assert.equal(isOpfsBitmapComplete(new Uint8Array([0xfe]), 8), false);
  assert.equal(isOpfsBitmapComplete(new Uint8Array([0xff, 0x07]), 11), true);
  assert.equal(isOpfsBitmapComplete(new Uint8Array([0xff, 0x03]), 11), false);
  assert.equal(isOpfsBitmapComplete(new Uint8Array([0xff]), 9), false);
  assert.equal(isOpfsBitmapComplete(new Uint8Array([]), 0), false);
});

test("listOpfsSyncDisks hides incomplete sparse overlays and openOpfsSyncDisk refuses base-less opens", async () => {
  const diskBytes = OPFS_SYNC_BLOCK_SIZE * 10; // 10 blocks -> 2 bitmap bytes (mask 0xff, 0x03)
  const partialBmp = new Uint8Array([0xff, 0x01]); // missing block 9
  const completeBmp = new Uint8Array([0xff, 0x03]); // all 10 blocks populated
  const mock = createMockOpfsStorage({
    "sparse-win11.img": new Uint8Array(diskBytes),
    "sparse-win11.img.bmp": partialBmp,
    "complete-overlay.img": new Uint8Array(diskBytes),
    "complete-overlay.img.bmp": completeBmp,
    "self-contained.img": new Uint8Array(diskBytes),
  });

  const resumable = await listOpfsSyncDisks(mock.storage);
  assert.deepEqual(
    resumable.map((d) => d.fileName).sort(),
    ["complete-overlay.img", "self-contained.img"],
  );

  // Opening an incomplete sparse overlay without a baseReader must throw rather than zero-fill.
  await assert.rejects(
    () =>
      openOpfsSyncDisk({
        fileName: "sparse-win11.img",
        totalBytes: diskBytes,
        baseReader: null,
        reset: false,
        storageObj: mock.storage,
      }),
    /incomplete sparse overlay/,
  );

  // Opening a 100%-complete overlay without a baseReader succeeds and removes the obsolete .bmp sidecar.
  const completeDisk = await openOpfsSyncDisk({
    fileName: "complete-overlay.img",
    totalBytes: diskBytes,
    baseReader: null,
    reset: false,
    storageObj: mock.storage,
  });
  completeDisk.close();
  assert.equal(mock.files.has("complete-overlay.img.bmp"), false);

  // Opening the incomplete overlay WITH a baseReader still works normally.
  const backedDisk = await openOpfsSyncDisk({
    fileName: "sparse-win11.img",
    totalBytes: diskBytes,
    baseReader: {
      totalBytes: diskBytes,
      readExact(_off, dst) {
        dst.fill(0x5a);
        return true;
      },
    },
    reset: false,
    storageObj: mock.storage,
  });
  backedDisk.close();
});
