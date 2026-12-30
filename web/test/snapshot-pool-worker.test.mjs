import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { Worker as NodeWorker } from "node:worker_threads";

import {
  KLZ4_CODEC_LZ4,
  KLZ4_CODEC_RAW,
  KLZ4_CODEC_ZERO,
  PAGE_SIZE,
  crc32Bytes,
} from "../src/snapshot/format.js";
import { Lz4CodecPool, resolveCodecPoolPolicy } from "../src/snapshot/lz4-pool.js";
import { handleLz4WorkerMessage } from "../src/snapshot/lz4-worker.js";

const TEST_DIR = path.dirname(fileURLToPath(import.meta.url));
const SIMD_WASM_PATH = path.resolve(TEST_DIR, "../public/kido_lz4_simd.wasm");
const LZ4_WORKER_URL = new URL("../src/snapshot/lz4-worker.js", import.meta.url).href;

function makePatternRam(totalBytes) {
  const out = new Uint8Array(totalBytes);
  const pages = totalBytes / PAGE_SIZE;
  for (let p = 0; p < pages; p++) {
    const off = p * PAGE_SIZE;
    if (p % 5 === 0) continue; // zero page
    if (p % 5 === 1) {
      out.subarray(off, off + PAGE_SIZE).fill((p * 17) & 0xff);
    } else if (p % 5 === 2) {
      out[off + 4095] = (p + 1) & 0xff; // single tail byte
    } else if (p % 5 === 3) {
      let x = (0x9e3779b9 ^ p) >>> 0;
      for (let i = 0; i < PAGE_SIZE; i++) {
        x ^= (x << 13) >>> 0;
        x ^= x >>> 17;
        x ^= (x << 5) >>> 0;
        out[off + i] = x & 0xff;
      }
    } else {
      for (let i = 0; i < PAGE_SIZE; i++) out[off + i] = (i & 31) ^ (p & 0xff);
    }
  }
  return out;
}

/**
 * Spawn the REAL `web/src/snapshot/lz4-worker.js` inside a genuine Node `worker_threads`
 * thread with a Web Worker compatible `{ onmessage, onerror, postMessage, terminate }` shim.
 */
function spawnRealLz4NodeWorker() {
  const bootstrap = `
    import { parentPort } from "node:worker_threads";
    import { handleLz4WorkerMessage } from ${JSON.stringify(LZ4_WORKER_URL)};
    parentPort.on("message", (msg) => {
      handleLz4WorkerMessage(
        msg,
        (payload, transfer) => parentPort.postMessage(payload, transfer || []),
        () => process.exit(0),
      );
    });
  `;
  const nw = new NodeWorker(bootstrap, { eval: true });
  const adapter = {
    onmessage: null,
    onerror: null,
    postMessage(msg, transfer = []) {
      nw.postMessage(msg, transfer);
    },
    terminate() {
      void nw.terminate();
    },
  };
  nw.on("message", (data) => {
    adapter.onmessage?.({ data });
  });
  nw.on("error", (err) => {
    adapter.onerror?.(err);
  });
  return adapter;
}

/**
 * Deterministic in-process mock worker driving real `handleLz4WorkerMessage` with optional
 * delay and fault hooks for testing worker failure and cancellation ordering.
 */
function createFaultableWorkerFactory({
  delayMs = 0,
  onDispatch = null,
} = {}) {
  const created = [];
  const factory = (workerId) => {
    let terminated = false;
    let queue = Promise.resolve();
    const state = { id: workerId, inFlight: 0, maxInFlightSeen: 0, terminated: false };
    const w = {
      onmessage: null,
      onerror: null,
      crashNow(message = "injected worker crash") {
        terminated = true;
        state.terminated = true;
        w.onerror?.(new Error(message));
      },
      postMessage(msg) {
        if (terminated) return;
        const deliver = async () => {
          if (terminated) return;
          if (msg.type === "compress-chunk" || msg.type === "decompress-chunk") {
            state.inFlight++;
            if (state.inFlight > state.maxInFlightSeen) state.maxInFlightSeen = state.inFlight;
          }
          try {
            if (onDispatch) {
              const override = await onDispatch(w, msg, state);
              if (override === "handled") return;
            }
            if (delayMs > 0) {
              await new Promise((r) => setTimeout(r, delayMs));
            }
            if (terminated) return;
            handleLz4WorkerMessage(
              msg,
              (payload) => {
                if (!terminated) w.onmessage?.({ data: payload });
              },
              () => {
                terminated = true;
                state.terminated = true;
              },
            );
          } finally {
            if (msg.type === "compress-chunk" || msg.type === "decompress-chunk") {
              state.inFlight--;
            }
          }
        };
        queue = queue.then(deliver, deliver);
      },
      terminate() {
        terminated = true;
        state.terminated = true;
      },
    };
    created.push({ worker: w, state });
    return w;
  };
  return { factory, created };
}

test("resolveCodecPoolPolicy caps worker count by chunk count, hardwareConcurrency, and runtime", () => {
  // Single chunk never spawns worker threads.
  assert.deepEqual(
    resolveCodecPoolPolicy({
      requestedWorkers: 4,
      hardwareConcurrency: 16,
      numChunks: 1,
      hasSharedMemory: true,
      hasWorkers: true,
    }),
    { parallel: false, workerCount: 1, useSab: false, maxInFlight: 1 },
  );

  // 2 chunks on 16-core host spawns at most 2 workers (never 4 idle workers).
  const twoChunks = resolveCodecPoolPolicy({
    requestedWorkers: 4,
    hardwareConcurrency: 16,
    numChunks: 2,
    hasSharedMemory: true,
    hasWorkers: true,
  });
  assert.equal(twoChunks.parallel, true);
  assert.equal(twoChunks.workerCount, 2);

  // 2-core host caps at 2 workers even for 1024 chunks.
  const lowCore = resolveCodecPoolPolicy({
    requestedWorkers: 4,
    hardwareConcurrency: 2,
    numChunks: 1024,
    hasSharedMemory: true,
    hasWorkers: true,
  });
  assert.equal(lowCore.workerCount, 2);

  // 1-core host or forceSingleThreaded stays local.
  assert.equal(
    resolveCodecPoolPolicy({
      requestedWorkers: 4,
      hardwareConcurrency: 1,
      numChunks: 64,
      hasSharedMemory: true,
      hasWorkers: true,
    }).parallel,
    false,
  );
  assert.equal(
    resolveCodecPoolPolicy({
      requestedWorkers: 4,
      hardwareConcurrency: 8,
      numChunks: 64,
      hasSharedMemory: true,
      hasWorkers: false,
    }).parallel,
    false,
  );
});

test("4 real Node worker_threads running real lz4-worker.js round-trip SAB RAM bit-exact and enforce GuestRam bounds", async () => {
  const wasmModule = await WebAssembly.compile(fs.readFileSync(SIMD_WASM_PATH));
  const ramPtr = 64 * 1024;
  const ramSize = 1024 * 1024; // 256 pages across 8 chunks of 32 pages
  const chunkPages = 32;
  const sab = new SharedArrayBuffer(ramPtr + ramSize + 64 * 1024);
  const srcPattern = makePatternRam(ramSize);
  new Uint8Array(sab, ramPtr, ramSize).set(srcPattern);

  const pool = new Lz4CodecPool({
    workerCount: 4,
    wasmModule,
    hardwareConcurrency: 8,
    workerFactory: () => spawnRealLz4NodeWorker(),
  });

  try {
    const chunks = [];
    const compStats = await pool.compressChunksFromMemory({
      memoryBuffer: sab,
      ramPtr,
      ramSize,
      chunkPages,
      onChunkReady: (idx, res) => {
        assert.equal(idx, chunks.length, "chunks must emit in strict ascending order");
        chunks.push(res);
      },
    });
    assert.equal(compStats.workerCount, 4);
    assert.equal(compStats.simdActive, true);
    assert.equal(chunks.length, 8);

    // Dirty entire GuestRam SAB and verify guard regions outside [ramPtr, ramPtr+ramSize) stay untouched.
    const guardPre = new Uint8Array(sab, 0, ramPtr);
    const guardPost = new Uint8Array(sab, ramPtr + ramSize, 64 * 1024);
    guardPre.fill(0xaa);
    guardPost.fill(0xbb);
    new Uint8Array(sab, ramPtr, ramSize).fill(0xee);

    const directory = chunks.map((c, idx) => ({
      chunkIdx: idx,
      startPage: idx * chunkPages,
      pagesInChunk: chunkPages,
      codec: c.codec,
      presentPages: c.presentPages,
      bitmapLen: c.bitmapLen,
      storedLen: c.storedLen,
      rawCrc32: c.rawCrc32,
      storedCrc32: c.storedCrc32,
      fileOffset: idx,
    }));

    const decStats = await pool.decompressChunksIntoMemory({
      memoryBuffer: sab,
      ramPtr,
      ramSize,
      chunkPages,
      ramReused: true,
      directory,
      readChunkBytes: (idx) => chunks[idx].storedBytes ?? new Uint8Array(0),
    });
    assert.equal(decStats.workerCount, 4);
    assert.deepEqual(new Uint8Array(sab, ramPtr, ramSize), srcPattern);
    assert.ok(guardPre.every((b) => b === 0xaa), "pre-GuestRam guard memory must be untouched");
    assert.ok(guardPost.every((b) => b === 0xbb), "post-GuestRam guard memory must be untouched");

    // Verify real lz4-worker.js rejects chunkByteOffset + chunkBytes > ramSize.
    let errReply = null;
    const w = spawnRealLz4NodeWorker();
    await new Promise((resolve) => {
      w.onmessage = (ev) => {
        if (ev.data.type === "ready") {
          w.postMessage({
            type: "compress-chunk",
            jobId: 1,
            chunkIdx: 0,
            pagesInChunk: 16,
            ramPtr,
            ramSize,
            chunkByteOffset: ramSize - 8 * PAGE_SIZE, // overflows ramSize into guardPost!
            bufferGen: 1,
          });
        } else if (ev.data.type === "chunk-error") {
          errReply = ev.data;
          resolve();
        }
      };
      w.postMessage({ type: "init", workerId: 99, wasmModule, vmBuffer: sab, bufferGen: 1, maxChunkPages: 32 });
    });
    w.terminate();
    assert.ok(errReply && /bounds/i.test(errReply.message), "worker must reject OOB GuestRam slice");
  } finally {
    pool.dispose();
  }
});

test("readChunkBytes and onChunkReady failures always drain all in-flight workers before rejecting", async () => {
  const wasmModule = await WebAssembly.compile(fs.readFileSync(SIMD_WASM_PATH));
  const ramSize = 512 * 1024; // 128 pages = 8 chunks of 16 pages
  const chunkPages = 16;
  const sab = new SharedArrayBuffer(ramSize);
  new Uint8Array(sab).set(makePatternRam(ramSize));

  // Track active in-flight worker writes; verify zero workers are still running when promise rejects!
  let activeInFlight = 0;
  let lateWriteAfterReject = false;
  let rejected = false;

  const { factory } = createFaultableWorkerFactory({
    delayMs: 20,
    onDispatch: async (_w, msg) => {
      if (msg.type === "compress-chunk" || msg.type === "decompress-chunk") {
        activeInFlight++;
        await new Promise((r) => setTimeout(r, 25));
        if (rejected) lateWriteAfterReject = true;
        activeInFlight--;
      }
      return null;
    },
  });

  const pool = new Lz4CodecPool({
    workerCount: 4,
    wasmModule,
    hardwareConcurrency: 8,
    workerFactory: factory,
  });

  try {
    // 1. Compress failure inside onChunkReady must drain all in-flight workers first.
    await assert.rejects(
      async () => {
        try {
          await pool.compressChunksFromMemory({
            memoryBuffer: sab,
            ramPtr: 0,
            ramSize,
            chunkPages,
            onChunkReady: (idx) => {
              if (idx === 1) throw new Error("disk full on chunk 1");
            },
          });
        } catch (err) {
          rejected = true;
          throw err;
        }
      },
      /disk full on chunk 1/,
    );
    assert.equal(activeInFlight, 0, "all compress workers must drain before reject");
    await new Promise((r) => setTimeout(r, 40));
    assert.equal(lateWriteAfterReject, false, "no worker may run after compress reject");

    // 2. Capture valid chunks then fail readChunkBytes on chunk 4 during decompress.
    rejected = false;
    lateWriteAfterReject = false;
    const saved = [];
    await pool.compressChunksFromMemory({
      memoryBuffer: sab,
      ramPtr: 0,
      ramSize,
      chunkPages,
      onChunkReady: (_i, res) => saved.push(res),
    });
    const dir = saved.map((c, idx) => ({
      chunkIdx: idx,
      startPage: idx * chunkPages,
      pagesInChunk: chunkPages,
      codec: c.codec,
      presentPages: c.presentPages,
      bitmapLen: c.bitmapLen,
      storedLen: c.storedLen,
      rawCrc32: c.rawCrc32,
      storedCrc32: c.storedCrc32,
      fileOffset: idx,
    }));

    await assert.rejects(
      async () => {
        try {
          await pool.decompressChunksIntoMemory({
            memoryBuffer: sab,
            ramPtr: 0,
            ramSize,
            chunkPages,
            ramReused: true,
            directory: dir,
            readChunkBytes: async (idx) => {
              if (idx === 4) throw new Error("OPFS read error on chunk 4");
              return saved[idx].storedBytes ?? new Uint8Array(0);
            },
          });
        } catch (err) {
          rejected = true;
          throw err;
        }
      },
      /OPFS read error on chunk 4/,
    );
    assert.equal(activeInFlight, 0, "all decompress workers must drain before reject");
    await new Promise((r) => setTimeout(r, 40));
    assert.equal(lateWriteAfterReject, false, "no worker may write SAB after decompress reject");
  } finally {
    pool.dispose();
  }
});

test("unshared copy-back catches exceptions and refreshes detached ArrayBuffers via getMemoryBuffer", async () => {
  const wasmModule = await WebAssembly.compile(fs.readFileSync(SIMD_WASM_PATH));
  const ramSize = 256 * 1024; // 4 chunks of 16 pages
  const chunkPages = 16;
  const pattern = makePatternRam(ramSize);

  // 1. Simulate WebAssembly.Memory.grow replacing an unshared ArrayBuffer mid-restore.
  let currentBuf = new ArrayBuffer(ramSize);
  new Uint8Array(currentBuf).set(pattern);

  const { factory } = createFaultableWorkerFactory({ delayMs: 2 });
  const pool = new Lz4CodecPool({
    workerCount: 2,
    wasmModule,
    hardwareConcurrency: 4,
    workerFactory: factory,
  });

  try {
    const saved = [];
    await pool.compressChunksFromMemory({
      memoryBuffer: currentBuf,
      getMemoryBuffer: () => currentBuf,
      ramPtr: 0,
      ramSize,
      chunkPages,
      onChunkReady: (_i, res) => saved.push(res),
    });
    const dir = saved.map((c, idx) => ({
      chunkIdx: idx,
      startPage: idx * chunkPages,
      pagesInChunk: chunkPages,
      codec: c.codec,
      presentPages: c.presentPages,
      bitmapLen: c.bitmapLen,
      storedLen: c.storedLen,
      rawCrc32: c.rawCrc32,
      storedCrc32: c.storedCrc32,
      fileOffset: idx,
    }));

    // Replace currentBuf (simulating memory.grow) on chunk 2 read.
    currentBuf = new ArrayBuffer(ramSize);
    await pool.decompressChunksIntoMemory({
      memoryBuffer: currentBuf,
      getMemoryBuffer: () => currentBuf,
      ramPtr: 0,
      ramSize,
      chunkPages,
      ramReused: true,
      directory: dir,
      readChunkBytes: async (idx) => {
        if (idx === 2) {
          const grown = new ArrayBuffer(ramSize * 2);
          new Uint8Array(grown, 0, ramSize).set(new Uint8Array(currentBuf, 0, ramSize));
          currentBuf = grown;
        }
        return saved[idx].storedBytes ?? new Uint8Array(0);
      },
    });
    assert.deepEqual(new Uint8Array(currentBuf, 0, ramSize), pattern);

    // 2. If getMemoryBuffer returns a shrunk/detached buffer during copy-back, restore MUST reject (not swallow!).
    let shrink = false;
    await assert.rejects(
      () =>
        pool.decompressChunksIntoMemory({
          memoryBuffer: currentBuf,
          getMemoryBuffer: () => (shrink ? new ArrayBuffer(4096) : currentBuf),
          ramPtr: 0,
          ramSize,
          chunkPages,
          ramReused: true,
          directory: dir,
          readChunkBytes: async (idx) => {
            if (idx === 1) shrink = true;
            return saved[idx].storedBytes ?? new Uint8Array(0);
          },
        }),
      /detached or shrunk/i,
    );
  } finally {
    pool.dispose();
  }
});

test("worker crash unblocks waiterQueue without deadlock and rebuilds pool cleanly on next op", async () => {
  const wasmModule = await WebAssembly.compile(fs.readFileSync(SIMD_WASM_PATH));
  const ramSize = 512 * 1024; // 8 chunks of 16 pages
  const chunkPages = 16;
  const sab = new SharedArrayBuffer(ramSize);
  new Uint8Array(sab).set(makePatternRam(ramSize));

  let shouldCrash = true;
  const { factory } = createFaultableWorkerFactory({
    delayMs: 5,
    onDispatch: async (w, msg) => {
      if (shouldCrash && msg.type === "compress-chunk") {
        w.crashNow("simulated OOM crash in codec worker");
        return "handled";
      }
      return null;
    },
  });

  const pool = new Lz4CodecPool({
    workerCount: 2,
    wasmModule,
    hardwareConcurrency: 4,
    workerFactory: factory,
  });

  try {
    // Must reject promptly (never deadlock waiterQueue!) when all workers crash.
    await assert.rejects(
      () =>
        pool.compressChunksFromMemory({
          memoryBuffer: sab,
          ramPtr: 0,
          ramSize,
          chunkPages,
          onChunkReady: () => {},
        }),
      /simulated OOM crash|no live workers/i,
    );
    assert.equal(pool.workers.length, 0);
    assert.equal(pool.idleWorkers.length, 0);
    assert.equal(pool.initialized, false, "pool must reset initialized=false when all workers die");

    // Subsequent operation rebuilds fresh workers and succeeds!
    shouldCrash = false;
    const chunks = [];
    const stats = await pool.compressChunksFromMemory({
      memoryBuffer: sab,
      ramPtr: 0,
      ramSize,
      chunkPages,
      onChunkReady: (_i, res) => chunks.push(res),
    });
    assert.equal(chunks.length, 8);
    assert.equal(stats.workerCount, 2);
  } finally {
    pool.dispose();
  }
});

test("single-threaded fallback without SAB/Workers and mid-flight dispose leave zero leaks", async () => {
  const ramSize = 256 * 1024;
  const chunkPages = 16;
  const buf = new ArrayBuffer(ramSize);
  const src = makePatternRam(ramSize);
  new Uint8Array(buf).set(src);

  const fallbackPool = new Lz4CodecPool({ forceSingleThreaded: true });
  const saved = [];
  const cStats = await fallbackPool.compressChunksFromMemory({
    memoryBuffer: buf,
    ramPtr: 0,
    ramSize,
    chunkPages,
    onChunkReady: (_i, res) => saved.push(res),
  });
  assert.equal(cStats.workerCount, 1);

  new Uint8Array(buf).fill(0x99);
  const dir = saved.map((c, idx) => ({
    chunkIdx: idx,
    startPage: idx * chunkPages,
    pagesInChunk: chunkPages,
    codec: c.codec,
    presentPages: c.presentPages,
    bitmapLen: c.bitmapLen,
    storedLen: c.storedLen,
    rawCrc32: c.rawCrc32,
    storedCrc32: c.storedCrc32,
    fileOffset: idx,
  }));
  await fallbackPool.decompressChunksIntoMemory({
    memoryBuffer: buf,
    ramPtr: 0,
    ramSize,
    chunkPages,
    ramReused: true,
    directory: dir,
    readChunkBytes: (idx) => saved[idx].storedBytes ?? new Uint8Array(0),
  });
  assert.deepEqual(new Uint8Array(buf), src);
  fallbackPool.dispose();
  fallbackPool.dispose(); // idempotent

  // Mid-flight dispose cleanly rejects in-flight work.
  const { factory, created } = createFaultableWorkerFactory({ delayMs: 30 });
  const pool2 = new Lz4CodecPool({
    workerCount: 2,
    hardwareConcurrency: 4,
    workerFactory: factory,
  });
  const sab = new SharedArrayBuffer(ramSize);
  new Uint8Array(sab).set(src);
  const p = pool2.compressChunksFromMemory({
    memoryBuffer: sab,
    ramPtr: 0,
    ramSize,
    chunkPages,
    onChunkReady: () => {},
  });
  await new Promise((r) => setTimeout(r, 10));
  pool2.dispose();
  await assert.rejects(() => p, /disposed/i);
  assert.ok(created.every((c) => c.state.terminated));
});

test("dead-after-ready worker during sibling init is excluded and 1-chunk local fallback still uses SIMD128", async () => {
  const wasmModule = await WebAssembly.compile(fs.readFileSync(SIMD_WASM_PATH));
  const ramSize = 256 * 1024;
  const chunkPages = 16;
  const sab = new SharedArrayBuffer(ramSize);
  new Uint8Array(sab).set(makePatternRam(ramSize));

  // Worker 0 sends "ready" immediately, then crashes BEFORE worker 1 finishes init!
  let w0Ref = null;
  const factory = (workerId) => {
    const w = {
      onmessage: null,
      onerror: null,
      postMessage(msg) {
        if (msg.type === "init") {
          if (workerId === 0) {
            w0Ref = w;
            handleLz4WorkerMessage(msg, (p) => w.onmessage?.({ data: p }), () => {});
          } else {
            setTimeout(() => {
              // Crash worker 0 before worker 1 finishes ready!
              w0Ref?.onerror?.(new Error("worker 0 crashed during sibling init"));
              handleLz4WorkerMessage(msg, (p) => w.onmessage?.({ data: p }), () => {});
            }, 15);
          }
          return;
        }
        handleLz4WorkerMessage(msg, (p) => w.onmessage?.({ data: p }), () => {});
      },
      terminate() {},
    };
    return w;
  };

  const pool = new Lz4CodecPool({
    workerCount: 2,
    wasmModule,
    hardwareConcurrency: 4,
    workerFactory: factory,
  });

  try {
    const initInfo = await pool.ensureInitialized(sab, chunkPages, 4);
    assert.equal(pool.workers.length, 1, "dead-after-ready worker must NOT be pushed into workers");
    assert.equal(pool.idleWorkers.length, 1);
    assert.equal(initInfo.workerCount, 1);

    // 1-chunk local op after parallel init MUST still initialize and use Wasm-SIMD128 localCodec!
    const singleInfo = await pool.ensureInitialized(sab, chunkPages, 1);
    assert.equal(singleInfo.parallel, false);
    assert.equal(singleInfo.simdActive, true, "1-chunk local fallback must use loaded SIMD128 module");
    assert.ok(pool.localCodec, "localCodec must be created for 1-chunk ops");

    // Dispose during readChunkBytes must stop decompress cleanly without dispatching further work.
    const saved = [];
    await pool.compressChunksFromMemory({
      memoryBuffer: sab,
      ramPtr: 0,
      ramSize,
      chunkPages,
      onChunkReady: (_i, res) => saved.push(res),
    });
    const dir = saved.map((c, idx) => ({
      chunkIdx: idx,
      startPage: idx * chunkPages,
      pagesInChunk: chunkPages,
      codec: c.codec,
      presentPages: c.presentPages,
      bitmapLen: c.bitmapLen,
      storedLen: c.storedLen,
      rawCrc32: c.rawCrc32,
      storedCrc32: c.storedCrc32,
      fileOffset: idx,
    }));
    await assert.rejects(
      () =>
        pool.decompressChunksIntoMemory({
          memoryBuffer: sab,
          ramPtr: 0,
          ramSize,
          chunkPages,
          ramReused: true,
          directory: dir,
          readChunkBytes: async (idx) => {
            if (idx === 1) pool.dispose();
            return saved[idx].storedBytes ?? new Uint8Array(0);
          },
        }),
      /disposed/i,
    );
  } finally {
    pool.dispose();
  }
});
