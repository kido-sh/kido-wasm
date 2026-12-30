/**
 * Parallel Wasm-SIMD128 LZ4 snapshot codec pool with centralized runtime policy,
 * automatic single-threaded Wasm/JS fallback, bounded in-flight SAB drain on errors,
 * and strict lifecycle disposal.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  KLZ4_CODEC_ZERO,
  PAGE_SIZE,
  SnapshotCorruptionError,
  crc32Combine,
} from "./format.js";
import {
  compressRamChunkJs,
  decompressRamChunkJs,
  isZeroSliceJs,
} from "./lz4-fallback.js";
import { WasmChunkCodecDriver } from "./wasm-codec-driver.js";

export const DEFAULT_CODEC_WORKERS = 4;
export const MAX_CODEC_WORKERS = 8;

function isSharedArrayBuffer(buf) {
  return typeof SharedArrayBuffer === "function" && buf instanceof SharedArrayBuffer;
}

function detectHardwareConcurrency() {
  if (typeof navigator !== "undefined" && Number(navigator.hardwareConcurrency) > 0) {
    return Math.floor(Number(navigator.hardwareConcurrency));
  }
  return DEFAULT_CODEC_WORKERS;
}

/**
 * Single explicit runtime policy governing codec pool sizing and fallback selection
 * across hardware concurrency, SharedArrayBuffer availability, and snapshot chunk count.
 */
export function resolveCodecPoolPolicy({
  requestedWorkers = DEFAULT_CODEC_WORKERS,
  hardwareConcurrency = detectHardwareConcurrency(),
  numChunks = 1,
  hasSharedMemory = false,
  hasWorkers = typeof Worker === "function",
  forceSingleThreaded = false,
} = {}) {
  const hw = Math.max(1, Math.floor(Number(hardwareConcurrency) || 1));
  const req = Math.max(1, Math.min(MAX_CODEC_WORKERS, Math.floor(Number(requestedWorkers) || 1)));
  const chunks = Math.max(1, Math.floor(Number(numChunks) || 1));
  const maxWorkers = Math.max(1, Math.min(req, hw, MAX_CODEC_WORKERS));

  if (forceSingleThreaded || !hasWorkers || maxWorkers <= 1 || chunks <= 1) {
    return {
      parallel: false,
      workerCount: 1,
      useSab: false,
      maxInFlight: 1,
    };
  }

  // Never spawn more workers than chunks (e.g., 2 chunks -> 2 workers, never 4 idle workers).
  // Without SharedArrayBuffer, cap worker fan-out to avoid excessive ArrayBuffer copies.
  const workerCap = hasSharedMemory ? maxWorkers : Math.min(maxWorkers, DEFAULT_CODEC_WORKERS);
  const workerCount = Math.max(1, Math.min(workerCap, chunks));
  if (workerCount <= 1) {
    return {
      parallel: false,
      workerCount: 1,
      useSab: false,
      maxInFlight: 1,
    };
  }

  return {
    parallel: true,
    workerCount,
    useSab: Boolean(hasSharedMemory),
    maxInFlight: Math.max(workerCount * 2, 4),
  };
}

export class Lz4CodecPool {
  constructor({
    workerCount = DEFAULT_CODEC_WORKERS,
    wasmUrl = null,
    wasmModule = null,
    forceSingleThreaded = false,
    workerFactory = null,
    hardwareConcurrency = null,
  } = {}) {
    this.hardwareConcurrency =
      hardwareConcurrency !== null
        ? Math.max(1, Math.floor(Number(hardwareConcurrency) || 1))
        : detectHardwareConcurrency();
    this.requestedWorkers = Math.max(
      1,
      Math.min(MAX_CODEC_WORKERS, Math.floor(Number(workerCount) || DEFAULT_CODEC_WORKERS)),
    );
    this.wasmUrl = wasmUrl;
    this.wasmModule = wasmModule instanceof WebAssembly.Module ? wasmModule : null;
    this.forceSingleThreaded = Boolean(forceSingleThreaded);
    this.workerFactory = typeof workerFactory === "function" ? workerFactory : null;

    this.workers = [];
    this.boundBuffer = null;
    this.boundBufferGen = 0;
    this.localCodec = null;
    this.simdActive = false;
    this.initialized = false;
    this.initPromise = null;
    this.disposed = false;
    this.nextJobId = 1;
    this.pendingJobs = new Map();
    this.idleWorkers = [];
    this.waiterQueue = [];
  }

  async _loadWasmModule() {
    if (this.wasmModule) return this.wasmModule;
    if (!this.wasmUrl || typeof fetch !== "function") return null;
    try {
      const res = await fetch(this.wasmUrl);
      if (!res.ok) return null;
      if (typeof WebAssembly.compileStreaming === "function") {
        try {
          this.wasmModule = await WebAssembly.compileStreaming(res.clone());
          return this.wasmModule;
        } catch {
          // Fall back to ArrayBuffer compile.
        }
      }
      const buf = await res.arrayBuffer();
      this.wasmModule = await WebAssembly.compile(buf);
      return this.wasmModule;
    } catch {
      return null;
    }
  }

  _hasWorkerRuntime() {
    if (this.forceSingleThreaded) return false;
    return Boolean(this.workerFactory || typeof Worker === "function");
  }

  _ensureLocalCodec(mod) {
    if (this.localCodec) return;
    if (mod) {
      try {
        this.localCodec = new WasmChunkCodecDriver(mod);
        this.simdActive = this.localCodec.hasSimd128;
      } catch {
        this.localCodec = null;
        this.simdActive = false;
      }
    }
  }

  async _spawnWorkers(targetCount, mod, sab, maxChunkPages) {
    const existingCount = this.workers.length;
    const toSpawn = targetCount - existingCount;
    if (toSpawn <= 0) return;

    const spawned = [];
    try {
      const initPromises = [];
      for (let k = 0; k < toSpawn; k++) {
        const workerId = existingCount + k;
        const w = this.workerFactory
          ? this.workerFactory(workerId)
          : new Worker(new URL("./lz4-worker.js", import.meta.url), { type: "module" });
        const slot = { id: workerId, worker: w, busy: false, alive: true };
        spawned.push(slot);

        initPromises.push(
          new Promise((resolve, reject) => {
            let settled = false;
            const onMsg = (ev) => {
              const m = ev.data;
              if (!m) return;
              if (m.type === "ready" && !settled) {
                settled = true;
                resolve(Boolean(m.hasSimd128));
              } else if (m.type === "init-error" && !settled) {
                settled = true;
                reject(new Error(m.message || "LZ4 worker init failed"));
              } else if (m.type === "chunk-result" || m.type === "chunk-error") {
                this._handleWorkerMessage(slot, m);
              }
            };
            w.onmessage = onMsg;
            w.onerror = (err) => {
              const msg = err?.message || "LZ4 codec worker crashed";
              if (!settled) {
                slot.alive = false;
                settled = true;
                reject(new Error(msg));
              } else {
                this._handleWorkerCrash(slot, new Error(msg));
              }
            };
            w.postMessage({
              type: "init",
              workerId,
              wasmModule: mod,
              vmBuffer: sab,
              bufferGen: this.boundBufferGen,
              maxChunkPages,
            });
          }),
        );
      }

      const simdFlags = await Promise.all(initPromises);
      if (this.disposed) {
        for (const s of spawned) {
          try {
            s.worker.terminate();
          } catch {
            // Ignore terminate errors.
          }
        }
        return;
      }
      for (const s of spawned) {
        if (!s.alive) continue;
        this.workers.push(s);
        this.idleWorkers.push(s);
      }
      const allNewSimd = simdFlags.every(Boolean) && Boolean(mod);
      this.simdActive = existingCount > 0 ? this.simdActive && allNewSimd : allNewSimd;
    } catch {
      for (const s of spawned) {
        s.alive = false;
        try {
          s.worker.terminate();
        } catch {
          // Ignore teardown errors during fallback.
        }
      }
    }
  }

  async ensureInitialized(memoryBuffer = null, maxChunkPages = 1024, numChunks = null) {
    if (this.disposed) {
      throw new Error("Lz4CodecPool is disposed");
    }

    const policy = resolveCodecPoolPolicy({
      requestedWorkers: this.requestedWorkers,
      hardwareConcurrency: this.hardwareConcurrency,
      numChunks: numChunks ?? this.requestedWorkers,
      hasSharedMemory: isSharedArrayBuffer(memoryBuffer),
      hasWorkers: this._hasWorkerRuntime(),
      forceSingleThreaded: this.forceSingleThreaded,
    });

    if (this.initPromise) {
      await this.initPromise;
    }

    if (this.disposed) {
      throw new Error("Lz4CodecPool is disposed");
    }

    const needParallelScale =
      policy.parallel && this.workers.length < policy.workerCount;
    const needLocal = !policy.parallel && !this.localCodec;

    if (!this.initialized || needParallelScale || needLocal) {
      this.initPromise = (async () => {
        const mod = await this._loadWasmModule();
        if (this.disposed) return;

        const sab = isSharedArrayBuffer(memoryBuffer) ? memoryBuffer : null;
        if (this.workers.length === 0) {
          this.boundBuffer = sab;
          this.boundBufferGen = sab ? ((this.boundBufferGen + 1) >>> 0) || 1 : 0;
        } else {
          this._rebindBufferIfNeeded(memoryBuffer);
        }

        if (policy.parallel && this.workers.length < policy.workerCount) {
          await this._spawnWorkers(policy.workerCount, mod, sab, maxChunkPages);
        }

        if (this.disposed) return;
        if (this.workers.length === 0 || !policy.parallel) {
          this._ensureLocalCodec(mod);
        }
        this.initialized = true;
      })();

      try {
        await this.initPromise;
      } finally {
        this.initPromise = null;
      }
    }

    if (this.disposed) {
      throw new Error("Lz4CodecPool is disposed");
    }
    this._rebindBufferIfNeeded(memoryBuffer);

    const parallelActive = policy.parallel && this.workers.length > 0;
    return {
      workerCount: parallelActive ? this.workers.length : 1,
      simdActive: parallelActive
        ? this.simdActive
        : Boolean(this.localCodec ? this.localCodec.hasSimd128 : false),
      parallel: parallelActive,
      policy,
    };
  }

  _rebindBufferIfNeeded(memoryBuffer) {
    const sab = isSharedArrayBuffer(memoryBuffer) ? memoryBuffer : null;
    if (sab === this.boundBuffer) return;
    this.boundBuffer = sab;
    this.boundBufferGen = ((this.boundBufferGen + 1) >>> 0) || 1;
    for (const slot of this.workers) {
      if (slot.alive) {
        slot.worker.postMessage({
          type: "rebind-buffer",
          vmBuffer: sab,
          bufferGen: this.boundBufferGen,
        });
      }
    }
  }

  _acquireWorker() {
    if (this.disposed) {
      return Promise.reject(new Error("Lz4CodecPool disposed"));
    }
    while (this.idleWorkers.length > 0) {
      const slot = this.idleWorkers.shift();
      if (!slot.alive) continue;
      slot.busy = true;
      return Promise.resolve(slot);
    }
    if (this.workers.length === 0) {
      return Promise.reject(new Error("LZ4 codec pool has no live workers"));
    }
    return new Promise((resolve, reject) => {
      this.waiterQueue.push({ resolve, reject });
    });
  }

  _releaseWorker(slot) {
    slot.busy = false;
    if (this.disposed || !slot.alive) return;
    if (this.waiterQueue.length > 0) {
      const next = this.waiterQueue.shift();
      slot.busy = true;
      next.resolve(slot);
    } else {
      this.idleWorkers.push(slot);
    }
  }

  _handleWorkerMessage(slot, msg) {
    const pending = this.pendingJobs.get(msg.jobId);
    if (!pending) return;
    this.pendingJobs.delete(msg.jobId);
    this._releaseWorker(slot);
    if (msg.type === "chunk-result") {
      pending.resolve(msg);
    } else {
      const text = msg.message || `chunk ${msg.chunkIdx} codec error`;
      pending.reject(msg.isCorruption ? new SnapshotCorruptionError(text) : new Error(text));
    }
  }

  _handleWorkerCrash(slot, err) {
    if (!slot.alive) return;
    slot.alive = false;
    slot.busy = false;

    // Remove dead slot from both active worker list and idle queue.
    const wIdx = this.workers.indexOf(slot);
    if (wIdx >= 0) this.workers.splice(wIdx, 1);
    const iIdx = this.idleWorkers.indexOf(slot);
    if (iIdx >= 0) this.idleWorkers.splice(iIdx, 1);

    try {
      slot.worker.terminate();
    } catch {
      // Ignore terminate error.
    }

    for (const [jobId, pending] of this.pendingJobs.entries()) {
      if (pending.slot === slot) {
        this.pendingJobs.delete(jobId);
        pending.reject(err);
      }
    }

    // If zero live workers remain, unblock all waiters and allow future pool rebuild/fallback.
    if (this.workers.length === 0) {
      this.initialized = false;
      for (const waiter of this.waiterQueue.splice(0)) {
        waiter.reject(err);
      }
    }
  }

  _dispatchToWorker(slot, payload, transfer = []) {
    if (this.disposed || !slot.alive) {
      return Promise.reject(new Error("LZ4 codec worker unavailable"));
    }
    const jobId = this.nextJobId++;
    return new Promise((resolve, reject) => {
      this.pendingJobs.set(jobId, { resolve, reject, slot });
      try {
        slot.worker.postMessage({ ...payload, jobId }, transfer);
      } catch (err) {
        this.pendingJobs.delete(jobId);
        this._releaseWorker(slot);
        reject(err);
      }
    });
  }

  /**
   * Compress all guest RAM chunks in `[ramPtr, ramPtr + ramSize)` across the pool
   * (or single-threaded fallback), delivering completed chunks to `onChunkReady(chunkIdx, res)`
   * in strict ascending chunk index order. Always drains all dispatched worker jobs before
   * returning or throwing so GuestRam is never accessed after return.
   */
  async compressChunksFromMemory({
    memoryBuffer,
    getMemoryBuffer = null,
    ramPtr,
    ramSize,
    chunkPages,
    onChunkReady,
  }) {
    const readMemBuf = typeof getMemoryBuffer === "function" ? getMemoryBuffer : () => memoryBuffer;
    const initialBuf = readMemBuf();
    if (
      !initialBuf ||
      !Number.isSafeInteger(ramPtr) ||
      !Number.isSafeInteger(ramSize) ||
      ramPtr < 0 ||
      ramSize <= 0 ||
      (ramSize % PAGE_SIZE) !== 0 ||
      ramPtr + ramSize > initialBuf.byteLength
    ) {
      throw new Error("compressChunksFromMemory: invalid guest RAM memory range");
    }
    const totalPages = ramSize / PAGE_SIZE;
    const numChunks = Math.ceil(totalPages / chunkPages);
    const info = await this.ensureInitialized(initialBuf, chunkPages, numChunks);
    const liveBuf = readMemBuf();
    const useSab = isSharedArrayBuffer(liveBuf) && this.boundBuffer === liveBuf;

    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    let totalPresentPages = 0;
    let totalStoredBytes = 0;

    if (!info.parallel) {
      for (let idx = 0; idx < numChunks; idx++) {
        if (this.disposed) throw new Error("Lz4CodecPool disposed");
        const curBuf = readMemBuf();
        if (!curBuf || ramPtr + ramSize > curBuf.byteLength) {
          throw new Error("compressChunksFromMemory: memory buffer detached or shrunk");
        }
        const startPage = idx * chunkPages;
        const pagesInChunk = Math.min(chunkPages, totalPages - startPage);
        const slice = new Uint8Array(
          curBuf,
          ramPtr + startPage * PAGE_SIZE,
          pagesInChunk * PAGE_SIZE,
        );
        const res = this.localCodec
          ? this.localCodec.compressChunk(slice, pagesInChunk)
          : compressRamChunkJs(slice);
        totalPresentPages += res.presentPages;
        totalStoredBytes += res.storedLen;
        await onChunkReady(idx, res);
      }
      const elapsedMs = Math.max(
        0.001,
        (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0,
      );
      return {
        numChunks,
        totalPresentPages,
        totalStoredBytes,
        workerCount: 1,
        simdActive: info.simdActive,
        elapsedMs,
        throughputMiBs: ramSize / (1024 * 1024) / (elapsedMs / 1000),
      };
    }

    const maxInFlight = info.policy.maxInFlight;
    const completed = new Map();
    const inflightPromises = new Set();
    let nextDispatch = 0;
    let nextEmit = 0;
    let failedErr = null;
    let drainChain = Promise.resolve();
    let wakeLoop = null;
    const signalProgress = () => {
      if (wakeLoop) {
        const fn = wakeLoop;
        wakeLoop = null;
        fn();
      }
    };
    const waitProgress = () =>
      new Promise((resolve) => {
        wakeLoop = resolve;
      });

    const scheduleDrain = () => {
      drainChain = drainChain
        .then(async () => {
          while (!failedErr && completed.has(nextEmit)) {
            const idx = nextEmit++;
            const res = completed.get(idx);
            completed.delete(idx);
            totalPresentPages += res.presentPages;
            totalStoredBytes += res.storedLen;
            await onChunkReady(idx, res);
          }
          signalProgress();
        })
        .catch((err) => {
          if (!failedErr) failedErr = err;
          signalProgress();
        });
      return drainChain;
    };

    const launchAvailable = async () => {
      while (!failedErr && nextDispatch < numChunks && inflightPromises.size < maxInFlight) {
        if (nextDispatch - nextEmit >= maxInFlight * 2) {
          break;
        }
        const idx = nextDispatch++;
        const startPage = idx * chunkPages;
        const pagesInChunk = Math.min(chunkPages, totalPages - startPage);
        const chunkByteOffset = startPage * PAGE_SIZE;
        const chunkBytes = pagesInChunk * PAGE_SIZE;

        // Non-SAB optimization: skip copying & transferring completely zero chunks to workers.
        if (!useSab) {
          const curBuf = readMemBuf();
          if (!curBuf || ramPtr + ramSize > curBuf.byteLength) {
            failedErr = new Error("compressChunksFromMemory: memory buffer detached or shrunk");
            signalProgress();
            break;
          }
          const srcSlice = new Uint8Array(curBuf, ramPtr + chunkByteOffset, chunkBytes);
          if (isZeroSliceJs(srcSlice)) {
            completed.set(idx, {
              codec: KLZ4_CODEC_ZERO,
              presentPages: 0,
              bitmapLen: 0,
              storedLen: 0,
              rawCrc32: 0,
              storedCrc32: 0,
              storedBytes: null,
            });
            void scheduleDrain();
            continue;
          }
        }

        let slot;
        try {
          slot = await this._acquireWorker();
        } catch (err) {
          if (!failedErr) failedErr = err;
          signalProgress();
          break;
        }
        if (failedErr) {
          this._releaseWorker(slot);
          signalProgress();
          break;
        }

        let payload;
        let transfer = [];
        if (useSab) {
          payload = {
            type: "compress-chunk",
            chunkIdx: idx,
            pagesInChunk,
            ramPtr,
            ramSize,
            chunkByteOffset,
            bufferGen: this.boundBufferGen,
          };
        } else {
          const curBuf = readMemBuf();
          if (!curBuf || ramPtr + ramSize > curBuf.byteLength) {
            this._releaseWorker(slot);
            failedErr = new Error("compressChunksFromMemory: memory buffer detached or shrunk");
            signalProgress();
            break;
          }
          const copy = new Uint8Array(chunkBytes);
          copy.set(new Uint8Array(curBuf, ramPtr + chunkByteOffset, chunkBytes));
          payload = {
            type: "compress-chunk",
            chunkIdx: idx,
            pagesInChunk,
            rawBytes: copy,
          };
          transfer = [copy.buffer];
        }

        const p = this._dispatchToWorker(slot, payload, transfer)
          .then((res) => {
            if (!failedErr) {
              completed.set(idx, res);
              void scheduleDrain();
            } else {
              signalProgress();
            }
          })
          .catch((err) => {
            if (!failedErr) failedErr = err;
            signalProgress();
          });
        inflightPromises.add(p);
        void p.finally(() => {
          inflightPromises.delete(p);
          signalProgress();
        });
      }
    };

    try {
      while (!failedErr && (nextEmit < numChunks || inflightPromises.size > 0)) {
        await launchAvailable();
        if (failedErr) break;
        if (nextEmit >= numChunks && inflightPromises.size === 0) break;
        if (completed.has(nextEmit)) {
          await drainChain;
          continue;
        }
        await waitProgress();
      }
    } finally {
      // CRITICAL: always await every dispatched worker job before returning or throwing
      // so vCPUs are never resumed while a codec worker is still reading GuestRam.
      if (inflightPromises.size > 0) {
        await Promise.allSettled(Array.from(inflightPromises));
      }
      await drainChain.catch((err) => {
        if (!failedErr) failedErr = err;
      });
    }

    if (failedErr) {
      throw failedErr;
    }

    const elapsedMs = Math.max(
      0.001,
      (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0,
    );
    return {
      numChunks,
      totalPresentPages,
      totalStoredBytes,
      workerCount: this.workers.length,
      simdActive: this.simdActive,
      elapsedMs,
      throughputMiBs: ramSize / (1024 * 1024) / (elapsedMs / 1000),
    };
  }

  /**
   * Stream-decompress validated `KLZ4` RAM chunks across the pool directly in-place
   * into `[ramPtr, ramPtr + ramSize)`. Always drains every dispatched worker job before
   * returning or throwing so aborted restores never suffer late SAB writes / UAF.
   */
  async decompressChunksIntoMemory({
    memoryBuffer,
    getMemoryBuffer = null,
    ramPtr,
    ramSize,
    chunkPages,
    ramReused,
    directory,
    readChunkBytes,
  }) {
    const readMemBuf = typeof getMemoryBuffer === "function" ? getMemoryBuffer : () => memoryBuffer;
    const initialBuf = readMemBuf();
    if (
      !initialBuf ||
      !Number.isSafeInteger(ramPtr) ||
      !Number.isSafeInteger(ramSize) ||
      ramPtr < 0 ||
      ramSize <= 0 ||
      (ramSize % PAGE_SIZE) !== 0 ||
      ramPtr + ramSize > initialBuf.byteLength
    ) {
      throw new Error("decompressChunksIntoMemory: invalid guest RAM memory range");
    }

    let activeChunks = 0;
    for (let i = 0; i < directory.length; i++) {
      if (directory[i].codec !== KLZ4_CODEC_ZERO || ramReused) {
        activeChunks++;
      }
    }
    const info = await this.ensureInitialized(initialBuf, chunkPages, Math.max(1, activeChunks));
    const liveBuf = readMemBuf();
    const useSab = isSharedArrayBuffer(liveBuf) && this.boundBuffer === liveBuf;
    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    let totalStoredBytes = 0;

    if (!info.parallel) {
      for (let i = 0; i < directory.length; i++) {
        if (this.disposed) throw new Error("Lz4CodecPool disposed");
        const entry = directory[i];
        const storedBytes =
          entry.storedLen > 0
            ? await readChunkBytes(entry.chunkIdx, entry.fileOffset, entry.storedLen)
            : new Uint8Array(0);
        if (this.disposed) throw new Error("Lz4CodecPool disposed");
        totalStoredBytes += entry.storedLen;
        const curBuf = readMemBuf();
        if (!curBuf || ramPtr + ramSize > curBuf.byteLength) {
          throw new Error("decompressChunksIntoMemory: memory buffer detached or shrunk");
        }
        const dstChunk = new Uint8Array(
          curBuf,
          ramPtr + entry.startPage * PAGE_SIZE,
          entry.pagesInChunk * PAGE_SIZE,
        );
        const args = {
          storedBytes,
          pagesInChunk: entry.pagesInChunk,
          codec: entry.codec,
          presentPages: entry.presentPages,
          expectedRawCrc32: entry.rawCrc32,
          expectedStoredCrc32: entry.storedCrc32,
          ramReused: Boolean(ramReused),
          dstChunk,
        };
        if (this.localCodec) {
          this.localCodec.decompressChunk(args);
        } else {
          decompressRamChunkJs(args);
        }
      }
    } else {
      const inflightPromises = new Set();
      const maxInFlight = info.policy.maxInFlight;
      let firstErr = null;

      try {
        for (let i = 0; i < directory.length; i++) {
          if (firstErr) break;
          const entry = directory[i];
          if (entry.codec === KLZ4_CODEC_ZERO && !ramReused) {
            continue;
          }
          while (inflightPromises.size >= maxInFlight && !firstErr) {
            await Promise.race(inflightPromises).catch(() => {});
          }
          if (firstErr) break;

          const storedBytes =
            entry.storedLen > 0
              ? await readChunkBytes(entry.chunkIdx, entry.fileOffset, entry.storedLen)
              : new Uint8Array(0);
          totalStoredBytes += entry.storedLen;
          if (this.disposed) {
            if (!firstErr) firstErr = new Error("Lz4CodecPool disposed");
            break;
          }
          if (firstErr) break;

          let sendBuf = storedBytes;
          if (
            sendBuf.byteLength > 0 &&
            (isSharedArrayBuffer(sendBuf.buffer) ||
              sendBuf.byteOffset !== 0 ||
              sendBuf.byteLength !== sendBuf.buffer.byteLength)
          ) {
            sendBuf = storedBytes.slice();
          }
          const transfer = sendBuf.byteLength > 0 ? [sendBuf.buffer] : [];
          const slot = await this._acquireWorker();
          if (firstErr) {
            this._releaseWorker(slot);
            break;
          }

          const expectedChunkBytes = entry.pagesInChunk * PAGE_SIZE;
          const p = this._dispatchToWorker(
            slot,
            {
              type: "decompress-chunk",
              chunkIdx: entry.chunkIdx,
              pagesInChunk: entry.pagesInChunk,
              ramPtr,
              ramSize,
              chunkByteOffset: entry.startPage * PAGE_SIZE,
              bufferGen: this.boundBufferGen,
              codec: entry.codec,
              presentPages: entry.presentPages,
              rawCrc32: entry.rawCrc32,
              storedCrc32: entry.storedCrc32,
              ramReused: Boolean(ramReused),
              storedBytes: sendBuf,
              returnDecodedBytes: !useSab,
            },
            transfer,
          )
            .then((res) => {
              if (!useSab) {
                if (
                  !(res.decodedBytes instanceof Uint8Array) ||
                  res.decodedBytes.byteLength !== expectedChunkBytes
                ) {
                  throw new Error(
                    `decoded chunk ${entry.chunkIdx} byte length mismatch (${res.decodedBytes?.byteLength} != ${expectedChunkBytes})`,
                  );
                }
                const curBuf = readMemBuf();
                if (!curBuf || ramPtr + ramSize > curBuf.byteLength) {
                  throw new Error(
                    "decompressChunksIntoMemory: memory buffer detached or shrunk during copy-back",
                  );
                }
                const dstOff = ramPtr + entry.startPage * PAGE_SIZE;
                new Uint8Array(curBuf, dstOff, expectedChunkBytes).set(res.decodedBytes);
              }
            })
            .catch((err) => {
              if (!firstErr) firstErr = err;
            });
          inflightPromises.add(p);
          void p.finally(() => inflightPromises.delete(p));
        }
      } catch (err) {
        if (!firstErr) firstErr = err;
      } finally {
        // CRITICAL: always wait for every dispatched worker job to finish writing SAB
        // before returning/throwing so aborted restores cannot free/reuse active RAM.
        if (inflightPromises.size > 0) {
          await Promise.allSettled(Array.from(inflightPromises));
        }
      }

      if (firstErr) {
        throw firstErr;
      }
    }

    let chunksCombinedStoredCrc = 0;
    for (let i = 0; i < directory.length; i++) {
      const e = directory[i];
      if (e.storedLen > 0) {
        chunksCombinedStoredCrc = crc32Combine(chunksCombinedStoredCrc, e.storedCrc32, e.storedLen);
      }
    }

    const elapsedMs = Math.max(
      0.001,
      (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0,
    );
    return {
      totalStoredBytes,
      chunksCombinedStoredCrc,
      workerCount: info.parallel ? this.workers.length : 1,
      simdActive: info.simdActive,
      elapsedMs,
      throughputMiBs: ramSize / (1024 * 1024) / (elapsedMs / 1000),
    };
  }

  /**
   * Explicitly terminate all codec workers, release Wasm scratch memory, and reject any
   * in-flight jobs cleanly without unhandled rejections. Idempotent.
   */
  dispose() {
    if (this.disposed) return;
    this.disposed = true;

    const err = new Error("Lz4CodecPool disposed");
    for (const pending of this.pendingJobs.values()) {
      pending.reject(err);
    }
    this.pendingJobs.clear();

    for (const waiter of this.waiterQueue.splice(0)) {
      waiter.reject(err);
    }
    this.idleWorkers.length = 0;

    for (const slot of this.workers.splice(0)) {
      slot.alive = false;
      try {
        slot.worker.postMessage({ type: "dispose" });
      } catch {
        // Ignore postMessage failure on shutdown.
      }
      try {
        slot.worker.terminate();
      } catch {
        // Ignore terminate failure.
      }
    }

    if (this.localCodec) {
      this.localCodec.dispose();
      this.localCodec = null;
    }
    this.boundBuffer = null;
    this.initialized = false;
  }
}
