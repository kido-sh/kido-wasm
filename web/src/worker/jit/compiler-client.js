/* Client managing the dedicated off-vCPU Kirito compiler Web Worker with safe fallback. */

import { JIT_MSG, isValidCompiledMessage } from "./protocol.js";

const DEFAULT_INIT_TIMEOUT_MS = 10_000;

function defaultWorkerFactory() {
  return new Worker(new URL("../../kirito-compiler-worker.js", import.meta.url), {
    type: "module",
  });
}

/**
 * Manages asynchronous Kirito compilation jobs on a dedicated private-memory Web Worker.
 *
 * All completed replies are buffered into `readyResults` and drained exclusively at clean
 * VM safepoints so Wasm registration never re-enters JSPI steps, Metal RPCs, or snapshots.
 */
export class KiritoCompilerClient {
  constructor({
    maxInFlight = 16,
    maxEntriesPerPage = 512,
    initTimeoutMs = DEFAULT_INIT_TIMEOUT_MS,
    workerFactory = defaultWorkerFactory,
    onJobReleased = null,
    onFallbackRequeue = null,
    onResultsReady = null,
    onStaleDropped = null,
    onCompileError = null,
    onModeChanged = null,
  } = {}) {
    this.maxInFlight = Math.max(1, maxInFlight | 0);
    this.maxEntriesPerPage = Math.max(1, maxEntriesPerPage | 0);
    this.initTimeoutMs = Math.max(0, Number(initTimeoutMs) || 0);
    this._workerFactory = workerFactory;
    this._onJobReleased = onJobReleased;
    this._onFallbackRequeue = onFallbackRequeue;
    this._onResultsReady = onResultsReady;
    this._onStaleDropped = onStaleDropped;
    this._onCompileError = onCompileError;
    this._onModeChanged = onModeChanged;

    this.worker = null;
    this.state = "idle"; // "idle" | "starting" | "ready" | "fallback" | "disposed"
    this.bootGen = 0;
    this.compileGen = 0;
    this.expectedAbiVersion = 0;
    this.nextJobId = 1;
    this.activeJobs = new Map();
    this._inflightWorkerJobIds = new Set();
    this.readyResults = [];
    this._initTimer = null;
  }

  isWorkerEnabled() {
    return this.state === "starting" || this.state === "ready";
  }

  isReady() {
    return this.state === "ready";
  }

  workerOutstanding() {
    return this._inflightWorkerJobIds.size;
  }

  inFlightCount() {
    return this._inflightWorkerJobIds.size + this.readyResults.length;
  }

  availableSlots() {
    return Math.max(0, this.maxInFlight - this.inFlightCount());
  }

  hasReadyResults() {
    return this.readyResults.length > 0;
  }

  start({
    wasmUrl = null,
    bootGen = 0,
    compileGen = 0,
    expectedAbiVersion = 0,
  } = {}) {
    this.bootGen = bootGen | 0;
    this.compileGen = compileGen | 0;
    this.expectedAbiVersion =
      Number.isSafeInteger(expectedAbiVersion) && expectedAbiVersion > 0
        ? expectedAbiVersion >>> 0
        : 0;
    if (this.state === "starting" || this.state === "ready") {
      return true;
    }
    if (this.state === "fallback" || this.state === "disposed") {
      return false;
    }
    const canSpawn =
      typeof this._workerFactory === "function" &&
      (this._workerFactory !== defaultWorkerFactory || typeof Worker === "function");
    if (!canSpawn || !wasmUrl || this.expectedAbiVersion === 0) {
      this._enterFallback();
      return false;
    }

    let worker = null;
    try {
      worker = this._workerFactory();
    } catch {
      this._enterFallback();
      return false;
    }
    if (!worker || typeof worker.postMessage !== "function") {
      this._enterFallback();
      return false;
    }

    this.worker = worker;
    this.state = "starting";

    worker.onmessage = (event) => {
      this._handleMessage(event?.data);
    };
    worker.onerror = () => {
      this._enterFallback();
    };
    worker.onmessageerror = () => {
      this._enterFallback();
    };

    if (this.initTimeoutMs > 0) {
      this._initTimer = setTimeout(() => {
        this._initTimer = null;
        if (this.state === "starting") {
          this._enterFallback();
        }
      }, this.initTimeoutMs);
      this._initTimer?.unref?.();
    }

    try {
      worker.postMessage({
        type: JIT_MSG.INIT,
        wasmUrl,
        bootGen: this.bootGen,
        compileGen: this.compileGen,
        expectedAbiVersion: this.expectedAbiVersion,
        maxPending: this.maxInFlight,
        maxConcurrentCompiles: this.maxInFlight,
        maxEntriesPerPage: this.maxEntriesPerPage,
      });
    } catch {
      this._enterFallback();
      return false;
    }
    return true;
  }

  disableModuleCloning() {
    if (!this.worker || !this.isWorkerEnabled()) return;
    try {
      this.worker.postMessage({ type: JIT_MSG.DISABLE_MODULE_CLONE });
    } catch {
      // Ignore postMessage failure on closing worker.
    }
  }

  submit(job, meta) {
    if (!this.isReady() || !this.worker) return false;
    if (this.inFlightCount() >= this.maxInFlight) return false;

    const jobId =
      Number.isSafeInteger(meta?.jobId) && meta.jobId > 0 ? meta.jobId : this.nextJobId++;
    const record = {
      ...meta,
      jobId,
      bootGen: job.bootGen | 0,
      compileGen: job.compileGen | 0,
      pa: job.pa,
      va: job.va,
      triggerOff: job.triggerOff >>> 0,
    };
    this.activeJobs.set(jobId, record);
    this._inflightWorkerJobIds.add(jobId);

    const payload = {
      type: JIT_MSG.COMPILE,
      jobId,
      bootGen: record.bootGen,
      compileGen: record.compileGen,
      pa: job.pa,
      va: job.va,
      triggerOff: record.triggerOff,
      offsets: job.offsets,
      codeBytes: job.codeBytes,
      flags: job.flags >>> 0,
      features: job.features >>> 0,
      sharedMemoryMaxPages: job.sharedMemoryMaxPages >>> 0,
    };

    try {
      const transfers =
        job.codeBytes instanceof Uint8Array && job.codeBytes.buffer instanceof ArrayBuffer
          ? [job.codeBytes.buffer]
          : [];
      this.worker.postMessage(payload, transfers);
      return true;
    } catch {
      this.activeJobs.delete(jobId);
      this._inflightWorkerJobIds.delete(jobId);
      this._enterFallback();
      return false;
    }
  }

  /**
   * Dispatch multiple compile snapshots from a single poll slice in one `postMessage` IPC,
   * transferring each snapshot's `ArrayBuffer` directly with zero extra memcpy.
   */
  submitBatch(items) {
    if (!Array.isArray(items) || items.length === 0) return true;
    if (items.length === 1) {
      return this.submit(items[0].job, items[0].meta);
    }
    if (!this.isReady() || !this.worker) return false;
    if (this.inFlightCount() + items.length > this.maxInFlight) return false;

    const wireJobs = [];
    const registeredIds = [];
    const transfers = [];
    const seenBuffers = new Set();

    for (let i = 0; i < items.length; i++) {
      const { job, meta } = items[i];
      const jobId =
        Number.isSafeInteger(meta?.jobId) && meta.jobId > 0 ? meta.jobId : this.nextJobId++;
      const record = {
        ...meta,
        jobId,
        bootGen: job.bootGen | 0,
        compileGen: job.compileGen | 0,
        pa: job.pa,
        va: job.va,
        triggerOff: job.triggerOff >>> 0,
      };
      this.activeJobs.set(jobId, record);
      this._inflightWorkerJobIds.add(jobId);
      registeredIds.push(jobId);

      if (
        job.codeBytes instanceof Uint8Array &&
        job.codeBytes.buffer instanceof ArrayBuffer &&
        !seenBuffers.has(job.codeBytes.buffer)
      ) {
        seenBuffers.add(job.codeBytes.buffer);
        transfers.push(job.codeBytes.buffer);
      }
      wireJobs.push({
        jobId,
        bootGen: record.bootGen,
        compileGen: record.compileGen,
        pa: job.pa,
        va: job.va,
        triggerOff: record.triggerOff,
        offsets: job.offsets,
        codeBytes: job.codeBytes,
        flags: job.flags >>> 0,
        features: job.features >>> 0,
        sharedMemoryMaxPages: job.sharedMemoryMaxPages >>> 0,
      });
    }

    try {
      this.worker.postMessage(
        {
          type: JIT_MSG.COMPILE_BATCH,
          jobs: wireJobs,
        },
        transfers,
      );
      return true;
    } catch {
      for (let i = 0; i < registeredIds.length; i++) {
        this.activeJobs.delete(registeredIds[i]);
        this._inflightWorkerJobIds.delete(registeredIds[i]);
      }
      this._enterFallback();
      return false;
    }
  }

  drainReadyResults() {
    if (this.readyResults.length === 0) return [];
    return this.readyResults.splice(0);
  }

  requeueReadyResult(item) {
    const wasEmpty = this.readyResults.length === 0;
    this.readyResults.push(item);
    if (wasEmpty) {
      this._onResultsReady?.();
    }
  }

  cancelPa(pa) {
    const cancelled = [];
    for (const [jobId, meta] of this.activeJobs) {
      if (meta.pa === pa) {
        this.activeJobs.delete(jobId);
        cancelled.push(meta);
      }
    }
    if (this.readyResults.length > 0) {
      const kept = [];
      for (const item of this.readyResults) {
        if (item.meta.pa === pa) {
          cancelled.push(item.meta);
          this._onStaleDropped?.();
        } else {
          kept.push(item);
        }
      }
      this.readyResults = kept;
    }
    for (const meta of cancelled) {
      this._onJobReleased?.(meta);
    }
    return cancelled.length;
  }

  cancelAll(newBootGen, newCompileGen) {
    this.bootGen = newBootGen | 0;
    this.compileGen = newCompileGen | 0;

    const released = [];
    for (const meta of this.activeJobs.values()) {
      released.push(meta);
    }
    this.activeJobs.clear();
    if (this.readyResults.length > 0) {
      for (const item of this.readyResults) {
        released.push(item.meta);
        this._onStaleDropped?.();
      }
      this.readyResults.length = 0;
    }
    for (const meta of released) {
      this._onJobReleased?.(meta);
    }

    if (this.worker && this.isWorkerEnabled()) {
      try {
        this.worker.postMessage({
          type: JIT_MSG.CANCEL_BOOT,
          bootGen: this.bootGen,
          compileGen: this.compileGen,
        });
      } catch {
        this._enterFallback();
      }
    }
  }

  dispose() {
    this._clearInitTimer();
    this.state = "disposed";
    this._onModeChanged?.(false);
    this._inflightWorkerJobIds.clear();
    this._releaseAllPending(false);
    if (this.worker) {
      try {
        this.worker.postMessage({ type: JIT_MSG.STOP });
      } catch {
        // Ignore postMessage failure during shutdown.
      }
      try {
        this.worker.terminate?.();
      } catch {
        // Ignore terminate failure during shutdown.
      }
      this.worker = null;
    }
  }

  _clearInitTimer() {
    if (this._initTimer !== null) {
      clearTimeout(this._initTimer);
      this._initTimer = null;
    }
  }

  _handleMessage(msg) {
    if (!msg || typeof msg.type !== "string" || !this.isWorkerEnabled()) return;

    if (msg.type === JIT_MSG.READY) {
      this._clearInitTimer();
      const workerAbi = Number.isSafeInteger(msg.abiVersion) ? msg.abiVersion >>> 0 : 0;
      if (workerAbi === 0 || workerAbi !== this.expectedAbiVersion) {
        this._enterFallback();
        return;
      }
      this.state = "ready";
      this._onModeChanged?.(true);
      return;
    }

    if (msg.type === JIT_MSG.ERROR && msg.fatal) {
      if (Number.isSafeInteger(msg.jobId)) {
        this._inflightWorkerJobIds.delete(msg.jobId);
        const fatalMeta = this.activeJobs.get(msg.jobId);
        if (fatalMeta) {
          this.activeJobs.delete(msg.jobId);
          this._onJobReleased?.(fatalMeta);
        }
      }
      this._onCompileError?.();
      this._enterFallback();
      return;
    }

    if (msg.type === JIT_MSG.SKIPPED || msg.type === JIT_MSG.ERROR) {
      if (Number.isSafeInteger(msg.jobId)) {
        this._inflightWorkerJobIds.delete(msg.jobId);
      }
      const meta = this.activeJobs.get(msg.jobId);
      if (meta) {
        this.activeJobs.delete(msg.jobId);
        this._onJobReleased?.(meta);
      }
      if (msg.type === JIT_MSG.ERROR) {
        this._onCompileError?.();
      }
      return;
    }

    if (msg.type === JIT_MSG.COMPILED) {
      if (Number.isSafeInteger(msg.jobId)) {
        this._inflightWorkerJobIds.delete(msg.jobId);
      }
      const meta = this.activeJobs.get(msg.jobId);
      if (!meta) {
        this._onStaleDropped?.();
        return;
      }
      this.activeJobs.delete(msg.jobId);

      const staleGen =
        (msg.bootGen | 0) !== this.bootGen ||
        (msg.compileGen | 0) !== this.compileGen ||
        meta.bootGen !== this.bootGen ||
        meta.compileGen !== this.compileGen;
      if (staleGen || !isValidCompiledMessage(msg, this.maxEntriesPerPage)) {
        this._onStaleDropped?.();
        this._onJobReleased?.(meta);
        return;
      }

      const wasEmpty = this.readyResults.length === 0;
      this.readyResults.push({ meta, reply: msg });
      if (wasEmpty) {
        this._onResultsReady?.();
      }
    }
  }

  _releaseAllPending(requeueForInline) {
    const released = [];
    for (const meta of this.activeJobs.values()) {
      released.push(meta);
    }
    this.activeJobs.clear();
    for (const item of this.readyResults) {
      released.push(item.meta);
    }
    this.readyResults.length = 0;
    for (const meta of released) {
      this._onJobReleased?.(meta);
      if (requeueForInline) {
        this._onFallbackRequeue?.(meta);
      }
    }
  }

  _enterFallback() {
    if (this.state === "disposed") return;
    this._clearInitTimer();
    this.state = "fallback";
    this._onModeChanged?.(false);
    this._inflightWorkerJobIds.clear();
    if (this.worker) {
      try {
        this.worker.terminate?.();
      } catch {
        // Ignore worker terminate error.
      }
      this.worker = null;
    }
    this._releaseAllPending(true);
  }
}
