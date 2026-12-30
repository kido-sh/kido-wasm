/* Dedicated off-vCPU Web Worker running pure-Rust Kirito compilation in private linear memory. */

import {
  JIT_MSG,
  JIT_SNAPSHOT_PAGE_BYTES,
  JIT_SNAPSHOT_REGION_16K_BYTES,
  JIT_WORKER_MAX_EXTRA_ENTRIES,
} from "./worker/jit/protocol.js";

const MAX_CONSECUTIVE_TRAPS = 4;
const REQUIRED_COMPILER_EXPORTS = [
  "kirito_alloc",
  "kirito_dealloc",
  "kirito_compile_snapshot",
  "kirito_out_ptr",
  "kirito_entries_ptr",
  "kirito_entries_len",
  "kirito_page_hash",
  "kirito_used_16k",
  "kirito_abi_version",
];

let compilerModule = null;
let compilerExports = null;
let compilerMemory = null;
let codeBufPtr = 0;
let entriesBufPtr = 0;
let expectedAbiVersion = 0;
let latestBootGen = 0;
let latestCompileGen = 0;
let maxPending = 32;
let maxConcurrentCompiles = 16;
let maxEntriesPerPage = 512;
let activeAsyncCompiles = 0;
let consecutiveTraps = 0;
let canCloneModule = true;
let stopped = false;
let ready = false;
let reinstantiating = false;
let initStarted = false;
const jobQueue = [];

function isStaleJob(job) {
  return (job.bootGen | 0) !== latestBootGen || (job.compileGen | 0) !== latestCompileGen;
}

function isValidJobId(jobId) {
  return Number.isSafeInteger(jobId) && jobId > 0;
}

async function compileCompilerModule(wasmUrl, wasmModule) {
  if (wasmModule instanceof WebAssembly.Module) {
    return wasmModule;
  }
  if (typeof wasmUrl !== "string" || wasmUrl.length === 0) {
    throw new Error("Missing Kirito compiler Wasm URL");
  }
  const origin = self.location?.origin;
  if (!origin || origin === "null") {
    throw new Error("Opaque worker origin blocked for Kirito compiler Wasm fetch");
  }
  const parsed = new URL(wasmUrl, self.location?.href);
  if (parsed.origin !== origin) {
    throw new Error(`Cross-origin Kirito compiler URL blocked: ${parsed.origin}`);
  }
  const res = await fetch(parsed.href, { mode: "same-origin", redirect: "error" });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${parsed.href}`);
  }
  if (typeof WebAssembly.compileStreaming === "function") {
    try {
      return await WebAssembly.compileStreaming(res.clone());
    } catch {
      // Fall through to ArrayBuffer compile.
    }
  }
  const bytes = await res.arrayBuffer();
  return await WebAssembly.compile(bytes);
}

function bindCompilerInstance(inst) {
  const ex = inst.exports;
  if (!(ex.memory instanceof WebAssembly.Memory)) {
    throw new Error("Kirito compiler Wasm binary missing memory export");
  }
  for (let i = 0; i < REQUIRED_COMPILER_EXPORTS.length; i++) {
    const name = REQUIRED_COMPILER_EXPORTS[i];
    if (typeof ex[name] !== "function") {
      throw new Error(`Kirito compiler Wasm binary missing export ${name}`);
    }
  }
  const abiVersion = ex.kirito_abi_version() >>> 0;
  if (expectedAbiVersion !== 0 && abiVersion !== expectedAbiVersion) {
    throw new Error(
      `Kirito compiler ABI mismatch: worker=${abiVersion} host=${expectedAbiVersion}`,
    );
  }
  const newCodePtr = ex.kirito_alloc(JIT_SNAPSHOT_REGION_16K_BYTES) >>> 0;
  const newEntriesPtr = ex.kirito_alloc(JIT_WORKER_MAX_EXTRA_ENTRIES * 4) >>> 0;
  const memLen = ex.memory.buffer.byteLength;
  if (
    !newCodePtr ||
    !newEntriesPtr ||
    newCodePtr + JIT_SNAPSHOT_REGION_16K_BYTES > memLen ||
    newEntriesPtr + JIT_WORKER_MAX_EXTRA_ENTRIES * 4 > memLen
  ) {
    throw new Error("kirito_alloc failed for compiler worker scratch buffers");
  }
  compilerExports = ex;
  compilerMemory = ex.memory;
  codeBufPtr = newCodePtr;
  entriesBufPtr = newEntriesPtr;
  return abiVersion;
}

function dropJobQueue() {
  while (jobQueue.length > 0) {
    const dropped = jobQueue.shift();
    if (!stopped && isValidJobId(dropped?.jobId)) {
      self.postMessage({ type: JIT_MSG.SKIPPED, jobId: dropped.jobId });
    }
  }
}

function enterFatalError(message, jobId = 0) {
  stopped = true;
  ready = false;
  reinstantiating = false;
  dropJobQueue();
  compilerExports = null;
  compilerMemory = null;
  codeBufPtr = 0;
  entriesBufPtr = 0;
  self.postMessage({
    type: JIT_MSG.ERROR,
    ...(isValidJobId(jobId) ? { jobId } : {}),
    fatal: true,
    message,
  });
}

function recoverFromCompilerTrap(jobId) {
  consecutiveTraps++;
  if (consecutiveTraps >= MAX_CONSECUTIVE_TRAPS || !(compilerModule instanceof WebAssembly.Module)) {
    enterFatalError("Kirito compiler trapped repeatedly", jobId);
    return;
  }
  self.postMessage({ type: JIT_MSG.ERROR, jobId, fatal: false });
  compilerExports = null;
  compilerMemory = null;
  codeBufPtr = 0;
  entriesBufPtr = 0;

  // Transparently re-instantiate cached compiler Module so any poisoned RefCell is discarded.
  try {
    const inst = new WebAssembly.Instance(compilerModule, {});
    bindCompilerInstance(inst);
    return;
  } catch {
    // Fall back to async instantiation when synchronous instantiate is disallowed.
  }

  reinstantiating = true;
  WebAssembly.instantiate(compilerModule, {}).then(
    (inst) => {
      if (stopped) return;
      try {
        bindCompilerInstance(inst);
        reinstantiating = false;
        drainJobQueue();
      } catch (err) {
        enterFatalError(err instanceof Error ? err.message : String(err));
      }
    },
    (err) => {
      if (!stopped) {
        enterFatalError(err instanceof Error ? err.message : String(err));
      }
    },
  );
}

function postCompiledReply(
  jobMeta,
  wasmBytes,
  entries,
  pageHash,
  used16k,
  rustMs,
  wasmCompileMs,
  mod,
) {
  if (stopped || isStaleJob(jobMeta)) {
    self.postMessage({ type: JIT_MSG.SKIPPED, jobId: jobMeta.jobId });
    return;
  }
  const base = {
    type: JIT_MSG.COMPILED,
    jobId: jobMeta.jobId,
    bootGen: jobMeta.bootGen,
    compileGen: jobMeta.compileGen,
    pa: jobMeta.pa,
    va: jobMeta.va,
    triggerOff: jobMeta.triggerOff,
    entries,
    wasmLen: wasmBytes.byteLength,
    pageHash,
    used16k,
    rustMs,
    wasmCompileMs,
  };
  if (mod instanceof WebAssembly.Module && canCloneModule) {
    try {
      self.postMessage({ ...base, module: mod }, [entries.buffer]);
      return;
    } catch {
      canCloneModule = false;
    }
  }
  self.postMessage({ ...base, wasmBytes }, [entries.buffer, wasmBytes.buffer]);
}

async function compileWasmAsync(jobMeta, wasmBytes, entries, pageHash, used16k, rustMs) {
  try {
    if (stopped || isStaleJob(jobMeta)) {
      self.postMessage({ type: JIT_MSG.SKIPPED, jobId: jobMeta.jobId });
      return;
    }
    if (!canCloneModule) {
      postCompiledReply(jobMeta, wasmBytes, entries, pageHash, used16k, rustMs, 0, null);
      return;
    }
    const t0 = performance.now();
    const mod = await WebAssembly.compile(wasmBytes);
    const wasmCompileMs = performance.now() - t0;
    postCompiledReply(jobMeta, wasmBytes, entries, pageHash, used16k, rustMs, wasmCompileMs, mod);
  } catch {
    if (!stopped) {
      self.postMessage({ type: JIT_MSG.ERROR, jobId: jobMeta.jobId, fatal: false });
    }
  } finally {
    activeAsyncCompiles = Math.max(0, activeAsyncCompiles - 1);
    drainJobQueue();
  }
}

function processCompileJob(job) {
  if (stopped || !compilerExports || !compilerMemory || !codeBufPtr || !entriesBufPtr) {
    if (!stopped && isValidJobId(job?.jobId)) {
      self.postMessage({ type: JIT_MSG.SKIPPED, jobId: job.jobId });
    }
    return;
  }
  if (!isValidJobId(job?.jobId)) return;

  // Extract only scalar metadata so `codeBytes` and any packed batch buffer are released immediately.
  const jobMeta = {
    jobId: job.jobId,
    bootGen: job.bootGen | 0,
    compileGen: job.compileGen | 0,
    pa: job.pa,
    va: job.va,
    triggerOff: job.triggerOff >>> 0,
  };
  if (
    isStaleJob(jobMeta) ||
    typeof jobMeta.pa !== "bigint" ||
    typeof jobMeta.va !== "bigint"
  ) {
    self.postMessage({ type: JIT_MSG.SKIPPED, jobId: jobMeta.jobId });
    return;
  }

  const codeBytes = job.codeBytes;
  if (
    !(codeBytes instanceof Uint8Array) ||
    (codeBytes.byteLength !== JIT_SNAPSHOT_PAGE_BYTES &&
      codeBytes.byteLength !== JIT_SNAPSHOT_REGION_16K_BYTES)
  ) {
    self.postMessage({ type: JIT_MSG.SKIPPED, jobId: jobMeta.jobId });
    return;
  }

  const rawOffsets = Array.isArray(job.offsets) ? job.offsets : [];
  const offLen = Math.min(rawOffsets.length, JIT_WORKER_MAX_EXTRA_ENTRIES);

  let wasmLen = 0;
  let rustMs = 0;
  let outPtr = 0;
  let entPtr = 0;
  let entLen = 0;
  let pageHash = 0n;
  let used16k = false;
  try {
    const tRust0 = performance.now();
    new Uint8Array(compilerMemory.buffer, codeBufPtr, codeBytes.byteLength).set(codeBytes);
    if (offLen > 0) {
      const entIn = new Uint32Array(compilerMemory.buffer, entriesBufPtr, offLen);
      for (let i = 0; i < offLen; i++) {
        entIn[i] = rawOffsets[i] >>> 0;
      }
    }

    wasmLen =
      compilerExports.kirito_compile_snapshot(
        codeBufPtr,
        codeBytes.byteLength >>> 0,
        jobMeta.pa,
        jobMeta.va,
        offLen > 0 ? entriesBufPtr : 0,
        offLen >>> 0,
        job.flags >>> 0,
        job.features >>> 0,
        job.sharedMemoryMaxPages >>> 0,
      ) | 0;
    rustMs = performance.now() - tRust0;

    if (wasmLen < 0) {
      // Valid arguments returning -1 indicates poisoned RefCell state; recover cleanly.
      recoverFromCompilerTrap(jobMeta.jobId);
      return;
    }
    consecutiveTraps = 0;
    if (wasmLen === 0) {
      self.postMessage({ type: JIT_MSG.SKIPPED, jobId: jobMeta.jobId });
      return;
    }

    outPtr = compilerExports.kirito_out_ptr() >>> 0;
    entPtr = compilerExports.kirito_entries_ptr() >>> 0;
    entLen = compilerExports.kirito_entries_len() >>> 0;
    pageHash = compilerExports.kirito_page_hash();
    used16k = compilerExports.kirito_used_16k() !== 0;
  } catch {
    recoverFromCompilerTrap(jobMeta.jobId);
    return;
  }

  // Copy emitted bytes out of private Wasm memory synchronously before yielding so the next
  // incoming job can overlap Rust compilation while V8 compiles this module asynchronously.
  const memBuf = compilerMemory.buffer;
  if (
    !outPtr ||
    outPtr + wasmLen > memBuf.byteLength ||
    typeof pageHash !== "bigint" ||
    pageHash === 0n ||
    entLen === 0 ||
    entLen > maxEntriesPerPage ||
    !entPtr ||
    (entPtr & 3) !== 0 ||
    entPtr + entLen * 4 > memBuf.byteLength
  ) {
    self.postMessage({ type: JIT_MSG.SKIPPED, jobId: jobMeta.jobId });
    return;
  }

  const wasmBytes = new Uint8Array(wasmLen);
  wasmBytes.set(new Uint8Array(memBuf, outPtr, wasmLen));
  const entries = new Uint32Array(entLen);
  entries.set(new Uint32Array(memBuf, entPtr, entLen));

  activeAsyncCompiles++;
  void compileWasmAsync(jobMeta, wasmBytes, entries, pageHash, used16k, rustMs);
}

function drainJobQueue() {
  while (
    ready &&
    !reinstantiating &&
    !stopped &&
    activeAsyncCompiles < maxConcurrentCompiles &&
    jobQueue.length > 0
  ) {
    processCompileJob(jobQueue.shift());
  }
}

function enqueueOrProcess(job, isolateBufferIfQueued = false) {
  if (!isValidJobId(job?.jobId)) return;
  if (isStaleJob(job)) {
    self.postMessage({ type: JIT_MSG.SKIPPED, jobId: job.jobId });
    return;
  }
  if (ready && !reinstantiating && activeAsyncCompiles < maxConcurrentCompiles) {
    processCompileJob(job);
    return;
  }
  if (jobQueue.length < maxPending) {
    if (isolateBufferIfQueued && job.codeBytes instanceof Uint8Array) {
      job = { ...job, codeBytes: job.codeBytes.slice() };
    }
    jobQueue.push(job);
    return;
  }
  self.postMessage({ type: JIT_MSG.SKIPPED, jobId: job.jobId });
}

self.onmessageerror = () => {
  if (!stopped) {
    enterFatalError("Kirito compiler worker failed to deserialize message");
  }
};

self.onmessage = async (event) => {
  const msg = event?.data;
  if (!msg || typeof msg.type !== "string" || stopped) return;

  if (msg.type === JIT_MSG.STOP) {
    stopped = true;
    ready = false;
    reinstantiating = false;
    jobQueue.length = 0;
    compilerModule = null;
    compilerExports = null;
    compilerMemory = null;
    codeBufPtr = 0;
    entriesBufPtr = 0;
    try {
      self.close?.();
    } catch {
      // Ignore close errors.
    }
    return;
  }

  if (msg.type === JIT_MSG.DISABLE_MODULE_CLONE) {
    canCloneModule = false;
    return;
  }

  if (msg.type === JIT_MSG.CANCEL_BOOT) {
    latestBootGen = msg.bootGen | 0;
    latestCompileGen = msg.compileGen | 0;
    dropJobQueue();
    return;
  }

  if (msg.type === JIT_MSG.COMPILE_BATCH) {
    const jobs = Array.isArray(msg.jobs) ? msg.jobs : [];
    const buf = msg.buffer instanceof ArrayBuffer ? msg.buffer : null;
    for (let i = 0; i < jobs.length; i++) {
      const item = jobs[i];
      if (!item || !isValidJobId(item.jobId)) continue;
      if (item.codeBytes instanceof Uint8Array) {
        const len = item.codeBytes.byteLength;
        if (len !== JIT_SNAPSHOT_PAGE_BYTES && len !== JIT_SNAPSHOT_REGION_16K_BYTES) {
          self.postMessage({ type: JIT_MSG.SKIPPED, jobId: item.jobId });
          continue;
        }
        enqueueOrProcess(item, false);
        continue;
      }
      const validSlice =
        buf !== null &&
        Number.isSafeInteger(item.byteOffset) &&
        item.byteOffset >= 0 &&
        Number.isSafeInteger(item.byteLength) &&
        (item.byteLength === JIT_SNAPSHOT_PAGE_BYTES ||
          item.byteLength === JIT_SNAPSHOT_REGION_16K_BYTES) &&
        item.byteOffset + item.byteLength <= buf.byteLength;
      if (!validSlice) {
        self.postMessage({ type: JIT_MSG.SKIPPED, jobId: item.jobId });
        continue;
      }
      enqueueOrProcess(
        {
          ...item,
          codeBytes: new Uint8Array(buf, item.byteOffset, item.byteLength),
        },
        true,
      );
    }
    return;
  }

  if (msg.type === JIT_MSG.COMPILE) {
    enqueueOrProcess(msg, false);
    return;
  }

  if (msg.type === JIT_MSG.INIT) {
    if (initStarted) return;
    initStarted = true;
    latestBootGen = msg.bootGen | 0;
    latestCompileGen = msg.compileGen | 0;
    expectedAbiVersion =
      Number.isSafeInteger(msg.expectedAbiVersion) && msg.expectedAbiVersion > 0
        ? msg.expectedAbiVersion >>> 0
        : 0;
    if (Number.isSafeInteger(msg.maxPending) && msg.maxPending > 0) {
      maxPending = Math.min(64, msg.maxPending);
    }
    if (Number.isSafeInteger(msg.maxConcurrentCompiles) && msg.maxConcurrentCompiles > 0) {
      maxConcurrentCompiles = Math.min(32, msg.maxConcurrentCompiles);
    } else {
      maxConcurrentCompiles = Math.min(16, maxPending);
    }
    if (Number.isSafeInteger(msg.maxEntriesPerPage) && msg.maxEntriesPerPage > 0) {
      maxEntriesPerPage = Math.min(4096, msg.maxEntriesPerPage);
    }
    try {
      const mod = await compileCompilerModule(msg.wasmUrl, msg.wasmModule);
      if (stopped) return;
      const inst = await WebAssembly.instantiate(mod, {});
      if (stopped) return;
      const abiVersion = bindCompilerInstance(inst);
      compilerModule = mod;
      ready = true;
      self.postMessage({ type: JIT_MSG.READY, abiVersion });
      drainJobQueue();
    } catch (err) {
      enterFatalError(err instanceof Error ? err.message : String(err));
    }
  }
};
