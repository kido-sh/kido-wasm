/* Kirito ARM64-to-Wasm JIT coordinator: request batching, off-vCPU dispatch, and public facade. */

import { resolveKiritoFeatureMask } from "../wasm-features.js";
import { toPtr } from "../wasm64-abi.js";
import {
  JIT_CONSERVATIVE_RESERVE_BYTES,
  clearReservedCodeBytes,
  evictColdJitPagesIfOverBudget as evictColdPagesWithDeps,
  isHardCodeBudgetReached,
  reserveCodeBytes,
  resetJitCodeAccounting,
} from "./jit/code-budget.js";
import { KiritoCompilerClient } from "./jit/compiler-client.js";
import { drainJitInvalidations as drainInvalidationsWithHooks } from "./jit/invalidations.js";
import {
  JIT_SNAPSHOT_BUF_BYTES,
  JIT_SNAPSHOT_HEADER_BYTES,
  deriveKiritoCompilerWasmUrl,
  readSnapshotHeader,
} from "./jit/protocol.js";
import {
  buildSelfTestJitWasmModule,
  encodeSleb128,
  encodeUleb128,
  encodeWasmSection,
  encodeWasmStr,
  runJitTableSelfTest,
} from "./jit/self-test.js";
import {
  allocJitSlot,
  broadcastKiritoInstall,
  broadcastKiritoInvalidate,
  clearAllAllocatedTableSlots,
  freeJitSlot,
  initJitTablePool,
  reapJitFreeSlots,
  retireJitRecord,
} from "./jit/slot-pool.js";
import {
  claimInFlightMeta,
  compileAndInstallJitEntryInline,
  installReadyCompiledUnits,
  releaseInFlightMeta,
  vaHalfBit,
} from "./jit/unit-installer.js";
import {
  JIT_BATCH_MAX_ENTRIES,
  JIT_DEFAULT_HOT_THRESHOLD,
  JIT_MAX_COMPILES_PER_SLICE,
  JIT_MAX_ENTRIES_PER_PAGE,
  JIT_MAX_INFLIGHT_COMPILES,
  JIT_MAX_REQUESTS_PER_POLL,
  st,
} from "./state.js";

export {
  allocJitSlot,
  broadcastKiritoInstall,
  broadcastKiritoInvalidate,
  buildSelfTestJitWasmModule,
  encodeSleb128,
  encodeUleb128,
  encodeWasmSection,
  encodeWasmStr,
  freeJitSlot,
  initJitTablePool,
  reapJitFreeSlots,
  runJitTableSelfTest,
};

let onResultsReadyHook = null;

export function setJitResultsReadyHook(fn) {
  onResultsReadyHook = typeof fn === "function" ? fn : null;
}

function requeueFallbackMeta(meta) {
  if (!meta || meta.bootGen !== st.metalBootGen || meta.compileGen !== st.jitCompileGen) return;
  if (!Array.isArray(meta.offsets) || meta.offsets.length === 0) return;
  const key = `${meta.pa}:${meta.half}`;
  let group = st.jitDeferredOffsets.get(key);
  if (!group) {
    // Bypass JIT_MAX_REQUESTS_PER_POLL here so rescued in-flight jobs cannot be dropped while
    // Rust's jit_queued_bitmap remains set.
    group = { pa: meta.pa, va: meta.va, offsets: [], waitSlices: 0 };
    st.jitDeferredOffsets.set(key, group);
  }
  for (let i = 0; i < meta.offsets.length; i++) {
    const off = meta.offsets[i] >>> 0;
    if (!isJitEntryCovered(meta.pa, meta.va, off) && !group.offsets.includes(off)) {
      group.offsets.push(off);
    }
  }
  if (group.offsets.length === 0) {
    st.jitDeferredOffsets.delete(key);
  }
}

function createDefaultCompilerClient(overrides = {}) {
  return new KiritoCompilerClient({
    maxInFlight: JIT_MAX_INFLIGHT_COMPILES,
    maxEntriesPerPage: JIT_MAX_ENTRIES_PER_PAGE,
    onJobReleased: releaseInFlightMeta,
    onFallbackRequeue: requeueFallbackMeta,
    onResultsReady: () => {
      onResultsReadyHook?.();
    },
    onStaleDropped: () => {
      st.jitStaleDropped++;
    },
    onCompileError: () => {
      st.jitCompileErrors++;
    },
    onModeChanged: (active) => {
      st.jitOffVcpuActive = Boolean(active && shouldUseOffVcpuWorker());
    },
    ...overrides,
  });
}

let compilerClient = createDefaultCompilerClient();

/** Replace the active compiler client (used by unit tests for deterministic worker mocks). */
export function setJitCompilerClientForTest(clientOrOverrides) {
  compilerClient?.dispose();
  if (clientOrOverrides instanceof KiritoCompilerClient) {
    compilerClient = clientOrOverrides;
  } else if (clientOrOverrides && typeof clientOrOverrides === "object") {
    compilerClient = createDefaultCompilerClient(clientOrOverrides);
  } else {
    compilerClient = createDefaultCompilerClient();
  }
  st.jitOffVcpuActive = Boolean(shouldUseOffVcpuWorker() && compilerClient.isReady());
  return compilerClient;
}

/**
 * Default off-vCPU compilation to SMP guests only so single-vCPU guests retain +/-256 KiB
 * multi-page inline regions unless explicitly opted in via `?kirito_worker=1`.
 */
export function shouldUseOffVcpuWorker(liveVcpus = st.activeVcpus) {
  if (!st.jitEnabledByConfig) return false;
  if (st.kiritoFeatureOverrides?.offVcpuWorker === false) return false;
  if (st.kiritoFeatureOverrides?.offVcpuWorker === true) return true;
  return Boolean(st.wasmIsSmp && liveVcpus > 1);
}

function ensureJitSnapshotBuffer() {
  if (st.jitSnapshotPtr > 0) return st.jitSnapshotPtr;
  if (typeof st.wasmExports?.wasm_alloc !== "function") return 0;
  try {
    const ptr = toPtr(st.wasmExports.wasm_alloc(JIT_SNAPSHOT_BUF_BYTES));
    st.jitSnapshotPtr = ptr > 0 ? ptr : 0;
  } catch {
    st.jitSnapshotPtr = 0;
  }
  return st.jitSnapshotPtr;
}

export function initOffVcpuKiritoCompiler(baseWasmUrl = null, liveVcpus = st.activeVcpus) {
  if (!shouldUseOffVcpuWorker(liveVcpus)) {
    st.jitOffVcpuActive = false;
    return false;
  }
  const wasmUrl =
    st.kiritoCompilerWasmUrl ||
    deriveKiritoCompilerWasmUrl(
      baseWasmUrl,
      typeof self !== "undefined" ? self.location?.href : null,
    );
  if (wasmUrl) st.kiritoCompilerWasmUrl = wasmUrl;
  if (compilerClient.state === "disposed") {
    compilerClient = createDefaultCompilerClient();
  }
  const expectedAbiVersion =
    typeof st.wasmExports?.vm_kirito_abi_version === "function"
      ? st.wasmExports.vm_kirito_abi_version() >>> 0
      : 0;
  if (expectedAbiVersion === 0) {
    st.jitOffVcpuActive = false;
    return false;
  }
  const started = compilerClient.start({
    wasmUrl,
    bootGen: st.metalBootGen,
    compileGen: st.jitCompileGen,
    expectedAbiVersion,
  });
  st.jitOffVcpuActive = Boolean(started && compilerClient.isReady());
  return started;
}

export function cancelPendingJitCompiles() {
  st.jitCompileGen = (st.jitCompileGen + 1) | 0;
  compilerClient.cancelAll(st.metalBootGen, st.jitCompileGen);
  st.jitInFlightPages.clear();
  st.jitInFlightPas.clear();
  st.jitInFlightOffsets.clear();
  st.jitDeferredOffsets.clear();
  clearReservedCodeBytes();
}

function cancelPendingForPa(pa) {
  const prefix = `${pa}:`;
  for (const key of st.jitInFlightPages.keys()) {
    if (key.startsWith(prefix)) st.jitInFlightPages.delete(key);
  }
  st.jitInFlightPas.delete(pa);
  for (const key of st.jitInFlightOffsets.keys()) {
    if (key.startsWith(prefix)) st.jitInFlightOffsets.delete(key);
  }
  st.jitDeferredOffsets.delete(`${pa}:0`);
  st.jitDeferredOffsets.delete(`${pa}:1`);
  compilerClient.cancelPa(pa);
}

export function applyKiritoFeatureMask() {
  st.activeKiritoFeatureMask = resolveKiritoFeatureMask(
    st.wasmRuntimeFeatures,
    st.kiritoFeatureOverrides,
  );
  if (st.wasmExports?.vm_kirito_set_features) {
    st.activeKiritoFeatureMask =
      st.wasmExports.vm_kirito_set_features(st.activeKiritoFeatureMask >>> 0) >>> 0;
  }
}

export function resetJitPoolForNewVm() {
  clearAllAllocatedTableSlots();
  st.jitCompiledPages.clear();
  cancelPendingJitCompiles();
  st.jitImmediateFreeSlots.length = 0;
  st.jitFreeSlots.length = 0;
  st.jitFreeSlotsHead = 0;
  st.jitNextAllocSlot = st.jitTableBase;
  st.jitHotPagesObserved = 0;
  st.jitCompileErrors = 0;
  st.jitCompileCount = 0;
  st.jitVcpu0CompileMs = 0;
  st.jitVcpu0InstallMs = 0;
  st.jitWorkerCompileMs = 0;
  st.jitStaleDropped = 0;
  resetJitCodeAccounting();

  applyKiritoFeatureMask();
  if (
    st.jitEnabledByConfig &&
    st.wasmExports?.vm_jit_init &&
    st.jitTableBase > 0 &&
    st.jitTableCapacity > 0
  ) {
    st.wasmExports.vm_jit_init(
      st.jitTableBase >>> 0,
      st.jitTableCapacity >>> 0,
      JIT_DEFAULT_HOT_THRESHOLD,
    );
  }
  const liveVcpus =
    st.wasmIsSmp && typeof st.wasmExports?.vm_smp_num_vcpus === "function"
      ? (st.wasmExports.vm_smp_num_vcpus() >>> 0) || 1
      : st.activeVcpus;
  if (shouldUseOffVcpuWorker(liveVcpus)) {
    initOffVcpuKiritoCompiler(null, liveVcpus);
  } else {
    st.jitOffVcpuActive = false;
  }
}

export function drainJitInvalidations() {
  drainInvalidationsWithHooks({
    onCancelAll: cancelPendingJitCompiles,
    onCancelPa: cancelPendingForPa,
  });
}

export function evictColdJitPagesIfOverBudget() {
  evictColdPagesWithDeps({
    retireRecord: retireJitRecord,
    broadcastInvalidate: broadcastKiritoInvalidate,
    onPageEvicted: cancelPendingForPa,
  });
}

export function hasReadyCompiledJitUnits() {
  return compilerClient.hasReadyResults();
}

export function drainReadyCompiledJitUnits() {
  if (!compilerClient.hasReadyResults()) return 0;
  drainJitInvalidations();
  if (!compilerClient.hasReadyResults()) return 0;
  return installReadyCompiledUnits(compilerClient.drainReadyResults(), {
    deferReady: (item) => compilerClient.requeueReadyResult(item),
    drainInvalidations: drainJitInvalidations,
    onModuleCloneFailed: () => compilerClient.disableModuleCloning(),
  });
}

export function compileAndInstallJitEntry(pa, va, entryOffsets, expectedBootGen) {
  return compileAndInstallJitEntryInline(
    pa,
    va,
    entryOffsets,
    expectedBootGen,
    drainJitInvalidations,
  );
}

function captureOffVcpuJob(pa, batchVa, batch, snapPtr) {
  const jobId = st.jitNextJobId++;
  if (reserveCodeBytes(jobId, JIT_CONSERVATIVE_RESERVE_BYTES) === 0) {
    return { budgetExhausted: true };
  }
  const triggerOff = batch[0];
  const meta = claimInFlightMeta({
    pa,
    va: batchVa,
    triggerOff,
    offsets: batch,
    jobId,
    claimPa: true,
  });

  try {
    const useSmp = st.wasmIsSmp && st.activeVcpus > 1;
    const snapLen =
      st.wasmExports.vm_kirito_snapshot_page(
        pa,
        batchVa,
        useSmp ? 1 : 0,
        snapPtr,
        JIT_SNAPSHOT_BUF_BYTES,
      ) | 0;
    if (snapLen <= 0) {
      releaseInFlightMeta(meta);
      return null;
    }

    const hdr = readSnapshotHeader(st.wasmMemory.buffer, snapPtr);
    if (!hdr || hdr.codeLen !== snapLen) {
      releaseInFlightMeta(meta);
      return null;
    }

    const codeBytes = new Uint8Array(hdr.codeLen);
    codeBytes.set(
      new Uint8Array(st.wasmMemory.buffer, snapPtr + JIT_SNAPSHOT_HEADER_BYTES, hdr.codeLen),
    );

    return {
      job: {
        bootGen: meta.bootGen,
        compileGen: meta.compileGen,
        pa,
        va: batchVa,
        triggerOff,
        offsets: batch,
        codeBytes,
        flags: hdr.flags,
        features: hdr.features,
        sharedMemoryMaxPages: st.wasmIsSmp ? st.activeSmpMaxMemoryPages : 0,
      },
      meta,
    };
  } catch {
    releaseInFlightMeta(meta);
    st.jitCompileErrors++;
    return null;
  }
}

function isJitEntryCovered(pa, va, off) {
  const half = vaHalfBit(va);
  const page = st.jitCompiledPages.get(pa);
  return (
    (page && (((page.va ^ va) >> 55n) & 1n) === 0n && page.compiledOffsets.has(off)) ||
    st.jitInFlightOffsets.has(`${pa}:${half}:${off}`)
  );
}

function jitPollView() {
  const buf = st.wasmMemory.buffer;
  if (st._jitPollDv?.buffer !== buf || st._jitPollDv.byteOffset !== st.jitPollPtr) {
    st._jitPollDv = new DataView(buf, st.jitPollPtr, 24);
  }
  return st._jitPollDv;
}

/** Drain pending guest compile requests into `st.jitDeferredOffsets`, grouped by page and VA half. */
function collectJitCompileRequests() {
  for (let i = 0; i < JIT_MAX_REQUESTS_PER_POLL; i++) {
    if (st.jitDeferredOffsets.size >= JIT_MAX_REQUESTS_PER_POLL) break;
    const got =
      st.wasmExports.vm_jit_poll_compile_request(
        st.jitPollPtr,
        st.jitPollPtr + 8,
        st.jitPollPtr + 16,
        st.jitPollPtr + 20,
      ) | 0;
    if (got <= 0) break;
    st.jitHotPagesObserved++;
    const dv = jitPollView();
    const pa = dv.getBigUint64(0, true);
    const va = dv.getBigUint64(8, true);
    const ramPtr = dv.getUint32(16, true);
    const byteLen = dv.getUint32(20, true);
    if (byteLen === 0 || ramPtr === 0) continue;

    const off = Number(va & 0xffcn);
    if (isJitEntryCovered(pa, va, off)) continue;
    const key = `${pa}:${vaHalfBit(va)}`;
    const group = st.jitDeferredOffsets.get(key);
    if (!group) {
      st.jitDeferredOffsets.set(key, { pa, va, offsets: [off], waitSlices: 0 });
    } else if (!group.offsets.includes(off)) {
      group.offsets.push(off);
    }
  }
}

function groupCompilePriority(group) {
  let score = 0;
  if (group.offsets.length > 1) score += 2;
  if (st.jitEvictedPas.has(group.pa)) score += 2;
  if (vaHalfBit(group.va) === 1) score += 1;
  // Uncapped wait-slice aging guarantees low-priority user pages overtake sustained EL1/eviction backlogs.
  score += group.waitSlices || 0;
  return score;
}

function selectPrioritizedDeferredKeys() {
  const entries = Array.from(st.jitDeferredOffsets.entries());
  if (entries.length <= 1) return entries.map(([key]) => key);
  entries.sort((a, b) => groupCompilePriority(b[1]) - groupCompilePriority(a[1]));
  return entries.map(([key]) => key);
}

export function pollJitRuntime(deferCompile = false) {
  if (!st.jitEnabledByConfig || !st.wasmExports || !st.wasmMemory || st.jitTableCapacity === 0) {
    return;
  }

  // 1. Drain SMC / IC IVAU invalidated PAs and quarantine invalidated immutable table slots.
  drainJitInvalidations();

  // 2. Install any completed off-vCPU compilations at this clean VM safepoint.
  drainReadyCompiledJitUnits();

  // 3. Stay below V8's committed wasm code limit.
  evictColdJitPagesIfOverBudget();

  if (deferCompile) return;

  // 4. Fail closed before V8's committed code limit (accounting for live + reserved bytes).
  if (isHardCodeBudgetReached(JIT_CONSERVATIVE_RESERVE_BYTES)) {
    st.wasmExports.vm_smp_wake_all?.();
    return;
  }

  const offVcpuAllowed = shouldUseOffVcpuWorker(st.activeVcpus);
  const snapPtr =
    offVcpuAllowed &&
    compilerClient.isReady() &&
    typeof st.wasmExports.vm_kirito_snapshot_page === "function"
      ? ensureJitSnapshotBuffer()
      : 0;
  const useOffVcpu = offVcpuAllowed && compilerClient.isReady() && snapPtr > 0;
  st.jitOffVcpuActive = useOffVcpu;
  const canInline = typeof st.wasmExports.vm_kirito_compile_page === "function";

  if (
    !st.wasmExports.vm_jit_poll_compile_request ||
    (!useOffVcpu && !canInline) ||
    !st.jitPollPtr ||
    st.jitInFlightPages.size >= JIT_MAX_INFLIGHT_COMPILES
  ) {
    return;
  }

  const maxLaunch = useOffVcpu
    ? Math.min(JIT_MAX_COMPILES_PER_SLICE, compilerClient.availableSlots())
    : JIT_MAX_COMPILES_PER_SLICE;
  if (maxLaunch <= 0) {
    return;
  }

  collectJitCompileRequests();
  let launched = 0;
  let budgetHit = false;
  const pendingOffVcpuBatch = [];
  const orderedKeys = selectPrioritizedDeferredKeys();
  const tDispatch0 = useOffVcpu ? performance.now() : 0;

  try {
    for (const key of orderedKeys) {
      if (launched >= maxLaunch) break;
      if (st.jitInFlightPages.size >= JIT_MAX_INFLIGHT_COMPILES) break;
      const group = st.jitDeferredOffsets.get(key);
      if (!group) continue;
      const { pa, va } = group;
      // Wait for any in-flight off-vCPU compile of this physical page before launching a follow-up
      // batch so CFG-discovered entries from the first module avoid redundant duplicate modules.
      if (useOffVcpu && st.jitInFlightPas.has(pa)) continue;
      const offsets = group.offsets.filter((off) => !isJitEntryCovered(pa, va, off));
      if (offsets.length === 0) {
        st.jitDeferredOffsets.delete(key);
        continue;
      }
      const batch = offsets.slice(0, JIT_BATCH_MAX_ENTRIES);
      const batchVa = (va & ~0xfffn) | BigInt(batch[0]);
      if (useOffVcpu) {
        const captured = captureOffVcpuJob(pa, batchVa, batch, snapPtr);
        if (captured?.budgetExhausted) {
          budgetHit = true;
          break;
        }
        group.offsets = offsets.slice(batch.length);
        if (group.offsets.length === 0) st.jitDeferredOffsets.delete(key);
        if (captured) {
          pendingOffVcpuBatch.push(captured);
          launched++;
        }
      } else {
        const inlineJobId = st.jitNextJobId++;
        if (reserveCodeBytes(inlineJobId, JIT_CONSERVATIVE_RESERVE_BYTES) === 0) {
          budgetHit = true;
          break;
        }
        group.offsets = offsets.slice(batch.length);
        if (group.offsets.length === 0) st.jitDeferredOffsets.delete(key);
        const inlineMeta = claimInFlightMeta({
          pa,
          va: batchVa,
          triggerOff: batch[0],
          offsets: batch,
          jobId: inlineJobId,
          claimPa: false,
        });
        launched++;
        void compileAndInstallJitEntryInline(
          pa,
          batchVa,
          batch,
          st.metalBootGen,
          drainJitInvalidations,
          inlineMeta,
        );
      }
    }
  } catch (err) {
    for (let i = 0; i < pendingOffVcpuBatch.length; i++) {
      releaseInFlightMeta(pendingOffVcpuBatch[i].meta);
    }
    throw err;
  }

  for (const group of st.jitDeferredOffsets.values()) {
    group.waitSlices = (group.waitSlices || 0) + 1;
  }

  if (pendingOffVcpuBatch.length > 0) {
    const submitted = compilerClient.submitBatch(pendingOffVcpuBatch);
    st.jitVcpu0CompileMs += performance.now() - tDispatch0;
    if (!submitted) {
      const fallbackInline =
        !compilerClient.isReady() && typeof st.wasmExports.vm_kirito_compile_page === "function";
      for (let i = 0; i < pendingOffVcpuBatch.length; i++) {
        const { job, meta } = pendingOffVcpuBatch[i];
        releaseInFlightMeta(meta);
        if (fallbackInline) {
          void compileAndInstallJitEntry(job.pa, job.va, job.offsets, st.metalBootGen);
        } else {
          requeueFallbackMeta(meta);
        }
      }
    }
  }

  if (budgetHit) {
    st.wasmExports.vm_smp_wake_all?.();
  }
  // Inline compiling can grow non-shared memory; do not keep a view of the detached buffer.
  if (launched > 0) jitPollView();
}
