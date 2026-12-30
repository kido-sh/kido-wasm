/* Wasm module compilation, shared memory64/SMP instantiation, CAS RAM pager, and secondary vCPU workers. */

import { canUseSharedMemory } from "../mips-hud.js";
import { decodeCasTable } from "../opfs-ram-pool.js";
import { createJspiChunkFetcher } from "../wasm-features.js";
import {
  alignDownPtr,
  alignUpPtr,
  initWasmTls,
  toPtr,
  wrapWasmExports,
} from "../wasm64-abi.js";
import { applyKiritoFeatureMask, broadcastKiritoInstall, initJitTablePool } from "./jit-compiler.js";
import {
  fetchUrlAsyncBytes,
  fetchUrlSyncArrayBuffer,
  hostExtraDiskFlush,
  hostExtraDiskRead,
  hostExtraDiskWrite,
  hostFetchDiskChunk,
  hostSyncDiskFlush,
  hostSyncDiskRead,
  hostSyncDiskWrite,
} from "./opfs-disk.js";
import {
  JIT_MAX_ENTRIES_PER_PAGE,
  SMP64_MEMORY_TIERS_DESKTOP,
  SMP_MEMORY_TIERS_DESKTOP,
  SMP_MEMORY_TIERS_MOBILE,
  SMP_STATS_U64_COUNT,
  SMP_WORKER_STACK_BYTES,
  assertSameOriginHttpUrl,
  hostNowMs,
  isConstrainedMobileUa,
  safeJoinUrl,
  st,
} from "./state.js";

export async function compileWasmFromUrl(urlStr) {
  const validatedWasm = assertSameOriginHttpUrl(urlStr, false);
  const res = await fetch(validatedWasm.href);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${validatedWasm.href}`);
  }
  if (typeof WebAssembly.compileStreaming === "function") {
    try {
      return await WebAssembly.compileStreaming(res.clone());
    } catch {
      // Fall through to ArrayBuffer compile.
    }
  }
  const buf = await res.arrayBuffer();
  return await WebAssembly.compile(buf);
}

export function initWorker0TlsIfNeeded(rawExportsObj, wrappedExportsObj, isWasm64) {
  if (typeof rawExportsObj.__wasm_init_tls !== "function") return;
  const tlsSize = Number(rawExportsObj.__tls_size?.value || 0);
  const tlsAlign = Math.max(16, Number(rawExportsObj.__tls_align?.value || 16));
  if (tlsSize <= 0) return;
  const rawPtr = toPtr(wrappedExportsObj.wasm_alloc(tlsSize + tlsAlign));
  if (!rawPtr) {
    throw new Error("wasm_alloc failed for worker 0 TLS");
  }
  const alignedPtr = alignUpPtr(rawPtr, tlsAlign);
  initWasmTls(rawExportsObj, alignedPtr, isWasm64);
}

export const hostFetchRamChunk = createJspiChunkFetcher({
  readCacheSync: (chunkIdx) => {
    const hashHex = st.ramCasHashByChunk.get(chunkIdx);
    if (!hashHex) return null;
    return st.ramCasPool.getSync(hashHex);
  },
  writeCacheSync: (chunkIdx, data) => {
    const hashHex = st.ramCasHashByChunk.get(chunkIdx);
    if (hashHex) st.ramCasPool.putSync(hashHex, data);
  },
  resolveUrl: (chunkIdx) => {
    if (!st.ramBaseUrl) return null;
    const hashHex = st.ramCasHashByChunk.get(chunkIdx);
    if (!hashHex) return null;
    const rel = st.ramChunkTemplate.replace("{hash}", hashHex);
    return safeJoinUrl(st.ramBaseUrl, rel);
  },
  fetchAsync: fetchUrlAsyncBytes,
  fetchSync: fetchUrlSyncArrayBuffer,
  getMemoryBuffer: () => (st.wasmMemory ? st.wasmMemory.buffer : null),
  canSuspend: () => st.jspiEnabled && st.stepInFlight,
  onNetworkMiss: (_len, _ms, viaJspi) => {
    if (viaJspi) st.jspiRamMisses++;
  },
});

export function readRamCasTablesFromWasm() {
  st.ramCasHashByChunk = new Map();
  st.ramCasPairsForWorkers = [];
  if (!st.wasmExports || !st.wasmMemory || !st.wasmExports.vm_ram_cas_table_ptr) {
    return { allEntries: [], missingEntries: [] };
  }
  const allPtr = toPtr(st.wasmExports.vm_ram_cas_table_ptr());
  const allLen = toPtr(st.wasmExports.vm_ram_cas_table_len());
  let allEntries = [];
  if (allPtr && allLen > 0) {
    const copy = new Uint8Array(allLen);
    copy.set(new Uint8Array(st.wasmMemory.buffer, allPtr, allLen));
    allEntries = decodeCasTable(copy);
    for (const e of allEntries) {
      st.ramCasHashByChunk.set(e.chunkIdx, e.hashHex);
      st.ramCasPairsForWorkers.push(e.chunkIdx, e.hashHex);
    }
  }
  const missPtr = toPtr(st.wasmExports.vm_ram_missing_table_ptr());
  const missLen = toPtr(st.wasmExports.vm_ram_missing_table_len());
  let missingEntries = [];
  if (missPtr && missLen > 0) {
    const copy = new Uint8Array(missLen);
    copy.set(new Uint8Array(st.wasmMemory.buffer, missPtr, missLen));
    missingEntries = decodeCasTable(copy);
  }
  return { allEntries, missingEntries };
}

export async function startRamPrefetchLoop(missingEntries, baseUrl, expectedBootGen) {
  if (!Array.isArray(missingEntries) || missingEntries.length === 0) return;
  if (!st.wasmExports || !st.wasmExports.vm_ram_inject_chunk) return;
  const myPrefetchGen = ++st.ramPrefetchGeneration;
  const BATCH = 8;

  const injectOne = (chunkIdx, compBytes) => {
    if (
      expectedBootGen !== st.metalBootGen ||
      myPrefetchGen !== st.ramPrefetchGeneration ||
      !st.wasmExports ||
      !st.wasmMemory
    ) {
      return;
    }
    const len = compBytes.byteLength;
    if (len === 0 || len > 80 * 1024) return;
    const ptr = toPtr(st.wasmExports.wasm_alloc(len));
    if (!ptr) return;
    try {
      new Uint8Array(st.wasmMemory.buffer, ptr, len).set(compBytes);
      st.wasmExports.vm_ram_inject_chunk(chunkIdx >>> 0, ptr, len);
    } finally {
      st.wasmExports.wasm_dealloc(ptr, len);
    }
  };

  // Drain any chunks already cached in the local OPFS CAS pool first (zero network).
  const netNeeded = [];
  let opfsInjected = 0;
  for (let i = 0; i < missingEntries.length; i++) {
    if (expectedBootGen !== st.metalBootGen || myPrefetchGen !== st.ramPrefetchGeneration) return;
    const e = missingEntries[i];
    const hit = st.ramCasPool.getSync(e.hashHex);
    if (hit) {
      injectOne(e.chunkIdx, hit);
      opfsInjected++;
      if ((opfsInjected & 31) === 0) {
        await new Promise((r) => setTimeout(r, 0));
      }
    } else {
      netNeeded.push(e);
    }
  }

  // Stream remaining uncached chunks over parallel HTTP/2 fetches from Cloudflare R2.
  for (let i = 0; i < netNeeded.length; i += BATCH) {
    if (expectedBootGen !== st.metalBootGen || myPrefetchGen !== st.ramPrefetchGeneration) return;
    const slice = netNeeded.slice(i, i + BATCH);
    const results = await Promise.all(
      slice.map(async (e) => {
        try {
          const url = safeJoinUrl(baseUrl, st.ramChunkTemplate.replace("{hash}", e.hashHex));
          const res = await fetch(url);
          if (!res.ok) return null;
          const bytes = new Uint8Array(await res.arrayBuffer());
          st.ramCasPool.putSync(e.hashHex, bytes);
          return { chunkIdx: e.chunkIdx, bytes };
        } catch {
          return null;
        }
      }),
    );
    if (expectedBootGen !== st.metalBootGen || myPrefetchGen !== st.ramPrefetchGeneration) return;
    for (const r of results) {
      if (r) injectOne(r.chunkIdx, r.bytes);
    }
  }
  st.ramCasPool.flushIndexSync();
}

export function allocateAdaptiveSharedMemory(useWasm64 = false) {
  const tiers = useWasm64
    ? isConstrainedMobileUa()
      ? SMP_MEMORY_TIERS_MOBILE
      : SMP64_MEMORY_TIERS_DESKTOP
    : isConstrainedMobileUa()
      ? SMP_MEMORY_TIERS_MOBILE
      : SMP_MEMORY_TIERS_DESKTOP;
  let lastErr = null;
  for (const pages of tiers) {
    try {
      const mem = useWasm64
        ? new WebAssembly.Memory({
            initial: 256n,
            maximum: BigInt(pages),
            shared: true,
            address: "i64",
          })
        : new WebAssembly.Memory({
            initial: 256,
            maximum: pages,
            shared: true,
          });
      st.activeSmpMaxMemoryPages = pages;
      return mem;
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error("Failed to allocate SharedArrayBuffer Wasm memory");
}

export async function ensureWasm(
  wasmUrl,
  precompiledModule,
  wantSmp = false,
  smpWasmUrl = null,
  precompiledSmpModule = null,
  wantWasm64 = false,
  smp64WasmUrl = null,
  precompiledSmp64Module = null,
) {
  if (st.wasmExports) {
    applyKiritoFeatureMask();
    return;
  }

  st.jspiEnabled = Boolean(st.wasmRuntimeFeatures.jspi && st.kiritoFeatureOverrides?.jspi !== false);
  const diskChunkImport = st.jspiEnabled
    ? new WebAssembly.Suspending(hostFetchDiskChunk)
    : hostFetchDiskChunk;
  const ramChunkImport = st.jspiEnabled
    ? new WebAssembly.Suspending(hostFetchRamChunk)
    : hostFetchRamChunk;

  if (
    wantWasm64 &&
    canUseSharedMemory() &&
    st.wasmRuntimeFeatures.memory64 &&
    (smp64WasmUrl || precompiledSmp64Module)
  ) {
    try {
      const mod =
        precompiledSmp64Module instanceof WebAssembly.Module
          ? precompiledSmp64Module
          : await compileWasmFromUrl(smp64WasmUrl);
      const sharedMemory = allocateAdaptiveSharedMemory(true);
      const smpImports = {
        env: {
          memory: sharedMemory,
          host_fetch_disk_chunk: diskChunkImport,
          host_fetch_ram_chunk: ramChunkImport,
          host_sync_disk_read: hostSyncDiskRead,
          host_sync_disk_write: hostSyncDiskWrite,
          host_sync_disk_flush: hostSyncDiskFlush,
          host_extra_disk_read: hostExtraDiskRead,
          host_extra_disk_write: hostExtraDiskWrite,
          host_extra_disk_flush: hostExtraDiskFlush,
          host_now_ms: hostNowMs,
        },
      };
      const instance = await WebAssembly.instantiate(mod, smpImports);
      const raw = instance.exports;
      if (
        raw.vm_is_smp_build &&
        raw.vm_is_smp_build() === 1 &&
        raw.vm_is_wasm64_build &&
        raw.vm_is_wasm64_build() === 1
      ) {
        st.wasmModule = mod;
        st.rawWasmExports = raw;
        st.wasmIs64 = true;
        st.wasmExports = wrapWasmExports(raw, true);
        st.wasmMemory = sharedMemory;
        st.wasmIsSmp = true;
        initWorker0TlsIfNeeded(st.rawWasmExports, st.wasmExports, true);
      }
    } catch {
      st.wasmModule = null;
      st.rawWasmExports = null;
      st.wasmExports = null;
      st.wasmMemory = null;
      st.wasmIsSmp = false;
      st.wasmIs64 = false;
    }
  }

  if (!st.wasmExports && wantSmp && canUseSharedMemory() && (smpWasmUrl || precompiledSmpModule)) {
    try {
      const mod =
        precompiledSmpModule instanceof WebAssembly.Module
          ? precompiledSmpModule
          : await compileWasmFromUrl(smpWasmUrl);
      const sharedMemory = allocateAdaptiveSharedMemory(false);
      const smpImports = {
        env: {
          memory: sharedMemory,
          host_fetch_disk_chunk: diskChunkImport,
          host_fetch_ram_chunk: ramChunkImport,
          host_sync_disk_read: hostSyncDiskRead,
          host_sync_disk_write: hostSyncDiskWrite,
          host_sync_disk_flush: hostSyncDiskFlush,
          host_extra_disk_read: hostExtraDiskRead,
          host_extra_disk_write: hostExtraDiskWrite,
          host_extra_disk_flush: hostExtraDiskFlush,
          host_now_ms: hostNowMs,
        },
      };
      const instance = await WebAssembly.instantiate(mod, smpImports);
      if (instance.exports.vm_is_smp_build && instance.exports.vm_is_smp_build() === 1) {
        st.wasmModule = mod;
        st.rawWasmExports = instance.exports;
        st.wasmIs64 = false;
        st.wasmExports = instance.exports;
        st.wasmMemory = sharedMemory;
        st.wasmIsSmp = true;
        initWorker0TlsIfNeeded(st.rawWasmExports, st.wasmExports, false);
      }
    } catch {
      // Gracefully fall back to stable single-threaded Wasm when SMP build or SAB fails.
      st.wasmModule = null;
      st.rawWasmExports = null;
      st.wasmExports = null;
      st.wasmMemory = null;
      st.wasmIsSmp = false;
      st.wasmIs64 = false;
    }
  }

  if (!st.wasmExports) {
    const imports = {
      env: {
        host_fetch_disk_chunk: diskChunkImport,
        host_fetch_ram_chunk: ramChunkImport,
        host_sync_disk_read: hostSyncDiskRead,
        host_sync_disk_write: hostSyncDiskWrite,
        host_sync_disk_flush: hostSyncDiskFlush,
        host_extra_disk_read: hostExtraDiskRead,
        host_extra_disk_write: hostExtraDiskWrite,
        host_extra_disk_flush: hostExtraDiskFlush,
      },
    };
    let instance = null;
    if (precompiledModule instanceof WebAssembly.Module) {
      try {
        instance = await WebAssembly.instantiate(precompiledModule, imports);
        st.wasmModule = precompiledModule;
      } catch {
        instance = null;
      }
    }
    if (!instance) {
      const mod = await compileWasmFromUrl(wasmUrl);
      instance = await WebAssembly.instantiate(mod, imports);
      st.wasmModule = mod;
    }
    st.rawWasmExports = instance.exports;
    st.wasmIs64 = false;
    st.wasmExports = instance.exports;
    st.wasmMemory = st.rawWasmExports.memory;
    st.wasmIsSmp = false;
  }

  if (st.jspiEnabled) {
    try {
      st.wasmStepBatchWithTimeAsync = st.rawWasmExports.vm_step_batch_with_time
        ? WebAssembly.promising(st.rawWasmExports.vm_step_batch_with_time)
        : null;
      st.wasmStepBatchAsync = st.rawWasmExports.vm_step_batch
        ? WebAssembly.promising(st.rawWasmExports.vm_step_batch)
        : null;
    } catch {
      st.jspiEnabled = false;
      st.wasmStepBatchWithTimeAsync = null;
      st.wasmStepBatchAsync = null;
    }
  } else {
    st.wasmStepBatchWithTimeAsync = null;
    st.wasmStepBatchAsync = null;
  }

  st.statsPtr = toPtr(st.wasmExports.wasm_alloc(64));
  st.jitStatsPtr = toPtr(st.wasmExports.wasm_alloc(64));
  st.jitPollPtr = toPtr(st.wasmExports.wasm_alloc(32));
  st.jitInvPtr = toPtr(st.wasmExports.wasm_alloc(512));
  st.jitEntriesPtr = toPtr(st.wasmExports.wasm_alloc(JIT_MAX_ENTRIES_PER_PAGE * 4));
  if (!st.statsPtr || !st.jitStatsPtr || !st.jitPollPtr || !st.jitInvPtr || !st.jitEntriesPtr) {
    throw new Error("wasm_alloc failed for telemetry/JIT buffers");
  }
  initJitTablePool();
  applyKiritoFeatureMask();
  if (st.wasmExports.vm_smp_stats) {
    st.smpStatsPtr = toPtr(st.wasmExports.wasm_alloc(SMP_STATS_U64_COUNT * 8));
  }
  if (typeof console !== "undefined") {
    console.info(
      `[kido-wasm] wasm64=${st.wasmIs64} smp=${st.wasmIsSmp} maxPages=${st.activeSmpMaxMemoryPages} features=0x${st.activeKiritoFeatureMask.toString(16)} jspi=${st.jspiEnabled} probed=${JSON.stringify(st.wasmRuntimeFeatures)}`,
    );
  }
}

export function teardownSecondaryWorkersAsync(stopActiveVm = true, timeoutMs = 2000) {
  const existing = st.secondaryWorkers.splice(0);
  if (stopActiveVm && st.wasmExports && st.wasmExports.vm_smp_stop) {
    try {
      st.wasmExports.vm_smp_stop();
    } catch {
      // Ignore stop error during teardown.
    }
  }
  for (const entry of existing) {
    try {
      entry.worker.postMessage({ type: "stop" });
    } catch {
      // Ignore postMessage errors if worker already closed.
    }
  }

  const runTeardown = async () => {
    if (existing.length > 0) {
      let timerId = null;
      const timeoutPromise = new Promise((resolve) => {
        timerId = setTimeout(() => resolve("timeout"), timeoutMs);
      });
      await Promise.race([
        Promise.all(existing.map((e) => e.stoppedPromise)),
        timeoutPromise,
      ]);
      if (timerId !== null) {
        clearTimeout(timerId);
      }
    }

    // Confirm Rust's ActiveWorkerGuard has dropped every secondary Arc<SmpMachine>
    // before terminating workers or reclaiming stack/TLS allocations.
    if (st.wasmExports && typeof st.wasmExports.vm_smp_active_workers === "function") {
      const deadline = performance.now() + Math.min(500, timeoutMs);
      while ((st.wasmExports.vm_smp_active_workers() >>> 0) > 0 && performance.now() < deadline) {
        await new Promise((r) => setTimeout(r, 1));
      }
    }

    const activeRemaining =
      st.wasmExports && typeof st.wasmExports.vm_smp_active_workers === "function"
        ? st.wasmExports.vm_smp_active_workers() >>> 0
        : 0;

    for (const entry of existing) {
      if (!entry.isCleanStopped()) {
        // Never force-terminate a worker that may still hold Rust locks or Arc<SmpMachine>;
        // smp-worker.js calls self.close() as soon as its synchronous call unwinds.
        continue;
      }
      try {
        entry.worker.terminate();
      } catch {
        // Ignore worker terminate errors.
      }
    }

    if (activeRemaining === 0 && st.wasmExports && st.wasmExports.wasm_dealloc) {
      for (const entry of existing) {
        if (!entry.isCleanStopped()) {
          continue;
        }
        if (entry.stackPtr) {
          try {
            st.wasmExports.wasm_dealloc(entry.stackPtr, entry.stackSize);
          } catch {
            // Ignore dealloc errors during teardown.
          }
        }
        if (entry.tlsPtr && entry.tlsAllocSize > 0) {
          try {
            st.wasmExports.wasm_dealloc(entry.tlsPtr, entry.tlsAllocSize);
          } catch {
            // Ignore dealloc errors during teardown.
          }
        }
        if (entry.jitEntriesPtr && entry.jitEntriesSize > 0) {
          try {
            st.wasmExports.wasm_dealloc(entry.jitEntriesPtr, entry.jitEntriesSize);
          } catch {
            // Ignore dealloc errors during teardown.
          }
        }
      }
    }
  };

  st.secondaryTeardownChain = st.secondaryTeardownChain.then(runTeardown, runTeardown);
  return st.secondaryTeardownChain;
}

export async function spawnSecondaryWorkers(numVcpus, expectedBootGen = st.metalBootGen) {
  await teardownSecondaryWorkersAsync(false);
  if (
    expectedBootGen !== st.metalBootGen ||
    !st.wasmIsSmp ||
    !st.wasmModule ||
    !st.wasmMemory ||
    !st.wasmExports ||
    numVcpus <= 1
  ) {
    return;
  }
  const generation = st.wasmExports.vm_smp_generation ? (st.wasmExports.vm_smp_generation() >>> 0) : 0;
  if (generation === 0) {
    return;
  }
  const tlsSize = Number(st.rawWasmExports?.__tls_size?.value || 0);
  const tlsAlign = Math.max(16, Number(st.rawWasmExports?.__tls_align?.value || 16));
  const workerJitEntriesSize = JIT_MAX_ENTRIES_PER_PAGE * 4;

  for (let vcpuId = 1; vcpuId < numVcpus; vcpuId++) {
    const stackPtr = toPtr(st.wasmExports.wasm_alloc(SMP_WORKER_STACK_BYTES));
    if (!stackPtr) {
      throw new Error(`wasm_alloc failed for vCPU ${vcpuId} stack`);
    }
    const stackTop = alignDownPtr(stackPtr + SMP_WORKER_STACK_BYTES, 16);
    let tlsPtr = 0;
    let alignedTlsPtr = 0;
    const tlsAllocSize = tlsSize > 0 ? tlsSize + tlsAlign : 0;
    if (tlsAllocSize > 0) {
      tlsPtr = toPtr(st.wasmExports.wasm_alloc(tlsAllocSize));
      if (!tlsPtr) {
        st.wasmExports.wasm_dealloc(stackPtr, SMP_WORKER_STACK_BYTES);
        throw new Error(`wasm_alloc failed for vCPU ${vcpuId} TLS`);
      }
      alignedTlsPtr = alignUpPtr(tlsPtr, tlsAlign);
    }
    let workerJitEntriesPtr = 0;
    if (st.jitEnabledByConfig && st.jitTableCapacity > 0 && st.jitTableBase > 0) {
      workerJitEntriesPtr = toPtr(st.wasmExports.wasm_alloc(workerJitEntriesSize));
      if (!workerJitEntriesPtr) {
        st.wasmExports.wasm_dealloc(stackPtr, SMP_WORKER_STACK_BYTES);
        if (tlsPtr && tlsAllocSize > 0) {
          st.wasmExports.wasm_dealloc(tlsPtr, tlsAllocSize);
        }
        throw new Error(`wasm_alloc failed for vCPU ${vcpuId} JIT entries buffer`);
      }
    }

    let cleanStopped = false;
    let resolveStopped = null;
    const stoppedPromise = new Promise((resolve) => {
      resolveStopped = resolve;
    });
    const markStopped = (clean) => {
      if (clean) cleanStopped = true;
      if (resolveStopped) {
        const fn = resolveStopped;
        resolveStopped = null;
        fn(cleanStopped);
      }
    };

    const w = new Worker(new URL("../smp-worker.js", import.meta.url), {
      type: "module",
    });
    w.onmessage = (ev) => {
      const m = ev.data;
      if (m && m.type === "stopped") {
        markStopped(true);
        return;
      }
      if (m && m.type === "error") {
        markStopped(false);
        self.postMessage({
          type: "error",
          message: `vCPU ${vcpuId} worker error: ${m.message}`,
        });
      }
    };
    w.onerror = (err) => {
      markStopped(false);
      self.postMessage({
        type: "error",
        message: `vCPU ${vcpuId} worker crashed: ${err.message || "unknown error"}`,
      });
    };
    w.postMessage({
      type: "init",
      vcpuId,
      generation,
      wasm64: st.wasmIs64,
      wasmModule: st.wasmModule,
      memory: st.wasmMemory,
      stackTop,
      tlsPtr: alignedTlsPtr,
      jitEntriesPtr: workerJitEntriesPtr,
      diskBaseUrl: st.diskBaseUrl ? st.diskBaseUrl.href : null,
      chunkPathTemplate: st.chunkPathTemplate,
      ramBaseUrl: st.ramBaseUrl ? st.ramBaseUrl.href : null,
      ramChunkTemplate: st.ramChunkTemplate,
      ramCasPairs: st.ramCasPairsForWorkers,
      opfsDiskSab: st.opfsDiskSab,
      opfsExtraDiskSabs: st.opfsExtraDiskSabs,
      originMs: st.smpSharedOriginMs,
      jitTableBase: st.jitEnabledByConfig ? st.jitTableBase : 0,
      jitTableCapacity: st.jitEnabledByConfig ? st.jitTableCapacity : 0,
      hidden: st.pageHidden,
    });
    st.secondaryWorkers.push({
      vcpuId,
      worker: w,
      stackPtr,
      stackSize: SMP_WORKER_STACK_BYTES,
      tlsPtr,
      tlsAllocSize,
      jitEntriesPtr: workerJitEntriesPtr,
      jitEntriesSize: workerJitEntriesPtr ? workerJitEntriesSize : 0,
      stoppedPromise,
      isCleanStopped: () => cleanStopped,
    });
  }

  // Replay any already-compiled Kirito units to newly spawned secondary workers.
  for (const pageRec of st.jitCompiledPages.values()) {
    for (const rec of pageRec.records) {
      broadcastKiritoInstall(rec);
    }
  }
}

export function readSmpTelemetry(nowMs) {
  if (!st.wasmExports || !st.wasmMemory || !st.wasmExports.vm_smp_stats || !st.smpStatsPtr) {
    return null;
  }
  st.wasmExports.vm_smp_stats(st.smpStatsPtr);
  const view = new BigUint64Array(st.wasmMemory.buffer, st.smpStatsPtr, SMP_STATS_U64_COUNT);
  const rawNumVcpus = Number(view[0]);
  if (rawNumVcpus === 0) return null;
  const numVcpus = Math.max(1, Math.min(16, rawNumVcpus));
  const onlineMask = Number(view[1]) >>> 0;
  const runningMask = Number(view[2]) >>> 0;
  const totalInsns = Number(view[3]);

  const dtMs = st.prevSmpStatsTimeMs > 0 ? nowMs - st.prevSmpStatsTimeMs : 0;
  const perCpuMips = new Array(numVcpus).fill(0);
  const perCpuStates = new Array(numVcpus).fill(0);
  let sumMips = 0;

  for (let i = 0; i < numVcpus; i++) {
    const curInsns = view[4 + i];
    const prevInsns = st.prevPerCpuInsns[i];
    const delta = curInsns >= prevInsns ? Number(curInsns - prevInsns) : 0;
    st.prevPerCpuInsns[i] = curInsns;
    perCpuStates[i] = Number(view[20 + i]);
    if (dtMs >= 20 && delta > 0) {
      const m = delta / (dtMs * 1000);
      perCpuMips[i] = m;
      sumMips += m;
    } else if (i < st.lastPerCpuMips.length && dtMs < 20) {
      perCpuMips[i] = st.lastPerCpuMips[i];
      sumMips += st.lastPerCpuMips[i];
    }
  }
  st.prevSmpStatsTimeMs = nowMs;
  st.lastPerCpuMips = perCpuMips;
  st.lastPerCpuStates = perCpuStates;

  return {
    numVcpus,
    onlineMask,
    runningMask,
    totalInsns,
    totalMips: sumMips,
    perCpuMips,
    perCpuStates,
  };
}
