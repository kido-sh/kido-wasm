/* Kirito Wasm unit instantiation, jobId-owned claims, Rust registration, and inline fallback. */

import { tableSet, toPtr } from "../../wasm64-abi.js";
import { JIT_MAX_ENTRIES_PER_PAGE, st } from "../state.js";
import {
  JIT_CONSERVATIVE_RESERVE_BYTES,
  adjustReservedCodeBytes,
  canFitCodeBytes,
  chargeCodeBytes,
  consumeEvictedPa,
  estimateModuleCodeBytes,
  releaseReservedCodeBytes,
  reserveCodeBytes,
} from "./code-budget.js";
import { toU64BigInt } from "./protocol.js";
import {
  allocJitSlot,
  broadcastKiritoInstall,
  broadcastKiritoInvalidate,
  freeJitSlot,
  retireJitRecord,
} from "./slot-pool.js";

export function vaHalfBit(va) {
  return Number((va >> 55n) & 1n);
}

/**
 * Claim exclusive `jobId`-owned in-flight tracking keys for a page/offset batch.
 * Every map stores `key -> jobId` so a late-completing cancelled promise can never
 * commit or clobber a replacement job's claims (ABA-free across per-PA cancellations).
 */
export function claimInFlightMeta({
  pa,
  va,
  triggerOff,
  offsets,
  jobId = st.jitNextJobId++,
  claimPa = false,
  bootGen = st.metalBootGen,
  compileGen = st.jitCompileGen,
}) {
  const half = vaHalfBit(va);
  const flightKey = `${pa}:${half}:${triggerOff}`;
  const claimedOffsets = offsets.map((off) => `${pa}:${half}:${off}`);
  st.jitInFlightPages.set(flightKey, jobId);
  if (claimPa) {
    st.jitInFlightPas.set(pa, jobId);
  }
  for (let i = 0; i < claimedOffsets.length; i++) {
    st.jitInFlightOffsets.set(claimedOffsets[i], jobId);
  }
  return {
    jobId,
    bootGen: bootGen | 0,
    compileGen: compileGen | 0,
    pa,
    va,
    half,
    triggerOff: triggerOff >>> 0,
    offsets,
    flightKey,
    claimedOffsets,
    claimPa,
  };
}

export function ownsInFlightClaim(meta) {
  if (!meta || !Number.isSafeInteger(meta.jobId)) return false;
  if (st.jitInFlightPages.get(meta.flightKey) !== meta.jobId) return false;
  if (meta.claimPa && st.jitInFlightPas.get(meta.pa) !== meta.jobId) return false;
  return true;
}

export function releaseInFlightMeta(meta) {
  if (!meta) return;
  releaseReservedCodeBytes(meta.jobId);
  if (meta.flightKey && st.jitInFlightPages.get(meta.flightKey) === meta.jobId) {
    st.jitInFlightPages.delete(meta.flightKey);
  }
  if (meta.claimPa && st.jitInFlightPas.get(meta.pa) === meta.jobId) {
    st.jitInFlightPas.delete(meta.pa);
  }
  if (Array.isArray(meta.claimedOffsets)) {
    for (let i = 0; i < meta.claimedOffsets.length; i++) {
      const offKey = meta.claimedOffsets[i];
      if (st.jitInFlightOffsets.get(offKey) === meta.jobId) {
        st.jitInFlightOffsets.delete(offKey);
      }
    }
  }
}

/**
 * Commit an instantiated Kirito Wasm module into Worker 0's table, register its entries in
 * Rust (post-quiescence RAM hash + ProtectPa verified), and broadcast to secondary workers.
 */
export function commitCompiledUnit({
  pa,
  va,
  triggerOff,
  entries,
  wasmLen,
  pageHash,
  mod,
  wasmBytes,
  inst,
  meta = null,
  onModuleCloneFailed = null,
}) {
  const entryFn = inst?.exports?.run;
  if (typeof entryFn !== "function") {
    return false;
  }

  const codeBytes = estimateModuleCodeBytes(wasmLen);
  const jobId = meta?.jobId || 0;
  if (!canFitCodeBytes(codeBytes, jobId)) {
    return false;
  }

  const slot = allocJitSlot();
  if (slot === 0) return false;

  let rc = -1;
  try {
    tableSet(st.wasmTable, slot, entryFn, st.wasmIs64);
    const copyLen = Math.min(entries.length, JIT_MAX_ENTRIES_PER_PAGE);
    if (copyLen > 0) {
      new Uint32Array(st.wasmMemory.buffer, st.jitEntriesPtr, copyLen).set(
        entries.subarray(0, copyLen),
      );
    }
    rc = st.wasmExports.vm_jit_register_compiled_page_entries
      ? st.wasmExports.vm_jit_register_compiled_page_entries(
          pa,
          va,
          slot >>> 0,
          copyLen > 0 ? st.jitEntriesPtr : 0,
          copyLen >>> 0,
          pageHash,
        ) | 0
      : st.wasmExports.vm_jit_register_compiled_page(pa, va, slot >>> 0) | 0;
  } catch (err) {
    freeJitSlot(slot, 0n, 0n);
    throw err;
  }

  if (rc !== 0) {
    freeJitSlot(slot, 0n, 0n);
    if (rc === -2) st.jitStaleDropped++;
    return false;
  }

  const copyLen = Math.min(entries.length, JIT_MAX_ENTRIES_PER_PAGE);
  const installSmcEpoch =
    st.wasmIsSmp && st.wasmExports.vm_smp_jit_last_register_smc_epoch
      ? toU64BigInt(st.wasmExports.vm_smp_jit_last_register_smc_epoch())
      : 0n;

  chargeCodeBytes(codeBytes);
  releaseReservedCodeBytes(jobId);

  let pageRec = st.jitCompiledPages.get(pa);
  const sameHalf = pageRec && (((pageRec.va ^ va) >> 55n) & 1n) === 0n;
  if (!sameHalf) {
    if (pageRec) {
      const oldSlots = pageRec.records.map((rec) => retireJitRecord(rec, installSmcEpoch));
      broadcastKiritoInvalidate(pa, oldSlots);
    }
    const wasEvicted = consumeEvictedPa(pa);
    const isKernelVa = ((va >> 55n) & 1n) === 1n;
    pageRec = {
      va,
      compiledOffsets: new Set(),
      records: [],
      secondChance: wasEvicted || isKernelVa,
    };
    st.jitCompiledPages.set(pa, pageRec);
  } else {
    pageRec.secondChance = true;
    st.jitCompiledPages.delete(pa);
    st.jitCompiledPages.set(pa, pageRec);
  }
  pageRec.va = va;
  // Mark only what the module really covers, so an offset the compiler dropped can be requested
  // again. Without an entry list the module is registered for every offset of the page.
  if (copyLen === 0) {
    pageRec.compiledOffsets.add(triggerOff);
  }
  for (let i = 0; i < copyLen; i++) {
    pageRec.compiledOffsets.add(entries[i] >>> 0);
  }

  const record = st.wasmIsSmp
    ? {
        pa,
        va,
        slot,
        codeBytes,
        triggerOff,
        entries: entries.subarray(0, copyLen),
        pageHash,
        installSmcEpoch,
        installSeq: 0n,
        module: mod,
        wasmBytes,
      }
    : {
        pa,
        va,
        slot,
        codeBytes,
        triggerOff,
        installSmcEpoch: 0n,
        installSeq: 0n,
      };
  pageRec.records.push(record);
  st.jitCompileCount++;
  if (st.wasmIsSmp) {
    if (broadcastKiritoInstall(record, { onModuleCloneFailed })) {
      // Structured-cloned WebAssembly.Module succeeded; drop duplicate raw Wasm bytes to curb GC heap.
      record.wasmBytes = null;
      if (st.uefiMode) {
        // UEFI SMP guests do not respawn secondary workers after boot; release Worker 0's Module reference.
        record.module = null;
      }
    }
  }
  return true;
}

async function finishAsyncUnitInstall(
  meta,
  reply,
  { deferReady, drainInvalidations, onModuleCloneFailed },
) {
  const expectedBootGen = meta.bootGen;
  const expectedCompileGen = meta.compileGen;
  const codeBytes = estimateModuleCodeBytes(reply.wasmLen);
  let deferred = false;
  try {
    if (!canFitCodeBytes(codeBytes, meta.jobId)) {
      st.wasmExports?.vm_smp_wake_all?.();
      return;
    }
    const mod =
      reply.module instanceof WebAssembly.Module
        ? reply.module
        : await WebAssembly.compile(reply.wasmBytes);
    if (
      !st.running ||
      expectedBootGen !== st.metalBootGen ||
      expectedCompileGen !== st.jitCompileGen ||
      !st.wasmExports ||
      !ownsInFlightClaim(meta)
    ) {
      st.jitStaleDropped++;
      return;
    }
    if (!canFitCodeBytes(codeBytes, meta.jobId)) {
      st.wasmExports.vm_smp_wake_all?.();
      return;
    }
    const inst = await WebAssembly.instantiate(mod, st.jitEnvImports);
    if (
      !st.running ||
      expectedBootGen !== st.metalBootGen ||
      expectedCompileGen !== st.jitCompileGen ||
      !st.wasmExports ||
      !ownsInFlightClaim(meta)
    ) {
      st.jitStaleDropped++;
      return;
    }
    if (st.stepInFlight || st.pausedForSnapshot || st.metalPumping) {
      deferred = true;
      deferReady({ meta, reply: { ...reply, module: mod, _inst: inst } });
      return;
    }
    drainInvalidations();
    if (!ownsInFlightClaim(meta)) {
      st.jitStaleDropped++;
      return;
    }
    if (
      !commitCompiledUnit({
        pa: meta.pa,
        va: meta.va,
        triggerOff: meta.triggerOff,
        entries: reply.entries,
        wasmLen: reply.wasmLen,
        pageHash: reply.pageHash,
        mod,
        wasmBytes: reply.wasmBytes || null,
        inst,
        meta,
        onModuleCloneFailed,
      }) &&
      !canFitCodeBytes(codeBytes, meta.jobId)
    ) {
      st.wasmExports.vm_smp_wake_all?.();
    }
  } catch {
    st.jitCompileErrors++;
  } finally {
    if (!deferred) {
      releaseInFlightMeta(meta);
    }
  }
}

/**
 * Synchronously instantiate and commit all ready off-vCPU compiler results at a clean VM safepoint.
 */
export function installReadyCompiledUnits(
  ready,
  { deferReady, drainInvalidations, onModuleCloneFailed = null },
) {
  if (ready.length === 0) return 0;

  if (!st.running || !st.wasmExports || !st.wasmTable || !st.wasmMemory || !st.jitEnvImports) {
    for (const { meta } of ready) releaseInFlightMeta(meta);
    return 0;
  }

  const t0 = performance.now();
  let installed = 0;
  let budgetHit = false;
  for (const { meta, reply } of ready) {
    const stale =
      meta.bootGen !== st.metalBootGen ||
      meta.compileGen !== st.jitCompileGen ||
      !ownsInFlightClaim(meta);
    if (stale) {
      st.jitStaleDropped++;
      releaseInFlightMeta(meta);
      continue;
    }

    if (!reply._inst && typeof reply.rustMs === "number" && reply.rustMs >= 0) {
      st.jitWorkerCompileMs += reply.rustMs + (Number(reply.wasmCompileMs) || 0);
    }

    const actualEst = estimateModuleCodeBytes(reply.wasmLen);
    if (adjustReservedCodeBytes(meta.jobId, actualEst) < 0) {
      budgetHit = true;
      releaseInFlightMeta(meta);
      continue;
    }

    if (reply._inst) {
      try {
        if (
          commitCompiledUnit({
            pa: meta.pa,
            va: meta.va,
            triggerOff: meta.triggerOff,
            entries: reply.entries,
            wasmLen: reply.wasmLen,
            pageHash: reply.pageHash,
            mod: reply.module,
            wasmBytes: reply.wasmBytes || null,
            inst: reply._inst,
            meta,
            onModuleCloneFailed,
          })
        ) {
          installed++;
        } else if (!canFitCodeBytes(actualEst, meta.jobId)) {
          budgetHit = true;
        }
      } catch {
        st.jitCompileErrors++;
      } finally {
        releaseInFlightMeta(meta);
      }
      continue;
    }

    if (reply.module instanceof WebAssembly.Module) {
      let inst = null;
      try {
        inst = new WebAssembly.Instance(reply.module, st.jitEnvImports);
      } catch {
        void finishAsyncUnitInstall(meta, reply, {
          deferReady,
          drainInvalidations,
          onModuleCloneFailed,
        });
        continue;
      }
      try {
        if (
          commitCompiledUnit({
            pa: meta.pa,
            va: meta.va,
            triggerOff: meta.triggerOff,
            entries: reply.entries,
            wasmLen: reply.wasmLen,
            pageHash: reply.pageHash,
            mod: reply.module,
            wasmBytes: reply.wasmBytes || null,
            inst,
            meta,
            onModuleCloneFailed,
          })
        ) {
          installed++;
        } else if (!canFitCodeBytes(actualEst, meta.jobId)) {
          budgetHit = true;
        }
      } catch {
        st.jitCompileErrors++;
      } finally {
        releaseInFlightMeta(meta);
      }
      continue;
    }

    void finishAsyncUnitInstall(meta, reply, {
      deferReady,
      drainInvalidations,
      onModuleCloneFailed,
    });
  }
  if (budgetHit) {
    st.wasmExports.vm_smp_wake_all?.();
  }
  st.jitVcpu0InstallMs += performance.now() - t0;
  return installed;
}

/** Inline fallback compiler when the off-vCPU compiler worker is disabled or unavailable. */
export async function compileAndInstallJitEntryInline(
  pa,
  va,
  entryOffsets,
  expectedBootGen,
  drainInvalidations,
  existingMeta = null,
) {
  let meta = existingMeta;
  if (!meta) {
    const jobId = st.jitNextJobId++;
    if (reserveCodeBytes(jobId, JIT_CONSERVATIVE_RESERVE_BYTES) === 0) {
      st.wasmExports?.vm_smp_wake_all?.();
      return;
    }
    meta = claimInFlightMeta({
      pa,
      va,
      triggerOff: entryOffsets[0],
      offsets: entryOffsets,
      jobId,
      claimPa: false,
      bootGen: expectedBootGen,
      compileGen: st.jitCompileGen,
    });
  }
  const triggerOff = meta.triggerOff;
  const expectedCompileGen = meta.compileGen;

  try {
    if (
      !st.wasmExports?.vm_kirito_compile_page ||
      !st.jitEnvImports ||
      !st.wasmTable ||
      !st.wasmMemory ||
      !st.jitEntriesPtr
    ) {
      return;
    }

    const tEmit0 = performance.now();
    new Uint32Array(st.wasmMemory.buffer, st.jitEntriesPtr, entryOffsets.length).set(entryOffsets);

    const useSmp = st.wasmIsSmp && st.activeVcpus > 1;
    const wasmLen =
      st.wasmExports.vm_kirito_compile_page(
        pa,
        va,
        st.jitEntriesPtr,
        entryOffsets.length,
        useSmp ? 1 : 0,
        st.wasmIsSmp ? st.activeSmpMaxMemoryPages : 0,
      ) | 0;
    st.jitVcpu0CompileMs += performance.now() - tEmit0;
    if (wasmLen <= 0) {
      return;
    }

    const actualEst = estimateModuleCodeBytes(wasmLen);
    if (adjustReservedCodeBytes(meta.jobId, actualEst) < 0) {
      st.wasmExports.vm_smp_wake_all?.();
      return;
    }

    const outPtr = toPtr(st.wasmExports.vm_kirito_out_ptr());
    const entPtr = toPtr(st.wasmExports.vm_kirito_entries_ptr());
    const entLen = st.wasmExports.vm_kirito_entries_len() >>> 0;
    const pageHash = st.wasmExports.vm_kirito_page_hash ? st.wasmExports.vm_kirito_page_hash() : 0n;
    if (!outPtr) return;

    // Copy into unshared JS ArrayBuffers BEFORE awaiting async WebAssembly.compile (Safari SAB safe).
    const wasmBytes = new Uint8Array(wasmLen);
    wasmBytes.set(new Uint8Array(st.wasmMemory.buffer, outPtr, wasmLen));
    const entries = new Uint32Array(entLen);
    if (entLen > 0 && entPtr) {
      entries.set(new Uint32Array(st.wasmMemory.buffer, entPtr, entLen));
      for (let i = 0; i < entLen; i++) {
        const key = `${pa}:${meta.half}:${entries[i] >>> 0}`;
        if (!st.jitInFlightOffsets.has(key)) {
          st.jitInFlightOffsets.set(key, meta.jobId);
          meta.claimedOffsets.push(key);
        }
      }
    }

    const mod = await WebAssembly.compile(wasmBytes);
    if (
      !st.running ||
      expectedBootGen !== st.metalBootGen ||
      expectedCompileGen !== st.jitCompileGen ||
      !st.wasmExports ||
      !ownsInFlightClaim(meta)
    ) {
      return;
    }
    if (!canFitCodeBytes(actualEst, meta.jobId)) {
      st.wasmExports.vm_smp_wake_all?.();
      return;
    }

    const tInst0 = performance.now();
    let inst;
    try {
      inst = new WebAssembly.Instance(mod, st.jitEnvImports);
    } catch {
      inst = await WebAssembly.instantiate(mod, st.jitEnvImports);
      if (
        !st.running ||
        expectedBootGen !== st.metalBootGen ||
        expectedCompileGen !== st.jitCompileGen ||
        !st.wasmExports ||
        !ownsInFlightClaim(meta)
      ) {
        return;
      }
    }

    drainInvalidations();
    if (
      !st.running ||
      expectedBootGen !== st.metalBootGen ||
      expectedCompileGen !== st.jitCompileGen ||
      !st.wasmExports ||
      !ownsInFlightClaim(meta)
    ) {
      return;
    }

    if (
      !commitCompiledUnit({
        pa,
        va,
        triggerOff,
        entries,
        wasmLen,
        pageHash,
        mod,
        wasmBytes,
        inst,
        meta,
      }) &&
      !canFitCodeBytes(actualEst, meta.jobId)
    ) {
      st.wasmExports.vm_smp_wake_all?.();
    }
    st.jitVcpu0InstallMs += performance.now() - tInst0;
  } catch {
    st.jitCompileErrors++;
  } finally {
    releaseInFlightMeta(meta);
  }
}
