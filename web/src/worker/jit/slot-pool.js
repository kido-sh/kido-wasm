/* Kirito Wasm indirect function table slot pool, epoch quarantine reaping, and SMP broadcast. */

import { tableGrow, tableSet } from "../../wasm64-abi.js";
import {
  JIT_TABLE_GROW_FALLBACK,
  JIT_TABLE_GROW_PRIMARY,
  JIT_TABLE_GROW_SECONDARY,
  st,
} from "../state.js";
import { releaseCodeBytes, resetJitCodeAccounting } from "./code-budget.js";
import { toU64BigInt } from "./protocol.js";

export function clearTableSlot(slot) {
  try {
    tableSet(st.wasmTable, slot, null, st.wasmIs64);
  } catch {
    // Ignore clear errors.
  }
}

export function initJitTablePool() {
  st.wasmTable =
    st.rawWasmExports?.__indirect_function_table instanceof WebAssembly.Table
      ? st.rawWasmExports.__indirect_function_table
      : null;
  st.jitTableBase = 0;
  st.jitTableCapacity = 0;
  st.jitNextAllocSlot = 0;
  st.jitImmediateFreeSlots.length = 0;
  st.jitFreeSlots.length = 0;
  st.jitFreeSlotsHead = 0;
  st.jitCompiledPages.clear();
  st.jitInFlightPages.clear();
  st.jitInFlightPas.clear();
  st.jitInFlightOffsets.clear();
  st.jitDeferredOffsets.clear();
  st.jitEnvImports = null;
  resetJitCodeAccounting();

  if (!st.wasmTable || !st.wasmMemory || !st.rawWasmExports) return;
  for (const cap of [JIT_TABLE_GROW_PRIMARY, JIT_TABLE_GROW_SECONDARY, JIT_TABLE_GROW_FALLBACK]) {
    try {
      st.jitTableBase = tableGrow(st.wasmTable, cap, st.wasmIs64);
      st.jitTableCapacity = cap;
      break;
    } catch {
      st.jitTableBase = 0;
      st.jitTableCapacity = 0;
    }
  }
  st.jitNextAllocSlot = st.jitTableBase;
  if (st.jitTableCapacity > 0) {
    st.jitEnvImports = {
      env: {
        memory: st.wasmMemory,
        jit_table: st.wasmTable,
        jit_slow_load: st.rawWasmExports.jit_slow_load,
        jit_slow_store: st.rawWasmExports.jit_slow_store,
        jit_slow_load_v128: st.rawWasmExports.jit_slow_load_v128,
        jit_slow_store_v128: st.rawWasmExports.jit_slow_store_v128,
        jit_interp_one: st.rawWasmExports.jit_interp_one,
        jit_dc_zva: st.rawWasmExports.jit_dc_zva,
        jit_tlb_refill: st.rawWasmExports.jit_tlb_refill || (() => (st.wasmIs64 ? 0n : 0)),
      },
    };
  }
}

export function clearAllAllocatedTableSlots() {
  if (!st.wasmTable || st.jitTableBase <= 0) return;
  const clearEnd = Math.min(
    Math.max(st.jitNextAllocSlot, st.jitTableBase),
    st.jitTableBase + st.jitTableCapacity,
  );
  for (let slot = st.jitTableBase; slot < clearEnd; slot++) {
    clearTableSlot(slot);
  }
}

/**
 * Clear quarantined slots that no vCPU can reach any more, in every worker's table, so V8 can
 * free their modules. A slot qualifies once every vCPU has drained SMC invalidations through
 * `minSmcEpoch` and every secondary worker has processed installs through `minInstallSeq`.
 */
export function reapJitFreeSlots(maxPerCall = 256) {
  const smp = st.wasmIsSmp && st.activeVcpus > 1;
  const released = [];
  while (released.length < maxPerCall && st.jitFreeSlotsHead < st.jitFreeSlots.length) {
    const { slot, minSmcEpoch, minInstallSeq, codeBytes = 0 } = st.jitFreeSlots[st.jitFreeSlotsHead];
    if (
      smp &&
      st.wasmExports?.vm_smp_jit_all_vcpus_synced_smc_epoch?.(minSmcEpoch, minInstallSeq) !== 1
    ) {
      break;
    }
    st.jitFreeSlotsHead++;
    st.jitQuarantinedBytes -= codeBytes;
    releaseCodeBytes(codeBytes);
    clearTableSlot(slot);
    released.push(slot);
  }
  if (released.length === 0) return;

  if (st.jitFreeSlotsHead >= st.jitFreeSlots.length) {
    st.jitFreeSlots.length = 0;
    st.jitFreeSlotsHead = 0;
  } else if (st.jitFreeSlotsHead >= 1024 && st.jitFreeSlotsHead * 2 >= st.jitFreeSlots.length) {
    st.jitFreeSlots = st.jitFreeSlots.slice(st.jitFreeSlotsHead);
    st.jitFreeSlotsHead = 0;
  }
  // Post the release before the slots become allocatable: each worker then sees it ahead of
  // any install that reuses them.
  broadcastKiritoRelease(released);
  st.jitImmediateFreeSlots.push(...released);
}

export function allocJitSlot() {
  if (st.jitTableCapacity === 0) return 0;
  reapJitFreeSlots(64);
  if (st.jitImmediateFreeSlots.length > 0) {
    return st.jitImmediateFreeSlots.pop();
  }
  if (st.jitNextAllocSlot < st.jitTableBase + st.jitTableCapacity) {
    return st.jitNextAllocSlot++;
  }
  if (st.jitFreeSlots.length > 0) {
    st.wasmExports?.vm_smp_wake_all?.();
  }
  return 0;
}

export function freeJitSlot(slot, minSmcEpoch = 0n, minInstallSeq = 0n, codeBytes = 0) {
  if (!st.wasmTable || slot < st.jitTableBase || slot >= st.jitTableBase + st.jitTableCapacity) {
    return;
  }
  const epoch = toU64BigInt(minSmcEpoch);
  const seq = toU64BigInt(minInstallSeq);
  if (epoch === 0n && seq === 0n) {
    // Unregistered/single-vCPU slot: safe to clear and reuse in O(1) without cross-vCPU sync.
    clearTableSlot(slot);
    releaseCodeBytes(codeBytes);
    st.jitImmediateFreeSlots.push(slot);
    return;
  }
  // Keep the slot callable until every vCPU acknowledges `epoch` and `seq` so cross-vCPU
  // SMC invalidation can never trap with `null function` or execute an ABA slot.
  const entry = { slot, minSmcEpoch: epoch, minInstallSeq: seq };
  if (codeBytes > 0) {
    entry.codeBytes = codeBytes;
    st.jitQuarantinedBytes += codeBytes;
  }
  st.jitFreeSlots.push(entry);
}

export function retireJitRecord(rec, epoch) {
  freeJitSlot(rec.slot, epoch, rec.installSeq ?? 0n, rec.codeBytes ?? 0);
  return rec.slot;
}

export function broadcastKiritoInstall(entry, { onModuleCloneFailed } = {}) {
  if (!st.wasmIsSmp || st.secondaryWorkers.length === 0) return false;
  const gen = st.wasmExports?.vm_smp_generation ? st.wasmExports.vm_smp_generation() >>> 0 : 0;
  const installSeq = st.wasmExports?.vm_smp_jit_notify_posted
    ? toU64BigInt(st.wasmExports.vm_smp_jit_notify_posted())
    : 0n;
  entry.installSeq = installSeq;
  const installSmcEpoch = toU64BigInt(entry.installSmcEpoch);
  let usedModuleClone = true;
  let notifiedCloneFailure = false;
  for (const sw of st.secondaryWorkers) {
    try {
      sw.worker.postMessage({
        type: "kirito-install",
        generation: gen,
        installSeq,
        installSmcEpoch,
        pa: entry.pa,
        va: entry.va,
        slot: entry.slot,
        entries: entry.entries,
        pageHash: entry.pageHash,
        module: entry.module,
      });
    } catch {
      usedModuleClone = false;
      if (!notifiedCloneFailure) {
        notifiedCloneFailure = true;
        onModuleCloneFailed?.();
      }
      try {
        if (entry.wasmBytes instanceof Uint8Array && entry.wasmBytes.byteLength > 0) {
          sw.worker.postMessage({
            type: "kirito-install",
            generation: gen,
            installSeq,
            installSmcEpoch,
            pa: entry.pa,
            va: entry.va,
            slot: entry.slot,
            entries: entry.entries,
            pageHash: entry.pageHash,
            wasmBytes: entry.wasmBytes,
          });
        } else {
          // Module cloning failed without raw wasmBytes: acknowledge installSeq cleanly so slot
          // reaping never stalls, while the secondary vCPU stays in the interpreter for this page.
          sw.worker.postMessage({
            type: "kirito-install",
            generation: gen,
            installSeq,
            installSmcEpoch,
            skipInstall: true,
          });
        }
      } catch {
        // Worker already terminated; ignore postMessage failure.
      }
    }
  }
  return usedModuleClone;
}

export function broadcastKiritoInvalidate(pa, slots, wake = true) {
  if (!st.wasmIsSmp || st.secondaryWorkers.length === 0) return;
  const gen = st.wasmExports?.vm_smp_generation ? st.wasmExports.vm_smp_generation() >>> 0 : 0;
  const slotList = Array.isArray(slots) ? slots : slots > 0 ? [slots >>> 0] : [];
  for (const sw of st.secondaryWorkers) {
    sw.worker.postMessage({
      type: "kirito-invalidate",
      generation: gen,
      pa,
      slots: slotList,
    });
  }
  if (wake) st.wasmExports?.vm_smp_wake_all?.();
}

export function broadcastKiritoRelease(slots) {
  if (!st.wasmIsSmp || st.secondaryWorkers.length === 0) return;
  const generation = st.wasmExports?.vm_smp_generation
    ? st.wasmExports.vm_smp_generation() >>> 0
    : 0;
  for (const sw of st.secondaryWorkers) {
    sw.worker.postMessage({ type: "kirito-release", generation, slots });
  }
}
