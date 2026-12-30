/* Kirito ARM64-to-Wasm JIT table pool, background compilation, and self-test. */

import { resolveKiritoFeatureMask } from "../wasm-features.js";
import {
  alignUpPtr,
  tableGrow,
  tableLength,
  tableSet,
  toPtr,
} from "../wasm64-abi.js";
import {
  JIT_DEFAULT_HOT_THRESHOLD,
  JIT_MAX_COMPILES_PER_SLICE,
  JIT_MAX_ENTRIES_PER_PAGE,
  JIT_MAX_INFLIGHT_COMPILES,
  JIT_TABLE_GROW_FALLBACK,
  JIT_TABLE_GROW_PRIMARY,
  JIT_TABLE_GROW_SECONDARY,
  WASM_OP,
  st,
  textEncoder,
} from "./state.js";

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
  st.jitEnvImports = null;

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

function toU64BigInt(v) {
  if (typeof v === "bigint") return BigInt.asUintN(64, v);
  const n = Number(v);
  return Number.isFinite(n) && n > 0 ? BigInt(Math.trunc(n)) : 0n;
}

export function allocJitSlot() {
  if (st.jitTableCapacity === 0) return 0;
  if (st.jitNextAllocSlot < st.jitTableBase + st.jitTableCapacity) {
    return st.jitNextAllocSlot++;
  }
  if (st.jitImmediateFreeSlots.length > 0) {
    return st.jitImmediateFreeSlots.pop();
  }
  // Epoch-gated FIFO quarantine recycle: in SMP mode, never reuse a freed table slot until
  // every vCPU has drained SMC invalidations through `minSmcEpoch` and every secondary worker
  // has processed broadcast installs through `minInstallSeq`.
  if (st.jitFreeSlotsHead < st.jitFreeSlots.length) {
    const head = st.jitFreeSlots[st.jitFreeSlotsHead];
    const takeHead = () => {
      st.jitFreeSlotsHead++;
      if (st.jitFreeSlotsHead >= st.jitFreeSlots.length) {
        st.jitFreeSlots.length = 0;
        st.jitFreeSlotsHead = 0;
      } else if (st.jitFreeSlotsHead >= 1024 && st.jitFreeSlotsHead * 2 >= st.jitFreeSlots.length) {
        st.jitFreeSlots = st.jitFreeSlots.slice(st.jitFreeSlotsHead);
        st.jitFreeSlotsHead = 0;
      }
      return typeof head === "number" ? head : head.slot;
    };
    if (typeof head === "number") {
      return takeHead();
    }
    const minSmcEpoch = toU64BigInt(head.minSmcEpoch);
    const minInstallSeq = toU64BigInt(head.minInstallSeq);
    const needsSmpQuiesce =
      st.wasmIsSmp && st.activeVcpus > 1 && (minSmcEpoch > 0n || minInstallSeq > 0n);
    if (!needsSmpQuiesce) {
      return takeHead();
    }
    if (st.wasmExports?.vm_smp_jit_all_vcpus_synced_smc_epoch) {
      if (
        st.wasmExports.vm_smp_jit_all_vcpus_synced_smc_epoch(minSmcEpoch, minInstallSeq) === 1
      ) {
        return takeHead();
      }
      st.wasmExports?.vm_smp_wake_all?.();
    }
  }
  return 0;
}

export function freeJitSlot(slot, minSmcEpoch = 0n, minInstallSeq = 0n) {
  if (!st.wasmTable || slot < st.jitTableBase || slot >= st.jitTableBase + st.jitTableCapacity) return;
  const epoch = toU64BigInt(minSmcEpoch);
  const seq = toU64BigInt(minInstallSeq);
  if (epoch === 0n && seq === 0n) {
    // Unregistered/single-vCPU slot: safe to clear and reuse in O(1) without cross-vCPU sync.
    try {
      tableSet(st.wasmTable, slot, null, st.wasmIs64);
    } catch {
      // Ignore clear errors.
    }
    st.jitImmediateFreeSlots.push(slot);
    return;
  }
  // Keep the slot callable until every vCPU acknowledges `epoch` and `seq` so cross-vCPU
  // SMC invalidation can never trap with `null function` or execute an ABA slot.
  st.jitFreeSlots.push({ slot, minSmcEpoch: epoch, minInstallSeq: seq });
}

export function broadcastKiritoInstall(entry) {
  if (!st.wasmIsSmp || st.secondaryWorkers.length === 0) return false;
  const gen = st.wasmExports?.vm_smp_generation ? (st.wasmExports.vm_smp_generation() >>> 0) : 0;
  const installSeq = st.wasmExports?.vm_smp_jit_notify_posted
    ? toU64BigInt(st.wasmExports.vm_smp_jit_notify_posted())
    : 0n;
  entry.installSeq = installSeq;
  const installSmcEpoch = toU64BigInt(entry.installSmcEpoch);
  let usedModuleClone = true;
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
          wasmBytes: entry.wasmBytes,
        });
      } catch {
        // Worker already terminated; ignore postMessage failure.
      }
    }
  }
  return usedModuleClone;
}

export function broadcastKiritoInvalidate(pa, slots) {
  if (!st.wasmIsSmp || st.secondaryWorkers.length === 0) return;
  const gen = st.wasmExports?.vm_smp_generation ? (st.wasmExports.vm_smp_generation() >>> 0) : 0;
  const slotList = Array.isArray(slots) ? slots : slots > 0 ? [slots >>> 0] : [];
  for (const sw of st.secondaryWorkers) {
    sw.worker.postMessage({
      type: "kirito-invalidate",
      generation: gen,
      pa,
      slots: slotList,
    });
  }
  st.wasmExports?.vm_smp_wake_all?.();
}

export function applyKiritoFeatureMask() {
  st.activeKiritoFeatureMask = resolveKiritoFeatureMask(st.wasmRuntimeFeatures, st.kiritoFeatureOverrides);
  if (st.wasmExports?.vm_kirito_set_features) {
    st.activeKiritoFeatureMask = st.wasmExports.vm_kirito_set_features(st.activeKiritoFeatureMask >>> 0) >>> 0;
  }
}

export function resetJitPoolForNewVm() {
  if (st.wasmTable && st.jitTableBase > 0) {
    const clearEnd = Math.min(
      Math.max(st.jitNextAllocSlot, st.jitTableBase),
      st.jitTableBase + st.jitTableCapacity
    );
    for (let slot = st.jitTableBase; slot < clearEnd; slot++) {
      try {
        tableSet(st.wasmTable, slot, null, st.wasmIs64);
      } catch {
        // Ignore clear errors.
      }
    }
  }
  st.jitCompiledPages.clear();
  st.jitInFlightPages.clear();
  st.jitInFlightOffsets.clear();
  st.jitDeferredOffsets.clear();
  st.jitImmediateFreeSlots.length = 0;
  st.jitFreeSlots.length = 0;
  st.jitFreeSlotsHead = 0;
  st.jitNextAllocSlot = st.jitTableBase;
  st.jitHotPagesObserved = 0;
  st.jitCompileErrors = 0;

  applyKiritoFeatureMask();
  if (st.jitEnabledByConfig && st.wasmExports?.vm_jit_init && st.jitTableBase > 0 && st.jitTableCapacity > 0) {
    st.wasmExports.vm_jit_init(st.jitTableBase >>> 0, st.jitTableCapacity >>> 0, JIT_DEFAULT_HOT_THRESHOLD);
  }
}

export async function compileAndInstallJitEntry(pa, va, triggerOff, expectedBootGen) {
  const flightKey = `${pa}:${triggerOff}`;
  const claimedOffsets = [flightKey];
  st.jitInFlightOffsets.add(flightKey);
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

    new Uint32Array(st.wasmMemory.buffer, st.jitEntriesPtr, 1)[0] = triggerOff >>> 0;

    const useSmp = st.wasmIsSmp && st.activeVcpus > 1;
    const wasmLen =
      st.wasmExports.vm_kirito_compile_page(
        pa,
        va,
        st.jitEntriesPtr,
        1,
        useSmp ? 1 : 0,
        st.wasmIsSmp ? st.activeSmpMaxMemoryPages : 0,
      ) | 0;
    if (wasmLen <= 0) {
      return;
    }

    const outPtr = toPtr(st.wasmExports.vm_kirito_out_ptr());
    const entPtr = toPtr(st.wasmExports.vm_kirito_entries_ptr());
    const entLen = st.wasmExports.vm_kirito_entries_len() >>> 0;
    const pageHash = st.wasmExports.vm_kirito_page_hash ? st.wasmExports.vm_kirito_page_hash() : 0n;
    if (!outPtr) return;

    // Copy into unshared JS ArrayBuffers BEFORE awaiting async WebAssembly.compile (Safari SAB safe!).
    const wasmBytes = new Uint8Array(wasmLen);
    wasmBytes.set(new Uint8Array(st.wasmMemory.buffer, outPtr, wasmLen));
    const entries = new Uint32Array(entLen);
    if (entLen > 0 && entPtr) {
      entries.set(new Uint32Array(st.wasmMemory.buffer, entPtr, entLen));
      // Claim every block entry covered by this in-flight module immediately so concurrent
      // SMP polls do not launch duplicate WebAssembly.compile jobs while compilation is awaited.
      for (let i = 0; i < entLen; i++) {
        const key = `${pa}:${entries[i] >>> 0}`;
        if (!st.jitInFlightOffsets.has(key)) {
          st.jitInFlightOffsets.add(key);
          claimedOffsets.push(key);
        }
      }
    }

    const mod = await WebAssembly.compile(wasmBytes);
    if (!st.running || expectedBootGen !== st.metalBootGen || !st.wasmExports) return;
    if (!st.jitInFlightPages.has(flightKey)) return;

    let inst;
    try {
      inst = new WebAssembly.Instance(mod, st.jitEnvImports);
    } catch {
      inst = await WebAssembly.instantiate(mod, st.jitEnvImports);
      if (!st.running || expectedBootGen !== st.metalBootGen || !st.wasmExports) return;
      if (!st.jitInFlightPages.has(flightKey)) return;
    }

    const entryFn = inst.exports.run;
    if (typeof entryFn !== "function") return;

    // Drain any queued host invalidations BEFORE registering this newly compiled slot so
    // an older pending invalidation cannot later retire this fresh compilation.
    drainJitInvalidations();
    if (!st.running || expectedBootGen !== st.metalBootGen || !st.wasmExports) return;
    if (!st.jitInFlightPages.has(flightKey)) return;

    // Immutable per-entry unit: always allocate a fresh permanent table slot so hot code never resets to Liftoff!
    const slot = allocJitSlot();
    if (slot === 0) return;

    tableSet(st.wasmTable, slot, entryFn, st.wasmIs64);
    const copyLen = Math.min(entries.length, JIT_MAX_ENTRIES_PER_PAGE);
    if (copyLen > 0) {
      new Uint32Array(st.wasmMemory.buffer, st.jitEntriesPtr, copyLen).set(entries.subarray(0, copyLen));
    }
    const rc = st.wasmExports.vm_jit_register_compiled_page_entries
      ? st.wasmExports.vm_jit_register_compiled_page_entries(
          pa,
          va,
          slot >>> 0,
          copyLen > 0 ? st.jitEntriesPtr : 0,
          copyLen >>> 0,
          pageHash,
        ) | 0
      : st.wasmExports.vm_jit_register_compiled_page(pa, va, slot >>> 0) | 0;
    if (rc !== 0) {
      freeJitSlot(slot, 0n, 0n);
      return;
    }

    const installSmcEpoch =
      st.wasmIsSmp && st.wasmExports.vm_smp_jit_last_register_smc_epoch
        ? toU64BigInt(st.wasmExports.vm_smp_jit_last_register_smc_epoch())
        : 0n;

    let pageRec = st.jitCompiledPages.get(pa);
    const sameHalf = pageRec && (((pageRec.va ^ va) >> 55n) & 1n) === 0n;
    if (!sameHalf) {
      if (pageRec) {
        const oldSlots = [];
        for (const oldRec of pageRec.records) {
          freeJitSlot(oldRec.slot, installSmcEpoch, oldRec.installSeq ?? 0n);
          oldSlots.push(oldRec.slot);
        }
        broadcastKiritoInvalidate(pa, oldSlots);
      }
      pageRec = { va, compiledOffsets: new Set(), records: [] };
      st.jitCompiledPages.set(pa, pageRec);
    }
    pageRec.va = va;
    pageRec.compiledOffsets.add(triggerOff);
    for (let i = 0; i < copyLen; i++) {
      pageRec.compiledOffsets.add(entries[i] >>> 0);
    }

    const record = st.wasmIsSmp
      ? {
          pa,
          va,
          slot,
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
          triggerOff,
          installSmcEpoch: 0n,
          installSeq: 0n,
        };
    pageRec.records.push(record);
    if (st.wasmIsSmp) {
      if (broadcastKiritoInstall(record)) {
        // Structured-cloned WebAssembly.Module succeeded; drop duplicate raw Wasm bytes to curb GC heap.
        record.wasmBytes = null;
        if (st.uefiMode) {
          // UEFI SMP guests do not respawn secondary workers after boot; release Worker 0's Module reference.
          record.module = null;
        }
      }
    }
  } catch {
    st.jitCompileErrors++;
    // Non-fatal: interpreter seamlessly continues executing the page.
  } finally {
    st.jitInFlightPages.delete(flightKey);
    for (let i = 0; i < claimedOffsets.length; i++) {
      st.jitInFlightOffsets.delete(claimedOffsets[i]);
    }
  }
}

function rebuildCompiledOffsets(records) {
  const offsets = new Set();
  for (const rec of records) {
    if (typeof rec.triggerOff === "number") {
      offsets.add(rec.triggerOff >>> 0);
    }
    if (rec.entries) {
      for (let i = 0; i < rec.entries.length; i++) {
        offsets.add(rec.entries[i] >>> 0);
      }
    }
  }
  return offsets;
}

function isRecordRetiredByEpoch(rec, invEpoch) {
  if (!st.wasmIsSmp || invEpoch === 0n) {
    return true;
  }
  const recEpoch = toU64BigInt(rec.installSmcEpoch);
  return recEpoch === 0n || recEpoch < invEpoch;
}

export function drainJitInvalidations() {
  if (!st.jitEnabledByConfig || !st.wasmMemory || !st.jitInvPtr || st.jitTableCapacity === 0) {
    return;
  }
  const pollWithEpochs = st.wasmExports?.vm_jit_poll_invalidations_with_epochs;
  const pollLegacy = st.wasmExports?.vm_jit_poll_invalidations;
  if (!pollWithEpochs && !pollLegacy) {
    return;
  }
  const maxBatch = pollWithEpochs ? 32 : 64;
  while (true) {
    const count = pollWithEpochs
      ? pollWithEpochs(st.jitInvPtr, maxBatch) | 0
      : pollLegacy(st.jitInvPtr, maxBatch) | 0;
    if (count <= 0) break;
    const invBuf = st.wasmMemory.buffer;
    if (
      !st._jitInvView ||
      st._jitInvView.buffer !== invBuf ||
      st._jitInvView.byteOffset !== st.jitInvPtr
    ) {
      st._jitInvView = new BigUint64Array(invBuf, st.jitInvPtr, 64);
    }
    const invView = st._jitInvView;
    for (let i = 0; i < count; i++) {
      const pa = pollWithEpochs ? invView[i * 2] : invView[i];
      const invEpoch = pollWithEpochs ? invView[i * 2 + 1] : 0n;
      if (pa === 0xffffffffffffffffn) {
        const freedSlots = [];
        for (const [pagePa, pageRec] of st.jitCompiledPages.entries()) {
          const surviving = [];
          for (const rec of pageRec.records) {
            if (isRecordRetiredByEpoch(rec, invEpoch)) {
              freeJitSlot(rec.slot, invEpoch, rec.installSeq ?? 0n);
              freedSlots.push(rec.slot);
            } else {
              surviving.push(rec);
            }
          }
          if (surviving.length === 0) {
            st.jitCompiledPages.delete(pagePa);
          } else if (surviving.length !== pageRec.records.length) {
            pageRec.records = surviving;
            pageRec.compiledOffsets = rebuildCompiledOffsets(surviving);
          }
        }
        st.jitInFlightPages.clear();
        st.jitInFlightOffsets.clear();
        st.jitDeferredOffsets.clear();
        broadcastKiritoInvalidate(0xffffffffffffffffn, freedSlots);
      } else {
        const prefix = `${pa}:`;
        for (const key of st.jitInFlightPages) {
          if (key.startsWith(prefix)) st.jitInFlightPages.delete(key);
        }
        for (const key of st.jitInFlightOffsets) {
          if (key.startsWith(prefix)) st.jitInFlightOffsets.delete(key);
        }
        const existing = st.jitCompiledPages.get(pa);
        if (existing) {
          const freedSlots = [];
          const surviving = [];
          for (const rec of existing.records) {
            if (isRecordRetiredByEpoch(rec, invEpoch)) {
              freeJitSlot(rec.slot, invEpoch, rec.installSeq ?? 0n);
              freedSlots.push(rec.slot);
            } else {
              surviving.push(rec);
            }
          }
          if (surviving.length === 0) {
            st.jitCompiledPages.delete(pa);
          } else if (surviving.length !== existing.records.length) {
            existing.records = surviving;
            existing.compiledOffsets = rebuildCompiledOffsets(surviving);
          }
          if (freedSlots.length > 0) {
            broadcastKiritoInvalidate(pa, freedSlots);
          }
        }
      }
    }
    if (count < maxBatch) break;
  }
}

export function pollJitRuntime(deferCompile = false) {
  if (!st.jitEnabledByConfig || !st.wasmExports || !st.wasmMemory || st.jitTableCapacity === 0) return;

  // 1. Drain SMC / IC IVAU invalidated PAs and quarantine invalidated immutable table slots.
  drainJitInvalidations();

  if (deferCompile) return;

  // 2. Drain hot per-entry compile requests and compile immutable position-independent units.
  if (st.wasmExports.vm_jit_poll_compile_request && st.wasmExports.vm_kirito_compile_page && st.jitPollPtr) {
    const myGen = st.metalBootGen;
    let launched = 0;
    for (let i = 0; i < 32; i++) {
      if (launched >= JIT_MAX_COMPILES_PER_SLICE) break;
      if (st.jitInFlightPages.size >= JIT_MAX_INFLIGHT_COMPILES) break;
      const got =
        st.wasmExports.vm_jit_poll_compile_request(
          st.jitPollPtr,
          st.jitPollPtr + 8,
          st.jitPollPtr + 16,
          st.jitPollPtr + 20,
        ) | 0;
      if (got <= 0) break;
      st.jitHotPagesObserved++;
      const pollBuf = st.wasmMemory.buffer;
      if (
        !st._jitPollDv ||
        st._jitPollDv.buffer !== pollBuf ||
        st._jitPollDv.byteOffset !== st.jitPollPtr
      ) {
        st._jitPollDv = new DataView(pollBuf, st.jitPollPtr, 24);
      }
      const dv = st._jitPollDv;
      const pa = dv.getBigUint64(0, true);
      const va = dv.getBigUint64(8, true);
      const ramPtr = dv.getUint32(16, true);
      const byteLen = dv.getUint32(20, true);
      if (byteLen === 0 || ramPtr === 0) {
        continue;
      }
      const triggerOff = Number(va & 0xffcn) >>> 0;
      const existing = st.jitCompiledPages.get(pa);
      if (
        existing &&
        (((existing.va ^ va) >> 55n) & 1n) === 0n &&
        existing.compiledOffsets.has(triggerOff)
      ) {
        continue;
      }
      const flightKey = `${pa}:${triggerOff}`;
      if (st.jitInFlightPages.has(flightKey) || st.jitInFlightOffsets.has(flightKey)) {
        continue;
      }
      st.jitInFlightPages.add(flightKey);
      launched++;
      void compileAndInstallJitEntry(pa, va, triggerOff, myGen);
    }
  }
}

export function encodeUleb128(v) {
  const out = [];
  let n = v >>> 0;
  do {
    let b = n & 0x7f;
    n >>>= 7;
    if (n !== 0) b |= 0x80;
    out.push(b);
  } while (n !== 0);
  return out;
}

export function encodeSleb128(v) {
  const out = [];
  let n = Number(v);
  let more = true;
  while (more) {
    let b = n & 0x7f;
    n >>= 7;
    if ((n === 0 && (b & 0x40) === 0) || (n === -1 && (b & 0x40) !== 0)) {
      more = false;
    } else {
      b |= 0x80;
    }
    out.push(b);
  }
  return out;
}

export function encodeWasmStr(s) {
  const bytes = textEncoder.encode(s);
  return [...encodeUleb128(bytes.length), ...bytes];
}

export function encodeWasmSection(id, payload) {
  return [id, ...encodeUleb128(payload.length), ...payload];
}

export function buildSelfTestJitWasmModule(insnCountOff) {
  const ptrTy = st.wasmIs64 ? WASM_OP.I64 : WASM_OP.I32;
  const typeSection = encodeWasmSection(1, [
    2,
    // type 0: jit_slow_load (ptr, i64, i32) -> i64
    WASM_OP.FUNC_TYPE, 3, ptrTy, WASM_OP.I64, WASM_OP.I32, 1, WASM_OP.I64,
    // type 1: run (ptr, i32) -> i32
    WASM_OP.FUNC_TYPE, 2, ptrTy, WASM_OP.I32, 1, WASM_OP.I32,
  ]);
  const memLimits = st.wasmIsSmp
    ? [st.wasmIs64 ? 0x07 : 0x03, 0x01, ...encodeUleb128(st.activeSmpMaxMemoryPages)]
    : [st.wasmIs64 ? 0x04 : 0x00, 0x01];
  const tableLimits = st.wasmIs64 ? [0x04, 0x01] : [0x00, 0x01];
  const importSection = encodeWasmSection(2, [
    3,
    ...encodeWasmStr("env"), ...encodeWasmStr("memory"), 0x02, ...memLimits,
    ...encodeWasmStr("env"), ...encodeWasmStr("jit_table"), 0x01, WASM_OP.FUNCREF, ...tableLimits,
    ...encodeWasmStr("env"), ...encodeWasmStr("jit_slow_load"), 0x00, 0x00,
  ]);
  const funcSection = encodeWasmSection(3, [1, 1]);
  const exportSection = encodeWasmSection(7, [1, ...encodeWasmStr("run"), 0x00, 0x01]);

  const body = [
    0x00, // 0 local declarations
    // x[0] (offset 0) += 0x1234
    WASM_OP.LOCAL_GET, 0x00,
    WASM_OP.LOCAL_GET, 0x00,
    WASM_OP.I64_LOAD, 0x03, 0x00,
    WASM_OP.I64_CONST, ...encodeSleb128(0x1234),
    WASM_OP.I64_ADD,
    WASM_OP.I64_STORE, 0x03, 0x00,
    // x[1] (offset 8) = u64(pc_off)
    WASM_OP.LOCAL_GET, 0x00,
    WASM_OP.LOCAL_GET, 0x01,
    WASM_OP.I64_EXTEND_U,
    WASM_OP.I64_STORE, 0x03, 0x08,
    // x[3] (offset 24) = env.jit_slow_load(cpu_ptr, x[2] (offset 16), 4)
    WASM_OP.LOCAL_GET, 0x00,
    WASM_OP.LOCAL_GET, 0x00,
    WASM_OP.LOCAL_GET, 0x00,
    WASM_OP.I64_LOAD, 0x03, 0x10,
    WASM_OP.I32_CONST, 0x04,
    WASM_OP.CALL, 0x00,
    WASM_OP.I64_STORE, 0x03, 0x18,
    // insn_count += 1000
    WASM_OP.LOCAL_GET, 0x00,
    WASM_OP.LOCAL_GET, 0x00,
    WASM_OP.I64_LOAD, 0x03, ...encodeUleb128(insnCountOff),
    WASM_OP.I64_CONST, ...encodeSleb128(1000),
    WASM_OP.I64_ADD,
    WASM_OP.I64_STORE, 0x03, ...encodeUleb128(insnCountOff),
    // return 0 (JIT_EXIT_BUDGET)
    WASM_OP.I32_CONST, 0x00,
    WASM_OP.END,
  ];
  const codeSection = encodeWasmSection(10, [1, ...encodeUleb128(body.length), ...body]);

  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...typeSection,
    ...importSection,
    ...funcSection,
    ...exportSection,
    ...codeSection,
  ]);
}

export async function runJitTableSelfTest(requestId) {
  try {
    if (
      !st.wasmExports ||
      !st.wasmMemory ||
      !st.wasmTable ||
      !st.jitEnvImports ||
      !st.wasmExports.vm_jit_probe_slot
    ) {
      throw new Error("JIT table pool is not initialized");
    }
    const insnCountOff = st.wasmExports.vm_jit_insn_count_offset
      ? st.wasmExports.vm_jit_insn_count_offset() >>> 0
      : 800;
    const pcOff = st.wasmExports.vm_jit_pc_offset ? st.wasmExports.vm_jit_pc_offset() >>> 0 : 272;
    const cpuStateBytes = st.wasmExports.vm_jit_cpu_state_size
      ? st.wasmExports.vm_jit_cpu_state_size() >>> 0
      : 896;
    const allocBytes = cpuStateBytes + 16;

    const wasmBytes = buildSelfTestJitWasmModule(insnCountOff);
    const tComp0 = performance.now();
    const mod = await WebAssembly.compile(wasmBytes);
    const compileMs = performance.now() - tComp0;

    const tInst0 = performance.now();
    const inst = await WebAssembly.instantiate(mod, st.jitEnvImports);
    const instantiateMs = performance.now() - tInst0;

    const slot = allocJitSlot();
    if (slot === 0) {
      throw new Error("No free JIT table slot");
    }

    const rawBuf = toPtr(st.wasmExports.wasm_alloc(allocBytes));
    if (!rawBuf) {
      freeJitSlot(slot);
      throw new Error("wasm_alloc failed for scratch JitCpuState");
    }
    const alignedPtr = alignUpPtr(rawBuf, 16);
    try {
      tableSet(st.wasmTable, slot, inst.exports.run, st.wasmIs64);
      const cpuStatePtr = toPtr(st.wasmExports.vm_jit_get_cpu_state_ptr());
      const liveDv = new DataView(st.wasmMemory.buffer, cpuStatePtr, cpuStateBytes);
      const livePc = liveDv.getBigUint64(pcOff, true);

      const scratchU8 = new Uint8Array(st.wasmMemory.buffer, alignedPtr, cpuStateBytes);
      scratchU8.fill(0);
      const dv = new DataView(st.wasmMemory.buffer, alignedPtr, cpuStateBytes);
      dv.setBigUint64(0, 42n, true); // x[0]
      dv.setBigUint64(16, livePc, true); // x[2] = valid VA for jit_slow_load

      const exitCode = st.wasmExports.vm_jit_probe_slot(slot >>> 0, alignedPtr, 0x104) >>> 0;
      const x0 = dv.getBigUint64(0, true);
      const x1 = dv.getBigUint64(8, true);
      const x3 = dv.getBigUint64(24, true);
      const insnCount = dv.getBigUint64(insnCountOff, true);

      const ok =
        exitCode === 0 &&
        x0 === 42n + 0x1234n &&
        x1 === 0x104n &&
        insnCount === 1000n &&
        cpuStatePtr !== 0 &&
        cpuStatePtr % 16 === 0;

      // Benchmark 10,000 zero-JS-crossing Rust->Wasm call_indirect + env.jit_slow_load calls.
      const iters = 10_000;
      const tBench0 = performance.now();
      for (let i = 0; i < iters; i++) {
        st.wasmExports.vm_jit_probe_slot(slot >>> 0, alignedPtr, 0x104);
      }
      const benchMs = performance.now() - tBench0;
      const nsPerCall = benchMs > 0 ? (benchMs * 1e6) / iters : 0;

      self.postMessage({
        type: "jit-self-test-result",
        requestId,
        ok,
        exitCode,
        compileMs,
        instantiateMs,
        benchMs,
        nsPerCall,
        iters,
        x0: x0.toString(),
        x1: x1.toString(),
        x3: `0x${x3.toString(16)}`,
        insnCount: insnCount.toString(),
        tableBase: st.jitTableBase,
        tableCapacity: st.jitTableCapacity,
        tableLength: tableLength(st.wasmTable),
        cpuStatePtr,
      });
    } finally {
      freeJitSlot(slot);
      st.wasmExports.wasm_dealloc(rawBuf, allocBytes);
    }
  } catch (err) {
    self.postMessage({
      type: "jit-self-test-result",
      requestId,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
}
