/* Secondary vCPU Web Worker for kido-wasm up-to-16-vCPU SharedArrayBuffer SMP + Kirito JIT. */
import {
  initWasmTls,
  setStackPointer,
  tableGrow,
  tableSet,
  toPtr,
  wrapWasmExports,
} from "./wasm64-abi.js";
import { SabOpfsSyncDiskClient } from "./opfs-sync-disk.js";
import { DOORBELL_CMD_PARK, ResumeDoorbellWorker } from "./snapshot/resume-doorbell.js";

const BATCH_INSNS_INITIAL = 2_000_000;
const BATCH_INSNS_MIN = 250_000;
const BATCH_INSNS_MAX = 32_000_000;
const TARGET_SLICE_MS = 4.0;
const IDLE_WAIT_MS = 500;
const HIDDEN_WAIT_MS = 2_000;
const JIT_MAX_ENTRIES_PER_PAGE = 512;
const CHUNK_TEMPLATE_RE = /^[a-zA-Z0-9._/-]*\{idx\}[a-zA-Z0-9._/-]*$/;

let currentBatchInsns = BATCH_INSNS_INITIAL;

let wasmExports = null;
let rawWasmExports = null;
let wasmIs64 = false;
let wasmMemory = null;
let wasmTable = null;
let jitEnvImports = null;
let jitEntriesPtr = 0;
let jitTableBase = 0;
let jitTableCapacity = 0;
const installedSlots = new Map();
let vcpuId = 0;
let generation = 0;
const workerTimeOriginMs =
  typeof performance.timeOrigin === "number" ? performance.timeOrigin : 0;
let originDeltaMs = 0;
let diskBaseUrl = null;
let chunkPathTemplate = "chunks/{idx}.bin";
let opfsSyncDiskClient = null;
const opfsExtraDiskClients = new Map();
let ramBaseUrl = null;
let ramChunkTemplate = "ram-chunks/{hash}.bin";
let ramCasHashByChunk = new Map();
let stopped = false;
let reportedStopped = false;
let pageHidden = false;
let pendingEarlyKiritoMsgs = [];
let kiritoReady = false;
let resumeDoorbell = null;
let parkedAtDoorbell = false;

const pumpChannel = typeof MessageChannel === "function" ? new MessageChannel() : null;
if (pumpChannel) {
  pumpChannel.port1.onmessage = () => {
    runSlice();
  };
}

function clearInstalledJitSlots() {
  if (wasmTable && installedSlots.size > 0) {
    for (const slotSet of installedSlots.values()) {
      for (const slot of slotSet) {
        try {
          tableSet(wasmTable, slot, null, wasmIs64);
        } catch {
          // Ignore clear errors during teardown or park.
        }
      }
    }
    installedSlots.clear();
  }
}

function cleanupAndReportStopped() {
  stopped = true;
  parkedAtDoorbell = false;
  clearInstalledJitSlots();
  jitEntriesPtr = 0;
  resumeDoorbell = null;
  if (!reportedStopped) {
    reportedStopped = true;
    self.postMessage({ type: "stopped", vcpuId, generation });
  }
  try {
    self.close();
  } catch {
    // Ignore close errors if worker is already terminating.
  }
}

async function enterDoorbellPark() {
  if (parkedAtDoorbell || stopped || !resumeDoorbell) {
    cleanupAndReportStopped();
    return;
  }
  parkedAtDoorbell = true;
  clearInstalledJitSlots();
  pendingEarlyKiritoMsgs = [];
  try {
    const next = await resumeDoorbell.parkAndWaitNextGeneration(() => stopped);
    if (stopped || next.action !== "run") {
      cleanupAndReportStopped();
      return;
    }
    generation = next.generation >>> 0;
    currentBatchInsns = BATCH_INSNS_INITIAL;
    parkedAtDoorbell = false;
    if (wasmExports?.vm_smp_jit_sync_invalidations) {
      wasmExports.vm_smp_jit_sync_invalidations(vcpuId >>> 0, generation >>> 0);
    }
    scheduleNext();
  } catch {
    cleanupAndReportStopped();
  }
}

function safeJoinUrl(baseUrl, relPath) {
  if (typeof relPath !== "string" || relPath.length === 0) {
    throw new Error("Empty relative asset path");
  }
  if (
    relPath.startsWith("/") ||
    relPath.includes("\\") ||
    relPath.includes("?") ||
    relPath.includes("#")
  ) {
    throw new Error(`Invalid relative asset path: ${relPath}`);
  }
  for (const seg of relPath.split("/")) {
    const decoded = decodeURIComponent(seg);
    if (decoded === ".." || decoded === "." || decoded.includes("/") || decoded.includes("\\")) {
      throw new Error(`Path traversal rejected: ${relPath}`);
    }
  }
  const resolved = new URL(relPath, baseUrl);
  if (resolved.origin !== baseUrl.origin || !resolved.pathname.startsWith(baseUrl.pathname)) {
    throw new Error(`Asset path escapes base directory: ${relPath}`);
  }
  return resolved.href;
}

/**
 * Synchronous VirtIO-Blk chunk fetch fallback if a secondary vCPU triggers a disk miss.
 * Copies from non-shared XHR ArrayBuffer into the shared Wasm linear memory (Safari safe).
 */
function hostFetchDiskChunk(rawChunkIdx, rawDstPtr, rawDstCap) {
  try {
    if (!diskBaseUrl || !wasmMemory) return -1;
    const chunkIdx = rawChunkIdx >>> 0;
    const dstPtr = toPtr(rawDstPtr);
    const dstCap = rawDstCap >>> 0;
    const rel = chunkPathTemplate.replace("{idx}", String(chunkIdx));
    const url = safeJoinUrl(diskBaseUrl, rel);
    const xhr = new XMLHttpRequest();
    xhr.open("GET", url, false);
    xhr.responseType = "arraybuffer";
    xhr.send(null);
    if (xhr.status < 200 || xhr.status >= 300 || !xhr.response) {
      return -1;
    }
    const data = new Uint8Array(xhr.response);
    if (data.byteLength > dstCap) {
      return -2;
    }
    new Uint8Array(wasmMemory.buffer, dstPtr, data.byteLength).set(data);
    return data.byteLength;
  } catch {
    return -1;
  }
}

/**
 * Synchronous demand-paged 64 KiB RAM chunk fetch fallback if a secondary vCPU
 * faults a cold chunk before Worker 0's background prefetch completes.
 */
function hostFetchRamChunk(rawChunkIdx, rawDstPtr, rawDstCap) {
  try {
    if (!ramBaseUrl || !wasmMemory) return -1;
    const chunkIdx = rawChunkIdx >>> 0;
    const hashHex = ramCasHashByChunk.get(chunkIdx);
    if (!hashHex) return -1;
    const dstPtr = toPtr(rawDstPtr);
    const dstCap = rawDstCap >>> 0;
    const rel = ramChunkTemplate.replace("{hash}", hashHex);
    const url = safeJoinUrl(ramBaseUrl, rel);
    const xhr = new XMLHttpRequest();
    xhr.open("GET", url, false);
    xhr.responseType = "arraybuffer";
    xhr.send(null);
    if (xhr.status < 200 || xhr.status >= 300 || !xhr.response) {
      return -1;
    }
    const data = new Uint8Array(xhr.response);
    if (data.byteLength > dstCap) {
      return -2;
    }
    new Uint8Array(wasmMemory.buffer, dstPtr, data.byteLength).set(data);
    return data.byteLength;
  } catch {
    return -1;
  }
}

function hostNowMs() {
  const now = performance.now() + originDeltaMs;
  return now > 0 ? now : 0;
}

function scheduleNext() {
  if (stopped) return;
  if (pumpChannel) {
    pumpChannel.port2.postMessage(0);
  } else {
    setTimeout(runSlice, 0);
  }
}

function toU64BigInt(v) {
  if (typeof v === "bigint") return BigInt.asUintN(64, v);
  const n = Number(v);
  return Number.isFinite(n) && n > 0 ? BigInt(Math.trunc(n)) : 0n;
}

async function installKiritoPage(msg) {
  const installSeq = toU64BigInt(msg.installSeq);
  try {
    if (
      stopped ||
      parkedAtDoorbell ||
      !wasmExports ||
      !wasmMemory ||
      !wasmTable ||
      !jitEnvImports ||
      !jitEntriesPtr ||
      (msg.generation >>> 0) !== generation
    ) {
      return;
    }
    if (msg.skipInstall) return;
    const slot = msg.slot >>> 0;
    if (slot < jitTableBase || slot >= jitTableBase + jitTableCapacity) return;

    let inst = null;
    if (msg.module instanceof WebAssembly.Module) {
      // Synchronous instantiation of a pre-compiled Module takes ~15 us in Workers
      // and avoids async interleaving on `jitEntriesPtr`!
      try {
        inst = new WebAssembly.Instance(msg.module, jitEnvImports);
      } catch {
        inst = await WebAssembly.instantiate(msg.module, jitEnvImports);
      }
    } else if (msg.wasmBytes instanceof Uint8Array && msg.wasmBytes.byteLength > 0) {
      const compiled = await WebAssembly.instantiate(msg.wasmBytes, jitEnvImports);
      inst = compiled.instance;
    }
    if (
      stopped ||
      parkedAtDoorbell ||
      !wasmExports ||
      !jitEntriesPtr ||
      (msg.generation >>> 0) !== generation ||
      !inst
    ) {
      return;
    }
    const runFn = inst.exports.run;
    if (typeof runFn !== "function") return;
    const installSmcEpoch = toU64BigInt(msg.installSmcEpoch);

    // Drain any pending cross-core SMC/rebind invalidations FIRST, then verify `msg.pa`
    // is still active and was not invalidated since `installSmcEpoch` BEFORE touching
    // `wasmTable[slot]` so a delayed stale install can never overwrite an active or
    // recycled slot.
    if (wasmExports.vm_smp_jit_sync_invalidations) {
      wasmExports.vm_smp_jit_sync_invalidations(vcpuId >>> 0, generation >>> 0);
    }
    if (
      wasmExports.vm_smp_jit_can_install_page &&
      wasmExports.vm_smp_jit_can_install_page(generation >>> 0, msg.pa, installSmcEpoch) === 0
    ) {
      return;
    }

    // Install into THIS worker's local table FIRST before exposing `slot` to this vCPU's Cpu!
    tableSet(wasmTable, slot, runFn, wasmIs64);
    let slotSet = installedSlots.get(msg.pa);
    if (!slotSet) {
      slotSet = new Set();
      installedSlots.set(msg.pa, slotSet);
    }
    slotSet.add(slot);

    const entries = msg.entries instanceof Uint32Array ? msg.entries : new Uint32Array(msg.entries || []);
    const copyLen = Math.min(entries.length, JIT_MAX_ENTRIES_PER_PAGE);
    if (copyLen > 0) {
      new Uint32Array(wasmMemory.buffer, jitEntriesPtr, copyLen).set(entries.subarray(0, copyLen));
    }
    if (wasmExports.vm_smp_jit_register_vcpu_page) {
      wasmExports.vm_smp_jit_register_vcpu_page(
        vcpuId >>> 0,
        generation >>> 0,
        msg.pa,
        msg.va,
        slot >>> 0,
        copyLen > 0 ? jitEntriesPtr : 0,
        copyLen >>> 0,
        typeof msg.pageHash === "bigint" ? msg.pageHash : 0n,
        installSmcEpoch,
      );
    }
  } catch {
    // Non-fatal: secondary vCPU seamlessly continues in interpreter for this page.
  } finally {
    if (
      installSeq > 0n &&
      (msg.generation >>> 0) === generation &&
      wasmExports?.vm_smp_jit_mark_installed
    ) {
      wasmExports.vm_smp_jit_mark_installed(vcpuId >>> 0, generation >>> 0, installSeq);
    }
  }
}

function invalidateKiritoPage(msg) {
  if (stopped || parkedAtDoorbell || !wasmExports || (msg.generation >>> 0) !== generation) return;
  // Drain local SMC/rebind invalidations immediately (even while this vCPU is parked in WFI
  // or if JIT table growth failed) so `jit_smc_ack_epoch` always advances for Worker 0.
  if (wasmExports.vm_smp_jit_sync_invalidations) {
    wasmExports.vm_smp_jit_sync_invalidations(vcpuId >>> 0, generation >>> 0);
  }
  if (!wasmTable) return;
  const slots = Array.isArray(msg.slots) ? msg.slots : msg.slot > 0 ? [msg.slot >>> 0] : [];
  if (msg.pa === 0xffffffffffffffffn) {
    for (const slot of slots) {
      for (const [paKey, slotSet] of installedSlots) {
        if (slotSet.delete(slot) && slotSet.size === 0) {
          installedSlots.delete(paKey);
        }
      }
    }
    return;
  }
  const slotSet = installedSlots.get(msg.pa);
  if (slotSet) {
    for (const slot of slots) {
      slotSet.delete(slot);
    }
    if (slotSet.size === 0) {
      installedSlots.delete(msg.pa);
    }
  }
}

/** Drop retired modules. Worker 0 only sends slots that no vCPU can still reach. */
function releaseKiritoSlots(msg) {
  if (
    stopped ||
    parkedAtDoorbell ||
    !wasmTable ||
    (msg.generation >>> 0) !== generation ||
    !Array.isArray(msg.slots)
  ) {
    return;
  }
  for (const slot of msg.slots) {
    if (slot >= jitTableBase && slot < jitTableBase + jitTableCapacity) {
      tableSet(wasmTable, slot, null, wasmIs64);
    }
  }
}

function runSlice() {
  if (stopped || parkedAtDoorbell || !wasmExports) return;
  try {
    // Adapt slice budget so secondary Kirito workers stay ~99% inside Wasm JIT (~4 ms/slice)
    // while keeping interpreter cold boot responsive to `kirito-install` / `stop` messages.
    for (let iter = 0; iter < 4; iter++) {
      if (stopped || parkedAtDoorbell) return;
      const budget = currentBatchInsns >>> 0;
      const waitMs = pageHidden ? HIDDEN_WAIT_MS : IDLE_WAIT_MS;
      const t0 = performance.now();
      const rc = wasmExports.vm_smp_worker_step(vcpuId, generation, budget, waitMs);
      const dt = performance.now() - t0;
      if (rc < 0) {
        if (resumeDoorbell && resumeDoorbell.currentCommand() === DOORBELL_CMD_PARK) {
          void enterDoorbellPark();
        } else {
          cleanupAndReportStopped();
        }
        return;
      }
      if (rc === 0) {
        break;
      }
      if (rc >= budget * 0.9) {
        const effDt = Math.max(dt, 0.02);
        const insnsPerMs = rc / effDt;
        const cap = insnsPerMs >= 500_000 ? BATCH_INSNS_MAX : 1_000_000;
        const ideal = Math.round((budget * TARGET_SLICE_MS) / effDt);
        const smoothed =
          dt < 0.25
            ? Math.max(currentBatchInsns * 2, Math.round(currentBatchInsns * 0.5 + ideal * 0.5))
            : Math.round(currentBatchInsns * 0.7 + ideal * 0.3);
        currentBatchInsns = Math.max(BATCH_INSNS_MIN, Math.min(cap, smoothed));
      } else {
        // Yielded early (e.g. pending Kirito module install, pause, or WFI); return to event loop immediately.
        break;
      }
      if (dt >= TARGET_SLICE_MS * 2) {
        break;
      }
    }
    scheduleNext();
  } catch (err) {
    stopped = true;
    reportedStopped = true;
    self.postMessage({
      type: "error",
      vcpuId,
      generation,
      message: err instanceof Error ? err.message : String(err),
    });
  }
}

function handleKiritoMessage(msg) {
  if (msg.type === "kirito-install") return installKiritoPage(msg);
  if (msg.type === "kirito-invalidate") return invalidateKiritoPage(msg);
  return releaseKiritoSlots(msg);
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg || typeof msg.type !== "string") return;

  if (msg.type === "stop") {
    cleanupAndReportStopped();
    return;
  }

  if (msg.type === "visibility") {
    pageHidden = Boolean(msg.hidden);
    return;
  }

  if (
    msg.type === "kirito-install" ||
    msg.type === "kirito-invalidate" ||
    msg.type === "kirito-release"
  ) {
    if (kiritoReady) {
      void handleKiritoMessage(msg);
    } else {
      pendingEarlyKiritoMsgs.push(msg);
    }
    return;
  }

  if (msg.type === "init") {
    stopped = false;
    reportedStopped = false;
    pageHidden = Boolean(msg.hidden);
    pendingEarlyKiritoMsgs = [];
    kiritoReady = false;
    vcpuId = msg.vcpuId >>> 0;
    generation = msg.generation >>> 0;
    parkedAtDoorbell = false;
    resumeDoorbell =
      msg.resumeDoorbellSab instanceof SharedArrayBuffer
        ? new ResumeDoorbellWorker(msg.resumeDoorbellSab, vcpuId)
        : null;
    originDeltaMs = workerTimeOriginMs - Number(msg.originMs || 0);
    currentBatchInsns = BATCH_INSNS_INITIAL;
    wasmMemory = msg.memory;
    installedSlots.clear();
    diskBaseUrl = msg.diskBaseUrl ? new URL(msg.diskBaseUrl) : null;
    if (typeof msg.chunkPathTemplate === "string" && CHUNK_TEMPLATE_RE.test(msg.chunkPathTemplate)) {
      chunkPathTemplate = msg.chunkPathTemplate;
    }
    ramBaseUrl = msg.ramBaseUrl ? new URL(msg.ramBaseUrl) : diskBaseUrl;
    if (
      typeof msg.ramChunkTemplate === "string" &&
      /^[a-zA-Z0-9._/-]*\{hash\}[a-zA-Z0-9._/-]*$/.test(msg.ramChunkTemplate)
    ) {
      ramChunkTemplate = msg.ramChunkTemplate;
    }
    ramCasHashByChunk = new Map();
    if (Array.isArray(msg.ramCasPairs)) {
      for (let i = 0; i < msg.ramCasPairs.length; i += 2) {
        ramCasHashByChunk.set(msg.ramCasPairs[i] >>> 0, msg.ramCasPairs[i + 1]);
      }
    }
    opfsSyncDiskClient =
      msg.opfsDiskSab instanceof SharedArrayBuffer
        ? new SabOpfsSyncDiskClient(msg.opfsDiskSab)
        : null;
    opfsExtraDiskClients.clear();
    if (Array.isArray(msg.opfsExtraDiskSabs)) {
      for (const entry of msg.opfsExtraDiskSabs) {
        if (entry && entry.sab instanceof SharedArrayBuffer) {
          opfsExtraDiskClients.set(entry.diskId >>> 0, new SabOpfsSyncDiskClient(entry.sab));
        }
      }
    }

    try {
      const imports = {
        env: {
          memory: wasmMemory,
          host_fetch_disk_chunk: hostFetchDiskChunk,
          host_fetch_ram_chunk: hostFetchRamChunk,
          host_sync_disk_read: (off, dstPtr, len) => {
            if (!opfsSyncDiskClient || !wasmMemory) return -1;
            try {
              return opfsSyncDiskClient.readIntoWasm(off, wasmMemory.buffer, dstPtr, len);
            } catch {
              return -9;
            }
          },
          host_sync_disk_write: (off, srcPtr, len) => {
            if (!opfsSyncDiskClient || !wasmMemory) return -1;
            try {
              return opfsSyncDiskClient.writeFromWasm(off, wasmMemory.buffer, srcPtr, len);
            } catch {
              return -9;
            }
          },
          host_sync_disk_flush: () => {
            if (!opfsSyncDiskClient) return -1;
            try {
              return opfsSyncDiskClient.flush();
            } catch {
              return -9;
            }
          },
          host_extra_disk_read: (diskId, off, dstPtr, len) => {
            const c = opfsExtraDiskClients.get(diskId >>> 0);
            if (!c || !wasmMemory) return -1;
            try {
              return c.readIntoWasm(off, wasmMemory.buffer, dstPtr, len);
            } catch {
              return -9;
            }
          },
          host_extra_disk_write: (diskId, off, srcPtr, len) => {
            const c = opfsExtraDiskClients.get(diskId >>> 0);
            if (!c || !wasmMemory) return -1;
            try {
              return c.writeFromWasm(off, wasmMemory.buffer, srcPtr, len);
            } catch {
              return -9;
            }
          },
          host_extra_disk_flush: (diskId) => {
            const c = opfsExtraDiskClients.get(diskId >>> 0);
            if (!c) return -1;
            try {
              return c.flush();
            } catch {
              return -9;
            }
          },
          host_now_ms: hostNowMs,
        },
      };
      const instance = await WebAssembly.instantiate(msg.wasmModule, imports);
      if (stopped) {
        cleanupAndReportStopped();
        return;
      }
      rawWasmExports = instance.exports;
      wasmIs64 = Boolean(
        msg.wasm64 ||
          (typeof rawWasmExports.vm_is_wasm64_build === "function" &&
            rawWasmExports.vm_is_wasm64_build() === 1),
      );
      wasmExports = wrapWasmExports(rawWasmExports, wasmIs64);

      // Isolate this Worker's shadow stack and TLS block inside shared linear memory
      // BEFORE calling any Rust export.
      if (msg.stackTop) {
        setStackPointer(rawWasmExports, msg.stackTop, wasmIs64);
      }
      if (msg.tlsPtr) {
        initWasmTls(rawWasmExports, msg.tlsPtr, wasmIs64);
      }

      // Grow this Worker's local `__indirect_function_table` to mirror Worker 0's Kirito pool!
      wasmTable =
        rawWasmExports.__indirect_function_table instanceof WebAssembly.Table
          ? rawWasmExports.__indirect_function_table
          : null;
      const reqCap = msg.jitTableCapacity >>> 0;
      const reqBase = msg.jitTableBase >>> 0;
      const preallocJitEntriesPtr = toPtr(msg.jitEntriesPtr);
      if (wasmTable && reqCap > 0 && reqBase > 0 && preallocJitEntriesPtr > 0) {
        try {
          const localBase = tableGrow(wasmTable, reqCap, wasmIs64);
          if (localBase === reqBase) {
            jitTableBase = localBase;
            jitTableCapacity = reqCap;
            jitEntriesPtr = preallocJitEntriesPtr;
            jitEnvImports = {
              env: {
                memory: wasmMemory,
                jit_table: wasmTable,
                jit_slow_load: rawWasmExports.jit_slow_load,
                jit_slow_store: rawWasmExports.jit_slow_store,
                jit_slow_load_v128: rawWasmExports.jit_slow_load_v128,
                jit_slow_store_v128: rawWasmExports.jit_slow_store_v128,
                jit_interp_one: rawWasmExports.jit_interp_one,
                jit_dc_zva: rawWasmExports.jit_dc_zva,
                jit_tlb_refill: rawWasmExports.jit_tlb_refill || (() => (wasmIs64 ? 0n : 0)),
              },
            };
          }
        } catch {
          jitTableBase = 0;
          jitTableCapacity = 0;
          jitEntriesPtr = 0;
          jitEnvImports = null;
        }
      }

      if (wasmExports.vm_smp_jit_sync_invalidations) {
        wasmExports.vm_smp_jit_sync_invalidations(vcpuId >>> 0, generation >>> 0);
      }
      // Messages arriving while an install is awaited must join the queue: a queued release
      // overtaken by a newer install would clear the slot that install just reused.
      while (pendingEarlyKiritoMsgs.length > 0 && !stopped) {
        await handleKiritoMessage(pendingEarlyKiritoMsgs.shift());
      }
      kiritoReady = true;

      self.postMessage({ type: "ready", vcpuId, generation });
      scheduleNext();
    } catch (err) {
      stopped = true;
      reportedStopped = true;
      self.postMessage({
        type: "error",
        vcpuId,
        generation,
        message: err instanceof Error ? err.message : String(err),
      });
      try {
        self.close();
      } catch {
        // Ignore close errors.
      }
    }
  }
};
