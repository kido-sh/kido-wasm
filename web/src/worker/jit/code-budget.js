/* Committed Wasm code-space accounting, reservation ceiling, and hysteresis eviction. */

import {
  JIT_CODE_HARD_BYTES,
  JIT_CODE_HIGH_BYTES,
  JIT_CODE_LOW_BYTES,
  JIT_EVICTED_PAS_MAX,
  JIT_EVICT_MAX_PENDING_SLOTS,
  JIT_EVICT_MAX_PER_POLL,
  JIT_MODULE_BASE_CODE_BYTES,
  JIT_MODULE_WASM_CODE_MULT,
  st,
} from "../state.js";
import { toU64BigInt } from "./protocol.js";

const KIRITO_MAX_WASM_BYTES = 256 * 1024;

export function estimateModuleCodeBytes(wasmLen) {
  return Math.round(JIT_MODULE_BASE_CODE_BYTES + JIT_MODULE_WASM_CODE_MULT * wasmLen);
}

/** Worst-case single-module reservation used before emitted Wasm byte length is known. */
export const JIT_CONSERVATIVE_RESERVE_BYTES = estimateModuleCodeBytes(KIRITO_MAX_WASM_BYTES);

export function resetJitCodeAccounting() {
  st.jitLiveModules = 0;
  st.jitCodeBytes = 0;
  st.jitReservedBytes = 0;
  st.jitReservations?.clear();
  st.jitQuarantinedBytes = 0;
  st.jitEvicting = false;
  st.jitEvictions = 0;
  st.jitRecompiles = 0;
  st.jitEvictedPas.clear();
}

export function chargeCodeBytes(codeBytes) {
  if (codeBytes <= 0) return;
  st.jitLiveModules++;
  st.jitCodeBytes += codeBytes;
}

export function releaseCodeBytes(codeBytes) {
  if (codeBytes <= 0) return;
  st.jitLiveModules--;
  st.jitCodeBytes -= codeBytes;
}

export function canFitCodeBytes(bytes, jobId = 0) {
  const ownReserved = jobId > 0 ? st.jitReservations?.get(jobId) || 0 : 0;
  const otherReserved = Math.max(0, st.jitReservedBytes - ownReserved);
  return st.jitCodeBytes + otherReserved + Math.max(0, bytes) <= JIT_CODE_HARD_BYTES;
}

export function isHardCodeBudgetReached(extraBytes = 0) {
  if (extraBytes > 0) {
    return !canFitCodeBytes(extraBytes, 0);
  }
  return st.jitCodeBytes + st.jitReservedBytes >= JIT_CODE_HARD_BYTES;
}

export function reserveCodeBytes(jobId, bytes) {
  if (!Number.isSafeInteger(jobId) || jobId <= 0 || bytes <= 0 || !canFitCodeBytes(bytes, jobId)) {
    return 0;
  }
  const prev = st.jitReservations.get(jobId) || 0;
  st.jitReservations.set(jobId, bytes);
  st.jitReservedBytes = Math.max(0, st.jitReservedBytes - prev) + bytes;
  return bytes;
}

export function adjustReservedCodeBytes(jobId, newBytes) {
  if (!Number.isSafeInteger(jobId) || jobId <= 0 || newBytes <= 0 || !canFitCodeBytes(newBytes, jobId)) {
    return -1;
  }
  const prev = st.jitReservations.get(jobId) || 0;
  st.jitReservations.set(jobId, newBytes);
  st.jitReservedBytes = Math.max(0, st.jitReservedBytes - prev) + newBytes;
  return newBytes;
}

export function releaseReservedCodeBytes(jobId) {
  if (!Number.isSafeInteger(jobId) || jobId <= 0) return;
  const prev = st.jitReservations.get(jobId);
  if (prev === undefined) return;
  st.jitReservations.delete(jobId);
  st.jitReservedBytes = Math.max(0, st.jitReservedBytes - prev);
}

export function clearReservedCodeBytes() {
  st.jitReservations.clear();
  st.jitReservedBytes = 0;
}

export function recordEvictedPa(pa) {
  if (st.jitEvictedPas.size >= JIT_EVICTED_PAS_MAX) {
    st.jitEvictedPas.delete(st.jitEvictedPas.values().next().value);
  }
  st.jitEvictedPas.add(pa);
}

export function consumeEvictedPa(pa) {
  const wasEvicted = st.jitEvictedPas.delete(pa);
  if (wasEvicted) {
    st.jitRecompiles++;
  }
  return wasEvicted;
}

/**
 * Keep committed wasm code under V8's process-wide limit by evicting the oldest compiled pages.
 * Evicted code stays charged to `jitCodeBytes` until its slots are reaped, so already
 * quarantined bytes are discounted to avoid evicting more while they drain.
 */
export function evictColdJitPagesIfOverBudget(deps = {}) {
  const { retireRecord, broadcastInvalidate, onPageEvicted } = deps;
  const overLowWater = () => st.jitCodeBytes - st.jitQuarantinedBytes > JIT_CODE_LOW_BYTES;
  if (st.jitCodeBytes > JIT_CODE_HIGH_BYTES) {
    st.jitEvicting = true;
  } else if (!overLowWater()) {
    st.jitEvicting = false;
  }
  const evictPage = st.wasmExports?.vm_smp_jit_evict_page;
  if (!evictPage || !st.wasmIsSmp || st.activeVcpus <= 1 || !st.jitEvicting) {
    return;
  }
  const pendingSlots = st.jitFreeSlots.length - st.jitFreeSlotsHead;
  if (pendingSlots <= JIT_EVICT_MAX_PENDING_SLOTS) {
    let toScan = st.jitCompiledPages.size;
    let evicted = 0;
    for (const [pa, pageRec] of st.jitCompiledPages) {
      if (toScan-- <= 0 || evicted >= JIT_EVICT_MAX_PER_POLL || !overLowWater()) break;
      if (pageRec.secondChance) {
        pageRec.secondChance = false;
        st.jitCompiledPages.delete(pa);
        st.jitCompiledPages.set(pa, pageRec);
        continue;
      }
      const evictEpoch = toU64BigInt(evictPage(pa));
      if (evictEpoch === 0n) {
        // A vCPU is too far behind; the empty invalidation makes parked workers catch up.
        broadcastInvalidate?.(pa, [], false);
        break;
      }
      const slots = pageRec.records.map((rec) => retireRecord(rec, evictEpoch));
      st.jitCompiledPages.delete(pa);
      onPageEvicted?.(pa);
      broadcastInvalidate?.(pa, slots, false);
      recordEvictedPa(pa);
      st.jitEvictions++;
      evicted++;
    }
  }
  st.wasmExports.vm_smp_wake_all?.();
}
