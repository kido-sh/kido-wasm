/* Host SMC and IC IVAU invalidation draining with exact per-event epoch retirement. */

import { st } from "../state.js";
import { toU64BigInt } from "./protocol.js";
import { broadcastKiritoInvalidate, reapJitFreeSlots, retireJitRecord } from "./slot-pool.js";

function rebuildCompiledOffsets(records) {
  const offsets = new Set();
  for (const rec of records) {
    if (rec.entries?.length > 0) {
      for (const off of rec.entries) offsets.add(off);
    } else if (typeof rec.triggerOff === "number") {
      offsets.add(rec.triggerOff >>> 0);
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

function retirePageRecordsByEpoch(pagePa, pageRec, invEpoch, freedSlots) {
  const surviving = [];
  for (const rec of pageRec.records) {
    if (isRecordRetiredByEpoch(rec, invEpoch)) {
      freedSlots.push(retireJitRecord(rec, invEpoch));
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

export function drainJitInvalidations({ onCancelAll, onCancelPa } = {}) {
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
          retirePageRecordsByEpoch(pagePa, pageRec, invEpoch, freedSlots);
        }
        onCancelAll?.();
        broadcastKiritoInvalidate(0xffffffffffffffffn, freedSlots);
      } else {
        onCancelPa?.(pa);
        const existing = st.jitCompiledPages.get(pa);
        if (existing) {
          const freedSlots = [];
          retirePageRecordsByEpoch(pa, existing, invEpoch, freedSlots);
          if (freedSlots.length > 0) {
            broadcastKiritoInvalidate(pa, freedSlots);
          }
        }
      }
    }
    if (count < maxBatch) break;
  }
  reapJitFreeSlots();
}
