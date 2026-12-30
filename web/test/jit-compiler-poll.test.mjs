import test from "node:test";
import assert from "node:assert/strict";

import { allocJitSlot, drainJitInvalidations, freeJitSlot, pollJitRuntime } from "../src/worker/jit-compiler.js";
import { st } from "../src/worker/state.js";

test("pollJitRuntime refreshes cached DataView when non-shared Wasm memory grows mid-loop", () => {
  const saved = {
    jitEnabledByConfig: st.jitEnabledByConfig,
    wasmExports: st.wasmExports,
    wasmMemory: st.wasmMemory,
    wasmTable: st.wasmTable,
    jitEnvImports: st.jitEnvImports,
    jitTableCapacity: st.jitTableCapacity,
    jitPollPtr: st.jitPollPtr,
    jitEntriesPtr: st.jitEntriesPtr,
    jitInvPtr: st.jitInvPtr,
    _jitPollDv: st._jitPollDv,
    _jitInvView: st._jitInvView,
    running: st.running,
    wasmIsSmp: st.wasmIsSmp,
    activeVcpus: st.activeVcpus,
    jitCompiledPages: new Map(st.jitCompiledPages),
    jitInFlightPages: new Set(st.jitInFlightPages),
    jitInFlightOffsets: new Set(st.jitInFlightOffsets),
  };

  const mem = new WebAssembly.Memory({ initial: 2, maximum: 8 });
  let reqIdx = 0;
  const requests = [
    { pa: 0x40001000n, va: 0x40001000n, ramPtr: 4096, len: 4096 },
    { pa: 0x40002000n, va: 0x40002000n, ramPtr: 8192, len: 4096 },
  ];
  let compiledCalls = 0;

  try {
    st.jitEnabledByConfig = true;
    st.running = true;
    st.wasmIsSmp = false;
    st.activeVcpus = 1;
    st.wasmMemory = mem;
    st.wasmTable = new WebAssembly.Table({ initial: 8, element: "anyfunc" });
    st.jitEnvImports = { env: { memory: mem } };
    st.jitTableCapacity = 8;
    st.jitPollPtr = 256;
    st.jitEntriesPtr = 512;
    st.jitInvPtr = 0;
    st._jitPollDv = null;
    st._jitInvView = null;
    st.jitCompiledPages.clear();
    st.jitInFlightPages.clear();
    st.jitInFlightOffsets.clear();

    st.wasmExports = {
      vm_jit_poll_compile_request(paPtr, vaPtr, ramPtrOut, lenOut) {
        if (reqIdx >= requests.length) return 0;
        const r = requests[reqIdx++];
        const dv = new DataView(mem.buffer);
        dv.setBigUint64(paPtr, r.pa, true);
        dv.setBigUint64(vaPtr, r.va, true);
        dv.setUint32(ramPtrOut, r.ramPtr, true);
        dv.setUint32(lenOut, r.len, true);
        return 1;
      },
      vm_kirito_compile_page() {
        compiledCalls++;
        // Grow non-shared memory synchronously on first compile, detaching the old ArrayBuffer!
        if (compiledCalls === 1) {
          mem.grow(1);
        }
        return 0;
      },
    };

    assert.doesNotThrow(() => pollJitRuntime(false));
    assert.equal(compiledCalls, 2);
    assert.equal(st._jitPollDv.buffer, mem.buffer);
  } finally {
    st.jitEnabledByConfig = saved.jitEnabledByConfig;
    st.wasmExports = saved.wasmExports;
    st.wasmMemory = saved.wasmMemory;
    st.wasmTable = saved.wasmTable;
    st.jitEnvImports = saved.jitEnvImports;
    st.jitTableCapacity = saved.jitTableCapacity;
    st.jitPollPtr = saved.jitPollPtr;
    st.jitEntriesPtr = saved.jitEntriesPtr;
    st.jitInvPtr = saved.jitInvPtr;
    st._jitPollDv = saved._jitPollDv;
    st._jitInvView = saved._jitInvView;
    st.running = saved.running;
    st.wasmIsSmp = saved.wasmIsSmp;
    st.activeVcpus = saved.activeVcpus;
    st.jitCompiledPages.clear();
    for (const [k, v] of saved.jitCompiledPages) st.jitCompiledPages.set(k, v);
    st.jitInFlightPages.clear();
    for (const v of saved.jitInFlightPages) st.jitInFlightPages.add(v);
    st.jitInFlightOffsets.clear();
    for (const v of saved.jitInFlightOffsets) st.jitInFlightOffsets.add(v);
  }
});

test("SMP JIT slot recycling holds quarantined slots until all vCPUs sync SMC epoch and install seq", () => {
  const saved = {
    wasmTable: st.wasmTable,
    wasmExports: st.wasmExports,
    wasmIsSmp: st.wasmIsSmp,
    wasmIs64: st.wasmIs64,
    activeVcpus: st.activeVcpus,
    jitTableBase: st.jitTableBase,
    jitTableCapacity: st.jitTableCapacity,
    jitNextAllocSlot: st.jitNextAllocSlot,
    jitImmediateFreeSlots: st.jitImmediateFreeSlots.slice(),
    jitFreeSlots: st.jitFreeSlots.slice(),
    jitFreeSlotsHead: st.jitFreeSlotsHead,
  };

  let synced = false;
  let wakeCalls = 0;
  let lastQuery = null;

  try {
    st.wasmTable = new WebAssembly.Table({ initial: 16, element: "anyfunc" });
    st.wasmIsSmp = true;
    st.wasmIs64 = false;
    st.activeVcpus = 8;
    st.jitTableBase = 10;
    st.jitTableCapacity = 2;
    st.jitNextAllocSlot = 12; // Pool exhausted; must recycle from quarantine.
    st.jitImmediateFreeSlots.length = 0;
    st.jitFreeSlots.length = 0;
    st.jitFreeSlotsHead = 0;
    st.wasmExports = {
      vm_smp_jit_all_vcpus_synced_smc_epoch(minSmcEpoch, minInstallSeq) {
        lastQuery = { minSmcEpoch, minInstallSeq };
        return synced ? 1 : 0;
      },
      vm_smp_wake_all() {
        wakeCalls++;
      },
    };

    // Quarantined slot 10 waits until every vCPU acknowledges 64-bit epoch past 2^32 and seq.
    const bigEpoch = 0x1_0000_0001n;
    const bigSeq = 0x1_0000_0005n;
    freeJitSlot(10, bigEpoch, bigSeq);
    assert.equal(allocJitSlot(), 0);
    assert.deepEqual(lastQuery, { minSmcEpoch: bigEpoch, minInstallSeq: bigSeq });
    assert.equal(wakeCalls, 1);

    // An unregistered/aborted slot (0n, 0n) jumps ahead of quarantine and recycles immediately.
    freeJitSlot(11, 0n, 0n);
    assert.equal(allocJitSlot(), 11);

    // Quarantined slot 10 remains blocked until SMP sync completes.
    assert.equal(allocJitSlot(), 0);
    synced = true;
    assert.equal(allocJitSlot(), 10);
    assert.equal(allocJitSlot(), 0);
  } finally {
    st.wasmTable = saved.wasmTable;
    st.wasmExports = saved.wasmExports;
    st.wasmIsSmp = saved.wasmIsSmp;
    st.wasmIs64 = saved.wasmIs64;
    st.activeVcpus = saved.activeVcpus;
    st.jitTableBase = saved.jitTableBase;
    st.jitTableCapacity = saved.jitTableCapacity;
    st.jitNextAllocSlot = saved.jitNextAllocSlot;
    st.jitImmediateFreeSlots.length = 0;
    st.jitImmediateFreeSlots.push(...saved.jitImmediateFreeSlots);
    st.jitFreeSlots.length = 0;
    st.jitFreeSlots.push(...saved.jitFreeSlots);
    st.jitFreeSlotsHead = saved.jitFreeSlotsHead;
  }
});

test("drainJitInvalidations uses exact per-event epoch without retiring fresher slots", () => {
  const saved = {
    jitEnabledByConfig: st.jitEnabledByConfig,
    wasmExports: st.wasmExports,
    wasmMemory: st.wasmMemory,
    wasmTable: st.wasmTable,
    wasmIsSmp: st.wasmIsSmp,
    activeVcpus: st.activeVcpus,
    jitTableBase: st.jitTableBase,
    jitTableCapacity: st.jitTableCapacity,
    jitInvPtr: st.jitInvPtr,
    _jitInvView: st._jitInvView,
    jitImmediateFreeSlots: st.jitImmediateFreeSlots.slice(),
    jitFreeSlots: st.jitFreeSlots.slice(),
    jitFreeSlotsHead: st.jitFreeSlotsHead,
    jitCompiledPages: new Map(st.jitCompiledPages),
    secondaryWorkers: st.secondaryWorkers.slice(),
  };

  const mem = new WebAssembly.Memory({ initial: 1 });
  let polled = false;
  const paOld = 0x40001000n;
  const paFresh = 0x40002000n;

  try {
    st.jitEnabledByConfig = true;
    st.wasmIsSmp = true;
    st.activeVcpus = 4;
    st.wasmMemory = mem;
    st.wasmTable = new WebAssembly.Table({ initial: 32, element: "anyfunc" });
    st.jitTableBase = 10;
    st.jitTableCapacity = 20;
    st.jitInvPtr = 64;
    st._jitInvView = null;
    st.jitImmediateFreeSlots.length = 0;
    st.jitFreeSlots.length = 0;
    st.jitFreeSlotsHead = 0;
    st.secondaryWorkers.length = 0;
    st.jitCompiledPages.clear();

    // paOld has an old record from epoch 49 (before flush-all at epoch 50) AND a fresh record at epoch 50.
    // paFresh only has a fresh record compiled at epoch 50 (even after 2000+ unrelated events!).
    st.jitCompiledPages.set(paOld, {
      va: paOld,
      compiledOffsets: new Set([0, 0x40]),
      records: [
        {
          pa: paOld,
          va: paOld,
          slot: 12,
          triggerOff: 0,
          entries: new Uint32Array([0]),
          installSmcEpoch: 49n,
          installSeq: 70n,
        },
        {
          pa: paOld,
          va: paOld,
          slot: 13,
          triggerOff: 0x40,
          entries: new Uint32Array([0x40]),
          installSmcEpoch: 50n,
          installSeq: 75n,
        },
      ],
    });
    st.jitCompiledPages.set(paFresh, {
      va: paFresh,
      compiledOffsets: new Set([0]),
      records: [
        {
          pa: paFresh,
          va: paFresh,
          slot: 14,
          triggerOff: 0,
          entries: new Uint32Array([0]),
          installSmcEpoch: 50n,
          installSeq: 76n,
        },
      ],
    });

    st.wasmExports = {
      vm_jit_poll_invalidations_with_epochs(outPairsPtr) {
        if (polled) return 0;
        polled = true;
        const view = new BigUint64Array(mem.buffer, outPairsPtr, 2);
        view[0] = 0xffffffffffffffffn;
        view[1] = 50n;
        return 1;
      },
    };

    drainJitInvalidations();

    // Only slot 12 (epoch 49 < 50) may be freed against exact (50n, 70n); live slots 13 and 14 stay intact!
    assert.deepEqual(st.jitFreeSlots, [{ slot: 12, minSmcEpoch: 50n, minInstallSeq: 70n }]);
    assert.equal(st.jitCompiledPages.get(paOld).records.length, 1);
    assert.equal(st.jitCompiledPages.get(paOld).records[0].slot, 13);
    assert.deepEqual([...st.jitCompiledPages.get(paOld).compiledOffsets], [0x40]);
    assert.equal(st.jitCompiledPages.get(paFresh).records[0].slot, 14);
  } finally {
    st.jitEnabledByConfig = saved.jitEnabledByConfig;
    st.wasmExports = saved.wasmExports;
    st.wasmMemory = saved.wasmMemory;
    st.wasmTable = saved.wasmTable;
    st.wasmIsSmp = saved.wasmIsSmp;
    st.activeVcpus = saved.activeVcpus;
    st.jitTableBase = saved.jitTableBase;
    st.jitTableCapacity = saved.jitTableCapacity;
    st.jitInvPtr = saved.jitInvPtr;
    st._jitInvView = saved._jitInvView;
    st.jitImmediateFreeSlots.length = 0;
    st.jitImmediateFreeSlots.push(...saved.jitImmediateFreeSlots);
    st.jitFreeSlots.length = 0;
    st.jitFreeSlots.push(...saved.jitFreeSlots);
    st.jitFreeSlotsHead = saved.jitFreeSlotsHead;
    st.jitCompiledPages.clear();
    for (const [k, v] of saved.jitCompiledPages) st.jitCompiledPages.set(k, v);
    st.secondaryWorkers.length = 0;
    st.secondaryWorkers.push(...saved.secondaryWorkers);
  }
});
