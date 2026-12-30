import test from "node:test";
import assert from "node:assert/strict";

import {
  allocJitSlot,
  drainJitInvalidations,
  evictColdJitPagesIfOverBudget,
  freeJitSlot,
  pollJitRuntime,
  reapJitFreeSlots,
} from "../src/worker/jit-compiler.js";
import {
  JIT_CODE_HARD_BYTES,
  JIT_CODE_HIGH_BYTES,
  JIT_CODE_LOW_BYTES,
  JIT_EVICT_MAX_PER_POLL,
  JIT_MAX_COMPILES_PER_SLICE,
  st,
} from "../src/worker/state.js";

const MIB = 1024 * 1024;
// (module (func (export "run")))
const RUN_MODULE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 4, 1, 96, 0, 0, 3, 2, 1, 0, 7, 7, 1, 3, 114, 117, 110, 0, 0, 10,
  4, 1, 2, 0, 11,
]);
const runFn = new WebAssembly.Instance(new WebAssembly.Module(RUN_MODULE)).exports.run;

function fakeWorkers(n) {
  return Array.from({ length: n }, () => {
    const messages = [];
    return { messages, worker: { postMessage: (m) => messages.push(m) } };
  });
}

/** Run `fn` against an 8-vCPU JIT pool with table slots 10..73, then restore `st`. */
async function withSmpJit(overrides, fn) {
  const fields = {
    jitEnabledByConfig: true,
    running: true,
    wasmIsSmp: true,
    wasmIs64: false,
    uefiMode: false,
    activeVcpus: 8,
    wasmTable: new WebAssembly.Table({ initial: 74, element: "anyfunc" }),
    wasmMemory: new WebAssembly.Memory({ initial: 1, maximum: 4 }),
    wasmExports: {},
    jitEnvImports: { env: {} },
    jitTableBase: 10,
    jitTableCapacity: 64,
    jitNextAllocSlot: 10,
    jitImmediateFreeSlots: [],
    jitFreeSlots: [],
    jitFreeSlotsHead: 0,
    jitPollPtr: 256,
    jitEntriesPtr: 512,
    jitInvPtr: 0,
    _jitPollDv: null,
    jitCompiledPages: new Map(),
    jitInFlightPages: new Map(),
    jitInFlightPas: new Map(),
    jitInFlightOffsets: new Map(),
    jitDeferredOffsets: new Map(),
    jitEvictedPas: new Set(),
    jitLiveModules: 0,
    jitCodeBytes: 0,
    jitReservedBytes: 0,
    jitReservations: new Map(),
    jitQuarantinedBytes: 0,
    jitEvicting: false,
    jitEvictions: 0,
    jitRecompiles: 0,
    secondaryWorkers: [],
    ...overrides,
  };
  const saved = Object.fromEntries(Object.keys(fields).map((k) => [k, st[k]]));
  Object.assign(st, fields);
  try {
    await fn();
  } finally {
    Object.assign(st, saved);
  }
}

function addPage(pa, slot, codeBytes, secondChance = false) {
  st.wasmTable.set(slot, runFn);
  st.jitLiveModules++;
  st.jitCodeBytes += codeBytes;
  st.jitCompiledPages.set(pa, {
    va: pa,
    compiledOffsets: new Set([0]),
    records: [{ slot, codeBytes, installSmcEpoch: 1n, installSeq: BigInt(slot) }],
    secondChance,
  });
}

/** Compiler exports serving `requests` ([pa, va] pairs) and emitting `entriesFor(offsets)`. */
function compilerExports(requests, entriesFor, onCompile = () => {}) {
  const calls = [];
  let entries = [];
  return {
    calls,
    vm_jit_poll_compile_request(paPtr, vaPtr, ramPtrOut, lenOut) {
      const req = requests.shift();
      if (!req) return 0;
      const dv = new DataView(st.wasmMemory.buffer);
      dv.setBigUint64(paPtr, req[0], true);
      dv.setBigUint64(vaPtr, req[1], true);
      dv.setUint32(ramPtrOut, 4096, true);
      dv.setUint32(lenOut, 4096, true);
      return 1;
    },
    vm_kirito_compile_page(pa, va, ptr, len) {
      const offsets = [...new Uint32Array(st.wasmMemory.buffer, ptr, len)];
      calls.push({ pa, va, offsets });
      onCompile(calls.length);
      entries = entriesFor(offsets);
      new Uint8Array(st.wasmMemory.buffer).set(RUN_MODULE, 8192);
      new Uint32Array(st.wasmMemory.buffer, 12288, entries.length).set(entries);
      return RUN_MODULE.length;
    },
    vm_kirito_out_ptr: () => 8192,
    vm_kirito_entries_ptr: () => 12288,
    vm_kirito_entries_len: () => entries.length,
    vm_jit_register_compiled_page_entries: () => 0,
    vm_smp_jit_last_register_smc_epoch: () => 1n,
  };
}

async function compilesSettled() {
  while (st.jitInFlightPages.size > 0) await new Promise((r) => setImmediate(r));
}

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
    jitInFlightPages: new Map(st.jitInFlightPages),
    jitInFlightPas: new Map(st.jitInFlightPas),
    jitInFlightOffsets: new Map(st.jitInFlightOffsets),
    jitReservedBytes: st.jitReservedBytes,
    jitReservations: new Map(st.jitReservations),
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
    st.jitInFlightPas.clear();
    st.jitInFlightOffsets.clear();
    st.jitReservedBytes = 0;
    st.jitReservations.clear();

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
    for (const [k, v] of saved.jitInFlightPages) st.jitInFlightPages.set(k, v);
    st.jitInFlightPas.clear();
    for (const [k, v] of saved.jitInFlightPas) st.jitInFlightPas.set(k, v);
    st.jitInFlightOffsets.clear();
    for (const [k, v] of saved.jitInFlightOffsets) st.jitInFlightOffsets.set(k, v);
    st.jitReservedBytes = saved.jitReservedBytes;
    st.jitReservations.clear();
    for (const [k, v] of saved.jitReservations) st.jitReservations.set(k, v);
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

test("reaping quiescent slots clears them in every worker and recycles them before fresh slots", async () => {
  let synced = false;
  const workers = fakeWorkers(2);
  await withSmpJit(
    {
      secondaryWorkers: workers,
      jitNextAllocSlot: 20,
      wasmExports: {
        vm_smp_generation: () => 7,
        vm_smp_jit_all_vcpus_synced_smc_epoch: () => (synced ? 1 : 0),
      },
    },
    () => {
      for (const slot of [11, 12]) st.wasmTable.set(slot, runFn);
      st.jitLiveModules = 3;
      st.jitCodeBytes = 600;
      freeJitSlot(11, 5n, 1n, 100);
      freeJitSlot(12, 6n, 2n, 200);

      reapJitFreeSlots();
      assert.equal(st.wasmTable.get(11), runFn, "slot stays callable while a vCPU lags");
      assert.equal(st.jitCodeBytes, 600);

      synced = true;
      reapJitFreeSlots();
      assert.equal(st.wasmTable.get(11), null);
      assert.equal(st.wasmTable.get(12), null);
      assert.equal(st.jitLiveModules, 1);
      assert.equal(st.jitCodeBytes, 300);
      assert.equal(st.jitQuarantinedBytes, 0);
      for (const w of workers) {
        assert.deepEqual(w.messages, [{ type: "kirito-release", generation: 7, slots: [11, 12] }]);
      }
      assert.deepEqual([allocJitSlot(), allocJitSlot(), allocJitSlot()], [12, 11, 20]);
    },
  );
});

test("eviction retires the oldest pages down to the low-water mark and honours second chances", async () => {
  const evictedPas = [];
  let epoch = 100n;
  let wakes = 0;
  const workers = fakeWorkers(1);
  await withSmpJit(
    {
      secondaryWorkers: workers,
      wasmExports: {
        vm_smp_jit_evict_page(pa) {
          evictedPas.push(pa);
          return ++epoch;
        },
        vm_smp_jit_all_vcpus_synced_smc_epoch: () => 0,
        vm_smp_wake_all: () => wakes++,
      },
    },
    () => {
      const excess = JIT_CODE_HIGH_BYTES - JIT_CODE_LOW_BYTES;
      addPage(0x1000n, 10, 64 * MIB, true);
      addPage(0x2000n, 11, 64 * MIB);
      addPage(0x3000n, 12, excess);
      addPage(0x4000n, 13, JIT_CODE_HIGH_BYTES - st.jitCodeBytes);
      evictColdJitPagesIfOverBudget();
      assert.deepEqual(evictedPas, [], "at the high-water mark nothing is evicted");

      addPage(0x5000n, 14, 1);
      evictColdJitPagesIfOverBudget();
      assert.deepEqual(evictedPas, [0x2000n, 0x3000n]);
      assert.deepEqual([...st.jitCompiledPages.keys()], [0x4000n, 0x5000n, 0x1000n]);
      assert.equal(st.jitCompiledPages.get(0x1000n).secondChance, false);
      assert.deepEqual(
        st.jitFreeSlots.map((e) => [e.slot, e.minSmcEpoch, e.minInstallSeq]),
        [[11, 101n, 11n], [12, 102n, 12n]],
      );
      assert.equal(st.jitEvictions, 2);
      assert.equal(wakes, 1);
      assert.deepEqual(workers[0].messages.map((m) => [m.type, m.pa, m.slots]), [
        ["kirito-invalidate", 0x2000n, [11]],
        ["kirito-invalidate", 0x3000n, [12]],
      ]);

      // Still above the high-water mark until the quarantine drains, but nothing more must go.
      assert.ok(st.jitCodeBytes > JIT_CODE_HIGH_BYTES);
      evictColdJitPagesIfOverBudget();
      assert.equal(evictedPas.length, 2);
    },
  );
});

test("eviction is capped per poll and leaves a page intact when the SMC ring lacks headroom", async () => {
  let headroom = JIT_EVICT_MAX_PER_POLL + 5;
  const workers = fakeWorkers(1);
  await withSmpJit(
    {
      jitTableCapacity: 1024,
      wasmTable: new WebAssembly.Table({ initial: 1034, element: "anyfunc" }),
      secondaryWorkers: workers,
      wasmExports: {
        vm_smp_jit_evict_page: () => (headroom-- > 0 ? 9n : 0n),
        vm_smp_jit_all_vcpus_synced_smc_epoch: () => 0,
      },
    },
    () => {
      for (let i = 0; i < 300; i++) addPage(BigInt(i) << 12n, 10 + i, 16 * MIB);
      evictColdJitPagesIfOverBudget();
      assert.equal(st.jitEvictions, JIT_EVICT_MAX_PER_POLL);

      evictColdJitPagesIfOverBudget();
      const refused = BigInt(JIT_EVICT_MAX_PER_POLL + 5) << 12n;
      assert.equal(st.jitEvictions, JIT_EVICT_MAX_PER_POLL + 5);
      assert.equal(st.jitCompiledPages.get(refused).records.length, 1);
      assert.deepEqual(workers[0].messages.at(-1).slots, []);
    },
  );
});

test("one module serves all hot entries of a page and dropped entries stay requestable", async () => {
  const pa = 0x40001000n;
  const kernVa = 0xffff800000001000n;
  const requests = [
    [pa, pa | 0x10n],
    [pa, pa | 0x20n],
    [pa, pa | 0x10n],
    [pa, pa | 0x30n],
    [0x40002000n, kernVa],
  ];
  const exports = compilerExports(
    requests,
    (offsets) => [...offsets.filter((off) => off !== 0x30 || offsets.length === 1), 0x80],
    (call) => call === 1 && st.wasmMemory.grow(1),
  );
  await withSmpJit({ wasmExports: exports, jitEvictedPas: new Set([pa]) }, async () => {
    pollJitRuntime();
    assert.deepEqual(exports.calls, [
      { pa, va: pa | 0x10n, offsets: [0x10, 0x20, 0x30] },
      { pa: 0x40002000n, va: kernVa, offsets: [0] },
    ]);
    await compilesSettled();

    const page = st.jitCompiledPages.get(pa);
    assert.deepEqual([...page.compiledOffsets], [0x10, 0x20, 0x80]);
    assert.equal(page.secondChance, true, "a page recompiled after eviction gets one free pass");
    assert.equal(st.jitRecompiles, 1);
    assert.equal(st.jitLiveModules, 2);
    assert.equal(st.jitCodeBytes, page.records[0].codeBytes * 2);

    requests.push([pa, pa | 0x20n], [pa, pa | 0x80n], [pa, pa | 0x30n]);
    pollJitRuntime();
    assert.deepEqual(exports.calls.slice(2), [{ pa, va: pa | 0x30n, offsets: [0x30] }]);
    await compilesSettled();
    assert.ok(page.compiledOffsets.has(0x30));
  });
});

test("requests beyond the per-slice and per-module limits are compiled by later polls", async () => {
  const pages = JIT_MAX_COMPILES_PER_SLICE + 2;
  const requests = Array.from({ length: pages }, (_, i) => {
    const pa = BigInt(i + 1) << 12n;
    return [pa, pa];
  });
  for (let off = 4n; off < 40n; off += 4n) requests.push([0x1000n, 0x1000n | off]);
  const exports = compilerExports(requests, (offsets) => offsets);
  await withSmpJit({ wasmExports: exports }, async () => {
    pollJitRuntime();
    assert.equal(exports.calls.length, JIT_MAX_COMPILES_PER_SLICE);
    assert.equal(exports.calls[0].offsets.length, 8);
    await compilesSettled();

    pollJitRuntime();
    await compilesSettled();
    assert.equal(st.jitDeferredOffsets.size, 0);
    assert.equal(st.jitCompiledPages.size, pages);
    assert.equal(st.jitCompiledPages.get(0x1000n).compiledOffsets.size, 10);
    const followUp = exports.calls.find((c) => c.pa === 0x1000n && c.offsets.includes(0x20));
    assert.ok(followUp, "follow-up batch for remaining offsets must be compiled");
    assert.equal(followUp.va, 0x1020n, "follow-up batch must pass batch[0] VA, not group's first VA");
  });
});

test("hard code budget pauses compiles for single-vCPU and stalled SMP quarantine", async () => {
  const requests = [[0x5000n, 0x5000n]];
  let wakes = 0;
  const exports = {
    ...compilerExports(requests, (offsets) => offsets),
    vm_smp_wake_all: () => wakes++,
  };
  await withSmpJit(
    { wasmIsSmp: false, activeVcpus: 1, jitCodeBytes: JIT_CODE_HARD_BYTES, wasmExports: exports },
    () => {
      pollJitRuntime();
      assert.equal(exports.calls.length, 0, "single-vCPU compile pauses at hard ceiling");
      assert.equal(wakes, 1);
    },
  );
  await withSmpJit(
    { jitCodeBytes: JIT_CODE_HARD_BYTES, wasmExports: exports },
    () => {
      pollJitRuntime();
      assert.equal(exports.calls.length, 0, "stalled SMP compile pauses at hard ceiling");
    },
  );
});

test("eviction hysteresis drains down to low-water mark across partial reap polls", async () => {
  const evictedPas = [];
  let epoch = 1n;
  let synced = true;
  await withSmpJit(
    {
      jitTableCapacity: 1024,
      wasmTable: new WebAssembly.Table({ initial: 1034, element: "anyfunc" }),
      wasmExports: {
        vm_smp_jit_evict_page(pa) {
          evictedPas.push(pa);
          return ++epoch;
        },
        vm_smp_jit_all_vcpus_synced_smc_epoch: () => (synced ? 1 : 0),
        vm_smp_wake_all: () => {},
      },
    },
    () => {
      const targetPages = JIT_EVICT_MAX_PER_POLL + 64;
      const perPage = Math.ceil((JIT_CODE_HIGH_BYTES - JIT_CODE_LOW_BYTES) / targetPages) + 1;
      for (let i = 0; i < targetPages; i++) addPage(BigInt(i + 1) << 12n, 10 + i, perPage);
      addPage(0x900000n, 10 + targetPages, JIT_CODE_LOW_BYTES);

      evictColdJitPagesIfOverBudget();
      assert.equal(st.jitEvicting, true);
      assert.equal(evictedPas.length, JIT_EVICT_MAX_PER_POLL);

      reapJitFreeSlots(JIT_EVICT_MAX_PER_POLL);
      assert.ok(st.jitCodeBytes <= JIT_CODE_HIGH_BYTES, "first batch dropped total below HIGH");
      assert.ok(st.jitCodeBytes > JIT_CODE_LOW_BYTES, "still above LOW");

      evictColdJitPagesIfOverBudget();
      assert.ok(
        evictedPas.length > JIT_EVICT_MAX_PER_POLL,
        "hysteresis latch keeps draining down to LOW",
      );
      reapJitFreeSlots(256);
      evictColdJitPagesIfOverBudget();
      assert.equal(st.jitEvicting, false, "latch clears once at or below LOW");
    },
  );
});

test("per-page invalidation drops stale deferred compile groups for that page", async () => {
  const pa = 0x7000n;
  let polled = false;
  await withSmpJit(
    {
      jitInvPtr: 128,
      wasmExports: {
        vm_jit_poll_invalidations_with_epochs(outPairsPtr) {
          if (polled) return 0;
          polled = true;
          const view = new BigUint64Array(st.wasmMemory.buffer, outPairsPtr, 2);
          view[0] = pa;
          view[1] = 10n;
          return 1;
        },
      },
    },
    () => {
      st.jitDeferredOffsets.set(`${pa}:0`, { pa, va: pa, offsets: [0x10] });
      st.jitDeferredOffsets.set(`${pa}:1`, { pa, va: 0xffff800000007000n, offsets: [0x20] });
      st.jitDeferredOffsets.set(`${0x8000n}:0`, { pa: 0x8000n, va: 0x8000n, offsets: [0x4] });
      drainJitInvalidations();
      assert.equal(st.jitDeferredOffsets.has(`${pa}:0`), false);
      assert.equal(st.jitDeferredOffsets.has(`${pa}:1`), false);
      assert.equal(st.jitDeferredOffsets.has(`${0x8000n}:0`), true);
    },
  );
});
