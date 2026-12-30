import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  drainJitInvalidations,
  drainReadyCompiledJitUnits,
  evictColdJitPagesIfOverBudget,
  initOffVcpuKiritoCompiler,
  pollJitRuntime,
  resetJitPoolForNewVm,
  setJitCompilerClientForTest,
  setJitResultsReadyHook,
} from "../src/worker/jit-compiler.js";
import {
  JIT_CONSERVATIVE_RESERVE_BYTES,
  estimateModuleCodeBytes,
} from "../src/worker/jit/code-budget.js";
import {
  JIT_MSG,
  JIT_SNAPSHOT_BUF_BYTES,
  JIT_SNAPSHOT_HEADER_BYTES,
  JIT_SNAPSHOT_PAGE_BYTES,
  JIT_SNAPSHOT_REGION_16K_BYTES,
  KIRITO_FLAG_ALLOW_16K_REGION,
  KIRITO_FLAG_MEMORY64,
  KIRITO_FLAG_SMP,
  KIRITO_FLAG_TG_16K,
  deriveKiritoCompilerWasmUrl,
  isValidCompiledMessage,
  readSnapshotHeader,
} from "../src/worker/jit/protocol.js";
import {
  encodeSleb128,
  encodeUleb128,
  encodeWasmSection,
  encodeWasmStr,
} from "../src/worker/jit/self-test.js";
import {
  JIT_CODE_HARD_BYTES,
  JIT_CODE_HIGH_BYTES,
  JIT_MAX_COMPILES_PER_SLICE,
  JIT_MAX_REQUESTS_PER_POLL,
  st,
} from "../src/worker/state.js";

const TEST_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(TEST_DIR, "../..");

// (module (func (export "run")))
const RUN_MODULE_BYTES = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 4, 1, 96, 0, 0, 3, 2, 1, 0, 7, 7, 1, 3, 114, 117, 110, 0, 0, 10,
  4, 1, 2, 0, 11,
]);
const RUN_MODULE = new WebAssembly.Module(RUN_MODULE_BYTES);
const RUN_FN = new WebAssembly.Instance(RUN_MODULE).exports.run;

/**
 * Build a tiny valid Wasm compiler binary matching all 9 `kido-kirito-wasm` exports that
 * traps with `unreachable` whenever `pa === 0x1ead0000n` and otherwise emits `RUN_MODULE_BYTES`.
 */
function buildTrapTestCompilerWasmBytes(abiVersion = 0x10101) {
  const WASM_I32 = 0x7f;
  const WASM_I64 = 0x7e;
  const funcType = (params, results) => [0x60, ...encodeUleb128(params.length), ...params, ...encodeUleb128(results.length), ...results];
  // Type 0: () -> i32
  // Type 1: (i32) -> i32
  // Type 2: (i32, i32) -> ()
  // Type 3: (i32, i32, i64, i64, i32, i32, i32, i32, i32) -> i32
  // Type 4: () -> i64
  const types = [
    funcType([], [WASM_I32]),
    funcType([WASM_I32], [WASM_I32]),
    funcType([WASM_I32, WASM_I32], []),
    funcType([WASM_I32, WASM_I32, WASM_I64, WASM_I64, WASM_I32, WASM_I32, WASM_I32, WASM_I32, WASM_I32], [WASM_I32]),
    funcType([], [WASM_I64]),
  ];
  const typePayload = [...encodeUleb128(types.length), ...types.flat()];
  // Funcs:
  // 0: kirito_abi_version () -> i32
  // 1: kirito_alloc (i32) -> i32 (returns 1024 on first call, 20480 on second)
  // 2: kirito_dealloc (i32, i32) -> ()
  // 3: kirito_compile_snapshot(...) -> i32 (traps if pa == 0x1ead0000n, else returns RUN_MODULE_BYTES.length)
  // 4: kirito_out_ptr () -> i32 (returns 32768)
  // 5: kirito_entries_ptr () -> i32 (returns 36864)
  // 6: kirito_entries_len () -> i32 (returns 1)
  // 7: kirito_page_hash () -> i64 (returns 0x55aa)
  // 8: kirito_used_16k () -> i32 (returns 0)
  const funcTypeIndices = [0, 1, 2, 3, 0, 0, 0, 4, 0];
  const funcPayload = [...encodeUleb128(funcTypeIndices.length), ...funcTypeIndices];
  const memPayload = [1, 0, 1]; // 1 page (64 KiB)
  // Global 0: mutable i32 bump allocator initialized to 1024
  const globalPayload = [1, WASM_I32, 1, 0x41, ...encodeSleb128(1024), 0x0b];
  const exp = (name, kind, idx) => [...encodeWasmStr(name), kind, ...encodeUleb128(idx)];
  const exports = [
    exp("memory", 2, 0),
    exp("kirito_abi_version", 0, 0),
    exp("kirito_alloc", 0, 1),
    exp("kirito_dealloc", 0, 2),
    exp("kirito_compile_snapshot", 0, 3),
    exp("kirito_out_ptr", 0, 4),
    exp("kirito_entries_ptr", 0, 5),
    exp("kirito_entries_len", 0, 6),
    exp("kirito_page_hash", 0, 7),
    exp("kirito_used_16k", 0, 8),
  ];
  const exportPayload = [...encodeUleb128(exports.length), ...exports.flat()];

  const body = (locals, instrs) => {
    const inner = [...locals, ...instrs, 0x0b];
    return [...encodeUleb128(inner.length), ...inner];
  };
  const bodies = [
    // 0: kirito_abi_version
    body([0], [0x41, ...encodeSleb128(abiVersion)]),
    // 1: kirito_alloc(size): ptr = g0; g0 = g0 + size; return ptr
    body([1, 1, WASM_I32], [0x23, 0, 0x22, 1, 0x20, 0, 0x6a, 0x24, 0, 0x20, 1]),
    // 2: kirito_dealloc
    body([0], []),
    // 3: kirito_compile_snapshot: if (pa == 0x1ead0000) unreachable; return RUN_MODULE_BYTES.length
    body(
      [0],
      [
        0x20, 2, // local.get 2 (pa)
        0x42, ...encodeSleb128(0x1ead0000),
        0x51, // i64.eq
        0x04, 0x40, // if void
        0x00, // unreachable
        0x0b, // end
        0x41, ...encodeSleb128(RUN_MODULE_BYTES.length),
      ],
    ),
    // 4: kirito_out_ptr -> 32768
    body([0], [0x41, ...encodeSleb128(32768)]),
    // 5: kirito_entries_ptr -> 36864
    body([0], [0x41, ...encodeSleb128(36864)]),
    // 6: kirito_entries_len -> 1
    body([0], [0x41, ...encodeSleb128(1)]),
    // 7: kirito_page_hash -> 0x55aa
    body([0], [0x42, ...encodeSleb128(0x55aa)]),
    // 8: kirito_used_16k -> 0
    body([0], [0x41, 0]),
  ];
  const codePayload = [...encodeUleb128(bodies.length), ...bodies.flat()];
  // Data segment 0: RUN_MODULE_BYTES at 32768; segment 1: u32(0) at 36864
  const seg0 = [0, 0x41, ...encodeSleb128(32768), 0x0b, ...encodeUleb128(RUN_MODULE_BYTES.length), ...RUN_MODULE_BYTES];
  const seg1 = [0, 0x41, ...encodeSleb128(36864), 0x0b, 4, 0, 0, 0, 0];
  const dataPayload = [2, ...seg0, ...seg1];

  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...encodeWasmSection(1, typePayload),
    ...encodeWasmSection(3, funcPayload),
    ...encodeWasmSection(5, memPayload),
    ...encodeWasmSection(6, globalPayload),
    ...encodeWasmSection(7, exportPayload),
    ...encodeWasmSection(10, codePayload),
    ...encodeWasmSection(11, dataPayload),
  ]);
}

function createMockWorkerHarness() {
  const sent = [];
  let terminated = false;
  const worker = {
    onmessage: null,
    onerror: null,
    onmessageerror: null,
    postMessage(msg, transfer) {
      if (terminated) throw new Error("worker terminated");
      sent.push({ msg, transfer: transfer || [] });
    },
    terminate() {
      terminated = true;
    },
  };
  return {
    worker,
    sent,
    isTerminated: () => terminated,
    deliver(data) {
      worker.onmessage?.({ data });
    },
    crash(err = new Error("boom")) {
      worker.onerror?.(err);
    },
    messageError() {
      worker.onmessageerror?.({});
    },
  };
}

async function withOffVcpuJit(overrides, fn) {
  const fields = {
    jitEnabledByConfig: true,
    running: true,
    wasmIsSmp: true,
    wasmIs64: false,
    uefiMode: false,
    activeVcpus: 8,
    metalBootGen: 3,
    jitCompileGen: 1,
    kiritoFeatureOverrides: null,
    wasmTable: new WebAssembly.Table({ initial: 128, element: "anyfunc" }),
    wasmMemory: new WebAssembly.Memory({ initial: 2, maximum: 8 }),
    wasmExports: {},
    jitEnvImports: { env: {} },
    jitTableBase: 10,
    jitTableCapacity: 100,
    jitNextAllocSlot: 10,
    jitImmediateFreeSlots: [],
    jitFreeSlots: [],
    jitFreeSlotsHead: 0,
    jitPollPtr: 256,
    jitEntriesPtr: 512,
    jitInvPtr: 1024,
    jitSnapshotPtr: 4096,
    _jitPollDv: null,
    _jitInvView: null,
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
    jitCompileCount: 0,
    jitCompileErrors: 0,
    jitVcpu0CompileMs: 0,
    jitVcpu0InstallMs: 0,
    jitWorkerCompileMs: 0,
    jitStaleDropped: 0,
    jitOffVcpuActive: false,
    secondaryWorkers: [],
    ...overrides,
  };
  const saved = Object.fromEntries(Object.keys(fields).map((k) => [k, st[k]]));
  Object.assign(st, fields);
  try {
    await fn();
  } finally {
    setJitResultsReadyHook(null);
    setJitCompilerClientForTest(null);
    Object.assign(st, saved);
  }
}

function makeSnapshotExports(
  requests,
  {
    registerRc = 0,
    codeLen = JIT_SNAPSHOT_PAGE_BYTES,
    abiVersion = 0x10001,
    throwOnSnapshot = false,
    throwOnRegister = false,
  } = {},
) {
  const registered = [];
  let inlineCalls = 0;
  let wakes = 0;
  return {
    registered,
    get inlineCalls() {
      return inlineCalls;
    },
    get wakes() {
      return wakes;
    },
    vm_kirito_abi_version: () => abiVersion,
    vm_smp_num_vcpus: () => st.activeVcpus,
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
    vm_kirito_snapshot_page(pa, va, smp, outPtr, outCap) {
      if (throwOnSnapshot) throw new Error("snapshot trap");
      assert.ok(outCap >= JIT_SNAPSHOT_BUF_BYTES);
      const dv = new DataView(st.wasmMemory.buffer, outPtr, JIT_SNAPSHOT_HEADER_BYTES);
      dv.setUint32(0, codeLen, true);
      dv.setUint32(4, smp ? KIRITO_FLAG_SMP : 0, true);
      dv.setUint32(8, 1, true);
      dv.setUint32(12, 0, true);
      new Uint8Array(st.wasmMemory.buffer, outPtr + JIT_SNAPSHOT_HEADER_BYTES, codeLen).fill(0x1f);
      return codeLen;
    },
    vm_kirito_compile_page() {
      inlineCalls++;
      new Uint8Array(st.wasmMemory.buffer).set(RUN_MODULE_BYTES, 32768);
      new Uint32Array(st.wasmMemory.buffer, 36864, 1).set([0]);
      return RUN_MODULE_BYTES.length;
    },
    vm_kirito_out_ptr: () => 32768,
    vm_kirito_entries_ptr: () => 36864,
    vm_kirito_entries_len: () => 1,
    vm_kirito_page_hash: () => 0x1234n,
    vm_jit_register_compiled_page_entries(pa, va, slot, entriesPtr, entriesLen, pageHash) {
      if (throwOnRegister) throw new Error("register trap");
      const entries =
        entriesLen > 0 ? [...new Uint32Array(st.wasmMemory.buffer, entriesPtr, entriesLen)] : [];
      registered.push({ pa, va, slot, entries, pageHash });
      return registerRc;
    },
    vm_smp_jit_last_register_smc_epoch: () => 42n,
    vm_smp_jit_notify_posted: () => BigInt(registered.length + 1),
    vm_smp_wake_all: () => {
      wakes++;
    },
  };
}

function attachMockClient(harness, { ready = true, abiVersion = 0x10001, ...overrides } = {}) {
  const client = setJitCompilerClientForTest({
    workerFactory: () => harness.worker,
    ...overrides,
  });
  client.start({
    wasmUrl: "http://127.0.0.1:4173/kido_kirito_compiler.wasm",
    bootGen: st.metalBootGen,
    compileGen: st.jitCompileGen,
    expectedAbiVersion: abiVersion,
  });
  if (ready) {
    harness.deliver({ type: JIT_MSG.READY, abiVersion });
  }
  return client;
}

test("protocol URL derivation, snapshot header parsing, and reply validation enforce strict bounds", () => {
  assert.equal(
    deriveKiritoCompilerWasmUrl("http://127.0.0.1:4173/kido_wasm_entry_smp64.wasm"),
    "http://127.0.0.1:4173/kido_kirito_compiler.wasm",
  );
  assert.equal(
    deriveKiritoCompilerWasmUrl("/assets/kido_wasm_entry_smp64.wasm", "https://play.kido.sh/win11"),
    "https://play.kido.sh/assets/kido_kirito_compiler.wasm",
    "relative baseWasmUrl must resolve against fallbackHref",
  );
  assert.equal(
    deriveKiritoCompilerWasmUrl(null, "https://play.kido.sh/win11"),
    "https://play.kido.sh/kido_kirito_compiler.wasm",
  );
  assert.equal(deriveKiritoCompilerWasmUrl(null, null), null);

  const buf = new ArrayBuffer(JIT_SNAPSHOT_BUF_BYTES);
  const dv = new DataView(buf, 0, JIT_SNAPSHOT_HEADER_BYTES);
  dv.setUint32(0, JIT_SNAPSHOT_PAGE_BYTES, true);
  dv.setUint32(4, KIRITO_FLAG_SMP | KIRITO_FLAG_MEMORY64, true);
  dv.setUint32(8, 0x0f, true);
  assert.deepEqual(readSnapshotHeader(buf, 0), {
    codeLen: JIT_SNAPSHOT_PAGE_BYTES,
    flags: KIRITO_FLAG_SMP | KIRITO_FLAG_MEMORY64,
    features: 0x0f,
  });
  assert.equal(readSnapshotHeader(buf, Number.NaN), null, "NaN byteOffset must fail");
  assert.equal(readSnapshotHeader(buf, -1), null, "negative byteOffset must fail");

  dv.setUint32(0, 8192, true);
  assert.equal(readSnapshotHeader(buf, 0), null, "unsupported codeLen must be rejected");

  // Write a real 16 KiB header into a 4 KiB buffer so truncation check actually exercises bounds.
  const truncBuf = new ArrayBuffer(JIT_SNAPSHOT_PAGE_BYTES);
  new DataView(truncBuf, 0, JIT_SNAPSHOT_HEADER_BYTES).setUint32(
    0,
    JIT_SNAPSHOT_REGION_16K_BYTES,
    true,
  );
  assert.equal(readSnapshotHeader(truncBuf, 0), null, "truncated 16 KiB buffer must fail");

  assert.equal(
    isValidCompiledMessage(
      {
        type: JIT_MSG.COMPILED,
        jobId: 1,
        wasmLen: RUN_MODULE_BYTES.length,
        pageHash: 123n,
        module: RUN_MODULE,
        entries: new Uint32Array([0]),
      },
      512,
    ),
    true,
  );
  assert.equal(
    isValidCompiledMessage(
      { type: JIT_MSG.COMPILED, jobId: 0, wasmLen: 32, pageHash: 1n, module: RUN_MODULE, entries: new Uint32Array([0]) },
      512,
    ),
    false,
  );
  assert.equal(
    isValidCompiledMessage(
      { type: JIT_MSG.COMPILED, jobId: 1, wasmLen: 32, pageHash: 0n, module: RUN_MODULE, entries: new Uint32Array([0]) },
      512,
    ),
    false,
    "pageHash === 0n must be rejected",
  );
  assert.equal(
    isValidCompiledMessage(
      { type: JIT_MSG.COMPILED, jobId: 1, wasmLen: 32, pageHash: 1n, module: RUN_MODULE, entries: new Uint32Array(0) },
      512,
    ),
    false,
    "empty entries must be rejected",
  );
  assert.equal(
    isValidCompiledMessage(
      {
        type: JIT_MSG.COMPILED,
        jobId: 1,
        wasmLen: 99,
        pageHash: 1n,
        wasmBytes: RUN_MODULE_BYTES,
        entries: new Uint32Array([0]),
      },
      512,
    ),
    false,
    "wasmBytes.byteLength !== wasmLen must be rejected",
  );
  assert.equal(
    isValidCompiledMessage(
      { type: JIT_MSG.COMPILED, jobId: 1, wasmLen: 32, pageHash: 1n, module: RUN_MODULE, entries: new Uint32Array(513) },
      512,
    ),
    false,
  );
});

test("off-vCPU compile dispatches zero-copy snapshot, wakes idle vCPU 0, and installs at safepoint", async () => {
  const pa = 0x40001000n;
  const requests = [
    [pa, pa | 0x10n],
    [pa, pa | 0x20n],
    [pa, pa | 0x10n],
  ];
  const exports = makeSnapshotExports(requests);
  const harness = createMockWorkerHarness();
  let wakeHookCalls = 0;

  await withOffVcpuJit({ wasmExports: exports }, () => {
    setJitResultsReadyHook(() => {
      wakeHookCalls++;
    });
    attachMockClient(harness);
    pollJitRuntime(false);

    assert.equal(exports.inlineCalls, 0, "inline vm_kirito_compile_page must not run on vCPU 0");
    assert.equal(harness.sent.length, 2, "INIT + 1 coalesced COMPILE job");
    const compileCall = harness.sent[1];
    assert.equal(compileCall.msg.type, JIT_MSG.COMPILE);
    assert.deepEqual(compileCall.msg.offsets, [0x10, 0x20]);
    assert.equal(compileCall.transfer.length, 1, "codeBytes buffer must be transferred zero-copy");
    assert.equal(st.jitInFlightPages.size, 1);
    assert.equal(st.jitReservedBytes, JIT_CONSERVATIVE_RESERVE_BYTES);

    // Deliver compiled WebAssembly.Module asynchronously from worker.
    harness.deliver({
      type: JIT_MSG.COMPILED,
      jobId: compileCall.msg.jobId,
      bootGen: st.metalBootGen,
      compileGen: st.jitCompileGen,
      pa,
      va: pa | 0x10n,
      triggerOff: 0x10,
      entries: new Uint32Array([0x10, 0x20, 0x40]),
      wasmLen: RUN_MODULE_BYTES.length,
      pageHash: 0x9999n,
      used16k: false,
      rustMs: 0.75,
      wasmCompileMs: 0.25,
      module: RUN_MODULE,
    });

    assert.equal(wakeHookCalls, 1, "empty->non-empty readyResults must wake idle vCPU 0");
    assert.equal(exports.registered.length, 0, "registration must wait until safepoint drain");
    const installed = drainReadyCompiledJitUnits();
    assert.equal(installed, 1);
    assert.equal(exports.registered.length, 1);
    assert.equal(exports.registered[0].pageHash, 0x9999n);
    assert.deepEqual(exports.registered[0].entries, [0x10, 0x20, 0x40]);
    assert.equal(st.jitInFlightPages.size, 0);
    assert.equal(st.jitInFlightOffsets.size, 0);
    assert.equal(st.jitReservedBytes, 0);
    assert.equal(st.jitCompileCount, 1);
    assert.ok(st.jitWorkerCompileMs >= 1.0);
    assert.deepEqual([...st.jitCompiledPages.get(pa).compiledOffsets], [0x10, 0x20, 0x40]);
  });
});

test("async installer jobId ownership prevents ABA commit and replacement claim clobber", async () => {
  const pa = 0x40008000n;
  const va = pa | 0x10n;
  let invPending = false;
  const requests = [[pa, va]];
  const exports = {
    ...makeSnapshotExports(requests),
    vm_jit_poll_invalidations_with_epochs(outPtr) {
      if (!invPending) return 0;
      invPending = false;
      const view = new BigUint64Array(st.wasmMemory.buffer, outPtr, 2);
      view[0] = pa;
      view[1] = 55n;
      return 1;
    },
  };
  const harness = createMockWorkerHarness();

  await withOffVcpuJit({ wasmExports: exports }, async () => {
    attachMockClient(harness);
    pollJitRuntime(false);
    const job1 = harness.sent[1].msg;

    // Deliver wasmBytes (without Module) so drainReadyCompiledJitUnits enters async finishAsyncUnitInstall.
    harness.deliver({
      type: JIT_MSG.COMPILED,
      jobId: job1.jobId,
      bootGen: job1.bootGen,
      compileGen: job1.compileGen,
      pa,
      va,
      triggerOff: 0x10,
      entries: new Uint32Array([0x10]),
      wasmLen: RUN_MODULE_BYTES.length,
      pageHash: 0xaaaa1n,
      wasmBytes: RUN_MODULE_BYTES.slice(),
    });
    assert.equal(drainReadyCompiledJitUnits(), 0, "async install awaits WebAssembly.compile");

    // Mid-await: per-PA invalidation cancels job1 without bumping jitCompileGen, then replacement job2 claims same key!
    invPending = true;
    drainJitInvalidations();
    assert.equal(st.jitInFlightPages.size, 0);

    requests.push([pa, va]);
    pollJitRuntime(false);
    const job2 = harness.sent[2].msg;
    assert.notEqual(job2.jobId, job1.jobId);
    const flightKey = `${pa}:0:${0x10}`;
    assert.equal(st.jitInFlightPages.get(flightKey), job2.jobId);
    assert.equal(st.jitInFlightPas.get(pa), job2.jobId);
    assert.equal(st.jitInFlightOffsets.get(`${pa}:0:${0x10}`), job2.jobId);

    // Let old job1's async compile/instantiate promise run to completion.
    await new Promise((r) => setTimeout(r, 25));

    // Old job1 must NOT register AND must NOT delete replacement job2's live claims!
    assert.equal(exports.registered.length, 0, "cancelled job1 must not commit over job2");
    assert.equal(st.jitInFlightPages.get(flightKey), job2.jobId, "job2 flight claim must survive");
    assert.equal(st.jitInFlightPas.get(pa), job2.jobId, "job2 PA claim must survive");
    assert.equal(st.jitInFlightOffsets.get(`${pa}:0:${0x10}`), job2.jobId, "job2 offset claim must survive");
    assert.equal(st.jitReservedBytes, JIT_CONSERVATIVE_RESERVE_BYTES, "only job2 reservation remains");
    assert.ok(st.jitStaleDropped >= 1);

    // Now job2 lands and installs cleanly.
    harness.deliver({
      type: JIT_MSG.COMPILED,
      jobId: job2.jobId,
      bootGen: job2.bootGen,
      compileGen: job2.compileGen,
      pa,
      va,
      triggerOff: 0x10,
      entries: new Uint32Array([0x10]),
      wasmLen: RUN_MODULE_BYTES.length,
      pageHash: 0xaaaa2n,
      module: RUN_MODULE,
    });
    assert.equal(drainReadyCompiledJitUnits(), 1);
    assert.equal(exports.registered.length, 1);
    assert.equal(exports.registered[0].pageHash, 0xaaaa2n);
    assert.equal(st.jitInFlightPages.size, 0);
    assert.equal(st.jitReservedBytes, 0);
  });
});

test("workerOutstanding cap prevents unbounded queue growth across cancelPa and cancelAll", async () => {
  const requests = [
    [0x40300000n, 0x40300000n],
    [0x40301000n, 0x40301000n],
  ];
  const exports = makeSnapshotExports(requests);
  const harness = createMockWorkerHarness();

  await withOffVcpuJit({ wasmExports: exports }, () => {
    const client = attachMockClient(harness, { maxInFlight: 2 });
    pollJitRuntime(false);
    assert.equal(client.workerOutstanding(), 2);
    assert.equal(client.availableSlots(), 0);

    // Cancel all client-side claims before worker replies: worker still holds both jobs!
    resetJitPoolForNewVm();
    assert.equal(client.activeJobs.size, 0);
    assert.equal(client.workerOutstanding(), 2, "workerOutstanding must remain until terminal replies");
    assert.equal(client.availableSlots(), 0);

    // New poll must NOT dispatch past maxInFlight while worker is still draining cancelled jobs.
    requests.push([0x40302000n, 0x40302000n]);
    const sentBefore = harness.sent.length;
    pollJitRuntime(false);
    assert.equal(harness.sent.length, sentBefore, "dispatch must respect workerOutstanding cap");

    // Once terminal SKIPPED replies arrive for the 2 cancelled jobs, slots reopen cleanly.
    const batchJobs = harness.sent[1].msg.jobs;
    for (const j of batchJobs) {
      harness.deliver({ type: JIT_MSG.SKIPPED, jobId: j.jobId });
    }
    assert.equal(client.workerOutstanding(), 0);
    assert.equal(client.availableSlots(), 2);

    pollJitRuntime(false);
    assert.equal(harness.sent.at(-1).msg.type, JIT_MSG.COMPILE);
    assert.equal(harness.sent.at(-1).msg.pa, 0x40302000n);
  });
});

test("single-vCPU guests default to inline compilation unless explicitly enabled via offVcpuWorker=true", async () => {
  const pa1 = 0x40400000n;
  const pa2 = 0x40401000n;
  const requests = [[pa1, pa1]];
  const exports = makeSnapshotExports(requests);
  const harness = createMockWorkerHarness();

  await withOffVcpuJit({ wasmExports: exports, wasmIsSmp: false, activeVcpus: 1 }, async () => {
    attachMockClient(harness);
    pollJitRuntime(false);
    assert.equal(st.jitOffVcpuActive, false, "1-vCPU default must stay inline for multi-page JIT");
    assert.equal(exports.inlineCalls, 1);
    assert.equal(harness.sent.length, 1, "no COMPILE sent to worker by default on 1-vCPU");
    while (st.jitInFlightPages.size > 0) await new Promise((r) => setImmediate(r));

    // Explicit opt-in (?kirito_worker=1) activates off-vCPU worker on 1-vCPU.
    st.kiritoFeatureOverrides = { offVcpuWorker: true };
    requests.push([pa2, pa2]);
    pollJitRuntime(false);
    assert.equal(st.jitOffVcpuActive, true);
    assert.equal(harness.sent.length, 2);
    assert.equal(harness.sent[1].msg.type, JIT_MSG.COMPILE);
  });
});

test("starting state compiles inline, init timeout / ABI mismatch / onmessageerror fall back cleanly", async () => {
  const pa = 0x40500000n;
  const requests = [[pa, pa]];
  const exports = makeSnapshotExports(requests, { abiVersion: 0x22222 });
  const harness1 = createMockWorkerHarness();

  await withOffVcpuJit({ wasmExports: exports }, async () => {
    // 1. While worker is still "starting", pollJitRuntime must compile inline instead of stalling.
    attachMockClient(harness1, { ready: false, abiVersion: 0x22222, initTimeoutMs: 5000 });
    assert.equal(st.jitOffVcpuActive, false);
    pollJitRuntime(false);
    assert.equal(exports.inlineCalls, 1, "must compile inline while worker is starting");
    while (st.jitInFlightPages.size > 0) await new Promise((r) => setImmediate(r));

    // 2. ABI version mismatch in READY transitions cleanly to fallback.
    harness1.deliver({ type: JIT_MSG.READY, abiVersion: 0x99999 });
    assert.equal(harness1.isTerminated(), true);
    assert.equal(st.jitOffVcpuActive, false);

    // 3. Startup timeout transitions cleanly to fallback.
    const harness2 = createMockWorkerHarness();
    const client2 = attachMockClient(harness2, { ready: false, initTimeoutMs: 15 });
    await new Promise((r) => setTimeout(r, 35));
    assert.equal(client2.state, "fallback");
    assert.equal(harness2.isTerminated(), true);

    // 4. onmessageerror transitions cleanly to fallback.
    const harness3 = createMockWorkerHarness();
    const client3 = attachMockClient(harness3, { ready: true });
    harness3.messageError();
    assert.equal(client3.state, "fallback");
    assert.equal(harness3.isTerminated(), true);
  });
});

test("hard 2816 MiB reservation prevents dispatch and async/inline overshoot with zero leaks", async () => {
  const pa1 = 0x40600000n;
  const pa2 = 0x40601000n;
  const requests = [[pa1, pa1], [pa2, pa2]];
  const exports = makeSnapshotExports(requests);
  const harness = createMockWorkerHarness();

  await withOffVcpuJit({ wasmExports: exports }, async () => {
    attachMockClient(harness);
    // Leave room for strictly ONE conservative reservation (not two).
    st.jitCodeBytes = JIT_CODE_HARD_BYTES - JIT_CONSERVATIVE_RESERVE_BYTES - 16;
    pollJitRuntime(false);
    assert.equal(harness.sent.length, 2, "only 1 job may be reserved before hitting hard ceiling");
    assert.equal(st.jitInFlightPages.size, 1);
    assert.equal(st.jitReservedBytes, JIT_CONSERVATIVE_RESERVE_BYTES);
    assert.equal(exports.wakes, 1, "coalesced wake on hard ceiling");

    // Now simulate live code growing so the returned module cannot fit even 1 byte below cap.
    const modCost = estimateModuleCodeBytes(RUN_MODULE_BYTES.length);
    st.jitCodeBytes = JIT_CODE_HARD_BYTES - modCost + 1;
    const job1 = harness.sent[1].msg;
    harness.deliver({
      type: JIT_MSG.COMPILED,
      jobId: job1.jobId,
      bootGen: job1.bootGen,
      compileGen: job1.compileGen,
      pa: pa1,
      va: pa1,
      triggerOff: 0,
      entries: new Uint32Array([0]),
      wasmLen: RUN_MODULE_BYTES.length,
      pageHash: 0x5555n,
      module: RUN_MODULE,
    });
    assert.equal(drainReadyCompiledJitUnits(), 0, "must drop module that would exceed 2816 MiB");
    assert.equal(st.jitReservedBytes, 0, "dropped module must release its reservation");
    assert.equal(st.jitInFlightPages.size, 0);

    // Inline path must also fail closed when 1 byte below module cost and leave jitReservedBytes == 0.
    st.kiritoFeatureOverrides = { offVcpuWorker: false };
    st.jitCodeBytes = JIT_CODE_HARD_BYTES - modCost + 1;
    pollJitRuntime(false);
    while (st.jitInFlightPages.size > 0) await new Promise((r) => setImmediate(r));
    assert.equal(exports.registered.length, 0);
    assert.equal(st.jitReservedBytes, 0);
    assert.ok(st.jitCodeBytes <= JIT_CODE_HARD_BYTES);
  });
});

test("stale async worker results are rejected across invalidation, eviction, VM reset, and -2 hash mismatch", async () => {
  const paInv = 0x40010000n;
  const paEvict = 0x40020000n;
  const paReset = 0x40030000n;
  const paHash = 0x40040000n;
  let invPending = false;
  let registerRc = 0;
  const requests = [[paInv, paInv]];
  const baseExports = makeSnapshotExports(requests);
  const exports = {
    ...baseExports,
    vm_jit_register_compiled_page_entries(pa, va, slot, entriesPtr, entriesLen, pageHash) {
      if (registerRc !== 0) return registerRc;
      return baseExports.vm_jit_register_compiled_page_entries(pa, va, slot, entriesPtr, entriesLen, pageHash);
    },
    vm_jit_poll_invalidations_with_epochs(outPtr) {
      if (!invPending) return 0;
      invPending = false;
      const view = new BigUint64Array(st.wasmMemory.buffer, outPtr, 2);
      view[0] = paInv;
      view[1] = 77n;
      return 1;
    },
    vm_smp_jit_evict_page: () => 88n,
    vm_smp_jit_all_vcpus_synced_smc_epoch: () => 0,
  };
  const harness = createMockWorkerHarness();

  await withOffVcpuJit({ wasmExports: exports }, () => {
    attachMockClient(harness);

    // 1. Page invalidation drops delayed reply and releases reservation.
    pollJitRuntime(false);
    const invJob = harness.sent.at(-1).msg;
    invPending = true;
    drainJitInvalidations();
    assert.equal(st.jitInFlightPages.size, 0);
    assert.equal(st.jitReservedBytes, 0);
    harness.deliver({
      type: JIT_MSG.COMPILED,
      jobId: invJob.jobId,
      bootGen: invJob.bootGen,
      compileGen: invJob.compileGen,
      pa: paInv,
      va: paInv,
      triggerOff: 0,
      entries: new Uint32Array([0]),
      wasmLen: RUN_MODULE_BYTES.length,
      pageHash: 0x1111n,
      module: RUN_MODULE,
    });
    assert.equal(drainReadyCompiledJitUnits(), 0);
    assert.equal(st.jitStaleDropped, 1);

    // 2. Eviction cancels in-flight compile for that PA.
    requests.push([paEvict, paEvict | 0x40n]);
    pollJitRuntime(false);
    const evictJob = harness.sent.at(-1).msg;
    st.jitCompiledPages.set(paEvict, {
      va: paEvict,
      compiledOffsets: new Set([0]),
      records: [{ slot: 13, codeBytes: JIT_CODE_HIGH_BYTES + 1, installSmcEpoch: 2n, installSeq: 2n }],
      secondChance: false,
    });
    st.jitCodeBytes = JIT_CODE_HIGH_BYTES + 1;
    st.jitQuarantinedBytes = 0;
    evictColdJitPagesIfOverBudget();
    harness.deliver({
      type: JIT_MSG.COMPILED,
      jobId: evictJob.jobId,
      bootGen: evictJob.bootGen,
      compileGen: evictJob.compileGen,
      pa: paEvict,
      va: paEvict | 0x40n,
      triggerOff: 0x40,
      entries: new Uint32Array([0x40]),
      wasmLen: RUN_MODULE_BYTES.length,
      pageHash: 0x2222n,
      module: RUN_MODULE,
    });
    assert.equal(drainReadyCompiledJitUnits(), 0);

    // 3. VM reset posts CANCEL_BOOT and drops prior reply.
    st.jitCodeBytes = 0;
    st.jitQuarantinedBytes = 0;
    st.jitEvicting = false;
    requests.push([paReset, paReset]);
    pollJitRuntime(false);
    const resetJob = harness.sent.at(-1).msg;
    resetJitPoolForNewVm();
    assert.ok(harness.sent.some((e) => e.msg.type === JIT_MSG.CANCEL_BOOT));
    harness.deliver({
      type: JIT_MSG.COMPILED,
      jobId: resetJob.jobId,
      bootGen: resetJob.bootGen,
      compileGen: resetJob.compileGen,
      pa: paReset,
      va: paReset,
      triggerOff: 0,
      entries: new Uint32Array([0]),
      wasmLen: RUN_MODULE_BYTES.length,
      pageHash: 0x3333n,
      module: RUN_MODULE,
    });
    assert.equal(drainReadyCompiledJitUnits(), 0);

    // 4. Rust hash mismatch (-2) recycles slot immediately and releases reservation.
    registerRc = -2;
    requests.push([paHash, paHash]);
    pollJitRuntime(false);
    const hashJob = harness.sent.at(-1).msg;
    harness.deliver({
      type: JIT_MSG.COMPILED,
      jobId: hashJob.jobId,
      bootGen: hashJob.bootGen,
      compileGen: hashJob.compileGen,
      pa: paHash,
      va: paHash,
      triggerOff: 0,
      entries: new Uint32Array([0]),
      wasmLen: RUN_MODULE_BYTES.length,
      pageHash: 0x4444n,
      module: RUN_MODULE,
    });
    assert.equal(drainReadyCompiledJitUnits(), 0);
    assert.equal(st.jitImmediateFreeSlots.length, 1);
    assert.equal(st.jitReservedBytes, 0);
  });
});

test("worker crash requeues in-flight pages to inline fallback and cross-half offsets stay isolated", async () => {
  const pa1 = 0x40060000n;
  const pa1High = 0xffff800040060000n;
  const requests = [[pa1, pa1]];
  const exports = makeSnapshotExports(requests);
  const harness = createMockWorkerHarness();

  await withOffVcpuJit({ wasmExports: exports }, async () => {
    attachMockClient(harness);
    pollJitRuntime(false);
    assert.equal(st.jitOffVcpuActive, true);
    assert.equal(st.jitInFlightPages.size, 1);

    // Opposite VA half for same PA must NOT be falsely covered by low-half in-flight offset.
    requests.push([pa1, pa1High]);
    pollJitRuntime(false);
    assert.equal(st.jitDeferredOffsets.has(`${pa1}:1`), true, "high half must not collide with low half");

    // Crash the off-vCPU compiler worker mid-flight: pa1 low-half must requeue into jitDeferredOffsets!
    harness.crash(new Error("simulated worker crash"));
    assert.equal(st.jitOffVcpuActive, false);
    assert.equal(harness.isTerminated(), true);
    assert.equal(st.jitInFlightPages.size, 0);
    assert.equal(st.jitInFlightOffsets.size, 0);
    assert.equal(st.jitReservedBytes, 0);
    assert.equal(st.jitDeferredOffsets.has(`${pa1}:0`), true, "crashed job must requeue for inline fallback");

    // Next poll compiles BOTH the requeued low-half and high-half inline with zero stranded pages.
    pollJitRuntime(false);
    assert.equal(exports.inlineCalls, 2);
    while (st.jitInFlightPages.size > 0) await new Promise((r) => setImmediate(r));
    assert.equal(exports.registered.length, 2);
    assert.equal(st.jitReservedBytes, 0);
  });
});

test("multi-page COMPILE_BATCH transfers buffers directly, aging prevents starvation, and secondary clone fallback avoids null wasmBytes", async () => {
  const requests = [
    [0x40100000n, 0x40100000n],
    [0x40101000n, 0x40101000n],
    [0x40102000n, 0x40102000n],
  ];
  const exports = makeSnapshotExports(requests);
  const harness = createMockWorkerHarness();
  const secondaryMsgs = [];
  const secondaryWorkers = [
    {
      worker: {
        postMessage(msg) {
          if (msg.module instanceof WebAssembly.Module) {
            throw new Error("DataCloneError");
          }
          secondaryMsgs.push(msg);
        },
      },
    },
  ];

  await withOffVcpuJit({ wasmExports: exports, secondaryWorkers }, () => {
    attachMockClient(harness);
    pollJitRuntime(false);

    // INIT + 1 batched postMessage transferring 3 individual ArrayBuffers (zero second memcpy).
    assert.equal(harness.sent.length, 2);
    const batchCall = harness.sent[1];
    assert.equal(batchCall.msg.type, JIT_MSG.COMPILE_BATCH);
    assert.equal(batchCall.msg.jobs.length, 3);
    assert.equal(batchCall.transfer.length, 3);
    for (let i = 0; i < 3; i++) {
      assert.equal(batchCall.msg.jobs[i].codeBytes.byteLength, JIT_SNAPSHOT_PAGE_BYTES);
    }

    // Complete first job (module only, no wasmBytes): secondary clone failure must send skipInstall (never wasmBytes: null)
    // and notify compiler worker to disable module cloning.
    const j0 = batchCall.msg.jobs[0];
    harness.deliver({
      type: JIT_MSG.COMPILED,
      jobId: j0.jobId,
      bootGen: j0.bootGen,
      compileGen: j0.compileGen,
      pa: j0.pa,
      va: j0.va,
      triggerOff: j0.triggerOff,
      entries: new Uint32Array([0]),
      wasmLen: RUN_MODULE_BYTES.length,
      pageHash: 0x7777n,
      rustMs: 1.5,
      wasmCompileMs: 0.5,
      module: RUN_MODULE,
    });
    assert.equal(drainReadyCompiledJitUnits(), 1);
    assert.equal(secondaryMsgs.length, 1);
    assert.equal(secondaryMsgs[0].skipInstall, true);
    assert.equal("wasmBytes" in secondaryMsgs[0], false, "must never post wasmBytes: null");
    assert.ok(
      harness.sent.some((e) => e.msg.type === JIT_MSG.DISABLE_MODULE_CLONE),
      "must disable module cloning on compiler worker after secondary clone failure",
    );

    // Finish remaining 2 jobs.
    for (const j of batchCall.msg.jobs.slice(1)) {
      harness.deliver({ type: JIT_MSG.SKIPPED, jobId: j.jobId });
    }
    assert.equal(st.jitInFlightPages.size, 0);

    // Anti-starvation: seed 1 score-0 user page under a sustained full EL1 + evicted + multi-offset
    // backlog (static score 5) exceeding the per-slice cap; uncapped aging must launch it within bounded slices.
    const userPa = 0x40800000n;
    st.jitDeferredOffsets.set(`${userPa}:0`, { pa: userPa, va: userPa, offsets: [0], waitSlices: 0 });
    let launchedRound = -1;
    for (let round = 0; round < 12; round++) {
      for (let i = 0; i < JIT_MAX_COMPILES_PER_SLICE * 2; i++) {
        const el1Pa = 0x40900000n + BigInt((round * 32 + i) * 0x1000);
        const el1Va = 0xffff800000000000n | el1Pa;
        st.jitEvictedPas.add(el1Pa);
        st.jitDeferredOffsets.set(`${el1Pa}:1`, { pa: el1Pa, va: el1Va, offsets: [0, 0x20], waitSlices: 0 });
      }
      pollJitRuntime(false);
      const lastSent = harness.sent.at(-1).msg;
      const jobs = lastSent.type === JIT_MSG.COMPILE_BATCH ? lastSent.jobs : [lastSent];
      for (const j of jobs) harness.deliver({ type: JIT_MSG.SKIPPED, jobId: j.jobId });
      if (!st.jitDeferredOffsets.has(`${userPa}:0`)) {
        launchedRound = round;
        break;
      }
    }
    assert.ok(
      launchedRound >= 0 && launchedRound <= 10,
      `aged score-0 user page must launch in bounded slices under sustained backlog (round=${launchedRound})`,
    );
  });
});

test("fatal worker error quarantines offending jobId, rescues siblings past deferred cap, and enforces ABI version", async () => {
  const paPoison = 0x40b00000n;
  const paHealthy = 0x40b01000n;
  const requests = [
    [paPoison, paPoison],
    [paHealthy, paHealthy],
  ];
  const exports = makeSnapshotExports(requests);
  const harness = createMockWorkerHarness();

  await withOffVcpuJit({ wasmExports: exports }, () => {
    const client = attachMockClient(harness);
    pollJitRuntime(false);
    const batchJobs = harness.sent[1].msg.jobs;
    assert.equal(batchJobs.length, 2);
    const [poisonJob, healthyJob] = batchJobs;

    // Fill jitDeferredOffsets to JIT_MAX_REQUESTS_PER_POLL (32) BEFORE fatal fallback.
    for (let i = 0; i < JIT_MAX_REQUESTS_PER_POLL; i++) {
      const fillPa = 0x40c00000n + BigInt(i * 0x1000);
      st.jitDeferredOffsets.set(`${fillPa}:0`, { pa: fillPa, va: fillPa, offsets: [0], waitSlices: 0 });
    }
    assert.equal(st.jitDeferredOffsets.size, JIT_MAX_REQUESTS_PER_POLL);

    // Fatal ERROR referencing poisonJob.jobId must quarantine poisonJob (NOT requeue it),
    // increment jitCompileErrors, and rescue healthyJob into jitDeferredOffsets past the 32-group cap.
    harness.deliver({
      type: JIT_MSG.ERROR,
      jobId: poisonJob.jobId,
      fatal: true,
      message: "repeated trap",
    });
    assert.equal(client.state, "fallback");
    assert.equal(st.jitCompileErrors, 1);
    assert.equal(st.jitInFlightPages.size, 0);
    assert.equal(st.jitReservedBytes, 0);
    assert.equal(
      st.jitDeferredOffsets.has(`${paPoison}:0`),
      false,
      "offending fatal jobId must be quarantined and not requeued inline",
    );
    assert.equal(
      st.jitDeferredOffsets.has(`${paHealthy}:0`),
      true,
      "innocent sibling job must be rescued even when deferred map is already at cap",
    );
    assert.equal(st.jitDeferredOffsets.size, JIT_MAX_REQUESTS_PER_POLL + 1);
  });

  // Missing vm_kirito_abi_version (0) must fail closed and refuse to spawn the off-vCPU worker.
  const noAbiExports = makeSnapshotExports([]);
  delete noAbiExports.vm_kirito_abi_version;
  const harnessNoAbi = createMockWorkerHarness();
  await withOffVcpuJit({ wasmExports: noAbiExports }, () => {
    setJitCompilerClientForTest({ workerFactory: () => harnessNoAbi.worker });
    st.kiritoCompilerWasmUrl = "http://127.0.0.1:4173/kido_kirito_compiler.wasm";
    const started = initOffVcpuKiritoCompiler();
    assert.equal(started, false, "worker must not spawn when expectedAbiVersion === 0");
    assert.equal(harnessNoAbi.sent.length, 0);
    assert.equal(st.jitOffVcpuActive, false);
  });
});

test("same-page follow-up offsets wait for in-flight off-vCPU compile and throw paths roll back cleanly", async () => {
  const pa = 0x40200000n;
  const requests = [[pa, pa | 0x00n]];
  const exports = makeSnapshotExports(requests);
  const harness = createMockWorkerHarness();

  await withOffVcpuJit({ wasmExports: exports }, () => {
    attachMockClient(harness);
    pollJitRuntime(false);
    assert.equal(harness.sent.length, 2);
    assert.equal(st.jitInFlightPas.has(pa), true);

    requests.push([pa, pa | 0x40n], [pa, pa | 0x200n]);
    pollJitRuntime(false);
    assert.equal(harness.sent.length, 2, "must not launch duplicate parallel compile for same PA");

    const job1 = harness.sent[1].msg;
    harness.deliver({
      type: JIT_MSG.COMPILED,
      jobId: job1.jobId,
      bootGen: job1.bootGen,
      compileGen: job1.compileGen,
      pa,
      va: pa,
      triggerOff: 0,
      entries: new Uint32Array([0x00, 0x40]),
      wasmLen: RUN_MODULE_BYTES.length,
      pageHash: 0x8888n,
      module: RUN_MODULE,
    });
    pollJitRuntime(false);
    assert.equal(st.jitCompileCount, 1);
    assert.deepEqual(harness.sent[2].msg.offsets, [0x200]);
  });

  // Exception rollback on snapshot throw & register throw must leak zero claims, reservations, or slots.
  const snapThrowExports = makeSnapshotExports([[0x40210000n, 0x40210000n]], { throwOnSnapshot: true });
  const harnessSnap = createMockWorkerHarness();
  await withOffVcpuJit({ wasmExports: snapThrowExports }, () => {
    attachMockClient(harnessSnap);
    pollJitRuntime(false);
    assert.equal(st.jitInFlightPages.size, 0);
    assert.equal(st.jitInFlightPas.size, 0);
    assert.equal(st.jitReservedBytes, 0);
    assert.equal(st.jitCompileErrors, 1);
  });

  const regThrowExports = makeSnapshotExports([[0x40220000n, 0x40220000n]], { throwOnRegister: true });
  const harnessReg = createMockWorkerHarness();
  await withOffVcpuJit({ wasmExports: regThrowExports }, () => {
    attachMockClient(harnessReg);
    pollJitRuntime(false);
    const job = harnessReg.sent[1].msg;
    harnessReg.deliver({
      type: JIT_MSG.COMPILED,
      jobId: job.jobId,
      bootGen: job.bootGen,
      compileGen: job.compileGen,
      pa: job.pa,
      va: job.va,
      triggerOff: 0,
      entries: new Uint32Array([0]),
      wasmLen: RUN_MODULE_BYTES.length,
      pageHash: 0x9991n,
      module: RUN_MODULE,
    });
    assert.equal(drainReadyCompiledJitUnits(), 0);
    assert.equal(st.jitImmediateFreeSlots.length, 1, "throwing register must free allocated table slot");
    assert.equal(st.jitReservedBytes, 0);
    assert.equal(st.jitCompileErrors, 1);
  });
});

test("kirito-compiler-worker transparently re-instantiates after Wasm trap and degrades fatally after repeated traps", async () => {
  const trapMod = await WebAssembly.compile(buildTrapTestCompilerWasmBytes(0x10101));
  const savedSelf = globalThis.self;
  const posted = [];
  globalThis.self = {
    location: { href: "http://127.0.0.1:4173/kirito-compiler-worker.js", origin: "http://127.0.0.1:4173" },
    postMessage(msg) {
      posted.push(msg);
    },
    close() {},
  };

  try {
    await import(`../src/kirito-compiler-worker.js?trap=${Date.now()}`);
    await self.onmessage({
      data: {
        type: JIT_MSG.INIT,
        wasmModule: trapMod,
        bootGen: 1,
        compileGen: 1,
        expectedAbiVersion: 0x10101,
        maxPending: 8,
      },
    });
    assert.ok(posted.some((m) => m.type === JIT_MSG.READY && m.abiVersion === 0x10101));

    const code4k = new Uint8Array(JIT_SNAPSHOT_PAGE_BYTES);
    // Job 1 triggers trap (pa === 0x1ead0000n): must post non-fatal ERROR and re-instantiate cached Module.
    self.onmessage({
      data: {
        type: JIT_MSG.COMPILE,
        jobId: 1,
        bootGen: 1,
        compileGen: 1,
        pa: 0x1ead0000n,
        va: 0x1ead0000n,
        triggerOff: 0,
        offsets: [0],
        codeBytes: code4k.slice(),
        flags: KIRITO_FLAG_SMP,
        features: 0,
        sharedMemoryMaxPages: 65536,
      },
    });
    assert.ok(posted.some((m) => m.type === JIT_MSG.ERROR && m.jobId === 1 && m.fatal === false));

    // Job 2 with healthy PA must succeed on the transparently re-instantiated compiler instance!
    self.onmessage({
      data: {
        type: JIT_MSG.COMPILE,
        jobId: 2,
        bootGen: 1,
        compileGen: 1,
        pa: 0x40010000n,
        va: 0x40010000n,
        triggerOff: 0,
        offsets: [0],
        codeBytes: code4k.slice(),
        flags: KIRITO_FLAG_SMP,
        features: 0,
        sharedMemoryMaxPages: 65536,
      },
    });
    const deadline = Date.now() + 2000;
    while (!posted.some((m) => m.type === JIT_MSG.COMPILED && m.jobId === 2) && Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 5));
    }
    assert.ok(
      posted.some((m) => m.type === JIT_MSG.COMPILED && m.jobId === 2),
      "compiler worker must recover cleanly after a Wasm trap",
    );

    // 4 consecutive traps must escalate to fatal error so client falls back inline.
    for (let id = 10; id < 14; id++) {
      self.onmessage({
        data: {
          type: JIT_MSG.COMPILE,
          jobId: id,
          bootGen: 1,
          compileGen: 1,
          pa: 0x1ead0000n,
          va: 0x1ead0000n,
          triggerOff: 0,
          offsets: [0],
          codeBytes: code4k.slice(),
          flags: KIRITO_FLAG_SMP,
          features: 0,
          sharedMemoryMaxPages: 65536,
        },
      });
    }
    assert.ok(
      posted.some((m) => m.type === JIT_MSG.ERROR && m.fatal === true),
      "repeated traps must escalate to fatal fallback",
    );
  } finally {
    globalThis.self = savedSelf;
  }
});

test("kirito-compiler-worker blocks opaque null origin and compiles real ARM64 snapshots including PRFM", async (t) => {
  const candidates = [
    path.join(REPO_ROOT, "web", "public", "kido_kirito_compiler.wasm"),
    path.join(REPO_ROOT, "target", "wasm32-unknown-unknown", "release", "kido_kirito_wasm.wasm"),
  ];
  const wasmPath = candidates.find((p) => fs.existsSync(p));
  if (!wasmPath) {
    t.skip("kido_kirito_compiler.wasm not built yet");
    return;
  }

  // 1. Opaque "null" worker origin must fail closed on URL fetch.
  const savedSelf = globalThis.self;
  const opaquePosted = [];
  globalThis.self = {
    location: { href: "null", origin: "null" },
    postMessage(msg) {
      opaquePosted.push(msg);
    },
    close() {},
  };
  try {
    await import(`../src/kirito-compiler-worker.js?opaque=${Date.now()}`);
    await self.onmessage({
      data: {
        type: JIT_MSG.INIT,
        wasmUrl: "https://example.com/kido_kirito_compiler.wasm",
        bootGen: 1,
        compileGen: 1,
      },
    });
    assert.ok(opaquePosted.some((m) => m.type === JIT_MSG.ERROR && m.fatal === true));
  } finally {
    globalThis.self = savedSelf;
  }

  // 2. Real kido_kirito_compiler.wasm 4K (with immediate PRFM), 16K, DataCloneError, OOB/NaN batch, CANCEL_BOOT.
  const compilerBytes = fs.readFileSync(wasmPath);
  const compilerMod = await WebAssembly.compile(compilerBytes);
  const posted = [];
  let rejectNextModuleClone = false;

  globalThis.self = {
    location: { href: "http://127.0.0.1:4173/kirito-compiler-worker.js", origin: "http://127.0.0.1:4173" },
    postMessage(msg) {
      if (rejectNextModuleClone && msg?.module instanceof WebAssembly.Module) {
        rejectNextModuleClone = false;
        throw new Error("DataCloneError");
      }
      posted.push(msg);
    },
    close() {},
  };

  try {
    await import(`../src/kirito-compiler-worker.js?real=${Date.now()}`);

    // Include immediate PRFM PLDL1KEEP, [x0] with no other memory ops to cover immediate PRFM end-to-end in Wasm.
    const code4k = new Uint8Array(JIT_SNAPSHOT_PAGE_BYTES);
    const dv = new DataView(code4k.buffer);
    dv.setUint32(0, 0xf9800000, true); // prfm pldl1keep, [x0]
    dv.setUint32(4, 0xd2800540, true); // mov x0, #42
    dv.setUint32(8, 0xd65f03c0, true); // ret

    const initPromise = self.onmessage({
      data: {
        type: JIT_MSG.INIT,
        wasmModule: compilerMod,
        bootGen: 1,
        compileGen: 1,
        maxPending: 16,
      },
    });
    self.onmessage({
      data: {
        type: JIT_MSG.COMPILE,
        jobId: 1,
        bootGen: 1,
        compileGen: 1,
        pa: 0x40010000n,
        va: 0xffff800000010000n,
        triggerOff: 0,
        offsets: [0],
        codeBytes: code4k.slice(),
        flags: KIRITO_FLAG_SMP | KIRITO_FLAG_MEMORY64,
        features: 1,
        sharedMemoryMaxPages: 131072,
      },
    });
    await initPromise;

    const deadline = Date.now() + 2000;
    while (!posted.some((m) => m.type === JIT_MSG.COMPILED && m.jobId === 1) && Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 5));
    }
    const readyMsg = posted.find((m) => m.type === JIT_MSG.READY);
    assert.ok(readyMsg && readyMsg.abiVersion > 0, "READY must report non-zero kirito_abi_version");
    const reply1 = posted.find((m) => m.type === JIT_MSG.COMPILED && m.jobId === 1);
    assert.ok(reply1, "worker must emit compiled Wasm64 SMP module for immediate PRFM block");
    assert.ok(reply1.module instanceof WebAssembly.Module);
    assert.equal(reply1.pageHash & 1n, 0n);
    assert.equal(reply1.used16k, false);

    // 16 KiB SMP region + DataCloneError wasmBytes fallback.
    const region16k = new Uint8Array(JIT_SNAPSHOT_REGION_16K_BYTES);
    const rdv = new DataView(region16k.buffer);
    rdv.setUint32(0, 0x14000400, true); // b +0x1000
    rdv.setUint32(0x1000, 0xd2800020, true); // mov x0, #1
    rdv.setUint32(0x1004, 0xd65f03c0, true); // ret
    rejectNextModuleClone = true;

    self.onmessage({
      data: {
        type: JIT_MSG.COMPILE,
        jobId: 2,
        bootGen: 1,
        compileGen: 1,
        pa: 0x40020000n,
        va: 0xffff800000020000n,
        triggerOff: 0,
        offsets: [0],
        codeBytes: region16k,
        flags: KIRITO_FLAG_SMP | KIRITO_FLAG_MEMORY64 | KIRITO_FLAG_TG_16K | KIRITO_FLAG_ALLOW_16K_REGION,
        features: 1,
        sharedMemoryMaxPages: 131072,
      },
    });
    const deadline2 = Date.now() + 2000;
    while (!posted.some((m) => m.type === JIT_MSG.COMPILED && m.jobId === 2) && Date.now() < deadline2) {
      await new Promise((r) => setTimeout(r, 5));
    }
    const reply2 = posted.find((m) => m.type === JIT_MSG.COMPILED && m.jobId === 2);
    assert.ok(reply2);
    assert.equal(reply2.used16k, true);
    assert.equal(reply2.pageHash & 1n, 1n);
    assert.ok(reply2.wasmBytes instanceof Uint8Array);
    assert.equal(WebAssembly.validate(reply2.wasmBytes), true);

    // COMPILE_BATCH rejects OOB and NaN slices cleanly with SKIPPED.
    self.onmessage({
      data: {
        type: JIT_MSG.COMPILE_BATCH,
        buffer: new ArrayBuffer(JIT_SNAPSHOT_PAGE_BYTES),
        jobs: [
          {
            jobId: 4,
            bootGen: 1,
            compileGen: 1,
            pa: 0x40040000n,
            va: 0x40040000n,
            triggerOff: 0,
            offsets: [0],
            byteOffset: 2048,
            byteLength: JIT_SNAPSHOT_PAGE_BYTES,
            flags: KIRITO_FLAG_SMP,
            features: 1,
            sharedMemoryMaxPages: 65536,
          },
          {
            jobId: 5,
            bootGen: 1,
            compileGen: 1,
            pa: 0x40050000n,
            va: 0x40050000n,
            triggerOff: 0,
            offsets: [0],
            byteOffset: Number.NaN,
            byteLength: JIT_SNAPSHOT_PAGE_BYTES,
            flags: KIRITO_FLAG_SMP,
            features: 1,
            sharedMemoryMaxPages: 65536,
          },
        ],
      },
    });
    assert.ok(posted.some((m) => m.type === JIT_MSG.SKIPPED && m.jobId === 4));
    assert.ok(posted.some((m) => m.type === JIT_MSG.SKIPPED && m.jobId === 5));

    // CANCEL_BOOT immediately skips stale jobs.
    self.onmessage({ data: { type: JIT_MSG.CANCEL_BOOT, bootGen: 2, compileGen: 1 } });
    self.onmessage({
      data: {
        type: JIT_MSG.COMPILE,
        jobId: 3,
        bootGen: 1,
        compileGen: 1,
        pa: 0x40030000n,
        va: 0x40030000n,
        triggerOff: 0,
        offsets: [0],
        codeBytes: code4k.slice(),
        flags: KIRITO_FLAG_SMP,
        features: 1,
        sharedMemoryMaxPages: 65536,
      },
    });
    assert.ok(posted.some((m) => m.type === JIT_MSG.SKIPPED && m.jobId === 3));

    self.onmessage({ data: { type: JIT_MSG.STOP } });
  } finally {
    globalThis.self = savedSelf;
  }
});
