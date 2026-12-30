/* Wasm binary section encoders and zero-JS-crossing JIT table self-test. */

import { alignUpPtr, tableLength, tableSet, toPtr } from "../../wasm64-abi.js";
import { WASM_OP, st, textEncoder } from "../state.js";
import { allocJitSlot, freeJitSlot } from "./slot-pool.js";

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
      dv.setBigUint64(0, 42n, true);
      dv.setBigUint64(16, livePc, true);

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
