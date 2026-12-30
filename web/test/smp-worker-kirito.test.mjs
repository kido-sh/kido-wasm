import test from "node:test";
import assert from "node:assert/strict";

// (module (func (export "run")))
const RUN_MODULE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 4, 1, 96, 0, 0, 3, 2, 1, 0, 7, 7, 1, 3, 114, 117, 110, 0, 0, 10,
  4, 1, 2, 0, 11,
]);
// (module (table (export "__indirect_function_table") 1 funcref)
//         (func (export "vm_smp_worker_step") (param i32 i32 i32 i32) (result i32) i32.const 0))
const name = (s) => [s.length, ...new TextEncoder().encode(s)];
const section = (id, payload) => [id, payload.length, ...payload];
const VM_MODULE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0,
  ...section(1, [1, 0x60, 4, 0x7f, 0x7f, 0x7f, 0x7f, 1, 0x7f]),
  ...section(3, [1, 0]),
  ...section(4, [1, 0x70, 0, 1]),
  ...section(7, [
    2,
    ...name("__indirect_function_table"), 1, 0,
    ...name("vm_smp_worker_step"), 0, 0,
  ]),
  ...section(10, [1, 4, 0, 0x41, 0, 0x0b]),
]);
const GENERATION = 3;

test("kirito-release clears retired slots but never one reused by a later install", async () => {
  const saved = { MessageChannel: globalThis.MessageChannel, self: globalThis.self };
  const realInstantiate = WebAssembly.instantiate;
  const posted = [];
  globalThis.MessageChannel = undefined;
  globalThis.self = { postMessage: (m) => posted.push(m), close() {} };
  const send = (msg) => self.onmessage({ data: { generation: GENERATION, ...msg } });
  const install = (slot, pa, code) => send({ type: "kirito-install", slot, pa, va: pa, ...code });
  const runModule = new WebAssembly.Module(RUN_MODULE);

  let table = null;
  let onByteInstall = null;
  WebAssembly.instantiate = async (source, imports) => {
    const result = await realInstantiate(source, imports);
    if (result.exports) {
      table = result.exports.__indirect_function_table;
    } else {
      onByteInstall?.();
    }
    return result;
  };

  try {
    await import("../src/smp-worker.js");
    // Slot 1 is retired while this worker is still starting, then reused by an install that
    // arrives while the first install is being awaited.
    onByteInstall = () => install(1, 0x2000n, { module: runModule });
    const ready = self.onmessage({
      data: {
        type: "init",
        vcpuId: 1,
        generation: GENERATION,
        memory: new WebAssembly.Memory({ initial: 1 }),
        wasmModule: new WebAssembly.Module(VM_MODULE),
        jitTableBase: 1,
        jitTableCapacity: 4,
        jitEntriesPtr: 1024,
      },
    });
    install(1, 0x1000n, { wasmBytes: RUN_MODULE });
    send({ type: "kirito-invalidate", pa: 0x1000n, slots: [1] });
    send({ type: "kirito-release", slots: [1] });
    await ready;
    assert.deepEqual(posted, [{ type: "ready", vcpuId: 1, generation: GENERATION }]);
    assert.equal(typeof table.get(1), "function");

    install(2, 0x3000n, { module: runModule });
    assert.equal(typeof table.get(2), "function");
    send({ type: "kirito-release", slots: [1, 2], generation: GENERATION - 1 });
    assert.equal(typeof table.get(2), "function", "stale generation must be ignored");
    send({ type: "kirito-release", slots: [0, 2, 99] });
    assert.equal(table.get(2), null);
  } finally {
    self.onmessage?.({ data: { type: "stop" } });
    WebAssembly.instantiate = realInstantiate;
    globalThis.MessageChannel = saved.MessageChannel;
    globalThis.self = saved.self;
  }
});
