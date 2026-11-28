#!/usr/bin/env node
import assert from "node:assert/strict";

import {
  KMTL_CMD,
  WebGpuMetalBridge,
  decodeKmtlCmdStream,
} from "../src/webgpu-metal-bridge.js";

if (typeof globalThis.GPUBufferUsage === "undefined") {
  globalThis.GPUBufferUsage = {
    MAP_READ: 0x0001,
    COPY_SRC: 0x0004,
    COPY_DST: 0x0008,
    STORAGE: 0x0080,
  };
}
if (typeof globalThis.GPUMapMode === "undefined") {
  globalThis.GPUMapMode = { READ: 0x0001 };
}

function concatBytes(parts) {
  const total = parts.reduce((acc, p) => acc + p.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function encodeSimpleCmd(op) {
  const buf = new Uint8Array(8);
  const view = new DataView(buf.buffer);
  view.setUint16(0, op, true);
  view.setUint32(4, 8, true);
  return buf;
}

function encodeSetPipeline(psoHandle) {
  const buf = new Uint8Array(16);
  const view = new DataView(buf.buffer);
  view.setUint16(0, KMTL_CMD.SET_PIPELINE, true);
  view.setUint32(4, 16, true);
  view.setBigUint64(8, psoHandle, true);
  return buf;
}

function encodeSetTgMem(slot, length) {
  const buf = new Uint8Array(16);
  const view = new DataView(buf.buffer);
  view.setUint16(0, KMTL_CMD.SET_TG_MEM, true);
  view.setUint32(4, 16, true);
  view.setUint32(8, slot >>> 0, true);
  view.setUint32(12, length >>> 0, true);
  return buf;
}

function encodeDispatchThreadgroups(groups, tgsz) {
  const buf = new Uint8Array(56);
  const view = new DataView(buf.buffer);
  view.setUint16(0, KMTL_CMD.DISPATCH_THREADGROUPS, true);
  view.setUint32(4, 56, true);
  view.setBigUint64(8, BigInt(groups[0]), true);
  view.setBigUint64(16, BigInt(groups[1]), true);
  view.setBigUint64(24, BigInt(groups[2]), true);
  view.setBigUint64(32, BigInt(tgsz[0]), true);
  view.setBigUint64(40, BigInt(tgsz[1]), true);
  view.setBigUint64(48, BigInt(tgsz[2]), true);
  return buf;
}

function makeMockDevice(maxComputeWorkgroupStorageSize = 32768) {
  const dispatches = [];
  return {
    dispatches,
    limits: {
      maxBufferSize: 64 * 1024 * 1024,
      maxStorageBufferBindingSize: 64 * 1024 * 1024,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupSizeY: 256,
      maxComputeWorkgroupSizeZ: 64,
      maxComputeWorkgroupStorageSize,
      minStorageBufferOffsetAlignment: 256,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    pushErrorScope() {},
    async popErrorScope() {
      return null;
    },
    createShaderModule({ code }) {
      return { code };
    },
    async createComputePipelineAsync({ label, compute }) {
      return {
        label,
        code: compute.module.code,
        getBindGroupLayout() {
          return {};
        },
      };
    },
    createBindGroup({ entries }) {
      return { entries };
    },
    createCommandEncoder() {
      return {
        beginComputePass() {
          let boundPipeline = null;
          return {
            setPipeline(p) {
              boundPipeline = p;
            },
            setBindGroup() {},
            dispatchWorkgroups(x, y, z) {
              dispatches.push({ pipeline: boundPipeline, groups: [x, y, z] });
            },
            end() {},
          };
        },
        finish() {
          return {};
        },
      };
    },
    queue: {
      writeBuffer() {},
      submit() {},
    },
  };
}

const shm = new Uint8Array(65536);
const device = makeMockDevice(32768);
const compileCalls = [];

const bridge = new WebGpuMetalBridge(
  device,
  "Mock WebGPU",
  () => shm,
  (_libBytes, fnName, wgSize, _consts, dynamicTgBytes) => {
    compileCalls.push({ fnName, wgSize: [...wgSize], dynamicTgBytes });
    return {
      entryPoint: fnName,
      wgsl: `@compute @workgroup_size(${wgSize.join(",")}) fn ${fnName}() {} // tg=${dynamicTgBytes}`,
      bindings: [],
    };
  },
  () => new TextEncoder().encode("rmsnorm\0"),
);

assert.equal(bridge.getDeviceLimits().maxTgMem, 32768);

bridge.createLibraryData(1n, new Uint8Array([0x4d, 0x54, 0x4c, 0x42]));
bridge.createFunction(2n, 1n, "rmsnorm", []);
bridge.createComputePipeline(3n, 2n, 256);

// CreateFunction probe passes dynamicTgBytes === 0.
assert.equal(compileCalls.length, 1);
assert.equal(compileCalls[0].dynamicTgBytes, 0);
compileCalls.length = 0;

// Encode a command stream exercising:
// 1. Dispatch with no SET_TG_MEM -> dynamicTgBytes = 0 (compile #1)
// 2. SET_TG_MEM(0, 128) + dispatch -> dynamicTgBytes = 128 (compile #2)
// 3. Repeat dispatch with same SET_TG_MEM -> cache hit (no compile)
// 4. SET_TG_MEM(1, 512) + dispatch -> max(128, 512) = 512 (compile #3)
// 5. SET_TG_MEM(1, 0) + dispatch -> back to 128 -> cache hit (no compile)
// 6. END_ENCODER + BEGIN_COMPUTE clears tgMemLengths -> back to 0 -> cache hit (no compile)
const rawStream = concatBytes([
  encodeSimpleCmd(KMTL_CMD.BEGIN_COMPUTE),
  encodeSetPipeline(3n),
  encodeDispatchThreadgroups([4, 1, 1], [64, 1, 1]),
  encodeSetTgMem(0, 128),
  encodeDispatchThreadgroups([4, 1, 1], [64, 1, 1]),
  encodeDispatchThreadgroups([8, 1, 1], [64, 1, 1]),
  encodeSetTgMem(1, 512),
  encodeDispatchThreadgroups([4, 1, 1], [64, 1, 1]),
  encodeSetTgMem(1, 0),
  encodeDispatchThreadgroups([4, 1, 1], [64, 1, 1]),
  encodeSimpleCmd(KMTL_CMD.END_ENCODER),
  encodeSimpleCmd(KMTL_CMD.BEGIN_COMPUTE),
  encodeSetPipeline(3n),
  encodeDispatchThreadgroups([2, 1, 1], [64, 1, 1]),
  encodeSimpleCmd(KMTL_CMD.END_ENCODER),
]);

const decoded = decodeKmtlCmdStream(rawStream);
await bridge.commit(decoded);

assert.deepEqual(
  compileCalls.map((c) => c.dynamicTgBytes),
  [0, 128, 512],
  "pipeline cache must compile once per distinct (wgSize, dynamicTgBytes)",
);
assert.equal(device.dispatches.length, 6);
assert.deepEqual(
  device.dispatches.map((d) => d.pipeline.code.split("tg=")[1]),
  ["0", "128", "128", "512", "128", "0"],
);

// Reject SET_TG_MEM exceeding device limit (32768).
await assert.rejects(
  () =>
    bridge.commit([
      { op: KMTL_CMD.BEGIN_COMPUTE },
      { op: KMTL_CMD.SET_TG_MEM, slot: 0, length: 49152 },
      { op: KMTL_CMD.END_ENCODER },
    ]),
  /SetTgMem length exceeds 32768/,
);

console.log(
  "web/test/webgpu-metal-bridge.test.mjs: SET_TG_MEM sizing, caching, and encoder reset tests PASSED",
);
