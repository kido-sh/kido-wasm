#!/usr/bin/env node
import assert from "node:assert/strict";

import {
  KMTL_CMD,
  WEBGPU_FEATURE_SUBGROUPS,
  WEBGPU_FEATURE_SUBGROUP_MATRIX,
  WEBGPU_MATRIX_TIER,
  WebGpuMetalBridge,
  decodeKmtlCmdStream,
  formatWebGpuTierLabel,
  probeAdapterCapabilities,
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

// 3-tier WebGPU capability probe: T0 > T1 (minSubgroupSize >= 32) > T2 baseline.
const t0 = probeAdapterCapabilities({
  features: new Set([WEBGPU_FEATURE_SUBGROUP_MATRIX, WEBGPU_FEATURE_SUBGROUPS]),
  limits: { minSubgroupSize: 32 },
});
assert.equal(t0.tier, WEBGPU_MATRIX_TIER.SUBGROUP_MATRIX);
assert.equal(t0.tierCode, "T0");
assert.equal(t0.tierLabel, "WebGPU | Matrix T0");
assert.deepEqual(t0.requiredFeatures, [WEBGPU_FEATURE_SUBGROUP_MATRIX, WEBGPU_FEATURE_SUBGROUPS]);

const t1 = probeAdapterCapabilities({
  features: new Set([WEBGPU_FEATURE_SUBGROUPS]),
  limits: { minSubgroupSize: 32 },
});
assert.equal(t1.tier, WEBGPU_MATRIX_TIER.SUBGROUPS);
assert.equal(t1.tierCode, "T1");
assert.equal(t1.tierLabel, "WebGPU | Subgroups T1");
assert.equal(t1.narrowSubgroup, false);

// Intel / narrow-subgroup GPUs (minSubgroupSize < 32) must safely fall back to Tier 2 Baseline.
const t2Narrow = probeAdapterCapabilities({
  features: new Set([WEBGPU_FEATURE_SUBGROUPS]),
  limits: { minSubgroupSize: 16 },
});
assert.equal(t2Narrow.tier, WEBGPU_MATRIX_TIER.BASELINE);
assert.equal(t2Narrow.tierCode, "T2");
assert.equal(t2Narrow.tierLabel, "WebGPU | Baseline T2");
assert.equal(t2Narrow.narrowSubgroup, true);
assert.deepEqual(t2Narrow.requiredFeatures, []);

const t2Plain = probeAdapterCapabilities({
  features: new Set(),
  limits: {},
});
assert.equal(t2Plain.tier, WEBGPU_MATRIX_TIER.BASELINE);
assert.equal(t2Plain.narrowSubgroup, false);
assert.equal(formatWebGpuTierLabel(null), "WebGPU | Unavailable");

// Verify WebGpuMetalBridge.create fallback ladder (T0 fails -> falls back to T1) + 1024 limits request.
const requestedDescs = [];
const mockGpu = {
  async requestAdapter() {
    return {
      info: { description: "Apple M5 Max" },
      features: new Set([WEBGPU_FEATURE_SUBGROUP_MATRIX, WEBGPU_FEATURE_SUBGROUPS]),
      limits: {
        minSubgroupSize: 32,
        maxComputeInvocationsPerWorkgroup: 1024,
        maxComputeWorkgroupSizeX: 1024,
        maxComputeWorkgroupSizeY: 1024,
        maxComputeWorkgroupStorageSize: 32768,
      },
      async requestDevice(desc) {
        requestedDescs.push(desc);
        if (desc?.requiredFeatures?.includes(WEBGPU_FEATURE_SUBGROUP_MATRIX)) {
          throw new Error("experimental subgroup matrix disabled");
        }
        const dev = makeMockDevice(32768);
        dev.features = new Set(desc?.requiredFeatures || []);
        dev.limits.minSubgroupSize = 32;
        dev.limits.maxComputeInvocationsPerWorkgroup = 1024;
        dev.limits.maxComputeWorkgroupSizeX = 1024;
        return dev;
      },
    };
  },
};

const registeredLibs = new Map();
const cachedCompileCalls = [];
const telemetryEvents = [];
const tieredBridge = await WebGpuMetalBridge.create(
  () => shm,
  () => {
    throw new Error("should use cached compileLibraryKernelFn instead of raw compileMetallibFn");
  },
  () => {
    throw new Error("should use registerLibraryFn instead of raw listKernelsFn");
  },
  {
    gpu: mockGpu,
    registerLibraryFn: (handle, bytes) => {
      registeredLibs.set(handle, bytes.byteLength);
      return new TextEncoder().encode("steel_gemm_fused_nn\0");
    },
    unregisterLibraryFn: (handle) => {
      registeredLibs.delete(handle);
    },
    compileLibraryKernelFn: (libHandle, fnName, wgSize, constants, dynamicTgBytes, matrixTier) => {
      cachedCompileCalls.push({
        libHandle,
        fnName,
        wgSize: [...wgSize],
        constants,
        dynamicTgBytes,
        matrixTier,
      });
      return {
        entryPoint: fnName,
        workgroupSize: [...wgSize],
        wgsl: `@compute @workgroup_size(${wgSize.join(",")}) fn ${fnName}() {}`,
        bindings: [],
      };
    },
    onKernelCompiled: (ev) => telemetryEvents.push(ev),
  },
);

assert.equal(tieredBridge.tier, WEBGPU_MATRIX_TIER.SUBGROUPS);
assert.equal(tieredBridge.tierCode, "T1");
assert.equal(tieredBridge.tierLabel, "WebGPU | Subgroups T1");
assert.equal(requestedDescs.length, 2);
assert.equal(requestedDescs[0].requiredLimits.maxComputeInvocationsPerWorkgroup, 1024);
assert.equal(tieredBridge.getDeviceLimits().minBufAlign, 1);

tieredBridge.createLibraryData(10n, new Uint8Array([0x4d, 0x54, 0x4c, 0x42, 0x01]));
assert.equal(registeredLibs.get(10n), 5);
const fc = [{ index: 100, dataType: 53, bytes: new Uint8Array([1]) }];
tieredBridge.createFunction(11n, 10n, "steel_gemm_fused_nn", fc);
tieredBridge.createComputePipeline(12n, 11n, 1024);
await tieredBridge.commit([
  { op: KMTL_CMD.BEGIN_COMPUTE },
  { op: KMTL_CMD.SET_PIPELINE, psoHandle: 12n },
  { op: KMTL_CMD.DISPATCH_THREADGROUPS, groups: [2, 2, 1], tgsz: [32, 2, 2] },
  { op: KMTL_CMD.END_ENCODER },
]);

assert.equal(cachedCompileCalls.length, 2);
assert.equal(cachedCompileCalls[1].libHandle, 10n);
assert.equal(cachedCompileCalls[1].matrixTier, WEBGPU_MATRIX_TIER.SUBGROUPS);
assert.equal(cachedCompileCalls[1].constants.length, 1);
assert.equal(cachedCompileCalls[1].constants[0].index, 100);
assert.equal(telemetryEvents.length, 1);
assert.equal(telemetryEvents[0].name, "steel_gemm_fused_nn");
assert.equal(telemetryEvents[0].tierCode, "T1");

tieredBridge.destroyLibrary(10n);
assert.equal(registeredLibs.has(10n), false);

console.log(
  "web/test/webgpu-metal-bridge.test.mjs: SET_TG_MEM, 3-tier probing, fallback, cached metallib, and telemetry tests PASSED",
);
