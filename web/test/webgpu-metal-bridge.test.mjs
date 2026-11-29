#!/usr/bin/env node
import assert from "node:assert/strict";

import {
  DIRTY_CHUNK_BYTES,
  KMTL_CMD,
  WEBGPU_FEATURE_SUBGROUPS,
  WEBGPU_FEATURE_SUBGROUP_MATRIX,
  WEBGPU_MATRIX_TIER,
  WebGpuMetalBridge,
  computeChunkHash64,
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

// Verify MSB-safe 64-bit chunk hash rejects cancelling sign-bit flips.
{
  const words = new Uint32Array(32);
  const hA = new Uint32Array(2);
  const hB = new Uint32Array(2);
  computeChunkHash64(words, 0, words.length, hA);
  words[0] ^= 0x80000000;
  words[4] ^= 0x80000000;
  computeChunkHash64(words, 0, words.length, hB);
  assert.ok(hA[0] !== hB[0] || hA[1] !== hB[1], "MSB double-flip must change 64-bit chunk hash");
}

// Comprehensive Top-3 WebGPU ROI unit tests:
// 1. Hot-path pushErrorScope/popErrorScope gating (default off vs debugValidation on)
// 2. Coalesced pooled staging readbacks + Promise.all parallel mapping + partial range copy
// 3. Per-chunk dirty-tracking skipping redundant writeBuffer uploads + invalidation on mutation
{
  const roiShm = new Uint8Array(128 * 1024);
  const telemetry = {
    errorScopePushes: [],
    errorScopePops: 0,
    writeBuffers: [],
    copies: [],
    submits: 0,
    mapAsyncCalls: 0,
    mapAsyncInFlight: 0,
    mapAsyncMaxConcurrent: 0,
    stagingCreated: 0,
    stagingDestroyed: 0,
    nextPopError: null,
  };
  const nextDispatchWrites = new Map();

  const roiDevice = {
    limits: {
      maxBufferSize: 64 * 1024 * 1024,
      maxStorageBufferBindingSize: 64 * 1024 * 1024,
      maxUniformBufferBindingSize: 65536,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupSizeY: 256,
      maxComputeWorkgroupSizeZ: 64,
      maxComputeWorkgroupStorageSize: 32768,
      minStorageBufferOffsetAlignment: 256,
      minUniformBufferOffsetAlignment: 256,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    pushErrorScope(filter) {
      telemetry.errorScopePushes.push(filter);
    },
    async popErrorScope() {
      telemetry.errorScopePops++;
      const err = telemetry.nextPopError;
      telemetry.nextPopError = null;
      return err;
    },
    createShaderModule({ code }) {
      return { code };
    },
    createBindGroupLayout(desc) {
      return { desc };
    },
    createPipelineLayout(desc) {
      return { desc };
    },
    async createComputePipelineAsync({ label }) {
      return { label, getBindGroupLayout: () => ({}) };
    },
    createBindGroup({ entries }) {
      return { entries };
    },
    createBuffer({ label, size, usage }) {
      const data = new Uint8Array(size);
      const isStaging = Boolean(usage & GPUBufferUsage.MAP_READ);
      if (isStaging) telemetry.stagingCreated++;
      return {
        label,
        size,
        usage,
        _data: data,
        async mapAsync(_mode, _off, _len) {
          telemetry.mapAsyncCalls++;
          telemetry.mapAsyncInFlight++;
          if (telemetry.mapAsyncInFlight > telemetry.mapAsyncMaxConcurrent) {
            telemetry.mapAsyncMaxConcurrent = telemetry.mapAsyncInFlight;
          }
          // Yield a microtask tick so Promise.all concurrency is observable.
          await Promise.resolve();
          await Promise.resolve();
          telemetry.mapAsyncInFlight--;
        },
        getMappedRange(off = 0, len = size) {
          return data.buffer.slice(off, off + len);
        },
        unmap() {},
        destroy() {
          if (isStaging) telemetry.stagingDestroyed++;
        },
      };
    },
    createCommandEncoder() {
      const ops = [];
      return {
        beginComputePass() {
          let boundBg = null;
          return {
            setPipeline() {},
            setBindGroup(_idx, bg) {
              boundBg = bg;
            },
            dispatchWorkgroups() {
              const entries = boundBg?.entries || [];
              ops.push(() => {
                for (const e of entries) {
                  const fn = nextDispatchWrites.get(e.binding);
                  if (fn && e.resource?.buffer?._data) {
                    fn(e.resource.buffer._data, e.resource.offset || 0, e.resource.size || e.resource.buffer.size);
                  }
                }
              });
            },
            end() {},
          };
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, len) {
          telemetry.copies.push({ srcLabel: src.label, srcOff, dstLabel: dst.label, dstOff, len });
          ops.push(() => {
            dst._data.set(src._data.subarray(srcOff, srcOff + len), dstOff);
          });
        },
        finish() {
          return { ops };
        },
      };
    },
    queue: {
      writeBuffer(buf, off, data) {
        telemetry.writeBuffers.push({ label: buf.label, off, len: data.byteLength });
        buf._data.set(data, off);
      },
      submit(cbs) {
        telemetry.submits++;
        for (const cb of cbs) {
          for (const op of cb.ops || []) op();
        }
      },
    },
  };

  const roiBridge = new WebGpuMetalBridge(
    roiDevice,
    "Mock ROI WebGPU",
    () => roiShm,
    (_lib, fnName) => ({
      entryPoint: fnName,
      wgsl: `@compute @workgroup_size(1) fn ${fnName}() {}`,
      bindings: [
        { kind: "buffer", group: 0, binding: 0, readOnly: true, atomic: false },
        { kind: "buffer", group: 0, binding: 1, readOnly: false, atomic: false },
        { kind: "buffer", group: 0, binding: 2, readOnly: false, atomic: false },
        { kind: "buffer", group: 0, binding: 3, readOnly: true, atomic: false },
      ],
    }),
    () => new TextEncoder().encode("roi_k\0"),
  );

  // Buffer 1: 32 KiB (2 dirty chunks) read-only weights.
  // Buffer 2: 32 KiB (2 dirty chunks) writable output A (bound at offset 16384 -> partial readback!).
  // Buffer 3: 4 KiB writable output B.
  await roiBridge.createBuffer(1n, 0, DIRTY_CHUNK_BYTES * 2);
  await roiBridge.createBuffer(2n, DIRTY_CHUNK_BYTES * 2, DIRTY_CHUNK_BYTES * 2);
  await roiBridge.createBuffer(3n, DIRTY_CHUNK_BYTES * 4, 4096);
  // Default debugValidation=false: small createBuffer must NOT push out-of-memory error scopes!
  assert.equal(telemetry.errorScopePushes.length, 0);

  roiBridge.createLibraryData(1n, new Uint8Array([0x4d, 0x54, 0x4c, 0x42]));
  roiBridge.createFunction(2n, 1n, "roi_k", []);
  roiBridge.createComputePipeline(3n, 2n, 64);

  // Fill buffer 1 with deterministic weights.
  for (let i = 0; i < DIRTY_CHUNK_BYTES * 2; i++) roiShm[i] = (i * 31 + 5) & 0xff;

  // Simulate GPU kernel writing pattern into binding 1 (buf 2 @ 16384) and binding 2 (buf 3 @ 0).
  nextDispatchWrites.set(1, (bufData, off) => {
    bufData[off] = 0xde;
    bufData[off + 1] = 0xad;
    bufData[off + 2] = 0xbe;
    bufData[off + 3] = 0xef;
  });
  nextDispatchWrites.set(2, (bufData, off) => {
    bufData[off] = 0xca;
    bufData[off + 1] = 0xfe;
    bufData[off + 2] = 0xba;
    bufData[off + 3] = 0xbe;
  });

  const makeDispatchCmds = (buf2Off = DIRTY_CHUNK_BYTES) => [
    { op: KMTL_CMD.BEGIN_COMPUTE },
    { op: KMTL_CMD.SET_PIPELINE, psoHandle: 3n },
    { op: KMTL_CMD.SET_BUFFER, slot: 0, bufHandle: 1n, offset: 0 },
    { op: KMTL_CMD.SET_BUFFER, slot: 1, bufHandle: 2n, offset: buf2Off },
    { op: KMTL_CMD.SET_BUFFER, slot: 2, bufHandle: 3n, offset: 0 },
    { op: KMTL_CMD.SET_BYTES, slot: 3, data: new Uint8Array([1, 2, 3, 4]) },
    { op: KMTL_CMD.DISPATCH_THREADGROUPS, groups: [1, 1, 1], tgsz: [1, 1, 1] },
    { op: KMTL_CMD.END_ENCODER },
  ];

  // Commit #1 (cold pipeline compile + initial uploads + coalesced readback).
  await roiBridge.commit(makeDispatchCmds());
  // Only pipeline compile pushed a validation error scope (hot-path commit pushed ZERO!).
  assert.deepEqual(telemetry.errorScopePushes, ["validation"]);
  assert.equal(telemetry.errorScopePops, 1);
  // Both writable buffers (2n @ 16384..32768 + 3n @ 0..4096) coalesced into 1 single mapAsync!
  assert.equal(telemetry.mapAsyncCalls, 1);
  assert.equal(telemetry.stagingCreated, 1);
  assert.equal(telemetry.stagingDestroyed, 0, "staging buffer must be pooled, not destroyed");
  // Partial readback copied only 16 KiB of 32 KiB buffer 2 + 4 KiB of buffer 3!
  const copy2 = telemetry.copies.find((c) => c.srcLabel === "kmtl-buf-2");
  assert.equal(copy2.srcOff, DIRTY_CHUNK_BYTES);
  assert.equal(copy2.len, DIRTY_CHUNK_BYTES);
  assert.equal(roiShm[DIRTY_CHUNK_BYTES * 3 + 0], 0xde);
  assert.equal(roiShm[DIRTY_CHUNK_BYTES * 3 + 3], 0xef);
  assert.equal(roiShm[DIRTY_CHUNK_BYTES * 4 + 0], 0xca);
  assert.equal(roiShm[DIRTY_CHUNK_BYTES * 4 + 3], 0xbe);

  // Commit #2 (warm, zero SHM mutations):
  // - 0 error scopes!
  // - 0 buffer writeBuffers on kmtl-buf-1/2/3 (100% dirty-skipped, including GPU-readback buffers 2 & 3!)
  // - 0 new staging buffers created (staging pool hit!)
  telemetry.writeBuffers.length = 0;
  const scopesBefore2 = telemetry.errorScopePushes.length;
  const stagingBefore2 = telemetry.stagingCreated;
  await roiBridge.commit(makeDispatchCmds());
  assert.equal(telemetry.errorScopePushes.length, scopesBefore2, "warm commit must push 0 error scopes");
  assert.equal(telemetry.stagingCreated, stagingBefore2, "warm commit must reuse pooled staging buffer");
  const kmtlUploads2 = telemetry.writeBuffers.filter((w) => w.label?.startsWith("kmtl-buf-"));
  assert.equal(kmtlUploads2.length, 0, "unchanged buffers and GPU-readback buffers must skip writeBuffer");
  assert.ok(roiBridge.getPerfStats().skippedUploadBytes >= DIRTY_CHUNK_BYTES * 3 + 4096);
  assert.equal(roiBridge.getPerfStats().stagingPoolHits, 1);
  assert.ok(roiBridge.getPerfStats().inlineRingHits >= 2);

  // Commit #3: mutate 1 byte in chunk 1 of buffer 1 -> ONLY chunk 1 (16 KiB @ offset 16384) uploads!
  telemetry.writeBuffers.length = 0;
  roiShm[DIRTY_CHUNK_BYTES + 123] ^= 0x80;
  await roiBridge.commit(makeDispatchCmds());
  const kmtlUploads3 = telemetry.writeBuffers.filter((w) => w.label?.startsWith("kmtl-buf-"));
  assert.equal(kmtlUploads3.length, 1);
  assert.equal(kmtlUploads3[0].label, "kmtl-buf-1");
  assert.equal(kmtlUploads3[0].off, DIRTY_CHUNK_BYTES);
  assert.equal(kmtlUploads3[0].len, DIRTY_CHUNK_BYTES);

  // Commit #4: BLIT_FILL_BUFFER on buffer 1 chunk 0 must invalidate chunk 0 so it re-uploads!
  telemetry.writeBuffers.length = 0;
  await roiBridge.commit([
    { op: KMTL_CMD.BEGIN_BLIT },
    { op: KMTL_CMD.BLIT_FILL_BUFFER, dstHandle: 1n, offset: 0, size: 64, value: 0x5a },
    { op: KMTL_CMD.END_ENCODER },
    ...makeDispatchCmds(),
  ]);
  const kmtlUploads4 = telemetry.writeBuffers.filter((w) => w.label?.startsWith("kmtl-buf-1"));
  assert.equal(kmtlUploads4.length, 1);
  assert.equal(kmtlUploads4[0].off, 0);
  assert.equal(kmtlUploads4[0].len, DIRTY_CHUNK_BYTES);

  // Parallel Promise.all mapAsync test: force 2 staging batches by capping maxBufferSize to 20 KiB.
  roiDevice.limits.maxBufferSize = 20 * 1024;
  telemetry.mapAsyncMaxConcurrent = 0;
  const mapCallsBeforePar = telemetry.mapAsyncCalls;
  await roiBridge.commit(makeDispatchCmds(0)); // buf2=32KiB (split -> wait: cap 20K on buf2=16K + buf3=4K = 20K, try buf2@0? use 16K cap)
  roiDevice.limits.maxBufferSize = 16 * 1024;
  telemetry.mapAsyncMaxConcurrent = 0;
  await roiBridge.commit(makeDispatchCmds(DIRTY_CHUNK_BYTES)); // 16 KiB + 4 KiB -> 2 batches mapped concurrently!
  assert.equal(
    telemetry.mapAsyncMaxConcurrent,
    2,
    "multiple readback batches must map concurrently via Promise.all",
  );
  assert.ok(telemetry.mapAsyncCalls >= mapCallsBeforePar + 2);
  roiDevice.limits.maxBufferSize = 64 * 1024 * 1024;

  // Enable debugValidation: commit & createBuffer must push/pop error scopes and surface validation errors!
  roiBridge.setDebugValidation(true);
  const scopesBeforeDbg = telemetry.errorScopePushes.length;
  telemetry.nextPopError = { message: "injected commit validation error" };
  await assert.rejects(
    () => roiBridge.commit([{ op: KMTL_CMD.BEGIN_COMPUTE }, { op: KMTL_CMD.END_ENCODER }]),
    /WebGPU commit validation failed: injected commit validation error/,
  );
  assert.equal(telemetry.errorScopePushes.length, scopesBeforeDbg + 1);
  assert.equal(telemetry.errorScopePushes[scopesBeforeDbg], "validation");

  telemetry.nextPopError = { message: "injected oom" };
  await assert.rejects(
    () => roiBridge.createBuffer(99n, 0, 256),
    /WebGPU buffer OOM: injected oom/,
  );
  assert.equal(telemetry.errorScopePushes.at(-1), "out-of-memory");

  roiBridge.reset();
  assert.equal(roiBridge.getPerfStats().stagingPoolCount, 0);
}

// --- Adapter limits forwarding (maxBufferSize, maxStorageBufferBindingSize, maxTextureDimension2D, uncapped maxTgMem) ---
{
  let requestedDesc = null;
  const mockAdapter = {
    info: { description: "High-Limit Mock GPU" },
    features: new Set(["subgroups"]),
    limits: {
      minSubgroupSize: 32,
      maxBufferSize: 1024 * 1024 * 1024,
      maxStorageBufferBindingSize: 512 * 1024 * 1024,
      maxTextureDimension2D: 16384,
      maxComputeInvocationsPerWorkgroup: 1024,
      maxComputeWorkgroupSizeX: 1024,
      maxComputeWorkgroupSizeY: 1024,
      maxComputeWorkgroupStorageSize: 65536,
      maxStorageBuffersPerShaderStage: 16,
    },
    async requestDevice(desc) {
      requestedDesc = desc;
      const dev = makeMockDevice(65536);
      dev.limits.maxBufferSize = 1024 * 1024 * 1024;
      dev.limits.maxStorageBufferBindingSize = 512 * 1024 * 1024;
      dev.limits.maxTextureDimension2D = 16384;
      return dev;
    },
  };
  const highBridge = await WebGpuMetalBridge.create(
    () => new Uint8Array(65536),
    () => ({ wgsl: "", stage: 3 }),
    () => new Uint8Array(0),
    {
      gpu: {
        async requestAdapter() {
          return mockAdapter;
        },
      },
    },
  );
  assert.equal(requestedDesc.requiredLimits.maxBufferSize, 1024 * 1024 * 1024);
  assert.equal(requestedDesc.requiredLimits.maxStorageBufferBindingSize, 512 * 1024 * 1024);
  assert.equal(requestedDesc.requiredLimits.maxTextureDimension2D, 16384);
  assert.equal(requestedDesc.requiredLimits.maxComputeWorkgroupStorageSize, 65536);
  assert.equal(highBridge.getDeviceLimits().maxTgMem, 65536);
  assert.equal(highBridge.getDeviceLimits().maxBufferBytes, 512 * 1024 * 1024);
}

console.log(
  "web/test/webgpu-metal-bridge.test.mjs: SET_TG_MEM, 3-tier probing, fallback, cached metallib, telemetry, dirty-skip, coalesced parallel readback, error-scope gating, and limits forwarding tests PASSED",
);
