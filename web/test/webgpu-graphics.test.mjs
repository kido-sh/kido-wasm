#!/usr/bin/env node
import assert from "node:assert/strict";

import {
  KMTL_GFX_CMD,
  KMTL_PRESENT_FLAG_DISCARD,
  KMTL_SURFACE_FLAG_DISPLAY_SYNC,
  KMTL_SURFACE_FLAG_FRAMEBUFFER_ONLY,
  KMTL_SURFACE_FLAG_QUERY_ONLY,
  MTL_FUNCTION_TYPE,
  alignUp256,
  mapMetalColorWriteMask,
  mapMetalPixelFormat,
  reflectWgslModule,
} from "../src/webgpu-graphics.js";
import {
  KMTL_CMD,
  KMTL_STATUS,
  WebGpuMetalBridge,
  decodeKmtlCmdStream,
} from "../src/webgpu-metal-bridge.js";

if (typeof globalThis.GPUBufferUsage === "undefined") {
  globalThis.GPUBufferUsage = {
    MAP_READ: 0x0001,
    COPY_SRC: 0x0004,
    COPY_DST: 0x0008,
    INDEX: 0x0010,
    VERTEX: 0x0020,
    UNIFORM: 0x0040,
    STORAGE: 0x0080,
    INDIRECT: 0x0100,
  };
}
if (typeof globalThis.GPUTextureUsage === "undefined") {
  globalThis.GPUTextureUsage = {
    COPY_SRC: 0x01,
    COPY_DST: 0x02,
    TEXTURE_BINDING: 0x04,
    STORAGE_BINDING: 0x08,
    RENDER_ATTACHMENT: 0x10,
  };
}
if (typeof globalThis.GPUShaderStage === "undefined") {
  globalThis.GPUShaderStage = { VERTEX: 0x1, FRAGMENT: 0x2, COMPUTE: 0x4 };
}
if (typeof globalThis.GPUMapMode === "undefined") {
  globalThis.GPUMapMode = { READ: 0x0001 };
}

function concatBytes(parts) {
  const total = parts.reduce((a, b) => a + b.byteLength, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

// 1. Format & color write mask mapping tests.
assert.equal(mapMetalPixelFormat(70).format, "rgba8unorm");
assert.equal(mapMetalPixelFormat(71).format, "rgba8unorm-srgb");
assert.equal(mapMetalPixelFormat(80).format, "bgra8unorm");
assert.equal(mapMetalPixelFormat(81).format, "bgra8unorm-srgb");
assert.equal(mapMetalPixelFormat(115).format, "rgba16float");
assert.equal(mapMetalPixelFormat(125).format, "rgba32float");
assert.equal(mapMetalPixelFormat(252).format, "depth32float");
assert.equal(mapMetalPixelFormat(255).format, "depth24plus-stencil8");
assert.equal(mapMetalPixelFormat(260, { features: new Set() }).format, "depth24plus-stencil8");
assert.equal(
  mapMetalPixelFormat(260, { features: new Set(["depth32float-stencil8"]) }).format,
  "depth32float-stencil8",
);
assert.equal(mapMetalPixelFormat(253).format, "stencil8");
assert.equal(mapMetalPixelFormat(90).format, "rgb10a2unorm");
assert.equal(mapMetalPixelFormat(92).format, "rg11b10ufloat");

// Apple MTLColorWriteMask bits (Red=8, Green=4, Blue=2, Alpha=1) -> WebGPU (RED=1, GREEN=2, BLUE=4, ALPHA=8).
assert.equal(mapMetalColorWriteMask(0x8), 0x1);
assert.equal(mapMetalColorWriteMask(0x4), 0x2);
assert.equal(mapMetalColorWriteMask(0x2), 0x4);
assert.equal(mapMetalColorWriteMask(0x1), 0x8);
assert.equal(mapMetalColorWriteMask(0xf), 0xf);
assert.equal(mapMetalColorWriteMask(0x0), 0x0);
assert.equal(alignUp256(12), 256);
assert.equal(alignUp256(256), 256);
assert.equal(alignUp256(257), 512);

// 2. WGSL reflection covering shared graphics @group(0)/@group(1) ABI.
const sampleWgsl = `
struct Uniforms { mvp: mat4x4<f32> };
@group(0) @binding(0) var<uniform> u_vtx: Uniforms;
@group(1) @binding(32) var u_tex: texture_2d<f32>;
@group(1) @binding(48) var u_samp: sampler;
@group(0) @binding(1) var<storage, read_write> u_buf: array<f32>;

@vertex fn vs_main(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
  return u_vtx.mvp * vec4<f32>(pos, 1.0);
}

@fragment fn fs_main() -> @location(0) vec4<f32> {
  return textureSample(u_tex, u_samp, vec2<f32>(0.5, 0.5));
}

@compute @workgroup_size(1) fn cs_main() {
  u_buf[0] = 1.0;
}
`;
const refl = reflectWgslModule(sampleWgsl);
assert.equal(refl.entryPoints.get("vs_main"), MTL_FUNCTION_TYPE.VERTEX);
assert.equal(refl.entryPoints.get("fs_main"), MTL_FUNCTION_TYPE.FRAGMENT);
assert.equal(refl.entryPoints.get("cs_main"), MTL_FUNCTION_TYPE.KERNEL);
assert.equal(refl.bindings.length, 4);
assert.deepEqual(
  refl.bindings.map((b) => [b.group, b.binding, b.kind]),
  [
    [0, 0, "buffer"],
    [1, 32, "texture"],
    [1, 48, "sampler"],
    [0, 1, "buffer"],
  ],
);

// 3. Graphics descriptor encoders + mock WebGPU device exercising pipelines, variants, unaligned readback, cleanup.
function encodeTextureDesc({
  textureType = 2,
  pixelFormat = 70,
  width = 4,
  height = 4,
  depth = 1,
  mipmapLevelCount = 1,
  sampleCount = 1,
  arrayLength = 1,
  usage = 0x5,
  storageMode = 0,
}) {
  const b = new Uint8Array(80);
  const v = new DataView(b.buffer);
  v.setUint32(0, textureType, true);
  v.setUint32(4, pixelFormat, true);
  v.setUint32(8, width, true);
  v.setUint32(12, height, true);
  v.setUint32(16, depth, true);
  v.setUint32(20, mipmapLevelCount, true);
  v.setUint32(24, sampleCount, true);
  v.setUint32(28, arrayLength, true);
  v.setUint32(32, 0, true); // resourceOptions
  v.setUint32(36, storageMode, true);
  v.setUint32(40, usage, true);
  return b;
}

function encodeSamplerDesc({
  minFilter = 1,
  magFilter = 1,
  mipFilter = 0,
  maxAnisotropy = 8,
  sAddressMode = 0,
  tAddressMode = 0,
  rAddressMode = 0,
  compareFunction = 0,
  lodMin = 0,
  lodMax = 1000,
}) {
  const b = new Uint8Array(64);
  const v = new DataView(b.buffer);
  v.setUint32(0, minFilter, true);
  v.setUint32(4, magFilter, true);
  v.setUint32(8, mipFilter, true);
  v.setUint32(12, maxAnisotropy, true);
  v.setUint32(16, sAddressMode, true);
  v.setUint32(20, tAddressMode, true);
  v.setUint32(24, rAddressMode, true);
  v.setUint32(32, 1, true); // normalizedCoordinates
  v.setUint32(36, compareFunction, true);
  v.setFloat32(40, lodMin, true);
  v.setFloat32(44, lodMax, true);
  return b;
}

function encodeDepthStencilDesc({ depthCompare = 1, depthWrite = 1 }) {
  const b = new Uint8Array(64);
  const v = new DataView(b.buffer);
  v.setUint32(0, depthCompare, true);
  v.setUint32(4, depthWrite, true);
  return b;
}

function encodeRenderPipelineDesc({ vtxFn, fragFn, colorFormat = 70, depthFormat = 252 }) {
  const b = new Uint8Array(192 + 16 + 16);
  const v = new DataView(b.buffer);
  v.setBigUint64(0, vtxFn, true);
  v.setBigUint64(8, fragFn, true);
  v.setUint32(16, 1, true); // rasterSampleCount
  v.setUint32(20, depthFormat, true);
  v.setUint32(24, 0, true); // stencilPixelFormat
  v.setUint32(36, 1, true); // numVertexAttrs
  v.setUint32(40, 1, true); // numVertexLayouts
  // color[0] at offset 64: pixelFormat, writeMask, blendingEnabled
  v.setUint32(64, colorFormat, true);
  v.setUint32(68, 0x0f, true);
  b[72] = 0;
  // vertex attr at offset 192: attrIndex=0, format=30 (Float3), offset=0, bufferIndex=0
  v.setUint32(192, 0, true);
  v.setUint32(196, 30, true);
  v.setUint32(200, 0, true);
  v.setUint32(204, 0, true);
  // vertex layout at offset 208: layoutIndex=0, stride=12, stepFunction=1 (PerVertex), stepRate=1
  v.setUint32(208, 0, true);
  v.setUint32(212, 12, true);
  v.setUint32(216, 1, true);
  v.setUint32(220, 1, true);
  return b;
}

const mockStats = {
  texturesDestroyed: 0,
  renderPipelinesCreated: 0,
  draws: [],
  samplers: [],
  copyTexToBufs: [],
};

const mockDevice = {
  limits: {
    maxBufferSize: 64 * 1024 * 1024,
    maxStorageBufferBindingSize: 64 * 1024 * 1024,
    maxUniformBufferBindingSize: 65536,
    minStorageBufferOffsetAlignment: 256,
    minUniformBufferOffsetAlignment: 256,
    maxStorageBuffersPerShaderStage: 16,
  },
  features: new Set(),
  pushErrorScope() {},
  async popErrorScope() {
    return null;
  },
  createBuffer({ size }) {
    const data = new Uint8Array(size);
    return {
      size,
      _data: data,
      async mapAsync() {},
      getMappedRange() {
        return data.buffer;
      },
      unmap() {},
      destroy() {},
    };
  },
  createTexture(desc) {
    return {
      desc,
      _pixels: new Uint8Array(desc.size.width * desc.size.height * 4),
      createView(vdesc) {
        return { tex: this, vdesc };
      },
      destroy() {
        mockStats.texturesDestroyed++;
      },
    };
  },
  createSampler(desc) {
    mockStats.samplers.push(desc);
    return { desc };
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
  createBindGroup(desc) {
    return { desc };
  },
  createRenderPipeline(desc) {
    mockStats.renderPipelinesCreated++;
    return { desc };
  },
  createCommandEncoder() {
    return {
      beginRenderPass(desc) {
        return {
          desc,
          setPipeline() {},
          setViewport() {},
          setScissorRect() {},
          setVertexBuffer() {},
          setIndexBuffer() {},
          setBindGroup() {},
          setBlendConstant() {},
          setStencilReference() {},
          draw(vc, ic, fv, fi) {
            mockStats.draws.push({ kind: "draw", vc, ic, fv, fi });
          },
          drawIndexed(ic, instc) {
            mockStats.draws.push({ kind: "drawIndexed", ic, instc });
          },
          end() {},
        };
      },
      copyTextureToBuffer(src, dst, size) {
        mockStats.copyTexToBufs.push({ src, dst, size });
        // Populate rows using 256-byte aligned bytesPerRow from synthetic texture pixels.
        const bpr = dst.bytesPerRow;
        assert.equal(bpr % 256, 0, "copyTextureToBuffer must always be 256-byte aligned");
        const wBytes = size.width * 4;
        for (let y = 0; y < size.height; y++) {
          const row = src.texture._pixels.subarray(y * wBytes, (y + 1) * wBytes);
          dst.buffer._data.set(row, dst.offset + y * bpr);
        }
      },
      copyBufferToTexture() {},
      copyTextureToTexture() {},
      finish() {
        return {};
      },
    };
  },
  queue: {
    writeBuffer(buf, offset, data) {
      buf._data.set(data, offset);
    },
    writeTexture(dst, data, layout, size) {
      const wBytes = size.width * 4;
      for (let y = 0; y < size.height; y++) {
        dst.texture._pixels.set(
          data.subarray(y * layout.bytesPerRow, y * layout.bytesPerRow + wBytes),
          y * wBytes,
        );
      }
    },
    submit() {},
  },
};

const shm = new Uint8Array(65536);
const bridge = new WebGpuMetalBridge(
  mockDevice,
  "Mock Graphics WebGPU",
  () => shm,
  () => {
    throw new Error("unused");
  },
  () => new Uint8Array(0),
);

await bridge.createBuffer(1n, 0, 4096); // vertex + uniform buffer
await bridge.createBuffer(2n, 4096, 4096); // unaligned readback dest buffer
const libNames = new TextDecoder().decode(bridge.createLibrarySource(10n, sampleWgsl));
assert.ok(libNames.includes("vs_main\0") && libNames.includes("fs_main\0"));
assert.equal(bridge.createFunction(11n, 10n, "vs_main"), MTL_FUNCTION_TYPE.VERTEX);
assert.equal(bridge.createFunction(12n, 10n, "fs_main"), MTL_FUNCTION_TYPE.FRAGMENT);
assert.equal(bridge.createFunction(13n, 10n, "cs_main"), MTL_FUNCTION_TYPE.KERNEL);

// Create 3x2 RGBA8 color texture (unaligned row stride = 12 bytes!), depth texture, sampler, depth-stencil, render pipeline.
bridge.createTexture(20n, encodeTextureDesc({ width: 3, height: 2, pixelFormat: 70, usage: 0x5 }));
bridge.createTexture(21n, encodeTextureDesc({ width: 3, height: 2, pixelFormat: 252, usage: 0x4 }));

// Upload 3x2 pixels with unaligned 12-byte rows.
const uploadReq = new Uint8Array(64 + 24);
const uv = new DataView(uploadReq.buffer);
uv.setUint32(12, 3, true); // width
uv.setUint32(16, 2, true); // height
uv.setUint32(20, 1, true); // depth
uv.setBigUint64(32, 12n, true); // bytesPerRow (unaligned!)
uv.setBigUint64(40, 24n, true); // bytesPerImage
uv.setBigUint64(48, 24n, true); // dataLen
for (let i = 0; i < 24; i++) uploadReq[64 + i] = (i * 7 + 13) & 0xff;
bridge.textureReplaceRegion(20n, uploadReq);

// Sampler with compareFunction==0 and mipFilter==0 (nearest): must omit .compare and clamp maxAnisotropy=1.
bridge.createSampler(30n, encodeSamplerDesc({ minFilter: 1, magFilter: 1, mipFilter: 0, maxAnisotropy: 8, compareFunction: 0 }));
assert.equal(mockStats.samplers[0].compare, undefined);
assert.equal(mockStats.samplers[0].maxAnisotropy, 1);

bridge.createDepthStencil(40n, encodeDepthStencilDesc({ depthCompare: 1, depthWrite: 1 }));
bridge.createRenderPipeline(
  50n,
  encodeRenderPipelineDesc({ vtxFn: 11n, fragFn: 12n, colorFormat: 70, depthFormat: 252 }),
);

// Build binary graphics render + unaligned texture-to-buffer blit command stream.
function makeBeginRenderPass(colorTex, depthTex) {
  const b = new Uint8Array(144 + 80);
  const v = new DataView(b.buffer);
  v.setUint16(0, KMTL_GFX_CMD.BEGIN_RENDER_PASS, true);
  v.setUint32(4, b.byteLength, true);
  v.setUint32(8, 1, true); // colorCount
  // Depth attachment at 32 (56B)
  v.setBigUint64(32, depthTex, true);
  v.setUint16(32 + 40, 2, true); // clear
  v.setUint16(32 + 42, 1, true); // store
  v.setFloat64(32 + 48, 1.0, true);
  // Color attachment[0] at 144 (80B)
  v.setBigUint64(144, colorTex, true);
  v.setUint16(144 + 40, 2, true); // clear
  v.setUint16(144 + 42, 1, true); // store
  return b;
}

function makeSimple(op) {
  const b = new Uint8Array(8);
  const v = new DataView(b.buffer);
  v.setUint16(0, op, true);
  v.setUint32(4, 8, true);
  return b;
}

function makeHandleCmd(op, handle) {
  const b = new Uint8Array(16);
  const v = new DataView(b.buffer);
  v.setUint16(0, op, true);
  v.setUint32(4, 16, true);
  v.setBigUint64(8, handle, true);
  return b;
}

function makeU32Cmd(op, val) {
  const b = new Uint8Array(16);
  const v = new DataView(b.buffer);
  v.setUint16(0, op, true);
  v.setUint32(4, 16, true);
  v.setUint32(8, val, true);
  return b;
}

function makeSetTexCmd(op, slot, handle) {
  const b = new Uint8Array(24);
  const v = new DataView(b.buffer);
  v.setUint16(0, op, true);
  v.setUint32(4, 24, true);
  v.setUint32(8, slot, true);
  v.setBigUint64(16, handle, true);
  return b;
}

function makeSetSamplerCmd(op, slot, handle) {
  const b = new Uint8Array(32);
  const v = new DataView(b.buffer);
  v.setUint16(0, op, true);
  v.setUint32(4, 32, true);
  v.setUint32(8, slot, true);
  v.setBigUint64(16, handle, true);
  return b;
}

function makeSetBufCmd(op, slot, handle, offset) {
  const b = new Uint8Array(32);
  const v = new DataView(b.buffer);
  v.setUint16(0, op, true);
  v.setUint32(4, 32, true);
  v.setUint32(8, slot, true);
  v.setBigUint64(16, handle, true);
  v.setBigUint64(24, BigInt(offset), true);
  return b;
}

function makeDrawPrimitives(primType, vStart, vCount) {
  const b = new Uint8Array(48);
  const v = new DataView(b.buffer);
  v.setUint16(0, KMTL_GFX_CMD.DRAW_PRIMITIVES, true);
  v.setUint32(4, 48, true);
  v.setUint32(8, primType, true);
  v.setBigUint64(16, BigInt(vStart), true);
  v.setBigUint64(24, BigInt(vCount), true);
  v.setBigUint64(32, 1n, true);
  v.setBigUint64(40, 0n, true);
  return b;
}

function makeCopyTexToBuf(texHandle, bufHandle, w, h, bpr) {
  const b = new Uint8Array(88);
  const v = new DataView(b.buffer);
  v.setUint16(0, KMTL_GFX_CMD.BLIT_COPY_TEXTURE_TO_BUFFER, true);
  v.setUint32(4, 88, true);
  v.setBigUint64(8, bufHandle, true);
  v.setBigUint64(16, 0n, true);
  v.setBigUint64(24, BigInt(bpr), true);
  v.setBigUint64(32, BigInt(bpr * h), true);
  v.setBigUint64(40, texHandle, true);
  v.setUint32(68, w, true);
  v.setUint32(72, h, true);
  v.setUint32(76, 1, true);
  return b;
}

const stream = concatBytes([
  makeBeginRenderPass(20n, 21n),
  makeHandleCmd(KMTL_GFX_CMD.SET_RENDER_PIPELINE, 50n),
  makeHandleCmd(KMTL_GFX_CMD.SET_DEPTH_STENCIL_STATE, 40n),
  makeSetBufCmd(KMTL_GFX_CMD.SET_VERTEX_BUFFER, 0, 1n, 0),
  makeSetTexCmd(KMTL_GFX_CMD.SET_FRAGMENT_TEXTURE, 0, 20n),
  makeSetSamplerCmd(KMTL_GFX_CMD.SET_FRAGMENT_SAMPLER, 0, 30n),
  makeU32Cmd(KMTL_GFX_CMD.SET_CULL_MODE, 0),
  makeDrawPrimitives(3, 0, 3), // variant #1 (cull=none)
  makeU32Cmd(KMTL_GFX_CMD.SET_CULL_MODE, 2),
  makeDrawPrimitives(3, 0, 3), // variant #2 (cull=back)
  makeDrawPrimitives(3, 0, 3), // cache hit on variant #2
  makeSimple(KMTL_CMD.END_ENCODER),
  makeSimple(KMTL_CMD.BEGIN_BLIT),
  makeCopyTexToBuf(20n, 2n, 3, 2, 12), // unaligned 12-byte stride!
  makeSimple(KMTL_CMD.END_ENCODER),
]);

const decoded = decodeKmtlCmdStream(stream);
await bridge.commit(decoded);

assert.equal(mockStats.draws.length, 3);
assert.equal(
  mockStats.renderPipelinesCreated,
  2,
  "dynamic cullMode change must compile exactly 2 pipeline variants and reuse cached variant",
);

// Verify unaligned BLIT_COPY_TEXTURE_TO_BUFFER unpacked exact 24 bytes into SHM at buffer 2 offset (4096)!
for (let i = 0; i < 24; i++) {
  assert.equal(shm[4096 + i], (i * 7 + 13) & 0xff, `unaligned blit readback byte ${i}`);
}

// Verify unaligned TEXTURE_GET_BYTES unpacked exact 24 bytes too!
const readReq = uploadReq.subarray(0, 64);
const gotBytes = await bridge.textureGetBytes(20n, readReq);
assert.equal(gotBytes.byteLength, 24);
for (let i = 0; i < 24; i++) {
  assert.equal(gotBytes[i], (i * 7 + 13) & 0xff, `unaligned getBytes byte ${i}`);
}

// Verify client cleanup destroys textures cleanly.
bridge.closeClient([], [11n, 12n, 13n], [10n], [1n, 2n], [50n], [40n], [30n], [20n, 21n]);
assert.equal(mockStats.texturesDestroyed, 2);
assert.equal(bridge.graphics.textures.size, 0);
assert.equal(bridge.graphics.renderPipelines.size, 0);

// 4. Display Surface, Swapchain Protection, Discard, Resize & KMTL_CMD_PRESENT_DRAWABLE (80).
assert.equal(KMTL_GFX_CMD.PRESENT_DRAWABLE, 80);
assert.equal(KMTL_CMD.PRESENT_DRAWABLE, 80);
assert.equal(mapMetalPixelFormat(94).format, "rgb10a2unorm");

function encodeSurfaceDesc({
  width = 0,
  height = 0,
  pixelFormat = 80,
  drawableCount = 0,
  flags = 0,
}) {
  const b = new Uint8Array(32);
  const v = new DataView(b.buffer);
  v.setUint32(0, width, true);
  v.setUint32(4, height, true);
  v.setUint32(8, pixelFormat, true);
  v.setUint32(12, drawableCount, true);
  v.setUint32(16, flags, true);
  return b;
}

function encodePresentReq({ drawableId, flags = 0, targetTimeNs = 0n, minDurationNs = 0n }) {
  const b = new Uint8Array(32);
  const v = new DataView(b.buffer);
  v.setBigUint64(0, BigInt(drawableId), true);
  v.setUint32(8, flags, true);
  v.setBigUint64(16, BigInt(targetTimeNs), true);
  v.setBigUint64(24, BigInt(minDurationNs), true);
  return b;
}

function makePresentDrawableCmd(surfaceHandle, drawableId, flags = 0) {
  const b = new Uint8Array(48);
  const v = new DataView(b.buffer);
  v.setUint16(0, KMTL_GFX_CMD.PRESENT_DRAWABLE, true);
  v.setUint32(4, 48, true);
  v.setBigUint64(8, BigInt(surfaceHandle), true);
  v.setBigUint64(16, BigInt(drawableId), true);
  v.setUint32(24, flags, true);
  return b;
}

const presentedFrames = [];
let mockCanvasConfigCount = 0;
const mockSwapTex = {
  createView() {
    return { swap: true };
  },
};
const mockCanvas = {
  width: 640,
  height: 480,
  getContext(kind) {
    assert.equal(kind, "webgpu");
    return {
      configure() {
        mockCanvasConfigCount++;
      },
      getCurrentTexture() {
        return mockSwapTex;
      },
    };
  },
};

const displayBridge = new WebGpuMetalBridge(
  mockDevice,
  "Mock Display WebGPU",
  () => shm,
  () => {
    throw new Error("unused");
  },
  () => new Uint8Array(0),
  {
    onFramePresented(info) {
      presentedFrames.push(info);
    },
  },
);
assert.equal(displayBridge.hasDisplayCanvas(), false);
assert.equal(displayBridge.attachCanvas(mockCanvas, 2000), true);
assert.equal(displayBridge.hasDisplayCanvas(), true);
assert.equal(mockCanvasConfigCount, 1);

// CREATE_SURFACE with width=0, height=0 defaults to live canvas dims (640x480) and scaleMilli=2000.
const surfInfo = displayBridge.createSurface(
  100n,
  encodeSurfaceDesc({
    width: 0,
    height: 0,
    pixelFormat: 80,
    drawableCount: 2,
    flags: KMTL_SURFACE_FLAG_FRAMEBUFFER_ONLY | KMTL_SURFACE_FLAG_DISPLAY_SYNC,
  }),
  [101n, 102n],
);
assert.equal(surfInfo.width, 640);
assert.equal(surfInfo.height, 480);
assert.equal(surfInfo.windowWidth, 640);
assert.equal(surfInfo.windowHeight, 480);
assert.equal(surfInfo.scaleMilli, 2000);
assert.equal(surfInfo.drawableCount, 2);
assert.equal(surfInfo.infoBytes.byteLength, 32);

// Manual DESTROY_TEXTURE on swapchain texture MUST fail with KMTL_STATUS.ERR_PERM (-1)!
assert.throws(
  () => displayBridge.destroyTexture(101n),
  (err) => err?.kmtlStatus === KMTL_STATUS.ERR_PERM,
  "manual destroyTexture on swapchain texture must throw ERR_PERM",
);

// Acquire both swapchain drawables; third acquire MUST fail with ERR_BUSY (-16)!
const d1 = displayBridge.acquireDrawable(100n);
const d2 = displayBridge.acquireDrawable(100n);
assert.equal(d1.textureHandle, 101n);
assert.equal(d2.textureHandle, 102n);
assert.throws(
  () => displayBridge.acquireDrawable(100n),
  (err) => err?.kmtlStatus === KMTL_STATUS.ERR_BUSY,
  "exhausted swapchain ring must throw ERR_BUSY",
);

// Present d2 with DISCARD flag: releases slot without presenting to canvas!
const discardRes = await displayBridge.presentDrawable(
  100n,
  encodePresentReq({ drawableId: d2.drawableId, flags: KMTL_PRESENT_FLAG_DISCARD }),
);
assert.equal(discardRes.discarded, true);
assert.equal(discardRes.presentedTimeNs, 0n);
assert.equal(presentedFrames.length, 0);

// Present d1 via binary KMTL_CMD_PRESENT_DRAWABLE (80) in command stream!
const presentStream = decodeKmtlCmdStream(
  concatBytes([
    makeBeginRenderPass(d1.textureHandle, 0n),
    makeSimple(KMTL_CMD.END_ENCODER),
    makePresentDrawableCmd(100n, d1.drawableId, 0),
  ]),
);
assert.equal(presentStream[2].op, KMTL_CMD.PRESENT_DRAWABLE);
assert.equal(presentStream[2].surfaceHandle, 100n);
assert.equal(presentStream[2].drawableId, d1.drawableId);
await displayBridge.commit(presentStream);
assert.equal(presentedFrames.length, 1);
assert.equal(presentedFrames[0].width, 640);
assert.equal(presentedFrames[0].height, 480);

// Slot d1 is now free again and can be re-acquired.
const d3 = displayBridge.acquireDrawable(100n);
assert.ok(d3.drawableId > d2.drawableId);

// CONFIGURE_SURFACE query-only returns current surface without destroying textures.
const destroyedBeforeQuery = mockStats.texturesDestroyed;
const qInfo = displayBridge.configureSurface(
  100n,
  encodeSurfaceDesc({ flags: KMTL_SURFACE_FLAG_QUERY_ONLY }),
);
assert.equal(qInfo.width, 640);
assert.equal(mockStats.texturesDestroyed, destroyedBeforeQuery);

// CONFIGURE_SURFACE resize destroys old 2 swapchain textures and builds 3 new ones.
const resizeInfo = displayBridge.configureSurface(
  100n,
  encodeSurfaceDesc({ width: 320, height: 240, pixelFormat: 70, drawableCount: 3 }),
  [201n, 202n, 203n],
);
assert.equal(resizeInfo.width, 320);
assert.equal(resizeInfo.height, 240);
assert.equal(resizeInfo.drawableCount, 3);
assert.equal(mockStats.texturesDestroyed, destroyedBeforeQuery + 2);
assert.equal(displayBridge.graphics.textures.has(101n), false);
assert.equal(displayBridge.graphics.textures.has(201n), true);

// Client close cleans up surface and all 3 swapchain textures without throwing ERR_PERM!
const destroyedBeforeClose = mockStats.texturesDestroyed;
displayBridge.closeClient([], [], [], [], [], [], [], [], [100n]);
assert.equal(mockStats.texturesDestroyed, destroyedBeforeClose + 3);
assert.equal(displayBridge.graphics.surfaces.size, 0);
assert.equal(displayBridge.graphics.textures.size, 0);

// 5. Binary .metallib vertex/fragment lowering + varyingLocations + constexpr sampler.
const metallibShaderCalls = [];
const metallibCompiledTelemetry = [];
const metallibBridge = new WebGpuMetalBridge(
  mockDevice,
  "Mock Metallib Graphics WebGPU",
  () => shm,
  () => {
    throw new Error("should use cached metallib shader hooks");
  },
  () => new Uint8Array(0),
  {
    onKernelCompiled: (info) => metallibCompiledTelemetry.push(info),
    registerLibraryFn: () => new TextEncoder().encode("cube_vertex\0cube_fragment\0"),
    unregisterLibraryFn: () => {},
    listLibraryFunctionsFn: () => [
      { name: "cube_vertex", stage: MTL_FUNCTION_TYPE.VERTEX },
      { name: "cube_fragment", stage: MTL_FUNCTION_TYPE.FRAGMENT },
    ],
    compileLibraryKernelFn: () => {
      throw new Error("vertex/fragment shaders must not invoke compute kernel compile when stage is known");
    },
    compileLibraryShaderFn: (libHandle, fnName, stage, _consts, _tier, varyingLocations) => {
      metallibShaderCalls.push({ libHandle, fnName, stage, varyingLocations });
      if (fnName === "cube_vertex") {
        return {
          entryPoint: "cube_vertex",
          stage: MTL_FUNCTION_TYPE.VERTEX,
          bindings: [
            {
              kind: "buffer",
              group: 0,
              binding: 0,
              readOnly: true,
              atomic: false,
              bufferType: "read-only-storage",
            },
          ],
          graphics: {
            bindGroup: 0,
            varyingLocations: { locn0: 0, locn1: 1 },
          },
          wgsl: "@vertex fn cube_vertex() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
        };
      }
      return {
        entryPoint: "cube_fragment",
        stage: MTL_FUNCTION_TYPE.FRAGMENT,
        bindings: [
          {
            kind: "texture",
            group: 1,
            binding: 32,
            viewDimension: "2d",
            sampleType: "float",
            multisampled: false,
          },
          {
            kind: "sampler",
            group: 1,
            binding: 48,
            samplerType: "filtering",
            isConstexpr: true,
          },
        ],
        graphics: { bindGroup: 1, varyingLocations: { locn0: 0, locn1: 1 } },
        wgsl: "@fragment fn cube_fragment() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
      };
    },
  },
);

await metallibBridge.createBuffer(300n, 0, 1024);
metallibBridge.createTexture(301n, encodeTextureDesc({ width: 4, height: 4, pixelFormat: 70, usage: 0x5 }));
metallibBridge.createLibraryData(310n, new Uint8Array([0x4d, 0x54, 0x4c, 0x42]));
assert.equal(metallibBridge.createFunction(311n, 310n, "cube_vertex"), MTL_FUNCTION_TYPE.VERTEX);
assert.equal(metallibBridge.createFunction(312n, 310n, "cube_fragment"), MTL_FUNCTION_TYPE.FRAGMENT);
metallibBridge.createRenderPipeline(
  320n,
  encodeRenderPipelineDesc({ vtxFn: 311n, fragFn: 312n, colorFormat: 70, depthFormat: 0 }),
);
const fragCall = metallibShaderCalls.findLast((c) => c.fnName === "cube_fragment");
assert.deepEqual(fragCall.varyingLocations, { locn0: 0, locn1: 1 });
assert.equal(metallibBridge.compiledKernelCount, 2);
assert.deepEqual(
  metallibCompiledTelemetry.map((e) => e.name),
  ["cube_vertex", "cube_fragment"],
);

// Draw without manually binding fragment sampler slot 0: constexpr sampler fallback must succeed!
const metallibDrawsBefore = mockStats.draws.length;
await metallibBridge.commit(
  decodeKmtlCmdStream(
    concatBytes([
      makeBeginRenderPass(301n, 0n),
      makeHandleCmd(KMTL_GFX_CMD.SET_RENDER_PIPELINE, 320n),
      makeSetBufCmd(KMTL_GFX_CMD.SET_VERTEX_BUFFER, 0, 300n, 0),
      makeSetTexCmd(KMTL_GFX_CMD.SET_FRAGMENT_TEXTURE, 0, 301n),
      makeDrawPrimitives(3, 0, 3),
      makeSimple(KMTL_CMD.END_ENCODER),
    ]),
  ),
);
assert.equal(mockStats.draws.length, metallibDrawsBefore + 1);

// 6. 3D fastpath: fused single-submit PRESENT_DRAWABLE, inline uniform ring reuse, cached blit bind group, 0 hot error scopes.
{
  const fastStats = { submits: 0, createBuffers: 0, createBindGroups: 0, errorScopes: 0 };
  const fastDevice = {
    ...mockDevice,
    pushErrorScope() {
      fastStats.errorScopes++;
    },
    createBuffer(desc) {
      fastStats.createBuffers++;
      return mockDevice.createBuffer(desc);
    },
    createBindGroup(desc) {
      fastStats.createBindGroups++;
      return mockDevice.createBindGroup(desc);
    },
    queue: {
      ...mockDevice.queue,
      submit(cbs) {
        fastStats.submits++;
        return mockDevice.queue.submit(cbs);
      },
    },
  };
  const fastFrames = [];
  const fastBridge = new WebGpuMetalBridge(
    fastDevice,
    "Mock Fast 3D WebGPU",
    () => shm,
    () => {
      throw new Error("unused");
    },
    () => new Uint8Array(0),
    {
      onFramePresented(info) {
        fastFrames.push(info);
      },
    },
  );
  fastBridge.attachCanvas(mockCanvas, 2000);
  await fastBridge.createBuffer(400n, 0, 1024);
  fastBridge.createLibrarySource(410n, sampleWgsl);
  fastBridge.createFunction(411n, 410n, "vs_main");
  fastBridge.createFunction(412n, 410n, "fs_main");
  fastBridge.createTexture(413n, encodeTextureDesc({ width: 4, height: 4, pixelFormat: 70, usage: 0x5 }));
  fastBridge.createSampler(414n, encodeSamplerDesc({}));
  fastBridge.createRenderPipeline(
    420n,
    encodeRenderPipelineDesc({ vtxFn: 411n, fragFn: 412n, colorFormat: 70, depthFormat: 0 }),
  );
  fastBridge.createSurface(
    430n,
    encodeSurfaceDesc({ width: 640, height: 480, pixelFormat: 80, drawableCount: 2 }),
    [431n, 432n],
  );

  const runFrame = async () => {
    const dr = fastBridge.acquireDrawable(430n);
    const cmds = [
      ...decodeKmtlCmdStream(
        concatBytes([
          makeBeginRenderPass(dr.textureHandle, 0n),
          makeHandleCmd(KMTL_GFX_CMD.SET_RENDER_PIPELINE, 420n),
          makeSetTexCmd(KMTL_GFX_CMD.SET_FRAGMENT_TEXTURE, 0, 413n),
          makeSetSamplerCmd(KMTL_GFX_CMD.SET_FRAGMENT_SAMPLER, 0, 414n),
        ]),
      ),
      { op: KMTL_GFX_CMD.SET_VERTEX_BYTES, slot: 0, data: new Uint8Array(64) },
      ...decodeKmtlCmdStream(
        concatBytes([
          makeDrawPrimitives(3, 0, 3),
          makeSimple(KMTL_CMD.END_ENCODER),
          makePresentDrawableCmd(430n, dr.drawableId, 0),
        ]),
      ),
    ];
    await fastBridge.commit(cmds);
  };

  // Warm 2 frames so both swapchain slots cache their blit bind group and allocate inline ring once.
  await runFrame();
  await runFrame();
  const subBefore = fastStats.submits;
  const bufBefore = fastStats.createBuffers;
  const bgBefore = fastStats.createBindGroups;
  const scopesBefore = fastStats.errorScopes;

  await runFrame();
  assert.equal(fastStats.submits - subBefore, 1, "3D render + PRESENT_DRAWABLE must fuse into 1 submit");
  assert.equal(fastStats.createBuffers - bufBefore, 0, "steady 3D frame must allocate 0 buffers via inline ring");
  assert.equal(fastStats.errorScopes - scopesBefore, 0, "steady 3D frame must push 0 error scopes");
  // Only 2 draw bind groups (vtx + frag), 0 blit bind group (cached on swapchain texture)!
  assert.equal(fastStats.createBindGroups - bgBefore, 2, "swapchain blit bind group must be cached");
  assert.equal(fastFrames.length, 3);
  assert.equal(fastFrames[0].fps, 0, "initial presented frame must report 0 FPS instead of synthetic 60");
  assert.equal(fastFrames[2].drawCalls, 3, "presented frame telemetry must report real guest draw call count");
  assert.equal(fastFrames[2].frameDrawCalls, 1, "per-frame draw call counter must reset on present");
  assert.equal(fastBridge.getGraphicsStats().drawCalls, 3);
  assert.equal(fastBridge.getGraphicsStats().frameCount, 3);
  assert.equal(fastBridge.getPerfStats().presentFused, 3);

  // Device maxTextureDimension2D clamp: reject surfaces and 2D textures exceeding device limit.
  fastDevice.limits.maxTextureDimension2D = 8192;
  assert.throws(
    () =>
      fastBridge.createSurface(
        431n,
        encodeSurfaceDesc({ width: 8193, height: 64, pixelFormat: 80, drawableCount: 2 }),
      ),
    /invalid surface dimensions/,
  );
  assert.throws(
    () =>
      fastBridge.createTexture(432n, {
        width: 8193,
        height: 64,
        depth: 1,
        arrayLength: 1,
        mipmapLevelCount: 1,
        sampleCount: 1,
        pixelFormat: 80,
        textureType: 2,
        usage: 1,
        flags: 0,
      }),
    /maxTextureDimension2D \(8192\)/,
  );

  // Verify checkpoint preserves lastPresentedTexH and repaints cleanly with countFrame=false,
  // while destroying a presented texture or restoring without a presented frame calls clearDisplay().
  const subBeforeClear = fastStats.submits;
  const framesBeforeExport = fastFrames.length;
  const exportedBins = [];
  const exportedMeta = await fastBridge.graphics.exportCheckpoint((bytes) => {
    const off = exportedBins.reduce((s, b) => s + b.byteLength, 0);
    exportedBins.push(new Uint8Array(bytes));
    return { off, len: bytes.byteLength };
  });
  assert.ok(exportedMeta.lastPresentedTexH, "exportCheckpoint must preserve lastPresentedTexH");
  assert.equal(exportedMeta.lastPresentedW, 640);
  assert.equal(exportedMeta.lastPresentedH, 480);

  const combinedBin = concatBytes(exportedBins);
  fastBridge.graphics.reset();
  assert.equal(fastBridge.graphics._lastPresentedTexHandle, 0n);
  const subBeforeImport = fastStats.submits;
  fastBridge.graphics.importCheckpoint(exportedMeta, combinedBin);
  assert.equal(fastStats.submits - subBeforeImport, 1, "importCheckpoint must repaint last presented frame");
  assert.equal(fastBridge.getGraphicsStats().frameCount, 0, "checkpoint repaint must not fabricate frameCount");
  assert.equal(fastFrames.length, framesBeforeExport, "checkpoint repaint must not fire onFramePresented");

  // Restoring a checkpoint with live surfaces but no lastPresentedTexH must still clearDisplay().
  const noPresentMeta = { ...exportedMeta, lastPresentedTexH: null };
  fastBridge.graphics.reset();
  const subBeforeFallbackClear = fastStats.submits;
  fastBridge.graphics.importCheckpoint(noPresentMeta, combinedBin);
  assert.equal(
    fastStats.submits - subBeforeFallbackClear,
    1,
    "importCheckpoint without lastPresentedTexH must clearDisplay() to avoid stale pixels",
  );

  // Destroying the last presented texture must clear _lastPresentedTexHandle.
  fastBridge.graphics.presentTexture(BigInt(exportedMeta.lastPresentedTexH), 640, 480, null, { countFrame: false });
  assert.equal(fastBridge.graphics._lastPresentedTexHandle, BigInt(exportedMeta.lastPresentedTexH));
  fastBridge.graphics.destroyTexture(BigInt(exportedMeta.lastPresentedTexH), { allowSwapchain: true });
  assert.equal(fastBridge.graphics._lastPresentedTexHandle, 0n);

  fastBridge.clearDisplay();
  assert.ok(fastStats.submits > subBeforeClear);

  fastBridge.reset();
  assert.equal(fastBridge.getGraphicsStats().drawCalls, 0);
  assert.equal(fastBridge.getGraphicsStats().frameCount, 0);
}

console.log(
  "web/test/webgpu-graphics.test.mjs: format mapping, writeMask, WGSL reflection, graphics decode, pipeline variants, unaligned readback, display swapchain, metallib graphics lowering, 3D fastpath, and cleanup tests PASSED",
);
