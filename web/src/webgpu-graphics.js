/**
 * Modular WebGPU 3D graphics and live display engine for `kido-wasm`.
 *
 * Implements `kmtl_proto` graphics resources, render passes, texture blits,
 * GPU mipmap generation, 256-byte row alignment repacking, and live
 * `OffscreenCanvas` surface swapchain presentation using the shared graphics binding ABI:
 *   - Group 0 (Vertex / Compute): buffers 0..30, textures 32..47, samplers 48..63
 *   - Group 1 (Fragment):         buffers 0..30, textures 32..47, samplers 48..63
 *   - Vertex attributes:          [[attribute(i)]] -> @location(i)
 *
 * SPDX-License-Identifier: Apache-2.0
 */

import { toUnsharedBytes } from "./mips-hud.js";
import {
  areBcFormatsViewCompatible,
  decodeBcRegion,
  getBcFormatInfo,
  isBcMetalFormat,
} from "./webgpu-bc-decode.js";

export const KMTL_GFX_CMD = Object.freeze({
  SET_COMPUTE_TEXTURE: 12,
  SET_COMPUTE_SAMPLER: 13,
  BLIT_COPY_BUFFER_TO_TEXTURE: 23,
  BLIT_COPY_TEXTURE_TO_BUFFER: 24,
  BLIT_COPY_TEXTURE_TO_TEXTURE: 25,
  BLIT_GENERATE_MIPMAPS: 26,
  BEGIN_RENDER_PASS: 40,
  SET_RENDER_PIPELINE: 41,
  SET_VIEWPORT: 42,
  SET_VIEWPORTS: 43,
  SET_SCISSOR_RECT: 44,
  SET_SCISSOR_RECTS: 45,
  SET_CULL_MODE: 46,
  SET_FRONT_FACING_WINDING: 47,
  SET_TRIANGLE_FILL_MODE: 48,
  SET_DEPTH_STENCIL_STATE: 49,
  SET_DEPTH_BIAS: 50,
  SET_DEPTH_CLIP_MODE: 51,
  SET_STENCIL_REF: 52,
  SET_BLEND_COLOR: 53,
  SET_VERTEX_BUFFER: 60,
  SET_VERTEX_BUFFER_OFFSET: 61,
  SET_VERTEX_BYTES: 62,
  SET_VERTEX_TEXTURE: 63,
  SET_VERTEX_SAMPLER: 64,
  SET_FRAGMENT_BUFFER: 65,
  SET_FRAGMENT_BUFFER_OFFSET: 66,
  SET_FRAGMENT_BYTES: 67,
  SET_FRAGMENT_TEXTURE: 68,
  SET_FRAGMENT_SAMPLER: 69,
  DRAW_PRIMITIVES: 70,
  DRAW_INDEXED_PRIMITIVES: 71,
  DRAW_PRIMITIVES_INDIRECT: 72,
  DRAW_INDEXED_PRIMITIVES_INDIRECT: 73,
  PRESENT_DRAWABLE: 80,
});

export const KMTL_SURFACE_FLAG_FRAMEBUFFER_ONLY = 1 << 0;
export const KMTL_SURFACE_FLAG_DISPLAY_SYNC = 1 << 1;
export const KMTL_SURFACE_FLAG_QUERY_ONLY = 1 << 2;
export const KMTL_SURFACE_FLAG_ALLOW_TIMEOUT = 1 << 3;

export const KMTL_SURFACE_STATE_CLOSED = 1 << 0;
export const KMTL_SURFACE_STATE_RESIZED = 1 << 1;
export const KMTL_SURFACE_STATE_HIDDEN = 1 << 2;

export const KMTL_PRESENT_FLAG_AT_TIME = 1 << 0;
export const KMTL_PRESENT_FLAG_AFTER_MIN_DUR = 1 << 1;
export const KMTL_PRESENT_FLAG_DISCARD = 1 << 2;

export const KMTL_SURFACE_MAX_DIM = 16384;
export const KMTL_SURFACE_DEFAULT_DRAWABLES = 3;

const GFX_ERR_PERM = -1;
const GFX_ERR_NOENT = -2;
const GFX_ERR_BUSY = -16;
const GFX_ERR_INVAL = -22;
const GFX_ERR_UNSUPP = -95;
const MAX_SW_BC_SCRATCH_BYTES = 4 * 1024 * 1024;
const MAX_SW_BC_DECODE_BYTES = 256 * 1024 * 1024;

function kmtlError(status, message) {
  const err = new Error(message);
  err.kmtlStatus = status;
  return err;
}

export const MTL_FMT = Object.freeze({
  RGBA8_UNORM: 70,
  RGBA8_SRGB: 71,
  BGRA8_UNORM: 80,
  BGRA8_SRGB: 81,
  RGB10A2_UNORM: 90,
  BGR10A2_UNORM: 94,
  RGBA16_FLOAT: 115,
});

const VALID_SURFACE_PIXEL_FORMATS = new Set(Object.values(MTL_FMT));

export function isValidSurfacePixelFormat(pf) {
  return VALID_SURFACE_PIXEL_FORMATS.has(pf);
}

export function clampSurfaceDrawableCount(raw) {
  if (!raw) return KMTL_SURFACE_DEFAULT_DRAWABLES;
  return Math.max(2, Math.min(4, raw | 0));
}

export const MTL_FUNCTION_TYPE = Object.freeze({
  VERTEX: 1,
  FRAGMENT: 2,
  KERNEL: 3,
});

export const KMTL_TEX_DESC_FLAG_SWIZZLE = 1 << 0;
export const KMTL_TEX_DESC_FLAG_VIEW = 1 << 1;

export const KMTL_RPSO_FLAG_ALPHA_TO_COVERAGE = 1 << 0;
export const KMTL_RPSO_FLAG_ALPHA_TO_ONE = 1 << 1;
export const KMTL_RPSO_FLAG_RASTER_ENABLED = 1 << 2;

export const TEXTURE_BINDING_BASE = 32;
export const SAMPLER_BINDING_BASE = 48;

const MAX_SET_BYTES = 4096;
const MAX_RENDER_PSO_VARIANTS = 128;

export function alignUp(val, align) {
  if (align <= 1) return val;
  return Math.ceil(val / align) * align;
}

export function alignUp256(val) {
  return Math.max(256, alignUp(val, 256));
}

function alignUp4(val) {
  return Math.max(4, alignUp(val, 4));
}

function toSafeNum(big, label) {
  if (big < 0n || big > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new RangeError(`${label} out of safe integer range`);
  }
  return Number(big);
}

/**
 * Exact Apple MTLPixelFormat -> WebGPU GPUTextureFormat + layout metadata.
 */
const MTL_PIXEL_FORMAT_TABLE = Object.freeze({
  1: { format: "r8unorm", bpp: 1, renderable: true, filterable: true },
  10: { format: "r8unorm", bpp: 1, renderable: true, filterable: true },
  12: { format: "r8snorm", bpp: 1, renderable: false, filterable: true },
  13: { format: "r8uint", bpp: 1, renderable: true, int: true },
  14: { format: "r8sint", bpp: 1, renderable: true, int: true },
  23: { format: "r16uint", bpp: 2, renderable: true, int: true },
  24: { format: "r16sint", bpp: 2, renderable: true, int: true },
  25: { format: "r16float", bpp: 2, renderable: true, filterable: true },
  30: { format: "rg8unorm", bpp: 2, renderable: true, filterable: true },
  32: { format: "rg8snorm", bpp: 2, renderable: false, filterable: true },
  33: { format: "rg8uint", bpp: 2, renderable: true, int: true },
  34: { format: "rg8sint", bpp: 2, renderable: true, int: true },
  53: { format: "r32uint", bpp: 4, renderable: true, int: true, storage: true },
  54: { format: "r32sint", bpp: 4, renderable: true, int: true, storage: true },
  55: { format: "r32float", bpp: 4, renderable: true, filterable: false, storage: true },
  63: { format: "rg16uint", bpp: 4, renderable: true, int: true },
  64: { format: "rg16sint", bpp: 4, renderable: true, int: true },
  65: { format: "rg16float", bpp: 4, renderable: true, filterable: true },
  70: { format: "rgba8unorm", bpp: 4, renderable: true, filterable: true, storage: true },
  71: { format: "rgba8unorm-srgb", bpp: 4, renderable: true, filterable: true },
  72: { format: "rgba8snorm", bpp: 4, renderable: false, filterable: true, storage: true },
  73: { format: "rgba8uint", bpp: 4, renderable: true, int: true, storage: true },
  74: { format: "rgba8sint", bpp: 4, renderable: true, int: true, storage: true },
  80: { format: "bgra8unorm", bpp: 4, renderable: true, filterable: true },
  81: { format: "bgra8unorm-srgb", bpp: 4, renderable: true, filterable: true },
  90: { format: "rgb10a2unorm", bpp: 4, renderable: true, filterable: true },
  91: { format: "rgb10a2uint", bpp: 4, renderable: true, int: true },
  92: { format: "rg11b10ufloat", bpp: 4, renderable: true, filterable: true },
  93: { format: "rgb9e5ufloat", bpp: 4, renderable: false, filterable: true },
  94: { format: "rgb10a2unorm", bpp: 4, renderable: true, filterable: true },
  103: { format: "rg32uint", bpp: 8, renderable: true, int: true, storage: true },
  104: { format: "rg32sint", bpp: 8, renderable: true, int: true, storage: true },
  105: { format: "rg32float", bpp: 8, renderable: true, filterable: false, storage: true },
  113: { format: "rgba16uint", bpp: 8, renderable: true, int: true, storage: true },
  114: { format: "rgba16sint", bpp: 8, renderable: true, int: true, storage: true },
  115: { format: "rgba16float", bpp: 8, renderable: true, filterable: true, storage: true },
  123: { format: "rgba32uint", bpp: 16, renderable: true, int: true, storage: true },
  124: { format: "rgba32sint", bpp: 16, renderable: true, int: true, storage: true },
  125: { format: "rgba32float", bpp: 16, renderable: true, filterable: false, storage: true },
  250: { format: "depth16unorm", bpp: 2, renderable: true, depth: true },
  252: { format: "depth32float", bpp: 4, renderable: true, depth: true },
  253: { format: "stencil8", bpp: 1, renderable: true, stencil: true },
  255: { format: "depth24plus-stencil8", bpp: 4, renderable: true, depth: true, stencil: true },
  260: {
    format: "depth32float-stencil8",
    bpp: 8,
    renderable: true,
    depth: true,
    stencil: true,
    optionalFeature: "depth32float-stencil8",
    fallbackFormat: "depth24plus-stencil8",
  },
});

export function mapMetalPixelFormat(mtlFmt, device = null, options = null) {
  const entry = MTL_PIXEL_FORMAT_TABLE[mtlFmt];
  if (entry) {
    if (entry.optionalFeature && device?.features && !device.features.has(entry.optionalFeature)) {
      return {
        ...entry,
        format: entry.fallbackFormat,
      };
    }
    return entry;
  }
  const bcInfo = getBcFormatInfo(mtlFmt);
  if (!bcInfo) {
    throw new RangeError(`unsupported MTLPixelFormat ${mtlFmt}`);
  }
  const forceSwBc = Boolean(options?.forceSwBc);
  const useHwBc =
    !forceSwBc && Boolean(device?.features && device.features.has("texture-compression-bc"));
  if (useHwBc) {
    return {
      format: bcInfo.hwFormat,
      bpp: 0,
      blockBytes: bcInfo.blockBytes,
      blockWidth: 4,
      blockHeight: 4,
      renderable: false,
      filterable: true,
      storage: false,
      compressed: true,
      bc: true,
      swBc: false,
      swMtlFormat: 0,
      viewFormatSibling: bcInfo.hwViewSibling,
    };
  }
  return {
    format: bcInfo.swFormat,
    bpp: bcInfo.decodedPixelBytes,
    blockBytes: bcInfo.blockBytes,
    blockWidth: 4,
    blockHeight: 4,
    renderable: false,
    filterable: true,
    storage: false,
    compressed: false,
    bc: true,
    swBc: true,
    swMtlFormat: mtlFmt,
    decodedMtlFormat: bcInfo.swMtlFormat,
    viewFormatSibling: bcInfo.swViewSibling,
  };
}

const MTL_VERTEX_FORMAT_TABLE = Object.freeze({
  1: "uint8x2",
  3: "uint8x4",
  4: "sint8x2",
  6: "sint8x4",
  7: "unorm8x2",
  9: "unorm8x4",
  10: "snorm8x2",
  12: "snorm8x4",
  13: "uint16x2",
  15: "uint16x4",
  16: "sint16x2",
  18: "sint16x4",
  19: "unorm16x2",
  21: "unorm16x4",
  22: "snorm16x2",
  24: "snorm16x4",
  25: "float16x2",
  27: "float16x4",
  28: "float32",
  29: "float32x2",
  30: "float32x3",
  31: "float32x4",
  32: "sint32",
  33: "sint32x2",
  34: "sint32x3",
  35: "sint32x4",
  36: "uint32",
  37: "uint32x2",
  38: "uint32x3",
  39: "uint32x4",
  41: "unorm10-10-10-2",
  42: "unorm8x4-bgra",
});

export function mapMetalVertexFormat(mtlFmt) {
  const fmt = MTL_VERTEX_FORMAT_TABLE[mtlFmt];
  if (!fmt) {
    throw new RangeError(`unsupported MTLVertexFormat ${mtlFmt}`);
  }
  return fmt;
}

const MTL_COMPARE_FUNCS = [
  "never",
  "less",
  "equal",
  "less-equal",
  "greater",
  "not-equal",
  "greater-equal",
  "always",
];

export function mapMetalCompare(fn) {
  return MTL_COMPARE_FUNCS[fn] || "always";
}

const MTL_STENCIL_OPS = [
  "keep",
  "zero",
  "replace",
  "increment-clamp",
  "decrement-clamp",
  "invert",
  "increment-wrap",
  "decrement-wrap",
];

export function mapMetalStencilOp(op) {
  return MTL_STENCIL_OPS[op] || "keep";
}

const MTL_BLEND_OPS = ["add", "subtract", "reverse-subtract", "min", "max"];

export function mapMetalBlendOp(op) {
  return MTL_BLEND_OPS[op] || "add";
}

const MTL_BLEND_FACTORS = [
  "zero",
  "one",
  "src",
  "one-minus-src",
  "src-alpha",
  "one-minus-src-alpha",
  "dst",
  "one-minus-dst",
  "dst-alpha",
  "one-minus-dst-alpha",
  "src-alpha-saturated",
  "constant",
  "one-minus-constant",
  "constant",
  "one-minus-constant",
  "src1",
  "one-minus-src1",
  "src1-alpha",
  "one-minus-src1-alpha",
];

export function mapMetalBlendFactor(f) {
  return MTL_BLEND_FACTORS[f] || "one";
}

/**
 * Convert Apple MTLColorWriteMask (R=8, G=4, B=2, A=1) to WebGPU GPUColorWrite (R=1, G=2, B=4, A=8).
 */
export function mapMetalColorWriteMask(mtlMask) {
  const m = mtlMask & 0xf;
  let out = 0;
  if (m & 0x8) out |= 0x1;
  if (m & 0x4) out |= 0x2;
  if (m & 0x2) out |= 0x4;
  if (m & 0x1) out |= 0x8;
  return out;
}

export function mapMetalAddressMode(mode) {
  switch (mode) {
    case 0:
      return "clamp-to-edge";
    case 1:
      return "mirror-repeat";
    case 2:
      return "repeat";
    case 3:
      return "mirror-repeat";
    default:
      return "clamp-to-edge";
  }
}

export function mapMetalPrimitiveType(pt) {
  switch (pt) {
    case 0:
      return "point-list";
    case 1:
      return "line-list";
    case 2:
      return "line-strip";
    case 3:
      return "triangle-list";
    case 4:
      return "triangle-strip";
    default:
      return "triangle-list";
  }
}

export function mapMetalCullMode(mode) {
  if (mode === 1) return "front";
  if (mode === 2) return "back";
  return "none";
}

export function mapMetalFrontFace(winding) {
  return winding === 1 ? "ccw" : "cw";
}

export function mapMetalLoadAction(action) {
  return action === 1 ? "load" : "clear";
}

export function mapMetalStoreAction(action) {
  if (action === 0 || action === 2) return "discard";
  return "store";
}

function mapTextureDimensions(texType, width, height, depth, arrayLength) {
  switch (texType) {
    case 0: // 1D
      return { dimension: "1d", viewDimension: "1d", w: width, h: 1, d: 1, layers: 1 };
    case 1: // 1DArray -> WebGPU 2d-array of height 1
      return {
        dimension: "2d",
        viewDimension: "2d-array",
        w: width,
        h: 1,
        d: Math.max(1, arrayLength),
        layers: Math.max(1, arrayLength),
      };
    case 2: // 2D
      return { dimension: "2d", viewDimension: "2d", w: width, h: height, d: 1, layers: 1 };
    case 3: // 2DArray
      return {
        dimension: "2d",
        viewDimension: "2d-array",
        w: width,
        h: height,
        d: Math.max(1, arrayLength),
        layers: Math.max(1, arrayLength),
      };
    case 4: // 2DMultisample
      return {
        dimension: "2d",
        viewDimension: "2d",
        w: width,
        h: height,
        d: 1,
        layers: 1,
        multisampled: true,
      };
    case 5: // Cube
      return { dimension: "2d", viewDimension: "cube", w: width, h: height, d: 6, layers: 6 };
    case 6: // CubeArray
      return {
        dimension: "2d",
        viewDimension: "cube-array",
        w: width,
        h: height,
        d: Math.max(1, arrayLength) * 6,
        layers: Math.max(1, arrayLength) * 6,
      };
    case 7: // 3D
      return { dimension: "3d", viewDimension: "3d", w: width, h: height, d: depth, layers: 1 };
    case 8: // 2DMultisampleArray
      return {
        dimension: "2d",
        viewDimension: "2d-array",
        w: width,
        h: height,
        d: Math.max(1, arrayLength),
        layers: Math.max(1, arrayLength),
        multisampled: true,
      };
    default:
      throw new RangeError(`unsupported MTLTextureType ${texType}`);
  }
}

/**
 * Decode `struct kmtl_texture_desc` (80 bytes).
 */
export function decodeTextureDesc(bytes) {
  if (bytes.byteLength < 80) {
    throw new RangeError("truncated kmtl_texture_desc");
  }
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return {
    textureType: v.getUint32(0, true),
    pixelFormat: v.getUint32(4, true),
    width: v.getUint32(8, true),
    height: v.getUint32(12, true),
    depth: v.getUint32(16, true),
    mipmapLevelCount: v.getUint32(20, true),
    sampleCount: v.getUint32(24, true),
    arrayLength: v.getUint32(28, true),
    resourceOptions: v.getUint32(32, true),
    storageMode: v.getUint32(36, true),
    usage: v.getUint32(40, true),
    allowGpuOptimized: v.getUint32(44, true),
    parentHandle: v.getBigUint64(48, true),
    baseLevel: v.getUint32(56, true),
    levelCount: v.getUint32(60, true),
    baseSlice: v.getUint32(64, true),
    sliceCount: v.getUint32(68, true),
    swizzle: [bytes[72], bytes[73], bytes[74], bytes[75]],
    flags: v.getUint32(76, true),
  };
}

/**
 * Decode `struct kmtl_tex_region_req` (64 bytes).
 */
export function decodeTexRegionReq(bytes) {
  if (bytes.byteLength < 64) {
    throw new RangeError("truncated kmtl_tex_region_req");
  }
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return {
    x: v.getUint32(0, true),
    y: v.getUint32(4, true),
    z: v.getUint32(8, true),
    width: v.getUint32(12, true),
    height: v.getUint32(16, true),
    depth: v.getUint32(20, true),
    mipmapLevel: v.getUint32(24, true),
    slice: v.getUint32(28, true),
    bytesPerRow: toSafeNum(v.getBigUint64(32, true), "bytesPerRow"),
    bytesPerImage: toSafeNum(v.getBigUint64(40, true), "bytesPerImage"),
    dataLen: toSafeNum(v.getBigUint64(48, true), "dataLen"),
    flags: v.getUint32(56, true),
  };
}

/**
 * Decode `struct kmtl_sampler_desc` (64 bytes).
 */
export function decodeSamplerDesc(bytes) {
  if (bytes.byteLength < 64) {
    throw new RangeError("truncated kmtl_sampler_desc");
  }
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return {
    minFilter: v.getUint32(0, true),
    magFilter: v.getUint32(4, true),
    mipFilter: v.getUint32(8, true),
    maxAnisotropy: v.getUint32(12, true),
    sAddressMode: v.getUint32(16, true),
    tAddressMode: v.getUint32(20, true),
    rAddressMode: v.getUint32(24, true),
    borderColor: v.getUint32(28, true),
    normalizedCoordinates: v.getUint32(32, true) !== 0,
    compareFunction: v.getUint32(36, true),
    lodMinClamp: v.getFloat32(40, true),
    lodMaxClamp: v.getFloat32(44, true),
    lodAverage: v.getUint32(48, true) !== 0,
    supportArgumentBuffers: v.getUint32(52, true) !== 0,
  };
}

function decodeStencilDesc(v, off) {
  return {
    compare: v.getUint32(off, true),
    failOp: v.getUint32(off + 4, true),
    depthFailOp: v.getUint32(off + 8, true),
    passOp: v.getUint32(off + 12, true),
    readMask: v.getUint32(off + 16, true),
    writeMask: v.getUint32(off + 20, true),
  };
}

/**
 * Decode `struct kmtl_depth_stencil_desc` (64 bytes).
 */
export function decodeDepthStencilDesc(bytes) {
  if (bytes.byteLength < 64) {
    throw new RangeError("truncated kmtl_depth_stencil_desc");
  }
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return {
    depthCompareFunction: v.getUint32(0, true),
    depthWriteEnabled: v.getUint32(4, true) !== 0,
    hasFrontStencil: v.getUint32(8, true) !== 0,
    hasBackStencil: v.getUint32(12, true) !== 0,
    frontStencil: decodeStencilDesc(v, 16),
    backStencil: decodeStencilDesc(v, 40),
  };
}

/**
 * Decode `struct kmtl_render_pipeline_desc` (192B + attrs + layouts + label).
 */
export function decodeRenderPipelineDesc(bytes) {
  if (bytes.byteLength < 192) {
    throw new RangeError("truncated kmtl_render_pipeline_desc");
  }
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const vertexFnHandle = v.getBigUint64(0, true);
  const fragmentFnHandle = v.getBigUint64(8, true);
  const rasterSampleCount = v.getUint32(16, true) || 1;
  const depthPixelFormat = v.getUint32(20, true);
  const stencilPixelFormat = v.getUint32(24, true);
  const inputPrimitiveTopology = v.getUint32(28, true);
  const flags = v.getUint32(32, true);
  const numVertexAttrs = v.getUint32(36, true);
  const numVertexLayouts = v.getUint32(40, true);
  const labelLen = v.getUint32(44, true);

  const colorAttachments = [];
  for (let i = 0; i < 8; i++) {
    const off = 64 + i * 16;
    colorAttachments.push({
      pixelFormat: v.getUint32(off, true),
      writeMask: v.getUint32(off + 4, true),
      blendingEnabled: bytes[off + 8] !== 0,
      rgbBlendOp: bytes[off + 9],
      alphaBlendOp: bytes[off + 10],
      srcRgbBlend: bytes[off + 11],
      dstRgbBlend: bytes[off + 12],
      srcAlphaBlend: bytes[off + 13],
      dstAlphaBlend: bytes[off + 14],
    });
  }

  let pos = 192;
  const need = pos + numVertexAttrs * 16 + numVertexLayouts * 16 + labelLen;
  if (need > bytes.byteLength) {
    throw new RangeError("truncated render pipeline trailing descriptors");
  }
  const vertexAttrs = [];
  for (let i = 0; i < numVertexAttrs; i++) {
    vertexAttrs.push({
      attrIndex: v.getUint32(pos, true),
      format: v.getUint32(pos + 4, true),
      offset: v.getUint32(pos + 8, true),
      bufferIndex: v.getUint32(pos + 12, true),
    });
    pos += 16;
  }
  const vertexLayouts = [];
  for (let i = 0; i < numVertexLayouts; i++) {
    vertexLayouts.push({
      layoutIndex: v.getUint32(pos, true),
      stride: v.getUint32(pos + 4, true),
      stepFunction: v.getUint32(pos + 8, true),
      stepRate: v.getUint32(pos + 12, true),
    });
    pos += 16;
  }
  const label =
    labelLen > 0
      ? new TextDecoder().decode(toUnsharedBytes(bytes.subarray(pos, pos + labelLen)))
      : "";
  return {
    vertexFnHandle,
    fragmentFnHandle,
    rasterSampleCount,
    depthPixelFormat,
    stencilPixelFormat,
    inputPrimitiveTopology,
    flags,
    colorAttachments,
    vertexAttrs,
    vertexLayouts,
    label,
  };
}

/**
 * Decode `struct kmtl_surface_desc` (32 bytes).
 */
export function decodeSurfaceDesc(bytes) {
  if (bytes.byteLength < 32) {
    throw kmtlError(GFX_ERR_INVAL, "truncated kmtl_surface_desc");
  }
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return {
    width: v.getUint32(0, true),
    height: v.getUint32(4, true),
    pixelFormat: v.getUint32(8, true),
    drawableCount: v.getUint32(12, true),
    flags: v.getUint32(16, true),
  };
}

/**
 * Encode `struct kmtl_surface_info` (32 bytes).
 */
export function encodeSurfaceInfo(info) {
  const out = new Uint8Array(32);
  const v = new DataView(out.buffer);
  v.setUint32(0, info.width >>> 0, true);
  v.setUint32(4, info.height >>> 0, true);
  v.setUint32(8, info.windowWidth >>> 0, true);
  v.setUint32(12, info.windowHeight >>> 0, true);
  v.setUint32(16, info.scaleMilli >>> 0, true);
  v.setUint32(20, info.pixelFormat >>> 0, true);
  v.setUint32(24, info.drawableCount >>> 0, true);
  v.setUint32(28, info.stateFlags >>> 0, true);
  return out;
}

/**
 * Encode `struct kmtl_drawable_info` (32 bytes).
 */
export function encodeDrawableInfo(info) {
  const out = new Uint8Array(32);
  const v = new DataView(out.buffer);
  v.setBigUint64(0, BigInt(info.drawableId), true);
  v.setBigUint64(8, BigInt(info.textureHandle), true);
  v.setUint32(16, info.width >>> 0, true);
  v.setUint32(20, info.height >>> 0, true);
  v.setUint32(24, info.pixelFormat >>> 0, true);
  v.setUint32(28, info.stateFlags >>> 0, true);
  return out;
}

/**
 * Decode `struct kmtl_present_req` (32 bytes).
 */
export function decodePresentReq(bytes) {
  if (bytes.byteLength < 32) {
    throw kmtlError(GFX_ERR_INVAL, "truncated kmtl_present_req");
  }
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return {
    drawableId: v.getBigUint64(0, true),
    flags: v.getUint32(8, true),
    targetTimeNs: v.getBigUint64(16, true),
    minDurationNs: v.getBigUint64(24, true),
  };
}

/**
 * Decode a single graphics, texture-blit, or display command record from a command stream.
 * Returns null if `op` is not a graphics/display command.
 */
export function decodeGraphicsCmd(op, flags, size, view, bytes, pos) {
  switch (op) {
    case KMTL_GFX_CMD.SET_COMPUTE_TEXTURE:
    case KMTL_GFX_CMD.SET_VERTEX_TEXTURE:
    case KMTL_GFX_CMD.SET_FRAGMENT_TEXTURE:
      if (size < 24) throw new RangeError("truncated SET_TEXTURE");
      return {
        op,
        slot: view.getUint32(pos + 8, true),
        texHandle: view.getBigUint64(pos + 16, true),
      };
    case KMTL_GFX_CMD.SET_COMPUTE_SAMPLER:
    case KMTL_GFX_CMD.SET_VERTEX_SAMPLER:
    case KMTL_GFX_CMD.SET_FRAGMENT_SAMPLER:
      if (size < 32) throw new RangeError("truncated SET_SAMPLER");
      return {
        op,
        slot: view.getUint32(pos + 8, true),
        flags: view.getUint32(pos + 12, true),
        samplerHandle: view.getBigUint64(pos + 16, true),
        lodMin: view.getFloat32(pos + 24, true),
        lodMax: view.getFloat32(pos + 28, true),
      };
    case KMTL_GFX_CMD.BLIT_COPY_BUFFER_TO_TEXTURE:
    case KMTL_GFX_CMD.BLIT_COPY_TEXTURE_TO_BUFFER:
      if (size < 88) throw new RangeError("truncated BLIT_BUF_TEX");
      return {
        op,
        bufHandle: view.getBigUint64(pos + 8, true),
        bufOffset: toSafeNum(view.getBigUint64(pos + 16, true), "bufOffset"),
        bytesPerRow: toSafeNum(view.getBigUint64(pos + 24, true), "bytesPerRow"),
        bytesPerImage: toSafeNum(view.getBigUint64(pos + 32, true), "bytesPerImage"),
        texHandle: view.getBigUint64(pos + 40, true),
        slice: view.getUint32(pos + 48, true),
        level: view.getUint32(pos + 52, true),
        ox: view.getUint32(pos + 56, true),
        oy: view.getUint32(pos + 60, true),
        oz: view.getUint32(pos + 64, true),
        w: view.getUint32(pos + 68, true),
        h: view.getUint32(pos + 72, true),
        d: view.getUint32(pos + 76, true),
        options: view.getUint32(pos + 80, true),
      };
    case KMTL_GFX_CMD.BLIT_COPY_TEXTURE_TO_TEXTURE:
      if (size < 80) throw new RangeError("truncated BLIT_TEX_TEX");
      return {
        op,
        srcHandle: view.getBigUint64(pos + 8, true),
        dstHandle: view.getBigUint64(pos + 16, true),
        srcSlice: view.getUint32(pos + 24, true),
        srcLevel: view.getUint32(pos + 28, true),
        srcX: view.getUint32(pos + 32, true),
        srcY: view.getUint32(pos + 36, true),
        srcZ: view.getUint32(pos + 40, true),
        w: view.getUint32(pos + 44, true),
        h: view.getUint32(pos + 48, true),
        d: view.getUint32(pos + 52, true),
        dstSlice: view.getUint32(pos + 56, true),
        dstLevel: view.getUint32(pos + 60, true),
        dstX: view.getUint32(pos + 64, true),
        dstY: view.getUint32(pos + 68, true),
        dstZ: view.getUint32(pos + 72, true),
      };
    case KMTL_GFX_CMD.BLIT_GENERATE_MIPMAPS:
      if (size < 16) throw new RangeError("truncated BLIT_GENERATE_MIPMAPS");
      return { op, texHandle: view.getBigUint64(pos + 8, true) };
    case KMTL_GFX_CMD.BEGIN_RENDER_PASS: {
      if (size < 144) throw new RangeError("truncated BEGIN_RENDER_PASS");
      const colorCount = view.getUint32(pos + 8, true);
      if (colorCount > 8 || size < 144 + colorCount * 80) {
        throw new RangeError("invalid BEGIN_RENDER_PASS color count");
      }
      const depthOff = pos + 32;
      const depth = {
        texHandle: view.getBigUint64(depthOff, true),
        resolveTexHandle: view.getBigUint64(depthOff + 8, true),
        level: view.getUint32(depthOff + 16, true),
        slice: view.getUint32(depthOff + 20, true),
        depthPlane: view.getUint32(depthOff + 24, true),
        resolveLevel: view.getUint32(depthOff + 28, true),
        resolveSlice: view.getUint32(depthOff + 32, true),
        resolveDepthPlane: view.getUint32(depthOff + 36, true),
        loadAction: view.getUint16(depthOff + 40, true),
        storeAction: view.getUint16(depthOff + 42, true),
        resolveFilter: view.getUint32(depthOff + 44, true),
        clearDepth: view.getFloat64(depthOff + 48, true),
      };
      const stencilOff = pos + 88;
      const stencil = {
        texHandle: view.getBigUint64(stencilOff, true),
        resolveTexHandle: view.getBigUint64(stencilOff + 8, true),
        level: view.getUint32(stencilOff + 16, true),
        slice: view.getUint32(stencilOff + 20, true),
        depthPlane: view.getUint32(stencilOff + 24, true),
        resolveLevel: view.getUint32(stencilOff + 28, true),
        resolveSlice: view.getUint32(stencilOff + 32, true),
        resolveDepthPlane: view.getUint32(stencilOff + 36, true),
        loadAction: view.getUint16(stencilOff + 40, true),
        storeAction: view.getUint16(stencilOff + 42, true),
        resolveFilter: view.getUint32(stencilOff + 44, true),
        clearStencil: view.getUint32(stencilOff + 48, true),
      };
      const colors = [];
      for (let i = 0; i < colorCount; i++) {
        const co = pos + 144 + i * 80;
        colors.push({
          texHandle: view.getBigUint64(co, true),
          resolveTexHandle: view.getBigUint64(co + 8, true),
          level: view.getUint32(co + 16, true),
          slice: view.getUint32(co + 20, true),
          depthPlane: view.getUint32(co + 24, true),
          resolveLevel: view.getUint32(co + 28, true),
          resolveSlice: view.getUint32(co + 32, true),
          resolveDepthPlane: view.getUint32(co + 36, true),
          loadAction: view.getUint16(co + 40, true),
          storeAction: view.getUint16(co + 42, true),
          storeActionOptions: view.getUint32(co + 44, true),
          clearColor: {
            r: view.getFloat64(co + 48, true),
            g: view.getFloat64(co + 56, true),
            b: view.getFloat64(co + 64, true),
            a: view.getFloat64(co + 72, true),
          },
        });
      }
      return {
        op,
        rtWidth: view.getUint32(pos + 16, true),
        rtHeight: view.getUint32(pos + 20, true),
        rtArrayLength: view.getUint32(pos + 24, true),
        defaultSampleCount: view.getUint32(pos + 28, true),
        depth,
        stencil,
        colors,
      };
    }
    case KMTL_GFX_CMD.SET_RENDER_PIPELINE:
      if (size < 16) throw new RangeError("truncated SET_RENDER_PIPELINE");
      return { op, psoHandle: view.getBigUint64(pos + 8, true) };
    case KMTL_GFX_CMD.SET_VIEWPORT:
      if (size < 56) throw new RangeError("truncated SET_VIEWPORT");
      return {
        op,
        originX: view.getFloat64(pos + 8, true),
        originY: view.getFloat64(pos + 16, true),
        width: view.getFloat64(pos + 24, true),
        height: view.getFloat64(pos + 32, true),
        znear: view.getFloat64(pos + 40, true),
        zfar: view.getFloat64(pos + 48, true),
      };
    case KMTL_GFX_CMD.SET_VIEWPORTS: {
      if (size < 16) throw new RangeError("truncated SET_VIEWPORTS");
      const count = view.getUint32(pos + 8, true);
      if (count === 0 || size < 16 + count * 48) throw new RangeError("bad SET_VIEWPORTS");
      return {
        op,
        originX: view.getFloat64(pos + 16, true),
        originY: view.getFloat64(pos + 24, true),
        width: view.getFloat64(pos + 32, true),
        height: view.getFloat64(pos + 40, true),
        znear: view.getFloat64(pos + 48, true),
        zfar: view.getFloat64(pos + 56, true),
      };
    }
    case KMTL_GFX_CMD.SET_SCISSOR_RECT:
      if (size < 40) throw new RangeError("truncated SET_SCISSOR_RECT");
      return {
        op,
        x: toSafeNum(view.getBigUint64(pos + 8, true), "scissor.x"),
        y: toSafeNum(view.getBigUint64(pos + 16, true), "scissor.y"),
        width: toSafeNum(view.getBigUint64(pos + 24, true), "scissor.width"),
        height: toSafeNum(view.getBigUint64(pos + 32, true), "scissor.height"),
      };
    case KMTL_GFX_CMD.SET_SCISSOR_RECTS: {
      if (size < 16) throw new RangeError("truncated SET_SCISSOR_RECTS");
      const count = view.getUint32(pos + 8, true);
      if (count === 0 || size < 16 + count * 32) throw new RangeError("bad SET_SCISSOR_RECTS");
      return {
        op,
        x: toSafeNum(view.getBigUint64(pos + 16, true), "scissor.x"),
        y: toSafeNum(view.getBigUint64(pos + 24, true), "scissor.y"),
        width: toSafeNum(view.getBigUint64(pos + 32, true), "scissor.width"),
        height: toSafeNum(view.getBigUint64(pos + 40, true), "scissor.height"),
      };
    }
    case KMTL_GFX_CMD.SET_CULL_MODE:
      if (size < 16) throw new RangeError("truncated SET_CULL_MODE");
      return { op, mode: view.getUint32(pos + 8, true) };
    case KMTL_GFX_CMD.SET_FRONT_FACING_WINDING:
      if (size < 16) throw new RangeError("truncated SET_FRONT_FACING_WINDING");
      return { op, winding: view.getUint32(pos + 8, true) };
    case KMTL_GFX_CMD.SET_TRIANGLE_FILL_MODE:
      if (size < 16) throw new RangeError("truncated SET_TRIANGLE_FILL_MODE");
      return { op, mode: view.getUint32(pos + 8, true) };
    case KMTL_GFX_CMD.SET_DEPTH_STENCIL_STATE:
      if (size < 16) throw new RangeError("truncated SET_DEPTH_STENCIL_STATE");
      return { op, stateHandle: view.getBigUint64(pos + 8, true) };
    case KMTL_GFX_CMD.SET_DEPTH_BIAS:
      if (size < 24) throw new RangeError("truncated SET_DEPTH_BIAS");
      return {
        op,
        depthBias: view.getFloat32(pos + 8, true),
        slopeScale: view.getFloat32(pos + 12, true),
        clamp: view.getFloat32(pos + 16, true),
      };
    case KMTL_GFX_CMD.SET_DEPTH_CLIP_MODE:
      if (size < 16) throw new RangeError("truncated SET_DEPTH_CLIP_MODE");
      return { op, mode: view.getUint32(pos + 8, true) };
    case KMTL_GFX_CMD.SET_STENCIL_REF:
      if (size < 16) throw new RangeError("truncated SET_STENCIL_REF");
      return {
        op,
        front: view.getUint32(pos + 8, true),
        back: flags & 1 ? view.getUint32(pos + 12, true) : view.getUint32(pos + 8, true),
      };
    case KMTL_GFX_CMD.SET_BLEND_COLOR:
      if (size < 24) throw new RangeError("truncated SET_BLEND_COLOR");
      return {
        op,
        r: view.getFloat32(pos + 8, true),
        g: view.getFloat32(pos + 12, true),
        b: view.getFloat32(pos + 16, true),
        a: view.getFloat32(pos + 20, true),
      };
    case KMTL_GFX_CMD.SET_VERTEX_BUFFER:
    case KMTL_GFX_CMD.SET_FRAGMENT_BUFFER:
      if (size < 32) throw new RangeError("truncated SET_STAGE_BUFFER");
      return {
        op,
        slot: view.getUint32(pos + 8, true),
        bufHandle: view.getBigUint64(pos + 16, true),
        offset: toSafeNum(view.getBigUint64(pos + 24, true), "stage buffer offset"),
      };
    case KMTL_GFX_CMD.SET_VERTEX_BUFFER_OFFSET:
    case KMTL_GFX_CMD.SET_FRAGMENT_BUFFER_OFFSET:
      if (size < 24) throw new RangeError("truncated SET_STAGE_BUFFER_OFFSET");
      return {
        op,
        slot: view.getUint32(pos + 8, true),
        offset: toSafeNum(view.getBigUint64(pos + 16, true), "stage buffer offset"),
      };
    case KMTL_GFX_CMD.SET_VERTEX_BYTES:
    case KMTL_GFX_CMD.SET_FRAGMENT_BYTES: {
      if (size < 16) throw new RangeError("truncated SET_STAGE_BYTES");
      const slot = view.getUint32(pos + 8, true);
      const length = view.getUint32(pos + 12, true);
      if (length === 0 || length > MAX_SET_BYTES || 16 + length > size) {
        throw new RangeError("invalid SET_STAGE_BYTES length");
      }
      return {
        op,
        slot,
        data: bytes.slice(pos + 16, pos + 16 + length),
      };
    }
    case KMTL_GFX_CMD.DRAW_PRIMITIVES:
      if (size < 48) throw new RangeError("truncated DRAW_PRIMITIVES");
      return {
        op,
        primitiveType: view.getUint32(pos + 8, true),
        vertexStart: toSafeNum(view.getBigUint64(pos + 16, true), "vertexStart"),
        vertexCount: toSafeNum(view.getBigUint64(pos + 24, true), "vertexCount"),
        instanceCount: toSafeNum(view.getBigUint64(pos + 32, true), "instanceCount"),
        baseInstance: toSafeNum(view.getBigUint64(pos + 40, true), "baseInstance"),
      };
    case KMTL_GFX_CMD.DRAW_INDEXED_PRIMITIVES:
      if (size < 64) throw new RangeError("truncated DRAW_INDEXED_PRIMITIVES");
      return {
        op,
        primitiveType: view.getUint32(pos + 8, true),
        indexType: view.getUint32(pos + 12, true),
        indexCount: toSafeNum(view.getBigUint64(pos + 16, true), "indexCount"),
        indexBufHandle: view.getBigUint64(pos + 24, true),
        indexBufOffset: toSafeNum(view.getBigUint64(pos + 32, true), "indexBufOffset"),
        instanceCount: toSafeNum(view.getBigUint64(pos + 40, true), "instanceCount"),
        baseVertex: Number(view.getBigInt64(pos + 48, true)),
        baseInstance: toSafeNum(view.getBigUint64(pos + 56, true), "baseInstance"),
      };
    case KMTL_GFX_CMD.DRAW_PRIMITIVES_INDIRECT:
      if (size < 32) throw new RangeError("truncated DRAW_PRIMITIVES_INDIRECT");
      return {
        op,
        primitiveType: view.getUint32(pos + 8, true),
        bufHandle: view.getBigUint64(pos + 16, true),
        bufOffset: toSafeNum(view.getBigUint64(pos + 24, true), "indirect offset"),
      };
    case KMTL_GFX_CMD.DRAW_INDEXED_PRIMITIVES_INDIRECT:
      if (size < 48) throw new RangeError("truncated DRAW_INDEXED_PRIMITIVES_INDIRECT");
      return {
        op,
        primitiveType: view.getUint32(pos + 8, true),
        indexType: view.getUint32(pos + 12, true),
        indexBufHandle: view.getBigUint64(pos + 16, true),
        indexBufOffset: toSafeNum(view.getBigUint64(pos + 24, true), "index offset"),
        indirectBufHandle: view.getBigUint64(pos + 32, true),
        indirectBufOffset: toSafeNum(view.getBigUint64(pos + 40, true), "indirect offset"),
      };
    case KMTL_GFX_CMD.PRESENT_DRAWABLE:
      if (size < 48) throw new RangeError("truncated PRESENT_DRAWABLE");
      return {
        op,
        surfaceHandle: view.getBigUint64(pos + 8, true),
        drawableId: view.getBigUint64(pos + 16, true),
        flags: view.getUint32(pos + 24, true),
        targetTimeNs: view.getBigUint64(pos + 32, true),
        minDurationNs: view.getBigUint64(pos + 40, true),
      };
    default:
      return null;
  }
}

function stripWgslComments(code) {
  return code
    .replace(/\/\*[\s\S]*?\*\//g, " ")
    .replace(/\/\/[^\n]*/g, " ");
}

/**
 * Reflect entry points and `@group(G) @binding(B)` resource declarations from WGSL source.
 * Used to construct explicit `GPUBindGroupLayout`s containing only referenced bindings.
 */
export function reflectWgslModule(rawCode) {
  const code = stripWgslComments(String(rawCode || ""));
  const entryPoints = new Map();

  // Match @vertex / @fragment / @compute (with optional @workgroup_size(...) etc.) fn <name>
  const entryRe =
    /@(vertex|fragment|compute)\b(?:[^;{]*?)fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/g;
  let m;
  while ((m = entryRe.exec(code)) !== null) {
    const stageStr = m[1];
    const fnName = m[2];
    const stage =
      stageStr === "vertex"
        ? MTL_FUNCTION_TYPE.VERTEX
        : stageStr === "fragment"
          ? MTL_FUNCTION_TYPE.FRAGMENT
          : MTL_FUNCTION_TYPE.KERNEL;
    entryPoints.set(fnName, stage);
  }

  // Match @group(G) @binding(B) or @binding(B) @group(G) followed by var...
  const bindings = [];
  const bindRe =
    /(?:@group\(\s*(\d+)\s*\)\s*@binding\(\s*(\d+)\s*\)|@binding\(\s*(\d+)\s*\)\s*@group\(\s*(\d+)\s*\))\s*var(?:\s*<\s*([^>]+)\s*>)?\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^;=]+);/g;
  while ((m = bindRe.exec(code)) !== null) {
    const group = Number(m[1] !== undefined ? m[1] : m[4]);
    const binding = Number(m[2] !== undefined ? m[2] : m[3]);
    const addrSpace = (m[5] || "").replace(/\s+/g, "");
    const varName = m[6];
    const ty = m[7].trim();

    if (addrSpace.startsWith("uniform")) {
      bindings.push({
        group,
        binding,
        varName,
        kind: "buffer",
        bufferType: "uniform",
        readOnly: true,
      });
    } else if (addrSpace.startsWith("storage")) {
      const readWrite = addrSpace.includes("read_write");
      bindings.push({
        group,
        binding,
        varName,
        kind: "buffer",
        bufferType: readWrite ? "storage" : "read-only-storage",
        readOnly: !readWrite,
      });
    } else if (ty === "sampler") {
      bindings.push({
        group,
        binding,
        varName,
        kind: "sampler",
        samplerType: "filtering",
      });
    } else if (ty === "sampler_comparison") {
      bindings.push({
        group,
        binding,
        varName,
        kind: "sampler",
        samplerType: "comparison",
      });
    } else if (ty.startsWith("texture_storage_")) {
      const sm = /^texture_storage_(\w+)\s*<\s*([^,\s>]+)\s*,\s*([^>\s]+)\s*>/.exec(ty);
      if (sm) {
        const viewDimension = sm[1].replace(/_/g, "-");
        const format = sm[2];
        const access =
          sm[3] === "read"
            ? "read-only"
            : sm[3] === "read_write"
              ? "read-write"
              : "write-only";
        bindings.push({
          group,
          binding,
          varName,
          kind: "storageTexture",
          viewDimension,
          format,
          access,
        });
      }
    } else if (ty.startsWith("texture_depth_")) {
      const multisampled = ty.includes("multisampled");
      let viewDimension = "2d";
      if (ty.includes("2d_array")) viewDimension = "2d-array";
      else if (ty.includes("cube_array")) viewDimension = "cube-array";
      else if (ty.includes("cube")) viewDimension = "cube";
      bindings.push({
        group,
        binding,
        varName,
        kind: "texture",
        sampleType: "depth",
        viewDimension,
        multisampled,
      });
    } else if (ty.startsWith("texture_multisampled_2d")) {
      const inner = /<\s*(\w+)\s*>/.exec(ty)?.[1] || "f32";
      bindings.push({
        group,
        binding,
        varName,
        kind: "texture",
        sampleType: inner === "u32" ? "uint" : inner === "i32" ? "sint" : "unfilterable-float",
        viewDimension: "2d",
        multisampled: true,
      });
    } else if (ty.startsWith("texture_")) {
      const tm = /^texture_(1d|2d_array|2d|cube_array|cube|3d)\s*<\s*(\w+)\s*>/.exec(ty);
      if (tm) {
        const viewDimension = tm[1].replace(/_/g, "-");
        const inner = tm[2];
        const sampleType = inner === "u32" ? "uint" : inner === "i32" ? "sint" : "float";
        bindings.push({
          group,
          binding,
          varName,
          kind: "texture",
          sampleType,
          viewDimension,
          multisampled: false,
        });
      }
    }
  }

  const functionBodies = extractWgslFunctionBodies(code);
  return { entryPoints, bindings, functionBodies };
}

function extractWgslFunctionBodies(code) {
  const bodies = new Map();
  const fnRe = /\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/g;
  let m;
  while ((m = fnRe.exec(code)) !== null) {
    const fnName = m[1];
    let i = m.index + m[0].length;
    let paren = 1;
    while (i < code.length && paren > 0) {
      const ch = code[i++];
      if (ch === "(") paren++;
      else if (ch === ")") paren--;
    }
    const braceStart = code.indexOf("{", i);
    if (braceStart < 0) continue;
    let depth = 0;
    let j = braceStart;
    while (j < code.length) {
      const ch = code[j++];
      if (ch === "{") depth++;
      else if (ch === "}") {
        depth--;
        if (depth === 0) break;
      }
    }
    bodies.set(fnName, code.slice(braceStart, j));
  }
  return bodies;
}

export function filterBindingsForEntryPoint(reflected, entryPointName) {
  if (!reflected || !Array.isArray(reflected.bindings)) {
    return [];
  }
  const bodies = reflected.functionBodies;
  if (!bodies || !entryPointName || !bodies.has(entryPointName)) {
    return reflected.bindings;
  }
  const visited = new Set();
  const queue = [entryPointName];
  let reachable = "";
  while (queue.length > 0) {
    const cur = queue.shift();
    if (visited.has(cur)) continue;
    visited.add(cur);
    const body = bodies.get(cur);
    if (!body) continue;
    reachable += "\n" + body;
    for (const candidate of bodies.keys()) {
      if (!visited.has(candidate) && new RegExp(`\\b${candidate}\\s*\\(`).test(body)) {
        queue.push(candidate);
      }
    }
  }
  return reflected.bindings.filter(
    (b) => !b.varName || new RegExp(`\\b${b.varName}\\b`).test(reachable),
  );
}

function buildBglEntry(b, visibility) {
  if (b.kind === "buffer") {
    return {
      binding: b.binding,
      visibility,
      buffer: { type: b.bufferType },
    };
  }
  if (b.kind === "sampler") {
    return {
      binding: b.binding,
      visibility,
      sampler: { type: b.samplerType },
    };
  }
  if (b.kind === "storageTexture") {
    return {
      binding: b.binding,
      visibility,
      storageTexture: {
        access: b.access,
        format: b.format,
        viewDimension: b.viewDimension,
      },
    };
  }
  return {
    binding: b.binding,
    visibility,
    texture: {
      sampleType: b.sampleType,
      viewDimension: b.viewDimension,
      multisampled: Boolean(b.multisampled),
    },
  };
}

const FULLSCREEN_BLIT_WGSL = /* wgsl */ `
struct BlitOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_blit(@builtin(vertex_index) vid: u32) -> BlitOut {
  var p = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  var uv = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(2.0, 1.0),
    vec2<f32>(0.0, -1.0)
  );
  var out: BlitOut;
  out.pos = vec4<f32>(p[vid], 0.0, 1.0);
  out.uv = uv[vid];
  return out;
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;

@fragment
fn fs_blit(in: BlitOut) -> @location(0) vec4<f32> {
  return textureSample(src_tex, src_samp, in.uv);
}
`;

export class WebGpuGraphicsEngine {
  /**
   * @param {import("./webgpu-metal-bridge.js").WebGpuMetalBridge} bridge
   * @param {{ onFramePresented?: (info: { width: number, height: number, fps: number, frameCount: number }) => void }} [options]
   */
  constructor(bridge, options = {}) {
    this.bridge = bridge;
    this.device = bridge.device;
    this._onFramePresented =
      typeof options.onFramePresented === "function" ? options.onFramePresented : null;

    this.textures = new Map();
    this.samplers = new Map();
    this.depthStencils = new Map();
    this.renderPipelines = new Map();
    this.surfaces = new Map();

    // Internal mipmap / canvas blit helper caches.
    this._blitModule = null;
    this._blitSampler = null;
    this._constexprSamplers = new Map();
    this._blitBgl = null;
    this._blitPipelines = new Map();

    // Reusable per-commit inline uniform/vertex ring buffer (eliminates per-draw createBuffer/destroy).
    this._inlineBuf = null;
    this._inlineBufSize = 65536;
    this._inlineOffset = 0;
    this._swBcScratch = null;

    // Live OffscreenCanvas presentation state.
    this._canvas = null;
    this._canvasCtx = null;
    this._canvasFormat = "bgra8unorm";
    this._displayWidth = 512;
    this._displayHeight = 512;
    this._displayScaleMilli = 1000;
    this._displayResized = false;
    this._displayHidden = false;
    this._nextLocalHandle = 0x1_0000_0000n;
    this._frameCount = 0;
    this._drawCallCount = 0;
    this._frameDrawCalls = 0;
    this._lastFrameDrawCalls = 0;
    this._fpsWindowStart = 0;
    this._fpsWindowFrames = 0;
    this._lastFrameTime = 0;
    this._lastFps = 0;
    this._lastPresentedTexHandle = 0n;
    this._lastPresentedWidth = 0;
    this._lastPresentedHeight = 0;
  }

  getStats() {
    return {
      frameCount: this._frameCount,
      fps: this._lastFps,
      drawCalls: this._drawCallCount,
      frameDrawCalls: this._lastFrameDrawCalls,
    };
  }

  _shaderStageBits() {
    const g = typeof GPUShaderStage !== "undefined" ? GPUShaderStage : null;
    return {
      VERTEX: g ? g.VERTEX : 0x1,
      FRAGMENT: g ? g.FRAGMENT : 0x2,
      COMPUTE: g ? g.COMPUTE : 0x4,
    };
  }

  _textureUsageBits() {
    const g = typeof GPUTextureUsage !== "undefined" ? GPUTextureUsage : null;
    return {
      COPY_SRC: g ? g.COPY_SRC : 0x01,
      COPY_DST: g ? g.COPY_DST : 0x02,
      TEXTURE_BINDING: g ? g.TEXTURE_BINDING : 0x04,
      STORAGE_BINDING: g ? g.STORAGE_BINDING : 0x08,
      RENDER_ATTACHMENT: g ? g.RENDER_ATTACHMENT : 0x10,
    };
  }

  /**
   * Attach a transferred OffscreenCanvas (or HTMLCanvasElement) for live GPU presentation.
   */
  attachCanvas(canvas, scaleMilli = 1000) {
    this._canvas = canvas || null;
    this._canvasCtx = null;
    if (Number.isFinite(scaleMilli) && scaleMilli > 0) {
      this._displayScaleMilli = Math.round(scaleMilli);
    }
    if (!canvas) return false;
    const ctx = canvas.getContext("webgpu");
    if (!ctx) {
      throw new Error("OffscreenCanvas.getContext('webgpu') returned null");
    }
    const gpuObj = typeof self !== "undefined" ? self.navigator?.gpu : null;
    this._canvasFormat =
      gpuObj && typeof gpuObj.getPreferredCanvasFormat === "function"
        ? gpuObj.getPreferredCanvasFormat()
        : "bgra8unorm";
    ctx.configure({
      device: this.device,
      format: this._canvasFormat,
      alphaMode: "opaque",
    });
    this._canvasCtx = ctx;
    if (canvas.width > 0 && canvas.height > 0) {
      this._displayWidth = Math.max(1, canvas.width | 0);
      this._displayHeight = Math.max(1, canvas.height | 0);
    }
    return true;
  }

  hasDisplayCanvas() {
    return Boolean(this._canvas && this._canvasCtx);
  }

  updateDisplayGeometry(width, height, scaleMilli = 0) {
    const maxDim = this._maxTextureDim2D();
    const w = Math.max(1, Math.min(maxDim, width | 0));
    const h = Math.max(1, Math.min(maxDim, height | 0));
    if (w !== this._displayWidth || h !== this._displayHeight) {
      this._displayWidth = w;
      this._displayHeight = h;
      this._displayResized = true;
    }
    if (Number.isFinite(scaleMilli) && scaleMilli > 0) {
      const nextScale = Math.round(scaleMilli);
      if (nextScale !== this._displayScaleMilli) {
        this._displayScaleMilli = nextScale;
        this._displayResized = true;
      }
    }
  }

  setDisplayHidden(hidden) {
    this._displayHidden = Boolean(hidden);
  }

  _ensureBlitPipeline(targetFormat) {
    let pso = this._blitPipelines.get(targetFormat);
    if (pso) {
      return { pipeline: pso, bgl: this._blitBgl, sampler: this._blitSampler };
    }
    if (!this._blitModule) {
      this._blitModule = this.device.createShaderModule({
        label: "kmtl-internal-blit",
        code: FULLSCREEN_BLIT_WGSL,
      });
    }
    if (!this._blitSampler) {
      this._blitSampler = this.device.createSampler({
        label: "kmtl-internal-blit-sampler",
        magFilter: "linear",
        minFilter: "linear",
        mipmapFilter: "linear",
        addressModeU: "clamp-to-edge",
        addressModeV: "clamp-to-edge",
      });
    }
    if (!this._blitBgl) {
      const stages = this._shaderStageBits();
      this._blitBgl = this.device.createBindGroupLayout({
        label: "kmtl-internal-blit-bgl",
        entries: [
          {
            binding: 0,
            visibility: stages.FRAGMENT,
            texture: { sampleType: "float", viewDimension: "2d", multisampled: false },
          },
          {
            binding: 1,
            visibility: stages.FRAGMENT,
            sampler: { type: "filtering" },
          },
        ],
      });
    }
    const layout = this.device.createPipelineLayout({
      label: `kmtl-internal-blit-layout-${targetFormat}`,
      bindGroupLayouts: [this._blitBgl],
    });
    pso = this.device.createRenderPipeline({
      label: `kmtl-internal-blit-${targetFormat}`,
      layout,
      vertex: { module: this._blitModule, entryPoint: "vs_blit" },
      fragment: {
        module: this._blitModule,
        entryPoint: "fs_blit",
        targets: [{ format: targetFormat }],
      },
      primitive: { topology: "triangle-list" },
    });
    this._blitPipelines.set(targetFormat, pso);
    return { pipeline: pso, bgl: this._blitBgl, sampler: this._blitSampler };
  }

  beginCommitFrame() {
    this._inlineOffset = 0;
  }

  _allocInlineSlice(data, align, ctx) {
    const alignedSize = alignUp4(data.byteLength);
    const effAlign = Math.max(4, align | 0);
    const alignedOff = alignUp(this._inlineOffset, effAlign);
    const usage =
      (GPUBufferUsage.UNIFORM || 0x40) |
      (GPUBufferUsage.STORAGE || 0x80) |
      (GPUBufferUsage.VERTEX || 0x20) |
      GPUBufferUsage.COPY_DST;
    const src =
      data.byteLength === alignedSize
        ? toUnsharedBytes(data)
        : (() => {
            const padded = new Uint8Array(alignedSize);
            padded.set(data);
            return padded;
          })();
    if (alignedSize <= this._inlineBufSize && alignedOff + alignedSize <= this._inlineBufSize) {
      if (!this._inlineBuf) {
        this._inlineBuf = this.device.createBuffer({
          label: "kmtl-gfx-inline-ring",
          size: this._inlineBufSize,
          usage,
        });
      }
      this.device.queue.writeBuffer(this._inlineBuf, alignedOff, src);
      this._inlineOffset = alignedOff + alignedSize;
      if (this.bridge._perf) {
        this.bridge._perf.inlineRingHits++;
      }
      return { buffer: this._inlineBuf, offset: alignedOff, size: alignedSize };
    }
    const tmp = this.device.createBuffer({ size: alignedSize, usage });
    this.device.queue.writeBuffer(tmp, 0, src);
    ctx.tempBuffers.push(tmp);
    return { buffer: tmp, offset: 0, size: alignedSize };
  }

  /**
   * Clear the attached OffscreenCanvas swapchain texture to opaque black so a branch
   * without live GPU surfaces never shows stale pixels from another universe.
   */
  clearDisplay() {
    this._lastPresentedTexHandle = 0n;
    this._lastPresentedWidth = 0;
    this._lastPresentedHeight = 0;
    if (
      !this._canvas ||
      !this._canvasCtx ||
      !this.device ||
      this.bridge?.isLost?.() ||
      (this._canvas.width | 0) <= 0 ||
      (this._canvas.height | 0) <= 0
    ) {
      return;
    }
    try {
      const swapTex = this._canvasCtx.getCurrentTexture();
      const enc = this.device.createCommandEncoder({ label: "kmtl-clear-display" });
      const pass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: swapTex.createView(),
            loadOp: "clear",
            storeOp: "store",
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          },
        ],
      });
      pass.end();
      this.device.queue.submit([enc.finish()]);
    } catch {
      // Ignore clear errors if canvas context is unconfigured or lost.
    }
  }

  /**
   * Present a texture handle onto the attached OffscreenCanvas swapchain texture.
   */
  presentTexture(texHandle, width = 0, height = 0, existingEncoder = null, opts = null) {
    const rec = this.textures.get(texHandle);
    if (!rec) {
      throw new Error(`unknown texture handle ${texHandle}`);
    }
    const targetW = width > 0 ? width : rec.width;
    const targetH = height > 0 ? height : rec.height;
    this._lastPresentedTexHandle = texHandle;
    this._lastPresentedWidth = targetW;
    this._lastPresentedHeight = targetH;
    return this.presentGpuTexture(
      rec.gpuTexture,
      targetW,
      targetH,
      rec.baseLevel || 0,
      rec.baseSlice || 0,
      existingEncoder,
      rec,
      opts,
    );
  }

  /**
   * Blit any 2D GPUTexture onto the attached OffscreenCanvas swapchain texture.
   */
  presentGpuTexture(
    gpuTexture,
    width,
    height,
    mipLevel = 0,
    arrayLayer = 0,
    existingEncoder = null,
    texRec = null,
    opts = null,
  ) {
    if (!this._canvas || !this._canvasCtx) {
      return null;
    }
    const w = Math.max(1, width | 0);
    const h = Math.max(1, height | 0);
    if (this._canvas.width !== w || this._canvas.height !== h) {
      this._canvas.width = w;
      this._canvas.height = h;
      this._canvasCtx.configure({
        device: this.device,
        format: this._canvasFormat,
        alphaMode: "opaque",
      });
    }
    const swapTex = this._canvasCtx.getCurrentTexture();
    const { pipeline, bgl, sampler } = this._ensureBlitPipeline(this._canvasFormat);
    let bg = null;
    if (
      texRec &&
      texRec._blitBgCache &&
      texRec._blitBgCache.mipLevel === mipLevel &&
      texRec._blitBgCache.arrayLayer === arrayLayer &&
      texRec._blitBgCache.bgl === bgl &&
      texRec._blitBgCache.sampler === sampler
    ) {
      bg = texRec._blitBgCache.bg;
    } else {
      const srcView = gpuTexture.createView({
        dimension: "2d",
        baseMipLevel: mipLevel,
        mipLevelCount: 1,
        baseArrayLayer: arrayLayer,
        arrayLayerCount: 1,
      });
      bg = this.device.createBindGroup({
        layout: bgl,
        entries: [
          { binding: 0, resource: srcView },
          { binding: 1, resource: sampler },
        ],
      });
      if (texRec) {
        texRec._blitBgCache = { mipLevel, arrayLayer, bgl, sampler, bg };
      }
    }
    const enc = existingEncoder || this.device.createCommandEncoder({ label: "kmtl-present" });
    const pass = enc.beginRenderPass({
      colorAttachments: [
        {
          view: swapTex.createView(),
          loadOp: "clear",
          storeOp: "store",
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        },
      ],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bg);
    pass.draw(3, 1, 0, 0);
    pass.end();
    if (!existingEncoder) {
      this.device.queue.submit([enc.finish()]);
      if (this.bridge._perf) {
        this.bridge._perf.submits++;
      }
    }

    if (opts && opts.countFrame === false) {
      return {
        width: w,
        height: h,
        scaleMilli: this._displayScaleMilli,
        fps: this._lastFps,
        frameCount: this._frameCount,
        drawCalls: this._drawCallCount,
        frameDrawCalls: this._lastFrameDrawCalls,
      };
    }

    this._frameCount++;
    this._lastFrameDrawCalls = this._frameDrawCalls;
    this._frameDrawCalls = 0;
    const now = performance.now();
    if (
      this._fpsWindowStart === 0 ||
      (this._lastFrameTime > 0 && now - this._lastFrameTime > 1000)
    ) {
      this._fpsWindowStart = now;
      this._fpsWindowFrames = 0;
      this._lastFps = 0;
    } else {
      this._fpsWindowFrames++;
      const dt = now - this._fpsWindowStart;
      if (dt >= 120 && this._fpsWindowFrames >= 2) {
        this._lastFps = Math.max(1, Math.round((this._fpsWindowFrames * 1000) / dt));
      }
      if (dt >= 500) {
        this._fpsWindowStart = now;
        this._fpsWindowFrames = 0;
      }
    }
    this._lastFrameTime = now;
    const info = {
      width: w,
      height: h,
      scaleMilli: this._displayScaleMilli,
      fps: this._lastFps,
      frameCount: this._frameCount,
      drawCalls: this._drawCallCount,
      frameDrawCalls: this._lastFrameDrawCalls,
    };
    if (this._onFramePresented) {
      try {
        this._onFramePresented(info);
      } catch {
        // UI callback must never fail rendering.
      }
    }
    return info;
  }

  // --- Display Surfaces & Swapchain Drawables ---

  _currentSurfaceStateFlags() {
    let flags = 0;
    if (this._displayResized) flags |= KMTL_SURFACE_STATE_RESIZED;
    if (this._displayHidden) flags |= KMTL_SURFACE_STATE_HIDDEN;
    return flags;
  }

  _liveCanvasDims() {
    const w =
      this._displayWidth > 0
        ? Math.max(1, this._displayWidth | 0)
        : this._canvas && this._canvas.width > 0
          ? Math.max(1, this._canvas.width | 0)
          : 512;
    const h =
      this._displayHeight > 0
        ? Math.max(1, this._displayHeight | 0)
        : this._canvas && this._canvas.height > 0
          ? Math.max(1, this._canvas.height | 0)
          : 512;
    return { width: w, height: h };
  }

  _buildSurfaceInfo(surface) {
    const live = this._liveCanvasDims();
    const stateFlags = this._currentSurfaceStateFlags();
    const info = {
      width: surface.width,
      height: surface.height,
      windowWidth: live.width,
      windowHeight: live.height,
      scaleMilli: this._displayScaleMilli,
      pixelFormat: surface.pixelFormat,
      drawableCount: surface.drawableCount,
      stateFlags,
    };
    return {
      ...info,
      infoBytes: encodeSurfaceInfo(info),
    };
  }

  _allocateSwapchainTexture(handle, width, height, pixelFormat, framebufferOnly) {
    const fmtInfo = mapMetalPixelFormat(pixelFormat, this.device);
    const tu = this._textureUsageBits();
    // Swapchain textures always carry TEXTURE_BINDING so presentTexture can blit them
    // onto the OffscreenCanvas swapchain even when framebufferOnly is requested.
    let usage = tu.RENDER_ATTACHMENT | tu.TEXTURE_BINDING | tu.COPY_SRC | tu.COPY_DST;
    if (!framebufferOnly && fmtInfo.storage) {
      usage |= tu.STORAGE_BINDING;
    }
    this.destroyTexture(handle, { allowSwapchain: true });
    const gpuTexture = this.device.createTexture({
      label: `kmtl-swapchain-tex-${handle}`,
      size: {
        width,
        height,
        depthOrArrayLayers: 1,
      },
      mipLevelCount: 1,
      sampleCount: 1,
      dimension: "2d",
      format: fmtInfo.format,
      usage,
    });
    const defaultView = gpuTexture.createView({ dimension: "2d" });
    const allocatedSize = BigInt(width) * BigInt(height) * BigInt(fmtInfo.bpp);
    this.textures.set(handle, {
      isView: false,
      isSwapchain: true,
      gpuTexture,
      defaultView,
      format: fmtInfo.format,
      fmtInfo,
      mtlPixelFormat: pixelFormat,
      textureType: 2, // MTLTextureType2D
      dimension: "2d",
      viewDimension: "2d",
      width,
      height,
      depth: 1,
      layers: 1,
      mipLevelCount: 1,
      sampleCount: 1,
      baseLevel: 0,
      baseSlice: 0,
      storageMode: framebufferOnly ? 2 : 0,
      allocatedSize,
      usage,
    });
  }

  _maxTextureDim2D() {
    const devMax = this.device?.limits?.maxTextureDimension2D;
    if (typeof devMax === "number" && devMax > 0) {
      return Math.min(KMTL_SURFACE_MAX_DIM, devMax);
    }
    return KMTL_SURFACE_MAX_DIM;
  }

  createSurface(handle, descBytes, texHandles = null) {
    this.bridge._assertAlive();
    const sd = descBytes instanceof Uint8Array ? decodeSurfaceDesc(descBytes) : descBytes;
    const maxDim = this._maxTextureDim2D();
    if (sd.width > maxDim || sd.height > maxDim) {
      throw kmtlError(GFX_ERR_INVAL, "invalid surface dimensions");
    }
    const pf = sd.pixelFormat === 0 ? MTL_FMT.BGRA8_UNORM : sd.pixelFormat;
    if (!isValidSurfacePixelFormat(pf)) {
      throw kmtlError(GFX_ERR_INVAL, `unsupported display surface pixel format ${pf}`);
    }
    const live = this._liveCanvasDims();
    const width = Math.min(maxDim, sd.width > 0 ? sd.width : live.width);
    const height = Math.min(maxDim, sd.height > 0 ? sd.height : live.height);
    const dcount = clampSurfaceDrawableCount(sd.drawableCount);
    const framebufferOnly = (sd.flags & KMTL_SURFACE_FLAG_FRAMEBUFFER_ONLY) !== 0;
    const displaySync = (sd.flags & KMTL_SURFACE_FLAG_DISPLAY_SYNC) !== 0;

    let allocatedTexHandles;
    if (Array.isArray(texHandles) && texHandles.length > 0) {
      if (texHandles.length !== dcount) {
        throw kmtlError(GFX_ERR_INVAL, "surface texture handle count mismatch");
      }
      allocatedTexHandles = texHandles.map((h) => BigInt(h));
    } else {
      allocatedTexHandles = [];
      for (let i = 0; i < dcount; i++) {
        allocatedTexHandles.push(this._nextLocalHandle++);
      }
    }

    if (this.surfaces.has(handle)) {
      this.destroySurface(handle);
    }

    const slots = [];
    for (const th of allocatedTexHandles) {
      this._allocateSwapchainTexture(th, width, height, pf, framebufferOnly);
      slots.push({ texHandle: th, drawableId: 0n, acquired: false });
    }
    this._displayResized = false;
    const surface = {
      handle,
      width,
      height,
      pixelFormat: pf,
      drawableCount: dcount,
      framebufferOnly,
      displaySync,
      nextDrawableId: 0n,
      cursor: 0,
      slots,
    };
    this.surfaces.set(handle, surface);
    return {
      handle,
      texHandles: allocatedTexHandles,
      ...this._buildSurfaceInfo(surface),
    };
  }

  destroySurface(handle) {
    const surface = this.surfaces.get(handle);
    if (!surface) return;
    for (const slot of surface.slots) {
      this.destroyTexture(slot.texHandle, { allowSwapchain: true });
    }
    this.surfaces.delete(handle);
  }

  configureSurface(handle, descBytes, newTexHandles = null) {
    this.bridge._assertAlive();
    const surface = this.surfaces.get(handle);
    if (!surface) {
      throw kmtlError(GFX_ERR_NOENT, `unknown surface handle ${handle}`);
    }
    const sd = descBytes instanceof Uint8Array ? decodeSurfaceDesc(descBytes) : descBytes;
    const queryOnly = (sd.flags & KMTL_SURFACE_FLAG_QUERY_ONLY) !== 0;
    if (queryOnly) {
      return {
        handle,
        texHandles: surface.slots.map((s) => s.texHandle),
        ...this._buildSurfaceInfo(surface),
      };
    }

    const maxDim = this._maxTextureDim2D();
    if (sd.width > maxDim || sd.height > maxDim) {
      throw kmtlError(GFX_ERR_INVAL, "invalid surface dimensions");
    }
    const live = this._liveCanvasDims();
    const width = Math.min(maxDim, sd.width > 0 ? sd.width : live.width);
    const height = Math.min(maxDim, sd.height > 0 ? sd.height : live.height);
    const pf = sd.pixelFormat > 0 ? sd.pixelFormat : surface.pixelFormat;
    if (!isValidSurfacePixelFormat(pf)) {
      throw kmtlError(GFX_ERR_INVAL, `unsupported display surface pixel format ${pf}`);
    }
    const dcount = sd.drawableCount > 0 ? clampSurfaceDrawableCount(sd.drawableCount) : surface.drawableCount;
    const framebufferOnly = (sd.flags & KMTL_SURFACE_FLAG_FRAMEBUFFER_ONLY) !== 0;
    const displaySync = (sd.flags & KMTL_SURFACE_FLAG_DISPLAY_SYNC) !== 0;

    const forcedRebuild = Array.isArray(newTexHandles) && newTexHandles.length > 0;
    const needRebuild =
      forcedRebuild ||
      width !== surface.width ||
      height !== surface.height ||
      pf !== surface.pixelFormat ||
      dcount !== surface.drawableCount ||
      framebufferOnly !== surface.framebufferOnly;

    if (needRebuild) {
      let nextHandles;
      if (forcedRebuild) {
        if (newTexHandles.length !== dcount) {
          throw kmtlError(GFX_ERR_INVAL, "surface reconfigure texture handle count mismatch");
        }
        nextHandles = newTexHandles.map((h) => BigInt(h));
      } else {
        nextHandles = [];
        for (let i = 0; i < dcount; i++) {
          nextHandles.push(this._nextLocalHandle++);
        }
      }
      for (const oldSlot of surface.slots) {
        this.destroyTexture(oldSlot.texHandle, { allowSwapchain: true });
      }
      const slots = [];
      for (const th of nextHandles) {
        this._allocateSwapchainTexture(th, width, height, pf, framebufferOnly);
        slots.push({ texHandle: th, drawableId: 0n, acquired: false });
      }
      surface.width = width;
      surface.height = height;
      surface.pixelFormat = pf;
      surface.drawableCount = dcount;
      surface.framebufferOnly = framebufferOnly;
      surface.displaySync = displaySync;
      surface.cursor = 0;
      surface.slots = slots;
      this._displayResized = false;
    } else {
      surface.displaySync = displaySync;
    }

    return {
      handle,
      texHandles: surface.slots.map((s) => s.texHandle),
      ...this._buildSurfaceInfo(surface),
    };
  }

  acquireDrawable(surfaceHandle, flags = 0, forcedDrawableId = 0n, forcedTexHandle = 0n) {
    this.bridge._assertAlive();
    const surface = this.surfaces.get(surfaceHandle);
    if (!surface) {
      throw kmtlError(GFX_ERR_NOENT, `unknown surface handle ${surfaceHandle}`);
    }
    let chosenSlot = null;
    let drawableId = 0n;
    const forcedDid = BigInt(forcedDrawableId || 0n);
    const forcedTex = BigInt(forcedTexHandle || 0n);

    if (forcedDid !== 0n && forcedTex !== 0n) {
      chosenSlot = surface.slots.find((s) => s.texHandle === forcedTex) || null;
      if (!chosenSlot) {
        throw kmtlError(GFX_ERR_INVAL, `unknown swapchain texture handle ${forcedTex}`);
      }
      chosenSlot.acquired = true;
      chosenSlot.drawableId = forcedDid;
      drawableId = forcedDid;
      if (forcedDid > surface.nextDrawableId) {
        surface.nextDrawableId = forcedDid;
      }
    } else {
      const n = surface.slots.length;
      for (let i = 0; i < n; i++) {
        const idx = (surface.cursor + i) % n;
        const slot = surface.slots[idx];
        if (!slot.acquired) {
          surface.nextDrawableId += 1n;
          drawableId = surface.nextDrawableId;
          slot.acquired = true;
          slot.drawableId = drawableId;
          surface.cursor = (idx + 1) % n;
          chosenSlot = slot;
          break;
        }
      }
      if (!chosenSlot) {
        throw kmtlError(GFX_ERR_BUSY, "all swapchain drawables are currently acquired");
      }
    }

    const stateFlags = this._currentSurfaceStateFlags();
    const info = {
      drawableId,
      textureHandle: chosenSlot.texHandle,
      width: surface.width,
      height: surface.height,
      pixelFormat: surface.pixelFormat,
      stateFlags,
    };
    return {
      ...info,
      infoBytes: encodeDrawableInfo(info),
    };
  }

  presentSurfaceDrawable(
    surfaceHandle,
    drawableId,
    flags = 0,
    targetTimeNs = 0n,
    minDurationNs = 0n,
    existingEncoder = null,
  ) {
    this.bridge._assertAlive();
    const surface = this.surfaces.get(surfaceHandle);
    if (!surface) {
      throw kmtlError(GFX_ERR_NOENT, `unknown surface handle ${surfaceHandle}`);
    }
    const did = BigInt(drawableId);
    const slot = surface.slots.find((s) => s.acquired && s.drawableId === did) || null;
    if (!slot) {
      throw kmtlError(GFX_ERR_INVAL, `invalid or already presented drawable ${did}`);
    }
    slot.acquired = false;
    slot.drawableId = 0n;

    if ((flags & KMTL_PRESENT_FLAG_DISCARD) !== 0) {
      return {
        presentedTimeNs: 0n,
        stateFlags: 0,
        discarded: true,
        frameInfo: null,
      };
    }

    const frameInfo = this.presentTexture(
      slot.texHandle,
      surface.width,
      surface.height,
      existingEncoder,
    );
    const presentedTimeNs = BigInt(
      Math.max(1, Math.round((performance.now() - this.bridge._epochMs) * 1e6)),
    );
    return {
      presentedTimeNs,
      stateFlags: this._currentSurfaceStateFlags(),
      discarded: false,
      frameInfo,
    };
  }

  presentDrawable(surfaceHandle, reqBytes) {
    const pr = reqBytes instanceof Uint8Array ? decodePresentReq(reqBytes) : reqBytes;
    return this.presentSurfaceDrawable(
      surfaceHandle,
      pr.drawableId,
      pr.flags,
      pr.targetTimeNs,
      pr.minDurationNs,
    );
  }

  // --- Textures ---

  _getSwBcScratch(byteLength) {
    if (byteLength <= MAX_SW_BC_SCRATCH_BYTES) {
      if (!this._swBcScratch || this._swBcScratch.byteLength < byteLength) {
        const cap = Math.min(
          MAX_SW_BC_SCRATCH_BYTES,
          Math.max(4096, 1 << Math.ceil(Math.log2(Math.max(1, byteLength)))),
        );
        this._swBcScratch = new Uint8Array(cap);
      }
      return this._swBcScratch;
    }
    return new Uint8Array(byteLength);
  }

  createTexture(handle, descBytes, opts = null) {
    this.bridge._assertAlive();
    const rawDescBytes = descBytes instanceof Uint8Array ? new Uint8Array(descBytes) : null;
    const rawDescObj = rawDescBytes ? null : { ...descBytes };
    const td = rawDescBytes ? decodeTextureDesc(rawDescBytes) : descBytes;
    const bridgeForceSwBc = Boolean(opts?.forceSwBc || this.bridge?.forceSwBc);

    if (td.flags & KMTL_TEX_DESC_FLAG_VIEW) {
      const parent = this.textures.get(td.parentHandle);
      if (!parent) {
        throw new Error(`unknown parent texture handle ${td.parentHandle}`);
      }
      const parentIsBc = isBcMetalFormat(parent.mtlPixelFormat);
      const viewIsBc = isBcMetalFormat(td.pixelFormat);
      if (parentIsBc || viewIsBc) {
        if (!areBcFormatsViewCompatible(parent.mtlPixelFormat, td.pixelFormat)) {
          throw kmtlError(
            GFX_ERR_INVAL,
            `incompatible BC texture view pixel format ${td.pixelFormat} for parent ${parent.mtlPixelFormat}`,
          );
        }
      }
      const viewForceSwBc = bridgeForceSwBc || Boolean(parent.swBcMtlFormat);
      const fmtInfo = mapMetalPixelFormat(td.pixelFormat, this.device, {
        forceSwBc: viewForceSwBc,
      });
      const dims = mapTextureDimensions(
        td.textureType,
        parent.width,
        parent.height,
        parent.depth,
        td.sliceCount,
      );
      const view = parent.gpuTexture.createView({
        label: `kmtl-texview-${handle}`,
        format: fmtInfo.format,
        dimension: dims.viewDimension,
        baseMipLevel: td.baseLevel,
        mipLevelCount: td.levelCount,
        baseArrayLayer: td.baseSlice,
        arrayLayerCount: td.sliceCount,
      });
      this.destroyTexture(handle);
      this.textures.set(handle, {
        isView: true,
        parentHandle: td.parentHandle,
        gpuTexture: parent.gpuTexture,
        defaultView: view,
        format: fmtInfo.format,
        fmtInfo,
        mtlPixelFormat: td.pixelFormat,
        swBcMtlFormat: fmtInfo.swMtlFormat || 0,
        textureType: td.textureType,
        dimension: dims.dimension,
        viewDimension: dims.viewDimension,
        width: Math.max(1, parent.width >> td.baseLevel),
        height: Math.max(1, parent.height >> td.baseLevel),
        depth: parent.depth,
        layers: td.sliceCount,
        mipLevelCount: td.levelCount,
        sampleCount: parent.sampleCount,
        baseLevel: td.baseLevel,
        baseSlice: td.baseSlice,
        storageMode: parent.storageMode,
        allocatedSize: 0,
        usage: parent.usage || 0,
        rawDescBytes,
        rawDescObj,
      });
      return {
        allocatedSize: 0n,
        mipLevelCount: td.levelCount,
        sampleCount: parent.sampleCount,
      };
    }

    const dims = mapTextureDimensions(
      td.textureType,
      td.width,
      td.height,
      td.depth,
      td.arrayLength,
    );
    const maxDim2d = this._maxTextureDim2D();
    if (dims.dimension === "2d" && (dims.w > maxDim2d || dims.h > maxDim2d)) {
      throw kmtlError(GFX_ERR_INVAL, `2D texture exceeds maxTextureDimension2D (${maxDim2d})`);
    }
    const sampleCount = Math.max(1, td.sampleCount || 1);
    const mipLevelCount = Math.max(1, td.mipmapLevelCount || 1);
    const isBc = isBcMetalFormat(td.pixelFormat);
    if (isBc && sampleCount > 1) {
      throw kmtlError(GFX_ERR_INVAL, "multisampled BC textures are unsupported");
    }
    // WebGPU requires compressed 2D textures to have 4x4-aligned base dimensions; fall back to
    // software BC decoding cleanly for non-2D or non-multiple-of-4 base BC textures.
    const needSwForLayout =
      isBc && (dims.dimension !== "2d" || (dims.w & 3) !== 0 || (dims.h & 3) !== 0);
    const fmtInfo = mapMetalPixelFormat(td.pixelFormat, this.device, {
      forceSwBc: bridgeForceSwBc || needSwForLayout,
    });
    const tu = this._textureUsageBits();

    let usage = 0;
    const mtlUsage = td.usage || 0;
    if (sampleCount > 1) {
      // WebGPU forbids COPY_SRC / COPY_DST / STORAGE_BINDING on multisampled textures.
      usage = tu.RENDER_ATTACHMENT;
      if ((mtlUsage & 0x01) !== 0 || mtlUsage === 0) {
        usage |= tu.TEXTURE_BINDING;
      }
    } else {
      usage = tu.COPY_DST;
      if (!fmtInfo.stencil || fmtInfo.format === "stencil8") {
        // Note: depth24plus-stencil8 forbids COPY_SRC on depth aspect, allow COPY_SRC on color & depth32float & stencil8.
        if (fmtInfo.format !== "depth24plus-stencil8") {
          usage |= tu.COPY_SRC;
        }
      }
      if (mtlUsage === 0 || (mtlUsage & 0x01) !== 0) {
        usage |= tu.TEXTURE_BINDING;
      }
      if ((mtlUsage & 0x04) !== 0 && fmtInfo.renderable) {
        usage |= tu.RENDER_ATTACHMENT;
      }
      if ((mtlUsage & 0x02) !== 0 && fmtInfo.storage) {
        usage |= tu.STORAGE_BINDING;
      }
      // Renderable 2D textures with mipmaps need RENDER_ATTACHMENT + TEXTURE_BINDING for GPU generateMipmaps.
      if (
        dims.dimension === "2d" &&
        mipLevelCount > 1 &&
        fmtInfo.renderable &&
        !fmtInfo.depth &&
        !fmtInfo.stencil
      ) {
        usage |= tu.RENDER_ATTACHMENT | tu.TEXTURE_BINDING;
      }
      if ((fmtInfo.depth || fmtInfo.stencil) && fmtInfo.renderable) {
        usage |= tu.RENDER_ATTACHMENT;
      }
    }

    this.destroyTexture(handle);
    const createDesc = {
      label: `kmtl-tex-${handle}`,
      size: {
        width: dims.w,
        height: dims.h,
        depthOrArrayLayers: dims.d,
      },
      mipLevelCount,
      sampleCount,
      dimension: dims.dimension,
      format: fmtInfo.format,
      usage,
    };
    if (fmtInfo.viewFormatSibling && (usage & tu.STORAGE_BINDING) === 0) {
      createDesc.viewFormats = [fmtInfo.viewFormatSibling];
    }
    const gpuTexture = this.device.createTexture(createDesc);
    const defaultView = gpuTexture.createView({
      dimension: dims.viewDimension,
    });
    const allocatedSize = fmtInfo.compressed
      ? BigInt((dims.w + 3) >>> 2) *
        BigInt((dims.h + 3) >>> 2) *
        BigInt(dims.d) *
        BigInt(fmtInfo.blockBytes)
      : BigInt(dims.w) *
        BigInt(dims.h) *
        BigInt(dims.d) *
        BigInt(fmtInfo.bpp) *
        BigInt(sampleCount);

    this.textures.set(handle, {
      isView: false,
      gpuTexture,
      defaultView,
      format: fmtInfo.format,
      fmtInfo,
      mtlPixelFormat: td.pixelFormat,
      swBcMtlFormat: fmtInfo.swMtlFormat || 0,
      textureType: td.textureType,
      dimension: dims.dimension,
      viewDimension: dims.viewDimension,
      width: dims.w,
      height: dims.h,
      depth: dims.dimension === "3d" ? dims.d : 1,
      layers: dims.layers,
      mipLevelCount,
      sampleCount,
      baseLevel: 0,
      baseSlice: 0,
      storageMode: td.storageMode,
      allocatedSize,
      usage,
      rawDescBytes,
      rawDescObj,
    });
    return {
      allocatedSize,
      mipLevelCount,
      sampleCount,
    };
  }

  destroyTexture(handle, { allowSwapchain = false } = {}) {
    const rec = this.textures.get(handle);
    if (rec) {
      if (rec.isSwapchain && !allowSwapchain) {
        throw kmtlError(GFX_ERR_PERM, "cannot manually destroy swapchain texture");
      }
      if (!rec.isView && rec.gpuTexture && typeof rec.gpuTexture.destroy === "function") {
        rec.gpuTexture.destroy();
      }
      this.textures.delete(handle);
      if (handle === this._lastPresentedTexHandle) {
        this._lastPresentedTexHandle = 0n;
        this._lastPresentedWidth = 0;
        this._lastPresentedHeight = 0;
      }
    }
  }

  textureReplaceRegion(handle, payloadBytes) {
    this.bridge._assertAlive();
    const rec = this.textures.get(handle);
    if (!rec) {
      throw new Error(`unknown texture handle ${handle}`);
    }
    const rr = decodeTexRegionReq(payloadBytes);
    if (64 + rr.dataLen > payloadBytes.byteLength) {
      throw kmtlError(GFX_ERR_INVAL, "truncated textureReplaceRegion pixel payload");
    }
    const pixelBytes = payloadBytes.subarray(64, 64 + rr.dataLen);
    const originZ = rec.dimension === "3d" ? rr.z : rr.slice + (rec.baseSlice || 0);

    if (rec.swBcMtlFormat) {
      if ((rr.x & 3) !== 0 || (rr.y & 3) !== 0 || rr.width === 0 || rr.height === 0 || rr.depth === 0) {
        throw kmtlError(GFX_ERR_INVAL, "invalid BC textureReplaceRegion origin or extent");
      }
      const pxBytes = rec.fmtInfo.bpp;
      const dstBpr = rr.width * pxBytes;
      const dstBpi = dstBpr * rr.height;
      const dstTotal = dstBpi * rr.depth;
      if (!Number.isSafeInteger(dstTotal) || dstTotal <= 0 || dstTotal > MAX_SW_BC_DECODE_BYTES) {
        throw kmtlError(GFX_ERR_INVAL, "BC textureReplaceRegion decoded size out of bounds");
      }
      const scratch = this._getSwBcScratch(dstTotal);
      if (
        !decodeBcRegion(
          rec.swBcMtlFormat,
          pixelBytes,
          0,
          rr.bytesPerRow,
          rr.bytesPerImage,
          scratch,
          0,
          dstBpr,
          dstBpi,
          rr.width,
          rr.height,
          rr.depth,
        )
      ) {
        throw kmtlError(GFX_ERR_INVAL, "BC textureReplaceRegion source bounds or stride invalid");
      }
      const uploadBytes = scratch.byteLength === dstTotal ? scratch : scratch.subarray(0, dstTotal);
      this.device.queue.writeTexture(
        {
          texture: rec.gpuTexture,
          mipLevel: rr.mipmapLevel + (rec.baseLevel || 0),
          origin: { x: rr.x, y: rr.y, z: originZ },
        },
        uploadBytes,
        {
          offset: 0,
          bytesPerRow: dstBpr,
          rowsPerImage: rr.height,
        },
        {
          width: rr.width,
          height: rr.height,
          depthOrArrayLayers: rr.depth,
        },
      );
      return;
    }

    if (rec.fmtInfo.compressed) {
      if ((rr.x & 3) !== 0 || (rr.y & 3) !== 0 || rr.width === 0 || rr.height === 0 || rr.depth === 0) {
        throw kmtlError(GFX_ERR_INVAL, "invalid compressed textureReplaceRegion origin or extent");
      }
      const blocksW = (rr.width + 3) >>> 2;
      const blocksH = (rr.height + 3) >>> 2;
      const minRowBytes = blocksW * rec.fmtInfo.blockBytes;
      const bpr = rr.bytesPerRow > 0 ? rr.bytesPerRow : minRowBytes;
      if (bpr < minRowBytes) {
        throw kmtlError(GFX_ERR_INVAL, "compressed textureReplaceRegion bytesPerRow too small");
      }
      const rowsPerImage =
        rr.bytesPerImage > 0 && bpr > 0 ? Math.floor(rr.bytesPerImage / bpr) : blocksH;
      this.device.queue.writeTexture(
        {
          texture: rec.gpuTexture,
          mipLevel: rr.mipmapLevel + (rec.baseLevel || 0),
          origin: { x: rr.x, y: rr.y, z: originZ },
        },
        toUnsharedBytes(pixelBytes),
        {
          offset: 0,
          bytesPerRow: bpr,
          rowsPerImage,
        },
        {
          width: blocksW << 2,
          height: blocksH << 2,
          depthOrArrayLayers: rr.depth,
        },
      );
      return;
    }

    const minRowBytes = rr.width * rec.fmtInfo.bpp;
    const bpr = rr.bytesPerRow > 0 ? rr.bytesPerRow : minRowBytes;
    const rowsPerImage =
      rr.bytesPerImage > 0 && bpr > 0 ? Math.floor(rr.bytesPerImage / bpr) : rr.height;
    // queue.writeTexture supports arbitrary bytesPerRow directly without 256-byte alignment!
    this.device.queue.writeTexture(
      {
        texture: rec.gpuTexture,
        mipLevel: rr.mipmapLevel + (rec.baseLevel || 0),
        origin: { x: rr.x, y: rr.y, z: originZ },
      },
      toUnsharedBytes(pixelBytes),
      {
        offset: 0,
        bytesPerRow: bpr,
        rowsPerImage,
      },
      {
        width: rr.width,
        height: rr.height,
        depthOrArrayLayers: rr.depth,
      },
    );
  }

  async textureGetBytes(handle, reqBytes) {
    this.bridge._assertAlive();
    const rec = this.textures.get(handle);
    if (!rec) {
      throw new Error(`unknown texture handle ${handle}`);
    }
    if (rec.swBcMtlFormat) {
      throw kmtlError(GFX_ERR_UNSUPP, "textureGetBytes unsupported on software-decoded BC texture");
    }
    const rr = reqBytes instanceof Uint8Array ? decodeTexRegionReq(reqBytes) : reqBytes;
    const isCompressed = Boolean(rec.fmtInfo.compressed);
    const blocksW = isCompressed ? (rr.width + 3) >>> 2 : 0;
    const blocksH = isCompressed ? (rr.height + 3) >>> 2 : 0;
    const minRowBytes = isCompressed ? blocksW * rec.fmtInfo.blockBytes : rr.width * rec.fmtInfo.bpp;
    const rowCount = isCompressed ? blocksH : rr.height;
    const copyW = isCompressed ? blocksW << 2 : rr.width;
    const copyH = isCompressed ? blocksH << 2 : rr.height;
    const guestBpr = rr.bytesPerRow > 0 ? rr.bytesPerRow : minRowBytes;
    const guestBpi = rr.bytesPerImage > 0 ? rr.bytesPerImage : guestBpr * rowCount;
    const alignedBpr = alignUp256(minRowBytes);
    const alignedBpi = alignedBpr * rowCount;
    const totalAligned = alignUp4(alignedBpi * rr.depth);
    const originZ = rec.dimension === "3d" ? rr.z : rr.slice + (rec.baseSlice || 0);

    // Ensure any pending queued commits complete before reading back.
    await this.bridge.waitQueue();

    const staging = this.device.createBuffer({
      label: `kmtl-tex-getbytes-${handle}`,
      size: totalAligned,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    try {
      const enc = this.device.createCommandEncoder({ label: "kmtl-tex-getbytes" });
      enc.copyTextureToBuffer(
        {
          texture: rec.gpuTexture,
          mipLevel: rr.mipmapLevel + (rec.baseLevel || 0),
          origin: { x: rr.x, y: rr.y, z: originZ },
        },
        {
          buffer: staging,
          offset: 0,
          bytesPerRow: alignedBpr,
          rowsPerImage: rowCount,
        },
        {
          width: copyW,
          height: copyH,
          depthOrArrayLayers: rr.depth,
        },
      );
      this.device.queue.submit([enc.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const mapped = new Uint8Array(staging.getMappedRange());
      const out = new Uint8Array(rr.dataLen);
      for (let z = 0; z < rr.depth; z++) {
        for (let y = 0; y < rowCount; y++) {
          const srcOff = z * alignedBpi + y * alignedBpr;
          const dstOff = z * guestBpi + y * guestBpr;
          const copyLen = Math.min(minRowBytes, out.byteLength - dstOff);
          if (copyLen > 0) {
            out.set(mapped.subarray(srcOff, srcOff + copyLen), dstOff);
          }
        }
      }
      staging.unmap();
      return out;
    } finally {
      staging.destroy();
    }
  }

  // --- Samplers & Depth-Stencil States ---

  createSampler(handle, descBytes) {
    this.bridge._assertAlive();
    const rawDescBytes = descBytes instanceof Uint8Array ? new Uint8Array(descBytes) : null;
    const rawDescObj = rawDescBytes ? null : { ...descBytes };
    const sd = rawDescBytes ? decodeSamplerDesc(rawDescBytes) : descBytes;
    const minFilter = sd.minFilter === 1 ? "linear" : "nearest";
    const magFilter = sd.magFilter === 1 ? "linear" : "nearest";
    const mipmapFilter = sd.mipFilter === 2 ? "linear" : "nearest";
    // WebGPU requires linear min/mag/mipmap filters when maxAnisotropy > 1.
    const canAniso = minFilter === "linear" && magFilter === "linear" && mipmapFilter === "linear";
    const maxAnisotropy = canAniso ? Math.max(1, Math.min(16, sd.maxAnisotropy || 1)) : 1;
    const desc = {
      label: `kmtl-sampler-${handle}`,
      addressModeU: mapMetalAddressMode(sd.sAddressMode),
      addressModeV: mapMetalAddressMode(sd.tAddressMode),
      addressModeW: mapMetalAddressMode(sd.rAddressMode),
      magFilter,
      minFilter,
      mipmapFilter,
      lodMinClamp: Number.isFinite(sd.lodMinClamp) ? Math.max(0, sd.lodMinClamp) : 0,
      lodMaxClamp:
        Number.isFinite(sd.lodMaxClamp) && sd.lodMaxClamp < 1e6 ? Math.max(0, sd.lodMaxClamp) : 32,
      maxAnisotropy,
    };
    // Metal uses compareFunction == 0 (Never) to mean a regular non-comparison sampler.
    if (sd.compareFunction !== 0) {
      desc.compare = mapMetalCompare(sd.compareFunction);
    }
    const gpuSampler = this.device.createSampler(desc);
    this.samplers.set(handle, { gpuSampler, desc, rawDescBytes, rawDescObj });
  }

  destroySampler(handle) {
    this.samplers.delete(handle);
  }

  createDepthStencil(handle, descBytes) {
    this.bridge._assertAlive();
    const rawDescBytes = descBytes instanceof Uint8Array ? new Uint8Array(descBytes) : null;
    const rawDescObj = rawDescBytes ? null : structuredClone(descBytes);
    const dsd = rawDescBytes ? decodeDepthStencilDesc(rawDescBytes) : descBytes;
    this.depthStencils.set(handle, { ...dsd, _rawDescBytes: rawDescBytes, _rawDescObj: rawDescObj });
  }

  destroyDepthStencil(handle) {
    this.depthStencils.delete(handle);
  }

  // --- Render Pipelines & Dynamic State Variant Cache ---

  _ensureConstexprSampler(samplerType = "filtering") {
    const key = samplerType === "comparison" ? "comparison" : "filtering";
    let samp = this._constexprSamplers.get(key);
    if (samp) return samp;
    const desc = {
      label: `kmtl-constexpr-sampler-${key}`,
      magFilter: "linear",
      minFilter: "linear",
      mipmapFilter: "linear",
      addressModeU: "clamp-to-edge",
      addressModeV: "clamp-to-edge",
      addressModeW: "clamp-to-edge",
    };
    if (key === "comparison") {
      desc.compare = "less-equal";
    }
    samp = this.device.createSampler(desc);
    this._constexprSamplers.set(key, samp);
    return samp;
  }

  _resolveShaderStage(fnRec, stage, varyingLocations = null) {
    if (fnRec.libRec.kind === "wgsl") {
      const wgsl = fnRec.libRec.source;
      const reflected = fnRec.libRec.reflected || reflectWgslModule(wgsl);
      return {
        entryPoint: fnRec.name,
        wgsl,
        bindings: filterBindingsForEntryPoint(reflected, fnRec.name),
        varyingLocations: null,
        stage,
      };
    }
    if (typeof this.bridge._compileLibraryShader === "function") {
      const cacheKey =
        typeof this.bridge._buildGraphicsWgslCacheKey === "function"
          ? this.bridge._buildGraphicsWgslCacheKey(fnRec, stage, varyingLocations)
          : null;
      if (cacheKey && typeof this.bridge._getCachedWgsl === "function") {
        const hit = this.bridge._getCachedWgsl(cacheKey);
        if (hit) {
          return {
            entryPoint: hit.entryPoint,
            wgsl: hit.wgsl,
            bindings: hit.bindings,
            varyingLocations: hit.varyingLocations || null,
            stage: hit.stage || stage,
          };
        }
      }
      const t0 = performance.now();
      const compiled = this.bridge._compileLibraryShader(
        fnRec.libRec.handle,
        fnRec.name,
        stage,
        fnRec.constants,
        this.bridge.tier,
        varyingLocations,
      );
      const compileMs = Math.max(0.1, performance.now() - t0);
      const reflected = reflectWgslModule(compiled.wgsl);
      const entryPoint = compiled.entryPoint || fnRec.name;
      if (typeof this.bridge._recordCompiledShader === "function") {
        this.bridge._recordCompiledShader(fnRec.name, entryPoint, compileMs);
      }
      const hasTypedBindings =
        Array.isArray(compiled.bindings) &&
        compiled.bindings.length > 0 &&
        compiled.bindings.every((b) => typeof b.kind === "string");
      const resolved = {
        entryPoint,
        wgsl: compiled.wgsl,
        bindings: hasTypedBindings
          ? compiled.bindings
          : filterBindingsForEntryPoint(reflected, entryPoint),
        varyingLocations: compiled.graphics?.varyingLocations || null,
        stage: compiled.stage || stage,
      };
      if (cacheKey && typeof this.bridge._putCachedWgsl === "function") {
        this.bridge._putCachedWgsl(cacheKey, resolved);
      }
      return resolved;
    }
    throw new Error(
      `metallib ${stage === MTL_FUNCTION_TYPE.VERTEX ? "vertex" : "fragment"} shader '${fnRec.name}' requires air2-naga vertex/fragment lowering`,
    );
  }

  createRenderPipeline(handle, descBytes, fnOverrides = null) {
    this.bridge._assertAlive();
    const rawDescBytes = descBytes instanceof Uint8Array ? new Uint8Array(descBytes) : null;
    const rawDescObj = rawDescBytes ? null : descBytes;
    const rpd = rawDescBytes ? decodeRenderPipelineDesc(rawDescBytes) : descBytes;
    const vtxFn = fnOverrides?.vtxFn || this.bridge.functions.get(rpd.vertexFnHandle);
    if (!vtxFn) {
      throw new Error(`unknown vertex function handle ${rpd.vertexFnHandle}`);
    }
    const vtxResolved = this._resolveShaderStage(vtxFn, MTL_FUNCTION_TYPE.VERTEX);
    const vtxModule = this.device.createShaderModule({
      label: `${rpd.label || vtxResolved.entryPoint}-vs`,
      code: vtxResolved.wgsl,
    });

    let fragFn = null;
    let fragResolved = null;
    let fragModule = null;
    if (rpd.fragmentFnHandle !== 0n && rpd.fragmentFnHandle !== 0) {
      fragFn = fnOverrides?.fragFn || this.bridge.functions.get(rpd.fragmentFnHandle);
      if (!fragFn) {
        throw new Error(`unknown fragment function handle ${rpd.fragmentFnHandle}`);
      }
      fragResolved = this._resolveShaderStage(
        fragFn,
        MTL_FUNCTION_TYPE.FRAGMENT,
        vtxResolved.varyingLocations,
      );
      fragModule =
        fragResolved.wgsl === vtxResolved.wgsl
          ? vtxModule
          : this.device.createShaderModule({
              label: `${rpd.label || fragResolved.entryPoint}-fs`,
              code: fragResolved.wgsl,
            });
    }

    // Build explicit Group 0 (vertex) & Group 1 (fragment) BindGroupLayouts matching the graphics binding ABI.
    const stages = this._shaderStageBits();
    const group0Bindings = [];
    const group1Bindings = [];
    const seen0 = new Set();
    const seen1 = new Set();

    for (const b of vtxResolved.bindings) {
      if (b.group === 0 && !seen0.has(b.binding)) {
        seen0.add(b.binding);
        group0Bindings.push(b);
      }
    }
    if (fragResolved) {
      for (const b of fragResolved.bindings) {
        if (b.group === 1 && !seen1.has(b.binding)) {
          seen1.add(b.binding);
          group1Bindings.push(b);
        } else if (b.group === 0 && !seen0.has(b.binding)) {
          seen0.add(b.binding);
          group0Bindings.push({ ...b, sharedWithFragment: true });
        }
      }
    }

    // Respect device maxStorageBuffersPerShaderStage cap cleanly.
    const maxStorage = this.device.limits?.maxStorageBuffersPerShaderStage ?? 8;
    const vtxStorageCount = group0Bindings.filter((b) => b.kind === "buffer" && b.bufferType !== "uniform").length;
    const fragStorageCount = group1Bindings.filter((b) => b.kind === "buffer" && b.bufferType !== "uniform").length;
    if (vtxStorageCount > maxStorage || fragStorageCount > maxStorage) {
      throw new RangeError(
        `shader storage buffer count exceeds WebGPU limit ${maxStorage} (vertex=${vtxStorageCount}, fragment=${fragStorageCount})`,
      );
    }

    const bgl0 = this.device.createBindGroupLayout({
      label: `${rpd.label || "rpso"}-bgl0`,
      entries: group0Bindings.map((b) =>
        buildBglEntry(b, b.sharedWithFragment ? stages.VERTEX | stages.FRAGMENT : stages.VERTEX),
      ),
    });
    const bindGroupLayouts = [bgl0];
    let bgl1 = null;
    if (group1Bindings.length > 0) {
      bgl1 = this.device.createBindGroupLayout({
        label: `${rpd.label || "rpso"}-bgl1`,
        entries: group1Bindings.map((b) => buildBglEntry(b, stages.FRAGMENT)),
      });
      bindGroupLayouts.push(bgl1);
    }
    const pipelineLayout = this.device.createPipelineLayout({
      label: `${rpd.label || "rpso"}-layout`,
      bindGroupLayouts,
    });

    // Map Metal vertex descriptor layouts (arbitrary bufferIndex 0..30) -> dense WebGPU vertex buffer slots 0..N-1.
    const layoutMap = new Map();
    for (const vl of rpd.vertexLayouts) {
      layoutMap.set(vl.layoutIndex, vl);
    }
    const attrsByBuf = new Map();
    for (const va of rpd.vertexAttrs) {
      let arr = attrsByBuf.get(va.bufferIndex);
      if (!arr) {
        arr = [];
        attrsByBuf.set(va.bufferIndex, arr);
      }
      arr.push({
        format: mapMetalVertexFormat(va.format),
        offset: va.offset,
        shaderLocation: va.attrIndex,
      });
    }
    const vertexBuffers = [];
    const vertexBufferSlots = [];
    const sortedBufIndices = Array.from(attrsByBuf.keys()).sort((a, b) => a - b);
    for (const metalBufIdx of sortedBufIndices) {
      const vl = layoutMap.get(metalBufIdx);
      const webgpuSlot = vertexBuffers.length;
      vertexBufferSlots.push({ webgpuSlot, metalBufferIndex: metalBufIdx });
      vertexBuffers.push({
        arrayStride: vl ? vl.stride : 0,
        stepMode: vl && vl.stepFunction === 2 ? "instance" : "vertex",
        attributes: attrsByBuf.get(metalBufIdx),
      });
    }

    this.renderPipelines.set(handle, {
      rpd,
      vtxModule,
      vtxEntryPoint: vtxResolved.entryPoint,
      fragModule,
      fragEntryPoint: fragResolved ? fragResolved.entryPoint : null,
      vtxFnRec: {
        libHandle: vtxFn.libHandle !== undefined ? vtxFn.libHandle : vtxFn.libRec?.handle ?? 0n,
        libRec: vtxFn.libRec,
        name: vtxFn.name,
        constants: vtxFn.constants || [],
        functionType: vtxFn.functionType || MTL_FUNCTION_TYPE.VERTEX,
      },
      fragFnRec: fragFn
        ? {
            libHandle:
              fragFn.libHandle !== undefined ? fragFn.libHandle : fragFn.libRec?.handle ?? 0n,
            libRec: fragFn.libRec,
            name: fragFn.name,
            constants: fragFn.constants || [],
            functionType: fragFn.functionType || MTL_FUNCTION_TYPE.FRAGMENT,
          }
        : null,
      pipelineLayout,
      bgl0,
      bgl1,
      group0Bindings,
      group1Bindings,
      vertexBuffers,
      vertexBufferSlots,
      variants: new Map(),
      rawDescBytes,
      rawDescObj,
    });
  }

  destroyRenderPipeline(handle) {
    const rec = this.renderPipelines.get(handle);
    if (rec) {
      this.renderPipelines.delete(handle);
      if (typeof this.bridge._gcRetainedLibrary === "function") {
        this.bridge._gcRetainedLibrary(rec.vtxFnRec?.libHandle);
        if (rec.fragFnRec) {
          this.bridge._gcRetainedLibrary(rec.fragFnRec.libHandle);
        }
      }
    }
  }

  _buildColorTargets(rpd, passColorFormats) {
    const targets = [];
    const maxSlots = Math.max(passColorFormats.length, 1);
    for (let i = 0; i < maxSlots; i++) {
      const ca = rpd.colorAttachments[i];
      const fmt =
        passColorFormats[i] ||
        (ca && ca.pixelFormat ? mapMetalPixelFormat(ca.pixelFormat, this.device).format : null);
      if (!fmt) {
        if (i < passColorFormats.length) {
          targets.push(null);
        }
        continue;
      }
      const target = {
        format: fmt,
        writeMask: ca ? mapMetalColorWriteMask(ca.writeMask) : 0xf,
      };
      if (ca && ca.blendingEnabled) {
        target.blend = {
          color: {
            operation: mapMetalBlendOp(ca.rgbBlendOp),
            srcFactor: mapMetalBlendFactor(ca.srcRgbBlend),
            dstFactor: mapMetalBlendFactor(ca.dstRgbBlend),
          },
          alpha: {
            operation: mapMetalBlendOp(ca.alphaBlendOp),
            srcFactor: mapMetalBlendFactor(ca.srcAlphaBlend),
            dstFactor: mapMetalBlendFactor(ca.dstAlphaBlend),
          },
        };
      }
      targets.push(target);
    }
    return targets;
  }

  _getOrCreateRenderPipelineVariant(psoHandle, state, passInfo, primitiveType, stripIndexFormat) {
    const rec = this.renderPipelines.get(psoHandle);
    if (!rec) {
      throw new Error(`unknown render pipeline handle ${psoHandle}`);
    }
    const topology = mapMetalPrimitiveType(primitiveType);
    const isStrip = topology === "line-strip" || topology === "triangle-strip";
    const effStripFmt = isStrip ? stripIndexFormat || undefined : undefined;
    const cullMode = mapMetalCullMode(state.cullMode);
    const frontFace = mapMetalFrontFace(state.frontFace);
    const dsHandle = state.depthStencilHandle;
    const depthFormat =
      passInfo.depthStencilFormat ||
      (rec.rpd.depthPixelFormat
        ? mapMetalPixelFormat(rec.rpd.depthPixelFormat, this.device).format
        : rec.rpd.stencilPixelFormat
          ? mapMetalPixelFormat(rec.rpd.stencilPixelFormat, this.device).format
          : null);
    const sampleCount = passInfo.sampleCount || rec.rpd.rasterSampleCount || 1;
    const colorKey = passInfo.colorFormats.join(",");
    const key = `${dsHandle}|${cullMode}|${frontFace}|${topology}|${effStripFmt || ""}|${colorKey}|${depthFormat || ""}|${sampleCount}|${state.depthBias}|${state.slopeScale}|${state.depthBiasClamp}`;

    let gpuPso = rec.variants.get(key);
    if (gpuPso) {
      return { gpuPso, rec };
    }

    const primitive = {
      topology,
      cullMode,
      frontFace,
    };
    if (effStripFmt) {
      primitive.stripIndexFormat = effStripFmt;
    }

    const desc = {
      label: rec.rpd.label || `kmtl-rpso-${psoHandle}`,
      layout: rec.pipelineLayout,
      vertex: {
        module: rec.vtxModule,
        entryPoint: rec.vtxEntryPoint,
        buffers: rec.vertexBuffers,
      },
      primitive,
      multisample: {
        count: sampleCount,
        alphaToCoverageEnabled: (rec.rpd.flags & KMTL_RPSO_FLAG_ALPHA_TO_COVERAGE) !== 0,
      },
    };

    if (rec.fragModule && rec.fragEntryPoint) {
      desc.fragment = {
        module: rec.fragModule,
        entryPoint: rec.fragEntryPoint,
        targets: this._buildColorTargets(rec.rpd, passInfo.colorFormats),
      };
    }

    if (depthFormat) {
      const dsd = dsHandle !== 0n ? this.depthStencils.get(dsHandle) : null;
      const dsBlock = {
        format: depthFormat,
        depthWriteEnabled: dsd ? Boolean(dsd.depthWriteEnabled) : false,
        depthCompare: dsd ? mapMetalCompare(dsd.depthCompareFunction) : "always",
        depthBias: Math.round(state.depthBias || 0),
        depthBiasSlopeScale: state.slopeScale || 0,
        depthBiasClamp: state.depthBiasClamp || 0,
      };
      if (dsd && (dsd.hasFrontStencil || dsd.hasBackStencil)) {
        if (dsd.hasFrontStencil) {
          dsBlock.stencilFront = {
            compare: mapMetalCompare(dsd.frontStencil.compare),
            failOp: mapMetalStencilOp(dsd.frontStencil.failOp),
            depthFailOp: mapMetalStencilOp(dsd.frontStencil.depthFailOp),
            passOp: mapMetalStencilOp(dsd.frontStencil.passOp),
          };
          dsBlock.stencilReadMask = dsd.frontStencil.readMask & 0xff;
          dsBlock.stencilWriteMask = dsd.frontStencil.writeMask & 0xff;
        }
        if (dsd.hasBackStencil) {
          dsBlock.stencilBack = {
            compare: mapMetalCompare(dsd.backStencil.compare),
            failOp: mapMetalStencilOp(dsd.backStencil.failOp),
            depthFailOp: mapMetalStencilOp(dsd.backStencil.depthFailOp),
            passOp: mapMetalStencilOp(dsd.backStencil.passOp),
          };
        }
      }
      desc.depthStencil = dsBlock;
    }

    gpuPso = this.device.createRenderPipeline(desc);
    if (rec.variants.size >= MAX_RENDER_PSO_VARIANTS) {
      const oldest = rec.variants.keys().next().value;
      rec.variants.delete(oldest);
    }
    rec.variants.set(key, gpuPso);
    return { gpuPso, rec };
  }

  // --- Blit & Render Pass Execution Helpers ---

  /**
   * Generate full mipmap chain for a 2D / 2D-array / Cube texture using a cached
   * WGSL fullscreen triangle blit pipeline with linear filtering.
   */
  encodeGenerateMipmaps(encoder, texHandle) {
    const rec = this.textures.get(texHandle);
    if (!rec) {
      throw new Error(`unknown texture handle ${texHandle}`);
    }
    if (rec.mipLevelCount <= 1 || rec.dimension !== "2d" || rec.sampleCount > 1 || rec.fmtInfo.bc) {
      return;
    }
    const { pipeline, bgl, sampler } = this._ensureBlitPipeline(rec.format);
    for (let layer = 0; layer < rec.layers; layer++) {
      for (let mip = 1; mip < rec.mipLevelCount; mip++) {
        const srcView = rec.gpuTexture.createView({
          dimension: "2d",
          baseMipLevel: mip - 1 + (rec.baseLevel || 0),
          mipLevelCount: 1,
          baseArrayLayer: layer + (rec.baseSlice || 0),
          arrayLayerCount: 1,
        });
        const dstView = rec.gpuTexture.createView({
          dimension: "2d",
          baseMipLevel: mip + (rec.baseLevel || 0),
          mipLevelCount: 1,
          baseArrayLayer: layer + (rec.baseSlice || 0),
          arrayLayerCount: 1,
        });
        const bg = this.device.createBindGroup({
          layout: bgl,
          entries: [
            { binding: 0, resource: srcView },
            { binding: 1, resource: sampler },
          ],
        });
        const pass = encoder.beginRenderPass({
          colorAttachments: [
            {
              view: dstView,
              loadOp: "clear",
              storeOp: "store",
              clearValue: { r: 0, g: 0, b: 0, a: 0 },
            },
          ],
        });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bg);
        pass.draw(3, 1, 0, 0);
        pass.end();
      }
    }
  }

  encodeCopyBufferToTexture(encoder, cmd, ctx) {
    const brec = this.bridge.buffers.get(cmd.bufHandle);
    const trec = this.textures.get(cmd.texHandle);
    if (!brec || !trec) {
      throw new Error("unknown buffer or texture handle in BLIT_COPY_BUFFER_TO_TEXTURE");
    }
    const originZ = trec.dimension === "3d" ? cmd.oz : cmd.slice + (trec.baseSlice || 0);

    if (trec.swBcMtlFormat) {
      if ((cmd.ox & 3) !== 0 || (cmd.oy & 3) !== 0 || cmd.w === 0 || cmd.h === 0 || cmd.d === 0) {
        throw kmtlError(GFX_ERR_INVAL, "invalid BC BLIT_COPY_BUFFER_TO_TEXTURE origin or extent");
      }
      if (cmd.bufOffset < 0 || cmd.bufOffset > brec.size) {
        throw kmtlError(GFX_ERR_INVAL, "BC BLIT_COPY_BUFFER_TO_TEXTURE buffer offset out of bounds");
      }
      const shm = ctx.getShm();
      const srcEnd = brec.shmOffset + brec.size;
      if (srcEnd > shm.byteLength) {
        throw kmtlError(GFX_ERR_INVAL, "BC BLIT_COPY_BUFFER_TO_TEXTURE buffer exceeds SHM bounds");
      }
      const srcSlice = shm.subarray(brec.shmOffset + cmd.bufOffset, srcEnd);
      const minDstRow = cmd.w * trec.fmtInfo.bpp;
      const alignedBpr = alignUp256(minDstRow);
      const alignedBpi = alignedBpr * cmd.h;
      const totalAligned = alignUp4(alignedBpi * cmd.d);
      if (
        !Number.isSafeInteger(totalAligned) ||
        totalAligned <= 0 ||
        totalAligned > MAX_SW_BC_DECODE_BYTES
      ) {
        throw kmtlError(GFX_ERR_INVAL, "BC BLIT_COPY_BUFFER_TO_TEXTURE decoded size out of bounds");
      }
      const decoded = new Uint8Array(totalAligned);
      if (
        !decodeBcRegion(
          trec.swBcMtlFormat,
          srcSlice,
          0,
          cmd.bytesPerRow,
          cmd.bytesPerImage,
          decoded,
          0,
          alignedBpr,
          alignedBpi,
          cmd.w,
          cmd.h,
          cmd.d,
        )
      ) {
        throw kmtlError(GFX_ERR_INVAL, "BC BLIT_COPY_BUFFER_TO_TEXTURE source bounds or stride invalid");
      }
      const staging = this.device.createBuffer({
        label: "kmtl-b2t-swbc-staging",
        size: totalAligned,
        usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(staging, 0, decoded);
      ctx.tempBuffers.push(staging);
      encoder.copyBufferToTexture(
        {
          buffer: staging,
          offset: 0,
          bytesPerRow: alignedBpr,
          rowsPerImage: cmd.h,
        },
        {
          texture: trec.gpuTexture,
          mipLevel: cmd.level + (trec.baseLevel || 0),
          origin: { x: cmd.ox, y: cmd.oy, z: originZ },
        },
        { width: cmd.w, height: cmd.h, depthOrArrayLayers: cmd.d },
      );
      return;
    }

    if (trec.fmtInfo.compressed) {
      if ((cmd.ox & 3) !== 0 || (cmd.oy & 3) !== 0 || cmd.w === 0 || cmd.h === 0 || cmd.d === 0) {
        throw kmtlError(GFX_ERR_INVAL, "invalid compressed BLIT_COPY_BUFFER_TO_TEXTURE origin or extent");
      }
      const blocksW = (cmd.w + 3) >>> 2;
      const blocksH = (cmd.h + 3) >>> 2;
      const copyW = blocksW << 2;
      const copyH = blocksH << 2;
      const minRowBytes = blocksW * trec.fmtInfo.blockBytes;
      const srcBpr = cmd.bytesPerRow > 0 ? cmd.bytesPerRow : minRowBytes;
      const srcBpi = cmd.bytesPerImage > 0 ? cmd.bytesPerImage : srcBpr * blocksH;
      if ((cmd.bufOffset & 3) === 0 && srcBpr >= minRowBytes && srcBpr % 256 === 0) {
        const uploadBytes = Math.min(
          brec.size - cmd.bufOffset,
          Math.max(srcBpi * cmd.d, srcBpr * blocksH),
        );
        ctx.ensureBufferUploaded(cmd.bufHandle, cmd.bufOffset, cmd.bufOffset + uploadBytes);
        encoder.copyBufferToTexture(
          {
            buffer: brec.gpuBuffer,
            offset: cmd.bufOffset,
            bytesPerRow: srcBpr,
            rowsPerImage: Math.floor(srcBpi / srcBpr) || blocksH,
          },
          {
            texture: trec.gpuTexture,
            mipLevel: cmd.level + (trec.baseLevel || 0),
            origin: { x: cmd.ox, y: cmd.oy, z: originZ },
          },
          { width: copyW, height: copyH, depthOrArrayLayers: cmd.d },
        );
        return;
      }
      const alignedBpr = alignUp256(minRowBytes);
      const alignedBpi = alignedBpr * blocksH;
      const totalAligned = alignUp4(alignedBpi * cmd.d);
      const shm = ctx.getShm();
      const repacked = new Uint8Array(totalAligned);
      for (let z = 0; z < cmd.d; z++) {
        for (let by = 0; by < blocksH; by++) {
          const srcOff = brec.shmOffset + cmd.bufOffset + z * srcBpi + by * srcBpr;
          const dstOff = z * alignedBpi + by * alignedBpr;
          if (srcOff + minRowBytes <= shm.byteLength) {
            repacked.set(shm.subarray(srcOff, srcOff + minRowBytes), dstOff);
          }
        }
      }
      const staging = this.device.createBuffer({
        label: "kmtl-b2t-bc-aligned-staging",
        size: totalAligned,
        usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(staging, 0, repacked);
      ctx.tempBuffers.push(staging);
      encoder.copyBufferToTexture(
        {
          buffer: staging,
          offset: 0,
          bytesPerRow: alignedBpr,
          rowsPerImage: blocksH,
        },
        {
          texture: trec.gpuTexture,
          mipLevel: cmd.level + (trec.baseLevel || 0),
          origin: { x: cmd.ox, y: cmd.oy, z: originZ },
        },
        { width: copyW, height: copyH, depthOrArrayLayers: cmd.d },
      );
      return;
    }

    const minRowBytes = cmd.w * trec.fmtInfo.bpp;
    const srcBpr = cmd.bytesPerRow > 0 ? cmd.bytesPerRow : minRowBytes;
    const srcBpi = cmd.bytesPerImage > 0 ? cmd.bytesPerImage : srcBpr * cmd.h;

    if ((cmd.bufOffset & 3) === 0 && srcBpr >= minRowBytes && srcBpr % 256 === 0) {
      const uploadBytes = Math.min(brec.size - cmd.bufOffset, Math.max(srcBpi * cmd.d, srcBpr * cmd.h));
      ctx.ensureBufferUploaded(cmd.bufHandle, cmd.bufOffset, cmd.bufOffset + uploadBytes);
      encoder.copyBufferToTexture(
        {
          buffer: brec.gpuBuffer,
          offset: cmd.bufOffset,
          bytesPerRow: srcBpr,
          rowsPerImage: Math.floor(srcBpi / srcBpr) || cmd.h,
        },
        {
          texture: trec.gpuTexture,
          mipLevel: cmd.level + (trec.baseLevel || 0),
          origin: { x: cmd.ox, y: cmd.oy, z: originZ },
        },
        { width: cmd.w, height: cmd.h, depthOrArrayLayers: cmd.d },
      );
      return;
    }

    // Repack unaligned guest bytesPerRow into a 256-byte-aligned staging buffer.
    const alignedBpr = alignUp256(minRowBytes);
    const alignedBpi = alignedBpr * cmd.h;
    const totalAligned = alignUp4(alignedBpi * cmd.d);
    const shm = ctx.getShm();
    const repacked = new Uint8Array(totalAligned);
    for (let z = 0; z < cmd.d; z++) {
      for (let y = 0; y < cmd.h; y++) {
        const srcOff = brec.shmOffset + cmd.bufOffset + z * srcBpi + y * srcBpr;
        const dstOff = z * alignedBpi + y * alignedBpr;
        if (srcOff + minRowBytes <= shm.byteLength) {
          repacked.set(shm.subarray(srcOff, srcOff + minRowBytes), dstOff);
        }
      }
    }
    const staging = this.device.createBuffer({
      label: "kmtl-b2t-aligned-staging",
      size: totalAligned,
      usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(staging, 0, repacked);
    ctx.tempBuffers.push(staging);
    encoder.copyBufferToTexture(
      {
        buffer: staging,
        offset: 0,
        bytesPerRow: alignedBpr,
        rowsPerImage: cmd.h,
      },
      {
        texture: trec.gpuTexture,
        mipLevel: cmd.level + (trec.baseLevel || 0),
        origin: { x: cmd.ox, y: cmd.oy, z: originZ },
      },
      { width: cmd.w, height: cmd.h, depthOrArrayLayers: cmd.d },
    );
  }

  encodeCopyTextureToBuffer(encoder, cmd, ctx) {
    const brec = this.bridge.buffers.get(cmd.bufHandle);
    const trec = this.textures.get(cmd.texHandle);
    if (!brec || !trec) {
      throw new Error("unknown buffer or texture handle in BLIT_COPY_TEXTURE_TO_BUFFER");
    }
    if (trec.swBcMtlFormat) {
      throw kmtlError(
        GFX_ERR_UNSUPP,
        "BLIT_COPY_TEXTURE_TO_BUFFER unsupported on software-decoded BC texture",
      );
    }
    const isCompressed = Boolean(trec.fmtInfo.compressed);
    const blocksW = isCompressed ? (cmd.w + 3) >>> 2 : 0;
    const blocksH = isCompressed ? (cmd.h + 3) >>> 2 : 0;
    const minRowBytes = isCompressed ? blocksW * trec.fmtInfo.blockBytes : cmd.w * trec.fmtInfo.bpp;
    const rowCount = isCompressed ? blocksH : cmd.h;
    const copyW = isCompressed ? blocksW << 2 : cmd.w;
    const copyH = isCompressed ? blocksH << 2 : cmd.h;
    const dstBpr = cmd.bytesPerRow > 0 ? cmd.bytesPerRow : minRowBytes;
    const dstBpi = cmd.bytesPerImage > 0 ? cmd.bytesPerImage : dstBpr * rowCount;
    const originZ = trec.dimension === "3d" ? cmd.oz : cmd.slice + (trec.baseSlice || 0);

    if ((cmd.bufOffset & 3) === 0 && dstBpr >= minRowBytes && dstBpr % 256 === 0) {
      const writeBytes = Math.min(
        brec.size - cmd.bufOffset,
        Math.max(dstBpi * cmd.d, dstBpr * rowCount),
      );
      ctx.ensureBufferUploaded(cmd.bufHandle, cmd.bufOffset, cmd.bufOffset + writeBytes);
      encoder.copyTextureToBuffer(
        {
          texture: trec.gpuTexture,
          mipLevel: cmd.level + (trec.baseLevel || 0),
          origin: { x: cmd.ox, y: cmd.oy, z: originZ },
        },
        {
          buffer: brec.gpuBuffer,
          offset: cmd.bufOffset,
          bytesPerRow: dstBpr,
          rowsPerImage: Math.floor(dstBpi / dstBpr) || rowCount,
        },
        { width: copyW, height: copyH, depthOrArrayLayers: cmd.d },
      );
      ctx.markBufferWritable(cmd.bufHandle, brec.gen, cmd.bufOffset, cmd.bufOffset + writeBytes);
      return;
    }

    // Copy into 256-byte-aligned MAP_READ staging buffer, then unpad into SHM after submit.
    const alignedBpr = alignUp256(minRowBytes);
    const alignedBpi = alignedBpr * rowCount;
    const totalAligned = alignUp4(alignedBpi * cmd.d);
    const staging = this.device.createBuffer({
      label: "kmtl-t2b-aligned-staging",
      size: totalAligned,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    ctx.liveStaging.add(staging);
    encoder.copyTextureToBuffer(
      {
        texture: trec.gpuTexture,
        mipLevel: cmd.level + (trec.baseLevel || 0),
        origin: { x: cmd.ox, y: cmd.oy, z: originZ },
      },
      {
        buffer: staging,
        offset: 0,
        bytesPerRow: alignedBpr,
        rowsPerImage: rowCount,
      },
      { width: copyW, height: copyH, depthOrArrayLayers: cmd.d },
    );
    ctx.unalignedTexReadbacks.push({
      staging,
      handle: cmd.bufHandle,
      gen: brec.gen,
      bufOffset: cmd.bufOffset,
      minRowBytes,
      dstBpr,
      dstBpi,
      alignedBpr,
      alignedBpi,
      h: rowCount,
      d: cmd.d,
    });
  }

  encodeCopyTextureToTexture(encoder, cmd) {
    const src = this.textures.get(cmd.srcHandle);
    const dst = this.textures.get(cmd.dstHandle);
    if (!src || !dst) {
      throw new Error("unknown texture handle in BLIT_COPY_TEXTURE_TO_TEXTURE");
    }
    if (Boolean(src.fmtInfo.compressed) !== Boolean(dst.fmtInfo.compressed)) {
      throw kmtlError(
        GFX_ERR_INVAL,
        "cannot copy between compressed and uncompressed texture backing formats",
      );
    }
    const copyW = src.fmtInfo.compressed ? ((cmd.w + 3) >>> 2) << 2 : cmd.w;
    const copyH = src.fmtInfo.compressed ? ((cmd.h + 3) >>> 2) << 2 : cmd.h;
    encoder.copyTextureToTexture(
      {
        texture: src.gpuTexture,
        mipLevel: cmd.srcLevel + (src.baseLevel || 0),
        origin: {
          x: cmd.srcX,
          y: cmd.srcY,
          z: src.dimension === "3d" ? cmd.srcZ : cmd.srcSlice + (src.baseSlice || 0),
        },
      },
      {
        texture: dst.gpuTexture,
        mipLevel: cmd.dstLevel + (dst.baseLevel || 0),
        origin: {
          x: cmd.dstX,
          y: cmd.dstY,
          z: dst.dimension === "3d" ? cmd.dstZ : cmd.dstSlice + (dst.baseSlice || 0),
        },
      },
      { width: copyW, height: copyH, depthOrArrayLayers: cmd.d },
    );
  }

  beginRenderPass(encoder, cmd) {
    const colorAttachments = [];
    const colorFormats = [];
    let sampleCount = cmd.defaultSampleCount || 0;
    let rtW = cmd.rtWidth || 0;
    let rtH = cmd.rtHeight || 0;

    for (const ca of cmd.colors) {
      if (ca.texHandle === 0n || ca.texHandle === 0) {
        colorAttachments.push(null);
        colorFormats.push(null);
        continue;
      }
      const trec = this.textures.get(ca.texHandle);
      if (!trec) {
        throw new Error(`unknown color attachment texture handle ${ca.texHandle}`);
      }
      if (sampleCount === 0) sampleCount = trec.sampleCount;
      if (rtW === 0) rtW = Math.max(1, trec.width >> ca.level);
      if (rtH === 0) rtH = Math.max(1, trec.height >> ca.level);
      const view = trec.gpuTexture.createView({
        dimension: "2d",
        baseMipLevel: ca.level + (trec.baseLevel || 0),
        mipLevelCount: 1,
        baseArrayLayer: ca.slice + (trec.baseSlice || 0),
        arrayLayerCount: 1,
      });
      const attach = {
        view,
        loadOp: mapMetalLoadAction(ca.loadAction),
        storeOp: mapMetalStoreAction(ca.storeAction),
        clearValue: ca.clearColor,
      };
      if (ca.resolveTexHandle !== 0n && ca.resolveTexHandle !== 0) {
        const rrec = this.textures.get(ca.resolveTexHandle);
        if (!rrec) {
          throw new Error(`unknown resolve texture handle ${ca.resolveTexHandle}`);
        }
        attach.resolveTarget = rrec.gpuTexture.createView({
          dimension: "2d",
          baseMipLevel: ca.resolveLevel + (rrec.baseLevel || 0),
          mipLevelCount: 1,
          baseArrayLayer: ca.resolveSlice + (rrec.baseSlice || 0),
          arrayLayerCount: 1,
        });
      }
      colorAttachments.push(attach);
      colorFormats.push(trec.format);
    }

    let depthStencilAttachment = undefined;
    let depthStencilFormat = null;
    const hasDepth = cmd.depth && cmd.depth.texHandle !== 0n && cmd.depth.texHandle !== 0;
    const hasStencil = cmd.stencil && cmd.stencil.texHandle !== 0n && cmd.stencil.texHandle !== 0;
    if (hasDepth || hasStencil) {
      const refAttach = hasDepth ? cmd.depth : cmd.stencil;
      const drec = this.textures.get(refAttach.texHandle);
      if (!drec) {
        throw new Error(`unknown depth/stencil attachment texture handle ${refAttach.texHandle}`);
      }
      if (sampleCount === 0) sampleCount = drec.sampleCount;
      if (rtW === 0) rtW = Math.max(1, drec.width >> refAttach.level);
      if (rtH === 0) rtH = Math.max(1, drec.height >> refAttach.level);
      depthStencilFormat = drec.format;
      const dsa = {
        view: drec.gpuTexture.createView({
          dimension: "2d",
          baseMipLevel: refAttach.level + (drec.baseLevel || 0),
          mipLevelCount: 1,
          baseArrayLayer: refAttach.slice + (drec.baseSlice || 0),
          arrayLayerCount: 1,
        }),
      };
      if (drec.fmtInfo.depth) {
        dsa.depthLoadOp = hasDepth ? mapMetalLoadAction(cmd.depth.loadAction) : "clear";
        dsa.depthStoreOp = hasDepth ? mapMetalStoreAction(cmd.depth.storeAction) : "discard";
        dsa.depthClearValue = hasDepth ? cmd.depth.clearDepth : 1.0;
      }
      if (drec.fmtInfo.stencil) {
        dsa.stencilLoadOp = hasStencil ? mapMetalLoadAction(cmd.stencil.loadAction) : "clear";
        dsa.stencilStoreOp = hasStencil ? mapMetalStoreAction(cmd.stencil.storeAction) : "discard";
        dsa.stencilClearValue = hasStencil ? cmd.stencil.clearStencil : 0;
      }
      depthStencilAttachment = dsa;
    }

    const pass = encoder.beginRenderPass({
      label: "kmtl-render-pass",
      colorAttachments,
      depthStencilAttachment,
    });
    return {
      pass,
      passInfo: {
        colorFormats,
        depthStencilFormat,
        sampleCount: sampleCount || 1,
        rtWidth: rtW || 1,
        rtHeight: rtH || 1,
      },
      state: {
        psoHandle: null,
        depthStencilHandle: 0n,
        cullMode: 0,
        frontFace: 0, // Metal default is MTLWindingClockwise (0)
        depthBias: 0,
        slopeScale: 0,
        depthBiasClamp: 0,
        vtxBuffers: new Map(),
        vtxTextures: new Map(),
        vtxSamplers: new Map(),
        fragBuffers: new Map(),
        fragTextures: new Map(),
        fragSamplers: new Map(),
      },
    };
  }

  _buildStageBindGroup(bgl, bindings, stageBuffers, stageTextures, stageSamplers, ctx) {
    const entries = [];
    for (const b of bindings) {
      if (b.kind === "buffer") {
        const bound = stageBuffers.get(b.binding);
        if (!bound) {
          throw new Error(`missing buffer binding at group=${b.group} binding=${b.binding}`);
        }
        if (bound.type === "buf") {
          const brec = this.bridge.buffers.get(bound.handle);
          if (!brec) {
            throw new Error(`unknown buffer handle ${bound.handle}`);
          }
          const minAlign =
            b.bufferType === "uniform"
              ? this.device.limits?.minUniformBufferOffsetAlignment ?? 256
              : this.device.limits?.minStorageBufferOffsetAlignment ?? 256;
          const maxBind =
            b.bufferType === "uniform"
              ? this.device.limits?.maxUniformBufferBindingSize ?? 65536
              : this.device.limits?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024;
          const bindSize = Math.min(brec.size - bound.offset, maxBind);
          ctx.ensureBufferUploaded(bound.handle, bound.offset, bound.offset + bindSize);
          if (!b.readOnly) {
            ctx.markBufferWritable(bound.handle, brec.gen, bound.offset, bound.offset + bindSize);
          }
          if (bound.offset % minAlign === 0) {
            entries.push({
              binding: b.binding,
              resource: { buffer: brec.gpuBuffer, offset: bound.offset, size: bindSize },
            });
          } else {
            // Unaligned offset shadow buffer via SHM.
            const alignedSize = alignUp4(bindSize);
            const shm = ctx.getShm();
            const padded = new Uint8Array(alignedSize);
            padded.set(
              shm.subarray(brec.shmOffset + bound.offset, brec.shmOffset + bound.offset + bindSize),
            );
            const tmp = this.device.createBuffer({
              size: alignedSize,
              usage:
                (b.bufferType === "uniform" ? GPUBufferUsage.UNIFORM : GPUBufferUsage.STORAGE) |
                GPUBufferUsage.COPY_DST,
            });
            this.device.queue.writeBuffer(tmp, 0, padded);
            ctx.tempBuffers.push(tmp);
            entries.push({ binding: b.binding, resource: { buffer: tmp } });
          }
        } else {
          // Inline setVertexBytes / setFragmentBytes via per-commit scratch ring.
          const minAlign =
            b.bufferType === "uniform"
              ? this.device.limits?.minUniformBufferOffsetAlignment ?? 256
              : this.device.limits?.minStorageBufferOffsetAlignment ?? 256;
          const slice = this._allocInlineSlice(bound.data, minAlign, ctx);
          entries.push({
            binding: b.binding,
            resource: { buffer: slice.buffer, offset: slice.offset, size: slice.size },
          });
        }
      } else if (b.kind === "texture" || b.kind === "storageTexture") {
        const texSlot = b.binding - TEXTURE_BINDING_BASE;
        const texHandle = stageTextures.get(texSlot);
        const trec = texHandle ? this.textures.get(texHandle) : null;
        if (!trec) {
          throw new Error(`missing texture at group=${b.group} slot=${texSlot} (binding=${b.binding})`);
        }
        entries.push({
          binding: b.binding,
          resource: trec.defaultView,
        });
      } else if (b.kind === "sampler") {
        const sampSlot = b.binding - SAMPLER_BINDING_BASE;
        const sampHandle = stageSamplers.get(sampSlot);
        const srec = sampHandle ? this.samplers.get(sampHandle) : null;
        if (!srec) {
          if (b.isConstexpr) {
            entries.push({
              binding: b.binding,
              resource: this._ensureConstexprSampler(b.samplerType),
            });
            continue;
          }
          throw new Error(`missing sampler at group=${b.group} slot=${sampSlot} (binding=${b.binding})`);
        }
        entries.push({
          binding: b.binding,
          resource: srec.gpuSampler,
        });
      }
    }
    return this.device.createBindGroup({ layout: bgl, entries });
  }

  _prepareDraw(rp, primitiveType, stripIndexFormat, ctx) {
    const { pass, passInfo, state } = rp;
    if (state.psoHandle === null) {
      throw new Error("draw called without bound render pipeline");
    }
    const { gpuPso, rec } = this._getOrCreateRenderPipelineVariant(
      state.psoHandle,
      state,
      passInfo,
      primitiveType,
      stripIndexFormat,
    );
    pass.setPipeline(gpuPso);

    // Bind WebGPU vertex buffer slots mapped from Metal vertex descriptor layouts.
    for (const { webgpuSlot, metalBufferIndex } of rec.vertexBufferSlots) {
      const bound = state.vtxBuffers.get(metalBufferIndex);
      if (!bound) {
        throw new Error(`missing vertex buffer at Metal slot ${metalBufferIndex}`);
      }
      if (bound.type === "buf") {
        const brec = this.bridge.buffers.get(bound.handle);
        if (!brec) {
          throw new Error(`unknown vertex buffer handle ${bound.handle}`);
        }
        ctx.ensureBufferUploaded(bound.handle, bound.offset, brec.size);
        pass.setVertexBuffer(webgpuSlot, brec.gpuBuffer, bound.offset);
      } else {
        const slice = this._allocInlineSlice(bound.data, 4, ctx);
        pass.setVertexBuffer(webgpuSlot, slice.buffer, slice.offset, slice.size);
      }
    }

    // Bind Group 0 (Vertex resources).
    const bg0 = this._buildStageBindGroup(
      rec.bgl0,
      rec.group0Bindings,
      state.vtxBuffers,
      state.vtxTextures,
      state.vtxSamplers,
      ctx,
    );
    pass.setBindGroup(0, bg0);

    // Bind Group 1 (Fragment resources, if any).
    if (rec.bgl1 && rec.group1Bindings.length > 0) {
      const bg1 = this._buildStageBindGroup(
        rec.bgl1,
        rec.group1Bindings,
        state.fragBuffers,
        state.fragTextures,
        state.fragSamplers,
        ctx,
      );
      pass.setBindGroup(1, bg1);
    }
  }

  executeRenderCmd(rp, cmd, ctx) {
    const { pass, state } = rp;
    switch (cmd.op) {
      case KMTL_GFX_CMD.SET_RENDER_PIPELINE:
        state.psoHandle = cmd.psoHandle;
        return true;
      case KMTL_GFX_CMD.SET_DEPTH_STENCIL_STATE:
        state.depthStencilHandle = cmd.stateHandle;
        return true;
      case KMTL_GFX_CMD.SET_VIEWPORT:
      case KMTL_GFX_CMD.SET_VIEWPORTS:
        pass.setViewport(cmd.originX, cmd.originY, cmd.width, cmd.height, cmd.znear, cmd.zfar);
        return true;
      case KMTL_GFX_CMD.SET_SCISSOR_RECT:
      case KMTL_GFX_CMD.SET_SCISSOR_RECTS:
        pass.setScissorRect(cmd.x, cmd.y, cmd.width, cmd.height);
        return true;
      case KMTL_GFX_CMD.SET_CULL_MODE:
        state.cullMode = cmd.mode;
        return true;
      case KMTL_GFX_CMD.SET_FRONT_FACING_WINDING:
        state.frontFace = cmd.winding;
        return true;
      case KMTL_GFX_CMD.SET_TRIANGLE_FILL_MODE:
        return true;
      case KMTL_GFX_CMD.SET_DEPTH_BIAS:
        state.depthBias = cmd.depthBias;
        state.slopeScale = cmd.slopeScale;
        state.depthBiasClamp = cmd.clamp;
        return true;
      case KMTL_GFX_CMD.SET_DEPTH_CLIP_MODE:
        return true;
      case KMTL_GFX_CMD.SET_STENCIL_REF:
        pass.setStencilReference(cmd.front >>> 0);
        return true;
      case KMTL_GFX_CMD.SET_BLEND_COLOR:
        pass.setBlendConstant({ r: cmd.r, g: cmd.g, b: cmd.b, a: cmd.a });
        return true;
      case KMTL_GFX_CMD.SET_VERTEX_BUFFER:
        if (cmd.bufHandle === 0n || cmd.bufHandle === 0) {
          state.vtxBuffers.delete(cmd.slot);
        } else {
          state.vtxBuffers.set(cmd.slot, { type: "buf", handle: cmd.bufHandle, offset: cmd.offset });
        }
        return true;
      case KMTL_GFX_CMD.SET_VERTEX_BUFFER_OFFSET: {
        const prev = state.vtxBuffers.get(cmd.slot);
        if (prev && prev.type === "buf") prev.offset = cmd.offset;
        return true;
      }
      case KMTL_GFX_CMD.SET_VERTEX_BYTES:
        state.vtxBuffers.set(cmd.slot, { type: "bytes", data: new Uint8Array(cmd.data) });
        return true;
      case KMTL_GFX_CMD.SET_VERTEX_TEXTURE:
        if (cmd.texHandle === 0n || cmd.texHandle === 0) state.vtxTextures.delete(cmd.slot);
        else state.vtxTextures.set(cmd.slot, cmd.texHandle);
        return true;
      case KMTL_GFX_CMD.SET_VERTEX_SAMPLER:
        if (cmd.samplerHandle === 0n || cmd.samplerHandle === 0) state.vtxSamplers.delete(cmd.slot);
        else state.vtxSamplers.set(cmd.slot, cmd.samplerHandle);
        return true;
      case KMTL_GFX_CMD.SET_FRAGMENT_BUFFER:
        if (cmd.bufHandle === 0n || cmd.bufHandle === 0) {
          state.fragBuffers.delete(cmd.slot);
        } else {
          state.fragBuffers.set(cmd.slot, { type: "buf", handle: cmd.bufHandle, offset: cmd.offset });
        }
        return true;
      case KMTL_GFX_CMD.SET_FRAGMENT_BUFFER_OFFSET: {
        const prev = state.fragBuffers.get(cmd.slot);
        if (prev && prev.type === "buf") prev.offset = cmd.offset;
        return true;
      }
      case KMTL_GFX_CMD.SET_FRAGMENT_BYTES:
        state.fragBuffers.set(cmd.slot, { type: "bytes", data: new Uint8Array(cmd.data) });
        return true;
      case KMTL_GFX_CMD.SET_FRAGMENT_TEXTURE:
        if (cmd.texHandle === 0n || cmd.texHandle === 0) state.fragTextures.delete(cmd.slot);
        else state.fragTextures.set(cmd.slot, cmd.texHandle);
        return true;
      case KMTL_GFX_CMD.SET_FRAGMENT_SAMPLER:
        if (cmd.samplerHandle === 0n || cmd.samplerHandle === 0) state.fragSamplers.delete(cmd.slot);
        else state.fragSamplers.set(cmd.slot, cmd.samplerHandle);
        return true;
      case KMTL_GFX_CMD.DRAW_PRIMITIVES:
        this._prepareDraw(rp, cmd.primitiveType, null, ctx);
        pass.draw(cmd.vertexCount, cmd.instanceCount, cmd.vertexStart, cmd.baseInstance);
        this._drawCallCount++;
        this._frameDrawCalls++;
        return true;
      case KMTL_GFX_CMD.DRAW_INDEXED_PRIMITIVES: {
        const idxFmt = cmd.indexType === 0 ? "uint16" : "uint32";
        const brec = this.bridge.buffers.get(cmd.indexBufHandle);
        if (!brec) {
          throw new Error(`unknown index buffer handle ${cmd.indexBufHandle}`);
        }
        ctx.ensureBufferUploaded(cmd.indexBufHandle);
        this._prepareDraw(rp, cmd.primitiveType, idxFmt, ctx);
        pass.setIndexBuffer(brec.gpuBuffer, idxFmt, cmd.indexBufOffset);
        pass.drawIndexed(
          cmd.indexCount,
          cmd.instanceCount,
          0,
          cmd.baseVertex,
          cmd.baseInstance,
        );
        this._drawCallCount++;
        this._frameDrawCalls++;
        return true;
      }
      case KMTL_GFX_CMD.DRAW_PRIMITIVES_INDIRECT: {
        const brec = this.bridge.buffers.get(cmd.bufHandle);
        if (!brec) {
          throw new Error(`unknown indirect draw buffer handle ${cmd.bufHandle}`);
        }
        ctx.ensureBufferUploaded(cmd.bufHandle);
        this._prepareDraw(rp, cmd.primitiveType, null, ctx);
        pass.drawIndirect(brec.gpuBuffer, cmd.bufOffset);
        this._drawCallCount++;
        this._frameDrawCalls++;
        return true;
      }
      case KMTL_GFX_CMD.DRAW_INDEXED_PRIMITIVES_INDIRECT: {
        const idxFmt = cmd.indexType === 0 ? "uint16" : "uint32";
        const idxRec = this.bridge.buffers.get(cmd.indexBufHandle);
        const indRec = this.bridge.buffers.get(cmd.indirectBufHandle);
        if (!idxRec || !indRec) {
          throw new Error("unknown index or indirect draw buffer handle");
        }
        ctx.ensureBufferUploaded(cmd.indexBufHandle);
        ctx.ensureBufferUploaded(cmd.indirectBufHandle);
        this._prepareDraw(rp, cmd.primitiveType, idxFmt, ctx);
        pass.setIndexBuffer(idxRec.gpuBuffer, idxFmt, cmd.indexBufOffset);
        pass.drawIndexedIndirect(indRec.gpuBuffer, cmd.indirectBufOffset);
        this._drawCallCount++;
        this._frameDrawCalls++;
        return true;
      }
      default:
        return false;
    }
  }

  closeClient(
    renderPipelines = [],
    depthStencils = [],
    samplers = [],
    textures = [],
    surfaces = [],
  ) {
    for (const h of renderPipelines) this.destroyRenderPipeline(h);
    for (const h of depthStencils) this.destroyDepthStencil(h);
    for (const h of samplers) this.destroySampler(h);
    // Destroy surfaces before remaining textures so swapchain textures are released cleanly.
    for (const h of surfaces) this.destroySurface(h);
    for (const h of textures) this.destroyTexture(h, { allowSwapchain: true });
  }

  reset() {
    if (this._inlineBuf && typeof this._inlineBuf.destroy === "function") {
      this._inlineBuf.destroy();
    }
    this._inlineBuf = null;
    this._inlineOffset = 0;
    this._swBcScratch = null;
    for (const rec of this.textures.values()) {
      if (!rec.isView && rec.gpuTexture && typeof rec.gpuTexture.destroy === "function") {
        rec.gpuTexture.destroy();
      }
    }
    this.surfaces.clear();
    this.textures.clear();
    this.samplers.clear();
    this.depthStencils.clear();
    this.renderPipelines.clear();
    this._frameCount = 0;
    this._drawCallCount = 0;
    this._frameDrawCalls = 0;
    this._lastFrameDrawCalls = 0;
    this._fpsWindowStart = 0;
    this._fpsWindowFrames = 0;
    this._lastFrameTime = 0;
    this._lastFps = 0;
    this._lastPresentedTexHandle = 0n;
    this._lastPresentedWidth = 0;
    this._lastPresentedHeight = 0;
  }

  hasLiveResources() {
    return (
      this.surfaces.size > 0 ||
      this.textures.size > 0 ||
      this.samplers.size > 0 ||
      this.depthStencils.size > 0 ||
      this.renderPipelines.size > 0
    );
  }

  _serializeDescObj(obj) {
    if (!obj) return null;
    return JSON.parse(
      JSON.stringify(obj, (_k, v) => (typeof v === "bigint" ? { __bi: v.toString() } : v)),
    );
  }

  _deserializeDescObj(obj) {
    if (!obj || typeof obj !== "object") return obj;
    if (typeof obj.__bi === "string" && Object.keys(obj).length === 1) {
      return BigInt(obj.__bi);
    }
    if (Array.isArray(obj)) {
      return obj.map((item) => this._deserializeDescObj(item));
    }
    const out = {};
    for (const [k, v] of Object.entries(obj)) {
      out[k] = this._deserializeDescObj(v);
    }
    return out;
  }

  async exportCheckpoint(pushBin) {
    const surfaces = [];
    for (const [handle, sf] of this.surfaces.entries()) {
      surfaces.push({
        h: handle.toString(),
        width: sf.width,
        height: sf.height,
        pixelFormat: sf.pixelFormat,
        drawableCount: sf.drawableCount,
        framebufferOnly: Boolean(sf.framebufferOnly),
        displaySync: Boolean(sf.displaySync),
        nextDrawableId: sf.nextDrawableId.toString(),
        cursor: sf.cursor >>> 0,
        slots: sf.slots.map((sl) => ({
          texH: sl.texHandle.toString(),
          drawableId: sl.drawableId.toString(),
          acquired: Boolean(sl.acquired),
        })),
      });
    }

    const baseTextures = [];
    const viewTextures = [];
    for (const [handle, rec] of this.textures.entries()) {
      if (rec.isSwapchain) continue;
      const entry = { h: handle.toString(), isView: Boolean(rec.isView) };
      if (!rec.isView && rec.swBcMtlFormat) {
        entry.swBcDecoded = true;
      }
      if (rec.rawDescBytes) {
        const ref = pushBin(rec.rawDescBytes);
        entry.descOff = ref.off;
        entry.descLen = ref.len;
      } else if (rec.rawDescObj) {
        entry.descObj = this._serializeDescObj(rec.rawDescObj);
      } else {
        continue;
      }
      if (rec.isView) {
        viewTextures.push(entry);
      } else {
        baseTextures.push(entry);
      }
    }

    const texturePixels = [];
    const tu = this._textureUsageBits();
    const maxBatchBytes = Math.min(
      this.device?.limits?.maxBufferSize ?? 256 * 1024 * 1024,
      32 * 1024 * 1024,
    );
    if (
      typeof this.device?.createCommandEncoder === "function" &&
      typeof this.device?.createBuffer === "function" &&
      typeof GPUBufferUsage !== "undefined" &&
      typeof GPUMapMode !== "undefined"
    ) {
      const batches = [];
      let curBatch = null;
      for (const [handle, rec] of this.textures.entries()) {
        if (
          rec.isView ||
          rec.sampleCount > 1 ||
          rec.fmtInfo.depth ||
          rec.fmtInfo.stencil ||
          (rec.usage & tu.COPY_SRC) === 0
        ) {
          continue;
        }
        const mips = Math.max(1, rec.mipLevelCount || 1);
        const isCompressed = Boolean(rec.fmtInfo.compressed);
        for (let mip = 0; mip < mips; mip++) {
          const w = Math.max(1, rec.width >> mip);
          const hPx = rec.dimension === "1d" ? 1 : Math.max(1, rec.height >> mip);
          const d = rec.dimension === "3d" ? Math.max(1, rec.depth >> mip) : Math.max(1, rec.layers || 1);
          const blocksW = isCompressed ? (w + 3) >>> 2 : 0;
          const blocksH = isCompressed ? (hPx + 3) >>> 2 : 0;
          const rowBytes = isCompressed ? blocksW * rec.fmtInfo.blockBytes : w * rec.fmtInfo.bpp;
          const rowCount = isCompressed ? blocksH : hPx;
          const copyW = isCompressed ? blocksW << 2 : w;
          const copyH = isCompressed ? blocksH << 2 : hPx;
          const alignedBpr = alignUp256(rowBytes);
          const alignedSlice = alignedBpr * rowCount;
          const totalAligned = alignUp4(alignedSlice * d);
          if (totalAligned <= 0 || totalAligned > maxBatchBytes) continue;
          if (!curBatch || (curBatch.totalSize > 0 && curBatch.totalSize + totalAligned > maxBatchBytes)) {
            curBatch = { totalSize: 0, slices: [], staging: null };
            batches.push(curBatch);
          }
          const stagingOffset = curBatch.totalSize;
          curBatch.slices.push({
            handle,
            rec,
            mip,
            w,
            hPx,
            d,
            rowBytes,
            rowCount,
            copyW,
            copyH,
            isCompressed,
            alignedBpr,
            alignedSlice,
            totalAligned,
            stagingOffset,
          });
          curBatch.totalSize += totalAligned;
        }
      }

      if (batches.length > 0) {
        const liveStaging = [];
        try {
          const enc = this.device.createCommandEncoder({ label: "kmtl-cp-tex-readback" });
          for (const batch of batches) {
            batch.staging = this.device.createBuffer({
              label: "kmtl-cp-tex-staging",
              size: batch.totalSize,
              usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
            });
            liveStaging.push(batch.staging);
            for (const sl of batch.slices) {
              enc.copyTextureToBuffer(
                {
                  texture: sl.rec.gpuTexture,
                  mipLevel: sl.mip,
                  origin: { x: 0, y: 0, z: 0 },
                },
                {
                  buffer: batch.staging,
                  offset: sl.stagingOffset,
                  bytesPerRow: sl.alignedBpr,
                  rowsPerImage: sl.rowCount,
                },
                {
                  width: sl.copyW,
                  height: sl.copyH,
                  depthOrArrayLayers: sl.d,
                },
              );
            }
          }
          this.device.queue.submit([enc.finish()]);
          await Promise.all(
            batches.map((b) => b.staging.mapAsync(GPUMapMode.READ, 0, b.totalSize)),
          );
          for (const batch of batches) {
            const mapped = new Uint8Array(batch.staging.getMappedRange(0, batch.totalSize));
            for (const sl of batch.slices) {
              const tightLen = sl.rowBytes * sl.rowCount * sl.d;
              const packed = new Uint8Array(tightLen);
              let nonZero = false;
              let dstOff = 0;
              for (let z = 0; z < sl.d; z++) {
                for (let y = 0; y < sl.rowCount; y++) {
                  const srcOff = sl.stagingOffset + z * sl.alignedSlice + y * sl.alignedBpr;
                  const row = mapped.subarray(srcOff, srcOff + sl.rowBytes);
                  if (!nonZero) {
                    for (let i = 0; i < row.byteLength; i++) {
                      if (row[i] !== 0) {
                        nonZero = true;
                        break;
                      }
                    }
                  }
                  packed.set(row, dstOff);
                  dstOff += sl.rowBytes;
                }
              }
              if (nonZero) {
                const ref = pushBin(packed);
                const pxEntry = {
                  h: sl.handle.toString(),
                  mip: sl.mip,
                  w: sl.w,
                  hPx: sl.hPx,
                  d: sl.d,
                  bpr: sl.rowBytes,
                  off: ref.off,
                  len: ref.len,
                };
                if (sl.isCompressed) {
                  pxEntry.bcCompressed = true;
                  pxEntry.rows = sl.rowCount;
                } else if (sl.rec.swBcMtlFormat) {
                  pxEntry.swBcDecoded = true;
                }
                texturePixels.push(pxEntry);
              }
            }
            batch.staging.unmap();
          }
        } finally {
          for (const sb of liveStaging) {
            try {
              sb.destroy();
            } catch {
              // Ignore cleanup errors.
            }
          }
        }
      }
    }

    const samplers = [];
    for (const [handle, rec] of this.samplers.entries()) {
      const entry = { h: handle.toString() };
      if (rec.rawDescBytes) {
        const ref = pushBin(rec.rawDescBytes);
        entry.descOff = ref.off;
        entry.descLen = ref.len;
      } else if (rec.rawDescObj) {
        entry.descObj = this._serializeDescObj(rec.rawDescObj);
      } else {
        continue;
      }
      samplers.push(entry);
    }

    const depthStencils = [];
    for (const [handle, rec] of this.depthStencils.entries()) {
      const entry = { h: handle.toString() };
      if (rec._rawDescBytes) {
        const ref = pushBin(rec._rawDescBytes);
        entry.descOff = ref.off;
        entry.descLen = ref.len;
      } else if (rec._rawDescObj) {
        entry.descObj = this._serializeDescObj(rec._rawDescObj);
      } else {
        continue;
      }
      depthStencils.push(entry);
    }

    const encodeFnSpec = (fnRec) => {
      if (!fnRec) return null;
      const libH = fnRec.libHandle !== undefined ? fnRec.libHandle : fnRec.libRec?.handle ?? 0n;
      const consts = (fnRec.constants || []).map((c) => {
        const ref = pushBin(c.bytes || new Uint8Array(0));
        return {
          index: c.index >>> 0,
          dataType: c.dataType >>> 0,
          off: ref.off,
          len: ref.len,
        };
      });
      return {
        libH: libH.toString(),
        name: fnRec.name,
        fnType: (fnRec.functionType || 0) >>> 0,
        consts,
      };
    };

    const renderPipelines = [];
    for (const [handle, rec] of this.renderPipelines.entries()) {
      const entry = {
        h: handle.toString(),
        vtxFn: encodeFnSpec(rec.vtxFnRec),
        fragFn: encodeFnSpec(rec.fragFnRec),
      };
      if (rec.rawDescBytes) {
        const ref = pushBin(rec.rawDescBytes);
        entry.descOff = ref.off;
        entry.descLen = ref.len;
      } else if (rec.rawDescObj) {
        entry.descObj = this._serializeDescObj(rec.rawDescObj);
      } else {
        continue;
      }
      renderPipelines.push(entry);
    }

    return {
      surfaces,
      textures: [...baseTextures, ...viewTextures],
      texturePixels,
      samplers,
      depthStencils,
      renderPipelines,
      lastPresentedTexH: this._lastPresentedTexHandle
        ? this._lastPresentedTexHandle.toString()
        : null,
      lastPresentedW: this._lastPresentedWidth || 0,
      lastPresentedH: this._lastPresentedHeight || 0,
    };
  }

  importCheckpoint(gfxMeta, binBuf) {
    if (!gfxMeta || typeof gfxMeta !== "object") return;

    const readDesc = (entry) => {
      if (typeof entry.descOff === "number" && typeof entry.descLen === "number") {
        return binBuf.subarray(entry.descOff, entry.descOff + entry.descLen);
      }
      if (entry.descObj) {
        return this._deserializeDescObj(entry.descObj);
      }
      return null;
    };

    for (const sf of gfxMeta.surfaces || []) {
      const handle = BigInt(sf.h);
      const texHandles = (sf.slots || []).map((sl) => BigInt(sl.texH));
      const flags =
        (sf.framebufferOnly ? KMTL_SURFACE_FLAG_FRAMEBUFFER_ONLY : 0) |
        (sf.displaySync ? KMTL_SURFACE_FLAG_DISPLAY_SYNC : 0);
      this.createSurface(
        handle,
        {
          width: sf.width,
          height: sf.height,
          pixelFormat: sf.pixelFormat,
          drawableCount: sf.drawableCount,
          flags,
        },
        texHandles,
      );
      const liveSf = this.surfaces.get(handle);
      if (liveSf) {
        liveSf.nextDrawableId = BigInt(sf.nextDrawableId || "0");
        liveSf.cursor = liveSf.slots.length > 0 ? (sf.cursor >>> 0) % liveSf.slots.length : 0;
        for (let i = 0; i < liveSf.slots.length && i < (sf.slots || []).length; i++) {
          liveSf.slots[i].drawableId = BigInt(sf.slots[i].drawableId || "0");
          liveSf.slots[i].acquired = Boolean(sf.slots[i].acquired);
        }
      }
    }

    for (const tex of gfxMeta.textures || []) {
      const desc = readDesc(tex);
      if (!desc) continue;
      this.createTexture(BigInt(tex.h), desc, tex.swBcDecoded ? { forceSwBc: true } : null);
    }

    for (const px of gfxMeta.texturePixels || []) {
      const rec = this.textures.get(BigInt(px.h));
      if (!rec || rec.isView) continue;
      const bytes = binBuf.subarray(px.off, px.off + px.len);
      const w = px.w >>> 0;
      const hPx = px.hPx >>> 0;
      const d = px.d >>> 0;
      const mip = px.mip >>> 0;
      if (px.bcCompressed && rec.swBcMtlFormat) {
        // Cross-device HW-BC -> SW-BC checkpoint restore: decode compressed BC blocks on restore.
        const blocksH = (px.rows >>> 0) || ((hPx + 3) >>> 2);
        const srcBpr = px.bpr >>> 0;
        const srcBpi = srcBpr * blocksH;
        const dstBpr = w * rec.fmtInfo.bpp;
        const dstBpi = dstBpr * hPx;
        const dstTotal = dstBpi * d;
        if (!Number.isSafeInteger(dstTotal) || dstTotal <= 0 || dstTotal > MAX_SW_BC_DECODE_BYTES) {
          continue;
        }
        const scratch = this._getSwBcScratch(dstTotal);
        if (
          !decodeBcRegion(
            rec.swBcMtlFormat,
            bytes,
            0,
            srcBpr,
            srcBpi,
            scratch,
            0,
            dstBpr,
            dstBpi,
            w,
            hPx,
            d,
          )
        ) {
          continue;
        }
        const uploadBytes = scratch.byteLength === dstTotal ? scratch : scratch.subarray(0, dstTotal);
        this.device.queue.writeTexture(
          {
            texture: rec.gpuTexture,
            mipLevel: mip,
            origin: { x: 0, y: 0, z: 0 },
          },
          uploadBytes,
          {
            offset: 0,
            bytesPerRow: dstBpr,
            rowsPerImage: hPx,
          },
          {
            width: w,
            height: hPx,
            depthOrArrayLayers: d,
          },
        );
        continue;
      }
      if (px.bcCompressed && rec.fmtInfo.compressed) {
        const blocksW = (w + 3) >>> 2;
        const blocksH = (px.rows >>> 0) || ((hPx + 3) >>> 2);
        this.device.queue.writeTexture(
          {
            texture: rec.gpuTexture,
            mipLevel: mip,
            origin: { x: 0, y: 0, z: 0 },
          },
          toUnsharedBytes(bytes),
          {
            offset: 0,
            bytesPerRow: px.bpr >>> 0,
            rowsPerImage: blocksH,
          },
          {
            width: blocksW << 2,
            height: blocksH << 2,
            depthOrArrayLayers: d,
          },
        );
        continue;
      }
      this.device.queue.writeTexture(
        {
          texture: rec.gpuTexture,
          mipLevel: mip,
          origin: { x: 0, y: 0, z: 0 },
        },
        toUnsharedBytes(bytes),
        {
          offset: 0,
          bytesPerRow: px.bpr >>> 0,
          rowsPerImage: hPx,
        },
        {
          width: w,
          height: hPx,
          depthOrArrayLayers: d,
        },
      );
    }

    for (const s of gfxMeta.samplers || []) {
      const desc = readDesc(s);
      if (desc) this.createSampler(BigInt(s.h), desc);
    }

    for (const ds of gfxMeta.depthStencils || []) {
      const desc = readDesc(ds);
      if (desc) this.createDepthStencil(BigInt(ds.h), desc);
    }

    const decodeFnSpec = (spec) => {
      if (!spec || typeof spec !== "object") return null;
      const libHandle = BigInt(spec.libH);
      const libRec =
        typeof this.bridge._findLibrary === "function"
          ? this.bridge._findLibrary(libHandle)
          : this.bridge.libraries.get(libHandle);
      if (!libRec) {
        throw new Error(`checkpoint render pipeline references missing library ${libHandle}`);
      }
      const constants = (spec.consts || []).map((c) => ({
        index: c.index >>> 0,
        dataType: c.dataType >>> 0,
        bytes: new Uint8Array(binBuf.subarray(c.off, c.off + c.len)),
      }));
      return {
        libHandle,
        libRec,
        name: spec.name,
        constants,
        functionType: spec.fnType || 0,
      };
    };

    for (const rp of gfxMeta.renderPipelines || []) {
      const desc = readDesc(rp);
      if (!desc) continue;
      const fnOverrides =
        rp.vtxFn || rp.fragFn
          ? {
              vtxFn: decodeFnSpec(rp.vtxFn),
              fragFn: decodeFnSpec(rp.fragFn),
            }
          : null;
      this.createRenderPipeline(BigInt(rp.h), desc, fnOverrides);
    }

    if (gfxMeta.lastPresentedTexH) {
      try {
        const lastH = BigInt(gfxMeta.lastPresentedTexH);
        const rec = this.textures.get(lastH);
        const tu = this._textureUsageBits();
        const isSampleable2dColor =
          rec &&
          !rec.isView &&
          rec.dimension === "2d" &&
          (rec.sampleCount || 1) === 1 &&
          !rec.fmtInfo?.depth &&
          !rec.fmtInfo?.stencil &&
          (rec.usage & tu.TEXTURE_BINDING) !== 0;
        if (isSampleable2dColor) {
          this.presentTexture(
            lastH,
            Number(gfxMeta.lastPresentedW || 0),
            Number(gfxMeta.lastPresentedH || 0),
            null,
            { countFrame: false },
          );
          return;
        }
      } catch {
        // Fall through to clearDisplay() so no stale pixels remain from another branch.
      }
    }
    this.clearDisplay();
  }
}
