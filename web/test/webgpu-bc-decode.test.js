#!/usr/bin/env node
/**
 * Exhaustive unit & WebGPU bridge integration tests for Khronos v1.3
 * BC1..BC7 software texture decoding and hardware/software fallback wiring.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
import assert from "node:assert/strict";
import test from "node:test";

import {
  MTL_BC_FMT,
  areBcFormatsViewCompatible,
  decodeBc1Block,
  decodeBc2Block,
  decodeBc3Block,
  decodeBc4BlockSnorm,
  decodeBc4BlockUnorm,
  decodeBc5BlockSnorm,
  decodeBc5BlockUnorm,
  decodeBc6hBlock,
  decodeBc7Block,
  decodeBcRegion,
  getBcBlockBytes,
  getBcDecodedMetalFormat,
  getBcDecodedPixelBytes,
  isBcMetalFormat,
} from "../src/webgpu-bc-decode.js";
import {
  KMTL_TEX_DESC_FLAG_VIEW,
  mapMetalPixelFormat,
} from "../src/webgpu-graphics.js";
import {
  KMTL_CMD,
  KMTL_STATUS,
  WEBGPU_FEATURE_SUBGROUPS,
  WEBGPU_FEATURE_TEXTURE_COMPRESSION_BC,
  WebGpuMetalBridge,
  probeAdapterCapabilities,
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

// --- Bit-Writer Helper for Exact BC6H / BC7 Block Construction ---

function makeBitWriter() {
  return { bytes: new Uint8Array(16), pos: 0 };
}

function bwPutAt(w, bitPos, val, count) {
  for (let i = 0; i < count; i++) {
    const bp = bitPos + i;
    assert.ok(bp < 128);
    if ((val >>> i) & 1) {
      w.bytes[bp >>> 3] |= 1 << (bp & 7);
    } else {
      w.bytes[bp >>> 3] &= ~(1 << (bp & 7));
    }
  }
}

function bwPutRevAt(w, bitPos, val, count) {
  let rev = 0;
  for (let i = 0; i < count; i++) {
    rev = (rev << 1) | ((val >>> i) & 1);
  }
  bwPutAt(w, bitPos, rev, count);
}

function bwAppend(w, val, count) {
  bwPutAt(w, w.pos, val, count);
  w.pos += count;
}

function fnv1aUpdate(h, bytes, len = bytes.byteLength) {
  let hash = h >>> 0;
  for (let i = 0; i < len; i++) {
    hash ^= bytes[i];
    hash = Math.imul(hash, 16777619) >>> 0;
  }
  return hash;
}

function refBc6hFinishU(x, epb) {
  let unq;
  if (epb >= 15) unq = x;
  else if (x === 0) unq = 0;
  else if (x === (1 << epb) - 1) unq = 0xffff;
  else unq = ((x << 15) + 0x4000) >>> (epb - 1);
  return (unq * 31) >>> 6;
}

function refBc6hFinishS(x, epb) {
  let unq;
  if (epb >= 16) {
    unq = x;
  } else {
    const neg = x < 0;
    const ax = neg ? -x : x;
    let mag;
    if (ax === 0) mag = 0;
    else if (ax >= (1 << (epb - 1)) - 1) mag = 0x7fff;
    else mag = ((ax << 15) + 0x4000) >>> (epb - 1);
    unq = neg ? -mag : mag;
  }
  if (unq < 0) {
    const h = Math.min(0x7bff, ((-unq) * 31) >>> 5);
    return 0x8000 | h;
  }
  return Math.min(0x7bff, (unq * 31) >>> 5);
}

function assertBc6hFiniteAndAlpha1(px) {
  for (let i = 0; i < 16; i++) {
    for (let c = 0; c < 3; c++) {
      const h = px[i * 4 + c];
      assert.notEqual(h & 0x7c00, 0x7c00, `BC6H pixel ${i} ch ${c} produced NaN/Inf: 0x${h.toString(16)}`);
    }
    assert.equal(px[i * 4 + 3], 0x3c00, `BC6H pixel ${i} alpha must be 1.0 (0x3c00)`);
  }
}

// --- 1. Format Metadata & View Compatibility ---

test("BC format metadata covers all 14 Metal formats and rejects non-BC formats", () => {
  const bcFmts = [
    MTL_BC_FMT.BC1_RGBA, MTL_BC_FMT.BC1_RGBA_SRGB,
    MTL_BC_FMT.BC2_RGBA, MTL_BC_FMT.BC2_RGBA_SRGB,
    MTL_BC_FMT.BC3_RGBA, MTL_BC_FMT.BC3_RGBA_SRGB,
    MTL_BC_FMT.BC4_R_UNORM, MTL_BC_FMT.BC4_R_SNORM,
    MTL_BC_FMT.BC5_RG_UNORM, MTL_BC_FMT.BC5_RG_SNORM,
    MTL_BC_FMT.BC6H_RGB_FLOAT, MTL_BC_FMT.BC6H_RGB_UFLOAT,
    MTL_BC_FMT.BC7_RGBA_UNORM, MTL_BC_FMT.BC7_RGBA_SRGB,
  ];
  const expDecMtl = [70, 71, 70, 71, 70, 71, 10, 12, 30, 32, 115, 115, 70, 71];
  const expSwFmt = [
    "rgba8unorm", "rgba8unorm-srgb",
    "rgba8unorm", "rgba8unorm-srgb",
    "rgba8unorm", "rgba8unorm-srgb",
    "r8unorm", "r8snorm",
    "rg8unorm", "rg8snorm",
    "rgba16float", "rgba16float",
    "rgba8unorm", "rgba8unorm-srgb",
  ];
  const expHwFmt = [
    "bc1-rgba-unorm", "bc1-rgba-unorm-srgb",
    "bc2-rgba-unorm", "bc2-rgba-unorm-srgb",
    "bc3-rgba-unorm", "bc3-rgba-unorm-srgb",
    "bc4-r-unorm", "bc4-r-snorm",
    "bc5-rg-unorm", "bc5-rg-snorm",
    "bc6h-rgb-float", "bc6h-rgb-ufloat",
    "bc7-rgba-unorm", "bc7-rgba-unorm-srgb",
  ];
  const expBlk = [8, 8, 16, 16, 16, 16, 8, 8, 16, 16, 16, 16, 16, 16];
  const expPx = [4, 4, 4, 4, 4, 4, 1, 1, 2, 2, 8, 8, 4, 4];

  const hwDev = { features: new Set([WEBGPU_FEATURE_TEXTURE_COMPRESSION_BC]) };
  const swDev = { features: new Set() };

  for (let i = 0; i < bcFmts.length; i++) {
    const f = bcFmts[i];
    assert.equal(isBcMetalFormat(f), true);
    assert.equal(getBcDecodedMetalFormat(f), expDecMtl[i]);
    assert.equal(getBcBlockBytes(f), expBlk[i]);
    assert.equal(getBcDecodedPixelBytes(f), expPx[i]);

    const hwMapped = mapMetalPixelFormat(f, hwDev);
    assert.equal(hwMapped.format, expHwFmt[i]);
    assert.equal(hwMapped.compressed, true);
    assert.equal(hwMapped.swMtlFormat, 0);

    const swMapped = mapMetalPixelFormat(f, swDev);
    assert.equal(swMapped.format, expSwFmt[i]);
    assert.equal(swMapped.compressed, false);
    assert.equal(swMapped.swMtlFormat, f);
    assert.equal(swMapped.bpp, expPx[i]);

    const forcedSw = mapMetalPixelFormat(f, hwDev, { forceSwBc: true });
    assert.equal(forcedSw.format, expSwFmt[i]);
    assert.equal(forcedSw.swMtlFormat, f);
  }

  for (const nonBc of [0, 10, 70, 71, 115, 129, 136, 154, 204, 252, 9999]) {
    assert.equal(isBcMetalFormat(nonBc), false);
    assert.equal(getBcDecodedMetalFormat(nonBc), 0);
    assert.equal(getBcBlockBytes(nonBc), 0);
    assert.equal(getBcDecodedPixelBytes(nonBc), 0);
  }

  // Linear <-> sRGB view compatibility within same BC family only.
  assert.equal(areBcFormatsViewCompatible(MTL_BC_FMT.BC1_RGBA, MTL_BC_FMT.BC1_RGBA_SRGB), true);
  assert.equal(areBcFormatsViewCompatible(MTL_BC_FMT.BC2_RGBA_SRGB, MTL_BC_FMT.BC2_RGBA), true);
  assert.equal(areBcFormatsViewCompatible(MTL_BC_FMT.BC3_RGBA, MTL_BC_FMT.BC3_RGBA_SRGB), true);
  assert.equal(areBcFormatsViewCompatible(MTL_BC_FMT.BC7_RGBA_UNORM, MTL_BC_FMT.BC7_RGBA_SRGB), true);
  assert.equal(areBcFormatsViewCompatible(MTL_BC_FMT.BC1_RGBA, MTL_BC_FMT.BC7_RGBA_UNORM), false);
  assert.equal(areBcFormatsViewCompatible(MTL_BC_FMT.BC4_R_UNORM, MTL_BC_FMT.BC4_R_SNORM), false);
  assert.equal(areBcFormatsViewCompatible(MTL_BC_FMT.BC6H_RGB_FLOAT, MTL_BC_FMT.BC6H_RGB_UFLOAT), false);
  assert.equal(areBcFormatsViewCompatible(MTL_BC_FMT.BC1_RGBA, 70), false);
});

// --- 2. BC1 / BC2 / BC3 / BC4 / BC5 Exact Spec Tests ---

test("BC1 decodes 4-color, 3-color transparent black, and c0==c1", () => {
  const rgba = new Uint8Array(64);
  const blk4 = new Uint8Array([0x00, 0xf8, 0x1f, 0x00, 0xe4, 0xe4, 0xe4, 0xe4]);
  decodeBc1Block(blk4, 0, rgba, 0);
  for (let row = 0; row < 4; row++) {
    const b = row * 16;
    assert.deepEqual([...rgba.subarray(b, b + 4)], [255, 0, 0, 255]);
    assert.deepEqual([...rgba.subarray(b + 4, b + 8)], [0, 0, 255, 255]);
    assert.deepEqual([...rgba.subarray(b + 8, b + 12)], [170, 0, 85, 255]);
    assert.deepEqual([...rgba.subarray(b + 12, b + 16)], [85, 0, 170, 255]);
  }

  const blk3 = new Uint8Array([0x1f, 0x00, 0x00, 0xf8, 0xe4, 0x00, 0x00, 0x00]);
  decodeBc1Block(blk3, 0, rgba, 0);
  assert.deepEqual([...rgba.subarray(0, 4)], [0, 0, 255, 255]);
  assert.deepEqual([...rgba.subarray(4, 8)], [255, 0, 0, 255]);
  assert.deepEqual([...rgba.subarray(8, 12)], [127, 0, 127, 255]);
  assert.deepEqual([...rgba.subarray(12, 16)], [0, 0, 0, 0]);

  const blkeq = new Uint8Array([0xe0, 0x07, 0xe0, 0x07, 0xff, 0xff, 0xff, 0xff]);
  decodeBc1Block(blkeq, 0, rgba, 0);
  assert.ok(rgba.every((v) => v === 0));
});

test("BC2 decodes explicit 4-bit alpha and always uses 4-color RGB even when c0 <= c1", () => {
  const blk = new Uint8Array([
    0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe,
    0x1f, 0x00, 0x00, 0xf8, 0xe4, 0xe4, 0xe4, 0xe4,
  ]);
  const rgba = new Uint8Array(64);
  decodeBc2Block(blk, 0, rgba, 0);
  for (let i = 0; i < 16; i++) {
    assert.equal(rgba[i * 4 + 3], i * 17);
  }
  assert.deepEqual([...rgba.subarray(8, 12)], [85, 0, 170, 34]);
  assert.deepEqual([...rgba.subarray(12, 16)], [170, 0, 85, 51]);
});

test("BC3, BC4, and BC5 decode UNORM and SNORM with -128 clamp and symmetric rounding", () => {
  const idxBytes = new Uint8Array(6);
  let idxBig = 0n;
  for (let i = 0; i < 8; i++) idxBig |= BigInt(i) << BigInt(3 * i);
  for (let i = 0; i < 8; i++) idxBig |= BigInt(7 - i) << BigInt(3 * (8 + i));
  for (let i = 0; i < 6; i++) idxBytes[i] = Number((idxBig >> BigInt(8 * i)) & 0xffn);

  const b4_8 = new Uint8Array([210, 70, ...idxBytes]);
  const outU = new Uint8Array(16);
  decodeBc4BlockUnorm(b4_8, 0, outU, 0);
  const exp8 = [210, 70, 190, 170, 150, 130, 110, 90];
  for (let i = 0; i < 8; i++) {
    assert.equal(outU[i], exp8[i]);
    assert.equal(outU[8 + i], exp8[7 - i]);
  }

  const b4_6 = new Uint8Array([50, 200, ...idxBytes]);
  decodeBc4BlockUnorm(b4_6, 0, outU, 0);
  const exp6 = [50, 200, 80, 110, 140, 170, 0, 255];
  for (let i = 0; i < 8; i++) assert.equal(outU[i], exp6[i]);

  const b4s_8 = new Uint8Array([70, (-70) & 0xff, ...idxBytes]);
  const outS = new Int8Array(16);
  decodeBc4BlockSnorm(b4s_8, 0, outS, 0);
  const exps8 = [70, -70, 50, 30, 10, -10, -30, -50];
  for (let i = 0; i < 8; i++) assert.equal(outS[i], exps8[i]);

  // -128 clamped to -127 with symmetric nearest-integer rounding.
  const b4s_6 = new Uint8Array([(-128) & 0xff, 127, ...idxBytes]);
  decodeBc4BlockSnorm(b4s_6, 0, outS, 0);
  assert.deepEqual([...outS.subarray(0, 8)], [-127, 127, -76, -25, 25, 76, -127, 127]);

  // -127 > -128 corner case: all 16 texels must decode to -127.
  const b4s_edge = new Uint8Array([(-127) & 0xff, (-128) & 0xff, ...idxBytes]);
  decodeBc4BlockSnorm(b4s_edge, 0, outS, 0);
  assert.ok(outS.every((v) => v === -127));

  // BC3: BC4 alpha + 4-color RGB when c0 < c1.
  const bc3 = new Uint8Array(16);
  bc3.set(b4_6, 0);
  bc3.set([0x1f, 0x00, 0x00, 0xf8, 0xe4, 0xe4, 0xe4, 0xe4], 8);
  const rgba = new Uint8Array(64);
  decodeBc3Block(bc3, 0, rgba, 0);
  for (let i = 0; i < 8; i++) assert.equal(rgba[i * 4 + 3], exp6[i]);
  assert.deepEqual([...rgba.subarray(12, 15)], [170, 0, 85]);

  // BC5 UNORM & SNORM dual channels.
  const bc5u = new Uint8Array(16);
  bc5u.set(b4_8, 0);
  bc5u.set(b4_6, 8);
  const rgU = new Uint8Array(32);
  decodeBc5BlockUnorm(bc5u, 0, rgU, 0);
  for (let i = 0; i < 8; i++) {
    assert.equal(rgU[i * 2], exp8[i]);
    assert.equal(rgU[i * 2 + 1], exp6[i]);
  }

  const bc5s = new Uint8Array(16);
  bc5s.set(b4s_8, 0);
  bc5s.set(b4s_6, 8);
  const rgS = new Int8Array(32);
  decodeBc5BlockSnorm(bc5s, 0, rgS, 0);
  for (let i = 0; i < 8; i++) assert.equal(rgS[i * 2], exps8[i]);
  assert.equal(rgS[1], -127);
  assert.equal(rgS[3], 127);
  assert.equal(rgS[13], -127);
  assert.equal(rgS[15], 127);
});

// --- 3. BC6H All 14 Valid Modes + 4 Reserved Modes ---

test("BC6H decodes reserved modes, reversed upper bits, signed -32768 clamp, and all 14 modes", () => {
  const px = new Uint16Array(64);

  // Reserved modes 19, 23, 27, 31 -> (0, 0, 0, 1.0).
  for (const m of [19, 23, 27, 31]) {
    const blk = new Uint8Array(16).fill(0xff);
    blk[0] = (blk[0] & ~0x1f) | m;
    for (const isSigned of [false, true]) {
      decodeBc6hBlock(blk, 0, isSigned, px, 0);
      for (let i = 0; i < 16; i++) {
        assert.deepEqual([...px.subarray(i * 4, i * 4 + 4)], [0x0000, 0x0000, 0x0000, 0x3c00]);
      }
    }
  }

  // Mode 3 (1-subset, direct 10-bit endpoints).
  {
    const bw = makeBitWriter();
    bwPutAt(bw, 0, 3, 5);
    bwPutAt(bw, 5, 0, 10);
    bwPutAt(bw, 15, 512, 10);
    bwPutAt(bw, 25, 1023, 10);
    bwPutAt(bw, 35, 1023, 10);
    bwPutAt(bw, 45, 511, 10);
    bwPutAt(bw, 55, 0, 10);
    bwPutAt(bw, 65, 0, 3);
    bwPutAt(bw, 68, 15, 4);

    decodeBc6hBlock(bw.bytes, 0, false, px, 0);
    assertBc6hFiniteAndAlpha1(px);
    assert.equal(px[0], 0x0000);
    assert.equal(px[1], refBc6hFinishU(512, 10));
    assert.equal(px[2], 0x7bff);
    assert.equal(px[4], 0x7bff);
    assert.equal(px[5], refBc6hFinishU(511, 10));
    assert.equal(px[6], 0x0000);

    decodeBc6hBlock(bw.bytes, 0, true, px, 0);
    assertBc6hFiniteAndAlpha1(px);
    assert.equal(px[0], 0x0000);
    assert.equal(px[1], 0xfbff);
    assert.equal(px[2], refBc6hFinishS(-1, 10));
    assert.equal(px[4], refBc6hFinishS(-1, 10));
    assert.equal(px[5], 0x7bff);
    assert.equal(px[6], 0x0000);
  }

  // Mode 15 (1-subset, ep=16, reversed upper 6 bits + -32768 -> 0xFBFF finite clamp).
  {
    const bw = makeBitWriter();
    bwPutAt(bw, 0, 15, 5);
    const r0 = 0x8000;
    const g0 = 0x3c00;
    const b0 = 0x7fff;
    bwPutAt(bw, 5, r0 & 0x3ff, 10);
    bwPutRevAt(bw, 39, (r0 >>> 10) & 0x3f, 6);
    bwPutAt(bw, 15, g0 & 0x3ff, 10);
    bwPutRevAt(bw, 49, (g0 >>> 10) & 0x3f, 6);
    bwPutAt(bw, 25, b0 & 0x3ff, 10);
    bwPutRevAt(bw, 59, (b0 >>> 10) & 0x3f, 6);
    bwPutAt(bw, 35, 2, 4);
    bwPutAt(bw, 45, 0xc, 4);
    bwPutAt(bw, 55, 0, 4);
    bwPutAt(bw, 65, 0, 3);
    bwPutAt(bw, 68, 15, 4);

    decodeBc6hBlock(bw.bytes, 0, true, px, 0);
    assertBc6hFiniteAndAlpha1(px);
    assert.equal(px[0], 0xfbff);
    assert.equal(px[1], refBc6hFinishS(0x3c00, 16));
    assert.equal(px[2], 0x7bff);
    assert.equal(px[4], refBc6hFinishS(-32766, 16));
    assert.equal(px[5], refBc6hFinishS(0x3c00 - 4, 16));
    assert.equal(px[6], 0x7bff);

    decodeBc6hBlock(bw.bytes, 0, false, px, 0);
    assertBc6hFiniteAndAlpha1(px);
    assert.equal(px[0], refBc6hFinishU(0x8000, 16));
    assert.equal(px[4], refBc6hFinishU(0x8002, 16));
    assert.equal(px[5], refBc6hFinishU(0x3c00 - 4, 16));
  }

  // Mode 11 (1-subset, ep=12, reversed upper 2 bits).
  {
    const bw = makeBitWriter();
    bwPutAt(bw, 0, 11, 5);
    const r0 = 0xb23;
    const g0 = 0x511;
    const b0 = 0xc05;
    bwPutAt(bw, 5, r0 & 0x3ff, 10);
    bwPutRevAt(bw, 43, (r0 >>> 10) & 3, 2);
    bwPutAt(bw, 15, g0 & 0x3ff, 10);
    bwPutRevAt(bw, 53, (g0 >>> 10) & 3, 2);
    bwPutAt(bw, 25, b0 & 0x3ff, 10);
    bwPutRevAt(bw, 63, (b0 >>> 10) & 3, 2);
    bwPutAt(bw, 35, 10, 8);
    bwPutAt(bw, 45, 0xf6, 8);
    bwPutAt(bw, 55, 5, 8);
    bwPutAt(bw, 65, 0, 3);
    bwPutAt(bw, 68, 15, 4);
    decodeBc6hBlock(bw.bytes, 0, false, px, 0);
    assertBc6hFiniteAndAlpha1(px);
    assert.equal(px[0], refBc6hFinishU(r0, 12));
    assert.equal(px[1], refBc6hFinishU(g0, 12));
    assert.equal(px[2], refBc6hFinishU(b0, 12));
    assert.equal(px[4], refBc6hFinishU(r0 + 10, 12));
    assert.equal(px[5], refBc6hFinishU(g0 - 10, 12));
    assert.equal(px[6], refBc6hFinishU(b0 + 5, 12));
  }

  // Mode 0 (2-subset, ep=10, scattered delta bits).
  {
    const bw = makeBitWriter();
    bwPutAt(bw, 0, 0, 2);
    bwPutAt(bw, 5, 100, 10);
    bwPutAt(bw, 15, 200, 10);
    bwPutAt(bw, 25, 300, 10);
    bwPutAt(bw, 35, 10, 5);
    bwPutAt(bw, 45, 28, 5);
    bwPutAt(bw, 55, 5, 5);
    bwPutAt(bw, 65, 7, 5);
    bwPutAt(bw, 2, 1, 1);
    bwPutAt(bw, 41, 0, 4);
    bwPutAt(bw, 3, 0, 1);
    bwPutAt(bw, 61, 12, 4);
    bwPutAt(bw, 71, 3, 5);
    bwPutAt(bw, 40, 0, 1);
    bwPutAt(bw, 51, 1, 4);
    bwPutAt(bw, 50, 1, 1);
    bwPutAt(bw, 60, 1, 1);
    bwPutAt(bw, 70, 1, 1);
    bwPutAt(bw, 76, 1, 1);
    bwPutAt(bw, 4, 1, 1);
    bwPutAt(bw, 77, 0, 5);
    bwPutAt(bw, 82, 0, 2);
    bwPutAt(bw, 84, 7, 3);
    bwPutAt(bw, 87, 0, 3);
    bwPutAt(bw, 90, 7, 3);

    decodeBc6hBlock(bw.bytes, 0, false, px, 0);
    assertBc6hFiniteAndAlpha1(px);
    assert.equal(px[0], refBc6hFinishU(100, 10));
    assert.equal(px[1], refBc6hFinishU(200, 10));
    assert.equal(px[2], refBc6hFinishU(300, 10));
    assert.equal(px[4], refBc6hFinishU(110, 10));
    assert.equal(px[5], refBc6hFinishU(196, 10));
    assert.equal(px[6], refBc6hFinishU(305, 10));
    assert.equal(px[8], refBc6hFinishU(107, 10));
    assert.equal(px[9], refBc6hFinishU(184, 10));
    assert.equal(px[10], refBc6hFinishU(312, 10));
    assert.equal(px[12], refBc6hFinishU(103, 10));
    assert.equal(px[13], refBc6hFinishU(201, 10));
    assert.equal(px[14], refBc6hFinishU(299, 10));
  }

  // Fuzz all 14 valid modes in both signed & unsigned -> always finite, alpha = 1.0.
  let rng = 0x12345678;
  for (const m of [0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15]) {
    for (let t = 0; t < 32; t++) {
      const blk = new Uint8Array(16);
      for (let k = 0; k < 16; k++) {
        rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
        blk[k] = rng >>> 24;
      }
      blk[0] = m < 2 ? (blk[0] & ~0x03) | m : (blk[0] & ~0x1f) | m;
      decodeBc6hBlock(blk, 0, false, px, 0);
      assertBc6hFiniteAndAlpha1(px);
      decodeBc6hBlock(blk, 0, true, px, 0);
      assertBc6hFiniteAndAlpha1(px);
    }
  }
});

// --- 4. BC7 All 8 Modes + Rotations + Index Selection + P-Bits + Partitions ---

test("BC7 decodes all 8 modes, reserved mode, rotations, index selection, p-bits, and partitions", () => {
  const rgba = new Uint8Array(64);

  // Reserved mode (byte0 == 0) -> all zeros.
  {
    const blk = new Uint8Array(16).fill(0xff);
    blk[0] = 0;
    decodeBc7Block(blk, 0, rgba, 0);
    assert.ok(rgba.every((v) => v === 0));
  }

  // Mode 6 (1-subset, 7b RGBA + p-bits = 8b endpoints, 4b indices).
  {
    const bw = makeBitWriter();
    bwAppend(bw, 1 << 6, 7);
    bwAppend(bw, 20 >>> 1, 7);
    bwAppend(bw, 221 >>> 1, 7);
    bwAppend(bw, 40 >>> 1, 7);
    bwAppend(bw, 201 >>> 1, 7);
    bwAppend(bw, 60 >>> 1, 7);
    bwAppend(bw, 181 >>> 1, 7);
    bwAppend(bw, 80 >>> 1, 7);
    bwAppend(bw, 161 >>> 1, 7);
    bwAppend(bw, 0, 1);
    bwAppend(bw, 1, 1);
    bwAppend(bw, 0, 3);
    for (let i = 1; i < 16; i++) bwAppend(bw, i, 4);
    assert.equal(bw.pos, 128);

    decodeBc7Block(bw.bytes, 0, rgba, 0);
    assert.deepEqual([...rgba.subarray(0, 4)], [20, 40, 60, 80]);
    assert.deepEqual([...rgba.subarray(60, 64)], [221, 201, 181, 161]);
    assert.equal(rgba[8 * 4], 127);
  }

  // Mode 4 (rotations 0..3 x isel 0..1).
  for (let rot = 0; rot < 4; rot++) {
    for (let isel = 0; isel < 2; isel++) {
      const bw = makeBitWriter();
      bwAppend(bw, 1 << 4, 5);
      bwAppend(bw, rot, 2);
      bwAppend(bw, isel, 1);
      bwAppend(bw, 0, 5);
      bwAppend(bw, 31, 5);
      bwAppend(bw, 0, 5);
      bwAppend(bw, 16, 5);
      bwAppend(bw, 0, 5);
      bwAppend(bw, 8, 5);
      bwAppend(bw, 0, 6);
      bwAppend(bw, 63, 6);
      bwAppend(bw, 0, 1);
      bwAppend(bw, 3, 2);
      for (let i = 2; i < 16; i++) bwAppend(bw, 0, 2);
      bwAppend(bw, 0, 2);
      bwAppend(bw, 0, 3);
      bwAppend(bw, 7, 3);
      for (let i = 3; i < 16; i++) bwAppend(bw, 0, 3);
      assert.equal(bw.pos, 128);

      decodeBc7Block(bw.bytes, 0, rgba, 0);
      const exp = isel === 0 ? [255, 132, 66, 0] : [0, 0, 0, 255];
      if (rot !== 0) {
        const t = exp[3];
        exp[3] = exp[rot - 1];
        exp[rot - 1] = t;
      }
      assert.deepEqual([...rgba.subarray(4, 8)], exp);
    }
  }

  // Mode 5 (rotations 0..3).
  for (let rot = 0; rot < 4; rot++) {
    const bw = makeBitWriter();
    bwAppend(bw, 1 << 5, 6);
    bwAppend(bw, rot, 2);
    bwAppend(bw, 10, 7);
    bwAppend(bw, 100, 7);
    bwAppend(bw, 20, 7);
    bwAppend(bw, 110, 7);
    bwAppend(bw, 30, 7);
    bwAppend(bw, 120, 7);
    bwAppend(bw, 17, 8);
    bwAppend(bw, 233, 8);
    bwAppend(bw, 0, 1);
    bwAppend(bw, 3, 2);
    for (let i = 2; i < 16; i++) bwAppend(bw, 0, 2);
    bwAppend(bw, 0, 1);
    for (let i = 1; i < 16; i++) bwAppend(bw, 0, 2);
    assert.equal(bw.pos, 128);

    decodeBc7Block(bw.bytes, 0, rgba, 0);
    const exp = [
      (100 << 1) | (100 >>> 6),
      (110 << 1) | (110 >>> 6),
      (120 << 1) | (120 >>> 6),
      17,
    ];
    if (rot !== 0) {
      const t = exp[3];
      exp[3] = exp[rot - 1];
      exp[rot - 1] = t;
    }
    assert.deepEqual([...rgba.subarray(4, 8)], exp);
  }

  // Mode 0 (3-subset, p-bits, alpha=255).
  {
    const bw = makeBitWriter();
    bwAppend(bw, 1, 1);
    bwAppend(bw, 0, 4);
    bwAppend(bw, 15, 4);
    bwAppend(bw, 15, 4);
    bwAppend(bw, 0, 4);
    bwAppend(bw, 0, 4);
    bwAppend(bw, 0, 4);
    bwAppend(bw, 0, 4);
    bwAppend(bw, 0, 4);
    bwAppend(bw, 0, 4);
    bwAppend(bw, 15, 4);
    bwAppend(bw, 15, 4);
    bwAppend(bw, 0, 4);
    bwAppend(bw, 0, 4);
    bwAppend(bw, 0, 4);
    bwAppend(bw, 0, 4);
    bwAppend(bw, 0, 4);
    bwAppend(bw, 0, 4);
    bwAppend(bw, 15, 4);
    bwAppend(bw, 15, 4);
    for (let i = 0; i < 6; i++) bwAppend(bw, 1, 1);
    for (let i = 0; i < 45; i++) bwAppend(bw, 0, 1);
    assert.equal(bw.pos, 128);

    decodeBc7Block(bw.bytes, 0, rgba, 0);
    assert.deepEqual([...rgba.subarray(0, 4)], [255, 8, 8, 255]);
    assert.deepEqual([...rgba.subarray(8, 12)], [8, 255, 8, 255]);
    assert.deepEqual([...rgba.subarray(60, 64)], [8, 8, 255, 255]);
  }

  // Mode 7 (2-subset RGBA + p-bits).
  {
    const bw = makeBitWriter();
    bwAppend(bw, 1 << 7, 8);
    bwAppend(bw, 0, 6);
    bwAppend(bw, 31, 5);
    bwAppend(bw, 31, 5);
    bwAppend(bw, 0, 5);
    bwAppend(bw, 0, 5);
    bwAppend(bw, 0, 5);
    bwAppend(bw, 0, 5);
    bwAppend(bw, 31, 5);
    bwAppend(bw, 31, 5);
    for (let i = 0; i < 4; i++) bwAppend(bw, 0, 5);
    bwAppend(bw, 31, 5);
    bwAppend(bw, 31, 5);
    bwAppend(bw, 16, 5);
    bwAppend(bw, 16, 5);
    bwAppend(bw, 1, 1);
    bwAppend(bw, 1, 1);
    bwAppend(bw, 0, 1);
    bwAppend(bw, 0, 1);
    for (let i = 0; i < 30; i++) bwAppend(bw, 0, 1);
    assert.equal(bw.pos, 128);

    decodeBc7Block(bw.bytes, 0, rgba, 0);
    assert.deepEqual([...rgba.subarray(0, 4)], [255, 4, 4, 255]);
    assert.deepEqual([...rgba.subarray(8, 12)], [0, 251, 0, 130]);
  }
});

// --- 5. Bit-Exact Parity vs C99 Reference (`vk_bc_decode.c`) Golden Hashes ---

test("JS BC1..BC7 decoder matches C99 vk_bc_decode reference bit-for-bit across 3,872 blocks", () => {
  let rng = 0x13572468;
  const nextRng = () => {
    rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0;
    return rng;
  };
  const blk = new Uint8Array(16);
  const out = new Uint8Array(128);
  const out16 = new Uint16Array(64);

  let hBc1 = 2166136261;
  for (let i = 0; i < 256; i++) {
    for (let k = 0; k < 8; k++) blk[k] = nextRng() >>> 24;
    decodeBc1Block(blk, 0, out, 0);
    hBc1 = fnv1aUpdate(hBc1, out, 64);
  }
  assert.equal(hBc1, 0x8b51124c, "BC1 golden hash mismatch vs C99 reference");

  let hBc2 = 2166136261;
  for (let i = 0; i < 256; i++) {
    for (let k = 0; k < 16; k++) blk[k] = nextRng() >>> 24;
    decodeBc2Block(blk, 0, out, 0);
    hBc2 = fnv1aUpdate(hBc2, out, 64);
  }
  assert.equal(hBc2, 0xf3362461, "BC2 golden hash mismatch vs C99 reference");

  let hBc3 = 2166136261;
  for (let i = 0; i < 256; i++) {
    for (let k = 0; k < 16; k++) blk[k] = nextRng() >>> 24;
    decodeBc3Block(blk, 0, out, 0);
    hBc3 = fnv1aUpdate(hBc3, out, 64);
  }
  assert.equal(hBc3, 0x96cdbcd9, "BC3 golden hash mismatch vs C99 reference");

  let hBc4u = 2166136261;
  let hBc4s = 2166136261;
  for (let i = 0; i < 256; i++) {
    for (let k = 0; k < 8; k++) blk[k] = nextRng() >>> 24;
    decodeBc4BlockUnorm(blk, 0, out, 0);
    hBc4u = fnv1aUpdate(hBc4u, out, 16);
    decodeBc4BlockSnorm(blk, 0, out, 0);
    hBc4s = fnv1aUpdate(hBc4s, out, 16);
  }
  assert.equal(hBc4u, 0x33c211ed, "BC4 UNORM golden hash mismatch vs C99 reference");
  assert.equal(hBc4s, 0x31643383, "BC4 SNORM golden hash mismatch vs C99 reference");

  let hBc5u = 2166136261;
  let hBc5s = 2166136261;
  for (let i = 0; i < 256; i++) {
    for (let k = 0; k < 16; k++) blk[k] = nextRng() >>> 24;
    decodeBc5BlockUnorm(blk, 0, out, 0);
    hBc5u = fnv1aUpdate(hBc5u, out, 32);
    decodeBc5BlockSnorm(blk, 0, out, 0);
    hBc5s = fnv1aUpdate(hBc5s, out, 32);
  }
  assert.equal(hBc5u, 0x42027fbb, "BC5 UNORM golden hash mismatch vs C99 reference");
  assert.equal(hBc5s, 0x2b2ba5f9, "BC5 SNORM golden hash mismatch vs C99 reference");

  const bc6Modes = [0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31];
  let hBc6u = 2166136261;
  let hBc6s = 2166136261;
  for (const m of bc6Modes) {
    for (let t = 0; t < 64; t++) {
      for (let k = 0; k < 16; k++) blk[k] = nextRng() >>> 24;
      blk[0] = m < 2 ? (blk[0] & ~0x03) | m : (blk[0] & ~0x1f) | m;
      decodeBc6hBlock(blk, 0, false, out16, 0);
      for (let j = 0; j < 64; j++) {
        out[j * 2] = out16[j] & 0xff;
        out[j * 2 + 1] = out16[j] >>> 8;
      }
      hBc6u = fnv1aUpdate(hBc6u, out, 128);
      decodeBc6hBlock(blk, 0, true, out16, 0);
      for (let j = 0; j < 64; j++) {
        out[j * 2] = out16[j] & 0xff;
        out[j * 2 + 1] = out16[j] >>> 8;
      }
      hBc6s = fnv1aUpdate(hBc6s, out, 128);
    }
  }
  assert.equal(hBc6u, 0xd25c7c8d, "BC6H UFLOAT golden hash mismatch vs C99 reference");
  assert.equal(hBc6s, 0xcc6a9037, "BC6H FLOAT golden hash mismatch vs C99 reference");

  let hBc7 = 2166136261;
  for (let mode = 0; mode < 8; mode++) {
    for (let part = 0; part < 64; part++) {
      for (let k = 0; k < 16; k++) blk[k] = nextRng() >>> 24;
      const mask = (1 << (mode + 1)) - 1;
      blk[0] = (blk[0] & ~mask) | (1 << mode);
      if (mode === 0) {
        blk[0] = (blk[0] & ~(0xf << 1)) | ((part & 0xf) << 1);
      } else if (mode === 1 || mode === 2 || mode === 3 || mode === 7) {
        const ppos = mode + 1;
        for (let bi = 0; bi < 6; bi++) {
          const bp = ppos + bi;
          if ((part >>> bi) & 1) blk[bp >>> 3] |= 1 << (bp & 7);
          else blk[bp >>> 3] &= ~(1 << (bp & 7));
        }
      }
      decodeBc7Block(blk, 0, out, 0);
      hBc7 = fnv1aUpdate(hBc7, out, 64);
    }
  }
  for (let t = 0; t < 32; t++) {
    for (let k = 0; k < 16; k++) blk[k] = nextRng() >>> 24;
    blk[0] = 0;
    decodeBc7Block(blk, 0, out, 0);
    hBc7 = fnv1aUpdate(hBc7, out, 64);
  }
  assert.equal(hBc7, 0xff8b010f, "BC7 golden hash mismatch vs C99 reference");
});

// --- 6. Bounded Region Decoder: Mip Edges, Strides, Canaries & Security ---

test("decodeBcRegion handles non-4x4 mip edges, 3D strides, canaries, and rejects invalid/overflow bounds", () => {
  const dims = [
    [1, 1],
    [2, 2],
    [3, 5],
    [5, 3],
    [7, 9],
  ];
  const fmts = [
    MTL_BC_FMT.BC1_RGBA,
    MTL_BC_FMT.BC2_RGBA,
    MTL_BC_FMT.BC3_RGBA,
    MTL_BC_FMT.BC4_R_UNORM,
    MTL_BC_FMT.BC4_R_SNORM,
    MTL_BC_FMT.BC5_RG_UNORM,
    MTL_BC_FMT.BC5_RG_SNORM,
    MTL_BC_FMT.BC6H_RGB_FLOAT,
    MTL_BC_FMT.BC6H_RGB_UFLOAT,
    MTL_BC_FMT.BC7_RGBA_UNORM,
  ];

  for (const fmt of fmts) {
    const blkB = getBcBlockBytes(fmt);
    const pxB = getBcDecodedPixelBytes(fmt);
    for (const [w, h] of dims) {
      const bw = (w + 3) >>> 2;
      const bh = (h + 3) >>> 2;
      const srcBpr = bw * blkB + 16;
      const srcBpi = srcBpr * bh + 32;
      const srcOff = 7;
      const src = new Uint8Array(srcOff + srcBpi * 2 + 5);
      for (let i = 0; i < src.byteLength; i++) src[i] = (i * 37 + 13) & 0xff;

      const dstBpr = w * pxB + 11;
      const dstBpi = dstBpr * h + 19;
      const pad = 64;
      const dstSz = dstBpi * 2;
      const rawDst = new Uint8Array(dstSz + pad * 2).fill(0xa5);

      assert.equal(
        decodeBcRegion(fmt, src, srcOff, srcBpr, srcBpi, rawDst, pad, dstBpr, dstBpi, w, h, 2),
        true,
      );

      for (let i = 0; i < pad; i++) {
        assert.equal(rawDst[i], 0xa5);
        assert.equal(rawDst[pad + dstSz + i], 0xa5);
      }
      for (let z = 0; z < 2; z++) {
        for (let y = 0; y < h; y++) {
          const rowPadOff = pad + z * dstBpi + y * dstBpr + w * pxB;
          for (let p = 0; p < 11; p++) assert.equal(rawDst[rowPadOff + p], 0xa5);
        }
      }
    }
  }

  // Exact 3x5 BC1 cropping check (top block red, bottom block green).
  {
    const src = new Uint8Array([
      0x00, 0xf8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
      0xe0, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ]);
    const dst = new Uint8Array(3 * 5 * 4).fill(0xcc);
    assert.equal(decodeBcRegion(MTL_BC_FMT.BC1_RGBA, src, 0, 0, 0, dst, 0, 0, 0, 3, 5, 1), true);
    for (let y = 0; y < 5; y++) {
      for (let x = 0; x < 3; x++) {
        const p = (y * 3 + x) * 4;
        assert.deepEqual(
          [...dst.subarray(p, p + 4)],
          y < 4 ? [255, 0, 0, 255] : [0, 255, 0, 255],
        );
      }
    }
  }

  // Malformed / overflow / truncation rejections.
  const dSrc = new Uint8Array(64);
  const dDst = new Uint8Array(256);
  assert.equal(decodeBcRegion(70, dSrc, 0, 0, 0, dDst, 0, 0, 0, 4, 4, 1), false);
  assert.equal(decodeBcRegion(MTL_BC_FMT.BC1_RGBA, null, 0, 0, 0, dDst, 0, 0, 0, 4, 4, 1), false);
  assert.equal(decodeBcRegion(MTL_BC_FMT.BC1_RGBA, dSrc, 0, 0, 0, null, 0, 0, 0, 4, 4, 1), false);
  assert.equal(decodeBcRegion(MTL_BC_FMT.BC1_RGBA, dSrc, 0, 0, 0, dDst, 0, 0, 0, 0, 4, 1), false);
  assert.equal(decodeBcRegion(MTL_BC_FMT.BC1_RGBA, dSrc, 0, 0, 0, dDst, 0, 0, 0, 4, 0, 1), false);
  assert.equal(decodeBcRegion(MTL_BC_FMT.BC1_RGBA, dSrc, 0, 0, 0, dDst, 0, 0, 0, 4, 4, 0), false);
  assert.equal(decodeBcRegion(MTL_BC_FMT.BC1_RGBA, dSrc, -1, 0, 0, dDst, 0, 0, 0, 4, 4, 1), false);
  assert.equal(decodeBcRegion(MTL_BC_FMT.BC1_RGBA, dSrc, 0, 0, 0, dDst, 0, 0, 0, 4.5, 4, 1), false);
  assert.equal(decodeBcRegion(MTL_BC_FMT.BC1_RGBA, dSrc.subarray(0, 7), 0, 0, 0, dDst, 0, 0, 0, 4, 4, 1), false);
  assert.equal(decodeBcRegion(MTL_BC_FMT.BC1_RGBA, dSrc, 0, 0, 0, dDst.subarray(0, 63), 0, 0, 0, 4, 4, 1), false);
  assert.equal(decodeBcRegion(MTL_BC_FMT.BC1_RGBA, dSrc, 0, 4, 0, dDst, 0, 0, 0, 4, 4, 1), false);
  assert.equal(decodeBcRegion(MTL_BC_FMT.BC1_RGBA, dSrc, 0, 0, 0, dDst, 0, 12, 0, 4, 4, 1), false);
  assert.equal(decodeBcRegion(MTL_BC_FMT.BC1_RGBA, dSrc, 0, 8, 4, dDst, 0, 16, 64, 4, 4, 2), false);
  assert.equal(decodeBcRegion(MTL_BC_FMT.BC1_RGBA, dSrc, 0, 8, 8, dDst, 0, 16, 32, 4, 4, 2), false);
  assert.equal(
    decodeBcRegion(MTL_BC_FMT.BC6H_RGB_FLOAT, dSrc, 0, Number.MAX_SAFE_INTEGER, 0, dDst, 0, 0, 0, 8, 8, 1),
    false,
  );
  assert.equal(
    decodeBcRegion(MTL_BC_FMT.BC6H_RGB_FLOAT, dSrc, 0, 0, 0, dDst, 0, 0, 0, 0xffffffff, 0xffffffff, 2),
    false,
  );
});

// --- 7. WebGpuMetalBridge & WebGpuGraphicsEngine Integration + Cross-Mode KMGP Checkpoint ---

function encodeTexDesc({
  textureType = 2,
  pixelFormat = MTL_BC_FMT.BC1_RGBA,
  width = 4,
  height = 4,
  depth = 1,
  mipmapLevelCount = 1,
  sampleCount = 1,
  arrayLength = 1,
  usage = 0x11,
  parentHandle = 0n,
  baseLevel = 0,
  levelCount = 1,
  baseSlice = 0,
  sliceCount = 1,
  flags = 0,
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
  v.setUint32(40, usage, true);
  v.setBigUint64(48, parentHandle, true);
  v.setUint32(56, baseLevel, true);
  v.setUint32(60, levelCount, true);
  v.setUint32(64, baseSlice, true);
  v.setUint32(68, sliceCount, true);
  v.setUint32(76, flags, true);
  return b;
}

function encodeReplacePayload({
  x = 0,
  y = 0,
  z = 0,
  width = 4,
  height = 4,
  depth = 1,
  mipmapLevel = 0,
  slice = 0,
  bytesPerRow = 0,
  bytesPerImage = 0,
  data,
}) {
  const out = new Uint8Array(64 + data.byteLength);
  const v = new DataView(out.buffer);
  v.setUint32(0, x, true);
  v.setUint32(4, y, true);
  v.setUint32(8, z, true);
  v.setUint32(12, width, true);
  v.setUint32(16, height, true);
  v.setUint32(20, depth, true);
  v.setUint32(24, mipmapLevel, true);
  v.setUint32(28, slice, true);
  v.setBigUint64(32, BigInt(bytesPerRow), true);
  v.setBigUint64(40, BigInt(bytesPerImage), true);
  v.setBigUint64(48, BigInt(data.byteLength), true);
  out.set(data, 64);
  return out;
}

function makeStatefulMockDevice(features = []) {
  const featureSet = new Set(features);
  const createdTextures = [];
  const writeTextures = [];
  const viewDescs = [];
  return {
    features: featureSet,
    createdTextures,
    writeTextures,
    viewDescs,
    limits: {
      maxBufferSize: 64 * 1024 * 1024,
      maxStorageBufferBindingSize: 64 * 1024 * 1024,
      maxUniformBufferBindingSize: 65536,
      minStorageBufferOffsetAlignment: 256,
      minUniformBufferOffsetAlignment: 256,
      maxStorageBuffersPerShaderStage: 16,
      maxTextureDimension2D: 8192,
    },
    pushErrorScope() {},
    async popErrorScope() {
      return null;
    },
    createTexture(desc) {
      if (desc.format.startsWith("bc") && !featureSet.has(WEBGPU_FEATURE_TEXTURE_COMPRESSION_BC)) {
        throw new Error(`device lacks texture-compression-bc for ${desc.format}`);
      }
      const tex = {
        desc,
        mips: new Map(),
        createView(vdesc) {
          viewDescs.push({ texFormat: desc.format, vdesc });
          return { tex, vdesc };
        },
        destroy() {},
      };
      createdTextures.push(tex);
      return tex;
    },
    createBuffer({ size }) {
      const data = new Uint8Array(size);
      return {
        size,
        _data: data,
        async mapAsync() {},
        getMappedRange(off = 0, len = size) {
          return data.buffer.slice(off, off + len);
        },
        unmap() {},
        destroy() {},
      };
    },
    createCommandEncoder() {
      const ops = [];
      return {
        copyBufferToTexture(src, dst, size) {
          ops.push(() => {
            const bytes = src.buffer._data.subarray(src.offset);
            dst.texture.mips.set(dst.mipLevel, {
              bytes: new Uint8Array(bytes),
              bpr: src.bytesPerRow,
              rowsPerImage: src.rowsPerImage,
              size,
            });
          });
        },
        copyTextureToBuffer(src, dst, size) {
          ops.push(() => {
            const stored = src.texture.mips.get(src.mipLevel);
            if (!stored) return;
            const rows = dst.rowsPerImage || size.height;
            const copyRowBytes = Math.min(stored.bpr, dst.bytesPerRow);
            for (let z = 0; z < size.depthOrArrayLayers; z++) {
              for (let y = 0; y < rows; y++) {
                const sOff = (z * stored.rowsPerImage + y) * stored.bpr;
                const dOff = dst.offset + (z * rows + y) * dst.bytesPerRow;
                if (sOff + copyRowBytes <= stored.bytes.byteLength) {
                  dst.buffer._data.set(stored.bytes.subarray(sOff, sOff + copyRowBytes), dOff);
                }
              }
            }
          });
        },
        copyTextureToTexture() {},
        finish() {
          return { ops };
        },
      };
    },
    queue: {
      writeBuffer(buf, off, data) {
        buf._data.set(data, off);
      },
      writeTexture(dst, data, layout, size) {
        const copy = new Uint8Array(data.byteLength);
        copy.set(data);
        writeTextures.push({ dst, data: copy, layout, size });
        dst.texture.mips.set(dst.mipLevel, {
          bytes: copy,
          bpr: layout.bytesPerRow,
          rowsPerImage: layout.rowsPerImage,
          size,
        });
      },
      submit(cbs) {
        for (const cb of cbs) {
          for (const op of cb.ops || []) op();
        }
      },
      async onSubmittedWorkDone() {},
    },
  };
}

test("WebGpuMetalBridge negotiates optional texture-compression-bc without failing when absent or forced SW", async () => {
  const shm = new Uint8Array(4096);

  // 1. Adapter WITH texture-compression-bc (default -> hw)
  const reqHistory = [];
  const gpuWithBc = {
    async requestAdapter() {
      return {
        info: { description: "Desktop GPU" },
        features: new Set([WEBGPU_FEATURE_SUBGROUPS, WEBGPU_FEATURE_TEXTURE_COMPRESSION_BC]),
        limits: { minSubgroupSize: 32 },
        async requestDevice(desc) {
          reqHistory.push(desc);
          return makeStatefulMockDevice(desc?.requiredFeatures || []);
        },
      };
    },
  };
  const cap = probeAdapterCapabilities({
    features: new Set([WEBGPU_FEATURE_TEXTURE_COMPRESSION_BC]),
    limits: {},
  });
  assert.equal(cap.hasTextureCompressionBc, true);

  const hwBridge = await WebGpuMetalBridge.create(() => shm, null, null, { gpu: gpuWithBc });
  assert.equal(hwBridge.hasHardwareBc, true);
  assert.equal(hwBridge.bcMode, "hw");
  assert.equal(hwBridge.getCapabilityInfo().bcMode, "hw");
  assert.ok(reqHistory[0].requiredFeatures.includes(WEBGPU_FEATURE_TEXTURE_COMPRESSION_BC));

  // 2. Same adapter with forceSwBc: true -> does NOT request texture-compression-bc!
  reqHistory.length = 0;
  const swForcedBridge = await WebGpuMetalBridge.create(() => shm, null, null, {
    gpu: gpuWithBc,
    forceSwBc: true,
  });
  assert.equal(swForcedBridge.hasHardwareBc, false);
  assert.equal(swForcedBridge.bcMode, "sw-forced");
  assert.equal(
    Boolean(reqHistory[0]?.requiredFeatures?.includes(WEBGPU_FEATURE_TEXTURE_COMPRESSION_BC)),
    false,
  );

  // 3. Mobile / iOS Safari adapter WITHOUT texture-compression-bc -> succeeds cleanly with bcMode="sw"
  const gpuNoBc = {
    async requestAdapter() {
      return {
        info: { description: "Mobile GPU" },
        features: new Set(),
        limits: {},
        async requestDevice(desc) {
          assert.equal(
            Boolean(desc?.requiredFeatures?.includes(WEBGPU_FEATURE_TEXTURE_COMPRESSION_BC)),
            false,
          );
          return makeStatefulMockDevice(desc?.requiredFeatures || []);
        },
      };
    },
  };
  const mobileBridge = await WebGpuMetalBridge.create(() => shm, null, null, { gpu: gpuNoBc });
  assert.equal(mobileBridge.hasHardwareBc, false);
  assert.equal(mobileBridge.bcMode, "sw");
});

test("SW BC texture upload, blit copy, views, forbidden ops, and 4-way KMGP checkpoint/restore", async () => {
  const shm = new Uint8Array(16384);
  const swDev = makeStatefulMockDevice([]); // no hardware BC
  const swBridge = new WebGpuMetalBridge(swDev, "Mobile Mock", () => shm, null, null);

  // Create BC1_RGBA 4x4 texture -> allocates rgba8unorm with viewFormats=["rgba8unorm-srgb"].
  swBridge.createTexture(1n, encodeTexDesc({ pixelFormat: MTL_BC_FMT.BC1_RGBA, width: 4, height: 4 }));
  const texRec = swBridge.graphics.textures.get(1n);
  assert.equal(texRec.format, "rgba8unorm");
  assert.equal(texRec.swBcMtlFormat, MTL_BC_FMT.BC1_RGBA);
  assert.deepEqual(swDev.createdTextures[0].desc.viewFormats, ["rgba8unorm-srgb"]);

  // Upload BC1 4-color red/blue block via textureReplaceRegion.
  const bc1Blk = new Uint8Array([0x00, 0xf8, 0x1f, 0x00, 0xe4, 0xe4, 0xe4, 0xe4]);
  swBridge.textureReplaceRegion(1n, encodeReplacePayload({ width: 4, height: 4, data: bc1Blk }));
  const uploaded = swDev.writeTextures[swDev.writeTextures.length - 1];
  assert.equal(uploaded.data.byteLength, 64);
  assert.deepEqual([...uploaded.data.subarray(0, 4)], [255, 0, 0, 255]);
  assert.deepEqual([...uploaded.data.subarray(8, 12)], [170, 0, 85, 255]);

  // Valid linear <-> sRGB view succeeds; incompatible BC7 or RGBA8 view fails.
  swBridge.createTexture(
    2n,
    encodeTexDesc({
      pixelFormat: MTL_BC_FMT.BC1_RGBA_SRGB,
      parentHandle: 1n,
      flags: KMTL_TEX_DESC_FLAG_VIEW,
    }),
  );
  assert.equal(swBridge.graphics.textures.get(2n).format, "rgba8unorm-srgb");

  assert.throws(
    () =>
      swBridge.createTexture(
        3n,
        encodeTexDesc({
          pixelFormat: MTL_BC_FMT.BC7_RGBA_UNORM,
          parentHandle: 1n,
          flags: KMTL_TEX_DESC_FLAG_VIEW,
        }),
      ),
    (err) => err.kmtlStatus === KMTL_STATUS.ERR_INVAL,
  );
  assert.throws(
    () =>
      swBridge.createTexture(
        4n,
        encodeTexDesc({
          pixelFormat: 70,
          parentHandle: 1n,
          flags: KMTL_TEX_DESC_FLAG_VIEW,
        }),
      ),
    (err) => err.kmtlStatus === KMTL_STATUS.ERR_INVAL,
  );
  // MSAA BC rejected.
  assert.throws(
    () =>
      swBridge.createTexture(
        5n,
        encodeTexDesc({ pixelFormat: MTL_BC_FMT.BC1_RGBA, sampleCount: 4 }),
      ),
    (err) => err.kmtlStatus === KMTL_STATUS.ERR_INVAL,
  );
  // textureGetBytes on SW BC cleanly returns ERR_UNSUPP.
  await assert.rejects(
    () =>
      swBridge.textureGetBytes(1n, {
        x: 0,
        y: 0,
        z: 0,
        width: 4,
        height: 4,
        depth: 1,
        mipmapLevel: 0,
        slice: 0,
        bytesPerRow: 8,
        bytesPerImage: 8,
        dataLen: 8,
      }),
    (err) => err.kmtlStatus === KMTL_STATUS.ERR_UNSUPP,
  );

  // BLIT_COPY_BUFFER_TO_TEXTURE with padded stride on BC1 4x4.
  await swBridge.createBuffer(10n, 0, 256);
  shm.set(bc1Blk, 16);
  swBridge.createTexture(11n, encodeTexDesc({ pixelFormat: MTL_BC_FMT.BC1_RGBA, width: 4, height: 4 }));
  await swBridge.commit([
    { op: KMTL_CMD.BEGIN_BLIT },
    {
      op: KMTL_CMD.BLIT_COPY_BUFFER_TO_TEXTURE,
      bufHandle: 10n,
      bufOffset: 16,
      bytesPerRow: 24,
      bytesPerImage: 24,
      texHandle: 11n,
      slice: 0,
      level: 0,
      ox: 0,
      oy: 0,
      oz: 0,
      w: 4,
      h: 4,
      d: 1,
      options: 0,
    },
    { op: KMTL_CMD.END_ENCODER },
  ]);
  const blitStored = swBridge.graphics.textures.get(11n).gpuTexture.mips.get(0);
  assert.deepEqual([...blitStored.bytes.subarray(0, 4)], [255, 0, 0, 255]);
  assert.deepEqual([...blitStored.bytes.subarray(8, 12)], [170, 0, 85, 255]);

  // Cross-mode KMGP checkpoint/restore tests:
  // A. SW -> SW and SW -> HW restore preserve decoded uncompressed pixels and sRGB views!
  const swCheckpoint = await swBridge.exportCheckpoint();

  const swRestoredDev = makeStatefulMockDevice([]);
  const swRestoredBridge = new WebGpuMetalBridge(swRestoredDev, "SW Restore", () => shm, null, null);
  await swRestoredBridge.importCheckpoint(swCheckpoint);
  assert.equal(swRestoredBridge.graphics.textures.get(1n).format, "rgba8unorm");
  assert.equal(swRestoredBridge.graphics.textures.get(2n).format, "rgba8unorm-srgb");
  assert.deepEqual(
    [...swRestoredBridge.graphics.textures.get(1n).gpuTexture.mips.get(0).bytes.subarray(8, 12)],
    [170, 0, 85, 255],
  );

  const hwFromSwDev = makeStatefulMockDevice([WEBGPU_FEATURE_TEXTURE_COMPRESSION_BC]);
  const hwFromSwBridge = new WebGpuMetalBridge(hwFromSwDev, "HW Restore From SW", () => shm, null, null);
  await hwFromSwBridge.importCheckpoint(swCheckpoint);
  assert.equal(hwFromSwBridge.graphics.textures.get(1n).format, "rgba8unorm");
  assert.equal(hwFromSwBridge.graphics.textures.get(1n).swBcMtlFormat, MTL_BC_FMT.BC1_RGBA);
  assert.equal(hwFromSwBridge.graphics.textures.get(2n).format, "rgba8unorm-srgb");
  assert.deepEqual(
    [...hwFromSwBridge.graphics.textures.get(1n).gpuTexture.mips.get(0).bytes.subarray(8, 12)],
    [170, 0, 85, 255],
  );

  // B. HW -> HW and HW -> SW (desktop checkpoint restored on mobile/forced-SW browser!).
  const hwSrcDev = makeStatefulMockDevice([WEBGPU_FEATURE_TEXTURE_COMPRESSION_BC]);
  const hwSrcBridge = new WebGpuMetalBridge(hwSrcDev, "HW Src", () => shm, null, null);
  hwSrcBridge.createTexture(20n, encodeTexDesc({ pixelFormat: MTL_BC_FMT.BC1_RGBA, width: 4, height: 4 }));
  assert.equal(hwSrcBridge.graphics.textures.get(20n).format, "bc1-rgba-unorm");
  assert.equal(hwSrcBridge.graphics.textures.get(20n).swBcMtlFormat, 0);
  hwSrcBridge.textureReplaceRegion(20n, encodeReplacePayload({ width: 4, height: 4, data: bc1Blk }));
  const hwCheckpoint = await hwSrcBridge.exportCheckpoint();

  // HW -> HW preserves compressed bytes directly.
  const hwDstDev = makeStatefulMockDevice([WEBGPU_FEATURE_TEXTURE_COMPRESSION_BC]);
  const hwDstBridge = new WebGpuMetalBridge(hwDstDev, "HW Dst", () => shm, null, null);
  await hwDstBridge.importCheckpoint(hwCheckpoint);
  assert.equal(hwDstBridge.graphics.textures.get(20n).format, "bc1-rgba-unorm");
  assert.deepEqual(
    [...hwDstBridge.graphics.textures.get(20n).gpuTexture.mips.get(0).bytes],
    [...bc1Blk],
  );

  // HW -> SW automatically decodes compressed BC checkpoint bytes on restore!
  const swFromHwDev = makeStatefulMockDevice([]);
  const swFromHwBridge = new WebGpuMetalBridge(swFromHwDev, "SW Dst From HW", () => shm, null, null);
  await swFromHwBridge.importCheckpoint(hwCheckpoint);
  assert.equal(swFromHwBridge.graphics.textures.get(20n).format, "rgba8unorm");
  assert.equal(swFromHwBridge.graphics.textures.get(20n).swBcMtlFormat, MTL_BC_FMT.BC1_RGBA);
  assert.deepEqual(
    [...swFromHwBridge.graphics.textures.get(20n).gpuTexture.mips.get(0).bytes.subarray(0, 4)],
    [255, 0, 0, 255],
  );
  assert.deepEqual(
    [...swFromHwBridge.graphics.textures.get(20n).gpuTexture.mips.get(0).bytes.subarray(8, 12)],
    [170, 0, 85, 255],
  );
});
