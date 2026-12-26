/**
 * Zero-dependency Khronos Data Format Specification v1.3 BC1..BC7
 * (S3TC / RGTC / BPTC) 4x4 block texture decoder for `kido-wasm` WebGPU.
 *
 * Provides transparent software texture decoding for all 14 Apple Metal BC
 * pixel formats (`130..135`, `140..143`, `150..153`) when WebGPU adapters
 * lack optional `texture-compression-bc` (e.g. mobile browsers / iOS Safari)
 * or when software fallback is explicitly forced (`?swbc=1`).
 *
 * SPDX-License-Identifier: Apache-2.0
 */

export const MTL_BC_FMT = Object.freeze({
  BC1_RGBA: 130,
  BC1_RGBA_SRGB: 131,
  BC2_RGBA: 132,
  BC2_RGBA_SRGB: 133,
  BC3_RGBA: 134,
  BC3_RGBA_SRGB: 135,
  BC4_R_UNORM: 140,
  BC4_R_SNORM: 141,
  BC5_RG_UNORM: 142,
  BC5_RG_SNORM: 143,
  BC6H_RGB_FLOAT: 150,
  BC6H_RGB_UFLOAT: 151,
  BC7_RGBA_UNORM: 152,
  BC7_RGBA_SRGB: 153,
});

const BC_FORMAT_META = Object.freeze({
  [MTL_BC_FMT.BC1_RGBA]: Object.freeze({
    mtlFormat: 130,
    family: "bc1",
    hwFormat: "bc1-rgba-unorm",
    hwViewSibling: "bc1-rgba-unorm-srgb",
    swMtlFormat: 70,
    swFormat: "rgba8unorm",
    swViewSibling: "rgba8unorm-srgb",
    blockBytes: 8,
    decodedPixelBytes: 4,
    isSrgb: false,
  }),
  [MTL_BC_FMT.BC1_RGBA_SRGB]: Object.freeze({
    mtlFormat: 131,
    family: "bc1",
    hwFormat: "bc1-rgba-unorm-srgb",
    hwViewSibling: "bc1-rgba-unorm",
    swMtlFormat: 71,
    swFormat: "rgba8unorm-srgb",
    swViewSibling: "rgba8unorm",
    blockBytes: 8,
    decodedPixelBytes: 4,
    isSrgb: true,
  }),
  [MTL_BC_FMT.BC2_RGBA]: Object.freeze({
    mtlFormat: 132,
    family: "bc2",
    hwFormat: "bc2-rgba-unorm",
    hwViewSibling: "bc2-rgba-unorm-srgb",
    swMtlFormat: 70,
    swFormat: "rgba8unorm",
    swViewSibling: "rgba8unorm-srgb",
    blockBytes: 16,
    decodedPixelBytes: 4,
    isSrgb: false,
  }),
  [MTL_BC_FMT.BC2_RGBA_SRGB]: Object.freeze({
    mtlFormat: 133,
    family: "bc2",
    hwFormat: "bc2-rgba-unorm-srgb",
    hwViewSibling: "bc2-rgba-unorm",
    swMtlFormat: 71,
    swFormat: "rgba8unorm-srgb",
    swViewSibling: "rgba8unorm",
    blockBytes: 16,
    decodedPixelBytes: 4,
    isSrgb: true,
  }),
  [MTL_BC_FMT.BC3_RGBA]: Object.freeze({
    mtlFormat: 134,
    family: "bc3",
    hwFormat: "bc3-rgba-unorm",
    hwViewSibling: "bc3-rgba-unorm-srgb",
    swMtlFormat: 70,
    swFormat: "rgba8unorm",
    swViewSibling: "rgba8unorm-srgb",
    blockBytes: 16,
    decodedPixelBytes: 4,
    isSrgb: false,
  }),
  [MTL_BC_FMT.BC3_RGBA_SRGB]: Object.freeze({
    mtlFormat: 135,
    family: "bc3",
    hwFormat: "bc3-rgba-unorm-srgb",
    hwViewSibling: "bc3-rgba-unorm",
    swMtlFormat: 71,
    swFormat: "rgba8unorm-srgb",
    swViewSibling: "rgba8unorm",
    blockBytes: 16,
    decodedPixelBytes: 4,
    isSrgb: true,
  }),
  [MTL_BC_FMT.BC4_R_UNORM]: Object.freeze({
    mtlFormat: 140,
    family: "bc4u",
    hwFormat: "bc4-r-unorm",
    hwViewSibling: null,
    swMtlFormat: 10,
    swFormat: "r8unorm",
    swViewSibling: null,
    blockBytes: 8,
    decodedPixelBytes: 1,
    isSrgb: false,
  }),
  [MTL_BC_FMT.BC4_R_SNORM]: Object.freeze({
    mtlFormat: 141,
    family: "bc4s",
    hwFormat: "bc4-r-snorm",
    hwViewSibling: null,
    swMtlFormat: 12,
    swFormat: "r8snorm",
    swViewSibling: null,
    blockBytes: 8,
    decodedPixelBytes: 1,
    isSrgb: false,
  }),
  [MTL_BC_FMT.BC5_RG_UNORM]: Object.freeze({
    mtlFormat: 142,
    family: "bc5u",
    hwFormat: "bc5-rg-unorm",
    hwViewSibling: null,
    swMtlFormat: 30,
    swFormat: "rg8unorm",
    swViewSibling: null,
    blockBytes: 16,
    decodedPixelBytes: 2,
    isSrgb: false,
  }),
  [MTL_BC_FMT.BC5_RG_SNORM]: Object.freeze({
    mtlFormat: 143,
    family: "bc5s",
    hwFormat: "bc5-rg-snorm",
    hwViewSibling: null,
    swMtlFormat: 32,
    swFormat: "rg8snorm",
    swViewSibling: null,
    blockBytes: 16,
    decodedPixelBytes: 2,
    isSrgb: false,
  }),
  [MTL_BC_FMT.BC6H_RGB_FLOAT]: Object.freeze({
    mtlFormat: 150,
    family: "bc6hs",
    hwFormat: "bc6h-rgb-float",
    hwViewSibling: null,
    swMtlFormat: 115,
    swFormat: "rgba16float",
    swViewSibling: null,
    blockBytes: 16,
    decodedPixelBytes: 8,
    isSrgb: false,
  }),
  [MTL_BC_FMT.BC6H_RGB_UFLOAT]: Object.freeze({
    mtlFormat: 151,
    family: "bc6hu",
    hwFormat: "bc6h-rgb-ufloat",
    hwViewSibling: null,
    swMtlFormat: 115,
    swFormat: "rgba16float",
    swViewSibling: null,
    blockBytes: 16,
    decodedPixelBytes: 8,
    isSrgb: false,
  }),
  [MTL_BC_FMT.BC7_RGBA_UNORM]: Object.freeze({
    mtlFormat: 152,
    family: "bc7",
    hwFormat: "bc7-rgba-unorm",
    hwViewSibling: "bc7-rgba-unorm-srgb",
    swMtlFormat: 70,
    swFormat: "rgba8unorm",
    swViewSibling: "rgba8unorm-srgb",
    blockBytes: 16,
    decodedPixelBytes: 4,
    isSrgb: false,
  }),
  [MTL_BC_FMT.BC7_RGBA_SRGB]: Object.freeze({
    mtlFormat: 153,
    family: "bc7",
    hwFormat: "bc7-rgba-unorm-srgb",
    hwViewSibling: "bc7-rgba-unorm",
    swMtlFormat: 71,
    swFormat: "rgba8unorm-srgb",
    swViewSibling: "rgba8unorm",
    blockBytes: 16,
    decodedPixelBytes: 4,
    isSrgb: true,
  }),
});

export function getBcFormatInfo(mtlFormat) {
  return BC_FORMAT_META[mtlFormat] || null;
}

export function isBcMetalFormat(mtlFormat) {
  return Boolean(BC_FORMAT_META[mtlFormat]);
}

export function getBcDecodedMetalFormat(mtlFormat) {
  const info = BC_FORMAT_META[mtlFormat];
  return info ? info.swMtlFormat : 0;
}

export function getBcBlockBytes(mtlFormat) {
  const info = BC_FORMAT_META[mtlFormat];
  return info ? info.blockBytes : 0;
}

export function getBcDecodedPixelBytes(mtlFormat) {
  const info = BC_FORMAT_META[mtlFormat];
  return info ? info.decodedPixelBytes : 0;
}

/**
 * Returns true if `viewMtlFmt` is a valid Metal texture view reinterpretation
 * of `parentMtlFmt` when either format is a BC format.
 */
export function areBcFormatsViewCompatible(parentMtlFmt, viewMtlFmt) {
  const pa = BC_FORMAT_META[parentMtlFmt];
  const pb = BC_FORMAT_META[viewMtlFmt];
  if (!pa || !pb) return false;
  return pa.family === pb.family;
}

// --- Shared BPTC Partition, Anchor, and Interpolation Tables (Khronos Spec Tables 114-119) ---

const K_BPTC_PART2 = new Uint16Array([
  0xcccc, 0x8888, 0xeeee, 0xecc8, 0xc880, 0xfeec, 0xfec8, 0xec80,
  0xc800, 0xffec, 0xfe80, 0xe800, 0xffe8, 0xff00, 0xfff0, 0xf000,
  0xf710, 0x008e, 0x7100, 0x08ce, 0x008c, 0x7310, 0x3100, 0x8cce,
  0x088c, 0x3110, 0x6666, 0x366c, 0x17e8, 0x0ff0, 0x718e, 0x399c,
  0xaaaa, 0xf0f0, 0x5a5a, 0x33cc, 0x3c3c, 0x55aa, 0x9696, 0xa55a,
  0x73ce, 0x13c8, 0x324c, 0x3bdc, 0x6996, 0xc33c, 0x9966, 0x0660,
  0x0272, 0x04e4, 0x4e40, 0x2720, 0xc936, 0x936c, 0x39c6, 0x639c,
  0x9336, 0x9cc6, 0x817e, 0xe718, 0xccf0, 0x0fcc, 0x7744, 0xee22,
]);

const K_BPTC_PART3 = new Uint32Array([
  0xaa685050, 0x6a5a5040, 0x5a5a4200, 0x5450a0a8,
  0xa5a50000, 0xa0a05050, 0x5555a0a0, 0x5a5a5050,
  0xaa550000, 0xaa555500, 0xaaaa5500, 0x90909090,
  0x94949494, 0xa4a4a4a4, 0xa9a59450, 0x2a0a4250,
  0xa5945040, 0x0a425054, 0xa5a5a500, 0x55a0a0a0,
  0xa8a85454, 0x6a6a4040, 0xa4a45000, 0x1a1a0500,
  0x0050a4a4, 0xaaa59090, 0x14696914, 0x69691400,
  0xa08585a0, 0xaa821414, 0x50a4a450, 0x6a5a0200,
  0xa9a58000, 0x5090a0a8, 0xa8a09050, 0x24242424,
  0x00aa5500, 0x24924924, 0x24499224, 0x50a50a50,
  0x500aa550, 0xaaaa4444, 0x66660000, 0xa5a0a5a0,
  0x50a050a0, 0x69286928, 0x44aaaa44, 0x66666600,
  0xaa444444, 0x54a854a8, 0x95809580, 0x96969600,
  0xa85454a8, 0x80959580, 0xaa141414, 0x96960000,
  0xaaaa1414, 0xa05050a0, 0xa0a5a5a0, 0x96000000,
  0x40804080, 0xa9a8a9a8, 0xaaaaaa44, 0x2a4a5254,
]);

const K_BPTC_ANCHOR2 = new Uint8Array([
  15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
  15,  2,  8,  2,  2,  8,  8, 15,  2,  8,  2,  2,  8,  8,  2,  2,
  15, 15,  6,  8,  2,  8, 15, 15,  2,  8,  2,  2,  2, 15, 15,  6,
   6,  2,  6,  8, 15, 15,  2,  2, 15, 15, 15, 15, 15,  2,  2, 15,
]);

const K_BPTC_ANCHOR3_1 = new Uint8Array([
   3,  3, 15, 15,  8,  3, 15, 15,  8,  8,  6,  6,  6,  5,  3,  3,
   3,  3,  8, 15,  3,  3,  6, 10,  5,  8,  8,  6,  8,  5, 15, 15,
   8, 15,  3,  5,  6, 10,  8, 15, 15,  3, 15,  5, 15, 15, 15, 15,
   3, 15,  5,  5,  5,  8,  5, 10,  5, 10,  8, 13, 15, 12,  3,  3,
]);

const K_BPTC_ANCHOR3_2 = new Uint8Array([
  15,  8,  8,  3, 15, 15,  3,  8, 15, 15, 15, 15, 15, 15, 15,  8,
  15,  8, 15,  3, 15,  8, 15,  8,  3, 15,  6, 10, 15, 15, 10,  8,
  15,  3, 15, 10, 10,  8,  9, 10,  6, 15,  8, 15,  3,  6,  6,  8,
  15,  3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,  3, 15, 15,  8,
]);

const K_BPTC_W2 = new Uint8Array([0, 21, 43, 64]);
const K_BPTC_W3 = new Uint8Array([0, 9, 18, 27, 37, 46, 55, 64]);
const K_BPTC_W4 = new Uint8Array([
  0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64,
]);

// BC7 mode descriptors: [ns, pb, rb, isb, cb, ab, epb, spb, ib, ib2]
const K_BC7_MODES = Object.freeze([
  Object.freeze({ ns: 3, pb: 4, rb: 0, isb: 0, cb: 4, ab: 0, epb: 1, spb: 0, ib: 3, ib2: 0 }),
  Object.freeze({ ns: 2, pb: 6, rb: 0, isb: 0, cb: 6, ab: 0, epb: 0, spb: 1, ib: 3, ib2: 0 }),
  Object.freeze({ ns: 3, pb: 6, rb: 0, isb: 0, cb: 5, ab: 0, epb: 0, spb: 0, ib: 2, ib2: 0 }),
  Object.freeze({ ns: 2, pb: 6, rb: 0, isb: 0, cb: 7, ab: 0, epb: 1, spb: 0, ib: 2, ib2: 0 }),
  Object.freeze({ ns: 1, pb: 0, rb: 2, isb: 1, cb: 5, ab: 6, epb: 0, spb: 0, ib: 2, ib2: 3 }),
  Object.freeze({ ns: 1, pb: 0, rb: 2, isb: 0, cb: 7, ab: 8, epb: 0, spb: 0, ib: 2, ib2: 2 }),
  Object.freeze({ ns: 1, pb: 0, rb: 0, isb: 0, cb: 7, ab: 7, epb: 1, spb: 0, ib: 4, ib2: 0 }),
  Object.freeze({ ns: 2, pb: 6, rb: 0, isb: 0, cb: 5, ab: 5, epb: 1, spb: 0, ib: 2, ib2: 0 }),
]);

// Module-level reusable scratch buffers (synchronous single-block use only -> 0 heap allocs per block).
const _pal = new Uint8Array(16);
const _lutU = new Uint8Array(8);
const _lutS = new Int8Array(8);
const _w128 = new Uint32Array(4);
const _bc6R = new Uint32Array(4);
const _bc6G = new Uint32Array(4);
const _bc6B = new Uint32Array(4);
const _bc6Ep = new Int32Array(12); // 4 * 3
const _bc6Db = new Uint32Array(3);
const _bc7Ep = new Uint32Array(24); // 6 * 4
const _bc7Idx1 = new Uint8Array(16);
const _bc7Idx2 = new Uint8Array(16);
const _tmpBlk = new Uint8Array(128);
const _tmpU16 = new Uint16Array(64);

// --- Low-Level 128-Bit Reader & Integer Helpers ---

function loadBits128(src, off, w) {
  w[0] = (src[off] | (src[off + 1] << 8) | (src[off + 2] << 16) | (src[off + 3] << 24)) >>> 0;
  w[1] =
    (src[off + 4] | (src[off + 5] << 8) | (src[off + 6] << 16) | (src[off + 7] << 24)) >>> 0;
  w[2] =
    (src[off + 8] | (src[off + 9] << 8) | (src[off + 10] << 16) | (src[off + 11] << 24)) >>> 0;
  w[3] =
    (src[off + 12] | (src[off + 13] << 8) | (src[off + 14] << 16) | (src[off + 15] << 24)) >>> 0;
}

function getBits(w, pos, count) {
  const wi = pos >>> 5;
  const bo = pos & 31;
  let v = w[wi] >>> bo;
  if (bo + count > 32) {
    v |= w[wi + 1] << (32 - bo);
  }
  return v & ((1 << count) - 1);
}

function getBitsRev(w, pos, count) {
  let v = getBits(w, pos, count);
  let r = 0;
  for (let i = 0; i < count; i++) {
    r = (r << 1) | (v & 1);
    v >>>= 1;
  }
  return r;
}

function signExtend(v, width) {
  const mask = (1 << width) - 1;
  const signBit = 1 << (width - 1);
  const u = v & mask;
  return (u & signBit) !== 0 ? u - (1 << width) : u;
}

// --- BC1 / BC2 / BC3 (S3TC) ---

function bc1DecodeRgbCore(src, srcOff, allow3Color, out, outOff) {
  const c0 = src[srcOff] | (src[srcOff + 1] << 8);
  const c1 = src[srcOff + 2] | (src[srcOff + 3] << 8);
  const idx =
    (src[srcOff + 4] |
      (src[srcOff + 5] << 8) |
      (src[srcOff + 6] << 16) |
      (src[srcOff + 7] << 24)) >>>
    0;

  const r0 = ((c0 >>> 11) & 31);
  const g0 = ((c0 >>> 5) & 63);
  const b0 = c0 & 31;
  const p0r = (r0 << 3) | (r0 >>> 2);
  const p0g = (g0 << 2) | (g0 >>> 4);
  const p0b = (b0 << 3) | (b0 >>> 2);

  const r1 = ((c1 >>> 11) & 31);
  const g1 = ((c1 >>> 5) & 63);
  const b1 = c1 & 31;
  const p1r = (r1 << 3) | (r1 >>> 2);
  const p1g = (g1 << 2) | (g1 >>> 4);
  const p1b = (b1 << 3) | (b1 >>> 2);

  _pal[0] = p0r;
  _pal[1] = p0g;
  _pal[2] = p0b;
  _pal[3] = 255;
  _pal[4] = p1r;
  _pal[5] = p1g;
  _pal[6] = p1b;
  _pal[7] = 255;

  if (!allow3Color || c0 > c1) {
    _pal[8] = ((2 * p0r + p1r + 1) / 3) | 0;
    _pal[9] = ((2 * p0g + p1g + 1) / 3) | 0;
    _pal[10] = ((2 * p0b + p1b + 1) / 3) | 0;
    _pal[11] = 255;
    _pal[12] = ((p0r + 2 * p1r + 1) / 3) | 0;
    _pal[13] = ((p0g + 2 * p1g + 1) / 3) | 0;
    _pal[14] = ((p0b + 2 * p1b + 1) / 3) | 0;
    _pal[15] = 255;
  } else {
    _pal[8] = (p0r + p1r) >>> 1;
    _pal[9] = (p0g + p1g) >>> 1;
    _pal[10] = (p0b + p1b) >>> 1;
    _pal[11] = 255;
    _pal[12] = 0;
    _pal[13] = 0;
    _pal[14] = 0;
    _pal[15] = 0;
  }

  for (let i = 0; i < 16; i++) {
    const pOff = ((idx >>> (i << 1)) & 3) << 2;
    const dOff = outOff + (i << 2);
    out[dOff] = _pal[pOff];
    out[dOff + 1] = _pal[pOff + 1];
    out[dOff + 2] = _pal[pOff + 2];
    out[dOff + 3] = _pal[pOff + 3];
  }
}

export function decodeBc1Block(src, srcOff, outRgba, outOff = 0) {
  bc1DecodeRgbCore(src, srcOff, true, outRgba, outOff);
}

export function decodeBc2Block(src, srcOff, outRgba, outOff = 0) {
  // Color sub-block always uses 4-color interpolation per Khronos Spec Section 18.3.
  bc1DecodeRgbCore(src, srcOff + 8, false, outRgba, outOff);
  for (let b = 0; b < 8; b++) {
    const byte = src[srcOff + b];
    const aLo = byte & 0x0f;
    const aHi = byte >>> 4;
    const base = outOff + (b << 3);
    outRgba[base + 3] = (aLo << 4) | aLo;
    outRgba[base + 7] = (aHi << 4) | aHi;
  }
}

// --- BC4 / BC5 (RGTC) ---

function bc4DecodeUnormStrided(src, srcOff, out, outOff, stride) {
  const e0 = src[srcOff];
  const e1 = src[srcOff + 1];
  const lo24 = src[srcOff + 2] | (src[srcOff + 3] << 8) | (src[srcOff + 4] << 16);
  const hi24 = src[srcOff + 5] | (src[srcOff + 6] << 8) | (src[srcOff + 7] << 16);

  _lutU[0] = e0;
  _lutU[1] = e1;
  if (e0 > e1) {
    _lutU[2] = ((6 * e0 + 1 * e1 + 3) / 7) | 0;
    _lutU[3] = ((5 * e0 + 2 * e1 + 3) / 7) | 0;
    _lutU[4] = ((4 * e0 + 3 * e1 + 3) / 7) | 0;
    _lutU[5] = ((3 * e0 + 4 * e1 + 3) / 7) | 0;
    _lutU[6] = ((2 * e0 + 5 * e1 + 3) / 7) | 0;
    _lutU[7] = ((1 * e0 + 6 * e1 + 3) / 7) | 0;
  } else {
    _lutU[2] = ((4 * e0 + 1 * e1 + 2) / 5) | 0;
    _lutU[3] = ((3 * e0 + 2 * e1 + 2) / 5) | 0;
    _lutU[4] = ((2 * e0 + 3 * e1 + 2) / 5) | 0;
    _lutU[5] = ((1 * e0 + 4 * e1 + 2) / 5) | 0;
    _lutU[6] = 0;
    _lutU[7] = 255;
  }

  let d = outOff;
  for (let i = 0; i < 8; i++) {
    out[d] = _lutU[(lo24 >>> (i * 3)) & 7];
    d += stride;
  }
  for (let i = 0; i < 8; i++) {
    out[d] = _lutU[(hi24 >>> (i * 3)) & 7];
    d += stride;
  }
}

function bcDivRoundSym(num, den) {
  const half = den >> 1;
  let q = num >= 0 ? Math.trunc((num + half) / den) : -Math.trunc((-num + half) / den);
  if (q < -127) q = -127;
  else if (q > 127) q = 127;
  return q;
}

function bc4DecodeSnormStrided(src, srcOff, out, outOff, stride) {
  const raw0 = (src[srcOff] << 24) >> 24;
  const raw1 = (src[srcOff + 1] << 24) >> 24;
  const e0 = raw0 === -128 ? -127 : raw0;
  const e1 = raw1 === -128 ? -127 : raw1;
  const lo24 = src[srcOff + 2] | (src[srcOff + 3] << 8) | (src[srcOff + 4] << 16);
  const hi24 = src[srcOff + 5] | (src[srcOff + 6] << 8) | (src[srcOff + 7] << 16);

  _lutS[0] = e0;
  _lutS[1] = e1;
  if (raw0 > raw1) {
    _lutS[2] = bcDivRoundSym(6 * e0 + 1 * e1, 7);
    _lutS[3] = bcDivRoundSym(5 * e0 + 2 * e1, 7);
    _lutS[4] = bcDivRoundSym(4 * e0 + 3 * e1, 7);
    _lutS[5] = bcDivRoundSym(3 * e0 + 4 * e1, 7);
    _lutS[6] = bcDivRoundSym(2 * e0 + 5 * e1, 7);
    _lutS[7] = bcDivRoundSym(1 * e0 + 6 * e1, 7);
  } else {
    _lutS[2] = bcDivRoundSym(4 * e0 + 1 * e1, 5);
    _lutS[3] = bcDivRoundSym(3 * e0 + 2 * e1, 5);
    _lutS[4] = bcDivRoundSym(2 * e0 + 3 * e1, 5);
    _lutS[5] = bcDivRoundSym(1 * e0 + 4 * e1, 5);
    _lutS[6] = -127;
    _lutS[7] = 127;
  }

  let d = outOff;
  for (let i = 0; i < 8; i++) {
    out[d] = _lutS[(lo24 >>> (i * 3)) & 7];
    d += stride;
  }
  for (let i = 0; i < 8; i++) {
    out[d] = _lutS[(hi24 >>> (i * 3)) & 7];
    d += stride;
  }
}

export function decodeBc3Block(src, srcOff, outRgba, outOff = 0) {
  // Color sub-block always uses 4-color interpolation per Khronos Spec Section 18.4.
  bc1DecodeRgbCore(src, srcOff + 8, false, outRgba, outOff);
  bc4DecodeUnormStrided(src, srcOff, outRgba, outOff + 3, 4);
}

export function decodeBc4BlockUnorm(src, srcOff, outR, outOff = 0) {
  bc4DecodeUnormStrided(src, srcOff, outR, outOff, 1);
}

export function decodeBc4BlockSnorm(src, srcOff, outR, outOff = 0) {
  bc4DecodeSnormStrided(src, srcOff, outR, outOff, 1);
}

export function decodeBc5BlockUnorm(src, srcOff, outRg, outOff = 0) {
  bc4DecodeUnormStrided(src, srcOff, outRg, outOff, 2);
  bc4DecodeUnormStrided(src, srcOff + 8, outRg, outOff + 1, 2);
}

export function decodeBc5BlockSnorm(src, srcOff, outRg, outOff = 0) {
  bc4DecodeSnormStrided(src, srcOff, outRg, outOff, 2);
  bc4DecodeSnormStrided(src, srcOff + 8, outRg, outOff + 1, 2);
}

// --- BC6H (BPTC Float / Half-Float, Khronos Spec Section 20.2) ---

function bc6hUnquantize(x, epb, isSigned) {
  if (!isSigned) {
    if (epb >= 15) return x;
    if (x === 0) return 0;
    if (x === (1 << epb) - 1) return 0xffff;
    return (((x << 15) + 0x4000) >>> (epb - 1));
  }
  if (epb >= 16) return x;
  let neg = false;
  if (x < 0) {
    neg = true;
    x = -x;
  }
  let unq;
  if (x === 0) {
    unq = 0;
  } else if (x >= (1 << (epb - 1)) - 1) {
    unq = 0x7fff;
  } else {
    unq = ((x << 15) + 0x4000) >>> (epb - 1);
  }
  return neg ? -unq : unq;
}

function bc6hFinishUnquantize(comp, isSigned) {
  if (!isSigned) {
    if (comp <= 0) return 0x0000;
    let h = (comp * 31) >>> 6;
    if (h > 0x7bff) h = 0x7bff;
    return h;
  }
  if (comp < 0) {
    let h = ((-comp) * 31) >>> 5;
    // Clamp -0x8000 (-Inf) to finite -65504.0 (0xFBFF) so NaN/Inf never escape.
    if (h > 0x7bff) h = 0x7bff;
    return 0x8000 | h;
  }
  let h = (comp * 31) >>> 5;
  if (h > 0x7bff) h = 0x7bff;
  return h;
}

/**
 * Decode one 16-byte BC6H block into 64 IEEE-754 float16 uint16 values (RGBA16F).
 */
export function decodeBc6hBlock(src, srcOff, isSigned, outRgba16f, outOff = 0) {
  loadBits128(src, srcOff, _w128);
  const m2 = _w128[0] & 3;
  const mode = m2 < 2 ? m2 : _w128[0] & 31;

  _bc6R[0] = 0;
  _bc6R[1] = 0;
  _bc6R[2] = 0;
  _bc6R[3] = 0;
  _bc6G[0] = 0;
  _bc6G[1] = 0;
  _bc6G[2] = 0;
  _bc6G[3] = 0;
  _bc6B[0] = 0;
  _bc6B[1] = 0;
  _bc6B[2] = 0;
  _bc6B[3] = 0;

  let epb = 0;
  _bc6Db[0] = 0;
  _bc6Db[1] = 0;
  _bc6Db[2] = 0;
  let part = 0;
  let twoSubset = true;
  let transformed = true;

  // Exact bit-field extraction per Khronos Data Format Specification v1.3 Tables 122-124.
  switch (mode) {
    case 0: // 2-subset, ep=10, delta=(5,5,5)
      epb = 10;
      _bc6Db[0] = 5;
      _bc6Db[1] = 5;
      _bc6Db[2] = 5;
      _bc6R[0] = getBits(_w128, 5, 10);
      _bc6G[0] = getBits(_w128, 15, 10);
      _bc6B[0] = getBits(_w128, 25, 10);
      _bc6R[1] = getBits(_w128, 35, 5);
      _bc6G[1] = getBits(_w128, 45, 5);
      _bc6B[1] = getBits(_w128, 55, 5);
      _bc6R[2] = getBits(_w128, 65, 5);
      _bc6G[2] = getBits(_w128, 41, 4) | (getBits(_w128, 2, 1) << 4);
      _bc6B[2] = getBits(_w128, 61, 4) | (getBits(_w128, 3, 1) << 4);
      _bc6R[3] = getBits(_w128, 71, 5);
      _bc6G[3] = getBits(_w128, 51, 4) | (getBits(_w128, 40, 1) << 4);
      _bc6B[3] =
        getBits(_w128, 50, 1) |
        (getBits(_w128, 60, 1) << 1) |
        (getBits(_w128, 70, 1) << 2) |
        (getBits(_w128, 76, 1) << 3) |
        (getBits(_w128, 4, 1) << 4);
      part = getBits(_w128, 77, 5);
      break;

    case 1: // 2-subset, ep=7, delta=(6,6,6)
      epb = 7;
      _bc6Db[0] = 6;
      _bc6Db[1] = 6;
      _bc6Db[2] = 6;
      _bc6R[0] = getBits(_w128, 5, 7);
      _bc6G[0] = getBits(_w128, 15, 7);
      _bc6B[0] = getBits(_w128, 25, 7);
      _bc6R[1] = getBits(_w128, 35, 6);
      _bc6G[1] = getBits(_w128, 45, 6);
      _bc6B[1] = getBits(_w128, 55, 6);
      _bc6R[2] = getBits(_w128, 65, 6);
      _bc6G[2] =
        getBits(_w128, 41, 4) | (getBits(_w128, 24, 1) << 4) | (getBits(_w128, 2, 1) << 5);
      _bc6B[2] =
        getBits(_w128, 61, 4) | (getBits(_w128, 14, 1) << 4) | (getBits(_w128, 22, 1) << 5);
      _bc6R[3] = getBits(_w128, 71, 6);
      _bc6G[3] = getBits(_w128, 51, 4) | (getBits(_w128, 3, 2) << 4);
      _bc6B[3] =
        getBits(_w128, 12, 2) |
        (getBits(_w128, 23, 1) << 2) |
        (getBits(_w128, 32, 1) << 3) |
        (getBitsRev(_w128, 33, 2) << 4);
      part = getBits(_w128, 77, 5);
      break;

    case 2: // 2-subset, ep=11, delta=(5,4,4)
      epb = 11;
      _bc6Db[0] = 5;
      _bc6Db[1] = 4;
      _bc6Db[2] = 4;
      _bc6R[0] = getBits(_w128, 5, 10) | (getBits(_w128, 40, 1) << 10);
      _bc6G[0] = getBits(_w128, 15, 10) | (getBits(_w128, 49, 1) << 10);
      _bc6B[0] = getBits(_w128, 25, 10) | (getBits(_w128, 59, 1) << 10);
      _bc6R[1] = getBits(_w128, 35, 5);
      _bc6G[1] = getBits(_w128, 45, 4);
      _bc6B[1] = getBits(_w128, 55, 4);
      _bc6R[2] = getBits(_w128, 65, 5);
      _bc6G[2] = getBits(_w128, 41, 4);
      _bc6B[2] = getBits(_w128, 61, 4);
      _bc6R[3] = getBits(_w128, 71, 5);
      _bc6G[3] = getBits(_w128, 51, 4);
      _bc6B[3] =
        getBits(_w128, 50, 1) |
        (getBits(_w128, 60, 1) << 1) |
        (getBits(_w128, 70, 1) << 2) |
        (getBits(_w128, 76, 1) << 3);
      part = getBits(_w128, 77, 5);
      break;

    case 6: // 2-subset, ep=11, delta=(4,5,4)
      epb = 11;
      _bc6Db[0] = 4;
      _bc6Db[1] = 5;
      _bc6Db[2] = 4;
      _bc6R[0] = getBits(_w128, 5, 10) | (getBits(_w128, 39, 1) << 10);
      _bc6G[0] = getBits(_w128, 15, 10) | (getBits(_w128, 50, 1) << 10);
      _bc6B[0] = getBits(_w128, 25, 10) | (getBits(_w128, 59, 1) << 10);
      _bc6R[1] = getBits(_w128, 35, 4);
      _bc6G[1] = getBits(_w128, 45, 5);
      _bc6B[1] = getBits(_w128, 55, 4);
      _bc6R[2] = getBits(_w128, 65, 4);
      _bc6G[2] = getBits(_w128, 41, 4) | (getBits(_w128, 75, 1) << 4);
      _bc6B[2] = getBits(_w128, 61, 4);
      _bc6R[3] = getBits(_w128, 71, 4);
      _bc6G[3] = getBits(_w128, 51, 4) | (getBits(_w128, 40, 1) << 4);
      _bc6B[3] =
        getBits(_w128, 69, 1) |
        (getBits(_w128, 60, 1) << 1) |
        (getBits(_w128, 70, 1) << 2) |
        (getBits(_w128, 76, 1) << 3);
      part = getBits(_w128, 77, 5);
      break;

    case 10: // 2-subset, ep=11, delta=(4,4,5)
      epb = 11;
      _bc6Db[0] = 4;
      _bc6Db[1] = 4;
      _bc6Db[2] = 5;
      _bc6R[0] = getBits(_w128, 5, 10) | (getBits(_w128, 39, 1) << 10);
      _bc6G[0] = getBits(_w128, 15, 10) | (getBits(_w128, 49, 1) << 10);
      _bc6B[0] = getBits(_w128, 25, 10) | (getBits(_w128, 60, 1) << 10);
      _bc6R[1] = getBits(_w128, 35, 4);
      _bc6G[1] = getBits(_w128, 45, 4);
      _bc6B[1] = getBits(_w128, 55, 5);
      _bc6R[2] = getBits(_w128, 65, 4);
      _bc6G[2] = getBits(_w128, 41, 4);
      _bc6B[2] = getBits(_w128, 61, 4) | (getBits(_w128, 40, 1) << 4);
      _bc6R[3] = getBits(_w128, 71, 4);
      _bc6G[3] = getBits(_w128, 51, 4);
      _bc6B[3] =
        getBits(_w128, 50, 1) | (getBits(_w128, 69, 2) << 1) | (getBitsRev(_w128, 75, 2) << 3);
      part = getBits(_w128, 77, 5);
      break;

    case 14: // 2-subset, ep=9, delta=(5,5,5)
      epb = 9;
      _bc6Db[0] = 5;
      _bc6Db[1] = 5;
      _bc6Db[2] = 5;
      _bc6R[0] = getBits(_w128, 5, 9);
      _bc6G[0] = getBits(_w128, 15, 9);
      _bc6B[0] = getBits(_w128, 25, 9);
      _bc6R[1] = getBits(_w128, 35, 5);
      _bc6G[1] = getBits(_w128, 45, 5);
      _bc6B[1] = getBits(_w128, 55, 5);
      _bc6R[2] = getBits(_w128, 65, 5);
      _bc6G[2] = getBits(_w128, 41, 4) | (getBits(_w128, 24, 1) << 4);
      _bc6B[2] = getBits(_w128, 61, 4) | (getBits(_w128, 14, 1) << 4);
      _bc6R[3] = getBits(_w128, 71, 5);
      _bc6G[3] = getBits(_w128, 51, 4) | (getBits(_w128, 40, 1) << 4);
      _bc6B[3] =
        getBits(_w128, 50, 1) |
        (getBits(_w128, 60, 1) << 1) |
        (getBits(_w128, 70, 1) << 2) |
        (getBits(_w128, 76, 1) << 3) |
        (getBits(_w128, 34, 1) << 4);
      part = getBits(_w128, 77, 5);
      break;

    case 18: // 2-subset, ep=8, delta=(6,5,5)
      epb = 8;
      _bc6Db[0] = 6;
      _bc6Db[1] = 5;
      _bc6Db[2] = 5;
      _bc6R[0] = getBits(_w128, 5, 8);
      _bc6G[0] = getBits(_w128, 15, 8);
      _bc6B[0] = getBits(_w128, 25, 8);
      _bc6R[1] = getBits(_w128, 35, 6);
      _bc6G[1] = getBits(_w128, 45, 5);
      _bc6B[1] = getBits(_w128, 55, 5);
      _bc6R[2] = getBits(_w128, 65, 6);
      _bc6G[2] = getBits(_w128, 41, 4) | (getBits(_w128, 24, 1) << 4);
      _bc6B[2] = getBits(_w128, 61, 4) | (getBits(_w128, 14, 1) << 4);
      _bc6R[3] = getBits(_w128, 71, 6);
      _bc6G[3] = getBits(_w128, 51, 4) | (getBits(_w128, 13, 1) << 4);
      _bc6B[3] =
        getBits(_w128, 50, 1) |
        (getBits(_w128, 60, 1) << 1) |
        (getBits(_w128, 23, 1) << 2) |
        (getBits(_w128, 33, 2) << 3);
      part = getBits(_w128, 77, 5);
      break;

    case 22: // 2-subset, ep=8, delta=(5,6,5)
      epb = 8;
      _bc6Db[0] = 5;
      _bc6Db[1] = 6;
      _bc6Db[2] = 5;
      _bc6R[0] = getBits(_w128, 5, 8);
      _bc6G[0] = getBits(_w128, 15, 8);
      _bc6B[0] = getBits(_w128, 25, 8);
      _bc6R[1] = getBits(_w128, 35, 5);
      _bc6G[1] = getBits(_w128, 45, 6);
      _bc6B[1] = getBits(_w128, 55, 5);
      _bc6R[2] = getBits(_w128, 65, 5);
      _bc6G[2] = getBits(_w128, 41, 4) | (getBitsRev(_w128, 23, 2) << 4);
      _bc6B[2] = getBits(_w128, 61, 4) | (getBits(_w128, 14, 1) << 4);
      _bc6R[3] = getBits(_w128, 71, 5);
      _bc6G[3] =
        getBits(_w128, 51, 4) | (getBits(_w128, 40, 1) << 4) | (getBits(_w128, 33, 1) << 5);
      _bc6B[3] =
        getBits(_w128, 13, 1) |
        (getBits(_w128, 60, 1) << 1) |
        (getBits(_w128, 70, 1) << 2) |
        (getBits(_w128, 76, 1) << 3) |
        (getBits(_w128, 34, 1) << 4);
      part = getBits(_w128, 77, 5);
      break;

    case 26: // 2-subset, ep=8, delta=(5,5,6)
      epb = 8;
      _bc6Db[0] = 5;
      _bc6Db[1] = 5;
      _bc6Db[2] = 6;
      _bc6R[0] = getBits(_w128, 5, 8);
      _bc6G[0] = getBits(_w128, 15, 8);
      _bc6B[0] = getBits(_w128, 25, 8);
      _bc6R[1] = getBits(_w128, 35, 5);
      _bc6G[1] = getBits(_w128, 45, 5);
      _bc6B[1] = getBits(_w128, 55, 6);
      _bc6R[2] = getBits(_w128, 65, 5);
      _bc6G[2] = getBits(_w128, 41, 4) | (getBits(_w128, 24, 1) << 4);
      _bc6B[2] =
        getBits(_w128, 61, 4) | (getBits(_w128, 14, 1) << 4) | (getBits(_w128, 23, 1) << 5);
      _bc6R[3] = getBits(_w128, 71, 5);
      _bc6G[3] = getBits(_w128, 51, 4) | (getBits(_w128, 40, 1) << 4);
      _bc6B[3] =
        getBits(_w128, 50, 1) |
        (getBits(_w128, 13, 1) << 1) |
        (getBits(_w128, 70, 1) << 2) |
        (getBits(_w128, 76, 1) << 3) |
        (getBitsRev(_w128, 33, 2) << 4);
      part = getBits(_w128, 77, 5);
      break;

    case 30: // 2-subset, direct (non-transformed), ep=6
      epb = 6;
      transformed = false;
      _bc6R[0] = getBits(_w128, 5, 6);
      _bc6G[0] = getBits(_w128, 15, 6);
      _bc6B[0] = getBits(_w128, 25, 6);
      _bc6R[1] = getBits(_w128, 35, 6);
      _bc6G[1] = getBits(_w128, 45, 6);
      _bc6B[1] = getBits(_w128, 55, 6);
      _bc6R[2] = getBits(_w128, 65, 6);
      _bc6G[2] =
        getBits(_w128, 41, 4) | (getBits(_w128, 24, 1) << 4) | (getBits(_w128, 21, 1) << 5);
      _bc6B[2] =
        getBits(_w128, 61, 4) | (getBits(_w128, 14, 1) << 4) | (getBits(_w128, 22, 1) << 5);
      _bc6R[3] = getBits(_w128, 71, 6);
      _bc6G[3] =
        getBits(_w128, 51, 4) | (getBits(_w128, 11, 1) << 4) | (getBits(_w128, 31, 1) << 5);
      _bc6B[3] =
        getBits(_w128, 12, 2) |
        (getBits(_w128, 23, 1) << 2) |
        (getBits(_w128, 32, 1) << 3) |
        (getBitsRev(_w128, 33, 2) << 4);
      part = getBits(_w128, 77, 5);
      break;

    case 3: // 1-subset, direct (non-transformed), ep=10
      epb = 10;
      twoSubset = false;
      transformed = false;
      _bc6R[0] = getBits(_w128, 5, 10);
      _bc6G[0] = getBits(_w128, 15, 10);
      _bc6B[0] = getBits(_w128, 25, 10);
      _bc6R[1] = getBits(_w128, 35, 10);
      _bc6G[1] = getBits(_w128, 45, 10);
      _bc6B[1] = getBits(_w128, 55, 10);
      break;

    case 7: // 1-subset, ep=11, delta=(9,9,9)
      epb = 11;
      _bc6Db[0] = 9;
      _bc6Db[1] = 9;
      _bc6Db[2] = 9;
      twoSubset = false;
      _bc6R[0] = getBits(_w128, 5, 10) | (getBits(_w128, 44, 1) << 10);
      _bc6G[0] = getBits(_w128, 15, 10) | (getBits(_w128, 54, 1) << 10);
      _bc6B[0] = getBits(_w128, 25, 10) | (getBits(_w128, 64, 1) << 10);
      _bc6R[1] = getBits(_w128, 35, 9);
      _bc6G[1] = getBits(_w128, 45, 9);
      _bc6B[1] = getBits(_w128, 55, 9);
      break;

    case 11: // 1-subset, ep=12, delta=(8,8,8)
      epb = 12;
      _bc6Db[0] = 8;
      _bc6Db[1] = 8;
      _bc6Db[2] = 8;
      twoSubset = false;
      _bc6R[0] = getBits(_w128, 5, 10) | (getBitsRev(_w128, 43, 2) << 10);
      _bc6G[0] = getBits(_w128, 15, 10) | (getBitsRev(_w128, 53, 2) << 10);
      _bc6B[0] = getBits(_w128, 25, 10) | (getBitsRev(_w128, 63, 2) << 10);
      _bc6R[1] = getBits(_w128, 35, 8);
      _bc6G[1] = getBits(_w128, 45, 8);
      _bc6B[1] = getBits(_w128, 55, 8);
      break;

    case 15: // 1-subset, ep=16, delta=(4,4,4)
      epb = 16;
      _bc6Db[0] = 4;
      _bc6Db[1] = 4;
      _bc6Db[2] = 4;
      twoSubset = false;
      _bc6R[0] = getBits(_w128, 5, 10) | (getBitsRev(_w128, 39, 6) << 10);
      _bc6G[0] = getBits(_w128, 15, 10) | (getBitsRev(_w128, 49, 6) << 10);
      _bc6B[0] = getBits(_w128, 25, 10) | (getBitsRev(_w128, 59, 6) << 10);
      _bc6R[1] = getBits(_w128, 35, 4);
      _bc6G[1] = getBits(_w128, 45, 4);
      _bc6B[1] = getBits(_w128, 55, 4);
      break;

    default:
      // Reserved modes (19, 23, 27, 31): output (0.0, 0.0, 0.0, 1.0) per Khronos spec.
      for (let i = 0; i < 16; i++) {
        const o = outOff + (i << 2);
        outRgba16f[o] = 0x0000;
        outRgba16f[o + 1] = 0x0000;
        outRgba16f[o + 2] = 0x0000;
        outRgba16f[o + 3] = 0x3c00;
      }
      return;
  }

  const numEp = twoSubset ? 4 : 2;
  const epMask = (1 << epb) - 1;

  for (let e = 0; e < numEp; e++) {
    const base = e * 3;
    _bc6Ep[base] = _bc6R[e];
    _bc6Ep[base + 1] = _bc6G[e];
    _bc6Ep[base + 2] = _bc6B[e];
  }

  if (isSigned) {
    for (let c = 0; c < 3; c++) {
      _bc6Ep[c] = signExtend(_bc6Ep[c], epb);
      const w = transformed ? _bc6Db[c] : epb;
      for (let e = 1; e < numEp; e++) {
        _bc6Ep[e * 3 + c] = signExtend(_bc6Ep[e * 3 + c], w);
      }
    }
  } else if (transformed) {
    for (let c = 0; c < 3; c++) {
      const w = _bc6Db[c];
      for (let e = 1; e < numEp; e++) {
        _bc6Ep[e * 3 + c] = signExtend(_bc6Ep[e * 3 + c], w);
      }
    }
  }

  if (transformed) {
    for (let c = 0; c < 3; c++) {
      const base0 = _bc6Ep[c];
      for (let e = 1; e < numEp; e++) {
        const sum = (base0 + _bc6Ep[e * 3 + c]) & epMask;
        _bc6Ep[e * 3 + c] = isSigned ? signExtend(sum, epb) : sum;
      }
    }
  }

  for (let e = 0; e < numEp; e++) {
    const base = e * 3;
    _bc6Ep[base] = bc6hUnquantize(_bc6Ep[base], epb, isSigned);
    _bc6Ep[base + 1] = bc6hUnquantize(_bc6Ep[base + 1], epb, isSigned);
    _bc6Ep[base + 2] = bc6hUnquantize(_bc6Ep[base + 2], epb, isSigned);
  }

  let pos = twoSubset ? 82 : 65;
  const anchor1 = twoSubset ? K_BPTC_ANCHOR2[part] : 0;
  const pmask = twoSubset ? K_BPTC_PART2[part] : 0;

  for (let i = 0; i < 16; i++) {
    const subset = twoSubset ? (pmask >>> i) & 1 : 0;
    const isAnchor = i === 0 || (twoSubset && i === anchor1);
    const ibits = twoSubset ? (isAnchor ? 2 : 3) : isAnchor ? 3 : 4;
    const idx = getBits(_w128, pos, ibits);
    pos += ibits;
    const w = twoSubset ? K_BPTC_W3[idx] : K_BPTC_W4[idx];
    const w0 = 64 - w;
    const e0Base = subset * 6;
    const e1Base = e0Base + 3;
    const o = outOff + (i << 2);

    const v0 = (w0 * _bc6Ep[e0Base] + w * _bc6Ep[e1Base] + 32) >> 6;
    const v1 = (w0 * _bc6Ep[e0Base + 1] + w * _bc6Ep[e1Base + 1] + 32) >> 6;
    const v2 = (w0 * _bc6Ep[e0Base + 2] + w * _bc6Ep[e1Base + 2] + 32) >> 6;

    outRgba16f[o] = bc6hFinishUnquantize(v0, isSigned);
    outRgba16f[o + 1] = bc6hFinishUnquantize(v1, isSigned);
    outRgba16f[o + 2] = bc6hFinishUnquantize(v2, isSigned);
    outRgba16f[o + 3] = 0x3c00; // Alpha = 1.0 in FP16
  }
}

function decodeBc6hBlockBytes(src, srcOff, isSigned, outBytes, outOff) {
  decodeBc6hBlock(src, srcOff, isSigned, _tmpU16, 0);
  for (let i = 0; i < 64; i++) {
    const h = _tmpU16[i];
    const bOff = outOff + (i << 1);
    outBytes[bOff] = h & 0xff;
    outBytes[bOff + 1] = h >>> 8;
  }
}

// --- BC7 (BPTC UNORM / sRGB, Khronos Spec Section 20.1) ---

function bc7ExpandBits(v, bits) {
  return ((v << (8 - bits)) | (v >>> (2 * bits - 8))) & 0xff;
}

function bc7Weight(bits, idx) {
  if (bits === 2) return K_BPTC_W2[idx];
  if (bits === 3) return K_BPTC_W3[idx];
  return K_BPTC_W4[idx];
}

export function decodeBc7Block(src, srcOff, outRgba, outOff = 0) {
  const b0 = src[srcOff];
  if (b0 === 0) {
    // Reserved mode: all texels return (0, 0, 0, 0) per Khronos spec.
    outRgba.fill(0, outOff, outOff + 64);
    return;
  }

  let mode = 0;
  while (((b0 >>> mode) & 1) === 0) mode++;

  const mi = K_BC7_MODES[mode];
  loadBits128(src, srcOff, _w128);
  let pos = mode + 1;

  const part = mi.pb ? getBits(_w128, pos, mi.pb) : 0;
  pos += mi.pb;
  const rot = mi.rb ? getBits(_w128, pos, mi.rb) : 0;
  pos += mi.rb;
  const isel = mi.isb ? getBits(_w128, pos, mi.isb) : 0;
  pos += mi.isb;

  const numEp = mi.ns << 1;
  const cb = mi.cb;
  const ab = mi.ab;

  for (let e = 0; e < numEp; e++) {
    _bc7Ep[e << 2] = getBits(_w128, pos, cb);
    pos += cb;
  }
  for (let e = 0; e < numEp; e++) {
    _bc7Ep[(e << 2) + 1] = getBits(_w128, pos, cb);
    pos += cb;
  }
  for (let e = 0; e < numEp; e++) {
    _bc7Ep[(e << 2) + 2] = getBits(_w128, pos, cb);
    pos += cb;
  }
  if (ab > 0) {
    for (let e = 0; e < numEp; e++) {
      _bc7Ep[(e << 2) + 3] = getBits(_w128, pos, ab);
      pos += ab;
    }
  } else {
    for (let e = 0; e < numEp; e++) {
      _bc7Ep[(e << 2) + 3] = 255;
    }
  }

  let cbEff = cb;
  let abEff = ab;
  if (mi.epb > 0) {
    cbEff++;
    if (ab > 0) abEff++;
    for (let e = 0; e < numEp; e++) {
      const pbit = getBits(_w128, pos, 1);
      pos += 1;
      const base = e << 2;
      _bc7Ep[base] = (_bc7Ep[base] << 1) | pbit;
      _bc7Ep[base + 1] = (_bc7Ep[base + 1] << 1) | pbit;
      _bc7Ep[base + 2] = (_bc7Ep[base + 2] << 1) | pbit;
      if (ab > 0) {
        _bc7Ep[base + 3] = (_bc7Ep[base + 3] << 1) | pbit;
      }
    }
  } else if (mi.spb > 0) {
    cbEff++;
    for (let s = 0; s < mi.ns; s++) {
      const pbit = getBits(_w128, pos, 1);
      pos += 1;
      for (let k = 0; k < 2; k++) {
        const base = (s * 2 + k) << 2;
        _bc7Ep[base] = (_bc7Ep[base] << 1) | pbit;
        _bc7Ep[base + 1] = (_bc7Ep[base + 1] << 1) | pbit;
        _bc7Ep[base + 2] = (_bc7Ep[base + 2] << 1) | pbit;
      }
    }
  }

  for (let e = 0; e < numEp; e++) {
    const base = e << 2;
    _bc7Ep[base] = bc7ExpandBits(_bc7Ep[base], cbEff);
    _bc7Ep[base + 1] = bc7ExpandBits(_bc7Ep[base + 1], cbEff);
    _bc7Ep[base + 2] = bc7ExpandBits(_bc7Ep[base + 2], cbEff);
    if (ab > 0) {
      _bc7Ep[base + 3] = bc7ExpandBits(_bc7Ep[base + 3], abEff);
    }
  }

  const anchor1 =
    mi.ns === 2 ? K_BPTC_ANCHOR2[part] : mi.ns === 3 ? K_BPTC_ANCHOR3_1[part] : 0;
  const anchor2 = mi.ns === 3 ? K_BPTC_ANCHOR3_2[part] : 0;

  for (let i = 0; i < 16; i++) {
    const isAnchor = i === 0 || (mi.ns >= 2 && i === anchor1) || (mi.ns === 3 && i === anchor2);
    const bits = isAnchor ? mi.ib - 1 : mi.ib;
    _bc7Idx1[i] = getBits(_w128, pos, bits);
    pos += bits;
  }
  if (mi.ib2 > 0) {
    for (let i = 0; i < 16; i++) {
      const bits = i === 0 ? mi.ib2 - 1 : mi.ib2;
      _bc7Idx2[i] = getBits(_w128, pos, bits);
      pos += bits;
    }
  }

  const p2Mask = mi.ns === 2 ? K_BPTC_PART2[part] : 0;
  const p3Mask = mi.ns === 3 ? K_BPTC_PART3[part] : 0;

  for (let i = 0; i < 16; i++) {
    let subset = 0;
    if (mi.ns === 2) {
      subset = (p2Mask >>> i) & 1;
    } else if (mi.ns === 3) {
      subset = (p3Mask >>> (i << 1)) & 3;
    }
    const e0Base = subset << 3;
    const e1Base = e0Base + 4;

    let wc;
    let wa;
    if (mi.ib2 === 0) {
      wc = bc7Weight(mi.ib, _bc7Idx1[i]);
      wa = wc;
    } else if (isel === 0) {
      wc = bc7Weight(mi.ib, _bc7Idx1[i]);
      wa = bc7Weight(mi.ib2, _bc7Idx2[i]);
    } else {
      wc = bc7Weight(mi.ib2, _bc7Idx2[i]);
      wa = bc7Weight(mi.ib, _bc7Idx1[i]);
    }

    const wc0 = 64 - wc;
    let r = (wc0 * _bc7Ep[e0Base] + wc * _bc7Ep[e1Base] + 32) >>> 6;
    let g = (wc0 * _bc7Ep[e0Base + 1] + wc * _bc7Ep[e1Base + 1] + 32) >>> 6;
    let b = (wc0 * _bc7Ep[e0Base + 2] + wc * _bc7Ep[e1Base + 2] + 32) >>> 6;
    let a =
      ab > 0 ? ((64 - wa) * _bc7Ep[e0Base + 3] + wa * _bc7Ep[e1Base + 3] + 32) >>> 6 : 255;

    if (rot === 1) {
      const t = a;
      a = r;
      r = t;
    } else if (rot === 2) {
      const t = a;
      a = g;
      g = t;
    } else if (rot === 3) {
      const t = a;
      a = b;
      b = t;
    }

    const o = outOff + (i << 2);
    outRgba[o] = r;
    outRgba[o + 1] = g;
    outRgba[o + 2] = b;
    outRgba[o + 3] = a;
  }
}

// --- Bounded 2D / 3D Region Decoder ---

function decodeOneBlockBytes(bcMtlFormat, src, srcOff, outBytes) {
  switch (bcMtlFormat) {
    case MTL_BC_FMT.BC1_RGBA:
    case MTL_BC_FMT.BC1_RGBA_SRGB:
      decodeBc1Block(src, srcOff, outBytes, 0);
      break;
    case MTL_BC_FMT.BC2_RGBA:
    case MTL_BC_FMT.BC2_RGBA_SRGB:
      decodeBc2Block(src, srcOff, outBytes, 0);
      break;
    case MTL_BC_FMT.BC3_RGBA:
    case MTL_BC_FMT.BC3_RGBA_SRGB:
      decodeBc3Block(src, srcOff, outBytes, 0);
      break;
    case MTL_BC_FMT.BC4_R_UNORM:
      decodeBc4BlockUnorm(src, srcOff, outBytes, 0);
      break;
    case MTL_BC_FMT.BC4_R_SNORM:
      bc4DecodeSnormStrided(src, srcOff, outBytes, 0, 1);
      break;
    case MTL_BC_FMT.BC5_RG_UNORM:
      decodeBc5BlockUnorm(src, srcOff, outBytes, 0);
      break;
    case MTL_BC_FMT.BC5_RG_SNORM:
      bc4DecodeSnormStrided(src, srcOff, outBytes, 0, 2);
      bc4DecodeSnormStrided(src, srcOff + 8, outBytes, 1, 2);
      break;
    case MTL_BC_FMT.BC6H_RGB_FLOAT:
      decodeBc6hBlockBytes(src, srcOff, true, outBytes, 0);
      break;
    case MTL_BC_FMT.BC6H_RGB_UFLOAT:
      decodeBc6hBlockBytes(src, srcOff, false, outBytes, 0);
      break;
    case MTL_BC_FMT.BC7_RGBA_UNORM:
    case MTL_BC_FMT.BC7_RGBA_SRGB:
      decodeBc7Block(src, srcOff, outBytes, 0);
      break;
    default:
      outBytes.fill(0);
      break;
  }
}

function isNonNegSafeInt(v) {
  return typeof v === "number" && Number.isSafeInteger(v) && v >= 0;
}

function isPosUint32(v) {
  return typeof v === "number" && Number.isSafeInteger(v) && v > 0 && v <= 0xffffffff;
}

/**
 * Decode a 2D or 3D BC1..BC7 compressed region into uncompressed texels with
 * strict BigInt overflow checking, arbitrary row/slice strides, and partial
 * edge-block cropping for non-multiple-of-4 mip dimensions (`1x1`, `2x2`, `3x5`, `5x3`).
 *
 * Returns `true` on success, `false` if any dimension, stride, or buffer bound is invalid.
 */
export function decodeBcRegion(
  bcMtlFormat,
  src,
  srcOffset,
  srcBytesPerRow,
  srcBytesPerImage,
  dst,
  dstOffset,
  dstBytesPerRow,
  dstBytesPerImage,
  width,
  height,
  depth = 1,
) {
  const info = BC_FORMAT_META[bcMtlFormat];
  if (!info || !(src instanceof Uint8Array) || !(dst instanceof Uint8Array)) {
    return false;
  }
  if (!isPosUint32(width) || !isPosUint32(height) || !isPosUint32(depth)) {
    return false;
  }
  if (
    !isNonNegSafeInt(srcOffset) ||
    !isNonNegSafeInt(srcBytesPerRow) ||
    !isNonNegSafeInt(srcBytesPerImage) ||
    !isNonNegSafeInt(dstOffset) ||
    !isNonNegSafeInt(dstBytesPerRow) ||
    !isNonNegSafeInt(dstBytesPerImage)
  ) {
    return false;
  }
  if (srcOffset > src.byteLength || dstOffset > dst.byteLength) {
    return false;
  }

  const blkBytes = info.blockBytes;
  const pxBytes = info.decodedPixelBytes;
  const blocksWBig = (BigInt(width) + 3n) / 4n;
  const blocksHBig = (BigInt(height) + 3n) / 4n;

  // Overflow-checked source stride and total byte bounds.
  const minSrcRowBig = blocksWBig * BigInt(blkBytes);
  const effSrcBprBig = srcBytesPerRow > 0 ? BigInt(srcBytesPerRow) : minSrcRowBig;
  if (effSrcBprBig < minSrcRowBig) return false;
  const srcImgNeedBig =
    blocksHBig > 1n ? minSrcRowBig + (blocksHBig - 1n) * effSrcBprBig : minSrcRowBig;
  const minSrcImgBig = blocksHBig * effSrcBprBig;
  const effSrcBpiBig = srcBytesPerImage > 0 ? BigInt(srcBytesPerImage) : minSrcImgBig;
  let srcTotalBig = srcImgNeedBig;
  if (depth > 1) {
    if (effSrcBpiBig < srcImgNeedBig) return false;
    srcTotalBig += BigInt(depth - 1) * effSrcBpiBig;
  }
  if (BigInt(srcOffset) + srcTotalBig > BigInt(src.byteLength)) {
    return false;
  }

  // Overflow-checked destination stride and total byte bounds.
  const minDstRowBig = BigInt(width) * BigInt(pxBytes);
  const effDstBprBig = dstBytesPerRow > 0 ? BigInt(dstBytesPerRow) : minDstRowBig;
  if (effDstBprBig < minDstRowBig) return false;
  const dstImgNeedBig =
    height > 1 ? minDstRowBig + BigInt(height - 1) * effDstBprBig : minDstRowBig;
  const minDstImgBig = BigInt(height) * effDstBprBig;
  const effDstBpiBig = dstBytesPerImage > 0 ? BigInt(dstBytesPerImage) : minDstImgBig;
  let dstTotalBig = dstImgNeedBig;
  if (depth > 1) {
    if (effDstBpiBig < dstImgNeedBig) return false;
    dstTotalBig += BigInt(depth - 1) * effDstBpiBig;
  }
  if (BigInt(dstOffset) + dstTotalBig > BigInt(dst.byteLength)) {
    return false;
  }

  const blocksW = Number(blocksWBig);
  const blocksH = Number(blocksHBig);
  const effSrcBpr = Number(effSrcBprBig);
  const effSrcBpi = Number(effSrcBpiBig);
  const effDstBpr = Number(effDstBprBig);
  const effDstBpi = Number(effDstBpiBig);
  const blkRowBytes = pxBytes << 2;

  for (let z = 0; z < depth; z++) {
    const srcSliceOff = srcOffset + z * effSrcBpi;
    const dstSliceOff = dstOffset + z * effDstBpi;
    for (let by = 0; by < blocksH; by++) {
      const srcRowOff = srcSliceOff + by * effSrcBpr;
      const pyBase = by << 2;
      const remH = height - pyBase;
      const copyH = remH < 4 ? remH : 4;
      for (let bx = 0; bx < blocksW; bx++) {
        const blkOff = srcRowOff + bx * blkBytes;
        const pxBase = bx << 2;
        const remW = width - pxBase;
        const copyW = remW < 4 ? remW : 4;

        decodeOneBlockBytes(bcMtlFormat, src, blkOff, _tmpBlk);

        const copyBytes = copyW * pxBytes;
        const dstXOff = pxBase * pxBytes;
        for (let ry = 0; ry < copyH; ry++) {
          const dOff = dstSliceOff + (pyBase + ry) * effDstBpr + dstXOff;
          const sOff = ry * blkRowBytes;
          for (let k = 0; k < copyBytes; k++) {
            dst[dOff + k] = _tmpBlk[sOff + k];
          }
        }
      }
    }
  }
  return true;
}
