/**
 * Shared Wasm-SIMD128 chunk codec driver for `kido_lz4_simd.wasm`.
 *
 * Used by both `lz4-worker.js` (parallel 4-worker pool) and `Lz4CodecPool`
 * (single-threaded local fallback) to eliminate duplicated scratch management
 * and encode/decode logic.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  KLZ4_CODEC_ZERO,
  MAX_CHUNK_PAGES,
  PAGE_SIZE,
  SnapshotCorruptionError,
} from "./format.js";
import { isZeroSliceJs } from "./lz4-fallback.js";

export const L1_STRIP_PAGES = 16; // 64 KiB strip stays resident in L1D cache
export const L1_STRIP_BYTES = L1_STRIP_PAGES * PAGE_SIZE;

function zeroDirtyPageInPlace(dstSlice) {
  if (!isZeroSliceJs(dstSlice)) {
    dstSlice.fill(0);
  }
}

export class WasmChunkCodecDriver {
  constructor(wasmModule) {
    const inst = new WebAssembly.Instance(wasmModule, {});
    this.exports = inst.exports;
    this.memory = inst.exports.memory;
    this.hasSimd128 = Boolean(
      this.exports.codec_has_simd128 && this.exports.codec_has_simd128() === 1,
    );
    this.allocMaxPages = 0;
    this.stripPtr = 0;
    this.packPtr = 0;
    this.packCap = 0;
    this.outPtr = 0;
    this.outCap = 0;
    this.bitmapPtr = 0;
    this.bitmapCap = 0;
    this.metaPtr = 0;
  }

  ensureScratch(neededPages) {
    const target = Math.max(16, Math.min(MAX_CHUNK_PAGES, neededPages | 0));
    if (
      this.allocMaxPages >= target &&
      this.stripPtr &&
      this.packPtr &&
      this.outPtr &&
      this.bitmapPtr &&
      this.metaPtr
    ) {
      return;
    }
    this.dispose();
    const nextPackCap = target * PAGE_SIZE;
    const nextOutCap = this.exports.codec_max_chunk_out_len(target) >>> 0;
    const nextBmpCap = Math.ceil(target / 8);

    const sPtr = this.exports.codec_alloc(L1_STRIP_BYTES) >>> 0;
    const pPtr = this.exports.codec_alloc(nextPackCap) >>> 0;
    const oPtr = this.exports.codec_alloc(nextOutCap) >>> 0;
    const bPtr = this.exports.codec_alloc(nextBmpCap) >>> 0;
    const mPtr = this.exports.codec_alloc(24) >>> 0;
    if (!sPtr || !pPtr || !oPtr || !bPtr || !mPtr) {
      if (sPtr) this.exports.codec_dealloc(sPtr, L1_STRIP_BYTES);
      if (pPtr) this.exports.codec_dealloc(pPtr, nextPackCap);
      if (oPtr) this.exports.codec_dealloc(oPtr, nextOutCap);
      if (bPtr) this.exports.codec_dealloc(bPtr, nextBmpCap);
      if (mPtr) this.exports.codec_dealloc(mPtr, 24);
      throw new Error("codec_alloc failed inside WasmChunkCodecDriver");
    }

    this.stripPtr = sPtr;
    this.packPtr = pPtr;
    this.packCap = nextPackCap;
    this.outPtr = oPtr;
    this.outCap = nextOutCap;
    this.bitmapPtr = bPtr;
    this.bitmapCap = nextBmpCap;
    this.metaPtr = mPtr;
    this.allocMaxPages = target;
  }

  compressChunk(srcView, pagesInChunk) {
    this.ensureScratch(pagesInChunk);
    const bitmapLen = Math.ceil(pagesInChunk / 8);
    const memU8 = new Uint8Array(this.memory.buffer);
    memU8.fill(0, this.outPtr, this.outPtr + bitmapLen);

    let present = 0;
    for (let p = 0; p < pagesInChunk; p += L1_STRIP_PAGES) {
      const takePages = Math.min(L1_STRIP_PAGES, pagesInChunk - p);
      const stripBytes = takePages * PAGE_SIZE;
      const srcOff = p * PAGE_SIZE;
      memU8.set(srcView.subarray(srcOff, srcOff + stripBytes), this.stripPtr);
      const next =
        this.exports.codec_scan_strip_pack(
          this.stripPtr,
          stripBytes,
          p >>> 0,
          pagesInChunk >>> 0,
          this.outPtr,
          bitmapLen,
          this.packPtr,
          this.packCap,
          present >>> 0,
        ) | 0;
      if (next < 0) {
        throw new Error("codec_scan_strip_pack failed");
      }
      present = next;
    }

    if (present === 0) {
      return {
        codec: KLZ4_CODEC_ZERO,
        presentPages: 0,
        bitmapLen: 0,
        storedLen: 0,
        rawCrc32: 0,
        storedCrc32: 0,
        storedBytes: null,
      };
    }

    const rc =
      this.exports.codec_finalize_packed_chunk(
        pagesInChunk >>> 0,
        present >>> 0,
        this.packPtr,
        present * PAGE_SIZE,
        this.outPtr,
        this.outCap,
        this.metaPtr,
      ) | 0;
    if (rc !== 0) {
      throw new Error(`codec_finalize_packed_chunk failed (${rc})`);
    }

    const meta = new Uint32Array(this.memory.buffer, this.metaPtr, 6);
    const storedLen = meta[3] >>> 0;
    const storedBytes = storedLen > 0 ? new Uint8Array(storedLen) : null;
    if (storedBytes) {
      storedBytes.set(new Uint8Array(this.memory.buffer, this.outPtr, storedLen));
    }
    return {
      codec: meta[0] >>> 0,
      presentPages: meta[1] >>> 0,
      bitmapLen: meta[2] >>> 0,
      storedLen,
      rawCrc32: meta[4] >>> 0,
      storedCrc32: meta[5] >>> 0,
      storedBytes,
    };
  }

  decompressChunk({
    storedBytes,
    pagesInChunk,
    codec,
    presentPages,
    expectedRawCrc32,
    expectedStoredCrc32,
    ramReused,
    dstChunk,
  }) {
    if (codec === KLZ4_CODEC_ZERO) {
      if (
        presentPages !== 0 ||
        (storedBytes && storedBytes.byteLength !== 0) ||
        expectedRawCrc32 !== 0 ||
        expectedStoredCrc32 !== 0
      ) {
        throw new SnapshotCorruptionError("invalid zero-chunk metadata");
      }
      if (ramReused) {
        for (let p = 0; p < pagesInChunk; p++) {
          zeroDirtyPageInPlace(dstChunk.subarray(p * PAGE_SIZE, (p + 1) * PAGE_SIZE));
        }
      }
      return;
    }

    this.ensureScratch(pagesInChunk);
    if (!(storedBytes instanceof Uint8Array) || storedBytes.byteLength > this.outCap) {
      throw new SnapshotCorruptionError("stored chunk exceeds codec scratch capacity");
    }
    new Uint8Array(this.memory.buffer).set(storedBytes, this.outPtr);

    const rc =
      this.exports.codec_decompress_packed_chunk(
        this.outPtr,
        storedBytes.byteLength,
        pagesInChunk >>> 0,
        codec >>> 0,
        presentPages >>> 0,
        expectedRawCrc32 >>> 0,
        expectedStoredCrc32 >>> 0,
        this.bitmapPtr,
        this.bitmapCap,
        this.packPtr,
        this.packCap,
      ) | 0;
    if (rc !== 0) {
      throw new SnapshotCorruptionError(`codec_decompress_packed_chunk failed (${rc})`);
    }

    const bitmapLen = Math.ceil(pagesInChunk / 8);
    const bitmap = new Uint8Array(this.memory.buffer, this.bitmapPtr, bitmapLen);
    const packed = new Uint8Array(this.memory.buffer, this.packPtr, presentPages * PAGE_SIZE);
    let srcIdx = 0;

    if (!ramReused) {
      for (let byteIdx = 0; byteIdx < bitmapLen; byteIdx++) {
        let bits = bitmap[byteIdx];
        while (bits !== 0) {
          const lsb = bits & -bits;
          const bit = 31 - Math.clz32(lsb);
          const p = (byteIdx << 3) + bit;
          dstChunk.set(
            packed.subarray(srcIdx * PAGE_SIZE, (srcIdx + 1) * PAGE_SIZE),
            p * PAGE_SIZE,
          );
          srcIdx++;
          bits ^= lsb;
        }
      }
    } else {
      for (let p = 0; p < pagesInChunk; p++) {
        const off = p * PAGE_SIZE;
        if ((bitmap[p >>> 3] & (1 << (p & 7))) !== 0) {
          dstChunk.set(packed.subarray(srcIdx * PAGE_SIZE, (srcIdx + 1) * PAGE_SIZE), off);
          srcIdx++;
        } else {
          zeroDirtyPageInPlace(dstChunk.subarray(off, off + PAGE_SIZE));
        }
      }
    }
  }

  dispose() {
    if (!this.exports?.codec_dealloc) return;
    if (this.stripPtr) this.exports.codec_dealloc(this.stripPtr, L1_STRIP_BYTES);
    if (this.packPtr && this.packCap) this.exports.codec_dealloc(this.packPtr, this.packCap);
    if (this.outPtr && this.outCap) this.exports.codec_dealloc(this.outPtr, this.outCap);
    if (this.bitmapPtr && this.bitmapCap) {
      this.exports.codec_dealloc(this.bitmapPtr, this.bitmapCap);
    }
    if (this.metaPtr) this.exports.codec_dealloc(this.metaPtr, 24);
    this.stripPtr = 0;
    this.packPtr = 0;
    this.packCap = 0;
    this.outPtr = 0;
    this.outCap = 0;
    this.bitmapPtr = 0;
    this.bitmapCap = 0;
    this.metaPtr = 0;
    this.allocMaxPages = 0;
  }
}
