/**
 * Pure-JavaScript fallback for zero-page scanning and raw LZ4 block codec.
 *
 * Used automatically when WebAssembly SIMD128 or Web Workers are unavailable
 * and in cross-verification tests against `kido_lz4_simd.wasm`.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  KLZ4_CODEC_LZ4,
  KLZ4_CODEC_RAW,
  KLZ4_CODEC_ZERO,
  MAX_CHUNK_PAGES,
  PAGE_SIZE,
  SnapshotCorruptionError,
  crc32Bytes,
  lz4MaxBlockSize,
} from "./format.js";

const HASH_LOG = 12;
const HASH_SIZE = 1 << HASH_LOG;
const HASH_SHIFT = 32 - HASH_LOG;
const HASH_MULT = 2654435761;
const MIN_MATCH = 4;
const MF_LIMIT = 12;
const LAST_LITERALS = 5;
const MAX_DISTANCE = 65535;

/**
 * Return `true` if every byte in `u8` is zero.
 */
export function isZeroSliceJs(u8) {
  const len = u8.byteLength;
  let i = 0;
  // Use 32-bit aligned fast loop when possible.
  const alignOff = u8.byteOffset & 3;
  if (alignOff !== 0) {
    const head = Math.min(len, 4 - alignOff);
    for (; i < head; i++) {
      if (u8[i] !== 0) return false;
    }
  }
  const u32Count = (len - i) >>> 2;
  if (u32Count > 0) {
    const u32 = new Uint32Array(u8.buffer, u8.byteOffset + i, u32Count);
    for (let j = 0; j < u32Count; j++) {
      if (u32[j] !== 0) return false;
    }
    i += u32Count * 4;
  }
  for (; i < len; i++) {
    if (u8[i] !== 0) return false;
  }
  return true;
}

/**
 * Compress a raw byte slice using standard LZ4 block format (compatible with `lz4_flex::block`).
 */
export function lz4CompressBlockJs(src) {
  const srcLen = src.byteLength;
  if (srcLen === 0) return new Uint8Array([0x00]);
  const maxOut = lz4MaxBlockSize(srcLen);
  const dst = new Uint8Array(maxOut);

  const hashTable = new Int32Array(HASH_SIZE);
  hashTable.fill(-1);

  let sIdx = 0;
  let anchor = 0;
  let dIdx = 0;
  const mfLimit = srcLen - MF_LIMIT;
  const matchLimit = srcLen - LAST_LITERALS;

  const emitLiterals = (litStart, litLen, matchCode) => {
    const tokenPos = dIdx++;
    let tok = litLen >= 15 ? 0xf0 : (litLen << 4);
    tok |= matchCode & 0x0f;
    dst[tokenPos] = tok;
    if (litLen >= 15) {
      let rem = litLen - 15;
      while (rem >= 255) {
        dst[dIdx++] = 255;
        rem -= 255;
      }
      dst[dIdx++] = rem;
    }
    if (litLen > 0) {
      dst.set(src.subarray(litStart, litStart + litLen), dIdx);
      dIdx += litLen;
    }
  };

  if (srcLen >= MF_LIMIT) {
    while (sIdx <= mfLimit) {
      const seq =
        (src[sIdx] | (src[sIdx + 1] << 8) | (src[sIdx + 2] << 16) | (src[sIdx + 3] << 24)) >>> 0;
      const h = Math.imul(seq, HASH_MULT) >>> HASH_SHIFT;
      const ref = hashTable[h];
      hashTable[h] = sIdx;

      if (
        ref >= 0 &&
        sIdx - ref <= MAX_DISTANCE &&
        src[ref] === src[sIdx] &&
        src[ref + 1] === src[sIdx + 1] &&
        src[ref + 2] === src[sIdx + 2] &&
        src[ref + 3] === src[sIdx + 3]
      ) {
        let mLen = MIN_MATCH;
        while (sIdx + mLen < matchLimit && src[ref + mLen] === src[sIdx + mLen]) {
          mLen++;
        }
        const litLen = sIdx - anchor;
        const mlExtra = mLen - MIN_MATCH;
        emitLiterals(anchor, litLen, mlExtra >= 15 ? 15 : mlExtra);

        const offset = sIdx - ref;
        dst[dIdx++] = offset & 0xff;
        dst[dIdx++] = (offset >>> 8) & 0xff;

        if (mlExtra >= 15) {
          let rem = mlExtra - 15;
          while (rem >= 255) {
            dst[dIdx++] = 255;
            rem -= 255;
          }
          dst[dIdx++] = rem;
        }

        sIdx += mLen;
        anchor = sIdx;
        if (sIdx > mfLimit) break;
        const pIdx = sIdx - 2;
        const pSeq =
          (src[pIdx] | (src[pIdx + 1] << 8) | (src[pIdx + 2] << 16) | (src[pIdx + 3] << 24)) >>> 0;
        hashTable[Math.imul(pSeq, HASH_MULT) >>> HASH_SHIFT] = pIdx;
      } else {
        sIdx++;
      }
    }
  }

  // Final literal run.
  emitLiterals(anchor, srcLen - anchor, 0);
  return dst.subarray(0, dIdx);
}

/**
 * Strictly bounded raw LZ4 block decompressor (fail-closed on truncation, OOB offset, or overflow).
 */
export function lz4DecompressBlockJs(src, expectedLen) {
  if (!Number.isSafeInteger(expectedLen) || expectedLen < 0) {
    throw new Error("invalid expected LZ4 output length");
  }
  const dst = new Uint8Array(expectedLen);
  const srcLen = src.byteLength;
  let sIdx = 0;
  let dIdx = 0;

  while (sIdx < srcLen) {
    const token = src[sIdx++];
    let litLen = token >>> 4;
    if (litLen === 15) {
      let extra = 255;
      while (extra === 255) {
        if (sIdx >= srcLen) throw new Error("truncated LZ4 literal length");
        extra = src[sIdx++];
        litLen += extra;
        if (dIdx + litLen > expectedLen) throw new Error("LZ4 literal length overflow");
      }
    }
    if (sIdx + litLen > srcLen) {
      throw new Error("truncated LZ4 literal payload");
    }
    if (dIdx + litLen > expectedLen) {
      throw new Error("LZ4 literal write exceeds output buffer");
    }
    if (litLen > 0) {
      dst.set(src.subarray(sIdx, sIdx + litLen), dIdx);
      sIdx += litLen;
      dIdx += litLen;
    }
    if (sIdx >= srcLen) {
      break;
    }
    if (sIdx + 2 > srcLen) {
      throw new Error("truncated LZ4 match offset");
    }
    const offset = src[sIdx] | (src[sIdx + 1] << 8);
    sIdx += 2;
    if (offset === 0 || offset > dIdx) {
      throw new Error(`invalid LZ4 match offset ${offset} at output ${dIdx}`);
    }
    let matchLen = (token & 0x0f) + MIN_MATCH;
    if ((token & 0x0f) === 15) {
      let extra = 255;
      while (extra === 255) {
        if (sIdx >= srcLen) throw new Error("truncated LZ4 match length");
        extra = src[sIdx++];
        matchLen += extra;
        if (dIdx + matchLen > expectedLen) throw new Error("LZ4 match length overflow");
      }
    }
    if (dIdx + matchLen > expectedLen) {
      throw new Error("LZ4 match write exceeds output buffer");
    }
    let ref = dIdx - offset;
    for (let i = 0; i < matchLen; i++) {
      dst[dIdx++] = dst[ref++];
    }
  }

  if (dIdx !== expectedLen) {
    throw new Error(`LZ4 decoded length mismatch: got ${dIdx}, expected ${expectedLen}`);
  }
  return dst;
}

/**
 * Pure-JS fallback for compressing one 4 KiB-aligned RAM chunk into a `KLZ4` chunk record.
 */
export function compressRamChunkJs(rawChunk) {
  if (rawChunk.byteLength === 0 || (rawChunk.byteLength % PAGE_SIZE) !== 0) {
    throw new Error("RAM chunk must be a non-zero multiple of 4 KiB");
  }
  const chunkPages = rawChunk.byteLength / PAGE_SIZE;
  if (chunkPages > MAX_CHUNK_PAGES) {
    throw new Error(`RAM chunk page count ${chunkPages} exceeds ${MAX_CHUNK_PAGES}`);
  }
  const bitmapLen = Math.ceil(chunkPages / 8);
  const bitmap = new Uint8Array(bitmapLen);
  const presentIndices = [];

  for (let p = 0; p < chunkPages; p++) {
    const off = p * PAGE_SIZE;
    if (!isZeroSliceJs(rawChunk.subarray(off, off + PAGE_SIZE))) {
      bitmap[p >>> 3] |= 1 << (p & 7);
      presentIndices.push(p);
    }
  }

  const presentPages = presentIndices.length;
  if (presentPages === 0) {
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

  const rawLen = presentPages * PAGE_SIZE;
  const packed = new Uint8Array(rawLen);
  for (let i = 0; i < presentPages; i++) {
    const srcOff = presentIndices[i] * PAGE_SIZE;
    packed.set(rawChunk.subarray(srcOff, srcOff + PAGE_SIZE), i * PAGE_SIZE);
  }
  const rawCrc32 = crc32Bytes(packed);
  const compressed = lz4CompressBlockJs(packed);
  const useLz4 = compressed.byteLength < rawLen;
  const payload = useLz4 ? compressed : packed;
  const codec = useLz4 ? KLZ4_CODEC_LZ4 : KLZ4_CODEC_RAW;

  const storedBytes = new Uint8Array(bitmapLen + payload.byteLength);
  storedBytes.set(bitmap, 0);
  storedBytes.set(payload, bitmapLen);
  const storedCrc32 = crc32Bytes(storedBytes);

  return {
    codec,
    presentPages,
    bitmapLen,
    storedLen: storedBytes.byteLength,
    rawCrc32,
    storedCrc32,
    storedBytes,
  };
}

/**
 * Pure-JS fallback for validating and decoding one stored `KLZ4` chunk directly into `dstChunk`.
 */
export function decompressRamChunkJs({
  storedBytes,
  pagesInChunk,
  codec,
  presentPages,
  expectedRawCrc32,
  expectedStoredCrc32,
  ramReused,
  dstChunk,
}) {
  if (dstChunk.byteLength !== pagesInChunk * PAGE_SIZE) {
    throw new Error("destination RAM chunk length mismatch");
  }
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
        const page = dstChunk.subarray(p * PAGE_SIZE, (p + 1) * PAGE_SIZE);
        if (!isZeroSliceJs(page)) {
          page.fill(0);
        }
      }
    }
    return;
  }

  if (codec !== KLZ4_CODEC_RAW && codec !== KLZ4_CODEC_LZ4) {
    throw new SnapshotCorruptionError(`unsupported chunk codec ${codec}`);
  }
  if (presentPages === 0 || presentPages > pagesInChunk) {
    throw new SnapshotCorruptionError(`invalid chunk presentPages ${presentPages}`);
  }
  const bitmapLen = Math.ceil(pagesInChunk / 8);
  if (!(storedBytes instanceof Uint8Array) || storedBytes.byteLength < bitmapLen) {
    throw new SnapshotCorruptionError("chunk payload truncated before bitmap");
  }
  const actualStoredCrc = crc32Bytes(storedBytes);
  if (actualStoredCrc !== (expectedStoredCrc32 >>> 0)) {
    throw new SnapshotCorruptionError("chunk stored CRC32 mismatch");
  }
  const bitmap = storedBytes.subarray(0, bitmapLen);
  const remBits = pagesInChunk & 7;
  if (remBits !== 0) {
    const padMask = (~((1 << remBits) - 1)) & 0xff;
    if ((bitmap[bitmapLen - 1] & padMask) !== 0) {
      throw new SnapshotCorruptionError("chunk bitmap has non-zero padding bits");
    }
  }
  let popcount = 0;
  for (let i = 0; i < bitmapLen; i++) {
    let b = bitmap[i];
    while (b !== 0) {
      popcount++;
      b &= b - 1;
    }
  }
  if (popcount !== presentPages) {
    throw new SnapshotCorruptionError("chunk bitmap popcount mismatch");
  }

  const rawLen = presentPages * PAGE_SIZE;
  const payload = storedBytes.subarray(bitmapLen);
  let packed;
  if (codec === KLZ4_CODEC_RAW) {
    if (payload.byteLength !== rawLen) {
      throw new SnapshotCorruptionError("raw chunk length mismatch");
    }
    packed = payload;
  } else {
    try {
      packed = lz4DecompressBlockJs(payload, rawLen);
    } catch (err) {
      if (err instanceof RangeError) throw err;
      throw new SnapshotCorruptionError(err instanceof Error ? err.message : String(err));
    }
  }
  const actualRawCrc = crc32Bytes(packed);
  if (actualRawCrc !== (expectedRawCrc32 >>> 0)) {
    throw new SnapshotCorruptionError("chunk raw CRC32 mismatch");
  }

  let srcIdx = 0;
  for (let p = 0; p < pagesInChunk; p++) {
    const off = p * PAGE_SIZE;
    if ((bitmap[p >>> 3] & (1 << (p & 7))) !== 0) {
      dstChunk.set(packed.subarray(srcIdx * PAGE_SIZE, (srcIdx + 1) * PAGE_SIZE), off);
      srcIdx++;
    } else if (ramReused) {
      const page = dstChunk.subarray(off, off + PAGE_SIZE);
      if (!isZeroSliceJs(page)) {
        page.fill(0);
      }
    }
  }
}
