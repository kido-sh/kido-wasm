/**
 * Binary format encoders, strict validators, and GF(2) CRC32 utilities for
 * `.kwsn` v1/v2 snapshots and `KLZ4` parallel-chunked RAM payloads.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

export const KWSN_MAGIC_U32 = 0x4e53574b; // "KWSN" LE
export const KWSN_HEADER_LEN = 56;
export const KWSN_VERSION_V1 = 1;
export const KWSN_VERSION_V2 = 2;

export const KWSN_COMPRESSION_RAW = 0;
export const KWSN_COMPRESSION_LZ4 = 1;
export const KWSN_COMPRESSION_DEFLATE = 2;
export const KWSN_COMPRESSION_ZSTD = 3;
export const KWSN_COMPRESSION_LZ4_CHUNKED = 4;

export const KLZ4_SUB_MAGIC_U32 = 0x345a4c4b; // "KLZ4" LE
export const KLZ4_SUB_VERSION = 1;
export const KLZ4_SUBHEADER_LEN = 40;
export const KLZ4_DIR_ENTRY_LEN = 24;

export const KLZ4_STATE_CODEC_RAW = 0;
export const KLZ4_STATE_CODEC_LZ4 = 1;

export const KLZ4_CODEC_ZERO = 0;
export const KLZ4_CODEC_RAW = 1;
export const KLZ4_CODEC_LZ4 = 2;

export const PAGE_SIZE = 4096;
export const MIN_CHUNK_PAGES = 16;
export const MAX_CHUNK_PAGES = 4096;
export const MAX_LZ4_CHUNKS = 65_536;
export const RAM_BASE_EXPECTED = 0x4000_0000n;
export const MAX_RAM_BYTES = 12 * 1024 * 1024 * 1024;
export const SNAPSHOT_FLAG_METAL_LIVE = 1 << 0;
export const SUPPORTED_SNAPSHOT_FLAGS = 0x7;
export const MAX_UNCOMPRESSED_OVERHEAD = 128 * 1024 * 1024 + 16 * 1024 * 1024;
export const MAX_SNAPSHOT_METAL_SHM_BYTES = 512 * 1024 * 1024;
export const MAX_METAL_HOST_STATE = 96 * 1024 * 1024;

/**
 * Typed error representing malformed, truncated, or CRC-mismatched snapshot payloads.
 * Callers use `err.isCorruption` to distinguish genuine file corruption (which warrants
 * OPFS workspace eviction) from transient I/O, lock-busy, cancellation, or pool disposal.
 */
export class SnapshotCorruptionError extends Error {
  constructor(message) {
    super(message);
    this.name = "SnapshotCorruptionError";
    this.isCorruption = true;
  }
}

export function maxSnapshotStateBytes(flags) {
  const metalExtra =
    (flags & SNAPSHOT_FLAG_METAL_LIVE) !== 0
      ? MAX_SNAPSHOT_METAL_SHM_BYTES + MAX_METAL_HOST_STATE
      : 0;
  return MAX_UNCOMPRESSED_OVERHEAD + metalExtra;
}

export function maxSnapshotUncompressedBytes(ramSize, flags) {
  return ramSize + maxSnapshotStateBytes(flags);
}

const GF2_DIM = 32;
const IEEE_POLY = 0xedb88320;

const CRC32_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let j = 0; j < 8; j++) {
      c = (c & 1) !== 0 ? IEEE_POLY ^ (c >>> 1) : c >>> 1;
    }
    tbl[i] = c >>> 0;
  }
  return tbl;
})();

/**
 * Compute IEEE CRC32 over a Uint8Array slice.
 */
export function crc32Bytes(u8) {
  let c = 0xffffffff;
  for (let i = 0; i < u8.byteLength; i++) {
    c = CRC32_TABLE[(c ^ u8[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function gf2MatrixTimes(mat, vec) {
  let sum = 0;
  let v = vec >>> 0;
  let idx = 0;
  while (v !== 0) {
    if ((v & 1) !== 0) {
      sum ^= mat[idx];
    }
    v >>>= 1;
    idx++;
  }
  return sum >>> 0;
}

function gf2MatrixSquare(square, mat) {
  for (let n = 0; n < GF2_DIM; n++) {
    square[n] = gf2MatrixTimes(mat, mat[n]);
  }
}

/**
 * Combine two IEEE CRC32 values (`crc1` over `buf1`, `crc2` over `buf2` of length `len2`)
 * into the exact IEEE CRC32 of `buf1 || buf2`.
 */
export function crc32Combine(crc1, crc2, len2) {
  let rem = Math.trunc(Number(len2) || 0);
  if (rem <= 0) return crc1 >>> 0;

  let c1 = crc1 >>> 0;
  const even = new Uint32Array(GF2_DIM);
  const odd = new Uint32Array(GF2_DIM);

  odd[0] = IEEE_POLY;
  let row = 1;
  for (let i = 1; i < GF2_DIM; i++) {
    odd[i] = row >>> 0;
    row = (row << 1) >>> 0;
  }

  gf2MatrixSquare(even, odd);
  gf2MatrixSquare(odd, even);

  while (rem > 0) {
    gf2MatrixSquare(even, odd);
    if ((rem & 1) !== 0) {
      c1 = gf2MatrixTimes(even, c1);
    }
    rem = Math.floor(rem / 2);
    if (rem === 0) break;

    gf2MatrixSquare(odd, even);
    if ((rem & 1) !== 0) {
      c1 = gf2MatrixTimes(odd, c1);
    }
    rem = Math.floor(rem / 2);
  }

  return (c1 ^ (crc2 >>> 0)) >>> 0;
}

/**
 * Upper bound on LZ4 block compressed bytes (matches `lz4_flex::block::get_maximum_output_size`).
 */
export function lz4MaxBlockSize(inputLen) {
  return 20 + Math.floor((inputLen * 110) / 100);
}

function isPowerOfTwo(n) {
  return Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;
}

/**
 * Parse and validate the 56-byte `.kwsn` snapshot header.
 * Optionally validates `totalFileBytes === 56 + compressedLen` when `totalFileBytes` is provided.
 */
export function parseKwsnHeader(bytes, totalFileBytes = null) {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength < KWSN_HEADER_LEN) {
    return { valid: false, reason: "truncated KWSN header" };
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, KWSN_HEADER_LEN);
  const magic = dv.getUint32(0, true);
  if (magic !== KWSN_MAGIC_U32) {
    return { valid: false, reason: "invalid KWSN magic" };
  }
  const version = dv.getUint32(4, true);
  if (version !== KWSN_VERSION_V1 && version !== KWSN_VERSION_V2) {
    return { valid: false, reason: `unsupported KWSN version ${version}` };
  }
  const flags = dv.getUint32(8, true);
  if ((flags & ~SUPPORTED_SNAPSHOT_FLAGS) !== 0) {
    return { valid: false, reason: `unsupported KWSN flags 0x${flags.toString(16)}` };
  }
  const compression = bytes[12];
  if (compression > KWSN_COMPRESSION_LZ4_CHUNKED) {
    return { valid: false, reason: `unsupported KWSN compression ${compression}` };
  }
  if (bytes[13] !== 0 || bytes[14] !== 0 || bytes[15] !== 0) {
    return { valid: false, reason: "non-zero reserved KWSN header bytes" };
  }
  const ramBase = dv.getBigUint64(16, true);
  const ramSizeBig = dv.getBigUint64(24, true);
  const uncompressedLenBig = dv.getBigUint64(32, true);
  const compressedLenBig = dv.getBigUint64(40, true);
  const compressedCrc32 = dv.getUint32(48, true);
  const uncompressedCrc32 = dv.getUint32(52, true);

  const ramSize = Number(ramSizeBig);
  const uncompressedLen = Number(uncompressedLenBig);
  const compressedLen = Number(compressedLenBig);

  if (ramBase !== RAM_BASE_EXPECTED) {
    return { valid: false, reason: `unsupported KWSN ram_base 0x${ramBase.toString(16)}` };
  }
  if (
    !Number.isSafeInteger(ramSize) ||
    ramSize <= 0 ||
    ramSize > MAX_RAM_BYTES ||
    (ramSize % PAGE_SIZE) !== 0
  ) {
    return { valid: false, reason: `invalid KWSN ram_size ${ramSize}` };
  }
  const maxUncomp = maxSnapshotUncompressedBytes(ramSize, flags);
  if (!Number.isSafeInteger(uncompressedLen) || uncompressedLen <= 0 || uncompressedLen > maxUncomp) {
    return { valid: false, reason: `invalid KWSN uncompressed_len ${uncompressedLen}` };
  }
  const maxComp =
    compression === KWSN_COMPRESSION_LZ4_CHUNKED
      ? KLZ4_SUBHEADER_LEN +
        MAX_LZ4_CHUNKS * KLZ4_DIR_ENTRY_LEN +
        lz4MaxBlockSize(maxSnapshotStateBytes(flags)) +
        ramSize +
        Math.ceil(ramSize / PAGE_SIZE / 8) +
        MAX_LZ4_CHUNKS * 20
      : lz4MaxBlockSize(maxUncomp);
  if (!Number.isSafeInteger(compressedLen) || compressedLen < 0 || compressedLen > maxComp) {
    return { valid: false, reason: `invalid KWSN compressed_len ${compressedLen}` };
  }

  const checkLen = totalFileBytes !== null ? totalFileBytes : bytes.byteLength;
  if (checkLen !== KWSN_HEADER_LEN + compressedLen) {
    return {
      valid: false,
      reason: `KWSN length mismatch (header=${compressedLen}, actual=${checkLen - KWSN_HEADER_LEN})`,
    };
  }

  return {
    valid: true,
    version,
    flags,
    compression,
    ramBase,
    ramSize,
    uncompressedLen,
    compressedLen,
    compressedCrc32,
    uncompressedCrc32,
  };
}

/**
 * Encode a 56-byte `.kwsn` snapshot header.
 */
export function encodeKwsnHeader(hdr) {
  const out = new Uint8Array(KWSN_HEADER_LEN);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, KWSN_MAGIC_U32, true);
  dv.setUint32(4, hdr.version >>> 0, true);
  dv.setUint32(8, hdr.flags >>> 0, true);
  out[12] = hdr.compression & 0xff;
  dv.setBigUint64(16, typeof hdr.ramBase === "bigint" ? hdr.ramBase : BigInt(hdr.ramBase), true);
  dv.setBigUint64(24, BigInt(hdr.ramSize), true);
  dv.setBigUint64(32, BigInt(hdr.uncompressedLen), true);
  dv.setBigUint64(40, BigInt(hdr.compressedLen), true);
  dv.setUint32(48, hdr.compressedCrc32 >>> 0, true);
  dv.setUint32(52, hdr.uncompressedCrc32 >>> 0, true);
  return out;
}

/**
 * Encode the 40-byte `KLZ4` subheader.
 */
export function encodeKlz4Subheader(sub) {
  const out = new Uint8Array(KLZ4_SUBHEADER_LEN);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, KLZ4_SUB_MAGIC_U32, true);
  dv.setUint32(4, KLZ4_SUB_VERSION, true);
  dv.setUint32(8, PAGE_SIZE, true);
  dv.setUint32(12, sub.chunkPages >>> 0, true);
  dv.setUint32(16, sub.numChunks >>> 0, true);
  dv.setUint32(20, sub.stateCodec >>> 0, true);
  dv.setUint32(24, sub.stateUncompressedLen >>> 0, true);
  dv.setUint32(28, sub.stateStoredLen >>> 0, true);
  dv.setUint32(32, sub.stateUncompressedCrc32 >>> 0, true);
  dv.setUint32(36, 0, true);
  return out;
}

/**
 * Parse and strictly validate the 40-byte `KLZ4` subheader against its parent `KWSN` header.
 */
export function parseKlz4Subheader(bytes, hdr) {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength < KLZ4_SUBHEADER_LEN) {
    throw new SnapshotCorruptionError("KLZ4 subheader truncated");
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, KLZ4_SUBHEADER_LEN);
  if (dv.getUint32(0, true) !== KLZ4_SUB_MAGIC_U32) {
    throw new SnapshotCorruptionError("invalid KLZ4 subheader magic");
  }
  const subVersion = dv.getUint32(4, true);
  if (subVersion !== KLZ4_SUB_VERSION) {
    throw new SnapshotCorruptionError(`unsupported KLZ4 subheader version ${subVersion}`);
  }
  const pageSize = dv.getUint32(8, true);
  if (pageSize !== PAGE_SIZE) {
    throw new SnapshotCorruptionError(`unsupported KLZ4 page size ${pageSize}`);
  }
  const chunkPages = dv.getUint32(12, true);
  if (chunkPages < MIN_CHUNK_PAGES || chunkPages > MAX_CHUNK_PAGES || !isPowerOfTwo(chunkPages)) {
    throw new SnapshotCorruptionError(`invalid KLZ4 chunkPages ${chunkPages}`);
  }
  const totalPages = hdr.ramSize / PAGE_SIZE;
  const expectedChunks = Math.ceil(totalPages / chunkPages);
  const numChunks = dv.getUint32(16, true);
  if (numChunks !== expectedChunks || numChunks <= 0 || numChunks > MAX_LZ4_CHUNKS) {
    throw new SnapshotCorruptionError(
      `KLZ4 numChunks ${numChunks} disagrees with expected ${expectedChunks}`,
    );
  }
  const stateCodec = dv.getUint32(20, true);
  if (stateCodec !== KLZ4_STATE_CODEC_RAW && stateCodec !== KLZ4_STATE_CODEC_LZ4) {
    throw new SnapshotCorruptionError(`unsupported KLZ4 stateCodec ${stateCodec}`);
  }
  const stateUncompressedLen = dv.getUint32(24, true);
  const stateStoredLen = dv.getUint32(28, true);
  const stateUncompressedCrc32 = dv.getUint32(32, true);
  const reserved = dv.getUint32(36, true);
  if (reserved !== 0) {
    throw new SnapshotCorruptionError("non-zero reserved field in KLZ4 subheader");
  }
  const maxState = maxSnapshotStateBytes(hdr.flags);
  if (stateUncompressedLen === 0 || stateUncompressedLen > maxState) {
    throw new SnapshotCorruptionError(
      `KLZ4 stateUncompressedLen ${stateUncompressedLen} out of bounds`,
    );
  }
  if (stateCodec === KLZ4_STATE_CODEC_RAW) {
    if (stateStoredLen !== stateUncompressedLen) {
      throw new SnapshotCorruptionError("KLZ4 raw stateStoredLen mismatch");
    }
  } else {
    const maxStateComp = lz4MaxBlockSize(stateUncompressedLen);
    if (stateStoredLen === 0 || stateStoredLen > maxStateComp) {
      throw new SnapshotCorruptionError(`KLZ4 stateStoredLen ${stateStoredLen} out of bounds`);
    }
  }
  const dirBytes = numChunks * KLZ4_DIR_ENTRY_LEN;
  const prefixBytes = KLZ4_SUBHEADER_LEN + dirBytes + stateStoredLen;
  if (prefixBytes > hdr.compressedLen) {
    throw new SnapshotCorruptionError(
      `KLZ4 payload truncated (${hdr.compressedLen} < ${prefixBytes})`,
    );
  }

  return {
    pageSize,
    chunkPages,
    numChunks,
    stateCodec,
    stateUncompressedLen,
    stateStoredLen,
    stateUncompressedCrc32,
    dirBytes,
    stateFileOffset: KWSN_HEADER_LEN + KLZ4_SUBHEADER_LEN + dirBytes,
    chunksFileOffset: KWSN_HEADER_LEN + prefixBytes,
  };
}

/**
 * Encode an array of `Klz4DirEntry` records into a contiguous `Uint8Array`.
 */
export function encodeKlz4Directory(entries) {
  const out = new Uint8Array(entries.length * KLZ4_DIR_ENTRY_LEN);
  const dv = new DataView(out.buffer);
  for (let i = 0; i < entries.length; i++) {
    const e = entries[i];
    const off = i * KLZ4_DIR_ENTRY_LEN;
    out[off] = e.codec & 0xff;
    out[off + 1] = 0;
    dv.setUint16(off + 2, e.presentPages & 0xffff, true);
    dv.setUint32(off + 4, e.bitmapLen >>> 0, true);
    dv.setUint32(off + 8, e.storedLen >>> 0, true);
    dv.setUint32(off + 12, e.rawCrc32 >>> 0, true);
    dv.setUint32(off + 16, e.storedCrc32 >>> 0, true);
    dv.setUint32(off + 20, 0, true);
  }
  return out;
}

/**
 * Parse and strictly validate the `KLZ4` chunk directory, computing exact contiguous
 * file offsets and verifying total stored/uncompressed sizes and combined raw CRC32.
 */
export function parseKlz4Directory(dirBytes, sub, hdr) {
  const expectedBytes = sub.numChunks * KLZ4_DIR_ENTRY_LEN;
  if (!(dirBytes instanceof Uint8Array) || dirBytes.byteLength !== expectedBytes) {
    throw new SnapshotCorruptionError(
      `KLZ4 directory size mismatch: got ${dirBytes?.byteLength}, expected ${expectedBytes}`,
    );
  }
  const dv = new DataView(dirBytes.buffer, dirBytes.byteOffset, expectedBytes);
  const totalPages = hdr.ramSize / PAGE_SIZE;
  const entries = new Array(sub.numChunks);

  let payloadCursor = KLZ4_SUBHEADER_LEN + expectedBytes + sub.stateStoredLen;
  let totalUncomp = sub.stateUncompressedLen;
  let combinedRawCrc = sub.stateUncompressedCrc32;

  for (let idx = 0; idx < sub.numChunks; idx++) {
    const off = idx * KLZ4_DIR_ENTRY_LEN;
    const codec = dirBytes[off];
    const flags = dirBytes[off + 1];
    if (flags !== 0) {
      throw new SnapshotCorruptionError(`non-zero flags in KLZ4 chunk ${idx}`);
    }
    const presentPages = dv.getUint16(off + 2, true);
    const bitmapLen = dv.getUint32(off + 4, true);
    const storedLen = dv.getUint32(off + 8, true);
    const rawCrc32 = dv.getUint32(off + 12, true);
    const storedCrc32 = dv.getUint32(off + 16, true);
    const reserved = dv.getUint32(off + 20, true);
    if (reserved !== 0) {
      throw new SnapshotCorruptionError(`non-zero reserved field in KLZ4 chunk ${idx}`);
    }

    const startPage = idx * sub.chunkPages;
    const pagesInChunk = Math.min(sub.chunkPages, totalPages - startPage);
    const expectedBmp = Math.ceil(pagesInChunk / 8);
    if (presentPages > pagesInChunk) {
      throw new SnapshotCorruptionError(
        `KLZ4 chunk ${idx} presentPages ${presentPages} exceeds ${pagesInChunk}`,
      );
    }

    if (codec === KLZ4_CODEC_ZERO) {
      if (presentPages !== 0 || bitmapLen !== 0 || storedLen !== 0 || rawCrc32 !== 0 || storedCrc32 !== 0) {
        throw new SnapshotCorruptionError(`invalid zero metadata in KLZ4 chunk ${idx}`);
      }
    } else if (codec === KLZ4_CODEC_RAW) {
      const expectedStored = expectedBmp + presentPages * PAGE_SIZE;
      if (presentPages === 0 || bitmapLen !== expectedBmp || storedLen !== expectedStored) {
        throw new SnapshotCorruptionError(`invalid raw metadata in KLZ4 chunk ${idx}`);
      }
    } else if (codec === KLZ4_CODEC_LZ4) {
      const maxComp = lz4MaxBlockSize(presentPages * PAGE_SIZE);
      if (
        presentPages === 0 ||
        bitmapLen !== expectedBmp ||
        storedLen <= bitmapLen ||
        storedLen - bitmapLen > maxComp
      ) {
        throw new SnapshotCorruptionError(`invalid lz4 metadata in KLZ4 chunk ${idx}`);
      }
    } else {
      throw new SnapshotCorruptionError(`unsupported codec ${codec} in KLZ4 chunk ${idx}`);
    }

    const fileOffset = KWSN_HEADER_LEN + payloadCursor;
    payloadCursor += storedLen;
    if (!Number.isSafeInteger(payloadCursor) || payloadCursor > hdr.compressedLen) {
      throw new SnapshotCorruptionError(`KLZ4 chunk ${idx} overflows declared compressedLen`);
    }

    const rawBytes = presentPages * PAGE_SIZE;
    totalUncomp += rawBytes;
    if (rawBytes > 0) {
      combinedRawCrc = crc32Combine(combinedRawCrc, rawCrc32, rawBytes);
    }

    entries[idx] = {
      chunkIdx: idx,
      startPage,
      pagesInChunk,
      codec,
      presentPages,
      bitmapLen,
      storedLen,
      rawCrc32,
      storedCrc32,
      fileOffset,
    };
  }

  if (payloadCursor !== hdr.compressedLen) {
    throw new SnapshotCorruptionError(
      `KLZ4 payload length mismatch: directory sums to ${payloadCursor}, header declared ${hdr.compressedLen}`,
    );
  }
  if (totalUncomp !== hdr.uncompressedLen) {
    throw new SnapshotCorruptionError(
      `KLZ4 uncompressedLen mismatch: directory sums to ${totalUncomp}, header declared ${hdr.uncompressedLen}`,
    );
  }
  if ((combinedRawCrc >>> 0) !== (hdr.uncompressedCrc32 >>> 0)) {
    throw new SnapshotCorruptionError(
      `KLZ4 uncompressed CRC32 mismatch: combined 0x${combinedRawCrc.toString(16)}, header 0x${hdr.uncompressedCrc32.toString(16)}`,
    );
  }

  return entries;
}
