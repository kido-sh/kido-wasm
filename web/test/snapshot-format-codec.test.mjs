import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  KLZ4_CODEC_LZ4,
  KLZ4_CODEC_RAW,
  KLZ4_CODEC_ZERO,
  KLZ4_DIR_ENTRY_LEN,
  KLZ4_STATE_CODEC_RAW,
  KLZ4_SUBHEADER_LEN,
  KWSN_COMPRESSION_LZ4_CHUNKED,
  KWSN_HEADER_LEN,
  MAX_RAM_BYTES,
  PAGE_SIZE,
  RAM_BASE_EXPECTED,
  SnapshotCorruptionError,
  crc32Bytes,
  crc32Combine,
  encodeKlz4Directory,
  encodeKlz4Subheader,
  encodeKwsnHeader,
  lz4MaxBlockSize,
  maxSnapshotStateBytes,
  maxSnapshotUncompressedBytes,
  parseKlz4Directory,
  parseKlz4Subheader,
  parseKwsnHeader,
} from "../src/snapshot/format.js";
import {
  compressRamChunkJs,
  decompressRamChunkJs,
  isZeroSliceJs,
  lz4CompressBlockJs,
  lz4DecompressBlockJs,
} from "../src/snapshot/lz4-fallback.js";
import { WasmChunkCodecDriver } from "../src/snapshot/wasm-codec-driver.js";

const TEST_DIR = path.dirname(fileURLToPath(import.meta.url));
const SIMD_WASM_PATH = path.resolve(TEST_DIR, "../public/kido_lz4_simd.wasm");

function makePrngBytes(len, seedInit = 0x9e3779b9) {
  const out = new Uint8Array(len);
  let x = seedInit >>> 0;
  for (let i = 0; i < len; i++) {
    x ^= (x << 13) >>> 0;
    x ^= x >>> 17;
    x ^= (x << 5) >>> 0;
    out[i] = x & 0xff;
  }
  return out;
}

test("real kido_lz4_simd.wasm SIMD128 driver detects single non-zero bytes and exposes minimal FFI", async () => {
  const wasmBytes = fs.readFileSync(SIMD_WASM_PATH);
  const wasmModule = await WebAssembly.compile(wasmBytes);
  const exportsList = WebAssembly.Module.exports(wasmModule)
    .map((e) => e.name)
    .sort();

  // Verify trimmed FFI surface (no unused helper exports).
  assert.ok(exportsList.includes("codec_has_simd128"));
  assert.ok(exportsList.includes("codec_alloc"));
  assert.ok(exportsList.includes("codec_dealloc"));
  assert.ok(exportsList.includes("codec_max_chunk_out_len"));
  assert.ok(exportsList.includes("codec_scan_strip_pack"));
  assert.ok(exportsList.includes("codec_finalize_packed_chunk"));
  assert.ok(exportsList.includes("codec_decompress_packed_chunk"));
  assert.ok(!exportsList.includes("codec_is_zero"));
  assert.ok(!exportsList.includes("codec_scan_zero_bitmap"));
  assert.ok(!exportsList.includes("codec_compress_ram_chunk"));
  assert.ok(!exportsList.includes("codec_crc32"));
  assert.ok(!exportsList.includes("codec_crc32_combine"));

  const driver = new WasmChunkCodecDriver(wasmModule);
  assert.equal(driver.hasSimd128, true, "kido_lz4_simd.wasm must be compiled with +simd128");

  // All-zero 16-page chunk -> ZERO codec with 0 present pages.
  const pages = 16;
  const zeroChunk = new Uint8Array(pages * PAGE_SIZE);
  const zeroRes = driver.compressChunk(zeroChunk, pages);
  assert.equal(zeroRes.codec, KLZ4_CODEC_ZERO);
  assert.equal(zeroRes.presentPages, 0);
  assert.equal(zeroRes.storedLen, 0);

  // Single non-zero byte at critical SIMD128 lane & tail offsets must mark exact page.
  const offsets = [0, 1, 15, 16, 31, 32, 63, 64, 4094, 4095];
  for (let i = 0; i < offsets.length; i++) {
    const buf = new Uint8Array(pages * PAGE_SIZE);
    const pageIdx = i % pages;
    buf[pageIdx * PAGE_SIZE + offsets[i]] = 0x80;
    const enc = driver.compressChunk(buf, pages);
    assert.equal(enc.presentPages, 1, `offset ${offsets[i]} must detect 1 non-zero page`);

    const restored = new Uint8Array(pages * PAGE_SIZE);
    restored.fill(0xee);
    driver.decompressChunk({
      storedBytes: enc.storedBytes,
      pagesInChunk: pages,
      codec: enc.codec,
      presentPages: enc.presentPages,
      expectedRawCrc32: enc.rawCrc32,
      expectedStoredCrc32: enc.storedCrc32,
      ramReused: true,
      dstChunk: restored,
    });
    assert.deepEqual(restored, buf);
  }

  // Verify partial-OOM allocation failure frees already-allocated scratch cleanly.
  let deallocCalls = 0;
  let allocCount = 0;
  const origAlloc = driver.exports.codec_alloc;
  const origDealloc = driver.exports.codec_dealloc;
  driver.dispose();
  driver.exports = {
    ...driver.exports,
    codec_alloc(sz) {
      allocCount++;
      if (allocCount >= 3) return 0; // Simulate OOM starting at 3rd allocation
      return origAlloc(sz);
    },
    codec_dealloc(ptr, sz) {
      deallocCalls++;
      return origDealloc(ptr, sz);
    },
  };
  assert.throws(() => driver.ensureScratch(32), /codec_alloc failed/);
  assert.equal(deallocCalls, 2, "must free the 2 allocations made before OOM");
  assert.equal(driver.allocMaxPages, 0);
  assert.equal(driver.stripPtr, 0);
  assert.equal(driver.packPtr, 0);
});

test("pure-JS fallback and Wasm-SIMD128 codec produce 100% interoperable chunks and valid empty LZ4 block", async () => {
  // Empty LZ4 block emits single 0x00 token byte (matching lz4_flex::block::compress(&[])).
  const emptyComp = lz4CompressBlockJs(new Uint8Array(0));
  assert.deepEqual(emptyComp, new Uint8Array([0x00]));
  assert.deepEqual(lz4DecompressBlockJs(emptyComp, 0), new Uint8Array(0));

  // Verify lz4MaxBlockSize matches lz4_flex::block::get_maximum_output_size exactly.
  assert.equal(lz4MaxBlockSize(0), 20);
  assert.equal(lz4MaxBlockSize(4096), 20 + Math.floor((4096 * 110) / 100));
  assert.equal(lz4MaxBlockSize(2 * 1024 * 1024), 20 + Math.floor((2 * 1024 * 1024 * 110) / 100));

  const wasmModule = await WebAssembly.compile(fs.readFileSync(SIMD_WASM_PATH));
  const driver = new WasmChunkCodecDriver(wasmModule);

  const pages = 19; // non-multiple of 8 exercises bitmap padding bits
  const patterns = [
    new Uint8Array(pages * PAGE_SIZE),
    (() => {
      const b = new Uint8Array(pages * PAGE_SIZE);
      b.subarray(0, PAGE_SIZE).fill(0x5a);
      b.subarray(18 * PAGE_SIZE, 19 * PAGE_SIZE).fill(0x33);
      return b;
    })(),
    makePrngBytes(pages * PAGE_SIZE, 0x12345678), // incompressible -> RAW codec
    (() => {
      const b = new Uint8Array(pages * PAGE_SIZE);
      for (let p = 0; p < pages; p += 2) {
        for (let k = 0; k < PAGE_SIZE; k++) b[p * PAGE_SIZE + k] = (k * 7 + p) & 0xff;
      }
      return b;
    })(),
  ];

  for (const src of patterns) {
    assert.equal(isZeroSliceJs(src), src.every((v) => v === 0));
    const wasmEnc = driver.compressChunk(src, pages);
    const jsEnc = compressRamChunkJs(src);
    assert.equal(wasmEnc.presentPages, jsEnc.presentPages);
    assert.equal(wasmEnc.rawCrc32, jsEnc.rawCrc32);

    // JS decodes Wasm output, and Wasm decodes JS output.
    const dstFromWasm = new Uint8Array(src.byteLength);
    dstFromWasm.fill(0xdd);
    decompressRamChunkJs({
      storedBytes: wasmEnc.storedBytes,
      pagesInChunk: pages,
      codec: wasmEnc.codec,
      presentPages: wasmEnc.presentPages,
      expectedRawCrc32: wasmEnc.rawCrc32,
      expectedStoredCrc32: wasmEnc.storedCrc32,
      ramReused: true,
      dstChunk: dstFromWasm,
    });
    assert.deepEqual(dstFromWasm, src);

    const dstFromJs = new Uint8Array(src.byteLength);
    dstFromJs.fill(0xcc);
    driver.decompressChunk({
      storedBytes: jsEnc.storedBytes,
      pagesInChunk: pages,
      codec: jsEnc.codec,
      presentPages: jsEnc.presentPages,
      expectedRawCrc32: jsEnc.rawCrc32,
      expectedStoredCrc32: jsEnc.storedCrc32,
      ramReused: true,
      dstChunk: dstFromJs,
    });
    assert.deepEqual(dstFromJs, src);
  }

  // Verify pure-JS fallback throws SnapshotCorruptionError on chunk CRC/bitmap corruption.
  const corruptSrc = makePatternRamBytes(pages * PAGE_SIZE);
  const encCorrupt = compressRamChunkJs(corruptSrc);
  const badStored = encCorrupt.storedBytes.slice();
  badStored[badStored.byteLength - 1] ^= 0xff;
  assert.throws(
    () =>
      decompressRamChunkJs({
        storedBytes: badStored,
        pagesInChunk: pages,
        codec: encCorrupt.codec,
        presentPages: encCorrupt.presentPages,
        expectedRawCrc32: encCorrupt.rawCrc32,
        expectedStoredCrc32: encCorrupt.storedCrc32,
        ramReused: true,
        dstChunk: new Uint8Array(pages * PAGE_SIZE),
      }),
    (err) => err instanceof SnapshotCorruptionError && err.isCorruption === true,
  );
  driver.dispose();
});

function makePatternRamBytes(len) {
  const b = new Uint8Array(len);
  for (let i = 0; i < len; i++) b[i] = (i * 13 + 7) & 0xff;
  return b;
}

test("GF(2) crc32Combine and strict KWSN/KLZ4 format validation reject oversized and malformed headers", () => {
  // CRC32 combine across arbitrary splits including large offsets.
  const full = makePrngBytes(131072 + 37, 0xabcdef01);
  const split = 53219;
  const c1 = crc32Bytes(full.subarray(0, split));
  const c2 = crc32Bytes(full.subarray(split));
  assert.equal(crc32Combine(c1, c2, full.byteLength - split), crc32Bytes(full));

  const ramSize = 2 * 1024 * 1024;
  const stateBytes = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
  const stateCrc = crc32Bytes(stateBytes);
  const sub = {
    chunkPages: 512,
    numChunks: 1,
    stateCodec: KLZ4_STATE_CODEC_RAW,
    stateUncompressedLen: stateBytes.byteLength,
    stateStoredLen: stateBytes.byteLength,
    stateUncompressedCrc32: stateCrc,
  };
  const dir = encodeKlz4Directory([
    {
      codec: KLZ4_CODEC_ZERO,
      presentPages: 0,
      bitmapLen: 0,
      storedLen: 0,
      rawCrc32: 0,
      storedCrc32: 0,
    },
  ]);
  const subBytes = encodeKlz4Subheader(sub);
  const payloadLen = KLZ4_SUBHEADER_LEN + KLZ4_DIR_ENTRY_LEN + stateBytes.byteLength;
  const compCrc = crc32Combine(
    crc32Combine(crc32Bytes(subBytes), crc32Bytes(dir), dir.byteLength),
    stateCrc,
    stateBytes.byteLength,
  );
  const hdrBytes = encodeKwsnHeader({
    version: 2,
    flags: 0,
    compression: KWSN_COMPRESSION_LZ4_CHUNKED,
    ramBase: RAM_BASE_EXPECTED,
    ramSize,
    uncompressedLen: stateBytes.byteLength,
    compressedLen: payloadLen,
    compressedCrc32: compCrc,
    uncompressedCrc32: stateCrc,
  });

  const parsedHdr = parseKwsnHeader(hdrBytes, KWSN_HEADER_LEN + payloadLen);
  assert.equal(parsedHdr.valid, true);
  const parsedSub = parseKlz4Subheader(subBytes, parsedHdr);
  const parsedDir = parseKlz4Directory(dir, parsedSub, parsedHdr);
  assert.equal(parsedDir.length, 1);

  // Reject oversized uncompressed_len > maxSnapshotUncompressedBytes.
  const hugeUncomp = encodeKwsnHeader({
    version: 2,
    flags: 0,
    compression: KWSN_COMPRESSION_LZ4_CHUNKED,
    ramBase: RAM_BASE_EXPECTED,
    ramSize,
    uncompressedLen: maxSnapshotUncompressedBytes(ramSize, 0) + 1,
    compressedLen: payloadLen,
    compressedCrc32: compCrc,
    uncompressedCrc32: stateCrc,
  });
  assert.equal(parseKwsnHeader(hugeUncomp, KWSN_HEADER_LEN + payloadLen).valid, false);

  // Reject ramSize > MAX_RAM_BYTES.
  const hugeRam = encodeKwsnHeader({
    version: 2,
    flags: 0,
    compression: KWSN_COMPRESSION_LZ4_CHUNKED,
    ramBase: RAM_BASE_EXPECTED,
    ramSize: MAX_RAM_BYTES + PAGE_SIZE,
    uncompressedLen: stateBytes.byteLength,
    compressedLen: payloadLen,
    compressedCrc32: compCrc,
    uncompressedCrc32: stateCrc,
  });
  assert.equal(parseKwsnHeader(hugeRam, KWSN_HEADER_LEN + payloadLen).valid, false);

  // Reject oversized stateUncompressedLen > maxSnapshotStateBytes(flags) with SnapshotCorruptionError.
  const badStateSub = encodeKlz4Subheader({
    ...sub,
    stateUncompressedLen: maxSnapshotStateBytes(0) + 1,
    stateStoredLen: maxSnapshotStateBytes(0) + 1,
  });
  assert.throws(
    () => parseKlz4Subheader(badStateSub, parsedHdr),
    (err) => err instanceof SnapshotCorruptionError && err.isCorruption === true,
  );

  // Reject non-zero reserved byte in KLZ4 directory with SnapshotCorruptionError.
  const badDir = dir.slice();
  badDir[23] = 1;
  assert.throws(
    () => parseKlz4Directory(badDir, parsedSub, parsedHdr),
    (err) => err instanceof SnapshotCorruptionError && err.isCorruption === true,
  );

  // Reject RAW codec with wrong storedLen.
  const badRawDir = encodeKlz4Directory([
    {
      codec: KLZ4_CODEC_RAW,
      presentPages: 1,
      bitmapLen: 64,
      storedLen: 64 + PAGE_SIZE + 1,
      rawCrc32: 1,
      storedCrc32: 1,
    },
  ]);
  assert.throws(
    () => parseKlz4Directory(badRawDir, parsedSub, parsedHdr),
    (err) => err instanceof SnapshotCorruptionError,
  );

  // Reject LZ4 codec exceeding lz4MaxBlockSize.
  const badLz4Dir = encodeKlz4Directory([
    {
      codec: KLZ4_CODEC_LZ4,
      presentPages: 1,
      bitmapLen: 64,
      storedLen: 64 + lz4MaxBlockSize(PAGE_SIZE) + 1,
      rawCrc32: 1,
      storedCrc32: 1,
    },
  ]);
  assert.throws(
    () => parseKlz4Directory(badLz4Dir, parsedSub, parsedHdr),
    (err) => err instanceof SnapshotCorruptionError,
  );
});
