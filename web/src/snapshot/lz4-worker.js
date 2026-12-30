/**
 * Dedicated Wasm-SIMD128 LZ4 snapshot codec worker.
 *
 * Each worker owns a lightweight (~8.5 MiB) private linear-memory scratch pool for
 * `kido_lz4_simd.wasm` while reading/writing guest RAM chunks directly in-place against
 * the shared VM `SharedArrayBuffer` (zero gigabyte copies across Wasm32 and Wasm64).
 *
 * SPDX-License-Identifier: Apache-2.0
 */

import { PAGE_SIZE } from "./format.js";
import { compressRamChunkJs, decompressRamChunkJs } from "./lz4-fallback.js";
import { WasmChunkCodecDriver } from "./wasm-codec-driver.js";

let vmBuffer = null;
let vmBufferGen = 0;
let driver = null;
let hasSimd128 = false;

function resolveSabChunkSlice(ramPtr, ramSize, chunkByteOffset, chunkBytes, expectedBufferGen) {
  if (!vmBuffer) {
    throw new Error("LZ4 worker has no attached SharedArrayBuffer");
  }
  if (expectedBufferGen !== undefined && (expectedBufferGen >>> 0) !== vmBufferGen) {
    throw new Error(
      `LZ4 worker SharedArrayBuffer generation mismatch (${expectedBufferGen} != ${vmBufferGen})`,
    );
  }
  if (
    !Number.isSafeInteger(ramPtr) ||
    !Number.isSafeInteger(ramSize) ||
    !Number.isSafeInteger(chunkByteOffset) ||
    !Number.isSafeInteger(chunkBytes) ||
    ramPtr < 0 ||
    ramSize <= 0 ||
    chunkByteOffset < 0 ||
    chunkBytes <= 0 ||
    chunkByteOffset + chunkBytes > ramSize ||
    ramPtr + ramSize > vmBuffer.byteLength
  ) {
    throw new Error("LZ4 worker chunk slice out of GuestRam SharedArrayBuffer bounds");
  }
  return new Uint8Array(vmBuffer, ramPtr + chunkByteOffset, chunkBytes);
}

/**
 * Shared message handler (exported for direct Node `worker_threads` testing too).
 */
export function handleLz4WorkerMessage(msg, postFn, closeFn) {
  if (!msg || typeof msg.type !== "string") return;

  if (msg.type === "dispose") {
    if (driver) {
      driver.dispose();
      driver = null;
    }
    vmBuffer = null;
    hasSimd128 = false;
    try {
      closeFn?.();
    } catch {
      // Ignore worker close error.
    }
    return;
  }

  if (msg.type === "init") {
    try {
      vmBuffer = msg.vmBuffer || null;
      vmBufferGen = (msg.bufferGen || 0) >>> 0;
      if (driver) {
        driver.dispose();
        driver = null;
      }
      hasSimd128 = false;
      if (msg.wasmModule instanceof WebAssembly.Module) {
        driver = new WasmChunkCodecDriver(msg.wasmModule);
        hasSimd128 = driver.hasSimd128;
        driver.ensureScratch(msg.maxChunkPages || 1024);
      }
      postFn({ type: "ready", workerId: msg.workerId, hasSimd128 });
    } catch (err) {
      if (driver) {
        driver.dispose();
        driver = null;
      }
      hasSimd128 = false;
      postFn({
        type: "init-error",
        workerId: msg.workerId,
        message: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === "rebind-buffer") {
    vmBuffer = msg.vmBuffer || null;
    vmBufferGen = (msg.bufferGen || 0) >>> 0;
    return;
  }

  if (msg.type === "compress-chunk") {
    const {
      jobId,
      chunkIdx,
      pagesInChunk,
      ramPtr,
      ramSize,
      chunkByteOffset,
      bufferGen,
      rawBytes,
    } = msg;
    try {
      const chunkBytes = pagesInChunk * PAGE_SIZE;
      const srcView =
        rawBytes instanceof Uint8Array
          ? rawBytes
          : resolveSabChunkSlice(ramPtr, ramSize, chunkByteOffset, chunkBytes, bufferGen);
      if (srcView.byteLength !== chunkBytes) {
        throw new Error("source chunk byte length mismatch");
      }
      const res = driver
        ? driver.compressChunk(srcView, pagesInChunk)
        : compressRamChunkJs(srcView);
      const transfer = res.storedBytes ? [res.storedBytes.buffer] : [];
      postFn(
        {
          type: "chunk-result",
          jobId,
          chunkIdx,
          codec: res.codec,
          presentPages: res.presentPages,
          bitmapLen: res.bitmapLen,
          storedLen: res.storedLen,
          rawCrc32: res.rawCrc32,
          storedCrc32: res.storedCrc32,
          storedBytes: res.storedBytes,
        },
        transfer,
      );
    } catch (err) {
      postFn({
        type: "chunk-error",
        jobId,
        chunkIdx,
        isCorruption: Boolean(err?.isCorruption),
        message: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === "decompress-chunk") {
    const {
      jobId,
      chunkIdx,
      pagesInChunk,
      ramPtr,
      ramSize,
      chunkByteOffset,
      bufferGen,
      codec,
      presentPages,
      rawCrc32,
      storedCrc32,
      ramReused,
      storedBytes,
      returnDecodedBytes,
    } = msg;
    try {
      const chunkBytes = pagesInChunk * PAGE_SIZE;
      const dstChunk = returnDecodedBytes
        ? new Uint8Array(chunkBytes)
        : resolveSabChunkSlice(ramPtr, ramSize, chunkByteOffset, chunkBytes, bufferGen);
      const args = {
        storedBytes: storedBytes instanceof Uint8Array ? storedBytes : new Uint8Array(0),
        pagesInChunk,
        codec,
        presentPages,
        expectedRawCrc32: rawCrc32,
        expectedStoredCrc32: storedCrc32,
        ramReused: Boolean(ramReused),
        dstChunk,
      };
      if (driver) {
        driver.decompressChunk(args);
      } else {
        decompressRamChunkJs(args);
      }
      if (returnDecodedBytes) {
        postFn(
          { type: "chunk-result", jobId, chunkIdx, decodedBytes: dstChunk },
          [dstChunk.buffer],
        );
      } else {
        postFn({ type: "chunk-result", jobId, chunkIdx });
      }
    } catch (err) {
      postFn({
        type: "chunk-error",
        jobId,
        chunkIdx,
        isCorruption: Boolean(err?.isCorruption),
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }
}

if (typeof self !== "undefined" && typeof self.postMessage === "function") {
  self.onmessage = (event) => {
    handleLz4WorkerMessage(
      event.data,
      (payload, transfer) => self.postMessage(payload, transfer),
      () => self.close(),
    );
  };
}
