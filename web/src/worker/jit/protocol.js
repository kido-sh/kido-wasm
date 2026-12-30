/* Shared wire protocol constants and validators for the off-vCPU Kirito compiler worker. */

export const KIRITO_FLAG_SMP = 1 << 0;
export const KIRITO_FLAG_MEMORY64 = 1 << 1;
export const KIRITO_FLAG_TG_16K = 1 << 2;
export const KIRITO_FLAG_ALLOW_16K_REGION = 1 << 4;

export const JIT_SNAPSHOT_HEADER_BYTES = 16;
export const JIT_SNAPSHOT_PAGE_BYTES = 4096;
export const JIT_SNAPSHOT_REGION_16K_BYTES = 16384;
export const JIT_SNAPSHOT_BUF_BYTES = JIT_SNAPSHOT_HEADER_BYTES + JIT_SNAPSHOT_REGION_16K_BYTES;
export const JIT_WORKER_MAX_EXTRA_ENTRIES = 64;
export const JIT_COMPILER_WASM_FILENAME = "kido_kirito_compiler.wasm";

export const JIT_MSG = Object.freeze({
  INIT: "init",
  READY: "ready",
  COMPILE: "compile",
  COMPILE_BATCH: "compile-batch",
  COMPILED: "compiled",
  SKIPPED: "skipped",
  ERROR: "error",
  CANCEL_BOOT: "cancel-boot",
  DISABLE_MODULE_CLONE: "disable-module-clone",
  STOP: "stop",
});

export function toU64BigInt(v) {
  if (typeof v === "bigint") return BigInt.asUintN(64, v);
  const n = Number(v);
  return Number.isFinite(n) && n > 0 ? BigInt(Math.trunc(n)) : 0n;
}

/**
 * Derive the same-origin URL of `kido_kirito_compiler.wasm` relative to the primary Wasm asset URL.
 */
export function deriveKiritoCompilerWasmUrl(baseWasmUrl, fallbackHref = null) {
  const hasBase = typeof baseWasmUrl === "string" && baseWasmUrl.length > 0;
  const hasFallback = typeof fallbackHref === "string" && fallbackHref.length > 0;
  if (!hasBase && !hasFallback) return null;
  try {
    const resolvedBase = hasBase
      ? hasFallback
        ? new URL(baseWasmUrl, fallbackHref)
        : new URL(baseWasmUrl)
      : new URL(fallbackHref);
    return new URL(`./${JIT_COMPILER_WASM_FILENAME}`, resolvedBase).href;
  } catch {
    return null;
  }
}

/**
 * Parse and validate the 16-byte little-endian header written by `vm_kirito_snapshot_page`.
 */
export function readSnapshotHeader(buffer, byteOffset) {
  if (
    !buffer ||
    !Number.isSafeInteger(buffer.byteLength) ||
    !Number.isSafeInteger(byteOffset) ||
    byteOffset < 0 ||
    byteOffset + JIT_SNAPSHOT_HEADER_BYTES > buffer.byteLength
  ) {
    return null;
  }
  const dv = new DataView(buffer, byteOffset, JIT_SNAPSHOT_HEADER_BYTES);
  const codeLen = dv.getUint32(0, true);
  if (codeLen !== JIT_SNAPSHOT_PAGE_BYTES && codeLen !== JIT_SNAPSHOT_REGION_16K_BYTES) {
    return null;
  }
  if (byteOffset + JIT_SNAPSHOT_HEADER_BYTES + codeLen > buffer.byteLength) {
    return null;
  }
  const flags = dv.getUint32(4, true);
  const features = dv.getUint32(8, true);
  return { codeLen, flags, features };
}

/**
 * Validate an incoming compiled-unit message from the off-vCPU compiler worker.
 */
export function isValidCompiledMessage(msg, maxEntries) {
  if (!msg || typeof msg !== "object" || msg.type !== JIT_MSG.COMPILED) return false;
  if (!Number.isSafeInteger(msg.jobId) || msg.jobId <= 0) return false;
  if (!Number.isSafeInteger(msg.wasmLen) || msg.wasmLen <= 0) return false;
  if (typeof msg.pageHash !== "bigint" || msg.pageHash === 0n) return false;
  const hasModule = typeof WebAssembly === "object" && msg.module instanceof WebAssembly.Module;
  const hasBytesField = msg.wasmBytes !== undefined && msg.wasmBytes !== null;
  const hasValidBytes =
    msg.wasmBytes instanceof Uint8Array && msg.wasmBytes.byteLength === msg.wasmLen;
  if (hasBytesField && !hasValidBytes) return false;
  if (!hasModule && !hasValidBytes) return false;
  if (!(msg.entries instanceof Uint32Array) || msg.entries.length === 0 || msg.entries.length > maxEntries) {
    return false;
  }
  return true;
}
