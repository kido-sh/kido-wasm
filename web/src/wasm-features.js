/**
 * Runtime WebAssembly feature probes (Relaxed SIMD FMA, wide-arithmetic, JSPI)
 * and JSPI-aware chunk paging helper for `kido-wasm`.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

import { probeWasmMemory64Shared, toPtr } from "./wasm64-abi.js";

export const KIRITO_FEATURE = Object.freeze({
  BRANCH_HINTS: 1 << 0,
  RELAXED_SIMD: 1 << 1,
  WIDE_ARITHMETIC: 1 << 2,
  TLB_REFILL: 1 << 3,
});

function encodeU32Leb(val) {
  const out = [];
  let n = val >>> 0;
  do {
    let b = n & 0x7f;
    n >>>= 7;
    if (n !== 0) b |= 0x80;
    out.push(b);
  } while (n !== 0);
  return out;
}

function encodeSection(id, payload) {
  return [id, ...encodeU32Leb(payload.length), ...payload];
}

function encodeName(str) {
  const bytes = [];
  for (let i = 0; i < str.length; i++) {
    bytes.push(str.charCodeAt(i) & 0x7f);
  }
  return [...encodeU32Leb(bytes.length), ...bytes];
}

function buildRelaxedSimdFmaProbeWasm() {
  // Type 0: (f32, f32, f32) -> f32
  // Type 1: (f64, f64, f64) -> f64
  const typeSec = encodeSection(1, [
    2,
    0x60, 3, 0x7d, 0x7d, 0x7d, 1, 0x7d,
    0x60, 3, 0x7c, 0x7c, 0x7c, 1, 0x7c,
  ]);
  const funcSec = encodeSection(3, [4, 0, 0, 1, 1]);
  const expSec = encodeSection(7, [
    4,
    ...encodeName("m32"), 0x00, 0,
    ...encodeName("n32"), 0x00, 1,
    ...encodeName("m64"), 0x00, 2,
    ...encodeName("n64"), 0x00, 3,
  ]);
  const bodyF32 = (op) => [
    0,
    0x20, 0, 0xfd, 0x13,
    0x20, 1, 0xfd, 0x13,
    0x20, 2, 0xfd, 0x13,
    0xfd, ...encodeU32Leb(op),
    0xfd, 0x1f, 0,
    0x0b,
  ];
  const bodyF64 = (op) => [
    0,
    0x20, 0, 0xfd, 0x14,
    0x20, 1, 0xfd, 0x14,
    0x20, 2, 0xfd, 0x14,
    0xfd, ...encodeU32Leb(op),
    0xfd, 0x21, 0,
    0x0b,
  ];
  const bodies = [bodyF32(0x105), bodyF32(0x106), bodyF64(0x107), bodyF64(0x108)];
  const codePayload = [bodies.length];
  for (const b of bodies) {
    codePayload.push(...encodeU32Leb(b.length), ...b);
  }
  const codeSec = encodeSection(10, codePayload);
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...typeSec,
    ...funcSec,
    ...expSec,
    ...codeSec,
  ]);
}

function buildWideArithmeticProbeWasm() {
  // Type 0: (i64, i64) -> i64
  const typeSec = encodeSection(1, [1, 0x60, 2, 0x7e, 0x7e, 1, 0x7e]);
  const funcSec = encodeSection(3, [2, 0, 0]);
  const expSec = encodeSection(7, [
    2,
    ...encodeName("smulh"), 0x00, 0,
    ...encodeName("umulh"), 0x00, 1,
  ]);
  // local 2: i64; (a, b) -> mul_wide -> (lo, hi); set local 2 = hi; drop lo; get local 2
  const makeMulhBody = (fcOp) => [
    1, 1, 0x7e,
    0x20, 0,
    0x20, 1,
    0xfc, fcOp,
    0x21, 2,
    0x1a,
    0x20, 2,
    0x0b,
  ];
  const b0 = makeMulhBody(0x15);
  const b1 = makeMulhBody(0x16);
  const codeSec = encodeSection(10, [
    2,
    ...encodeU32Leb(b0.length), ...b0,
    ...encodeU32Leb(b1.length), ...b1,
  ]);
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...typeSec,
    ...funcSec,
    ...expSec,
    ...codeSec,
  ]);
}

/**
 * Probe WebAssembly Relaxed SIMD FMA (`0xfd 0x105..0x108`) AND verify exact single-rounding
 * IEEE-754 FMA behavior on the active CPU/engine for both f32 and f64.
 */
export function probeWasmRelaxedSimdFma() {
  try {
    if (typeof WebAssembly === "undefined" || typeof WebAssembly.validate !== "function") {
      return false;
    }
    const bytes = buildRelaxedSimdFmaProbeWasm();
    if (!WebAssembly.validate(bytes)) {
      return false;
    }
    const mod = new WebAssembly.Module(bytes);
    const { m32, n32, m64, n64 } = new WebAssembly.Instance(mod).exports;
    // Exact single-rounding FMA witness:
    // (1 + 2^-12)^2 - (1 + 2^-11) === 2^-24 (unfused mul+add rounds intermediate to 1+2^-11 -> 0).
    const a32 = 1 + 2 ** -12;
    const c32 = -(1 + 2 ** -11);
    if (m32(a32, a32, c32) !== 2 ** -24) return false;
    if (n32(2, 3, 10) !== 4) return false;

    const a64 = 1 + 2 ** -26;
    const c64 = -(1 + 2 ** -25);
    if (m64(a64, a64, c64) !== 2 ** -52) return false;
    if (n64(2, 3, 10) !== 4) return false;
    return true;
  } catch {
    return false;
  }
}

/**
 * Probe WebAssembly `wide-arithmetic` (`i64.mul_wide_s` / `i64.mul_wide_u`, `0xfc 0x15..0x16`)
 * and verify exact high-64-bit results on signed/unsigned boundary inputs.
 */
export function probeWasmWideArithmetic() {
  try {
    if (typeof WebAssembly === "undefined" || typeof WebAssembly.validate !== "function") {
      return false;
    }
    const bytes = buildWideArithmeticProbeWasm();
    if (!WebAssembly.validate(bytes)) {
      return false;
    }
    const mod = new WebAssembly.Module(bytes);
    const { smulh, umulh } = new WebAssembly.Instance(mod).exports;
    if (BigInt.asUintN(64, umulh(-1n, -1n)) !== 0xfffffffffffffffen) return false;
    if (BigInt.asIntN(64, smulh(-9223372036854775808n, -9223372036854775808n)) !== 0x4000000000000000n) {
      return false;
    }
    if (BigInt.asIntN(64, smulh(-9223372036854775808n, -1n)) !== 0n) return false;
    return true;
  } catch {
    return false;
  }
}

/**
 * Probe WebAssembly JavaScript Promise Integration (`WebAssembly.Suspending` & `WebAssembly.promising`).
 */
export function probeWasmJspi() {
  return (
    typeof WebAssembly !== "undefined" &&
    typeof WebAssembly.Suspending === "function" &&
    typeof WebAssembly.promising === "function"
  );
}

let cachedRuntimeFeatures = null;

/**
 * Run all one-shot WebAssembly runtime feature probes once and memoize the result.
 */
export function probeRuntimeWasmFeatures() {
  if (!cachedRuntimeFeatures) {
    cachedRuntimeFeatures = Object.freeze({
      branchHints: true,
      relaxedSimd: probeWasmRelaxedSimdFma(),
      wideArithmetic: probeWasmWideArithmetic(),
      jspi: probeWasmJspi(),
      memory64: probeWasmMemory64Shared(),
    });
  }
  return cachedRuntimeFeatures;
}

/**
 * Resolve the active Kirito compiler feature bitmask from runtime probes and optional overrides.
 * Never enables an engine-unsupported Wasm opcode extension even if requested via override.
 */
export function resolveKiritoFeatureMask(probed, overrides = null) {
  let mask = 0;
  if (overrides?.branchHints !== false) {
    mask |= KIRITO_FEATURE.BRANCH_HINTS;
  }
  if (probed?.relaxedSimd && overrides?.relaxedSimd !== false) {
    mask |= KIRITO_FEATURE.RELAXED_SIMD;
  }
  if (probed?.wideArithmetic && overrides?.wideArithmetic !== false) {
    mask |= KIRITO_FEATURE.WIDE_ARITHMETIC;
  }
  if (overrides?.tlbRefill === true) {
    mask |= KIRITO_FEATURE.TLB_REFILL;
  }
  return mask >>> 0;
}

/**
 * Build a JSPI-capable chunk fetcher for `host_fetch_disk_chunk` / `host_fetch_ram_chunk`.
 *
 * Fast-path hits the local synchronous OPFS cache and returns a plain integer immediately
 * (zero JSPI stack suspension). On cache misses:
 * - When `canSuspend()` is true, returns a `Promise<number>` using async `fetchAsync(url)`
 *   so the Worker event loop remains responsive during R2 network I/O.
 * - When `canSuspend()` is false, falls back cleanly to synchronous `fetchSync(url)` (XHR).
 */
export function createJspiChunkFetcher({
  readCacheSync,
  writeCacheSync,
  resolveUrl,
  fetchAsync,
  fetchSync,
  getMemoryBuffer,
  canSuspend,
  nowMs = () => (typeof performance !== "undefined" ? performance.now() : Date.now()),
  onCacheHit = null,
  onNetworkMiss = null,
}) {
  return function fetchChunk(rawChunkIdx, rawDstPtr, rawDstCap) {
    try {
      const memBuf = getMemoryBuffer();
      if (!memBuf) return -1;
      const chunkIdx = rawChunkIdx >>> 0;
      const dstPtr = toPtr(rawDstPtr);
      const dstCap = rawDstCap >>> 0;

      if (typeof readCacheSync === "function") {
        const tHit0 = nowMs();
        const cached = readCacheSync(chunkIdx, dstCap);
        if (cached) {
          if (cached.byteLength > dstCap) return -2;
          if (dstPtr + cached.byteLength > memBuf.byteLength) return -1;
          new Uint8Array(memBuf, dstPtr, cached.byteLength).set(cached);
          if (typeof onCacheHit === "function") {
            onCacheHit(cached.byteLength, Math.max(0, nowMs() - tHit0));
          }
          return cached.byteLength;
        }
      }

      const url = typeof resolveUrl === "function" ? resolveUrl(chunkIdx) : null;
      if (!url) return -1;

      const tMiss0 = nowMs();
      if (typeof canSuspend === "function" && canSuspend() && typeof fetchAsync === "function") {
        return (async () => {
          try {
            const data = await fetchAsync(url);
            if (!data) return -1;
            const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
            if (bytes.byteLength > dstCap) return -2;
            const liveBuf = getMemoryBuffer();
            if (!liveBuf || dstPtr + bytes.byteLength > liveBuf.byteLength) {
              return -1;
            }
            new Uint8Array(liveBuf, dstPtr, bytes.byteLength).set(bytes);
            if (typeof onNetworkMiss === "function") {
              onNetworkMiss(bytes.byteLength, Math.max(0, nowMs() - tMiss0), true);
            }
            if (typeof writeCacheSync === "function") {
              try {
                writeCacheSync(chunkIdx, bytes);
              } catch {
                // Best-effort OPFS persistence.
              }
            }
            return bytes.byteLength;
          } catch {
            return -1;
          }
        })();
      }

      if (typeof fetchSync !== "function") return -1;
      const data = fetchSync(url);
      if (!data) return -1;
      const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
      if (bytes.byteLength > dstCap) return -2;
      const liveBuf = getMemoryBuffer();
      if (!liveBuf || dstPtr + bytes.byteLength > liveBuf.byteLength) {
        return -1;
      }
      new Uint8Array(liveBuf, dstPtr, bytes.byteLength).set(bytes);
      if (typeof onNetworkMiss === "function") {
        onNetworkMiss(bytes.byteLength, Math.max(0, nowMs() - tMiss0), false);
      }
      if (typeof writeCacheSync === "function") {
        try {
          writeCacheSync(chunkIdx, bytes);
        } catch {
          // Best-effort OPFS persistence.
        }
      }
      return bytes.byteLength;
    } catch {
      return -1;
    }
  };
}

const PREFERRED_BROWSER_BRANDS = [
  "Google Chrome",
  "Microsoft Edge",
  "Brave",
  "Opera",
  "Vivaldi",
  "Arc",
  "HeadlessChrome",
  "Chromium",
];

function isGreaseBrand(brand) {
  return !brand || /not[._;() -]*a/i.test(brand);
}

function normalizeBrowserBrand(brand) {
  if (brand === "HeadlessChrome") {
    return "Google Chrome";
  }
  return brand;
}

/**
 * Dynamically detect the live browser name and version for guest hardware branding.
 * Uses User-Agent Client Hints (`fullVersionList`) when available, falling back to
 * `navigator.userAgent` parsing, and finally `"WebAssembly 64-bit"`.
 */
export async function detectBrowserChipName(nav = typeof navigator !== "undefined" ? navigator : null) {
  try {
    const uad = nav?.userAgentData;
    if (uad && typeof uad.getHighEntropyValues === "function") {
      const vals = await uad.getHighEntropyValues(["fullVersionList"]);
      const list = Array.isArray(vals?.fullVersionList) ? vals.fullVersionList : [];
      const valid = list.filter(
        (entry) =>
          entry &&
          typeof entry.brand === "string" &&
          typeof entry.version === "string" &&
          entry.version.trim().length > 0 &&
          !isGreaseBrand(entry.brand),
      );
      if (valid.length > 0) {
        let chosen = null;
        for (const pref of PREFERRED_BROWSER_BRANDS) {
          const hit = valid.find((e) => e.brand === pref);
          if (hit) {
            chosen = hit;
            break;
          }
        }
        if (!chosen) chosen = valid[0];
        return `${normalizeBrowserBrand(chosen.brand)} ${chosen.version.trim()}`;
      }
    }
  } catch {
    // Fall through to userAgent string parsing.
  }

  const ua = typeof nav?.userAgent === "string" ? nav.userAgent : "";
  if (ua) {
    const edgeMatch = ua.match(/\bEdg\/([0-9]+(?:\.[0-9]+)*)/);
    if (edgeMatch) return `Microsoft Edge ${edgeMatch[1]}`;
    const operaMatch = ua.match(/\bOPR\/([0-9]+(?:\.[0-9]+)*)/);
    if (operaMatch) return `Opera ${operaMatch[1]}`;
    const chromeMatch = ua.match(/\b(?:HeadlessChrome|Chrome)\/([0-9]+(?:\.[0-9]+)*)/);
    if (chromeMatch) return `Google Chrome ${chromeMatch[1]}`;
    const firefoxMatch = ua.match(/\bFirefox\/([0-9]+(?:\.[0-9]+)*)/);
    if (firefoxMatch) return `Firefox ${firefoxMatch[1]}`;
    const safariMatch = ua.match(/\bVersion\/([0-9]+(?:\.[0-9]+)*)\b.*\bSafari\//);
    if (safariMatch) return `Safari ${safariMatch[1]}`;
  }

  return "WebAssembly 64-bit";
}
