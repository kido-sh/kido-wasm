#!/usr/bin/env node
import assert from "node:assert/strict";
import test from "node:test";

import {
  KIRITO_FEATURE,
  createJspiChunkFetcher,
  detectBrowserChipName,
  probeRuntimeWasmFeatures,
  probeWasmJspi,
  probeWasmRelaxedSimdFma,
  probeWasmWideArithmetic,
  resolveKiritoFeatureMask,
} from "../src/wasm-features.js";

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
  for (let i = 0; i < str.length; i++) bytes.push(str.charCodeAt(i) & 0x7f);
  return [...encodeU32Leb(bytes.length), ...bytes];
}

test("runtime Wasm feature probes return booleans and memoize cleanly", () => {
  const relaxed = probeWasmRelaxedSimdFma();
  const wide = probeWasmWideArithmetic();
  const jspi = probeWasmJspi();
  assert.equal(typeof relaxed, "boolean");
  assert.equal(typeof wide, "boolean");
  assert.equal(typeof jspi, "boolean");

  const probed = probeRuntimeWasmFeatures();
  assert.equal(probed.branchHints, true);
  assert.equal(probed.relaxedSimd, relaxed);
  assert.equal(probed.wideArithmetic, wide);
  assert.equal(probed.jspi, jspi);
  assert.equal(probeRuntimeWasmFeatures(), probed);
});

test("resolveKiritoFeatureMask gates unsupported opcodes and honors overrides", () => {
  const full = { branchHints: true, relaxedSimd: true, wideArithmetic: true, jspi: true };
  assert.equal(
    resolveKiritoFeatureMask(full),
    KIRITO_FEATURE.BRANCH_HINTS | KIRITO_FEATURE.RELAXED_SIMD | KIRITO_FEATURE.WIDE_ARITHMETIC,
  );
  assert.equal(
    resolveKiritoFeatureMask(full, { branchHints: false, relaxedSimd: false, wideArithmetic: false }),
    0,
  );
  assert.equal(
    resolveKiritoFeatureMask(full, { tlbRefill: true }),
    KIRITO_FEATURE.BRANCH_HINTS |
      KIRITO_FEATURE.RELAXED_SIMD |
      KIRITO_FEATURE.WIDE_ARITHMETIC |
      KIRITO_FEATURE.TLB_REFILL,
  );

  // Never enable relaxedSimd or wideArithmetic if runtime probe reported false.
  const minimal = { branchHints: true, relaxedSimd: false, wideArithmetic: false, jspi: false };
  assert.equal(
    resolveKiritoFeatureMask(minimal, { relaxedSimd: true, wideArithmetic: true }),
    KIRITO_FEATURE.BRANCH_HINTS,
  );
});

test("createJspiChunkFetcher returns sync number on OPFS hit and Promise on async JSPI miss", async () => {
  const mem = new WebAssembly.Memory({ initial: 1 });
  const cache = new Map([[7, new Uint8Array([1, 2, 3, 4])]]);
  const events = [];
  let allowSuspend = true;

  const fetcher = createJspiChunkFetcher({
    readCacheSync: (idx) => cache.get(idx) || null,
    writeCacheSync: (idx, bytes) => {
      cache.set(idx, new Uint8Array(bytes));
    },
    resolveUrl: (idx) => `https://example.test/chunks/${idx}.bin`,
    fetchAsync: async (url) => {
      events.push(["async", url]);
      await new Promise((r) => setTimeout(r, 5));
      return new Uint8Array([9, 8, 7, 6, 5]);
    },
    fetchSync: (url) => {
      events.push(["sync", url]);
      return new Uint8Array([42, 43]);
    },
    getMemoryBuffer: () => mem.buffer,
    canSuspend: () => allowSuspend,
    onCacheHit: (len) => events.push(["hit", len]),
    onNetworkMiss: (len, _ms, viaJspi) => events.push(["miss", len, viaJspi]),
  });

  // 1. OPFS hit must return a plain number synchronously (no Promise allocation).
  const hitRes = fetcher(7, 64, 16);
  assert.equal(typeof hitRes, "number");
  assert.equal(hitRes, 4);
  assert.deepEqual(Array.from(new Uint8Array(mem.buffer, 64, 4)), [1, 2, 3, 4]);

  // 2. OPFS miss with JSPI active must return a Promise and persist into OPFS cache.
  const missRes = fetcher(9, 128, 16);
  assert.equal(typeof missRes?.then, "function");
  const missLen = await missRes;
  assert.equal(missLen, 5);
  assert.deepEqual(Array.from(new Uint8Array(mem.buffer, 128, 5)), [9, 8, 7, 6, 5]);
  assert.deepEqual(Array.from(cache.get(9)), [9, 8, 7, 6, 5]);

  // 3. Subsequent read of chunk 9 now hits OPFS synchronously.
  const hit2 = fetcher(9, 256, 16);
  assert.equal(typeof hit2, "number");
  assert.equal(hit2, 5);

  // 4. With JSPI disabled (canSuspend() === false), miss falls back to sync fetch.
  allowSuspend = false;
  const syncMiss = fetcher(11, 320, 16);
  assert.equal(typeof syncMiss, "number");
  assert.equal(syncMiss, 2);
  assert.deepEqual(Array.from(new Uint8Array(mem.buffer, 320, 2)), [42, 43]);

  // 5. Oversized chunk returns -2 cleanly.
  const tooBig = fetcher(9, 400, 3);
  assert.equal(tooBig, -2);

  assert.deepEqual(events, [
    ["hit", 4],
    ["async", "https://example.test/chunks/9.bin"],
    ["miss", 5, true],
    ["hit", 5],
    ["sync", "https://example.test/chunks/11.bin"],
    ["miss", 2, false],
  ]);
});

test("createJspiChunkFetcher integrates live with WebAssembly.Suspending and WebAssembly.promising", async (t) => {
  if (!probeWasmJspi()) {
    t.skip("JSPI unavailable in this runtime");
    return;
  }
  const mem = new WebAssembly.Memory({ initial: 1 });
  const cache = new Map([[1, new Uint8Array([0x10, 0x20, 0x30])]]);
  let suspending = false;

  const rawFetch = createJspiChunkFetcher({
    readCacheSync: (idx) => cache.get(idx) || null,
    writeCacheSync: (idx, bytes) => cache.set(idx, new Uint8Array(bytes)),
    resolveUrl: (idx) => `https://example.test/chunks/${idx}.bin`,
    fetchAsync: async () => {
      await new Promise((r) => setTimeout(r, 2));
      return new Uint8Array([0xAA, 0xBB, 0xCC, 0xDD]);
    },
    fetchSync: () => null,
    getMemoryBuffer: () => mem.buffer,
    canSuspend: () => suspending,
  });

  // Minimal Wasm module: imports (memory, fetch(idx, dst, cap)->i32), exports read_chunk(idx)->i32
  const typeSec = encodeSection(1, [
    2,
    0x60, 3, 0x7f, 0x7f, 0x7f, 1, 0x7f,
    0x60, 1, 0x7f, 1, 0x7f,
  ]);
  const impSec = encodeSection(2, [
    2,
    ...encodeName("env"), ...encodeName("memory"), 0x02, 0x00, 1,
    ...encodeName("env"), ...encodeName("fetch"), 0x00, 0,
  ]);
  const funcSec = encodeSection(3, [1, 1]);
  const expSec = encodeSection(7, [1, ...encodeName("read_chunk"), 0x00, 1]);
  const body = [
    0,
    0x20, 0, // idx
    0x41, 0xC0, 0x00, // dst = 64 (signed LEB128)
    0x41, 32, // cap = 32
    0x10, 0, // call fetch
    0x0b,
  ];
  const codeSec = encodeSection(10, [1, ...encodeU32Leb(body.length), ...body]);
  const wasm = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...typeSec, ...impSec, ...funcSec, ...expSec, ...codeSec,
  ]);

  const mod = new WebAssembly.Module(wasm);
  const inst = new WebAssembly.Instance(mod, {
    env: {
      memory: mem,
      fetch: new WebAssembly.Suspending(rawFetch),
    },
  });
  const readChunkAsync = WebAssembly.promising(inst.exports.read_chunk);

  suspending = true;
  try {
    const nHit = await readChunkAsync(1);
    assert.equal(nHit, 3);
    assert.deepEqual(Array.from(new Uint8Array(mem.buffer, 64, 3)), [0x10, 0x20, 0x30]);

    const nMiss = await readChunkAsync(2);
    assert.equal(nMiss, 4);
    assert.deepEqual(Array.from(new Uint8Array(mem.buffer, 64, 4)), [0xAA, 0xBB, 0xCC, 0xDD]);
  } finally {
    suspending = false;
  }
});

test("detectBrowserChipName resolves Client Hints fullVersionList and userAgent fallbacks", async () => {
  const chromeChip = await detectBrowserChipName({
    userAgentData: {
      async getHighEntropyValues(keys) {
        assert.deepEqual(keys, ["fullVersionList"]);
        return {
          fullVersionList: [
            { brand: "Not/A)Brand", version: "8.0.0.0" },
            { brand: "Chromium", version: "159.0.7200.12" },
            { brand: "Google Chrome", version: "159.0.7200.12" },
          ],
        };
      },
    },
    userAgent: "Mozilla/5.0 Chrome/159.0.0.0 Safari/537.36",
  });
  assert.equal(chromeChip, "Google Chrome 159.0.7200.12");

  const headlessChip = await detectBrowserChipName({
    userAgentData: {
      async getHighEntropyValues() {
        return {
          fullVersionList: [
            { brand: "HeadlessChrome", version: "159.0.7200.5" },
          ],
        };
      },
    },
  });
  assert.equal(headlessChip, "Google Chrome 159.0.7200.5");

  const edgeChip = await detectBrowserChipName({
    userAgent: "Mozilla/5.0 Chrome/135.0.0.0 Safari/537.36 Edg/135.0.3179.54",
  });
  assert.equal(edgeChip, "Microsoft Edge 135.0.3179.54");

  const safariChip = await detectBrowserChipName({
    userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/19.3 Safari/605.1.15",
  });
  assert.equal(safariChip, "Safari 19.3");

  const firefoxChip = await detectBrowserChipName({
    userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:138.0) Gecko/20100101 Firefox/138.0",
  });
  assert.equal(firefoxChip, "Firefox 138.0");

  const fallbackChip = await detectBrowserChipName({});
  assert.equal(fallbackChip, "WebAssembly 64-bit");
});
