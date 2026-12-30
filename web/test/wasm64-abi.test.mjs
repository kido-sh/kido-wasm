import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  WASM64_DEFAULT_RAM_MIB,
  WASM64_PTR_EXPORT_SCHEMA,
  alignDownPtr,
  alignUpPtr,
  applyWasmAbiToUrl,
  computeWasmAbiToggleState,
  probeWasmMemory64Shared,
  resolveInitialWasmAbi,
  selectWasm64SnapshotEntry,
  supportsWasm64SharedMemory,
  tableGrow,
  tableLength,
  tableSet,
  toPtr,
  toWasmPtrArg,
  wrapWasmExports,
} from "../src/wasm64-abi.js";
import { MipsHudController, formatRamLabel, parseRamParam } from "../src/mips-hud.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PUBLIC_DIR = path.resolve(__dirname, "../public");

function readUleb(bytes, state) {
  let result = 0;
  let shift = 0;
  while (true) {
    const b = bytes[state.pos++];
    result |= (b & 0x7f) << shift;
    if ((b & 0x80) === 0) return result >>> 0;
    shift += 7;
  }
}

function readUleb64(bytes, state) {
  let result = 0n;
  let shift = 0n;
  while (true) {
    const b = bytes[state.pos++];
    result |= BigInt(b & 0x7f) << shift;
    if ((b & 0x80) === 0) return result;
    shift += 7n;
  }
}

function parseWasmExportSignatures(bytes) {
  const state = { pos: 8 };
  const types = [];
  const funcTypeIndices = [];
  const exportsMap = new Map();

  while (state.pos < bytes.length) {
    const secId = bytes[state.pos++];
    const secLen = readUleb(bytes, state);
    const end = state.pos + secLen;

    if (secId === 1) {
      const count = readUleb(bytes, state);
      for (let i = 0; i < count; i++) {
        assert.equal(bytes[state.pos++], 0x60);
        const pCount = readUleb(bytes, state);
        const params = [];
        for (let p = 0; p < pCount; p++) params.push(bytes[state.pos++]);
        const rCount = readUleb(bytes, state);
        const results = [];
        for (let r = 0; r < rCount; r++) results.push(bytes[state.pos++]);
        types.push({ params, results });
      }
    } else if (secId === 2) {
      const count = readUleb(bytes, state);
      for (let i = 0; i < count; i++) {
        const mLen = readUleb(bytes, state);
        state.pos += mLen;
        const nLen = readUleb(bytes, state);
        state.pos += nLen;
        const kind = bytes[state.pos++];
        if (kind === 0x00) {
          funcTypeIndices.push(readUleb(bytes, state));
        } else if (kind === 0x01) {
          state.pos++; // elem type
          const flags = bytes[state.pos++];
          readUleb64(bytes, state);
          if (flags & 1) readUleb64(bytes, state);
        } else if (kind === 0x02) {
          const flags = bytes[state.pos++];
          readUleb64(bytes, state);
          if (flags & 1) readUleb64(bytes, state);
        } else if (kind === 0x03) {
          state.pos += 2;
        }
      }
    } else if (secId === 3) {
      const count = readUleb(bytes, state);
      for (let i = 0; i < count; i++) {
        funcTypeIndices.push(readUleb(bytes, state));
      }
    } else if (secId === 7) {
      const count = readUleb(bytes, state);
      for (let i = 0; i < count; i++) {
        const nLen = readUleb(bytes, state);
        const name = new TextDecoder().decode(bytes.subarray(state.pos, state.pos + nLen));
        state.pos += nLen;
        const kind = bytes[state.pos++];
        const idx = readUleb(bytes, state);
        if (kind === 0x00) {
          exportsMap.set(name, types[funcTypeIndices[idx]]);
        }
      }
    }
    state.pos = end;
  }
  return exportsMap;
}

test("toPtr, alignUpPtr, alignDownPtr preserve >4 GiB addresses losslessly", () => {
  const fiveGib = 5 * 1024 * 1024 * 1024;
  assert.equal(toPtr(BigInt(fiveGib) + 23n), fiveGib + 23);
  assert.equal(toPtr(-1), 0xffffffff);
  assert.equal(alignUpPtr(fiveGib + 1, 16), fiveGib + 16);
  assert.equal(alignUpPtr(fiveGib + 16, 16), fiveGib + 16);
  assert.equal(alignDownPtr(fiveGib + 31, 16), fiveGib + 16);
  assert.equal(toWasmPtrArg(fiveGib + 64, true), BigInt(fiveGib + 64));
  assert.equal(toWasmPtrArg(0x80000010, false), 0x80000010);
});

test("wrapWasmExports marshals wasm64 pointers/usize while staying zero-overhead on wasm32", () => {
  const fiveGib = 5n * 1024n * 1024n * 1024n;
  const mockRaw = {
    wasm_alloc(n) {
      assert.equal(typeof n, "bigint");
      return fiveGib + n;
    },
    wasm_dealloc(ptr, len) {
      assert.equal(typeof ptr, "bigint");
      assert.equal(typeof len, "bigint");
      return 0;
    },
    vm_kirito_page_hash() {
      return 0xdeadbeefcafebaben;
    },
  };
  assert.equal(wrapWasmExports(mockRaw, false), mockRaw);
  const wrapped = wrapWasmExports(mockRaw, true);
  const p = wrapped.wasm_alloc(128);
  assert.equal(typeof p, "number");
  assert.equal(p, Number(fiveGib) + 128);
  assert.equal(wrapped.wasm_dealloc(p, 128), 0);
  assert.equal(wrapped.vm_kirito_page_hash(), 0xdeadbeefcafebaben);
});

test("probeWasmMemory64Shared and table64 helpers pass in Node V8", () => {
  assert.equal(probeWasmMemory64Shared(), true);
  const tbl = new WebAssembly.Table({ element: "anyfunc", initial: 2n, address: "i64" });
  const base = tableGrow(tbl, 4, true);
  assert.equal(base, 2);
  assert.equal(tableLength(tbl), 6);
  tableSet(tbl, 3, null, true);
});

test("parseRamParam and formatRamLabel support >4 GiB wasm64 RAM sizes while keeping wasm32 intact", () => {
  assert.equal(parseRamParam(""), 512);
  assert.equal(parseRamParam("?ram=1024"), 1024);
  assert.equal(parseRamParam("?ram=2g"), 2046);
  assert.equal(parseRamParam("?ram=4g"), 4096);
  assert.equal(parseRamParam("?ram=4096"), 4096);
  assert.equal(parseRamParam("?ram=6g"), 6144);
  assert.equal(parseRamParam("?ram=8g"), 8192);
  assert.equal(parseRamParam("?ram=12g"), 12288);
  assert.equal(formatRamLabel(512), "512 MiB");
  assert.equal(formatRamLabel(2046), "2 GiB");
  assert.equal(formatRamLabel(4096), "4 GiB");
  assert.equal(formatRamLabel(6144), "6 GiB");
  assert.equal(formatRamLabel(8192), "8 GiB");
});

test("supportsWasm64SharedMemory cleanly returns false on unsupported browsers with zero errors", () => {
  assert.equal(supportsWasm64SharedMemory(null), false);
  assert.equal(supportsWasm64SharedMemory({}), false);
  // Missing BigInt
  assert.equal(
    supportsWasm64SharedMemory({
      WebAssembly: { Memory: class {} },
      SharedArrayBuffer,
    }),
    false,
  );
  // Memory64 constructor throws TypeError/RangeError (Safari < 27 / older browsers)
  assert.equal(
    supportsWasm64SharedMemory({
      BigInt,
      SharedArrayBuffer,
      WebAssembly: {
        Memory: function Memory() {
          throw new TypeError("memory64 address: 'i64' unsupported");
        },
      },
    }),
    false,
  );
  // Returns non-shared ArrayBuffer
  assert.equal(
    supportsWasm64SharedMemory({
      BigInt,
      SharedArrayBuffer,
      WebAssembly: {
        Memory: function Memory() {
          this.buffer = new ArrayBuffer(65536);
        },
      },
    }),
    false,
  );
  // Live Node V8 runtime supports shared Memory64
  assert.equal(supportsWasm64SharedMemory(globalThis), true);
});

test("resolveInitialWasmAbi, applyWasmAbiToUrl, and computeWasmAbiToggleState sync UI and URL cleanly", () => {
  // Unsupported browser gracefully downgrades even when URL asks for wasm64=1&ram=6144
  assert.deepEqual(
    resolveInitialWasmAbi({
      search: "?wasm64=1&ram=6144",
      supported: false,
      parsedRamMib: 6144,
    }),
    { wasm64: false, ramMib: 2046, fallbackFromUnsupported: true },
  );

  // Supported browser with ?wasm64=1 defaults to 6 GiB (6144 MiB)
  assert.deepEqual(
    resolveInitialWasmAbi({
      search: "?wasm64=1",
      supported: true,
      parsedRamMib: 512,
    }),
    { wasm64: true, ramMib: WASM64_DEFAULT_RAM_MIB, fallbackFromUnsupported: false },
  );

  // Supported browser with explicit ?ram=8192 enables Wasm64 automatically
  assert.deepEqual(
    resolveInitialWasmAbi({
      search: "?ram=8192",
      supported: true,
      parsedRamMib: 8192,
    }),
    { wasm64: true, ramMib: 8192, fallbackFromUnsupported: false },
  );

  // Supported browser default stays Wasm32 512 MiB
  assert.deepEqual(
    resolveInitialWasmAbi({
      search: "",
      supported: true,
      parsedRamMib: 512,
    }),
    { wasm64: false, ramMib: 512, fallbackFromUnsupported: false },
  );

  // URL synchronization round-trip
  const url64 = applyWasmAbiToUrl("https://play.kido.sh/?cpus=8", {
    wasm64: true,
    ramMib: 6144,
  });
  assert.equal(url64, "https://play.kido.sh/?cpus=8&wasm64=1&ram=6144");
  const url32 = applyWasmAbiToUrl(url64, { wasm64: false, ramMib: 512 });
  assert.equal(url32, "https://play.kido.sh/?cpus=8");

  // UI toggle state hidden/disabled when unsupported
  const offUi = computeWasmAbiToggleState({ supported: false, wasm64: true });
  assert.equal(offUi.visible, false);
  assert.equal(offUi.wasm64Disabled, true);
  assert.equal(offUi.activeAbi, "wasm32");

  // UI toggle state visible & active when supported
  const onUi = computeWasmAbiToggleState({
    supported: true,
    wasm64: true,
    active: true,
    ramMib: 6144,
    maxPages: 262144,
  });
  assert.equal(onUi.visible, true);
  assert.equal(onUi.wasm64Disabled, false);
  assert.equal(onUi.activeAbi, "wasm64");
  assert.ok(onUi.noteText.includes("6 GiB"));
  assert.ok(onUi.noteText.includes("16 GiB SAB"));
});

test("selectWasm64SnapshotEntry resolves exact 6 GiB snapshot or falls back gracefully", () => {
  const manifest = {
    ramSnapshots: {
      "512m-8c": { path: "snapshot-512m-8c.kwsn", cpus: 8, ramMib: 512, compression: "deflate" },
      "6144m-8c": { path: "snapshot-6144m-8c.kwsn", cpus: 8, ramMib: 6144, compression: "zstd" },
    },
  };
  const exact = selectWasm64SnapshotEntry({
    manifest,
    requestedRamMib: 6144,
    targetCpus: 8,
    isAuto: false,
  });
  assert.equal(exact?.path, "snapshot-6144m-8c.kwsn");
  assert.equal(exact?.cpus, 8);
  assert.equal(exact?.ramMib, 6144);

  const autoMatch = selectWasm64SnapshotEntry({
    manifest,
    requestedRamMib: 6144,
    targetCpus: 16,
    isAuto: true,
  });
  assert.equal(autoMatch?.path, "snapshot-6144m-8c.kwsn");

  const missingExplicit = selectWasm64SnapshotEntry({
    manifest,
    requestedRamMib: 6144,
    targetCpus: 4,
    isAuto: false,
  });
  assert.equal(missingExplicit, null);

  const missingManifest = selectWasm64SnapshotEntry({
    manifest: { ramSnapshots: { "512m-8c": { path: "s.kwsn", cpus: 8, ramMib: 512 } } },
    requestedRamMib: 6144,
    targetCpus: 8,
    isAuto: true,
  });
  assert.equal(missingManifest, null);
});

test("MipsHudController hides/disables Wasm64 toggle when unsupported and switches cleanly when supported", () => {
  function makeBtn(attrs = {}) {
    const listeners = new Map();
    const classes = new Set();
    return {
      dataset: { ...attrs },
      hidden: false,
      disabled: false,
      title: "",
      attrs: {},
      classList: {
        toggle(cls, on) {
          if (on) classes.add(cls);
          else classes.delete(cls);
        },
        contains(cls) {
          return classes.has(cls);
        },
      },
      setAttribute(k, v) {
        this.attrs[k] = v;
      },
      addEventListener(ev, fn) {
        listeners.set(ev, fn);
      },
      click() {
        listeners.get("click")?.();
      },
    };
  }

  const abiSection = { hidden: true };
  const abiNote = { textContent: "" };
  const btn32 = makeBtn({ wasmAbi: "wasm32" });
  const btn64 = makeBtn({ wasmAbi: "wasm64" });
  const ram512 = makeBtn({ ram: "512" });
  const ram6g = makeBtn({ ram: "6144" });
  ram6g.hidden = true;
  const ramSelector = {
    classes: new Set(),
    classList: {
      toggle(cls, on) {
        if (on) ramSelector.classes.add(cls);
        else ramSelector.classes.delete(cls);
      },
    },
  };

  const root = {
    hidden: false,
    querySelector(sel) {
      if (sel === "#hud-wasm-abi-section") return abiSection;
      if (sel === "#hud-wasm-abi-note") return abiNote;
      if (sel === "#hud-ram-selector") return ramSelector;
      return null;
    },
    querySelectorAll(sel) {
      if (sel === ".hud-abi-btn") return [btn32, btn64];
      if (sel === ".hud-ram-btn") return [ram512, ram6g];
      return [];
    },
  };

  const picked = [];
  const hud = new MipsHudController({
    root,
    onSelectWasmAbi: (use64) => picked.push(use64),
  });

  // Unsupported browser: section hidden, Wasm64 button disabled, clicks ignored
  hud.setWasmAbiPlan({ supported: false, wasm64: false });
  hud.setRamPlan({ selectedRamMib: 512, maxGuestRamMib: 2046, availableRamMibs: [512], wasm64Supported: false });
  assert.equal(abiSection.hidden, true);
  assert.equal(btn64.disabled, true);
  assert.equal(ram6g.hidden, true);
  btn64.click();
  assert.deepEqual(picked, []);

  // Supported browser: section shown, Wasm64 clickable, 6G button shown
  hud.setWasmAbiPlan({ supported: true, wasm64: true, active: true, activeRamMib: 6144, maxPages: 262144 });
  hud.setRamPlan({ selectedRamMib: 6144, maxGuestRamMib: 12288, availableRamMibs: [512, 6144], wasm64Supported: true });
  assert.equal(abiSection.hidden, false);
  assert.equal(btn64.disabled, false);
  assert.equal(btn64.classList.contains("is-active"), true);
  assert.equal(btn32.classList.contains("is-active"), false);
  assert.equal(ram6g.hidden, false);
  assert.equal(ram6g.classList.contains("is-active"), true);
  btn32.click();
  btn64.click();
  assert.deepEqual(picked, [false, true]);
});

test("kido_wasm_entry_smp64.wasm instantiates on shared memory64 and inspects 6 GiB Zstd KWSN header", () => {
  const p64 = path.join(PUBLIC_DIR, "kido_wasm_entry_smp64.wasm");
  if (!fs.existsSync(p64)) return;
  const wasmBytes = fs.readFileSync(p64);
  const mem = new WebAssembly.Memory({
    initial: 256n,
    maximum: 131072n, // 8 GiB SAB
    shared: true,
    address: "i64",
  });
  const mod = new WebAssembly.Module(wasmBytes);
  const inst = new WebAssembly.Instance(mod, {
    env: {
      memory: mem,
      host_fetch_disk_chunk: () => -1,
      host_fetch_ram_chunk: () => -1,
      host_sync_disk_read: () => -1,
      host_sync_disk_write: () => -1,
      host_sync_disk_flush: () => 0,
      host_extra_disk_read: () => -1,
      host_extra_disk_write: () => -1,
      host_extra_disk_flush: () => 0,
      host_now_ms: () => 0,
    },
  });
  const exports = wrapWasmExports(inst.exports, true);
  assert.equal(exports.vm_is_wasm64_build(), 1);
  assert.equal(exports.vm_is_smp_build(), 1);
  assert.equal(exports.vm_max_ram_mib(), 12288);
  assert.equal(exports.vm_configure_sync_disk(42949672960n, 0), 0);
  assert.equal(exports.vm_uefi_reset(), 0);

  // Build a minimal 56-byte KWSN v2 Zstd header declaring 6 GiB guest RAM (0x1_8000_0000)
  // and verify vm_snapshot_inspect_version accepts it cleanly in wasm64.
  const hdr = new Uint8Array(64);
  const dv = new DataView(hdr.buffer);
  hdr.set([0x4b, 0x57, 0x53, 0x4e], 0); // "KWSN"
  dv.setUint32(4, 2, true); // version = 2
  dv.setUint32(8, 0, true); // flags
  hdr[12] = 3; // SnapshotCompression::Zstd
  dv.setBigUint64(16, 0x4000_0000n, true); // RAM_BASE
  dv.setBigUint64(24, 6n * 1024n * 1024n * 1024n, true); // 6 GiB ram_size
  dv.setBigUint64(32, 4096n, true); // uncompressed_len
  dv.setBigUint64(40, 8n, true); // compressed_len (matches 64 - 56 = 8)

  const ptr = exports.wasm_alloc(hdr.byteLength);
  assert.ok(ptr > 0);
  new Uint8Array(mem.buffer, ptr, hdr.byteLength).set(hdr);
  const version = exports.vm_snapshot_inspect_version(ptr, hdr.byteLength);
  exports.wasm_dealloc(ptr, hdr.byteLength);
  assert.equal(version, 2);
});

test("WASM64_PTR_EXPORT_SCHEMA matches every wasm32->wasm64 widened export in kido_wasm_entry_smp64.wasm", () => {
  const p32 = path.join(PUBLIC_DIR, "kido_wasm_entry_smp.wasm");
  const p64 = path.join(PUBLIC_DIR, "kido_wasm_entry_smp64.wasm");
  if (!fs.existsSync(p32) || !fs.existsSync(p64)) {
    return;
  }
  const exp32 = parseWasmExportSignatures(fs.readFileSync(p32));
  const exp64 = parseWasmExportSignatures(fs.readFileSync(p64));
  const RAW_ONLY = new Set([
    "jit_slow_load",
    "jit_slow_store",
    "jit_slow_load_v128",
    "jit_slow_store_v128",
    "jit_interp_one",
    "jit_dc_zva",
    "jit_tlb_refill",
  ]);

  for (const [name, sig64] of exp64.entries()) {
    if (RAW_ONLY.has(name)) continue;
    const sig32 = exp32.get(name);
    if (!sig32) continue;

    const widenedArgs = [];
    for (let i = 0; i < sig64.params.length; i++) {
      if (sig32.params[i] === 0x7f && sig64.params[i] === 0x7e) {
        widenedArgs.push(i);
      }
    }
    const widenedRet = sig32.results[0] === 0x7f && sig64.results[0] === 0x7e;
    if (widenedArgs.length > 0 || widenedRet) {
      const entry = WASM64_PTR_EXPORT_SCHEMA[name];
      assert.ok(entry, `Missing ${name} in WASM64_PTR_EXPORT_SCHEMA (args=${widenedArgs}, ret=${widenedRet})`);
      assert.deepEqual(entry[0], widenedArgs, `Widened arg mismatch for ${name}`);
      assert.equal(entry[1], widenedRet, `Widened return mismatch for ${name}`);
    }
  }
});
