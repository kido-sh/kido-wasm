/**
 * WebAssembly Memory64 (`wasm64` + `table64` + `shared: true`) feature probe
 * and zero-overhead JS <-> Wasm64 pointer/`usize` ABI marshaling helpers.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Schema of `kido_wasm_entry` exports whose parameters or return value change
 * from `i32` (`wasm32`) to `i64` (`wasm64`) because they use Rust `usize` or raw pointers.
 *
 * Format: `[ptrArgIndices, returnsPtrOrUsize]`
 * (Note: `u64` arguments/returns such as `pa`, `va`, `handle`, `vm_kirito_page_hash`,
 * and `vm_metal_reset_gen` are already `BigInt` on both `wasm32` and `wasm64`.)
 */
export const WASM64_PTR_EXPORT_SCHEMA = Object.freeze({
  __wasm_init_tls: [[0], false],
  wasm_alloc: [[0], true],
  wasm_dealloc: [[0, 1], false],
  vm_snapshot_inspect_version: [[0, 1], false],
  vm_last_error_ptr: [[], true],
  vm_last_error_len: [[], true],
  vm_configure_disk: [[3, 4], false],
  vm_configure_metal: [[1, 2], false],
  vm_load_uefi_firmware: [[0, 1], false],
  vm_load_uefi_vars: [[0, 1], false],
  vm_set_uefi_processor_name: [[0, 1], false],
  vm_boot_uefi: [[2, 3], false],
  vm_ramfb_info: [[0], false],
  vm_restore_snapshot: [[0, 1], false],
  vm_cold_boot: [[2, 3, 4, 5, 7, 8, 9, 10], false],
  vm_ram_cas_table_ptr: [[], true],
  vm_ram_cas_table_len: [[], true],
  vm_ram_missing_table_ptr: [[], true],
  vm_ram_missing_table_len: [[], true],
  vm_ram_inject_chunk: [[1, 2], false],
  vm_ram_pager_stats: [[0], false],
  vm_drain_console: [[], true],
  vm_console_ptr: [[], true],
  vm_push_console_input: [[0, 1], false],
  vm_stats: [[0], false],
  vm_net_drain_wisp: [[], true],
  vm_net_wisp_ptr: [[], true],
  vm_net_push_wisp: [[0, 1], false],
  vm_metal_shm_ptr: [[], true],
  vm_metal_shm_len: [[], true],
  vm_metal_take_req: [[], true],
  vm_metal_req_ptr: [[], true],
  vm_metal_complete_req: [[4, 5], false],
  vm_metal_set_host_checkpoint: [[0, 1], false],
  vm_metal_host_checkpoint_ptr: [[], true],
  vm_metal_host_checkpoint_len: [[], true],
  vm_metal_push_input_events: [[0, 1], false],
  vm_metal_register_library: [[1, 2], false],
  vm_metal_get_library_len: [[], true],
  vm_metal_get_library_ptr: [[], true],
  vm_metal_compile_library_kernel: [[1, 2, 6, 7], false],
  vm_metal_compile_library_kernel_grid: [[1, 2, 6, 7], false],
  vm_metal_compile_library_shader: [[1, 2, 4, 5], false],
  vm_metal_compile_library_shader_with_varyings: [[1, 2, 4, 5, 6, 7], false],
  vm_metal_list_metallib_kernels: [[0, 1], false],
  vm_metal_compile_metallib: [[0, 1, 2, 3, 7, 8], false],
  vm_metal_compile_out_ptr: [[], true],
  vm_snapshot_chunk_count: [[], true],
  vm_snapshot_chunk_ptr: [[0], true],
  vm_snapshot_chunk_len: [[0], true],
  vm_transcode_snapshot_raw: [[0, 1], false],
  vm_snapshot_ptr: [[], true],
  vm_snapshot_len: [[], true],
  vm_snapshot_parallel_meta: [[0], false],
  vm_restore_snapshot_parallel_begin: [[0, 1, 2, 3, 4, 5, 6], false],
  vm_smp_wake_futex_ptr: [[], true],
  vm_smp_stats: [[0], false],
  vm_kirito_compile_page: [[2], false],
  vm_kirito_snapshot_page: [[3], false],
  vm_kirito_out_ptr: [[], true],
  vm_kirito_entries_ptr: [[], true],
  vm_jit_get_cpu_state_ptr: [[], true],
  vm_jit_poll_compile_request: [[0, 1, 2, 3], false],
  vm_jit_register_compiled_page_entries: [[3], false],
  vm_smp_jit_register_vcpu_page: [[5], false],
  vm_jit_poll_invalidations: [[0], false],
  vm_jit_poll_invalidations_with_epochs: [[0], false],
  vm_jit_stats: [[0], false],
  vm_jit_probe_slot: [[1], false],
});

/**
 * Convert a Wasm32 (`i32` Number) or Wasm64 (`i64` BigInt / Number) pointer or byte length
 * into a lossless unsigned JS `Number` (exact up to `Number.MAX_SAFE_INTEGER` = 8 PiB).
 */
export function toPtr(val) {
  if (typeof val === "bigint") {
    return Number(BigInt.asUintN(64, val));
  }
  const n = Number(val);
  if (!Number.isFinite(n)) return 0;
  return n < 0 ? n >>> 0 : Math.trunc(n);
}

/**
 * Convert a JS `Number` or `BigInt` linear-memory pointer into the argument representation
 * expected by `wasm32` (`u32` Number) or `wasm64` (`i64` BigInt).
 */
export function toWasmPtrArg(val, isWasm64) {
  if (isWasm64) {
    return typeof val === "bigint" ? val : BigInt(Math.trunc(Number(val) || 0));
  }
  return typeof val === "bigint" ? Number(val) >>> 0 : (Number(val) || 0) >>> 0;
}

/**
 * Align `ptr` up to a power-of-two `align` without 32-bit bitwise truncation (safe > 4 GiB).
 */
export function alignUpPtr(ptr, align) {
  const a = Math.max(1, Math.trunc(Number(align) || 1));
  const p = toPtr(ptr);
  return Math.ceil(p / a) * a;
}

/**
 * Align `ptr` down to a power-of-two `align` without 32-bit bitwise truncation (safe > 4 GiB).
 */
export function alignDownPtr(ptr, align) {
  const a = Math.max(1, Math.trunc(Number(align) || 1));
  const p = toPtr(ptr);
  return Math.floor(p / a) * a;
}

export function tableGrow(table, delta, isWasm64) {
  const res = table.grow(isWasm64 ? BigInt(delta >>> 0) : (delta >>> 0));
  return toPtr(res);
}

export function tableSet(table, slot, fn, isWasm64) {
  table.set(isWasm64 ? BigInt(toPtr(slot)) : (toPtr(slot) >>> 0), fn);
}

export function tableLength(table) {
  return table ? toPtr(table.length) : 0;
}

export function setStackPointer(rawExports, stackTop, isWasm64) {
  if (!rawExports?.__stack_pointer) return;
  rawExports.__stack_pointer.value = toWasmPtrArg(stackTop, isWasm64);
}

export function initWasmTls(rawExports, tlsPtr, isWasm64) {
  if (typeof rawExports?.__wasm_init_tls !== "function") return;
  rawExports.__wasm_init_tls(toWasmPtrArg(tlsPtr, isWasm64));
}

/**
 * Wrap `rawExports` so JS callers can pass/receive safe `Number` pointers uniformly across
 * `wasm32` and `wasm64`. Returns `rawExports` untouched on `wasm32` (zero overhead).
 *
 * Keep `rawExports` separately when populating `jitEnvImports` so Kirito Wasm-to-Wasm calls
 * remain direct native calls with zero JS wrapper overhead.
 */
export function wrapWasmExports(rawExports, isWasm64) {
  if (!isWasm64 || !rawExports) {
    return rawExports;
  }
  const wrapped = Object.create(null);
  for (const key of Object.keys(rawExports)) {
    const val = rawExports[key];
    const spec = Object.prototype.hasOwnProperty.call(WASM64_PTR_EXPORT_SCHEMA, key)
      ? WASM64_PTR_EXPORT_SCHEMA[key]
      : null;
    if (!spec || typeof val !== "function") {
      wrapped[key] = val;
      continue;
    }
    const [ptrArgIndices, returnsPtr] = spec;
    if (ptrArgIndices.length === 0) {
      wrapped[key] = returnsPtr
        ? (...args) => toPtr(val(...args))
        : val;
    } else {
      wrapped[key] = (...args) => {
        const next = args.slice();
        for (let i = 0; i < ptrArgIndices.length; i++) {
          const idx = ptrArgIndices[i];
          if (idx < next.length) {
            const a = next[idx];
            next[idx] = typeof a === "bigint" ? a : BigInt(Math.trunc(Number(a) || 0));
          }
        }
        const res = val(...next);
        return returnsPtr ? toPtr(res) : res;
      };
    }
  }
  return wrapped;
}

/**
 * Default guest RAM size (6 GiB) when toggling into Wasm64 mode.
 */
export const WASM64_DEFAULT_RAM_MIB = 6144;

/**
 * Lightweight 5-line runtime feature probe for shared WebAssembly Memory64 (`address: "i64"`).
 * Safely returns `false` with zero errors on browsers lacking `BigInt`, `SharedArrayBuffer`,
 * or `memory64`.
 */
export function supportsWasm64SharedMemory(env = globalThis) {
  try {
    if (!env || typeof env.BigInt !== "function" || typeof env.WebAssembly?.Memory !== "function") return false;
    const one = env.BigInt(1);
    const mem = new env.WebAssembly.Memory({ initial: one, maximum: one, address: "i64", shared: true });
    return typeof env.SharedArrayBuffer === "function" && mem.buffer instanceof env.SharedArrayBuffer;
  } catch {
    return false;
  }
}

/**
 * Probe whether this JS runtime supports shared WebAssembly Memory64 (`address: "i64"`,
 * `shared: true`) AND Table64 (`funcref` table with `i64` index).
 */
export function probeWasmMemory64Shared() {
  try {
    if (!supportsWasm64SharedMemory(globalThis)) {
      return false;
    }
    const mem = new WebAssembly.Memory({
      initial: 1n,
      maximum: 2n,
      shared: true,
      address: "i64",
    });
    if (!(mem.buffer instanceof SharedArrayBuffer)) {
      return false;
    }
    // Validate a minimal module importing shared memory64 (0x07) + table64 (0x04)
    // and performing a 64-bit indexed i32.load.
    const impPayload = [
      2,
      3, 0x65, 0x6e, 0x76, 6, 0x6d, 0x65, 0x6d, 0x6f, 0x72, 0x79, 0x02, 0x07, 1, 2,
      3, 0x65, 0x6e, 0x76, 1, 0x74, 0x01, 0x70, 0x04, 0,
    ];
    const body = [0, 0x20, 0, 0x28, 2, 0, 0x0b];
    const bytes = new Uint8Array([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
      1, 6, 1, 0x60, 1, 0x7e, 1, 0x7f,
      2, impPayload.length, ...impPayload,
      3, 2, 1, 0,
      7, 5, 1, 1, 0x66, 0x00, 0,
      10, body.length + 2, 1, body.length, ...body,
    ]);
    if (!WebAssembly.validate(bytes)) {
      return false;
    }
    const tbl = new WebAssembly.Table({
      element: "anyfunc",
      initial: 1n,
      address: "i64",
    });
    const mod = new WebAssembly.Module(bytes);
    const inst = new WebAssembly.Instance(mod, { env: { memory: mem, t: tbl } });
    return inst.exports.f(0n) === 0;
  } catch {
    return false;
  }
}

/**
 * Resolve initial Wasm32 vs Wasm64 ABI and guest RAM size from URL search params and
 * runtime feature support. Gracefully downgrades to Wasm32 on unsupported browsers.
 */
export function resolveInitialWasmAbi({
  search = "",
  supported = false,
  parsedRamMib = 512,
  defaultWasm64RamMib = WASM64_DEFAULT_RAM_MIB,
} = {}) {
  const params = new URLSearchParams(search || "");
  const rawWasm64 = String(params.get("wasm64") || "").trim().toLowerCase();
  const explicitWasm64 = rawWasm64 === "1" || rawWasm64 === "true";
  const explicitWasm32 = rawWasm64 === "0" || rawWasm64 === "false";
  const hasExplicitRam = params.has("ram");
  const ram = Math.max(512, Math.floor(Number(parsedRamMib) || 512));
  const requestedWasm64 = !explicitWasm32 && (explicitWasm64 || ram > 2046);

  if (!supported) {
    return {
      wasm64: false,
      ramMib: ram > 2046 ? 2046 : ram,
      fallbackFromUnsupported: requestedWasm64,
    };
  }
  if (requestedWasm64) {
    return {
      wasm64: true,
      ramMib: hasExplicitRam ? ram : defaultWasm64RamMib,
      fallbackFromUnsupported: false,
    };
  }
  return {
    wasm64: false,
    ramMib: ram > 2046 ? 2046 : ram,
    fallbackFromUnsupported: false,
  };
}

/**
 * Sync `?wasm64` and `?ram` URL search parameters for Wasm32 <-> Wasm64 switches.
 */
export function applyWasmAbiToUrl(href, { wasm64 = false, ramMib = 512 } = {}) {
  const url = new URL(href);
  const ram = Math.max(512, Math.floor(Number(ramMib) || 512));
  if (wasm64) {
    url.searchParams.set("wasm64", "1");
    url.searchParams.set("ram", String(ram));
  } else {
    url.searchParams.delete("wasm64");
    if (ram === 512) {
      url.searchParams.delete("ram");
    } else {
      url.searchParams.set("ram", String(ram > 2046 ? 2046 : ram));
    }
  }
  return url.toString();
}

/**
 * Compute UI presentation state for the Wasm32 | Wasm64 6GB toggle pill.
 */
export function computeWasmAbiToggleState({
  supported = false,
  wasm64 = false,
  active = false,
  ramMib = 512,
  maxPages = 0,
} = {}) {
  const ok = Boolean(supported);
  const use64 = ok && Boolean(wasm64);
  const maxGib = maxPages > 0 ? Math.round((maxPages * 64) / (1024 * 1024)) : use64 ? 16 : 4;
  const activeGib = ramMib >= 2048 ? `${(ramMib / 1024).toFixed(ramMib % 1024 === 0 ? 0 : 1)} GiB` : `${ramMib} MiB`;
  return {
    visible: ok,
    wasm64Disabled: !ok,
    activeAbi: use64 ? "wasm64" : "wasm32",
    noteText: !ok
      ? "Wasm32 only (Memory64 unavailable)"
      : use64
        ? active
          ? `Wasm64 (${activeGib} / ${maxGib} GiB SAB)`
          : `Wasm64 (${maxGib} GiB SAB)`
        : "Wasm32 (4 GiB SAB max)",
    wasm32Title: "Standard Wasm32 runtime (up to 2 GiB guest RAM)",
    wasm64Title: ok
      ? "Wasm64 Memory64 runtime (6 GiB guest RAM, up to 16 GiB SAB)"
      : "Wasm64 shared Memory64 is not supported by this browser",
  };
}

/**
 * Select the best matching >2 GiB Wasm64 snapshot from a manifest (`ramSnapshots`,
 * `wasm64Snapshots`, or `wasm64Snapshot`), returning `null` when none exists so the
 * worker can fall back cleanly to cold boot or an existing snapshot.
 */
export function selectWasm64SnapshotEntry({
  manifest = null,
  requestedRamMib = WASM64_DEFAULT_RAM_MIB,
  targetCpus = 8,
  isAuto = false,
} = {}) {
  if (!manifest || typeof manifest !== "object") return null;
  const reqRam = Math.max(512, Math.floor(Number(requestedRamMib) || WASM64_DEFAULT_RAM_MIB));
  const reqCpus = Math.max(1, Math.min(16, Math.floor(Number(targetCpus) || 8)));

  const candidates = new Map();
  const collect = (map) => {
    if (!map || typeof map !== "object") return;
    for (const entry of Object.values(map)) {
      if (!entry || typeof entry.path !== "string" || entry.path.length === 0) continue;
      const eRam = Math.floor(Number(entry.ramMib || 0));
      const eCpus = Math.floor(Number(entry.cpus || 0));
      if (eRam === reqRam && eCpus >= 1 && eCpus <= 16 && !candidates.has(eCpus)) {
        candidates.set(eCpus, { ...entry, ramMib: eRam, cpus: eCpus });
      }
    }
  };

  collect(manifest.ramSnapshots);
  collect(manifest.wasm64Snapshots);
  if (manifest.wasm64Snapshot && typeof manifest.wasm64Snapshot.path === "string") {
    const eRam = Math.floor(Number(manifest.wasm64Snapshot.ramMib || reqRam));
    const eCpus = Math.floor(Number(manifest.wasm64Snapshot.cpus || 8));
    if (eRam === reqRam && eCpus >= 1 && eCpus <= 16 && !candidates.has(eCpus)) {
      candidates.set(eCpus, { ...manifest.wasm64Snapshot, ramMib: eRam, cpus: eCpus });
    }
  }

  if (candidates.size === 0) return null;
  if (candidates.has(reqCpus)) {
    return candidates.get(reqCpus);
  }
  if (isAuto) {
    const sorted = Array.from(candidates.keys()).sort((a, b) => a - b);
    let best = null;
    for (const c of sorted) {
      if (c <= reqCpus) best = c;
    }
    return candidates.get(best !== null ? best : sorted[0]);
  }
  return null;
}
