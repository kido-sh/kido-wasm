/* Live Multi-Core MIPS & JIT Telemetry HUD + vCPU config + Safari SAB helpers. */

import { computeWasmAbiToggleState } from "./wasm64-abi.js";

export const MAX_SMP_VCPUS = 16;
export const CPU_SELECTOR_OPTIONS = Object.freeze(["auto", 1, 2, 4, 8, 16]);

export const VCPU_STATE = Object.freeze({
  OFF: 0,
  BOOTING: 1,
  RUNNING: 2,
  WFI: 3,
  HALTED: 4,
  STARTING: 5,
});

/**
 * Return true if `buf` is a SharedArrayBuffer instance.
 *
 * @param {unknown} buf
 * @returns {boolean}
 */
export function isSharedBuffer(buf) {
  return typeof SharedArrayBuffer === "function" && buf instanceof SharedArrayBuffer;
}

/**
 * Safari WebKit (and strict WebGPU/TextDecoder/WebSocket/OPFS APIs) throw a
 * TypeError when passed a SharedArrayBuffer-backed ArrayBufferView. Copy out
 * into a non-shared Uint8Array only when backed by a SharedArrayBuffer.
 *
 * @param {ArrayBufferView | ArrayBuffer} input
 * @returns {Uint8Array}
 */
export function toUnsharedBytes(input) {
  if (input instanceof Uint8Array) {
    if (!isSharedBuffer(input.buffer)) {
      return input;
    }
    const copy = new Uint8Array(input.byteLength);
    copy.set(input);
    return copy;
  }
  if (ArrayBuffer.isView(input)) {
    const view = new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
    if (!isSharedBuffer(view.buffer)) {
      return view;
    }
    const copy = new Uint8Array(view.byteLength);
    copy.set(view);
    return copy;
  }
  if (isSharedBuffer(input)) {
    const copy = new Uint8Array(input.byteLength);
    copy.set(new Uint8Array(input));
    return copy;
  }
  return new Uint8Array(input);
}

/**
 * Check whether this browsing context can use SharedArrayBuffer + Wasm Atomics.
 *
 * @param {typeof globalThis} [env]
 * @returns {boolean}
 */
export function canUseSharedMemory(env = globalThis) {
  if (!env) return false;
  return (
    typeof env.SharedArrayBuffer === "function" &&
    typeof env.Atomics === "object" &&
    env.crossOriginIsolated === true
  );
}

/**
 * Compute default `auto` vCPU count: leave 2 host threads for UI/browser/audio,
 * clamped to 1..=16, falling back cleanly to 1 when SharedArrayBuffer is unavailable.
 *
 * @param {number} [hwConcurrency]
 * @param {boolean} [sabAvailable]
 * @returns {number}
 */
export function resolveAutoVcpus(hwConcurrency, sabAvailable) {
  if (!sabAvailable) return 1;
  const raw = Number(hwConcurrency);
  const hostCores = Number.isFinite(raw) && raw >= 1 ? Math.floor(raw) : 4;
  return Math.min(8, Math.max(1, hostCores));
}

/**
 * Normalize an explicit or "auto" vCPU selection into a resolved execution plan.
 *
 * @param {string | number | null | undefined} rawSelection
 * @param {number} [hwConcurrency]
 * @param {boolean} [sabAvailable]
 */
export function resolveCpuSelection(rawSelection, hwConcurrency = 4, sabAvailable = false) {
  const hostRaw = Number(hwConcurrency);
  const hostCores = Number.isFinite(hostRaw) && hostRaw >= 1 ? Math.floor(hostRaw) : 4;
  const sab = Boolean(sabAvailable);

  const str = String(rawSelection ?? "auto").trim().toLowerCase();
  if (!str || str === "auto") {
    const autoCount = resolveAutoVcpus(hostCores, sab);
    return {
      selection: "auto",
      explicit: false,
      requestedVcpus: autoCount,
      effectiveVcpus: autoCount,
      hostCores,
      sabAvailable: sab,
      fallbackReason: sab ? null : "SharedArrayBuffer unavailable (COOP/COEP required)",
    };
  }

  const parsed = Number.parseInt(str, 10);
  if (!Number.isFinite(parsed) || String(parsed) !== str) {
    const autoCount = resolveAutoVcpus(hostCores, sab);
    return {
      selection: "auto",
      explicit: false,
      requestedVcpus: autoCount,
      effectiveVcpus: autoCount,
      hostCores,
      sabAvailable: sab,
      fallbackReason: sab ? null : "SharedArrayBuffer unavailable (COOP/COEP required)",
    };
  }

  const clamped = Math.min(MAX_SMP_VCPUS, Math.max(1, parsed));
  const effectiveVcpus = sab ? clamped : 1;
  return {
    selection: clamped,
    explicit: true,
    requestedVcpus: clamped,
    effectiveVcpus,
    hostCores,
    sabAvailable: sab,
    fallbackReason:
      !sab && clamped > 1 ? "SharedArrayBuffer unavailable; using 1 vCPU fallback" : null,
  };
}

/**
 * Parse `?cpus=auto|1|2|4|8|16` from a URL search string.
 *
 * @param {string} search
 * @param {number} [hwConcurrency]
 * @param {boolean} [sabAvailable]
 */
export function parseCpuParam(search, hwConcurrency = 4, sabAvailable = false) {
  const params = new URLSearchParams(search || "");
  if (!params.has("cpus")) {
    return resolveCpuSelection("auto", hwConcurrency, sabAvailable);
  }
  return resolveCpuSelection(params.get("cpus"), hwConcurrency, sabAvailable);
}

/**
 * Resolve whether a boot should instant-restore the SMP v2 snapshot, instant-restore
 * the 1-vCPU snapshot, or cold-boot an exact vCPU count.
 *
 * @param {{
 *   requestedMode?: "instant" | "cold",
 *   cpuSelection?: "auto" | number | null,
 *   requestedVcpus?: number,
 *   sabAvailable?: boolean,
 *   smpSnapshot?: { path?: string, cpus?: number } | null,
 * }} opts
 * @returns {{
 *   effectiveMode: "instant" | "cold",
 *   snapshotKind: "smp" | "single" | null,
 *   wantSmpWasm: boolean,
 *   configureCpus: number,
 *   smpSnapshotCpus: number,
 * }}
 */
export const VALID_RAM_MIBS = [512, 1024, 2046];

/**
 * Parse `?ram=512|1024|2046|1g|2g` URL query parameter cleanly.
 *
 * @param {string} search
 * @returns {number}
 */
export function parseRamParam(search) {
  const params = new URLSearchParams(search || "");
  const raw = String(params.get("ram") || "").trim().toLowerCase();
  if (!raw) return 512;
  const gibMatch = /^(\d+(?:\.\d+)?)g(?:ib|b)?$/.exec(raw);
  if (gibMatch) {
    const mib = Math.round(Number(gibMatch[1]) * 1024);
    if (mib === 2048) return 2046;
    if (mib >= 512 && mib <= 12288) return mib;
  }
  if (raw === "2048" || raw === "2046") return 2046;
  if (raw === "1024") return 1024;
  const num = Math.floor(Number(raw));
  if (Number.isFinite(num) && num >= 512 && num <= 12288) {
    return num === 2048 ? 2046 : num;
  }
  return 512;
}

export function formatRamLabel(ramMib) {
  const n = Math.floor(Number(ramMib) || 512);
  if (n >= 2048) {
    const gib = n / 1024;
    return Number.isInteger(gib) ? `${gib} GiB` : `${gib.toFixed(1)} GiB`;
  }
  if (n >= 2000) return "2 GiB";
  if (n >= 1024) return "1 GiB";
  return `${n} MiB`;
}

export function resolveSmpSnapshot({
  smpSnapshot = null,
  smpSnapshots = null,
  requestedVcpus = 1,
  isAuto = false,
} = {}) {
  const byCpus = new Map();
  if (smpSnapshots && typeof smpSnapshots === "object") {
    for (const [k, entry] of Object.entries(smpSnapshots)) {
      if (!entry || typeof entry.path !== "string" || entry.path.length === 0) continue;
      const cpus = Math.floor(Number(entry.cpus ?? k) || 0);
      if (cpus >= 2 && cpus <= MAX_SMP_VCPUS) {
        byCpus.set(cpus, { ...entry, cpus });
      }
    }
  }
  if (smpSnapshot && typeof smpSnapshot.path === "string" && smpSnapshot.path.length > 0) {
    const cpus = Math.floor(Number(smpSnapshot.cpus) || 0);
    if (cpus >= 2 && cpus <= MAX_SMP_VCPUS && !byCpus.has(cpus)) {
      byCpus.set(cpus, { ...smpSnapshot, cpus });
    }
  }
  if (byCpus.size === 0) return null;

  const clampedReq = Math.max(1, Math.min(MAX_SMP_VCPUS, Math.floor(Number(requestedVcpus) || 1)));
  if (byCpus.has(clampedReq)) {
    return byCpus.get(clampedReq);
  }
  if (isAuto) {
    const sorted = Array.from(byCpus.keys()).sort((a, b) => a - b);
    let best = null;
    for (const c of sorted) {
      if (c <= clampedReq) best = c;
    }
    if (best !== null) return byCpus.get(best);
    if (smpSnapshot && typeof smpSnapshot.path === "string" && smpSnapshot.path.length > 0) {
      const cpus = Math.floor(Number(smpSnapshot.cpus) || 0);
      if (cpus >= 2 && cpus <= MAX_SMP_VCPUS) return { ...smpSnapshot, cpus };
    }
    return byCpus.get(sorted[0]);
  }
  return null;
}

export function listSmpSnapshotCpus(smpSnapshot = null, smpSnapshots = null) {
  const set = new Set();
  if (smpSnapshots && typeof smpSnapshots === "object") {
    for (const [k, entry] of Object.entries(smpSnapshots)) {
      if (!entry || typeof entry.path !== "string" || entry.path.length === 0) continue;
      const cpus = Math.floor(Number(entry.cpus ?? k) || 0);
      if (cpus >= 2 && cpus <= MAX_SMP_VCPUS) set.add(cpus);
    }
  }
  if (smpSnapshot && typeof smpSnapshot.path === "string" && smpSnapshot.path.length > 0) {
    const cpus = Math.floor(Number(smpSnapshot.cpus) || 0);
    if (cpus >= 2 && cpus <= MAX_SMP_VCPUS) set.add(cpus);
  }
  return Array.from(set).sort((a, b) => a - b);
}

export function selectBootStrategy({
  requestedMode = "instant",
  cpuSelection = "auto",
  requestedVcpus = 1,
  sabAvailable = false,
  smpSnapshot = null,
  smpSnapshots = null,
} = {}) {
  const sab = Boolean(sabAvailable);
  const clampedReq = sab
    ? Math.max(1, Math.min(MAX_SMP_VCPUS, Math.floor(Number(requestedVcpus) || 1)))
    : 1;
  const isAuto = cpuSelection === "auto" || cpuSelection === null || cpuSelection === undefined;
  const matchedSmp = resolveSmpSnapshot({
    smpSnapshot,
    smpSnapshots,
    requestedVcpus: clampedReq,
    isAuto,
  });
  const fallbackSnapCpus =
    smpSnapshot && typeof smpSnapshot.path === "string" && smpSnapshot.path.length > 0
      ? Math.floor(Number(smpSnapshot.cpus) || 0)
      : 0;
  const smpSnapshotCpus = matchedSmp
    ? matchedSmp.cpus
    : fallbackSnapCpus >= 2 && fallbackSnapCpus <= MAX_SMP_VCPUS
      ? fallbackSnapCpus
      : 0;

  if (requestedMode === "cold") {
    return {
      effectiveMode: "cold",
      snapshotKind: null,
      wantSmpWasm: sab && clampedReq > 1,
      configureCpus: clampedReq,
      smpSnapshotCpus,
    };
  }

  if (!sab || clampedReq <= 1) {
    return {
      effectiveMode: "instant",
      snapshotKind: "single",
      wantSmpWasm: false,
      configureCpus: 1,
      smpSnapshotCpus,
    };
  }

  if (matchedSmp) {
    return {
      effectiveMode: "instant",
      snapshotKind: "smp",
      wantSmpWasm: true,
      configureCpus: matchedSmp.cpus,
      smpSnapshotCpus: matchedSmp.cpus,
    };
  }

  return {
    effectiveMode: "cold",
    snapshotKind: null,
    wantSmpWasm: true,
    configureCpus: clampedReq,
    smpSnapshotCpus,
  };
}

/**
 * Return true when switching to `cpuPlan` can instant-restore either the 1-vCPU
 * snapshot or a matching SMP v2 snapshot instead of cold booting.
 *
 * @param {{ selection: "auto" | number, effectiveVcpus: number, sabAvailable: boolean } | null} cpuPlan
 * @param {number | number[]} [smpSnapshotCpus]
 * @returns {boolean}
 */
export function canInstantBootCpuSelection(cpuPlan, smpSnapshotCpus = 0) {
  if (!cpuPlan) return true;
  let smpSnapshot = null;
  let smpSnapshots = null;
  if (Array.isArray(smpSnapshotCpus)) {
    smpSnapshots = {};
    for (const c of smpSnapshotCpus) {
      const n = Math.floor(Number(c) || 0);
      if (n >= 2 && n <= MAX_SMP_VCPUS) {
        smpSnapshots[String(n)] = { path: `snapshot-${n}c.kwsn`, cpus: n };
      }
    }
  } else {
    const snapCpus = Math.floor(Number(smpSnapshotCpus) || 0);
    if (snapCpus >= 2) {
      smpSnapshot = { path: "snapshot-smp.kwsn", cpus: snapCpus };
    }
  }
  const strategy = selectBootStrategy({
    requestedMode: "instant",
    cpuSelection: cpuPlan.selection,
    requestedVcpus: cpuPlan.effectiveVcpus,
    sabAvailable: cpuPlan.sabAvailable,
    smpSnapshot,
    smpSnapshots,
  });
  return strategy.effectiveMode === "instant";
}

/**
 * Validate optional `manifest.coldBoot.autoCommand` configuration.
 *
 * @param {{ autoCommand?: unknown, autoCommandWait?: unknown } | null | undefined} coldBoot
 * @returns {{ command: string, wait: string } | null}
 */
export function normalizeColdAutoCommand(coldBoot) {
  if (!coldBoot || typeof coldBoot.autoCommand !== "string") {
    return null;
  }
  const command = coldBoot.autoCommand.trim();
  if (!command || command.length > 512 || /[\r\n\0]/.test(command)) {
    return null;
  }
  const wait =
    typeof coldBoot.autoCommandWait === "string" && coldBoot.autoCommandWait.length > 0
      ? coldBoot.autoCommandWait
      : "# ";
  return { command, wait };
}

/**
 * Format a MIPS throughput value concisely with fixed width.
 *
 * @param {number} mips
 * @returns {string}
 */
export function formatMipsValue(mips) {
  const n = Number(mips);
  if (!Number.isFinite(n) || n <= 0) return "0.0";
  if (n >= 1000) return `${(n / 1000).toFixed(2)}k`;
  if (n >= 100) return n.toFixed(0);
  return n.toFixed(1);
}

/**
 * Format compact integer counters (JIT blocks, instructions, etc.).
 *
 * @param {number} value
 * @returns {string}
 */
export function formatCompactCount(value) {
  const n = Math.max(0, Math.floor(Number(value) || 0));
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 10_000) return `${(n / 1_000).toFixed(1)}k`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(2)}k`;
  return String(n);
}

/**
 * Count set bits in a 32-bit vCPU bitmask.
 *
 * @param {number} mask
 * @returns {number}
 */
export function popcount32(mask) {
  let v = mask >>> 0;
  let c = 0;
  while (v !== 0) {
    v &= v - 1;
    c++;
  }
  return c;
}

/**
 * Classify vCPU state code into CSS token.
 *
 * @param {number} code
 * @returns {"run" | "wfi" | "boot" | "off"}
 */
export function vcpuStateToken(code) {
  switch (code) {
    case VCPU_STATE.RUNNING:
      return "run";
    case VCPU_STATE.WFI:
      return "wfi";
    case VCPU_STATE.BOOTING:
    case VCPU_STATE.STARTING:
      return "boot";
    default:
      return "off";
  }
}

/**
 * Controller for the collapsible Multi-Core MIPS & JIT Telemetry HUD.
 */
export class MipsHudController {
  /**
   * @param {{
   *   root: HTMLElement | null,
   *   toggleBtn: HTMLButtonElement | null,
   *   collapseBtn: HTMLButtonElement | null,
   *   stageEl: HTMLElement | null,
   *   appEl: HTMLElement | null,
   *   onSelectCpus?: (selection: "auto" | number) => void,
   *   onVisibilityChange?: (visible: boolean) => void,
   * }} opts
   */
  constructor(opts) {
    this.root = opts.root || null;
    this.toggleBtn = opts.toggleBtn || null;
    this.collapseBtn = opts.collapseBtn || null;
    this.stageEl = opts.stageEl || null;
    this.appEl = opts.appEl || null;
    this.onSelectCpus = typeof opts.onSelectCpus === "function" ? opts.onSelectCpus : null;
    this.onSelectRam = typeof opts.onSelectRam === "function" ? opts.onSelectRam : null;
    this.onSelectWasmAbi = typeof opts.onSelectWasmAbi === "function" ? opts.onSelectWasmAbi : null;
    this.onVisibilityChange =
      typeof opts.onVisibilityChange === "function" ? opts.onVisibilityChange : null;

    this.visible = true;
    this.peakTotalMips = 0;
    this.perCoreScaleMips = 30;
    this.renderedCoreCount = 0;
    this.coreRows = [];
    this.cpuPlan = resolveCpuSelection("auto", 4, false);
    this.activeVcpus = 1;
    this.smpMode = false;
    this.selectedRamMib = 512;
    this.maxGuestRamMib = 2046;
    this.availableRamMibs = [512];
    this.wasm64Supported = false;
    this.wasm64Selected = false;
    this._lastStats = null;
    this._domCache = Object.create(null);

    this.elTotalMips = this.root?.querySelector("#hud-total-mips") || null;
    this.elPeakMips = this.root?.querySelector("#hud-peak-mips") || null;
    this.elModeBadge = this.root?.querySelector("#hud-mode-badge") || null;
    this.elOnlineLabel = this.root?.querySelector("#hud-online-label") || null;
    this.elHostNote = this.root?.querySelector("#hud-host-note") || null;
    this.elWasmAbiSection = this.root?.querySelector("#hud-wasm-abi-section") || null;
    this.elWasmAbiNote = this.root?.querySelector("#hud-wasm-abi-note") || null;
    this.elRamNote = this.root?.querySelector("#hud-ram-note") || null;
    this.elRamSelector = this.root?.querySelector("#hud-ram-selector") || null;
    this.elCpuButtons = this.root
      ? Array.from(this.root.querySelectorAll(".hud-cpu-btn"))
      : [];
    this.elAbiButtons = this.root
      ? Array.from(this.root.querySelectorAll(".hud-abi-btn"))
      : [];
    this.elRamButtons = this.root
      ? Array.from(this.root.querySelectorAll(".hud-ram-btn"))
      : [];
    this.elCoreList = this.root?.querySelector("#hud-core-list") || null;
    this.elJitBlocks = this.root?.querySelector("#hud-jit-blocks") || null;
    this.elRam = this.root?.querySelector("#hud-ram") || null;
    this.elChunks = this.root?.querySelector("#hud-chunks") || null;

    this._bindEvents();
  }

  _bindEvents() {
    if (this.toggleBtn) {
      this.toggleBtn.addEventListener("click", () => {
        this.setVisible(!this.visible);
      });
    }
    if (this.collapseBtn) {
      this.collapseBtn.addEventListener("click", () => {
        this.setVisible(false);
      });
    }
    for (const btn of this.elCpuButtons) {
      btn.addEventListener("click", () => {
        const raw = btn.dataset.cpus;
        if (!raw) return;
        const sel = raw === "auto" ? "auto" : Number.parseInt(raw, 10);
        if (this.onSelectCpus) {
          this.onSelectCpus(sel);
        }
      });
    }
    for (const btn of this.elAbiButtons) {
      btn.addEventListener("click", () => {
        const abi = btn.dataset.wasmAbi;
        if (abi !== "wasm32" && abi !== "wasm64") return;
        if (abi === "wasm64" && !this.wasm64Supported) return;
        if (this.onSelectWasmAbi) {
          this.onSelectWasmAbi(abi === "wasm64");
        }
      });
    }
    for (const btn of this.elRamButtons) {
      btn.addEventListener("click", () => {
        const val = Number.parseInt(btn.dataset.ram || "", 10);
        if (!Number.isFinite(val) || val < 512) return;
        if (this.onSelectRam) {
          this.onSelectRam(val);
        }
      });
    }
  }

  setWasmAbiPlan({
    supported = this.wasm64Supported,
    wasm64 = this.wasm64Selected,
    active = false,
    activeRamMib = this.selectedRamMib,
    maxPages = 0,
  } = {}) {
    this.wasm64Supported = Boolean(supported);
    this.wasm64Selected = Boolean(supported && wasm64);
    const ui = computeWasmAbiToggleState({
      supported: this.wasm64Supported,
      wasm64: this.wasm64Selected,
      active,
      ramMib: activeRamMib,
      maxPages,
    });
    if (this.elWasmAbiSection) {
      this.elWasmAbiSection.hidden = !ui.visible;
    }
    if (this.elWasmAbiNote) {
      this.elWasmAbiNote.textContent = ui.noteText;
    }
    for (const btn of this.elAbiButtons) {
      const abi = btn.dataset.wasmAbi;
      const isActive = abi === ui.activeAbi;
      btn.classList.toggle("is-active", isActive);
      btn.setAttribute("aria-pressed", String(isActive));
      btn.disabled = abi === "wasm64" ? ui.wasm64Disabled : false;
      btn.title = abi === "wasm64" ? ui.wasm64Title : ui.wasm32Title;
    }
  }

  setRamPlan({
    selectedRamMib = this.selectedRamMib,
    activeRamMib = selectedRamMib,
    maxGuestRamMib = this.maxGuestRamMib,
    availableRamMibs = this.availableRamMibs,
    wasm64Supported = this.wasm64Supported,
  } = {}) {
    this.selectedRamMib = Number(selectedRamMib) || 512;
    this.maxGuestRamMib = Math.max(512, Number(maxGuestRamMib) || 512);
    this.wasm64Supported = Boolean(wasm64Supported);
    if (Array.isArray(availableRamMibs) && availableRamMibs.length > 0) {
      this.availableRamMibs = availableRamMibs;
    }
    const availSet = new Set(this.availableRamMibs);
    if (this.elRamSelector) {
      this.elRamSelector.classList.toggle("has-6g", this.wasm64Supported);
    }
    for (const btn of this.elRamButtons) {
      const val = Number.parseInt(btn.dataset.ram || "512", 10);
      if (val > 2046) {
        btn.hidden = !this.wasm64Supported;
      }
      const supported =
        val > 2046
          ? this.wasm64Supported && (val <= this.maxGuestRamMib || !this.wasm64Selected)
          : val <= this.maxGuestRamMib && availSet.has(val);
      const isSelected =
        val === this.selectedRamMib ||
        (val === 2046 && this.selectedRamMib >= 2000 && this.selectedRamMib <= 2048);
      btn.classList.toggle("is-active", isSelected);
      btn.setAttribute("aria-pressed", String(isSelected));
      btn.disabled = !supported;
      if (val > 2046 && !this.wasm64Supported) {
        btn.title = "Requires WebAssembly Memory64 (Wasm64)";
      } else if (val > this.maxGuestRamMib && (val <= 2046 || this.wasm64Selected)) {
        btn.title = `Exceeds browser Wasm linear memory limit (max ${formatRamLabel(this.maxGuestRamMib)})`;
      } else if (val <= 2046 && !availSet.has(val)) {
        btn.title = `Not available in this profile`;
      } else {
        btn.title = `Boot Darwin with ${formatRamLabel(val)} guest RAM`;
      }
    }
    if (this.elRamNote) {
      this.elRamNote.textContent = formatRamLabel(activeRamMib || this.selectedRamMib);
    }
  }

  setVisible(visible) {
    const next = Boolean(visible);
    const becameVisible = next && !this.visible;
    this.visible = next;
    if (this.root) {
      this.root.hidden = !this.visible;
    }
    if (this.stageEl) {
      this.stageEl.classList.toggle("has-mips-hud", this.visible);
    }
    if (this.appEl) {
      this.appEl.classList.toggle("has-mips-hud", this.visible);
    }
    if (this.toggleBtn) {
      this.toggleBtn.classList.toggle("is-active", this.visible);
      this.toggleBtn.setAttribute("aria-expanded", String(this.visible));
    }
    if (becameVisible && this._lastStats) {
      this.update(this._lastStats);
    }
    if (this.onVisibilityChange) {
      this.onVisibilityChange(this.visible);
    }
  }

  setCpuPlan(plan, activeVcpus = plan.effectiveVcpus, smpMode = false) {
    this.cpuPlan = plan;
    this.activeVcpus = Math.max(1, Math.min(MAX_SMP_VCPUS, Number(activeVcpus) || 1));
    this.smpMode = Boolean(smpMode);

    for (const btn of this.elCpuButtons) {
      const raw = btn.dataset.cpus;
      const val = raw === "auto" ? "auto" : Number.parseInt(raw, 10);
      const isSelected = val === plan.selection;
      const needsSab = val !== "auto" && val > 1 && !plan.sabAvailable;
      btn.classList.toggle("is-active", isSelected);
      btn.setAttribute("aria-pressed", String(isSelected));
      btn.disabled = needsSab;
      if (needsSab) {
        btn.title = "Requires cross-origin isolation (SharedArrayBuffer)";
      } else if (val === "auto") {
        btn.title = `Auto (${resolveAutoVcpus(plan.hostCores, plan.sabAvailable)} of ${plan.hostCores} host cores)`;
      } else {
        btn.title = `Boot Darwin with ${val} ${val === 1 ? "vCPU" : "vCPUs"}`;
      }
    }

    if (this.elHostNote) {
      if (!plan.sabAvailable) {
        this.elHostNote.textContent = `1 vCPU fallback (SAB off, ${plan.hostCores} host cores)`;
      } else if (plan.selection === "auto" && this.activeVcpus !== plan.effectiveVcpus) {
        this.elHostNote.textContent = `${this.activeVcpus} active | Auto target ${plan.effectiveVcpus} of ${plan.hostCores} cores`;
      } else {
        this.elHostNote.textContent = `Using ${this.activeVcpus} of ${plan.hostCores} host cores`;
      }
    }

    if (this.elModeBadge) {
      this.elModeBadge.classList.remove("is-smp", "is-single", "is-warn");
      if (!plan.sabAvailable) {
        this.elModeBadge.textContent = "1c SAB off";
        this.elModeBadge.classList.add("is-warn");
      } else if (this.smpMode && this.activeVcpus > 1) {
        this.elModeBadge.textContent = `SMP ${this.activeVcpus}c`;
        this.elModeBadge.classList.add("is-smp");
      } else {
        this.elModeBadge.textContent = `${this.activeVcpus}c`;
        this.elModeBadge.classList.add("is-single");
      }
    }

    if (this.toggleBtn) {
      const countEl =
        typeof this.toggleBtn.querySelector === "function"
          ? this.toggleBtn.querySelector("#btn-hud-count")
          : null;
      if (countEl) {
        countEl.textContent = `${this.activeVcpus}c`;
      } else {
        this.toggleBtn.textContent = `CPU ${this.activeVcpus}c`;
      }
    }

    this._ensureCoreRows(this.activeVcpus);
  }

  resetTelemetry(activeVcpus = this.activeVcpus, smpMode = this.smpMode) {
    this.peakTotalMips = 0;
    this.perCoreScaleMips = 30;
    this._lastStats = null;
    this._domCache = Object.create(null);
    this.setCpuPlan(this.cpuPlan, activeVcpus, smpMode);
    if (this.elTotalMips) {
      this.elTotalMips.textContent = "0.0";
      this.elTotalMips.classList.remove("is-active");
    }
    if (this.elPeakMips) {
      this.elPeakMips.textContent = "Peak --";
    }
    if (this.elOnlineLabel) {
      this.elOnlineLabel.textContent = `1/${this.activeVcpus} online`;
    }
    if (this.elJitBlocks) {
      this.elJitBlocks.textContent = "0";
    }
    if (this.elRam) {
      this.elRam.textContent = "--";
    }
    if (this.elChunks) {
      this.elChunks.textContent = "0";
    }
    for (const row of this.coreRows) {
      row.fill.style.width = "0%";
      row.fill.classList.remove("is-hot");
      row.val.textContent = "0.0";
      row.dot.dataset.state = "off";
      row.lastState = "off";
      row.lastPct = 0;
      row.lastHot = false;
      row.lastVal = "0.0";
    }
  }

  _ensureCoreRows(count) {
    if (!this.elCoreList || this.renderedCoreCount === count) return;
    this.renderedCoreCount = count;
    this.coreRows = [];
    this.elCoreList.replaceChildren();
    this.elCoreList.classList.toggle("is-compact-grid", count > 8);

    const compact = count > 8;
    for (let i = 0; i < count; i++) {
      const row = document.createElement("div");
      row.className = "hud-core-row";

      const dot = document.createElement("span");
      dot.className = "hud-core-dot";
      dot.dataset.state = i === 0 ? "run" : "off";

      const label = document.createElement("span");
      label.className = "hud-core-label";
      label.textContent = compact ? `c${i}` : `cpu${i}`;

      const track = document.createElement("div");
      track.className = "hud-core-track";
      const fill = document.createElement("div");
      fill.className = "hud-core-fill";
      track.appendChild(fill);

      const val = document.createElement("span");
      val.className = "hud-core-val";
      val.textContent = "0.0";

      row.appendChild(dot);
      row.appendChild(label);
      row.appendChild(track);
      row.appendChild(val);
      this.elCoreList.appendChild(row);
      this.coreRows.push({
        row,
        dot,
        fill,
        val,
        lastState: i === 0 ? "run" : "off",
        lastPct: -1,
        lastHot: false,
        lastVal: "0.0",
      });
    }
  }

  _setText(key, el, text, title = null) {
    if (!el) return;
    if (this._domCache[key] !== text) {
      this._domCache[key] = text;
      el.textContent = text;
    }
    if (title !== null) {
      const tKey = `${key}_t`;
      if (this._domCache[tKey] !== title) {
        this._domCache[tKey] = title;
        el.title = title;
      }
    }
  }

  /**
   * Update HUD display from worker `stats` message.
   *
   * @param {{
   *   mips?: number,
   *   totalMips?: number,
   *   idle?: boolean,
   *   numVcpus?: number,
   *   onlineMask?: number,
   *   runningMask?: number,
   *   smpMode?: boolean,
   *   perCpuMips?: number[],
   *   perCpuStates?: number[],
   *   jitBlocks?: number,
   *   ramMib?: number,
   *   fetchedChunks?: number,
   * }} stats
   */
  update(stats) {
    this._lastStats = stats;
    const totalMips = Number(stats.totalMips ?? stats.mips ?? 0);
    if (totalMips > this.peakTotalMips) {
      this.peakTotalMips = totalMips;
    }

    if (!this.visible) {
      return;
    }

    const numVcpus = Math.max(
      1,
      Math.min(MAX_SMP_VCPUS, Number(stats.numVcpus || this.activeVcpus || 1)),
    );
    const smpMode = Boolean(stats.smpMode && numVcpus > 1);
    if (numVcpus !== this.activeVcpus || smpMode !== this.smpMode) {
      this.setCpuPlan(this.cpuPlan, numVcpus, smpMode);
    }

    const perCpuMips = Array.isArray(stats.perCpuMips)
      ? stats.perCpuMips
      : [totalMips];
    const perCpuStates = Array.isArray(stats.perCpuStates)
      ? stats.perCpuStates
      : [stats.idle ? VCPU_STATE.WFI : VCPU_STATE.RUNNING];

    let maxCoreNow = 0;
    for (let i = 0; i < numVcpus; i++) {
      const m = Number(perCpuMips[i] || 0);
      if (m > maxCoreNow) maxCoreNow = m;
    }
    if (maxCoreNow > this.perCoreScaleMips) {
      this.perCoreScaleMips = maxCoreNow * 1.15;
    } else if (this.perCoreScaleMips > 30) {
      this.perCoreScaleMips = Math.max(30, this.perCoreScaleMips * 0.985);
    }

    if (this.elTotalMips) {
      this._setText("totalMips", this.elTotalMips, formatMipsValue(totalMips));
      const isActive = totalMips >= 0.5;
      if (this._domCache.totalActive !== isActive) {
        this._domCache.totalActive = isActive;
        this.elTotalMips.classList.toggle("is-active", isActive);
      }
    }
    this._setText(
      "peakMips",
      this.elPeakMips,
      this.peakTotalMips > 0 ? `Peak ${formatMipsValue(this.peakTotalMips)}` : "Peak --",
    );

    const onlineMask =
      typeof stats.onlineMask === "number" ? stats.onlineMask >>> 0 : 1;
    const onlineCount = Math.max(1, Math.min(numVcpus, popcount32(onlineMask)));
    this._setText("onlineLabel", this.elOnlineLabel, `${onlineCount}/${numVcpus} online`);

    this._ensureCoreRows(numVcpus);
    for (let i = 0; i < numVcpus; i++) {
      const row = this.coreRows[i];
      if (!row) continue;
      const coreMips = Math.max(0, Number(perCpuMips[i] || 0));
      const stateCode =
        i < perCpuStates.length ? Number(perCpuStates[i]) : VCPU_STATE.OFF;
      const nextState = coreMips >= 0.4 ? "run" : vcpuStateToken(stateCode);
      const pct = Math.min(100, Math.round((coreMips / this.perCoreScaleMips) * 100));
      const isHot = pct >= 65;
      const valStr = formatMipsValue(coreMips);
      if (row.lastState !== nextState) {
        row.lastState = nextState;
        row.dot.dataset.state = nextState;
      }
      if (row.lastPct !== pct) {
        row.lastPct = pct;
        row.fill.style.width = `${pct}%`;
      }
      if (row.lastHot !== isHot) {
        row.lastHot = isHot;
        row.fill.classList.toggle("is-hot", isHot);
      }
      if (row.lastVal !== valStr) {
        row.lastVal = valStr;
        row.val.textContent = valStr;
      }
    }

    if (this.elJitBlocks) {
      const blocks = Number(stats.jitBlocks || 0);
      const jitInsns = Number(stats.jitInsns || 0);
      const interpInsns = Number(stats.interpInsns || 0);
      const totalInsns = jitInsns + interpInsns;
      if (blocks > 0 && totalInsns > 0) {
        const hitPct = Math.min(100, Math.round((jitInsns / totalInsns) * 100));
        this._setText(
          "jitBlocks",
          this.elJitBlocks,
          `${formatCompactCount(blocks)} (${hitPct}%)`,
          `Wasm JIT: ${blocks} compiled blocks (${hitPct}% hit)`,
        );
      } else if (blocks > 0) {
        this._setText(
          "jitBlocks",
          this.elJitBlocks,
          `${formatCompactCount(blocks)} JIT`,
          `Wasm JIT: ${blocks} compiled blocks`,
        );
      } else if (Number(stats.jitTableCapacity || 0) > 0) {
        this._setText("jitBlocks", this.elJitBlocks, "0 (JIT)", "Wasm JIT armed");
      } else {
        this._setText("jitBlocks", this.elJitBlocks, "0 (interp)", "Interpreter mode");
      }
    }
    if (this.elRam && Number(stats.ramMib) > 0) {
      this._setText("ram", this.elRam, `${Math.round(Number(stats.ramMib))} MiB`);
    }
    this._setText("chunks", this.elChunks, String(Number(stats.fetchedChunks || 0)));
  }
}
