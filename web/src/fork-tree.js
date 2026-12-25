/**
 * Live MicroVM Fork Tree DAG state model, layout engine, and telemetry formatters.
 *
 * Maintains a directed acyclic tree of live browser VM snapshots backed by
 * refcounted OPFS (or bounded RAM fallback) storage keys, O(1) intermediate
 * branch deletion via doubly-linked sibling splicing, XSS-safe string helpers,
 * and plain-ASCII real-counter telemetry formatting (never fabricating metrics).
 *
 * SPDX-License-Identifier: Apache-2.0
 */

import { formatMipsValue, popcount32 } from "./mips-hud.js";

export const ROOT_BRANCH_ID = "main";
export const MAX_BRANCHES = 32;
export const MAX_BRANCH_NAME_LEN = 32;
export const COW_PAGE_SIZE_BYTES = 4096;

const HTML_ESCAPE_MAP = Object.freeze({
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
  "`": "&#96;",
});

/**
 * Escape arbitrary text for safe insertion into HTML or SVG markup.
 *
 * @param {unknown} raw
 * @returns {string}
 */
export function escapeHtml(raw) {
  return String(raw ?? "").replace(/[&<>"'`]/g, (ch) => HTML_ESCAPE_MAP[ch]);
}

/**
 * Sanitize a user-provided branch name into a clean, single-line label.
 *
 * @param {unknown} raw
 * @param {string} [fallback]
 * @returns {string}
 */
export function sanitizeBranchName(raw, fallback = "") {
  const cleaned = String(raw ?? "")
    .replace(/[\u0000-\u001f\u007f-\u009f\u202a-\u202e\u2066-\u2069]/g, "")
    .trim()
    .replace(/\s+/g, "-")
    .slice(0, MAX_BRANCH_NAME_LEN);
  return cleaned || fallback;
}

/**
 * Escape dynamic text for a single plain-ASCII GFM Markdown table cell.
 * Strips control/BiDi chars, escapes HTML angle brackets, and escapes
 * backslashes before pipes so cells cannot break out of Markdown tables.
 *
 * @param {unknown} raw
 * @returns {string}
 */
export function sanitizeMarkdownCell(raw) {
  return String(raw ?? "")
    .replace(/[\u0000-\u001f\u007f-\u009f\u202a-\u202e\u2066-\u2069]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/\\/g, "\\\\")
    .replace(/\|/g, "\\|")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

/**
 * Format a byte count using plain ASCII units, returning "n/a" if unavailable.
 *
 * @param {number | null | undefined} bytes
 * @returns {string}
 */
export function formatByteSize(bytes) {
  if (bytes === null || bytes === undefined || typeof bytes !== "number" || !Number.isFinite(bytes) || bytes < 0) {
    return "n/a";
  }
  if (bytes === 0) return "0 B";
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/**
 * Format a measured millisecond latency, returning "n/a" when unmeasured.
 *
 * @param {number | null | undefined} ms
 * @returns {string}
 */
export function formatLatencyMs(ms) {
  if (ms === null || ms === undefined || typeof ms !== "number" || !Number.isFinite(ms) || ms < 0) {
    return "n/a";
  }
  if (ms > 0 && ms < 1) return `${ms.toFixed(2)} ms`;
  if (ms < 10) return `${ms.toFixed(1)} ms`;
  return `${Math.round(ms)} ms`;
}

/**
 * Compute real-counter display values for the live telemetry strip.
 * Strictly returns "n/a" for any unavailable or unmeasured counter.
 *
 * @param {Record<string, unknown>} [input]
 */
export function formatTelemetryStrip(input = {}) {
  const ready = Boolean(input.ready);
  const numVcpus = Number(input.numVcpus || 0);
  const onlineMask = typeof input.onlineMask === "number" ? input.onlineMask >>> 0 : 1;
  const smpMode = Boolean(input.smpMode && numVcpus > 1);
  const onlineCount =
    ready && numVcpus >= 1 ? Math.max(1, Math.min(numVcpus, popcount32(onlineMask))) : 0;

  const vcpus =
    ready && numVcpus >= 1
      ? `${onlineCount}/${numVcpus} ${smpMode ? "SMP" : "1c"}`
      : "n/a";

  const hasMipsSample = Boolean(input.hasMipsSample);
  const rawMips = Number(input.mips);
  const rawPeakMips = Number(input.peakMips);
  const idle = Boolean(input.idle);
  let mips = "n/a";
  if (ready && hasMipsSample && Number.isFinite(rawMips) && rawMips >= 0) {
    const peakSuffix =
      Number.isFinite(rawPeakMips) && rawPeakMips >= 0.05
        ? ` (peak ${formatMipsValue(rawPeakMips)})`
        : "";
    if (rawMips >= 0.05) {
      mips = `${formatMipsValue(rawMips)} MIPS${peakSuffix}`;
    } else {
      mips = `0.0 MIPS${peakSuffix}`;
    }
  }
  const mipsActive = ready && hasMipsSample && Number.isFinite(rawMips) && rawMips >= 0.05;

  const snapMs =
    typeof input.lastSnapshotMs === "number" && Number.isFinite(input.lastSnapshotMs) && input.lastSnapshotMs > 0
      ? input.lastSnapshotMs
      : null;
  const forkMs =
    typeof input.lastForkMs === "number" && Number.isFinite(input.lastForkMs) && input.lastForkMs > 0
      ? input.lastForkMs
      : null;
  const restoreMs =
    typeof input.lastRestoreMs === "number" && Number.isFinite(input.lastRestoreMs) && input.lastRestoreMs > 0
      ? input.lastRestoreMs
      : null;

  const latencyParts = [];
  if (forkMs !== null) latencyParts.push(`fork ${formatLatencyMs(forkMs)}`);
  if (snapMs !== null) latencyParts.push(`snap ${formatLatencyMs(snapMs)}`);
  if (restoreMs !== null) latencyParts.push(`switch ${formatLatencyMs(restoreMs)}`);
  const latency = latencyParts.length > 0 ? latencyParts.join(" / ") : "n/a";

  const dirtyPages =
    typeof input.dirtyBlocks === "number" && Number.isFinite(input.dirtyBlocks) && input.dirtyBlocks >= 0
      ? Math.floor(input.dirtyBlocks)
      : null;
  const cowBytes = dirtyPages !== null ? dirtyPages * COW_PAGE_SIZE_BYTES : null;
  const opfsAvailable = input.opfsAvailable !== false;
  const opfsBytes =
    typeof input.opfsSnapshotBytes === "number" &&
    Number.isFinite(input.opfsSnapshotBytes) &&
    input.opfsSnapshotBytes > 0
      ? input.opfsSnapshotBytes
      : null;

  let opfsDelta = "n/a";
  if (ready && cowBytes !== null) {
    if (!opfsAvailable) {
      opfsDelta = `${formatByteSize(cowBytes)} CoW (OPFS off)`;
    } else if (opfsBytes !== null) {
      opfsDelta = `${formatByteSize(cowBytes)} CoW / ${formatByteSize(opfsBytes)} OPFS`;
    } else {
      opfsDelta = `${formatByteSize(cowBytes)} CoW (${dirtyPages}p)`;
    }
  }

  const gpuAvailable = Boolean(input.gpuAvailable);
  const gpuCode =
    typeof input.gpuTierCode === "string" && input.gpuTierCode && input.gpuTierCode !== "OFF"
      ? input.gpuTierCode
      : "GPU";
  const gpuFps =
    typeof input.gpuFps === "number" && Number.isFinite(input.gpuFps) && input.gpuFps > 0
      ? Math.round(input.gpuFps)
      : null;
  const gpuDrawCalls =
    typeof input.gpuDrawCalls === "number" && Number.isFinite(input.gpuDrawCalls) && input.gpuDrawCalls >= 0
      ? Math.floor(input.gpuDrawCalls)
      : null;
  const gpuFrameCount =
    typeof input.gpuFrameCount === "number" && Number.isFinite(input.gpuFrameCount) && input.gpuFrameCount >= 0
      ? Math.floor(input.gpuFrameCount)
      : 0;
  const gpuDispatches =
    typeof input.gpuComputeDispatches === "number" &&
    Number.isFinite(input.gpuComputeDispatches) &&
    input.gpuComputeDispatches > 0
      ? Math.floor(input.gpuComputeDispatches)
      : 0;

  let webgpu = "n/a";
  if (gpuAvailable) {
    if (gpuFrameCount > 0 || (gpuDrawCalls !== null && gpuDrawCalls > 0)) {
      const fpsStr = gpuFps !== null ? `${gpuFps} fps` : "n/a fps";
      const drawStr = gpuDrawCalls !== null ? `${gpuDrawCalls} draws` : "n/a draws";
      webgpu = `${gpuCode} / ${fpsStr} / ${drawStr}`;
    } else if (gpuDispatches > 0) {
      webgpu = `${gpuCode} / n/a fps / ${gpuDispatches} compute`;
    } else {
      webgpu = `${gpuCode} / n/a fps / 0 draws`;
    }
  }

  const sabOn = Boolean(input.sabAvailable && input.crossOriginIsolated);
  const sab = sabOn
    ? { ok: true, text: "SAB ON", detail: "COOP/COEP isolated" }
    : { ok: false, text: "SAB OFF", detail: "COOP/COEP missing (1-vCPU)" };

  return {
    vcpus,
    mips,
    mipsActive,
    latency,
    opfsDelta,
    webgpu,
    sab,
  };
}

/**
 * Format a shareable plain-ASCII Markdown benchmark card from live real telemetry.
 *
 * @param {Record<string, unknown>} [input]
 * @returns {string}
 */
export function formatBenchmarkMarkdown(input = {}) {
  const strip = formatTelemetryStrip(input);
  const profile = String(input.profile || "minimal").trim() || "minimal";
  const rawGuestName = String(input.guestName || "Darwin").trim() || "Darwin";
  const guestArch = String(input.guestArch || "arm64").trim() || "arm64";
  const guestLabel = rawGuestName.toLowerCase().includes(guestArch.toLowerCase())
    ? rawGuestName
    : `${rawGuestName} ${guestArch}`;
  const branchCount = Math.max(1, Math.floor(Number(input.branchCount || 1)));
  const activeBranchName = String(input.activeBranchName || ROOT_BRANCH_ID);
  const wgslCount =
    typeof input.wgslCompiledCount === "number" && Number.isFinite(input.wgslCompiledCount) && input.wgslCompiledCount >= 0
      ? Math.floor(input.wgslCompiledCount)
      : null;
  const adapterName =
    typeof input.gpuAdapterName === "string" && input.gpuAdapterName.trim().length > 0
      ? input.gpuAdapterName.trim()
      : null;
  const jitBlocks =
    typeof input.jitBlocks === "number" && Number.isFinite(input.jitBlocks) && input.jitBlocks >= 0
      ? Math.floor(input.jitBlocks)
      : null;
  const ramMib =
    typeof input.ramMib === "number" && Number.isFinite(input.ramMib) && input.ramMib > 0
      ? `${Math.round(input.ramMib)} MiB`
      : "n/a";

  const gpuDetails = [strip.webgpu];
  if (input.gpuAvailable && wgslCount !== null && wgslCount > 0) {
    gpuDetails.push(`${wgslCount} WGSL kernels`);
  }
  if (adapterName) {
    gpuDetails.push(adapterName);
  }

  const rows = [
    ["Profile / Guest", `${profile} (${guestLabel})`],
    ["Active vCPUs", strip.vcpus],
    ["CPU Throughput", strip.mips],
    ["Guest RAM / JIT", `${ramMib} / ${jitBlocks !== null ? `${jitBlocks} compiled` : "n/a"}`],
    ["Snapshot / Fork Latency", strip.latency],
    ["OPFS CoW Delta", strip.opfsDelta],
    ["WebGPU / Metal", gpuDetails.join(" / ")],
    ["COOP/COEP SAB", `${strip.sab.text} (${strip.sab.detail})`],
    ["Fork Tree", `${branchCount} ${branchCount === 1 ? "branch" : "branches"} (active: ${activeBranchName})`],
  ];

  const lines = [
    "### kido-wasm Live Browser MicroVM Telemetry",
    "",
    "| Metric | Value |",
    "| --- | --- |",
    ...rows.map(([k, v]) => `| ${sanitizeMarkdownCell(k)} | ${sanitizeMarkdownCell(v)} |`),
  ];
  return lines.join("\n");
}

/**
 * Directed acyclic branch tree with O(1) lookup, O(1) sibling list splicing on
 * intermediate deletion, and reference-counted snapshot storage keys.
 */
export class ForkTreeStore {
  /**
   * @param {{ rootName?: string, maxBranches?: number, storagePrefix?: string, nowFn?: () => number }} [opts]
   */
  constructor(opts = {}) {
    this.maxBranches = Math.max(2, Math.floor(Number(opts.maxBranches) || MAX_BRANCHES));
    this.storagePrefix =
      typeof opts.storagePrefix === "string" && opts.storagePrefix.trim().length > 0
        ? opts.storagePrefix.replace(/[^a-zA-Z0-9_-]/g, "").slice(0, 16)
        : "";
    this._nowFn = typeof opts.nowFn === "function" ? opts.nowFn : () => Date.now();
    this._nextBranchSeq = 1;
    this._nextStorageSeq = 1;
    this.nodes = new Map();
    this.storageRefCounts = new Map();
    this.storageBytesByKey = new Map();
    this.storagePersistedByKey = new Map();
    this.activeBranchId = ROOT_BRANCH_ID;

    const rootName = sanitizeBranchName(opts.rootName, ROOT_BRANCH_ID);
    const rootNode = this._makeNode({
      id: ROOT_BRANCH_ID,
      name: rootName,
      parentId: null,
    });
    this.nodes.set(ROOT_BRANCH_ID, rootNode);
  }

  _makeNode({ id, name, parentId }) {
    return {
      id,
      name,
      parentId,
      firstChildId: null,
      lastChildId: null,
      prevSiblingId: null,
      nextSiblingId: null,
      childCount: 0,
      storageKey: null,
      persisted: null,
      forkMs: null,
      lastRestoreMs: null,
      snapshotBytes: null,
      opfsBytes: null,
      dirtyBlocks: 0,
      cowDeltaBytes: 0,
      hasGpu: false,
      hasGpuSurfaces: false,
      lastSavedInsnCount: null,
      lastSavedGpuComputeDispatches: 0,
      dirty: false,
      screenText: "",
      vtSnapshot: null,
      transcript: "",
      marker: "",
      createdAt: this._nowFn(),
    };
  }

  allocateStorageKey() {
    const seq = this._nextStorageSeq++;
    return this.storagePrefix ? `${this.storagePrefix}-snap-${seq}` : `snap-${seq}`;
  }

  size() {
    return this.nodes.size;
  }

  getBranch(id) {
    return this.nodes.get(id) || null;
  }

  getActiveBranch() {
    return this.nodes.get(this.activeBranchId) || this.nodes.get(ROOT_BRANCH_ID);
  }

  getSnapshotRefCount(storageKey) {
    if (!storageKey) return 0;
    return this.storageRefCounts.get(storageKey) || 0;
  }

  getTotalOpfsBytes() {
    let total = 0;
    for (const [key, count] of this.storageRefCounts.entries()) {
      if (count > 0 && this.storagePersistedByKey.get(key) === "opfs") {
        total += this.storageBytesByKey.get(key) || 0;
      }
    }
    return total;
  }

  _retainStorageKey(storageKey, bytes = 0, persisted = null) {
    if (!storageKey) return;
    const prev = this.storageRefCounts.get(storageKey) || 0;
    this.storageRefCounts.set(storageKey, prev + 1);
    if (Number.isFinite(bytes) && bytes > 0) {
      this.storageBytesByKey.set(storageKey, bytes);
    }
    if (persisted) {
      this.storagePersistedByKey.set(storageKey, persisted);
    }
  }

  _releaseStorageKey(storageKey, freedList) {
    if (!storageKey) return;
    const prev = this.storageRefCounts.get(storageKey) || 0;
    if (prev <= 1) {
      this.storageRefCounts.delete(storageKey);
      this.storageBytesByKey.delete(storageKey);
      this.storagePersistedByKey.delete(storageKey);
      freedList.push(storageKey);
    } else {
      this.storageRefCounts.set(storageKey, prev - 1);
    }
  }

  _hasName(candidate) {
    for (const node of this.nodes.values()) {
      if (node.name === candidate) return true;
    }
    return false;
  }

  /**
   * Generate a readable hierarchical branch name:
   * main -> branch-1, branch-2; branch-1 -> branch-1a, branch-1b; branch-1a -> branch-1a-1.
   *
   * @param {string} [parentId]
   * @returns {string}
   */
  generateChildName(parentId = this.activeBranchId) {
    const parent = this.nodes.get(parentId) || this.nodes.get(ROOT_BRANCH_ID);
    const parentName = parent ? parent.name : ROOT_BRANCH_ID;

    if (parentName === ROOT_BRANCH_ID) {
      for (let i = 1; i <= 999; i++) {
        const candidate = `branch-${i}`;
        if (!this._hasName(candidate)) return candidate;
      }
    }

    if (/^branch-\d+$/.test(parentName)) {
      for (let code = 97; code <= 122; code++) {
        const candidate = `${parentName}${String.fromCharCode(code)}`;
        if (!this._hasName(candidate)) return candidate;
      }
    }

    const base = parentName.slice(0, MAX_BRANCH_NAME_LEN - 4);
    for (let i = 1; i <= 999; i++) {
      const candidate = `${base}-${i}`;
      if (!this._hasName(candidate)) return candidate;
    }
    return `branch-${this._nextBranchSeq}`;
  }

  resolveUniqueName(rawName, parentId = this.activeBranchId) {
    const cleaned = sanitizeBranchName(rawName, "");
    if (!cleaned) {
      return this.generateChildName(parentId);
    }
    if (!this._hasName(cleaned)) {
      return cleaned;
    }
    const base = cleaned.slice(0, MAX_BRANCH_NAME_LEN - 4);
    for (let i = 2; i <= 999; i++) {
      const candidate = `${base}-${i}`;
      if (!this._hasName(candidate)) return candidate;
    }
    return `${base}-${this._nextBranchSeq}`;
  }

  _appendChildO1(parent, child) {
    child.parentId = parent.id;
    child.prevSiblingId = parent.lastChildId;
    child.nextSiblingId = null;
    if (parent.lastChildId !== null) {
      const last = this.nodes.get(parent.lastChildId);
      if (last) {
        last.nextSiblingId = child.id;
      }
    } else {
      parent.firstChildId = child.id;
    }
    parent.lastChildId = child.id;
    parent.childCount += 1;
  }

  getChildren(branchId) {
    const node = this.nodes.get(branchId);
    if (!node) return [];
    const out = [];
    let curId = node.firstChildId;
    let guard = 0;
    while (curId !== null && guard <= this.nodes.size) {
      const child = this.nodes.get(curId);
      if (!child) break;
      out.push(child);
      curId = child.nextSiblingId;
      guard++;
    }
    return out;
  }

  markDirty(branchId = this.activeBranchId) {
    const node = this.nodes.get(branchId);
    if (node) {
      node.dirty = true;
    }
  }

  /**
   * Observe live guest execution or mutation signals on a branch and mark it dirty
   * when RAM, CPU, console output, GPU frames/compute, input, or CoW disk state advanced.
   *
   * @param {string} [branchId]
   * @param {{
   *   input?: boolean,
   *   consoleOutput?: boolean,
   *   gpuFrame?: boolean,
   *   gpuCompute?: boolean,
   *   dirtyBlocks?: number,
   *   insnCount?: number,
   *   gpuComputeDispatches?: number,
   * }} [activity]
   * @returns {boolean} True iff the branch transitioned from clean to dirty.
   */
  noteLiveActivity(branchId = this.activeBranchId, activity = {}) {
    const node = this.nodes.get(branchId);
    if (!node || node.dirty) return false;
    const hasDiskDelta =
      typeof activity.dirtyBlocks === "number" &&
      Number.isFinite(activity.dirtyBlocks) &&
      activity.dirtyBlocks > node.dirtyBlocks;
    const hasComputeDelta =
      typeof activity.gpuComputeDispatches === "number" &&
      Number.isFinite(activity.gpuComputeDispatches) &&
      activity.gpuComputeDispatches > node.lastSavedGpuComputeDispatches;
    const hasCpuDelta =
      typeof activity.insnCount === "number" &&
      Number.isFinite(activity.insnCount) &&
      node.lastSavedInsnCount !== null &&
      activity.insnCount !== node.lastSavedInsnCount;
    if (
      activity.input === true ||
      activity.consoleOutput === true ||
      activity.gpuFrame === true ||
      activity.gpuCompute === true ||
      hasDiskDelta ||
      hasComputeDelta ||
      hasCpuDelta
    ) {
      node.dirty = true;
      return true;
    }
    return false;
  }

  /**
   * Decide whether the active branch must be checkpointed before switching away to
   * preserve its independent live OS timeline (suspend/resume semantics).
   *
   * @param {string} [branchId]
   * @param {{
   *   vmResumed?: boolean,
   *   insnCount?: number,
   *   dirtyBlocks?: number,
   *   gpuFrameCount?: number,
   *   gpuComputeDispatches?: number,
   * }} [liveState]
   * @returns {boolean}
   */
  shouldCheckpointBeforeSwitch(branchId = this.activeBranchId, liveState = {}) {
    const node = this.nodes.get(branchId);
    if (!node) return false;
    if (!node.storageKey || node.dirty || liveState.vmResumed === true) {
      return true;
    }
    if (
      typeof liveState.insnCount === "number" &&
      Number.isFinite(liveState.insnCount) &&
      (node.lastSavedInsnCount === null || liveState.insnCount !== node.lastSavedInsnCount)
    ) {
      return true;
    }
    if (
      typeof liveState.dirtyBlocks === "number" &&
      Number.isFinite(liveState.dirtyBlocks) &&
      liveState.dirtyBlocks > node.dirtyBlocks
    ) {
      return true;
    }
    if (
      typeof liveState.gpuFrameCount === "number" &&
      Number.isFinite(liveState.gpuFrameCount) &&
      liveState.gpuFrameCount > 0
    ) {
      return true;
    }
    if (
      typeof liveState.gpuComputeDispatches === "number" &&
      Number.isFinite(liveState.gpuComputeDispatches) &&
      liveState.gpuComputeDispatches > node.lastSavedGpuComputeDispatches
    ) {
      return true;
    }
    return false;
  }

  /**
   * Persist a captured live snapshot onto an existing branch in place.
   */
  checkpointBranch(branchId, meta = {}) {
    const node = this.nodes.get(branchId);
    if (!node) {
      throw new Error(`Unknown branch '${branchId}'`);
    }
    const storageKey = meta.storageKey || this.allocateStorageKey();
    const freedStorageKeys = [];
    const oldKey = node.storageKey;
    const snapBytes =
      typeof meta.snapshotBytes === "number" && Number.isFinite(meta.snapshotBytes)
        ? Math.max(0, meta.snapshotBytes)
        : null;
    const opfsBytes =
      typeof meta.opfsBytes === "number" && Number.isFinite(meta.opfsBytes)
        ? Math.max(0, meta.opfsBytes)
        : null;
    const persisted = meta.persisted === "opfs" || meta.persisted === "ram" ? meta.persisted : node.persisted;

    if (oldKey !== storageKey) {
      this._retainStorageKey(storageKey, opfsBytes || snapBytes || 0, persisted);
      if (oldKey) {
        this._releaseStorageKey(oldKey, freedStorageKeys);
      }
      node.storageKey = storageKey;
    } else {
      if (Number.isFinite(opfsBytes) && opfsBytes > 0) {
        this.storageBytesByKey.set(storageKey, opfsBytes);
      }
      if (persisted) {
        this.storagePersistedByKey.set(storageKey, persisted);
      }
    }

    node.persisted = persisted;
    if (typeof meta.forkMs === "number" && Number.isFinite(meta.forkMs)) {
      node.forkMs = meta.forkMs;
    }
    if (snapBytes !== null) {
      node.snapshotBytes = snapBytes;
    }
    if (opfsBytes !== null) {
      node.opfsBytes = opfsBytes;
    }
    if (typeof meta.dirtyBlocks === "number" && Number.isFinite(meta.dirtyBlocks)) {
      node.dirtyBlocks = Math.max(0, Math.floor(meta.dirtyBlocks));
      node.cowDeltaBytes = node.dirtyBlocks * COW_PAGE_SIZE_BYTES;
    } else if (typeof meta.cowDeltaBytes === "number" && Number.isFinite(meta.cowDeltaBytes)) {
      node.cowDeltaBytes = Math.max(0, Math.floor(meta.cowDeltaBytes));
    }
    if (typeof meta.hasGpu === "boolean") {
      node.hasGpu = meta.hasGpu;
    }
    if (typeof meta.hasGpuSurfaces === "boolean") {
      node.hasGpuSurfaces = meta.hasGpuSurfaces;
    }
    if (typeof meta.insnCount === "number" && Number.isFinite(meta.insnCount)) {
      node.lastSavedInsnCount = meta.insnCount;
    }
    if (
      typeof meta.gpuComputeDispatches === "number" &&
      Number.isFinite(meta.gpuComputeDispatches)
    ) {
      node.lastSavedGpuComputeDispatches = Math.max(0, Math.floor(meta.gpuComputeDispatches));
    }
    if (typeof meta.screenText === "string") {
      node.screenText = meta.screenText;
    }
    if (meta.vtSnapshot instanceof Uint8Array || meta.vtSnapshot === null) {
      node.vtSnapshot = meta.vtSnapshot;
    }
    if (typeof meta.transcript === "string") {
      node.transcript = meta.transcript;
    }
    if (typeof meta.marker === "string") {
      node.marker = meta.marker;
    }
    node.dirty = false;

    return { branch: node, freedStorageKeys };
  }

  /**
   * Create a new child branch off `parentId` (defaults to active branch), sharing
   * the freshly captured storage key with the parent if the parent had no snapshot
   * or had unsaved dirty mutations.
   */
  forkBranch(opts = {}) {
    const parentId = opts.parentId || this.activeBranchId;
    const parent = this.nodes.get(parentId);
    if (!parent) {
      throw new Error(`Parent branch '${parentId}' does not exist`);
    }
    if (this.nodes.size >= this.maxBranches) {
      throw new Error(`Branch limit reached (${this.maxBranches}); delete a branch first`);
    }

    const storageKey = opts.storageKey || this.allocateStorageKey();
    const freedStorageKeys = [];
    const snapBytes =
      typeof opts.snapshotBytes === "number" && Number.isFinite(opts.snapshotBytes)
        ? Math.max(0, opts.snapshotBytes)
        : null;
    const opfsBytes =
      typeof opts.opfsBytes === "number" && Number.isFinite(opts.opfsBytes)
        ? Math.max(0, opts.opfsBytes)
        : null;
    const persisted = opts.persisted === "opfs" || opts.persisted === "ram" ? opts.persisted : null;
    const dirtyBlocks =
      typeof opts.dirtyBlocks === "number" && Number.isFinite(opts.dirtyBlocks)
        ? Math.max(0, Math.floor(opts.dirtyBlocks))
        : 0;
    const cowDeltaBytes =
      typeof opts.cowDeltaBytes === "number" && Number.isFinite(opts.cowDeltaBytes)
        ? Math.max(0, Math.floor(opts.cowDeltaBytes))
        : dirtyBlocks * COW_PAGE_SIZE_BYTES;

    const parentAdvanced =
      typeof opts.insnCount === "number" &&
      Number.isFinite(opts.insnCount) &&
      parent.lastSavedInsnCount !== null &&
      opts.insnCount !== parent.lastSavedInsnCount;
    const shouldUpdateParent =
      opts.captureParentIfMissingOrDirty !== false &&
      (parent.storageKey === null ||
        parent.dirty ||
        parentAdvanced ||
        opts.forceUpdateParent === true);

    if (shouldUpdateParent) {
      const oldParentKey = parent.storageKey;
      if (oldParentKey !== storageKey) {
        this._retainStorageKey(storageKey, opfsBytes || snapBytes || 0, persisted);
        if (oldParentKey) {
          this._releaseStorageKey(oldParentKey, freedStorageKeys);
        }
      } else {
        if (Number.isFinite(opfsBytes) && opfsBytes > 0) {
          this.storageBytesByKey.set(storageKey, opfsBytes);
        }
        if (persisted) {
          this.storagePersistedByKey.set(storageKey, persisted);
        }
      }
      parent.storageKey = storageKey;
      parent.persisted = persisted;
      if (parent.forkMs === null && typeof opts.forkMs === "number" && Number.isFinite(opts.forkMs)) {
        parent.forkMs = opts.forkMs;
      }
      parent.snapshotBytes = snapBytes;
      parent.opfsBytes = opfsBytes;
      parent.dirtyBlocks = dirtyBlocks;
      parent.cowDeltaBytes = cowDeltaBytes;
      parent.hasGpu = Boolean(opts.hasGpu);
      if (typeof opts.hasGpuSurfaces === "boolean") {
        parent.hasGpuSurfaces = opts.hasGpuSurfaces;
      }
      if (typeof opts.insnCount === "number" && Number.isFinite(opts.insnCount)) {
        parent.lastSavedInsnCount = opts.insnCount;
      }
      if (
        typeof opts.gpuComputeDispatches === "number" &&
        Number.isFinite(opts.gpuComputeDispatches)
      ) {
        parent.lastSavedGpuComputeDispatches = Math.max(0, Math.floor(opts.gpuComputeDispatches));
      }
      if (typeof opts.screenText === "string") parent.screenText = opts.screenText;
      if (opts.vtSnapshot instanceof Uint8Array || opts.vtSnapshot === null) {
        parent.vtSnapshot = opts.vtSnapshot;
      }
      if (typeof opts.transcript === "string") parent.transcript = opts.transcript;
      parent.dirty = false;
    }

    const id = `br-${this._nextBranchSeq++}`;
    const name = this.resolveUniqueName(opts.name, parent.id);
    const child = this._makeNode({ id, name, parentId: parent.id });
    child.storageKey = storageKey;
    child.persisted = persisted;
    child.forkMs =
      typeof opts.forkMs === "number" && Number.isFinite(opts.forkMs) ? opts.forkMs : null;
    child.snapshotBytes = snapBytes;
    child.opfsBytes = opfsBytes;
    child.dirtyBlocks = dirtyBlocks;
    child.cowDeltaBytes = cowDeltaBytes;
    child.hasGpu = Boolean(opts.hasGpu);
    child.hasGpuSurfaces = Boolean(opts.hasGpuSurfaces);
    if (typeof opts.insnCount === "number" && Number.isFinite(opts.insnCount)) {
      child.lastSavedInsnCount = opts.insnCount;
    }
    if (
      typeof opts.gpuComputeDispatches === "number" &&
      Number.isFinite(opts.gpuComputeDispatches)
    ) {
      child.lastSavedGpuComputeDispatches = Math.max(0, Math.floor(opts.gpuComputeDispatches));
    }
    child.screenText = typeof opts.screenText === "string" ? opts.screenText : "";
    child.vtSnapshot = opts.vtSnapshot instanceof Uint8Array ? opts.vtSnapshot : null;
    child.transcript = typeof opts.transcript === "string" ? opts.transcript : "";
    child.marker = typeof opts.marker === "string" ? opts.marker : "";
    child.dirty = false;

    this._retainStorageKey(storageKey, opfsBytes || snapBytes || 0, persisted);
    this.nodes.set(id, child);
    this._appendChildO1(parent, child);

    if (opts.activate !== false) {
      this.activeBranchId = id;
    }

    return { branch: child, freedStorageKeys };
  }

  /**
   * Switch active branch pointer after a live VM restore completes.
   */
  switchBranch(targetId, metrics = {}) {
    const node = this.nodes.get(targetId);
    if (!node) {
      throw new Error(`Branch '${targetId}' does not exist`);
    }
    this.activeBranchId = node.id;
    if (typeof metrics.restoreMs === "number" && Number.isFinite(metrics.restoreMs)) {
      node.lastRestoreMs = metrics.restoreMs;
    }
    if (typeof metrics.dirtyBlocks === "number" && Number.isFinite(metrics.dirtyBlocks)) {
      node.dirtyBlocks = Math.max(0, Math.floor(metrics.dirtyBlocks));
      node.cowDeltaBytes = node.dirtyBlocks * COW_PAGE_SIZE_BYTES;
    }
    if (typeof metrics.hasGpuSurfaces === "boolean") {
      node.hasGpuSurfaces = metrics.hasGpuSurfaces;
    }
    if (typeof metrics.insnCount === "number" && Number.isFinite(metrics.insnCount)) {
      node.lastSavedInsnCount = metrics.insnCount;
    }
    node.lastSavedGpuComputeDispatches = 0;
    node.dirty = false;
    return node;
  }

  /**
   * Delete a non-root branch in O(1) for intermediate reparenting or prune its
   * entire subtree cleanly while returning all newly unreferenced storage keys.
   *
   * @param {string} branchId
   * @param {{ mode?: "reparent" | "prune" }} [opts]
   */
  deleteBranch(branchId, { mode = "reparent" } = {}) {
    if (branchId === ROOT_BRANCH_ID) {
      return {
        ok: false,
        reason: "Cannot delete root branch",
        deletedIds: [],
        reparentedChildIds: [],
        nextActiveId: this.activeBranchId,
        switchedActive: false,
        freedStorageKeys: [],
      };
    }
    const node = this.nodes.get(branchId);
    if (!node) {
      return {
        ok: false,
        reason: `Branch '${branchId}' not found`,
        deletedIds: [],
        reparentedChildIds: [],
        nextActiveId: this.activeBranchId,
        switchedActive: false,
        freedStorageKeys: [],
      };
    }
    const parent = this.nodes.get(node.parentId);
    if (!parent) {
      return {
        ok: false,
        reason: "Parent branch missing",
        deletedIds: [],
        reparentedChildIds: [],
        nextActiveId: this.activeBranchId,
        switchedActive: false,
        freedStorageKeys: [],
      };
    }

    const prevSib = node.prevSiblingId ? this.nodes.get(node.prevSiblingId) : null;
    const nextSib = node.nextSiblingId ? this.nodes.get(node.nextSiblingId) : null;
    const freedStorageKeys = [];

    if (mode === "prune") {
      // Unlink node from parent's doubly-linked child list in O(1).
      if (prevSib) {
        prevSib.nextSiblingId = node.nextSiblingId;
      } else {
        parent.firstChildId = node.nextSiblingId;
      }
      if (nextSib) {
        nextSib.prevSiblingId = node.prevSiblingId;
      } else {
        parent.lastChildId = node.prevSiblingId;
      }
      parent.childCount = Math.max(0, parent.childCount - 1);

      // Iterative subtree walk (no recursion depth limit).
      const deletedIds = [];
      const stack = [node.id];
      let activeDeleted = false;
      while (stack.length > 0) {
        const curId = stack.pop();
        const cur = this.nodes.get(curId);
        if (!cur) continue;
        if (cur.id === this.activeBranchId) {
          activeDeleted = true;
        }
        let childId = cur.firstChildId;
        while (childId !== null) {
          const child = this.nodes.get(childId);
          if (!child) break;
          stack.push(child.id);
          childId = child.nextSiblingId;
        }
        this.nodes.delete(cur.id);
        deletedIds.push(cur.id);
        this._releaseStorageKey(cur.storageKey, freedStorageKeys);
      }

      if (activeDeleted) {
        this.activeBranchId = parent.id;
      }
      return {
        ok: true,
        deletedIds,
        reparentedChildIds: [],
        nextActiveId: this.activeBranchId,
        switchedActive: activeDeleted,
        freedStorageKeys,
      };
    }

    // Default "reparent": splice node's child list directly into parent's sibling
    // list in O(1) pointer updates and update parentId on direct children.
    const reparentedChildIds = [];
    if (node.firstChildId !== null) {
      const firstChild = this.nodes.get(node.firstChildId);
      const lastChild = this.nodes.get(node.lastChildId);
      if (firstChild && lastChild) {
        let curChildId = firstChild.id;
        while (curChildId !== null) {
          const c = this.nodes.get(curChildId);
          if (!c) break;
          c.parentId = parent.id;
          reparentedChildIds.push(c.id);
          curChildId = c.nextSiblingId;
        }
        firstChild.prevSiblingId = node.prevSiblingId;
        lastChild.nextSiblingId = node.nextSiblingId;
        if (prevSib) {
          prevSib.nextSiblingId = firstChild.id;
        } else {
          parent.firstChildId = firstChild.id;
        }
        if (nextSib) {
          nextSib.prevSiblingId = lastChild.id;
        } else {
          parent.lastChildId = lastChild.id;
        }
        parent.childCount = Math.max(0, parent.childCount - 1 + reparentedChildIds.length);
      }
    } else {
      if (prevSib) {
        prevSib.nextSiblingId = node.nextSiblingId;
      } else {
        parent.firstChildId = node.nextSiblingId;
      }
      if (nextSib) {
        nextSib.prevSiblingId = node.prevSiblingId;
      } else {
        parent.lastChildId = node.prevSiblingId;
      }
      parent.childCount = Math.max(0, parent.childCount - 1);
    }

    this.nodes.delete(node.id);
    this._releaseStorageKey(node.storageKey, freedStorageKeys);

    const switchedActive = this.activeBranchId === node.id;
    if (switchedActive) {
      this.activeBranchId = parent.id;
    }

    return {
      ok: true,
      deletedIds: [node.id],
      reparentedChildIds,
      nextActiveId: this.activeBranchId,
      switchedActive,
      freedStorageKeys,
    };
  }

  /**
   * Return the ancestor set from the active branch up to root for DAG highlighting.
   *
   * @returns {Set<string>}
   */
  getActiveLineageSet() {
    const lineage = new Set();
    let cur = this.nodes.get(this.activeBranchId) || null;
    let guard = 0;
    while (cur && guard <= this.nodes.size) {
      lineage.add(cur.id);
      cur = cur.parentId ? this.nodes.get(cur.parentId) : null;
      guard++;
    }
    return lineage;
  }

  /**
   * Reset the tree to a fresh single root branch and return all freed storage keys.
   *
   * @returns {string[]}
   */
  reset() {
    const freed = Array.from(this.storageRefCounts.keys());
    this.nodes.clear();
    this.storageRefCounts.clear();
    this.storageBytesByKey.clear();
    this.storagePersistedByKey.clear();
    this._nextBranchSeq = 1;
    this.activeBranchId = ROOT_BRANCH_ID;
    const rootNode = this._makeNode({
      id: ROOT_BRANCH_ID,
      name: ROOT_BRANCH_ID,
      parentId: null,
    });
    this.nodes.set(ROOT_BRANCH_ID, rootNode);
    return freed;
  }
}

/**
 * Compute deterministic rail-lane coordinates and Bezier edge descriptors for
 * rendering the ForkTreeStore as an interactive SVG + DOM DAG.
 *
 * @param {ForkTreeStore} store
 */
export function computeForkTreeLayout(store) {
  const root = store.getBranch(ROOT_BRANCH_ID);
  if (!root) {
    return { rows: [], edges: [], maxLane: 0, totalRows: 0 };
  }

  const activeLineage = store.getActiveLineageSet();
  const rows = [];
  const edges = [];
  const rowById = new Map();
  let maxLane = 0;
  let nextLane = 1;

  // Iterative pre-order walk: first child stays on parent's vertical rail;
  // additional sibling forks open new lanes to the right.
  const stack = [{ node: root, depth: 0, lane: 0 }];
  while (stack.length > 0) {
    const { node, depth, lane } = stack.pop();
    const row = rows.length;
    if (lane > maxLane) maxLane = lane;

    const parentRowInfo = node.parentId ? rowById.get(node.parentId) : null;
    const entry = {
      id: node.id,
      name: node.name,
      parentId: node.parentId,
      parentName: parentRowInfo ? parentRowInfo.name : null,
      depth,
      row,
      lane,
      colorIdx: lane % 5,
      isRoot: node.id === ROOT_BRANCH_ID,
      isActive: node.id === store.activeBranchId,
      isActiveLineage: activeLineage.has(node.id),
      branch: node,
    };
    rows.push(entry);
    rowById.set(node.id, entry);

    if (parentRowInfo) {
      edges.push({
        fromId: parentRowInfo.id,
        toId: node.id,
        fromRow: parentRowInfo.row,
        fromLane: parentRowInfo.lane,
        toRow: row,
        toLane: lane,
        colorIdx: lane % 5,
        isActivePath: activeLineage.has(parentRowInfo.id) && activeLineage.has(node.id),
      });
    }

    const children = store.getChildren(node.id);
    // Assign lanes left-to-right so child 0 inherits parent's lane, and
    // siblings allocate monotonic lanes, then push in reverse for pre-order pop.
    const planned = children.map((child, idx) => ({
      node: child,
      depth: depth + 1,
      lane: idx === 0 ? lane : nextLane++,
    }));
    for (let i = planned.length - 1; i >= 0; i--) {
      stack.push(planned[i]);
    }
  }

  return {
    rows,
    edges,
    maxLane,
    totalRows: rows.length,
  };
}
