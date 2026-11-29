import { Ghostty, Terminal, init as initGhostty } from "ghostty-web";
import {
  MipsHudController,
  canInstantBootCpuSelection,
  canUseSharedMemory,
  parseCpuParam,
  resolveCpuSelection,
} from "./mips-hud.js";
import {
  PLAYGROUND_PROFILE,
  buildWebGpuTierPopover,
  canSaveWorkspace,
  canStartFork,
  canStartRestore,
  canStartSnapshot,
  computeToolbarState,
  detectBrowserFamily,
  formatMiB,
  formatMs,
  formatOpfsResumeBadge,
  formatOpfsSavedBadge,
  formatSnapshotFilename,
  normalizeFocusedVmId,
  normalizePlaygroundProfile,
  resolveInitialUrlConfig,
  resolveTargetVmId,
  shouldShowMetal3dChip,
} from "./vm-ui-state.js";

const KIDO_THEME = {
  background: "#050505",
  foreground: "#f4f2ee",
  cursor: "#f8c446",
  cursorAccent: "#090909",
  selectionBackground: "#3b3014",
  selectionForeground: "#f4f2ee",
  black: "#191917",
  red: "#ff7b66",
  green: "#6ee09c",
  yellow: "#f8c446",
  blue: "#7aa7ff",
  magenta: "#d69bff",
  cyan: "#6fd6d6",
  white: "#f4f2ee",
  brightBlack: "#5c5852",
  brightRed: "#ff9b8a",
  brightGreen: "#8eedb4",
  brightYellow: "#ffd66e",
  brightBlue: "#9dc0ff",
  brightMagenta: "#e4bcff",
  brightCyan: "#96e5e5",
  brightWhite: "#ffffff",
};

const encoder = new TextEncoder();
const LIVE_SNAPSHOT_COMPRESSION = "lz4";
const FORK_SNAPSHOT_COMPRESSION = "raw";
const TERM_FONT_SIZE = 13.5;
const TERM_FONT_SIZE_SPLIT = 12;
const TERM_FONT_FAMILY = 'ui-monospace, "SF Mono", Menlo, Consolas, monospace';
const TERM_BLINK_MS = 530;

const elApp = document.getElementById("app");
const elStage = document.getElementById("stage");
const elStatMips = document.getElementById("stat-mips");
const elStatChunks = document.getElementById("stat-chunks");
const elStatCache = document.getElementById("stat-cache");
const elSnapStatus = document.getElementById("snap-status");
const elSnapPill = document.getElementById("snap-pill");
const btnDownloadSnap = document.getElementById("btn-download-snap");

const elPanePrimary = document.getElementById("pane-primary");
const elPanePrimaryFocus = document.getElementById("pane-primary-focus");
const elPanePrimaryBadge = document.getElementById("pane-primary-badge");
const elTermMeta = document.getElementById("term-meta");
const elTerminal = document.getElementById("terminal");
const elOverlay = document.getElementById("overlay");
const elOverlayLabel = document.getElementById("overlay-label");
const elOverlayPct = document.getElementById("overlay-pct");
const elProgressTrack = document.getElementById("progress-track");
const elProgressFill = document.getElementById("progress-fill");
const elOverlaySub = document.getElementById("overlay-sub");
const elOverlayCache = document.getElementById("overlay-cache");
const elOverlayError = document.getElementById("overlay-error");

const elPaneFork = document.getElementById("pane-fork");
const elPaneForkFocus = document.getElementById("pane-fork-focus");
const elPaneForkBadge = document.getElementById("pane-fork-badge");
const elForkLatency = document.getElementById("fork-latency");
const elForkMeta = document.getElementById("fork-meta");
const btnCloseFork = document.getElementById("btn-close-fork");
const elTerminalFork = document.getElementById("terminal-fork");
const elOverlayFork = document.getElementById("overlay-fork");
const elOverlayForkLabel = document.getElementById("overlay-fork-label");
const elOverlayForkPct = document.getElementById("overlay-fork-pct");
const elProgressForkTrack = document.getElementById("progress-fork-track");
const elProgressForkFill = document.getElementById("progress-fork-fill");
const elOverlayForkSub = document.getElementById("overlay-fork-sub");
const elOverlayForkCache = document.getElementById("overlay-fork-cache");
const elOverlayForkError = document.getElementById("overlay-fork-error");

const btnModeMinimal = document.getElementById("btn-mode-minimal");
const btnModeEmlx = document.getElementById("btn-mode-emlx");
const elGpuTierWrap = document.getElementById("gpu-tier-wrap");
const btnGpuTier = document.getElementById("btn-gpu-tier");
const elGpuPopover = document.getElementById("gpu-popover");
const elGpuPopoverHead = document.getElementById("gpu-popover-head");
const elGpuPopoverBody = document.getElementById("gpu-popover-body");
const elGpuPopoverAdapter = document.getElementById("gpu-popover-adapter");
const elGpuPopoverCopy = document.getElementById("gpu-popover-copy");
const elGpuFlagCode = document.getElementById("gpu-flag-code");
const btnCopyWebGpuFlag = document.getElementById("btn-copy-webgpu-flag");
const elPaneGpuCanvas = document.getElementById("pane-gpu-canvas");
const elGpuCanvasWrap = document.getElementById("gpu-canvas-wrap");
const elGpuCanvasFps = document.getElementById("gpu-canvas-fps");
const elGpuCanvasRes = document.getElementById("gpu-canvas-res");
const btnHideGpuCanvas = document.getElementById("btn-hide-gpu-canvas");
const btnShowGpuCanvas = document.getElementById("btn-show-gpu-canvas");
const elWgslBar = document.getElementById("wgsl-bar");
const elWgslCount = document.getElementById("wgsl-count");
const elWgslFeed = document.getElementById("wgsl-feed");
const elCmdbarLabel = document.getElementById("cmdbar-label");
const elCmdChipsMinimal = document.getElementById("cmd-chips");
const elCmdChipsEmlx = document.getElementById("cmd-chips-emlx");
const btnChipMetal3d = document.getElementById("chip-metal-3d");

const btnSaveWs = document.getElementById("btn-save-ws");
const btnSnapshot = document.getElementById("btn-snapshot");
const btnRestore = document.getElementById("btn-restore");
const btnFork = document.getElementById("btn-fork");
const btnReset = document.getElementById("btn-reset");
const btnColdBoot = document.getElementById("btn-cold-boot");
const elMipsHud = document.getElementById("mips-hud");
const btnToggleHud = document.getElementById("btn-toggle-hud");
const btnHudCollapse = document.getElementById("btn-hud-collapse");
const cmdChips = Array.from(document.querySelectorAll(".chip"));

let wasmModulePromise = null;
let smpWasmModulePromise = null;
let ghosttyWasmModule = null;
const sabAvailable = canUseSharedMemory(window);
const hostCoreCount = Math.max(1, Math.floor(Number(navigator.hardwareConcurrency) || 4));
let cpuPlan = parseCpuParam(window.location.search, hostCoreCount, sabAvailable);
let mipsHud = null;

class TranscriptRing {
  constructor(maxChars = 131072, trimTarget = 65536) {
    this.maxChars = maxChars;
    this.trimTarget = trimTarget;
    this.chunks = [];
    this.totalLen = 0;
    this.cachedStr = "";
    this.dirty = false;
  }

  append(str) {
    if (!str) return;
    this.chunks.push(str);
    this.totalLen += str.length;
    this.dirty = true;
    if (this.totalLen > this.maxChars) {
      let dropIdx = 0;
      let remain = this.totalLen;
      while (
        dropIdx < this.chunks.length - 1 &&
        remain - this.chunks[dropIdx].length >= this.trimTarget
      ) {
        remain -= this.chunks[dropIdx].length;
        dropIdx++;
      }
      if (dropIdx > 0) {
        this.chunks.splice(0, dropIdx);
        this.totalLen = remain;
      }
      if (this.totalLen > this.maxChars) {
        const joined = this.chunks.join("");
        const cut = joined.slice(joined.length - this.trimTarget);
        const nl = cut.indexOf("\n");
        const trimmed = nl >= 0 && nl + 1 < cut.length ? cut.slice(nl + 1) : cut;
        this.chunks = [trimmed];
        this.totalLen = trimmed.length;
      }
    }
  }

  clear() {
    this.chunks.length = 0;
    this.totalLen = 0;
    this.cachedStr = "";
    this.dirty = false;
  }

  toString() {
    if (this.dirty) {
      this.cachedStr = this.chunks.join("");
      this.dirty = false;
    }
    return this.cachedStr;
  }
}

let term = null;
let primaryTermRenderCtrl = null;
let resizeObserver = null;
let resizeTimer = null;
let worker = null;
let decoder = new TextDecoder("utf-8", { fatal: false });
let vmReady = false;
let bootGeneration = 0;
const primaryTranscriptRing = new TranscriptRing();
let primaryBootInfo = null;
let savedSnapshot = null;
let vmOpInFlight = null;
let snapNoticeTimer = null;
let workspaceAvailable = true;
let workspaceDirty = false;
let workspaceSavedAt = 0;
let workspaceBytes = 0;
let workspaceResumeMs = 0;
let resumedFromWorkspace = false;
let lastAutoSaveAt = 0;
let lastSavedDirtyBlocks = 0;
const AUTO_SAVE_COOLDOWN_MS = 10000;
let nextRequestId = 1;
const pendingPrimaryRequests = new Map();
const pendingForkRequests = new Map();

let forkTerm = null;
let forkTermRenderCtrl = null;
let forkResizeObserver = null;
let forkResizeTimer = null;
let forkWorker = null;
let forkDecoder = new TextDecoder("utf-8", { fatal: false });
let forkOpen = false;
let forkReady = false;
let forkGeneration = 0;
const forkTranscriptRing = new TranscriptRing();
let focusedVmId = 1;
let activePane = "primary";
let activeProfile = PLAYGROUND_PROFILE.MINIMAL;
const knownSmpSnapshotCpusByProfile = Object.create(null);
let metalInfo = null;
let gpuPopoverOpen = false;
let gpuCopyResetTimer = null;
let wgslCompiledCount = 0;
let wgslRecentKernels = [];
const MAX_WGSL_FEED_ITEMS = 12;
let gpuCanvasVisible = false;
let gpuCanvasUserHidden = false;
let hasMetal3dDemo = false;
let gpuCanvasState = {
  hasFrames: false,
  width: 0,
  height: 0,
  fps: 0,
  frameCount: 0,
};
const browserFamily = detectBrowserFamily(navigator.userAgent);

let latestStats = {
  ready: false,
  mode: "instant",
  mips: 0,
  maxMips: 0,
  idle: false,
  insnCount: 0,
  fetchedChunks: 0,
  fetchedBytes: 0,
  dirtyBlocks: 0,
  wfiIdleCount: 0,
  tlbMisses: 0,
  jitBlocks: 0,
  jitInsns: 0,
  interpInsns: 0,
  jitHotPages: 0,
  jitTableCapacity: 0,
  opfsDiskEnabled: false,
  opfsDiskHits: 0,
  opfsDiskMisses: 0,
  opfsAvgHitMs: 0,
  xhrAvgMissMs: 0,
  batchInsns: 50_000,
  restoreMs: 0,
  downloadMs: 0,
  totalMs: 0,
  cached: false,
  lastSnapshotMs: 0,
  lastRestoreMs: 0,
  lastForkMs: 0,
  lastForkCaptureMs: 0,
  lastForkBootMs: 0,
  numVcpus: 1,
  smpMode: false,
  smpSnapshotCpus: 0,
  onlineMask: 1,
  runningMask: 0,
  perCpuMips: [],
  perCpuStates: [],
  ramMib: 0,
};

let forkStats = {
  ready: false,
  open: false,
  mips: 0,
  maxMips: 0,
  insnCount: 0,
  fetchedChunks: 0,
  fetchedBytes: 0,
  dirtyBlocks: 0,
  captureMs: 0,
  restoreMs: 0,
  totalMs: 0,
  lastSnapshotMs: 0,
  lastRestoreMs: 0,
  snapshotBytes: 0,
  ramMib: 0,
};

function sanitizeTerminalText(str) {
  return String(str).replace(/[\u0000-\u001f\u007f-\u009f]/g, "");
}

const PROD_ASSETS_ORIGIN = "https://assets.play.kido.sh";
const PROD_ASSETS_BASE = `${PROD_ASSETS_ORIGIN}/r4/`;
const PROD_EMLX_ASSETS_BASE = `${PROD_ASSETS_ORIGIN}/emlx/`;
const PROD_WISP_URL = "wss://wisp.play.kido.sh/";
const PROD_KL_MIRROR_BASE = "https://kl.kido.sh/";

function isTrustedAssetsOrigin(origin) {
  return origin === window.location.origin || origin === PROD_ASSETS_ORIGIN;
}

function resolveAssetsBase(profile = activeProfile) {
  const params = new URLSearchParams(window.location.search);
  const raw = params.get("assets");
  if (raw) {
    // Allow only safe same-origin or official R2 assets paths with no traversal or query/fragment injection.
    try {
      const parsed = new URL(raw, window.location.href);
      const okProto =
        parsed.origin === PROD_ASSETS_ORIGIN
          ? parsed.protocol === "https:"
          : parsed.protocol === "http:" || parsed.protocol === "https:";
      const okOrigin = isTrustedAssetsOrigin(parsed.origin);
      const segs = parsed.pathname.split("/").filter(Boolean);
      const hasTraversal = segs.some((seg) => {
        const d = decodeURIComponent(seg);
        return d === "." || d === ".." || d.includes("/") || d.includes("\\");
      });
      if (okProto && okOrigin && !hasTraversal && !raw.includes("?") && !raw.includes("#")) {
        parsed.search = "";
        parsed.hash = "";
        if (!parsed.pathname.endsWith("/")) {
          parsed.pathname += "/";
        }
        return parsed.href;
      }
    } catch {
      // Fall through to default.
    }
  }
  const host = window.location.hostname.toLowerCase();
  if (profile === PLAYGROUND_PROFILE.EMLX) {
    const envEmlx = import.meta.env.VITE_EMLX_ASSETS_BASE;
    if (typeof envEmlx === "string" && envEmlx.length > 0) {
      return envEmlx.endsWith("/") ? envEmlx : `${envEmlx}/`;
    }
    if (host === "play.kido.sh" || host.endsWith(".pages.dev")) {
      return PROD_EMLX_ASSETS_BASE;
    }
    return new URL("./vm-emlx/", window.location.href).href;
  }
  const envBase = import.meta.env.VITE_ASSETS_BASE;
  if (typeof envBase === "string" && envBase.length > 0) {
    return envBase.endsWith("/") ? envBase : `${envBase}/`;
  }
  if (host === "play.kido.sh" || host.endsWith(".pages.dev")) {
    return PROD_ASSETS_BASE;
  }
  return new URL("./vm/", window.location.href).href;
}

function setGpuPopoverOpen(open) {
  gpuPopoverOpen = Boolean(open);
  if (elGpuPopover) {
    elGpuPopover.hidden = !gpuPopoverOpen;
  }
  if (btnGpuTier) {
    btnGpuTier.setAttribute("aria-expanded", String(gpuPopoverOpen));
  }
}

function updateMetal3dChipVisibility() {
  if (!btnChipMetal3d) return;
  btnChipMetal3d.hidden = !shouldShowMetal3dChip({
    profile: activeProfile,
    gpuAvailable: Boolean(metalInfo?.available),
    hasMetal3dDemo,
    hasGpuFrames: gpuCanvasState.hasFrames,
  });
}

function renderGpuTierBadge() {
  if (!elGpuTierWrap || !btnGpuTier) return;
  if (!metalInfo) {
    elGpuTierWrap.hidden = true;
    setGpuPopoverOpen(false);
    updateMetal3dChipVisibility();
    return;
  }
  const pop = buildWebGpuTierPopover(metalInfo, browserFamily);
  elGpuTierWrap.hidden = false;
  btnGpuTier.textContent = pop.pillText;
  btnGpuTier.classList.remove("tier-0", "tier-1", "tier-2", "tier-off");
  btnGpuTier.classList.add(pop.tierClass);
  btnGpuTier.title = `${pop.headline} | ${pop.body}`;

  if (elGpuPopoverHead) elGpuPopoverHead.textContent = pop.headline;
  if (elGpuPopoverBody) elGpuPopoverBody.textContent = pop.body;
  if (elGpuPopoverAdapter) {
    elGpuPopoverAdapter.textContent = pop.adapterText;
    elGpuPopoverAdapter.hidden = !pop.adapterText;
  }
  if (elGpuPopoverCopy && elGpuFlagCode) {
    if (pop.copyText) {
      elGpuFlagCode.textContent = pop.copyText;
      elGpuPopoverCopy.hidden = false;
    } else {
      elGpuPopoverCopy.hidden = true;
    }
  }
  updateMetal3dChipVisibility();
}

function resetWgslFeed() {
  wgslCompiledCount = 0;
  wgslRecentKernels = [];
  renderWgslFeed();
}

function setGpuCanvasVisible(visible, { userAction = false } = {}) {
  const next = Boolean(visible);
  if (userAction) {
    gpuCanvasUserHidden = !next;
  }
  gpuCanvasVisible = next;
  if (elPaneGpuCanvas) {
    elPaneGpuCanvas.hidden = !next;
  }
  if (btnShowGpuCanvas) {
    btnShowGpuCanvas.hidden = !gpuCanvasState.hasFrames || next;
  }
  if (elStage) {
    elStage.classList.toggle("has-gpu-canvas", next);
  }
  if (elApp) {
    elApp.classList.toggle("has-gpu-canvas", next);
  }
  requestAnimationFrame(() => {
    refitAllTerminals();
  });
}

function resetGpuCanvasUi() {
  gpuCanvasUserHidden = false;
  hasMetal3dDemo = false;
  gpuCanvasState = {
    hasFrames: false,
    width: 0,
    height: 0,
    fps: 0,
    frameCount: 0,
  };
  if (elGpuCanvasFps) elGpuCanvasFps.textContent = "-- fps";
  if (elGpuCanvasRes) elGpuCanvasRes.textContent = "0x0";
  setGpuCanvasVisible(false);
  updateMetal3dChipVisibility();
}

function attachFreshOffscreenCanvas(targetWorker) {
  if (!elGpuCanvasWrap || !targetWorker) return;
  const fresh = document.createElement("canvas");
  fresh.id = "gpu-canvas";
  fresh.className = "gpu-canvas";
  fresh.width = 512;
  fresh.height = 512;
  fresh.setAttribute("aria-label", "Live WebGPU 3D output");
  elGpuCanvasWrap.replaceChildren(fresh);
  if (typeof fresh.transferControlToOffscreen !== "function") {
    return;
  }
  try {
    const offscreen = fresh.transferControlToOffscreen();
    const scaleMilli = Math.max(1000, Math.round((window.devicePixelRatio || 1) * 1000));
    targetWorker.postMessage({ type: "attach-canvas", canvas: offscreen, scaleMilli }, [offscreen]);
  } catch {
    // Non-fatal fallback if OffscreenCanvas transfer is unavailable.
  }
}

function handleGpuFramePresented(msg) {
  const width = Number(msg.width || 0);
  const height = Number(msg.height || 0);
  const fps = Number(msg.fps || 0);
  const frameCount = Number(msg.frameCount || gpuCanvasState.frameCount + 1);
  gpuCanvasState = {
    hasFrames: true,
    width,
    height,
    fps,
    frameCount,
  };
  if (elGpuCanvasFps) {
    elGpuCanvasFps.textContent = `${Math.max(1, Math.round(fps))} fps`;
  }
  if (elGpuCanvasRes) {
    elGpuCanvasRes.textContent = `${width}x${height}`;
  }
  if (!gpuCanvasUserHidden && !gpuCanvasVisible) {
    setGpuCanvasVisible(true);
  } else if (btnShowGpuCanvas) {
    btnShowGpuCanvas.hidden = gpuCanvasVisible;
  }
  updateMetal3dChipVisibility();
}

function recordWgslKernel(msg) {
  wgslCompiledCount = Math.max(wgslCompiledCount + 1, Number(msg.totalCompiled || 0));
  const entry = {
    name: String(msg.name || "kernel"),
    compileMs: Number(msg.compileMs || 0),
    tierCode: String(msg.tierCode || metalInfo?.tierCode || "T2"),
  };
  wgslRecentKernels.unshift(entry);
  if (wgslRecentKernels.length > MAX_WGSL_FEED_ITEMS) {
    wgslRecentKernels.length = MAX_WGSL_FEED_ITEMS;
  }
  renderWgslFeed();
}

function renderWgslFeed() {
  if (!elWgslBar || !elWgslCount || !elWgslFeed) return;
  const showBar = activeProfile === PLAYGROUND_PROFILE.EMLX || wgslCompiledCount > 0;
  elWgslBar.hidden = !showBar;
  elWgslCount.textContent = `${wgslCompiledCount} ${wgslCompiledCount === 1 ? "kernel" : "kernels"}`;

  elWgslFeed.replaceChildren();
  if (wgslRecentKernels.length === 0) {
    const empty = document.createElement("span");
    empty.className = "wgsl-empty";
    empty.textContent =
      activeProfile === PLAYGROUND_PROFILE.EMLX
        ? "Ready for live Apple MLX -> WGSL compilation"
        : "Ready for live Metal -> WGSL compilation";
    elWgslFeed.appendChild(empty);
    return;
  }
  for (const item of wgslRecentKernels) {
    const chip = document.createElement("span");
    chip.className = "wgsl-chip";
    chip.title = `${item.name} (${item.tierCode}, ${item.compileMs.toFixed(1)} ms)`;
    const nameSpan = document.createElement("span");
    nameSpan.textContent = item.name;
    const msSpan = document.createElement("span");
    msSpan.className = "wgsl-chip-ms";
    msSpan.textContent = `${Math.max(1, Math.round(item.compileMs))}ms`;
    chip.appendChild(nameSpan);
    chip.appendChild(msSpan);
    elWgslFeed.appendChild(chip);
  }
}

function applyProfileUi(profile, { updateUrl = false } = {}) {
  activeProfile = normalizePlaygroundProfile(profile);
  const isEmlx = activeProfile === PLAYGROUND_PROFILE.EMLX;

  if (btnModeMinimal) {
    btnModeMinimal.classList.toggle("is-active", !isEmlx);
    btnModeMinimal.setAttribute("aria-pressed", String(!isEmlx));
  }
  if (btnModeEmlx) {
    btnModeEmlx.classList.toggle("is-active", isEmlx);
    btnModeEmlx.setAttribute("aria-pressed", String(isEmlx));
  }
  if (elCmdChipsMinimal) elCmdChipsMinimal.hidden = isEmlx;
  if (elCmdChipsEmlx) elCmdChipsEmlx.hidden = !isEmlx;
  if (elCmdbarLabel) elCmdbarLabel.textContent = isEmlx ? "Demos" : "Try";
  renderWgslFeed();
  updateMetal3dChipVisibility();

  if (updateUrl && typeof window.history?.replaceState === "function") {
    const url = new URL(window.location.href);
    if (isEmlx) {
      url.searchParams.set("mode", PLAYGROUND_PROFILE.EMLX);
    } else if (url.searchParams.get("mode") === PLAYGROUND_PROFILE.EMLX) {
      url.searchParams.delete("mode");
    }
    window.history.replaceState(null, "", url.toString());
  }
}

function resolveWasmUrl() {
  return new URL("./kido_wasm_entry.wasm", window.location.href).href;
}

function resolveSmpWasmUrl() {
  return new URL("./kido_wasm_entry_smp.wasm", window.location.href).href;
}

function getPrecompiledWasmModule() {
  if (!wasmModulePromise) {
    const wasmUrl = resolveWasmUrl();
    wasmModulePromise = (async () => {
      try {
        const res = await fetch(wasmUrl);
        if (!res.ok) return null;
        if (typeof WebAssembly.compileStreaming === "function") {
          try {
            return await WebAssembly.compileStreaming(res.clone());
          } catch {
            // Fall through to ArrayBuffer compile.
          }
        }
        const buf = await res.arrayBuffer();
        return await WebAssembly.compile(buf);
      } catch {
        return null;
      }
    })();
  }
  return wasmModulePromise;
}

function getPrecompiledSmpWasmModule() {
  if (!sabAvailable) return Promise.resolve(null);
  if (!smpWasmModulePromise) {
    const smpUrl = resolveSmpWasmUrl();
    smpWasmModulePromise = (async () => {
      try {
        const res = await fetch(smpUrl);
        if (!res.ok) return null;
        if (typeof WebAssembly.compileStreaming === "function") {
          try {
            return await WebAssembly.compileStreaming(res.clone());
          } catch {
            // Fall through to ArrayBuffer compile.
          }
        }
        const buf = await res.arrayBuffer();
        return await WebAssembly.compile(buf);
      } catch {
        return null;
      }
    })();
  }
  return smpWasmModulePromise;
}

function isLoopbackHost(hostname) {
  return hostname === "localhost" || hostname === "127.0.0.1" || hostname === "[::1]";
}

function resolveWispUrl() {
  const params = new URLSearchParams(window.location.search);
  const raw = params.get("wisp");
  if (raw) {
    const trimmed = raw.trim().toLowerCase();
    if (trimmed === "off" || trimmed === "none" || trimmed === "false") {
      return "off";
    }
    try {
      const parsed = new URL(raw);
      const pageLoopback = isLoopbackHost(window.location.hostname);
      if (window.location.protocol === "https:") {
        // Never allow insecure ws:// overrides (including localhost mixed-content probing) on HTTPS pages.
        if (parsed.protocol !== "wss:") return null;
      } else if (parsed.protocol !== "ws:" && parsed.protocol !== "wss:") {
        return null;
      }
      if (!pageLoopback) {
        // On non-loopback origins, restrict ?wisp= overrides to same host or kido.sh subdomains.
        const host = parsed.hostname.toLowerCase();
        const pageHost = window.location.hostname.toLowerCase();
        const sameOrTrusted =
          host === pageHost || host === "kido.sh" || host.endsWith(".kido.sh");
        if (!sameOrTrusted) return null;
      }
      return parsed.href;
    } catch {
      // Ignore malformed wisp parameter.
    }
    return null;
  }
  const envWisp = import.meta.env.VITE_WISP_URL;
  if (typeof envWisp === "string" && envWisp.length > 0) {
    return envWisp;
  }
  const host = window.location.hostname.toLowerCase();
  if (host === "play.kido.sh" || host.endsWith(".pages.dev")) {
    return PROD_WISP_URL;
  }
  return null;
}

function resolveKlMirrorBase() {
  const params = new URLSearchParams(window.location.search);
  const raw = params.get("klMirror");
  const pageLoopback = isLoopbackHost(window.location.hostname);
  if (raw && pageLoopback) {
    try {
      const parsed = new URL(raw, window.location.href);
      const okProto = parsed.protocol === "http:" || parsed.protocol === "https:";
      const okHost =
        parsed.origin === window.location.origin ||
        isLoopbackHost(parsed.hostname) ||
        parsed.origin === new URL(PROD_KL_MIRROR_BASE).origin;
      if (okProto && okHost && !raw.includes("?") && !raw.includes("#")) {
        parsed.search = "";
        parsed.hash = "";
        if (!parsed.pathname.endsWith("/")) {
          parsed.pathname += "/";
        }
        return parsed.href;
      }
    } catch {
      // Fall through to default.
    }
  }
  const envMirror = import.meta.env.VITE_KL_MIRROR_BASE;
  if (typeof envMirror === "string" && envMirror.length > 0) {
    return envMirror.endsWith("/") ? envMirror : `${envMirror}/`;
  }
  return PROD_KL_MIRROR_BASE;
}

function fitTerminalInstance(termInst, hostEl) {
  if (!termInst || !hostEl || !termInst.renderer || typeof termInst.renderer.getMetrics !== "function") {
    return;
  }
  const metrics = termInst.renderer.getMetrics();
  if (!metrics || metrics.width <= 0 || metrics.height <= 0) {
    return;
  }
  const style = window.getComputedStyle(hostEl);
  const padLeft = Number.parseFloat(style.paddingLeft) || 0;
  const padRight = Number.parseFloat(style.paddingRight) || 0;
  const padTop = Number.parseFloat(style.paddingTop) || 0;
  const padBottom = Number.parseFloat(style.paddingBottom) || 0;
  const availW = hostEl.clientWidth - padLeft - padRight;
  const availH = hostEl.clientHeight - padTop - padBottom;
  if (availW <= 0 || availH <= 0) return;

  // ghostty-web draws its scrollbar inside the canvas, so do not subtract a
  // bogus 15px external DOM scrollbar width like FitAddon does.
  const cols = Math.max(20, Math.floor(availW / metrics.width));
  const rows = Math.max(8, Math.floor(availH / metrics.height));
  if (cols !== termInst.cols || rows !== termInst.rows) {
    termInst.resize(cols, rows);
  }
}

function refitAllTerminals() {
  fitTerminalInstance(term, elTerminal);
  if (forkOpen) {
    fitTerminalInstance(forkTerm, elTerminalFork);
  }
}

function resolveGhosttyWasmUrl() {
  return new URL("./ghostty-vt.wasm", window.location.href).href;
}

async function initGhosttyRuntime() {
  const url = resolveGhosttyWasmUrl();
  try {
    const res = await fetch(url);
    if (res.ok) {
      if (typeof WebAssembly.compileStreaming === "function") {
        try {
          ghosttyWasmModule = await WebAssembly.compileStreaming(res.clone());
        } catch {
          // Fall through to ArrayBuffer compile.
        }
      }
      if (!ghosttyWasmModule) {
        const buf = await res.arrayBuffer();
        ghosttyWasmModule = await WebAssembly.compile(buf);
      }
      if (ghosttyWasmModule) {
        return;
      }
    }
  } catch {
    // Fall back to ghostty-web default singleton initialization.
  }
  await initGhostty();
}

function createFreshGhostty() {
  if (!ghosttyWasmModule) return undefined;
  const inst = new WebAssembly.Instance(ghosttyWasmModule, {
    env: {
      log: () => {},
    },
  });
  return new Ghostty(inst);
}

function activeTermFontSize() {
  return forkOpen ? TERM_FONT_SIZE_SPLIT : TERM_FONT_SIZE;
}

function measureTerminalGrid(hostEl, fontSize = activeTermFontSize()) {
  if (!hostEl) return { cols: 80, rows: 24 };
  const probe = document.createElement("canvas").getContext("2d");
  if (!probe) return { cols: 80, rows: 24 };
  probe.font = `${fontSize}px ${TERM_FONT_FAMILY}`;
  const m = probe.measureText("M");
  const cellW = Math.ceil(m.width);
  const ascent = m.actualBoundingBoxAscent || fontSize * 0.8;
  const descent = m.actualBoundingBoxDescent || fontSize * 0.2;
  const cellH = Math.ceil(ascent + descent) + 2;
  if (cellW <= 0 || cellH <= 0) return { cols: 80, rows: 24 };

  const style = window.getComputedStyle(hostEl);
  const padLeft = Number.parseFloat(style.paddingLeft) || 0;
  const padRight = Number.parseFloat(style.paddingRight) || 0;
  const padTop = Number.parseFloat(style.paddingTop) || 0;
  const padBottom = Number.parseFloat(style.paddingBottom) || 0;
  const availW = hostEl.clientWidth - padLeft - padRight;
  const availH = hostEl.clientHeight - padTop - padBottom;
  if (availW <= 0 || availH <= 0) return { cols: 80, rows: 24 };

  return {
    cols: Math.max(20, Math.floor(availW / cellW)),
    rows: Math.max(8, Math.floor(availH / cellH)),
  };
}

function createGhosttyTerminal(hostEl) {
  const fontSize = activeTermFontSize();
  const { cols, rows } = measureTerminalGrid(hostEl, fontSize);
  const opts = {
    cols,
    rows,
    cursorBlink: true,
    cursorStyle: "block",
    fontSize,
    fontFamily: TERM_FONT_FAMILY,
    scrollback: 5000,
    convertEol: false,
    theme: KIDO_THEME,
  };
  const freshGhostty = createFreshGhostty();
  if (freshGhostty) {
    opts.ghostty = freshGhostty;
  }
  return new Terminal(opts);
}

function serializeTerminalScreen(termInst) {
  const buf = termInst?.buffer?.active;
  if (!buf || !termInst) return "";
  const rows = Math.max(0, termInst.rows || 0);
  const totalBufLen = Math.max(0, buf.length || 0);
  const scrollbackLen = Math.max(0, totalBufLen - rows);
  const cursorRow = Math.max(0, Math.min(rows > 0 ? rows - 1 : 0, buf.cursorY || 0));
  const lastAbsY = Math.min(totalBufLen - 1, scrollbackLen + cursorRow);
  if (lastAbsY < 0) return "";

  const logicalLines = [];
  for (let y = 0; y <= lastAbsY; y++) {
    const line = buf.getLine(y);
    if (!line) continue;
    const isLast = y === lastAbsY;
    let text;
    if (isLast) {
      const cursorX = Math.max(0, buf.cursorX || 0);
      const trimmed = line.translateToString(true);
      if (cursorX > trimmed.length) {
        const rawPrefix = line.translateToString(false, 0, cursorX);
        text = rawPrefix.length < cursorX ? rawPrefix.padEnd(cursorX, " ") : rawPrefix;
      } else {
        text = trimmed;
      }
    } else {
      text = line.translateToString(true);
    }
    if (line.isWrapped && logicalLines.length > 0) {
      logicalLines[logicalLines.length - 1] += text;
    } else {
      logicalLines.push(text);
    }
  }
  return logicalLines.join("\r\n");
}

/**
 * Replace ghostty-web's unconditional 60-120 Hz requestAnimationFrame loop and
 * background blink interval with an event-driven coalesced RAF + visibility-aware
 * 530 ms cursor blink so an idle terminal drives ~0% host GPU/renderer CPU.
 */
function attachIdleSafeTermRender(termInst, hostEl) {
  if (!termInst || !termInst.renderer || !termInst.wasmTerm) return null;

  if (termInst.animationFrameId) {
    cancelAnimationFrame(termInst.animationFrameId);
    termInst.animationFrameId = undefined;
  }
  if (typeof termInst.renderer.stopCursorBlink === "function") {
    termInst.renderer.stopCursorBlink();
  }

  let disposed = false;
  let hidden = document.visibilityState === "hidden";
  let rafId = null;
  let pendingForceAll = false;
  let dirtyWhileHidden = false;
  let blinkTimer = null;
  let dragActive = false;

  const flushFrame = () => {
    rafId = null;
    const force = pendingForceAll;
    pendingForceAll = false;
    if (disposed || hidden || termInst.isDisposed || !termInst.isOpen) return;
    if (!termInst.renderer || !termInst.wasmTerm) return;
    termInst.renderer.render(
      termInst.wasmTerm,
      force,
      termInst.viewportY,
      termInst,
      termInst.scrollbarOpacity,
    );
    const cur = termInst.wasmTerm.getCursor();
    if (cur && cur.y !== termInst.lastCursorY) {
      termInst.lastCursorY = cur.y;
      termInst.cursorMoveEmitter?.fire();
    }
  };

  const scheduleRender = (forceAll = false) => {
    if (disposed || termInst.isDisposed || !termInst.isOpen) return;
    if (forceAll) pendingForceAll = true;
    if (hidden) {
      dirtyWhileHidden = true;
      return;
    }
    if (rafId === null) {
      rafId = requestAnimationFrame(flushFrame);
    }
  };

  const stopBlink = () => {
    if (blinkTimer !== null) {
      clearInterval(blinkTimer);
      blinkTimer = null;
    }
  };

  const startBlink = () => {
    stopBlink();
    if (disposed || hidden || !termInst.options?.cursorBlink) return;
    blinkTimer = window.setInterval(() => {
      if (disposed || hidden || termInst.isDisposed || !termInst.renderer) return;
      termInst.renderer.cursorVisible = !termInst.renderer.cursorVisible;
      scheduleRender(false);
    }, TERM_BLINK_MS);
  };

  const resetBlinkSolid = () => {
    if (termInst.renderer) {
      termInst.renderer.cursorVisible = true;
    }
    startBlink();
  };

  const wrapMethod = (name, forceAll, resetCursor) => {
    const orig = termInst[name];
    if (typeof orig !== "function") return;
    termInst[name] = function wrappedTermMethod(...args) {
      const res = orig.apply(this, args);
      if (resetCursor) resetBlinkSolid();
      scheduleRender(forceAll);
      return res;
    };
  };

  wrapMethod("write", false, true);
  wrapMethod("writeln", false, true);
  wrapMethod("clear", true, true);
  wrapMethod("reset", true, true);
  wrapMethod("resize", true, false);
  wrapMethod("focus", false, true);
  wrapMethod("blur", false, false);
  wrapMethod("select", false, false);
  wrapMethod("selectAll", false, false);
  wrapMethod("clearSelection", false, false);

  const disposables = [];
  if (typeof termInst.onScroll === "function") {
    disposables.push(termInst.onScroll(() => scheduleRender(false)));
  }
  if (typeof termInst.onSelectionChange === "function") {
    disposables.push(termInst.onSelectionChange(() => scheduleRender(false)));
  }
  if (typeof termInst.onResize === "function") {
    disposables.push(termInst.onResize(() => scheduleRender(true)));
  }

  const onMouseDown = () => {
    dragActive = true;
    scheduleRender(false);
  };
  const onMouseMove = () => {
    if (dragActive) {
      scheduleRender(false);
    }
  };
  const onMouseUp = () => {
    if (dragActive) {
      dragActive = false;
      scheduleRender(false);
    }
  };
  const onInteraction = () => scheduleRender(false);

  const target = hostEl || termInst.element;
  if (target) {
    target.addEventListener("mousedown", onMouseDown);
    target.addEventListener("mousemove", onMouseMove);
    target.addEventListener("mouseleave", onInteraction);
    target.addEventListener("wheel", onInteraction, { passive: true });
    target.addEventListener("focusin", onInteraction);
    target.addEventListener("focusout", onInteraction);
  }
  document.addEventListener("mouseup", onMouseUp);

  const cleanup = () => {
    if (disposed) return;
    disposed = true;
    stopBlink();
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    for (const d of disposables) {
      try {
        d?.dispose?.();
      } catch {
        // Ignore disposable cleanup errors.
      }
    }
    if (target) {
      target.removeEventListener("mousedown", onMouseDown);
      target.removeEventListener("mousemove", onMouseMove);
      target.removeEventListener("mouseleave", onInteraction);
      target.removeEventListener("wheel", onInteraction);
      target.removeEventListener("focusin", onInteraction);
      target.removeEventListener("focusout", onInteraction);
    }
    document.removeEventListener("mouseup", onMouseUp);
  };

  const origDispose = termInst.dispose;
  if (typeof origDispose === "function") {
    termInst.dispose = function wrappedDispose(...args) {
      cleanup();
      return origDispose.apply(this, args);
    };
  }

  const setHidden = (nextHidden) => {
    const next = Boolean(nextHidden);
    if (next === hidden) return;
    hidden = next;
    if (hidden) {
      stopBlink();
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      if (termInst.renderer) {
        termInst.renderer.cursorVisible = true;
      }
    } else {
      resetBlinkSolid();
      const needForce = dirtyWhileHidden || pendingForceAll;
      dirtyWhileHidden = false;
      scheduleRender(needForce || true);
    }
  };

  startBlink();
  scheduleRender(true);
  return { scheduleRender, setHidden, dispose: cleanup };
}

function recreatePrimaryTerminal() {
  if (resizeTimer) {
    clearTimeout(resizeTimer);
    resizeTimer = null;
  }
  if (resizeObserver) {
    resizeObserver.disconnect();
    resizeObserver = null;
  }
  if (primaryTermRenderCtrl) {
    primaryTermRenderCtrl.dispose();
    primaryTermRenderCtrl = null;
  }
  if (term) {
    try {
      term.dispose();
    } catch {
      // Ignore dispose errors during terminal teardown.
    }
    term = null;
  }
  elTerminal.replaceChildren();

  term = createGhosttyTerminal(elTerminal);
  term.open(elTerminal);
  primaryTermRenderCtrl = attachIdleSafeTermRender(term, elTerminal);
  fitTerminalInstance(term, elTerminal);

  resizeObserver = new ResizeObserver(() => {
    if (resizeTimer) clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      resizeTimer = null;
      fitTerminalInstance(term, elTerminal);
    }, 40);
  });
  resizeObserver.observe(elTerminal);

  term.onData((data) => {
    sendPrimaryInput(data);
  });
}

function disposeForkTerminal() {
  if (forkResizeTimer) {
    clearTimeout(forkResizeTimer);
    forkResizeTimer = null;
  }
  if (forkResizeObserver) {
    forkResizeObserver.disconnect();
    forkResizeObserver = null;
  }
  if (forkTermRenderCtrl) {
    forkTermRenderCtrl.dispose();
    forkTermRenderCtrl = null;
  }
  if (forkTerm) {
    try {
      forkTerm.dispose();
    } catch {
      // Ignore dispose errors during fork terminal teardown.
    }
    forkTerm = null;
  }
  elTerminalFork.replaceChildren();
}

function recreateForkTerminal() {
  disposeForkTerminal();
  forkTerm = createGhosttyTerminal(elTerminalFork);
  forkTerm.open(elTerminalFork);
  forkTermRenderCtrl = attachIdleSafeTermRender(forkTerm, elTerminalFork);
  fitTerminalInstance(forkTerm, elTerminalFork);

  forkResizeObserver = new ResizeObserver(() => {
    if (forkResizeTimer) clearTimeout(forkResizeTimer);
    forkResizeTimer = setTimeout(() => {
      forkResizeTimer = null;
      fitTerminalInstance(forkTerm, elTerminalFork);
    }, 40);
  });
  forkResizeObserver.observe(elTerminalFork);

  forkTerm.onData((data) => {
    sendForkInput(data);
  });
}

function getUiState() {
  return {
    vm1Ready: vmReady,
    vm2Ready: forkReady,
    forkOpen,
    focusedVmId,
    hasPrimaryBootInfo: Boolean(primaryBootInfo),
    savedSnapshot,
    vmOpInFlight,
    workspaceAvailable,
  };
}

function focusActiveTerminal() {
  const effectiveVmId = normalizeFocusedVmId(focusedVmId, forkOpen);
  if (effectiveVmId === 2 && forkOpen && forkTerm) {
    forkTerm.focus();
  } else if (term) {
    term.focus();
  }
}

function setFocusedVm(vmId, { focusTerminal = true } = {}) {
  const nextVmId = normalizeFocusedVmId(vmId, forkOpen);
  focusedVmId = nextVmId;
  activePane = nextVmId === 2 ? "fork" : "primary";
  updateActionButtons();
  if (focusTerminal) {
    focusActiveTerminal();
  }
}

function setActivePane(pane, opts) {
  setFocusedVm(pane === "fork" ? 2 : 1, opts);
}

function syncSavedSnapshotPill(ui) {
  elSnapPill.classList.remove("is-error", "is-ok");
  if (ui.snapPill.hidden) {
    elSnapStatus.hidden = true;
    elSnapPill.textContent = "";
    return;
  }
  elSnapStatus.hidden = false;
  elSnapPill.classList.add("is-ok");
  elSnapPill.textContent = ui.snapPill.text;
}

function updateActionButtons() {
  const ui = computeToolbarState(getUiState());

  elPanePrimary.classList.toggle("is-active", ui.panes.primaryActive);
  elPaneFork.classList.toggle("is-active", ui.panes.forkActive);
  elPanePrimaryFocus.hidden = !ui.panes.primaryShowFocusedBadge;
  elPaneForkFocus.hidden = !ui.panes.forkShowFocusedBadge;

  if (btnSaveWs) {
    btnSaveWs.disabled = ui.saveWorkspace.disabled;
    btnSaveWs.textContent = ui.saveWorkspace.label;
    btnSaveWs.title = ui.saveWorkspace.title;
  }

  btnSnapshot.disabled = ui.snapshot.disabled;
  btnSnapshot.textContent = ui.snapshot.label;
  btnSnapshot.title = ui.snapshot.title;

  btnRestore.disabled = ui.restore.disabled;
  btnRestore.textContent = ui.restore.label;
  btnRestore.title = ui.restore.title;

  btnFork.disabled = ui.fork.disabled;
  btnFork.textContent = ui.fork.label;
  btnFork.title = ui.fork.title;

  btnDownloadSnap.hidden = ui.download.hidden;
  btnDownloadSnap.disabled = ui.download.disabled;
  btnDownloadSnap.title = ui.download.title;
  btnDownloadSnap.setAttribute("aria-label", ui.download.ariaLabel);

  if (snapNoticeTimer === null) {
    syncSavedSnapshotPill(ui);
  }

  setChipsEnabled(ui.chipsEnabled);
}

function renderSavedSnapshotPill() {
  if (snapNoticeTimer !== null) {
    clearTimeout(snapNoticeTimer);
    snapNoticeTimer = null;
  }
  syncSavedSnapshotPill(computeToolbarState(getUiState()));
}

function showInlineSnapshotNotice(message, isError) {
  if (snapNoticeTimer !== null) {
    clearTimeout(snapNoticeTimer);
    snapNoticeTimer = null;
  }
  elSnapStatus.hidden = false;
  elSnapPill.classList.remove("is-error", "is-ok");
  elSnapPill.classList.add(isError ? "is-error" : "is-ok");
  elSnapPill.textContent = message;
  snapNoticeTimer = setTimeout(() => {
    snapNoticeTimer = null;
    renderSavedSnapshotPill();
  }, 5000);
}

function setChipsEnabled(enabled) {
  for (const chip of cmdChips) {
    chip.disabled = !enabled;
  }
}

function showOverlay(label, sub, pct = 0) {
  elOverlayError.hidden = true;
  elOverlayError.textContent = "";
  elOverlayLabel.textContent = label;
  elOverlaySub.textContent = sub;
  elOverlayCache.textContent = "";
  setProgress(pct);
  elOverlay.classList.remove("is-hidden");
}

function hideOverlay() {
  elOverlay.classList.add("is-hidden");
}

function setProgress(pct) {
  const clamped = Math.max(0, Math.min(100, Math.round(pct)));
  elProgressFill.style.width = `${clamped}%`;
  elOverlayPct.textContent = `${clamped}%`;
  elProgressTrack.setAttribute("aria-valuenow", String(clamped));
}

function showError(message) {
  elOverlayLabel.textContent = "Failed to start Darwin VM";
  elOverlaySub.textContent = "Check console or generate local demo assets";
  elOverlayError.textContent = message;
  elOverlayError.hidden = false;
  elOverlay.classList.remove("is-hidden");
  updateActionButtons();
}

function showForkOverlay(label, sub, pct = 0) {
  elOverlayForkError.hidden = true;
  elOverlayForkError.textContent = "";
  elOverlayForkLabel.textContent = label;
  elOverlayForkSub.textContent = sub;
  elOverlayForkCache.textContent = "";
  setForkProgress(pct);
  elOverlayFork.classList.remove("is-hidden");
}

function hideForkOverlay() {
  elOverlayFork.classList.add("is-hidden");
}

function setForkProgress(pct) {
  const clamped = Math.max(0, Math.min(100, Math.round(pct)));
  elProgressForkFill.style.width = `${clamped}%`;
  elOverlayForkPct.textContent = `${clamped}%`;
  elProgressForkTrack.setAttribute("aria-valuenow", String(clamped));
}

function showForkError(message) {
  elOverlayForkLabel.textContent = "Failed to fork Darwin VM";
  elOverlayForkSub.textContent = "Close VM 2 to fork again";
  elOverlayForkError.textContent = message;
  elOverlayForkError.hidden = false;
  elOverlayFork.classList.remove("is-hidden");
}

function appendPrimaryTranscript(str) {
  primaryTranscriptRing.append(str);
}

function appendForkTranscript(str) {
  forkTranscriptRing.append(str);
}

function sendPrimaryInput(str) {
  if (!worker || !vmReady || !str) return;
  workspaceDirty = true;
  const bytes = encoder.encode(str);
  worker.postMessage({ type: "input", data: bytes }, [bytes.buffer]);
}

function sendForkInput(str) {
  if (!forkWorker || !forkReady || !str) return;
  const bytes = encoder.encode(str);
  forkWorker.postMessage({ type: "input", data: bytes }, [bytes.buffer]);
}

function rejectPendingMap(map, reason) {
  for (const [, entry] of map) {
    entry.reject(new Error(reason));
  }
  map.clear();
}

function requestPrimaryWorker(payload, transfer = []) {
  if (!worker) {
    return Promise.reject(new Error("VM 1 worker is not active"));
  }
  const requestId = nextRequestId++;
  const gen = bootGeneration;
  return new Promise((resolve, reject) => {
    pendingPrimaryRequests.set(requestId, { resolve, reject, gen });
    worker.postMessage({ ...payload, requestId }, transfer);
  });
}

function requestForkWorker(payload, transfer = []) {
  if (!forkWorker) {
    return Promise.reject(new Error("VM 2 worker is not active"));
  }
  const requestId = nextRequestId++;
  const gen = forkGeneration;
  return new Promise((resolve, reject) => {
    pendingForkRequests.set(requestId, { resolve, reject, gen });
    forkWorker.postMessage({ ...payload, requestId }, transfer);
  });
}

function requestVmWorker(vmId, payload, transfer = []) {
  return vmId === 2
    ? requestForkWorker(payload, transfer)
    : requestPrimaryWorker(payload, transfer);
}

function teardownForkWorkerOnly(reason = "VM 2 closed") {
  rejectPendingMap(pendingForkRequests, reason);
  if (forkWorker) {
    forkWorker.onmessage = null;
    forkWorker.onerror = null;
    forkWorker.terminate();
    forkWorker = null;
  }
  forkReady = false;
}

function closeFork({ refitPrimary = true } = {}) {
  forkGeneration++;
  teardownForkWorkerOnly("VM 2 closed");
  if (vmOpInFlight && vmOpInFlight.vmId === 2) {
    vmOpInFlight = null;
  }
  disposeForkTerminal();
  forkOpen = false;
  forkTranscriptRing.clear();
  forkDecoder = new TextDecoder("utf-8", { fatal: false });
  forkStats = {
    ready: false,
    open: false,
    mips: 0,
    maxMips: 0,
    insnCount: 0,
    fetchedChunks: 0,
    fetchedBytes: 0,
    dirtyBlocks: 0,
    captureMs: 0,
    restoreMs: 0,
    totalMs: 0,
    lastSnapshotMs: 0,
    lastRestoreMs: 0,
    snapshotBytes: 0,
    ramMib: 0,
  };
  elForkLatency.textContent = "";
  elForkMeta.textContent = "";
  elPaneForkBadge.hidden = true;
  elPaneForkBadge.textContent = "";
  elPaneFork.hidden = true;
  elStage.classList.remove("is-split");
  elApp.classList.remove("is-split");
  if (refitPrimary && term && term.options.fontSize !== TERM_FONT_SIZE) {
    term.options.fontSize = TERM_FONT_SIZE;
  }
  setFocusedVm(1, { focusTerminal: refitPrimary });
  if (refitPrimary) {
    requestAnimationFrame(() => {
      fitTerminalInstance(term, elTerminal);
      if (term) term.focus();
    });
  }
}

function openSplitPaneUi() {
  forkOpen = true;
  forkStats.open = true;
  elPaneFork.hidden = false;
  elStage.classList.add("is-split");
  elApp.classList.add("is-split");
  if (term && term.options.fontSize !== TERM_FONT_SIZE_SPLIT) {
    term.options.fontSize = TERM_FONT_SIZE_SPLIT;
  }
  fitTerminalInstance(term, elTerminal);
  recreateForkTerminal();
  updateActionButtons();
  requestAnimationFrame(() => {
    refitAllTerminals();
  });
}

async function handleSaveWorkspaceClick({ auto = false } = {}) {
  const uiState = getUiState();
  if (!canSaveWorkspace(uiState) || !worker) return null;

  const primaryGen = bootGeneration;
  const myOp = { op: "save-workspace", vmId: 1 };
  vmOpInFlight = myOp;
  if (!auto) {
    updateActionButtons();
  }
  try {
    const screenText = serializeTerminalScreen(term) || primaryTranscriptRing.toString();
    const res = await requestPrimaryWorker({
      type: "save-workspace",
      screenText,
      auto,
    });
    if (primaryGen !== bootGeneration) return null;

    workspaceAvailable = Boolean(res.available);
    if (!res.available) {
      if (!auto) {
        showInlineSnapshotNotice("OPFS unavailable in this browser", true);
      }
      return { ok: false, available: false };
    }
    workspaceDirty = false;
    workspaceSavedAt = Number(res.savedAt) || Date.now();
    workspaceBytes = Number(res.bytes) || 0;
    lastSavedDirtyBlocks = Number(res.dirtyBlocks) || latestStats.dirtyBlocks || 0;
    lastAutoSaveAt = Date.now();

    elPanePrimaryBadge.textContent = formatOpfsSavedBadge(workspaceBytes, res.totalMs);
    elPanePrimaryBadge.hidden = false;
    elStatCache.hidden = false;
    elStatCache.title = "Private Darwin workspace saved locally in OPFS";
    if (!auto) {
      showInlineSnapshotNotice(
        `Saved OPFS ${formatMs(res.totalMs)} (${formatMiB(workspaceBytes)})`,
        false,
      );
    }
    return {
      ok: true,
      available: true,
      captureMs: res.captureMs,
      writeMs: res.writeMs,
      totalMs: res.totalMs,
      bytes: workspaceBytes,
      dirtyBlocks: res.dirtyBlocks,
      hasGpu: Boolean(res.hasGpu),
      fileName: res.fileName,
    };
  } catch (err) {
    if (primaryGen !== bootGeneration) return null;
    if (!auto) {
      const msg = err instanceof Error ? err.message : String(err);
      showInlineSnapshotNotice(`OPFS save failed: ${msg.slice(0, 56)}`, true);
    }
    return null;
  } finally {
    if (vmOpInFlight === myOp) {
      vmOpInFlight = null;
    }
    if (primaryGen === bootGeneration) {
      updateActionButtons();
      if (!auto) {
        focusActiveTerminal();
      }
    }
  }
}

async function handleClearWorkspace() {
  if (!worker) return { ok: false, available: workspaceAvailable, removed: 0 };
  try {
    const res = await requestPrimaryWorker({
      type: "clear-workspace",
      profile: activeProfile,
    });
    workspaceSavedAt = 0;
    workspaceBytes = 0;
    resumedFromWorkspace = false;
    workspaceResumeMs = 0;
    return res;
  } catch {
    return { ok: false, available: workspaceAvailable, removed: 0 };
  }
}

function maybeAutoSaveWorkspace(trigger) {
  if (!vmReady || !worker || vmOpInFlight !== null || workspaceAvailable === false) return;
  const hasNewDirtyBlocks = (latestStats.dirtyBlocks || 0) > lastSavedDirtyBlocks;
  if (!workspaceDirty && !hasNewDirtyBlocks) return;
  const now = Date.now();
  if (trigger === "visibilitychange") {
    // Only auto-checkpoint on tab hide when idle and outside cooldown so active compute never stalls.
    if (!latestStats.idle) return;
    if (now - lastAutoSaveAt < AUTO_SAVE_COOLDOWN_MS) return;
    lastAutoSaveAt = now;
    void handleSaveWorkspaceClick({ auto: true });
    return;
  }
  if (trigger === "pagehide") {
    if (now - lastAutoSaveAt < 2500) return;
    // Only fire on idle or modest dirty state; avoid stalling active heavy compute.
    if (!latestStats.idle && !hasNewDirtyBlocks) return;
    lastAutoSaveAt = now;
    const screenText = serializeTerminalScreen(term) || primaryTranscriptRing.toString();
    worker.postMessage({
      type: "save-workspace",
      requestId: 0,
      screenText,
      auto: true,
    });
  }
}

async function handleSnapshotClick(explicitVmId = null) {
  const uiState = getUiState();
  const targetVmId = resolveTargetVmId(uiState, explicitVmId);
  if (targetVmId === null || !canStartSnapshot(uiState, targetVmId)) return null;
  const targetWorker = targetVmId === 2 ? forkWorker : worker;
  if (!targetWorker) return null;

  const primaryGen = bootGeneration;
  const myForkGen = forkGeneration;
  const myOp = { op: "snapshot", vmId: targetVmId };
  vmOpInFlight = myOp;
  updateActionButtons();
  try {
    const res = await requestVmWorker(targetVmId, {
      type: "capture-snapshot",
      purpose: "snapshot",
      compression: LIVE_SNAPSHOT_COMPRESSION,
    });
    if (primaryGen !== bootGeneration) return null;
    if (targetVmId === 2 && myForkGen !== forkGeneration) return null;

    const createdAt = Date.now();
    const filename = formatSnapshotFilename(targetVmId, new Date(createdAt));
    const snapTranscript =
      targetVmId === 2 ? forkTranscriptRing.toString() : primaryTranscriptRing.toString();
    const snapScreen = serializeTerminalScreen(targetVmId === 2 ? forkTerm : term);
    savedSnapshot = {
      bytes: res.data instanceof Uint8Array ? res.data : new Uint8Array(res.data),
      captureMs: res.captureMs,
      bytesLen: res.snapshotBytes,
      createdAt,
      sourceVmId: targetVmId,
      filename,
      transcript: snapTranscript,
      screenText: snapScreen,
    };
    if (targetVmId === 2) {
      forkStats.lastSnapshotMs = res.captureMs;
    } else {
      latestStats.lastSnapshotMs = res.captureMs;
    }
    renderSavedSnapshotPill();
    return {
      vmId: targetVmId,
      captureMs: res.captureMs,
      snapshotBytes: res.snapshotBytes,
      hasGpu: Boolean(res.hasGpu),
      filename,
    };
  } catch (err) {
    if (primaryGen !== bootGeneration) return null;
    if (targetVmId === 2 && myForkGen !== forkGeneration) return null;
    const msg = err instanceof Error ? err.message : String(err);
    const shortMsg = msg.includes("VirtIO-Metal")
      ? "GPU busy: wait for Metal task"
      : forkOpen
        ? `VM ${targetVmId} snapshot failed: ${msg.slice(0, 56)}`
        : `Snapshot failed: ${msg.slice(0, 64)}`;
    showInlineSnapshotNotice(shortMsg, true);
    return null;
  } finally {
    if (vmOpInFlight === myOp) {
      vmOpInFlight = null;
    }
    if (primaryGen === bootGeneration) {
      updateActionButtons();
      focusActiveTerminal();
    }
  }
}

async function handleRestoreClick(explicitVmId = null) {
  const uiState = getUiState();
  const targetVmId = resolveTargetVmId(uiState, explicitVmId);
  if (targetVmId === null || !canStartRestore(uiState, targetVmId)) return null;
  const targetWorker = targetVmId === 2 ? forkWorker : worker;
  if (!targetWorker || !savedSnapshot) return null;

  const primaryGen = bootGeneration;
  const myForkGen = forkGeneration;
  const myOp = { op: "restore", vmId: targetVmId };
  const snapshotToRestore = savedSnapshot;
  vmOpInFlight = myOp;
  if (targetVmId === 2) {
    forkReady = false;
    forkStats.ready = false;
  } else {
    vmReady = false;
    latestStats.ready = false;
  }
  updateActionButtons();
  try {
    // Keep savedSnapshot intact so the user can roll back to this checkpoint repeatedly.
    const snapCopy = snapshotToRestore.bytes.slice();
    const res = await requestVmWorker(
      targetVmId,
      {
        type: "restore-snapshot",
        snapshotBytes: snapCopy,
      },
      [snapCopy.buffer],
    );
    if (primaryGen !== bootGeneration) return null;
    if (targetVmId === 2 && myForkGen !== forkGeneration) return null;

    const replayText =
      snapshotToRestore.screenText && snapshotToRestore.screenText.length > 0
        ? snapshotToRestore.screenText
        : snapshotToRestore.transcript && snapshotToRestore.transcript.length > 0
          ? snapshotToRestore.transcript
          : sanitizeTerminalText(res.prompt || primaryBootInfo?.prompt || "# ");

    if (targetVmId === 2) {
      forkReady = true;
      forkDecoder = new TextDecoder("utf-8", { fatal: false });
      forkStats.ready = true;
      forkStats.restoreMs = res.restoreMs;
      forkStats.lastRestoreMs = res.restoreMs;
      forkStats.fetchedChunks = res.fetchedChunks || 0;
      forkStats.fetchedBytes = res.fetchedBytes || 0;
      forkStats.dirtyBlocks = res.dirtyBlocks || 0;

      elPaneForkBadge.textContent = `Restored ${formatMs(res.restoreMs)}`;
      elPaneForkBadge.hidden = false;

      recreateForkTerminal();
      forkTranscriptRing.clear();
      if (forkTerm && replayText) {
        forkTerm.write(replayText);
        appendForkTranscript(replayText);
      }
      setFocusedVm(2);
    } else {
      vmReady = true;
      decoder = new TextDecoder("utf-8", { fatal: false });
      latestStats.ready = true;
      latestStats.lastRestoreMs = res.restoreMs;
      latestStats.fetchedChunks = res.fetchedChunks || 0;
      latestStats.fetchedBytes = res.fetchedBytes || 0;
      latestStats.dirtyBlocks = res.dirtyBlocks || 0;

      elPanePrimaryBadge.textContent = `Restored ${formatMs(res.restoreMs)}`;
      elPanePrimaryBadge.hidden = false;

      recreatePrimaryTerminal();
      primaryTranscriptRing.clear();
      if (term && replayText) {
        term.write(replayText);
        appendPrimaryTranscript(replayText);
      }
      setFocusedVm(1);
    }
    return {
      vmId: targetVmId,
      sourceVmId: snapshotToRestore.sourceVmId,
      restoreMs: res.restoreMs,
      snapshotBytes: res.snapshotBytes,
    };
  } catch (err) {
    if (primaryGen !== bootGeneration) return null;
    if (targetVmId === 2 && myForkGen !== forkGeneration) return null;
    const msg = err instanceof Error ? err.message : String(err);
    if (targetVmId === 2) {
      elForkLatency.textContent = "Restore error";
      showForkError(`Restore failed: ${msg}`);
    } else {
      showError(`Restore failed: ${msg}`);
    }
    return null;
  } finally {
    if (vmOpInFlight === myOp) {
      vmOpInFlight = null;
    }
    if (primaryGen === bootGeneration) {
      updateActionButtons();
    }
  }
}

async function handleForkClick() {
  if (!canStartFork(getUiState()) || !worker) return null;
  const primaryGen = bootGeneration;
  const myForkGen = ++forkGeneration;
  const tForkStart = performance.now();
  const myOp = { op: "fork", vmId: 2 };

  vmOpInFlight = myOp;
  updateActionButtons();

  const precompiledWasm = await getPrecompiledWasmModule();
  if (primaryGen !== bootGeneration || myForkGen !== forkGeneration || !worker || !primaryBootInfo) {
    if (vmOpInFlight === myOp) {
      vmOpInFlight = null;
      if (primaryGen === bootGeneration) updateActionButtons();
    }
    return null;
  }

  // Spawn VM 2 worker immediately so Wasm instantiation, disk configuration,
  // and WebGPU init run concurrently while VM 1 captures its sparse Raw snapshot.
  teardownForkWorkerOnly("VM 2 replaced");
  const fw = new Worker(new URL("./vm-worker.js", import.meta.url), {
    type: "module",
  });
  forkWorker = fw;

  let captureMs = 0;
  let snapshotBytesLen = 0;
  let capturedTranscript = "";

  const forkReadyPromise = new Promise((resolve, reject) => {
    fw.onmessage = (event) => {
      if (myForkGen !== forkGeneration) return;
      const msg = event.data;
      if (!msg || typeof msg.type !== "string") return;

      switch (msg.type) {
        case "status": {
          elOverlayForkLabel.textContent = msg.message || "Starting VM 2...";
          setForkProgress(78);
          break;
        }
        case "ready": {
          forkReady = true;
          const totalForkMs = performance.now() - tForkStart;
          const bootRestoreMs = Number(msg.restoreMs || 0);
          setForkProgress(100);
          hideForkOverlay();

          forkStats.ready = true;
          forkStats.open = true;
          forkStats.captureMs = captureMs;
          forkStats.restoreMs = bootRestoreMs;
          forkStats.totalMs = totalForkMs;
          forkStats.ramMib = msg.ramMib || 0;

          latestStats.lastForkMs = totalForkMs;
          latestStats.lastForkCaptureMs = captureMs;
          latestStats.lastForkBootMs = bootRestoreMs;

          elForkLatency.textContent = `Forked in ${formatMs(totalForkMs)}`;
          elForkMeta.textContent = msg.ramMib ? `${msg.ramMib} MiB` : "";

          // Replay VM 1's exact terminal output buffer up to the fork moment
          // so VM 2 opens showing identical live state with zero extra banner.
          const initialOutput =
            capturedTranscript.length > 0
              ? capturedTranscript
              : sanitizeTerminalText(msg.prompt || primaryBootInfo?.prompt || "# ");
          if (forkTerm && initialOutput) {
            forkTerm.write(initialOutput);
          }
          appendForkTranscript(initialOutput);
          setFocusedVm(2);
          requestAnimationFrame(() => {
            refitAllTerminals();
          });
          resolve({
            totalMs: totalForkMs,
            captureMs,
            restoreMs: bootRestoreMs,
            snapshotBytes: snapshotBytesLen,
            hasGpu: Boolean(msg.hasGpu),
            gpuRestoreSummary: msg.gpuRestoreSummary || null,
          });
          break;
        }
        case "console": {
          const bytes = msg.data instanceof Uint8Array ? msg.data : new Uint8Array(msg.data);
          const text = forkDecoder.decode(bytes, { stream: true });
          if (text) {
            if (forkTerm) forkTerm.write(text);
            appendForkTranscript(text);
          }
          break;
        }
        case "stats": {
          const mips = Number(msg.mips || 0);
          forkStats.mips = mips;
          if (mips > forkStats.maxMips) {
            forkStats.maxMips = mips;
          }
          forkStats.insnCount = msg.insnCount || 0;
          forkStats.fetchedChunks = msg.fetchedChunks || 0;
          forkStats.fetchedBytes = msg.fetchedBytes || 0;
          forkStats.dirtyBlocks = msg.dirtyBlocks || 0;
          const mipsLabel = mips > 0 ? `${mips.toFixed(1)} MIPS` : msg.idle ? "idle" : "-- MIPS";
          const ramPart = forkStats.ramMib ? `${forkStats.ramMib} MiB` : "";
          elForkMeta.textContent = ramPart ? `${mipsLabel} / ${ramPart}` : mipsLabel;
          break;
        }
        case "snapshot-captured": {
          const pending = pendingForkRequests.get(msg.requestId);
          if (pending) {
            pendingForkRequests.delete(msg.requestId);
            pending.resolve(msg);
          }
          break;
        }
        case "snapshot-error": {
          const pending = pendingForkRequests.get(msg.requestId);
          if (pending) {
            pendingForkRequests.delete(msg.requestId);
            const err = new Error(msg.message || "VM 2 snapshot capture failed");
            err.code = msg.code || "error";
            pending.reject(err);
          }
          break;
        }
        case "restored": {
          const pending = pendingForkRequests.get(msg.requestId);
          if (pending) {
            pendingForkRequests.delete(msg.requestId);
            pending.resolve(msg);
          }
          break;
        }
        case "restore-error": {
          const pending = pendingForkRequests.get(msg.requestId);
          if (pending) {
            pendingForkRequests.delete(msg.requestId);
            pending.reject(new Error(msg.message || "VM 2 snapshot restore failed"));
          }
          break;
        }
        case "halted": {
          forkReady = false;
          forkStats.ready = false;
          rejectPendingMap(pendingForkRequests, "VM 2 halted");
          const note = `\r\n\x1b[38;2;255;123;102m[kido-wasm] VM 2 halted (reason=${msg.exitReason})\x1b[0m\r\n`;
          if (forkTerm) forkTerm.write(note);
          appendForkTranscript(note);
          updateActionButtons();
          break;
        }
        case "error": {
          forkReady = false;
          forkStats.ready = false;
          rejectPendingMap(pendingForkRequests, msg.message || "VM 2 worker error");
          if (forkOpen) {
            elForkLatency.textContent = "Fork error";
            showForkError(msg.message || "Unknown VM 2 worker error");
          }
          updateActionButtons();
          reject(new Error(msg.message || "Unknown VM 2 worker error"));
          break;
        }
        default:
          break;
      }
    };

    fw.onerror = (err) => {
      if (myForkGen !== forkGeneration) return;
      forkReady = false;
      forkStats.ready = false;
      rejectPendingMap(pendingForkRequests, err.message || "VM 2 Web Worker crashed");
      if (forkOpen) {
        elForkLatency.textContent = "Fork error";
        showForkError(err.message || "VM 2 Web Worker crashed");
      }
      updateActionButtons();
      reject(new Error(err.message || "VM 2 Web Worker crashed"));
    };
  });
  forkReadyPromise.catch(() => {});

  const forkCpus = Math.max(1, Number(latestStats.numVcpus || 1));
  const precompiledSmpWasm =
    forkCpus > 1 && sabAvailable ? await getPrecompiledSmpWasmModule() : null;
  fw.postMessage({ type: "visibility", hidden: document.visibilityState === "hidden" });
  fw.postMessage({
    type: "prepare-fork",
    diskManifest: primaryBootInfo.diskManifest,
    guestName: primaryBootInfo.guestName,
    guestArch: primaryBootInfo.guestArch,
    prompt: primaryBootInfo.prompt,
    assetsBase: primaryBootInfo.assetsBase,
    wasmUrl: resolveWasmUrl(),
    smpWasmUrl: resolveSmpWasmUrl(),
    wispUrl: primaryBootInfo.wispUrl || "off",
    klMirrorBase: primaryBootInfo.klMirrorBase,
    wasmModule: precompiledWasm,
    smpWasmModule: precompiledSmpWasm,
    cpus: forkCpus,
  });

  let captured;
  try {
    captured = await requestPrimaryWorker({
      type: "capture-snapshot",
      purpose: "fork",
      compression: FORK_SNAPSHOT_COMPRESSION,
    });
    // Snapshot VM 1's rendered terminal lines right at the fork instant so VM 2
    // matches VM 1 cleanly without replaying raw 80-column libedit redraw spaces.
    capturedTranscript = serializeTerminalScreen(term) || primaryTranscriptRing.toString();
  } catch (err) {
    if (forkWorker === fw) {
      teardownForkWorkerOnly("Fork capture failed");
    } else {
      fw.terminate();
    }
    if (vmOpInFlight === myOp) {
      vmOpInFlight = null;
    }
    if (primaryGen === bootGeneration) {
      updateActionButtons();
      const msg = err instanceof Error ? err.message : String(err);
      const shortMsg = msg.includes("VirtIO-Metal")
        ? "GPU busy: wait for Metal task"
        : `Fork failed: ${msg.slice(0, 64)}`;
      showInlineSnapshotNotice(shortMsg, true);
    }
    return null;
  }

  if (primaryGen !== bootGeneration || myForkGen !== forkGeneration || forkWorker !== fw) {
    if (forkWorker === fw) {
      teardownForkWorkerOnly("Fork cancelled");
    } else {
      fw.terminate();
    }
    if (vmOpInFlight === myOp) {
      vmOpInFlight = null;
    }
    return null;
  }

  const snapBytes =
    captured.data instanceof Uint8Array ? captured.data : new Uint8Array(captured.data);
  captureMs = Number(captured.captureMs || 0);
  snapshotBytesLen = snapBytes.byteLength;

  forkTranscriptRing.clear();
  forkDecoder = new TextDecoder("utf-8", { fatal: false });
  forkStats = {
    ready: false,
    open: true,
    mips: 0,
    maxMips: 0,
    insnCount: 0,
    fetchedChunks: 0,
    fetchedBytes: 0,
    dirtyBlocks: 0,
    captureMs,
    restoreMs: 0,
    totalMs: 0,
    lastSnapshotMs: 0,
    lastRestoreMs: 0,
    snapshotBytes: snapshotBytesLen,
    ramMib: 0,
  };
  elForkLatency.textContent = "Forking...";
  elForkMeta.textContent = "";
  elPaneForkBadge.hidden = true;
  elPaneForkBadge.textContent = "";

  // Hand off the Raw snapshot buffer zero-copy before opening the split pane
  // so VM 2 restores RAM in parallel with DOM layout and terminal setup.
  fw.postMessage(
    {
      type: "finish-fork",
      snapshotBytes: snapBytes,
    },
    [snapBytes.buffer],
  );

  openSplitPaneUi();
  showForkOverlay(
    "Booting forked Darwin VM...",
    `Captured ${formatMiB(snapshotBytesLen)} live snapshot in ${formatMs(captureMs)}`,
    55,
  );

  try {
    return await forkReadyPromise;
  } catch {
    return null;
  } finally {
    if (vmOpInFlight === myOp) {
      vmOpInFlight = null;
    }
    if (primaryGen === bootGeneration) {
      updateActionButtons();
    }
  }
}

function handleDownloadSnapshotClick() {
  if (!savedSnapshot || vmOpInFlight !== null) return null;
  const filename =
    savedSnapshot.filename || formatSnapshotFilename(savedSnapshot.sourceVmId || 1);
  const blob = new Blob([savedSnapshot.bytes], { type: "application/octet-stream" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  return filename;
}

async function spawnBoot(mode, { resetWorkspace = false } = {}) {
  const gen = ++bootGeneration;
  rejectPendingMap(pendingPrimaryRequests, "VM rebooted");
  vmReady = false;
  vmOpInFlight = null;
  primaryBootInfo = null;
  savedSnapshot = null;
  workspaceDirty = false;
  resumedFromWorkspace = false;
  workspaceResumeMs = 0;
  lastSavedDirtyBlocks = 0;
  if (resetWorkspace) {
    workspaceSavedAt = 0;
    workspaceBytes = 0;
  }
  primaryTranscriptRing.clear();
  decoder = new TextDecoder("utf-8", { fatal: false });
  const targetCpus = cpuPlan.effectiveVcpus;
  const wantSmp = targetCpus > 1 && sabAvailable;
  const knownSmpSnapCpus = Number(knownSmpSnapshotCpusByProfile[activeProfile] || 0);
  const expectedVcpus =
    mode === "cold"
      ? targetCpus
      : wantSmp
        ? knownSmpSnapCpus >= 2 && (cpuPlan.selection === "auto" || targetCpus === knownSmpSnapCpus)
          ? knownSmpSnapCpus
          : targetCpus
        : 1;
  const expectedSmp = expectedVcpus > 1 && sabAvailable;
  latestStats = {
    ...latestStats,
    ready: false,
    mode,
    mips: 0,
    maxMips: 0,
    insnCount: 0,
    fetchedChunks: 0,
    fetchedBytes: 0,
    dirtyBlocks: 0,
    restoreMs: 0,
    downloadMs: 0,
    totalMs: 0,
    cached: false,
    numVcpus: expectedVcpus,
    smpMode: expectedSmp,
    smpSnapshotCpus: knownSmpSnapCpus,
    onlineMask: 1,
    runningMask: 0,
    perCpuMips: [],
    perCpuStates: [],
    jitBlocks: 0,
    ramMib: 0,
  };
  mipsHud?.resetTelemetry(latestStats.numVcpus, latestStats.smpMode);

  if (forkOpen) {
    closeFork({ refitPrimary: false });
  }

  if (worker) {
    worker.onmessage = null;
    worker.onerror = null;
    worker.terminate();
    worker = null;
  }

  elStatMips.textContent = "-- MIPS";
  elStatChunks.textContent = "0 chunks";
  elStatCache.hidden = true;
  elTermMeta.textContent = "";
  elPanePrimaryBadge.hidden = true;
  elPanePrimaryBadge.textContent = "";
  resetWgslFeed();
  resetGpuCanvasUi();
  renderSavedSnapshotPill();
  updateActionButtons();

  recreatePrimaryTerminal();

  if (mode === "instant") {
    if (activeProfile === PLAYGROUND_PROFILE.EMLX) {
      showOverlay(
        "Loading Elixir + EMLX snapshot...",
        "Restoring warm IEx session with Apple MLX on WebGPU",
        4,
      );
    } else {
      showOverlay("Loading Darwin snapshot...", "Fetching warm snapshot and sparse disk manifest", 4);
    }
  } else {
    showOverlay(
      targetCpus > 1
        ? `Cold booting ${targetCpus}-vCPU Apple XNU...`
        : "Loading XNU kernel and initrd...",
      targetCpus > 1
        ? `Booting unmodified arm64 Darwin SMP across ${targetCpus} Web Workers`
        : "Booting unmodified Apple XNU from instruction 0",
      4,
    );
  }

  const [precompiledWasm, precompiledSmpWasm] = await Promise.all([
    getPrecompiledWasmModule(),
    wantSmp ? getPrecompiledSmpWasmModule() : Promise.resolve(null),
  ]);
  if (gen !== bootGeneration) return;

  worker = new Worker(new URL("./vm-worker.js", import.meta.url), {
    type: "module",
  });

  worker.onmessage = (event) => {
    if (gen !== bootGeneration) return;
    const msg = event.data;
    if (!msg || typeof msg.type !== "string") return;

    switch (msg.type) {
      case "status": {
        elOverlayLabel.textContent = msg.message || "Working...";
        if (msg.sub) {
          elOverlaySub.textContent = msg.sub;
        }
        if (msg.mode === "cold") {
          latestStats.mode = "cold";
          if (Number(msg.numVcpus) > 0) {
            latestStats.numVcpus = Math.max(1, Number(msg.numVcpus));
            latestStats.smpMode = Boolean(msg.smpMode && latestStats.numVcpus > 1);
            mipsHud?.setCpuPlan(cpuPlan, latestStats.numVcpus, latestStats.smpMode);
          }
        }
        break;
      }
      case "progress": {
        const pct = msg.total > 0 ? (msg.loaded / msg.total) * 100 : 100;
        setProgress(pct);
        elOverlayLabel.textContent = `${msg.label}: ${formatMiB(msg.loaded)} / ${formatMiB(msg.total)}`;
        elOverlayCache.textContent = msg.cached ? "OPFS cache hit" : "";
        break;
      }
      case "metal-info": {
        metalInfo = {
          available: Boolean(msg.available),
          adapterName: msg.adapterName || null,
          tier: typeof msg.tier === "number" ? msg.tier : null,
          tierCode: msg.tierCode || "OFF",
          tierLabel: msg.tierLabel || "WebGPU | Unavailable",
          features: Array.isArray(msg.features) ? msg.features : [],
          minSubgroupSize: typeof msg.minSubgroupSize === "number" ? msg.minSubgroupSize : null,
          narrowSubgroup: Boolean(msg.narrowSubgroup),
        };
        renderGpuTierBadge();
        break;
      }
      case "metal-kernel": {
        recordWgslKernel(msg);
        break;
      }
      case "gpu-frame": {
        handleGpuFramePresented(msg);
        break;
      }
      case "ready": {
        vmReady = true;
        setProgress(100);
        hideOverlay();
        latestStats.ready = true;
        latestStats.mode = msg.mode || mode;
        latestStats.restoreMs = msg.restoreMs;
        latestStats.downloadMs = msg.downloadMs;
        latestStats.totalMs = msg.totalMs;
        latestStats.cached = Boolean(msg.cached);
        latestStats.numVcpus = Math.max(1, Number(msg.numVcpus || 1));
        latestStats.smpMode = Boolean(msg.smpMode && latestStats.numVcpus > 1);
        latestStats.smpSnapshotCpus = Math.max(0, Math.floor(Number(msg.smpSnapshotCpus || 0)));
        latestStats.onlineMask =
          typeof msg.onlineMask === "number" ? msg.onlineMask >>> 0 : 1;
        latestStats.runningMask =
          typeof msg.runningMask === "number" ? msg.runningMask >>> 0 : 0;
        latestStats.perCpuStates = Array.isArray(msg.perCpuStates)
          ? msg.perCpuStates
          : [2];
        latestStats.jitTableCapacity = Number(msg.jitTableCapacity || 0);
        latestStats.ramMib = Number(msg.ramMib || 512);
        if (typeof msg.smpSnapshotCpus === "number") {
          knownSmpSnapshotCpusByProfile[activeProfile] = latestStats.smpSnapshotCpus;
        }
        mipsHud?.setCpuPlan(cpuPlan, latestStats.numVcpus, latestStats.smpMode);
        mipsHud?.update({
          numVcpus: latestStats.numVcpus,
          smpMode: latestStats.smpMode,
          ramMib: latestStats.ramMib,
          fetchedChunks: 0,
          onlineMask: latestStats.onlineMask,
          runningMask: latestStats.runningMask,
          perCpuStates: latestStats.perCpuStates,
          jitTableCapacity: latestStats.jitTableCapacity,
          totalMips: 0,
        });
        if (msg.metalInfo) {
          metalInfo = msg.metalInfo;
        }
        hasMetal3dDemo = Boolean(msg.hasMetal3dDemo);
        renderGpuTierBadge();

        primaryBootInfo = {
          diskManifest: msg.diskManifest || null,
          assetsBase: msg.assetsBase || resolveAssetsBase(),
          wispUrl: msg.wispUrl || null,
          klMirrorBase: msg.klMirrorBase || resolveKlMirrorBase(),
          guestName: msg.guestName || "Darwin 25.5.0",
          guestArch: msg.guestArch || "arm64",
          prompt: msg.prompt || "# ",
          ramMib: msg.ramMib || 512,
          smpSnapshotCpus: latestStats.smpSnapshotCpus,
        };

        elStatCache.hidden = !msg.cached;
        if (typeof msg.workspaceAvailable === "boolean") {
          workspaceAvailable = msg.workspaceAvailable;
        }
        resumedFromWorkspace = Boolean(msg.resumedFromWorkspace);
        workspaceResumeMs = Number(msg.workspaceResumeMs || 0);
        if (resumedFromWorkspace) {
          workspaceSavedAt = Number(msg.workspaceSavedAt || 0);
          workspaceBytes = Number(msg.workspaceBytes || 0);
          lastSavedDirtyBlocks = Number(msg.dirtyBlocks || 0);
          elPanePrimaryBadge.textContent = formatOpfsResumeBadge(workspaceResumeMs);
          elPanePrimaryBadge.hidden = false;
          elStatCache.hidden = false;
          elStatCache.title = "Private Darwin workspace resumed locally from OPFS";
        } else {
          lastSavedDirtyBlocks = Number(msg.dirtyBlocks || 0);
          elStatCache.title = "Warm snapshot loaded from local OPFS cache";
        }
        const cpuMeta = latestStats.numVcpus > 1 ? `${latestStats.numVcpus} vCPUs / ` : "";
        elTermMeta.textContent = msg.ramMib ? `${cpuMeta}${msg.ramMib} MiB` : "";
        const safePrompt = sanitizeTerminalText(msg.prompt || "# ");
        if (msg.mode === "instant") {
          const initialText =
            resumedFromWorkspace &&
            typeof msg.workspaceScreenText === "string" &&
            msg.workspaceScreenText.length > 0
              ? msg.workspaceScreenText
              : safePrompt;
          term.write(initialText);
          appendPrimaryTranscript(initialText);
        }
        updateActionButtons();
        setActivePane("primary");
        break;
      }
      case "console": {
        const bytes = msg.data instanceof Uint8Array ? msg.data : new Uint8Array(msg.data);
        const text = decoder.decode(bytes, { stream: true });
        if (text) {
          term.write(text);
          appendPrimaryTranscript(text);
        }
        break;
      }
      case "stats": {
        const mips = Number(msg.totalMips ?? msg.mips ?? 0);
        latestStats.mips = mips;
        if (mips > latestStats.maxMips) {
          latestStats.maxMips = mips;
        }
        latestStats.idle = Boolean(msg.idle);
        latestStats.insnCount = msg.insnCount || 0;
        latestStats.fetchedChunks = msg.fetchedChunks || 0;
        latestStats.fetchedBytes = msg.fetchedBytes || 0;
        latestStats.dirtyBlocks = msg.dirtyBlocks || 0;
        latestStats.wfiIdleCount = msg.wfiIdleCount || 0;
        latestStats.tlbMisses = msg.tlbMisses || 0;
        latestStats.jitBlocks = Number(msg.jitBlocks || 0);
        latestStats.jitInsns = msg.jitInsns || 0;
        latestStats.interpInsns = msg.interpInsns || 0;
        latestStats.jitHotPages = msg.jitHotPages || 0;
        latestStats.jitTableCapacity = msg.jitTableCapacity || 0;
        latestStats.opfsDiskEnabled = Boolean(msg.opfsDiskEnabled);
        latestStats.opfsDiskHits = msg.opfsDiskHits || 0;
        latestStats.opfsDiskMisses = msg.opfsDiskMisses || 0;
        latestStats.opfsAvgHitMs = Number(msg.opfsAvgHitMs || 0);
        latestStats.xhrAvgMissMs = Number(msg.xhrAvgMissMs || 0);
        latestStats.batchInsns = msg.batchInsns || 0;
        latestStats.numVcpus = Math.max(1, Number(msg.numVcpus || latestStats.numVcpus || 1));
        latestStats.smpMode = Boolean(msg.smpMode && latestStats.numVcpus > 1);
        latestStats.onlineMask =
          typeof msg.onlineMask === "number" ? msg.onlineMask >>> 0 : latestStats.onlineMask;
        latestStats.runningMask =
          typeof msg.runningMask === "number" ? msg.runningMask >>> 0 : 0;
        latestStats.perCpuMips = Array.isArray(msg.perCpuMips) ? msg.perCpuMips : [mips];
        latestStats.perCpuStates = Array.isArray(msg.perCpuStates) ? msg.perCpuStates : [msg.idle ? 3 : 2];
        if (Number(msg.ramMib) > 0) {
          latestStats.ramMib = Number(msg.ramMib);
        }

        const nextMipsText =
          mips > 0.05 ? `${mips.toFixed(1)} MIPS` : msg.idle ? "idle" : elStatMips.textContent;
        if (elStatMips.textContent !== nextMipsText) {
          elStatMips.textContent = nextMipsText;
        }
        const kb = Math.round((msg.fetchedBytes || 0) / 1024);
        const nextChunksText =
          msg.fetchedChunks > 0
            ? `${msg.fetchedChunks} chunks (${kb >= 1024 ? `${(kb / 1024).toFixed(1)} MB` : `${kb} KB`})`
            : "0 chunks";
        if (elStatChunks.textContent !== nextChunksText) {
          elStatChunks.textContent = nextChunksText;
        }
        mipsHud?.update(msg);
        break;
      }
      case "jit-self-test-result": {
        const pending = pendingPrimaryRequests.get(msg.requestId);
        if (pending) {
          pendingPrimaryRequests.delete(msg.requestId);
          pending.resolve(msg);
        }
        break;
      }
      case "snapshot-captured": {
        const pending = pendingPrimaryRequests.get(msg.requestId);
        if (pending) {
          pendingPrimaryRequests.delete(msg.requestId);
          pending.resolve(msg);
        }
        break;
      }
      case "snapshot-error": {
        const pending = pendingPrimaryRequests.get(msg.requestId);
        if (pending) {
          pendingPrimaryRequests.delete(msg.requestId);
          const err = new Error(msg.message || "Snapshot capture failed");
          err.code = msg.code || "error";
          pending.reject(err);
        }
        break;
      }
      case "workspace-saved": {
        const pending = pendingPrimaryRequests.get(msg.requestId);
        if (pending) {
          pendingPrimaryRequests.delete(msg.requestId);
          pending.resolve(msg);
        } else if (msg.ok && msg.available) {
          workspaceDirty = false;
          workspaceSavedAt = Number(msg.savedAt) || Date.now();
          workspaceBytes = Number(msg.bytes) || 0;
          lastSavedDirtyBlocks = Number(msg.dirtyBlocks) || latestStats.dirtyBlocks || 0;
        }
        break;
      }
      case "workspace-error": {
        const pending = pendingPrimaryRequests.get(msg.requestId);
        if (pending) {
          pendingPrimaryRequests.delete(msg.requestId);
          const err = new Error(msg.message || "OPFS workspace save failed");
          err.code = msg.code || "error";
          pending.reject(err);
        }
        break;
      }
      case "workspace-cleared": {
        const pending = pendingPrimaryRequests.get(msg.requestId);
        if (pending) {
          pendingPrimaryRequests.delete(msg.requestId);
          pending.resolve(msg);
        }
        break;
      }
      case "restored": {
        const pending = pendingPrimaryRequests.get(msg.requestId);
        if (pending) {
          pendingPrimaryRequests.delete(msg.requestId);
          pending.resolve(msg);
        }
        break;
      }
      case "restore-error": {
        const pending = pendingPrimaryRequests.get(msg.requestId);
        if (pending) {
          pendingPrimaryRequests.delete(msg.requestId);
          pending.reject(new Error(msg.message || "Snapshot restore failed"));
        }
        break;
      }
      case "halted": {
        vmReady = false;
        rejectPendingMap(pendingPrimaryRequests, "VM halted");
        updateActionButtons();
        const note = `\r\n\x1b[38;2;255;123;102m[kido-wasm] guest halted (reason=${msg.exitReason})\x1b[0m\r\n`;
        term.write(note);
        appendPrimaryTranscript(note);
        break;
      }
      case "error": {
        vmReady = false;
        rejectPendingMap(pendingPrimaryRequests, msg.message || "Worker error");
        showError(msg.message || "Unknown worker error");
        break;
      }
      default:
        break;
    }
  };

  worker.onerror = (err) => {
    if (gen !== bootGeneration) return;
    vmReady = false;
    rejectPendingMap(pendingPrimaryRequests, err.message || "Web Worker crashed");
    showError(err.message || "Web Worker crashed");
  };

  attachFreshOffscreenCanvas(worker);
  worker.postMessage({ type: "visibility", hidden: document.visibilityState === "hidden" });

  worker.postMessage({
    type: mode === "instant" ? "boot-instant" : "boot-cold",
    assetsBase: resolveAssetsBase(),
    wasmUrl: resolveWasmUrl(),
    smpWasmUrl: resolveSmpWasmUrl(),
    wispUrl: resolveWispUrl(),
    klMirrorBase: resolveKlMirrorBase(),
    wasmModule: precompiledWasm,
    smpWasmModule: precompiledSmpWasm,
    cpus: targetCpus,
    cpuSelection: cpuPlan.selection,
    profile: activeProfile,
    resetWorkspace: Boolean(resetWorkspace),
  });
}

function handleCpuSelectionChange(nextSelection, { updateUrl = true, boot = true } = {}) {
  cpuPlan = resolveCpuSelection(nextSelection, hostCoreCount, sabAvailable);
  if (updateUrl && typeof window.history?.replaceState === "function") {
    const url = new URL(window.location.href);
    if (cpuPlan.selection === "auto") {
      url.searchParams.delete("cpus");
    } else {
      url.searchParams.set("cpus", String(cpuPlan.selection));
    }
    window.history.replaceState(null, "", url.toString());
  }
  const hasKnownSmpMeta =
    primaryBootInfo !== null || knownSmpSnapshotCpusByProfile[activeProfile] !== undefined;
  const knownSmpSnapCpus = Number(
    primaryBootInfo?.smpSnapshotCpus ?? knownSmpSnapshotCpusByProfile[activeProfile] ?? 0,
  );
  const willSmp = cpuPlan.effectiveVcpus > 1 && sabAvailable;
  const useInstant = hasKnownSmpMeta
    ? canInstantBootCpuSelection(cpuPlan, knownSmpSnapCpus)
    : true;
  const displayVcpus =
    useInstant && willSmp && knownSmpSnapCpus >= 2 && cpuPlan.selection === "auto"
      ? knownSmpSnapCpus
      : cpuPlan.effectiveVcpus;
  mipsHud?.setCpuPlan(cpuPlan, displayVcpus, displayVcpus > 1 && sabAvailable);
  if (boot) {
    void spawnBoot(useInstant ? "instant" : "cold");
  }
}

async function bootUi() {
  try {
    await initGhosttyRuntime();
  } catch (err) {
    showError(`Terminal initialization failed: ${err instanceof Error ? err.message : String(err)}`);
    return;
  }

  elPanePrimary.addEventListener(
    "pointerdown",
    () => {
      setFocusedVm(1);
    },
    { capture: true },
  );

  elPanePrimary.addEventListener("focusin", () => {
    setFocusedVm(1, { focusTerminal: false });
  });

  elPaneFork.addEventListener(
    "pointerdown",
    (ev) => {
      if (ev.target instanceof Element && ev.target.closest("#btn-close-fork")) return;
      setFocusedVm(2);
    },
    { capture: true },
  );

  elPaneFork.addEventListener("focusin", (ev) => {
    if (ev.target instanceof Element && ev.target.closest("#btn-close-fork")) return;
    setFocusedVm(2, { focusTerminal: false });
  });

  if (btnSaveWs) {
    btnSaveWs.addEventListener("click", () => {
      void handleSaveWorkspaceClick();
    });
  }

  btnSnapshot.addEventListener("click", () => {
    void handleSnapshotClick();
  });

  btnRestore.addEventListener("click", () => {
    void handleRestoreClick();
  });

  btnFork.addEventListener("click", () => {
    void handleForkClick();
  });

  btnDownloadSnap.addEventListener("click", () => {
    handleDownloadSnapshotClick();
  });

  btnCloseFork.addEventListener("click", () => {
    closeFork();
  });

  if (btnHideGpuCanvas) {
    btnHideGpuCanvas.addEventListener("click", () => {
      setGpuCanvasVisible(false, { userAction: true });
    });
  }

  if (btnShowGpuCanvas) {
    btnShowGpuCanvas.addEventListener("click", () => {
      setGpuCanvasVisible(true, { userAction: true });
    });
  }

  btnReset.addEventListener("click", () => {
    void spawnBoot("instant", { resetWorkspace: true });
  });

  document.addEventListener("visibilitychange", () => {
    const hidden = document.visibilityState === "hidden";
    primaryTermRenderCtrl?.setHidden(hidden);
    forkTermRenderCtrl?.setHidden(hidden);
    worker?.postMessage({ type: "visibility", hidden });
    forkWorker?.postMessage({ type: "visibility", hidden });
    if (hidden) {
      maybeAutoSaveWorkspace("visibilitychange");
    }
  });

  window.addEventListener("pagehide", () => {
    maybeAutoSaveWorkspace("pagehide");
  });

  btnColdBoot.addEventListener("click", () => {
    void spawnBoot("cold");
  });

  const handleProfileSwitch = (nextProfile) => {
    const normalized = normalizePlaygroundProfile(nextProfile);
    if (normalized === activeProfile && worker) return;
    applyProfileUi(normalized, { updateUrl: true });
    void spawnBoot("instant");
  };

  if (btnModeMinimal) {
    btnModeMinimal.addEventListener("click", () => handleProfileSwitch(PLAYGROUND_PROFILE.MINIMAL));
  }
  if (btnModeEmlx) {
    btnModeEmlx.addEventListener("click", () => handleProfileSwitch(PLAYGROUND_PROFILE.EMLX));
  }

  if (btnGpuTier && elGpuTierWrap) {
    btnGpuTier.addEventListener("click", (ev) => {
      ev.stopPropagation();
      setGpuPopoverOpen(!gpuPopoverOpen);
    });
    document.addEventListener("click", (ev) => {
      if (gpuPopoverOpen && ev.target instanceof Node && !elGpuTierWrap.contains(ev.target)) {
        setGpuPopoverOpen(false);
      }
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && gpuPopoverOpen) {
        setGpuPopoverOpen(false);
      }
    });
  }

  if (btnCopyWebGpuFlag && elGpuFlagCode) {
    btnCopyWebGpuFlag.addEventListener("click", async () => {
      const text = elGpuFlagCode.textContent || "";
      if (!text) return;
      try {
        await navigator.clipboard.writeText(text);
        btnCopyWebGpuFlag.textContent = "Copied";
      } catch {
        btnCopyWebGpuFlag.textContent = "Select";
      }
      if (gpuCopyResetTimer !== null) {
        clearTimeout(gpuCopyResetTimer);
      }
      gpuCopyResetTimer = setTimeout(() => {
        gpuCopyResetTimer = null;
        btnCopyWebGpuFlag.textContent = "Copy";
      }, 1800);
    });
  }

  for (const chip of cmdChips) {
    chip.addEventListener("click", () => {
      const cmd = chip.dataset.cmd;
      if (!cmd) return;
      if (focusedVmId === 2 && forkOpen && forkReady) {
        sendForkInput(`${cmd}\r`);
        if (forkTerm) forkTerm.focus();
      } else {
        sendPrimaryInput(`${cmd}\r`);
        if (term) term.focus();
      }
    });
  }

  mipsHud = new MipsHudController({
    root: elMipsHud,
    toggleBtn: btnToggleHud,
    collapseBtn: btnHudCollapse,
    stageEl: elStage,
    appEl: elApp,
    onSelectCpus: (sel) => handleCpuSelectionChange(sel),
    onVisibilityChange: () => {
      requestAnimationFrame(() => {
        refitAllTerminals();
      });
    },
  });
  mipsHud.setCpuPlan(cpuPlan, cpuPlan.effectiveVcpus, cpuPlan.effectiveVcpus > 1 && sabAvailable);
  mipsHud.setVisible(window.innerWidth >= 960);

  // Expose minimal read-only telemetry and input bridge for automated E2E verification.
  window.__kidoPlay = {
    sendInput: (text) => sendPrimaryInput(String(text)),
    sendForkInput: (text) => sendForkInput(String(text)),
    getTranscript: () => primaryTranscriptRing.toString(),
    getForkTranscript: () => forkTranscriptRing.toString(),
    runJitTableSelfTest: () => requestPrimaryWorker({ type: "jit-self-test" }),
    getStats: () => ({
      ...latestStats,
      profile: activeProfile,
      cpuPlan: { ...cpuPlan },
      sabAvailable,
      hostCoreCount,
      hudVisible: Boolean(mipsHud?.visible),
      gpuAvailable: Boolean(metalInfo?.available),
      gpuTier: metalInfo ? metalInfo.tier : null,
      gpuTierCode: metalInfo ? metalInfo.tierCode : "OFF",
      gpuTierLabel: metalInfo ? metalInfo.tierLabel : "WebGPU | Unavailable",
      gpuAdapterName: metalInfo ? metalInfo.adapterName : null,
      wgslCompiledCount,
      wgslRecentKernels: wgslRecentKernels.map((k) => ({ ...k })),
      hasSnapshot: Boolean(savedSnapshot),
      snapshotBytes: savedSnapshot ? savedSnapshot.bytesLen : 0,
      snapshotSourceVmId: savedSnapshot ? savedSnapshot.sourceVmId : null,
      snapshotFilename: savedSnapshot ? savedSnapshot.filename : null,
      forkOpen,
      forkReady,
      focusedVmId,
      activePane,
      vmOpInFlight: vmOpInFlight ? vmOpInFlight.op : null,
      vmOpTargetVmId: vmOpInFlight ? vmOpInFlight.vmId : null,
      resumedFromWorkspace,
      workspaceResumeMs,
      workspaceSavedAt,
      workspaceBytes,
      workspaceAvailable,
      workspaceDirty,
    }),
    getForkStats: () => ({ ...forkStats }),
    getGpuCanvasState: () => ({ ...gpuCanvasState, visible: gpuCanvasVisible }),
    setFocusedVm: (vmId) => setFocusedVm(vmId),
    setProfile: (profile) => handleProfileSwitch(profile),
    setCpus: (sel) => handleCpuSelectionChange(sel),
    setHudVisible: (visible) => mipsHud?.setVisible(visible),
    reset: () => spawnBoot("instant", { resetWorkspace: true }),
    coldBoot: () => spawnBoot("cold"),
    instantBoot: () => spawnBoot("instant"),
    saveWorkspace: () => handleSaveWorkspaceClick(),
    clearWorkspace: () => handleClearWorkspace(),
    snapshot: (vmId) => handleSnapshotClick(vmId),
    restore: (vmId) => handleRestoreClick(vmId),
    downloadSnapshot: () => handleDownloadSnapshotClick(),
    fork: () => handleForkClick(),
    closeFork: () => closeFork(),
  };

  const initial = resolveInitialUrlConfig(window.location.search);
  applyProfileUi(initial.profile, { updateUrl: false });
  void spawnBoot(initial.bootMode);
}

void bootUi();
