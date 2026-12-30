import {
  DISPLAY_MODE,
  computeFittedCanvasSize,
  computeGpuDisplayUiState,
  parseDisplayModeParam,
} from "./display-layout.js";
import { GhosttyTerminal } from "./ghostty-vt-terminal.js";
import {
  ForkTreeStore,
  ROOT_BRANCH_ID,
  computeForkTreeLayout,
  formatBenchmarkMarkdown,
  formatByteSize,
  formatLatencyMs,
  formatTelemetryStrip,
  sanitizeBranchName,
} from "./fork-tree.js";
import {
  MipsHudController,
  canInstantBootCpuSelection,
  canUseSharedMemory,
  parseCpuParam,
  parseRamParam,
  resolveCpuSelection,
} from "./mips-hud.js";
import {
  KMTL_INPUT_CAP,
  KMTL_INPUT_FLAG,
  KMTL_INPUT_TIER,
  MetalInputRingWriter,
  charToHidCode,
  createMetalInputSab,
  domCodeToHid,
  eventModifierFlags,
} from "./metal-input-ring.js";
import {
  VirtioInputSession,
  computeCanvasAbsTablet,
  getCanvasContentBox,
} from "./virtio-input.js";
import { listOpfsSyncDisks, removeOpfsSyncDisk } from "./opfs-sync-disk.js";
import {
  WIN11_DEFAULT_RESOLUTION_ID,
  buildWin11ByoBootPlan,
  clampWin11RamGb,
  classifyVirtioDriverFile,
  classifyWin11ImageFile,
  formatBytesHuman,
  formatWin11TopbarStats,
  getWin11RamWarning,
  normalizeWin11Resolution,
  normalizeWin11Vcpus,
  resolveWin11DefaultVcpus,
  win11RamMibToGb,
} from "./win11-byo.js";
import {
  WASM64_DEFAULT_RAM_MIB,
  applyWasmAbiToUrl,
  computeWasmAbiToggleState,
  probeWasmMemory64Shared,
  resolveInitialWasmAbi,
  supportsWasm64SharedMemory,
} from "./wasm64-abi.js";
import {
  PLAYGROUND_PROFILE,
  buildWebGpuTierPopover,
  canSaveWorkspace,
  canStartFork,
  canStartRestore,
  canStartSnapshot,
  computeToolbarState,
  detectBrowserFamily,
  formatBrowserProcessorName,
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
const TERM_FONT_SIZE_MOBILE = 11.5;
const TERM_FONT_FAMILY = 'ui-monospace, "SF Mono", Menlo, Consolas, monospace';
const TERM_BLINK_MS = 530;

function isCoarsePointer() {
  return Boolean(
    typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(pointer: coarse)").matches,
  );
}

const elApp = document.getElementById("app");
const elStage = document.getElementById("stage");
const elStatMips = document.getElementById("stat-mips");
const elStatMipsDot = document.getElementById("stat-mips-dot");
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

const elSelectProfile = document.getElementById("select-profile");
const elWin11TopbarRight = document.getElementById("win11-topbar-right");
const elWin11RunningTelemetry = document.getElementById("win11-running-telemetry");
const elWin11StatSys = document.getElementById("win11-stat-sys");
const elWin11StatDisp = document.getElementById("win11-stat-disp");
const elWin11SetupEnvPill = document.getElementById("win11-setup-env-pill");
const elWin11RunningActions = document.getElementById("win11-running-actions");
const btnWin11Console = document.getElementById("btn-win11-console");
const btnWin11LockMouse = document.getElementById("btn-win11-lock-mouse");
const btnWin11Fullscreen = document.getElementById("btn-win11-fullscreen");
const btnWin11Restart = document.getElementById("btn-win11-restart");
const btnWin11Setup = document.getElementById("btn-win11-setup");
const btnWin11Back = document.getElementById("btn-win11-back");

const elWin11SetupView = document.getElementById("win11-setup-view");
const elWin11OpfsBanner = document.getElementById("win11-opfs-banner");
const elWin11OpfsDetail = document.getElementById("win11-opfs-detail");
const btnWin11Resume = document.getElementById("btn-win11-resume");
const btnWin11ResetDisk = document.getElementById("btn-win11-reset-disk");
const elWin11DropPrimary = document.getElementById("win11-drop-primary");
const elWin11FilePrimary = document.getElementById("win11-file-primary");
const elWin11PrimaryEmpty = document.getElementById("win11-primary-empty");
const elWin11PrimarySelected = document.getElementById("win11-primary-selected");
const elWin11PrimaryName = document.getElementById("win11-primary-name");
const elWin11PrimaryInfo = document.getElementById("win11-primary-info");
const btnWin11ClearPrimary = document.getElementById("btn-win11-clear-primary");
const elWin11DropVirtio = document.getElementById("win11-drop-virtio");
const elWin11FileVirtio = document.getElementById("win11-file-virtio");
const elWin11VirtioEmpty = document.getElementById("win11-virtio-empty");
const elWin11VirtioSelected = document.getElementById("win11-virtio-selected");
const elWin11VirtioName = document.getElementById("win11-virtio-name");
const elWin11VirtioInfo = document.getElementById("win11-virtio-info");
const btnWin11ClearVirtio = document.getElementById("btn-win11-clear-virtio");
const elWin11RamInput = document.getElementById("win11-ram-input");
const elWin11RamWarning = document.getElementById("win11-ram-warning");
const elWin11CpuHint = document.getElementById("win11-cpu-hint");
const elWin11NetToggle = document.getElementById("win11-net-toggle");
const elWin11WispUrl = document.getElementById("win11-wisp-url");
const elWin11NetHint = document.getElementById("win11-net-hint");
const elWin11SetupError = document.getElementById("win11-setup-error");
const btnWin11Boot = document.getElementById("btn-win11-boot");
const win11RamPresetBtns = Array.from(document.querySelectorAll("[data-win11-ram]"));
const win11CpuPresetBtns = Array.from(document.querySelectorAll("[data-win11-cpus]"));
const win11ResPresetBtns = Array.from(document.querySelectorAll("[data-win11-res]"));

const elWin11BootOverlay = document.getElementById("win11-boot-overlay");
const elWin11BootLabel = document.getElementById("win11-boot-label");
const elWin11BootPct = document.getElementById("win11-boot-pct");
const elWin11BootTrack = document.getElementById("win11-boot-track");
const elWin11BootFill = document.getElementById("win11-boot-fill");
const elWin11BootSub = document.getElementById("win11-boot-sub");
const elWin11BootMeta = document.getElementById("win11-boot-meta");
const elWin11BootError = document.getElementById("win11-boot-error");

const elWasmAbiSwitch = document.getElementById("wasm-abi-switch");
const btnAbiWasm32 = document.getElementById("btn-abi-wasm32");
const btnAbiWasm64 = document.getElementById("btn-abi-wasm64");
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
const elGpuCanvasControls = document.getElementById("gpu-canvas-controls");
const elGpuCanvasFps = document.getElementById("gpu-canvas-fps");
const elGpuCanvasRes = document.getElementById("gpu-canvas-res");
const btnExpandGpuCanvas = document.getElementById("btn-expand-gpu-canvas");
const btnLockMouseGpuCanvas = document.getElementById("btn-lock-mouse-gpu-canvas");
const btnFullscreenGpuCanvas = document.getElementById("btn-fullscreen-gpu-canvas");
const btnHideGpuCanvas = document.getElementById("btn-hide-gpu-canvas");
const btnShowGpuCanvas = document.getElementById("btn-show-gpu-canvas");
const btnTermCols = document.getElementById("btn-term-cols");
const btnMobileKb = document.getElementById("btn-mobile-kb");
const elMobileActionsWrap = document.getElementById("mobile-actions-wrap");
const btnMobileFork = document.getElementById("btn-mobile-fork");
const btnMobileActions = document.getElementById("btn-mobile-actions");
const elMobileActionsMenu = document.getElementById("mobile-actions-menu");
const btnTreeCount = document.getElementById("btn-tree-count");
const menuSaveWs = document.getElementById("menu-save-ws");
const menuSnapshot = document.getElementById("menu-snapshot");
const menuRestore = document.getElementById("menu-restore");
const menuReset = document.getElementById("menu-reset");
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

const btnToggleForkTree = document.getElementById("btn-toggle-fork-tree");
const elForkTreePanel = document.getElementById("fork-tree-panel");
const btnTreeCollapse = document.getElementById("btn-tree-collapse");
const elTreeBranchCount = document.getElementById("tree-branch-count");
const elTreeStoreBadge = document.getElementById("tree-store-badge");
const elInputBranchName = document.getElementById("input-branch-name");
const btnTreeSnapshot = document.getElementById("btn-tree-snapshot");
const btnTreeFork = document.getElementById("btn-tree-fork");
const btnDemoDivergent = document.getElementById("btn-demo-divergent");
const elTreeStatusBox = document.getElementById("tree-status-box");
const elTreeStatusText = document.getElementById("tree-status-text");
const btnTreeVerify = document.getElementById("btn-tree-verify");
const elForkTreeCanvas = document.getElementById("fork-tree-canvas");
const elForkTreeSvg = document.getElementById("fork-tree-svg");
const elForkTreeRows = document.getElementById("fork-tree-rows");
const elTreeFooterActive = document.getElementById("tree-footer-active");
const elTreeFooterBytes = document.getElementById("tree-footer-bytes");

const elTstripVcpus = document.getElementById("tstrip-vcpus");
const elTstripMips = document.getElementById("tstrip-mips");
const elTstripMipsDot = document.getElementById("tstrip-mips-dot");
const elTstripLatency = document.getElementById("tstrip-latency");
const elTstripOpfs = document.getElementById("tstrip-opfs");
const elTstripGpu = document.getElementById("tstrip-gpu");
const elTstripSab = document.getElementById("tstrip-sab");
const btnCopyBench = document.getElementById("btn-copy-bench");

const cmdChips = Array.from(document.querySelectorAll(".chip"));

let wasmModulePromise = null;
let smpWasmModulePromise = null;
let smp64WasmModulePromise = null;
let ghosttyWasmModule = null;
const sabAvailable = canUseSharedMemory(window);
const hostCoreCount = Math.max(1, Math.floor(Number(navigator.hardwareConcurrency) || 4));
const urlParams = new URLSearchParams(window.location.search);
const enableKiritoJit = urlParams.get("jit") !== "0";
function parseOptionalBoolParam(name) {
  const val = urlParams.get(name);
  if (val === "0" || val === "false") return false;
  if (val === "1" || val === "true") return true;
  return undefined;
}
const kiritoFeatureOverrides = {
  branchHints: parseOptionalBoolParam("branch_hint"),
  relaxedSimd: parseOptionalBoolParam("relaxed_simd"),
  wideArithmetic: parseOptionalBoolParam("wide_arith"),
  tlbRefill: parseOptionalBoolParam("tlb_refill"),
  jspi: parseOptionalBoolParam("jspi"),
  offVcpuWorker: parseOptionalBoolParam("kirito_worker"),
};
const forceSwBcTextures = parseOptionalBoolParam("swbc") === true;
let cpuPlan = parseCpuParam(window.location.search, hostCoreCount, sabAvailable);
const enableUefiLocal = parseOptionalBoolParam("uefi") === true;
const uefiLocalManifest = String(urlParams.get("uefi_manifest") || "/uefi-local/manifest.json");
const initialUrlResolution = urlParams.get("res") || "";
const initialUrlNetDisabled = parseOptionalBoolParam("net") === false;
const isWin11ProfileActive = () => activeProfile === PLAYGROUND_PROFILE.WIN11;
const isVirtioInputActive = () =>
  enableUefiLocal || activeProfile === PLAYGROUND_PROFILE.WIN11;
const wasm64Supported =
  sabAvailable && supportsWasm64SharedMemory(window) && probeWasmMemory64Shared();
const initialWasmAbi = resolveInitialWasmAbi({
  search: enableUefiLocal && !urlParams.has("wasm64")
    ? `${window.location.search}${window.location.search ? "&" : "?"}wasm64=1`
    : window.location.search,
  supported: wasm64Supported,
  parsedRamMib: parseRamParam(window.location.search),
});
let selectedRamMib = initialWasmAbi.ramMib;
let enableWasm64 = initialWasmAbi.wasm64;
let activeWasm64Mode = false;
let activeWasmMemoryMaxPages = 0;
let maxGuestRamMib = 2046;
let availableRamMibs = [512, 1024, 2046];
let workerSmpFlavor = null;
let workerWasm64Flavor = null;
let mipsHud = null;

let win11ViewState = "setup"; // "setup" | "running"
let win11VmStarted = false;
let win11ConsoleOpen = false;
let win11LastBootRequest = null;
const win11Config = {
  primaryFile: null,
  primaryMeta: null,
  virtioFile: null,
  virtioMeta: null,
  opfsDisks: [],
  ramGb: urlParams.has("ram") ? win11RamMibToGb(selectedRamMib) : 8,
  cpus: urlParams.has("cpus")
    ? normalizeWin11Vcpus(cpuPlan.effectiveVcpus, hostCoreCount)
    : resolveWin11DefaultVcpus(hostCoreCount),
  resolutionId: normalizeWin11Resolution(initialUrlResolution).id,
  netEnabled: !initialUrlNetDisabled,
  customWispUrl: "",
  error: "",
};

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
let mobileActionsOpen = false;
let primaryBadgeTimer = null;
let gpuCopyResetTimer = null;
let wgslCompiledCount = 0;
let wgslRecentKernels = [];
const MAX_WGSL_FEED_ITEMS = 12;
let gpuCanvasVisible = false;
let gpuCanvasUserHidden = false;
let gpuCanvasExpanded = parseDisplayModeParam(window.location.search) === DISPLAY_MODE.EXPAND;
let gpuCanvasFullscreen = false;
let gpuPointerLocked = false;
let fullscreenAutoLockArmed = false;
let activeVirtioInputSession = null;
let lastFittedGpuCanvas = { width: 0, height: 0, scale: 0 };
let hasMetal3dDemo = false;
let metal3dInteractive = false;
let metalSurfaceVmGen = -1;
let metalSurfaceGen = -1;
const metalInputSab = createMetalInputSab();
const metalInputWriter = new MetalInputRingWriter({
  sab: metalInputSab,
  onFallbackBatch: (bytes, vmGen, surfaceGen) => {
    if (worker && metal3dInteractive) {
      worker.postMessage({ type: "gpu-input-batch", vmGen, surfaceGen, bytes });
    }
  },
});
let lastSentGpuGeom = { width: 0, height: 0, scaleMilli: 0 };
let gpuCanvasState = {
  hasFrames: false,
  width: 0,
  height: 0,
  scaleMilli: 1000,
  fps: 0,
  frameCount: 0,
  drawCalls: 0,
  frameDrawCalls: 0,
};
const browserFamily = detectBrowserFamily(navigator.userAgent);

function makeBranchSessionId() {
  try {
    if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
      const buf = new Uint8Array(4);
      crypto.getRandomValues(buf);
      return (
        "s" +
        Array.from(buf)
          .map((b) => b.toString(16).padStart(2, "0"))
          .join("")
      );
    }
  } catch {
    // Fall back to Math.random when crypto is unavailable.
  }
  return "s" + Math.random().toString(16).slice(2, 10);
}

const branchSessionId = makeBranchSessionId();
const forkTree = new ForkTreeStore({ storagePrefix: branchSessionId });
const branchRamSnapshots = new Map();
const MAX_RAM_BRANCH_BYTES = 256 * 1024 * 1024;
const SVG_NS = "http://www.w3.org/2000/svg";
const DAG_LANE_COLORS = Object.freeze([
  "#f8c446",
  "#6ee09c",
  "#7aa7ff",
  "#d69bff",
  "#6fd6d6",
]);
let forkTreeVisible = true;
let branchOpfsMode = true;
let branchLiveResumed = false;
let divergentDemoReady = false;
let benchCopyResetTimer = null;
let hasMipsSample = false;
const telemetryDomCache = Object.create(null);
const primaryConsoleWaiters = new Set();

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
  jitLiveModules: 0,
  jitCodeBytes: 0,
  jitEvictions: 0,
  jitRecompiles: 0,
  jitOffVcpuActive: false,
  jitCompileCount: 0,
  jitVcpu0CompileMs: 0,
  jitVcpu0InstallMs: 0,
  jitWorkerCompileMs: 0,
  jitStaleDropped: 0,
  jitInFlight: 0,
  wasm64Mode: false,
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
  lastBranchForkMs: 0,
  lastBranchSwitchMs: 0,
  gpuFrameCount: 0,
  gpuFps: 0,
  gpuDrawCalls: 0,
  gpuFrameDrawCalls: 0,
  gpuComputeDispatches: 0,
  numVcpus: 1,
  smpMode: false,
  smpSnapshotCpus: 0,
  onlineMask: 1,
  runningMask: 0,
  perCpuMips: [],
  perCpuStates: [],
  ramMib: 0,
  wasmMemoryBytes: 0,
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
const PROD_ASSETS_BASE = `${PROD_ASSETS_ORIGIN}/r9/`;
const PROD_EMLX_ASSETS_BASE = `${PROD_ASSETS_ORIGIN}/emlx-r2/`;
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

function hidePrimaryBadge() {
  if (primaryBadgeTimer !== null) {
    clearTimeout(primaryBadgeTimer);
    primaryBadgeTimer = null;
  }
  if (elPanePrimaryBadge) {
    elPanePrimaryBadge.hidden = true;
    elPanePrimaryBadge.textContent = "";
  }
}

function showPrimaryBadge(text, { autoHideMs = 3500 } = {}) {
  if (!elPanePrimaryBadge) return;
  if (primaryBadgeTimer !== null) {
    clearTimeout(primaryBadgeTimer);
    primaryBadgeTimer = null;
  }
  const clean = String(text || "").trim();
  if (!clean) {
    elPanePrimaryBadge.hidden = true;
    elPanePrimaryBadge.textContent = "";
    return;
  }
  elPanePrimaryBadge.textContent = clean;
  elPanePrimaryBadge.hidden = false;
  if (autoHideMs > 0) {
    primaryBadgeTimer = setTimeout(() => {
      primaryBadgeTimer = null;
      if (elPanePrimaryBadge) {
        elPanePrimaryBadge.hidden = true;
      }
    }, autoHideMs);
  }
}

function setMobileActionsOpen(open) {
  mobileActionsOpen = Boolean(open);
  if (elMobileActionsMenu) {
    elMobileActionsMenu.hidden = !mobileActionsOpen;
    if (mobileActionsOpen && btnMobileActions) {
      const rect = btnMobileActions.getBoundingClientRect();
      elMobileActionsMenu.style.top = `${Math.round(rect.bottom + 6)}px`;
    }
  }
  if (btnMobileActions) {
    btnMobileActions.setAttribute("aria-expanded", String(mobileActionsOpen));
    btnMobileActions.classList.toggle("is-active", mobileActionsOpen);
  }
}

function setGpuPopoverOpen(open) {
  gpuPopoverOpen = Boolean(open);
  if (elGpuPopover) {
    elGpuPopover.hidden = !gpuPopoverOpen;
    if (gpuPopoverOpen && btnGpuTier && window.innerWidth <= 768) {
      const rect = btnGpuTier.getBoundingClientRect();
      elGpuPopover.style.top = `${Math.round(rect.bottom + 8)}px`;
    } else {
      elGpuPopover.style.top = "";
    }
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
  const shortTier = metalInfo.available
    ? `WebGPU ${metalInfo.tierCode || "T2"}`
    : "WebGPU OFF";
  btnGpuTier.replaceChildren();
  const fullSpan = document.createElement("span");
  fullSpan.className = "gpu-tier-full";
  fullSpan.textContent = pop.pillText;
  const shortSpan = document.createElement("span");
  shortSpan.className = "gpu-tier-short";
  shortSpan.textContent = shortTier;
  btnGpuTier.appendChild(fullSpan);
  btnGpuTier.appendChild(shortSpan);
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

function formatScaleFactor(scaleMilli) {
  const s = Math.max(1, (Number(scaleMilli) || 1000) / 1000);
  const rounded = Math.round(s * 100) / 100;
  return `${Number.isInteger(rounded) ? rounded.toFixed(0) : String(rounded)}x`;
}

function updateGpuResBadge(width, height, scaleMilli) {
  if (!elGpuCanvasRes) return;
  if (width <= 0 || height <= 0) {
    elGpuCanvasRes.textContent = "0x0";
    elGpuCanvasRes.title = "";
    return;
  }
  const effScaleMilli = Math.max(1000, Math.round(Number(scaleMilli) || (window.devicePixelRatio || 1) * 1000));
  const scale = effScaleMilli / 1000;
  const cssW = Math.max(1, Math.round(width / scale));
  const cssH = Math.max(1, Math.round(height / scale));
  const scaleLabel = formatScaleFactor(effScaleMilli);
  elGpuCanvasRes.textContent =
    isWin11ProfileActive() && effScaleMilli === 1000
      ? `${width}x${height}`
      : `${width}x${height} @ ${scaleLabel}`;
  elGpuCanvasRes.title = `${width}x${height} backing px (${cssW}x${cssH} CSS @ ${scaleLabel})`;
}

function setMetal3dInteractive(active) {
  const next = Boolean(active);
  metal3dInteractive = next;
  if (elGpuCanvasControls) {
    elGpuCanvasControls.hidden = !next || isWin11ProfileActive();
  }
  if (elGpuCanvasWrap) {
    elGpuCanvasWrap.classList.toggle("is-interactive", next);
    if (!next) {
      elGpuCanvasWrap.classList.remove("is-dragging");
    }
  }
}

function computeGpuCanvasGeometry() {
  const dpr = Math.min(3, Math.max(1, Number(window.devicePixelRatio) || 1));
  const scaleMilli = Math.round(dpr * 1000);
  let logicalW = 512;
  let logicalH = 512;
  if (elGpuCanvasWrap && gpuCanvasVisible) {
    const rect = elGpuCanvasWrap.getBoundingClientRect();
    const availW = Math.floor(rect.width - 24);
    const availH = Math.floor(rect.height - 24);
    if (availW >= 240 && availH >= 240) {
      logicalW = Math.min(960, availW);
      logicalH = Math.min(960, availH);
    }
  }
  const maxBacking = 2048;
  let width = Math.max(1, Math.round(logicalW * dpr));
  let height = Math.max(1, Math.round(logicalH * dpr));
  if (width > maxBacking || height > maxBacking) {
    const k = maxBacking / Math.max(width, height);
    width = Math.max(1, Math.round(width * k));
    height = Math.max(1, Math.round(height * k));
  }
  return { width, height, scaleMilli, logicalW, logicalH };
}

function syncGpuCanvasGeometryToWorker(force = false) {
  if (!worker) return;
  const g = computeGpuCanvasGeometry();
  if (
    !force &&
    g.width === lastSentGpuGeom.width &&
    g.height === lastSentGpuGeom.height &&
    g.scaleMilli === lastSentGpuGeom.scaleMilli
  ) {
    return;
  }
  lastSentGpuGeom = { width: g.width, height: g.height, scaleMilli: g.scaleMilli };
  worker.postMessage({
    type: "resize-canvas",
    width: g.width,
    height: g.height,
    scaleMilli: g.scaleMilli,
  });
}

function isGpuFullscreenSupported() {
  return Boolean(
    elPaneGpuCanvas &&
      (typeof elPaneGpuCanvas.requestFullscreen === "function" ||
        typeof elPaneGpuCanvas.webkitRequestFullscreen === "function"),
  );
}

function getActiveFullscreenElement() {
  return document.fullscreenElement || document.webkitFullscreenElement || null;
}

function isGpuPointerLockSupported() {
  return Boolean(
    elGpuCanvasWrap &&
      (typeof elGpuCanvasWrap.requestPointerLock === "function" ||
        typeof elGpuCanvasWrap.webkitRequestPointerLock === "function"),
  );
}

function getActivePointerLockElement() {
  return document.pointerLockElement || document.webkitPointerLockElement || null;
}

function isGpuPointerLocked() {
  return Boolean(elGpuCanvasWrap && getActivePointerLockElement() === elGpuCanvasWrap);
}

function requestGpuPointerLock() {
  if (!isVirtioInputActive() || !gpuCanvasVisible || !isGpuPointerLockSupported()) {
    return false;
  }
  if (isGpuPointerLocked()) {
    return true;
  }
  elGpuCanvasWrap.focus({ preventScroll: true });
  activeVirtioInputSession?.enterPointerLock();
  try {
    const reqFn =
      elGpuCanvasWrap.requestPointerLock || elGpuCanvasWrap.webkitRequestPointerLock;
    if (typeof reqFn === "function") {
      const p = reqFn.call(elGpuCanvasWrap);
      if (p && typeof p.catch === "function") {
        p.catch(() => {});
      }
      return true;
    }
  } catch {
    // Ignore pointer lock failure (for example, missing user gesture).
  }
  return false;
}

function exitGpuPointerLockIfActive() {
  if (!isGpuPointerLocked()) {
    return;
  }
  try {
    const exitFn = document.exitPointerLock || document.webkitExitPointerLock;
    if (typeof exitFn === "function") {
      const p = exitFn.call(document);
      if (p && typeof p.catch === "function") {
        p.catch(() => {});
      }
    }
  } catch {
    // Ignore pointer lock exit failure.
  }
}

function toggleGpuPointerLock() {
  if (!isVirtioInputActive() || !gpuCanvasVisible || !isGpuPointerLockSupported()) {
    return;
  }
  if (isGpuPointerLocked()) {
    fullscreenAutoLockArmed = false;
    exitGpuPointerLockIfActive();
    return;
  }
  requestGpuPointerLock();
}

function syncGpuPointerLockState() {
  const wasLocked = gpuPointerLocked;
  gpuPointerLocked = isGpuPointerLocked();
  if (!wasLocked && gpuPointerLocked) {
    activeVirtioInputSession?.enterPointerLock();
  } else if (wasLocked && !gpuPointerLocked) {
    activeVirtioInputSession?.releaseAllButtons();
    if (gpuCanvasFullscreen) {
      fullscreenAutoLockArmed = false;
    }
  }
  renderGpuDisplayControls();
}

function exitGpuFullscreenIfActive() {
  fullscreenAutoLockArmed = false;
  exitGpuPointerLockIfActive();
  if (!elPaneGpuCanvas || getActiveFullscreenElement() !== elPaneGpuCanvas) {
    return;
  }
  try {
    const exitFn = document.exitFullscreen || document.webkitExitFullscreen;
    if (typeof exitFn === "function") {
      const p = exitFn.call(document);
      if (p && typeof p.catch === "function") {
        p.catch(() => {});
      }
    }
  } catch {
    // Ignore fullscreen exit failure.
  }
}

function renderGpuDisplayControls() {
  const ui = computeGpuDisplayUiState({
    visible: gpuCanvasVisible,
    expanded: gpuCanvasExpanded,
    fullscreen: gpuCanvasFullscreen,
    fullscreenSupported: isGpuFullscreenSupported(),
    virtioInput: isVirtioInputActive(),
    hasFrames: gpuCanvasState.hasFrames,
    pointerLocked: gpuPointerLocked,
    pointerLockSupported: isGpuPointerLockSupported(),
  });
  if (elStage) {
    elStage.classList.toggle("is-gpu-expanded", ui.stageExpandedClass);
  }
  if (elApp) {
    elApp.classList.toggle("is-gpu-expanded", ui.appExpandedClass);
  }
  if (elGpuCanvasWrap) {
    elGpuCanvasWrap.classList.toggle("is-guest-cursor", ui.hideHostCursor);
    elGpuCanvasWrap.classList.toggle("is-pointer-locked", ui.effectivePointerLocked);
  }
  if (btnExpandGpuCanvas) {
    btnExpandGpuCanvas.textContent = ui.expandButton.label;
    btnExpandGpuCanvas.classList.toggle("is-active", ui.expandButton.active);
    btnExpandGpuCanvas.setAttribute("aria-pressed", String(ui.expandButton.ariaPressed));
    btnExpandGpuCanvas.title = ui.expandButton.title;
    btnExpandGpuCanvas.setAttribute("aria-label", ui.expandButton.ariaLabel);
  }
  if (btnLockMouseGpuCanvas) {
    btnLockMouseGpuCanvas.hidden = ui.pointerLockButton.hidden;
    btnLockMouseGpuCanvas.textContent = ui.pointerLockButton.label;
    btnLockMouseGpuCanvas.classList.toggle("is-active", ui.pointerLockButton.active);
    btnLockMouseGpuCanvas.setAttribute("aria-pressed", String(ui.pointerLockButton.ariaPressed));
    btnLockMouseGpuCanvas.title = ui.pointerLockButton.title;
    btnLockMouseGpuCanvas.setAttribute("aria-label", ui.pointerLockButton.ariaLabel);
  }
  if (btnWin11LockMouse) {
    btnWin11LockMouse.hidden = ui.pointerLockButton.hidden;
    btnWin11LockMouse.textContent = ui.pointerLockButton.label;
    btnWin11LockMouse.classList.toggle("is-active", ui.pointerLockButton.active);
    btnWin11LockMouse.setAttribute("aria-pressed", String(ui.pointerLockButton.ariaPressed));
    btnWin11LockMouse.title = ui.pointerLockButton.title;
    btnWin11LockMouse.setAttribute("aria-label", ui.pointerLockButton.ariaLabel);
  }
  if (btnFullscreenGpuCanvas) {
    btnFullscreenGpuCanvas.hidden = ui.fullscreenButton.hidden;
    btnFullscreenGpuCanvas.textContent = ui.fullscreenButton.label;
    btnFullscreenGpuCanvas.classList.toggle("is-active", ui.fullscreenButton.active);
    btnFullscreenGpuCanvas.setAttribute("aria-pressed", String(ui.fullscreenButton.ariaPressed));
    btnFullscreenGpuCanvas.title = ui.fullscreenButton.title;
    btnFullscreenGpuCanvas.setAttribute("aria-label", ui.fullscreenButton.ariaLabel);
  }
  if (btnWin11Fullscreen) {
    btnWin11Fullscreen.hidden = ui.fullscreenButton.hidden;
    btnWin11Fullscreen.textContent = ui.fullscreenButton.label;
    btnWin11Fullscreen.classList.toggle("is-active", ui.fullscreenButton.active);
    btnWin11Fullscreen.setAttribute("aria-pressed", String(ui.fullscreenButton.ariaPressed));
    btnWin11Fullscreen.title = ui.fullscreenButton.title;
    btnWin11Fullscreen.setAttribute("aria-label", ui.fullscreenButton.ariaLabel);
  }
  return ui;
}

function layoutGpuCanvasElement() {
  if (!elGpuCanvasWrap || !gpuCanvasVisible) return null;
  const canvasEl = elGpuCanvasWrap.querySelector("canvas");
  if (!canvasEl) return null;

  const fbW = Number(gpuCanvasState.width) || Number(canvasEl.width) || 0;
  const fbH = Number(gpuCanvasState.height) || Number(canvasEl.height) || 0;
  if (fbW <= 0 || fbH <= 0) {
    canvasEl.style.width = "";
    canvasEl.style.height = "";
    lastFittedGpuCanvas = { width: 0, height: 0, scale: 0 };
    return null;
  }

  const scale = isVirtioInputActive()
    ? 1
    : Math.max(1, (Number(gpuCanvasState.scaleMilli) || 1000) / 1000);
  const contentWidth = fbW / scale;
  const contentHeight = fbH / scale;

  const wrapStyle =
    typeof window.getComputedStyle === "function"
      ? window.getComputedStyle(elGpuCanvasWrap)
      : null;
  const padX = wrapStyle
    ? (parseFloat(wrapStyle.paddingLeft) || 0) + (parseFloat(wrapStyle.paddingRight) || 0)
    : 0;
  const padY = wrapStyle
    ? (parseFloat(wrapStyle.paddingTop) || 0) + (parseFloat(wrapStyle.paddingBottom) || 0)
    : 0;
  const canvasStyle =
    typeof window.getComputedStyle === "function"
      ? window.getComputedStyle(canvasEl)
      : null;
  const borderX = canvasStyle
    ? (parseFloat(canvasStyle.borderLeftWidth) || 0) +
      (parseFloat(canvasStyle.borderRightWidth) || 0)
    : 0;
  const borderY = canvasStyle
    ? (parseFloat(canvasStyle.borderTopWidth) || 0) +
      (parseFloat(canvasStyle.borderBottomWidth) || 0)
    : 0;

  const containerWidth = Math.max(0, elGpuCanvasWrap.clientWidth - padX - borderX);
  const containerHeight = Math.max(0, elGpuCanvasWrap.clientHeight - padY - borderY);
  const allowUpscale = Boolean(isVirtioInputActive() || gpuCanvasExpanded || gpuCanvasFullscreen);
  const fitted = computeFittedCanvasSize({
    containerWidth,
    containerHeight,
    contentWidth,
    contentHeight,
    allowUpscale,
  });
  if (fitted.width > 0 && fitted.height > 0) {
    canvasEl.style.width = `${fitted.width}px`;
    canvasEl.style.height = `${fitted.height}px`;
    lastFittedGpuCanvas = fitted;
  }
  return fitted;
}

function getGpuCanvasLayoutSummary() {
  const canvasEl = elGpuCanvasWrap?.querySelector("canvas") || null;
  const rect = canvasEl ? canvasEl.getBoundingClientRect() : null;
  return {
    visible: gpuCanvasVisible,
    expanded: gpuCanvasExpanded,
    fullscreen: gpuCanvasFullscreen,
    framebufferWidth: gpuCanvasState.width,
    framebufferHeight: gpuCanvasState.height,
    fittedWidth: lastFittedGpuCanvas.width,
    fittedHeight: lastFittedGpuCanvas.height,
    scale: lastFittedGpuCanvas.scale,
    clientWidth: canvasEl ? canvasEl.clientWidth : 0,
    clientHeight: canvasEl ? canvasEl.clientHeight : 0,
    rect: rect
      ? {
          left: rect.left,
          top: rect.top,
          width: rect.width,
          height: rect.height,
        }
      : null,
  };
}

function setGpuCanvasExpanded(expanded) {
  gpuCanvasExpanded = Boolean(expanded);
  renderGpuDisplayControls();
  layoutGpuCanvasElement();
  requestAnimationFrame(() => {
    layoutGpuCanvasElement();
    if (!gpuCanvasExpanded) {
      refitAllTerminals();
    }
    if (gpuCanvasVisible && !isVirtioInputActive()) {
      syncGpuCanvasGeometryToWorker(false);
    }
  });
}

function syncGpuFullscreenState() {
  const wasFullscreen = gpuCanvasFullscreen;
  gpuCanvasFullscreen = Boolean(
    elPaneGpuCanvas && getActiveFullscreenElement() === elPaneGpuCanvas,
  );
  if (wasFullscreen && !gpuCanvasFullscreen) {
    fullscreenAutoLockArmed = false;
    exitGpuPointerLockIfActive();
  } else if (
    !wasFullscreen &&
    gpuCanvasFullscreen &&
    fullscreenAutoLockArmed &&
    isVirtioInputActive() &&
    !isGpuPointerLocked()
  ) {
    requestGpuPointerLock();
  }
  renderGpuDisplayControls();
  layoutGpuCanvasElement();
  requestAnimationFrame(() => {
    layoutGpuCanvasElement();
    if (!gpuCanvasFullscreen) {
      refitAllTerminals();
    }
    if (gpuCanvasVisible && !isVirtioInputActive()) {
      syncGpuCanvasGeometryToWorker(false);
    }
  });
}

function toggleGpuCanvasFullscreen() {
  if (!elPaneGpuCanvas || !isGpuFullscreenSupported()) return;
  if (getActiveFullscreenElement() === elPaneGpuCanvas) {
    exitGpuFullscreenIfActive();
    return;
  }
  if (isVirtioInputActive()) {
    fullscreenAutoLockArmed = true;
  }
  try {
    const reqFn = elPaneGpuCanvas.requestFullscreen || elPaneGpuCanvas.webkitRequestFullscreen;
    if (typeof reqFn === "function") {
      const p = reqFn.call(elPaneGpuCanvas);
      if (p && typeof p.catch === "function") {
        p.catch(() => {
          fullscreenAutoLockArmed = false;
        });
      }
    }
  } catch {
    fullscreenAutoLockArmed = false;
  }
}

function setGpuCanvasVisible(visible, { userAction = false } = {}) {
  const next = Boolean(visible);
  if (userAction) {
    gpuCanvasUserHidden = !next;
    if (!next) {
      gpuCanvasExpanded = false;
    }
  }
  if (!next) {
    exitGpuFullscreenIfActive();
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
  renderGpuDisplayControls();
  if (next) {
    layoutGpuCanvasElement();
  }
  requestAnimationFrame(() => {
    refitAllTerminals();
    if (next) {
      layoutGpuCanvasElement();
      if (!isVirtioInputActive()) {
        syncGpuCanvasGeometryToWorker(false);
      }
    }
  });
}

function syncGpuCanvasAfterRestore(res) {
  latestStats.gpuFrameCount = 0;
  latestStats.gpuFps = 0;
  latestStats.gpuDrawCalls = 0;
  latestStats.gpuFrameDrawCalls = 0;
  latestStats.gpuComputeDispatches = 0;

  const hasGpuSurfaces = Boolean(res && res.hasGpuSurfaces);
  if (hasGpuSurfaces) {
    const w = Number(res.gpuRestoreSummary?.lastPresentedWidth || gpuCanvasState.width || 0);
    const h = Number(res.gpuRestoreSummary?.lastPresentedHeight || gpuCanvasState.height || 0);
    gpuCanvasState = {
      ...gpuCanvasState,
      hasFrames: true,
      width: w,
      height: h,
      fps: 0,
      frameCount: 0,
      drawCalls: 0,
      frameDrawCalls: 0,
    };
    if (elGpuCanvasFps) elGpuCanvasFps.textContent = "-- fps";
    if (elGpuCanvasRes && w > 0 && h > 0) {
      elGpuCanvasRes.textContent = `${w}x${h}`;
    }
    if (!gpuCanvasUserHidden && !gpuCanvasVisible) {
      setGpuCanvasVisible(true);
    }
  } else {
    gpuCanvasState = {
      hasFrames: false,
      width: 0,
      height: 0,
      fps: 0,
      frameCount: 0,
      drawCalls: 0,
      frameDrawCalls: 0,
    };
    if (elGpuCanvasFps) elGpuCanvasFps.textContent = "-- fps";
    if (elGpuCanvasRes) elGpuCanvasRes.textContent = "0x0";
    if (gpuCanvasVisible) {
      setGpuCanvasVisible(false);
    } else if (btnShowGpuCanvas) {
      btnShowGpuCanvas.hidden = true;
    }
  }
  return hasGpuSurfaces;
}

function resetGpuCanvasUi() {
  gpuCanvasUserHidden = false;
  lastFittedGpuCanvas = { width: 0, height: 0, scale: 0 };
  exitGpuFullscreenIfActive();
  hasMetal3dDemo = false;
  if (metal3dInteractive) {
    metalInputWriter.releaseAllOnFocusOut(true);
  }
  metalSurfaceVmGen = -1;
  metalSurfaceGen = -1;
  setMetal3dInteractive(false);
  lastSentGpuGeom = { width: 0, height: 0, scaleMilli: 0 };
  gpuCanvasState = {
    hasFrames: false,
    width: 0,
    height: 0,
    scaleMilli: Math.max(1000, Math.round((window.devicePixelRatio || 1) * 1000)),
    fps: 0,
    frameCount: 0,
    drawCalls: 0,
    frameDrawCalls: 0,
  };
  if (elGpuCanvasFps) elGpuCanvasFps.textContent = "-- fps";
  updateGpuResBadge(0, 0, 1000);
  setGpuCanvasVisible(false);
  updateMetal3dChipVisibility();
  renderTelemetryStrip();
}

function attachFreshOffscreenCanvas(targetWorker) {
  if (!elGpuCanvasWrap || !targetWorker) return;
  const geom = computeGpuCanvasGeometry();
  const fresh = document.createElement("canvas");
  fresh.id = "gpu-canvas";
  fresh.className = "gpu-canvas";
  fresh.width = geom.width;
  fresh.height = geom.height;
  fresh.setAttribute("aria-label", isWin11ProfileActive() ? "Windows 11 ARM64 display" : "Live WebGPU 3D output");
  const prevCanvas = elGpuCanvasWrap.querySelector("canvas");
  if (prevCanvas) {
    prevCanvas.replaceWith(fresh);
  } else {
    elGpuCanvasWrap.prepend(fresh);
  }
  layoutGpuCanvasElement();
  if (typeof fresh.transferControlToOffscreen !== "function") {
    return;
  }
  try {
    const offscreen = fresh.transferControlToOffscreen();
    lastSentGpuGeom = {
      width: geom.width,
      height: geom.height,
      scaleMilli: geom.scaleMilli,
    };
    const hasCoalesced =
      typeof PointerEvent !== "undefined" &&
      typeof PointerEvent.prototype.getCoalescedEvents === "function";
    metalInputWriter.setCaps(
      hasCoalesced ? KMTL_INPUT_TIER.WEB_COALESCED : KMTL_INPUT_TIER.FRAME_SYNC,
      0,
      KMTL_INPUT_CAP.REL_PTR | KMTL_INPUT_CAP.ABS_PTR | KMTL_INPUT_CAP.SCROLL,
    );
    targetWorker.postMessage(
      {
        type: "attach-canvas",
        canvas: offscreen,
        inputSab: metalInputSab,
        width: geom.width,
        height: geom.height,
        scaleMilli: geom.scaleMilli,
      },
      [offscreen],
    );
  } catch {
    // Non-fatal fallback if OffscreenCanvas transfer is unavailable.
  }
}

function handleGpuFramePresented(msg) {
  const width = Number(msg.width || 0);
  const height = Number(msg.height || 0);
  const scaleMilli = Number(
    msg.scaleMilli || Math.max(1000, Math.round((window.devicePixelRatio || 1) * 1000)),
  );
  const fps = Number(msg.fps || 0);
  const frameCount = Number(msg.frameCount || gpuCanvasState.frameCount + 1);
  const drawCalls = Number(msg.drawCalls || gpuCanvasState.drawCalls || 0);
  const frameDrawCalls = Number(msg.frameDrawCalls || 0);
  const prevWidth = gpuCanvasState.width;
  const prevHeight = gpuCanvasState.height;
  const prevHasFrames = gpuCanvasState.hasFrames;
  gpuCanvasState = {
    hasFrames: true,
    width,
    height,
    scaleMilli,
    fps,
    frameCount,
    drawCalls,
    frameDrawCalls,
  };
  latestStats.gpuFps = fps;
  latestStats.gpuFrameCount = frameCount;
  latestStats.gpuDrawCalls = drawCalls;
  latestStats.gpuFrameDrawCalls = frameDrawCalls;
  if (elGpuCanvasFps) {
    elGpuCanvasFps.textContent = `${Math.max(1, Math.round(fps))} fps`;
  }
  if (isWin11ProfileActive()) {
    hideWin11BootOverlay();
  }
  updateGpuResBadge(width, height, scaleMilli);
  if (!gpuCanvasUserHidden && !gpuCanvasVisible) {
    setGpuCanvasVisible(true);
  } else {
    if (!prevHasFrames) {
      renderGpuDisplayControls();
    }
    if (btnShowGpuCanvas) {
      btnShowGpuCanvas.hidden = gpuCanvasVisible;
    }
    if (
      gpuCanvasVisible &&
      (width !== prevWidth ||
        height !== prevHeight ||
        lastFittedGpuCanvas.width <= 0 ||
        lastFittedGpuCanvas.height <= 0)
    ) {
      layoutGpuCanvasElement();
    }
  }
  updateMetal3dChipVisibility();
  noteActiveBranchLiveActivity({ gpuFrame: true });
  renderTelemetryStrip();
  renderWin11TopbarStats();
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
        ? "MLX -> WGSL ready"
        : "Metal -> WGSL ready";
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

function resolveWin11FirmwareBaseUrl() {
  const envFw = import.meta.env.VITE_UEFI_FIRMWARE_BASE;
  if (typeof envFw === "string" && envFw.trim().length > 0) {
    return envFw.trim().endsWith("/") ? envFw.trim() : `${envFw.trim()}/`;
  }
  if (isLoopbackHost(window.location.hostname)) {
    return new URL("/uefi-local/edk2/usr/share/AAVMF/", window.location.href).href;
  }
  return `${PROD_ASSETS_ORIGIN}/uefi/`;
}

function resolveWin11DefaultWispUrl() {
  const explicit = resolveWispUrl();
  if (explicit === "off") return null;
  if (explicit) return explicit;
  if (isLoopbackHost(window.location.hostname)) {
    return "ws://127.0.0.1:8787/";
  }
  return PROD_WISP_URL;
}

function showWin11BootOverlay(label, sub, pct = 0) {
  if (!elWin11BootOverlay) return;
  if (elWin11BootError) {
    elWin11BootError.hidden = true;
    elWin11BootError.textContent = "";
  }
  if (elWin11BootLabel) elWin11BootLabel.textContent = label || "Starting Windows 11 ARM64...";
  if (elWin11BootSub) elWin11BootSub.textContent = sub || "Preparing ARM64 UEFI runtime";
  if (elWin11BootMeta) elWin11BootMeta.textContent = "";
  setWin11BootProgress(pct);
  elWin11BootOverlay.classList.remove("is-hidden");
}

function setWin11BootProgress(pct, label = null, meta = null) {
  const clamped = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
  if (elWin11BootFill) elWin11BootFill.style.width = `${clamped}%`;
  if (elWin11BootPct) elWin11BootPct.textContent = `${clamped}%`;
  if (elWin11BootTrack) elWin11BootTrack.setAttribute("aria-valuenow", String(clamped));
  if (label !== null && elWin11BootLabel) elWin11BootLabel.textContent = label;
  if (meta !== null && elWin11BootMeta) elWin11BootMeta.textContent = meta;
}

function showWin11BootError(message) {
  if (!elWin11BootOverlay) return;
  if (elWin11BootLabel) elWin11BootLabel.textContent = "Failed to start Windows 11 ARM64";
  if (elWin11BootSub) elWin11BootSub.textContent = "Open Setup to check image or firmware settings";
  if (elWin11BootError) {
    elWin11BootError.textContent = String(message || "Unknown error");
    elWin11BootError.hidden = false;
  }
  elWin11BootOverlay.classList.remove("is-hidden");
}

function hideWin11BootOverlay() {
  if (elWin11BootOverlay) {
    elWin11BootOverlay.classList.add("is-hidden");
  }
}

function renderWin11TopbarStats() {
  if (!isWin11ProfileActive()) return;
  const preset = normalizeWin11Resolution(
    win11LastBootRequest?.resolutionId || win11Config.resolutionId,
  );
  const w = gpuCanvasState.width > 0 ? gpuCanvasState.width : preset.width;
  const h = gpuCanvasState.height > 0 ? gpuCanvasState.height : preset.height;
  const formatted = formatWin11TopbarStats({
    cpus: latestStats.numVcpus || win11LastBootRequest?.cpus || win11Config.cpus,
    ramMib: latestStats.ramMib || win11LastBootRequest?.ramMib || win11Config.ramGb * 1024,
    mips: latestStats.mips,
    peakMips: Math.max(latestStats.maxMips || 0, mipsHud?.peakTotalMips || 0),
    sabAvailable,
    width: w,
    height: h,
    fps: gpuCanvasState.fps || latestStats.gpuFps || 0,
    hasFrames: gpuCanvasState.hasFrames,
  });
  if (elWin11StatSys && elWin11StatSys.textContent !== formatted.sysText) {
    elWin11StatSys.textContent = formatted.sysText;
  }
  if (elWin11StatDisp && elWin11StatDisp.textContent !== formatted.dispText) {
    elWin11StatDisp.textContent = formatted.dispText;
  }
}

function renderWin11SetupUi() {
  const ramGb = clampWin11RamGb(win11Config.ramGb);
  win11Config.ramGb = ramGb;
  for (const btn of win11RamPresetBtns) {
    const val = Number(btn.dataset.win11Ram || 0);
    const active = val === ramGb;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  }
  if (elWin11RamInput && Number(elWin11RamInput.value) !== ramGb) {
    elWin11RamInput.value = String(ramGb);
  }
  const ramWarn = getWin11RamWarning(ramGb);
  if (elWin11RamWarning) {
    elWin11RamWarning.textContent = ramWarn;
    elWin11RamWarning.hidden = !ramWarn;
  }

  const cpus = normalizeWin11Vcpus(win11Config.cpus, hostCoreCount);
  win11Config.cpus = cpus;
  for (const btn of win11CpuPresetBtns) {
    const val = Number(btn.dataset.win11Cpus || 0);
    const active = val === cpus;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  }
  if (elWin11CpuHint) {
    elWin11CpuHint.textContent = `${Math.min(8, hostCoreCount)} of ${hostCoreCount} host cores`;
  }

  const resPreset = normalizeWin11Resolution(win11Config.resolutionId);
  win11Config.resolutionId = resPreset.id;
  for (const btn of win11ResPresetBtns) {
    const active = btn.dataset.win11Res === resPreset.id;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  }

  const defaultWisp = resolveWin11DefaultWispUrl();
  if (elWin11NetToggle) {
    elWin11NetToggle.checked = Boolean(win11Config.netEnabled);
  }
  if (elWin11WispUrl) {
    elWin11WispUrl.disabled = !win11Config.netEnabled;
    elWin11WispUrl.placeholder = defaultWisp
      ? `Default: ${defaultWisp}`
      : "wss://wisp.play.kido.sh/";
  }
  if (elWin11NetHint) {
    elWin11NetHint.textContent = win11Config.netEnabled
      ? defaultWisp || win11Config.customWispUrl
        ? "VirtIO-Net via Wisp"
        : "Enter Wisp relay URL"
      : "Offline";
  }

  if (elWin11DropPrimary && elWin11PrimaryEmpty && elWin11PrimarySelected) {
    const hasPrimary = Boolean(win11Config.primaryFile && win11Config.primaryMeta);
    elWin11DropPrimary.classList.toggle("has-file", hasPrimary);
    elWin11PrimaryEmpty.hidden = hasPrimary;
    elWin11PrimarySelected.hidden = !hasPrimary;
    if (hasPrimary) {
      if (elWin11PrimaryName) elWin11PrimaryName.textContent = win11Config.primaryMeta.name;
      if (elWin11PrimaryInfo) elWin11PrimaryInfo.textContent = win11Config.primaryMeta.summary;
    }
  }

  if (elWin11DropVirtio && elWin11VirtioEmpty && elWin11VirtioSelected) {
    const hasVirtio = Boolean(win11Config.virtioFile && win11Config.virtioMeta);
    elWin11DropVirtio.classList.toggle("has-file", hasVirtio);
    elWin11VirtioEmpty.hidden = hasVirtio;
    elWin11VirtioSelected.hidden = !hasVirtio;
    if (hasVirtio) {
      if (elWin11VirtioName) elWin11VirtioName.textContent = win11Config.virtioMeta.name;
      if (elWin11VirtioInfo) elWin11VirtioInfo.textContent = win11Config.virtioMeta.summary;
    }
  }

  const savedDisk = win11Config.opfsDisks[0] || null;
  if (elWin11OpfsBanner) {
    elWin11OpfsBanner.hidden = !savedDisk;
    if (savedDisk && elWin11OpfsDetail) {
      elWin11OpfsDetail.textContent = `${savedDisk.fileName} (${formatBytesHuman(savedDisk.sizeBytes)})`;
    }
  }

  if (elWin11SetupError) {
    elWin11SetupError.textContent = win11Config.error || "";
    elWin11SetupError.hidden = !win11Config.error;
  }

  if (btnWin11Boot) {
    const canBoot = Boolean(wasm64Supported && win11Config.primaryFile && win11Config.primaryMeta);
    btnWin11Boot.disabled = !canBoot;
    btnWin11Boot.title = !wasm64Supported
      ? "Wasm64 shared Memory64 and SharedArrayBuffer are required for Windows 11"
      : canBoot
        ? "Boot selected local Windows 11 ARM64 image"
        : "Drop or select a Windows 11 ARM64 .iso or .img file first";
  }
  if (btnWin11Resume) {
    btnWin11Resume.disabled = !wasm64Supported || !savedDisk;
  }
}

async function refreshWin11OpfsDisks() {
  const all = await listOpfsSyncDisks();
  win11Config.opfsDisks = all.filter((d) => !d.fileName.toLowerCase().includes("iso"));
  renderWin11SetupUi();
}

function syncWin11ModeUi() {
  const isWin11 = isWin11ProfileActive();
  const isRunning = isWin11 && win11ViewState === "running";
  const isSetup = isWin11 && win11ViewState === "setup";

  if (elApp) {
    elApp.classList.toggle("is-win11-mode", isWin11);
    elApp.classList.toggle("is-win11-running", isRunning);
    elApp.classList.toggle("is-win11-console-open", isRunning && win11ConsoleOpen);
  }
  if (elWin11TopbarRight) {
    elWin11TopbarRight.hidden = !isWin11;
  }
  if (elWin11SetupView) {
    elWin11SetupView.hidden = !isSetup;
  }
  if (elWin11RunningTelemetry) {
    elWin11RunningTelemetry.hidden = !isRunning;
  }
  if (elWin11RunningActions) {
    elWin11RunningActions.hidden = !isRunning;
  }
  if (elWin11SetupEnvPill) {
    elWin11SetupEnvPill.hidden = !isSetup;
    const ready = Boolean(wasm64Supported && sabAvailable);
    elWin11SetupEnvPill.classList.toggle("is-ok", ready);
    elWin11SetupEnvPill.textContent = ready
      ? "Wasm64 Ready | SAB ON"
      : sabAvailable
        ? "Wasm32 Only | SAB ON"
        : "SAB OFF";
  }
  if (btnWin11Back) {
    btnWin11Back.hidden = !(isSetup && win11VmStarted && worker);
  }
  if (btnWin11Console) {
    btnWin11Console.classList.toggle("is-active", win11ConsoleOpen);
    btnWin11Console.setAttribute("aria-pressed", String(win11ConsoleOpen));
  }
  if (isSetup) {
    exitGpuFullscreenIfActive();
    if (elPaneGpuCanvas) elPaneGpuCanvas.hidden = true;
    document.title = "kido play: Windows 11 ARM64";
    renderWin11SetupUi();
  } else if (isRunning) {
    if (elPaneGpuCanvas) {
      elPaneGpuCanvas.hidden = false;
      elPaneGpuCanvas.style.flex = "";
    }
    gpuCanvasVisible = true;
    renderGpuDisplayControls();
    renderWin11TopbarStats();
    requestAnimationFrame(() => {
      layoutGpuCanvasElement();
      if (win11ConsoleOpen) {
        refitAllTerminals();
      }
    });
  }
}

function setWin11ConsoleOpen(open) {
  win11ConsoleOpen = Boolean(open);
  syncWin11ModeUi();
  requestAnimationFrame(() => {
    layoutGpuCanvasElement();
    if (win11ConsoleOpen) {
      refitAllTerminals();
    }
  });
}

function openWin11SetupView() {
  win11ViewState = "setup";
  win11Config.error = "";
  syncWin11ModeUi();
  void refreshWin11OpfsDisks();
}

function applyProfileUi(profile, { updateUrl = false } = {}) {
  activeProfile = normalizePlaygroundProfile(profile);
  const isEmlx = activeProfile === PLAYGROUND_PROFILE.EMLX;
  const isWin11 = activeProfile === PLAYGROUND_PROFILE.WIN11;

  if (elSelectProfile && elSelectProfile.value !== activeProfile) {
    elSelectProfile.value = activeProfile;
  }
  if (elCmdChipsMinimal) elCmdChipsMinimal.hidden = isEmlx || isWin11;
  if (elCmdChipsEmlx) elCmdChipsEmlx.hidden = !isEmlx;
  if (elCmdbarLabel) elCmdbarLabel.textContent = isEmlx ? "Demos" : "Try";
  if (!isWin11) {
    document.title = "kido play: Real arm64 Darwin and Apple Metal in your browser";
    const quickBarEl = document.querySelector(".cmdbar");
    if (quickBarEl) quickBarEl.hidden = false;
  }
  syncWin11ModeUi();
  renderWgslFeed();
  updateMetal3dChipVisibility();

  if (updateUrl && typeof window.history?.replaceState === "function") {
    const url = new URL(window.location.href);
    if (isWin11) {
      url.searchParams.set("profile", PLAYGROUND_PROFILE.WIN11);
      url.searchParams.delete("mode");
    } else {
      if (url.pathname === "/win11" || url.pathname === "/win11/") {
        url.pathname = "/";
      }
      url.searchParams.delete("profile");
      url.searchParams.delete("uefi");
      url.searchParams.delete("uefi_manifest");
      if (isEmlx) {
        url.searchParams.set("mode", PLAYGROUND_PROFILE.EMLX);
      } else {
        url.searchParams.delete("mode");
      }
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

function resolveSmp64WasmUrl() {
  return new URL("./kido_wasm_entry_smp64.wasm", window.location.href).href;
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

function getPrecompiledSmp64WasmModule() {
  if (!sabAvailable || !wasm64Supported || !enableWasm64) return Promise.resolve(null);
  if (!smp64WasmModulePromise) {
    const smp64Url = resolveSmp64WasmUrl();
    smp64WasmModulePromise = (async () => {
      try {
        const res = await fetch(smp64Url);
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
  return smp64WasmModulePromise;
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

function syncTermColsBadge() {
  if (!btnTermCols) return;
  const scaled = Boolean(term && term.renderScale < 0.999);
  btnTermCols.hidden = !scaled;
  if (scaled) {
    btnTermCols.textContent = `${term.cols}c`;
  }
}

function fitTerminalInstance(termInst) {
  if (!termInst || typeof termInst.fit !== "function") {
    return;
  }
  termInst.fit();
  if (termInst === term) {
    syncTermColsBadge();
  }
}

function refitAllTerminals() {
  const targetFont = activeTermFontSize();
  if (term && term.options.fontSize !== targetFont) {
    term.setFontSize(targetFont);
  }
  fitTerminalInstance(term);
  if (forkOpen) {
    if (forkTerm && forkTerm.options.fontSize !== targetFont) {
      forkTerm.setFontSize(targetFont);
    }
    fitTerminalInstance(forkTerm);
  }
}

function resolveGhosttyWasmUrl() {
  return new URL("./ghostty-vt.wasm", window.location.href).href;
}

async function initGhosttyRuntime() {
  if (ghosttyWasmModule) return;
  const url = resolveGhosttyWasmUrl();
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch libghostty-vt Wasm (${res.status} ${res.statusText})`);
  }
  if (typeof WebAssembly.compileStreaming === "function") {
    try {
      ghosttyWasmModule = await WebAssembly.compileStreaming(res.clone());
      return;
    } catch {
      // Fall through to ArrayBuffer compile.
    }
  }
  const buf = await res.arrayBuffer();
  ghosttyWasmModule = await WebAssembly.compile(buf);
}

function activeTermFontSize() {
  if (
    typeof window !== "undefined" &&
    (window.innerWidth <= 768 || window.innerHeight <= 520)
  ) {
    return TERM_FONT_SIZE_MOBILE;
  }
  return forkOpen ? TERM_FONT_SIZE_SPLIT : TERM_FONT_SIZE;
}

function measureTerminalGrid(hostEl, fontSize = activeTermFontSize()) {
  if (!hostEl) return { cols: 80, rows: 24 };
  const probe = document.createElement("canvas").getContext("2d");
  if (!probe) return { cols: 80, rows: 24 };
  probe.font = `${fontSize}px ${TERM_FONT_FAMILY}`;
  const m = probe.measureText("M");
  const cellW = Math.max(4, Math.ceil(m.width));
  const fontAscent =
    typeof m.fontBoundingBoxAscent === "number" && m.fontBoundingBoxAscent > 0
      ? m.fontBoundingBoxAscent
      : Math.max(m.actualBoundingBoxAscent || 0, fontSize * 0.85);
  const fontDescent =
    typeof m.fontBoundingBoxDescent === "number" && m.fontBoundingBoxDescent > 0
      ? m.fontBoundingBoxDescent
      : fontSize * 0.25;
  const cellH = Math.max(8, Math.ceil(fontAscent + fontDescent) + 2);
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
  if (!ghosttyWasmModule) {
    throw new Error("libghostty-vt Wasm module not initialized");
  }
  const fontSize = activeTermFontSize();
  const { cols, rows } = measureTerminalGrid(hostEl, fontSize);
  return new GhosttyTerminal(ghosttyWasmModule, {
    cols,
    rows,
    cursorBlink: true,
    cursorStyle: "block",
    blinkMs: TERM_BLINK_MS,
    fontSize,
    fontFamily: TERM_FONT_FAMILY,
    scrollback: 5000,
    theme: KIDO_THEME,
  });
}

function captureTerminalState(termInst, fallbackRing) {
  const vtSnapshot =
    termInst && typeof termInst.captureVtSnapshot === "function"
      ? termInst.captureVtSnapshot()
      : null;
  const screenText =
    (termInst && typeof termInst.serializeScreen === "function" ? termInst.serializeScreen() : "") ||
    (fallbackRing ? fallbackRing.toString() : "");
  return { vtSnapshot, screenText };
}

function restoreTerminalState(termInst, { vtSnapshot, screenText, transcript, fallbackPrompt }) {
  if (!termInst) return "";
  if (vtSnapshot instanceof Uint8Array && vtSnapshot.byteLength > 0) {
    if (termInst.restoreVtSnapshot(vtSnapshot)) {
      return screenText || transcript || fallbackPrompt || "";
    }
  }
  const replayText =
    screenText && screenText.length > 0
      ? screenText
      : transcript && transcript.length > 0
        ? transcript
        : fallbackPrompt || "";
  if (replayText) {
    termInst.write(replayText);
  }
  return replayText;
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
  fitTerminalInstance(term);

  resizeObserver = new ResizeObserver(() => {
    if (resizeTimer) clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      resizeTimer = null;
      fitTerminalInstance(term);
    }, 40);
  });
  resizeObserver.observe(elTerminal);

  term.onData((data) => {
    if (vmOpInFlight?.op === "demo-divergent") return;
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
  fitTerminalInstance(forkTerm);

  forkResizeObserver = new ResizeObserver(() => {
    if (forkResizeTimer) clearTimeout(forkResizeTimer);
    forkResizeTimer = setTimeout(() => {
      forkResizeTimer = null;
      fitTerminalInstance(forkTerm);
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
  if (isCoarsePointer()) return;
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

  if (btnMobileFork) {
    btnMobileFork.disabled = ui.fork.disabled;
    btnMobileFork.title = ui.fork.title;
  }
  if (menuSaveWs) menuSaveWs.disabled = ui.saveWorkspace.disabled;
  if (menuSnapshot) menuSnapshot.disabled = ui.snapshot.disabled;
  if (menuRestore) menuRestore.disabled = ui.restore.disabled;
  if (menuReset) menuReset.disabled = btnReset.disabled;

  btnDownloadSnap.hidden = ui.download.hidden;
  btnDownloadSnap.disabled = ui.download.disabled;
  btnDownloadSnap.title = ui.download.title;
  btnDownloadSnap.setAttribute("aria-label", ui.download.ariaLabel);

  if (snapNoticeTimer === null) {
    syncSavedSnapshotPill(ui);
  }

  setChipsEnabled(ui.chipsEnabled);
  syncForkTreeControls();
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
  if (isWin11ProfileActive()) {
    showWin11BootError(message);
  }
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
  if (primaryConsoleWaiters.size > 0 && str) {
    for (const waiter of Array.from(primaryConsoleWaiters)) {
      waiter.onChunk(str);
    }
  }
}

function appendForkTranscript(str) {
  forkTranscriptRing.append(str);
}

function noteActiveBranchLiveActivity(activity) {
  if (!vmReady) return;
  const active = forkTree.getActiveBranch();
  if (!active) return;
  if (forkTree.noteLiveActivity(active.id, activity)) {
    renderForkTree();
  }
}

function sendPrimaryInput(str) {
  if (!worker || !vmReady || !str) return;
  workspaceDirty = true;
  noteActiveBranchLiveActivity({ input: true });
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
  const nextFont = activeTermFontSize();
  if (refitPrimary && term && term.options.fontSize !== nextFont) {
    term.setFontSize(nextFont);
  }
  setFocusedVm(1, { focusTerminal: refitPrimary });
  if (refitPrimary) {
    requestAnimationFrame(() => {
      fitTerminalInstance(term);
      if (term && !isCoarsePointer()) term.focus();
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
    term.setFontSize(TERM_FONT_SIZE_SPLIT);
  }
  fitTerminalInstance(term);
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
    const { vtSnapshot, screenText } = captureTerminalState(term, primaryTranscriptRing);
    const res = await requestPrimaryWorker({
      type: "save-workspace",
      screenText,
      vtSnapshot,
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

    showPrimaryBadge(formatOpfsSavedBadge(workspaceBytes, res.totalMs));
    elStatCache.hidden = false;
    elStatCache.title = "Private Darwin workspace saved locally in OPFS";
    if (!auto) {
      showInlineSnapshotNotice(
        `Saved OPFS ${formatMs(res.totalMs)} (${formatMiB(workspaceBytes)})`,
        false,
      );
    }
    renderTelemetryStrip();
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
    const { vtSnapshot, screenText } = captureTerminalState(term, primaryTranscriptRing);
    worker.postMessage({
      type: "save-workspace",
      requestId: 0,
      screenText,
      vtSnapshot,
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
    const { vtSnapshot: snapVt, screenText: snapScreen } = captureTerminalState(
      targetVmId === 2 ? forkTerm : term,
      targetVmId === 2 ? forkTranscriptRing : primaryTranscriptRing,
    );
    savedSnapshot = {
      bytes: res.data instanceof Uint8Array ? res.data : new Uint8Array(res.data),
      captureMs: res.captureMs,
      bytesLen: res.snapshotBytes,
      createdAt,
      sourceVmId: targetVmId,
      filename,
      transcript: snapTranscript,
      screenText: snapScreen,
      vtSnapshot: snapVt,
    };
    if (targetVmId === 2) {
      forkStats.lastSnapshotMs = res.captureMs;
    } else {
      latestStats.lastSnapshotMs = res.captureMs;
    }
    renderSavedSnapshotPill();
    renderTelemetryStrip();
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

    const fallbackPrompt = sanitizeTerminalText(res.prompt || primaryBootInfo?.prompt || "# ");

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
      const restoredText = restoreTerminalState(forkTerm, {
        vtSnapshot: snapshotToRestore.vtSnapshot,
        screenText: snapshotToRestore.screenText,
        transcript: snapshotToRestore.transcript,
        fallbackPrompt,
      });
      if (restoredText) appendForkTranscript(restoredText);
      setFocusedVm(2);
    } else {
      vmReady = true;
      branchLiveResumed = true;
      decoder = new TextDecoder("utf-8", { fatal: false });
      latestStats.ready = true;
      latestStats.lastRestoreMs = res.restoreMs;
      latestStats.fetchedChunks = res.fetchedChunks || 0;
      latestStats.fetchedBytes = res.fetchedBytes || 0;
      latestStats.dirtyBlocks = res.dirtyBlocks || 0;
      if (typeof res.insnCount === "number" && Number.isFinite(res.insnCount)) {
        latestStats.insnCount = res.insnCount;
      }
      if (typeof res.wasmMemoryBytes === "number" && res.wasmMemoryBytes > 0) {
        latestStats.wasmMemoryBytes = res.wasmMemoryBytes;
      }
      syncGpuCanvasAfterRestore(res);

      showPrimaryBadge(`Restored ${formatMs(res.restoreMs)}`);

      recreatePrimaryTerminal();
      primaryTranscriptRing.clear();
      const restoredText = restoreTerminalState(term, {
        vtSnapshot: snapshotToRestore.vtSnapshot,
        screenText: snapshotToRestore.screenText,
        transcript: snapshotToRestore.transcript,
        fallbackPrompt,
      });
      if (restoredText) appendPrimaryTranscript(restoredText);
      forkTree.markDirty();
      renderForkTree();
      renderTelemetryStrip();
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
  let capturedVtSnapshot = null;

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
          renderTelemetryStrip();

          elForkLatency.textContent = `Forked in ${formatMs(totalForkMs)}`;
          elForkMeta.textContent = msg.ramMib ? `${msg.ramMib} MiB` : "";

          // Restore VM 1's exact binary libghostty-vt state up to the fork moment
          // so VM 2 opens with identical colors, cursor, modes, and scrollback.
          const fallbackPrompt = sanitizeTerminalText(msg.prompt || primaryBootInfo?.prompt || "# ");
          const restoredOutput = restoreTerminalState(forkTerm, {
            vtSnapshot: capturedVtSnapshot,
            screenText: capturedTranscript,
            transcript: "",
            fallbackPrompt,
          });
          if (restoredOutput) {
            appendForkTranscript(restoredOutput);
          }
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
  const precompiledSmp64Wasm =
    activeWasm64Mode && sabAvailable ? await getPrecompiledSmp64WasmModule() : null;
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
    smp64WasmUrl: resolveSmp64WasmUrl(),
    wispUrl: primaryBootInfo.wispUrl || "off",
    klMirrorBase: primaryBootInfo.klMirrorBase,
    wasmModule: precompiledWasm,
    smpWasmModule: precompiledSmpWasm,
    smp64WasmModule: precompiledSmp64Wasm,
    wasm64: activeWasm64Mode,
    cpus: forkCpus,
    enableJit: enableKiritoJit,
    kiritoFeatures: kiritoFeatureOverrides,
    forceSwBc: forceSwBcTextures,
  });

  let captured;
  try {
    captured = await requestPrimaryWorker({
      type: "capture-snapshot",
      purpose: "fork",
      compression: FORK_SNAPSHOT_COMPRESSION,
    });
    // Snapshot VM 1's binary libghostty-vt state right at the fork instant.
    const capturedTermState = captureTerminalState(term, primaryTranscriptRing);
    capturedVtSnapshot = capturedTermState.vtSnapshot;
    capturedTranscript = capturedTermState.screenText;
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

function setTelemetryCell(key, el, text, { muted = false, accent = false } = {}) {
  if (!el) return;
  if (telemetryDomCache[key] !== text) {
    telemetryDomCache[key] = text;
    el.textContent = text;
  }
  const mKey = `${key}_m`;
  if (telemetryDomCache[mKey] !== muted) {
    telemetryDomCache[mKey] = muted;
    el.classList.toggle("is-muted", muted);
  }
  const aKey = `${key}_a`;
  if (telemetryDomCache[aKey] !== accent) {
    telemetryDomCache[aKey] = accent;
    el.classList.toggle("is-accent", accent);
  }
}

function buildTelemetrySnapshot() {
  const activeBranch = forkTree.getActiveBranch();
  const lastFork =
    latestStats.lastBranchForkMs > 0
      ? latestStats.lastBranchForkMs
      : latestStats.lastForkMs > 0
        ? latestStats.lastForkMs
        : null;
  const lastRestore =
    latestStats.lastBranchSwitchMs > 0
      ? latestStats.lastBranchSwitchMs
      : latestStats.lastRestoreMs > 0
        ? latestStats.lastRestoreMs
        : null;
  const opfsTreeBytes = forkTree.getTotalOpfsBytes();
  return {
    ready: vmReady,
    profile: activeProfile,
    guestName: primaryBootInfo?.guestName || "Darwin arm64",
    guestArch: primaryBootInfo?.guestArch || "arm64",
    numVcpus: latestStats.numVcpus,
    onlineMask: latestStats.onlineMask,
    smpMode: latestStats.smpMode,
    hasMipsSample,
    mips: latestStats.mips,
    peakMips: Math.max(latestStats.maxMips || 0, mipsHud?.peakTotalMips || 0),
    idle: latestStats.idle,
    jitBlocks: latestStats.jitBlocks,
    ramMib: latestStats.ramMib,
    lastSnapshotMs: latestStats.lastSnapshotMs > 0 ? latestStats.lastSnapshotMs : null,
    lastForkMs: lastFork,
    lastRestoreMs: lastRestore,
    dirtyBlocks: latestStats.dirtyBlocks,
    opfsAvailable: workspaceAvailable && branchOpfsMode,
    opfsSnapshotBytes: opfsTreeBytes > 0 ? opfsTreeBytes : workspaceBytes,
    gpuAvailable: Boolean(metalInfo?.available),
    gpuTierCode: metalInfo?.tierCode || "OFF",
    gpuAdapterName: metalInfo?.adapterName || null,
    gpuFps: gpuCanvasState.fps || latestStats.gpuFps || 0,
    gpuDrawCalls: Math.max(gpuCanvasState.drawCalls || 0, latestStats.gpuDrawCalls || 0),
    gpuFrameCount: Math.max(gpuCanvasState.frameCount || 0, latestStats.gpuFrameCount || 0),
    gpuComputeDispatches: latestStats.gpuComputeDispatches || 0,
    wgslCompiledCount,
    sabAvailable,
    crossOriginIsolated: Boolean(window.crossOriginIsolated),
    branchCount: forkTree.size(),
    activeBranchName: activeBranch ? activeBranch.name : ROOT_BRANCH_ID,
  };
}

function renderTelemetryStrip() {
  const formatted = formatTelemetryStrip(buildTelemetrySnapshot());
  setTelemetryCell("vcpus", elTstripVcpus, formatted.vcpus, { muted: formatted.vcpus === "n/a" });
  setTelemetryCell("mips", elTstripMips, formatted.mips, {
    muted: formatted.mips === "n/a" || !formatted.mipsActive,
    accent: Boolean(formatted.mipsActive),
  });
  if (elTstripMipsDot) {
    elTstripMipsDot.classList.toggle("is-active", Boolean(formatted.mipsActive));
    elTstripMipsDot.classList.toggle("is-idle", !formatted.mipsActive);
  }
  setTelemetryCell("latency", elTstripLatency, formatted.latency, {
    muted: formatted.latency === "n/a",
  });
  setTelemetryCell("opfs", elTstripOpfs, formatted.opfsDelta, {
    muted: formatted.opfsDelta === "n/a",
  });
  setTelemetryCell("gpu", elTstripGpu, formatted.webgpu, {
    muted: formatted.webgpu === "n/a",
  });
  if (elTstripSab) {
    if (telemetryDomCache.sabText !== formatted.sab.text) {
      telemetryDomCache.sabText = formatted.sab.text;
      elTstripSab.textContent = formatted.sab.text;
    }
    if (telemetryDomCache.sabOk !== formatted.sab.ok) {
      telemetryDomCache.sabOk = formatted.sab.ok;
      elTstripSab.classList.toggle("is-ok", formatted.sab.ok);
      elTstripSab.classList.toggle("is-warn", !formatted.sab.ok);
    }
    if (telemetryDomCache.sabDetail !== formatted.sab.detail) {
      telemetryDomCache.sabDetail = formatted.sab.detail;
      elTstripSab.title = formatted.sab.detail;
    }
  }
}

async function copyTextToClipboard(text) {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to offscreen textarea copy fallback.
    }
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    ta.style.pointerEvents = "none";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return Boolean(ok);
  } catch {
    return false;
  }
}

async function handleCopyBenchmarkClick() {
  const md = formatBenchmarkMarkdown(buildTelemetrySnapshot());
  const ok = await copyTextToClipboard(md);
  if (btnCopyBench) {
    btnCopyBench.textContent = ok ? "Copied Markdown" : "Copy Failed";
    btnCopyBench.classList.toggle("is-copied", ok);
    if (benchCopyResetTimer !== null) {
      clearTimeout(benchCopyResetTimer);
    }
    benchCopyResetTimer = setTimeout(() => {
      benchCopyResetTimer = null;
      btnCopyBench.textContent = "Copy Benchmark Summary";
      btnCopyBench.classList.remove("is-copied");
    }, 1800);
  }
  return md;
}

function setForkTreeVisible(visible) {
  const next = Boolean(visible);
  forkTreeVisible = next;
  if (elForkTreePanel) {
    elForkTreePanel.hidden = !next;
  }
  if (elStage) {
    elStage.classList.toggle("has-fork-tree", next);
  }
  if (elApp) {
    elApp.classList.toggle("has-fork-tree", next);
  }
  if (btnToggleForkTree) {
    btnToggleForkTree.classList.toggle("is-active", next);
    btnToggleForkTree.setAttribute("aria-expanded", String(next));
  }
  if (next) {
    renderForkTree();
  }
  requestAnimationFrame(() => {
    refitAllTerminals();
  });
}

function setForkTreeStatus(message, tone = "neutral") {
  if (elTreeStatusText) {
    elTreeStatusText.textContent = message;
  }
  if (elTreeStatusBox) {
    elTreeStatusBox.classList.toggle("is-ok", tone === "ok");
    elTreeStatusBox.classList.toggle("is-error", tone === "error");
  }
}

function cancelPrimaryConsoleWaiters(reason = "VM rebooted") {
  for (const waiter of Array.from(primaryConsoleWaiters)) {
    waiter.cancel(reason);
  }
  primaryConsoleWaiters.clear();
}

function createPrimaryConsoleWaiter(predicate, timeoutMs, primaryGen) {
  const MAX_WAITER_CHARS = 262144;
  let captured = "";
  let settled = false;
  let timer = null;
  let resolveFn = null;
  let rejectFn = null;

  const finish = (fn, val) => {
    if (settled) return;
    settled = true;
    if (timer !== null) {
      clearTimeout(timer);
      timer = null;
    }
    primaryConsoleWaiters.delete(waiter);
    if (fn) fn(val);
  };

  const waiter = {
    onChunk(chunk) {
      if (primaryGen !== bootGeneration) {
        finish(rejectFn, new Error("VM rebooted"));
        return;
      }
      captured += chunk;
      if (captured.length > MAX_WAITER_CHARS) {
        captured = captured.slice(captured.length - MAX_WAITER_CHARS / 2);
      }
      if (predicate(captured)) {
        finish(resolveFn, captured);
      }
    },
    cancel(reason) {
      finish(rejectFn, new Error(reason));
    },
  };

  const promise = new Promise((resolve, reject) => {
    resolveFn = resolve;
    rejectFn = reject;
    timer = setTimeout(() => {
      finish(
        rejectFn,
        new Error("Timed out waiting for guest command output (ensure shell prompt is idle)"),
      );
    }, timeoutMs);
    primaryConsoleWaiters.add(waiter);
  });

  return {
    promise,
    cancel: (reason = "Cancelled") => waiter.cancel(reason),
  };
}

function getBranchRamTotalBytes() {
  let total = 0;
  for (const buf of branchRamSnapshots.values()) {
    total += buf.byteLength;
  }
  return total;
}

function freeBranchStorageKeys(keys) {
  if (!Array.isArray(keys) || keys.length === 0) return;
  const opfsKeys = [];
  for (const key of keys) {
    if (!key) continue;
    branchRamSnapshots.delete(key);
    opfsKeys.push(key);
  }
  if (opfsKeys.length > 0 && worker) {
    try {
      worker.postMessage({ type: "branch-delete", requestId: 0, storageKeys: opfsKeys });
    } catch {
      // Ignore cleanup errors if worker is terminating.
    }
  }
}

function syncForkTreeControls() {
  const busy = vmOpInFlight !== null;
  const ready = Boolean(vmReady && worker);
  const atBranchCap = forkTree.size() >= forkTree.maxBranches;

  if (btnTreeSnapshot) {
    btnTreeSnapshot.disabled = !ready || busy;
    btnTreeSnapshot.textContent =
      vmOpInFlight?.op === "branch-snapshot" ? "Saving..." : "Snapshot";
  }
  if (btnTreeFork) {
    btnTreeFork.disabled = !ready || busy || atBranchCap;
    btnTreeFork.textContent =
      vmOpInFlight?.op === "branch-fork" ? "Forking..." : "Fork Branch";
    btnTreeFork.title = atBranchCap
      ? `Branch limit reached (${forkTree.maxBranches}); delete a branch first`
      : "Snapshot live VM and fork a new child branch";
  }
  if (btnDemoDivergent) {
    btnDemoDivergent.disabled = !ready || busy || forkTree.size() + 2 > forkTree.maxBranches;
    btnDemoDivergent.textContent =
      vmOpInFlight?.op === "demo-divergent"
        ? "Running 2-Universe Demo..."
        : "Demo: Fork 2 Divergent Universes";
  }
  if (btnTreeVerify) {
    btnTreeVerify.hidden = !divergentDemoReady;
    btnTreeVerify.disabled = !ready || busy;
    btnTreeVerify.textContent =
      activeProfile === PLAYGROUND_PROFILE.EMLX
        ? 'Run: File.read!("/tmp/kido_universe.txt")'
        : "Run: cat /tmp/kido_universe.txt";
  }
  if (elTreeBranchCount) {
    elTreeBranchCount.textContent = String(forkTree.size());
  }
  if (btnTreeCount) {
    btnTreeCount.textContent = String(forkTree.size());
  } else if (btnToggleForkTree) {
    btnToggleForkTree.textContent = `Branches ${forkTree.size()}`;
  }
  if (elTreeStoreBadge) {
    const useOpfs = workspaceAvailable && branchOpfsMode;
    elTreeStoreBadge.textContent = useOpfs ? "OPFS" : "RAM";
    elTreeStoreBadge.classList.toggle("is-ram", !useOpfs);
    elTreeStoreBadge.title = useOpfs
      ? "Branch snapshots persisted in local browser OPFS"
      : "OPFS unavailable; using bounded in-memory branch fallback";
  }
}

function formatBranchMetaLine(branch) {
  const parts = [];
  if (branch.forkMs !== null) {
    parts.push(`snap ${formatLatencyMs(branch.forkMs)}`);
  }
  if (branch.lastRestoreMs !== null) {
    parts.push(`sw ${formatLatencyMs(branch.lastRestoreMs)}`);
  }
  if (branch.storageKey !== null) {
    const deltaStr =
      branch.cowDeltaBytes > 0
        ? `${formatByteSize(branch.cowDeltaBytes)} CoW`
        : branch.opfsBytes && branch.opfsBytes > 0
          ? `${formatByteSize(branch.opfsBytes)} OPFS`
          : branch.snapshotBytes && branch.snapshotBytes > 0
            ? `${formatByteSize(branch.snapshotBytes)}`
            : "0 B CoW";
    parts.push(deltaStr);
  }
  if (parts.length === 0) {
    return branch.id === ROOT_BRANCH_ID ? "live root | not snapshotted" : "live branch";
  }
  return parts.join(" | ");
}

function renderForkTree() {
  syncForkTreeControls();
  const activeBranch = forkTree.getActiveBranch();
  if (elTreeFooterActive) {
    elTreeFooterActive.textContent = `active: ${activeBranch ? activeBranch.name : ROOT_BRANCH_ID}`;
  }
  if (elTreeFooterBytes) {
    const opfsBytes = forkTree.getTotalOpfsBytes();
    const ramBytes = getBranchRamTotalBytes();
    if (opfsBytes > 0) {
      elTreeFooterBytes.textContent = `${formatByteSize(opfsBytes)} OPFS`;
    } else if (ramBytes > 0) {
      elTreeFooterBytes.textContent = `${formatByteSize(ramBytes)} RAM`;
    } else {
      elTreeFooterBytes.textContent = "n/a";
    }
  }

  if (!elForkTreeSvg || !elForkTreeRows || !elForkTreeCanvas) return;

  const layout = computeForkTreeLayout(forkTree);
  const ROW_H = 56;
  const ROW_GAP = 4;
  const ROW_PITCH = ROW_H + ROW_GAP;
  const LANE_W = 15;
  const PAD_X = 11;
  const gutterW = Math.max(26, PAD_X * 2 + layout.maxLane * LANE_W + 6);
  const svgH = Math.max(ROW_H, layout.totalRows * ROW_PITCH - ROW_GAP);

  elForkTreeSvg.setAttribute("width", String(gutterW));
  elForkTreeSvg.setAttribute("height", String(svgH));
  elForkTreeSvg.setAttribute("viewBox", `0 0 ${gutterW} ${svgH}`);
  elForkTreeSvg.replaceChildren();

  // Render DAG edges first (inactive edges below active lineage path).
  const orderedEdges = [
    ...layout.edges.filter((e) => !e.isActivePath),
    ...layout.edges.filter((e) => e.isActivePath),
  ];
  for (const edge of orderedEdges) {
    const x1 = PAD_X + edge.fromLane * LANE_W;
    const y1 = edge.fromRow * ROW_PITCH + ROW_H / 2;
    const x2 = PAD_X + edge.toLane * LANE_W;
    const y2 = edge.toRow * ROW_PITCH + ROW_H / 2;

    const path = document.createElementNS(SVG_NS, "path");
    let d;
    if (x1 === x2) {
      d = `M ${x1} ${y1} L ${x2} ${y2}`;
    } else if (edge.toRow === edge.fromRow + 1) {
      d = `M ${x1} ${y1} C ${x1} ${y1 + 22}, ${x2} ${y2 - 22}, ${x2} ${y2}`;
    } else {
      const kneeY = y2 - 34;
      d = `M ${x1} ${y1} L ${x1} ${kneeY} C ${x1} ${y2 - 12}, ${x2} ${y2 - 22}, ${x2} ${y2}`;
    }
    path.setAttribute("d", d);
    path.setAttribute("fill", "none");
    path.setAttribute(
      "stroke",
      edge.isActivePath ? "#f8c446" : DAG_LANE_COLORS[edge.colorIdx] || "#5c5852",
    );
    path.setAttribute("stroke-width", edge.isActivePath ? "2.4" : "1.7");
    path.setAttribute("stroke-opacity", edge.isActivePath ? "0.95" : "0.52");
    path.setAttribute("stroke-linecap", "round");
    elForkTreeSvg.appendChild(path);
  }

  // Render SVG branch nodes.
  for (const r of layout.rows) {
    const cx = PAD_X + r.lane * LANE_W;
    const cy = r.row * ROW_PITCH + ROW_H / 2;
    const color = r.isActive ? "#f8c446" : DAG_LANE_COLORS[r.colorIdx] || "#a39f98";

    if (r.isActive) {
      const halo = document.createElementNS(SVG_NS, "circle");
      halo.setAttribute("cx", String(cx));
      halo.setAttribute("cy", String(cy));
      halo.setAttribute("r", "7.5");
      halo.setAttribute("fill", "rgba(248, 196, 70, 0.22)");
      elForkTreeSvg.appendChild(halo);
    }

    const dot = document.createElementNS(SVG_NS, "circle");
    dot.setAttribute("cx", String(cx));
    dot.setAttribute("cy", String(cy));
    dot.setAttribute("r", r.isActive ? "4.6" : "3.8");
    dot.setAttribute("fill", color);
    dot.setAttribute("stroke", "#0c0c0b");
    dot.setAttribute("stroke-width", "1.8");
    elForkTreeSvg.appendChild(dot);
  }

  // Render accessible interactive DOM cards aligned with each SVG node row.
  elForkTreeRows.replaceChildren();
  const busy = vmOpInFlight !== null || !vmReady;

  for (const r of layout.rows) {
    const rowEl = document.createElement("div");
    rowEl.className = "tree-row-item";
    rowEl.style.paddingLeft = `${gutterW}px`;
    rowEl.setAttribute("role", "treeitem");
    rowEl.setAttribute("aria-selected", String(r.isActive));

    const card = document.createElement("div");
    card.className = "tree-node-card";
    if (r.isActive) card.classList.add("is-active");
    if (busy) card.classList.add("is-disabled");
    card.tabIndex = busy ? -1 : 0;
    card.dataset.branchId = r.id;

    const lineageHint = r.parentName ? `from ${r.parentName}` : "root";
    const opfsHint =
      r.branch.opfsBytes && r.branch.opfsBytes > 0
        ? ` | ${formatByteSize(r.branch.opfsBytes)} OPFS`
        : r.branch.snapshotBytes && r.branch.snapshotBytes > 0
          ? ` | ${formatByteSize(r.branch.snapshotBytes)} RAM`
          : "";
    card.title = `${r.name} (${lineageHint}) | ${formatBranchMetaLine(r.branch)}${opfsHint}`;

    const activateBranch = () => {
      if (vmOpInFlight !== null || !vmReady) return;
      if (r.id === forkTree.activeBranchId) return;
      void handleBranchSwitchClick(r.id);
    };
    card.addEventListener("click", activateBranch);
    card.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        activateBranch();
      }
    });

    const mainCol = document.createElement("div");
    mainCol.className = "tree-node-main";

    const topRow = document.createElement("div");
    topRow.className = "tree-node-top";

    const nameEl = document.createElement("span");
    nameEl.className = "tree-node-name";
    nameEl.textContent = r.name;
    topRow.appendChild(nameEl);

    if (r.isActive) {
      const badge = document.createElement("span");
      badge.className = "tree-node-pill is-active";
      badge.textContent = "active";
      topRow.appendChild(badge);
    }
    if (r.branch.dirty) {
      const dirtyPill = document.createElement("span");
      dirtyPill.className = "tree-node-pill is-dirty";
      dirtyPill.textContent = "mod";
      dirtyPill.title = "Live guest state modified since last snapshot";
      topRow.appendChild(dirtyPill);
    }

    const metaEl = document.createElement("div");
    metaEl.className = "tree-node-meta";
    metaEl.textContent = formatBranchMetaLine(r.branch);

    mainCol.appendChild(topRow);
    mainCol.appendChild(metaEl);
    card.appendChild(mainCol);

    if (!r.isRoot) {
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "tree-node-del";
      delBtn.disabled = busy;
      delBtn.textContent = "x";
      delBtn.title = `Delete branch ${r.name} (reparents children)`;
      delBtn.setAttribute("aria-label", `Delete branch ${r.name}`);
      delBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (vmOpInFlight !== null || !vmReady) return;
        void handleBranchDeleteClick(r.id);
      });
      card.appendChild(delBtn);
    }

    rowEl.appendChild(card);
    elForkTreeRows.appendChild(rowEl);
  }
}

async function captureLiveBranchToStorage(storageKey, primaryGen) {
  if (primaryGen !== bootGeneration) return null;
  const res = await requestPrimaryWorker({
    type: "branch-capture",
    storageKey,
    compression: LIVE_SNAPSHOT_COMPRESSION,
  });
  if (primaryGen !== bootGeneration) {
    if (res && res.persisted === "opfs") {
      freeBranchStorageKeys([storageKey]);
    }
    return null;
  }

  // Capture binary libghostty-vt state AFTER branch-capture resolves so any final
  // guest output flushed by drainConsole() right before vm_save_snapshot is included.
  const { vtSnapshot, screenText } = captureTerminalState(term, primaryTranscriptRing);
  const transcript = primaryTranscriptRing.toString();
  if (typeof res.wasmMemoryBytes === "number" && res.wasmMemoryBytes > 0) {
    latestStats.wasmMemoryBytes = res.wasmMemoryBytes;
  }
  if (typeof res.insnCount === "number" && Number.isFinite(res.insnCount)) {
    latestStats.insnCount = res.insnCount;
  }

  if (res.persisted === "ram") {
    branchOpfsMode = false;
    const rawBytes = res.data instanceof Uint8Array ? res.data : new Uint8Array(res.data || 0);
    if (getBranchRamTotalBytes() + rawBytes.byteLength > MAX_RAM_BRANCH_BYTES) {
      throw new Error("RAM branch cap reached without OPFS; delete a branch first");
    }
    branchRamSnapshots.set(storageKey, rawBytes);
  } else if (res.persisted === "opfs") {
    branchOpfsMode = true;
  }
  branchLiveResumed = true;

  return {
    res,
    vtSnapshot,
    screenText,
    transcript,
  };
}

async function restoreBranchFromStorage(targetBranch, primaryGen) {
  if (primaryGen !== bootGeneration) return null;
  if (!targetBranch || !targetBranch.storageKey) {
    throw new Error("Target branch does not have a captured snapshot yet");
  }
  vmReady = false;
  latestStats.ready = false;
  updateActionButtons();

  const ramBuf = branchRamSnapshots.get(targetBranch.storageKey) || null;
  let res;
  try {
    if (ramBuf) {
      const copy = ramBuf.slice();
      res = await requestPrimaryWorker(
        {
          type: "branch-restore",
          storageKey: targetBranch.storageKey,
          snapshotBytes: copy,
        },
        [copy.buffer],
      );
    } else {
      res = await requestPrimaryWorker({
        type: "branch-restore",
        storageKey: targetBranch.storageKey,
      });
    }
  } catch (err) {
    if (primaryGen === bootGeneration && err && err.vmStopped === false) {
      vmReady = true;
      latestStats.ready = true;
      updateActionButtons();
    }
    throw err;
  }
  if (primaryGen !== bootGeneration) return null;

  vmReady = true;
  decoder = new TextDecoder("utf-8", { fatal: false });
  latestStats.ready = true;
  latestStats.lastRestoreMs = res.totalMs || res.restoreMs;
  latestStats.lastBranchSwitchMs = res.totalMs || res.restoreMs;
  latestStats.fetchedChunks = res.fetchedChunks || 0;
  latestStats.fetchedBytes = res.fetchedBytes || 0;
  latestStats.dirtyBlocks = res.dirtyBlocks || 0;
  if (typeof res.insnCount === "number" && Number.isFinite(res.insnCount)) {
    latestStats.insnCount = res.insnCount;
  }
  if (typeof res.wasmMemoryBytes === "number" && res.wasmMemoryBytes > 0) {
    latestStats.wasmMemoryBytes = res.wasmMemoryBytes;
  }
  const hasGpuSurfaces = syncGpuCanvasAfterRestore(res);

  forkTree.switchBranch(targetBranch.id, {
    restoreMs: res.totalMs || res.restoreMs,
    dirtyBlocks: res.dirtyBlocks || 0,
    insnCount: res.insnCount,
    hasGpuSurfaces,
  });
  branchLiveResumed = true;

  const fallbackPrompt = sanitizeTerminalText(res.prompt || primaryBootInfo?.prompt || "# ");

  showPrimaryBadge(`Branch ${targetBranch.name} (${formatMs(res.totalMs || res.restoreMs)})`);

  recreatePrimaryTerminal();
  primaryTranscriptRing.clear();
  const restoredText = restoreTerminalState(term, {
    vtSnapshot: targetBranch.vtSnapshot,
    screenText: targetBranch.screenText,
    transcript: targetBranch.transcript,
    fallbackPrompt,
  });
  if (restoredText) {
    appendPrimaryTranscript(restoredText);
  }
  setFocusedVm(1);
  return res;
}

async function handleTreeSnapshotClick() {
  if (!vmReady || !worker || vmOpInFlight !== null) return null;
  const primaryGen = bootGeneration;
  const active = forkTree.getActiveBranch();
  if (!active) return null;
  const myOp = { op: "branch-snapshot", vmId: 1 };
  vmOpInFlight = myOp;
  setForkTreeStatus(`Snapshotting ${active.name}...`);
  updateActionButtons();
  renderForkTree();

  const storageKey = forkTree.allocateStorageKey();
  try {
    const cap = await captureLiveBranchToStorage(storageKey, primaryGen);
    if (!cap || primaryGen !== bootGeneration) return null;
    const { res, vtSnapshot, screenText, transcript } = cap;

    const { branch, freedStorageKeys } = forkTree.checkpointBranch(active.id, {
      storageKey,
      persisted: res.persisted,
      forkMs: res.totalMs || res.captureMs,
      snapshotBytes: res.snapshotBytes,
      opfsBytes: res.opfsBytes || 0,
      dirtyBlocks: res.dirtyBlocks,
      cowDeltaBytes: res.cowDeltaBytes,
      hasGpu: Boolean(res.hasGpu),
      hasGpuSurfaces: Boolean(res.hasGpuSurfaces),
      insnCount: res.insnCount,
      gpuComputeDispatches: latestStats.gpuComputeDispatches,
      vtSnapshot,
      screenText,
      transcript,
    });
    freeBranchStorageKeys(freedStorageKeys);
    latestStats.lastSnapshotMs = res.totalMs || res.captureMs;
    setForkTreeStatus(
      `Checkpointed ${branch.name} in ${formatLatencyMs(res.totalMs || res.captureMs)} (${formatByteSize(res.cowDeltaBytes)} CoW)`,
      "ok",
    );
    renderTelemetryStrip();
    return {
      branchId: branch.id,
      name: branch.name,
      captureMs: res.captureMs,
      totalMs: res.totalMs,
      snapshotBytes: res.snapshotBytes,
      cowDeltaBytes: res.cowDeltaBytes,
      persisted: res.persisted,
    };
  } catch (err) {
    freeBranchStorageKeys([storageKey]);
    if (primaryGen !== bootGeneration) return null;
    const msg = err instanceof Error ? err.message : String(err);
    setForkTreeStatus(`Snapshot failed: ${msg.slice(0, 80)}`, "error");
    return null;
  } finally {
    if (vmOpInFlight === myOp) {
      vmOpInFlight = null;
    }
    if (primaryGen === bootGeneration) {
      updateActionButtons();
      renderForkTree();
      renderTelemetryStrip();
      focusActiveTerminal();
    }
  }
}

async function handleTreeForkClick(explicitName = null) {
  if (!vmReady || !worker || vmOpInFlight !== null) return null;
  if (forkTree.size() >= forkTree.maxBranches) {
    setForkTreeStatus(`Branch limit reached (${forkTree.maxBranches}); delete a branch first`, "error");
    return null;
  }
  const primaryGen = bootGeneration;
  const active = forkTree.getActiveBranch();
  if (!active) return null;

  const rawInputName =
    typeof explicitName === "string" ? explicitName : elInputBranchName ? elInputBranchName.value : "";
  const cleanName = sanitizeBranchName(rawInputName, "");

  const myOp = { op: "branch-fork", vmId: 1 };
  vmOpInFlight = myOp;
  setForkTreeStatus(`Forking branch from ${active.name}...`);
  updateActionButtons();
  renderForkTree();

  const storageKey = forkTree.allocateStorageKey();
  try {
    const cap = await captureLiveBranchToStorage(storageKey, primaryGen);
    if (!cap || primaryGen !== bootGeneration) return null;
    const { res, vtSnapshot, screenText, transcript } = cap;

    const { branch, freedStorageKeys } = forkTree.forkBranch({
      parentId: active.id,
      name: cleanName,
      storageKey,
      persisted: res.persisted,
      forkMs: res.totalMs || res.captureMs,
      snapshotBytes: res.snapshotBytes,
      opfsBytes: res.opfsBytes || 0,
      dirtyBlocks: res.dirtyBlocks,
      cowDeltaBytes: res.cowDeltaBytes,
      hasGpu: Boolean(res.hasGpu),
      hasGpuSurfaces: Boolean(res.hasGpuSurfaces),
      insnCount: res.insnCount,
      gpuComputeDispatches: latestStats.gpuComputeDispatches,
      forceUpdateParent: branchLiveResumed,
      vtSnapshot,
      screenText,
      transcript,
    });
    freeBranchStorageKeys(freedStorageKeys);
    if (elInputBranchName && explicitName === null) {
      elInputBranchName.value = "";
    }
    latestStats.lastBranchForkMs = res.totalMs || res.captureMs;
    latestStats.lastForkMs = res.totalMs || res.captureMs;
    showPrimaryBadge(`Branch ${branch.name}`);
    setForkTreeStatus(
      `Forked ${branch.name} from ${active.name} in ${formatLatencyMs(res.totalMs || res.captureMs)}`,
      "ok",
    );
    return {
      branchId: branch.id,
      name: branch.name,
      parentId: active.id,
      forkMs: res.totalMs || res.captureMs,
      snapshotBytes: res.snapshotBytes,
      cowDeltaBytes: res.cowDeltaBytes,
      persisted: res.persisted,
    };
  } catch (err) {
    freeBranchStorageKeys([storageKey]);
    if (primaryGen !== bootGeneration) return null;
    const msg = err instanceof Error ? err.message : String(err);
    setForkTreeStatus(`Fork failed: ${msg.slice(0, 80)}`, "error");
    return null;
  } finally {
    if (vmOpInFlight === myOp) {
      vmOpInFlight = null;
    }
    if (primaryGen === bootGeneration) {
      updateActionButtons();
      renderForkTree();
      renderTelemetryStrip();
      focusActiveTerminal();
    }
  }
}

async function handleBranchSwitchClick(targetId) {
  if (!vmReady || !worker || vmOpInFlight !== null) return null;
  const target = forkTree.getBranch(targetId);
  const current = forkTree.getActiveBranch();
  if (!target || !current || target.id === current.id) return null;
  if (!target.storageKey) {
    setForkTreeStatus(`Branch ${target.name} has no saved snapshot yet`, "error");
    return null;
  }

  const primaryGen = bootGeneration;
  const myOp = { op: "branch-switch", vmId: 1 };
  vmOpInFlight = myOp;
  setForkTreeStatus(`Switching to ${target.name}...`);
  updateActionButtons();
  renderForkTree();

  let autoSaveKey = null;
  try {
    // Preserve live execution on the active branch before restoring the target branch.
    const shouldSaveCurrent = forkTree.shouldCheckpointBeforeSwitch(current.id, {
      vmResumed: branchLiveResumed,
      insnCount: latestStats.insnCount,
      dirtyBlocks: latestStats.dirtyBlocks,
      gpuFrameCount: latestStats.gpuFrameCount,
      gpuComputeDispatches: latestStats.gpuComputeDispatches,
    });
    if (shouldSaveCurrent) {
      autoSaveKey = forkTree.allocateStorageKey();
      const cap = await captureLiveBranchToStorage(autoSaveKey, primaryGen);
      if (!cap || primaryGen !== bootGeneration) return null;
      const { res: capRes, vtSnapshot, screenText, transcript } = cap;
      const { freedStorageKeys } = forkTree.checkpointBranch(current.id, {
        storageKey: autoSaveKey,
        persisted: capRes.persisted,
        forkMs: capRes.totalMs || capRes.captureMs,
        snapshotBytes: capRes.snapshotBytes,
        opfsBytes: capRes.opfsBytes || 0,
        dirtyBlocks: capRes.dirtyBlocks,
        cowDeltaBytes: capRes.cowDeltaBytes,
        hasGpu: Boolean(capRes.hasGpu),
        hasGpuSurfaces: Boolean(capRes.hasGpuSurfaces),
        insnCount: capRes.insnCount,
        gpuComputeDispatches: latestStats.gpuComputeDispatches,
        vtSnapshot,
        screenText,
        transcript,
      });
      autoSaveKey = null;
      freeBranchStorageKeys(freedStorageKeys);
    }

    const res = await restoreBranchFromStorage(target, primaryGen);
    if (!res || primaryGen !== bootGeneration) return null;
    setForkTreeStatus(
      `Switched to ${target.name} in ${formatLatencyMs(res.totalMs || res.restoreMs)}`,
      "ok",
    );
    return {
      branchId: target.id,
      name: target.name,
      restoreMs: res.restoreMs,
      totalMs: res.totalMs,
    };
  } catch (err) {
    if (autoSaveKey) {
      freeBranchStorageKeys([autoSaveKey]);
    }
    if (primaryGen !== bootGeneration) return null;
    const msg = err instanceof Error ? err.message : String(err);
    setForkTreeStatus(`Switch failed: ${msg.slice(0, 80)}`, "error");
    if (err && err.vmStopped) {
      showError(`Branch restore failed: ${msg}`);
    }
    return null;
  } finally {
    if (vmOpInFlight === myOp) {
      vmOpInFlight = null;
    }
    if (primaryGen === bootGeneration) {
      updateActionButtons();
      renderForkTree();
      renderTelemetryStrip();
      focusActiveTerminal();
    }
  }
}

async function handleBranchDeleteClick(branchId) {
  if (!vmReady || !worker || vmOpInFlight !== null) return null;
  if (branchId === ROOT_BRANCH_ID) return null;
  const target = forkTree.getBranch(branchId);
  if (!target) return null;

  const primaryGen = bootGeneration;
  const deletingActive = target.id === forkTree.activeBranchId;
  const parent = target.parentId ? forkTree.getBranch(target.parentId) : null;
  const myOp = { op: "branch-delete", vmId: 1 };
  vmOpInFlight = myOp;
  updateActionButtons();
  renderForkTree();

  try {
    if (deletingActive && parent && parent.storageKey) {
      setForkTreeStatus(`Restoring parent ${parent.name} before deleting ${target.name}...`);
      const res = await restoreBranchFromStorage(parent, primaryGen);
      if (!res || primaryGen !== bootGeneration) return null;
    }

    const del = forkTree.deleteBranch(branchId, { mode: "reparent" });
    if (!del.ok) {
      setForkTreeStatus(del.reason || "Delete failed", "error");
      return null;
    }
    freeBranchStorageKeys(del.freedStorageKeys);
    const reparentNote =
      del.reparentedChildIds.length > 0
        ? ` (reparented ${del.reparentedChildIds.length})`
        : "";
    setForkTreeStatus(`Deleted ${target.name}${reparentNote}`, "ok");
    return del;
  } catch (err) {
    if (primaryGen !== bootGeneration) return null;
    const msg = err instanceof Error ? err.message : String(err);
    setForkTreeStatus(`Delete failed: ${msg.slice(0, 80)}`, "error");
    if (err && err.vmStopped) {
      showError(`Branch restore failed: ${msg}`);
    }
    return null;
  } finally {
    if (vmOpInFlight === myOp) {
      vmOpInFlight = null;
    }
    if (primaryGen === bootGeneration) {
      updateActionButtons();
      renderForkTree();
      renderTelemetryStrip();
      focusActiveTerminal();
    }
  }
}

async function handleDemoDivergentUniversesClick() {
  if (!vmReady || !worker || vmOpInFlight !== null) return null;
  if (forkTree.size() + 2 > forkTree.maxBranches) {
    setForkTreeStatus("Delete 2 branches first to run the 2-universe demo", "error");
    return null;
  }

  const primaryGen = bootGeneration;
  const baseBranch = forkTree.getActiveBranch();
  if (!baseBranch) return null;
  const isEmlx = activeProfile === PLAYGROUND_PROFILE.EMLX;

  const myOp = { op: "demo-divergent", vmId: 1 };
  vmOpInFlight = myOp;
  divergentDemoReady = false;
  setForkTreeStatus(`Checkpointing ${baseBranch.name} and forking universe-a...`);
  updateActionButtons();
  renderForkTree();

  const waitDelay = (ms) => new Promise((r) => setTimeout(r, ms));
  let pendingKey = null;

  try {
    // 1. Capture base state and fork universe-a.
    pendingKey = forkTree.allocateStorageKey();
    const capBase = await captureLiveBranchToStorage(pendingKey, primaryGen);
    if (!capBase || primaryGen !== bootGeneration) return null;
    const forkARes = forkTree.forkBranch({
      parentId: baseBranch.id,
      name: "universe-a",
      storageKey: pendingKey,
      persisted: capBase.res.persisted,
      forkMs: capBase.res.totalMs || capBase.res.captureMs,
      snapshotBytes: capBase.res.snapshotBytes,
      opfsBytes: capBase.res.opfsBytes || 0,
      dirtyBlocks: capBase.res.dirtyBlocks,
      cowDeltaBytes: capBase.res.cowDeltaBytes,
      hasGpu: Boolean(capBase.res.hasGpu),
      hasGpuSurfaces: Boolean(capBase.res.hasGpuSurfaces),
      insnCount: capBase.res.insnCount,
      gpuComputeDispatches: latestStats.gpuComputeDispatches,
      forceUpdateParent: branchLiveResumed,
      vtSnapshot: capBase.vtSnapshot,
      screenText: capBase.screenText,
      transcript: capBase.transcript,
      marker: "UNIVERSE=A",
    });
    pendingKey = null;
    freeBranchStorageKeys(forkARes.freedStorageKeys);
    const branchA = forkARes.branch;
    const forkAMs = capBase.res.totalMs || capBase.res.captureMs;
    latestStats.lastBranchForkMs = forkAMs;
    latestStats.lastForkMs = forkAMs;
    renderForkTree();
    renderTelemetryStrip();

    // 2. Write distinct real guest state inside universe-a and wait for console confirmation.
    setForkTreeStatus(`Running live guest mutation inside ${branchA.name}...`);
    const waiterA = createPrimaryConsoleWaiter(
      (buf) => {
        const idx = buf.indexOf("KIDO_DONE_A");
        return idx >= 0 && buf.indexOf(`BRANCH=${branchA.name}`, idx) >= 0;
      },
      8000,
      primaryGen,
    );
    const cmdA = isEmlx
      ? `File.write!("/tmp/kido_universe.txt", "UNIVERSE=A\\nBRANCH=${branchA.name}\\n"); IO.puts("KIDO_DONE_" <> "A\\n" <> File.read!("/tmp/kido_universe.txt"))\r`
      : `printf 'UNIVERSE=A\\nBRANCH=${branchA.name}\\n' > /tmp/kido_universe.txt && echo "KIDO_DONE_"A && cat /tmp/kido_universe.txt\r`;
    sendPrimaryInput(cmdA);
    await waiterA.promise;
    await waitDelay(90);
    if (primaryGen !== bootGeneration) return null;

    // 3. Checkpoint universe-a live state to OPFS.
    setForkTreeStatus(`Saving ${branchA.name} snapshot...`);
    pendingKey = forkTree.allocateStorageKey();
    const capA = await captureLiveBranchToStorage(pendingKey, primaryGen);
    if (!capA || primaryGen !== bootGeneration) return null;
    const saveA = forkTree.checkpointBranch(branchA.id, {
      storageKey: pendingKey,
      persisted: capA.res.persisted,
      forkMs: capA.res.totalMs || capA.res.captureMs,
      snapshotBytes: capA.res.snapshotBytes,
      opfsBytes: capA.res.opfsBytes || 0,
      dirtyBlocks: capA.res.dirtyBlocks,
      cowDeltaBytes: capA.res.cowDeltaBytes,
      hasGpu: Boolean(capA.res.hasGpu),
      hasGpuSurfaces: Boolean(capA.res.hasGpuSurfaces),
      insnCount: capA.res.insnCount,
      gpuComputeDispatches: latestStats.gpuComputeDispatches,
      vtSnapshot: capA.vtSnapshot,
      screenText: capA.screenText,
      transcript: capA.transcript,
    });
    pendingKey = null;
    freeBranchStorageKeys(saveA.freedStorageKeys);
    latestStats.lastSnapshotMs = capA.res.totalMs || capA.res.captureMs;
    renderForkTree();
    renderTelemetryStrip();

    // 4. Restore clean base branch (main) before creating sibling universe-b.
    setForkTreeStatus(`Restoring ${baseBranch.name} to fork sibling universe-b...`);
    const restBase = await restoreBranchFromStorage(baseBranch, primaryGen);
    if (!restBase || primaryGen !== bootGeneration) return null;
    const restoreBaseMs = restBase.totalMs || restBase.restoreMs;
    renderForkTree();
    renderTelemetryStrip();

    // 5. Fork sibling universe-b directly off the restored clean base snapshot
    // (reusing baseBranch.storageKey via refcounting without a redundant capture).
    const forkBRes = forkTree.forkBranch({
      parentId: baseBranch.id,
      name: "universe-b",
      storageKey: baseBranch.storageKey,
      captureParentIfMissingOrDirty: false,
      persisted: baseBranch.persisted,
      forkMs: restoreBaseMs,
      snapshotBytes: baseBranch.snapshotBytes,
      opfsBytes: baseBranch.opfsBytes || 0,
      dirtyBlocks: baseBranch.dirtyBlocks,
      cowDeltaBytes: baseBranch.cowDeltaBytes,
      hasGpu: Boolean(baseBranch.hasGpu),
      hasGpuSurfaces: Boolean(baseBranch.hasGpuSurfaces),
      insnCount: baseBranch.lastSavedInsnCount,
      vtSnapshot: baseBranch.vtSnapshot,
      screenText: baseBranch.screenText,
      transcript: baseBranch.transcript,
      marker: "UNIVERSE=B",
    });
    freeBranchStorageKeys(forkBRes.freedStorageKeys);
    const branchB = forkBRes.branch;
    renderForkTree();
    renderTelemetryStrip();

    // 6. Write distinct real guest state inside universe-b and wait for confirmation.
    setForkTreeStatus(`Running live guest mutation inside ${branchB.name}...`);
    const waiterB = createPrimaryConsoleWaiter(
      (buf) => {
        const idx = buf.indexOf("KIDO_DONE_B");
        return idx >= 0 && buf.indexOf(`BRANCH=${branchB.name}`, idx) >= 0;
      },
      8000,
      primaryGen,
    );
    const cmdB = isEmlx
      ? `File.write!("/tmp/kido_universe.txt", "UNIVERSE=B\\nBRANCH=${branchB.name}\\n"); IO.puts("KIDO_DONE_" <> "B\\n" <> File.read!("/tmp/kido_universe.txt"))\r`
      : `printf 'UNIVERSE=B\\nBRANCH=${branchB.name}\\n' > /tmp/kido_universe.txt && echo "KIDO_DONE_"B && cat /tmp/kido_universe.txt\r`;
    sendPrimaryInput(cmdB);
    await waiterB.promise;
    await waitDelay(90);
    if (primaryGen !== bootGeneration) return null;

    // 7. Checkpoint universe-b live state to OPFS.
    setForkTreeStatus(`Saving ${branchB.name} snapshot...`);
    pendingKey = forkTree.allocateStorageKey();
    const capB = await captureLiveBranchToStorage(pendingKey, primaryGen);
    if (!capB || primaryGen !== bootGeneration) return null;
    const forkBMs = capB.res.totalMs || capB.res.captureMs;
    const saveB = forkTree.checkpointBranch(branchB.id, {
      storageKey: pendingKey,
      persisted: capB.res.persisted,
      forkMs: forkBMs,
      snapshotBytes: capB.res.snapshotBytes,
      opfsBytes: capB.res.opfsBytes || 0,
      dirtyBlocks: capB.res.dirtyBlocks,
      cowDeltaBytes: capB.res.cowDeltaBytes,
      hasGpu: Boolean(capB.res.hasGpu),
      hasGpuSurfaces: Boolean(capB.res.hasGpuSurfaces),
      insnCount: capB.res.insnCount,
      gpuComputeDispatches: latestStats.gpuComputeDispatches,
      vtSnapshot: capB.vtSnapshot,
      screenText: capB.screenText,
      transcript: capB.transcript,
    });
    pendingKey = null;
    freeBranchStorageKeys(saveB.freedStorageKeys);
    latestStats.lastSnapshotMs = forkBMs;
    latestStats.lastBranchForkMs = forkBMs;
    latestStats.lastForkMs = forkBMs;

    divergentDemoReady = true;
    showPrimaryBadge(`Branch ${branchB.name}`);
    setForkTreeStatus(
      `Ready: click ${branchA.name}, ${branchB.name}, or ${baseBranch.name} to toggle live OS state (fork ${formatLatencyMs(forkBMs)}, switch ${formatLatencyMs(restoreBaseMs)})`,
      "ok",
    );
    return {
      baseBranchId: baseBranch.id,
      branchA: branchA.id,
      branchB: branchB.id,
      forkAMs,
      restoreBaseMs,
      forkBMs,
    };
  } catch (err) {
    if (pendingKey) {
      freeBranchStorageKeys([pendingKey]);
    }
    if (primaryGen !== bootGeneration) return null;
    const msg = err instanceof Error ? err.message : String(err);
    setForkTreeStatus(`Demo failed: ${msg.slice(0, 80)}`, "error");
    if (err && err.vmStopped) {
      showError(`Branch restore failed: ${msg}`);
    }
    return null;
  } finally {
    if (vmOpInFlight === myOp) {
      vmOpInFlight = null;
    }
    if (primaryGen === bootGeneration) {
      updateActionButtons();
      renderForkTree();
      renderTelemetryStrip();
      focusActiveTerminal();
    }
  }
}

function handleTreeVerifyClick() {
  if (!vmReady || !worker || vmOpInFlight !== null) return;
  const cmd =
    activeProfile === PLAYGROUND_PROFILE.EMLX
      ? 'File.read!("/tmp/kido_universe.txt")\r'
      : "cat /tmp/kido_universe.txt\r";
  sendPrimaryInput(cmd);
  if (term) term.focus();
}

function stopPrimaryWorkerOnly(reason = "VM stopped") {
  bootGeneration++;
  rejectPendingMap(pendingPrimaryRequests, reason);
  cancelPrimaryConsoleWaiters(reason);
  vmReady = false;
  vmOpInFlight = null;
  if (worker) {
    worker.onmessage = null;
    worker.onerror = null;
    worker.terminate();
    worker = null;
    workerSmpFlavor = null;
    workerWasm64Flavor = null;
  }
}

async function spawnBoot(mode, { resetWorkspace = false, win11Plan = null } = {}) {
  const gen = ++bootGeneration;
  rejectPendingMap(pendingPrimaryRequests, "VM rebooted");
  cancelPrimaryConsoleWaiters("VM rebooted");
  vmReady = false;
  vmOpInFlight = null;
  primaryBootInfo = null;
  savedSnapshot = null;
  workspaceDirty = false;
  resumedFromWorkspace = false;
  workspaceResumeMs = 0;
  lastSavedDirtyBlocks = 0;
  divergentDemoReady = false;
  branchLiveResumed = false;
  hasMipsSample = false;
  forkTree.reset();
  branchRamSnapshots.clear();
  setForkTreeStatus("Booting live Darwin root branch...");
  if (resetWorkspace) {
    workspaceSavedAt = 0;
    workspaceBytes = 0;
  }
  primaryTranscriptRing.clear();
  decoder = new TextDecoder("utf-8", { fatal: false });
  const isWin11UefiBoot = Boolean(
    win11Plan || (enableUefiLocal && isLoopbackHost(window.location.hostname) && isWin11ProfileActive()),
  );
  const targetCpus = win11Plan
    ? Math.max(1, Math.min(16, Math.floor(Number(win11Plan.cpus) || 8)))
    : cpuPlan.effectiveVcpus;
  const wantSmp = targetCpus > 1 && sabAvailable;
  const knownSmpSnapCpus = Number(knownSmpSnapshotCpusByProfile[activeProfile] || 0);
  const expectedVcpus =
    mode === "cold" || isWin11UefiBoot
      ? targetCpus
      : wantSmp
        ? knownSmpSnapCpus >= 2 && (cpuPlan.selection === "auto" || targetCpus === knownSmpSnapCpus)
          ? knownSmpSnapCpus
          : targetCpus
        : 1;
  const expectedSmp = expectedVcpus > 1 && sabAvailable;
  if (isWin11UefiBoot && wasm64Supported) {
    enableWasm64 = true;
  }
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
    lastSnapshotMs: 0,
    lastRestoreMs: 0,
    lastForkMs: 0,
    lastBranchForkMs: 0,
    lastBranchSwitchMs: 0,
    gpuFrameCount: 0,
    gpuFps: 0,
    gpuDrawCalls: 0,
    gpuFrameDrawCalls: 0,
    gpuComputeDispatches: 0,
    numVcpus: expectedVcpus,
    smpMode: expectedSmp,
    smpSnapshotCpus: knownSmpSnapCpus,
    onlineMask: 1,
    runningMask: 0,
    perCpuMips: [],
    perCpuStates: [],
    jitBlocks: 0,
    jitLiveModules: 0,
    jitCodeBytes: 0,
    jitEvictions: 0,
    jitRecompiles: 0,
    jitOffVcpuActive: false,
    jitCompileCount: 0,
    jitVcpu0CompileMs: 0,
    jitVcpu0InstallMs: 0,
    jitWorkerCompileMs: 0,
    jitStaleDropped: 0,
    jitInFlight: 0,
    wasm64Mode: false,
    ramMib: 0,
    wasmMemoryBytes: 0,
  };
  mipsHud?.resetTelemetry(latestStats.numVcpus, latestStats.smpMode);
  renderForkTree();
  renderTelemetryStrip();

  if (forkOpen) {
    closeFork({ refitPrimary: false });
  }

  const expectedWasm64 = Boolean(enableWasm64 && wasm64Supported);
  const canReuseWorker = Boolean(
    worker &&
      workerSmpFlavor === expectedSmp &&
      workerWasm64Flavor === expectedWasm64,
  );
  if (worker && !canReuseWorker) {
    worker.onmessage = null;
    worker.onerror = null;
    worker.terminate();
    worker = null;
    workerSmpFlavor = null;
    workerWasm64Flavor = null;
  }

  elStatMips.textContent = "0.0 MIPS";
  if (elStatMipsDot) {
    elStatMipsDot.classList.remove("is-active");
    elStatMipsDot.classList.add("is-idle");
  }
  elStatChunks.textContent = "0 chunks";
  elStatCache.hidden = true;
  elTermMeta.textContent = "";
  hidePrimaryBadge();
  resetWgslFeed();
  resetGpuCanvasUi();
  renderSavedSnapshotPill();
  updateActionButtons();

  recreatePrimaryTerminal();

  if (isWin11UefiBoot) {
    win11VmStarted = true;
    win11ViewState = "running";
    gpuCanvasExpanded = false;
    syncWin11ModeUi();
    showWin11BootOverlay(
      "Starting Windows 11 ARM64...",
      `Initializing ${expectedVcpus} vCPUs on Wasm64`,
      6,
    );
  }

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
      isWin11UefiBoot
        ? `Booting Windows 11 ARM64 (${expectedVcpus} vCPUs)...`
        : targetCpus > 1
          ? `Cold booting ${targetCpus}-vCPU Apple XNU...`
          : "Loading XNU kernel and initrd...",
      isWin11UefiBoot
        ? "Loading EDK2 ARM64 UEFI firmware and VirtIO devices"
        : targetCpus > 1
          ? `Booting unmodified arm64 Darwin SMP across ${targetCpus} Web Workers`
          : "Booting unmodified Apple XNU from instruction 0",
      4,
    );
  }

  const [precompiledWasm, precompiledSmpWasm, precompiledSmp64Wasm] = canReuseWorker
    ? [null, null, null]
    : await Promise.all([
        getPrecompiledWasmModule(),
        wantSmp && !expectedWasm64 ? getPrecompiledSmpWasmModule() : Promise.resolve(null),
        expectedWasm64 ? getPrecompiledSmp64WasmModule() : Promise.resolve(null),
      ]);
  if (gen !== bootGeneration) return;

  if (!canReuseWorker) {
    worker = new Worker(new URL("./vm-worker.js", import.meta.url), {
      type: "module",
    });
    workerSmpFlavor = expectedSmp;
    workerWasm64Flavor = expectedWasm64;
  }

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
        if (isWin11ProfileActive()) {
          if (elWin11BootLabel) elWin11BootLabel.textContent = msg.message || "Starting Windows 11 ARM64...";
          if (msg.sub && elWin11BootSub) elWin11BootSub.textContent = msg.sub;
        }
        if (msg.mode === "cold") {
          latestStats.mode = "cold";
          if (Number(msg.numVcpus) > 0) {
            latestStats.numVcpus = Math.max(1, Number(msg.numVcpus));
            latestStats.smpMode = Boolean(msg.smpMode && latestStats.numVcpus > 1);
            mipsHud?.setCpuPlan(cpuPlan, latestStats.numVcpus, latestStats.smpMode);
          }
          renderWin11TopbarStats();
        }
        break;
      }
      case "progress": {
        const pct = msg.total > 0 ? (msg.loaded / msg.total) * 100 : 100;
        setProgress(pct);
        const pLabel = `${msg.label}: ${formatMiB(msg.loaded)} / ${formatMiB(msg.total)}`;
        elOverlayLabel.textContent = pLabel;
        elOverlayCache.textContent = msg.cached ? "OPFS cache hit" : "";
        if (isWin11ProfileActive()) {
          setWin11BootProgress(pct, pLabel, msg.cached ? "OPFS cache hit" : "");
        }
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
        renderTelemetryStrip();
        break;
      }
      case "metal-kernel": {
        recordWgslKernel(msg);
        noteActiveBranchLiveActivity({ gpuCompute: true });
        renderTelemetryStrip();
        break;
      }
      case "gpu-frame": {
        handleGpuFramePresented(msg);
        break;
      }
      case "gpu-surface-state": {
        const vmGen = msg.vmGen | 0;
        const surfGen = msg.surfaceGen | 0;
        if (vmGen < metalSurfaceVmGen || (vmGen === metalSurfaceVmGen && surfGen < metalSurfaceGen)) {
          break;
        }
        metalSurfaceVmGen = vmGen;
        metalSurfaceGen = surfGen;
        if (msg.active) {
          metalInputWriter.setLifecycle(vmGen, surfGen);
          setMetal3dInteractive(true);
        } else {
          if (metal3dInteractive) {
            metalInputWriter.releaseAllOnFocusOut(true);
          }
          metalInputWriter.setLifecycle(vmGen, surfGen);
          setMetal3dInteractive(false);
          if (
            term &&
            (!document.activeElement ||
              document.activeElement === document.body ||
              document.activeElement === elGpuCanvasWrap ||
              elPaneGpuCanvas?.contains(document.activeElement))
          ) {
            focusActiveTerminal();
          }
        }
        break;
      }
      case "ready": {
        vmReady = true;
        branchLiveResumed = true;
        setProgress(100);
        hideOverlay();
        latestStats.ready = true;
        if (typeof msg.insnCount === "number" && Number.isFinite(msg.insnCount)) {
          latestStats.insnCount = msg.insnCount;
          const rootBranch = forkTree.getActiveBranch();
          if (rootBranch) {
            rootBranch.lastSavedInsnCount = msg.insnCount;
          }
        }
        if (typeof msg.wasmMemoryBytes === "number" && msg.wasmMemoryBytes > 0) {
          latestStats.wasmMemoryBytes = msg.wasmMemoryBytes;
        }
        latestStats.mode = msg.mode || mode;
        latestStats.restoreMs = msg.restoreMs;
        latestStats.downloadMs = msg.downloadMs;
        latestStats.totalMs = msg.totalMs;
        latestStats.cached = Boolean(msg.cached);
        latestStats.numVcpus = Math.max(1, Number(msg.numVcpus || 1));
        latestStats.smpMode = Boolean(msg.smpMode && latestStats.numVcpus > 1);
        latestStats.smpSnapshotCpus = Math.max(0, Math.floor(Number(msg.smpSnapshotCpus || 0)));
        const smpCpusList = Array.isArray(msg.smpSnapshotCpusList)
          ? msg.smpSnapshotCpusList
          : latestStats.smpSnapshotCpus >= 2
            ? [latestStats.smpSnapshotCpus]
            : [];
        latestStats.smpSnapshotCpusList = smpCpusList;
        latestStats.onlineMask =
          typeof msg.onlineMask === "number" ? msg.onlineMask >>> 0 : 1;
        latestStats.runningMask =
          typeof msg.runningMask === "number" ? msg.runningMask >>> 0 : 0;
        latestStats.perCpuStates = Array.isArray(msg.perCpuStates)
          ? msg.perCpuStates
          : [2];
        latestStats.jitTableCapacity = Number(msg.jitTableCapacity || 0);
        latestStats.ramMib = Number(msg.ramMib || 512);
        activeWasm64Mode = Boolean(msg.wasm64Mode);
        activeWasmMemoryMaxPages = Number(msg.wasmMemoryMaxPages || 0);
        if (Number(msg.maxGuestRamMib) >= 512) {
          maxGuestRamMib = Number(msg.maxGuestRamMib);
        }
        if (Array.isArray(msg.availableRamMibs) && msg.availableRamMibs.length > 0) {
          availableRamMibs = msg.availableRamMibs;
        }
        if (latestStats.ramMib >= 512) {
          selectedRamMib =
            latestStats.ramMib > 2046
              ? latestStats.ramMib
              : latestStats.ramMib >= 2000
                ? 2046
                : latestStats.ramMib >= 1024
                  ? 1024
                  : 512;
        }
        mipsHud?.setRamPlan({
          selectedRamMib,
          activeRamMib: latestStats.ramMib,
          maxGuestRamMib,
          availableRamMibs,
          wasm64Supported,
        });
        syncWasmAbiUi();
        if (smpCpusList.length > 0 || typeof msg.smpSnapshotCpus === "number") {
          knownSmpSnapshotCpusByProfile[activeProfile] =
            smpCpusList.length > 0 ? smpCpusList : latestStats.smpSnapshotCpus;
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
          smpSnapshotCpusList: latestStats.smpSnapshotCpusList || [],
        };

        elStatCache.hidden = !msg.cached;
        if (typeof msg.workspaceAvailable === "boolean") {
          workspaceAvailable = msg.workspaceAvailable;
          branchOpfsMode = workspaceAvailable;
        }
        resumedFromWorkspace = Boolean(msg.resumedFromWorkspace);
        workspaceResumeMs = Number(msg.workspaceResumeMs || 0);
        if (resumedFromWorkspace) {
          workspaceSavedAt = Number(msg.workspaceSavedAt || 0);
          workspaceBytes = Number(msg.workspaceBytes || 0);
          lastSavedDirtyBlocks = Number(msg.dirtyBlocks || 0);
          showPrimaryBadge(formatOpfsResumeBadge(workspaceResumeMs));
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
          const restoredText = restoreTerminalState(term, {
            vtSnapshot: resumedFromWorkspace ? msg.workspaceVtSnapshot : null,
            screenText: resumedFromWorkspace ? msg.workspaceScreenText : "",
            transcript: "",
            fallbackPrompt: safePrompt,
          });
          if (restoredText) {
            appendPrimaryTranscript(restoredText);
          }
        }
        setForkTreeStatus("Live Darwin running on main. Click Fork Branch or run the 2-universe demo.");
        updateActionButtons();
        renderForkTree();
        renderTelemetryStrip();
        if (msg.uefi && window.__kidoUefi) {
          window.__kidoUefi.status = "ready";
          if (msg.guestName) {
            document.title = `kido play: ${msg.guestName} on Wasm64`;
          }
          window.__kidoUefi.readyInfo = {
            mode: msg.mode,
            guestName: msg.guestName,
            restoreMs: msg.restoreMs,
            downloadMs: msg.downloadMs,
            totalMs: msg.totalMs,
            ramMib: msg.ramMib,
            wasm64Mode: msg.wasm64Mode,
            wasmMemoryBytes: msg.wasmMemoryBytes,
            numVcpus: msg.numVcpus,
            netEnabled: Boolean(msg.netEnabled),
            wispUrl: msg.wispUrl || null,
            opfsSyncDiskStats: msg.opfsSyncDiskStats || null,
          };
          if (isWin11ProfileActive()) {
            setWin11BootProgress(100, "Waiting for UEFI display...", msg.netEnabled ? "Network ON" : "Offline");
            renderWin11TopbarStats();
          }
        }
        setActivePane("primary");
        break;
      }
      case "console": {
        const bytes = msg.data instanceof Uint8Array ? msg.data : new Uint8Array(msg.data);
        const text = decoder.decode(bytes, { stream: true });
        if (text) {
          term.write(text);
          appendPrimaryTranscript(text);
          noteActiveBranchLiveActivity({ consoleOutput: true });
        }
        break;
      }
      case "stats": {
        hasMipsSample = true;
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
        latestStats.jitLiveModules = msg.jitLiveModules || 0;
        latestStats.jitCodeBytes = msg.jitCodeBytes || 0;
        latestStats.jitEvictions = msg.jitEvictions || 0;
        latestStats.jitRecompiles = msg.jitRecompiles || 0;
        latestStats.jitOffVcpuActive = Boolean(msg.jitOffVcpuActive);
        latestStats.jitCompileCount = msg.jitCompileCount || 0;
        latestStats.jitVcpu0CompileMs = Number(msg.jitVcpu0CompileMs || 0);
        latestStats.jitVcpu0InstallMs = Number(msg.jitVcpu0InstallMs || 0);
        latestStats.jitWorkerCompileMs = Number(msg.jitWorkerCompileMs || 0);
        latestStats.jitStaleDropped = msg.jitStaleDropped || 0;
        latestStats.jitInFlight = msg.jitInFlight || 0;
        if (typeof msg.wasm64Mode === "boolean") {
          latestStats.wasm64Mode = msg.wasm64Mode;
        }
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
        latestStats.gpuFrameCount = Number(msg.gpuFrameCount || 0);
        latestStats.gpuFps = Number(msg.gpuFps || 0);
        latestStats.gpuDrawCalls = Number(msg.gpuDrawCalls || 0);
        latestStats.gpuFrameDrawCalls = Number(msg.gpuFrameDrawCalls || 0);
        latestStats.gpuComputeDispatches = Number(msg.gpuComputeDispatches || 0);
        if (Number(msg.ramMib) > 0) {
          latestStats.ramMib = Number(msg.ramMib);
        }
        if (typeof msg.wasmMemoryBytes === "number" && msg.wasmMemoryBytes > 0) {
          latestStats.wasmMemoryBytes = msg.wasmMemoryBytes;
        }

        noteActiveBranchLiveActivity({
          dirtyBlocks: latestStats.dirtyBlocks,
          insnCount: latestStats.insnCount,
          gpuComputeDispatches: latestStats.gpuComputeDispatches,
        });

        const isMipsActive = mips >= 0.05;
        const nextMipsText = isMipsActive ? `${mips.toFixed(1)} MIPS` : "0.0 MIPS";
        if (elStatMips.textContent !== nextMipsText) {
          elStatMips.textContent = nextMipsText;
        }
        if (elStatMipsDot) {
          elStatMipsDot.classList.toggle("is-active", isMipsActive);
          elStatMipsDot.classList.toggle("is-idle", !isMipsActive);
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
        renderTelemetryStrip();
        renderWin11TopbarStats();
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
      case "branch-captured": {
        const pending = pendingPrimaryRequests.get(msg.requestId);
        if (pending) {
          pendingPrimaryRequests.delete(msg.requestId);
          pending.resolve(msg);
        }
        break;
      }
      case "branch-capture-error": {
        const pending = pendingPrimaryRequests.get(msg.requestId);
        if (pending) {
          pendingPrimaryRequests.delete(msg.requestId);
          const err = new Error(msg.message || "Branch snapshot capture failed");
          err.code = msg.code || "error";
          pending.reject(err);
        }
        break;
      }
      case "branch-restored": {
        const pending = pendingPrimaryRequests.get(msg.requestId);
        if (pending) {
          pendingPrimaryRequests.delete(msg.requestId);
          pending.resolve(msg);
        }
        break;
      }
      case "branch-restore-error": {
        const pending = pendingPrimaryRequests.get(msg.requestId);
        if (pending) {
          pendingPrimaryRequests.delete(msg.requestId);
          const err = new Error(msg.message || "Branch restore failed");
          err.vmStopped = Boolean(msg.vmStopped);
          pending.reject(err);
        }
        break;
      }
      case "branch-deleted":
      case "branch-cleared":
      case "opfs-disk-stats":
      case "ramfb-stats":
      case "cpu-diagnostics":
      case "gpu-stats": {
        const pending = pendingPrimaryRequests.get(msg.requestId);
        if (pending) {
          pendingPrimaryRequests.delete(msg.requestId);
          pending.resolve(msg);
        }
        break;
      }
      case "halted": {
        vmReady = false;
        rejectPendingMap(pendingPrimaryRequests, "VM halted");
        cancelPrimaryConsoleWaiters("VM halted");
        updateActionButtons();
        renderForkTree();
        renderTelemetryStrip();
        const note = `\r\n\x1b[38;2;255;123;102m[kido-wasm] guest halted (reason=${msg.exitReason})\x1b[0m\r\n`;
        term.write(note);
        appendPrimaryTranscript(note);
        break;
      }
      case "error": {
        vmReady = false;
        rejectPendingMap(pendingPrimaryRequests, msg.message || "Worker error");
        cancelPrimaryConsoleWaiters(msg.message || "Worker error");
        renderForkTree();
        renderTelemetryStrip();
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
    cancelPrimaryConsoleWaiters(err.message || "Web Worker crashed");
    renderForkTree();
    renderTelemetryStrip();
    showError(err.message || "Web Worker crashed");
  };

  if (!canReuseWorker) {
    attachFreshOffscreenCanvas(worker);
  }
  worker.postMessage({ type: "visibility", hidden: document.visibilityState === "hidden" });

  if (isWin11UefiBoot) {
    const plan = win11Plan || {
      manifestUrl: uefiLocalManifest,
      cpus: urlParams.has("cpus") ? targetCpus : resolveWin11DefaultVcpus(hostCoreCount),
      ramMib: urlParams.has("ram") ? selectedRamMib : 8192,
      resolutionId: initialUrlResolution || WIN11_DEFAULT_RESOLUTION_ID,
      resolutionOverride: initialUrlResolution || null,
      enableNet: !initialUrlNetDisabled,
      wispUrl: resolveWin11DefaultWispUrl(),
      allowCustomWispHost: Boolean(urlParams.get("wisp")),
    };
    win11LastBootRequest = plan;
    document.title = "kido play: Windows 11 ARM64 on Wasm64";
    const gpuTitleEl = elPaneGpuCanvas?.querySelector(".gpu-pane-title");
    if (gpuTitleEl) gpuTitleEl.textContent = "UEFI GOP Display";
    setForkTreeVisible(false);
    syncWin11ModeUi();
    window.__kidoUefi = {
      status: "booting",
      readyInfo: null,
      getTranscript: () => primaryTranscriptRing.toString(),
      sendInput: (str) => {
        if (!worker || typeof str !== "string") return false;
        const bytes = new TextEncoder().encode(str);
        worker.postMessage({ type: "input", data: bytes }, [bytes.buffer]);
        return true;
      },
      sendKey: (linuxCode, pressed) => {
        if (!worker) return false;
        worker.postMessage({ type: "virtio-input-key", linuxCode, pressed: pressed ? 1 : 0 });
        return true;
      },
      sendPointer: (xAbs, yAbs, buttonCode = 0, buttonState = 0) => {
        if (!worker) return false;
        worker.postMessage({ type: "virtio-input-pointer", xAbs, yAbs, buttonCode, buttonState });
        return true;
      },
      sendScroll: (dx, dy) => {
        if (!worker) return false;
        worker.postMessage({ type: "virtio-input-scroll", dx, dy });
        return true;
      },
      getLatestStats: () => ({ ...latestStats }),
      getGpuCanvasState: () => ({
        ...gpuCanvasState,
        visible: gpuCanvasVisible,
        expanded: gpuCanvasExpanded,
        fullscreen: gpuCanvasFullscreen,
      }),
      getCanvasLayout: () => getGpuCanvasLayoutSummary(),
      setDisplayExpanded: (expanded) => setGpuCanvasExpanded(expanded),
      toggleFullscreen: () => toggleGpuCanvasFullscreen(),
      setConsoleOpen: (open) => setWin11ConsoleOpen(open),
      openSetup: () => openWin11SetupView(),
      getRamfbStats: () =>
        requestPrimaryWorker({ type: "get-ramfb-stats" })
          .then((m) => m.stats || null)
          .catch(() => null),
      getCpuDiagnostics: () =>
        requestPrimaryWorker({ type: "get-cpu-diagnostics" })
          .then((m) => m.stats || null)
          .catch(() => null),
      getOpfsDiskStats: () =>
        requestPrimaryWorker({ type: "get-opfs-disk-stats" })
          .then((m) => m.stats || null)
          .catch(() => null),
    };
    worker.postMessage({
      type: "boot-uefi",
      manifestUrl: plan.manifestUrl || null,
      firmwareUrl: plan.firmwareUrl || null,
      varsUrl: plan.varsUrl || null,
      resolution: plan.resolutionOverride || null,
      guestName: plan.guestName || null,
      diskFile: plan.diskFile || null,
      diskBytes: plan.diskBytes || 0,
      diskReadOnly: plan.diskReadOnly,
      blockSize: plan.blockSize || 0,
      opfsDiskName: plan.opfsDiskName || null,
      directLocalFile: Boolean(plan.directLocalFile),
      resetDisk: plan.resetDisk,
      extraDisks: Array.isArray(plan.extraDisks) ? plan.extraDisks : [],
      enableNet: plan.enableNet,
      wispUrl: plan.wispUrl || null,
      allowCustomWispHost: Boolean(plan.allowCustomWispHost),
      klMirrorBase: resolveKlMirrorBase(),
      wasmUrl: resolveWasmUrl(),
      smpWasmUrl: resolveSmpWasmUrl(),
      smp64WasmUrl: resolveSmp64WasmUrl(),
      wasmModule: precompiledWasm,
      smpWasmModule: precompiledSmpWasm,
      smp64WasmModule: precompiledSmp64Wasm,
      wasm64: expectedWasm64,
      userAgent: navigator.userAgent,
      processorName: formatBrowserProcessorName(navigator.userAgent, expectedWasm64),
      cpus: plan.cpus,
      ramMib: plan.ramMib,
      enableJit: enableKiritoJit,
      kiritoFeatures: kiritoFeatureOverrides,
      forceSwBc: forceSwBcTextures,
    });
    return;
  }

  worker.postMessage({
    type: mode === "instant" ? "boot-instant" : "boot-cold",
    assetsBase: resolveAssetsBase(),
    wasmUrl: resolveWasmUrl(),
    smpWasmUrl: resolveSmpWasmUrl(),
    smp64WasmUrl: resolveSmp64WasmUrl(),
    wispUrl: resolveWispUrl(),
    klMirrorBase: resolveKlMirrorBase(),
    wasmModule: precompiledWasm,
    smpWasmModule: precompiledSmpWasm,
    smp64WasmModule: precompiledSmp64Wasm,
    wasm64: expectedWasm64,
    cpus: targetCpus,
    cpuSelection: cpuPlan.selection,
    ramMib: selectedRamMib,
    enableJit: enableKiritoJit,
    kiritoFeatures: kiritoFeatureOverrides,
    forceSwBc: forceSwBcTextures,
    profile: activeProfile,
    resetWorkspace: Boolean(resetWorkspace),
    branchSessionId,
  });
}

function syncWasmAbiUi() {
  const ui = computeWasmAbiToggleState({
    supported: wasm64Supported,
    wasm64: enableWasm64,
    active: activeWasm64Mode,
    ramMib: latestStats.ramMib || selectedRamMib,
    maxPages: activeWasmMemoryMaxPages,
  });
  if (elWasmAbiSwitch) {
    elWasmAbiSwitch.hidden = !ui.visible;
  }
  if (btnAbiWasm32) {
    const is32 = ui.activeAbi === "wasm32";
    btnAbiWasm32.classList.toggle("is-active", is32);
    btnAbiWasm32.setAttribute("aria-pressed", String(is32));
    btnAbiWasm32.title = ui.wasm32Title;
  }
  if (btnAbiWasm64) {
    const is64 = ui.activeAbi === "wasm64";
    btnAbiWasm64.classList.toggle("is-active", is64);
    btnAbiWasm64.setAttribute("aria-pressed", String(is64));
    btnAbiWasm64.disabled = ui.wasm64Disabled;
    btnAbiWasm64.title = ui.wasm64Title;
  }
  mipsHud?.setWasmAbiPlan({
    supported: wasm64Supported,
    wasm64: enableWasm64,
    active: activeWasm64Mode,
    activeRamMib: latestStats.ramMib || selectedRamMib,
    maxPages: activeWasmMemoryMaxPages,
  });
}

function handleWasmAbiChange(nextWasm64, { updateUrl = true, boot = true } = {}) {
  const want64 = Boolean(nextWasm64);
  if (want64 && !wasm64Supported) return;
  if (want64 === enableWasm64 && (!want64 || selectedRamMib > 2046)) {
    syncWasmAbiUi();
    return;
  }
  enableWasm64 = want64;
  if (enableWasm64) {
    selectedRamMib = selectedRamMib > 2046 ? selectedRamMib : WASM64_DEFAULT_RAM_MIB;
  } else if (selectedRamMib > 2046) {
    selectedRamMib = 512;
  }
  if (updateUrl && typeof window.history?.replaceState === "function") {
    const nextHref = applyWasmAbiToUrl(window.location.href, {
      wasm64: enableWasm64,
      ramMib: selectedRamMib,
    });
    window.history.replaceState(null, "", nextHref);
  }
  syncWasmAbiUi();
  mipsHud?.setRamPlan({
    selectedRamMib,
    activeRamMib: selectedRamMib,
    maxGuestRamMib: enableWasm64 ? Math.max(maxGuestRamMib, selectedRamMib) : Math.min(maxGuestRamMib, 2046),
    availableRamMibs,
    wasm64Supported,
  });
  if (boot) {
    void spawnBoot("instant");
  }
}

function handleRamSelectionChange(nextRamMib, { updateUrl = true, boot = true } = {}) {
  const raw = Math.floor(Number(nextRamMib) || 512);
  let clamped;
  if (raw > 2046) {
    if (!wasm64Supported) return;
    clamped = Math.min(12288, raw);
    enableWasm64 = true;
  } else {
    clamped = raw >= 2000 ? 2046 : raw >= 1024 ? 1024 : 512;
    if (clamped > maxGuestRamMib) return;
  }
  selectedRamMib = clamped;
  if (updateUrl && typeof window.history?.replaceState === "function") {
    const nextHref = applyWasmAbiToUrl(window.location.href, {
      wasm64: enableWasm64,
      ramMib: selectedRamMib,
    });
    window.history.replaceState(null, "", nextHref);
  }
  syncWasmAbiUi();
  mipsHud?.setRamPlan({
    selectedRamMib,
    activeRamMib: selectedRamMib,
    maxGuestRamMib: enableWasm64 ? Math.max(maxGuestRamMib, selectedRamMib) : maxGuestRamMib,
    availableRamMibs,
    wasm64Supported,
  });
  if (boot) {
    void spawnBoot("instant");
  }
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
  const knownSmpMeta =
    primaryBootInfo?.smpSnapshotCpusList?.length
      ? primaryBootInfo.smpSnapshotCpusList
      : knownSmpSnapshotCpusByProfile[activeProfile] ?? primaryBootInfo?.smpSnapshotCpus ?? 0;
  const knownSmpSnapCpus = Array.isArray(knownSmpMeta)
    ? (knownSmpMeta.includes(cpuPlan.effectiveVcpus)
        ? cpuPlan.effectiveVcpus
        : knownSmpMeta[knownSmpMeta.length - 1] || 0)
    : Number(knownSmpMeta || 0);
  const willSmp = cpuPlan.effectiveVcpus > 1 && sabAvailable;
  const useInstant = hasKnownSmpMeta
    ? canInstantBootCpuSelection(cpuPlan, knownSmpMeta)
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
    (ev) => {
      if (ev.target instanceof Element && ev.target.closest("button, a, input, [role='dialog']")) {
        return;
      }
      setFocusedVm(1, { focusTerminal: ev.pointerType !== "touch" });
    },
    { capture: true },
  );

  const syncMobileKbUi = (focused) => {
    if (!btnMobileKb) return;
    btnMobileKb.classList.toggle("is-active", Boolean(focused));
    btnMobileKb.setAttribute("aria-pressed", String(Boolean(focused)));
    btnMobileKb.setAttribute("aria-label", focused ? "Hide keyboard" : "Show keyboard");
    btnMobileKb.title = focused ? "Hide keyboard" : "Show keyboard";
  };

  elPanePrimary.addEventListener("focusin", () => {
    setFocusedVm(1, { focusTerminal: false });
    syncMobileKbUi(true);
  });

  elPanePrimary.addEventListener("focusout", () => {
    syncMobileKbUi(false);
  });

  if (btnTermCols) {
    btnTermCols.addEventListener("click", (ev) => {
      ev.stopPropagation();
      term?.setMinCols(0);
      syncTermColsBadge();
    });
  }

  if (btnMobileKb) {
    // Prevent pointerdown/mousedown on the keyboard icon from blurring the hidden
    // textarea before click checks whether the keyboard is currently open.
    btnMobileKb.addEventListener("pointerdown", (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
    });
    btnMobileKb.addEventListener("mousedown", (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
    });
    btnMobileKb.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const targetTerm = focusedVmId === 2 && forkOpen && forkTerm ? forkTerm : term;
      if (!targetTerm) return;
      const isFocused = Boolean(
        targetTerm._textarea && document.activeElement === targetTerm._textarea,
      );
      if (isFocused) {
        targetTerm.blur();
        syncMobileKbUi(false);
      } else {
        targetTerm.focus();
        syncMobileKbUi(true);
      }
    });
  }

  if (btnMobileFork) {
    btnMobileFork.addEventListener("click", () => {
      setMobileActionsOpen(false);
      void handleForkClick();
    });
  }

  if (btnMobileActions && elMobileActionsMenu) {
    btnMobileActions.addEventListener("click", (ev) => {
      ev.stopPropagation();
      setGpuPopoverOpen(false);
      setMobileActionsOpen(!mobileActionsOpen);
    });
    elMobileActionsMenu.addEventListener("click", (ev) => {
      const item = ev.target instanceof Element ? ev.target.closest("[data-proxy-btn]") : null;
      if (!item || item.disabled) return;
      const targetId = item.getAttribute("data-proxy-btn");
      setMobileActionsOpen(false);
      if (targetId) {
        document.getElementById(targetId)?.click();
      }
    });
    document.addEventListener("click", (ev) => {
      if (
        mobileActionsOpen &&
        ev.target instanceof Node &&
        !elMobileActionsWrap?.contains(ev.target)
      ) {
        setMobileActionsOpen(false);
      }
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && mobileActionsOpen) {
        setMobileActionsOpen(false);
      }
    });
  }

  let viewportResizeTimer = null;
  const scheduleViewportRefit = () => {
    if (viewportResizeTimer !== null) clearTimeout(viewportResizeTimer);
    viewportResizeTimer = setTimeout(() => {
      viewportResizeTimer = null;
      refitAllTerminals();
    }, 80);
  };
  window.addEventListener("resize", scheduleViewportRefit, { passive: true });
  window.addEventListener("orientationchange", scheduleViewportRefit, { passive: true });
  if (window.visualViewport) {
    window.visualViewport.addEventListener("resize", scheduleViewportRefit, { passive: true });
  }

  elPaneFork.addEventListener(
    "pointerdown",
    (ev) => {
      if (ev.target instanceof Element && ev.target.closest("button, a, input, #btn-close-fork")) {
        return;
      }
      setFocusedVm(2, { focusTerminal: ev.pointerType !== "touch" });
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

  if (btnExpandGpuCanvas) {
    btnExpandGpuCanvas.addEventListener("click", () => {
      setGpuCanvasExpanded(!gpuCanvasExpanded);
    });
  }

  if (btnLockMouseGpuCanvas) {
    btnLockMouseGpuCanvas.addEventListener("click", () => {
      toggleGpuPointerLock();
    });
  }

  if (btnFullscreenGpuCanvas) {
    btnFullscreenGpuCanvas.addEventListener("click", () => {
      toggleGpuCanvasFullscreen();
    });
  }

  document.addEventListener("fullscreenchange", syncGpuFullscreenState);
  document.addEventListener("webkitfullscreenchange", syncGpuFullscreenState);
  document.addEventListener("pointerlockchange", syncGpuPointerLockState);
  document.addEventListener("webkitpointerlockchange", syncGpuPointerLockState);
  document.addEventListener("pointerlockerror", syncGpuPointerLockState);
  document.addEventListener("webkitpointerlockerror", syncGpuPointerLockState);
  renderGpuDisplayControls();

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
    term?.setHidden(hidden);
    forkTerm?.setHidden(hidden);
    worker?.postMessage({ type: "visibility", hidden });
    forkWorker?.postMessage({ type: "visibility", hidden });
    if (hidden) {
      maybeAutoSaveWorkspace("visibilitychange");
    }
  });

  window.addEventListener("pagehide", () => {
    maybeAutoSaveWorkspace("pagehide");
    if (worker) {
      try {
        worker.postMessage({
          type: "branch-clear",
          requestId: 0,
          sessionPrefix: branchSessionId,
        });
      } catch {
        // Ignore teardown message error.
      }
    }
  });

  if (btnColdBoot) {
    btnColdBoot.addEventListener("click", () => {
      void spawnBoot("cold");
    });
  }

  const handleProfileSwitch = (nextProfile) => {
    const normalized = normalizePlaygroundProfile(nextProfile);
    if (normalized === PLAYGROUND_PROFILE.WIN11) {
      if (activeProfile !== PLAYGROUND_PROFILE.WIN11) {
        stopPrimaryWorkerOnly("Switched to Windows 11 setup");
        win11VmStarted = false;
        win11LastBootRequest = null;
        win11ConsoleOpen = false;
      }
      applyProfileUi(PLAYGROUND_PROFILE.WIN11, { updateUrl: true });
      openWin11SetupView();
      return;
    }
    if (normalized === activeProfile && worker) return;
    if (activeProfile === PLAYGROUND_PROFILE.WIN11) {
      stopPrimaryWorkerOnly("Switched from Windows 11");
      win11VmStarted = false;
      win11LastBootRequest = null;
      win11ConsoleOpen = false;
      if (selectedRamMib > 2046 && !initialWasmAbi.wasm64) {
        enableWasm64 = false;
        selectedRamMib = 512;
      }
    }
    term?.setMinCols(0);
    syncTermColsBadge();
    applyProfileUi(normalized, { updateUrl: true });
    void spawnBoot("instant");
  };

  if (elSelectProfile) {
    elSelectProfile.addEventListener("change", () => {
      handleProfileSwitch(elSelectProfile.value);
    });
  }

  const handleWin11PrimaryFile = (file) => {
    if (!file) return;
    const res = classifyWin11ImageFile(file);
    if (!res.ok) {
      win11Config.error = res.error;
      renderWin11SetupUi();
      return;
    }
    win11Config.primaryFile = file;
    win11Config.primaryMeta = res;
    win11Config.error = "";
    renderWin11SetupUi();
  };

  const handleWin11VirtioFile = (file) => {
    if (!file) return;
    const res = classifyVirtioDriverFile(file);
    if (!res.ok) {
      win11Config.error = res.error;
      renderWin11SetupUi();
      return;
    }
    win11Config.virtioFile = file;
    win11Config.virtioMeta = res;
    win11Config.error = "";
    renderWin11SetupUi();
  };

  const wireDropzone = (zoneEl, inputEl, onFile) => {
    if (!zoneEl || !inputEl) return;
    zoneEl.addEventListener("click", (ev) => {
      if (ev.target instanceof Element && ev.target.closest("button, a")) return;
      inputEl.click();
    });
    zoneEl.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        inputEl.click();
      }
    });
    zoneEl.addEventListener("dragover", (ev) => {
      ev.preventDefault();
      zoneEl.classList.add("is-dragover");
    });
    zoneEl.addEventListener("dragleave", () => {
      zoneEl.classList.remove("is-dragover");
    });
    zoneEl.addEventListener("drop", (ev) => {
      ev.preventDefault();
      zoneEl.classList.remove("is-dragover");
      const file = ev.dataTransfer?.files?.[0] || null;
      if (file) onFile(file);
    });
    inputEl.addEventListener("change", () => {
      const file = inputEl.files?.[0] || null;
      if (file) onFile(file);
      inputEl.value = "";
    });
  };

  wireDropzone(elWin11DropPrimary, elWin11FilePrimary, handleWin11PrimaryFile);
  wireDropzone(elWin11DropVirtio, elWin11FileVirtio, handleWin11VirtioFile);

  if (btnWin11ClearPrimary) {
    btnWin11ClearPrimary.addEventListener("click", (ev) => {
      ev.stopPropagation();
      win11Config.primaryFile = null;
      win11Config.primaryMeta = null;
      win11Config.error = "";
      renderWin11SetupUi();
    });
  }
  if (btnWin11ClearVirtio) {
    btnWin11ClearVirtio.addEventListener("click", (ev) => {
      ev.stopPropagation();
      win11Config.virtioFile = null;
      win11Config.virtioMeta = null;
      win11Config.error = "";
      renderWin11SetupUi();
    });
  }

  for (const btn of win11RamPresetBtns) {
    btn.addEventListener("click", () => {
      win11Config.ramGb = clampWin11RamGb(btn.dataset.win11Ram);
      renderWin11SetupUi();
    });
  }
  if (elWin11RamInput) {
    const commitRamInput = () => {
      win11Config.ramGb = clampWin11RamGb(elWin11RamInput.value);
      renderWin11SetupUi();
    };
    elWin11RamInput.addEventListener("change", commitRamInput);
    elWin11RamInput.addEventListener("blur", commitRamInput);
  }
  for (const btn of win11CpuPresetBtns) {
    btn.addEventListener("click", () => {
      win11Config.cpus = normalizeWin11Vcpus(btn.dataset.win11Cpus, hostCoreCount);
      renderWin11SetupUi();
    });
  }
  for (const btn of win11ResPresetBtns) {
    btn.addEventListener("click", () => {
      win11Config.resolutionId = normalizeWin11Resolution(btn.dataset.win11Res).id;
      renderWin11SetupUi();
    });
  }
  if (elWin11NetToggle) {
    elWin11NetToggle.addEventListener("change", () => {
      win11Config.netEnabled = Boolean(elWin11NetToggle.checked);
      win11Config.error = "";
      renderWin11SetupUi();
    });
  }
  if (elWin11WispUrl) {
    elWin11WispUrl.addEventListener("input", () => {
      win11Config.customWispUrl = elWin11WispUrl.value;
      win11Config.error = "";
      renderWin11SetupUi();
    });
  }

  const launchWin11FromSetup = (mode) => {
    if (!wasm64Supported) {
      win11Config.error = "Wasm64 shared Memory64 and SharedArrayBuffer are required.";
      renderWin11SetupUi();
      return;
    }
    const plan = buildWin11ByoBootPlan({
      primaryFile: win11Config.primaryFile,
      virtioFile: win11Config.virtioFile,
      resumeOpfsDisk: win11Config.opfsDisks[0] || null,
      mode,
      ramGb: win11Config.ramGb,
      cpus: win11Config.cpus,
      resolutionId: win11Config.resolutionId,
      firmwareBaseUrl: resolveWin11FirmwareBaseUrl(),
      netEnabled: win11Config.netEnabled,
      customWispUrl: win11Config.customWispUrl,
      defaultWispUrl: resolveWin11DefaultWispUrl(),
      pageProtocol: window.location.protocol,
      hardwareConcurrency: hostCoreCount,
      resetDisk: false,
    });
    if (!plan.ok) {
      win11Config.error = plan.error;
      renderWin11SetupUi();
      return;
    }
    win11Config.error = "";
    void spawnBoot("cold", { win11Plan: plan });
  };

  if (btnWin11Boot) {
    btnWin11Boot.addEventListener("click", () => launchWin11FromSetup("boot"));
  }
  if (btnWin11Resume) {
    btnWin11Resume.addEventListener("click", () => launchWin11FromSetup("resume"));
  }
  if (btnWin11ResetDisk) {
    btnWin11ResetDisk.addEventListener("click", async () => {
      const target = win11Config.opfsDisks[0];
      if (!target) return;
      if (win11VmStarted && worker) {
        stopPrimaryWorkerOnly("Resetting Windows 11 OPFS disk");
        win11VmStarted = false;
      }
      await removeOpfsSyncDisk(target.fileName);
      await refreshWin11OpfsDisks();
    });
  }
  if (btnWin11Console) {
    btnWin11Console.addEventListener("click", () => {
      setWin11ConsoleOpen(!win11ConsoleOpen);
    });
  }
  if (btnWin11LockMouse) {
    btnWin11LockMouse.addEventListener("click", () => {
      toggleGpuPointerLock();
    });
  }
  if (btnWin11Fullscreen) {
    btnWin11Fullscreen.addEventListener("click", () => {
      toggleGpuCanvasFullscreen();
    });
  }
  if (btnWin11Restart) {
    btnWin11Restart.addEventListener("click", () => {
      if (win11LastBootRequest) {
        void spawnBoot("cold", { win11Plan: win11LastBootRequest });
      } else {
        openWin11SetupView();
      }
    });
  }
  if (btnWin11Setup) {
    btnWin11Setup.addEventListener("click", () => {
      openWin11SetupView();
    });
  }
  if (btnWin11Back) {
    btnWin11Back.addEventListener("click", () => {
      if (win11VmStarted && worker) {
        win11ViewState = "running";
        syncWin11ModeUi();
      }
    });
  }

  if (elGpuCanvasWrap) {
    let activePointerId = null;
    let lastX = 0;
    let lastY = 0;
    let inputFlushRaf = 0;

    const scheduleInputFlush = () => {
      if (!inputFlushRaf) {
        inputFlushRaf = requestAnimationFrame(() => {
          inputFlushRaf = 0;
          metalInputWriter.flush();
        });
      }
    };

    const canvasCoords = (ev) => {
      const canvasEl = elGpuCanvasWrap.querySelector("canvas") || elGpuCanvasWrap;
      const rect = canvasEl.getBoundingClientRect();
      const dpr = Math.min(3, Math.max(1, Number(window.devicePixelRatio) || 1));
      const x = (ev.clientX - rect.left) * dpr;
      const y = (ev.clientY - rect.top) * dpr;
      return { x, y, dpr };
    };

    const DOM_CODE_TO_LINUX_KEY = Object.freeze({
      Escape: 1, Digit1: 2, Digit2: 3, Digit3: 4, Digit4: 5, Digit5: 6, Digit6: 7,
      Digit7: 8, Digit8: 9, Digit9: 10, Digit0: 11, Minus: 12, Equal: 13, Backspace: 14,
      Tab: 15, KeyQ: 16, KeyW: 17, KeyE: 18, KeyR: 19, KeyT: 20, KeyY: 21, KeyU: 22,
      KeyI: 23, KeyO: 24, KeyP: 25, BracketLeft: 26, BracketRight: 27, Enter: 28,
      ControlLeft: 29, KeyA: 30, KeyS: 31, KeyD: 32, KeyF: 33, KeyG: 34, KeyH: 35,
      KeyJ: 36, KeyK: 37, KeyL: 38, Semicolon: 39, Quote: 40, Backquote: 41,
      ShiftLeft: 42, Backslash: 43, KeyZ: 44, KeyX: 45, KeyC: 46, KeyV: 47, KeyB: 48,
      KeyN: 49, KeyM: 50, Comma: 51, Period: 52, Slash: 53, ShiftRight: 54,
      AltLeft: 56, Space: 57, CapsLock: 58, F1: 59, F2: 60, F3: 61, F4: 62, F5: 63,
      F6: 64, F7: 65, F8: 66, F9: 67, F10: 68, F11: 87, F12: 88, ControlRight: 97,
      AltRight: 100, Home: 102, ArrowUp: 103, PageUp: 104, ArrowLeft: 105,
      ArrowRight: 106, End: 107, ArrowDown: 108, PageDown: 109, Insert: 110,
      Delete: 111, MetaLeft: 125, MetaRight: 126,
    });

    const canvasAbsTablet = (ev) => {
      const canvasEl = elGpuCanvasWrap.querySelector("canvas") || elGpuCanvasWrap;
      return computeCanvasAbsTablet(canvasEl, ev.clientX, ev.clientY);
    };

    const virtioInput = new VirtioInputSession((payload) => {
      if (isVirtioInputActive() && gpuCanvasVisible && worker) {
        worker.postMessage(payload);
      }
    });
    activeVirtioInputSession = virtioInput;
    let activeVirtioPointerId = null;

    elGpuCanvasWrap.addEventListener("contextmenu", (ev) => {
      if (isVirtioInputActive() && gpuCanvasVisible) {
        ev.preventDefault();
      }
    });

    elGpuCanvasWrap.addEventListener("pointerdown", (ev) => {
      if (isVirtioInputActive() && gpuCanvasVisible && worker) {
        if (activeVirtioPointerId !== null && activeVirtioPointerId !== ev.pointerId) {
          ev.preventDefault();
          return;
        }
        activeVirtioPointerId = ev.pointerId;
        elGpuCanvasWrap.focus({ preventScroll: true });
        if (gpuCanvasFullscreen && fullscreenAutoLockArmed && !isGpuPointerLocked()) {
          requestGpuPointerLock();
        }
        const locked = isGpuPointerLocked();
        if (!locked) {
          try {
            elGpuCanvasWrap.setPointerCapture(ev.pointerId);
          } catch {
            // Ignore capture failure.
          }
        }
        const { xAbs, yAbs } = locked ? virtioInput.getLockedPosition() : canvasAbsTablet(ev);
        virtioInput.handlePointerDown(xAbs, yAbs, ev.button, { locked });
        ev.preventDefault();
        return;
      }
      if (!metal3dInteractive) return;
      elGpuCanvasWrap.focus({ preventScroll: true });
      const { x, y } = canvasCoords(ev);
      const flags = eventModifierFlags(ev) | KMTL_INPUT_FLAG.RAW;
      metalInputWriter.pushButtonDown(ev.button, x, y, flags);
      if (ev.button === 0) {
        activePointerId = ev.pointerId;
        lastX = ev.clientX;
        lastY = ev.clientY;
        elGpuCanvasWrap.classList.add("is-dragging");
        try {
          elGpuCanvasWrap.setPointerCapture(ev.pointerId);
        } catch {
          // Ignore capture failure.
        }
      }
      ev.preventDefault();
    });

    elGpuCanvasWrap.addEventListener("pointermove", (ev) => {
      if (isVirtioInputActive() && gpuCanvasVisible && worker) {
        if (activeVirtioPointerId !== null && activeVirtioPointerId !== ev.pointerId) {
          return;
        }
        const locked = isGpuPointerLocked();
        if (locked) {
          const canvasEl = elGpuCanvasWrap.querySelector("canvas") || elGpuCanvasWrap;
          const { width, height } = getCanvasContentBox(canvasEl);
          const { xAbs, yAbs } = virtioInput.advancePointerLock(
            ev.movementX,
            ev.movementY,
            width,
            height,
          );
          virtioInput.handlePointerMove(xAbs, yAbs, ev.buttons, ev.button, { locked: true });
        } else {
          const { xAbs, yAbs } = canvasAbsTablet(ev);
          virtioInput.handlePointerMove(xAbs, yAbs, ev.buttons, ev.button);
        }
        return;
      }
      if (!metal3dInteractive) return;
      const samples =
        typeof ev.getCoalescedEvents === "function" ? ev.getCoalescedEvents() : null;
      const list = samples && samples.length > 0 ? samples : [ev];
      const modFlags = eventModifierFlags(ev);
      for (const sample of list) {
        const { x, y, dpr } = canvasCoords(sample);
        let dx = 0;
        let dy = 0;
        if (activePointerId === ev.pointerId) {
          dx = (sample.clientX - lastX) * dpr;
          dy = (sample.clientY - lastY) * dpr;
          lastX = sample.clientX;
          lastY = sample.clientY;
        }
        metalInputWriter.pushPointerMove(
          x,
          y,
          dx,
          dy,
          modFlags | KMTL_INPUT_FLAG.RAW,
        );
      }
      scheduleInputFlush();
    });

    const endPointer = (ev, isCancel = false) => {
      if (isVirtioInputActive() && gpuCanvasVisible && worker) {
        if (activeVirtioPointerId !== null && activeVirtioPointerId !== ev.pointerId) {
          return;
        }
        activeVirtioPointerId = null;
        const locked = isGpuPointerLocked();
        if (!locked) {
          try {
            elGpuCanvasWrap.releasePointerCapture(ev.pointerId);
          } catch {
            // Ignore capture release failure.
          }
        }
        const { xAbs, yAbs } = locked ? virtioInput.getLockedPosition() : canvasAbsTablet(ev);
        if (isCancel) {
          virtioInput.releaseAllButtons(xAbs, yAbs);
        } else {
          virtioInput.handlePointerUp(xAbs, yAbs, ev.button, { locked });
        }
        return;
      }
      if (!metal3dInteractive && activePointerId === null) return;
      const { x, y } = canvasCoords(ev);
      metalInputWriter.pushButtonUp(ev.button, x, y, eventModifierFlags(ev));
      if (activePointerId === ev.pointerId) {
        activePointerId = null;
        elGpuCanvasWrap.classList.remove("is-dragging");
        try {
          elGpuCanvasWrap.releasePointerCapture(ev.pointerId);
        } catch {
          // Ignore capture release failure.
        }
      }
    };
    elGpuCanvasWrap.addEventListener("pointerup", (ev) => endPointer(ev, false));
    elGpuCanvasWrap.addEventListener("pointercancel", (ev) => {
      endPointer(ev, true);
      if (metal3dInteractive) {
        metalInputWriter.releaseAllOnFocusOut(true);
      }
    });
    elGpuCanvasWrap.addEventListener("lostpointercapture", (ev) => {
      if (isVirtioInputActive() && gpuCanvasVisible && worker) {
        if (activeVirtioPointerId === null || activeVirtioPointerId === ev.pointerId) {
          activeVirtioPointerId = null;
          virtioInput.releaseAllButtons();
        }
      }
    });

    elGpuCanvasWrap.addEventListener(
      "wheel",
      (ev) => {
        if (isVirtioInputActive() && gpuCanvasVisible && worker) {
          ev.preventDefault();
          const dy = ev.deltaY === 0 ? 0 : ev.deltaY > 0 ? -1 : 1;
          const dx = ev.deltaX === 0 ? 0 : ev.deltaX > 0 ? 1 : -1;
          worker.postMessage({ type: "virtio-input-scroll", dx, dy });
          return;
        }
        if (!metal3dInteractive) return;
        ev.preventDefault();
        const { x, y } = canvasCoords(ev);
        const scale = ev.deltaMode === 1 ? 16 : ev.deltaMode === 2 ? 120 : 1;
        const dx = Math.max(-480, Math.min(480, ev.deltaX * scale));
        const dy = Math.max(-480, Math.min(480, ev.deltaY * scale));
        const flags =
          eventModifierFlags(ev) |
          (ev.deltaMode === 0 ? KMTL_INPUT_FLAG.PRECISE : 0);
        metalInputWriter.pushScroll(dx, dy, x, y, flags);
        scheduleInputFlush();
      },
      { passive: false },
    );

    elGpuCanvasWrap.addEventListener("dblclick", (ev) => {
      if (!metal3dInteractive) return;
      ev.preventDefault();
      metalInputWriter.pushSyntheticKeyTap(charToHidCode("r"));
    });

    elGpuCanvasWrap.addEventListener("keydown", (ev) => {
      if (isVirtioInputActive() && gpuCanvasVisible && worker) {
        const linuxCode = DOM_CODE_TO_LINUX_KEY[ev.code];
        if (!linuxCode) return;
        if ((ev.metaKey || ev.ctrlKey) && (ev.code === "KeyR" || ev.code === "KeyI")) {
          return;
        }
        ev.preventDefault();
        ev.stopPropagation();
        virtioInput.handleKeyDown(linuxCode, ev.repeat);
        return;
      }
      if (!metal3dInteractive) return;
      const hid = domCodeToHid(ev.code);
      if (!hid) return;
      // Allow browser reload/devtools shortcuts with Ctrl/Meta.
      if ((ev.metaKey || ev.ctrlKey) && (ev.code === "KeyR" || ev.code === "KeyI")) {
        return;
      }
      ev.preventDefault();
      ev.stopPropagation();
      metalInputWriter.pushKeyDown(hid, eventModifierFlags(ev));
    });

    elGpuCanvasWrap.addEventListener("keyup", (ev) => {
      if (isVirtioInputActive() && gpuCanvasVisible && worker) {
        const linuxCode = DOM_CODE_TO_LINUX_KEY[ev.code];
        if (!linuxCode) return;
        ev.preventDefault();
        ev.stopPropagation();
        virtioInput.handleKeyUp(linuxCode);
        return;
      }
      if (!metal3dInteractive) return;
      const hid = domCodeToHid(ev.code);
      if (!hid) return;
      ev.preventDefault();
      ev.stopPropagation();
      metalInputWriter.pushKeyUp(hid, eventModifierFlags(ev));
    });

    elGpuCanvasWrap.addEventListener("blur", () => {
      activePointerId = null;
      activeVirtioPointerId = null;
      elGpuCanvasWrap.classList.remove("is-dragging");
      virtioInput.releaseAll();
      if (metal3dInteractive) {
        metalInputWriter.releaseAllOnFocusOut(true);
      }
    });

    window.addEventListener("blur", () => {
      activePointerId = null;
      activeVirtioPointerId = null;
      elGpuCanvasWrap.classList.remove("is-dragging");
      virtioInput.releaseAll();
      if (metal3dInteractive) {
        metalInputWriter.releaseAllOnFocusOut(true);
      }
    });

    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        activeVirtioPointerId = null;
        virtioInput.releaseAll();
        if (metal3dInteractive) {
          activePointerId = null;
          elGpuCanvasWrap.classList.remove("is-dragging");
          metalInputWriter.releaseAllOnFocusOut(true);
        }
      }
    });

    const releaseInputOnFullscreenExit = () => {
      if (!getActiveFullscreenElement()) {
        activeVirtioPointerId = null;
        virtioInput.releaseAll();
      }
    };
    const releasePointerIdOnLockExit = () => {
      if (!isGpuPointerLocked()) {
        activeVirtioPointerId = null;
      }
    };
    document.addEventListener("fullscreenchange", releaseInputOnFullscreenExit);
    document.addEventListener("webkitfullscreenchange", releaseInputOnFullscreenExit);
    document.addEventListener("pointerlockchange", releasePointerIdOnLockExit);
    document.addEventListener("webkitpointerlockchange", releasePointerIdOnLockExit);

    if (typeof ResizeObserver === "function") {
      let resizeDebounce = null;
      let lastObservedW = 0;
      let lastObservedH = 0;
      const gpuRo = new ResizeObserver((entries) => {
        if (!gpuCanvasVisible) return;
        layoutGpuCanvasElement();
        if (isVirtioInputActive()) return;
        const rect = entries?.[0]?.contentRect;
        if (rect) {
          const w = Math.round(rect.width);
          const h = Math.round(rect.height);
          if (Math.abs(w - lastObservedW) < 4 && Math.abs(h - lastObservedH) < 4) {
            return;
          }
          lastObservedW = w;
          lastObservedH = h;
        }
        if (resizeDebounce !== null) clearTimeout(resizeDebounce);
        resizeDebounce = setTimeout(() => {
          resizeDebounce = null;
          syncGpuCanvasGeometryToWorker(false);
        }, 120);
      });
      gpuRo.observe(elGpuCanvasWrap);
    }
    window.addEventListener("resize", () => {
      if (gpuCanvasVisible) {
        layoutGpuCanvasElement();
        if (!isVirtioInputActive()) {
          syncGpuCanvasGeometryToWorker(false);
        }
      }
    });
  }

  if (elGpuCanvasControls) {
    elGpuCanvasControls.addEventListener("click", (ev) => {
      const btn = ev.target instanceof Element ? ev.target.closest("[data-kido3d-key]") : null;
      if (!btn || !metal3dInteractive) return;
      const key = btn.getAttribute("data-kido3d-key");
      const hid = charToHidCode(key);
      if (hid) {
        metalInputWriter.pushSyntheticKeyTap(hid);
      }
    });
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
      let cmd = chip.dataset.cmd;
      if (!cmd) return;
      const shouldFocus = !isCoarsePointer();
      const targetTerm = focusedVmId === 2 && forkOpen && forkReady ? forkTerm : term;
      const reqMinCols = Number(chip.dataset.minCols || 0);
      if (targetTerm && typeof targetTerm.setMinCols === "function") {
        targetTerm.setMinCols(reqMinCols > 0 ? reqMinCols : 0);
        if (targetTerm === term) {
          syncTermColsBadge();
        }
      }
      // Adapt EMLX PlayDemo.julia() dimensions directly to narrow terminals.
      if (cmd === "PlayDemo.julia()" && targetTerm && targetTerm.cols > 0 && targetTerm.cols < 74) {
        const w = Math.max(32, targetTerm.cols - 2);
        const h = Math.max(12, Math.min(24, targetTerm.rows - 5));
        cmd = `PlayDemo.julia(width: ${w}, height: ${h})`;
      }
      if (focusedVmId === 2 && forkOpen && forkReady) {
        sendForkInput(`${cmd}\r`);
        if (shouldFocus && forkTerm) forkTerm.focus();
      } else {
        sendPrimaryInput(`${cmd}\r`);
        if (shouldFocus && term) term.focus();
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
    onSelectRam: (ram) => handleRamSelectionChange(ram),
    onSelectWasmAbi: (use64) => handleWasmAbiChange(use64),
    onVisibilityChange: () => {
      requestAnimationFrame(() => {
        refitAllTerminals();
      });
    },
  });
  mipsHud.setCpuPlan(cpuPlan, cpuPlan.effectiveVcpus, cpuPlan.effectiveVcpus > 1 && sabAvailable);
  mipsHud.setRamPlan({
    selectedRamMib,
    activeRamMib: selectedRamMib,
    maxGuestRamMib,
    availableRamMibs,
    wasm64Supported,
  });
  syncWasmAbiUi();
  if (btnAbiWasm32) {
    btnAbiWasm32.addEventListener("click", () => handleWasmAbiChange(false));
  }
  if (btnAbiWasm64) {
    btnAbiWasm64.addEventListener("click", () => handleWasmAbiChange(true));
  }
  mipsHud.setVisible(false);

  if (btnToggleForkTree) {
    btnToggleForkTree.addEventListener("click", () => {
      setForkTreeVisible(!forkTreeVisible);
    });
  }
  if (btnTreeCollapse) {
    btnTreeCollapse.addEventListener("click", () => {
      setForkTreeVisible(false);
    });
  }
  if (btnTreeSnapshot) {
    btnTreeSnapshot.addEventListener("click", () => {
      void handleTreeSnapshotClick();
    });
  }
  if (btnTreeFork) {
    btnTreeFork.addEventListener("click", () => {
      void handleTreeForkClick();
    });
  }
  if (elInputBranchName) {
    elInputBranchName.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        void handleTreeForkClick();
      }
    });
  }
  if (btnDemoDivergent) {
    btnDemoDivergent.addEventListener("click", () => {
      void handleDemoDivergentUniversesClick();
    });
  }
  if (btnTreeVerify) {
    btnTreeVerify.addEventListener("click", () => {
      handleTreeVerifyClick();
    });
  }
  if (btnCopyBench) {
    btnCopyBench.addEventListener("click", () => {
      void handleCopyBenchmarkClick();
    });
  }
  setForkTreeVisible(window.innerWidth >= 1120);
  renderForkTree();
  renderTelemetryStrip();

  // Expose minimal read-only telemetry and input bridge for automated E2E verification.
  window.__kidoPlay = {
    sendInput: (text) => sendPrimaryInput(String(text)),
    sendForkInput: (text) => sendForkInput(String(text)),
    getTranscript: () => primaryTranscriptRing.toString(),
    getForkTranscript: () => forkTranscriptRing.toString(),
    getTerminalInfo: () => ({
      engine: "libghostty-vt",
      version: term?.vtVersion || null,
      cols: term?.cols || 0,
      rows: term?.rows || 0,
      screenText: term ? term.serializeScreen() : "",
      selection: term ? term.getSelection() : "",
    }),
    getForkTerminalInfo: () =>
      forkTerm
        ? {
            engine: "libghostty-vt",
            version: forkTerm.vtVersion || null,
            cols: forkTerm.cols || 0,
            rows: forkTerm.rows || 0,
            screenText: forkTerm.serializeScreen(),
            selection: forkTerm.getSelection(),
          }
        : null,
    writeTerminalLocal: (text) => {
      if (term) term.write(String(text));
    },
    runJitTableSelfTest: () => requestPrimaryWorker({ type: "jit-self-test" }),
    getStats: () => ({
      ...latestStats,
      profile: activeProfile,
      cpuPlan: { ...cpuPlan },
      sabAvailable,
      hostCoreCount,
      hudVisible: Boolean(mipsHud?.visible),
      forkTreeVisible,
      branchCount: forkTree.size(),
      activeBranchId: forkTree.activeBranchId,
      activeBranchName: forkTree.getActiveBranch()?.name || ROOT_BRANCH_ID,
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
    getForkTree: () => {
      const layout = computeForkTreeLayout(forkTree);
      return {
        activeBranchId: forkTree.activeBranchId,
        totalOpfsBytes: forkTree.getTotalOpfsBytes(),
        rows: layout.rows.map((r) => ({
          id: r.id,
          name: r.name,
          parentId: r.parentId,
          depth: r.depth,
          row: r.row,
          lane: r.lane,
          isActive: r.isActive,
          dirty: r.branch.dirty,
          forkMs: r.branch.forkMs,
          lastRestoreMs: r.branch.lastRestoreMs,
          snapshotBytes: r.branch.snapshotBytes,
          opfsBytes: r.branch.opfsBytes,
          cowDeltaBytes: r.branch.cowDeltaBytes,
          persisted: r.branch.persisted,
          hasVtSnapshot: Boolean(r.branch.vtSnapshot instanceof Uint8Array && r.branch.vtSnapshot.byteLength > 0),
          vtSnapshotBytes: r.branch.vtSnapshot instanceof Uint8Array ? r.branch.vtSnapshot.byteLength : 0,
        })),
      };
    },
    getBenchmarkMarkdown: () => formatBenchmarkMarkdown(buildTelemetrySnapshot()),
    getWasm64State: () => ({
      supported: wasm64Supported,
      requested: enableWasm64,
      active: activeWasm64Mode,
      maxPages: activeWasmMemoryMaxPages,
      ramMib: latestStats.ramMib,
      maxGuestRamMib,
    }),
    setWasm64: (enabled) => handleWasmAbiChange(Boolean(enabled)),
    captureRawSnapshot: (compression = "zstd") =>
      requestPrimaryWorker({
        type: "capture-snapshot",
        purpose: "snapshot",
        compression,
      }),
    getGpuCanvasState: () => ({
      ...gpuCanvasState,
      visible: gpuCanvasVisible,
      expanded: gpuCanvasExpanded,
      fullscreen: gpuCanvasFullscreen,
      pointerLocked: gpuPointerLocked,
      hideHostCursor: Boolean(elGpuCanvasWrap?.classList.contains("is-guest-cursor")),
    }),
    getCanvasLayout: () => getGpuCanvasLayoutSummary(),
    setDisplayExpanded: (expanded) => setGpuCanvasExpanded(expanded),
    toggleFullscreen: () => toggleGpuCanvasFullscreen(),
    togglePointerLock: () => toggleGpuPointerLock(),
    setFocusedVm: (vmId) => setFocusedVm(vmId),
    setProfile: (profile) => handleProfileSwitch(profile),
    setCpus: (sel) => handleCpuSelectionChange(sel),
    setHudVisible: (visible) => mipsHud?.setVisible(visible),
    setForkTreeVisible: (visible) => setForkTreeVisible(visible),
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
    snapshotBranch: () => handleTreeSnapshotClick(),
    forkBranch: (name) => handleTreeForkClick(name),
    switchBranch: (id) => handleBranchSwitchClick(id),
    deleteBranch: (id) => handleBranchDeleteClick(id),
    runDivergentDemo: () => handleDemoDivergentUniversesClick(),
  };

  window.__kidoWin11 = {
    getState: () => ({
      profile: activeProfile,
      viewState: win11ViewState,
      vmStarted: win11VmStarted,
      consoleOpen: win11ConsoleOpen,
      ramGb: win11Config.ramGb,
      cpus: win11Config.cpus,
      resolutionId: win11Config.resolutionId,
      netEnabled: win11Config.netEnabled,
      customWispUrl: win11Config.customWispUrl,
      primaryFileName: win11Config.primaryMeta?.name || null,
      virtioFileName: win11Config.virtioMeta?.name || null,
      opfsDisks: win11Config.opfsDisks.map((d) => ({ ...d })),
    }),
    openSetup: () => openWin11SetupView(),
    setConsoleOpen: (open) => setWin11ConsoleOpen(open),
  };

  const initial = resolveInitialUrlConfig(window.location.search, window.location.pathname);
  applyProfileUi(initial.profile, { updateUrl: false });
  if (initial.profile === PLAYGROUND_PROFILE.WIN11) {
    const autoBootLocalManifest =
      enableUefiLocal && isLoopbackHost(window.location.hostname);
    if (autoBootLocalManifest) {
      void spawnBoot("cold");
    } else {
      openWin11SetupView();
    }
  } else {
    void spawnBoot(initial.bootMode);
  }
}

void bootUi();
