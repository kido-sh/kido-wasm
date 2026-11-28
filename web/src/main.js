import { Terminal, init as initGhostty } from "ghostty-web";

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

const elApp = document.getElementById("app");
const elStage = document.getElementById("stage");
const elStatMips = document.getElementById("stat-mips");
const elStatChunks = document.getElementById("stat-chunks");
const elStatCache = document.getElementById("stat-cache");
const elSnapStatus = document.getElementById("snap-status");
const elSnapPill = document.getElementById("snap-pill");
const btnDownloadSnap = document.getElementById("btn-download-snap");

const elPanePrimary = document.getElementById("pane-primary");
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

const btnSnapshot = document.getElementById("btn-snapshot");
const btnRestore = document.getElementById("btn-restore");
const btnFork = document.getElementById("btn-fork");
const btnReset = document.getElementById("btn-reset");
const btnColdBoot = document.getElementById("btn-cold-boot");
const cmdChips = Array.from(document.querySelectorAll(".chip"));

let wasmModulePromise = null;

let term = null;
let resizeObserver = null;
let resizeTimer = null;
let worker = null;
let decoder = new TextDecoder("utf-8", { fatal: false });
let vmReady = false;
let bootGeneration = 0;
let transcript = "";
let primaryBootInfo = null;
let savedSnapshot = null;
let vmOpInFlight = null;
let snapNoticeTimer = null;
let nextRequestId = 1;
const pendingWorkerRequests = new Map();

let forkTerm = null;
let forkResizeObserver = null;
let forkResizeTimer = null;
let forkWorker = null;
let forkDecoder = new TextDecoder("utf-8", { fatal: false });
let forkOpen = false;
let forkReady = false;
let forkGeneration = 0;
let forkTranscript = "";
let activePane = "primary";

let latestStats = {
  ready: false,
  mode: "instant",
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
  lastForkCaptureMs: 0,
  lastForkBootMs: 0,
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
  snapshotBytes: 0,
  ramMib: 0,
};

function sanitizeTerminalText(str) {
  return String(str).replace(/[\u0000-\u001f\u007f-\u009f]/g, "");
}

const PROD_ASSETS_ORIGIN = "https://assets.play.kido.sh";
const PROD_ASSETS_BASE = `${PROD_ASSETS_ORIGIN}/r3/`;
const PROD_WISP_URL = "wss://wisp.play.kido.sh/";
const PROD_KL_MIRROR_BASE = "https://kl.kido.sh/";

function isTrustedAssetsOrigin(origin) {
  return origin === window.location.origin || origin === PROD_ASSETS_ORIGIN;
}

function resolveAssetsBase() {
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
  const envBase = import.meta.env.VITE_ASSETS_BASE;
  if (typeof envBase === "string" && envBase.length > 0) {
    return envBase.endsWith("/") ? envBase : `${envBase}/`;
  }
  const host = window.location.hostname.toLowerCase();
  if (host === "play.kido.sh" || host.endsWith(".pages.dev")) {
    return PROD_ASSETS_BASE;
  }
  return new URL("./vm/", window.location.href).href;
}

function resolveWasmUrl() {
  return new URL("./kido_wasm_entry.wasm", window.location.href).href;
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

function formatMiB(bytes) {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatMs(ms) {
  const rounded = Math.max(1, Math.round(Number(ms) || 0));
  return `${rounded} ms`;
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

function createGhosttyTerminal() {
  return new Terminal({
    cursorBlink: true,
    cursorStyle: "block",
    fontSize: 13.5,
    fontFamily: 'ui-monospace, "SF Mono", Menlo, Consolas, monospace',
    scrollback: 5000,
    convertEol: false,
    theme: KIDO_THEME,
  });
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

  term = createGhosttyTerminal();
  term.open(elTerminal);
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
  forkTerm = createGhosttyTerminal();
  forkTerm.open(elTerminalFork);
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

function setActivePane(pane) {
  const next = pane === "fork" && forkOpen ? "fork" : "primary";
  activePane = next;
  elPanePrimary.classList.toggle("is-active", next === "primary");
  elPaneFork.classList.toggle("is-active", next === "fork");
  if (next === "fork" && forkTerm) {
    forkTerm.focus();
  } else if (next === "primary" && term) {
    term.focus();
  }
}

function updateActionButtons() {
  const busy = vmOpInFlight !== null;
  const canOperate = vmReady && !busy;
  btnSnapshot.disabled = !canOperate;
  btnFork.disabled = !canOperate || !primaryBootInfo;
  btnRestore.disabled = !canOperate || !savedSnapshot;

  btnSnapshot.textContent = vmOpInFlight === "snapshot" ? "Saving..." : "Snapshot";
  btnRestore.textContent = vmOpInFlight === "restore" ? "Restoring..." : "Restore";
  btnFork.textContent = vmOpInFlight === "fork" ? "Forking..." : "Fork";

  if (!savedSnapshot) {
    btnRestore.title = "Take a snapshot first";
  } else {
    btnRestore.title = `Roll back VM 1 to saved checkpoint (${formatMiB(savedSnapshot.bytesLen)})`;
  }

  btnDownloadSnap.hidden = !savedSnapshot;
  btnDownloadSnap.disabled = busy || !savedSnapshot;
  setChipsEnabled(vmReady || forkReady);
}

function renderSavedSnapshotPill() {
  if (snapNoticeTimer !== null) {
    clearTimeout(snapNoticeTimer);
    snapNoticeTimer = null;
  }
  elSnapPill.classList.remove("is-error", "is-ok");
  if (!savedSnapshot) {
    elSnapStatus.hidden = true;
    elSnapPill.textContent = "";
    return;
  }
  elSnapStatus.hidden = false;
  elSnapPill.classList.add("is-ok");
  elSnapPill.textContent = `Snap ${formatMs(savedSnapshot.captureMs)} (${formatMiB(savedSnapshot.bytesLen)})`;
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
  elOverlayForkSub.textContent = "Close this pane or retry Fork";
  elOverlayForkError.textContent = message;
  elOverlayForkError.hidden = false;
  elOverlayFork.classList.remove("is-hidden");
}

function appendPrimaryTranscript(str) {
  transcript += str;
  if (transcript.length > 131072) {
    transcript = transcript.slice(transcript.length - 65536);
  }
}

function appendForkTranscript(str) {
  forkTranscript += str;
  if (forkTranscript.length > 131072) {
    forkTranscript = forkTranscript.slice(forkTranscript.length - 65536);
  }
}

function sendPrimaryInput(str) {
  if (!worker || !vmReady || !str) return;
  const bytes = encoder.encode(str);
  worker.postMessage({ type: "input", data: bytes }, [bytes.buffer]);
}

function sendForkInput(str) {
  if (!forkWorker || !forkReady || !str) return;
  const bytes = encoder.encode(str);
  forkWorker.postMessage({ type: "input", data: bytes }, [bytes.buffer]);
}

function rejectPendingRequests(reason) {
  for (const [, entry] of pendingWorkerRequests) {
    entry.reject(new Error(reason));
  }
  pendingWorkerRequests.clear();
}

function requestPrimaryWorker(payload, transfer = []) {
  if (!worker) {
    return Promise.reject(new Error("VM 1 worker is not active"));
  }
  const requestId = nextRequestId++;
  const gen = bootGeneration;
  return new Promise((resolve, reject) => {
    pendingWorkerRequests.set(requestId, { resolve, reject, gen });
    worker.postMessage({ ...payload, requestId }, transfer);
  });
}

function teardownForkWorkerOnly() {
  if (forkWorker) {
    forkWorker.onmessage = null;
    forkWorker.onerror = null;
    forkWorker.terminate();
    forkWorker = null;
  }
  forkReady = false;
}

function closeFork() {
  forkGeneration++;
  teardownForkWorkerOnly();
  disposeForkTerminal();
  forkOpen = false;
  forkTranscript = "";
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
    snapshotBytes: 0,
    ramMib: 0,
  };
  elForkLatency.textContent = "";
  elForkMeta.textContent = "";
  elPaneFork.hidden = true;
  elStage.classList.remove("is-split");
  elApp.classList.remove("is-split");
  setActivePane("primary");
  updateActionButtons();
  requestAnimationFrame(() => {
    fitTerminalInstance(term, elTerminal);
    if (term) term.focus();
  });
}

function openSplitPaneUi() {
  forkOpen = true;
  forkStats.open = true;
  elPaneFork.hidden = false;
  elStage.classList.add("is-split");
  elApp.classList.add("is-split");
  recreateForkTerminal();
  requestAnimationFrame(() => {
    refitAllTerminals();
  });
}

async function handleSnapshotClick() {
  if (!vmReady || vmOpInFlight !== null || !worker) return null;
  const gen = bootGeneration;
  vmOpInFlight = "snapshot";
  updateActionButtons();
  try {
    const res = await requestPrimaryWorker({
      type: "capture-snapshot",
      purpose: "snapshot",
      compression: LIVE_SNAPSHOT_COMPRESSION,
    });
    if (gen !== bootGeneration) return null;
    savedSnapshot = {
      bytes: res.data instanceof Uint8Array ? res.data : new Uint8Array(res.data),
      captureMs: res.captureMs,
      bytesLen: res.snapshotBytes,
      createdAt: Date.now(),
    };
    latestStats.lastSnapshotMs = res.captureMs;
    renderSavedSnapshotPill();
    return {
      captureMs: res.captureMs,
      snapshotBytes: res.snapshotBytes,
    };
  } catch (err) {
    if (gen !== bootGeneration) return null;
    const msg = err instanceof Error ? err.message : String(err);
    const shortMsg = msg.includes("VirtIO-Metal")
      ? "GPU busy: wait for Metal task"
      : `Snapshot failed: ${msg.slice(0, 64)}`;
    showInlineSnapshotNotice(shortMsg, true);
    return null;
  } finally {
    if (gen === bootGeneration) {
      vmOpInFlight = null;
      updateActionButtons();
      if (activePane === "primary" && term) term.focus();
    }
  }
}

async function handleRestoreClick() {
  if (!vmReady || !savedSnapshot || vmOpInFlight !== null || !worker) return null;
  const gen = bootGeneration;
  vmOpInFlight = "restore";
  vmReady = false;
  updateActionButtons();
  try {
    // Keep savedSnapshot intact so the user can roll back to this checkpoint repeatedly.
    const snapCopy = savedSnapshot.bytes.slice();
    const res = await requestPrimaryWorker(
      {
        type: "restore-snapshot",
        snapshotBytes: snapCopy,
      },
      [snapCopy.buffer],
    );
    if (gen !== bootGeneration) return null;
    vmReady = true;
    decoder = new TextDecoder("utf-8", { fatal: false });
    latestStats.ready = true;
    latestStats.lastRestoreMs = res.restoreMs;
    latestStats.fetchedChunks = res.fetchedChunks || 0;
    latestStats.fetchedBytes = res.fetchedBytes || 0;
    latestStats.dirtyBlocks = res.dirtyBlocks || 0;

    elPanePrimaryBadge.textContent = `Restored ${formatMs(res.restoreMs)}`;
    elPanePrimaryBadge.hidden = false;

    const safePrompt = sanitizeTerminalText(res.prompt || primaryBootInfo?.prompt || "# ");
    const banner =
      `\r\n\x1b[38;2;248;196;70m[kido]\x1b[0m ` +
      `\x1b[38;2;163;159;152mrestored snapshot in ${formatMs(res.restoreMs)}\x1b[0m\r\n` +
      safePrompt;
    if (term) {
      term.write(banner);
    }
    appendPrimaryTranscript(banner);
    setActivePane("primary");
    return {
      restoreMs: res.restoreMs,
      snapshotBytes: res.snapshotBytes,
    };
  } catch (err) {
    if (gen !== bootGeneration) return null;
    const msg = err instanceof Error ? err.message : String(err);
    showError(`Restore failed: ${msg}`);
    return null;
  } finally {
    if (gen === bootGeneration) {
      vmOpInFlight = null;
      updateActionButtons();
    }
  }
}

async function handleForkClick() {
  if (!vmReady || !primaryBootInfo || vmOpInFlight !== null || !worker) return null;
  const primaryGen = bootGeneration;
  const myForkGen = ++forkGeneration;
  const tForkStart = performance.now();

  vmOpInFlight = "fork";
  updateActionButtons();

  let captured;
  try {
    captured = await requestPrimaryWorker({
      type: "capture-snapshot",
      purpose: "fork",
      compression: LIVE_SNAPSHOT_COMPRESSION,
    });
  } catch (err) {
    if (primaryGen === bootGeneration) {
      vmOpInFlight = null;
      updateActionButtons();
      const msg = err instanceof Error ? err.message : String(err);
      const shortMsg = msg.includes("VirtIO-Metal")
        ? "GPU busy: wait for Metal task"
        : `Fork failed: ${msg.slice(0, 64)}`;
      showInlineSnapshotNotice(shortMsg, true);
    }
    return null;
  }

  if (primaryGen !== bootGeneration || myForkGen !== forkGeneration) {
    return null;
  }

  const snapBytes =
    captured.data instanceof Uint8Array ? captured.data : new Uint8Array(captured.data);
  const captureMs = Number(captured.captureMs || 0);
  const snapshotBytesLen = snapBytes.byteLength;

  // Cleanly replace any existing VM 2 worker so repeated Fork clicks never leak memory.
  teardownForkWorkerOnly();
  forkTranscript = "";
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
    snapshotBytes: snapshotBytesLen,
    ramMib: 0,
  };
  elForkLatency.textContent = "Forking...";
  elForkMeta.textContent = "";

  openSplitPaneUi();
  showForkOverlay(
    "Booting forked Darwin VM...",
    `Captured ${formatMiB(snapshotBytesLen)} live snapshot in ${formatMs(captureMs)}`,
    55,
  );

  const precompiledWasm = await getPrecompiledWasmModule();
  if (primaryGen !== bootGeneration || myForkGen !== forkGeneration) {
    return null;
  }

  const fw = new Worker(new URL("./vm-worker.js", import.meta.url), {
    type: "module",
  });
  forkWorker = fw;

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

          const safePrompt = sanitizeTerminalText(msg.prompt || primaryBootInfo?.prompt || "# ");
          const banner =
            `\x1b[38;2;248;196;70m[kido]\x1b[0m ` +
            `\x1b[38;2;163;159;152mforked live VM 1 in ${formatMs(totalForkMs)} (2-VM browser cap, native kido fork scales with OS CoW)\x1b[0m\r\n` +
            safePrompt;
          if (forkTerm) {
            forkTerm.write(banner);
          }
          appendForkTranscript(banner);
          setActivePane("fork");
          requestAnimationFrame(() => {
            refitAllTerminals();
          });
          resolve({
            totalMs: totalForkMs,
            captureMs,
            restoreMs: bootRestoreMs,
            snapshotBytes: snapshotBytesLen,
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
        case "halted": {
          forkReady = false;
          forkStats.ready = false;
          const note = `\r\n\x1b[38;2;255;123;102m[kido-wasm] VM 2 halted (reason=${msg.exitReason})\x1b[0m\r\n`;
          if (forkTerm) forkTerm.write(note);
          appendForkTranscript(note);
          updateActionButtons();
          break;
        }
        case "error": {
          forkReady = false;
          forkStats.ready = false;
          elForkLatency.textContent = "Fork error";
          showForkError(msg.message || "Unknown VM 2 worker error");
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
      elForkLatency.textContent = "Fork error";
      showForkError(err.message || "VM 2 Web Worker crashed");
      reject(new Error(err.message || "VM 2 Web Worker crashed"));
    };
  });

  fw.postMessage(
    {
      type: "boot-snapshot",
      snapshotBytes: snapBytes,
      diskManifest: primaryBootInfo.diskManifest,
      guestName: primaryBootInfo.guestName,
      guestArch: primaryBootInfo.guestArch,
      prompt: primaryBootInfo.prompt,
      assetsBase: primaryBootInfo.assetsBase,
      wasmUrl: resolveWasmUrl(),
      wispUrl: primaryBootInfo.wispUrl || "off",
      klMirrorBase: primaryBootInfo.klMirrorBase,
      wasmModule: precompiledWasm,
    },
    [snapBytes.buffer],
  );

  try {
    return await forkReadyPromise;
  } catch {
    return null;
  } finally {
    if (primaryGen === bootGeneration) {
      vmOpInFlight = null;
      updateActionButtons();
    }
  }
}

function handleDownloadSnapshotClick() {
  if (!savedSnapshot) return;
  const blob = new Blob([savedSnapshot.bytes], { type: "application/octet-stream" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "kido-snapshot.kwsn";
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function spawnBoot(mode) {
  const gen = ++bootGeneration;
  rejectPendingRequests("VM rebooted");
  vmReady = false;
  vmOpInFlight = null;
  primaryBootInfo = null;
  savedSnapshot = null;
  transcript = "";
  decoder = new TextDecoder("utf-8", { fatal: false });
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
  };

  if (forkOpen) {
    closeFork();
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
  renderSavedSnapshotPill();
  updateActionButtons();

  recreatePrimaryTerminal();

  if (mode === "instant") {
    showOverlay("Loading Darwin snapshot...", "Fetching warm snapshot and sparse disk manifest", 4);
  } else {
    showOverlay("Loading XNU kernel and initrd...", "Booting unmodified Apple XNU from instruction 0", 4);
  }

  const precompiledWasm = await getPrecompiledWasmModule();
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
        break;
      }
      case "progress": {
        const pct = msg.total > 0 ? (msg.loaded / msg.total) * 100 : 100;
        setProgress(pct);
        elOverlayLabel.textContent = `${msg.label}: ${formatMiB(msg.loaded)} / ${formatMiB(msg.total)}`;
        elOverlayCache.textContent = msg.cached ? "OPFS cache hit" : "";
        break;
      }
      case "ready": {
        vmReady = true;
        setProgress(100);
        hideOverlay();
        latestStats.ready = true;
        latestStats.restoreMs = msg.restoreMs;
        latestStats.downloadMs = msg.downloadMs;
        latestStats.totalMs = msg.totalMs;
        latestStats.cached = Boolean(msg.cached);

        primaryBootInfo = {
          diskManifest: msg.diskManifest || null,
          assetsBase: msg.assetsBase || resolveAssetsBase(),
          wispUrl: msg.wispUrl || null,
          klMirrorBase: msg.klMirrorBase || resolveKlMirrorBase(),
          guestName: msg.guestName || "Darwin 25.5.0",
          guestArch: msg.guestArch || "arm64",
          prompt: msg.prompt || "# ",
          ramMib: msg.ramMib || 512,
        };

        elStatCache.hidden = !msg.cached;
        elTermMeta.textContent = msg.ramMib ? `${msg.ramMib} MiB` : "";
        const safePrompt = sanitizeTerminalText(msg.prompt || "# ");
        if (msg.mode === "instant") {
          term.write(safePrompt);
          appendPrimaryTranscript(safePrompt);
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
        const mips = Number(msg.mips || 0);
        latestStats.mips = mips;
        if (mips > latestStats.maxMips) {
          latestStats.maxMips = mips;
        }
        latestStats.insnCount = msg.insnCount || 0;
        latestStats.fetchedChunks = msg.fetchedChunks || 0;
        latestStats.fetchedBytes = msg.fetchedBytes || 0;
        latestStats.dirtyBlocks = msg.dirtyBlocks || 0;

        if (mips > 0) {
          elStatMips.textContent = `${mips.toFixed(1)} MIPS`;
        } else if (msg.idle) {
          elStatMips.textContent = "idle";
        }
        const kb = Math.round((msg.fetchedBytes || 0) / 1024);
        elStatChunks.textContent =
          msg.fetchedChunks > 0
            ? `${msg.fetchedChunks} chunks (${kb >= 1024 ? `${(kb / 1024).toFixed(1)} MB` : `${kb} KB`})`
            : "0 chunks";
        break;
      }
      case "snapshot-captured": {
        const pending = pendingWorkerRequests.get(msg.requestId);
        if (pending) {
          pendingWorkerRequests.delete(msg.requestId);
          pending.resolve(msg);
        }
        break;
      }
      case "snapshot-error": {
        const pending = pendingWorkerRequests.get(msg.requestId);
        if (pending) {
          pendingWorkerRequests.delete(msg.requestId);
          const err = new Error(msg.message || "Snapshot capture failed");
          err.code = msg.code || "error";
          pending.reject(err);
        }
        break;
      }
      case "restored": {
        const pending = pendingWorkerRequests.get(msg.requestId);
        if (pending) {
          pendingWorkerRequests.delete(msg.requestId);
          pending.resolve(msg);
        }
        break;
      }
      case "restore-error": {
        const pending = pendingWorkerRequests.get(msg.requestId);
        if (pending) {
          pendingWorkerRequests.delete(msg.requestId);
          pending.reject(new Error(msg.message || "Snapshot restore failed"));
        }
        break;
      }
      case "halted": {
        vmReady = false;
        rejectPendingRequests("VM halted");
        updateActionButtons();
        const note = `\r\n\x1b[38;2;255;123;102m[kido-wasm] guest halted (reason=${msg.exitReason})\x1b[0m\r\n`;
        term.write(note);
        appendPrimaryTranscript(note);
        break;
      }
      case "error": {
        vmReady = false;
        rejectPendingRequests(msg.message || "Worker error");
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
    rejectPendingRequests(err.message || "Web Worker crashed");
    showError(err.message || "Web Worker crashed");
  };

  worker.postMessage({
    type: mode === "instant" ? "boot-instant" : "boot-cold",
    assetsBase: resolveAssetsBase(),
    wasmUrl: resolveWasmUrl(),
    wispUrl: resolveWispUrl(),
    klMirrorBase: resolveKlMirrorBase(),
    wasmModule: precompiledWasm,
  });
}

async function bootUi() {
  try {
    await initGhostty();
  } catch (err) {
    showError(`Terminal initialization failed: ${err instanceof Error ? err.message : String(err)}`);
    return;
  }

  elPanePrimary.addEventListener("pointerdown", () => {
    setActivePane("primary");
  });

  elPaneFork.addEventListener("pointerdown", (ev) => {
    if (ev.target && ev.target.closest("#btn-close-fork")) return;
    setActivePane("fork");
  });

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

  btnReset.addEventListener("click", () => {
    void spawnBoot("instant");
  });

  btnColdBoot.addEventListener("click", () => {
    void spawnBoot("cold");
  });

  for (const chip of cmdChips) {
    chip.addEventListener("click", () => {
      const cmd = chip.dataset.cmd;
      if (!cmd) return;
      if (activePane === "fork" && forkOpen && forkReady) {
        sendForkInput(`${cmd}\r`);
        if (forkTerm) forkTerm.focus();
      } else {
        sendPrimaryInput(`${cmd}\r`);
        if (term) term.focus();
      }
    });
  }

  // Expose minimal read-only telemetry and input bridge for automated E2E verification.
  window.__kidoPlay = {
    sendInput: (text) => sendPrimaryInput(String(text)),
    sendForkInput: (text) => sendForkInput(String(text)),
    getTranscript: () => transcript,
    getForkTranscript: () => forkTranscript,
    getStats: () => ({
      ...latestStats,
      hasSnapshot: Boolean(savedSnapshot),
      snapshotBytes: savedSnapshot ? savedSnapshot.bytesLen : 0,
      forkOpen,
      forkReady,
      activePane,
      vmOpInFlight,
    }),
    getForkStats: () => ({ ...forkStats }),
    reset: () => spawnBoot("instant"),
    coldBoot: () => spawnBoot("cold"),
    instantBoot: () => spawnBoot("instant"),
    snapshot: () => handleSnapshotClick(),
    restore: () => handleRestoreClick(),
    fork: () => handleForkClick(),
    closeFork: () => closeFork(),
  };

  const params = new URLSearchParams(window.location.search);
  const initialMode = params.get("mode") === "cold" ? "cold" : "instant";
  void spawnBoot(initialMode);
}

void bootUi();
