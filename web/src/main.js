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
let decoder = new TextDecoder("utf-8", { fatal: false });

const elStatMips = document.getElementById("stat-mips");
const elStatChunks = document.getElementById("stat-chunks");
const elStatCache = document.getElementById("stat-cache");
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
const btnReset = document.getElementById("btn-reset");
const btnColdBoot = document.getElementById("btn-cold-boot");
const cmdChips = Array.from(document.querySelectorAll(".chip"));

let term = null;
let resizeObserver = null;
let resizeTimer = null;
let worker = null;
let vmReady = false;
let currentMode = "instant";
let bootGeneration = 0;
let transcript = "";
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
};

function sanitizeTerminalText(str) {
  return String(str).replace(/[\u0000-\u001f\u007f-\u009f]/g, "");
}

const PROD_ASSETS_ORIGIN = "https://assets.play.kido.sh";
const PROD_ASSETS_BASE = `${PROD_ASSETS_ORIGIN}/r2/`;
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

function fitTerminal() {
  if (!term || !term.renderer || typeof term.renderer.getMetrics !== "function") {
    return;
  }
  const metrics = term.renderer.getMetrics();
  if (!metrics || metrics.width <= 0 || metrics.height <= 0) {
    return;
  }
  const style = window.getComputedStyle(elTerminal);
  const padLeft = Number.parseFloat(style.paddingLeft) || 0;
  const padRight = Number.parseFloat(style.paddingRight) || 0;
  const padTop = Number.parseFloat(style.paddingTop) || 0;
  const padBottom = Number.parseFloat(style.paddingBottom) || 0;
  const availW = elTerminal.clientWidth - padLeft - padRight;
  const availH = elTerminal.clientHeight - padTop - padBottom;
  if (availW <= 0 || availH <= 0) return;

  // ghostty-web draws its scrollbar inside the canvas, so do not subtract a
  // bogus 15px external DOM scrollbar width like FitAddon does.
  const cols = Math.max(20, Math.floor(availW / metrics.width));
  const rows = Math.max(8, Math.floor(availH / metrics.height));
  if (cols !== term.cols || rows !== term.rows) {
    term.resize(cols, rows);
  }
}

function recreateTerminal() {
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

  term = new Terminal({
    cursorBlink: true,
    cursorStyle: "block",
    fontSize: 13.5,
    fontFamily: 'ui-monospace, "SF Mono", Menlo, Consolas, monospace',
    scrollback: 5000,
    convertEol: false,
    theme: KIDO_THEME,
  });

  term.open(elTerminal);
  fitTerminal();

  resizeObserver = new ResizeObserver(() => {
    if (resizeTimer) clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      resizeTimer = null;
      fitTerminal();
    }, 50);
  });
  resizeObserver.observe(elTerminal);

  term.onData((data) => {
    sendInputString(data);
  });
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
  setChipsEnabled(false);
}

function appendTranscript(str) {
  transcript += str;
  if (transcript.length > 131072) {
    transcript = transcript.slice(transcript.length - 65536);
  }
}

function sendInputString(str) {
  if (!worker || !vmReady || !str) return;
  const bytes = encoder.encode(str);
  worker.postMessage({ type: "input", data: bytes }, [bytes.buffer]);
}

function spawnBoot(mode) {
  const gen = ++bootGeneration;
  currentMode = mode;
  vmReady = false;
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
  setChipsEnabled(false);

  recreateTerminal();

  if (mode === "instant") {
    showOverlay("Loading Darwin snapshot...", "Fetching warm snapshot & sparse disk manifest", 4);
  } else {
    showOverlay("Loading XNU kernel & initrd...", "Booting unmodified Apple XNU from instruction 0", 4);
  }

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
        setChipsEnabled(true);
        latestStats.ready = true;
        latestStats.restoreMs = msg.restoreMs;
        latestStats.downloadMs = msg.downloadMs;
        latestStats.totalMs = msg.totalMs;
        latestStats.cached = Boolean(msg.cached);

        elStatCache.hidden = !msg.cached;
        elTermMeta.textContent = msg.ramMib ? `${msg.ramMib} MiB` : "";
        const safePrompt = sanitizeTerminalText(msg.prompt || "# ");
        if (msg.mode === "instant") {
          term.write(safePrompt);
          appendTranscript(safePrompt);
        }
        term.focus();
        break;
      }
      case "console": {
        const bytes = msg.data instanceof Uint8Array ? msg.data : new Uint8Array(msg.data);
        const text = decoder.decode(bytes, { stream: true });
        if (text) {
          term.write(text);
          appendTranscript(text);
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
      case "halted": {
        vmReady = false;
        setChipsEnabled(false);
        const note = `\r\n\x1b[38;2;255;123;102m[kido-wasm] guest halted (reason=${msg.exitReason})\x1b[0m\r\n`;
        term.write(note);
        appendTranscript(note);
        break;
      }
      case "error": {
        showError(msg.message || "Unknown worker error");
        break;
      }
      default:
        break;
    }
  };

  worker.onerror = (err) => {
    if (gen !== bootGeneration) return;
    showError(err.message || "Web Worker crashed");
  };

  worker.postMessage({
    type: mode === "instant" ? "boot-instant" : "boot-cold",
    assetsBase: resolveAssetsBase(),
    wasmUrl: resolveWasmUrl(),
    wispUrl: resolveWispUrl(),
    klMirrorBase: resolveKlMirrorBase(),
  });
}

async function bootUi() {
  try {
    await initGhostty();
  } catch (err) {
    showError(`Terminal initialization failed: ${err instanceof Error ? err.message : String(err)}`);
    return;
  }

  elTerminal.addEventListener("click", () => {
    if (term) term.focus();
  });

  btnReset.addEventListener("click", () => {
    spawnBoot("instant");
  });

  btnColdBoot.addEventListener("click", () => {
    spawnBoot("cold");
  });

  for (const chip of cmdChips) {
    chip.addEventListener("click", () => {
      const cmd = chip.dataset.cmd;
      if (!cmd) return;
      sendInputString(`${cmd}\r`);
      if (term) term.focus();
    });
  }

  // Expose minimal read-only telemetry and input bridge for automated E2E verification.
  window.__kidoPlay = {
    sendInput: (text) => sendInputString(String(text)),
    getTranscript: () => transcript,
    getStats: () => ({ ...latestStats }),
    reset: () => spawnBoot("instant"),
    coldBoot: () => spawnBoot("cold"),
    instantBoot: () => spawnBoot("instant"),
  };

  const params = new URLSearchParams(window.location.search);
  const initialMode = params.get("mode") === "cold" ? "cold" : "instant";
  spawnBoot(initialMode);
}

void bootUi();
