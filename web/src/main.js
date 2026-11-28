import { FitAddon, Terminal, init as initGhostty } from "ghostty-web";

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
const decoder = new TextDecoder("utf-8", { fatal: false });

const elStatusPill = document.getElementById("status-pill");
const elStatusText = document.getElementById("status-text");
const elStatMips = document.getElementById("stat-mips");
const elStatChunks = document.getElementById("stat-chunks");
const elStatCache = document.getElementById("stat-cache");
const elTermMeta = document.getElementById("term-meta");
const elTermTitle = document.getElementById("term-title");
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
let fitAddon = null;
let worker = null;
let vmReady = false;
let currentMode = "instant";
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
  renderer: "ghostty-web",
};

function sanitizeTerminalText(str) {
  return String(str).replace(/[\u0000-\u001f\u007f-\u009f]/g, "");
}

function resolveAssetsBase() {
  const params = new URLSearchParams(window.location.search);
  const raw = params.get("assets");
  if (raw) {
    // Allow only safe same-origin http/https paths with no traversal or query/fragment injection.
    try {
      const parsed = new URL(raw, window.location.href);
      const okProto = parsed.protocol === "http:" || parsed.protocol === "https:";
      const okOrigin = parsed.origin === window.location.origin;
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
  return new URL("./vm/", window.location.href).href;
}

function resolveWasmUrl() {
  return new URL("./kido_wasm_entry.wasm", window.location.href).href;
}

function formatMiB(bytes) {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function setStatus(state, text) {
  elStatusPill.dataset.state = state;
  elStatusText.textContent = text;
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
  setStatus("error", "VM error");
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
  currentMode = mode;
  vmReady = false;
  transcript = "";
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
    worker.terminate();
    worker = null;
  }

  elStatMips.textContent = "-- MIPS";
  elStatChunks.textContent = "0 chunks";
  elStatCache.hidden = true;
  setChipsEnabled(false);

  if (term) {
    term.reset();
  }

  if (mode === "instant") {
    setStatus("loading", "Restoring Darwin...");
    elTermTitle.textContent = "darwin / pl011 / arm64";
    showOverlay("Loading Darwin snapshot...", "Fetching warm snapshot & sparse disk manifest", 4);
  } else {
    setStatus("cold", "Cold booting XNU...");
    elTermTitle.textContent = "darwin / cold-boot / arm64";
    showOverlay("Loading XNU kernel & initrd...", "Booting unmodified Apple XNU from instruction 0", 4);
  }

  worker = new Worker(new URL("./vm-worker.js", import.meta.url), {
    type: "module",
  });

  worker.onmessage = (event) => {
    const msg = event.data;
    if (!msg || typeof msg.type !== "string") return;

    switch (msg.type) {
      case "status": {
        setStatus(msg.state || "loading", msg.message || "Working...");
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
        const safeName = sanitizeTerminalText(msg.guestName || "Darwin 25.5.0");
        const safeArch = sanitizeTerminalText(msg.guestArch || "arm64");
        const safePrompt = sanitizeTerminalText(msg.prompt || "# ");
        if (msg.mode === "instant") {
          setStatus("ready", `${safeName} · ${safeArch} · Wasm`);
          elTermMeta.textContent = `restored in ${Math.round(msg.restoreMs)} ms · ${msg.ramMib} MiB · ghostty-web`;
          const banner =
            `\x1b[38;2;163;159;152m# ${safeName} (${safeArch}) restored in ${Math.round(msg.restoreMs)} ms (${msg.cached ? "OPFS cache" : formatMiB(msg.snapshotBytes)})\x1b[0m\r\n` +
            safePrompt;
          term.write(banner);
          appendTranscript(banner);
        } else {
          setStatus("cold", `Cold booting ${safeName} · ${safeArch}`);
          elTermMeta.textContent = `cold boot · ${msg.ramMib} MiB · ghostty-web`;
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
          if (currentMode === "cold" && transcript.includes("# ")) {
            setStatus("ready", "Darwin 25.5.0 · arm64 · Wasm");
          }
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
        setStatus("error", `Guest halted (code ${msg.exitReason})`);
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
    showError(err.message || "Web Worker crashed");
  };

  worker.postMessage({
    type: mode === "instant" ? "boot-instant" : "boot-cold",
    assetsBase: resolveAssetsBase(),
    wasmUrl: resolveWasmUrl(),
  });
}

async function bootUi() {
  try {
    await initGhostty();
  } catch (err) {
    showError(`ghostty-web initialization failed: ${err instanceof Error ? err.message : String(err)}`);
    return;
  }

  term = new Terminal({
    cursorBlink: true,
    cursorStyle: "block",
    fontSize: 13.5,
    fontFamily: 'ui-monospace, "SF Mono", Menlo, Consolas, monospace',
    scrollback: 5000,
    convertEol: false,
    theme: KIDO_THEME,
  });

  fitAddon = new FitAddon();
  term.loadAddon(fitAddon);
  term.open(elTerminal);
  fitAddon.fit();
  fitAddon.observeResize();

  term.onData((data) => {
    sendInputString(data);
  });

  elTerminal.addEventListener("click", () => {
    term.focus();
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
      term.focus();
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
