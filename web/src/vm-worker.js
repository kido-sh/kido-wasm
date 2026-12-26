/* Dedicated Web Worker driving the kido-wasm AArch64 Wasm runtime. */

import {
  canUseSharedMemory,
  listSmpSnapshotCpus,
  normalizeColdAutoCommand,
  resolveSmpSnapshot,
  selectBootStrategy,
  toUnsharedBytes,
} from "./mips-hud.js";
import {
  clearOpfsBranches,
  clearOpfsWorkspace,
  deleteOpfsBranchSnapshot,
  loadOpfsBranchSnapshot,
  loadOpfsWorkspace,
  normalizeWsProfile,
  saveOpfsBranchSnapshot,
  saveOpfsWorkspace,
} from "./opfs-workspace.js";
import { OpfsRamCasPool, decodeCasTable } from "./opfs-ram-pool.js";
import { OpfsBootCache } from "./opfs-boot-cache.js";
import {
  KMTL_INPUT_EVENT_BYTES,
  MetalInputRingReader,
} from "./metal-input-ring.js";
import { MTL_FUNCTION_TYPE } from "./webgpu-graphics.js";
import {
  KMTL_STATUS,
  WEBGPU_MATRIX_TIER,
  WebGpuMetalBridge,
  decodeKmtlCmdStream,
  formatWebGpuTierCode,
  formatWebGpuTierLabel,
} from "./webgpu-metal-bridge.js";
import {
  createJspiChunkFetcher,
  probeRuntimeWasmFeatures,
  resolveKiritoFeatureMask,
} from "./wasm-features.js";
import {
  INITIAL_WISP_CREDITS,
  LocalKlMirrorHandler,
  MAX_WISP_FRAME_BYTES,
  PROD_KL_MIRROR_ORIGIN,
  WISP_CLOSE_NETWORK_ERROR,
  WISP_CLOSE_THROTTLED,
  WISP_CLOSE_TIMEOUT,
  WISP_CLOSE_UNREACHABLE,
  WISP_PKT_CLOSE,
  WISP_PKT_CONNECT,
  WISP_PKT_CONTINUE,
  WISP_PKT_DATA,
  assertTrustedKlMirrorBaseUrl,
  decodeWispFrame,
  encodeWispClose,
  encodeWispContinue,
  isLocalKlMirrorConnect,
  isLoopbackHost,
} from "./kl-mirror.js";

const HOST_METAL_OP = Object.freeze({
  CREATE_BUFFER: 1,
  DESTROY_BUFFER: 2,
  CREATE_LIBRARY_DATA: 3,
  DESTROY_LIBRARY: 4,
  CREATE_FUNCTION: 5,
  DESTROY_FUNCTION: 6,
  CREATE_COMPUTE_PIPELINE: 7,
  DESTROY_PIPELINE: 8,
  COMMIT: 9,
  WAIT_QUEUE: 10,
  CLIENT_CLOSE: 11,
  CREATE_TEXTURE: 12,
  DESTROY_TEXTURE: 13,
  TEXTURE_REPLACE_REGION: 14,
  TEXTURE_GET_BYTES: 15,
  CREATE_SAMPLER: 16,
  DESTROY_SAMPLER: 17,
  CREATE_DEPTH_STENCIL: 18,
  DESTROY_DEPTH_STENCIL: 19,
  CREATE_RENDER_PIPELINE: 20,
  DESTROY_RENDER_PIPELINE: 21,
  CREATE_LIBRARY_SOURCE: 22,
  CREATE_SURFACE: 23,
  DESTROY_SURFACE: 24,
  CONFIGURE_SURFACE: 25,
  ACQUIRE_DRAWABLE: 26,
  PRESENT_DRAWABLE: 27,
});

const HOST_HDR_LEN = 24;
const REQ_LEN_HDR = HOST_HDR_LEN + 4;
const REQ_BUF_LEN = HOST_HDR_LEN + 24;
const REQ_FN_LEN = HOST_HDR_LEN + 16;
const REQ_FN_CONST_LEN = 12;
const REQ_PSO_LEN = HOST_HDR_LEN + 12;
const REQ_COMMIT_LEN = HOST_HDR_LEN + 12;
const REQ_TEX_DESC_LEN = 80;
const REQ_TEX_READ_LEN = 64;
const REQ_SAMPLER_LEN = 64;
const REQ_DS_DESC_LEN = 64;
const REQ_SURF_DESC_LEN = 32;
const REQ_ACQUIRE_LEN = 24;
const REQ_PRESENT_LEN = 40;

const WASM_OP = Object.freeze({
  FUNC_TYPE: 0x60,
  I32: 0x7f,
  I64: 0x7e,
  FUNCREF: 0x70,
  LOCAL_GET: 0x20,
  I64_LOAD: 0x29,
  I64_STORE: 0x37,
  I32_CONST: 0x41,
  I64_CONST: 0x42,
  I64_ADD: 0x7c,
  I64_EXTEND_U: 0xad,
  CALL: 0x10,
  END: 0x0b,
});

const COMPRESSION_ID = {
  raw: 0,
  lz4: 1,
  deflate: 2,
};

const EXIT_WFI_IDLE = 1;
const SNAPSHOT_ERR_METAL_BUSY = -2;
const METAL_IDLE_WAIT_MS = 1_500;
const METAL_HOT_POLL_MS = 100;
const IDLE_MAX_MS = 100;
const IDLE_FALLBACK_MS = 25;
const HIDDEN_IDLE_MIN_MS = 350;
const HIDDEN_IDLE_MAX_MS = 450;
const BATCH_INSNS_INITIAL = 50_000;
const BATCH_INSNS_MIN = 25_000;
const BATCH_INSNS_MAX = 32_000_000;
const TARGET_BATCH_MS = 4.0;
const INTERACTIVE_BURST_BATCHES = 8;
const JIT_TABLE_GROW_PRIMARY = 65_536;
const JIT_TABLE_GROW_FALLBACK = 16_384;
const JIT_DEFAULT_HOT_THRESHOLD = 256;
const IDLE_JIT_QUIET_MS = 2_000;
const JIT_RESUME_INSNS = 2_000_000;
const SMP_IDLE_MIPS = 2.5;
const SMP_RESUME_MIPS = 8.0;
const JIT_MAX_ENTRIES_PER_PAGE = 512;
const JIT_MAX_INFLIGHT_COMPILES = 16;
const JIT_MAX_COMPILES_PER_SLICE = 8;
const OPFS_DISK_CACHE_MAGIC = 0x4b444331; // "KDC1"
const OPFS_DISK_CACHE_VERSION = 1;
const OPFS_DISK_CACHE_HEADER_BYTES = 32;
const OPFS_DISK_CACHE_ENTRY_BYTES = 16;
const OPFS_DISK_CACHE_MAX_CHUNKS = 65_536;
const STATS_INTERVAL_MS = 250;
const IDLE_STATS_MS = 1_000;
const MAX_TOTAL_CHUNKS = 16_777_216;
const WISP_BACKOFF_INITIAL_MS = 500;
const WISP_BACKOFF_MAX_MS = 15_000;
const MAX_PENDING_REMOTE_FRAMES = 64;
const MAX_PENDING_REMOTE_BYTES = 131_072;
const REMOTE_CONNECT_WAIT_MS = 5_000;
const CHUNK_TEMPLATE_RE = /^[a-zA-Z0-9._/-]*\{idx\}[a-zA-Z0-9._/-]*$/;

const textDecoder = new TextDecoder();
const textEncoder = new TextEncoder();

const SMP_STATS_U64_COUNT = 36;
const SMP_WORKER_STACK_BYTES = 512 * 1024;
const SMP_MEMORY_TIERS_DESKTOP = [65536, 32768, 16384]; // 4 GiB -> 2 GiB -> 1 GiB adaptive SAB
const SMP_MEMORY_TIERS_MOBILE = [16384]; // 1 GiB safe cap on iOS/iPadOS Safari
const RAM_CHUNK_TEMPLATE_RE = /^[a-zA-Z0-9._/-]*\{hash\}[a-zA-Z0-9._/-]*$/;

function isConstrainedMobileUa() {
  const ua = typeof self !== "undefined" ? String(self.navigator?.userAgent || "") : "";
  return /iPhone|iPad|iPod/i.test(ua);
}

function isMobileUa() {
  const ua = typeof self !== "undefined" ? String(self.navigator?.userAgent || "") : "";
  return /iPhone|iPad|iPod|Android/i.test(ua);
}

function canUseRawSnapshotCache() {
  if (isMobileUa()) return false;
  // Raw-sparse transcoding holds compressed + uncompressed snapshot chunks inside Wasm
  // alongside live guest RAM, which exceeds the 1 GiB (16384-page) mobile/low-RAM cap.
  if (wasmIsSmp && activeSmpMaxMemoryPages <= 16384) return false;
  return true;
}

function maxGuestRamMibForLinearPages(pages, isSmp) {
  if (isConstrainedMobileUa()) return 512;
  if (!isSmp) return 2046;
  if (pages >= 49152) return 2046;
  if (pages >= 32768) return 1024;
  return 512;
}

let activeSmpMaxMemoryPages = 16384;
let ramBaseUrl = null;
let ramChunkTemplate = "ram-chunks/{hash}.bin";
const ramCasPool = new OpfsRamCasPool();
const opfsBootCache = new OpfsBootCache();
let ramCasHashByChunk = new Map();
let ramCasPairsForWorkers = [];
let ramPrefetchGeneration = 0;

let wasmModule = null;
let wasmExports = null;
let wasmMemory = null;
let wasmTable = null;
let wasmIsSmp = false;
let statsPtr = 0;
let smpStatsPtr = 0;
let jitStatsPtr = 0;
let jitPollPtr = 0;
let jitInvPtr = 0;
let jitEntriesPtr = 0;

let jitTableBase = 0;
let jitTableCapacity = 0;
let jitNextAllocSlot = 0;
const jitFreeSlots = [];
const jitCompiledPages = new Map();
const jitInFlightPages = new Set();
const jitDeferredOffsets = new Map();
let jitEnvImports = null;
let jitHotPagesObserved = 0;
let jitCompileErrors = 0;
let jitEnabledByConfig = false;

let requestedVcpus = 1;
let activeVcpus = 1;
let secondaryWorkers = [];
let secondaryTeardownChain = Promise.resolve();
let prevPerCpuInsns = new BigUint64Array(16);
let prevSmpStatsTimeMs = 0;
let lastPerCpuMips = [0];
let lastPerCpuStates = [0];
const smpSharedOriginMs =
  typeof performance.timeOrigin === "number" ? performance.timeOrigin : 0;

let diskBaseUrl = null;
let chunkPathTemplate = "chunks/{idx}.bin";
let opfsDiskCache = null;
let opfsDiskHits = 0;
let opfsDiskMisses = 0;
let opfsHitTotalMs = 0;
let xhrMissTotalMs = 0;

let running = false;
let pausedForSnapshot = false;
let pageHidden = false;
let idleSinceMs = 0;
let idleBurstInsns = 0;
let lastRawTotalMips = 0;
let hasSampledStats = false;
let jitCompilePaused = false;
let stepTimer = null;
let stepPendingKind = 0;
let stepGen = 0;
let waitAsyncActive = false;
let cachedFutexBuf = null;
let cachedFutexI32 = null;
let statsTimer = null;
let lastStatsEmitMs = 0;
let lastNetPollMs = 0;
let lastIdleStatsSig = "";
const stepChannel = typeof MessageChannel === "function" ? new MessageChannel() : null;
if (stepChannel) {
  stepChannel.port1.onmessage = (ev) => {
    if (ev.data !== stepGen) return;
    stepPendingKind = 0;
    pumpStep();
  };
}
let bootMode = "instant";
let activeInsnsDelta = 0;
let activeTimeMs = 0;
let lastMips = 0;
let lastIdle = false;
let lastIdleDelayMs = 16;
let lastMetalRpcMs = 0;
let currentBatchInsns = BATCH_INSNS_INITIAL;
let interactiveBurstRemaining = 0;
let lastFetchedChunksCount = 0;

let currentAssetsBase = null;
let currentDiskManifest = null;
let currentGuestName = "Darwin 25.5.0";
let currentGuestArch = "arm64";
let currentPrompt = "# ";
let currentEffectiveWispUrl = null;
let currentMirrorBaseUrl = null;
let currentProfile = "minimal";
let currentWorkspaceTag = "";

let wispUrl = null;
let wispSocket = null;
let wispReconnectTimer = null;
let wispBackoffMs = WISP_BACKOFF_INITIAL_MS;
let wispGen = 0;
let remoteWispHandshakeDone = false;
const remoteWispStreams = new Set();
const pendingRemoteFrames = [];
let pendingRemoteBytes = 0;
let pendingRemoteTimer = null;

let klMirrorHandler = null;

let metalBridge = null;
let metalPumping = false;
let metalIdleWaiters = [];
let metalLastResetGen = 0n;
let metalBootGen = 0;

// One-shot runtime WebAssembly feature probes (Relaxed SIMD FMA, wide-arithmetic, JSPI).
const wasmRuntimeFeatures = probeRuntimeWasmFeatures();
let kiritoFeatureOverrides = null;
let forceSwBcByConfig = false;
let activeKiritoFeatureMask = resolveKiritoFeatureMask(wasmRuntimeFeatures, null);
let jspiEnabled = false;
let wasmStepBatchWithTimeAsync = null;
let wasmStepBatchAsync = null;
let stepInFlight = false;
let stepIdleWaiters = [];
let jspiDiskMisses = 0;
let jspiRamMisses = 0;
const pendingConsoleInputChunks = [];
const pendingWispIngressFrames = [];
const pendingGpuInputChunks = [];
let metalSurfaceGen = 0;
const activeMetalSurfaces = new Set();
let metalInputReader = null;
const metalInputDrainBuf = new Uint8Array(64 * KMTL_INPUT_EVENT_BYTES);
let pendingForkPrepare = null;
let pendingOffscreenCanvas = null;
let pendingCanvasWidth = 0;
let pendingCanvasHeight = 0;
let pendingCanvasScaleMilli = 1000;
let pendingColdAutoCommand = null;
let coldAutoCommandDecoder = null;

const PROD_ASSETS_ORIGIN = "https://assets.play.kido.sh";

function assertSameOriginHttpUrl(rawUrl, requireDir) {
  const parsed = new URL(String(rawUrl), self.location.href);
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(`Unsupported URL protocol: ${parsed.protocol}`);
  }
  if (parsed.origin !== self.location.origin) {
    throw new Error(`Cross-origin asset URL blocked: ${parsed.origin}`);
  }
  parsed.search = "";
  parsed.hash = "";
  if (requireDir && !parsed.pathname.endsWith("/")) {
    parsed.pathname += "/";
  }
  return parsed;
}

function assertTrustedAssetsBaseUrl(rawUrl) {
  const parsed = new URL(String(rawUrl), self.location.href);
  if (parsed.origin === PROD_ASSETS_ORIGIN) {
    if (parsed.protocol !== "https:") {
      throw new Error(`Unsupported URL protocol: ${parsed.protocol}`);
    }
  } else {
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      throw new Error(`Unsupported URL protocol: ${parsed.protocol}`);
    }
    if (parsed.origin !== self.location.origin) {
      throw new Error(`Cross-origin asset URL blocked: ${parsed.origin}`);
    }
  }
  parsed.search = "";
  parsed.hash = "";
  if (!parsed.pathname.endsWith("/")) {
    parsed.pathname += "/";
  }
  return parsed;
}

function safeJoinUrl(baseUrl, relPath) {
  if (typeof relPath !== "string" || relPath.length === 0) {
    throw new Error("Empty relative asset path");
  }
  if (relPath.startsWith("/") || relPath.includes("\\") || relPath.includes("?") || relPath.includes("#")) {
    throw new Error(`Invalid relative asset path: ${relPath}`);
  }
  const segments = relPath.split("/");
  for (const seg of segments) {
    let decoded;
    try {
      decoded = decodeURIComponent(seg);
    } catch {
      throw new Error(`Malformed percent-encoding in path: ${relPath}`);
    }
    if (decoded === ".." || decoded === "." || decoded.includes("/") || decoded.includes("\\")) {
      throw new Error(`Path traversal rejected: ${relPath}`);
    }
  }
  const resolved = new URL(relPath, baseUrl);
  if (resolved.origin !== baseUrl.origin || !resolved.pathname.startsWith(baseUrl.pathname)) {
    throw new Error(`Asset path escapes base directory: ${relPath}`);
  }
  return resolved.href;
}

function readLastError() {
  if (!wasmExports || !wasmMemory) return "unknown wasm error";
  const ptr = wasmExports.vm_last_error_ptr() >>> 0;
  const len = wasmExports.vm_last_error_len() >>> 0;
  if (!ptr || !len) return "unknown wasm error";
  const slice = new Uint8Array(wasmMemory.buffer, ptr, len);
  return textDecoder.decode(toUnsharedBytes(slice));
}

function copyIntoWasm(bytes) {
  const ptr = wasmExports.wasm_alloc(bytes.byteLength) >>> 0;
  if (!ptr) {
    throw new Error(`wasm_alloc failed for ${bytes.byteLength} bytes`);
  }
  new Uint8Array(wasmMemory.buffer, ptr, bytes.byteLength).set(bytes);
  return ptr;
}

function readStats() {
  wasmExports.vm_stats(statsPtr);
  const view = new BigUint64Array(wasmMemory.buffer, statsPtr, 8);
  return {
    pc: Number(view[0]),
    insnCount: Number(view[1]),
    exitReason: Number(view[2]),
    halted: view[3] !== 0n,
    fetchedChunks: Number(view[4]),
    fetchedBytes: Number(view[5]),
    dirtyBlocks: Number(view[6]),
    ramMib: Math.round(Number(view[7]) / (1024 * 1024)),
  };
}

function readJitStats() {
  if (!wasmExports || !wasmMemory || !wasmExports.vm_jit_stats || !jitStatsPtr) {
    return {
      jitBlocks: 0,
      jitInsns: 0,
      interpInsns: 0,
      tlbMisses: 0,
      wfiIdleCount: 0,
      jitInvalidations: 0,
      jitEpoch: 0,
      jitQueueLen: 0,
    };
  }
  wasmExports.vm_jit_stats(jitStatsPtr);
  const view = new BigUint64Array(wasmMemory.buffer, jitStatsPtr, 8);
  return {
    jitBlocks: Number(view[0]),
    jitInsns: Number(view[1]),
    interpInsns: Number(view[2]),
    tlbMisses: Number(view[3]),
    wfiIdleCount: Number(view[4]),
    jitInvalidations: Number(view[5]),
    jitEpoch: Number(view[6]),
    jitQueueLen: Number(view[7]),
  };
}

function clearColdAutoCommand() {
  if (pendingColdAutoCommand?.timer != null) {
    clearTimeout(pendingColdAutoCommand.timer);
  }
  pendingColdAutoCommand = null;
  coldAutoCommandDecoder = null;
}

function pushConsoleInputBytes(bytes) {
  if (!running || !wasmExports || !bytes || bytes.byteLength === 0) return false;
  if (stepInFlight) {
    pendingConsoleInputChunks.push(new Uint8Array(bytes));
    interactiveBurstRemaining = INTERACTIVE_BURST_BATCHES;
    idleSinceMs = 0;
    idleBurstInsns = 0;
    return true;
  }
  let ptr = 0;
  try {
    ptr = copyIntoWasm(bytes);
    wasmExports.vm_push_console_input(ptr, bytes.byteLength);
  } finally {
    if (ptr) {
      wasmExports.wasm_dealloc(ptr, bytes.byteLength);
    }
  }
  interactiveBurstRemaining = INTERACTIVE_BURST_BATCHES;
  idleSinceMs = 0;
  idleBurstInsns = 0;
  setJitCompilePaused(false);
  wakeFromIdle();
  return true;
}

function flushPendingIngressToWasm() {
  if (stepInFlight || !wasmExports) return;
  if (pendingConsoleInputChunks.length > 0) {
    const chunks = pendingConsoleInputChunks.splice(0);
    for (const chunk of chunks) {
      pushConsoleInputBytes(chunk);
    }
  }
  if (pendingWispIngressFrames.length > 0) {
    const frames = pendingWispIngressFrames.splice(0);
    for (const frame of frames) {
      pushWispFrameToWasm(frame);
    }
  }
  if (pendingGpuInputChunks.length > 0) {
    const batches = pendingGpuInputChunks.splice(0);
    for (const batch of batches) {
      pushInputBytesToWasm(batch);
    }
  }
}

function armColdAutoCommand(coldBoot, expectedBootGen) {
  clearColdAutoCommand();
  const cfg = normalizeColdAutoCommand(coldBoot);
  if (!cfg) return;
  coldAutoCommandDecoder = new TextDecoder("utf-8", { fatal: false });
  pendingColdAutoCommand = {
    command: cfg.command,
    wait: cfg.wait,
    bootGen: expectedBootGen,
    buf: "",
    matched: false,
    sent: false,
    timer: null,
  };
}

function observeConsoleForAutoCommand(bytes) {
  const pending = pendingColdAutoCommand;
  if (!pending || pending.matched || pending.sent || !coldAutoCommandDecoder) return;
  const text = coldAutoCommandDecoder.decode(bytes, { stream: true });
  if (!text) return;
  pending.buf = (pending.buf + text).slice(-512);
  if (pending.buf.includes(pending.wait)) {
    pending.matched = true;
    const expectedGen = pending.bootGen;
    pending.timer = setTimeout(() => {
      if (
        !pendingColdAutoCommand ||
        pendingColdAutoCommand !== pending ||
        pending.sent ||
        expectedGen !== metalBootGen ||
        !running ||
        !wasmExports
      ) {
        return;
      }
      pending.sent = true;
      pending.timer = null;
      pushConsoleInputBytes(textEncoder.encode(`${pending.command}\n`));
      clearColdAutoCommand();
    }, 60);
  }
}

function drainConsole() {
  const len = wasmExports.vm_drain_console() >>> 0;
  if (len > 0) {
    const ptr = wasmExports.vm_console_ptr() >>> 0;
    if (!ptr) return;
    const copy = new Uint8Array(len);
    copy.set(new Uint8Array(wasmMemory.buffer, ptr, len));
    if (pendingColdAutoCommand && !pendingColdAutoCommand.matched) {
      observeConsoleForAutoCommand(copy);
    }
    self.postMessage({ type: "console", data: copy }, [copy.buffer]);
  }
}

const CRC32_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let j = 0; j < 8; j++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    tbl[i] = c >>> 0;
  }
  return tbl;
})();

function crc32Bytes(u8) {
  let c = 0xffffffff;
  for (let i = 0; i < u8.byteLength; i++) {
    c = CRC32_TABLE[(c ^ u8[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function hashTagHex(input) {
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < input.length; i++) {
    const ch = input.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (ch + i), 0x85ebca6b) >>> 0;
  }
  return `${h1.toString(16).padStart(8, "0")}${h2.toString(16).padStart(8, "0")}`;
}

class OpfsDiskChunkCache {
  constructor(handle, totalChunks, chunkSize, offsets, lens, crcs, nextWriteOffset, cachedCount) {
    this.handle = handle;
    this.totalChunks = totalChunks;
    this.chunkSize = chunkSize;
    this.offsets = offsets;
    this.lens = lens;
    this.crcs = crcs;
    this.nextWriteOffset = nextWriteOffset;
    this.cachedCount = cachedCount;
    // Non-shared scratch buffers (Safari WebIDL requires non-shared views for SyncAccessHandle).
    this.scratch = new Uint8Array(Math.max(chunkSize + 64, 4096));
    this.entryBuf = new Uint8Array(OPFS_DISK_CACHE_ENTRY_BYTES);
    this.entryView = new DataView(this.entryBuf.buffer);
    this.headerBuf = new Uint8Array(OPFS_DISK_CACHE_HEADER_BYTES);
    this.headerView = new DataView(this.headerBuf.buffer);
    this.closed = false;
  }

  readSync(chunkIdx, dstCap) {
    if (this.closed || chunkIdx >= this.totalChunks) return null;
    const off = this.offsets[chunkIdx];
    const len = this.lens[chunkIdx];
    if (off === 0n || len === 0 || len > dstCap || len > this.scratch.byteLength) {
      return null;
    }
    const target = this.scratch.subarray(0, len);
    const n = this.handle.read(target, { at: Number(off) });
    if (n !== len) return null;
    if (crc32Bytes(target) !== this.crcs[chunkIdx]) {
      // Corrupt / torn entry: invalidate in-memory slot so XHR refreshes it cleanly.
      this.offsets[chunkIdx] = 0n;
      this.lens[chunkIdx] = 0;
      this.crcs[chunkIdx] = 0;
      return null;
    }
    return target;
  }

  writeSync(chunkIdx, data) {
    if (this.closed || chunkIdx >= this.totalChunks) return;
    const len = data.byteLength;
    if (len === 0 || len > this.scratch.byteLength) return;
    // Copy into non-shared scratch if needed for strict Safari WebIDL compliance.
    const writeView = this.scratch.subarray(0, len);
    writeView.set(data);
    const crc = crc32Bytes(writeView);
    const off = this.nextWriteOffset;
    const written = this.handle.write(writeView, { at: off });
    if (written !== len) return;

    const wasAbsent = this.offsets[chunkIdx] === 0n;
    const nextOff = off + len;
    this.entryView.setBigUint64(0, BigInt(off), true);
    this.entryView.setUint32(8, len >>> 0, true);
    this.entryView.setUint32(12, crc >>> 0, true);
    const dirPos = OPFS_DISK_CACHE_HEADER_BYTES + chunkIdx * OPFS_DISK_CACHE_ENTRY_BYTES;
    if (this.handle.write(this.entryBuf, { at: dirPos }) !== OPFS_DISK_CACHE_ENTRY_BYTES) {
      return;
    }

    const newCount = wasAbsent ? this.cachedCount + 1 : this.cachedCount;
    this.headerView.setUint32(0, OPFS_DISK_CACHE_MAGIC, true);
    this.headerView.setUint32(4, OPFS_DISK_CACHE_VERSION, true);
    this.headerView.setUint32(8, this.totalChunks >>> 0, true);
    this.headerView.setUint32(12, this.chunkSize >>> 0, true);
    this.headerView.setBigUint64(16, BigInt(nextOff), true);
    this.headerView.setUint32(24, newCount >>> 0, true);
    this.headerView.setUint32(28, 0, true);
    this.handle.write(this.headerBuf, { at: 0 });

    this.offsets[chunkIdx] = BigInt(off);
    this.lens[chunkIdx] = len >>> 0;
    this.crcs[chunkIdx] = crc >>> 0;
    this.nextWriteOffset = nextOff;
    this.cachedCount = newCount;
  }

  close() {
    if (this.closed) return;
    this.closed = true;
    try {
      this.handle.flush();
    } catch {
      // Ignore flush errors on teardown.
    }
    try {
      this.handle.close();
    } catch {
      // Ignore close errors on teardown.
    }
  }
}

function closeOpfsDiskCache() {
  if (opfsDiskCache) {
    opfsDiskCache.close();
    opfsDiskCache = null;
  }
}

async function pruneOldDiskCaches(dir, keepName) {
  try {
    if (typeof dir.entries !== "function") return;
    const stale = [];
    for await (const [name] of dir.entries()) {
      if (name.startsWith("disk-chunks-") && name.endsWith(".kdc") && name !== keepName) {
        stale.push(name);
      }
    }
    // Keep at most 1 other cache file (e.g. default + EMLX profiles) so switching profiles stays warm.
    if (stale.length > 1) {
      for (const oldName of stale.slice(0, stale.length - 1)) {
        try {
          await dir.removeEntry(oldName);
        } catch {
          // Ignore if another tab/worker holds a lock on an older cache file.
        }
      }
    }
  } catch {
    // Best-effort cleanup only.
  }
}

async function openOpfsDiskChunkCache(baseUrl, diskManifest, manifestEtag) {
  closeOpfsDiskCache();
  const totalChunks = Number(diskManifest.totalChunks || 0);
  const chunkSize = Number(diskManifest.chunkSize || 0);
  if (
    !Number.isInteger(totalChunks) ||
    totalChunks <= 0 ||
    totalChunks > OPFS_DISK_CACHE_MAX_CHUNKS ||
    !Number.isInteger(chunkSize) ||
    chunkSize <= 0
  ) {
    return null;
  }
  try {
    const dir = await openOpfsRoot();
    if (!dir) return null;
    const identity = [
      baseUrl.pathname,
      diskManifest.totalBytes,
      chunkSize,
      totalChunks,
      diskManifest.presentCount || 0,
      diskManifest.packedBytes || 0,
      diskManifest.compression || "",
      diskManifest.sha256 || "",
      manifestEtag || "",
    ].join("|");
    const fileName = `disk-chunks-${hashTagHex(identity)}.kdc`;
    const fh = await dir.getFileHandle(fileName, { create: true });
    if (typeof fh.createSyncAccessHandle !== "function") {
      return null;
    }
    const handle = await fh.createSyncAccessHandle();
    const dirBytes = totalChunks * OPFS_DISK_CACHE_ENTRY_BYTES;
    const dataStart = OPFS_DISK_CACHE_HEADER_BYTES + dirBytes;
    const offsets = new BigUint64Array(totalChunks);
    const lens = new Uint32Array(totalChunks);
    const crcs = new Uint32Array(totalChunks);
    let nextWriteOffset = dataStart;
    let cachedCount = 0;

    const fileSize = handle.getSize();
    let validExisting = false;
    if (fileSize >= dataStart) {
      const hdr = new Uint8Array(OPFS_DISK_CACHE_HEADER_BYTES);
      if (handle.read(hdr, { at: 0 }) === OPFS_DISK_CACHE_HEADER_BYTES) {
        const hv = new DataView(hdr.buffer);
        const magic = hv.getUint32(0, true);
        const ver = hv.getUint32(4, true);
        const fChunks = hv.getUint32(8, true);
        const fChunkSize = hv.getUint32(12, true);
        const fNext = Number(hv.getBigUint64(16, true));
        const fCount = hv.getUint32(24, true);
        if (
          magic === OPFS_DISK_CACHE_MAGIC &&
          ver === OPFS_DISK_CACHE_VERSION &&
          fChunks === totalChunks &&
          fChunkSize === chunkSize &&
          fNext >= dataStart &&
          fNext <= fileSize
        ) {
          const dirBuf = new Uint8Array(dirBytes);
          if (handle.read(dirBuf, { at: OPFS_DISK_CACHE_HEADER_BYTES }) === dirBytes) {
            const dv = new DataView(dirBuf.buffer);
            for (let i = 0; i < totalChunks; i++) {
              const base = i * OPFS_DISK_CACHE_ENTRY_BYTES;
              const off = dv.getBigUint64(base, true);
              const len = dv.getUint32(base + 8, true);
              const crc = dv.getUint32(base + 12, true);
              if (off >= BigInt(dataStart) && Number(off) + len <= fNext && len > 0) {
                offsets[i] = off;
                lens[i] = len;
                crcs[i] = crc;
              }
            }
            nextWriteOffset = fNext;
            cachedCount = fCount;
            validExisting = true;
          }
        }
      }
    }

    if (!validExisting) {
      handle.truncate(0);
      const initBuf = new Uint8Array(dataStart);
      const hv = new DataView(initBuf.buffer);
      hv.setUint32(0, OPFS_DISK_CACHE_MAGIC, true);
      hv.setUint32(4, OPFS_DISK_CACHE_VERSION, true);
      hv.setUint32(8, totalChunks >>> 0, true);
      hv.setUint32(12, chunkSize >>> 0, true);
      hv.setBigUint64(16, BigInt(dataStart), true);
      hv.setUint32(24, 0, true);
      hv.setUint32(28, 0, true);
      handle.write(initBuf, { at: 0 });
      handle.flush();
      nextWriteOffset = dataStart;
      cachedCount = 0;
    }

    opfsDiskCache = new OpfsDiskChunkCache(
      handle,
      totalChunks,
      chunkSize,
      offsets,
      lens,
      crcs,
      nextWriteOffset,
      cachedCount,
    );
    void pruneOldDiskCaches(dir, fileName);
    return opfsDiskCache;
  } catch {
    // Clean fallback to XHR if OPFS is unavailable or locked by another worker/tab.
    opfsDiskCache = null;
    return null;
  }
}

function fetchUrlSyncArrayBuffer(url) {
  const xhr = new XMLHttpRequest();
  xhr.open("GET", url, false);
  xhr.responseType = "arraybuffer";
  xhr.send(null);
  if (xhr.status < 200 || xhr.status >= 300 || !xhr.response) {
    return null;
  }
  return new Uint8Array(xhr.response);
}

async function fetchUrlAsyncBytes(url) {
  const res = await fetch(url);
  if (!res.ok) return null;
  return new Uint8Array(await res.arrayBuffer());
}

/**
 * Demand-paged VirtIO-Blk chunk fetcher for `host_fetch_disk_chunk`.
 * Hits OPFS `FileSystemSyncAccessHandle` synchronously (~0.1 ms, zero JSPI suspend);
 * on cold R2 misses, uses async `fetch()` via JSPI when active or sync XHR fallback.
 */
const hostFetchDiskChunk = createJspiChunkFetcher({
  readCacheSync: (chunkIdx, dstCap) => (opfsDiskCache ? opfsDiskCache.readSync(chunkIdx, dstCap) : null),
  writeCacheSync: (chunkIdx, data) => {
    if (opfsDiskCache) opfsDiskCache.writeSync(chunkIdx, data);
  },
  resolveUrl: (chunkIdx) => {
    if (!diskBaseUrl) return null;
    const rel = chunkPathTemplate.replace("{idx}", String(chunkIdx));
    return safeJoinUrl(diskBaseUrl, rel);
  },
  fetchAsync: fetchUrlAsyncBytes,
  fetchSync: fetchUrlSyncArrayBuffer,
  getMemoryBuffer: () => (wasmMemory ? wasmMemory.buffer : null),
  canSuspend: () => jspiEnabled && stepInFlight,
  onCacheHit: (_len, elapsedMs) => {
    opfsDiskHits++;
    opfsHitTotalMs += elapsedMs;
  },
  onNetworkMiss: (_len, elapsedMs, viaJspi) => {
    opfsDiskMisses++;
    xhrMissTotalMs += elapsedMs;
    if (viaJspi) jspiDiskMisses++;
  },
});

async function openOpfsRoot() {
  try {
    if (!self.navigator?.storage?.getDirectory) return null;
    const root = await self.navigator.storage.getDirectory();
    return await root.getDirectoryHandle("kido-wasm-cache-v1", { create: true });
  } catch {
    return null;
  }
}

async function readOpfsAsset(key, expectedBytes) {
  try {
    const dir = await openOpfsRoot();
    if (!dir) return null;
    const fh = await dir.getFileHandle(key);
    const file = await fh.getFile();
    if (expectedBytes > 0 && file.size !== expectedBytes) {
      return null;
    }
    return new Uint8Array(await file.arrayBuffer());
  } catch {
    return null;
  }
}

async function writeOpfsAsset(key, bytes) {
  try {
    const dir = await openOpfsRoot();
    if (!dir) return;
    const safeBytes = toUnsharedBytes(bytes);
    const fh = await dir.getFileHandle(key, { create: true });
    if (typeof fh.createSyncAccessHandle === "function") {
      const access = await fh.createSyncAccessHandle();
      try {
        access.truncate(0);
        access.write(safeBytes, { at: 0 });
        access.flush();
      } finally {
        access.close();
      }
      return;
    }
    if (typeof fh.createWritable === "function") {
      const w = await fh.createWritable();
      await w.write(safeBytes);
      await w.close();
    }
  } catch {
    // OPFS caching is best-effort.
  }
}

function sanitizeCacheTag(str) {
  return String(str).replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 64);
}

async function fetchBinaryWithProgress(url, cacheKey, expectedBytes, label, options = {}) {
  const awaitCacheWrite = Boolean(options?.awaitCacheWrite);
  if (cacheKey) {
    const cached = await readOpfsAsset(cacheKey, expectedBytes);
    if (cached) {
      self.postMessage({
        type: "progress",
        label,
        loaded: cached.byteLength,
        total: cached.byteLength,
        cached: true,
      });
      return { bytes: cached, cached: true };
    }
  }

  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${url}`);
  }
  const headerLen = Number(res.headers.get("content-length") || 0);
  const total = headerLen || expectedBytes || 0;

  if (!res.body) {
    const buf = new Uint8Array(await res.arrayBuffer());
    self.postMessage({
      type: "progress",
      label,
      loaded: buf.byteLength,
      total: total || buf.byteLength,
      cached: false,
    });
    if (cacheKey) {
      if (awaitCacheWrite) {
        await writeOpfsAsset(cacheKey, buf);
      } else {
        void writeOpfsAsset(cacheKey, buf);
      }
    }
    return { bytes: buf, cached: false };
  }

  const reader = res.body.getReader();
  // Pre-allocate a single buffer when Content-Length is known so large snapshot
  // downloads do not double peak JS heap (chunks[] + merged Uint8Array).
  let prealloc = headerLen > 0 ? new Uint8Array(headerLen) : null;
  let chunks = prealloc ? null : [];
  let loaded = 0;
  let lastEmit = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (prealloc) {
      if (loaded + value.byteLength <= prealloc.byteLength) {
        prealloc.set(value, loaded);
      } else {
        chunks = [prealloc.subarray(0, loaded), value];
        prealloc = null;
      }
    } else {
      chunks.push(value);
    }
    loaded += value.byteLength;
    const now = performance.now();
    if (now - lastEmit >= 50 || (total > 0 && loaded >= total)) {
      lastEmit = now;
      self.postMessage({
        type: "progress",
        label,
        loaded,
        total: total || loaded,
        cached: false,
      });
    }
  }

  let merged;
  if (prealloc) {
    merged = loaded === prealloc.byteLength ? prealloc : prealloc.slice(0, loaded);
    prealloc = null;
  } else {
    merged = new Uint8Array(loaded);
    let off = 0;
    for (const c of chunks) {
      merged.set(c, off);
      off += c.byteLength;
    }
    chunks.length = 0;
  }
  self.postMessage({
    type: "progress",
    label,
    loaded,
    total: total || loaded,
    cached: false,
  });
  if (cacheKey) {
    if (awaitCacheWrite) {
      await writeOpfsAsset(cacheKey, merged);
    } else {
      void writeOpfsAsset(cacheKey, merged);
    }
  }
  return { bytes: merged, cached: false };
}

function initJitTablePool() {
  wasmTable =
    wasmExports?.__indirect_function_table instanceof WebAssembly.Table
      ? wasmExports.__indirect_function_table
      : null;
  jitTableBase = 0;
  jitTableCapacity = 0;
  jitNextAllocSlot = 0;
  jitFreeSlots.length = 0;
  jitCompiledPages.clear();
  jitInFlightPages.clear();
  jitEnvImports = null;

  if (!wasmTable || !wasmMemory) return;
  try {
    jitTableBase = wasmTable.grow(JIT_TABLE_GROW_PRIMARY);
    jitTableCapacity = JIT_TABLE_GROW_PRIMARY;
  } catch {
    try {
      jitTableBase = wasmTable.grow(JIT_TABLE_GROW_FALLBACK);
      jitTableCapacity = JIT_TABLE_GROW_FALLBACK;
    } catch {
      jitTableBase = 0;
      jitTableCapacity = 0;
    }
  }
  jitNextAllocSlot = jitTableBase;
  if (jitTableCapacity > 0) {
    jitEnvImports = {
      env: {
        memory: wasmMemory,
        jit_table: wasmTable,
        jit_slow_load: wasmExports.jit_slow_load,
        jit_slow_store: wasmExports.jit_slow_store,
        jit_slow_load_v128: wasmExports.jit_slow_load_v128,
        jit_slow_store_v128: wasmExports.jit_slow_store_v128,
        jit_interp_one: wasmExports.jit_interp_one,
        jit_dc_zva: wasmExports.jit_dc_zva,
        jit_tlb_refill: wasmExports.jit_tlb_refill || (() => 0),
      },
    };
  }
}

function allocJitSlot() {
  if (jitTableCapacity === 0) return 0;
  if (jitNextAllocSlot < jitTableBase + jitTableCapacity) {
    return jitNextAllocSlot++;
  }
  // FIFO quarantine recycle to avoid ABA races across secondary SMP workers.
  if (jitFreeSlots.length > 0) {
    return jitFreeSlots.shift();
  }
  return 0;
}

function freeJitSlot(slot) {
  if (!wasmTable || slot < jitTableBase || slot >= jitTableBase + jitTableCapacity) return;
  try {
    wasmTable.set(slot, null);
  } catch {
    // Ignore table clear errors.
  }
  jitFreeSlots.push(slot);
}

function broadcastKiritoInstall(entry) {
  if (!wasmIsSmp || secondaryWorkers.length === 0) return;
  const gen = wasmExports?.vm_smp_generation ? (wasmExports.vm_smp_generation() >>> 0) : 0;
  const installSeq = wasmExports?.vm_smp_jit_notify_posted
    ? (wasmExports.vm_smp_jit_notify_posted() >>> 0)
    : 0;
  for (const sw of secondaryWorkers) {
    try {
      sw.worker.postMessage({
        type: "kirito-install",
        generation: gen,
        installSeq,
        pa: entry.pa,
        va: entry.va,
        slot: entry.slot,
        entries: entry.entries,
        pageHash: entry.pageHash,
        module: entry.module,
      });
    } catch {
      sw.worker.postMessage({
        type: "kirito-install",
        generation: gen,
        installSeq,
        pa: entry.pa,
        va: entry.va,
        slot: entry.slot,
        entries: entry.entries,
        pageHash: entry.pageHash,
        wasmBytes: entry.wasmBytes,
      });
    }
  }
}

function broadcastKiritoInvalidate(pa, slot) {
  if (!wasmIsSmp || secondaryWorkers.length === 0) return;
  const gen = wasmExports?.vm_smp_generation ? (wasmExports.vm_smp_generation() >>> 0) : 0;
  for (const sw of secondaryWorkers) {
    sw.worker.postMessage({
      type: "kirito-invalidate",
      generation: gen,
      pa,
      slot,
    });
  }
  wasmExports?.vm_smp_wake_all?.();
}

function applyKiritoFeatureMask() {
  activeKiritoFeatureMask = resolveKiritoFeatureMask(wasmRuntimeFeatures, kiritoFeatureOverrides);
  if (wasmExports?.vm_kirito_set_features) {
    activeKiritoFeatureMask = wasmExports.vm_kirito_set_features(activeKiritoFeatureMask >>> 0) >>> 0;
  }
}

function resetJitPoolForNewVm() {
  if (wasmTable) {
    for (const pageRec of jitCompiledPages.values()) {
      for (const rec of pageRec.records) {
        try {
          wasmTable.set(rec.slot, null);
        } catch {
          // Ignore clear errors.
        }
      }
    }
  }
  jitCompiledPages.clear();
  jitInFlightPages.clear();
  jitDeferredOffsets.clear();
  jitFreeSlots.length = 0;
  jitNextAllocSlot = jitTableBase;
  jitHotPagesObserved = 0;
  jitCompileErrors = 0;

  applyKiritoFeatureMask();
  if (jitEnabledByConfig && wasmExports?.vm_jit_init && jitTableBase > 0 && jitTableCapacity > 0) {
    wasmExports.vm_jit_init(jitTableBase >>> 0, jitTableCapacity >>> 0, JIT_DEFAULT_HOT_THRESHOLD);
  }
}

async function compileAndInstallJitEntry(pa, va, triggerOff, expectedBootGen) {
  const flightKey = `${pa}:${triggerOff}`;
  try {
    if (
      !wasmExports?.vm_kirito_compile_page ||
      !jitEnvImports ||
      !wasmTable ||
      !wasmMemory ||
      !jitEntriesPtr
    ) {
      return;
    }

    new Uint32Array(wasmMemory.buffer, jitEntriesPtr, 1)[0] = triggerOff >>> 0;

    const useSmp = wasmIsSmp && activeVcpus > 1;
    const wasmLen =
      wasmExports.vm_kirito_compile_page(
        pa,
        va,
        jitEntriesPtr,
        1,
        useSmp ? 1 : 0,
        wasmIsSmp ? activeSmpMaxMemoryPages : 0,
      ) | 0;
    if (wasmLen <= 0) {
      return;
    }

    const outPtr = wasmExports.vm_kirito_out_ptr() >>> 0;
    const entPtr = wasmExports.vm_kirito_entries_ptr() >>> 0;
    const entLen = wasmExports.vm_kirito_entries_len() >>> 0;
    const pageHash = wasmExports.vm_kirito_page_hash ? wasmExports.vm_kirito_page_hash() : 0n;
    if (!outPtr) return;

    // Copy into unshared JS ArrayBuffers BEFORE awaiting async WebAssembly.compile (Safari SAB safe!).
    const wasmBytes = new Uint8Array(wasmLen);
    wasmBytes.set(new Uint8Array(wasmMemory.buffer, outPtr, wasmLen));
    const entries = new Uint32Array(entLen);
    if (entLen > 0 && entPtr) {
      entries.set(new Uint32Array(wasmMemory.buffer, entPtr, entLen));
    }

    const mod = await WebAssembly.compile(wasmBytes);
    if (!running || expectedBootGen !== metalBootGen || !wasmExports) return;
    if (!jitInFlightPages.has(flightKey)) return;

    const inst = await WebAssembly.instantiate(mod, jitEnvImports);
    if (!running || expectedBootGen !== metalBootGen || !wasmExports) return;
    if (!jitInFlightPages.has(flightKey)) return;

    const entryFn = inst.exports.run;
    if (typeof entryFn !== "function") return;

    // Immutable per-entry unit: always allocate a fresh permanent table slot so hot code never resets to Liftoff!
    const slot = allocJitSlot();
    if (slot === 0) return;

    wasmTable.set(slot, entryFn);
    const copyLen = Math.min(entries.length, JIT_MAX_ENTRIES_PER_PAGE);
    if (copyLen > 0) {
      new Uint32Array(wasmMemory.buffer, jitEntriesPtr, copyLen).set(entries.subarray(0, copyLen));
    }
    const rc = wasmExports.vm_jit_register_compiled_page_entries
      ? wasmExports.vm_jit_register_compiled_page_entries(
          pa,
          va,
          slot >>> 0,
          copyLen > 0 ? jitEntriesPtr : 0,
          copyLen >>> 0,
          pageHash,
        ) | 0
      : wasmExports.vm_jit_register_compiled_page(pa, va, slot >>> 0) | 0;
    if (rc !== 0) {
      freeJitSlot(slot);
      return;
    }

    let pageRec = jitCompiledPages.get(pa);
    const sameHalf = pageRec && ((pageRec.va ^ va) >> 55n) === 0n;
    if (!sameHalf) {
      if (pageRec) {
        for (const oldRec of pageRec.records) freeJitSlot(oldRec.slot);
      }
      pageRec = { va, compiledOffsets: new Set(), records: [] };
      jitCompiledPages.set(pa, pageRec);
    }
    pageRec.va = va;
    pageRec.compiledOffsets.add(triggerOff);
    for (let i = 0; i < copyLen; i++) {
      pageRec.compiledOffsets.add(entries[i] >>> 0);
    }

    const record = wasmIsSmp
      ? {
          pa,
          va,
          slot,
          entries: entries.subarray(0, copyLen),
          pageHash,
          module: mod,
          wasmBytes,
        }
      : {
          pa,
          va,
          slot,
        };
    pageRec.records.push(record);
    if (wasmIsSmp) {
      broadcastKiritoInstall(record);
    }
  } catch {
    jitCompileErrors++;
    // Non-fatal: interpreter seamlessly continues executing the page.
  } finally {
    jitInFlightPages.delete(flightKey);
  }
}

function pollJitRuntime(deferCompile = false) {
  if (!jitEnabledByConfig || !wasmExports || !wasmMemory || jitTableCapacity === 0) return;

  // 1. Drain SMC / IC IVAU invalidated PAs and recycle all immutable table slots on each PA.
  if (wasmExports.vm_jit_poll_invalidations && jitInvPtr) {
    const count = wasmExports.vm_jit_poll_invalidations(jitInvPtr, 64) | 0;
    if (count > 0) {
      const invView = new BigUint64Array(wasmMemory.buffer, jitInvPtr, count);
      for (let i = 0; i < count; i++) {
        const pa = invView[i];
        if (pa === 0xffffffffffffffffn) {
          for (const pageRec of jitCompiledPages.values()) {
            for (const rec of pageRec.records) freeJitSlot(rec.slot);
          }
          jitCompiledPages.clear();
          jitInFlightPages.clear();
          jitDeferredOffsets.clear();
          broadcastKiritoInvalidate(0xffffffffffffffffn, 0);
        } else {
          const prefix = `${pa}:`;
          for (const key of jitInFlightPages) {
            if (key.startsWith(prefix)) jitInFlightPages.delete(key);
          }
          const existing = jitCompiledPages.get(pa);
          if (existing) {
            jitCompiledPages.delete(pa);
            for (const rec of existing.records) freeJitSlot(rec.slot);
            broadcastKiritoInvalidate(pa, 0);
          }
        }
      }
    }
  }

  if (deferCompile) return;

  // 2. Drain hot per-entry compile requests and compile immutable position-independent units.
  if (wasmExports.vm_jit_poll_compile_request && wasmExports.vm_kirito_compile_page && jitPollPtr) {
    const myGen = metalBootGen;
    let launched = 0;
    for (let i = 0; i < 32; i++) {
      if (launched >= JIT_MAX_COMPILES_PER_SLICE) break;
      if (jitInFlightPages.size >= JIT_MAX_INFLIGHT_COMPILES) break;
      const got =
        wasmExports.vm_jit_poll_compile_request(
          jitPollPtr,
          jitPollPtr + 8,
          jitPollPtr + 16,
          jitPollPtr + 20,
        ) | 0;
      if (got <= 0) break;
      jitHotPagesObserved++;
      const dv = new DataView(wasmMemory.buffer, jitPollPtr, 24);
      const pa = dv.getBigUint64(0, true);
      const va = dv.getBigUint64(8, true);
      const ramPtr = dv.getUint32(16, true);
      const byteLen = dv.getUint32(20, true);
      if (byteLen === 0 || ramPtr === 0) {
        continue;
      }
      const triggerOff = Number(va & 0xffcn) >>> 0;
      const existing = jitCompiledPages.get(pa);
      if (existing && ((existing.va ^ va) >> 55n) === 0n && existing.compiledOffsets.has(triggerOff)) {
        continue;
      }
      const flightKey = `${pa}:${triggerOff}`;
      if (jitInFlightPages.has(flightKey)) {
        continue;
      }
      jitInFlightPages.add(flightKey);
      launched++;
      void compileAndInstallJitEntry(pa, va, triggerOff, myGen);
    }
  }
}

function encodeUleb128(v) {
  const out = [];
  let n = v >>> 0;
  do {
    let b = n & 0x7f;
    n >>>= 7;
    if (n !== 0) b |= 0x80;
    out.push(b);
  } while (n !== 0);
  return out;
}

function encodeSleb128(v) {
  const out = [];
  let n = Number(v);
  let more = true;
  while (more) {
    let b = n & 0x7f;
    n >>= 7;
    if ((n === 0 && (b & 0x40) === 0) || (n === -1 && (b & 0x40) !== 0)) {
      more = false;
    } else {
      b |= 0x80;
    }
    out.push(b);
  }
  return out;
}

function encodeWasmStr(s) {
  const bytes = textEncoder.encode(s);
  return [...encodeUleb128(bytes.length), ...bytes];
}

function encodeWasmSection(id, payload) {
  return [id, ...encodeUleb128(payload.length), ...payload];
}

/**
 * Emit a minimal, spec-valid Wasm JIT test module importing `env.memory`, `env.jit_table`,
 * and `env.jit_slow_load`, and exporting `run(cpu_ptr: i32, pc_off: i32) -> i32`.
 * Used to verify zero-JS-crossing Rust `call_indirect` dispatch + shared linear memory +
 * re-entrant slow helpers in real browsers.
 */
function buildSelfTestJitWasmModule(insnCountOff) {
  const typeSection = encodeWasmSection(1, [
    2,
    // type 0: jit_slow_load (i32, i64, i32) -> i64
    WASM_OP.FUNC_TYPE, 3, WASM_OP.I32, WASM_OP.I64, WASM_OP.I32, 1, WASM_OP.I64,
    // type 1: run (i32, i32) -> i32
    WASM_OP.FUNC_TYPE, 2, WASM_OP.I32, WASM_OP.I32, 1, WASM_OP.I32,
  ]);
  const memLimits = wasmIsSmp
    ? [0x03, 0x01, ...encodeUleb128(activeSmpMaxMemoryPages)]
    : [0x00, 0x01];
  const importSection = encodeWasmSection(2, [
    3,
    ...encodeWasmStr("env"), ...encodeWasmStr("memory"), 0x02, ...memLimits,
    ...encodeWasmStr("env"), ...encodeWasmStr("jit_table"), 0x01, WASM_OP.FUNCREF, 0x00, 0x01,
    ...encodeWasmStr("env"), ...encodeWasmStr("jit_slow_load"), 0x00, 0x00,
  ]);
  const funcSection = encodeWasmSection(3, [1, 1]);
  const exportSection = encodeWasmSection(7, [1, ...encodeWasmStr("run"), 0x00, 0x01]);

  const body = [
    0x00, // 0 local declarations
    // x[0] (offset 0) += 0x1234
    WASM_OP.LOCAL_GET, 0x00,
    WASM_OP.LOCAL_GET, 0x00,
    WASM_OP.I64_LOAD, 0x03, 0x00,
    WASM_OP.I64_CONST, ...encodeSleb128(0x1234),
    WASM_OP.I64_ADD,
    WASM_OP.I64_STORE, 0x03, 0x00,
    // x[1] (offset 8) = u64(pc_off)
    WASM_OP.LOCAL_GET, 0x00,
    WASM_OP.LOCAL_GET, 0x01,
    WASM_OP.I64_EXTEND_U,
    WASM_OP.I64_STORE, 0x03, 0x08,
    // x[3] (offset 24) = env.jit_slow_load(cpu_ptr, x[2] (offset 16), 4)
    WASM_OP.LOCAL_GET, 0x00,
    WASM_OP.LOCAL_GET, 0x00,
    WASM_OP.LOCAL_GET, 0x00,
    WASM_OP.I64_LOAD, 0x03, 0x10,
    WASM_OP.I32_CONST, 0x04,
    WASM_OP.CALL, 0x00,
    WASM_OP.I64_STORE, 0x03, 0x18,
    // insn_count += 1000
    WASM_OP.LOCAL_GET, 0x00,
    WASM_OP.LOCAL_GET, 0x00,
    WASM_OP.I64_LOAD, 0x03, ...encodeUleb128(insnCountOff),
    WASM_OP.I64_CONST, ...encodeSleb128(1000),
    WASM_OP.I64_ADD,
    WASM_OP.I64_STORE, 0x03, ...encodeUleb128(insnCountOff),
    // return 0 (JIT_EXIT_BUDGET)
    WASM_OP.I32_CONST, 0x00,
    WASM_OP.END,
  ];
  const codeSection = encodeWasmSection(10, [1, ...encodeUleb128(body.length), ...body]);

  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...typeSection,
    ...importSection,
    ...funcSection,
    ...exportSection,
    ...codeSection,
  ]);
}

async function runJitTableSelfTest(requestId) {
  try {
    if (
      !wasmExports ||
      !wasmMemory ||
      !wasmTable ||
      !jitEnvImports ||
      !wasmExports.vm_jit_probe_slot
    ) {
      throw new Error("JIT table pool is not initialized");
    }
    const insnCountOff = wasmExports.vm_jit_insn_count_offset
      ? wasmExports.vm_jit_insn_count_offset() >>> 0
      : 800;
    const pcOff = wasmExports.vm_jit_pc_offset ? wasmExports.vm_jit_pc_offset() >>> 0 : 272;
    const cpuStateBytes = wasmExports.vm_jit_cpu_state_size
      ? wasmExports.vm_jit_cpu_state_size() >>> 0
      : 896;
    const allocBytes = cpuStateBytes + 16;

    const wasmBytes = buildSelfTestJitWasmModule(insnCountOff);
    const tComp0 = performance.now();
    const mod = await WebAssembly.compile(wasmBytes);
    const compileMs = performance.now() - tComp0;

    const tInst0 = performance.now();
    const inst = await WebAssembly.instantiate(mod, jitEnvImports);
    const instantiateMs = performance.now() - tInst0;

    const slot = allocJitSlot();
    if (slot === 0) {
      throw new Error("No free JIT table slot");
    }

    const rawBuf = wasmExports.wasm_alloc(allocBytes) >>> 0;
    if (!rawBuf) {
      freeJitSlot(slot);
      throw new Error("wasm_alloc failed for scratch JitCpuState");
    }
    const alignedPtr = (rawBuf + 15) & ~15;
    try {
      wasmTable.set(slot, inst.exports.run);
      const cpuStatePtr = wasmExports.vm_jit_get_cpu_state_ptr() >>> 0;
      const liveDv = new DataView(wasmMemory.buffer, cpuStatePtr, cpuStateBytes);
      const livePc = liveDv.getBigUint64(pcOff, true);

      const scratchU8 = new Uint8Array(wasmMemory.buffer, alignedPtr, cpuStateBytes);
      scratchU8.fill(0);
      const dv = new DataView(wasmMemory.buffer, alignedPtr, cpuStateBytes);
      dv.setBigUint64(0, 42n, true); // x[0]
      dv.setBigUint64(16, livePc, true); // x[2] = valid VA for jit_slow_load

      const exitCode = wasmExports.vm_jit_probe_slot(slot >>> 0, alignedPtr >>> 0, 0x104) >>> 0;
      const x0 = dv.getBigUint64(0, true);
      const x1 = dv.getBigUint64(8, true);
      const x3 = dv.getBigUint64(24, true);
      const insnCount = dv.getBigUint64(insnCountOff, true);

      const ok =
        exitCode === 0 &&
        x0 === 42n + 0x1234n &&
        x1 === 0x104n &&
        insnCount === 1000n &&
        cpuStatePtr !== 0 &&
        (cpuStatePtr & 15) === 0;

      // Benchmark 10,000 zero-JS-crossing Rust->Wasm call_indirect + env.jit_slow_load calls.
      const iters = 10_000;
      const tBench0 = performance.now();
      for (let i = 0; i < iters; i++) {
        wasmExports.vm_jit_probe_slot(slot >>> 0, alignedPtr >>> 0, 0x104);
      }
      const benchMs = performance.now() - tBench0;
      const nsPerCall = benchMs > 0 ? (benchMs * 1e6) / iters : 0;

      self.postMessage({
        type: "jit-self-test-result",
        requestId,
        ok,
        exitCode,
        compileMs,
        instantiateMs,
        benchMs,
        nsPerCall,
        iters,
        x0: x0.toString(),
        x1: x1.toString(),
        x3: `0x${x3.toString(16)}`,
        insnCount: insnCount.toString(),
        tableBase: jitTableBase,
        tableCapacity: jitTableCapacity,
        tableLength: wasmTable.length,
        cpuStatePtr,
      });
    } finally {
      freeJitSlot(slot);
      wasmExports.wasm_dealloc(rawBuf, allocBytes);
    }
  } catch (err) {
    self.postMessage({
      type: "jit-self-test-result",
      requestId,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
}

function hostNowMs() {
  const now = performance.now();
  return now > 0 ? now : 0;
}

async function compileWasmFromUrl(urlStr) {
  const validatedWasm = assertSameOriginHttpUrl(urlStr, false);
  const res = await fetch(validatedWasm.href);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${validatedWasm.href}`);
  }
  if (typeof WebAssembly.compileStreaming === "function") {
    try {
      return await WebAssembly.compileStreaming(res.clone());
    } catch {
      // Fall through to ArrayBuffer compile.
    }
  }
  const buf = await res.arrayBuffer();
  return await WebAssembly.compile(buf);
}

function initWorker0TlsIfNeeded(exportsObj) {
  if (typeof exportsObj.__wasm_init_tls !== "function") return;
  const tlsSize = Number(exportsObj.__tls_size?.value || 0);
  const tlsAlign = Math.max(16, Number(exportsObj.__tls_align?.value || 16));
  if (tlsSize <= 0) return;
  const rawPtr = exportsObj.wasm_alloc(tlsSize + tlsAlign) >>> 0;
  if (!rawPtr) {
    throw new Error("wasm_alloc failed for worker 0 TLS");
  }
  const alignedPtr = ((rawPtr + tlsAlign - 1) & ~(tlsAlign - 1)) >>> 0;
  exportsObj.__wasm_init_tls(alignedPtr);
}

/**
 * Demand-paged 64 KiB RAM chunk fetch for `host_fetch_ram_chunk`.
 * Hits local OPFS CAS pool (~0.03 ms, zero JSPI suspend) first; on cold R2 misses,
 * uses async `fetch()` via JSPI when active or sync XHR fallback.
 */
const hostFetchRamChunk = createJspiChunkFetcher({
  readCacheSync: (chunkIdx) => {
    const hashHex = ramCasHashByChunk.get(chunkIdx);
    if (!hashHex) return null;
    return ramCasPool.getSync(hashHex);
  },
  writeCacheSync: (chunkIdx, data) => {
    const hashHex = ramCasHashByChunk.get(chunkIdx);
    if (hashHex) ramCasPool.putSync(hashHex, data);
  },
  resolveUrl: (chunkIdx) => {
    if (!ramBaseUrl) return null;
    const hashHex = ramCasHashByChunk.get(chunkIdx);
    if (!hashHex) return null;
    const rel = ramChunkTemplate.replace("{hash}", hashHex);
    return safeJoinUrl(ramBaseUrl, rel);
  },
  fetchAsync: fetchUrlAsyncBytes,
  fetchSync: fetchUrlSyncArrayBuffer,
  getMemoryBuffer: () => (wasmMemory ? wasmMemory.buffer : null),
  canSuspend: () => jspiEnabled && stepInFlight,
  onNetworkMiss: (_len, _ms, viaJspi) => {
    if (viaJspi) jspiRamMisses++;
  },
});

function readRamCasTablesFromWasm() {
  ramCasHashByChunk = new Map();
  ramCasPairsForWorkers = [];
  if (!wasmExports || !wasmMemory || !wasmExports.vm_ram_cas_table_ptr) {
    return { allEntries: [], missingEntries: [] };
  }
  const allPtr = wasmExports.vm_ram_cas_table_ptr() >>> 0;
  const allLen = wasmExports.vm_ram_cas_table_len() >>> 0;
  let allEntries = [];
  if (allPtr && allLen > 0) {
    const copy = new Uint8Array(allLen);
    copy.set(new Uint8Array(wasmMemory.buffer, allPtr, allLen));
    allEntries = decodeCasTable(copy);
    for (const e of allEntries) {
      ramCasHashByChunk.set(e.chunkIdx, e.hashHex);
      ramCasPairsForWorkers.push(e.chunkIdx, e.hashHex);
    }
  }
  const missPtr = wasmExports.vm_ram_missing_table_ptr() >>> 0;
  const missLen = wasmExports.vm_ram_missing_table_len() >>> 0;
  let missingEntries = [];
  if (missPtr && missLen > 0) {
    const copy = new Uint8Array(missLen);
    copy.set(new Uint8Array(wasmMemory.buffer, missPtr, missLen));
    missingEntries = decodeCasTable(copy);
  }
  return { allEntries, missingEntries };
}

async function startRamPrefetchLoop(missingEntries, baseUrl, expectedBootGen) {
  if (!Array.isArray(missingEntries) || missingEntries.length === 0) return;
  if (!wasmExports || !wasmExports.vm_ram_inject_chunk) return;
  const myPrefetchGen = ++ramPrefetchGeneration;
  const BATCH = 8;

  const injectOne = (chunkIdx, compBytes) => {
    if (
      expectedBootGen !== metalBootGen ||
      myPrefetchGen !== ramPrefetchGeneration ||
      !wasmExports ||
      !wasmMemory
    ) {
      return;
    }
    const len = compBytes.byteLength;
    if (len === 0 || len > 80 * 1024) return;
    const ptr = wasmExports.wasm_alloc(len) >>> 0;
    if (!ptr) return;
    try {
      new Uint8Array(wasmMemory.buffer, ptr, len).set(compBytes);
      wasmExports.vm_ram_inject_chunk(chunkIdx >>> 0, ptr, len);
    } finally {
      wasmExports.wasm_dealloc(ptr, len);
    }
  };

  // Phase 1: Drain any chunks already cached in local OPFS CAS pool immediately (zero network!).
  const netNeeded = [];
  let opfsInjected = 0;
  for (let i = 0; i < missingEntries.length; i++) {
    if (expectedBootGen !== metalBootGen || myPrefetchGen !== ramPrefetchGeneration) return;
    const e = missingEntries[i];
    const hit = ramCasPool.getSync(e.hashHex);
    if (hit) {
      injectOne(e.chunkIdx, hit);
      opfsInjected++;
      if ((opfsInjected & 31) === 0) {
        await new Promise((r) => setTimeout(r, 0));
      }
    } else {
      netNeeded.push(e);
    }
  }

  // Phase 2: Stream remaining cold chunks over parallel HTTP/2 fetches from Cloudflare R2.
  for (let i = 0; i < netNeeded.length; i += BATCH) {
    if (expectedBootGen !== metalBootGen || myPrefetchGen !== ramPrefetchGeneration) return;
    const slice = netNeeded.slice(i, i + BATCH);
    const results = await Promise.all(
      slice.map(async (e) => {
        try {
          const url = safeJoinUrl(baseUrl, ramChunkTemplate.replace("{hash}", e.hashHex));
          const res = await fetch(url);
          if (!res.ok) return null;
          const bytes = new Uint8Array(await res.arrayBuffer());
          ramCasPool.putSync(e.hashHex, bytes);
          return { chunkIdx: e.chunkIdx, bytes };
        } catch {
          return null;
        }
      }),
    );
    if (expectedBootGen !== metalBootGen || myPrefetchGen !== ramPrefetchGeneration) return;
    for (const r of results) {
      if (r) injectOne(r.chunkIdx, r.bytes);
    }
  }
  ramCasPool.flushIndexSync();
}

function allocateAdaptiveSharedMemory() {
  const tiers = isConstrainedMobileUa() ? SMP_MEMORY_TIERS_MOBILE : SMP_MEMORY_TIERS_DESKTOP;
  let lastErr = null;
  for (const pages of tiers) {
    try {
      const mem = new WebAssembly.Memory({
        initial: 256,
        maximum: pages,
        shared: true,
      });
      activeSmpMaxMemoryPages = pages;
      return mem;
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error("Failed to allocate SharedArrayBuffer Wasm memory");
}

async function ensureWasm(wasmUrl, precompiledModule, wantSmp = false, smpWasmUrl = null, precompiledSmpModule = null) {
  if (wasmExports) {
    applyKiritoFeatureMask();
    return;
  }

  jspiEnabled = Boolean(wasmRuntimeFeatures.jspi && kiritoFeatureOverrides?.jspi !== false);
  const diskChunkImport = jspiEnabled
    ? new WebAssembly.Suspending(hostFetchDiskChunk)
    : hostFetchDiskChunk;
  const ramChunkImport = jspiEnabled
    ? new WebAssembly.Suspending(hostFetchRamChunk)
    : hostFetchRamChunk;

  if (wantSmp && canUseSharedMemory() && (smpWasmUrl || precompiledSmpModule)) {
    try {
      const mod =
        precompiledSmpModule instanceof WebAssembly.Module
          ? precompiledSmpModule
          : await compileWasmFromUrl(smpWasmUrl);
      const sharedMemory = allocateAdaptiveSharedMemory();
      const smpImports = {
        env: {
          memory: sharedMemory,
          host_fetch_disk_chunk: diskChunkImport,
          host_fetch_ram_chunk: ramChunkImport,
          host_now_ms: hostNowMs,
        },
      };
      const instance = await WebAssembly.instantiate(mod, smpImports);
      if (instance.exports.vm_is_smp_build && instance.exports.vm_is_smp_build() === 1) {
        wasmModule = mod;
        wasmExports = instance.exports;
        wasmMemory = sharedMemory;
        wasmIsSmp = true;
        initWorker0TlsIfNeeded(wasmExports);
      }
    } catch {
      // Gracefully fall back to stable single-threaded Wasm when SMP build or SAB fails.
      wasmModule = null;
      wasmExports = null;
      wasmMemory = null;
      wasmIsSmp = false;
    }
  }

  if (!wasmExports) {
    const imports = {
      env: {
        host_fetch_disk_chunk: diskChunkImport,
        host_fetch_ram_chunk: ramChunkImport,
      },
    };
    let instance = null;
    if (precompiledModule instanceof WebAssembly.Module) {
      try {
        instance = await WebAssembly.instantiate(precompiledModule, imports);
        wasmModule = precompiledModule;
      } catch {
        instance = null;
      }
    }
    if (!instance) {
      const mod = await compileWasmFromUrl(wasmUrl);
      instance = await WebAssembly.instantiate(mod, imports);
      wasmModule = mod;
    }
    wasmExports = instance.exports;
    wasmMemory = wasmExports.memory;
    wasmIsSmp = false;
  }

  if (jspiEnabled) {
    try {
      wasmStepBatchWithTimeAsync = wasmExports.vm_step_batch_with_time
        ? WebAssembly.promising(wasmExports.vm_step_batch_with_time)
        : null;
      wasmStepBatchAsync = wasmExports.vm_step_batch
        ? WebAssembly.promising(wasmExports.vm_step_batch)
        : null;
    } catch {
      jspiEnabled = false;
      wasmStepBatchWithTimeAsync = null;
      wasmStepBatchAsync = null;
    }
  } else {
    wasmStepBatchWithTimeAsync = null;
    wasmStepBatchAsync = null;
  }

  statsPtr = wasmExports.wasm_alloc(64) >>> 0;
  jitStatsPtr = wasmExports.wasm_alloc(64) >>> 0;
  jitPollPtr = wasmExports.wasm_alloc(32) >>> 0;
  jitInvPtr = wasmExports.wasm_alloc(512) >>> 0;
  jitEntriesPtr = wasmExports.wasm_alloc(JIT_MAX_ENTRIES_PER_PAGE * 4) >>> 0;
  if (!statsPtr || !jitStatsPtr || !jitPollPtr || !jitInvPtr || !jitEntriesPtr) {
    throw new Error("wasm_alloc failed for telemetry/JIT buffers");
  }
  initJitTablePool();
  applyKiritoFeatureMask();
  if (wasmExports.vm_smp_stats) {
    smpStatsPtr = wasmExports.wasm_alloc(SMP_STATS_U64_COUNT * 8) >>> 0;
  }
  if (typeof console !== "undefined") {
    console.info(
      `[kido-wasm] features mask=0x${activeKiritoFeatureMask.toString(16)} jspi=${jspiEnabled} probed=${JSON.stringify(wasmRuntimeFeatures)}`,
    );
  }
}

function teardownSecondaryWorkersAsync(stopActiveVm = true, timeoutMs = 2000) {
  const existing = secondaryWorkers.splice(0);
  if (stopActiveVm && wasmExports && wasmExports.vm_smp_stop) {
    try {
      wasmExports.vm_smp_stop();
    } catch {
      // Ignore stop error during teardown.
    }
  }
  for (const entry of existing) {
    try {
      entry.worker.postMessage({ type: "stop" });
    } catch {
      // Ignore postMessage errors if worker already closed.
    }
  }

  const runTeardown = async () => {
    if (existing.length > 0) {
      let timerId = null;
      const timeoutPromise = new Promise((resolve) => {
        timerId = setTimeout(() => resolve("timeout"), timeoutMs);
      });
      await Promise.race([
        Promise.all(existing.map((e) => e.stoppedPromise)),
        timeoutPromise,
      ]);
      if (timerId !== null) {
        clearTimeout(timerId);
      }
    }

    // Confirm Rust's ActiveWorkerGuard has dropped every secondary Arc<SmpMachine>
    // before terminating workers or reclaiming stack/TLS allocations.
    if (wasmExports && typeof wasmExports.vm_smp_active_workers === "function") {
      const deadline = performance.now() + Math.min(500, timeoutMs);
      while ((wasmExports.vm_smp_active_workers() >>> 0) > 0 && performance.now() < deadline) {
        await new Promise((r) => setTimeout(r, 1));
      }
    }

    const activeRemaining =
      wasmExports && typeof wasmExports.vm_smp_active_workers === "function"
        ? wasmExports.vm_smp_active_workers() >>> 0
        : 0;

    for (const entry of existing) {
      if (!entry.isCleanStopped()) {
        // Never force-terminate a worker that may still hold Rust locks or Arc<SmpMachine>;
        // smp-worker.js calls self.close() as soon as its synchronous call unwinds.
        continue;
      }
      try {
        entry.worker.terminate();
      } catch {
        // Ignore worker terminate errors.
      }
    }

    if (activeRemaining === 0 && wasmExports && wasmExports.wasm_dealloc) {
      for (const entry of existing) {
        if (!entry.isCleanStopped()) {
          continue;
        }
        if (entry.stackPtr) {
          try {
            wasmExports.wasm_dealloc(entry.stackPtr, entry.stackSize);
          } catch {
            // Ignore dealloc errors during teardown.
          }
        }
        if (entry.tlsPtr && entry.tlsAllocSize > 0) {
          try {
            wasmExports.wasm_dealloc(entry.tlsPtr, entry.tlsAllocSize);
          } catch {
            // Ignore dealloc errors during teardown.
          }
        }
        if (entry.jitEntriesPtr && entry.jitEntriesSize > 0) {
          try {
            wasmExports.wasm_dealloc(entry.jitEntriesPtr, entry.jitEntriesSize);
          } catch {
            // Ignore dealloc errors during teardown.
          }
        }
      }
    }
  };

  secondaryTeardownChain = secondaryTeardownChain.then(runTeardown, runTeardown);
  return secondaryTeardownChain;
}

async function spawnSecondaryWorkers(numVcpus, expectedBootGen = metalBootGen) {
  await teardownSecondaryWorkersAsync(false);
  if (
    expectedBootGen !== metalBootGen ||
    !wasmIsSmp ||
    !wasmModule ||
    !wasmMemory ||
    !wasmExports ||
    numVcpus <= 1
  ) {
    return;
  }
  const generation = wasmExports.vm_smp_generation ? (wasmExports.vm_smp_generation() >>> 0) : 0;
  if (generation === 0) {
    return;
  }
  const tlsSize = Number(wasmExports.__tls_size?.value || 0);
  const tlsAlign = Math.max(16, Number(wasmExports.__tls_align?.value || 16));
  const workerJitEntriesSize = JIT_MAX_ENTRIES_PER_PAGE * 4;

  for (let vcpuId = 1; vcpuId < numVcpus; vcpuId++) {
    const stackPtr = wasmExports.wasm_alloc(SMP_WORKER_STACK_BYTES) >>> 0;
    if (!stackPtr) {
      throw new Error(`wasm_alloc failed for vCPU ${vcpuId} stack`);
    }
    const stackTop = ((stackPtr + SMP_WORKER_STACK_BYTES) & ~15) >>> 0;
    let tlsPtr = 0;
    let alignedTlsPtr = 0;
    const tlsAllocSize = tlsSize > 0 ? tlsSize + tlsAlign : 0;
    if (tlsAllocSize > 0) {
      tlsPtr = wasmExports.wasm_alloc(tlsAllocSize) >>> 0;
      if (!tlsPtr) {
        wasmExports.wasm_dealloc(stackPtr, SMP_WORKER_STACK_BYTES);
        throw new Error(`wasm_alloc failed for vCPU ${vcpuId} TLS`);
      }
      alignedTlsPtr = ((tlsPtr + tlsAlign - 1) & ~(tlsAlign - 1)) >>> 0;
    }
    let workerJitEntriesPtr = 0;
    if (jitEnabledByConfig && jitTableCapacity > 0 && jitTableBase > 0) {
      workerJitEntriesPtr = wasmExports.wasm_alloc(workerJitEntriesSize) >>> 0;
      if (!workerJitEntriesPtr) {
        wasmExports.wasm_dealloc(stackPtr, SMP_WORKER_STACK_BYTES);
        if (tlsPtr && tlsAllocSize > 0) {
          wasmExports.wasm_dealloc(tlsPtr, tlsAllocSize);
        }
        throw new Error(`wasm_alloc failed for vCPU ${vcpuId} JIT entries buffer`);
      }
    }

    let cleanStopped = false;
    let resolveStopped = null;
    const stoppedPromise = new Promise((resolve) => {
      resolveStopped = resolve;
    });
    const markStopped = (clean) => {
      if (clean) cleanStopped = true;
      if (resolveStopped) {
        const fn = resolveStopped;
        resolveStopped = null;
        fn(cleanStopped);
      }
    };

    const w = new Worker(new URL("./smp-worker.js", import.meta.url), {
      type: "module",
    });
    w.onmessage = (ev) => {
      const m = ev.data;
      if (m && m.type === "stopped") {
        markStopped(true);
        return;
      }
      if (m && m.type === "error") {
        markStopped(false);
        self.postMessage({
          type: "error",
          message: `vCPU ${vcpuId} worker error: ${m.message}`,
        });
      }
    };
    w.onerror = (err) => {
      markStopped(false);
      self.postMessage({
        type: "error",
        message: `vCPU ${vcpuId} worker crashed: ${err.message || "unknown error"}`,
      });
    };
    w.postMessage({
      type: "init",
      vcpuId,
      generation,
      wasmModule,
      memory: wasmMemory,
      stackTop,
      tlsPtr: alignedTlsPtr,
      jitEntriesPtr: workerJitEntriesPtr,
      diskBaseUrl: diskBaseUrl ? diskBaseUrl.href : null,
      chunkPathTemplate,
      ramBaseUrl: ramBaseUrl ? ramBaseUrl.href : null,
      ramChunkTemplate,
      ramCasPairs: ramCasPairsForWorkers,
      originMs: smpSharedOriginMs,
      jitTableBase: jitEnabledByConfig ? jitTableBase : 0,
      jitTableCapacity: jitEnabledByConfig ? jitTableCapacity : 0,
      hidden: pageHidden,
    });
    secondaryWorkers.push({
      vcpuId,
      worker: w,
      stackPtr,
      stackSize: SMP_WORKER_STACK_BYTES,
      tlsPtr,
      tlsAllocSize,
      jitEntriesPtr: workerJitEntriesPtr,
      jitEntriesSize: workerJitEntriesPtr ? workerJitEntriesSize : 0,
      stoppedPromise,
      isCleanStopped: () => cleanStopped,
    });
  }

  // Replay any already-compiled Kirito units to newly spawned secondary workers.
  for (const pageRec of jitCompiledPages.values()) {
    for (const rec of pageRec.records) {
      broadcastKiritoInstall(rec);
    }
  }
}

function readSmpTelemetry(nowMs) {
  if (!wasmExports || !wasmMemory || !wasmExports.vm_smp_stats || !smpStatsPtr) {
    return null;
  }
  wasmExports.vm_smp_stats(smpStatsPtr);
  const view = new BigUint64Array(wasmMemory.buffer, smpStatsPtr, SMP_STATS_U64_COUNT);
  const rawNumVcpus = Number(view[0]);
  if (rawNumVcpus === 0) return null;
  const numVcpus = Math.max(1, Math.min(16, rawNumVcpus));
  const onlineMask = Number(view[1]) >>> 0;
  const runningMask = Number(view[2]) >>> 0;
  const totalInsns = Number(view[3]);

  const dtMs = prevSmpStatsTimeMs > 0 ? nowMs - prevSmpStatsTimeMs : 0;
  const perCpuMips = new Array(numVcpus).fill(0);
  const perCpuStates = new Array(numVcpus).fill(0);
  let sumMips = 0;

  for (let i = 0; i < numVcpus; i++) {
    const curInsns = view[4 + i];
    const prevInsns = prevPerCpuInsns[i];
    const delta = curInsns >= prevInsns ? Number(curInsns - prevInsns) : 0;
    prevPerCpuInsns[i] = curInsns;
    perCpuStates[i] = Number(view[20 + i]);
    if (dtMs >= 20 && delta > 0) {
      const m = delta / (dtMs * 1000);
      perCpuMips[i] = m;
      sumMips += m;
    } else if (i < lastPerCpuMips.length && dtMs < 20) {
      perCpuMips[i] = lastPerCpuMips[i];
      sumMips += lastPerCpuMips[i];
    }
  }
  prevSmpStatsTimeMs = nowMs;
  lastPerCpuMips = perCpuMips;
  lastPerCpuStates = perCpuStates;

  return {
    numVcpus,
    onlineMask,
    runningMask,
    totalInsns,
    totalMips: sumMips,
    perCpuMips,
    perCpuStates,
  };
}

async function configureDiskFromManifest(diskManifest, baseUrl, manifestEtag = "") {
  diskBaseUrl = baseUrl;
  opfsDiskHits = 0;
  opfsDiskMisses = 0;
  opfsHitTotalMs = 0;
  xhrMissTotalMs = 0;
  const tpl = diskManifest.chunkPathTemplate || "chunks/{idx}.bin";
  if (
    typeof tpl !== "string" ||
    !CHUNK_TEMPLATE_RE.test(tpl) ||
    tpl.startsWith("/") ||
    tpl.includes("..")
  ) {
    throw new Error(`Invalid chunkPathTemplate '${tpl}'`);
  }
  // Probe template with index 0 to ensure safeJoinUrl accepts it.
  safeJoinUrl(baseUrl, tpl.replace("{idx}", "0"));
  chunkPathTemplate = tpl;

  const compId = COMPRESSION_ID[diskManifest.compression];
  if (compId === undefined) {
    throw new Error(`Unsupported disk chunk compression '${diskManifest.compression}'`);
  }
  const totalChunks = Number(diskManifest.totalChunks);
  if (!Number.isInteger(totalChunks) || totalChunks <= 0 || totalChunks > MAX_TOTAL_CHUNKS) {
    throw new Error(`Invalid totalChunks ${diskManifest.totalChunks}`);
  }
  await openOpfsDiskChunkCache(baseUrl, diskManifest, manifestEtag);

  const bitmapLen = Math.ceil(totalChunks / 8);
  const bitmap = new Uint8Array(bitmapLen);
  const presentList = Array.isArray(diskManifest.presentChunks) ? diskManifest.presentChunks : [];
  for (const idx of presentList) {
    if (!Number.isInteger(idx) || idx < 0 || idx >= totalChunks) {
      throw new Error(`Invalid chunk index ${idx} in disk manifest`);
    }
    bitmap[idx >>> 3] |= 1 << (idx & 7);
  }
  const bmpPtr = copyIntoWasm(bitmap);
  try {
    const rc = wasmExports.vm_configure_disk(
      BigInt(diskManifest.totalBytes),
      diskManifest.chunkSize >>> 0,
      compId >>> 0,
      bmpPtr,
      bitmap.byteLength,
    );
    if (rc !== 0) {
      throw new Error(`vm_configure_disk failed: ${readLastError()}`);
    }
  } finally {
    wasmExports.wasm_dealloc(bmpPtr, bitmap.byteLength);
  }
}

function validateWispUrl(rawUrl, allowUntrustedHost) {
  if (typeof rawUrl !== "string" || rawUrl.length === 0) return null;
  try {
    const parsed = new URL(rawUrl);
    const pageProto = self.location.protocol;
    const pageHost = self.location.hostname.toLowerCase();
    const pageLoopback = isLoopbackHost(pageHost);
    if (pageProto === "https:") {
      if (parsed.protocol !== "wss:") return null;
    } else if (parsed.protocol !== "ws:" && parsed.protocol !== "wss:") {
      return null;
    }
    if (!allowUntrustedHost && !pageLoopback) {
      const host = parsed.hostname.toLowerCase();
      const sameOrTrusted =
        host === pageHost || host === "kido.sh" || host.endsWith(".kido.sh");
      if (!sameOrTrusted) return null;
    }
    return parsed.href;
  } catch {
    // Ignore invalid Wisp relay URL.
  }
  return null;
}

function pollNetworkClock(nowMs = performance.now(), force = false) {
  if (!wasmExports || !wasmExports.vm_net_poll) return;
  if (!force && nowMs - lastNetPollMs < 250) return;
  lastNetPollMs = nowMs;
  wasmExports.vm_net_poll(nowMs);
}

function pushWispFrameToWasm(bytes) {
  if (!wasmExports || !wasmMemory || !wasmExports.vm_net_push_wisp) return;
  if (!bytes || bytes.byteLength === 0 || bytes.byteLength > MAX_WISP_FRAME_BYTES) return;
  if (stepInFlight) {
    pendingWispIngressFrames.push(new Uint8Array(bytes));
    return;
  }
  pollNetworkClock(performance.now(), true);
  let ptr = 0;
  try {
    ptr = copyIntoWasm(bytes);
    wasmExports.vm_net_push_wisp(ptr, bytes.byteLength);
  } catch {
    return;
  } finally {
    if (ptr) {
      wasmExports.wasm_dealloc(ptr, bytes.byteLength);
    }
  }
  pollNetworkClock(performance.now(), true);
}

function getStreamRxRoom(streamId) {
  if (!wasmExports || !wasmExports.vm_net_stream_rx_room) {
    return 65_536;
  }
  return wasmExports.vm_net_stream_rx_room(streamId >>> 0) | 0;
}

function clearPendingRemoteQueue() {
  if (pendingRemoteTimer !== null) {
    clearTimeout(pendingRemoteTimer);
    pendingRemoteTimer = null;
  }
  pendingRemoteFrames.length = 0;
  pendingRemoteBytes = 0;
}

function failAllRemoteStreams(reason) {
  clearPendingRemoteQueue();
  remoteWispHandshakeDone = false;
  if (remoteWispStreams.size === 0) return;
  const activeIds = Array.from(remoteWispStreams);
  remoteWispStreams.clear();
  for (const sid of activeIds) {
    pushWispFrameToWasm(encodeWispClose(sid, reason));
  }
  wakeFromIdle();
}

function queuePendingRemoteFrame(streamId, frameBytes) {
  if (
    pendingRemoteFrames.length >= MAX_PENDING_REMOTE_FRAMES ||
    pendingRemoteBytes + frameBytes.byteLength > MAX_PENDING_REMOTE_BYTES
  ) {
    remoteWispStreams.delete(streamId);
    pushWispFrameToWasm(encodeWispClose(streamId, WISP_CLOSE_THROTTLED));
    wakeFromIdle();
    return;
  }
  pendingRemoteFrames.push({ streamId, bytes: frameBytes });
  pendingRemoteBytes += frameBytes.byteLength;
  if (pendingRemoteTimer === null) {
    pendingRemoteTimer = setTimeout(() => {
      pendingRemoteTimer = null;
      if (!remoteWispHandshakeDone) {
        failAllRemoteStreams(WISP_CLOSE_TIMEOUT);
      }
    }, REMOTE_CONNECT_WAIT_MS);
  }
}

function flushPendingRemoteFrames() {
  if (pendingRemoteTimer !== null) {
    clearTimeout(pendingRemoteTimer);
    pendingRemoteTimer = null;
  }
  while (
    pendingRemoteFrames.length > 0 &&
    wispSocket &&
    wispSocket.readyState === WebSocket.OPEN &&
    remoteWispHandshakeDone
  ) {
    const item = pendingRemoteFrames.shift();
    pendingRemoteBytes = Math.max(0, pendingRemoteBytes - item.bytes.byteLength);
    if (!remoteWispStreams.has(item.streamId)) {
      continue;
    }
    try {
      wispSocket.send(toUnsharedBytes(item.bytes));
    } catch {
      failAllRemoteStreams(WISP_CLOSE_NETWORK_ERROR);
      break;
    }
  }
}

function drainWispTx() {
  if (!wasmExports || !wasmMemory || !wasmExports.vm_net_drain_wisp) return;
  for (let i = 0; i < 64; i++) {
    const len = wasmExports.vm_net_drain_wisp() >>> 0;
    if (len === 0) break;
    const ptr = wasmExports.vm_net_wisp_ptr() >>> 0;
    if (!ptr) break;
    const copy = new Uint8Array(len);
    copy.set(new Uint8Array(wasmMemory.buffer, ptr, len));

    const pkt = decodeWispFrame(copy);
    if (!pkt) continue;

    switch (pkt.type) {
      case WISP_PKT_CONNECT: {
        if (klMirrorHandler && isLocalKlMirrorConnect(pkt)) {
          klMirrorHandler.openStream(pkt.streamId);
          break;
        }
        if (wispSocket && wispSocket.readyState === WebSocket.OPEN && remoteWispHandshakeDone) {
          remoteWispStreams.add(pkt.streamId);
          try {
            wispSocket.send(copy);
          } catch {
            failAllRemoteStreams(WISP_CLOSE_NETWORK_ERROR);
          }
        } else if (
          wispSocket &&
          (wispSocket.readyState === WebSocket.CONNECTING ||
            (wispSocket.readyState === WebSocket.OPEN && !remoteWispHandshakeDone))
        ) {
          remoteWispStreams.add(pkt.streamId);
          queuePendingRemoteFrame(pkt.streamId, copy);
        } else {
          pushWispFrameToWasm(encodeWispClose(pkt.streamId, WISP_CLOSE_UNREACHABLE));
          wakeFromIdle();
        }
        break;
      }
      case WISP_PKT_DATA: {
        if (klMirrorHandler && klMirrorHandler.hasStream(pkt.streamId)) {
          klMirrorHandler.feedData(pkt.streamId, pkt.payload);
          break;
        }
        if (!remoteWispStreams.has(pkt.streamId)) {
          break;
        }
        if (wispSocket && wispSocket.readyState === WebSocket.OPEN && remoteWispHandshakeDone) {
          try {
            wispSocket.send(copy);
          } catch {
            failAllRemoteStreams(WISP_CLOSE_NETWORK_ERROR);
          }
        } else if (
          wispSocket &&
          (wispSocket.readyState === WebSocket.CONNECTING || wispSocket.readyState === WebSocket.OPEN)
        ) {
          queuePendingRemoteFrame(pkt.streamId, copy);
        } else {
          remoteWispStreams.delete(pkt.streamId);
          pushWispFrameToWasm(encodeWispClose(pkt.streamId, WISP_CLOSE_NETWORK_ERROR));
          wakeFromIdle();
        }
        break;
      }
      case WISP_PKT_CLOSE: {
        if (klMirrorHandler && klMirrorHandler.hasStream(pkt.streamId)) {
          klMirrorHandler.closeStream(pkt.streamId);
          break;
        }
        if (remoteWispStreams.delete(pkt.streamId)) {
          if (wispSocket && wispSocket.readyState === WebSocket.OPEN && remoteWispHandshakeDone) {
            try {
              wispSocket.send(copy);
            } catch {
              // Ignore send error on closing stream.
            }
          }
        }
        break;
      }
      default:
        break;
    }
  }
}

function disconnectWisp() {
  wispGen++;
  wispUrl = null;
  remoteWispHandshakeDone = false;
  clearPendingRemoteQueue();
  remoteWispStreams.clear();
  if (wispReconnectTimer !== null) {
    clearTimeout(wispReconnectTimer);
    wispReconnectTimer = null;
  }
  if (wispSocket) {
    const old = wispSocket;
    wispSocket = null;
    old.onopen = null;
    old.onmessage = null;
    old.onclose = null;
    old.onerror = null;
    try {
      old.close();
    } catch {
      // Ignore close errors during teardown.
    }
  }
}

function scheduleWispReconnect(url, gen) {
  if (!running || gen !== wispGen || wispUrl !== url) return;
  if (wispReconnectTimer !== null) return;
  const jitter = Math.floor(Math.random() * 250);
  const delay = Math.min(wispBackoffMs, WISP_BACKOFF_MAX_MS) + jitter;
  wispBackoffMs = Math.min(wispBackoffMs * 2, WISP_BACKOFF_MAX_MS);
  wispReconnectTimer = setTimeout(() => {
    wispReconnectTimer = null;
    if (running && gen === wispGen && wispUrl === url) {
      openWispSocket(url, gen);
    }
  }, delay);
}

function openWispSocket(url, gen) {
  if (!running || gen !== wispGen || wispUrl !== url) return;
  remoteWispHandshakeDone = false;
  let ws;
  try {
    ws = new WebSocket(url);
  } catch {
    failAllRemoteStreams(WISP_CLOSE_UNREACHABLE);
    scheduleWispReconnect(url, gen);
    return;
  }
  ws.binaryType = "arraybuffer";
  wispSocket = ws;

  ws.onopen = () => {
    if (gen !== wispGen || wispSocket !== ws) {
      try {
        ws.close();
      } catch {
        // Ignore stale socket close.
      }
      return;
    }
    wispBackoffMs = WISP_BACKOFF_INITIAL_MS;
  };

  ws.onmessage = (event) => {
    if (gen !== wispGen || wispSocket !== ws || !wasmExports) return;
    if (!(event.data instanceof ArrayBuffer)) return;
    const bytes = new Uint8Array(event.data);
    const pkt = decodeWispFrame(bytes);
    if (!pkt) return;

    if (pkt.type === WISP_PKT_CONTINUE && pkt.streamId === 0) {
      remoteWispHandshakeDone = true;
      const effectiveCredits = Math.max(1, Math.min(INITIAL_WISP_CREDITS, pkt.bufferRemaining));
      pushWispFrameToWasm(encodeWispContinue(0, effectiveCredits));
      flushPendingRemoteFrames();
      drainWispTx();
      wakeFromIdle();
      return;
    }

    if (pkt.streamId === 0 || !remoteWispStreams.has(pkt.streamId)) {
      return;
    }
    if (pkt.type === WISP_PKT_CLOSE) {
      remoteWispStreams.delete(pkt.streamId);
    }
    pushWispFrameToWasm(bytes);
    drainWispTx();
    wakeFromIdle();
  };

  const handleDrop = () => {
    if (gen !== wispGen) return;
    if (wispSocket === ws) {
      wispSocket = null;
    }
    // Tear down only remote Wisp streams so browser-local kl mirror stays online.
    failAllRemoteStreams(WISP_CLOSE_NETWORK_ERROR);
    scheduleWispReconnect(url, gen);
  };

  ws.onclose = handleDrop;
  ws.onerror = () => {
    try {
      ws.close();
    } catch {
      handleDrop();
    }
  };
}

function connectWisp(validUrl) {
  disconnectWisp();
  if (!validUrl) return;
  wispUrl = validUrl;
  wispBackoffMs = WISP_BACKOFF_INITIAL_MS;
  const gen = ++wispGen;
  openWispSocket(validUrl, gen);
}

function getMetalShmView() {
  if (!wasmExports || !wasmMemory || !wasmExports.vm_metal_shm_ptr) {
    throw new Error("VirtIO-Metal SHM is not active");
  }
  const ptr = wasmExports.vm_metal_shm_ptr() >>> 0;
  const len = wasmExports.vm_metal_shm_len() >>> 0;
  if (!ptr || !len) {
    throw new Error("VirtIO-Metal SHM pointer is null");
  }
  return new Uint8Array(wasmMemory.buffer, ptr, len);
}

function listMetallibKernelsViaWasm(metallibBytes) {
  const dataPtr = copyIntoWasm(metallibBytes);
  try {
    const outLen = wasmExports.vm_metal_list_metallib_kernels(
      dataPtr,
      metallibBytes.byteLength,
    );
    if (outLen < 0) {
      throw new Error(readLastError());
    }
    if (outLen === 0) {
      return new Uint8Array(0);
    }
    const outPtr = wasmExports.vm_metal_compile_out_ptr() >>> 0;
    const copy = new Uint8Array(outLen);
    copy.set(new Uint8Array(wasmMemory.buffer, outPtr, outLen));
    return copy;
  } finally {
    wasmExports.wasm_dealloc(dataPtr, metallibBytes.byteLength);
  }
}

function encodeFunctionConstants(constants) {
  if (!constants || constants.length === 0) {
    return new Uint8Array(0);
  }
  let total = 4;
  for (const c of constants) {
    total += 12 + c.bytes.byteLength;
  }
  const buf = new Uint8Array(total);
  const view = new DataView(buf.buffer);
  view.setUint32(0, constants.length, true);
  let pos = 4;
  for (const c of constants) {
    view.setUint32(pos, c.index >>> 0, true);
    view.setUint32(pos + 4, c.dataType >>> 0, true);
    view.setUint32(pos + 8, c.bytes.byteLength >>> 0, true);
    pos += 12;
    buf.set(c.bytes, pos);
    pos += c.bytes.byteLength;
  }
  return buf;
}

function compileMetallibViaWasm(
  metallibBytes,
  fnName,
  wgSize,
  constants,
  dynamicTgBytes = 0,
) {
  const nameBytes = textEncoder.encode(fnName);
  const constBytes = encodeFunctionConstants(constants);
  let dataPtr = 0;
  let namePtr = 0;
  let constPtr = 0;
  try {
    dataPtr = copyIntoWasm(metallibBytes);
    namePtr = copyIntoWasm(nameBytes);
    if (constBytes.byteLength > 0) {
      constPtr = copyIntoWasm(constBytes);
    }
    const outLen = wasmExports.vm_metal_compile_metallib(
      dataPtr,
      metallibBytes.byteLength,
      namePtr,
      nameBytes.byteLength,
      wgSize[0] >>> 0,
      wgSize[1] >>> 0,
      wgSize[2] >>> 0,
      constPtr,
      constBytes.byteLength,
      dynamicTgBytes >>> 0,
    );
    if (outLen < 0) {
      throw new Error(readLastError());
    }
    const outPtr = wasmExports.vm_metal_compile_out_ptr() >>> 0;
    const jsonBytes = new Uint8Array(outLen);
    jsonBytes.set(new Uint8Array(wasmMemory.buffer, outPtr, outLen));
    return JSON.parse(textDecoder.decode(jsonBytes));
  } finally {
    if (constPtr) wasmExports.wasm_dealloc(constPtr, constBytes.byteLength);
    if (namePtr) wasmExports.wasm_dealloc(namePtr, nameBytes.byteLength);
    if (dataPtr) wasmExports.wasm_dealloc(dataPtr, metallibBytes.byteLength);
  }
}

function registerMetallibViaWasm(handle, metallibBytes) {
  if (!wasmExports || !wasmExports.vm_metal_register_library) {
    return listMetallibKernelsViaWasm(metallibBytes);
  }
  const dataPtr = copyIntoWasm(metallibBytes);
  try {
    const outLen = wasmExports.vm_metal_register_library(
      BigInt(handle),
      dataPtr,
      metallibBytes.byteLength,
    );
    if (outLen < 0) {
      throw new Error(readLastError());
    }
    if (outLen === 0) {
      return new Uint8Array(0);
    }
    const outPtr = wasmExports.vm_metal_compile_out_ptr() >>> 0;
    const copy = new Uint8Array(outLen);
    copy.set(new Uint8Array(wasmMemory.buffer, outPtr, outLen));
    return copy;
  } finally {
    wasmExports.wasm_dealloc(dataPtr, metallibBytes.byteLength);
  }
}

function unregisterMetallibViaWasm(handle) {
  if (!wasmExports || !wasmExports.vm_metal_unregister_library) return;
  wasmExports.vm_metal_unregister_library(BigInt(handle));
}

function getMetallibBytesViaWasm(handle) {
  if (!wasmExports || !wasmExports.vm_metal_get_library_len || !wasmExports.vm_metal_get_library_ptr) {
    return null;
  }
  const len = wasmExports.vm_metal_get_library_len(BigInt(handle)) >>> 0;
  if (len === 0) return null;
  const ptr = wasmExports.vm_metal_get_library_ptr(BigInt(handle)) >>> 0;
  if (!ptr) return null;
  const copy = new Uint8Array(len);
  copy.set(new Uint8Array(wasmMemory.buffer, ptr, len));
  return copy;
}

function compileLibraryKernelViaWasm(
  libHandle,
  fnName,
  wgSize,
  constants,
  dynamicTgBytes = 0,
  matrixTier = WEBGPU_MATRIX_TIER.BASELINE,
  gridSize = null,
) {
  const nameBytes = textEncoder.encode(fnName);
  const constBytes = encodeFunctionConstants(constants);
  let namePtr = 0;
  let constPtr = 0;
  try {
    namePtr = copyIntoWasm(nameBytes);
    if (constBytes.byteLength > 0) {
      constPtr = copyIntoWasm(constBytes);
    }
    const useGrid =
      gridSize &&
      wasmExports.vm_metal_compile_library_kernel_grid;
    const outLen = useGrid
      ? wasmExports.vm_metal_compile_library_kernel_grid(
          BigInt(libHandle),
          namePtr,
          nameBytes.byteLength,
          wgSize[0] >>> 0,
          wgSize[1] >>> 0,
          wgSize[2] >>> 0,
          constPtr,
          constBytes.byteLength,
          dynamicTgBytes >>> 0,
          matrixTier >>> 0,
          gridSize[0] >>> 0,
          gridSize[1] >>> 0,
          gridSize[2] >>> 0,
        )
      : wasmExports.vm_metal_compile_library_kernel(
          BigInt(libHandle),
          namePtr,
          nameBytes.byteLength,
          wgSize[0] >>> 0,
          wgSize[1] >>> 0,
          wgSize[2] >>> 0,
          constPtr,
          constBytes.byteLength,
          dynamicTgBytes >>> 0,
          matrixTier >>> 0,
        );
    if (outLen < 0) {
      throw new Error(readLastError());
    }
    const outPtr = wasmExports.vm_metal_compile_out_ptr() >>> 0;
    const jsonBytes = new Uint8Array(outLen);
    jsonBytes.set(new Uint8Array(wasmMemory.buffer, outPtr, outLen));
    return JSON.parse(textDecoder.decode(jsonBytes));
  } finally {
    if (constPtr) wasmExports.wasm_dealloc(constPtr, constBytes.byteLength);
    if (namePtr) wasmExports.wasm_dealloc(namePtr, nameBytes.byteLength);
  }
}

function encodeVaryingLocations(varyingLocations) {
  if (!varyingLocations || typeof varyingLocations !== "object") {
    return new Uint8Array(0);
  }
  const lines = [];
  for (const [key, loc] of Object.entries(varyingLocations)) {
    if (key && Number.isInteger(loc) && loc >= 0 && loc <= 64) {
      lines.push(`${key}=${loc}`);
    }
  }
  if (lines.length === 0) {
    return new Uint8Array(0);
  }
  return textEncoder.encode(lines.join("\n"));
}

function listLibraryFunctionsViaWasm(libHandle) {
  if (!wasmExports || !wasmExports.vm_metal_list_library_functions) {
    return null;
  }
  const outLen = wasmExports.vm_metal_list_library_functions(BigInt(libHandle));
  if (outLen < 0) {
    throw new Error(readLastError());
  }
  if (outLen === 0) {
    return [];
  }
  const outPtr = wasmExports.vm_metal_compile_out_ptr() >>> 0;
  const jsonBytes = new Uint8Array(outLen);
  jsonBytes.set(new Uint8Array(wasmMemory.buffer, outPtr, outLen));
  return JSON.parse(textDecoder.decode(jsonBytes));
}

function compileLibraryShaderViaWasm(
  libHandle,
  fnName,
  stage,
  constants,
  matrixTier = WEBGPU_MATRIX_TIER.BASELINE,
  varyingLocations = null,
) {
  const nameBytes = textEncoder.encode(fnName);
  const constBytes = encodeFunctionConstants(constants);
  const varyingBytes = encodeVaryingLocations(varyingLocations);
  let namePtr = 0;
  let constPtr = 0;
  let varyingPtr = 0;
  try {
    namePtr = copyIntoWasm(nameBytes);
    if (constBytes.byteLength > 0) {
      constPtr = copyIntoWasm(constBytes);
    }
    if (varyingBytes.byteLength > 0) {
      varyingPtr = copyIntoWasm(varyingBytes);
    }
    const useVaryings =
      varyingBytes.byteLength > 0 &&
      Boolean(wasmExports.vm_metal_compile_library_shader_with_varyings);
    const outLen = useVaryings
      ? wasmExports.vm_metal_compile_library_shader_with_varyings(
          BigInt(libHandle),
          namePtr,
          nameBytes.byteLength,
          stage >>> 0,
          constPtr,
          constBytes.byteLength,
          varyingPtr,
          varyingBytes.byteLength,
          matrixTier >>> 0,
        )
      : wasmExports.vm_metal_compile_library_shader(
          BigInt(libHandle),
          namePtr,
          nameBytes.byteLength,
          stage >>> 0,
          constPtr,
          constBytes.byteLength,
          matrixTier >>> 0,
        );
    if (outLen < 0) {
      throw new Error(readLastError());
    }
    const outPtr = wasmExports.vm_metal_compile_out_ptr() >>> 0;
    const jsonBytes = new Uint8Array(outLen);
    jsonBytes.set(new Uint8Array(wasmMemory.buffer, outPtr, outLen));
    return JSON.parse(textDecoder.decode(jsonBytes));
  } finally {
    if (varyingPtr) wasmExports.wasm_dealloc(varyingPtr, varyingBytes.byteLength);
    if (constPtr) wasmExports.wasm_dealloc(constPtr, constBytes.byteLength);
    if (namePtr) wasmExports.wasm_dealloc(namePtr, nameBytes.byteLength);
  }
}

function buildMetalBridgeOptions() {
  const hasCachedLibraryFfi =
    !wasmExports ||
    (Boolean(wasmExports?.vm_metal_register_library) &&
      Boolean(wasmExports?.vm_metal_compile_library_kernel));
  const hasGetLibraryFfi =
    !wasmExports ||
    (Boolean(wasmExports?.vm_metal_get_library_len) &&
      Boolean(wasmExports?.vm_metal_get_library_ptr));
  const hasShaderFfi = !wasmExports || Boolean(wasmExports?.vm_metal_compile_library_shader);
  const hasListFnsFfi = !wasmExports || Boolean(wasmExports?.vm_metal_list_library_functions);
  return {
    forceSwBc: forceSwBcByConfig,
    registerLibraryFn: hasCachedLibraryFfi ? registerMetallibViaWasm : null,
    unregisterLibraryFn: hasCachedLibraryFfi ? unregisterMetallibViaWasm : null,
    getLibraryBytesFn: hasGetLibraryFfi ? getMetallibBytesViaWasm : null,
    listLibraryFunctionsFn: hasListFnsFfi ? listLibraryFunctionsViaWasm : null,
    compileLibraryKernelFn: hasCachedLibraryFfi ? compileLibraryKernelViaWasm : null,
    compileLibraryShaderFn: hasShaderFfi ? compileLibraryShaderViaWasm : null,
    onKernelCompiled: (info) => {
      self.postMessage({
        type: "metal-kernel",
        name: info.name,
        entryPoint: info.entryPoint,
        wgSize: info.wgSize,
        dynamicTgBytes: info.dynamicTgBytes,
        compileMs: info.compileMs,
        totalCompiled: info.totalCompiled,
        tier: info.tier,
        tierCode: info.tierCode,
        tierLabel: info.tierLabel,
      });
    },
    onFramePresented: (info) => {
      self.postMessage({
        type: "gpu-frame",
        width: info.width,
        height: info.height,
        scaleMilli: info.scaleMilli || pendingCanvasScaleMilli,
        fps: info.fps,
        frameCount: info.frameCount,
        drawCalls: info.drawCalls || 0,
        frameDrawCalls: info.frameDrawCalls || 0,
      });
    },
  };
}

function attachPendingCanvasToBridge() {
  if (!metalBridge) return false;
  if (!pendingOffscreenCanvas) {
    try {
      metalBridge.attachCanvas(null, pendingCanvasScaleMilli);
    } catch {
      // Ignore detach error.
    }
    return false;
  }
  try {
    const ok = metalBridge.attachCanvas(pendingOffscreenCanvas, pendingCanvasScaleMilli);
    if (pendingCanvasWidth > 0 && pendingCanvasHeight > 0) {
      metalBridge.updateDisplayGeometry?.(
        pendingCanvasWidth,
        pendingCanvasHeight,
        pendingCanvasScaleMilli,
      );
    }
    metalBridge.setDisplayHidden?.(pageHidden);
    return ok;
  } catch {
    // Non-fatal: keep headless compute/offscreen rendering working if swapchain configure fails.
    return false;
  }
}

function syncMetalDisplayFeature() {
  if (!wasmExports || !wasmExports.vm_configure_metal_display) return;
  const enabled = Boolean(metalBridge && metalBridge.hasDisplayCanvas());
  try {
    wasmExports.vm_configure_metal_display(enabled ? 1 : 0);
  } catch {
    // Non-fatal if VM has not been configured yet.
  }
}

function emitGpuSurfaceState(active, width = 0, height = 0, scaleMilli = pendingCanvasScaleMilli) {
  self.postMessage({
    type: "gpu-surface-state",
    active: Boolean(active),
    vmGen: metalBootGen,
    surfaceGen: metalSurfaceGen,
    width: width | 0,
    height: height | 0,
    scaleMilli: scaleMilli | 0,
  });
}

function pushInputBytesToWasm(bytes) {
  if (
    !bytes ||
    bytes.byteLength < KMTL_INPUT_EVENT_BYTES ||
    !wasmExports?.vm_metal_push_input_events ||
    !wasmExports?.wasm_alloc ||
    !wasmExports?.wasm_dealloc
  ) {
    return 0;
  }
  if (stepInFlight) {
    pendingGpuInputChunks.push(new Uint8Array(bytes));
    return 0;
  }
  const ptr = copyIntoWasm(bytes);
  try {
    return wasmExports.vm_metal_push_input_events(ptr, bytes.byteLength) | 0;
  } finally {
    wasmExports.wasm_dealloc(ptr, bytes.byteLength);
  }
}

function syncMetalInputCapsToWasm() {
  if (!metalInputReader || !wasmExports?.vm_metal_set_input_caps) return;
  const caps = metalInputReader.readCaps();
  try {
    wasmExports.vm_metal_set_input_caps(
      caps.tier >>> 0,
      caps.sourceMaxHz >>> 0,
      caps.capFlags >>> 0,
    );
  } catch {
    // Non-fatal if VM is not yet initialized.
  }
}

function drainMetalInputToWasm() {
  if (!metalInputReader || activeMetalSurfaces.size === 0 || !wasmExports?.vm_metal_push_input_events) {
    return;
  }
  const nBytes = metalInputReader.drainInto(
    metalInputDrainBuf,
    64,
    metalBootGen,
    metalSurfaceGen,
  );
  if (nBytes > 0) {
    pushInputBytesToWasm(metalInputDrainBuf.subarray(0, nBytes));
  }
}

function getMetalCapabilitySnapshot() {
  if (!metalBridge) {
    return {
      available: false,
      adapterName: null,
      tier: null,
      tierCode: formatWebGpuTierCode(null),
      tierLabel: formatWebGpuTierLabel(null),
      features: [],
      minSubgroupSize: null,
      narrowSubgroup: false,
      compiledKernelCount: 0,
    };
  }
  return metalBridge.getCapabilityInfo();
}

function emitMetalInfo() {
  self.postMessage({
    type: "metal-info",
    ...getMetalCapabilitySnapshot(),
  });
}

let pendingMetalCreatePromise = null;

function prewarmWebGpuBridge() {
  if (metalBridge && !metalBridge.isLost() && Boolean(metalBridge.forceSwBc) === forceSwBcByConfig) {
    return Promise.resolve(metalBridge);
  }
  if (metalBridge && Boolean(metalBridge.forceSwBc) !== forceSwBcByConfig) {
    metalBridge.reset();
    metalBridge = null;
  }
  if (!pendingMetalCreatePromise) {
    pendingMetalCreatePromise = WebGpuMetalBridge.create(
      getMetalShmView,
      compileMetallibViaWasm,
      listMetallibKernelsViaWasm,
      buildMetalBridgeOptions(),
    )
      .then((b) => {
        metalBridge = b;
        return b;
      })
      .catch(() => {
        metalBridge = null;
        return null;
      })
      .finally(() => {
        pendingMetalCreatePromise = null;
      });
  }
  return pendingMetalCreatePromise;
}

async function initWebGpuMetal() {
  if (!wasmExports || !wasmExports.vm_configure_metal) {
    metalBridge = null;
    emitMetalInfo();
    return null;
  }
  if (pendingMetalCreatePromise) {
    await pendingMetalCreatePromise;
  }
  if (metalBridge && !metalBridge.isLost()) {
    await metalBridge.waitQueue().catch(() => {});
    metalBridge.reset();
  } else {
    metalBridge = null;
    await prewarmWebGpuBridge();
  }
  if (!metalBridge) {
    wasmExports.vm_configure_metal(0, 0, 0, 64, 0n, 0, 0, 0, 0, 0, 0);
    syncMetalDisplayFeature();
    emitMetalInfo();
    return null;
  }
  attachPendingCanvasToBridge();
  const lim = metalBridge.getDeviceLimits();
  const nameBytes = textEncoder.encode(lim.name);
  const namePtr = nameBytes.byteLength > 0 ? copyIntoWasm(nameBytes) : 0;
  try {
    const rc = wasmExports.vm_configure_metal(
      1,
      namePtr,
      nameBytes.byteLength,
      64,
      BigInt(lim.maxBufferBytes),
      lim.maxTgX >>> 0,
      lim.maxTgY >>> 0,
      lim.maxTgZ >>> 0,
      lim.maxTgMem >>> 0,
      lim.minBufAlign >>> 0,
      lim.maxWorkgroups >>> 0,
    );
    if (rc !== 0) {
      metalBridge = null;
      wasmExports.vm_configure_metal(0, 0, 0, 64, 0n, 0, 0, 0, 0, 0, 0);
      syncMetalDisplayFeature();
      emitMetalInfo();
      return null;
    }
  } finally {
    if (namePtr) wasmExports.wasm_dealloc(namePtr, nameBytes.byteLength);
  }
  syncMetalDisplayFeature();
  emitMetalInfo();
  return lim.name;
}

function completeMetalReqInWasm(reqId, status, arg0, arg1, extraBytes) {
  let extraPtr = 0;
  const extraLen = extraBytes ? extraBytes.byteLength : 0;
  try {
    if (extraLen > 0) {
      extraPtr = copyIntoWasm(extraBytes);
    }
    const rc = wasmExports.vm_metal_complete_req(
      reqId,
      status | 0,
      arg0,
      arg1,
      extraPtr,
      extraLen,
    );
    if (rc !== 0) {
      throw new Error(`vm_metal_complete_req failed: ${readLastError()}`);
    }
  } finally {
    if (extraPtr) {
      wasmExports.wasm_dealloc(extraPtr, extraLen);
    }
  }
}

function assertReqBytes(reqBuf, needed, label) {
  if (needed < 0 || needed > reqBuf.byteLength) {
    throw new RangeError(`truncated host metal request (${label})`);
  }
}

function readU64List(view, pos) {
  if (pos + 4 > view.byteLength) {
    throw new RangeError("truncated u64 list length");
  }
  const count = view.getUint32(pos, true);
  pos += 4;
  if (pos + count * 8 > view.byteLength) {
    throw new RangeError("truncated u64 list entries");
  }
  const list = [];
  for (let i = 0; i < count; i++) {
    list.push(view.getBigUint64(pos, true));
    pos += 8;
  }
  return { list, nextPos: pos };
}

async function executeOneHostMetalReq(reqBuf) {
  assertReqBytes(reqBuf, HOST_HDR_LEN, "header");
  const view = new DataView(reqBuf.buffer, reqBuf.byteOffset, reqBuf.byteLength);
  const reqId = view.getBigUint64(0, true);
  const op = view.getUint32(8, true);
  const handle = view.getBigUint64(16, true);

  let status = KMTL_STATUS.OK;
  let arg0 = 0n;
  let arg1 = 0n;
  let extra = null;

  try {
    if (!metalBridge) {
      status = KMTL_STATUS.ERR_UNSUPP;
      extra = textEncoder.encode("WebGPU is unavailable");
    } else {
      switch (op) {
        case HOST_METAL_OP.CREATE_BUFFER: {
          assertReqBytes(reqBuf, REQ_BUF_LEN, "CREATE_BUFFER");
          const shmOff = Number(view.getBigUint64(HOST_HDR_LEN, true));
          const alignedLen = Number(view.getBigUint64(HOST_HDR_LEN + 8, true));
          const bufOptions =
            reqBuf.byteLength >= HOST_HDR_LEN + 32
              ? Number(view.getBigUint64(HOST_HDR_LEN + 24, true) & 0xffffffffn)
              : 0;
          await metalBridge.createBuffer(handle, shmOff, alignedLen, bufOptions);
          break;
        }
        case HOST_METAL_OP.DESTROY_BUFFER:
          metalBridge.destroyBuffer(handle);
          break;
        case HOST_METAL_OP.CREATE_LIBRARY_DATA: {
          assertReqBytes(reqBuf, REQ_LEN_HDR, "CREATE_LIBRARY_DATA header");
          const dataLen = view.getUint32(HOST_HDR_LEN, true);
          assertReqBytes(reqBuf, REQ_LEN_HDR + dataLen, "CREATE_LIBRARY_DATA payload");
          const data = reqBuf.subarray(REQ_LEN_HDR, REQ_LEN_HDR + dataLen);
          extra = metalBridge.createLibraryData(handle, data);
          break;
        }
        case HOST_METAL_OP.CREATE_LIBRARY_SOURCE: {
          assertReqBytes(reqBuf, REQ_LEN_HDR, "CREATE_LIBRARY_SOURCE header");
          const srcLen = view.getUint32(HOST_HDR_LEN, true);
          assertReqBytes(reqBuf, REQ_LEN_HDR + srcLen, "CREATE_LIBRARY_SOURCE payload");
          const srcBytes = reqBuf.subarray(REQ_LEN_HDR, REQ_LEN_HDR + srcLen);
          extra = metalBridge.createLibrarySource(handle, srcBytes);
          break;
        }
        case HOST_METAL_OP.DESTROY_LIBRARY:
          metalBridge.destroyLibrary(handle);
          break;
        case HOST_METAL_OP.CREATE_FUNCTION: {
          assertReqBytes(reqBuf, REQ_FN_LEN, "CREATE_FUNCTION header");
          const libHandle = view.getBigUint64(HOST_HDR_LEN, true);
          const nameLen = view.getUint32(HOST_HDR_LEN + 8, true);
          const numConsts = view.getUint32(HOST_HDR_LEN + 12, true);
          if (numConsts > 256) {
            throw new RangeError("too many function constants");
          }
          let pos = REQ_FN_LEN;
          assertReqBytes(reqBuf, pos + nameLen, "CREATE_FUNCTION name");
          const name = textDecoder.decode(reqBuf.subarray(pos, pos + nameLen));
          pos += nameLen;
          const constants = [];
          for (let i = 0; i < numConsts; i++) {
            assertReqBytes(reqBuf, pos + REQ_FN_CONST_LEN, "CREATE_FUNCTION constant header");
            const index = view.getUint32(pos, true);
            const dataType = view.getUint32(pos + 4, true);
            const valLen = view.getUint32(pos + 8, true);
            pos += REQ_FN_CONST_LEN;
            assertReqBytes(reqBuf, pos + valLen, "CREATE_FUNCTION constant value");
            constants.push({
              index,
              dataType,
              bytes: reqBuf.slice(pos, pos + valLen),
            });
            pos += valLen;
          }
          const fnType = metalBridge.createFunction(handle, libHandle, name, constants);
          arg0 = BigInt((fnType || MTL_FUNCTION_TYPE.KERNEL) >>> 0);
          break;
        }
        case HOST_METAL_OP.DESTROY_FUNCTION:
          metalBridge.destroyFunction(handle);
          break;
        case HOST_METAL_OP.CREATE_COMPUTE_PIPELINE: {
          assertReqBytes(reqBuf, REQ_PSO_LEN, "CREATE_COMPUTE_PIPELINE");
          const fnHandle = view.getBigUint64(HOST_HDR_LEN, true);
          const reqMaxTg = view.getUint32(HOST_HDR_LEN + 8, true);
          const info = metalBridge.createComputePipeline(handle, fnHandle, reqMaxTg);
          arg0 = BigInt(info.maxTotalThreads >>> 0) | (BigInt(info.execWidth >>> 0) << 32n);
          break;
        }
        case HOST_METAL_OP.DESTROY_PIPELINE:
          metalBridge.destroyPipeline(handle);
          break;
        case HOST_METAL_OP.COMMIT: {
          assertReqBytes(reqBuf, REQ_COMMIT_LEN, "COMMIT header");
          const streamLen = view.getUint32(HOST_HDR_LEN + 8, true);
          assertReqBytes(reqBuf, REQ_COMMIT_LEN + streamLen, "COMMIT stream");
          const rawStream = reqBuf.subarray(REQ_COMMIT_LEN, REQ_COMMIT_LEN + streamLen);
          const cmds = decodeKmtlCmdStream(rawStream);
          const timing = await metalBridge.commit(cmds);
          arg0 = timing.startNs;
          arg1 = timing.endNs;
          break;
        }
        case HOST_METAL_OP.WAIT_QUEUE: {
          const timing = await metalBridge.waitQueue();
          arg0 = timing.startNs;
          arg1 = timing.endNs;
          break;
        }
        case HOST_METAL_OP.CLIENT_CLOSE: {
          let pos = HOST_HDR_LEN;
          const ps = readU64List(view, pos);
          pos = ps.nextPos;
          const fs = readU64List(view, pos);
          pos = fs.nextPos;
          const ls = readU64List(view, pos);
          pos = ls.nextPos;
          const bs = readU64List(view, pos);
          pos = bs.nextPos;
          let rps = [];
          let dss = [];
          let samps = [];
          let texs = [];
          let surfs = [];
          if (pos < view.byteLength) {
            const rpRes = readU64List(view, pos);
            pos = rpRes.nextPos;
            rps = rpRes.list;
            const dsRes = readU64List(view, pos);
            pos = dsRes.nextPos;
            dss = dsRes.list;
            const sRes = readU64List(view, pos);
            pos = sRes.nextPos;
            samps = sRes.list;
            const tRes = readU64List(view, pos);
            pos = tRes.nextPos;
            texs = tRes.list;
            if (pos < view.byteLength) {
              const surfRes = readU64List(view, pos);
              surfs = surfRes.list;
            }
          }
          metalBridge.closeClient(
            ps.list,
            fs.list,
            ls.list,
            bs.list,
            rps,
            dss,
            samps,
            texs,
            surfs,
          );
          break;
        }
        case HOST_METAL_OP.CREATE_TEXTURE: {
          assertReqBytes(reqBuf, HOST_HDR_LEN + REQ_TEX_DESC_LEN, "CREATE_TEXTURE");
          const info = metalBridge.createTexture(
            handle,
            reqBuf.subarray(HOST_HDR_LEN, HOST_HDR_LEN + REQ_TEX_DESC_LEN),
          );
          arg0 = info.allocatedSize;
          arg1 = BigInt(info.mipLevelCount >>> 0) | (BigInt(info.sampleCount >>> 0) << 32n);
          break;
        }
        case HOST_METAL_OP.DESTROY_TEXTURE:
          metalBridge.destroyTexture(handle);
          break;
        case HOST_METAL_OP.TEXTURE_REPLACE_REGION: {
          assertReqBytes(reqBuf, REQ_LEN_HDR, "TEXTURE_REPLACE_REGION header");
          const payloadLen = view.getUint32(HOST_HDR_LEN, true);
          assertReqBytes(reqBuf, REQ_LEN_HDR + payloadLen, "TEXTURE_REPLACE_REGION payload");
          metalBridge.textureReplaceRegion(
            handle,
            reqBuf.subarray(REQ_LEN_HDR, REQ_LEN_HDR + payloadLen),
          );
          break;
        }
        case HOST_METAL_OP.TEXTURE_GET_BYTES: {
          assertReqBytes(reqBuf, HOST_HDR_LEN + REQ_TEX_READ_LEN, "TEXTURE_GET_BYTES");
          extra = await metalBridge.textureGetBytes(
            handle,
            reqBuf.subarray(HOST_HDR_LEN, HOST_HDR_LEN + REQ_TEX_READ_LEN),
          );
          break;
        }
        case HOST_METAL_OP.CREATE_SAMPLER: {
          assertReqBytes(reqBuf, HOST_HDR_LEN + REQ_SAMPLER_LEN, "CREATE_SAMPLER");
          metalBridge.createSampler(
            handle,
            reqBuf.subarray(HOST_HDR_LEN, HOST_HDR_LEN + REQ_SAMPLER_LEN),
          );
          break;
        }
        case HOST_METAL_OP.DESTROY_SAMPLER:
          metalBridge.destroySampler(handle);
          break;
        case HOST_METAL_OP.CREATE_DEPTH_STENCIL: {
          assertReqBytes(reqBuf, HOST_HDR_LEN + REQ_DS_DESC_LEN, "CREATE_DEPTH_STENCIL");
          metalBridge.createDepthStencil(
            handle,
            reqBuf.subarray(HOST_HDR_LEN, HOST_HDR_LEN + REQ_DS_DESC_LEN),
          );
          break;
        }
        case HOST_METAL_OP.DESTROY_DEPTH_STENCIL:
          metalBridge.destroyDepthStencil(handle);
          break;
        case HOST_METAL_OP.CREATE_RENDER_PIPELINE: {
          assertReqBytes(reqBuf, REQ_LEN_HDR, "CREATE_RENDER_PIPELINE header");
          const descLen = view.getUint32(HOST_HDR_LEN, true);
          assertReqBytes(reqBuf, REQ_LEN_HDR + descLen, "CREATE_RENDER_PIPELINE payload");
          metalBridge.createRenderPipeline(
            handle,
            reqBuf.subarray(REQ_LEN_HDR, REQ_LEN_HDR + descLen),
          );
          break;
        }
        case HOST_METAL_OP.DESTROY_RENDER_PIPELINE:
          metalBridge.destroyRenderPipeline(handle);
          break;
        case HOST_METAL_OP.CREATE_SURFACE: {
          assertReqBytes(reqBuf, HOST_HDR_LEN + REQ_SURF_DESC_LEN + 4, "CREATE_SURFACE");
          const surfEnd = HOST_HDR_LEN + REQ_SURF_DESC_LEN;
          const descBytes = reqBuf.subarray(HOST_HDR_LEN, surfEnd);
          const texList = readU64List(view, surfEnd);
          const info = metalBridge.createSurface(handle, descBytes, texList.list);
          extra = info.infoBytes;
          arg0 = BigInt(info.width >>> 0) | (BigInt(info.height >>> 0) << 32n);
          arg1 = BigInt(info.scaleMilli >>> 0) | (BigInt(info.stateFlags >>> 0) << 32n);
          activeMetalSurfaces.add(handle);
          metalSurfaceGen++;
          syncMetalInputCapsToWasm();
          emitGpuSurfaceState(true, info.width, info.height, info.scaleMilli);
          break;
        }
        case HOST_METAL_OP.DESTROY_SURFACE:
          metalBridge.destroySurface(handle);
          activeMetalSurfaces.delete(handle);
          if (activeMetalSurfaces.size === 0) {
            metalSurfaceGen++;
            wasmExports?.vm_metal_clear_input_queue?.();
            emitGpuSurfaceState(false);
          }
          break;
        case HOST_METAL_OP.CONFIGURE_SURFACE: {
          assertReqBytes(reqBuf, HOST_HDR_LEN + REQ_SURF_DESC_LEN + 4, "CONFIGURE_SURFACE");
          const surfEnd = HOST_HDR_LEN + REQ_SURF_DESC_LEN;
          const descBytes = reqBuf.subarray(HOST_HDR_LEN, surfEnd);
          const newTexList = readU64List(view, surfEnd);
          const info = metalBridge.configureSurface(
            handle,
            descBytes,
            newTexList.list.length > 0 ? newTexList.list : null,
          );
          extra = info.infoBytes;
          arg0 = BigInt(info.width >>> 0) | (BigInt(info.height >>> 0) << 32n);
          arg1 = BigInt(info.scaleMilli >>> 0) | (BigInt(info.stateFlags >>> 0) << 32n);
          break;
        }
        case HOST_METAL_OP.ACQUIRE_DRAWABLE: {
          assertReqBytes(reqBuf, HOST_HDR_LEN + REQ_ACQUIRE_LEN, "ACQUIRE_DRAWABLE");
          const drawableId = view.getBigUint64(HOST_HDR_LEN, true);
          const texHandle = view.getBigUint64(HOST_HDR_LEN + 8, true);
          const flags = Number(view.getBigUint64(HOST_HDR_LEN + 16, true) & 0xffffffffn);
          const dinfo = metalBridge.acquireDrawable(handle, flags, drawableId, texHandle);
          arg0 = dinfo.drawableId;
          arg1 = BigInt(dinfo.stateFlags >>> 0);
          break;
        }
        case HOST_METAL_OP.PRESENT_DRAWABLE: {
          assertReqBytes(reqBuf, HOST_HDR_LEN + REQ_PRESENT_LEN, "PRESENT_DRAWABLE");
          const reqBytes = reqBuf.subarray(HOST_HDR_LEN, HOST_HDR_LEN + REQ_SURF_DESC_LEN);
          const res = await metalBridge.presentDrawable(handle, reqBytes);
          arg0 = res.presentedTimeNs;
          arg1 = BigInt(res.stateFlags >>> 0);
          break;
        }
        default:
          status = KMTL_STATUS.ERR_UNSUPP;
          extra = textEncoder.encode(`unsupported host metal op ${op}`);
          break;
      }
    }
  } catch (err) {
    if (typeof err?.kmtlStatus === "number") {
      status = err.kmtlStatus;
    } else {
      status =
        op === HOST_METAL_OP.CREATE_LIBRARY_DATA ||
        op === HOST_METAL_OP.CREATE_LIBRARY_SOURCE ||
        op === HOST_METAL_OP.CREATE_FUNCTION ||
        op === HOST_METAL_OP.CREATE_COMPUTE_PIPELINE ||
        op === HOST_METAL_OP.CREATE_RENDER_PIPELINE
          ? KMTL_STATUS.ERR_COMPILE
          : KMTL_STATUS.ERR_GPU;
    }
    const msg = err instanceof Error ? err.message : String(err);
    extra = textEncoder.encode(msg.slice(0, 4096));
  }

  return { reqId, status, arg0, arg1, extra };
}

async function syncMetalResetGen() {
  if (!wasmExports || !wasmExports.vm_metal_reset_gen) return;
  const curResetGen = wasmExports.vm_metal_reset_gen();
  if (curResetGen !== metalLastResetGen) {
    metalLastResetGen = curResetGen;
    if (metalBridge?.isLost()) {
      metalBridge = null;
      try {
        metalBridge = await WebGpuMetalBridge.create(
          getMetalShmView,
          compileMetallibViaWasm,
          listMetallibKernelsViaWasm,
          buildMetalBridgeOptions(),
        );
        attachPendingCanvasToBridge();
        syncMetalDisplayFeature();
        emitMetalInfo();
      } catch {
        metalBridge = null;
        syncMetalDisplayFeature();
      }
    } else {
      metalBridge?.reset();
    }
  }
}

async function processPendingMetalRequests(gen) {
  try {
    while (
      running &&
      gen === metalBootGen &&
      wasmExports &&
      wasmExports.vm_metal_has_pending_req &&
      wasmExports.vm_metal_has_pending_req() !== 0
    ) {
      await syncMetalResetGen();
      lastMetalRpcMs = performance.now();
      if (!running || gen !== metalBootGen || !wasmExports) {
        return;
      }
      const len = wasmExports.vm_metal_take_req() >>> 0;
      if (len === 0) break;
      const ptr = wasmExports.vm_metal_req_ptr() >>> 0;
      if (!ptr) break;
      const reqBuf = new Uint8Array(len);
      reqBuf.set(new Uint8Array(wasmMemory.buffer, ptr, len));

      let reqIdForFallback = 0n;
      if (reqBuf.byteLength >= 8) {
        reqIdForFallback = new DataView(reqBuf.buffer).getBigUint64(0, true);
      }
      try {
        const res = await executeOneHostMetalReq(reqBuf);
        if (!running || gen !== metalBootGen || !wasmExports) {
          return;
        }
        drainMetalInputToWasm();
        if (res.reqId !== 0n) {
          completeMetalReqInWasm(res.reqId, res.status, res.arg0, res.arg1, res.extra);
        }
      } catch (err) {
        if (running && gen === metalBootGen && wasmExports && reqIdForFallback !== 0n) {
          try {
            const msg = textEncoder.encode(
              (err instanceof Error ? err.message : String(err)).slice(0, 256),
            );
            completeMetalReqInWasm(reqIdForFallback, KMTL_STATUS.ERR_GPU, 0n, 0n, msg);
          } catch {
            // Last resort: ignore if Wasm state was already torn down.
          }
        }
      }
    }
  } finally {
    if (gen === metalBootGen) {
      metalPumping = false;
      notifyMetalIdleWaiters();
      if (running && !pausedForSnapshot) {
        scheduleNextStep(false);
      }
    }
  }
}

function notifyMetalIdleWaiters() {
  if (metalIdleWaiters.length === 0) return;
  const waiters = metalIdleWaiters.splice(0);
  for (const resolve of waiters) {
    resolve();
  }
}

function notifyStepIdleWaiters() {
  if (stepIdleWaiters.length === 0) return;
  const waiters = stepIdleWaiters.splice(0);
  for (const resolve of waiters) {
    resolve();
  }
}

function waitForStepIdle(timeoutMs = 5000) {
  if (!stepInFlight) return Promise.resolve(true);
  return new Promise((resolve) => {
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      stepIdleWaiters = stepIdleWaiters.filter((fn) => fn !== onIdle);
      resolve(!stepInFlight);
    }, timeoutMs);
    const onIdle = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(!stepInFlight);
    };
    stepIdleWaiters.push(onIdle);
  });
}

function waitForMetalPumpIdle(timeoutMs) {
  const waitMetal = !metalPumping
    ? Promise.resolve(true)
    : new Promise((resolve) => {
        let settled = false;
        const timer = setTimeout(() => {
          if (settled) return;
          settled = true;
          metalIdleWaiters = metalIdleWaiters.filter((fn) => fn !== onIdle);
          resolve(!metalPumping);
        }, timeoutMs);
        const onIdle = () => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          resolve(!metalPumping);
        };
        metalIdleWaiters.push(onIdle);
      });
  if (!stepInFlight) return waitMetal;
  return Promise.all([waitMetal, waitForStepIdle(timeoutMs)]).then(([a, b]) => Boolean(a && b));
}

function getSharedFutexView() {
  if (!wasmMemory || !(wasmMemory.buffer instanceof SharedArrayBuffer)) {
    return null;
  }
  if (cachedFutexBuf !== wasmMemory.buffer) {
    cachedFutexBuf = wasmMemory.buffer;
    cachedFutexI32 = new Int32Array(cachedFutexBuf);
  }
  return cachedFutexI32;
}

function stopStatsTimer() {
  if (statsTimer !== null) {
    clearTimeout(statsTimer);
    statsTimer = null;
  }
}

function scheduleStatsTick(delayMs = STATS_INTERVAL_MS) {
  stopStatsTimer();
  if (!running || pageHidden) return;
  const clamped = Math.max(STATS_INTERVAL_MS, Math.round(delayMs));
  statsTimer = setTimeout(() => {
    statsTimer = null;
    if (!running || pageHidden) return;
    if (stepInFlight) {
      scheduleStatsTick(STATS_INTERVAL_MS);
      return;
    }
    const isIdleNow = emitStats(performance.now());
    scheduleStatsTick(isIdleNow ? IDLE_STATS_MS : STATS_INTERVAL_MS);
  }, clamped);
}

function setJitCompilePaused(paused) {
  const next = Boolean(paused);
  if (next === jitCompilePaused) return;
  jitCompilePaused = next;
  if (!stepInFlight) {
    wasmExports?.vm_jit_set_compile_paused?.(next ? 1 : 0);
  }
}

function setPageVisibility(hidden) {
  const next = Boolean(hidden);
  if (next === pageHidden) return;
  pageHidden = next;
  for (const sw of secondaryWorkers) {
    sw.worker.postMessage({ type: "visibility", hidden: pageHidden });
  }
  metalBridge?.setDisplayHidden?.(pageHidden);
  if (!stepInFlight) {
    wasmExports?.vm_smp_set_hidden?.(pageHidden ? 1 : 0);
  }
  if (pageHidden) {
    stopStatsTimer();
    if (lastIdle) {
      setJitCompilePaused(true);
    }
  } else if (running) {
    if (!stepInFlight) {
      pollNetworkClock(performance.now(), true);
    }
    if (
      wispUrl &&
      (!wispSocket || wispSocket.readyState === WebSocket.CLOSED)
    ) {
      connectWisp(wispUrl);
    }
    if (!stepInFlight) {
      wasmExports?.vm_smp_wake_all?.();
      wakeFromIdle();
      const isIdleNow = emitStats(performance.now(), true);
      scheduleStatsTick(isIdleNow ? IDLE_STATS_MS : STATS_INTERVAL_MS);
    } else {
      scheduleStatsTick(STATS_INTERVAL_MS);
    }
  }
}

function cancelScheduledStep() {
  stepGen++;
  const wasWaitAsync = waitAsyncActive || stepPendingKind === 3;
  stepPendingKind = 0;
  waitAsyncActive = false;
  if (stepTimer !== null) {
    clearTimeout(stepTimer);
    stepTimer = null;
  }
  if (wasWaitAsync) {
    wasmExports?.vm_smp_wake_vcpu0?.();
  }
}

function scheduleNextStep(idle, delayOverrideMs) {
  if (!running || pausedForSnapshot || metalPumping || stepInFlight) return;
  if (stepPendingKind !== 0) return;
  const gen = ++stepGen;
  if (!idle && stepChannel) {
    stepPendingKind = 2;
    stepChannel.port2.postMessage(gen);
    return;
  }
  const maxDelay = pageHidden ? HIDDEN_IDLE_MAX_MS : IDLE_MAX_MS;
  const delay = idle
    ? Math.max(1, Math.min(maxDelay, Math.round(delayOverrideMs ?? lastIdleDelayMs ?? 16)))
    : 0;
  if (
    idle &&
    wasmIsSmp &&
    activeVcpus > 1 &&
    typeof Atomics === "object" &&
    typeof Atomics.waitAsync === "function" &&
    wasmExports?.vm_smp_wake_futex_ptr &&
    wasmExports?.vm_smp_vcpu0_idle_seq
  ) {
    const seq = wasmExports.vm_smp_vcpu0_idle_seq();
    if (seq < 0) {
      if (stepChannel) {
        stepPendingKind = 2;
        stepChannel.port2.postMessage(gen);
      } else {
        stepPendingKind = 1;
        stepTimer = setTimeout(() => {
          stepTimer = null;
          if (gen !== stepGen) return;
          stepPendingKind = 0;
          pumpStep();
        }, 0);
      }
      return;
    }
    const futexPtr = wasmExports.vm_smp_wake_futex_ptr() >>> 0;
    const i32 = futexPtr ? getSharedFutexView() : null;
    if (i32) {
      const res = Atomics.waitAsync(i32, futexPtr >>> 2, seq | 0, delay);
      if (!res.async) {
        if (stepChannel) {
          stepPendingKind = 2;
          stepChannel.port2.postMessage(gen);
        } else {
          stepPendingKind = 1;
          stepTimer = setTimeout(() => {
            stepTimer = null;
            if (gen !== stepGen) return;
            stepPendingKind = 0;
            pumpStep();
          }, 0);
        }
        return;
      }
      stepPendingKind = 3;
      waitAsyncActive = true;
      const onWake = () => {
        if (gen !== stepGen) return;
        waitAsyncActive = false;
        stepPendingKind = 0;
        pumpStep();
      };
      res.value.then(onWake, onWake);
      return;
    }
  }
  stepPendingKind = 1;
  stepTimer = setTimeout(() => {
    stepTimer = null;
    if (gen !== stepGen) return;
    stepPendingKind = 0;
    pumpStep();
  }, delay);
}

function stopLoop() {
  running = false;
  pausedForSnapshot = false;
  idleSinceMs = 0;
  idleBurstInsns = 0;
  lastRawTotalMips = 0;
  hasSampledStats = false;
  setJitCompilePaused(false);
  clearColdAutoCommand();
  const teardownPromise = teardownSecondaryWorkersAsync(true);
  prevPerCpuInsns.fill(0n);
  prevSmpStatsTimeMs = 0;
  lastPerCpuMips = [0];
  lastPerCpuStates = [0];
  lastIdleStatsSig = "";
  metalBootGen++;
  if (activeMetalSurfaces.size > 0) {
    activeMetalSurfaces.clear();
    metalSurfaceGen++;
    emitGpuSurfaceState(false);
  }
  metalPumping = false;
  lastMetalRpcMs = 0;
  notifyMetalIdleWaiters();
  metalLastResetGen = 0n;
  metalBridge?.reset();
  if (klMirrorHandler) {
    klMirrorHandler.abortAll();
    klMirrorHandler = null;
  }
  disconnectWisp();
  if (wasmExports && wasmExports.vm_net_set_connected) {
    wasmExports.vm_net_set_connected(0);
  }
  cancelScheduledStep();
  stopStatsTimer();
  pendingConsoleInputChunks.length = 0;
  pendingWispIngressFrames.length = 0;
  pendingGpuInputChunks.length = 0;
  if (stepInFlight) {
    return Promise.all([teardownPromise, waitForStepIdle(5000)]);
  }
  return teardownPromise;
}

function wakeFromIdle() {
  if (
    running &&
    !pausedForSnapshot &&
    !metalPumping &&
    !stepInFlight &&
    (lastIdle || stepPendingKind === 1 || stepPendingKind === 3)
  ) {
    cancelScheduledStep();
    scheduleNextStep(false);
  }
}

function pumpStep() {
  if (!running || pausedForSnapshot || !wasmExports || metalPumping || stepInFlight) return;
  flushPendingIngressToWasm();
  drainMetalInputToWasm();
  const t0 = performance.now();
  const baseBudget =
    interactiveBurstRemaining > 0 ? BATCH_INSNS_INITIAL : currentBatchInsns;
  const batchBudget =
    jitInFlightPages.size > 0 ? Math.min(baseBudget, 250_000) : baseBudget;
  if (interactiveBurstRemaining > 0) {
    interactiveBurstRemaining--;
  }

  if (jspiEnabled && (wasmStepBatchWithTimeAsync || wasmStepBatchAsync)) {
    const myBootGen = metalBootGen;
    stepInFlight = true;
    const p = wasmStepBatchWithTimeAsync
      ? wasmStepBatchWithTimeAsync(batchBudget >>> 0, t0 * 1e6)
      : wasmStepBatchAsync(batchBudget >>> 0);
    p.then(
      (rawExecuted) => {
        stepInFlight = false;
        notifyStepIdleWaiters();
        if (myBootGen !== metalBootGen || !running || !wasmExports) return;
        flushPendingIngressToWasm();
        finishPumpStep(rawExecuted >>> 0, t0, batchBudget);
      },
      (err) => {
        stepInFlight = false;
        notifyStepIdleWaiters();
        if (myBootGen !== metalBootGen || !running) return;
        stopLoop();
        self.postMessage({
          type: "error",
          message: err instanceof Error ? err.message : String(err),
        });
      },
    );
    return;
  }

  const executed = wasmExports.vm_step_batch_with_time
    ? wasmExports.vm_step_batch_with_time(batchBudget >>> 0, t0 * 1e6) >>> 0
    : wasmExports.vm_step_batch(batchBudget >>> 0) >>> 0;
  finishPumpStep(executed, t0, batchBudget);
}

function finishPumpStep(executed, t0, batchBudget) {
  if (!running || pausedForSnapshot || !wasmExports || metalPumping) return;
  const t1 = performance.now();
  const dt = t1 - t0;

  // Flush console TX first so interactive keystroke echo reaches the terminal with <1 ms latency.
  drainConsole();

  if (wasmExports.vm_net_drain_wisp) {
    pollNetworkClock(t1, false);
    drainWispTx();
    if (klMirrorHandler) {
      klMirrorHandler.notifyRxProgress();
    }
  }

  const st = readStats();
  const fetchedChunksNow = st.fetchedChunks;
  const diskFetchedDuringBatch = fetchedChunksNow !== lastFetchedChunksCount;
  lastFetchedChunksCount = fetchedChunksNow;

  if (executed > 0 && dt > 0.05) {
    activeInsnsDelta += executed;
    activeTimeMs += dt;
  }
  lastIdle = st.exitReason === EXIT_WFI_IDLE;
  const isSmpActiveNow = wasmIsSmp && activeVcpus > 1;
  const smpBusyNow = isSmpActiveNow && hasSampledStats && lastRawTotalMips >= SMP_IDLE_MIPS;
  const isQuietNow = executed < 250_000 && (!isSmpActiveNow ? lastIdle : !smpBusyNow);
  if (jitCompilePaused) {
    const resumeActive =
      executed >= 250_000 ||
      (isSmpActiveNow && hasSampledStats && lastRawTotalMips >= SMP_RESUME_MIPS);
    if (resumeActive) {
      idleBurstInsns += executed >= 250_000 ? executed : 100_000;
      if (idleBurstInsns >= JIT_RESUME_INSNS) {
        idleSinceMs = 0;
        idleBurstInsns = 0;
        setJitCompilePaused(false);
      }
    } else {
      idleBurstInsns = 0;
    }
  } else if (isQuietNow) {
    if (idleSinceMs === 0) {
      idleSinceMs = t1;
    }
    if (pageHidden || t1 - idleSinceMs >= IDLE_JIT_QUIET_MS) {
      idleBurstInsns = 0;
      setJitCompilePaused(true);
    }
  } else {
    idleSinceMs = 0;
    idleBurstInsns = 0;
  }
  pollJitRuntime(jitCompilePaused);

  // Safari WebKit prioritizes MessageChannel micro-loops over setInterval timers,
  // which can starve statsTimer during long 1-vCPU CPU bursts. Emit on elapsed wall
  // time directly so the live MIPS HUD stays responsive on Safari and Chrome alike.
  const statsCadence = lastIdle ? IDLE_STATS_MS : STATS_INTERVAL_MS;
  if (!pageHidden && t1 - lastStatsEmitMs >= statsCadence) {
    emitStats(t1);
  }

  if (
    !lastIdle &&
    !diskFetchedDuringBatch &&
    interactiveBurstRemaining === 0 &&
    executed >= batchBudget * 0.9
  ) {
    const effDt = Math.max(dt, 0.02);
    const ideal = Math.round((batchBudget * TARGET_BATCH_MS) / effDt);
    const smoothed =
      dt < 0.25
        ? Math.max(currentBatchInsns * 2, Math.round(currentBatchInsns * 0.5 + ideal * 0.5))
        : Math.round(currentBatchInsns * 0.7 + ideal * 0.3);
    currentBatchInsns = Math.max(BATCH_INSNS_MIN, Math.min(BATCH_INSNS_MAX, smoothed));
  }

  if (st.halted) {
    stopLoop();
    self.postMessage({
      type: "halted",
      exitReason: st.exitReason,
      pc: st.pc,
      insnCount: st.insnCount,
    });
    return;
  }

  if (wasmExports.vm_metal_reset_gen && metalLastResetGen !== 0n) {
    const curResetGen = wasmExports.vm_metal_reset_gen();
    if (curResetGen !== metalLastResetGen) {
      metalLastResetGen = curResetGen;
      metalBridge?.reset();
    }
  }

  if (wasmExports.vm_metal_has_pending_req && wasmExports.vm_metal_has_pending_req() !== 0) {
    idleSinceMs = 0;
    idleBurstInsns = 0;
    setJitCompilePaused(false);
    metalPumping = true;
    void processPendingMetalRequests(metalBootGen);
    return;
  }

  if (lastIdle) {
    const isSmpActive = wasmIsSmp && activeVcpus > 1;
    const metalHot =
      !pageHidden && isSmpActive && lastMetalRpcMs > 0 && t1 - lastMetalRpcMs < METAL_HOT_POLL_MS;
    if (metalHot) {
      scheduleNextStep(false);
    } else {
      const runningMask =
        isSmpActive && wasmExports.vm_smp_running_mask
          ? wasmExports.vm_smp_running_mask() >>> 0
          : 0;
      const allWfi = !isSmpActive || runningMask === 0;
      const deadlineNs = wasmExports.vm_next_timer_deadline_ns
        ? wasmExports.vm_next_timer_deadline_ns()
        : -1;
      if (pageHidden && allWfi) {
        const dlMs = deadlineNs >= 0 ? Math.ceil(deadlineNs / 1e6) : HIDDEN_IDLE_MAX_MS;
        lastIdleDelayMs = Math.max(HIDDEN_IDLE_MIN_MS, Math.min(HIDDEN_IDLE_MAX_MS, dlMs));
      } else {
        lastIdleDelayMs =
          deadlineNs >= 0
            ? Math.max(1, Math.min(IDLE_MAX_MS, Math.ceil(deadlineNs / 1e6)))
            : IDLE_FALLBACK_MS;
      }
      scheduleNextStep(true, lastIdleDelayMs);
    }
  } else {
    scheduleNextStep(false);
  }
}

function emitStats(nowMs = performance.now(), force = false) {
  if (!running || !wasmExports || stepInFlight) return lastIdle;
  pollNetworkClock(nowMs, false);
  if (pageHidden && !force) return lastIdle;
  let hadFreshActive = false;
  const elapsedStatsMs = Math.max(1, nowMs - lastStatsEmitMs);
  if (lastIdle && activeInsnsDelta > 0 && activeInsnsDelta / (elapsedStatsMs * 1000) < SMP_IDLE_MIPS) {
    activeInsnsDelta = 0;
    activeTimeMs = 0;
    lastMips = 0;
  } else if (activeTimeMs >= 10 && activeInsnsDelta > 0) {
    lastMips = activeInsnsDelta / (activeTimeMs * 1000);
    activeInsnsDelta = 0;
    activeTimeMs = 0;
    hadFreshActive = true;
  } else if (lastIdle && activeInsnsDelta === 0) {
    lastMips = 0;
  }
  const st = readStats();
  const jst = readJitStats();
  const smp = readSmpTelemetry(nowMs);
  const numVcpus = smp ? smp.numVcpus : activeVcpus;
  const isSmpActive = Boolean(wasmIsSmp && numVcpus > 1);
  const singleMips = hadFreshActive ? lastMips : lastIdle ? 0 : lastMips;
  const totalMips = smp && isSmpActive ? smp.totalMips : singleMips;
  lastRawTotalMips = totalMips;
  hasSampledStats = true;
  const perCpuMips = smp && isSmpActive ? smp.perCpuMips : [singleMips];
  const perCpuStates = smp && isSmpActive ? smp.perCpuStates : [lastIdle && !hadFreshActive ? 3 : 2];
  const onlineMask = smp && isSmpActive ? smp.onlineMask : 1;
  const runningMask = smp && isSmpActive ? smp.runningMask : lastIdle && !hadFreshActive ? 0 : 1;
  const allIdle = isSmpActive
    ? totalMips < SMP_IDLE_MIPS && (runningMask === 0 || lastIdle)
    : lastIdle && !hadFreshActive;
  const displayTotalMips = allIdle ? 0 : totalMips;
  const displayPerCpuMips = allIdle ? new Array(numVcpus).fill(0) : perCpuMips;

  const gpuStats = metalBridge?.getGraphicsStats ? metalBridge.getGraphicsStats() : null;
  const gpuFrameCount = gpuStats ? gpuStats.frameCount : 0;
  const gpuFps = gpuStats ? gpuStats.fps : 0;
  const gpuDrawCalls = gpuStats ? gpuStats.drawCalls : 0;
  const gpuFrameDrawCalls = gpuStats ? gpuStats.frameDrawCalls : 0;
  const gpuComputeDispatches = gpuStats ? gpuStats.computeDispatches : 0;

  if (allIdle && !force && !hadFreshActive) {
    const sig = `${numVcpus}|${onlineMask}|${runningMask}|${st.fetchedChunks}|${st.dirtyBlocks}|${jst.jitBlocks}|${st.ramMib}|${gpuFrameCount}|${gpuDrawCalls}|${gpuComputeDispatches}`;
    if (sig === lastIdleStatsSig && nowMs - lastStatsEmitMs < IDLE_STATS_MS) {
      return true;
    }
    lastIdleStatsSig = sig;
  } else {
    lastIdleStatsSig = "";
  }
  lastStatsEmitMs = nowMs;

  self.postMessage({
    type: "stats",
    mode: bootMode,
    mips: displayTotalMips,
    totalMips: displayTotalMips,
    idle: allIdle,
    batchInsns: currentBatchInsns,
    numVcpus,
    onlineMask,
    runningMask,
    smpMode: isSmpActive,
    perCpuMips: displayPerCpuMips,
    perCpuStates,
    opfsDiskEnabled: Boolean(opfsDiskCache),
    opfsDiskHits,
    opfsDiskMisses,
    opfsAvgHitMs: opfsDiskHits > 0 ? opfsHitTotalMs / opfsDiskHits : 0,
    xhrAvgMissMs: opfsDiskMisses > 0 ? xhrMissTotalMs / opfsDiskMisses : 0,
    jitHotPages: jitHotPagesObserved,
    jitTableCapacity,
    kiritoFeatureMask: activeKiritoFeatureMask,
    jspiEnabled,
    jspiDiskMisses,
    jspiRamMisses,
    gpuFrameCount,
    gpuFps,
    gpuDrawCalls,
    gpuFrameDrawCalls,
    gpuComputeDispatches,
    wasmMemoryBytes: wasmMemory ? wasmMemory.buffer.byteLength : 0,
    ...st,
    ...jst,
  });
  return allIdle;
}

function startLoop(targetWispUrl, mirrorBaseUrl, startPausedJit = false) {
  running = true;
  activeInsnsDelta = 0;
  activeTimeMs = 0;
  lastMips = 0;
  lastIdle = false;
  lastIdleDelayMs = 16;
  lastMetalRpcMs = 0;
  lastStatsEmitMs = performance.now();
  currentBatchInsns = BATCH_INSNS_INITIAL;
  interactiveBurstRemaining = 0;
  lastFetchedChunksCount = 0;

  if (klMirrorHandler) {
    klMirrorHandler.abortAll();
    klMirrorHandler = null;
  }
  if (mirrorBaseUrl) {
    klMirrorHandler = new LocalKlMirrorHandler({
      mirrorBaseUrl,
      fetchImpl: (url, opts) => fetch(url, opts),
      pushWispFrame: (frame) => {
        pushWispFrameToWasm(frame);
        drainWispTx();
      },
      getRxRoom: getStreamRxRoom,
      onWake: wakeFromIdle,
    });
  }

  // Always activate the local Wisp multiplexer inside Wasm so the browser-local
  // kl mirror works even when the remote Wisp relay is offline or disabled.
  lastNetPollMs = 0;
  if (wasmExports && wasmExports.vm_net_set_connected) {
    pollNetworkClock(performance.now(), true);
    wasmExports.vm_net_set_connected(1);
    pushWispFrameToWasm(encodeWispContinue(0, INITIAL_WISP_CREDITS));
    drainWispTx();
  }

  if (targetWispUrl) {
    connectWisp(targetWispUrl);
  }

  prevPerCpuInsns.fill(0n);
  prevSmpStatsTimeMs = 0;
  lastIdleStatsSig = "";
  idleSinceMs = 0;
  idleBurstInsns = 0;
  lastRawTotalMips = 0;
  hasSampledStats = false;
  jitCompilePaused = Boolean(startPausedJit);
  wasmExports?.vm_jit_set_compile_paused?.(jitCompilePaused ? 1 : 0);
  wasmExports?.vm_smp_set_hidden?.(pageHidden ? 1 : 0);
  // Seed initial per-vCPU instruction counters so the first 250ms sample computes a clean delta.
  readSmpTelemetry(performance.now());

  scheduleStatsTick(STATS_INTERVAL_MS);

  scheduleNextStep(false);
}

async function bootVm(
  mode,
  rawAssetsBase,
  rawWasmUrl,
  explicitWispUrl,
  rawKlMirrorBase,
  precompiledWasm,
  rawCpus = 1,
  rawSmpWasmUrl = null,
  precompiledSmpWasm = null,
  rawCpuSelection = "auto",
  rawProfile = "minimal",
  resetWorkspace = false,
  branchSessionId = "",
  rawRamMib = 512,
  rawEnableJit = false,
  rawKiritoFeatures = null,
  rawForceSwBc = false,
) {
  ramPrefetchGeneration++;
  jitEnabledByConfig = Boolean(rawEnableJit);
  forceSwBcByConfig = Boolean(rawForceSwBc);
  kiritoFeatureOverrides =
    rawKiritoFeatures && typeof rawKiritoFeatures === "object" ? rawKiritoFeatures : null;
  const stopPromise = stopLoop();
  const myBootGen = metalBootGen;
  await stopPromise;
  if (myBootGen !== metalBootGen) return;
  bootMode = mode;
  currentProfile = normalizeWsProfile(rawProfile);
  requestedVcpus = Math.max(1, Math.min(16, Math.floor(Number(rawCpus) || 1)));
  const requestedRamMib = Math.max(512, Math.min(2046, Math.floor(Number(rawRamMib) || 512)));

  const baseUrl = assertTrustedAssetsBaseUrl(rawAssetsBase);
  const mirrorBaseUrl = assertTrustedKlMirrorBaseUrl(
    rawKlMirrorBase || `${PROD_KL_MIRROR_ORIGIN}/`,
    self.location,
  );
  const tTotal0 = performance.now();
  self.postMessage({
    type: "status",
    state: "loading",
    message: mode === "instant" ? "Fetching Darwin manifest..." : `Preparing ${requestedVcpus}-vCPU cold boot...`,
  });

  const baseTag = sanitizeCacheTag(baseUrl.pathname);

  // Overlap WebGPU adapter/device probe, Wasm instantiation, OPFS handles, and SWR manifest load at t=0!
  const earlyWantSmp =
    canUseSharedMemory() &&
    (rawCpuSelection === "auto" ||
      requestedVcpus > 1 ||
      Boolean(rawSmpWasmUrl || precompiledSmpWasm));
  const webGpuPrewarmPromise = prewarmWebGpuBridge();
  const earlyWasmPromise = ensureWasm(
    rawWasmUrl,
    precompiledWasm,
    earlyWantSmp,
    rawSmpWasmUrl,
    precompiledSmpWasm,
  );
  const bootCacheOpenPromise = opfsBootCache.open();
  const ramCasOpenPromise = ramCasPool.open();

  const cleanupPromise = resetWorkspace
    ? Promise.all([
        clearOpfsWorkspace({ profile: currentProfile }),
        clearOpfsBranches({ profile: currentProfile }),
      ])
    : branchSessionId
      ? clearOpfsBranches({ sessionPrefix: branchSessionId })
      : Promise.resolve();

  const fetchFreshManifests = async () => {
    const [mRes, dRes] = await Promise.all([
      fetch(safeJoinUrl(baseUrl, "manifest.json"), { cache: "no-cache" }),
      fetch(safeJoinUrl(baseUrl, "disk.manifest.json"), { cache: "no-cache" }),
    ]);
    if (!mRes.ok) {
      throw new Error(
        `Missing ${safeJoinUrl(baseUrl, "manifest.json")} (HTTP ${mRes.status}). Generate demo assets with scripts/build-demo-assets.sh.`,
      );
    }
    if (!dRes.ok) {
      throw new Error(`Missing disk.manifest.json (HTTP ${dRes.status}).`);
    }
    const etag = dRes.headers.get("etag") || dRes.headers.get("last-modified") || "";
    const [mf, dmf] = await Promise.all([mRes.json(), dRes.json()]);
    return { manifest: mf, diskManifest: dmf, diskManifestEtag: etag };
  };

  let manifest = null;
  let diskManifest = null;
  let diskManifestEtag = "";
  let usedSwrManifest = false;

  await bootCacheOpenPromise;
  if (myBootGen !== metalBootGen) return;

  if (!resetWorkspace && mode === "instant") {
    const swr = await opfsBootCache.readCachedManifests(baseTag);
    if (myBootGen !== metalBootGen) return;
    if (swr && swr.manifest && swr.diskManifest) {
      manifest = swr.manifest;
      diskManifest = swr.diskManifest;
      diskManifestEtag = swr.diskManifestEtag || "";
      usedSwrManifest = true;
      // Revalidate strictly in the background for the NEXT boot (SWR pinned to next boot only).
      void fetchFreshManifests()
        .then((fresh) => opfsBootCache.writeCachedManifests(baseTag, fresh))
        .catch(() => {});
    }
  }

  if (!manifest || !diskManifest) {
    const fresh = await fetchFreshManifests();
    if (myBootGen !== metalBootGen) return;
    manifest = fresh.manifest;
    diskManifest = fresh.diskManifest;
    diskManifestEtag = fresh.diskManifestEtag;
    void opfsBootCache.writeCachedManifests(baseTag, fresh);
  }

  await cleanupPromise;
  if (myBootGen !== metalBootGen) return;

  const strategy = selectBootStrategy({
    requestedMode: mode,
    cpuSelection: rawCpuSelection,
    requestedVcpus,
    sabAvailable: canUseSharedMemory(),
    smpSnapshot: manifest.smpSnapshot || null,
    smpSnapshots: manifest.smpSnapshots || null,
  });
  const effectiveMode = strategy.effectiveMode;
  let snapshotKind = strategy.snapshotKind;
  let targetCpus = strategy.configureCpus;
  bootMode = effectiveMode;

  await earlyWasmPromise;
  if (myBootGen !== metalBootGen) return;
  if (!wasmExports) {
    await ensureWasm(
      rawWasmUrl,
      precompiledWasm,
      strategy.wantSmpWasm,
      rawSmpWasmUrl,
      precompiledSmpWasm,
    );
    if (myBootGen !== metalBootGen) return;
  }
  if (!wasmIsSmp) {
    if (snapshotKind === "smp") {
      snapshotKind = "single";
    }
    targetCpus = 1;
  }
  if (wasmExports.vm_configure_cpus) {
    wasmExports.vm_configure_cpus(targetCpus >>> 0);
  }
  const maxGuestRamMib = maxGuestRamMibForLinearPages(activeSmpMaxMemoryPages, wasmIsSmp);
  ramBaseUrl = baseUrl;
  if (
    typeof manifest.ramChunksTemplate === "string" &&
    RAM_CHUNK_TEMPLATE_RE.test(manifest.ramChunksTemplate)
  ) {
    ramChunkTemplate = manifest.ramChunksTemplate;
  } else {
    ramChunkTemplate = "ram-chunks/{hash}.bin";
  }

  // Discover available RAM tiers in manifest (full ramSnapshots, optional lazySnapshots, default).
  const fullRamMap =
    manifest.ramSnapshots && typeof manifest.ramSnapshots === "object"
      ? manifest.ramSnapshots
      : null;
  const lazyMap =
    manifest.lazySnapshots && typeof manifest.lazySnapshots === "object"
      ? manifest.lazySnapshots
      : null;
  const availRamSet = new Set([Math.floor(Number(manifest.guest?.ramMib || 512))]);
  for (const map of [fullRamMap, lazyMap]) {
    if (!map) continue;
    for (const entry of Object.values(map)) {
      const r = Math.floor(Number(entry?.ramMib || 0));
      if (r >= 512 && r <= maxGuestRamMib) availRamSet.add(r);
    }
  }
  const availableRamMibs = Array.from(availRamSet).sort((a, b) => a - b);
  let effectiveRamMib = Math.min(requestedRamMib, maxGuestRamMib);
  if (!availRamSet.has(effectiveRamMib)) {
    effectiveRamMib = availableRamMibs[0] || 512;
  }

  const matchedSmpSnap = resolveSmpSnapshot({
    smpSnapshot: manifest.smpSnapshot || null,
    smpSnapshots: manifest.smpSnapshots || null,
    requestedVcpus: targetCpus,
    isAuto: rawCpuSelection === "auto" || rawCpuSelection == null,
  });
  const configKey = `${effectiveRamMib}m-${targetCpus}c`;
  const fullRamEntry =
    effectiveMode === "instant" &&
    fullRamMap &&
    fullRamMap[configKey] &&
    typeof fullRamMap[configKey].path === "string"
      ? fullRamMap[configKey]
      : null;
  const lazyEntry =
    !fullRamEntry &&
    effectiveMode === "instant" &&
    lazyMap &&
    lazyMap[configKey] &&
    typeof lazyMap[configKey].path === "string"
      ? lazyMap[configKey]
      : null;
  const selectedSnap = fullRamEntry
    ? fullRamEntry
    : lazyEntry
      ? lazyEntry
      : effectiveMode === "instant" && snapshotKind === "smp" && matchedSmpSnap
        ? matchedSmpSnap
        : manifest.snapshot;
  const usingLazySnap = Boolean(lazyEntry);
  const smpSnapshotCpus = strategy.smpSnapshotCpus;
  const smpSnapshotCpusList = listSmpSnapshotCpus(
    manifest.smpSnapshot || null,
    manifest.smpSnapshots || null,
  );
  const kindTag = `${effectiveRamMib}m-${snapshotKind === "smp" ? `smp${targetCpus}` : "1c"}`;
  const wsTagIdentity = [
    baseUrl.pathname,
    kindTag,
    selectedSnap?.sha256 || `${selectedSnap?.bytes || 0}-${selectedSnap?.compression || ""}`,
    diskManifest.totalBytes,
    diskManifest.presentCount || 0,
    diskManifest.sha256 || "",
  ].join("|");
  currentWorkspaceTag = hashTagHex(wsTagIdentity);

  const [, , preloadedWs] = await Promise.all([
    configureDiskFromManifest(diskManifest, baseUrl, diskManifestEtag),
    webGpuPrewarmPromise.then(() => initWebGpuMetal()),
    effectiveMode === "instant"
      ? loadOpfsWorkspace({
          profile: currentProfile,
          manifestTag: currentWorkspaceTag,
        })
      : Promise.resolve(null),
    ramCasOpenPromise,
  ]);
  if (myBootGen !== metalBootGen) return;
  metalLastResetGen = 0n;
  let effectiveWispUrl = null;
  if (explicitWispUrl !== "off") {
    const manifestWisp = isLoopbackHost(self.location.hostname)
      ? null
      : validateWispUrl(manifest.wispUrl, true);
    const queryWisp = validateWispUrl(explicitWispUrl, false);
    effectiveWispUrl = queryWisp || manifestWisp || null;
  }

  currentAssetsBase = baseUrl.href;
  currentDiskManifest = diskManifest;
  currentGuestName = manifest.guest?.name || "Darwin 25.5.0";
  currentGuestArch = manifest.guest?.arch || "arm64";
  currentPrompt = selectedSnap?.prompt || manifest.snapshot?.prompt || "# ";
  currentEffectiveWispUrl = effectiveWispUrl;
  currentMirrorBaseUrl = mirrorBaseUrl.href;
  const hasMetal3dDemo = Boolean(manifest?.demos?.metal3d);

  if (effectiveMode === "instant") {
    const snap = selectedSnap;
    if (!snap || typeof snap.path !== "string") {
      throw new Error("manifest.json missing snapshot metadata");
    }
    const snapUrl = safeJoinUrl(baseUrl, snap.path);
    const verTag = sanitizeCacheTag(snap.sha256 || `${snap.bytes}-${snap.compression}`);
    const cacheKey = `snap-${baseTag}-${kindTag}-${verTag}.kwsn`;

    // Check OPFS for a saved Private Darwin Workspace before downloading stock snapshot.
    const ws = preloadedWs || { found: false, available: false, readMs: 0 };
    const workspaceAvailable = Boolean(ws.available);
    let resumedWorkspace = null;
    if (!resetWorkspace && ws.found && ws.bytes) {
      self.postMessage({
        type: "status",
        state: "loading",
        message: "Resuming Private Darwin from local OPFS...",
      });
      const tWsRestore0 = performance.now();
      try {
        const gpuSummary = await restoreSnapshotBytesInternal(ws.bytes, myBootGen);
        if (myBootGen !== metalBootGen) return;
        const wsRestoreOnlyMs = performance.now() - tWsRestore0;
        resumedWorkspace = {
          bytesLen: ws.bytes.byteLength,
          readMs: ws.readMs,
          restoreMs: wsRestoreOnlyMs,
          resumeMs: ws.readMs + wsRestoreOnlyMs,
          savedAt: ws.meta?.savedAt || 0,
          screenText: ws.meta?.screenText || "",
          vtSnapshot: ws.meta?.vtSnapshot instanceof Uint8Array ? ws.meta.vtSnapshot : null,
          hasGpu: Boolean(gpuSummary),
          fileName: ws.fileName,
        };
      } catch (wsErr) {
        console.warn("[kido-opfs] saved workspace restore failed; falling back to stock:", wsErr);
        await clearOpfsWorkspace({ profile: currentProfile });
        if (metalBridge && !metalBridge.isLost()) {
          await metalBridge.waitQueue().catch(() => {});
          metalBridge.reset();
        }
        resumedWorkspace = null;
      }
    }

    let snapBytesLen = 0;
    let downloadMs = 0;
    let restoreMs = 0;
    let cached = false;
    let lazyMissingEntries = [];
    let pendingRawCacheJob = null;

    if (resumedWorkspace) {
      snapBytesLen = resumedWorkspace.bytesLen;
      downloadMs = resumedWorkspace.readMs;
      restoreMs = resumedWorkspace.restoreMs;
      cached = true;
    } else if (usingLazySnap) {
      const bootCacheKey = `${baseTag}-${configKey}-${verTag}`;
      const tDl0 = performance.now();
      let bootBytes = await ramCasPool.readBootBundle(bootCacheKey);
      if (bootBytes) {
        cached = true;
      } else {
        const progressLabel = `Loading ${targetCpus}c / ${effectiveRamMib >= 2046 ? "2G" : effectiveRamMib >= 1024 ? "1G" : "512M"} Darwin hot-set`;
        const dl = await fetchBinaryWithProgress(
          snapUrl,
          cacheKey,
          Number(snap.bytes || 0),
          progressLabel,
        );
        if (myBootGen !== metalBootGen) return;
        bootBytes = dl.bytes;
        cached = dl.cached;
        void ramCasPool.writeBootBundle(bootCacheKey, bootBytes);
      }
      if (myBootGen !== metalBootGen) return;
      downloadMs = performance.now() - tDl0;
      snapBytesLen = bootBytes.byteLength;

      self.postMessage({
        type: "status",
        state: "loading",
        message: `Restoring ${targetCpus}c Darwin hot working set...`,
      });
      const tRestore0 = performance.now();
      await restoreSnapshotBytesInternal(bootBytes, myBootGen);
      if (myBootGen !== metalBootGen) return;
      const casTables = readRamCasTablesFromWasm();
      lazyMissingEntries = casTables.missingEntries;
      restoreMs = performance.now() - tRestore0;
    } else {
      const allowRawCache = canUseRawSnapshotCache();
      const rawCacheKey = `${baseTag}-${kindTag}-${verTag}`;
      const tDl0 = performance.now();
      const rawHit = allowRawCache ? await opfsBootCache.readRawSnapshot(rawCacheKey) : null;
      if (myBootGen !== metalBootGen) return;
      let snapBytes = null;
      if (rawHit && rawHit.bytes) {
        snapBytes = rawHit.bytes;
        downloadMs = rawHit.readMs;
        cached = true;
      } else {
        const progressLabel =
          snapshotKind === "smp"
            ? `Loading ${smpSnapshotCpus}-vCPU Darwin snapshot`
            : "Loading Darwin snapshot";
        const dl = await fetchBinaryWithProgress(
          snapUrl,
          cacheKey,
          Number(snap.bytes || 0),
          progressLabel,
          { awaitCacheWrite: !allowRawCache },
        );
        if (myBootGen !== metalBootGen) return;
        downloadMs = performance.now() - tDl0;
        cached = dl.cached;
        snapBytes = dl.bytes;
        // Schedule background transactional raw-sparse transcode only when linear memory
        // and host RAM have sufficient headroom (never on mobile/1 GiB capped browsers).
        if (allowRawCache) {
          pendingRawCacheJob = { key: rawCacheKey, compressedBytes: dl.bytes };
        }
      }
      snapBytesLen = snapBytes.byteLength;

      self.postMessage({
        type: "status",
        state: "loading",
        message:
          snapshotKind === "smp"
            ? `Restoring ${smpSnapshotCpus}-vCPU Darwin memory...`
            : "Restoring Darwin memory...",
      });

      const tRestore0 = performance.now();
      await restoreSnapshotBytesInternal(snapBytes, myBootGen);
      snapBytes = null;
      if (myBootGen !== metalBootGen) return;
      restoreMs = performance.now() - tRestore0;
    }

    const totalMs = performance.now() - tTotal0;
    resetJitPoolForNewVm();
    setJitCompilePaused(true);
    activeVcpus = wasmExports.vm_smp_num_vcpus ? (wasmExports.vm_smp_num_vcpus() >>> 0) || 1 : 1;
    if (activeVcpus > 1) {
      await spawnSecondaryWorkers(activeVcpus, myBootGen);
      if (myBootGen !== metalBootGen) return;
    }
    const st = readStats();
    const initSmp = activeVcpus > 1 ? readSmpTelemetry(performance.now()) : null;

    self.postMessage({
      type: "ready",
      mode: "instant",
      guestName: currentGuestName,
      guestArch: currentGuestArch,
      prompt: currentPrompt,
      restoreMs,
      downloadMs,
      totalMs,
      cached,
      swrManifest: usedSwrManifest,
      resumedFromWorkspace: Boolean(resumedWorkspace),
      workspaceResumeMs: resumedWorkspace ? resumedWorkspace.resumeMs : 0,
      workspaceSavedAt: resumedWorkspace ? resumedWorkspace.savedAt : 0,
      workspaceScreenText: resumedWorkspace ? resumedWorkspace.screenText : "",
      workspaceVtSnapshot: resumedWorkspace ? resumedWorkspace.vtSnapshot : null,
      workspaceBytes: resumedWorkspace ? resumedWorkspace.bytesLen : 0,
      workspaceHasGpu: resumedWorkspace ? resumedWorkspace.hasGpu : false,
      workspaceAvailable,
      snapshotBytes: snapBytesLen,
      ramMib: st.ramMib,
      insnCount: st.insnCount,
      dirtyBlocks: st.dirtyBlocks,
      wasmMemoryBytes: wasmMemory ? wasmMemory.buffer.byteLength : 0,
      numVcpus: activeVcpus,
      smpMode: Boolean(wasmIsSmp && activeVcpus > 1),
      smpSnapshotCpus,
      smpSnapshotCpusList,
      maxGuestRamMib,
      availableRamMibs,
      lazyBoot: usingLazySnap,
      lazyColdChunks: lazyMissingEntries.length,
      onlineMask: initSmp ? initSmp.onlineMask : 1,
      runningMask: initSmp ? initSmp.runningMask : 0,
      perCpuStates: initSmp ? initSmp.perCpuStates : [2],
      jitTableCapacity,
      diskPresentChunks: diskManifest.presentCount || 0,
      diskTotalChunks: diskManifest.totalChunks || 0,
      diskManifest,
      assetsBase: baseUrl.href,
      wispUrl: effectiveWispUrl,
      klMirrorBase: mirrorBaseUrl.href,
      metalInfo: getMetalCapabilitySnapshot(),
      hasMetal3dDemo,
    });
    startLoop(effectiveWispUrl, mirrorBaseUrl, true);
    if (pendingRawCacheJob && wasmExports?.vm_transcode_snapshot_raw) {
      const job = pendingRawCacheJob;
      setTimeout(() => {
        if (!running || myBootGen !== metalBootGen || pausedForSnapshot || !wasmExports) return;
        void (async () => {
          let srcPtr = 0;
          try {
            srcPtr = copyIntoWasm(job.compressedBytes);
            const rc = wasmExports.vm_transcode_snapshot_raw(
              srcPtr,
              job.compressedBytes.byteLength,
            ) | 0;
            if (rc !== 0) return;
            const chunkCount = wasmExports.vm_snapshot_chunk_count() >>> 0;
            const rawChunks = [];
            for (let ci = 0; ci < chunkCount; ci++) {
              const cPtr = wasmExports.vm_snapshot_chunk_ptr(ci) >>> 0;
              const cLen = wasmExports.vm_snapshot_chunk_len(ci) >>> 0;
              if (cPtr && cLen > 0) {
                const copy = new Uint8Array(cLen);
                copy.set(new Uint8Array(wasmMemory.buffer, cPtr, cLen));
                rawChunks.push(copy);
              }
            }
            wasmExports.vm_snapshot_clear?.();
            if (rawChunks.length > 0 && myBootGen === metalBootGen) {
              await opfsBootCache.writeRawSnapshotChunks(job.key, rawChunks);
            }
          } catch {
            // Best-effort background OPFS cache population.
          } finally {
            if (srcPtr && wasmExports?.wasm_dealloc) {
              wasmExports.wasm_dealloc(srcPtr, job.compressedBytes.byteLength);
            }
            wasmExports?.vm_snapshot_clear?.();
          }
        })();
      }, 250);
    }
    if (usingLazySnap && lazyMissingEntries.length > 0) {
      void startRamPrefetchLoop(lazyMissingEntries, baseUrl, myBootGen);
    }
    return;
  }

  // Cold boot from instruction 0: real xnu-loader + XNU kernel + initrd + sparse chunked disk.
  const coldKindTag = targetCpus > 1 ? `smp${targetCpus}` : "1c";
  const coldWsIdentity = [
    baseUrl.pathname,
    coldKindTag,
    selectedSnap?.sha256 || `${selectedSnap?.bytes || 0}-${selectedSnap?.compression || ""}`,
    diskManifest.totalBytes,
    diskManifest.presentCount || 0,
    diskManifest.sha256 || "",
  ].join("|");
  currentWorkspaceTag = hashTagHex(coldWsIdentity);
  const cb = manifest.coldBoot;
  if (!cb || typeof cb.kernelPath !== "string" || typeof cb.initrdPath !== "string") {
    throw new Error("manifest.json does not include valid coldBoot assets");
  }
  self.postMessage({
    type: "status",
    state: "cold",
    mode: "cold",
    numVcpus: targetCpus,
    smpMode: Boolean(wasmIsSmp && targetCpus > 1),
    message:
      targetCpus > 1
        ? `Cold booting ${targetCpus}-vCPU Apple XNU...`
        : "Loading XNU kernel and initrd...",
    sub:
      targetCpus > 1
        ? `Booting unmodified arm64 Darwin SMP across ${targetCpus} Web Workers`
        : "Booting unmodified Apple XNU from instruction 0",
  });
  const tDl0 = performance.now();
  const [kernelRes, initrdResult] = await Promise.all([
    fetch(safeJoinUrl(baseUrl, cb.kernelPath)),
    fetchBinaryWithProgress(
      safeJoinUrl(baseUrl, cb.initrdPath),
      `initrd-${baseTag}-${sanitizeCacheTag(cb.initrdBytes)}.bin`,
      Number(cb.initrdBytes || 0),
      "Loading XNU kernel & initrd",
    ),
  ]);
  if (myBootGen !== metalBootGen) return;
  if (!kernelRes.ok) {
    throw new Error(`HTTP ${kernelRes.status} fetching kernel`);
  }
  const kernelBytes = new Uint8Array(await kernelRes.arrayBuffer());
  if (myBootGen !== metalBootGen) return;
  const initrdBytes = initrdResult.bytes;
  const downloadMs = performance.now() - tDl0;

  self.postMessage({
    type: "status",
    state: "cold",
    mode: "cold",
    numVcpus: targetCpus,
    smpMode: Boolean(wasmIsSmp && targetCpus > 1),
    message: targetCpus > 1 ? `Cold booting ${targetCpus}-vCPU Apple XNU...` : "Cold booting Apple XNU...",
  });

  const bootArgsBytes = textEncoder.encode(
    cb.bootArgs ||
      "serial=3 rd=disk0s2 kido_rtc_delay=0 kido_ip=10.0.2.15 kido_mask=255.255.255.0 kido_gw=10.0.2.2 kido_dns=10.0.2.3",
  );
  const rngSeed = new Uint8Array(32);
  crypto.getRandomValues(rngSeed);

  const tInit0 = performance.now();
  let kPtr = 0;
  let iPtr = 0;
  let bPtr = 0;
  let rPtr = 0;
  try {
    kPtr = copyIntoWasm(kernelBytes);
    iPtr = copyIntoWasm(initrdBytes);
    bPtr = copyIntoWasm(bootArgsBytes);
    rPtr = copyIntoWasm(rngSeed);
    const rc = wasmExports.vm_cold_boot(
      (cb.ramMib || 512) >>> 0,
      Math.floor(Date.now() / 1000),
      kPtr,
      kernelBytes.byteLength,
      iPtr,
      initrdBytes.byteLength,
      cb.initrdGzip ? 1 : 0,
      bPtr,
      bootArgsBytes.byteLength,
      rPtr,
      rngSeed.byteLength,
    );
    if (rc !== 0) {
      throw new Error(`vm_cold_boot failed: ${readLastError()}`);
    }
  } finally {
    if (kPtr) wasmExports.wasm_dealloc(kPtr, kernelBytes.byteLength);
    if (iPtr) wasmExports.wasm_dealloc(iPtr, initrdBytes.byteLength);
    if (bPtr) wasmExports.wasm_dealloc(bPtr, bootArgsBytes.byteLength);
    if (rPtr) wasmExports.wasm_dealloc(rPtr, rngSeed.byteLength);
  }
  const restoreMs = performance.now() - tInit0;
  const totalMs = performance.now() - tTotal0;
  resetJitPoolForNewVm();
  metalLastResetGen = wasmExports.vm_metal_reset_gen ? wasmExports.vm_metal_reset_gen() : 0n;
  activeVcpus = wasmExports.vm_smp_num_vcpus ? (wasmExports.vm_smp_num_vcpus() >>> 0) || 1 : 1;
  if (activeVcpus > 1) {
    await spawnSecondaryWorkers(activeVcpus, myBootGen);
    if (myBootGen !== metalBootGen) return;
  }
  const st = readStats();
  const initSmp = activeVcpus > 1 ? readSmpTelemetry(performance.now()) : null;

  self.postMessage({
    type: "ready",
    mode: "cold",
    guestName: currentGuestName,
    guestArch: currentGuestArch,
    prompt: currentPrompt,
    restoreMs,
    downloadMs,
    totalMs,
    cached: initrdResult.cached,
    ramMib: st.ramMib,
    insnCount: st.insnCount,
    wasmMemoryBytes: wasmMemory ? wasmMemory.buffer.byteLength : 0,
    numVcpus: activeVcpus,
    smpMode: Boolean(wasmIsSmp && activeVcpus > 1),
    smpSnapshotCpus,
    onlineMask: initSmp ? initSmp.onlineMask : 1,
    runningMask: initSmp ? initSmp.runningMask : 0,
    perCpuStates: initSmp ? initSmp.perCpuStates : [2],
    jitTableCapacity,
    diskPresentChunks: diskManifest.presentCount || 0,
    diskTotalChunks: diskManifest.totalChunks || 0,
    diskManifest,
    assetsBase: baseUrl.href,
    wispUrl: effectiveWispUrl,
    klMirrorBase: mirrorBaseUrl.href,
    metalInfo: getMetalCapabilitySnapshot(),
    hasMetal3dDemo,
  });
  armColdAutoCommand(cb, myBootGen);
  startLoop(effectiveWispUrl, mirrorBaseUrl);
}

async function prepareForkWorker(msg) {
  const stopPromise = stopLoop();
  const myBootGen = metalBootGen;
  await stopPromise;
  if (myBootGen !== metalBootGen) return null;
  bootMode = "fork";
  forceSwBcByConfig = Boolean(msg.forceSwBc);

  if (!msg.diskManifest || typeof msg.diskManifest !== "object") {
    throw new Error("Missing disk manifest for forked VM");
  }

  const baseUrl = assertTrustedAssetsBaseUrl(msg.assetsBase);
  const mirrorBaseUrl = assertTrustedKlMirrorBaseUrl(
    msg.klMirrorBase || `${PROD_KL_MIRROR_ORIGIN}/`,
    self.location,
  );
  const effectiveWispUrl =
    msg.wispUrl && msg.wispUrl !== "off" ? validateWispUrl(msg.wispUrl, true) : null;

  requestedVcpus = Math.max(1, Math.min(16, Math.floor(Number(msg.cpus) || 1)));
  const wantSmp = requestedVcpus > 1 && canUseSharedMemory();
  await ensureWasm(msg.wasmUrl, msg.wasmModule, wantSmp, msg.smpWasmUrl, msg.smpWasmModule);
  if (myBootGen !== metalBootGen) return null;
  if (wasmExports.vm_configure_cpus) {
    wasmExports.vm_configure_cpus((wasmIsSmp ? requestedVcpus : 1) >>> 0);
  }
  await configureDiskFromManifest(msg.diskManifest, baseUrl);
  if (myBootGen !== metalBootGen) return null;
  await initWebGpuMetal();
  if (myBootGen !== metalBootGen) return null;
  metalLastResetGen = 0n;

  currentAssetsBase = baseUrl.href;
  currentDiskManifest = msg.diskManifest;
  currentGuestName = msg.guestName || "Darwin 25.5.0";
  currentGuestArch = msg.guestArch || "arm64";
  currentPrompt = msg.prompt || "# ";
  currentEffectiveWispUrl = effectiveWispUrl;
  currentMirrorBaseUrl = mirrorBaseUrl.href;

  return {
    myBootGen,
    baseUrl,
    mirrorBaseUrl,
    effectiveWispUrl,
    diskManifest: msg.diskManifest,
  };
}

async function quiesceMetalForSnapshot(myBootGen) {
  for (let round = 0; round < 64; round++) {
    if (!running || myBootGen !== metalBootGen || !wasmExports) {
      throw new Error("VM stopped during Metal quiesce");
    }
    while (
      wasmExports.vm_metal_has_pending_req &&
      wasmExports.vm_metal_has_pending_req() !== 0
    ) {
      await syncMetalResetGen();
      if (!running || myBootGen !== metalBootGen || !wasmExports) {
        throw new Error("VM stopped during Metal quiesce");
      }
      const len = wasmExports.vm_metal_take_req() >>> 0;
      if (len === 0) break;
      const ptr = wasmExports.vm_metal_req_ptr() >>> 0;
      if (!ptr) break;
      const reqBuf = new Uint8Array(len);
      reqBuf.set(new Uint8Array(wasmMemory.buffer, ptr, len));
      const res = await executeOneHostMetalReq(reqBuf);
      if (!running || myBootGen !== metalBootGen || !wasmExports) {
        throw new Error("VM stopped during Metal quiesce");
      }
      if (res.reqId !== 0n) {
        completeMetalReqInWasm(res.reqId, res.status, res.arg0, res.arg1, res.extra);
      }
    }
    if (wasmExports.vm_metal_flush_completions) {
      wasmExports.vm_metal_flush_completions();
    }
    if (
      !wasmExports.vm_metal_has_pending_req ||
      wasmExports.vm_metal_has_pending_req() === 0
    ) {
      break;
    }
  }
  if (metalBridge && !metalBridge.isLost()) {
    await metalBridge.waitQueue();
  }
}

async function restoreMetalHostCheckpointIfPresent() {
  if (
    !wasmExports ||
    !wasmExports.vm_metal_host_checkpoint_len ||
    !wasmExports.vm_metal_host_checkpoint_ptr
  ) {
    return null;
  }
  const cpLen = wasmExports.vm_metal_host_checkpoint_len() >>> 0;
  if (cpLen === 0) {
    return null;
  }
  const cpPtr = wasmExports.vm_metal_host_checkpoint_ptr() >>> 0;
  const cpBytes = new Uint8Array(cpLen);
  if (cpPtr) {
    cpBytes.set(new Uint8Array(wasmMemory.buffer, cpPtr, cpLen));
  }
  if (wasmExports.vm_metal_clear_host_checkpoint) {
    wasmExports.vm_metal_clear_host_checkpoint();
  }
  if (!metalBridge || metalBridge.isLost()) {
    throw new Error("WebGPU is unavailable to restore live GPU checkpoint");
  }
  return await metalBridge.importCheckpoint(cpBytes);
}

async function restoreSnapshotBytesInternal(snapBytes, expectedBootGen = metalBootGen) {
  await secondaryTeardownChain;
  if (expectedBootGen !== metalBootGen || !wasmExports) {
    return null;
  }
  if (
    typeof wasmExports.vm_smp_active_workers === "function" &&
    (wasmExports.vm_smp_active_workers() >>> 0) > 0
  ) {
    throw new Error("Secondary SMP workers failed to exit before snapshot restore");
  }
  if (wasmExports.vm_release_for_restore) {
    wasmExports.vm_release_for_restore();
  }
  let snapPtr = 0;
  try {
    snapPtr = copyIntoWasm(snapBytes);
    const rc = wasmExports.vm_restore_snapshot(snapPtr, snapBytes.byteLength);
    if (rc !== 0) {
      throw new Error(`vm_restore_snapshot failed: ${readLastError()}`);
    }
  } finally {
    if (snapPtr) {
      wasmExports.wasm_dealloc(snapPtr, snapBytes.byteLength);
    }
  }
  if (expectedBootGen !== metalBootGen || !wasmExports) {
    return null;
  }
  metalLastResetGen = wasmExports.vm_metal_reset_gen ? wasmExports.vm_metal_reset_gen() : 0n;
  return await restoreMetalHostCheckpointIfPresent();
}

async function captureSnapshotBytesInternal(compId, myBootGen) {
  drainConsole();
  let pausedSecondaries = false;
  let rc = -1;
  let hasGpu = false;
  let hostCpBytes = null;
  try {
    if (activeVcpus > 1 && wasmExports.vm_smp_pause_secondaries) {
      const expectedSecondaryMask = (((1 << activeVcpus) - 1) & ~1) >>> 0;
      pausedSecondaries = true;
      let settled = wasmExports.vm_smp_pause_secondaries(expectedSecondaryMask, 50_000) !== 0;
      for (let attempt = 0; !settled && attempt < 125; attempt++) {
        await new Promise((r) => setTimeout(r, 2));
        if (!running || myBootGen !== metalBootGen || !wasmExports) {
          throw new Error("VM stopped during snapshot");
        }
        settled = wasmExports.vm_smp_pause_secondaries(expectedSecondaryMask, 10_000) !== 0;
      }
      if (!settled) {
        throw new Error("Timed out pausing secondary vCPUs for snapshot");
      }
      // Flush any console TX written by secondary vCPUs just before entering the pause barrier.
      drainConsole();
    }
    await quiesceMetalForSnapshot(myBootGen);
    if (!running || myBootGen !== metalBootGen || !wasmExports) {
      throw new Error("VM stopped during snapshot");
    }
    if (metalBridge && !metalBridge.isLost() && metalBridge.hasLiveResources()) {
      hostCpBytes = await metalBridge.exportCheckpoint();
    }
    if (!running || myBootGen !== metalBootGen || !wasmExports) {
      throw new Error("VM stopped during snapshot");
    }
    if (
      hostCpBytes &&
      hostCpBytes.byteLength > 0 &&
      wasmExports.vm_metal_set_host_checkpoint
    ) {
      hasGpu = true;
      let cpPtr = 0;
      try {
        cpPtr = copyIntoWasm(hostCpBytes);
        const setRc = wasmExports.vm_metal_set_host_checkpoint(cpPtr, hostCpBytes.byteLength) | 0;
        if (setRc !== 0) {
          throw new Error(`vm_metal_set_host_checkpoint failed: ${readLastError()}`);
        }
      } finally {
        if (cpPtr) {
          wasmExports.wasm_dealloc(cpPtr, hostCpBytes.byteLength);
        }
      }
    }
    rc = wasmExports.vm_save_snapshot(compId >>> 0) | 0;
  } finally {
    if (
      pausedSecondaries &&
      myBootGen === metalBootGen &&
      wasmExports &&
      wasmExports.vm_smp_resume_secondaries
    ) {
      wasmExports.vm_smp_resume_secondaries();
    }
  }
  if (rc === SNAPSHOT_ERR_METAL_BUSY) {
    const err = new Error(readLastError());
    err.code = "metal-busy";
    throw err;
  }
  if (rc !== 0) {
    throw new Error(readLastError());
  }

  let copy = null;
  try {
    const snapLen = wasmExports.vm_snapshot_len() >>> 0;
    if (snapLen === 0) {
      throw new Error("Empty snapshot buffer produced by Wasm");
    }
    copy = new Uint8Array(snapLen);
    if (
      wasmExports.vm_snapshot_chunk_count &&
      wasmExports.vm_snapshot_chunk_ptr &&
      wasmExports.vm_snapshot_chunk_len
    ) {
      const count = wasmExports.vm_snapshot_chunk_count() >>> 0;
      let off = 0;
      for (let i = 0; i < count; i++) {
        const cLen = wasmExports.vm_snapshot_chunk_len(i) >>> 0;
        if (cLen === 0) continue;
        const cPtr = wasmExports.vm_snapshot_chunk_ptr(i) >>> 0;
        if (!cPtr) {
          throw new Error("Null snapshot chunk pointer produced by Wasm");
        }
        copy.set(new Uint8Array(wasmMemory.buffer, cPtr, cLen), off);
        off += cLen;
      }
      if (off !== snapLen) {
        throw new Error(`Snapshot chunk byte mismatch (${off} != ${snapLen})`);
      }
    } else {
      const snapPtr = wasmExports.vm_snapshot_ptr() >>> 0;
      if (!snapPtr) {
        throw new Error("Empty snapshot buffer produced by Wasm");
      }
      copy.set(new Uint8Array(wasmMemory.buffer, snapPtr, snapLen));
    }
  } finally {
    if (wasmExports.vm_snapshot_clear) {
      wasmExports.vm_snapshot_clear();
    }
  }
  return { bytes: copy, hasGpu };
}

async function finishForkWithSnapshot(msg) {
  const prepPromise = pendingForkPrepare;
  pendingForkPrepare = null;
  if (!prepPromise) {
    throw new Error("Fork worker was not prepared");
  }
  const prep = await prepPromise;
  if (!prep || prep.myBootGen !== metalBootGen) return;

  const snapBytes =
    msg.snapshotBytes instanceof Uint8Array ? msg.snapshotBytes : new Uint8Array(msg.snapshotBytes);
  if (!snapBytes || snapBytes.byteLength === 0) {
    throw new Error("Empty snapshot buffer for fork");
  }

  const tRestore0 = performance.now();
  const gpuSummary = await restoreSnapshotBytesInternal(snapBytes, prep.myBootGen);
  if (prep.myBootGen !== metalBootGen) return;
  const hasGpuSurfaces = Boolean(gpuSummary && gpuSummary.surfaces > 0);
  const restoreMs = performance.now() - tRestore0;
  resetJitPoolForNewVm();
  activeVcpus = wasmExports.vm_smp_num_vcpus ? (wasmExports.vm_smp_num_vcpus() >>> 0) || 1 : 1;
  if (activeVcpus > 1) {
    await spawnSecondaryWorkers(activeVcpus, prep.myBootGen);
    if (prep.myBootGen !== metalBootGen) return;
  }
  const st = readStats();

  self.postMessage({
    type: "ready",
    mode: "fork",
    guestName: currentGuestName,
    guestArch: currentGuestArch,
    prompt: currentPrompt,
    restoreMs,
    downloadMs: 0,
    totalMs: restoreMs,
    cached: false,
    hasGpu: Boolean(gpuSummary),
    hasGpuSurfaces,
    gpuRestoreSummary: gpuSummary,
    snapshotBytes: snapBytes.byteLength,
    ramMib: st.ramMib,
    insnCount: st.insnCount,
    wasmMemoryBytes: wasmMemory ? wasmMemory.buffer.byteLength : 0,
    numVcpus: activeVcpus,
    smpMode: Boolean(wasmIsSmp && activeVcpus > 1),
    diskPresentChunks: prep.diskManifest.presentCount || 0,
    diskTotalChunks: prep.diskManifest.totalChunks || 0,
    diskManifest: prep.diskManifest,
    assetsBase: prep.baseUrl.href,
    wispUrl: prep.effectiveWispUrl,
    klMirrorBase: prep.mirrorBaseUrl.href,
    metalInfo: getMetalCapabilitySnapshot(),
  });
  startLoop(prep.effectiveWispUrl, prep.mirrorBaseUrl, !Boolean(gpuSummary));
}

async function bootFromSnapshotBuffer(msg) {
  pendingForkPrepare = null;
  const stopPromise = stopLoop();
  const myBootGen = metalBootGen;
  await stopPromise;
  if (myBootGen !== metalBootGen) return;
  bootMode = "fork";

  const snapBytes =
    msg.snapshotBytes instanceof Uint8Array ? msg.snapshotBytes : new Uint8Array(msg.snapshotBytes);
  if (!snapBytes || snapBytes.byteLength === 0) {
    throw new Error("Empty snapshot buffer for fork");
  }
  if (!msg.diskManifest || typeof msg.diskManifest !== "object") {
    throw new Error("Missing disk manifest for forked VM");
  }

  const baseUrl = assertTrustedAssetsBaseUrl(msg.assetsBase);
  const mirrorBaseUrl = assertTrustedKlMirrorBaseUrl(
    msg.klMirrorBase || `${PROD_KL_MIRROR_ORIGIN}/`,
    self.location,
  );
  const effectiveWispUrl =
    msg.wispUrl && msg.wispUrl !== "off" ? validateWispUrl(msg.wispUrl, true) : null;

  const tTotal0 = performance.now();
  self.postMessage({
    type: "status",
    state: "loading",
    message: "Starting isolated VM 2 worker...",
  });

  requestedVcpus = Math.max(1, Math.min(16, Math.floor(Number(msg.cpus) || 1)));
  const wantSmp = requestedVcpus > 1 && canUseSharedMemory();
  await ensureWasm(msg.wasmUrl, msg.wasmModule, wantSmp, msg.smpWasmUrl, msg.smpWasmModule);
  if (myBootGen !== metalBootGen) return;
  if (wasmExports.vm_configure_cpus) {
    wasmExports.vm_configure_cpus((wasmIsSmp ? requestedVcpus : 1) >>> 0);
  }
  await configureDiskFromManifest(msg.diskManifest, baseUrl);
  if (myBootGen !== metalBootGen) return;
  await initWebGpuMetal();
  if (myBootGen !== metalBootGen) return;
  metalLastResetGen = 0n;

  currentAssetsBase = baseUrl.href;
  currentDiskManifest = msg.diskManifest;
  currentGuestName = msg.guestName || "Darwin 25.5.0";
  currentGuestArch = msg.guestArch || "arm64";
  currentPrompt = msg.prompt || "# ";
  currentEffectiveWispUrl = effectiveWispUrl;
  currentMirrorBaseUrl = mirrorBaseUrl.href;
  const hasMetal3dDemo = Boolean(msg.hasMetal3dDemo);

  self.postMessage({
    type: "status",
    state: "loading",
    message: "Restoring forked Darwin memory...",
  });

  const tRestore0 = performance.now();
  const gpuSummary = await restoreSnapshotBytesInternal(snapBytes, myBootGen);
  if (myBootGen !== metalBootGen) return;
  const hasGpuSurfaces = Boolean(gpuSummary && gpuSummary.surfaces > 0);
  const restoreMs = performance.now() - tRestore0;
  const totalMs = performance.now() - tTotal0;
  resetJitPoolForNewVm();
  activeVcpus = wasmExports.vm_smp_num_vcpus ? (wasmExports.vm_smp_num_vcpus() >>> 0) || 1 : 1;
  if (activeVcpus > 1) {
    await spawnSecondaryWorkers(activeVcpus, myBootGen);
    if (myBootGen !== metalBootGen) return;
  }
  const st = readStats();

  self.postMessage({
    type: "ready",
    mode: "fork",
    guestName: currentGuestName,
    guestArch: currentGuestArch,
    prompt: currentPrompt,
    restoreMs,
    downloadMs: 0,
    totalMs: totalMs,
    cached: false,
    hasGpu: Boolean(gpuSummary),
    hasGpuSurfaces,
    gpuRestoreSummary: gpuSummary,
    snapshotBytes: snapBytes.byteLength,
    ramMib: st.ramMib,
    insnCount: st.insnCount,
    wasmMemoryBytes: wasmMemory ? wasmMemory.buffer.byteLength : 0,
    numVcpus: activeVcpus,
    smpMode: Boolean(wasmIsSmp && activeVcpus > 1),
    diskPresentChunks: msg.diskManifest.presentCount || 0,
    diskTotalChunks: msg.diskManifest.totalChunks || 0,
    diskManifest: msg.diskManifest,
    assetsBase: baseUrl.href,
    wispUrl: effectiveWispUrl,
    klMirrorBase: mirrorBaseUrl.href,
    metalInfo: getMetalCapabilitySnapshot(),
    hasMetal3dDemo,
  });
  startLoop(effectiveWispUrl, mirrorBaseUrl, !Boolean(gpuSummary));
}

async function captureLiveSnapshot(msg) {
  const requestId = msg.requestId;
  const purpose = msg.purpose || "snapshot";
  const compName = msg.compression || "lz4";
  const compId = COMPRESSION_ID[compName];
  if (compId === undefined) {
    self.postMessage({
      type: "snapshot-error",
      requestId,
      purpose,
      code: "error",
      message: `Unsupported snapshot compression '${compName}'`,
    });
    return;
  }
  if (!wasmExports || !wasmExports.vm_save_snapshot || !running) {
    self.postMessage({
      type: "snapshot-error",
      requestId,
      purpose,
      code: "error",
      message: "VM is not running",
    });
    return;
  }
  if (pausedForSnapshot) {
    self.postMessage({
      type: "snapshot-error",
      requestId,
      purpose,
      code: "busy",
      message: "Snapshot capture already in progress",
    });
    return;
  }

  const myBootGen = metalBootGen;
  pausedForSnapshot = true;
  cancelScheduledStep();

  try {
    if (metalPumping) {
      await waitForMetalPumpIdle(METAL_IDLE_WAIT_MS);
    }
    if (!running || myBootGen !== metalBootGen || !wasmExports) {
      self.postMessage({
        type: "snapshot-error",
        requestId,
        purpose,
        code: "error",
        message: "VM stopped during snapshot capture",
      });
      return;
    }

    const t0 = performance.now();
    const { bytes: copy, hasGpu } = await captureSnapshotBytesInternal(compId, myBootGen);
    const captureMs = performance.now() - t0;
    const st = readStats();
    self.postMessage(
      {
        type: "snapshot-captured",
        requestId,
        purpose,
        data: copy,
        captureMs,
        snapshotBytes: copy.byteLength,
        compression: compName,
        ramMib: st.ramMib,
        dirtyBlocks: st.dirtyBlocks,
        hasGpu,
      },
      [copy.buffer],
    );
  } catch (err) {
    self.postMessage({
      type: "snapshot-error",
      requestId,
      purpose,
      code: err?.code || "error",
      message: err instanceof Error ? err.message : String(err),
    });
  } finally {
    if (myBootGen === metalBootGen) {
      pausedForSnapshot = false;
      if (running && !metalPumping) {
        scheduleNextStep(false);
      }
    }
  }
}

async function saveWorkspaceToOpfs(msg) {
  const requestId = msg.requestId;
  if (!wasmExports || !wasmExports.vm_save_snapshot || !running) {
    self.postMessage({
      type: "workspace-error",
      requestId,
      message: "VM is not running",
    });
    return;
  }
  if (!currentWorkspaceTag) {
    self.postMessage({
      type: "workspace-error",
      requestId,
      message: "Workspace storage tag not initialized",
    });
    return;
  }
  if (pausedForSnapshot) {
    self.postMessage({
      type: "workspace-error",
      requestId,
      code: "busy",
      message: "Another snapshot or save operation is already in progress",
    });
    return;
  }

  const myBootGen = metalBootGen;
  pausedForSnapshot = true;
  cancelScheduledStep();

  try {
    if (metalPumping) {
      await waitForMetalPumpIdle(METAL_IDLE_WAIT_MS);
    }
    if (!running || myBootGen !== metalBootGen || !wasmExports) {
      self.postMessage({
        type: "workspace-error",
        requestId,
        code: "error",
        message: "VM stopped during workspace save",
      });
      return;
    }
    const t0 = performance.now();
    const { bytes, hasGpu } = await captureSnapshotBytesInternal(COMPRESSION_ID.lz4, myBootGen);
    const captureMs = performance.now() - t0;
    const st = readStats();
    const saved = await saveOpfsWorkspace({
      profile: currentProfile,
      manifestTag: currentWorkspaceTag,
      snapshotBytes: bytes,
      meta: {
        savedAt: Date.now(),
        dirtyBlocks: st.dirtyBlocks,
        hasGpu,
        prompt: currentPrompt,
        screenText: typeof msg.screenText === "string" ? msg.screenText : "",
        vtSnapshot: msg.vtSnapshot instanceof Uint8Array ? msg.vtSnapshot : null,
      },
    });
    const totalMs = performance.now() - t0;
    self.postMessage({
      type: "workspace-saved",
      requestId,
      ok: Boolean(saved.ok),
      available: Boolean(saved.available),
      captureMs,
      writeMs: saved.writeMs || 0,
      totalMs,
      bytes: saved.bytes || 0,
      dirtyBlocks: st.dirtyBlocks,
      hasGpu,
      savedAt: saved.savedAt || Date.now(),
      fileName: saved.fileName || "",
      profile: currentProfile,
      auto: Boolean(msg.auto),
    });
  } catch (err) {
    self.postMessage({
      type: "workspace-error",
      requestId,
      code: err?.code || "error",
      message: err instanceof Error ? err.message : String(err),
    });
  } finally {
    if (myBootGen === metalBootGen) {
      pausedForSnapshot = false;
      if (running && !metalPumping) {
        scheduleNextStep(false);
      }
    }
  }
}

async function restoreSnapshotInPlace(msg) {
  const requestId = msg.requestId;
  if (!wasmExports || !currentDiskManifest || !currentAssetsBase) {
    self.postMessage({
      type: "restore-error",
      requestId,
      message: "VM is not initialized for in-place restore",
    });
    return;
  }
  const snapBytes =
    msg.snapshotBytes instanceof Uint8Array ? msg.snapshotBytes : new Uint8Array(msg.snapshotBytes);
  if (!snapBytes || snapBytes.byteLength === 0) {
    self.postMessage({
      type: "restore-error",
      requestId,
      message: "Empty snapshot buffer",
    });
    return;
  }

  const stopPromise = stopLoop();
  const myBootGen = metalBootGen;

  try {
    await stopPromise;
    if (myBootGen !== metalBootGen) return;
    if (metalBridge && !metalBridge.isLost()) {
      await metalBridge.waitQueue().catch(() => {});
      metalBridge.reset();
    } else if (metalBridge?.isLost()) {
      await initWebGpuMetal();
    }
    if (myBootGen !== metalBootGen) return;

    const t0 = performance.now();
    const gpuSummary = await restoreSnapshotBytesInternal(snapBytes, myBootGen);
    if (myBootGen !== metalBootGen) return;
    const hasGpuSurfaces = Boolean(gpuSummary && gpuSummary.surfaces > 0);
    if (!hasGpuSurfaces && metalBridge && !metalBridge.isLost()) {
      metalBridge.clearDisplay();
    }
    const restoreMs = performance.now() - t0;
    resetJitPoolForNewVm();
    activeVcpus = wasmExports.vm_smp_num_vcpus ? (wasmExports.vm_smp_num_vcpus() >>> 0) || 1 : 1;
    if (activeVcpus > 1) {
      await spawnSecondaryWorkers(activeVcpus, myBootGen);
      if (myBootGen !== metalBootGen) return;
    }
    const st = readStats();

    self.postMessage({
      type: "restored",
      requestId,
      restoreMs,
      snapshotBytes: snapBytes.byteLength,
      hasGpu: Boolean(gpuSummary),
      hasGpuSurfaces,
      gpuRestoreSummary: gpuSummary,
      ramMib: st.ramMib,
      insnCount: st.insnCount,
      wasmMemoryBytes: wasmMemory ? wasmMemory.buffer.byteLength : 0,
      numVcpus: activeVcpus,
      smpMode: Boolean(wasmIsSmp && activeVcpus > 1),
      fetchedChunks: st.fetchedChunks,
      fetchedBytes: st.fetchedBytes,
      dirtyBlocks: st.dirtyBlocks,
      prompt: currentPrompt,
    });
    startLoop(
      currentEffectiveWispUrl,
      currentMirrorBaseUrl ? new URL(currentMirrorBaseUrl) : null,
      !Boolean(gpuSummary),
    );
  } catch (err) {
    stopLoop();
    self.postMessage({
      type: "restore-error",
      requestId,
      message: err instanceof Error ? err.message : String(err),
    });
  }
}

const COW_PAGE_BYTES = 4096;

async function captureBranchSnapshot(msg) {
  const requestId = msg.requestId;
  const storageKey = typeof msg.storageKey === "string" ? msg.storageKey.trim() : "";
  if (!storageKey) {
    self.postMessage({
      type: "branch-capture-error",
      requestId,
      code: "error",
      message: "Missing branch storage key",
    });
    return;
  }
  if (!wasmExports || !wasmExports.vm_save_snapshot || !running) {
    self.postMessage({
      type: "branch-capture-error",
      requestId,
      code: "error",
      message: "VM is not running",
    });
    return;
  }
  if (pausedForSnapshot) {
    self.postMessage({
      type: "branch-capture-error",
      requestId,
      code: "busy",
      message: "Another snapshot operation is already in progress",
    });
    return;
  }

  const compName = msg.compression || "lz4";
  const compId = COMPRESSION_ID[compName];
  if (compId === undefined) {
    self.postMessage({
      type: "branch-capture-error",
      requestId,
      code: "error",
      message: `Unsupported snapshot compression '${compName}'`,
    });
    return;
  }

  const myBootGen = metalBootGen;
  pausedForSnapshot = true;
  cancelScheduledStep();

  try {
    if (metalPumping) {
      await waitForMetalPumpIdle(METAL_IDLE_WAIT_MS);
    }
    if (!running || myBootGen !== metalBootGen || !wasmExports) {
      self.postMessage({
        type: "branch-capture-error",
        requestId,
        code: "error",
        message: "VM stopped during branch capture",
      });
      return;
    }

    const t0 = performance.now();
    const { bytes, hasGpu } = await captureSnapshotBytesInternal(compId, myBootGen);
    const captureMs = performance.now() - t0;
    const st = readStats();
    const cowDeltaBytes = Math.max(0, Number(st.dirtyBlocks || 0)) * COW_PAGE_BYTES;
    const hasGpuSurfaces = Boolean(
      metalBridge && !metalBridge.isLost() && metalBridge.graphics && metalBridge.graphics.surfaces.size > 0,
    );
    const wasmMemoryBytes = wasmMemory ? wasmMemory.buffer.byteLength : 0;

    let saved = { ok: false, available: false, writeMs: 0, bytes: 0, fileName: "" };
    if (currentWorkspaceTag) {
      try {
        saved = await saveOpfsBranchSnapshot({
          profile: currentProfile,
          manifestTag: currentWorkspaceTag,
          storageKey,
          snapshotBytes: bytes,
        });
      } catch {
        // Degrade cleanly to in-memory buffer fallback if OPFS write fails.
        saved = { ok: false, available: false, writeMs: 0, bytes: 0, fileName: "" };
      }
    }

    const totalMs = performance.now() - t0;
    if (saved.ok && saved.available) {
      self.postMessage({
        type: "branch-captured",
        requestId,
        storageKey,
        persisted: "opfs",
        captureMs,
        writeMs: saved.writeMs || 0,
        totalMs,
        snapshotBytes: bytes.byteLength,
        opfsBytes: saved.bytes || bytes.byteLength,
        dirtyBlocks: st.dirtyBlocks,
        cowDeltaBytes,
        ramMib: st.ramMib,
        insnCount: st.insnCount,
        wasmMemoryBytes,
        hasGpu,
        hasGpuSurfaces,
        fileName: saved.fileName || "",
      });
    } else {
      const safeBytes = toUnsharedBytes(bytes);
      self.postMessage(
        {
          type: "branch-captured",
          requestId,
          storageKey,
          persisted: "ram",
          data: safeBytes,
          captureMs,
          writeMs: 0,
          totalMs,
          snapshotBytes: safeBytes.byteLength,
          opfsBytes: 0,
          dirtyBlocks: st.dirtyBlocks,
          cowDeltaBytes,
          ramMib: st.ramMib,
          insnCount: st.insnCount,
          wasmMemoryBytes,
          hasGpu,
          hasGpuSurfaces,
          fileName: "",
        },
        [safeBytes.buffer],
      );
    }
  } catch (err) {
    self.postMessage({
      type: "branch-capture-error",
      requestId,
      code: err?.code || "error",
      message: err instanceof Error ? err.message : String(err),
    });
  } finally {
    if (myBootGen === metalBootGen) {
      pausedForSnapshot = false;
      if (running && !metalPumping) {
        scheduleNextStep(false);
      }
    }
  }
}

async function restoreBranchSnapshot(msg) {
  const requestId = msg.requestId;
  const storageKey = typeof msg.storageKey === "string" ? msg.storageKey.trim() : "";
  if (!wasmExports || !currentDiskManifest || !currentAssetsBase) {
    self.postMessage({
      type: "branch-restore-error",
      requestId,
      vmStopped: !running,
      message: "VM is not initialized for branch restore",
    });
    return;
  }
  if (pausedForSnapshot) {
    self.postMessage({
      type: "branch-restore-error",
      requestId,
      code: "busy",
      vmStopped: !running,
      message: "Another snapshot operation is already in progress",
    });
    return;
  }

  const preStopGen = metalBootGen;
  pausedForSnapshot = true;
  cancelScheduledStep();
  let stoppedLiveVm = false;
  let restartedLiveVm = false;

  try {
    const tTotal0 = performance.now();
    let snapBytes = null;
    let readMs = 0;

    if (metalPumping) {
      await waitForMetalPumpIdle(METAL_IDLE_WAIT_MS);
    }
    if (preStopGen !== metalBootGen) {
      self.postMessage({
        type: "branch-restore-error",
        requestId,
        vmStopped: !running,
        message: "VM state changed before branch restore began",
      });
      return;
    }

    if (msg.snapshotBytes) {
      snapBytes =
        msg.snapshotBytes instanceof Uint8Array
          ? msg.snapshotBytes
          : new Uint8Array(msg.snapshotBytes);
    } else if (storageKey && currentWorkspaceTag) {
      const loaded = await loadOpfsBranchSnapshot({
        profile: currentProfile,
        manifestTag: currentWorkspaceTag,
        storageKey,
      });
      readMs = loaded.readMs || 0;
      if (!loaded.found || !loaded.bytes) {
        throw new Error(
          loaded.corrupted
            ? `Branch snapshot corrupted: ${loaded.reason || "invalid header"}`
            : "Branch snapshot is missing from OPFS storage",
        );
      }
      snapBytes = loaded.bytes;
    }

    if (preStopGen !== metalBootGen) {
      self.postMessage({
        type: "branch-restore-error",
        requestId,
        vmStopped: !running,
        message: "VM state changed before branch restore began",
      });
      return;
    }
    if (!snapBytes || snapBytes.byteLength === 0) {
      throw new Error("Empty branch snapshot buffer");
    }

    const stopPromise = stopLoop();
    stoppedLiveVm = true;
    const myBootGen = metalBootGen;
    await stopPromise;
    if (myBootGen !== metalBootGen) {
      self.postMessage({
        type: "branch-restore-error",
        requestId,
        vmStopped: true,
        message: "VM state changed during branch restore",
      });
      return;
    }

    if (metalBridge && !metalBridge.isLost()) {
      await metalBridge.waitQueue().catch(() => {});
      metalBridge.reset();
    } else if (metalBridge?.isLost()) {
      await initWebGpuMetal();
    }
    if (myBootGen !== metalBootGen) {
      self.postMessage({
        type: "branch-restore-error",
        requestId,
        vmStopped: true,
        message: "VM state changed during branch restore",
      });
      return;
    }

    const tRestore0 = performance.now();
    const gpuSummary = await restoreSnapshotBytesInternal(snapBytes, myBootGen);
    if (myBootGen !== metalBootGen) {
      self.postMessage({
        type: "branch-restore-error",
        requestId,
        vmStopped: true,
        message: "VM state changed during branch restore",
      });
      return;
    }
    const hasGpuSurfaces = Boolean(gpuSummary && gpuSummary.surfaces > 0);
    if (!hasGpuSurfaces && metalBridge && !metalBridge.isLost()) {
      metalBridge.clearDisplay();
    }
    const restoreMs = performance.now() - tRestore0;
    const totalMs = performance.now() - tTotal0;
    resetJitPoolForNewVm();
    activeVcpus = wasmExports.vm_smp_num_vcpus ? (wasmExports.vm_smp_num_vcpus() >>> 0) || 1 : 1;
    if (activeVcpus > 1) {
      await spawnSecondaryWorkers(activeVcpus, myBootGen);
      if (myBootGen !== metalBootGen) {
        self.postMessage({
          type: "branch-restore-error",
          requestId,
          vmStopped: true,
          message: "VM state changed during branch restore",
        });
        return;
      }
    }
    const st = readStats();
    const cowDeltaBytes = Math.max(0, Number(st.dirtyBlocks || 0)) * COW_PAGE_BYTES;

    self.postMessage({
      type: "branch-restored",
      requestId,
      storageKey,
      readMs,
      restoreMs,
      totalMs,
      snapshotBytes: snapBytes.byteLength,
      hasGpu: Boolean(gpuSummary),
      hasGpuSurfaces,
      gpuRestoreSummary: gpuSummary,
      ramMib: st.ramMib,
      insnCount: st.insnCount,
      wasmMemoryBytes: wasmMemory ? wasmMemory.buffer.byteLength : 0,
      numVcpus: activeVcpus,
      smpMode: Boolean(wasmIsSmp && activeVcpus > 1),
      fetchedChunks: st.fetchedChunks,
      fetchedBytes: st.fetchedBytes,
      dirtyBlocks: st.dirtyBlocks,
      cowDeltaBytes,
      prompt: currentPrompt,
    });
    startLoop(
      currentEffectiveWispUrl,
      currentMirrorBaseUrl ? new URL(currentMirrorBaseUrl) : null,
      !Boolean(gpuSummary),
    );
    restartedLiveVm = true;
  } catch (err) {
    if (stoppedLiveVm) {
      stopLoop();
    }
    self.postMessage({
      type: "branch-restore-error",
      requestId,
      vmStopped: stoppedLiveVm || !running,
      message: err instanceof Error ? err.message : String(err),
    });
  } finally {
    if (!stoppedLiveVm && preStopGen === metalBootGen) {
      pausedForSnapshot = false;
      if (!restartedLiveVm && running && !metalPumping) {
        scheduleNextStep(false);
      }
    }
  }
}

async function deleteBranchSnapshots(msg) {
  const keys = Array.isArray(msg.storageKeys) ? msg.storageKeys : [];
  let removed = 0;
  if (currentWorkspaceTag) {
    for (const rawKey of keys) {
      if (typeof rawKey !== "string" || !rawKey) continue;
      const res = await deleteOpfsBranchSnapshot({
        profile: currentProfile,
        manifestTag: currentWorkspaceTag,
        storageKey: rawKey,
      });
      removed += res.removed || 0;
    }
  }
  self.postMessage({
    type: "branch-deleted",
    requestId: msg.requestId,
    ok: true,
    removed,
  });
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg || typeof msg.type !== "string") return;

  if (msg.type === "visibility") {
    setPageVisibility(Boolean(msg.hidden));
    return;
  }

  if (msg.type === "attach-canvas") {
    pendingOffscreenCanvas = msg.canvas || null;
    if (msg.inputSab instanceof SharedArrayBuffer) {
      metalInputReader = new MetalInputRingReader(msg.inputSab);
      syncMetalInputCapsToWasm();
    }
    if (typeof msg.width === "number" && msg.width > 0) {
      pendingCanvasWidth = Math.round(msg.width);
    }
    if (typeof msg.height === "number" && msg.height > 0) {
      pendingCanvasHeight = Math.round(msg.height);
    }
    if (typeof msg.scaleMilli === "number" && msg.scaleMilli > 0) {
      pendingCanvasScaleMilli = Math.round(msg.scaleMilli);
    }
    attachPendingCanvasToBridge();
    syncMetalDisplayFeature();
    return;
  }

  if (msg.type === "gpu-input-batch") {
    if (
      !running ||
      activeMetalSurfaces.size === 0 ||
      (msg.vmGen | 0) !== (metalBootGen | 0) ||
      (msg.surfaceGen | 0) !== (metalSurfaceGen | 0) ||
      !msg.bytes
    ) {
      return;
    }
    const bytes = msg.bytes instanceof Uint8Array ? msg.bytes : new Uint8Array(msg.bytes);
    pushInputBytesToWasm(bytes);
    return;
  }

  if (msg.type === "resize-canvas") {
    const w = typeof msg.width === "number" && msg.width > 0 ? Math.round(msg.width) : 0;
    const h = typeof msg.height === "number" && msg.height > 0 ? Math.round(msg.height) : 0;
    const sm =
      typeof msg.scaleMilli === "number" && msg.scaleMilli > 0
        ? Math.round(msg.scaleMilli)
        : pendingCanvasScaleMilli;
    if (w > 0 && h > 0) {
      pendingCanvasWidth = w;
      pendingCanvasHeight = h;
      pendingCanvasScaleMilli = sm;
      metalBridge?.updateDisplayGeometry?.(w, h, sm);
    }
    return;
  }

  if (msg.type === "present-texture") {
    if (metalBridge && msg.handle !== undefined) {
      try {
        metalBridge.presentTexture(BigInt(msg.handle), msg.width || 0, msg.height || 0);
      } catch {
        // Ignore presentation errors on stale texture handles.
      }
    }
    return;
  }

  if (msg.type === "input") {
    if (!running || !wasmExports || !msg.data) return;
    const bytes = msg.data instanceof Uint8Array ? msg.data : new Uint8Array(msg.data);
    pushConsoleInputBytes(bytes);
    return;
  }

  if (msg.type === "jit-self-test") {
    await runJitTableSelfTest(msg.requestId);
    return;
  }

  if (msg.type === "capture-snapshot") {
    await captureLiveSnapshot(msg);
    return;
  }

  if (msg.type === "save-workspace") {
    await saveWorkspaceToOpfs(msg);
    return;
  }

  if (msg.type === "clear-workspace") {
    const res = await clearOpfsWorkspace({ profile: msg.profile || currentProfile });
    await clearOpfsBranches({ profile: msg.profile || currentProfile });
    self.postMessage({
      type: "workspace-cleared",
      requestId: msg.requestId,
      ...res,
    });
    return;
  }

  if (msg.type === "branch-capture") {
    await captureBranchSnapshot(msg);
    return;
  }

  if (msg.type === "branch-restore") {
    await restoreBranchSnapshot(msg);
    return;
  }

  if (msg.type === "branch-delete") {
    await deleteBranchSnapshots(msg);
    return;
  }

  if (msg.type === "branch-clear") {
    const res = await clearOpfsBranches({
      profile: msg.profile || currentProfile,
      sessionPrefix: typeof msg.sessionPrefix === "string" ? msg.sessionPrefix : "",
    });
    self.postMessage({
      type: "branch-cleared",
      requestId: msg.requestId,
      ...res,
    });
    return;
  }

  if (msg.type === "restore-snapshot") {
    await restoreSnapshotInPlace(msg);
    return;
  }

  if (msg.type === "prepare-fork") {
    const prep = prepareForkWorker(msg);
    // Prevent unhandled rejection if the worker is terminated before finish-fork arrives.
    prep.catch(() => {});
    pendingForkPrepare = prep;
    return;
  }

  if (msg.type === "finish-fork") {
    try {
      await finishForkWithSnapshot(msg);
    } catch (err) {
      stopLoop();
      self.postMessage({
        type: "error",
        message: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === "boot-snapshot") {
    try {
      await bootFromSnapshotBuffer(msg);
    } catch (err) {
      stopLoop();
      self.postMessage({
        type: "error",
        message: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === "boot-instant" || msg.type === "boot-cold") {
    const mode = msg.type === "boot-instant" ? "instant" : "cold";
    try {
      await bootVm(
        mode,
        msg.assetsBase,
        msg.wasmUrl,
        msg.wispUrl,
        msg.klMirrorBase,
        msg.wasmModule,
        msg.cpus,
        msg.smpWasmUrl,
        msg.smpWasmModule,
        msg.cpuSelection,
        msg.profile,
        Boolean(msg.resetWorkspace),
        typeof msg.branchSessionId === "string" ? msg.branchSessionId : "",
        msg.ramMib,
        Boolean(msg.enableJit),
        msg.kiritoFeatures || null,
        Boolean(msg.forceSwBc),
      );
    } catch (err) {
      stopLoop();
      self.postMessage({
        type: "error",
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }
};
