/* Shared constants, mutable worker state, and utility helpers for vm-worker. */

import { KMTL_INPUT_EVENT_BYTES } from "../metal-input-ring.js";
import { toUnsharedBytes } from "../mips-hud.js";
import { OpfsBootCache } from "../opfs-boot-cache.js";
import { OpfsRamCasPool } from "../opfs-ram-pool.js";
import { DEFAULT_CODEC_WORKERS, Lz4CodecPool } from "../snapshot/lz4-pool.js";
import { ResumeDoorbellHost } from "../snapshot/resume-doorbell.js";
import { probeRuntimeWasmFeatures, resolveKiritoFeatureMask } from "../wasm-features.js";
import { toPtr } from "../wasm64-abi.js";

export const HOST_METAL_OP = Object.freeze({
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

export const HOST_HDR_LEN = 24;

export const REQ_LEN_HDR = HOST_HDR_LEN + 4;

export const REQ_BUF_LEN = HOST_HDR_LEN + 24;

export const REQ_FN_LEN = HOST_HDR_LEN + 16;

export const REQ_FN_CONST_LEN = 12;

export const REQ_PSO_LEN = HOST_HDR_LEN + 12;

export const REQ_COMMIT_LEN = HOST_HDR_LEN + 12;

export const REQ_TEX_DESC_LEN = 80;

export const REQ_TEX_READ_LEN = 64;

export const REQ_SAMPLER_LEN = 64;

export const REQ_DS_DESC_LEN = 64;

export const REQ_SURF_DESC_LEN = 32;

export const REQ_ACQUIRE_LEN = 24;

export const REQ_PRESENT_LEN = 40;

export const WASM_OP = Object.freeze({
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

export const COMPRESSION_ID = {
  raw: 0,
  lz4: 1,
  deflate: 2,
  zstd: 3,
  "lz4-chunked": 4,
};

export const EXIT_WFI_IDLE = 1;

export const SNAPSHOT_ERR_METAL_BUSY = -2;

export const METAL_IDLE_WAIT_MS = 1_500;

export const METAL_HOT_POLL_MS = 100;

export const IDLE_MAX_MS = 100;

export const IDLE_FALLBACK_MS = 25;

export const HIDDEN_IDLE_MIN_MS = 350;

export const HIDDEN_IDLE_MAX_MS = 450;

export const BATCH_INSNS_INITIAL = 50_000;

export const BATCH_INSNS_MIN = 25_000;

export const BATCH_INSNS_MAX = 32_000_000;

export const TARGET_BATCH_MS = 4.0;

export const INTERACTIVE_BURST_BATCHES = 8;

export const JIT_TABLE_GROW_PRIMARY = 131_072;

export const JIT_TABLE_GROW_SECONDARY = 65_536;

export const JIT_TABLE_GROW_FALLBACK = 16_384;

export const JIT_DEFAULT_HOT_THRESHOLD = 256;

export const IDLE_JIT_QUIET_MS = 2_000;

export const JIT_RESUME_INSNS = 2_000_000;

export const SMP_IDLE_MIPS = 2.5;

export const SMP_RESUME_MIPS = 8.0;

export const JIT_MAX_ENTRIES_PER_PAGE = 512;

export const JIT_MAX_INFLIGHT_COMPILES = 16;

export const JIT_MAX_COMPILES_PER_SLICE = 8;

/** Compile requests drained from the guest queue per poll. */
export const JIT_MAX_REQUESTS_PER_POLL = 32;

/** Hot entry offsets of one page compiled into a single module. */
export const JIT_BATCH_MAX_ENTRIES = 8;

/** V8 aborts the renderer at 4,095 MiB of committed wasm code; evict well before that. */
export const JIT_CODE_HIGH_BYTES = 2304 * 1024 * 1024;

export const JIT_CODE_LOW_BYTES = 1920 * 1024 * 1024;

export const JIT_CODE_HARD_BYTES = 2816 * 1024 * 1024;

export const JIT_EVICT_MAX_PER_POLL = 128;

export const JIT_EVICT_MAX_PENDING_SLOTS = 2048;

export const JIT_EVICTED_PAS_MAX = 32_768;

/** Estimated native code committed per module: fixed cost plus a multiple of its wasm size. */
export const JIT_MODULE_BASE_CODE_BYTES = 24_576;

export const JIT_MODULE_WASM_CODE_MULT = 2.65;

export const OPFS_DISK_CACHE_MAGIC = 0x4b444331;

export const OPFS_DISK_CACHE_VERSION = 1;

export const OPFS_DISK_CACHE_HEADER_BYTES = 32;

export const OPFS_DISK_CACHE_ENTRY_BYTES = 16;

export const OPFS_DISK_CACHE_MAX_CHUNKS = 65_536;

export const STATS_INTERVAL_MS = 250;

export const IDLE_STATS_MS = 1_000;

export const MAX_TOTAL_CHUNKS = 16_777_216;

export const WISP_BACKOFF_INITIAL_MS = 500;

export const WISP_BACKOFF_MAX_MS = 15_000;

export const MAX_PENDING_REMOTE_FRAMES = 64;

export const MAX_PENDING_REMOTE_BYTES = 131_072;

export const REMOTE_CONNECT_WAIT_MS = 5_000;

export const CHUNK_TEMPLATE_RE = /^[a-zA-Z0-9._/-]*\{idx\}[a-zA-Z0-9._/-]*$/;

export const textDecoder = new TextDecoder();

export const textEncoder = new TextEncoder();

export const SMP_STATS_U64_COUNT = 36;

export const SMP_WORKER_STACK_BYTES = 512 * 1024;

export const SMP_MEMORY_TIERS_DESKTOP = [65536, 32768, 16384];

export const SMP64_MEMORY_TIERS_DESKTOP = [262144, 196608, 131072, 98304, 65536];

export const SMP_MEMORY_TIERS_MOBILE = [16384];

export const RAM_CHUNK_TEMPLATE_RE = /^[a-zA-Z0-9._/-]*\{hash\}[a-zA-Z0-9._/-]*$/;

export const MAX_RAW_SNAPSHOT_CACHE_BYTES_64 = 1536 * 1024 * 1024;

export const MAX_RAW_SNAPSHOT_CACHE_BYTES_32 = 512 * 1024 * 1024;

export const PROD_ASSETS_ORIGIN = "https://assets.play.kido.sh";

export const CRC32_TABLE = (() => {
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

export const COW_PAGE_BYTES = 4096;

const initialWasmRuntimeFeatures = probeRuntimeWasmFeatures();

export const st = {
  activeSmpMaxMemoryPages: 16384,
  ramBaseUrl: null,
  ramChunkTemplate: "ram-chunks/{hash}.bin",
  ramCasPool: new OpfsRamCasPool(),
  opfsBootCache: new OpfsBootCache(),
  opfsSyncDisk: null,
  opfsDiskWorker: null,
  opfsDiskSab: null,
  opfsExtraDisks: new Map(),
  opfsExtraDiskWorkers: [],
  opfsExtraDiskSabs: [],
  ramCasHashByChunk: new Map(),
  ramCasPairsForWorkers: [],
  ramPrefetchGeneration: 0,
  wasmModule: null,
  rawWasmExports: null,
  wasmExports: null,
  wasmMemory: null,
  wasmTable: null,
  wasmIsSmp: false,
  wasmIs64: false,
  statsPtr: 0,
  smpStatsPtr: 0,
  jitStatsPtr: 0,
  ramfbInfoPtr: 0,
  ramfbPresenter: null,
  uefiMode: false,
  jitPollPtr: 0,
  jitInvPtr: 0,
  jitEntriesPtr: 0,
  jitSnapshotPtr: 0,
  jitTableBase: 0,
  jitTableCapacity: 0,
  jitNextAllocSlot: 0,
  jitImmediateFreeSlots: [],
  jitFreeSlots: [],
  jitFreeSlotsHead: 0,
  jitCompiledPages: new Map(),
  jitInFlightPages: new Map(),
  jitInFlightPas: new Map(),
  jitInFlightOffsets: new Map(),
  jitDeferredOffsets: new Map(),
  jitNextJobId: 1,
  jitEnvImports: null,
  jitCompileGen: 0,
  kiritoCompilerWasmUrl: null,
  jitOffVcpuActive: false,
  jitCompileCount: 0,
  jitVcpu0CompileMs: 0,
  jitVcpu0InstallMs: 0,
  jitWorkerCompileMs: 0,
  jitStaleDropped: 0,
  jitHotPagesObserved: 0,
  jitCompileErrors: 0,
  jitLiveModules: 0,
  jitCodeBytes: 0,
  jitReservedBytes: 0,
  jitReservations: new Map(),
  jitQuarantinedBytes: 0,
  jitEvicting: false,
  jitEvictions: 0,
  jitRecompiles: 0,
  jitEvictedPas: new Set(),
  jitEnabledByConfig: false,
  requestedVcpus: 1,
  activeVcpus: 1,
  secondaryWorkers: [],
  secondaryTeardownChain: Promise.resolve(),
  resumeDoorbell: null,
  lastResumeDoorbellWakeMs: 0,
  snapshotCodecPool: null,
  snapshotCodecWasmUrl: null,
  lastSnapshotTelemetry: null,
  prevPerCpuInsns: new BigUint64Array(16),
  prevSmpStatsTimeMs: 0,
  lastPerCpuMips: [0],
  lastPerCpuStates: [0],
  smpSharedOriginMs: typeof performance.timeOrigin === "number" ? performance.timeOrigin : 0,
  diskBaseUrl: null,
  chunkPathTemplate: "chunks/{idx}.bin",
  opfsDiskCache: null,
  opfsDiskHits: 0,
  opfsDiskMisses: 0,
  opfsHitTotalMs: 0,
  xhrMissTotalMs: 0,
  running: false,
  pausedForSnapshot: false,
  snapshotOpInFlight: false,
  snapshotOpSeq: 0,
  snapshotOpOwner: 0,
  pageHidden: false,
  pendingVisibilitySync: false,
  idleSinceMs: 0,
  idleBurstInsns: 0,
  lastRawTotalMips: 0,
  hasSampledStats: false,
  jitCompilePaused: false,
  stepTimer: null,
  stepPendingKind: 0,
  stepGen: 0,
  waitAsyncActive: false,
  cachedFutexBuf: null,
  cachedFutexI32: null,
  _statsScratchBuf: null,
  _statsView: null,
  _jitStatsView: null,
  _jitInvView: null,
  _jitPollDv: null,
  statsTimer: null,
  lastStatsEmitMs: 0,
  lastNetPollMs: 0,
  lastIdleStatsSig: "",
  bootMode: "instant",
  activeInsnsDelta: 0,
  activeTimeMs: 0,
  lastMips: 0,
  lastIdle: false,
  lastIdleDelayMs: 16,
  lastMetalRpcMs: 0,
  metalRpcCount: 0,
  metalErrorCount: 0,
  lastMetalError: "",
  currentBatchInsns: BATCH_INSNS_INITIAL,
  interactiveBurstRemaining: 0,
  lastFetchedChunksCount: 0,
  currentAssetsBase: null,
  currentDiskManifest: null,
  currentGuestName: "Darwin 25.5.0",
  currentGuestArch: "arm64",
  currentPrompt: "# ",
  currentEffectiveWispUrl: null,
  currentMirrorBaseUrl: null,
  currentProfile: "minimal",
  currentWorkspaceTag: "",
  wispUrl: null,
  wispSocket: null,
  wispReconnectTimer: null,
  wispBackoffMs: WISP_BACKOFF_INITIAL_MS,
  wispGen: 0,
  remoteWispHandshakeDone: false,
  remoteWispStreams: new Set(),
  pendingRemoteFrames: [],
  pendingRemoteBytes: 0,
  pendingRemoteTimer: null,
  klMirrorHandler: null,
  metalBridge: null,
  metalPumping: false,
  metalIdleWaiters: [],
  metalLastResetGen: 0n,
  metalBootGen: 0,
  wasmRuntimeFeatures: initialWasmRuntimeFeatures,
  kiritoFeatureOverrides: null,
  forceSwBcByConfig: false,
  activeKiritoFeatureMask: resolveKiritoFeatureMask(initialWasmRuntimeFeatures, null),
  jspiEnabled: false,
  wasmStepBatchWithTimeAsync: null,
  wasmStepBatchAsync: null,
  stepInFlight: false,
  stepIdleWaiters: [],
  jspiDiskMisses: 0,
  jspiRamMisses: 0,
  pendingConsoleInputChunks: [],
  pendingWispIngressFrames: [],
  pendingGpuInputChunks: [],
  pendingVirtioInputEvents: [],
  metalSurfaceGen: 0,
  activeMetalSurfaces: new Set(),
  metalInputReader: null,
  metalInputDrainBuf: new Uint8Array(64 * KMTL_INPUT_EVENT_BYTES),
  pendingForkPrepare: null,
  pendingOffscreenCanvas: null,
  pendingCanvasWidth: 0,
  pendingCanvasHeight: 0,
  pendingCanvasScaleMilli: 1000,
  pendingColdAutoCommand: null,
  coldAutoCommandDecoder: null,
  pendingMetalCreatePromise: null,
  lastLoggedUndefCount: 0,
  lastLoggedUnknownSysregCount: 0,
};

export function readCpuDiagnostics(fromUndef = 0, fromSysreg = 0) {
  const undefs = [];
  const unknownSysregs = [];
  let undefCount = 0;
  let unknownSysregCount = 0;
  if (st.wasmExports?.vm_diag_undef_count) {
    undefCount = st.wasmExports.vm_diag_undef_count() >>> 0;
    for (let i = fromUndef; i < undefCount; i++) {
      const pc = BigInt.asUintN(64, BigInt(st.wasmExports.vm_diag_undef_pc(i)));
      const insn = st.wasmExports.vm_diag_undef_insn(i) >>> 0;
      undefs.push({
        index: i,
        pc: `0x${pc.toString(16)}`,
        insn: `0x${insn.toString(16).padStart(8, "0")}`,
      });
    }
  }
  if (st.wasmExports?.vm_diag_unknown_sysreg_count) {
    unknownSysregCount = st.wasmExports.vm_diag_unknown_sysreg_count() >>> 0;
    for (let i = fromSysreg; i < unknownSysregCount; i++) {
      const encoded = st.wasmExports.vm_diag_unknown_sysreg_key(i) >>> 0;
      const pc = BigInt.asUintN(64, BigInt(st.wasmExports.vm_diag_unknown_sysreg_pc(i)));
      unknownSysregs.push({
        index: i,
        key: `0x${(encoded & 0x7fffffff).toString(16)}`,
        isWrite: (encoded & 0x80000000) !== 0,
        pc: `0x${pc.toString(16)}`,
      });
    }
  }
  return { undefCount, undefs, unknownSysregCount, unknownSysregs };
}

export function isConstrainedMobileUa() {
  const ua = typeof self !== "undefined" ? String(self.navigator?.userAgent || "") : "";
  return /iPhone|iPad|iPod/i.test(ua);
}

export function isMobileUa() {
  const ua = typeof self !== "undefined" ? String(self.navigator?.userAgent || "") : "";
  return /iPhone|iPad|iPod|Android/i.test(ua);
}

export function maxRawSnapshotCacheBytes() {
  return st.wasmIs64 ? MAX_RAW_SNAPSHOT_CACHE_BYTES_64 : MAX_RAW_SNAPSHOT_CACHE_BYTES_32;
}

export function canUseRawSnapshotCache(byteLength = 0) {
  if (isMobileUa()) return false;
  // Raw-sparse transcoding holds compressed + uncompressed snapshot chunks inside Wasm
  // alongside live guest RAM, which exceeds the 1 GiB (16384-page) mobile/low-RAM cap.
  if (st.wasmIsSmp && st.activeSmpMaxMemoryPages <= 16384) return false;
  if (byteLength > maxRawSnapshotCacheBytes()) return false;
  return true;
}

export function maxGuestRamMibForLinearPages(pages, isSmp, isWasm64 = false) {
  if (isConstrainedMobileUa()) return 512;
  if (isWasm64) {
    const linearMib = Math.floor((pages * 64) / 1024);
    const hardCap = st.wasmExports?.vm_max_ram_mib ? (st.wasmExports.vm_max_ram_mib() >>> 0) : 12288;
    if (linearMib >= 14336) return Math.min(hardCap, 12288);
    if (linearMib >= 10240) return Math.min(hardCap, 8192);
    if (linearMib >= 8192) return Math.min(hardCap, 6144);
    if (linearMib >= 6144) return Math.min(hardCap, 4096);
    if (linearMib >= 4096) return 2046;
    return 1024;
  }
  if (!isSmp) return 2046;
  if (pages >= 49152) return 2046;
  if (pages >= 32768) return 1024;
  return 512;
}

export function assertSameOriginHttpUrl(rawUrl, requireDir) {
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

export function assertTrustedAssetsBaseUrl(rawUrl) {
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

export function safeJoinUrl(baseUrl, relPath) {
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

export function readLastError() {
  if (!st.wasmExports || !st.wasmMemory) return "unknown wasm error";
  const ptr = toPtr(st.wasmExports.vm_last_error_ptr());
  const len = toPtr(st.wasmExports.vm_last_error_len());
  if (!ptr || !len) return "unknown wasm error";
  const slice = new Uint8Array(st.wasmMemory.buffer, ptr, len);
  return textDecoder.decode(toUnsharedBytes(slice));
}

export function copyIntoWasm(bytes) {
  const ptr = toPtr(st.wasmExports.wasm_alloc(bytes.byteLength));
  if (!ptr) {
    throw new Error(`wasm_alloc failed for ${bytes.byteLength} bytes`);
  }
  new Uint8Array(st.wasmMemory.buffer, ptr, bytes.byteLength).set(bytes);
  return ptr;
}

export function readStats() {
  st.wasmExports.vm_stats(st.statsPtr);
  const buf = st.wasmMemory.buffer;
  if (st._statsScratchBuf !== buf) {
    st._statsScratchBuf = buf;
    st._statsView = null;
    st._jitStatsView = null;
  }
  if (!st._statsView || st._statsView.byteOffset !== st.statsPtr) {
    st._statsView = new BigUint64Array(buf, st.statsPtr, 8);
  }
  const view = st._statsView;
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

export function readJitStats() {
  if (!st.wasmExports || !st.wasmMemory || !st.wasmExports.vm_jit_stats || !st.jitStatsPtr) {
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
  st.wasmExports.vm_jit_stats(st.jitStatsPtr);
  const buf = st.wasmMemory.buffer;
  if (st._statsScratchBuf !== buf) {
    st._statsScratchBuf = buf;
    st._statsView = null;
    st._jitStatsView = null;
  }
  if (!st._jitStatsView || st._jitStatsView.byteOffset !== st.jitStatsPtr) {
    st._jitStatsView = new BigUint64Array(buf, st.jitStatsPtr, 8);
  }
  const view = st._jitStatsView;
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

export function crc32Bytes(u8) {
  let c = 0xffffffff;
  for (let i = 0; i < u8.byteLength; i++) {
    c = CRC32_TABLE[(c ^ u8[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

export function hashTagHex(input) {
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < input.length; i++) {
    const ch = input.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (ch + i), 0x85ebca6b) >>> 0;
  }
  return `${h1.toString(16).padStart(8, "0")}${h2.toString(16).padStart(8, "0")}`;
}

export function sanitizeCacheTag(str) {
  return String(str).replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 64);
}

export function hostNowMs() {
  const now = performance.now();
  return now > 0 ? now : 0;
}

export function resolveLz4SimdWasmUrl() {
  if (st.snapshotCodecWasmUrl) return st.snapshotCodecWasmUrl;
  try {
    return new URL("./kido_lz4_simd.wasm", self.location.href).href;
  } catch {
    return "/kido_lz4_simd.wasm";
  }
}

export function getOrCreateSnapshotCodecPool() {
  if (!st.snapshotCodecPool || st.snapshotCodecPool.disposed) {
    st.snapshotCodecPool = new Lz4CodecPool({
      workerCount: DEFAULT_CODEC_WORKERS,
      wasmUrl: resolveLz4SimdWasmUrl(),
    });
  }
  return st.snapshotCodecPool;
}

export function disposeSnapshotCodecPool() {
  if (st.snapshotCodecPool) {
    st.snapshotCodecPool.dispose();
    st.snapshotCodecPool = null;
  }
}

export function getOrCreateResumeDoorbell() {
  if (!st.resumeDoorbell) {
    const db = new ResumeDoorbellHost();
    if (db.isAvailable()) {
      st.resumeDoorbell = db;
    }
  }
  return st.resumeDoorbell;
}
