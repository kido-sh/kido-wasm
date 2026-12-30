/* Live KWSN/KMGP snapshot save/restore, OPFS streaming persistence, and warm-doorbell branch switching. */

import { PROD_KL_MIRROR_ORIGIN, assertTrustedKlMirrorBaseUrl } from "../kl-mirror.js";
import { canUseSharedMemory, toUnsharedBytes } from "../mips-hud.js";
import {
  buildBranchFileNames,
  buildWorkspaceFileNames,
  deleteOpfsBranchSnapshot,
  openWorkspaceDir,
  probeOpfsBranchSnapshot,
  saveOpfsBranchSnapshot,
  saveOpfsWorkspace,
  writeWorkspaceMetaSidecar,
} from "../opfs-workspace.js";
import {
  KWSN_COMPRESSION_LZ4_CHUNKED,
  KWSN_HEADER_LEN,
  SnapshotCorruptionError,
} from "../snapshot/format.js";
import {
  captureParallelSnapshot,
  createMemorySliceReader,
  hasParallelSnapshotFfi,
  restoreParallelSnapshotFromReader,
} from "../snapshot/parallel-pipeline.js";
import { openOpfsStreamReader } from "../snapshot/opfs-stream.js";
import { toPtr } from "../wasm64-abi.js";
import { resetJitPoolForNewVm } from "./jit-compiler.js";
import {
  cancelScheduledStep,
  drainConsole,
  flushPendingIngressToWasm,
  scheduleNextStep,
  startLoop,
  stopLoop,
  waitForMetalPumpIdle,
} from "./loop.js";
import {
  completeMetalReqInWasm,
  executeOneHostMetalReq,
  getMetalCapabilitySnapshot,
  initWebGpuMetal,
  syncMetalResetGen,
} from "./metal-host.js";
import { configureDiskFromManifest } from "./opfs-disk.js";
import {
  COMPRESSION_ID,
  COW_PAGE_BYTES,
  METAL_IDLE_WAIT_MS,
  SNAPSHOT_ERR_METAL_BUSY,
  assertTrustedAssetsBaseUrl,
  copyIntoWasm,
  getOrCreateSnapshotCodecPool,
  readLastError,
  readStats,
  st,
} from "./state.js";
import {
  ensureWasm,
  resumeOrRespawnSecondaryWorkers,
  spawnSecondaryWorkers,
} from "./wasm-runtime.js";
import { validateWispUrl } from "./wisp-net.js";

function wantsParallelLz4(compId, legacyLz4 = false) {
  if (legacyLz4) return false;
  if (compId !== COMPRESSION_ID.lz4 && compId !== COMPRESSION_ID["lz4-chunked"]) {
    return false;
  }
  return hasParallelSnapshotFfi(st.wasmExports);
}

export async function prepareForkWorker(msg) {
  const stopPromise = stopLoop({ disposeCodecPool: true });
  const myBootGen = st.metalBootGen;
  await stopPromise;
  if (myBootGen !== st.metalBootGen) return null;
  st.bootMode = "fork";
  st.jitEnabledByConfig = Boolean(msg.enableJit);
  st.kiritoFeatureOverrides =
    msg.kiritoFeatures && typeof msg.kiritoFeatures === "object" ? msg.kiritoFeatures : null;
  st.forceSwBcByConfig = Boolean(msg.forceSwBc);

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

  st.requestedVcpus = Math.max(1, Math.min(16, Math.floor(Number(msg.cpus) || 1)));
  const wantSmp = st.requestedVcpus > 1 && canUseSharedMemory();
  const wantWasm64 = Boolean(msg.wasm64 && canUseSharedMemory() && st.wasmRuntimeFeatures.memory64);
  await ensureWasm(
    msg.wasmUrl,
    msg.wasmModule,
    wantSmp,
    msg.smpWasmUrl,
    msg.smpWasmModule,
    wantWasm64,
    msg.smp64WasmUrl,
    msg.smp64WasmModule,
  );
  if (myBootGen !== st.metalBootGen) return null;
  if (st.wasmExports.vm_configure_cpus) {
    st.wasmExports.vm_configure_cpus((st.wasmIsSmp ? st.requestedVcpus : 1) >>> 0);
  }
  await configureDiskFromManifest(msg.diskManifest, baseUrl);
  if (myBootGen !== st.metalBootGen) return null;
  await initWebGpuMetal();
  if (myBootGen !== st.metalBootGen) return null;
  st.metalLastResetGen = 0n;

  st.currentAssetsBase = baseUrl.href;
  st.currentDiskManifest = msg.diskManifest;
  st.currentGuestName = msg.guestName || "Darwin 25.5.0";
  st.currentGuestArch = msg.guestArch || "arm64";
  st.currentPrompt = msg.prompt || "# ";
  st.currentEffectiveWispUrl = effectiveWispUrl;
  st.currentMirrorBaseUrl = mirrorBaseUrl.href;

  return {
    myBootGen,
    baseUrl,
    mirrorBaseUrl,
    effectiveWispUrl,
    diskManifest: msg.diskManifest,
  };
}

export async function quiesceMetalForSnapshot(myBootGen) {
  for (let round = 0; round < 64; round++) {
    if (!st.running || myBootGen !== st.metalBootGen || !st.wasmExports) {
      throw new Error("VM stopped during Metal quiesce");
    }
    while (
      st.wasmExports.vm_metal_has_pending_req &&
      st.wasmExports.vm_metal_has_pending_req() !== 0
    ) {
      await syncMetalResetGen();
      if (!st.running || myBootGen !== st.metalBootGen || !st.wasmExports) {
        throw new Error("VM stopped during Metal quiesce");
      }
      const len = toPtr(st.wasmExports.vm_metal_take_req());
      if (len === 0) break;
      const ptr = toPtr(st.wasmExports.vm_metal_req_ptr());
      if (!ptr) break;
      const reqBuf = new Uint8Array(len);
      reqBuf.set(new Uint8Array(st.wasmMemory.buffer, ptr, len));
      const res = await executeOneHostMetalReq(reqBuf);
      if (!st.running || myBootGen !== st.metalBootGen || !st.wasmExports) {
        throw new Error("VM stopped during Metal quiesce");
      }
      if (res.reqId !== 0n) {
        completeMetalReqInWasm(res.reqId, res.status, res.arg0, res.arg1, res.extra);
      }
    }
    if (st.wasmExports.vm_metal_flush_completions) {
      st.wasmExports.vm_metal_flush_completions();
    }
    if (
      !st.wasmExports.vm_metal_has_pending_req ||
      st.wasmExports.vm_metal_has_pending_req() === 0
    ) {
      break;
    }
  }
  if (st.metalBridge && !st.metalBridge.isLost()) {
    await st.metalBridge.waitQueue();
  }
}

export async function restoreMetalHostCheckpointIfPresent() {
  if (
    !st.wasmExports ||
    !st.wasmExports.vm_metal_host_checkpoint_len ||
    !st.wasmExports.vm_metal_host_checkpoint_ptr
  ) {
    return null;
  }
  const cpLen = toPtr(st.wasmExports.vm_metal_host_checkpoint_len());
  if (cpLen === 0) {
    return null;
  }
  const cpPtr = toPtr(st.wasmExports.vm_metal_host_checkpoint_ptr());
  const cpBytes = new Uint8Array(cpLen);
  if (cpPtr) {
    cpBytes.set(new Uint8Array(st.wasmMemory.buffer, cpPtr, cpLen));
  }
  if (st.wasmExports.vm_metal_clear_host_checkpoint) {
    st.wasmExports.vm_metal_clear_host_checkpoint();
  }
  if (!st.metalBridge || st.metalBridge.isLost()) {
    throw new Error("WebGPU is unavailable to restore live GPU checkpoint");
  }
  return await st.metalBridge.importCheckpoint(cpBytes);
}

async function ensureQuiescedBeforeRestore(expectedBootGen) {
  await st.secondaryTeardownChain;
  if (expectedBootGen !== st.metalBootGen || !st.wasmExports) {
    return false;
  }
  if (
    typeof st.wasmExports.vm_smp_active_workers === "function" &&
    (st.wasmExports.vm_smp_active_workers() >>> 0) > 0
  ) {
    throw new Error("Secondary SMP workers failed to exit before snapshot restore");
  }
  return true;
}

/**
 * Restore a `Lz4Chunked` snapshot directly from an OPFS file handle (or already-open reader)
 * via streaming Wasm-SIMD128 decompression into GuestRam (zero full-file copy).
 * Falls back cleanly to legacy full-buffer restore if the file is not `Lz4Chunked`.
 *
 * Always returns an explicit `{ restored, cancelled, gpuSummary }` object.
 */
export async function restoreOpfsStreamingSnapshotInternal(
  dir,
  fileName,
  expectedBootGen = st.metalBootGen,
  existingReader = null,
) {
  let reader = existingReader;
  try {
    if (!(await ensureQuiescedBeforeRestore(expectedBootGen))) {
      return { restored: false, cancelled: true, gpuSummary: null };
    }
    if (!reader) {
      reader = await openOpfsStreamReader(dir, fileName);
    }
    if (!hasParallelSnapshotFfi(st.wasmExports)) {
      const bytes = await reader.readAt(0, reader.size);
      await reader.close();
      reader = null;
      return await restoreSnapshotBytesInternal(bytes, expectedBootGen);
    }
    const codecPool = getOrCreateSnapshotCodecPool();
    const res = await restoreParallelSnapshotFromReader({
      reader,
      wasmExports: st.wasmExports,
      wasmMemory: st.wasmMemory,
      codecPool,
      readLastError,
      checkCancelled: () => expectedBootGen !== st.metalBootGen || !st.wasmExports,
    });
    if (res.cancelled || expectedBootGen !== st.metalBootGen || !st.wasmExports) {
      return { restored: false, cancelled: true, gpuSummary: null };
    }
    if (!res.handled) {
      const bytes = await reader.readAt(0, reader.size);
      await reader.close();
      reader = null;
      return await restoreSnapshotBytesInternal(bytes, expectedBootGen);
    }
    st.lastSnapshotTelemetry = {
      op: "restore",
      streaming: true,
      codecWorkers: res.workerCount,
      simdActive: res.simdActive,
      ramReused: res.ramReused,
      codecMs: res.codecMs,
      totalMs: res.totalMs,
      throughputMiBs: res.throughputMiBs,
      snapshotBytes: res.snapshotBytes,
    };
    st.metalLastResetGen = st.wasmExports.vm_metal_reset_gen
      ? st.wasmExports.vm_metal_reset_gen()
      : 0n;
    const gpuSummary = await restoreMetalHostCheckpointIfPresent();
    return { restored: true, cancelled: false, gpuSummary };
  } finally {
    if (reader) {
      await reader.close().catch(() => {});
    }
  }
}

/**
 * Restore either a `Lz4Chunked` buffer (via Wasm-SIMD128 codec pool) or any legacy
 * `.kwsn` v1/v2 (`Raw`/`Lz4`/`Deflate`/`Zstd`) or `KWSB` lazy bundle.
 *
 * Always returns an explicit `{ restored, cancelled, gpuSummary }` object.
 */
export async function restoreSnapshotBytesInternal(snapBytes, expectedBootGen = st.metalBootGen) {
  if (!(await ensureQuiescedBeforeRestore(expectedBootGen))) {
    return { restored: false, cancelled: true, gpuSummary: null };
  }

  // Fast path: parallel Wasm-SIMD128 restore for Lz4Chunked payloads.
  if (
    snapBytes.byteLength >= KWSN_HEADER_LEN &&
    snapBytes[0] === 0x4b &&
    snapBytes[1] === 0x57 &&
    snapBytes[2] === 0x53 &&
    snapBytes[3] === 0x4e &&
    snapBytes[12] === KWSN_COMPRESSION_LZ4_CHUNKED &&
    hasParallelSnapshotFfi(st.wasmExports)
  ) {
    const codecPool = getOrCreateSnapshotCodecPool();
    const res = await restoreParallelSnapshotFromReader({
      reader: createMemorySliceReader(snapBytes),
      wasmExports: st.wasmExports,
      wasmMemory: st.wasmMemory,
      codecPool,
      readLastError,
      checkCancelled: () => expectedBootGen !== st.metalBootGen || !st.wasmExports,
    });
    if (res.cancelled || expectedBootGen !== st.metalBootGen || !st.wasmExports) {
      return { restored: false, cancelled: true, gpuSummary: null };
    }
    if (res.handled) {
      st.lastSnapshotTelemetry = {
        op: "restore",
        streaming: false,
        codecWorkers: res.workerCount,
        simdActive: res.simdActive,
        ramReused: res.ramReused,
        codecMs: res.codecMs,
        totalMs: res.totalMs,
        throughputMiBs: res.throughputMiBs,
        snapshotBytes: res.snapshotBytes,
      };
      st.metalLastResetGen = st.wasmExports.vm_metal_reset_gen
        ? st.wasmExports.vm_metal_reset_gen()
        : 0n;
      const gpuSummary = await restoreMetalHostCheckpointIfPresent();
      return { restored: true, cancelled: false, gpuSummary };
    }
  }

  // Legacy path: 100% backward compatible `.kwsn` v1/v2 (Raw/Lz4/Deflate/Zstd) & `KWSB`.
  if (st.wasmExports.vm_release_for_restore) {
    st.wasmExports.vm_release_for_restore();
  }
  let snapPtr = 0;
  try {
    snapPtr = copyIntoWasm(snapBytes);
    const rc = st.wasmExports.vm_restore_snapshot(snapPtr, snapBytes.byteLength) | 0;
    if (rc !== 0) {
      const msg = `vm_restore_snapshot failed: ${readLastError()}`;
      if (rc === -3) {
        throw new SnapshotCorruptionError(msg);
      }
      throw new Error(msg);
    }
  } finally {
    if (snapPtr) {
      st.wasmExports.wasm_dealloc(snapPtr, snapBytes.byteLength);
    }
  }
  if (expectedBootGen !== st.metalBootGen || !st.wasmExports) {
    return { restored: false, cancelled: true, gpuSummary: null };
  }
  st.metalLastResetGen = st.wasmExports.vm_metal_reset_gen
    ? st.wasmExports.vm_metal_reset_gen()
    : 0n;
  const gpuSummary = await restoreMetalHostCheckpointIfPresent();
  return { restored: true, cancelled: false, gpuSummary };
}

/**
 * Pause secondary vCPUs at a clean barrier, quiesce VirtIO-Metal, stage any live WebGPU
 * checkpoint into Wasm, invoke `captureFn({ hasGpu })`, and always resume secondary vCPUs.
 */
async function withPausedLiveVmForSnapshot(myBootGen, captureFn) {
  if (!st.running || myBootGen !== st.metalBootGen || !st.wasmExports) {
    throw new Error("VM stopped during snapshot");
  }
  drainConsole();
  let pausedSecondaries = false;
  let hasGpu = false;
  try {
    if (st.activeVcpus > 1 && st.wasmExports.vm_smp_pause_secondaries) {
      const expectedSecondaryMask = (((1 << st.activeVcpus) - 1) & ~1) >>> 0;
      pausedSecondaries = true;
      let settled = st.wasmExports.vm_smp_pause_secondaries(expectedSecondaryMask, 50_000) !== 0;
      for (let attempt = 0; !settled && attempt < 125; attempt++) {
        await new Promise((r) => setTimeout(r, 2));
        if (!st.running || myBootGen !== st.metalBootGen || !st.wasmExports) {
          throw new Error("VM stopped during snapshot");
        }
        settled = st.wasmExports.vm_smp_pause_secondaries(expectedSecondaryMask, 10_000) !== 0;
      }
      if (!settled) {
        throw new Error("Timed out pausing secondary vCPUs for snapshot");
      }
      drainConsole();
    }
    await quiesceMetalForSnapshot(myBootGen);
    if (!st.running || myBootGen !== st.metalBootGen || !st.wasmExports) {
      throw new Error("VM stopped during snapshot");
    }

    let hostCpBytes = null;
    if (st.metalBridge && !st.metalBridge.isLost() && st.metalBridge.hasLiveResources()) {
      hostCpBytes = await st.metalBridge.exportCheckpoint();
    }
    if (!st.running || myBootGen !== st.metalBootGen || !st.wasmExports) {
      throw new Error("VM stopped during snapshot");
    }
    if (hostCpBytes && hostCpBytes.byteLength > 0 && st.wasmExports.vm_metal_set_host_checkpoint) {
      hasGpu = true;
      let cpPtr = 0;
      try {
        cpPtr = copyIntoWasm(hostCpBytes);
        const setRc = st.wasmExports.vm_metal_set_host_checkpoint(cpPtr, hostCpBytes.byteLength) | 0;
        if (setRc !== 0) {
          throw new Error(`vm_metal_set_host_checkpoint failed: ${readLastError()}`);
        }
      } finally {
        if (cpPtr) {
          st.wasmExports.wasm_dealloc(cpPtr, hostCpBytes.byteLength);
        }
      }
    }

    return await captureFn({ hasGpu });
  } finally {
    if (
      pausedSecondaries &&
      myBootGen === st.metalBootGen &&
      st.wasmExports &&
      st.wasmExports.vm_smp_resume_secondaries
    ) {
      st.wasmExports.vm_smp_resume_secondaries();
    }
  }
}

function readLegacySnapshotStagingBuffer() {
  let copy = null;
  try {
    const snapLen = toPtr(st.wasmExports.vm_snapshot_len());
    if (snapLen === 0) {
      throw new Error("Empty snapshot buffer produced by Wasm");
    }
    copy = new Uint8Array(snapLen);
    if (
      st.wasmExports.vm_snapshot_chunk_count &&
      st.wasmExports.vm_snapshot_chunk_ptr &&
      st.wasmExports.vm_snapshot_chunk_len
    ) {
      const count = toPtr(st.wasmExports.vm_snapshot_chunk_count());
      let off = 0;
      for (let i = 0; i < count; i++) {
        const cLen = toPtr(st.wasmExports.vm_snapshot_chunk_len(i));
        if (cLen === 0) continue;
        const cPtr = toPtr(st.wasmExports.vm_snapshot_chunk_ptr(i));
        if (!cPtr) {
          throw new Error("Null snapshot chunk pointer produced by Wasm");
        }
        copy.set(new Uint8Array(st.wasmMemory.buffer, cPtr, cLen), off);
        off += cLen;
      }
      if (off !== snapLen) {
        throw new Error(`Snapshot chunk byte mismatch (${off} != ${snapLen})`);
      }
    } else {
      const snapPtr = toPtr(st.wasmExports.vm_snapshot_ptr());
      if (!snapPtr) {
        throw new Error("Empty snapshot buffer produced by Wasm");
      }
      copy.set(new Uint8Array(st.wasmMemory.buffer, snapPtr, snapLen));
    }
  } finally {
    if (st.wasmExports.vm_snapshot_clear) {
      st.wasmExports.vm_snapshot_clear();
    }
  }
  return copy;
}

export async function captureSnapshotBytesInternal(compId, myBootGen, { legacyLz4 = false } = {}) {
  return await withPausedLiveVmForSnapshot(myBootGen, async ({ hasGpu }) => {
    if (wantsParallelLz4(compId, legacyLz4)) {
      const codecPool = getOrCreateSnapshotCodecPool();
      const res = await captureParallelSnapshot({
        wasmExports: st.wasmExports,
        wasmMemory: st.wasmMemory,
        codecPool,
        readLastError,
        opfsTarget: null,
        checkCancelled: () => !st.running || myBootGen !== st.metalBootGen || !st.wasmExports,
      });
      st.lastSnapshotTelemetry = {
        op: "save",
        streaming: false,
        codecWorkers: res.workerCount,
        simdActive: res.simdActive,
        codecMs: res.codecMs,
        totalMs: res.totalMs,
        throughputMiBs: res.throughputMiBs,
        snapshotBytes: res.totalBytes,
        presentPages: res.presentPages,
        totalPages: res.totalPages,
      };
      return {
        bytes: res.bytes,
        hasGpu,
        compression: "lz4-chunked",
        telemetry: st.lastSnapshotTelemetry,
      };
    }

    const rc = st.wasmExports.vm_save_snapshot(compId >>> 0) | 0;
    if (rc === SNAPSHOT_ERR_METAL_BUSY) {
      const err = new Error(readLastError());
      err.code = "metal-busy";
      throw err;
    }
    if (rc !== 0) {
      throw new Error(readLastError());
    }
    return { bytes: readLegacySnapshotStagingBuffer(), hasGpu, compression: null, telemetry: null };
  });
}

async function captureSnapshotDirectToOpfs({
  dir,
  finalName,
  tmpName,
  myBootGen,
}) {
  return await withPausedLiveVmForSnapshot(myBootGen, async ({ hasGpu }) => {
    const codecPool = getOrCreateSnapshotCodecPool();
    const res = await captureParallelSnapshot({
      wasmExports: st.wasmExports,
      wasmMemory: st.wasmMemory,
      codecPool,
      readLastError,
      opfsTarget: { dir, finalName, tmpName },
      checkCancelled: () => !st.running || myBootGen !== st.metalBootGen || !st.wasmExports,
    });
    st.lastSnapshotTelemetry = {
      op: "save",
      streaming: true,
      isSyncStreaming: res.isSyncStreaming,
      codecWorkers: res.workerCount,
      simdActive: res.simdActive,
      codecMs: res.codecMs,
      writeMs: res.writeMs,
      totalMs: res.totalMs,
      throughputMiBs: res.throughputMiBs,
      snapshotBytes: res.totalBytes,
      presentPages: res.presentPages,
      totalPages: res.totalPages,
    };
    return { ...res, hasGpu };
  });
}

export async function finishForkWithSnapshot(msg) {
  const prepPromise = st.pendingForkPrepare;
  st.pendingForkPrepare = null;
  if (!prepPromise) {
    throw new Error("Fork worker was not prepared");
  }
  const prep = await prepPromise;
  if (!prep || prep.myBootGen !== st.metalBootGen) return;

  const snapBytes =
    msg.snapshotBytes instanceof Uint8Array ? msg.snapshotBytes : new Uint8Array(msg.snapshotBytes);
  if (!snapBytes || snapBytes.byteLength === 0) {
    throw new Error("Empty snapshot buffer for fork");
  }

  const tRestore0 = performance.now();
  const restoreRes = await restoreSnapshotBytesInternal(snapBytes, prep.myBootGen);
  if (restoreRes.cancelled || !restoreRes.restored || prep.myBootGen !== st.metalBootGen) return;
  const gpuSummary = restoreRes.gpuSummary;
  const hasGpuSurfaces = Boolean(gpuSummary && gpuSummary.surfaces > 0);
  const restoreMs = performance.now() - tRestore0;
  resetJitPoolForNewVm();
  st.activeVcpus = st.wasmExports.vm_smp_num_vcpus ? (st.wasmExports.vm_smp_num_vcpus() >>> 0) || 1 : 1;
  if (st.activeVcpus > 1) {
    await spawnSecondaryWorkers(st.activeVcpus, prep.myBootGen);
    if (prep.myBootGen !== st.metalBootGen) return;
  }
  const vmStats = readStats();

  self.postMessage({
    type: "ready",
    mode: "fork",
    guestName: st.currentGuestName,
    guestArch: st.currentGuestArch,
    prompt: st.currentPrompt,
    restoreMs,
    downloadMs: 0,
    totalMs: restoreMs,
    cached: false,
    hasGpu: Boolean(gpuSummary),
    hasGpuSurfaces,
    gpuRestoreSummary: gpuSummary,
    snapshotBytes: snapBytes.byteLength,
    ramMib: vmStats.ramMib,
    insnCount: vmStats.insnCount,
    wasmMemoryBytes: st.wasmMemory ? st.wasmMemory.buffer.byteLength : 0,
    wasmMemoryMaxPages: st.activeSmpMaxMemoryPages,
    wasm64Mode: st.wasmIs64,
    numVcpus: st.activeVcpus,
    smpMode: Boolean(st.wasmIsSmp && st.activeVcpus > 1),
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

export async function bootFromSnapshotBuffer(msg) {
  st.pendingForkPrepare = null;
  const stopPromise = stopLoop({ disposeCodecPool: true });
  const myBootGen = st.metalBootGen;
  await stopPromise;
  if (myBootGen !== st.metalBootGen) return;
  st.bootMode = "fork";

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

  st.requestedVcpus = Math.max(1, Math.min(16, Math.floor(Number(msg.cpus) || 1)));
  const wantSmp = st.requestedVcpus > 1 && canUseSharedMemory();
  const wantWasm64 = Boolean(msg.wasm64 && canUseSharedMemory() && st.wasmRuntimeFeatures.memory64);
  await ensureWasm(
    msg.wasmUrl,
    msg.wasmModule,
    wantSmp,
    msg.smpWasmUrl,
    msg.smpWasmModule,
    wantWasm64,
    msg.smp64WasmUrl,
    msg.smp64WasmModule,
  );
  if (myBootGen !== st.metalBootGen) return;
  if (st.wasmExports.vm_configure_cpus) {
    st.wasmExports.vm_configure_cpus((st.wasmIsSmp ? st.requestedVcpus : 1) >>> 0);
  }
  await configureDiskFromManifest(msg.diskManifest, baseUrl);
  if (myBootGen !== st.metalBootGen) return;
  await initWebGpuMetal();
  if (myBootGen !== st.metalBootGen) return;
  st.metalLastResetGen = 0n;

  st.currentAssetsBase = baseUrl.href;
  st.currentDiskManifest = msg.diskManifest;
  st.currentGuestName = msg.guestName || "Darwin 25.5.0";
  st.currentGuestArch = msg.guestArch || "arm64";
  st.currentPrompt = msg.prompt || "# ";
  st.currentEffectiveWispUrl = effectiveWispUrl;
  st.currentMirrorBaseUrl = mirrorBaseUrl.href;
  const hasMetal3dDemo = Boolean(msg.hasMetal3dDemo);

  self.postMessage({
    type: "status",
    state: "loading",
    message: "Restoring forked Darwin memory...",
  });

  const tRestore0 = performance.now();
  const restoreRes = await restoreSnapshotBytesInternal(snapBytes, myBootGen);
  if (restoreRes.cancelled || !restoreRes.restored || myBootGen !== st.metalBootGen) return;
  const gpuSummary = restoreRes.gpuSummary;
  const hasGpuSurfaces = Boolean(gpuSummary && gpuSummary.surfaces > 0);
  const restoreMs = performance.now() - tRestore0;
  const totalMs = performance.now() - tTotal0;
  resetJitPoolForNewVm();
  st.activeVcpus = st.wasmExports.vm_smp_num_vcpus ? (st.wasmExports.vm_smp_num_vcpus() >>> 0) || 1 : 1;
  if (st.activeVcpus > 1) {
    await spawnSecondaryWorkers(st.activeVcpus, myBootGen);
    if (myBootGen !== st.metalBootGen) return;
  }
  const vmStats = readStats();

  self.postMessage({
    type: "ready",
    mode: "fork",
    guestName: st.currentGuestName,
    guestArch: st.currentGuestArch,
    prompt: st.currentPrompt,
    restoreMs,
    downloadMs: 0,
    totalMs,
    cached: false,
    hasGpu: Boolean(gpuSummary),
    hasGpuSurfaces,
    gpuRestoreSummary: gpuSummary,
    snapshotBytes: snapBytes.byteLength,
    ramMib: vmStats.ramMib,
    insnCount: vmStats.insnCount,
    wasmMemoryBytes: st.wasmMemory ? st.wasmMemory.buffer.byteLength : 0,
    wasmMemoryMaxPages: st.activeSmpMaxMemoryPages,
    wasm64Mode: st.wasmIs64,
    numVcpus: st.activeVcpus,
    smpMode: Boolean(st.wasmIsSmp && st.activeVcpus > 1),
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

export async function captureLiveSnapshot(msg) {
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
  if (!st.wasmExports || !st.wasmExports.vm_save_snapshot || !st.running) {
    self.postMessage({
      type: "snapshot-error",
      requestId,
      purpose,
      code: "error",
      message: "VM is not running",
    });
    return;
  }
  if (st.snapshotOpInFlight || st.pausedForSnapshot) {
    self.postMessage({
      type: "snapshot-error",
      requestId,
      purpose,
      code: "busy",
      message: "Snapshot capture already in progress",
    });
    return;
  }

  const myBootGen = st.metalBootGen;
  const myOpId = ++st.snapshotOpSeq;
  st.snapshotOpOwner = myOpId;
  st.snapshotOpInFlight = true;
  st.pausedForSnapshot = true;
  cancelScheduledStep();

  try {
    if (st.metalPumping) {
      await waitForMetalPumpIdle(METAL_IDLE_WAIT_MS);
    }
    if (!st.running || myBootGen !== st.metalBootGen || !st.wasmExports) {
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
    const {
      bytes: copy,
      hasGpu,
      compression: actualComp,
      telemetry,
    } = await captureSnapshotBytesInternal(compId, myBootGen, {
      legacyLz4: Boolean(msg.legacyLz4),
    });
    const captureMs = performance.now() - t0;
    const vmStats = readStats();
    self.postMessage(
      {
        type: "snapshot-captured",
        requestId,
        purpose,
        data: copy,
        captureMs,
        snapshotBytes: copy.byteLength,
        compression: actualComp || compName,
        ramMib: vmStats.ramMib,
        dirtyBlocks: vmStats.dirtyBlocks,
        hasGpu,
        telemetry,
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
    if (st.snapshotOpOwner === myOpId) {
      st.snapshotOpOwner = 0;
      st.snapshotOpInFlight = false;
    }
    if (myBootGen === st.metalBootGen) {
      st.pausedForSnapshot = false;
      flushPendingIngressToWasm();
      if (st.running && !st.metalPumping) {
        scheduleNextStep(false);
      }
    }
  }
}

export async function saveWorkspaceToOpfs(msg) {
  const requestId = msg.requestId;
  if (!st.wasmExports || !st.wasmExports.vm_save_snapshot || !st.running) {
    self.postMessage({
      type: "workspace-error",
      requestId,
      message: "VM is not running",
    });
    return;
  }
  if (!st.currentWorkspaceTag) {
    self.postMessage({
      type: "workspace-error",
      requestId,
      message: "Workspace storage tag not initialized",
    });
    return;
  }
  if (st.snapshotOpInFlight || st.pausedForSnapshot) {
    self.postMessage({
      type: "workspace-error",
      requestId,
      code: "busy",
      message: "Another snapshot or save operation is already in progress",
    });
    return;
  }

  const myBootGen = st.metalBootGen;
  const wsProfile = st.currentProfile;
  const wsTag = st.currentWorkspaceTag;
  const myOpId = ++st.snapshotOpSeq;
  st.snapshotOpOwner = myOpId;
  st.snapshotOpInFlight = true;
  st.pausedForSnapshot = true;
  cancelScheduledStep();

  try {
    if (st.metalPumping) {
      await waitForMetalPumpIdle(METAL_IDLE_WAIT_MS);
    }
    if (!st.running || myBootGen !== st.metalBootGen || !st.wasmExports) {
      self.postMessage({
        type: "workspace-error",
        requestId,
        code: "error",
        message: "VM stopped during workspace save",
      });
      return;
    }

    const t0 = performance.now();
    const useStreaming = wantsParallelLz4(COMPRESSION_ID.lz4, Boolean(msg.legacyLz4));
    const wsDir = useStreaming ? await openWorkspaceDir() : null;

    if (useStreaming && wsDir) {
      const names = buildWorkspaceFileNames(wsProfile, wsTag);
      let res = null;
      try {
        res = await captureSnapshotDirectToOpfs({
          dir: wsDir,
          finalName: names.dataFile,
          tmpName: names.tmpFile,
          myBootGen,
        });
      } catch (streamErr) {
        if (
          streamErr?.code === "metal-busy" ||
          streamErr?.code === "cancelled" ||
          !st.running ||
          myBootGen !== st.metalBootGen
        ) {
          throw streamErr;
        }
        res = null;
      }

      if (res) {
        if (!st.running || myBootGen !== st.metalBootGen) {
          self.postMessage({
            type: "workspace-error",
            requestId,
            code: "cancelled",
            message: "VM state changed during workspace save",
          });
          return;
        }
        const vmStats = readStats();
        const sidecar = await writeWorkspaceMetaSidecar({
          dir: wsDir,
          profile: wsProfile,
          manifestTag: wsTag,
          bytesLen: res.totalBytes,
          meta: {
            savedAt: Date.now(),
            dirtyBlocks: vmStats.dirtyBlocks,
            hasGpu: res.hasGpu,
            prompt: st.currentPrompt,
            screenText: typeof msg.screenText === "string" ? msg.screenText : "",
            vtSnapshot: msg.vtSnapshot instanceof Uint8Array ? msg.vtSnapshot : null,
          },
        });
        const totalMs = performance.now() - t0;
        self.postMessage({
          type: "workspace-saved",
          requestId,
          ok: true,
          available: true,
          captureMs: res.codecMs,
          writeMs: res.writeMs,
          totalMs,
          bytes: res.totalBytes,
          dirtyBlocks: vmStats.dirtyBlocks,
          hasGpu: res.hasGpu,
          savedAt: sidecar.savedAt,
          fileName: sidecar.fileName,
          profile: wsProfile,
          auto: Boolean(msg.auto),
          codecWorkers: res.workerCount,
          simdActive: res.simdActive,
          throughputMiBs: res.throughputMiBs,
          streaming: true,
        });
        return;
      }
    }

    // Legacy or streaming-error fallback.
    const { bytes, hasGpu } = await captureSnapshotBytesInternal(COMPRESSION_ID.lz4, myBootGen, {
      legacyLz4: Boolean(msg.legacyLz4),
    });
    if (!st.running || myBootGen !== st.metalBootGen) {
      self.postMessage({
        type: "workspace-error",
        requestId,
        code: "cancelled",
        message: "VM state changed during workspace save",
      });
      return;
    }
    const captureMs = performance.now() - t0;
    const vmStats = readStats();
    const saved = await saveOpfsWorkspace({
      profile: wsProfile,
      manifestTag: wsTag,
      snapshotBytes: bytes,
      meta: {
        savedAt: Date.now(),
        dirtyBlocks: vmStats.dirtyBlocks,
        hasGpu,
        prompt: st.currentPrompt,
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
      dirtyBlocks: vmStats.dirtyBlocks,
      hasGpu,
      savedAt: saved.savedAt || Date.now(),
      fileName: saved.fileName || "",
      profile: wsProfile,
      auto: Boolean(msg.auto),
      streaming: false,
    });
  } catch (err) {
    self.postMessage({
      type: "workspace-error",
      requestId,
      code: err?.code || "error",
      message: err instanceof Error ? err.message : String(err),
    });
  } finally {
    if (st.snapshotOpOwner === myOpId) {
      st.snapshotOpOwner = 0;
      st.snapshotOpInFlight = false;
    }
    if (myBootGen === st.metalBootGen) {
      st.pausedForSnapshot = false;
      flushPendingIngressToWasm();
      if (st.running && !st.metalPumping) {
        scheduleNextStep(false);
      }
    }
  }
}

export async function restoreSnapshotInPlace(msg) {
  const requestId = msg.requestId;
  if (!st.wasmExports || !st.currentDiskManifest || !st.currentAssetsBase) {
    self.postMessage({
      type: "restore-error",
      requestId,
      message: "VM is not initialized for in-place restore",
    });
    return;
  }
  if (st.snapshotOpInFlight || st.pausedForSnapshot) {
    self.postMessage({
      type: "restore-error",
      requestId,
      code: "busy",
      message: "Another snapshot or restore operation is already in progress",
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

  const preStopGen = st.metalBootGen;
  const myOpId = ++st.snapshotOpSeq;
  st.snapshotOpOwner = myOpId;
  st.snapshotOpInFlight = true;
  st.pausedForSnapshot = true;
  cancelScheduledStep();
  let stoppedLiveVm = false;
  let restartedLiveVm = false;
  let myBootGen = preStopGen;

  const postCancelledRestore = () => {
    self.postMessage({
      type: "restore-error",
      requestId,
      code: "cancelled",
      message: "VM state changed during restore",
    });
  };

  try {
    if (st.metalPumping) {
      await waitForMetalPumpIdle(METAL_IDLE_WAIT_MS);
    }
    if (myBootGen !== st.metalBootGen) {
      postCancelledRestore();
      return;
    }
    if (st.metalBridge && !st.metalBridge.isLost()) {
      await st.metalBridge.waitQueue().catch(() => {});
    }
    if (myBootGen !== st.metalBootGen) {
      postCancelledRestore();
      return;
    }
    const stopPromise = stopLoop({ preserveWarmWorkers: true });
    stoppedLiveVm = true;
    myBootGen = st.metalBootGen;
    await stopPromise;
    if (myBootGen !== st.metalBootGen) {
      postCancelledRestore();
      return;
    }
    if (st.metalBridge?.isLost()) {
      await initWebGpuMetal();
    }
    if (myBootGen !== st.metalBootGen) {
      postCancelledRestore();
      return;
    }

    const t0 = performance.now();
    const restoreRes = await restoreSnapshotBytesInternal(snapBytes, myBootGen);
    if (restoreRes.cancelled || !restoreRes.restored || myBootGen !== st.metalBootGen) {
      postCancelledRestore();
      return;
    }
    const gpuSummary = restoreRes.gpuSummary;
    const hasGpuSurfaces = Boolean(gpuSummary && gpuSummary.surfaces > 0);
    if (!hasGpuSurfaces && st.metalBridge && !st.metalBridge.isLost()) {
      st.metalBridge.clearDisplay();
    }
    const restoreMs = performance.now() - t0;
    resetJitPoolForNewVm();
    st.activeVcpus = st.wasmExports.vm_smp_num_vcpus ? (st.wasmExports.vm_smp_num_vcpus() >>> 0) || 1 : 1;
    const wakeRes = await resumeOrRespawnSecondaryWorkers(st.activeVcpus, myBootGen);
    if (myBootGen !== st.metalBootGen) {
      postCancelledRestore();
      return;
    }
    const vmStats = readStats();

    self.postMessage({
      type: "restored",
      requestId,
      restoreMs,
      doorbellWakeMs: wakeRes.wakeLatencyMs,
      warmWorkersReused: wakeRes.warmReused,
      snapshotBytes: snapBytes.byteLength,
      hasGpu: Boolean(gpuSummary),
      hasGpuSurfaces,
      gpuRestoreSummary: gpuSummary,
      ramMib: vmStats.ramMib,
      insnCount: vmStats.insnCount,
      wasmMemoryBytes: st.wasmMemory ? st.wasmMemory.buffer.byteLength : 0,
      wasmMemoryMaxPages: st.activeSmpMaxMemoryPages,
      wasm64Mode: st.wasmIs64,
      numVcpus: st.activeVcpus,
      smpMode: Boolean(st.wasmIsSmp && st.activeVcpus > 1),
      fetchedChunks: vmStats.fetchedChunks,
      fetchedBytes: vmStats.fetchedBytes,
      dirtyBlocks: vmStats.dirtyBlocks,
      prompt: st.currentPrompt,
    });
    startLoop(
      st.currentEffectiveWispUrl,
      st.currentMirrorBaseUrl ? new URL(st.currentMirrorBaseUrl) : null,
      !Boolean(gpuSummary),
    );
    restartedLiveVm = true;
  } catch (err) {
    if (myBootGen === st.metalBootGen) {
      stopLoop({ disposeCodecPool: true });
    }
    self.postMessage({
      type: "restore-error",
      requestId,
      message: err instanceof Error ? err.message : String(err),
    });
  } finally {
    if (st.snapshotOpOwner === myOpId) {
      st.snapshotOpOwner = 0;
      st.snapshotOpInFlight = false;
    }
    if (!stoppedLiveVm && preStopGen === st.metalBootGen) {
      st.pausedForSnapshot = false;
      flushPendingIngressToWasm();
      if (!restartedLiveVm && st.running && !st.metalPumping) {
        scheduleNextStep(false);
      }
    }
  }
}

export async function captureBranchSnapshot(msg) {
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
  if (!st.wasmExports || !st.wasmExports.vm_save_snapshot || !st.running) {
    self.postMessage({
      type: "branch-capture-error",
      requestId,
      code: "error",
      message: "VM is not running",
    });
    return;
  }
  if (st.snapshotOpInFlight || st.pausedForSnapshot) {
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

  const myBootGen = st.metalBootGen;
  const myOpId = ++st.snapshotOpSeq;
  st.snapshotOpOwner = myOpId;
  st.snapshotOpInFlight = true;
  st.pausedForSnapshot = true;
  cancelScheduledStep();

  try {
    if (st.metalPumping) {
      await waitForMetalPumpIdle(METAL_IDLE_WAIT_MS);
    }
    if (!st.running || myBootGen !== st.metalBootGen || !st.wasmExports) {
      self.postMessage({
        type: "branch-capture-error",
        requestId,
        code: "error",
        message: "VM stopped during branch capture",
      });
      return;
    }

    const t0 = performance.now();
    const useStreaming = wantsParallelLz4(compId, Boolean(msg.legacyLz4));
    const wsDir = useStreaming && st.currentWorkspaceTag ? await openWorkspaceDir() : null;

    if (useStreaming && wsDir) {
      const names = buildBranchFileNames(st.currentProfile, st.currentWorkspaceTag, storageKey);
      let streamed = null;
      try {
        streamed = await captureSnapshotDirectToOpfs({
          dir: wsDir,
          finalName: names.dataFile,
          tmpName: names.tmpFile,
          myBootGen,
        });
      } catch (streamErr) {
        // Propagate metal-busy / cancelled / VM-stopped errors; degrade storage errors cleanly below.
        if (
          streamErr?.code === "metal-busy" ||
          streamErr?.code === "cancelled" ||
          !st.running ||
          myBootGen !== st.metalBootGen
        ) {
          throw streamErr;
        }
        streamed = null;
      }

      if (streamed) {
        const vmStats = readStats();
        const cowDeltaBytes = Math.max(0, Number(vmStats.dirtyBlocks || 0)) * COW_PAGE_BYTES;
        const hasGpuSurfaces = Boolean(
          st.metalBridge &&
            !st.metalBridge.isLost() &&
            st.metalBridge.graphics &&
            st.metalBridge.graphics.surfaces.size > 0,
        );
        const wasmMemoryBytes = st.wasmMemory ? st.wasmMemory.buffer.byteLength : 0;
        const totalMs = performance.now() - t0;
        self.postMessage({
          type: "branch-captured",
          requestId,
          storageKey,
          persisted: "opfs",
          captureMs: streamed.codecMs,
          writeMs: streamed.writeMs,
          totalMs,
          snapshotBytes: streamed.totalBytes,
          opfsBytes: streamed.totalBytes,
          dirtyBlocks: vmStats.dirtyBlocks,
          cowDeltaBytes,
          ramMib: vmStats.ramMib,
          insnCount: vmStats.insnCount,
          wasmMemoryBytes,
          hasGpu: streamed.hasGpu,
          hasGpuSurfaces,
          fileName: names.dataFile,
          codecWorkers: streamed.workerCount,
          simdActive: streamed.simdActive,
          throughputMiBs: streamed.throughputMiBs,
          streaming: true,
        });
        return;
      }
    }

    const { bytes, hasGpu } = await captureSnapshotBytesInternal(compId, myBootGen, {
      legacyLz4: Boolean(msg.legacyLz4),
    });
    const captureMs = performance.now() - t0;
    const vmStats = readStats();
    const cowDeltaBytes = Math.max(0, Number(vmStats.dirtyBlocks || 0)) * COW_PAGE_BYTES;
    const hasGpuSurfaces = Boolean(
      st.metalBridge &&
        !st.metalBridge.isLost() &&
        st.metalBridge.graphics &&
        st.metalBridge.graphics.surfaces.size > 0,
    );
    const wasmMemoryBytes = st.wasmMemory ? st.wasmMemory.buffer.byteLength : 0;

    let saved = { ok: false, available: false, writeMs: 0, bytes: 0, fileName: "" };
    if (st.currentWorkspaceTag) {
      try {
        saved = await saveOpfsBranchSnapshot({
          profile: st.currentProfile,
          manifestTag: st.currentWorkspaceTag,
          storageKey,
          snapshotBytes: bytes,
        });
      } catch {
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
        dirtyBlocks: vmStats.dirtyBlocks,
        cowDeltaBytes,
        ramMib: vmStats.ramMib,
        insnCount: vmStats.insnCount,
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
          dirtyBlocks: vmStats.dirtyBlocks,
          cowDeltaBytes,
          ramMib: vmStats.ramMib,
          insnCount: vmStats.insnCount,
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
    if (st.snapshotOpOwner === myOpId) {
      st.snapshotOpOwner = 0;
      st.snapshotOpInFlight = false;
    }
    if (myBootGen === st.metalBootGen) {
      st.pausedForSnapshot = false;
      flushPendingIngressToWasm();
      if (st.running && !st.metalPumping) {
        scheduleNextStep(false);
      }
    }
  }
}

export async function restoreBranchSnapshot(msg) {
  const requestId = msg.requestId;
  const storageKey = typeof msg.storageKey === "string" ? msg.storageKey.trim() : "";
  if (!st.wasmExports || !st.currentDiskManifest || !st.currentAssetsBase) {
    self.postMessage({
      type: "branch-restore-error",
      requestId,
      vmStopped: !st.running,
      message: "VM is not initialized for branch restore",
    });
    return;
  }
  if (st.snapshotOpInFlight || st.pausedForSnapshot) {
    self.postMessage({
      type: "branch-restore-error",
      requestId,
      code: "busy",
      vmStopped: !st.running,
      message: "Another snapshot operation is already in progress",
    });
    return;
  }

  const preStopGen = st.metalBootGen;
  const myOpId = ++st.snapshotOpSeq;
  st.snapshotOpOwner = myOpId;
  st.snapshotOpInFlight = true;
  st.pausedForSnapshot = true;
  cancelScheduledStep();
  let stoppedLiveVm = false;
  let restartedLiveVm = false;
  let streamingProbe = null;
  let activeBootGen = preStopGen;

  try {
    const tTotal0 = performance.now();
    let snapBytes = null;
    let readMs = 0;

    if (st.metalPumping) {
      await waitForMetalPumpIdle(METAL_IDLE_WAIT_MS);
    }
    if (preStopGen !== st.metalBootGen) {
      self.postMessage({
        type: "branch-restore-error",
        requestId,
        vmStopped: !st.running,
        message: "VM state changed before branch restore began",
      });
      return;
    }

    if (msg.snapshotBytes) {
      snapBytes =
        msg.snapshotBytes instanceof Uint8Array
          ? msg.snapshotBytes
          : new Uint8Array(msg.snapshotBytes);
    } else if (storageKey && st.currentWorkspaceTag) {
      const loaded = await probeOpfsBranchSnapshot({
        profile: st.currentProfile,
        manifestTag: st.currentWorkspaceTag,
        storageKey,
        keepReaderOpen: true,
      });
      readMs = loaded.readMs || 0;
      if (!loaded.found || (!loaded.streaming && !loaded.bytes)) {
        throw new Error(
          loaded.locked
            ? "Branch snapshot is currently locked by another tab"
            : loaded.corrupted
              ? `Branch snapshot corrupted: ${loaded.reason || "invalid header"}`
              : "Branch snapshot is missing from OPFS storage",
        );
      }
      if (loaded.streaming) {
        streamingProbe = loaded;
      } else {
        snapBytes = loaded.bytes;
      }
    }

    if (preStopGen !== st.metalBootGen) {
      self.postMessage({
        type: "branch-restore-error",
        requestId,
        vmStopped: !st.running,
        message: "VM state changed before branch restore began",
      });
      return;
    }
    if (!streamingProbe && (!snapBytes || snapBytes.byteLength === 0)) {
      throw new Error("Empty branch snapshot buffer");
    }

    if (st.metalBridge && !st.metalBridge.isLost()) {
      await st.metalBridge.waitQueue().catch(() => {});
    }
    if (preStopGen !== st.metalBootGen) {
      self.postMessage({
        type: "branch-restore-error",
        requestId,
        vmStopped: !st.running,
        message: "VM state changed before branch restore began",
      });
      return;
    }
    const stopPromise = stopLoop({ preserveWarmWorkers: true });
    stoppedLiveVm = true;
    const myBootGen = st.metalBootGen;
    activeBootGen = myBootGen;
    await stopPromise;
    if (myBootGen !== st.metalBootGen) {
      self.postMessage({
        type: "branch-restore-error",
        requestId,
        vmStopped: true,
        message: "VM state changed during branch restore",
      });
      return;
    }

    if (st.metalBridge?.isLost()) {
      await initWebGpuMetal();
    }
    if (myBootGen !== st.metalBootGen) {
      self.postMessage({
        type: "branch-restore-error",
        requestId,
        vmStopped: true,
        message: "VM state changed during branch restore",
      });
      return;
    }

    const tRestore0 = performance.now();
    const openReader = streamingProbe ? streamingProbe.reader : null;
    if (streamingProbe) streamingProbe.reader = null;
    const restoreRes = streamingProbe
      ? await restoreOpfsStreamingSnapshotInternal(
          streamingProbe.dir,
          streamingProbe.fileName,
          myBootGen,
          openReader,
        )
      : await restoreSnapshotBytesInternal(snapBytes, myBootGen);
    if (restoreRes.cancelled || !restoreRes.restored || myBootGen !== st.metalBootGen) {
      self.postMessage({
        type: "branch-restore-error",
        requestId,
        vmStopped: true,
        message: "VM state changed during branch restore",
      });
      return;
    }
    const gpuSummary = restoreRes.gpuSummary;
    const hasGpuSurfaces = Boolean(gpuSummary && gpuSummary.surfaces > 0);
    if (!hasGpuSurfaces && st.metalBridge && !st.metalBridge.isLost()) {
      st.metalBridge.clearDisplay();
    }
    const restoreMs = performance.now() - tRestore0;
    resetJitPoolForNewVm();
    st.activeVcpus = st.wasmExports.vm_smp_num_vcpus ? (st.wasmExports.vm_smp_num_vcpus() >>> 0) || 1 : 1;
    const wakeRes = await resumeOrRespawnSecondaryWorkers(st.activeVcpus, myBootGen);
    if (myBootGen !== st.metalBootGen) {
      self.postMessage({
        type: "branch-restore-error",
        requestId,
        vmStopped: true,
        message: "VM state changed during branch restore",
      });
      return;
    }
    const totalMs = performance.now() - tTotal0;
    const vmStats = readStats();
    const cowDeltaBytes = Math.max(0, Number(vmStats.dirtyBlocks || 0)) * COW_PAGE_BYTES;

    self.postMessage({
      type: "branch-restored",
      requestId,
      storageKey,
      readMs,
      restoreMs,
      doorbellWakeMs: wakeRes.wakeLatencyMs,
      warmWorkersReused: wakeRes.warmReused,
      totalMs,
      snapshotBytes: streamingProbe ? streamingProbe.size : snapBytes.byteLength,
      hasGpu: Boolean(gpuSummary),
      hasGpuSurfaces,
      gpuRestoreSummary: gpuSummary,
      ramMib: vmStats.ramMib,
      insnCount: vmStats.insnCount,
      wasmMemoryBytes: st.wasmMemory ? st.wasmMemory.buffer.byteLength : 0,
      wasmMemoryMaxPages: st.activeSmpMaxMemoryPages,
      wasm64Mode: st.wasmIs64,
      numVcpus: st.activeVcpus,
      smpMode: Boolean(st.wasmIsSmp && st.activeVcpus > 1),
      fetchedChunks: vmStats.fetchedChunks,
      fetchedBytes: vmStats.fetchedBytes,
      dirtyBlocks: vmStats.dirtyBlocks,
      cowDeltaBytes,
      prompt: st.currentPrompt,
      streaming: Boolean(streamingProbe),
    });
    startLoop(
      st.currentEffectiveWispUrl,
      st.currentMirrorBaseUrl ? new URL(st.currentMirrorBaseUrl) : null,
      !Boolean(gpuSummary),
    );
    restartedLiveVm = true;
  } catch (err) {
    if (stoppedLiveVm && activeBootGen === st.metalBootGen) {
      stopLoop({ disposeCodecPool: true });
    }
    self.postMessage({
      type: "branch-restore-error",
      requestId,
      vmStopped: stoppedLiveVm || !st.running,
      message: err instanceof Error ? err.message : String(err),
    });
  } finally {
    if (streamingProbe?.reader) {
      await streamingProbe.reader.close().catch(() => {});
      streamingProbe.reader = null;
    }
    if (st.snapshotOpOwner === myOpId) {
      st.snapshotOpOwner = 0;
      st.snapshotOpInFlight = false;
    }
    if (!stoppedLiveVm && preStopGen === st.metalBootGen) {
      st.pausedForSnapshot = false;
      flushPendingIngressToWasm();
      if (!restartedLiveVm && st.running && !st.metalPumping) {
        scheduleNextStep(false);
      }
    }
  }
}

export async function deleteBranchSnapshots(msg) {
  const keys = Array.isArray(msg.storageKeys) ? msg.storageKeys : [];
  let removed = 0;
  if (st.currentWorkspaceTag) {
    for (const rawKey of keys) {
      if (typeof rawKey !== "string" || !rawKey) continue;
      const res = await deleteOpfsBranchSnapshot({
        profile: st.currentProfile,
        manifestTag: st.currentWorkspaceTag,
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
