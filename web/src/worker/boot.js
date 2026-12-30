/* Manifest-driven instant/cold VM boot orchestration. */

import { PROD_KL_MIRROR_ORIGIN, assertTrustedKlMirrorBaseUrl, isLoopbackHost } from "../kl-mirror.js";
import {
  canUseSharedMemory,
  listSmpSnapshotCpus,
  resolveSmpSnapshot,
  selectBootStrategy,
} from "../mips-hud.js";
import {
  clearOpfsBranches,
  clearOpfsWorkspace,
  normalizeWsProfile,
  probeOpfsWorkspace,
} from "../opfs-workspace.js";
import { selectWasm64SnapshotEntry, toPtr } from "../wasm64-abi.js";
import { resetJitPoolForNewVm } from "./jit-compiler.js";
import {
  armColdAutoCommand,
  setJitCompilePaused,
  startLoop,
  stopLoop,
} from "./loop.js";
import { getMetalCapabilitySnapshot, initWebGpuMetal, prewarmWebGpuBridge } from "./metal-host.js";
import { configureDiskFromManifest, fetchBinaryWithProgress } from "./opfs-disk.js";
import {
  restoreOpfsStreamingSnapshotInternal,
  restoreSnapshotBytesInternal,
} from "./snapshot.js";
import {
  RAM_CHUNK_TEMPLATE_RE,
  assertTrustedAssetsBaseUrl,
  canUseRawSnapshotCache,
  copyIntoWasm,
  hashTagHex,
  maxGuestRamMibForLinearPages,
  maxRawSnapshotCacheBytes,
  readLastError,
  readStats,
  safeJoinUrl,
  sanitizeCacheTag,
  st,
  textEncoder,
} from "./state.js";
import {
  ensureWasm,
  readRamCasTablesFromWasm,
  readSmpTelemetry,
  spawnSecondaryWorkers,
  startRamPrefetchLoop,
} from "./wasm-runtime.js";
import { validateWispUrl } from "./wisp-net.js";

export async function bootVm(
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
  rawWantWasm64 = false,
  rawSmp64WasmUrl = null,
  precompiledSmp64Wasm = null,
) {
  st.ramPrefetchGeneration++;
  st.jitEnabledByConfig = Boolean(rawEnableJit);
  st.forceSwBcByConfig = Boolean(rawForceSwBc);
  st.kiritoFeatureOverrides =
    rawKiritoFeatures && typeof rawKiritoFeatures === "object" ? rawKiritoFeatures : null;
  const stopPromise = stopLoop({ disposeCodecPool: true });
  const myBootGen = st.metalBootGen;
  await stopPromise;
  if (myBootGen !== st.metalBootGen) return;
  st.bootMode = mode;
  st.currentProfile = normalizeWsProfile(rawProfile);
  st.requestedVcpus = Math.max(1, Math.min(16, Math.floor(Number(rawCpus) || 1)));
  const requestedRamMib = Math.max(512, Math.min(12288, Math.floor(Number(rawRamMib) || 512)));
  const wantWasm64 = Boolean(
    (rawWantWasm64 || requestedRamMib > 2046) &&
      canUseSharedMemory() &&
      st.wasmRuntimeFeatures.memory64 &&
      (rawSmp64WasmUrl || precompiledSmp64Wasm),
  );

  const baseUrl = assertTrustedAssetsBaseUrl(rawAssetsBase);
  const mirrorBaseUrl = assertTrustedKlMirrorBaseUrl(
    rawKlMirrorBase || `${PROD_KL_MIRROR_ORIGIN}/`,
    self.location,
  );
  const tTotal0 = performance.now();
  self.postMessage({
    type: "status",
    state: "loading",
    message: mode === "instant" ? "Fetching Darwin manifest..." : `Preparing ${st.requestedVcpus}-vCPU cold boot...`,
  });

  const baseTag = sanitizeCacheTag(baseUrl.pathname);

  // Overlap WebGPU adapter/device probe, Wasm instantiation, OPFS handles, and SWR manifest load at t=0!
  const earlyWantSmp =
    canUseSharedMemory() &&
    (rawCpuSelection === "auto" ||
      st.requestedVcpus > 1 ||
      Boolean(rawSmpWasmUrl || precompiledSmpWasm));
  const webGpuPrewarmPromise = prewarmWebGpuBridge();
  const earlyWasmPromise = ensureWasm(
    rawWasmUrl,
    precompiledWasm,
    earlyWantSmp,
    rawSmpWasmUrl,
    precompiledSmpWasm,
    wantWasm64,
    rawSmp64WasmUrl,
    precompiledSmp64Wasm,
  );
  const bootCacheOpenPromise = st.opfsBootCache.open();
  const ramCasOpenPromise = st.ramCasPool.open();

  const cleanupPromise = resetWorkspace
    ? Promise.all([
        clearOpfsWorkspace({ profile: st.currentProfile }),
        clearOpfsBranches({ profile: st.currentProfile }),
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
  if (myBootGen !== st.metalBootGen) return;

  if (!resetWorkspace && mode === "instant") {
    const swr = await st.opfsBootCache.readCachedManifests(baseTag);
    if (myBootGen !== st.metalBootGen) return;
    if (swr && swr.manifest && swr.diskManifest) {
      manifest = swr.manifest;
      diskManifest = swr.diskManifest;
      diskManifestEtag = swr.diskManifestEtag || "";
      usedSwrManifest = true;
      // Revalidate strictly in the background for the NEXT boot (SWR pinned to next boot only).
      void fetchFreshManifests()
        .then((fresh) => st.opfsBootCache.writeCachedManifests(baseTag, fresh))
        .catch(() => {});
    }
  }

  if (!manifest || !diskManifest) {
    const fresh = await fetchFreshManifests();
    if (myBootGen !== st.metalBootGen) return;
    manifest = fresh.manifest;
    diskManifest = fresh.diskManifest;
    diskManifestEtag = fresh.diskManifestEtag;
    void st.opfsBootCache.writeCachedManifests(baseTag, fresh);
  }

  await cleanupPromise;
  if (myBootGen !== st.metalBootGen) return;

  const strategy = selectBootStrategy({
    requestedMode: mode,
    cpuSelection: rawCpuSelection,
    requestedVcpus: st.requestedVcpus,
    sabAvailable: canUseSharedMemory(),
    smpSnapshot: manifest.smpSnapshot || null,
    smpSnapshots: manifest.smpSnapshots || null,
  });
  let effectiveMode = strategy.effectiveMode;
  let snapshotKind = strategy.snapshotKind;
  let targetCpus = strategy.configureCpus;
  st.bootMode = effectiveMode;

  await earlyWasmPromise;
  if (myBootGen !== st.metalBootGen) return;
  if (!st.wasmExports) {
    await ensureWasm(
      rawWasmUrl,
      precompiledWasm,
      strategy.wantSmpWasm,
      rawSmpWasmUrl,
      precompiledSmpWasm,
      wantWasm64,
      rawSmp64WasmUrl,
      precompiledSmp64Wasm,
    );
    if (myBootGen !== st.metalBootGen) return;
  }
  if (!st.wasmIsSmp) {
    if (snapshotKind === "smp") {
      snapshotKind = "single";
    }
    targetCpus = 1;
  }
  if (st.wasmExports.vm_configure_cpus) {
    st.wasmExports.vm_configure_cpus(targetCpus >>> 0);
  }
  const maxGuestRamMib = maxGuestRamMibForLinearPages(
    st.activeSmpMaxMemoryPages,
    st.wasmIsSmp,
    st.wasmIs64,
  );
  st.ramBaseUrl = baseUrl;
  if (
    typeof manifest.ramChunksTemplate === "string" &&
    RAM_CHUNK_TEMPLATE_RE.test(manifest.ramChunksTemplate)
  ) {
    st.ramChunkTemplate = manifest.ramChunksTemplate;
  } else {
    st.ramChunkTemplate = "ram-chunks/{hash}.bin";
  }

  // Discover available RAM tiers in manifest (full ramSnapshots, wasm64Snapshots, optional lazySnapshots, default).
  const fullRamMap =
    manifest.ramSnapshots && typeof manifest.ramSnapshots === "object"
      ? manifest.ramSnapshots
      : null;
  const wasm64RamMap =
    manifest.wasm64Snapshots && typeof manifest.wasm64Snapshots === "object"
      ? manifest.wasm64Snapshots
      : null;
  const lazyMap =
    manifest.lazySnapshots && typeof manifest.lazySnapshots === "object"
      ? manifest.lazySnapshots
      : null;
  const availRamSet = new Set([Math.floor(Number(manifest.guest?.ramMib || 512))]);
  for (const map of [fullRamMap, wasm64RamMap, lazyMap]) {
    if (!map) continue;
    for (const entry of Object.values(map)) {
      const r = Math.floor(Number(entry?.ramMib || 0));
      if (r >= 512 && r <= maxGuestRamMib) availRamSet.add(r);
    }
  }
  if (manifest.wasm64Snapshot && typeof manifest.wasm64Snapshot.path === "string") {
    const r = Math.floor(Number(manifest.wasm64Snapshot.ramMib || 0));
    if (r >= 512 && r <= maxGuestRamMib) availRamSet.add(r);
  }
  const availableRamMibs = Array.from(availRamSet).sort((a, b) => a - b);
  const isAutoCpu = rawCpuSelection === "auto" || rawCpuSelection == null;
  let effectiveRamMib = Math.min(requestedRamMib, maxGuestRamMib);
  let wasm64SnapEntry = null;
  if (effectiveMode === "instant" && st.wasmIs64 && effectiveRamMib > 2046) {
    wasm64SnapEntry = selectWasm64SnapshotEntry({
      manifest,
      requestedRamMib: effectiveRamMib,
      targetCpus,
      isAuto: isAutoCpu,
    });
    if (wasm64SnapEntry) {
      targetCpus = wasm64SnapEntry.cpus;
      snapshotKind = targetCpus > 1 ? "smp" : "single";
      if (st.wasmExports.vm_configure_cpus) {
        st.wasmExports.vm_configure_cpus(targetCpus >>> 0);
      }
    } else if (manifest.coldBoot && typeof manifest.coldBoot.kernelPath === "string") {
      // No pre-baked >2 GiB snapshot exists yet; cold-boot Darwin directly with the requested >2 GiB RAM!
      effectiveMode = "cold";
      st.bootMode = "cold";
      snapshotKind = null;
    } else {
      // No coldBoot assets available; fall back gracefully to an existing instant snapshot.
      effectiveRamMib = availableRamMibs[0] || 512;
    }
  } else if (!availRamSet.has(effectiveRamMib)) {
    if (requestedRamMib > 2046 && st.wasmIs64 && manifest.coldBoot && typeof manifest.coldBoot.kernelPath === "string") {
      effectiveMode = "cold";
      st.bootMode = "cold";
      snapshotKind = null;
    } else {
      effectiveRamMib = availableRamMibs[0] || 512;
    }
  }

  const matchedSmpSnap = resolveSmpSnapshot({
    smpSnapshot: manifest.smpSnapshot || null,
    smpSnapshots: manifest.smpSnapshots || null,
    requestedVcpus: targetCpus,
    isAuto: isAutoCpu,
  });
  const configKey = `${effectiveRamMib}m-${targetCpus}c`;
  const fullRamEntry =
    wasm64SnapEntry ||
    (effectiveMode === "instant" &&
    fullRamMap &&
    fullRamMap[configKey] &&
    typeof fullRamMap[configKey].path === "string"
      ? fullRamMap[configKey]
      : null);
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
  st.currentWorkspaceTag = hashTagHex(wsTagIdentity);

  let openedWsReader = null;
  let aborted = false;
  let preloadedWs = null;
  try {
    [, , preloadedWs] = await Promise.all([
      configureDiskFromManifest(diskManifest, baseUrl, diskManifestEtag),
      webGpuPrewarmPromise.then(() => initWebGpuMetal()),
      effectiveMode === "instant"
        ? probeOpfsWorkspace({
            profile: st.currentProfile,
            manifestTag: st.currentWorkspaceTag,
            keepReaderOpen: !resetWorkspace,
          }).then((res) => {
            if (aborted) {
              if (res?.reader) {
                void res.reader.close().catch(() => {});
              }
              return null;
            }
            openedWsReader = res?.reader || null;
            return res;
          })
        : Promise.resolve(null),
      ramCasOpenPromise,
    ]);
  } catch (err) {
    aborted = true;
    if (openedWsReader) {
      await openedWsReader.close().catch(() => {});
    }
    throw err;
  }
  if (myBootGen !== st.metalBootGen) {
    if (preloadedWs?.reader) {
      await preloadedWs.reader.close().catch(() => {});
    }
    return;
  }
  st.metalLastResetGen = 0n;
  let effectiveWispUrl = null;
  if (explicitWispUrl !== "off") {
    const manifestWisp = isLoopbackHost(self.location.hostname)
      ? null
      : validateWispUrl(manifest.wispUrl, true);
    const queryWisp = validateWispUrl(explicitWispUrl, false);
    effectiveWispUrl = queryWisp || manifestWisp || null;
  }

  st.currentAssetsBase = baseUrl.href;
  st.currentDiskManifest = diskManifest;
  st.currentGuestName = manifest.guest?.name || "Darwin 25.5.0";
  st.currentGuestArch = manifest.guest?.arch || "arm64";
  st.currentPrompt = selectedSnap?.prompt || manifest.snapshot?.prompt || "# ";
  st.currentEffectiveWispUrl = effectiveWispUrl;
  st.currentMirrorBaseUrl = mirrorBaseUrl.href;
  const hasMetal3dDemo = Boolean(manifest?.demos?.metal3d);

  if (effectiveMode === "instant") {
    const snap = selectedSnap;
    if (!snap || typeof snap.path !== "string") {
      if (preloadedWs?.reader) {
        await preloadedWs.reader.close().catch(() => {});
      }
      throw new Error("manifest.json missing snapshot metadata");
    }
    const snapUrl = safeJoinUrl(baseUrl, snap.path);
    const verTag = sanitizeCacheTag(snap.sha256 || `${snap.bytes}-${snap.compression}`);
    const cacheKey = `snap-${baseTag}-${kindTag}-${verTag}.kwsn`;

    // Check OPFS for a saved Private Darwin Workspace before downloading stock snapshot.
    const ws = preloadedWs || { found: false, available: false, readMs: 0 };
    const wsProfile = st.currentProfile;
    const workspaceAvailable = Boolean(ws.available);
    const runBootSnapshotRestore = async (fn) => {
      const myOpId = ++st.snapshotOpSeq;
      st.snapshotOpOwner = myOpId;
      st.snapshotOpInFlight = true;
      try {
        return await fn();
      } finally {
        if (st.snapshotOpOwner === myOpId) {
          st.snapshotOpOwner = 0;
          st.snapshotOpInFlight = false;
        }
      }
    };
    let resumedWorkspace = null;
    if (!resetWorkspace && ws.found && (ws.streaming || ws.bytes)) {
      self.postMessage({
        type: "status",
        state: "loading",
        message: "Resuming Private Darwin from local OPFS...",
      });
      const tWsRestore0 = performance.now();
      const openReader = ws.reader || null;
      ws.reader = null;
      try {
        const restoreRes = await runBootSnapshotRestore(() =>
          ws.streaming
            ? restoreOpfsStreamingSnapshotInternal(ws.dir, ws.fileName, myBootGen, openReader)
            : restoreSnapshotBytesInternal(ws.bytes, myBootGen),
        );
        if (restoreRes.cancelled || !restoreRes.restored || myBootGen !== st.metalBootGen) return;
        const gpuSummary = restoreRes.gpuSummary;
        const wsRestoreOnlyMs = performance.now() - tWsRestore0;
        resumedWorkspace = {
          bytesLen: ws.streaming ? ws.size : ws.bytes.byteLength,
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
        if (myBootGen !== st.metalBootGen) return;
        console.warn("[kido-opfs] saved workspace restore failed; falling back to stock:", wsErr);
        // Only evict persisted workspace on verified format/CRC corruption, never on
        // transient I/O, lock-busy, OOM, cancellation, or concurrent pool disposal.
        if (wsErr?.isCorruption === true) {
          await clearOpfsWorkspace({ profile: wsProfile });
        }
        if (myBootGen !== st.metalBootGen) return;
        if (st.metalBridge && !st.metalBridge.isLost()) {
          await st.metalBridge.waitQueue().catch(() => {});
          if (myBootGen !== st.metalBootGen) return;
          st.metalBridge.reset();
        }
        resumedWorkspace = null;
      }
    } else if (ws.reader) {
      await ws.reader.close().catch(() => {});
      ws.reader = null;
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
      let bootBytes = await st.ramCasPool.readBootBundle(bootCacheKey);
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
        if (myBootGen !== st.metalBootGen) return;
        bootBytes = dl.bytes;
        cached = dl.cached;
        void st.ramCasPool.writeBootBundle(bootCacheKey, bootBytes);
      }
      if (myBootGen !== st.metalBootGen) return;
      downloadMs = performance.now() - tDl0;
      snapBytesLen = bootBytes.byteLength;

      self.postMessage({
        type: "status",
        state: "loading",
        message: `Restoring ${targetCpus}c Darwin hot working set...`,
      });
      const tRestore0 = performance.now();
      const lazyRes = await runBootSnapshotRestore(() =>
        restoreSnapshotBytesInternal(bootBytes, myBootGen),
      );
      if (lazyRes.cancelled || !lazyRes.restored || myBootGen !== st.metalBootGen) return;
      const casTables = readRamCasTablesFromWasm();
      lazyMissingEntries = casTables.missingEntries;
      restoreMs = performance.now() - tRestore0;
    } else {
      const allowRawCache = canUseRawSnapshotCache();
      const rawCacheMaxBytes = maxRawSnapshotCacheBytes();
      const rawCacheKey = `${baseTag}-${kindTag}-${verTag}`;
      const tDl0 = performance.now();
      let rawHit = allowRawCache
        ? await st.opfsBootCache.readRawSnapshot(rawCacheKey, rawCacheMaxBytes)
        : null;
      if (myBootGen !== st.metalBootGen) return;

      const hadRawHit = Boolean(rawHit && rawHit.bytes);
      let restoredFromRaw = false;
      if (rawHit && rawHit.bytes && canUseRawSnapshotCache(rawHit.bytes.byteLength)) {
        snapBytesLen = rawHit.bytes.byteLength;
        downloadMs = rawHit.readMs;
        cached = true;
        self.postMessage({
          type: "status",
          state: "loading",
          message:
            snapshotKind === "smp"
              ? `Restoring ${smpSnapshotCpus}-vCPU Darwin memory...`
              : "Restoring Darwin memory...",
        });
        const tRestore0 = performance.now();
        try {
          const rawRes = await runBootSnapshotRestore(() =>
            restoreSnapshotBytesInternal(rawHit.bytes, myBootGen),
          );
          if (rawRes.cancelled || !rawRes.restored || myBootGen !== st.metalBootGen) return;
          restoreMs = performance.now() - tRestore0;
          restoredFromRaw = true;
        } catch {
          if (myBootGen !== st.metalBootGen) return;
          // Evict failed raw cache entry and fall back cleanly to the compressed snapshot.
          await st.opfsBootCache.deleteRawSnapshot(rawCacheKey);
        }
      } else if (rawHit && rawHit.bytes) {
        await st.opfsBootCache.deleteRawSnapshot(rawCacheKey);
      }
      rawHit = null;

      if (!restoredFromRaw) {
        const progressLabel =
          snapshotKind === "smp"
            ? `Loading ${smpSnapshotCpus}-vCPU Darwin snapshot`
            : "Loading Darwin snapshot";
        const tFallbackDl0 = performance.now();
        const dl = await fetchBinaryWithProgress(
          snapUrl,
          cacheKey,
          Number(snap.bytes || 0),
          progressLabel,
          { awaitCacheWrite: !allowRawCache },
        );
        if (myBootGen !== st.metalBootGen) return;
        downloadMs = performance.now() - (hadRawHit ? tFallbackDl0 : tDl0);
        cached = dl.cached;
        let snapBytes = dl.bytes;
        snapBytesLen = snapBytes.byteLength;
        // Schedule background transactional raw-sparse transcode only when linear memory
        // and host RAM have sufficient headroom (never on mobile/1 GiB capped browsers
        // or after a raw-cache restore failure).
        if (allowRawCache && !hadRawHit) {
          pendingRawCacheJob = { key: rawCacheKey, compressedBytes: dl.bytes };
        }

        self.postMessage({
          type: "status",
          state: "loading",
          message:
            snapshotKind === "smp"
              ? `Restoring ${smpSnapshotCpus}-vCPU Darwin memory...`
              : "Restoring Darwin memory...",
        });

        const tRestore0 = performance.now();
        const dlRes = await runBootSnapshotRestore(() =>
          restoreSnapshotBytesInternal(snapBytes, myBootGen),
        );
        snapBytes = null;
        if (dlRes.cancelled || !dlRes.restored || myBootGen !== st.metalBootGen) return;
        restoreMs = performance.now() - tRestore0;
      }
    }

    const totalMs = performance.now() - tTotal0;
    resetJitPoolForNewVm();
    setJitCompilePaused(true);
    st.activeVcpus = st.wasmExports.vm_smp_num_vcpus ? (st.wasmExports.vm_smp_num_vcpus() >>> 0) || 1 : 1;
    if (st.activeVcpus > 1) {
      await spawnSecondaryWorkers(st.activeVcpus, myBootGen);
      if (myBootGen !== st.metalBootGen) return;
    }
    const vmStats = readStats();
    const initSmp = st.activeVcpus > 1 ? readSmpTelemetry(performance.now()) : null;

    self.postMessage({
      type: "ready",
      mode: "instant",
      guestName: st.currentGuestName,
      guestArch: st.currentGuestArch,
      prompt: st.currentPrompt,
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
      ramMib: vmStats.ramMib,
      insnCount: vmStats.insnCount,
      dirtyBlocks: vmStats.dirtyBlocks,
      wasmMemoryBytes: st.wasmMemory ? st.wasmMemory.buffer.byteLength : 0,
      wasmMemoryMaxPages: st.activeSmpMaxMemoryPages,
      wasm64Mode: st.wasmIs64,
      numVcpus: st.activeVcpus,
      smpMode: Boolean(st.wasmIsSmp && st.activeVcpus > 1),
      smpSnapshotCpus,
      smpSnapshotCpusList,
      maxGuestRamMib,
      availableRamMibs,
      lazyBoot: usingLazySnap,
      lazyColdChunks: lazyMissingEntries.length,
      onlineMask: initSmp ? initSmp.onlineMask : 1,
      runningMask: initSmp ? initSmp.runningMask : 0,
      perCpuStates: initSmp ? initSmp.perCpuStates : [2],
      jitTableCapacity: st.jitTableCapacity,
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
    if (pendingRawCacheJob && st.wasmExports?.vm_transcode_snapshot_raw) {
      const job = pendingRawCacheJob;
      setTimeout(() => {
        if (!st.running || myBootGen !== st.metalBootGen || st.pausedForSnapshot || !st.wasmExports) return;
        void (async () => {
          let srcPtr = 0;
          try {
            srcPtr = copyIntoWasm(job.compressedBytes);
            const rc = st.wasmExports.vm_transcode_snapshot_raw(
              srcPtr,
              job.compressedBytes.byteLength,
            ) | 0;
            if (rc !== 0) return;
            const chunkCount = toPtr(st.wasmExports.vm_snapshot_chunk_count());
            let totalRawBytes = 0;
            for (let ci = 0; ci < chunkCount; ci++) {
              totalRawBytes += toPtr(st.wasmExports.vm_snapshot_chunk_len(ci));
            }
            if (!canUseRawSnapshotCache(totalRawBytes)) {
              st.wasmExports.vm_snapshot_clear?.();
              return;
            }
            const rawChunks = [];
            for (let ci = 0; ci < chunkCount; ci++) {
              const cPtr = toPtr(st.wasmExports.vm_snapshot_chunk_ptr(ci));
              const cLen = toPtr(st.wasmExports.vm_snapshot_chunk_len(ci));
              if (cPtr && cLen > 0) {
                const copy = new Uint8Array(cLen);
                copy.set(new Uint8Array(st.wasmMemory.buffer, cPtr, cLen));
                rawChunks.push(copy);
              }
            }
            st.wasmExports.vm_snapshot_clear?.();
            if (rawChunks.length > 0 && myBootGen === st.metalBootGen) {
              await st.opfsBootCache.writeRawSnapshotChunks(job.key, rawChunks);
            }
          } catch {
            // Best-effort background OPFS cache population.
          } finally {
            if (srcPtr && st.wasmExports?.wasm_dealloc) {
              st.wasmExports.wasm_dealloc(srcPtr, job.compressedBytes.byteLength);
            }
            st.wasmExports?.vm_snapshot_clear?.();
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
  st.currentWorkspaceTag = hashTagHex(coldWsIdentity);
  const cb = manifest.coldBoot;
  if (!cb || typeof cb.kernelPath !== "string" || typeof cb.initrdPath !== "string") {
    throw new Error("manifest.json does not include valid coldBoot assets");
  }
  self.postMessage({
    type: "status",
    state: "cold",
    mode: "cold",
    numVcpus: targetCpus,
    smpMode: Boolean(st.wasmIsSmp && targetCpus > 1),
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
  if (myBootGen !== st.metalBootGen) return;
  if (!kernelRes.ok) {
    throw new Error(`HTTP ${kernelRes.status} fetching kernel`);
  }
  const kernelBytes = new Uint8Array(await kernelRes.arrayBuffer());
  if (myBootGen !== st.metalBootGen) return;
  const initrdBytes = initrdResult.bytes;
  const downloadMs = performance.now() - tDl0;

  self.postMessage({
    type: "status",
    state: "cold",
    mode: "cold",
    numVcpus: targetCpus,
    smpMode: Boolean(st.wasmIsSmp && targetCpus > 1),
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
    const coldRamMib = Math.max(
      64,
      Math.min(
        maxGuestRamMib,
        requestedRamMib > 512 ? requestedRamMib : Math.floor(Number(cb.ramMib || 512)),
      ),
    );
    const rc = st.wasmExports.vm_cold_boot(
      coldRamMib >>> 0,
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
    if (kPtr) st.wasmExports.wasm_dealloc(kPtr, kernelBytes.byteLength);
    if (iPtr) st.wasmExports.wasm_dealloc(iPtr, initrdBytes.byteLength);
    if (bPtr) st.wasmExports.wasm_dealloc(bPtr, bootArgsBytes.byteLength);
    if (rPtr) st.wasmExports.wasm_dealloc(rPtr, rngSeed.byteLength);
  }
  const restoreMs = performance.now() - tInit0;
  const totalMs = performance.now() - tTotal0;
  resetJitPoolForNewVm();
  st.metalLastResetGen = st.wasmExports.vm_metal_reset_gen ? st.wasmExports.vm_metal_reset_gen() : 0n;
  st.activeVcpus = st.wasmExports.vm_smp_num_vcpus ? (st.wasmExports.vm_smp_num_vcpus() >>> 0) || 1 : 1;
  if (st.activeVcpus > 1) {
    await spawnSecondaryWorkers(st.activeVcpus, myBootGen);
    if (myBootGen !== st.metalBootGen) return;
  }
  const vmStats = readStats();
  const initSmp = st.activeVcpus > 1 ? readSmpTelemetry(performance.now()) : null;

  self.postMessage({
    type: "ready",
    mode: "cold",
    guestName: st.currentGuestName,
    guestArch: st.currentGuestArch,
    prompt: st.currentPrompt,
    restoreMs,
    downloadMs,
    totalMs,
    cached: initrdResult.cached,
    ramMib: vmStats.ramMib,
    insnCount: vmStats.insnCount,
    wasmMemoryBytes: st.wasmMemory ? st.wasmMemory.buffer.byteLength : 0,
    wasmMemoryMaxPages: st.activeSmpMaxMemoryPages,
    wasm64Mode: st.wasmIs64,
    maxGuestRamMib,
    numVcpus: st.activeVcpus,
    smpMode: Boolean(st.wasmIsSmp && st.activeVcpus > 1),
    smpSnapshotCpus,
    onlineMask: initSmp ? initSmp.onlineMask : 1,
    runningMask: initSmp ? initSmp.runningMask : 0,
    perCpuStates: initSmp ? initSmp.perCpuStates : [2],
    jitTableCapacity: st.jitTableCapacity,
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
