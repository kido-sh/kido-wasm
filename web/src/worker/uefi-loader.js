/* ARM64 UEFI (`QEMU_EFI.fd` / `AAVMF`) + ACPI 6.3 + `etc/ramfb` GOP browser boot loader. */

import { PROD_KL_MIRROR_ORIGIN, assertTrustedKlMirrorBaseUrl } from "../kl-mirror.js";
import { canUseSharedMemory } from "../mips-hud.js";
import {
  ReadOnlyLocalFileDisk,
  createHttpRangeBaseReader,
  createLocalFileBaseReader,
  openOpfsSyncDisk,
} from "../opfs-sync-disk.js";
import { formatBrowserProcessorName } from "../vm-ui-state.js";
import { normalizeWin11Resolution } from "../win11-byo.js";
import { resetJitPoolForNewVm } from "./jit-compiler.js";
import { startLoop, stopLoop } from "./loop.js";
import {
  closeOpfsSyncDisk,
  fetchBinaryWithProgress,
  openSmpExtraOpfsSyncDisk,
  openSmpOpfsSyncDisk,
} from "./opfs-disk.js";
import { RamfbPresenter } from "./ramfb-display.js";
import {
  PROD_ASSETS_ORIGIN,
  copyIntoWasm,
  maxGuestRamMibForLinearPages,
  readLastError,
  readStats,
  safeJoinUrl,
  st,
} from "./state.js";
import { ensureWasm, readSmpTelemetry, spawnSecondaryWorkers } from "./wasm-runtime.js";
import { validateWispUrl } from "./wisp-net.js";

function resolveTrustedFirmwareUrl(rawUrl) {
  if (typeof rawUrl !== "string" || rawUrl.trim().length === 0) return null;
  const parsed = new URL(rawUrl, self.location.href);
  const okOrigin =
    parsed.origin === self.location.origin ||
    (parsed.origin === PROD_ASSETS_ORIGIN && parsed.protocol === "https:");
  if (!okOrigin) {
    throw new Error(`Refusing untrusted UEFI firmware URL: ${parsed.href}`);
  }
  return parsed.href;
}

export async function bootUefi(msg) {
  st.ramPrefetchGeneration++;
  st.jitEnabledByConfig = Boolean(msg.enableJit);
  st.forceSwBcByConfig = Boolean(msg.forceSwBc);
  st.kiritoFeatureOverrides =
    msg.kiritoFeatures && typeof msg.kiritoFeatures === "object" ? msg.kiritoFeatures : null;
  const stopPromise = stopLoop({ disposeCodecPool: true });
  const myBootGen = st.metalBootGen;
  await stopPromise;
  if (myBootGen !== st.metalBootGen) return;
  closeOpfsSyncDisk();

  const tTotal0 = performance.now();
  const targetCpus = Math.max(1, Math.min(16, Math.floor(Number(msg.cpus) || 1)));
  const requestedRamMib = Math.max(512, Math.min(12288, Math.floor(Number(msg.ramMib) || 4096)));
  const wantWasm64 = Boolean(
    (msg.wasm64 !== false || requestedRamMib > 2046) &&
      canUseSharedMemory() &&
      st.wasmRuntimeFeatures.memory64 &&
      (msg.smp64WasmUrl || msg.smp64WasmModule),
  );
  if (!wantWasm64 && requestedRamMib > 2046) {
    throw new Error("Wasm64 shared Memory64 is required for >2 GiB UEFI guests");
  }

  self.postMessage({
    type: "status",
    state: "loading",
    message: `Initializing ${wantWasm64 ? "Wasm64" : "Wasm32"} ARM64 UEFI runtime...`,
  });

  await ensureWasm(
    msg.wasmUrl,
    msg.wasmModule,
    true,
    msg.smpWasmUrl,
    msg.smpWasmModule,
    wantWasm64,
    msg.smp64WasmUrl,
    msg.smp64WasmModule,
  );
  if (myBootGen !== st.metalBootGen) return;
  if (st.wasmExports.vm_configure_cpus) {
    st.wasmExports.vm_configure_cpus((st.wasmIsSmp ? targetCpus : 1) >>> 0);
  }
  const maxGuestRamMib = maxGuestRamMibForLinearPages(
    st.activeSmpMaxMemoryPages,
    st.wasmIsSmp,
    st.wasmIs64,
  );

  let manifest = null;
  let manifestBaseUrl = null;
  if (msg.manifestUrl) {
    const resolvedManifest = new URL(msg.manifestUrl, self.location.href);
    if (resolvedManifest.origin !== self.location.origin) {
      throw new Error(`Refusing cross-origin UEFI manifest: ${resolvedManifest.href}`);
    }
    const mRes = await fetch(resolvedManifest.href, { cache: "no-cache" });
    if (!mRes.ok) {
      throw new Error(`HTTP ${mRes.status} fetching ${resolvedManifest.href}`);
    }
    manifest = await mRes.json();
    manifestBaseUrl = new URL("./", resolvedManifest.href);
  }

  const expectedPflashBytes = (urlStr) =>
    /\/AAVMF_[^/?#]+\.fd(?:[?#]|$)/i.test(String(urlStr || "")) ? 64 * 1024 * 1024 : 0;

  const readAsset = async (fileObj, explicitUrl, manifestRelPath, label) => {
    if (fileObj instanceof Uint8Array) return fileObj;
    if (fileObj && typeof fileObj.arrayBuffer === "function") {
      return new Uint8Array(await fileObj.arrayBuffer());
    }
    if (explicitUrl) {
      const trusted = resolveTrustedFirmwareUrl(explicitUrl);
      const r = await fetchBinaryWithProgress(trusted, null, expectedPflashBytes(trusted), label);
      return r.bytes;
    }
    if (manifestRelPath && manifestBaseUrl) {
      const url = safeJoinUrl(manifestBaseUrl, manifestRelPath);
      const r = await fetchBinaryWithProgress(url, null, expectedPflashBytes(url), label);
      return r.bytes;
    }
    return null;
  };

  let manifestFwPath = manifest?.firmwarePath || "QEMU_EFI.fd";
  let manifestVarsPath = manifest?.varsPath || null;
  if (!msg.firmwareUrl && !msg.firmwareFile && msg.resolution && manifest?.firmwarePath) {
    const preset = normalizeWin11Resolution(msg.resolution);
    const slash = manifest.firmwarePath.lastIndexOf("/");
    const dir = slash >= 0 ? manifest.firmwarePath.slice(0, slash + 1) : "";
    manifestFwPath = `${dir}${preset.firmwareFile}`;
    manifestVarsPath = `${dir}${preset.varsFile}`;
  }

  const tDl0 = performance.now();
  const fwBytes = await readAsset(
    msg.firmwareFile,
    msg.firmwareUrl || null,
    manifestFwPath,
    "Loading EDK2 ARM64 UEFI firmware",
  );
  if (!fwBytes || fwBytes.byteLength === 0) {
    throw new Error("UEFI boot requires an ARM64 UEFI firmware image (QEMU_EFI.fd / AAVMF_CODE.fd)");
  }
  const varsBytes = await readAsset(
    msg.varsFile,
    msg.varsUrl || null,
    manifestVarsPath,
    "Loading UEFI NVRAM vars",
  );
  const downloadMs = performance.now() - tDl0;
  if (myBootGen !== st.metalBootGen) return;

  const diskFile = msg.diskFile || null;
  const diskUrl =
    !diskFile && manifest?.diskPath && manifestBaseUrl
      ? safeJoinUrl(manifestBaseUrl, manifest.diskPath)
      : null;
  let diskBytes = Math.floor(
    Number(diskFile ? diskFile.size : msg.diskBytes || manifest?.diskBytes || 0),
  );
  if (!diskBytes && diskUrl) {
    const headRes = await fetch(diskUrl, { method: "HEAD", cache: "no-cache" });
    if (headRes.ok) {
      diskBytes = Math.floor(Number(headRes.headers.get("content-length") || 0));
    }
  }
  const diskReadOnly = Boolean(msg.diskReadOnly ?? manifest?.diskReadOnly ?? false);
  const diskBlockSize = Math.floor(Number(msg.blockSize || manifest?.blockSize || 512));
  const directLocalFile = Boolean(msg.directLocalFile && diskFile && diskReadOnly);

  if (diskBytes >= 512) {
    self.postMessage({
      type: "status",
      state: "loading",
      message: directLocalFile
        ? `Mounting local image (${(diskBytes / 1024 ** 3).toFixed(1)} GB)...`
        : `Mounting ${(diskBytes / 1024 ** 3).toFixed(1)} GiB OPFS SyncAccessHandle disk...`,
    });
    const opfsFileName =
      (typeof msg.opfsDiskName === "string" && msg.opfsDiskName) ||
      (typeof manifest?.opfsDiskName === "string" && manifest.opfsDiskName) ||
      "uefi-win11-disk.img";
    const wantResetDisk =
      typeof msg.resetDisk === "boolean"
        ? msg.resetDisk
        : manifest?.resetDisk === true;
    if (st.wasmIsSmp && canUseSharedMemory()) {
      st.opfsSyncDisk = await openSmpOpfsSyncDisk({
        fileName: opfsFileName,
        totalBytes: diskBytes,
        readOnly: diskReadOnly,
        diskFile,
        diskUrl,
        reset: wantResetDisk,
        directLocalFile,
      });
    } else if (directLocalFile) {
      st.opfsSyncDisk = new ReadOnlyLocalFileDisk(diskFile);
    } else {
      const baseReader = diskFile
        ? createLocalFileBaseReader(diskFile)
        : diskUrl
          ? createHttpRangeBaseReader(diskUrl, diskBytes)
          : null;
      st.opfsSyncDisk = await openOpfsSyncDisk({
        fileName: opfsFileName,
        totalBytes: diskBytes,
        readOnly: diskReadOnly,
        baseReader,
        reset: wantResetDisk,
      });
    }
    if (myBootGen !== st.metalBootGen) return;

    const diskRc = st.wasmExports.vm_configure_sync_disk(
      BigInt(diskBytes),
      diskReadOnly ? 1 : 0,
    );
    if (diskRc !== 0) {
      throw new Error(`vm_configure_sync_disk failed: ${readLastError()}`);
    }
  }

  const mountedExtraDisks = [];
  if (Array.isArray(msg.extraDisks) && msg.extraDisks.length > 0) {
    for (const rawSpec of msg.extraDisks) {
      if (!rawSpec || typeof rawSpec !== "object") continue;
      const extraId = Math.floor(Number(rawSpec.diskId || 0));
      const extraFile = rawSpec.diskFile || null;
      const extraUrl =
        !extraFile && rawSpec.diskPath && manifestBaseUrl
          ? safeJoinUrl(manifestBaseUrl, rawSpec.diskPath)
          : null;
      const extraBytes = Math.floor(Number(extraFile ? extraFile.size : rawSpec.totalBytes || 0));
      const extraRo = Boolean(rawSpec.readOnly);
      const extraBlockSize = Math.floor(Number(rawSpec.blockSize || (extraRo ? 2048 : 512)));
      const extraDirect = Boolean(rawSpec.directLocalFile && extraFile && extraRo);
      if (extraId < 1 || extraBytes < 512) continue;

      if (st.wasmIsSmp && canUseSharedMemory()) {
        await openSmpExtraOpfsSyncDisk({
          diskId: extraId,
          fileName: rawSpec.fileName || `uefi-extra-${extraId}.img`,
          totalBytes: extraBytes,
          readOnly: extraRo,
          diskFile: extraFile,
          diskUrl: extraUrl,
          reset: Boolean(rawSpec.reset),
          directLocalFile: extraDirect,
        });
      } else if (extraDirect) {
        st.opfsExtraDisks.set(extraId >>> 0, new ReadOnlyLocalFileDisk(extraFile));
      } else {
        const baseReader = extraFile
          ? createLocalFileBaseReader(extraFile)
          : extraUrl
            ? createHttpRangeBaseReader(extraUrl, extraBytes)
            : null;
        const diskObj = await openOpfsSyncDisk({
          fileName: rawSpec.fileName || `uefi-extra-${extraId}.img`,
          totalBytes: extraBytes,
          readOnly: extraRo,
          baseReader,
          reset: Boolean(rawSpec.reset),
        });
        st.opfsExtraDisks.set(extraId >>> 0, diskObj);
      }
      if (myBootGen !== st.metalBootGen) return;
      mountedExtraDisks.push({
        diskId: extraId >>> 0,
        totalBytes: extraBytes,
        readOnly: extraRo,
        blockSize: extraBlockSize,
      });
    }
  }

  st.currentGuestName = manifest?.guestName || msg.guestName || "Windows 11 ARM64 (UEFI)";
  st.currentGuestArch = "arm64";
  st.currentPrompt = manifest?.prompt || msg.prompt || "Shell> ";
  st.bootMode = "cold";
  st.uefiMode = true;
  if (!st.ramfbPresenter) {
    st.ramfbPresenter = new RamfbPresenter();
  } else {
    st.ramfbPresenter.reset();
  }

  self.postMessage({
    type: "status",
    state: "cold",
    mode: "cold",
    numVcpus: targetCpus,
    smpMode: Boolean(st.wasmIsSmp && targetCpus > 1),
    message: `Booting ${st.currentGuestName} (${requestedRamMib} MiB Wasm64)...`,
  });

  const tBoot0 = performance.now();
  st.wasmExports.vm_uefi_reset();
  if (typeof st.wasmExports.vm_set_uefi_disk_block_size === "function") {
    const bsRc = st.wasmExports.vm_set_uefi_disk_block_size(diskBlockSize >>> 0);
    if (bsRc !== 0) {
      throw new Error(`vm_set_uefi_disk_block_size failed: ${readLastError()}`);
    }
  }
  if (mountedExtraDisks.length > 0 && typeof st.wasmExports.vm_uefi_add_extra_disk === "function") {
    for (const extra of mountedExtraDisks) {
      const rc = st.wasmExports.vm_uefi_add_extra_disk(
        extra.diskId >>> 0,
        BigInt(extra.totalBytes),
        extra.readOnly ? 1 : 0,
        extra.blockSize >>> 0,
      );
      if (rc !== 0) {
        throw new Error(`vm_uefi_add_extra_disk(${extra.diskId}) failed: ${readLastError()}`);
      }
    }
  }

  const loadBlob = (exportFn, bytes, name) => {
    let ptr = 0;
    try {
      ptr = copyIntoWasm(bytes);
      const rc = exportFn(ptr, bytes.byteLength);
      if (rc !== 0) {
        throw new Error(`${name} failed: ${readLastError()}`);
      }
    } finally {
      if (ptr) st.wasmExports.wasm_dealloc(ptr, bytes.byteLength);
    }
  };

  loadBlob(st.wasmExports.vm_load_uefi_firmware, fwBytes, "vm_load_uefi_firmware");
  if (varsBytes && varsBytes.byteLength > 0) {
    loadBlob(st.wasmExports.vm_load_uefi_vars, varsBytes, "vm_load_uefi_vars");
  }
  if (typeof st.wasmExports.vm_set_uefi_processor_name === "function") {
    const rawUa =
      typeof msg.userAgent === "string" && msg.userAgent
        ? msg.userAgent
        : typeof navigator !== "undefined"
          ? navigator.userAgent
          : "";
    const procName =
      typeof msg.processorName === "string" &&
      msg.processorName.trim() &&
      st.wasmIs64 === Boolean(msg.wasm64)
        ? msg.processorName.trim()
        : formatBrowserProcessorName(rawUa, st.wasmIs64);
    const procBytes = new TextEncoder().encode(procName);
    if (procBytes.byteLength > 0) {
      loadBlob(
        st.wasmExports.vm_set_uefi_processor_name,
        procBytes,
        "vm_set_uefi_processor_name",
      );
    }
  }

  const enableNet =
    typeof msg.enableNet === "boolean"
      ? msg.enableNet
      : manifest?.enableNet === true;
  const rawWispUrl =
    msg.wispUrl && msg.wispUrl !== "off"
      ? msg.wispUrl
      : typeof manifest?.wispUrl === "string"
        ? manifest.wispUrl
        : null;
  const validWispUrl = enableNet
    ? validateWispUrl(rawWispUrl, Boolean(msg.allowCustomWispHost))
    : null;
  const mirrorBaseUrl = assertTrustedKlMirrorBaseUrl(
    msg.klMirrorBase || `${PROD_KL_MIRROR_ORIGIN}/`,
    self.location,
  );

  const rngSeed = new Uint8Array(32);
  crypto.getRandomValues(rngSeed);
  let seedPtr = 0;
  try {
    seedPtr = copyIntoWasm(rngSeed);
    const bootRc = st.wasmExports.vm_boot_uefi(
      requestedRamMib >>> 0,
      Math.floor(Date.now() / 1000),
      seedPtr,
      rngSeed.byteLength,
      enableNet ? 1 : 0,
    );
    if (bootRc !== 0) {
      throw new Error(`vm_boot_uefi failed: ${readLastError()}`);
    }
  } finally {
    if (seedPtr) st.wasmExports.wasm_dealloc(seedPtr, rngSeed.byteLength);
  }

  const restoreMs = performance.now() - tBoot0;
  const totalMs = performance.now() - tTotal0;
  resetJitPoolForNewVm();
  st.metalLastResetGen = 0n;
  st.activeVcpus = st.wasmExports.vm_smp_num_vcpus
    ? (st.wasmExports.vm_smp_num_vcpus() >>> 0) || 1
    : 1;
  if (st.activeVcpus > 1) {
    await spawnSecondaryWorkers(st.activeVcpus, myBootGen);
    if (myBootGen !== st.metalBootGen) return;
  }

  const vmStats = readStats();
  const initSmp = st.activeVcpus > 1 ? readSmpTelemetry(performance.now()) : null;

  self.postMessage({
    type: "ready",
    mode: "cold",
    uefi: true,
    guestName: st.currentGuestName,
    guestArch: st.currentGuestArch,
    prompt: st.currentPrompt,
    restoreMs,
    downloadMs,
    totalMs,
    cached: false,
    ramMib: vmStats.ramMib,
    insnCount: vmStats.insnCount,
    wasmMemoryBytes: st.wasmMemory ? st.wasmMemory.buffer.byteLength : 0,
    wasmMemoryMaxPages: st.activeSmpMaxMemoryPages,
    wasm64Mode: st.wasmIs64,
    maxGuestRamMib,
    numVcpus: st.activeVcpus,
    smpMode: Boolean(st.wasmIsSmp && st.activeVcpus > 1),
    smpSnapshotCpus: st.activeVcpus,
    onlineMask: initSmp ? initSmp.onlineMask : 1,
    runningMask: initSmp ? initSmp.runningMask : 0,
    perCpuStates: initSmp ? initSmp.perCpuStates : [2],
    jitTableCapacity: st.jitTableCapacity,
    opfsSyncDiskStats: st.opfsSyncDisk ? st.opfsSyncDisk.getStats() : null,
    netEnabled: enableNet,
    wispUrl: validWispUrl,
    metalInfo: null,
    hasMetal3dDemo: false,
  });
  startLoop(validWispUrl, mirrorBaseUrl);
}
