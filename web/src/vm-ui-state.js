export const FORK_TOOLTIP_DEFAULT =
  "Clone live VM 1 into a second browser worker. Playground caps at 2 VMs for tab RAM, while native kido fork scales with OS copy-on-write.";

export const FORK_TOOLTIP_CAP_REACHED =
  "Browser limit: 2 VMs active. Close VM 2 to fork again.";

export const CHROME_WEBGPU_FLAG_URL = "chrome://flags/#enable-unsafe-webgpu";

export const PLAYGROUND_PROFILE = Object.freeze({
  MINIMAL: "minimal",
  EMLX: "emlx",
  WIN11: "win11",
});

export const EMLX_DEMO_CHIPS = Object.freeze([
  Object.freeze({
    id: "microgpt",
    label: "MicroGPT",
    cmd: 'PlayDemo.gpt("To be, or ")',
    title: 'Run PlayDemo.gpt("To be, or ") in live IEx',
  }),
  Object.freeze({
    id: "autodiff",
    label: "Autodiff Training",
    cmd: "PlayDemo.train_spiral()",
    title: "Run PlayDemo.train_spiral() in live IEx",
  }),
  Object.freeze({
    id: "fractal",
    label: "Nx GPU Fractal",
    cmd: "PlayDemo.julia()",
    title: "Run PlayDemo.julia() in live IEx",
  }),
  Object.freeze({
    id: "svd",
    label: "Accelerate SVD",
    cmd: "PlayDemo.svd()",
    title: "Run PlayDemo.svd() in live IEx",
  }),
]);

export const METAL_3D_DEMO_CHIP = Object.freeze({
  id: "metal-3d",
  label: "Metal 3D",
  cmd: "/usr/local/bin/kido-metal-3d --frames 180",
  title: "Render a live 3D Darwin QuartzCore (CAMetalLayer) + Metal scene on WebGPU",
});

export function shouldShowMetal3dChip({
  profile = PLAYGROUND_PROFILE.MINIMAL,
  gpuAvailable = false,
  hasMetal3dDemo = false,
  hasGpuFrames = false,
} = {}) {
  return (
    normalizePlaygroundProfile(profile) === PLAYGROUND_PROFILE.MINIMAL &&
    Boolean(gpuAvailable) &&
    Boolean(hasMetal3dDemo || hasGpuFrames)
  );
}

export function normalizePlaygroundProfile(raw) {
  const normalized = String(raw || "").trim().toLowerCase();
  if (normalized === PLAYGROUND_PROFILE.EMLX) {
    return PLAYGROUND_PROFILE.EMLX;
  }
  if (normalized === PLAYGROUND_PROFILE.WIN11 || normalized === "windows11" || normalized === "windows") {
    return PLAYGROUND_PROFILE.WIN11;
  }
  return PLAYGROUND_PROFILE.MINIMAL;
}

/**
 * Parse initial URL query params and pathname while preserving legacy ?mode=cold support.
 *
 * @param {string} search
 * @param {string} [pathname]
 * @returns {{ profile: "minimal" | "emlx" | "win11", bootMode: "instant" | "cold" }}
 */
export function resolveInitialUrlConfig(search, pathname = "") {
  const params = new URLSearchParams(search || "");
  const cleanPath = String(pathname || "").trim().toLowerCase().replace(/\/+$/, "");
  const rawProfile = String(params.get("profile") || "").trim().toLowerCase();
  const rawMode = String(params.get("mode") || "").trim().toLowerCase();
  const rawBoot = String(params.get("boot") || "").trim().toLowerCase();
  const rawUefi = String(params.get("uefi") || "").trim().toLowerCase();
  const isUefiFlag = rawUefi === "1" || rawUefi === "true";

  if (
    cleanPath === "/win11" ||
    rawProfile === PLAYGROUND_PROFILE.WIN11 ||
    rawProfile === "windows11" ||
    rawProfile === "windows" ||
    rawMode === PLAYGROUND_PROFILE.WIN11 ||
    rawMode === "windows11" ||
    isUefiFlag
  ) {
    return {
      profile: PLAYGROUND_PROFILE.WIN11,
      bootMode: "cold",
    };
  }
  if (rawProfile === PLAYGROUND_PROFILE.EMLX || rawMode === PLAYGROUND_PROFILE.EMLX) {
    return {
      profile: PLAYGROUND_PROFILE.EMLX,
      bootMode: rawBoot === "cold" ? "cold" : "instant",
    };
  }
  if (rawMode === "cold" || rawBoot === "cold") {
    return {
      profile: PLAYGROUND_PROFILE.MINIMAL,
      bootMode: "cold",
    };
  }
  return {
    profile: PLAYGROUND_PROFILE.MINIMAL,
    bootMode: "instant",
  };
}

/**
 * Detect browser engine family for WebGPU tier guidance.
 *
 * @param {string} userAgent
 * @returns {"chromium" | "safari" | "other"}
 */
export function detectBrowserFamily(userAgent) {
  const ua = String(userAgent || "");
  if (/(Chrome|Chromium|Edg|Brave|Arc|OPR)\//i.test(ua)) {
    return "chromium";
  }
  if (/Safari\//i.test(ua) && !/(Chrome|Chromium|Edg|Firefox|FxiOS)\//i.test(ua)) {
    return "safari";
  }
  return "other";
}

/**
 * Format a concise browser-branded SMBIOS Type 4 processor name such as
 * `"Google Chrome 159 (Kido Wasm64)"` or `"Safari 26 (Kido Wasm32)"`.
 *
 * @param {string} userAgent
 * @param {boolean} [isWasm64]
 * @returns {string}
 */
export function formatBrowserProcessorName(userAgent, isWasm64 = true) {
  const ua = String(userAgent || "");
  const runtimeTag = isWasm64 ? "Kido Wasm64" : "Kido Wasm32";
  let browser = "Web Browser";

  const edgeMatch = ua.match(/\bEdg(?:A|iOS)?\/(\d+)/i);
  const operaMatch = ua.match(/\bOPR\/(\d+)/i);
  const firefoxMatch = ua.match(/\b(?:Firefox|FxiOS)\/(\d+)/i);
  const chromeMatch = ua.match(/\b(?:Chrome|CriOS)\/(\d+)/i);
  const chromiumMatch = ua.match(/\bChromium\/(\d+)/i);
  const safariVersionMatch = ua.match(/\bVersion\/(\d+)/i);

  if (edgeMatch) {
    browser = `Microsoft Edge ${edgeMatch[1]}`;
  } else if (operaMatch) {
    browser = `Opera ${operaMatch[1]}`;
  } else if (firefoxMatch) {
    browser = `Mozilla Firefox ${firefoxMatch[1]}`;
  } else if (chromeMatch) {
    browser = `Google Chrome ${chromeMatch[1]}`;
  } else if (chromiumMatch) {
    browser = `Chromium ${chromiumMatch[1]}`;
  } else if (/\bSafari\//i.test(ua)) {
    browser = safariVersionMatch ? `Safari ${safariVersionMatch[1]}` : "Safari";
  }

  return `${browser} (${runtimeTag})`;
}

/**
 * Build non-blocking WebGPU tier badge + popover copy using plain ASCII punctuation.
 *
 * @param {{ available?: boolean, tier?: number | null, tierCode?: string, tierLabel?: string, adapterName?: string | null, narrowSubgroup?: boolean, minSubgroupSize?: number | null } | null} metalInfo
 * @param {"chromium" | "safari" | "other"} [browserFamily]
 */
export function buildWebGpuTierPopover(metalInfo, browserFamily = "other") {
  if (!metalInfo || !metalInfo.available) {
    return {
      pillText: "WebGPU | Unavailable",
      tierClass: "tier-off",
      headline: "WebGPU unavailable",
      body: "WebGPU (navigator.gpu) is unavailable in this browser context. CPU fallback remains available inside Darwin.",
      adapterText: "",
      copyText: null,
    };
  }
  const adapterText = metalInfo.adapterName ? `Adapter: ${metalInfo.adapterName}` : "";
  if (metalInfo.tier === 0) {
    return {
      pillText: "WebGPU | Matrix T0",
      tierClass: "tier-0",
      headline: "Tier 0: Subgroup Matrix",
      body: "Hardware matrix acceleration active (Apple SIMDGroup Matrix / Tensor Cores).",
      adapterText,
      copyText: null,
    };
  }
  if (metalInfo.tier === 1) {
    if (browserFamily === "safari") {
      return {
        pillText: "WebGPU | Subgroups T1",
        tierClass: "tier-1",
        headline: "Tier 1: Subgroups",
        body: "Safari WebGPU Subgroups active (T1, fastest supported mode on Safari).",
        adapterText,
        copyText: null,
      };
    }
    if (browserFamily === "chromium") {
      return {
        pillText: "WebGPU | Subgroups T1",
        tierClass: "tier-1",
        headline: "Tier 1: Subgroups",
        body: "Subgroups register shuffle active (T1). For hardware matrix turbo (T0), open chrome://flags/#enable-unsafe-webgpu and relaunch",
        adapterText,
        copyText: CHROME_WEBGPU_FLAG_URL,
      };
    }
    return {
      pillText: "WebGPU | Subgroups T1",
      tierClass: "tier-1",
      headline: "Tier 1: Subgroups",
      body: "Subgroups register shuffle active (T1) for fast WebGPU reductions and matrix kernels.",
      adapterText,
      copyText: null,
    };
  }
  if (metalInfo.narrowSubgroup) {
    return {
      pillText: "WebGPU | Baseline T2",
      tierClass: "tier-2",
      headline: "Tier 2: Baseline WGSL",
      body: "Narrow-subgroup GPU detected; using 100% GPU Baseline (T2)",
      adapterText,
      copyText: null,
    };
  }
  if (browserFamily === "safari") {
    return {
      pillText: "WebGPU | Baseline T2",
      tierClass: "tier-2",
      headline: "Tier 2: Baseline WGSL",
      body: "Safari WebGPU does not yet expose the subgroups extension; using Baseline (T2). Use Chrome 134+ for Subgroups (T1) or Matrix (T0).",
      adapterText,
      copyText: null,
    };
  }
  return {
    pillText: "WebGPU | Baseline T2",
    tierClass: "tier-2",
    headline: "Tier 2: Baseline WGSL",
    body: "Using GPU Baseline (T2). Update to Chrome 134+ (or enable chrome://flags/#enable-unsafe-webgpu) to unlock 3-5x faster Subgroups (T1) / Matrix (T0).",
    adapterText,
    copyText: browserFamily === "chromium" ? CHROME_WEBGPU_FLAG_URL : null,
  };
}

export function normalizeFocusedVmId(vmId, forkOpen) {
  return forkOpen && vmId === 2 ? 2 : 1;
}

export function formatMiB(bytes) {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatMs(ms) {
  const rounded = Math.max(1, Math.round(Number(ms) || 0));
  return `${rounded} ms`;
}

export function formatOpfsResumeBadge(ms) {
  return `Resumed from local OPFS in ${formatMs(ms)}`;
}

export function formatOpfsSavedBadge(bytesLen, ms = 0) {
  if (bytesLen > 0) {
    return `Saved OPFS (${formatMiB(bytesLen)})`;
  }
  return `Saved OPFS in ${formatMs(ms)}`;
}

function pad2(n) {
  return String(n).padStart(2, "0");
}

export function formatSnapshotFilename(vmId, date = new Date()) {
  const safeVmId = vmId === 2 ? 2 : 1;
  const d = date instanceof Date ? date : new Date(date);
  const stamp =
    `${d.getUTCFullYear()}` +
    `${pad2(d.getUTCMonth() + 1)}` +
    `${pad2(d.getUTCDate())}-` +
    `${pad2(d.getUTCHours())}` +
    `${pad2(d.getUTCMinutes())}` +
    `${pad2(d.getUTCSeconds())}`;
  return `kido-darwin-vm${safeVmId}-${stamp}.kwsn`;
}

export function resolveTargetVmId(state, explicitVmId = null) {
  if (explicitVmId === 2) {
    return state.forkOpen ? 2 : null;
  }
  if (explicitVmId === 1) {
    return 1;
  }
  return normalizeFocusedVmId(state.focusedVmId, state.forkOpen);
}

export function canStartFork(state) {
  return Boolean(
    state.vm1Ready &&
      state.hasPrimaryBootInfo &&
      !state.forkOpen &&
      !state.vmOpInFlight,
  );
}

export function canStartSnapshot(state, explicitVmId = null) {
  if (state.vmOpInFlight) return false;
  const targetVmId = resolveTargetVmId(state, explicitVmId);
  if (targetVmId === 2) {
    return Boolean(state.forkOpen && state.vm2Ready);
  }
  if (targetVmId === 1) {
    return Boolean(state.vm1Ready);
  }
  return false;
}

export function canStartRestore(state, explicitVmId = null) {
  if (!state.savedSnapshot) return false;
  return canStartSnapshot(state, explicitVmId);
}

export function canSaveWorkspace(state) {
  if (state.vmOpInFlight) return false;
  if (state.workspaceAvailable === false) return false;
  return Boolean(state.vm1Ready);
}

export function computeToolbarState(state) {
  const forkOpen = Boolean(state.forkOpen);
  const vm1Ready = Boolean(state.vm1Ready);
  const vm2Ready = Boolean(state.vm2Ready);
  const targetVmId = normalizeFocusedVmId(state.focusedVmId, forkOpen);
  const targetReady = targetVmId === 2 ? vm2Ready : vm1Ready;
  const op = state.vmOpInFlight || null;
  const busy = op !== null;
  const saved = state.savedSnapshot || null;
  const savedSourceVmId = saved && saved.sourceVmId === 2 ? 2 : 1;
  const wsAvailable = state.workspaceAvailable !== false;

  const saveWsLabel = op && op.op === "save-workspace" ? "Saving..." : "Save";
  const saveWsTitle = !wsAvailable
    ? "Local OPFS storage is unavailable in this browser context"
    : vm1Ready
      ? "Save private Darwin workspace to local OPFS (auto-resumes on reload)"
      : "VM 1 is not ready to save";

  const snapshotLabel =
    op && op.op === "snapshot"
      ? forkOpen
        ? `Saving (VM ${op.vmId})...`
        : "Saving..."
      : forkOpen
        ? `Snapshot (VM ${targetVmId})`
        : "Snapshot";

  const snapshotTitle = targetReady
    ? `Save live VM ${targetVmId} checkpoint in browser memory`
    : `VM ${targetVmId} is not ready for snapshot`;

  const restoreLabel =
    op && op.op === "restore"
      ? forkOpen
        ? `Restoring (VM ${op.vmId})...`
        : "Restoring..."
      : forkOpen
        ? `Restore (VM ${targetVmId})`
        : "Restore";

  let restoreTitle;
  if (!saved) {
    restoreTitle = "Take a snapshot first";
  } else if (!targetReady) {
    restoreTitle = `VM ${targetVmId} is not ready to restore`;
  } else if (!forkOpen && savedSourceVmId === 1) {
    restoreTitle = `Roll back VM 1 to saved checkpoint (${formatMiB(saved.bytesLen)})`;
  } else {
    restoreTitle = `Restore saved VM ${savedSourceVmId} checkpoint (${formatMiB(saved.bytesLen)}) into VM ${targetVmId}`;
  }

  const forkLabel = op && op.op === "fork" ? "Forking..." : "Fork";
  const forkDisabled = !canStartFork(state);
  const forkTitle = forkOpen ? FORK_TOOLTIP_CAP_REACHED : FORK_TOOLTIP_DEFAULT;

  const snapPillText = saved
    ? forkOpen || savedSourceVmId === 2
      ? `VM ${savedSourceVmId} snap ${formatMs(saved.captureMs)} (${formatMiB(saved.bytesLen)})`
      : `Snap ${formatMs(saved.captureMs)} (${formatMiB(saved.bytesLen)})`
    : "";

  const downloadFilename = saved ? saved.filename || `kido-darwin-vm${savedSourceVmId}.kwsn` : "";

  return {
    targetVmId,
    saveWorkspace: {
      disabled: !canSaveWorkspace(state),
      label: saveWsLabel,
      title: saveWsTitle,
    },
    snapshot: {
      disabled: busy || !targetReady,
      label: snapshotLabel,
      title: snapshotTitle,
    },
    restore: {
      disabled: busy || !targetReady || !saved,
      label: restoreLabel,
      title: restoreTitle,
    },
    fork: {
      disabled: forkDisabled,
      label: forkLabel,
      title: forkTitle,
    },
    download: {
      hidden: !saved,
      disabled: busy || !saved,
      title: saved
        ? `Download saved VM ${savedSourceVmId} .kwsn snapshot (${downloadFilename})`
        : "Download saved .kwsn snapshot",
      ariaLabel: saved
        ? `Download saved VM ${savedSourceVmId} snapshot`
        : "Download saved snapshot",
    },
    snapPill: {
      hidden: !saved,
      text: snapPillText,
    },
    panes: {
      primaryActive: targetVmId === 1,
      forkActive: forkOpen && targetVmId === 2,
      primaryShowFocusedBadge: forkOpen && targetVmId === 1,
      forkShowFocusedBadge: forkOpen && targetVmId === 2,
    },
    chipsEnabled: Boolean(vm1Ready || (forkOpen && vm2Ready)),
  };
}
