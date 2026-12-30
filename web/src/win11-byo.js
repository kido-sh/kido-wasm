/**
 * Pure configuration, validation, firmware preset mapping, and telemetry formatting
 * for Windows 11 ARM64 BYO (Bring Your Own Image) browser execution.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

export const WIN11_RAM_MIN_GB = 4;
export const WIN11_RAM_MAX_GB = 8;
export const WIN11_RAM_DEFAULT_GB = 8;
export const WIN11_RAM_PRESETS_GB = Object.freeze([4, 6, 8]);
export const WIN11_VCPU_PRESETS = Object.freeze([4, 6, 8]);

export const WIN11_BYO_OPFS_DISK_NAME = "win11-byo-disk.img";
export const WIN11_BYO_OPFS_DISK_BYTES = 40 * 1024 * 1024 * 1024; // 40 GiB sparse OPFS target

export const WIN11_MICROSOFT_ISO_URL =
  "https://www.microsoft.com/en-us/software-download/windows11arm64";
export const WIN11_VIRTIO_ISO_URL =
  "https://fedorapeople.org/groups/virt/virtio-win/direct-downloads/stable-virtio/virtio-win.iso";

export const WIN11_COMPAT_STATEMENT =
  "Tested on Windows 11 Pro ARM64 (Version 26H2, Build 26300). Earlier ARM64 builds should work, but are not guaranteed. Your disk image stays local in your browser.";

export const WIN11_LOW_RAM_WARNING =
  "4 GB may run low on memory under multitasking; 8 GB recommended.";

export const WIN11_FIRMWARE_NOTE =
  "BSD-licensed EDK2 ARM64 UEFI firmware loads automatically for the selected display resolution.";

export const WIN11_RESOLUTION_PRESETS = Object.freeze({
  "1280x720": Object.freeze({
    id: "1280x720",
    width: 1280,
    height: 720,
    label: "1280x720 (Default)",
    shortLabel: "1280x720",
    firmwareFile: "AAVMF_CODE_720p.fd",
    varsFile: "AAVMF_VARS_720p.fd",
  }),
  "1920x1080": Object.freeze({
    id: "1920x1080",
    width: 1920,
    height: 1080,
    label: "1920x1080",
    shortLabel: "1920x1080",
    firmwareFile: "AAVMF_CODE_1080p.fd",
    varsFile: "AAVMF_VARS_1080p.fd",
  }),
  "800x600": Object.freeze({
    id: "800x600",
    width: 800,
    height: 600,
    label: "800x600",
    shortLabel: "800x600",
    firmwareFile: "AAVMF_CODE.no-secboot.fd",
    varsFile: "AAVMF_VARS.fd",
  }),
});

export const WIN11_DEFAULT_RESOLUTION_ID = "1280x720";

/**
 * Clamp a requested RAM value in integer GiB safely to `4..8`.
 *
 * @param {number | string} raw
 * @returns {number}
 */
export function clampWin11RamGb(raw) {
  if (raw === null || raw === undefined || raw === "") {
    return WIN11_RAM_DEFAULT_GB;
  }
  const n = Number(raw);
  if (!Number.isFinite(n)) {
    return WIN11_RAM_DEFAULT_GB;
  }
  const rounded = Math.round(n);
  if (rounded < WIN11_RAM_MIN_GB) return WIN11_RAM_MIN_GB;
  if (rounded > WIN11_RAM_MAX_GB) return WIN11_RAM_MAX_GB;
  return rounded;
}

export function win11RamGbToMib(ramGb) {
  return clampWin11RamGb(ramGb) * 1024;
}

export function win11RamMibToGb(ramMib) {
  const n = Number(ramMib);
  if (!Number.isFinite(n) || n <= 0) return WIN11_RAM_DEFAULT_GB;
  return clampWin11RamGb(Math.round(n / 1024));
}

export function getWin11RamWarning(ramGb) {
  return clampWin11RamGb(ramGb) === WIN11_RAM_MIN_GB ? WIN11_LOW_RAM_WARNING : "";
}

/**
 * Choose a clean default vCPU preset (`4`, `6`, or `8`) bounded by host cores.
 *
 * @param {number} [hardwareConcurrency]
 * @returns {number}
 */
export function resolveWin11DefaultVcpus(hardwareConcurrency = 8) {
  const raw = Math.floor(Number(hardwareConcurrency) || 8);
  const capped = Math.min(8, Math.max(1, raw));
  if (capped <= 4) return 4;
  if (capped <= 6) return 6;
  return 8;
}

export function normalizeWin11Vcpus(raw, hardwareConcurrency = 8) {
  const n = Math.floor(Number(raw));
  if (n === 4 || n === 6 || n === 8) return n;
  if (!Number.isFinite(n) || n <= 0) {
    return resolveWin11DefaultVcpus(hardwareConcurrency);
  }
  if (n <= 4) return 4;
  if (n <= 6) return 6;
  return 8;
}

/**
 * Resolve a display resolution preset from UI value or URL query param.
 *
 * @param {string | null | undefined} raw
 */
export function normalizeWin11Resolution(raw) {
  const key = String(raw || "")
    .trim()
    .toLowerCase();
  if (key === "1920x1080" || key === "1080p" || key === "fhd") {
    return WIN11_RESOLUTION_PRESETS["1920x1080"];
  }
  if (key === "800x600" || key === "600p" || key === "svga") {
    return WIN11_RESOLUTION_PRESETS["800x600"];
  }
  return WIN11_RESOLUTION_PRESETS[WIN11_DEFAULT_RESOLUTION_ID];
}

/**
 * Build absolute EDK2 firmware and NVRAM vars URLs for a chosen resolution preset.
 *
 * @param {string} resolutionId
 * @param {string} firmwareBaseUrl
 */
export function resolveWin11FirmwareUrls(resolutionId, firmwareBaseUrl) {
  const preset = normalizeWin11Resolution(resolutionId);
  const base = String(firmwareBaseUrl || "").trim();
  if (!base) {
    return {
      preset,
      firmwareUrl: preset.firmwareFile,
      varsUrl: preset.varsFile,
    };
  }
  const normalizedBase = base.endsWith("/") ? base : `${base}/`;
  return {
    preset,
    firmwareUrl: `${normalizedBase}${preset.firmwareFile}`,
    varsUrl: `${normalizedBase}${preset.varsFile}`,
  };
}

/**
 * Format a byte count into a short human-readable string.
 *
 * @param {number} bytes
 * @returns {string}
 */
export function formatBytesHuman(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n <= 0) return "0 B";
  const gib = 1024 ** 3;
  const mib = 1024 ** 2;
  if (n >= gib) return `${(n / gib).toFixed(n >= 10 * gib ? 1 : 2)} GB`;
  if (n >= mib) return `${(n / mib).toFixed(1)} MB`;
  if (n >= 1024) return `${Math.round(n / 1024)} KB`;
  return `${Math.round(n)} B`;
}

/**
 * Validate and classify a dropped/picked primary Windows 11 ARM64 image file.
 *
 * @param {{ name?: string, size?: number } | null} file
 */
export function classifyWin11ImageFile(file) {
  if (!file || typeof file !== "object") {
    return { ok: false, error: "Select a Windows 11 ARM64 .iso or .img file." };
  }
  const name = String(file.name || "").trim();
  const size = Number(file.size || 0);
  if (!name) {
    return { ok: false, error: "Selected file has no filename." };
  }
  if (!Number.isFinite(size) || size < 512) {
    return { ok: false, error: "Selected image file is empty or smaller than 512 bytes." };
  }
  const lower = name.toLowerCase();
  if (lower.endsWith(".iso")) {
    return {
      ok: true,
      kind: "iso",
      name,
      size,
      blockSize: 2048,
      readOnly: true,
      summary: `ISO installer (${formatBytesHuman(size)}, 2048 B sectors)`,
    };
  }
  if (lower.endsWith(".img") || lower.endsWith(".raw") || lower.endsWith(".bin")) {
    return {
      ok: true,
      kind: "disk",
      name,
      size,
      blockSize: 512,
      readOnly: false,
      summary: `Disk image (${formatBytesHuman(size)}, 512 B sectors)`,
    };
  }
  return {
    ok: false,
    error: "Unsupported file format. Select a Windows 11 ARM64 .iso or .img file.",
  };
}

/**
 * Validate an optional secondary `virtio-win.iso` driver image.
 *
 * @param {{ name?: string, size?: number } | null} file
 */
export function classifyVirtioDriverFile(file) {
  if (!file || typeof file !== "object") {
    return { ok: false, error: "Select a virtio-win.iso file." };
  }
  const name = String(file.name || "").trim();
  const size = Number(file.size || 0);
  if (!name || !Number.isFinite(size) || size < 512) {
    return { ok: false, error: "Driver image is empty or invalid." };
  }
  const lower = name.toLowerCase();
  if (!lower.endsWith(".iso") && !lower.endsWith(".img")) {
    return { ok: false, error: "Driver image must be an .iso or .img file." };
  }
  const isIso = lower.endsWith(".iso");
  return {
    ok: true,
    kind: isIso ? "iso" : "disk",
    name,
    size,
    blockSize: isIso ? 2048 : 512,
    readOnly: true,
    summary: `VirtIO drivers (${formatBytesHuman(size)})`,
  };
}

/**
 * Resolve Wisp networking configuration for Windows 11 BYO mode.
 *
 * @param {{
 *   enabled?: boolean,
 *   customUrl?: string,
 *   defaultUrl?: string | null,
 *   pageProtocol?: string,
 * }} [opts]
 */
export function resolveWin11WispConfig({
  enabled = true,
  customUrl = "",
  defaultUrl = null,
  pageProtocol = "https:",
} = {}) {
  if (!enabled) {
    return { enableNet: false, wispUrl: null, customWispUrl: false, error: "" };
  }
  const custom = String(customUrl || "").trim();
  const raw = custom || String(defaultUrl || "").trim();
  if (!raw) {
    return {
      enableNet: false,
      wispUrl: null,
      customWispUrl: false,
      error: "",
    };
  }
  try {
    const parsed = new URL(raw);
    if (pageProtocol === "https:") {
      if (parsed.protocol !== "wss:") {
        return {
          enableNet: false,
          wispUrl: null,
          customWispUrl: Boolean(custom),
          error: "HTTPS pages require a wss:// Wisp relay URL.",
        };
      }
    } else if (parsed.protocol !== "ws:" && parsed.protocol !== "wss:") {
      return {
        enableNet: false,
        wispUrl: null,
        customWispUrl: Boolean(custom),
        error: "Wisp relay URL must start with ws:// or wss://.",
      };
    }
    return {
      enableNet: true,
      wispUrl: parsed.href,
      customWispUrl: Boolean(custom),
      error: "",
    };
  } catch {
    return {
      enableNet: false,
      wispUrl: null,
      customWispUrl: Boolean(custom),
      error: "Enter a valid WebSocket URL such as wss://wisp.play.kido.sh/.",
    };
  }
}

/**
 * Build a validated `boot-uefi` worker plan from BYO setup selections.
 *
 * @param {{
 *   primaryFile?: { name?: string, size?: number } | null,
 *   virtioFile?: { name?: string, size?: number } | null,
 *   resumeOpfsDisk?: { fileName: string, sizeBytes: number } | null,
 *   mode?: "boot" | "resume",
 *   ramGb?: number,
 *   cpus?: number,
 *   resolutionId?: string,
 *   firmwareBaseUrl?: string,
 *   netEnabled?: boolean,
 *   customWispUrl?: string,
 *   defaultWispUrl?: string | null,
 *   pageProtocol?: string,
 *   hardwareConcurrency?: number,
 *   resetDisk?: boolean,
 * }} opts
 */
export function buildWin11ByoBootPlan(opts = {}) {
  const ramGb = clampWin11RamGb(opts.ramGb);
  const ramMib = win11RamGbToMib(ramGb);
  const cpus = normalizeWin11Vcpus(opts.cpus, opts.hardwareConcurrency);
  const fw = resolveWin11FirmwareUrls(opts.resolutionId, opts.firmwareBaseUrl || "");
  const wisp = resolveWin11WispConfig({
    enabled: opts.netEnabled !== false,
    customUrl: opts.customWispUrl || "",
    defaultUrl: opts.defaultWispUrl || null,
    pageProtocol: opts.pageProtocol || "https:",
  });
  if (wisp.error) {
    return { ok: false, error: wisp.error };
  }

  let virtioInfo = null;
  if (opts.virtioFile) {
    const chk = classifyVirtioDriverFile(opts.virtioFile);
    if (!chk.ok) return { ok: false, error: chk.error };
    virtioInfo = chk;
  }

  const mode = opts.mode === "resume" ? "resume" : "boot";
  if (mode === "resume") {
    const disk = opts.resumeOpfsDisk;
    if (!disk || !disk.fileName || !(Number(disk.sizeBytes) >= 512)) {
      return { ok: false, error: "No saved Windows 11 browser disk found to resume." };
    }
    const extraDisks = [];
    if (virtioInfo) {
      extraDisks.push({
        diskId: 1,
        fileName: "virtio-win.iso",
        totalBytes: virtioInfo.size,
        readOnly: true,
        blockSize: virtioInfo.blockSize,
        diskFile: opts.virtioFile,
        directLocalFile: true,
        reset: false,
      });
    }
    return {
      ok: true,
      ramGb,
      ramMib,
      cpus,
      resolution: fw.preset,
      firmwareUrl: fw.firmwareUrl,
      varsUrl: fw.varsUrl,
      guestName: "Windows 11 ARM64",
      diskFile: null,
      diskBytes: disk.sizeBytes,
      diskReadOnly: false,
      blockSize: 512,
      opfsDiskName: disk.fileName,
      directLocalFile: false,
      resetDisk: false,
      extraDisks,
      enableNet: wisp.enableNet,
      wispUrl: wisp.wispUrl,
      allowCustomWispHost: wisp.customWispUrl,
    };
  }

  const primary = classifyWin11ImageFile(opts.primaryFile);
  if (!primary.ok) {
    return { ok: false, error: primary.error };
  }

  const extraDisks = [];
  if (primary.kind === "iso") {
    const targetName =
      opts.resumeOpfsDisk && opts.resumeOpfsDisk.fileName
        ? opts.resumeOpfsDisk.fileName
        : WIN11_BYO_OPFS_DISK_NAME;
    const targetBytes =
      !opts.resetDisk && opts.resumeOpfsDisk && opts.resumeOpfsDisk.sizeBytes >= 512
        ? opts.resumeOpfsDisk.sizeBytes
        : WIN11_BYO_OPFS_DISK_BYTES;
    extraDisks.push({
      diskId: 1,
      fileName: targetName,
      totalBytes: targetBytes,
      readOnly: false,
      blockSize: 512,
      diskFile: null,
      directLocalFile: false,
      reset: Boolean(opts.resetDisk),
    });
    if (virtioInfo) {
      extraDisks.push({
        diskId: 2,
        fileName: "virtio-win.iso",
        totalBytes: virtioInfo.size,
        readOnly: true,
        blockSize: virtioInfo.blockSize,
        diskFile: opts.virtioFile,
        directLocalFile: true,
        reset: false,
      });
    }
    return {
      ok: true,
      ramGb,
      ramMib,
      cpus,
      resolution: fw.preset,
      firmwareUrl: fw.firmwareUrl,
      varsUrl: fw.varsUrl,
      guestName: `Windows 11 ARM64 (${primary.name})`,
      diskFile: opts.primaryFile,
      diskBytes: primary.size,
      diskReadOnly: true,
      blockSize: 2048,
      opfsDiskName: "win11-byo-iso.img",
      directLocalFile: true,
      resetDisk: false,
      extraDisks,
      enableNet: wisp.enableNet,
      wispUrl: wisp.wispUrl,
      allowCustomWispHost: wisp.customWispUrl,
    };
  }

  if (virtioInfo) {
    extraDisks.push({
      diskId: 1,
      fileName: "virtio-win.iso",
      totalBytes: virtioInfo.size,
      readOnly: true,
      blockSize: virtioInfo.blockSize,
      diskFile: opts.virtioFile,
      directLocalFile: true,
      reset: false,
    });
  }
  const safeBaseName = primary.name.replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 64) || "win11-byo.img";
  return {
    ok: true,
    ramGb,
    ramMib,
    cpus,
    resolution: fw.preset,
    firmwareUrl: fw.firmwareUrl,
    varsUrl: fw.varsUrl,
    guestName: `Windows 11 ARM64 (${primary.name})`,
    diskFile: opts.primaryFile,
    diskBytes: primary.size,
    diskReadOnly: false,
    blockSize: 512,
    opfsDiskName: safeBaseName,
    directLocalFile: false,
    resetDisk: Boolean(opts.resetDisk),
    extraDisks,
    enableNet: wisp.enableNet,
    wispUrl: wisp.wispUrl,
    allowCustomWispHost: wisp.customWispUrl,
  };
}

function formatCompactMipsValue(val) {
  const n = Number(val);
  if (!Number.isFinite(n) || n < 0.05) return "0.0";
  if (n >= 1000) return `${(n / 1000).toFixed(2)}k`;
  return n.toFixed(1);
}

/**
 * Format restrained single-line Windows 11 topbar telemetry using only plain ASCII
 * punctuation and simple `|` separators.
 */
export function formatWin11TopbarStats({
  cpus = 8,
  ramMib = 8192,
  mips = 0,
  peakMips = 0,
  sabAvailable = false,
  width = 1280,
  height = 720,
  fps = 0,
  hasFrames = false,
} = {}) {
  const vcpus = Math.max(1, Math.floor(Number(cpus) || 1));
  const gbRaw = Math.max(512, Number(ramMib) || 8192) / 1024;
  const gbStr = Number.isInteger(gbRaw) ? `${gbRaw} GB` : `${gbRaw.toFixed(1)} GB`;
  const curMips = formatCompactMipsValue(mips);
  const peakStr = formatCompactMipsValue(Math.max(Number(mips) || 0, Number(peakMips) || 0));
  const sabStr = sabAvailable ? "SAB ON" : "SAB OFF";
  const resW = Math.max(0, Math.floor(Number(width) || 0));
  const resH = Math.max(0, Math.floor(Number(height) || 0));
  const resStr = resW > 0 && resH > 0 ? `${resW}x${resH}` : "1280x720";
  const fpsVal = hasFrames ? Math.max(1, Math.round(Number(fps) || 0)) : 0;
  return {
    sysText: `${vcpus} vCPUs | ${gbStr} | ${curMips} MIPS (peak ${peakStr}) | ${sabStr}`,
    dispText: `${resStr} | ${fpsVal} fps`,
  };
}
