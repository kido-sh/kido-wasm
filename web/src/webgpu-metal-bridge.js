/**
 * Browser WebGPU bridge for `kido-virtio-metal` + `air2-naga`.
 *
 * Executes validated `kmtl_proto` compute/blit operations directly against
 * `self.navigator.gpu` inside the VM Web Worker, reading/writing guest buffers
 * in the Wasm VirtIO-Metal 64-bit SHM BAR4 aperture with zero server proxy.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

export const KMTL_CMD = Object.freeze({
  BEGIN_COMPUTE: 1,
  END_ENCODER: 2,
  SET_PIPELINE: 3,
  SET_BUFFER: 4,
  SET_BUFFER_OFFSET: 5,
  SET_BYTES: 6,
  SET_TG_MEM: 7,
  DISPATCH_THREADGROUPS: 8,
  DISPATCH_THREADS: 9,
  DISPATCH_INDIRECT: 10,
  MEMORY_BARRIER: 11,
  BEGIN_BLIT: 20,
  BLIT_COPY_BUFFER: 21,
  BLIT_FILL_BUFFER: 22,
});

export const KMTL_STATUS = Object.freeze({
  OK: 0,
  ERR_PERM: -1,
  ERR_NOENT: -2,
  ERR_IO: -5,
  ERR_NOMEM: -12,
  ERR_INVAL: -22,
  ERR_NOSPC: -28,
  ERR_UNSUPP: -95,
  ERR_COMPILE: -100,
  ERR_GPU: -101,
});

export const WEBGPU_MATRIX_TIER = Object.freeze({
  SUBGROUP_MATRIX: 0,
  SUBGROUPS: 1,
  BASELINE: 2,
});

export const WEBGPU_FEATURE_SUBGROUP_MATRIX = "chromium-experimental-subgroup-matrix";
export const WEBGPU_FEATURE_SUBGROUPS = "subgroups";

const MAX_SET_BYTES = 4096;
const MAX_PSO_CACHE_ENTRIES = 64;
const MAX_CMDS = 8192;
const MAX_COMPILED_KERNEL_HISTORY = 64;

function featureSetHas(features, name) {
  if (!features) return false;
  if (typeof features.has === "function") {
    return features.has(name);
  }
  if (Array.isArray(features)) {
    return features.includes(name);
  }
  return false;
}

/**
 * Format the active WebGPU matrix tier for UI badges using plain ASCII punctuation.
 *
 * @param {number | null | undefined} tier
 * @returns {string}
 */
export function formatWebGpuTierLabel(tier) {
  switch (tier) {
    case WEBGPU_MATRIX_TIER.SUBGROUP_MATRIX:
      return "WebGPU | Matrix T0";
    case WEBGPU_MATRIX_TIER.SUBGROUPS:
      return "WebGPU | Subgroups T1";
    case WEBGPU_MATRIX_TIER.BASELINE:
      return "WebGPU | Baseline T2";
    default:
      return "WebGPU | Unavailable";
  }
}

export function formatWebGpuTierTooltip(tier, adapterName = "") {
  const suffix = adapterName ? ` Adapter: ${adapterName}.` : "";
  switch (tier) {
    case WEBGPU_MATRIX_TIER.SUBGROUP_MATRIX:
      return `Tier 0 uses chromium-experimental-subgroup-matrix hardware MMA tiles for Apple MLX matmul kernels.${suffix}`;
    case WEBGPU_MATRIX_TIER.SUBGROUPS:
      return `Tier 1 uses WebGPU subgroups with 32-lane or wider waves for fast Apple MLX reductions and matmul kernels.${suffix}`;
    case WEBGPU_MATRIX_TIER.BASELINE:
      return `Tier 2 uses portable workgroup shared memory WGSL for universal WebGPU compatibility.${suffix}`;
    default:
      return "WebGPU (navigator.gpu) is unavailable in this browser context.";
  }
}

export function formatWebGpuTierCode(tier) {
  switch (tier) {
    case WEBGPU_MATRIX_TIER.SUBGROUP_MATRIX:
      return "T0";
    case WEBGPU_MATRIX_TIER.SUBGROUPS:
      return "T1";
    case WEBGPU_MATRIX_TIER.BASELINE:
      return "T2";
    default:
      return "OFF";
  }
}

function readMinSubgroupSize(source) {
  const fromInfo = source?.info?.subgroupMinSize;
  if (typeof fromInfo === "number" && fromInfo > 0) {
    return fromInfo;
  }
  const fromLimits = source?.limits?.minSubgroupSize;
  if (typeof fromLimits === "number" && fromLimits > 0) {
    return fromLimits;
  }
  return 32;
}

function hasWideSubgroups(source) {
  if (!featureSetHas(source?.features, WEBGPU_FEATURE_SUBGROUPS)) {
    return false;
  }
  return readMinSubgroupSize(source) >= 32;
}

/**
 * Probe WebGPU adapter features in strict 3-tier priority order:
 *   Tier 0: chromium-experimental-subgroup-matrix
 *   Tier 1: subgroups with subgroupMinSize >= 32 (NVIDIA 32, Apple 32, AMD 32/64; avoids Intel 8/16 shuffle mismatch)
 *   Tier 2: baseline (portable WGSL)
 *
 * @param {GPUAdapter | null | undefined} adapter
 */
export function probeAdapterCapabilities(adapter) {
  const features = adapter?.features;
  const minSubgroupSize = readMinSubgroupSize(adapter);
  const hasSubgroupMatrix = featureSetHas(features, WEBGPU_FEATURE_SUBGROUP_MATRIX);
  const hasRawSubgroups = featureSetHas(features, WEBGPU_FEATURE_SUBGROUPS);
  const hasSubgroups = hasWideSubgroups(adapter);
  if (hasSubgroupMatrix) {
    const requiredFeatures = hasSubgroups
      ? [WEBGPU_FEATURE_SUBGROUP_MATRIX, WEBGPU_FEATURE_SUBGROUPS]
      : [WEBGPU_FEATURE_SUBGROUP_MATRIX];
    return {
      tier: WEBGPU_MATRIX_TIER.SUBGROUP_MATRIX,
      tierCode: "T0",
      tierLabel: formatWebGpuTierLabel(WEBGPU_MATRIX_TIER.SUBGROUP_MATRIX),
      requiredFeatures,
      hasSubgroupMatrix: true,
      hasSubgroups,
      hasRawSubgroups,
      narrowSubgroup: hasRawSubgroups && !hasSubgroups,
      minSubgroupSize,
    };
  }
  if (hasSubgroups) {
    return {
      tier: WEBGPU_MATRIX_TIER.SUBGROUPS,
      tierCode: "T1",
      tierLabel: formatWebGpuTierLabel(WEBGPU_MATRIX_TIER.SUBGROUPS),
      requiredFeatures: [WEBGPU_FEATURE_SUBGROUPS],
      hasSubgroupMatrix: false,
      hasSubgroups: true,
      hasRawSubgroups,
      narrowSubgroup: false,
      minSubgroupSize,
    };
  }
  return {
    tier: WEBGPU_MATRIX_TIER.BASELINE,
    tierCode: "T2",
    tierLabel: formatWebGpuTierLabel(WEBGPU_MATRIX_TIER.BASELINE),
    requiredFeatures: [],
    hasSubgroupMatrix: false,
    hasSubgroups: false,
    hasRawSubgroups,
    narrowSubgroup: hasRawSubgroups && minSubgroupSize < 32,
    minSubgroupSize,
  };
}

function buildRequestedLimits(adapter) {
  const al = adapter?.limits;
  if (!al) return undefined;
  const req = {};
  if (typeof al.maxComputeInvocationsPerWorkgroup === "number" && al.maxComputeInvocationsPerWorkgroup > 256) {
    req.maxComputeInvocationsPerWorkgroup = Math.min(1024, al.maxComputeInvocationsPerWorkgroup);
  }
  if (typeof al.maxComputeWorkgroupSizeX === "number" && al.maxComputeWorkgroupSizeX > 256) {
    req.maxComputeWorkgroupSizeX = Math.min(1024, al.maxComputeWorkgroupSizeX);
  }
  if (typeof al.maxComputeWorkgroupSizeY === "number" && al.maxComputeWorkgroupSizeY > 256) {
    req.maxComputeWorkgroupSizeY = Math.min(1024, al.maxComputeWorkgroupSizeY);
  }
  if (typeof al.maxComputeWorkgroupStorageSize === "number" && al.maxComputeWorkgroupStorageSize > 16384) {
    req.maxComputeWorkgroupStorageSize = Math.min(32768, al.maxComputeWorkgroupStorageSize);
  }
  if (typeof al.maxStorageBuffersPerShaderStage === "number" && al.maxStorageBuffersPerShaderStage > 8) {
    req.maxStorageBuffersPerShaderStage = Math.min(31, al.maxStorageBuffersPerShaderStage);
  }
  return Object.keys(req).length > 0 ? req : undefined;
}

async function requestTieredDevice(adapter) {
  const probed = probeAdapterCapabilities(adapter);
  const requiredLimits = buildRequestedLimits(adapter);
  const attempts = [];
  if (probed.tier === WEBGPU_MATRIX_TIER.SUBGROUP_MATRIX) {
    attempts.push({
      tier: WEBGPU_MATRIX_TIER.SUBGROUP_MATRIX,
      requiredFeatures: probed.requiredFeatures,
      requiredLimits,
    });
    if (probed.hasSubgroups) {
      attempts.push({
        tier: WEBGPU_MATRIX_TIER.SUBGROUPS,
        requiredFeatures: [WEBGPU_FEATURE_SUBGROUPS],
        requiredLimits,
      });
    }
  } else if (probed.tier === WEBGPU_MATRIX_TIER.SUBGROUPS) {
    attempts.push({
      tier: WEBGPU_MATRIX_TIER.SUBGROUPS,
      requiredFeatures: [WEBGPU_FEATURE_SUBGROUPS],
      requiredLimits,
    });
    if (requiredLimits) {
      attempts.push({
        tier: WEBGPU_MATRIX_TIER.SUBGROUPS,
        requiredFeatures: [WEBGPU_FEATURE_SUBGROUPS],
        requiredLimits: undefined,
      });
    }
  }
  if (requiredLimits) {
    attempts.push({
      tier: WEBGPU_MATRIX_TIER.BASELINE,
      requiredFeatures: [],
      requiredLimits,
    });
  }
  attempts.push({
    tier: WEBGPU_MATRIX_TIER.BASELINE,
    requiredFeatures: [],
    requiredLimits: undefined,
  });

  let lastErr = null;
  for (const attempt of attempts) {
    try {
      const desc = {};
      if (attempt.requiredFeatures.length > 0) {
        desc.requiredFeatures = attempt.requiredFeatures;
      }
      if (attempt.requiredLimits) {
        desc.requiredLimits = attempt.requiredLimits;
      }
      const device = await adapter.requestDevice(
        Object.keys(desc).length > 0 ? desc : undefined,
      );
      // Re-verify against device.features and subgroup size when exposed.
      const devFeatures = device?.features;
      const devMinSubgroup =
        typeof device?.adapterInfo?.subgroupMinSize === "number" && device.adapterInfo.subgroupMinSize > 0
          ? device.adapterInfo.subgroupMinSize
          : typeof device?.limits?.minSubgroupSize === "number" && device.limits.minSubgroupSize > 0
            ? device.limits.minSubgroupSize
            : probed.minSubgroupSize;
      let effectiveTier = attempt.tier;
      let effectiveFeatures = [...attempt.requiredFeatures];
      if (devFeatures && (typeof devFeatures.has === "function" || Array.isArray(devFeatures))) {
        if (featureSetHas(devFeatures, WEBGPU_FEATURE_SUBGROUP_MATRIX)) {
          effectiveTier = WEBGPU_MATRIX_TIER.SUBGROUP_MATRIX;
        } else if (featureSetHas(devFeatures, WEBGPU_FEATURE_SUBGROUPS) && devMinSubgroup >= 32) {
          effectiveTier = WEBGPU_MATRIX_TIER.SUBGROUPS;
        } else {
          effectiveTier = WEBGPU_MATRIX_TIER.BASELINE;
          effectiveFeatures = [];
        }
      }
      if (typeof self !== "undefined" && typeof self.navigator !== "undefined" && typeof console !== "undefined") {
        const adapterFeatList = adapter?.features ? Array.from(adapter.features) : [];
        console.info(
          `[kido-webgpu] tier=${formatWebGpuTierCode(effectiveTier)} minSubgroup=${devMinSubgroup} requested=${JSON.stringify(effectiveFeatures)} adapterFeatures=${JSON.stringify(adapterFeatList)}`,
        );
      }
      return {
        device,
        tier: effectiveTier,
        tierCode: formatWebGpuTierCode(effectiveTier),
        tierLabel: formatWebGpuTierLabel(effectiveTier),
        requestedFeatures: effectiveFeatures,
        minSubgroupSize: devMinSubgroup,
        narrowSubgroup: probed.narrowSubgroup || (featureSetHas(devFeatures, WEBGPU_FEATURE_SUBGROUPS) && devMinSubgroup < 32),
      };
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr || new Error("WebGPU adapter.requestDevice failed");
}

function assertSafeNonNegInt(v, label) {
  if (typeof v !== "number" || !Number.isSafeInteger(v) || v < 0) {
    throw new RangeError(`${label} must be a non-negative safe integer`);
  }
}

function alignUp4(len) {
  return Math.max(4, Math.ceil(len / 4) * 4);
}

function toSafeNumber(big, label) {
  if (big < 0n || big > BigInt(Number.MAX_SAFE_INTEGER)) {
    throw new RangeError(`${label} out of safe integer range`);
  }
  return Number(big);
}

/**
 * Decode a validated raw `kmtl_cmd` byte stream into command objects.
 *
 * @param {Uint8Array} bytes
 * @returns {Array<object>}
 */
export function decodeKmtlCmdStream(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const cmds = [];
  let pos = 0;
  while (pos < bytes.byteLength) {
    if (cmds.length >= MAX_CMDS) {
      throw new RangeError("command stream exceeds maximum command count");
    }
    if (bytes.byteLength - pos < 8) {
      throw new RangeError("truncated command header");
    }
    const op = view.getUint16(pos, true);
    const size = view.getUint32(pos + 4, true);
    if (size < 8 || (size & 7) !== 0 || size > bytes.byteLength - pos) {
      throw new RangeError("invalid or misaligned command size");
    }
    switch (op) {
      case KMTL_CMD.BEGIN_COMPUTE:
      case KMTL_CMD.END_ENCODER:
      case KMTL_CMD.BEGIN_BLIT:
        cmds.push({ op });
        break;
      case KMTL_CMD.SET_PIPELINE:
        if (size < 16) throw new RangeError("truncated SET_PIPELINE");
        cmds.push({ op, psoHandle: view.getBigUint64(pos + 8, true) });
        break;
      case KMTL_CMD.SET_BUFFER:
        if (size < 32) throw new RangeError("truncated SET_BUFFER");
        cmds.push({
          op,
          slot: view.getUint32(pos + 8, true),
          bufHandle: view.getBigUint64(pos + 16, true),
          offset: toSafeNumber(view.getBigUint64(pos + 24, true), "SetBuffer offset"),
        });
        break;
      case KMTL_CMD.SET_BUFFER_OFFSET:
        if (size < 24) throw new RangeError("truncated SET_BUFFER_OFFSET");
        cmds.push({
          op,
          slot: view.getUint32(pos + 8, true),
          offset: toSafeNumber(view.getBigUint64(pos + 16, true), "SetBufferOffset offset"),
        });
        break;
      case KMTL_CMD.SET_BYTES: {
        if (size < 16) throw new RangeError("truncated SET_BYTES");
        const slot = view.getUint32(pos + 8, true);
        const length = view.getUint32(pos + 12, true);
        if (length === 0 || length > MAX_SET_BYTES || 16 + length > size) {
          throw new RangeError("invalid SET_BYTES length");
        }
        cmds.push({
          op,
          slot,
          data: bytes.slice(pos + 16, pos + 16 + length),
        });
        break;
      }
      case KMTL_CMD.SET_TG_MEM:
        if (size < 16) throw new RangeError("truncated SET_TG_MEM");
        cmds.push({
          op,
          slot: view.getUint32(pos + 8, true),
          length: view.getUint32(pos + 12, true),
        });
        break;
      case KMTL_CMD.DISPATCH_THREADGROUPS:
      case KMTL_CMD.DISPATCH_THREADS: {
        if (size < 56) throw new RangeError("truncated DISPATCH");
        const grid = [
          toSafeNumber(view.getBigUint64(pos + 8, true), "grid.x"),
          toSafeNumber(view.getBigUint64(pos + 16, true), "grid.y"),
          toSafeNumber(view.getBigUint64(pos + 24, true), "grid.z"),
        ];
        const tgsz = [
          toSafeNumber(view.getBigUint64(pos + 32, true), "tgsz.x"),
          toSafeNumber(view.getBigUint64(pos + 40, true), "tgsz.y"),
          toSafeNumber(view.getBigUint64(pos + 48, true), "tgsz.z"),
        ];
        if (op === KMTL_CMD.DISPATCH_THREADGROUPS) {
          cmds.push({ op, groups: grid, tgsz });
        } else {
          cmds.push({ op, threads: grid, tgsz });
        }
        break;
      }
      case KMTL_CMD.DISPATCH_INDIRECT:
        throw new Error("DISPATCH_INDIRECT is not supported on WebGPU bridge");
      case KMTL_CMD.MEMORY_BARRIER:
        cmds.push({ op });
        break;
      case KMTL_CMD.BLIT_COPY_BUFFER:
        if (size < 48) throw new RangeError("truncated BLIT_COPY_BUFFER");
        cmds.push({
          op,
          srcHandle: view.getBigUint64(pos + 8, true),
          srcOffset: toSafeNumber(view.getBigUint64(pos + 16, true), "srcOffset"),
          dstHandle: view.getBigUint64(pos + 24, true),
          dstOffset: toSafeNumber(view.getBigUint64(pos + 32, true), "dstOffset"),
          size: toSafeNumber(view.getBigUint64(pos + 40, true), "blit size"),
        });
        break;
      case KMTL_CMD.BLIT_FILL_BUFFER:
        if (size < 40) throw new RangeError("truncated BLIT_FILL_BUFFER");
        cmds.push({
          op,
          dstHandle: view.getBigUint64(pos + 8, true),
          offset: toSafeNumber(view.getBigUint64(pos + 16, true), "fill offset"),
          size: toSafeNumber(view.getBigUint64(pos + 24, true), "fill size"),
          value: bytes[pos + 32],
        });
        break;
      default:
        throw new Error(`unsupported kmtl_cmd opcode ${op}`);
    }
    pos += size;
  }
  return cmds;
}

export class WebGpuMetalBridge {
  /**
   * @param {GPUDevice} device
   * @param {string} adapterName
   * @param {Uint8Array | (() => Uint8Array)} shmSource - Live SHM getter (safe across Wasm memory.grow).
   * @param {(metallibBytes: Uint8Array, fnName: string, wgSize: [number, number, number], constants: Array<{index: number, dataType: number, bytes: Uint8Array}>, dynamicTgBytes: number, matrixTier?: number) => { entryPoint: string, wgsl: string, workgroupSize?: [number, number, number], bindings: Array<{ group: number, binding: number, readOnly: boolean, atomic: boolean }> }} compileMetallibFn
   * @param {(metallibBytes: Uint8Array) => Uint8Array} listKernelsFn
   * @param {{ tier?: number, tierCode?: string, tierLabel?: string, requestedFeatures?: string[], registerLibraryFn?: (handle: bigint, bytes: Uint8Array) => Uint8Array, unregisterLibraryFn?: (handle: bigint) => void, compileLibraryKernelFn?: (libHandle: bigint, fnName: string, wgSize: [number, number, number], constants: Array<object>, dynamicTgBytes: number, matrixTier: number) => object, onKernelCompiled?: (info: object) => void }} [options]
   */
  constructor(device, adapterName, shmSource, compileMetallibFn, listKernelsFn, options = {}) {
    if (typeof shmSource !== "function" && !(shmSource instanceof Uint8Array)) {
      throw new TypeError("shmSource must be a Uint8Array or () => Uint8Array");
    }
    this.device = device;
    this.adapterName = adapterName || "Browser WebGPU";
    this._getShm = typeof shmSource === "function" ? shmSource : () => shmSource;
    this.compileMetallib = compileMetallibFn;
    this.listKernels = listKernelsFn;

    const probed = probeAdapterCapabilities(device);
    const probedTier = typeof options.tier === "number" ? options.tier : probed.tier;
    this.tier = probedTier;
    this.tierCode = options.tierCode || formatWebGpuTierCode(probedTier);
    this.tierLabel = options.tierLabel || formatWebGpuTierLabel(probedTier);
    this.requestedFeatures = Array.isArray(options.requestedFeatures)
      ? [...options.requestedFeatures]
      : [];
    this.minSubgroupSize =
      typeof options.minSubgroupSize === "number"
        ? options.minSubgroupSize
        : probed.minSubgroupSize;
    this.narrowSubgroup = Boolean(options.narrowSubgroup ?? probed.narrowSubgroup);

    this._registerLibrary =
      typeof options.registerLibraryFn === "function" ? options.registerLibraryFn : null;
    this._unregisterLibrary =
      typeof options.unregisterLibraryFn === "function" ? options.unregisterLibraryFn : null;
    this._compileLibraryKernel =
      typeof options.compileLibraryKernelFn === "function"
        ? options.compileLibraryKernelFn
        : null;
    this._onKernelCompiled =
      typeof options.onKernelCompiled === "function" ? options.onKernelCompiled : null;

    this.compiledKernelCount = 0;
    this.compiledKernelNames = [];

    this._nextGen = 1;
    this._resetGen = 1;
    this._commitChain = Promise.resolve();
    this._lostReason = null;
    this._epochMs = performance.now();
    this._lastTiming = { startNs: 0n, endNs: 0n };

    this.buffers = new Map();
    this.libraries = new Map();
    this.functions = new Map();
    this.pipelines = new Map();

    if (device.lost && typeof device.lost.then === "function") {
      device.lost.then((info) => {
        this._lostReason = info?.message || "WebGPU device lost";
      });
    }
    if (typeof device.addEventListener === "function") {
      device.addEventListener("uncapturederror", (ev) => {
        if (ev?.error?.message && !this._lostReason) {
          // Record fatal device-level OOM/internal errors without crashing the worker.
          if (ev.error.constructor?.name === "GPUInternalError") {
            this._lostReason = ev.error.message;
          }
        }
      });
    }
  }

  static formatAdapterName(adapter) {
    const info = adapter?.info;
    if (info) {
      const desc = typeof info.description === "string" ? info.description.trim() : "";
      const dev = typeof info.device === "string" ? info.device.trim() : "";
      const vendor = typeof info.vendor === "string" ? info.vendor.trim() : "";
      const arch = typeof info.architecture === "string" ? info.architecture.trim() : "";
      if (desc) {
        return desc.toLowerCase().includes("webgpu") ? desc : `${desc} (WebGPU)`;
      }
      if (dev) {
        const prefix = vendor && !dev.toLowerCase().startsWith(vendor.toLowerCase())
          ? `${vendor} `
          : "";
        return `${prefix}${dev} (WebGPU)`;
      }
      const parts = [vendor, arch].filter(Boolean);
      if (parts.length > 0) {
        return `WebGPU (${parts.join(" / ")})`;
      }
    }
    return "Browser WebGPU (Metal)";
  }

  static async create(shmSource, compileMetallibFn, listKernelsFn, options = {}) {
    const gpuObj = options.gpu || (typeof self !== "undefined" ? self.navigator?.gpu : null);
    if (!gpuObj || typeof gpuObj.requestAdapter !== "function") {
      return null;
    }
    const adapter = await gpuObj.requestAdapter({
      powerPreference: "high-performance",
    });
    if (!adapter) {
      return null;
    }
    const negotiated = await requestTieredDevice(adapter);
    const adapterName = WebGpuMetalBridge.formatAdapterName(adapter);
    return new WebGpuMetalBridge(
      negotiated.device,
      adapterName,
      shmSource,
      compileMetallibFn,
      listKernelsFn,
      {
        ...options,
        tier: negotiated.tier,
        tierCode: negotiated.tierCode,
        tierLabel: negotiated.tierLabel,
        requestedFeatures: negotiated.requestedFeatures,
        minSubgroupSize: negotiated.minSubgroupSize,
        narrowSubgroup: negotiated.narrowSubgroup,
      },
    );
  }

  getCapabilityInfo() {
    return {
      available: true,
      adapterName: this.adapterName,
      tier: this.tier,
      tierCode: this.tierCode,
      tierLabel: this.tierLabel,
      features: [...this.requestedFeatures],
      minSubgroupSize: this.minSubgroupSize,
      narrowSubgroup: this.narrowSubgroup,
      compiledKernelCount: this.compiledKernelCount,
    };
  }

  getDeviceLimits() {
    const lim = this.device.limits || {};
    const maxInv = Math.max(1, Math.min(1024, lim.maxComputeInvocationsPerWorkgroup || 256));
    return {
      name: this.adapterName,
      maxBufferBytes: Math.min(
        lim.maxBufferSize || 256 * 1024 * 1024,
        lim.maxStorageBufferBindingSize || 128 * 1024 * 1024,
      ),
      maxTgX: Math.max(1, Math.min(maxInv, lim.maxComputeWorkgroupSizeX || 256)),
      maxTgY: Math.max(1, Math.min(maxInv, lim.maxComputeWorkgroupSizeY || 256)),
      maxTgZ: Math.max(1, Math.min(64, lim.maxComputeWorkgroupSizeZ || 64)),
      maxTgMem: Math.max(16384, Math.min(32768, lim.maxComputeWorkgroupStorageSize || 16384)),
      // Metal permits 1-byte aligned SetBuffer offsets (used by Apple MLX bool/u8/f16 sub-tensors);
      // offsets unaligned to minStorageBufferOffsetAlignment are shadowed transparently.
      minBufAlign: 1,
      maxWorkgroups: Math.max(1, lim.maxComputeWorkgroupsPerDimension || 65535),
    };
  }

  isLost() {
    return this._lostReason !== null;
  }

  _assertAlive() {
    if (this._lostReason) {
      throw new Error(this._lostReason);
    }
  }

  async createBuffer(handle, shmOffset, alignedLen) {
    this._assertAlive();
    assertSafeNonNegInt(shmOffset, "shmOffset");
    assertSafeNonNegInt(alignedLen, "alignedLen");
    if (alignedLen === 0) {
      throw new RangeError("alignedLen must be > 0");
    }
    const shm = this._getShm();
    const size = alignUp4(alignedLen);
    const maxBuf = this.device.limits?.maxBufferSize ?? 256 * 1024 * 1024;
    if (size > maxBuf || shmOffset + size > shm.byteLength) {
      throw new RangeError("buffer exceeds SHM or WebGPU maxBufferSize bounds");
    }
    this.destroyBuffer(handle);
    const rg = this._resetGen;
    this.device.pushErrorScope("out-of-memory");
    let scopePopped = false;
    let gpuBuffer = null;
    try {
      gpuBuffer = this.device.createBuffer({
        label: `kmtl-buf-${handle}`,
        size,
        usage:
          GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_DST |
          GPUBufferUsage.COPY_SRC,
      });
      scopePopped = true;
      const oomErr = await this.device.popErrorScope();
      if (oomErr) {
        gpuBuffer.destroy();
        gpuBuffer = null;
        const e = new Error(`WebGPU buffer OOM: ${oomErr.message}`);
        e.kmtlStatus = KMTL_STATUS.ERR_NOMEM;
        throw e;
      }
      if (this._resetGen !== rg) {
        gpuBuffer.destroy();
        gpuBuffer = null;
        throw new Error("WebGPU bridge reset while creating buffer");
      }
      const gen = this._nextGen++;
      this.buffers.set(handle, { shmOffset, size, gen, gpuBuffer });
      gpuBuffer = null;
    } finally {
      if (!scopePopped) {
        await this.device.popErrorScope().catch(() => {});
      }
      if (gpuBuffer) {
        gpuBuffer.destroy();
      }
    }
  }

  destroyBuffer(handle) {
    const rec = this.buffers.get(handle);
    if (rec) {
      rec.gpuBuffer.destroy();
      this.buffers.delete(handle);
    }
  }

  _compileKernelFromLib(libRec, name, wgSize, constants, dynamicTgBytes, gridSize = null) {
    if (libRec.cachedInWasm && this._compileLibraryKernel) {
      return this._compileLibraryKernel(
        libRec.handle,
        name,
        wgSize,
        constants,
        dynamicTgBytes,
        this.tier,
        gridSize,
      );
    }
    return this.compileMetallib(
      libRec.bytes,
      name,
      wgSize,
      constants,
      dynamicTgBytes,
      this.tier,
      gridSize,
    );
  }

  createLibraryData(handle, metallibBytes) {
    this._assertAlive();
    if (this._registerLibrary && this._compileLibraryKernel) {
      const nulSeparatedNames = this._registerLibrary(handle, metallibBytes);
      this.libraries.set(handle, {
        handle,
        cachedInWasm: true,
        bytes: null,
        byteLength: metallibBytes.byteLength,
      });
      return nulSeparatedNames;
    }
    const copy = new Uint8Array(metallibBytes);
    const nulSeparatedNames = this.listKernels(copy);
    this.libraries.set(handle, {
      handle,
      cachedInWasm: false,
      bytes: copy,
      byteLength: copy.byteLength,
    });
    return nulSeparatedNames;
  }

  destroyLibrary(handle) {
    const rec = this.libraries.get(handle);
    if (rec) {
      if (rec.cachedInWasm && this._unregisterLibrary) {
        try {
          this._unregisterLibrary(handle);
        } catch {
          // Ignore teardown errors when Wasm state was already reset.
        }
      }
      this.libraries.delete(handle);
    }
  }

  createFunction(handle, libHandle, name, constants = []) {
    this._assertAlive();
    const libRec = this.libraries.get(libHandle);
    if (!libRec) {
      throw new Error(`unknown library handle ${libHandle}`);
    }
    const copiedConsts = constants.map((c) => ({
      index: c.index,
      dataType: c.dataType,
      bytes: new Uint8Array(c.bytes),
    }));
    // Probe air2-naga lowering immediately so missing or invalid kernels fail at CreateFunction.
    this._compileKernelFromLib(libRec, name, [64, 1, 1], copiedConsts, 0);
    this.functions.set(handle, {
      libRec,
      name,
      constants: copiedConsts,
    });
  }

  destroyFunction(handle) {
    this.functions.delete(handle);
  }

  createComputePipeline(handle, fnHandle, requestedMaxThreads) {
    this._assertAlive();
    const fnRec = this.functions.get(fnHandle);
    if (!fnRec) {
      throw new Error(`unknown function handle ${fnHandle}`);
    }
    this.pipelines.set(handle, {
      libRec: fnRec.libRec,
      name: fnRec.name,
      constants: fnRec.constants,
      cache: new Map(),
    });
    const lim = this.getDeviceLimits();
    const maxTg = requestedMaxThreads > 0
      ? Math.min(requestedMaxThreads, lim.maxTgX)
      : lim.maxTgX;
    return {
      maxTotalThreads: maxTg,
      execWidth: 32,
    };
  }

  destroyPipeline(handle) {
    this.pipelines.delete(handle);
  }

  closeClient(pipelines, functions, libraries, buffers) {
    for (const h of pipelines) this.destroyPipeline(h);
    for (const h of functions) this.destroyFunction(h);
    for (const h of libraries) this.destroyLibrary(h);
    for (const h of buffers) this.destroyBuffer(h);
  }

  reset() {
    this._resetGen++;
    for (const rec of this.buffers.values()) {
      rec.gpuBuffer.destroy();
    }
    if (this._unregisterLibrary) {
      for (const [handle, rec] of this.libraries.entries()) {
        if (rec.cachedInWasm) {
          try {
            this._unregisterLibrary(handle);
          } catch {
            // Ignore teardown errors when Wasm state was already reset.
          }
        }
      }
    }
    this.buffers.clear();
    this.libraries.clear();
    this.functions.clear();
    this.pipelines.clear();
    this.compiledKernelCount = 0;
    this.compiledKernelNames.length = 0;
  }

  async _getOrCompilePipeline(psoHandle, wgSize, dynamicTgBytes, expectedResetGen, gridSize = null) {
    this._assertAlive();
    if (this._resetGen !== expectedResetGen) {
      throw new Error("WebGPU bridge reset while compiling pipeline");
    }
    const pso = this.pipelines.get(psoHandle);
    if (!pso) {
      throw new Error(`unknown pipeline handle ${psoHandle}`);
    }
    const gridTag = gridSize ? `:g${gridSize[0]}x${gridSize[1]}x${gridSize[2]}` : "";
    const key = `${wgSize[0]}x${wgSize[1]}x${wgSize[2]}:${dynamicTgBytes}${gridTag}`;
    const cached = pso.cache.get(key);
    if (cached) {
      return cached;
    }
    const tCompile0 = performance.now();
    const compiled = this._compileKernelFromLib(
      pso.libRec,
      pso.name,
      wgSize,
      pso.constants,
      dynamicTgBytes,
      gridSize,
    );
    this.device.pushErrorScope("validation");
    let scopePopped = false;
    let pipeline;
    let bindGroupLayout = null;
    try {
      const module = this.device.createShaderModule({
        label: pso.name,
        code: compiled.wgsl,
      });
      let layout = "auto";
      if (
        typeof this.device.createBindGroupLayout === "function" &&
        typeof this.device.createPipelineLayout === "function"
      ) {
        const shaderStageCompute =
          typeof GPUShaderStage !== "undefined" ? GPUShaderStage.COMPUTE : 0x4;
        bindGroupLayout = this.device.createBindGroupLayout({
          label: `${pso.name}-bgl`,
          entries: (compiled.bindings || []).map((b) => ({
            binding: b.binding,
            visibility: shaderStageCompute,
            buffer: {
              type: b.readOnly ? "read-only-storage" : "storage",
            },
          })),
        });
        layout = this.device.createPipelineLayout({
          label: `${pso.name}-layout`,
          bindGroupLayouts: [bindGroupLayout],
        });
      }
      pipeline = await this.device.createComputePipelineAsync({
        label: pso.name,
        layout,
        compute: {
          module,
          entryPoint: compiled.entryPoint,
        },
      });
      scopePopped = true;
      const valErr = await this.device.popErrorScope();
      if (valErr) {
        throw new Error(`WebGPU pipeline validation failed: ${valErr.message}`);
      }
      if (this._resetGen !== expectedResetGen) {
        throw new Error("WebGPU bridge reset while compiling pipeline");
      }
    } finally {
      if (!scopePopped) {
        await this.device.popErrorScope().catch(() => {});
      }
    }
    const compileMs = Math.max(0.1, performance.now() - tCompile0);
    const entry = {
      pipeline,
      bindGroupLayout,
      entryPoint: compiled.entryPoint,
      workgroupSize: compiled.workgroupSize || wgSize,
      bindings: compiled.bindings,
    };
    if (pso.cache.size >= MAX_PSO_CACHE_ENTRIES) {
      const oldestKey = pso.cache.keys().next().value;
      pso.cache.delete(oldestKey);
    }
    pso.cache.set(key, entry);
    this.compiledKernelCount++;
    if (!this.compiledKernelNames.includes(pso.name)) {
      this.compiledKernelNames.push(pso.name);
      if (this.compiledKernelNames.length > MAX_COMPILED_KERNEL_HISTORY) {
        this.compiledKernelNames.shift();
      }
    }
    if (this._onKernelCompiled) {
      try {
        this._onKernelCompiled({
          name: pso.name,
          entryPoint: compiled.entryPoint,
          wgSize: entry.workgroupSize,
          dynamicTgBytes,
          compileMs,
          totalCompiled: this.compiledKernelCount,
          tier: this.tier,
          tierCode: this.tierCode,
          tierLabel: this.tierLabel,
        });
      } catch {
        // Telemetry callback must never fail GPU execution.
      }
    }
    return entry;
  }

  commit(commands) {
    const run = this._commitChain.then(() => this._commitImpl(commands));
    this._commitChain = run.catch(() => {});
    return run;
  }

  async waitQueue() {
    await this._commitChain;
    return this._lastTiming;
  }

  async _commitImpl(commands) {
    this._assertAlive();
    const rg = this._resetGen;
    const startNs = BigInt(Math.max(0, Math.round((performance.now() - this._epochMs) * 1e6)));
    const limits = this.device.limits || {};
    const maxGroups = limits.maxComputeWorkgroupsPerDimension ?? 65535;
    const minOffsetAlign = limits.minStorageBufferOffsetAlignment ?? 256;
    const maxBindingSize = limits.maxStorageBufferBindingSize ?? 128 * 1024 * 1024;
    const maxTgMem = Math.max(16384, Math.min(32768, limits.maxComputeWorkgroupStorageSize ?? 16384));

    let encoder = null;
    const uploadedInBatch = new Set();
    const touchedWritable = new Map();
    const tempBuffers = [];
    const liveStaging = new Set();

    const flushGpuBatch = async () => {
      if (!encoder) {
        return;
      }
      if (this._resetGen !== rg) {
        encoder = null;
        throw new Error("WebGPU bridge reset while flushing batch");
      }
      const readbacks = [];
      for (const [handle, gen] of touchedWritable.entries()) {
        const brec = this.buffers.get(handle);
        if (!brec || brec.gen !== gen) continue;
        const staging = this.device.createBuffer({
          size: brec.size,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        liveStaging.add(staging);
        encoder.copyBufferToBuffer(brec.gpuBuffer, 0, staging, 0, brec.size);
        readbacks.push({ handle, gen, shmOffset: brec.shmOffset, size: brec.size, staging });
      }
      this.device.queue.submit([encoder.finish()]);
      encoder = null;
      uploadedInBatch.clear();
      touchedWritable.clear();

      for (const rb of readbacks) {
        await rb.staging.mapAsync(GPUMapMode.READ);
        if (this._resetGen !== rg) {
          rb.staging.unmap();
          rb.staging.destroy();
          liveStaging.delete(rb.staging);
          throw new Error("WebGPU bridge reset during readback");
        }
        const mapped = new Uint8Array(rb.staging.getMappedRange());
        // Re-fetch live Wasm SHM view after await in case linear memory grew.
        const shm = this._getShm();
        const live = this.buffers.get(rb.handle);
        if (
          live &&
          live.gen === rb.gen &&
          live.shmOffset + rb.size <= shm.byteLength
        ) {
          shm.set(mapped.subarray(0, rb.size), live.shmOffset);
        }
        rb.staging.unmap();
        rb.staging.destroy();
        liveStaging.delete(rb.staging);
      }
    };

    let curPso = null;
    const slotBindings = new Map();
    const tgMemLengths = new Map();

    this.device.pushErrorScope("validation");
    let scopePopped = false;
    try {
      for (const cmd of commands) {
        switch (cmd.op) {
          case KMTL_CMD.BEGIN_COMPUTE:
            slotBindings.clear();
            tgMemLengths.clear();
            curPso = null;
            break;
          case KMTL_CMD.BEGIN_BLIT:
            await flushGpuBatch();
            slotBindings.clear();
            tgMemLengths.clear();
            curPso = null;
            break;
          case KMTL_CMD.END_ENCODER:
            slotBindings.clear();
            tgMemLengths.clear();
            curPso = null;
            break;
          case KMTL_CMD.SET_PIPELINE:
            curPso = cmd.psoHandle;
            break;
          case KMTL_CMD.SET_BUFFER: {
            if (cmd.bufHandle === 0n || cmd.bufHandle === 0) {
              slotBindings.delete(cmd.slot);
            } else {
              const offset = cmd.offset ?? 0;
              assertSafeNonNegInt(offset, "SetBuffer offset");
              slotBindings.set(cmd.slot, {
                type: "buf",
                handle: cmd.bufHandle,
                offset,
              });
            }
            break;
          }
          case KMTL_CMD.SET_BUFFER_OFFSET: {
            const offset = cmd.offset ?? 0;
            assertSafeNonNegInt(offset, "SetBufferOffset offset");
            const prev = slotBindings.get(cmd.slot);
            if (prev && prev.type === "buf") {
              prev.offset = offset;
            }
            break;
          }
          case KMTL_CMD.SET_BYTES: {
            const data = new Uint8Array(cmd.data);
            if (data.byteLength === 0 || data.byteLength > MAX_SET_BYTES) {
              throw new RangeError("SetBytes payload length out of range");
            }
            slotBindings.set(cmd.slot, { type: "bytes", data });
            break;
          }
          case KMTL_CMD.SET_TG_MEM: {
            assertSafeNonNegInt(cmd.slot, "SetTgMem slot");
            assertSafeNonNegInt(cmd.length, "SetTgMem length");
            if (cmd.length > maxTgMem) {
              throw new RangeError(`SetTgMem length exceeds ${maxTgMem}`);
            }
            if (cmd.length === 0) {
              tgMemLengths.delete(cmd.slot);
            } else {
              tgMemLengths.set(cmd.slot, cmd.length);
            }
            break;
          }
          case KMTL_CMD.DISPATCH_THREADGROUPS:
          case KMTL_CMD.DISPATCH_THREADS: {
            if (curPso === null) {
              throw new Error("dispatch without bound pipeline");
            }
            const wgSize = cmd.tgsz || [64, 1, 1];
            for (let d = 0; d < 3; d++) {
              assertSafeNonNegInt(wgSize[d], "wgSize");
              if (wgSize[d] === 0) {
                throw new RangeError("wgSize components must be > 0");
              }
            }
            const rawGrid =
              cmd.op === KMTL_CMD.DISPATCH_THREADGROUPS ? cmd.groups : cmd.threads;
            const effWgSize = [wgSize[0], wgSize[1], wgSize[2]];
            const groups = [0, 0, 0];
            let gridSize = null;
            for (let d = 0; d < 3; d++) {
              assertSafeNonNegInt(rawGrid[d], "dispatch grid");
              if (rawGrid[d] === 0) {
                throw new RangeError("dispatch grid components must be > 0");
              }
              if (cmd.op === KMTL_CMD.DISPATCH_THREADS) {
                effWgSize[d] = Math.min(wgSize[d], rawGrid[d]);
                groups[d] = Math.ceil(rawGrid[d] / effWgSize[d]);
              } else {
                groups[d] = rawGrid[d];
              }
              if (groups[d] > maxGroups) {
                throw new RangeError(`dispatch workgroup count exceeds ${maxGroups}`);
              }
            }
            if (
              cmd.op === KMTL_CMD.DISPATCH_THREADS &&
              (groups[0] * effWgSize[0] !== rawGrid[0] ||
                groups[1] * effWgSize[1] !== rawGrid[1] ||
                groups[2] * effWgSize[2] !== rawGrid[2])
            ) {
              gridSize = [rawGrid[0], rawGrid[1], rawGrid[2]];
            }

            let rawTgBytes = 0;
            for (const len of tgMemLengths.values()) {
              if (len > rawTgBytes) {
                rawTgBytes = len;
              }
            }
            const dynamicTgBytes = rawTgBytes > 0 ? alignUp4(rawTgBytes) : 0;

            const compiled = await this._getOrCompilePipeline(
              curPso,
              effWgSize,
              dynamicTgBytes,
              rg,
              gridSize,
            );
            if (this._resetGen !== rg) {
              throw new Error("WebGPU bridge reset while preparing dispatch");
            }
            if (!encoder) {
              encoder = this.device.createCommandEncoder({ label: "kmtl-commit" });
            }
            const bgEntries = [];
            const postCopybacks = [];
            const sub4Writebacks = [];
            let shm = this._getShm();
            // WebGPU forbids combining STORAGE_READ_ONLY and STORAGE_READ_WRITE on
            // the same GPUBuffer within one dispatch (common with MLX MTLHeap pools),
            // and requires 256-byte offset alignment. Shadow aliased or unaligned
            // slices via GPU copyBufferToBuffer (4-byte aligned) or SHM staging (sub-4-byte).
            const writableInDispatch = new Set();
            for (const binfo of compiled.bindings) {
              if (!binfo.readOnly) {
                const bound = slotBindings.get(binfo.binding);
                if (bound && bound.type === "buf") {
                  writableInDispatch.add(bound.handle);
                }
              }
            }

            for (const binfo of compiled.bindings) {
              const bound = slotBindings.get(binfo.binding);
              if (!bound) {
                throw new Error(`missing binding at slot ${binfo.binding}`);
              }
              if (bound.type === "buf") {
                const brec = this.buffers.get(bound.handle);
                if (!brec) {
                  throw new Error(`unknown buffer handle ${bound.handle}`);
                }
                if (bound.offset >= brec.size) {
                  throw new RangeError("SetBuffer offset out of bounds");
                }
                const bindSize = brec.size - bound.offset;
                if (bindSize === 0 || bindSize > maxBindingSize) {
                  throw new RangeError("storage buffer binding size out of limits");
                }
                const sub4 = (bound.offset & 3) !== 0;
                const unaligned = bound.offset % minOffsetAlign !== 0;
                const roAliased = binfo.readOnly && writableInDispatch.has(bound.handle);

                if (sub4 && touchedWritable.has(bound.handle)) {
                  await flushGpuBatch();
                  if (this._resetGen !== rg) {
                    throw new Error("WebGPU bridge reset while preparing sub-4-byte slice");
                  }
                  if (!encoder) {
                    encoder = this.device.createCommandEncoder({ label: "kmtl-commit" });
                  }
                  shm = this._getShm();
                }

                if (!sub4 && !uploadedInBatch.has(bound.handle)) {
                  if (brec.shmOffset + brec.size > shm.byteLength) {
                    throw new RangeError("buffer SHM slice out of bounds");
                  }
                  this.device.queue.writeBuffer(
                    brec.gpuBuffer,
                    0,
                    shm.subarray(brec.shmOffset, brec.shmOffset + brec.size),
                  );
                  uploadedInBatch.add(bound.handle);
                }
                if (!binfo.readOnly && !sub4) {
                  touchedWritable.set(bound.handle, brec.gen);
                }
                if (sub4) {
                  if (brec.shmOffset + bound.offset + bindSize > shm.byteLength) {
                    throw new RangeError("sub-4-byte SHM slice out of bounds");
                  }
                  const alignedSize = alignUp4(bindSize);
                  const padded = new Uint8Array(alignedSize);
                  padded.set(
                    shm.subarray(
                      brec.shmOffset + bound.offset,
                      brec.shmOffset + bound.offset + bindSize,
                    ),
                  );
                  const usage = binfo.readOnly
                    ? GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
                    : GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
                  const shadow = this.device.createBuffer({
                    label: "kmtl-sub4-shadow-buf",
                    size: alignedSize,
                    usage,
                  });
                  this.device.queue.writeBuffer(shadow, 0, padded);
                  tempBuffers.push(shadow);
                  if (!binfo.readOnly) {
                    sub4Writebacks.push({
                      shadow,
                      alignedSize,
                      handle: bound.handle,
                      gen: brec.gen,
                      dstShmOffset: brec.shmOffset + bound.offset,
                      size: bindSize,
                    });
                  }
                  bgEntries.push({
                    binding: binfo.binding,
                    resource: {
                      buffer: shadow,
                      offset: 0,
                      size: alignedSize,
                    },
                  });
                } else if (unaligned || roAliased) {
                  const alignedSize = alignUp4(bindSize);
                  const usage = binfo.readOnly
                    ? GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
                    : GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
                  const shadow = this.device.createBuffer({
                    label: "kmtl-shadow-buf",
                    size: alignedSize,
                    usage,
                  });
                  encoder.copyBufferToBuffer(brec.gpuBuffer, bound.offset, shadow, 0, bindSize);
                  tempBuffers.push(shadow);
                  if (!binfo.readOnly) {
                    postCopybacks.push({
                      shadow,
                      dstBuffer: brec.gpuBuffer,
                      dstOffset: bound.offset,
                      size: bindSize,
                    });
                  }
                  bgEntries.push({
                    binding: binfo.binding,
                    resource: {
                      buffer: shadow,
                      offset: 0,
                      size: alignedSize,
                    },
                  });
                } else {
                  bgEntries.push({
                    binding: binfo.binding,
                    resource: {
                      buffer: brec.gpuBuffer,
                      offset: bound.offset,
                      size: bindSize,
                    },
                  });
                }
              } else {
                const aligned = alignUp4(bound.data.byteLength);
                const padded = new Uint8Array(aligned);
                padded.set(bound.data);
                const tmp = this.device.createBuffer({
                  size: aligned,
                  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
                });
                this.device.queue.writeBuffer(tmp, 0, padded);
                tempBuffers.push(tmp);
                bgEntries.push({
                  binding: binfo.binding,
                  resource: { buffer: tmp },
                });
              }
            }

            const bg = this.device.createBindGroup({
              layout: compiled.bindGroupLayout || compiled.pipeline.getBindGroupLayout(0),
              entries: bgEntries,
            });
            const pass = encoder.beginComputePass();
            pass.setPipeline(compiled.pipeline);
            pass.setBindGroup(0, bg);
            pass.dispatchWorkgroups(groups[0], groups[1], groups[2]);
            pass.end();
            for (const cb of postCopybacks) {
              encoder.copyBufferToBuffer(cb.shadow, 0, cb.dstBuffer, cb.dstOffset, cb.size);
            }
            if (sub4Writebacks.length > 0) {
              const sub4Readbacks = [];
              for (const wb of sub4Writebacks) {
                const staging = this.device.createBuffer({
                  size: wb.alignedSize,
                  usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
                });
                liveStaging.add(staging);
                encoder.copyBufferToBuffer(wb.shadow, 0, staging, 0, wb.alignedSize);
                sub4Readbacks.push({ ...wb, staging });
              }
              await flushGpuBatch();
              for (const rb of sub4Readbacks) {
                await rb.staging.mapAsync(GPUMapMode.READ);
                if (this._resetGen !== rg) {
                  rb.staging.unmap();
                  rb.staging.destroy();
                  liveStaging.delete(rb.staging);
                  throw new Error("WebGPU bridge reset during sub-4-byte readback");
                }
                const mapped = new Uint8Array(rb.staging.getMappedRange());
                const liveShm = this._getShm();
                const live = this.buffers.get(rb.handle);
                if (live && live.gen === rb.gen && rb.dstShmOffset + rb.size <= liveShm.byteLength) {
                  liveShm.set(mapped.subarray(0, rb.size), rb.dstShmOffset);
                }
                rb.staging.unmap();
                rb.staging.destroy();
                liveStaging.delete(rb.staging);
                uploadedInBatch.delete(rb.handle);
              }
            }
            break;
          }
          case KMTL_CMD.BLIT_COPY_BUFFER: {
            const s = this.buffers.get(cmd.srcHandle);
            const d = this.buffers.get(cmd.dstHandle);
            if (!s || !d) {
              throw new Error("unknown buffer handle in BLIT_COPY_BUFFER");
            }
            const shm = this._getShm();
            assertSafeNonNegInt(cmd.srcOffset, "srcOffset");
            assertSafeNonNegInt(cmd.dstOffset, "dstOffset");
            assertSafeNonNegInt(cmd.size, "size");
            if (
              cmd.srcOffset + cmd.size > s.size ||
              cmd.dstOffset + cmd.size > d.size ||
              s.shmOffset + cmd.srcOffset + cmd.size > shm.byteLength ||
              d.shmOffset + cmd.dstOffset + cmd.size > shm.byteLength
            ) {
              throw new RangeError("BLIT_COPY_BUFFER out of buffer/SHM bounds");
            }
            shm.copyWithin(
              d.shmOffset + cmd.dstOffset,
              s.shmOffset + cmd.srcOffset,
              s.shmOffset + cmd.srcOffset + cmd.size,
            );
            break;
          }
          case KMTL_CMD.BLIT_FILL_BUFFER: {
            const d = this.buffers.get(cmd.dstHandle);
            if (!d) {
              throw new Error("unknown buffer handle in BLIT_FILL_BUFFER");
            }
            const shm = this._getShm();
            assertSafeNonNegInt(cmd.offset, "offset");
            assertSafeNonNegInt(cmd.size, "size");
            if (
              cmd.offset + cmd.size > d.size ||
              d.shmOffset + cmd.offset + cmd.size > shm.byteLength
            ) {
              throw new RangeError("BLIT_FILL_BUFFER out of buffer/SHM bounds");
            }
            shm.fill(
              cmd.value & 0xff,
              d.shmOffset + cmd.offset,
              d.shmOffset + cmd.offset + cmd.size,
            );
            break;
          }
          default:
            break;
        }
      }

      await flushGpuBatch();
      scopePopped = true;
      const valErr = await this.device.popErrorScope();
      if (valErr) {
        throw new Error(`WebGPU commit validation failed: ${valErr.message}`);
      }
      const endNs = BigInt(Math.max(0, Math.round((performance.now() - this._epochMs) * 1e6)));
      this._lastTiming = {
        startNs,
        endNs: endNs > startNs ? endNs : startNs + 1n,
      };
      return this._lastTiming;
    } finally {
      if (!scopePopped) {
        await this.device.popErrorScope().catch(() => {});
      }
      for (const sb of liveStaging) {
        sb.destroy();
      }
      liveStaging.clear();
      for (const tmp of tempBuffers) {
        tmp.destroy();
      }
    }
  }
}
