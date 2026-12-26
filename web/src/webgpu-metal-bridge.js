/**
 * Browser WebGPU bridge for `kido-virtio-metal` + `air2-naga`.
 *
 * Executes validated `kmtl_proto` compute/blit operations directly against
 * `self.navigator.gpu` inside the VM Web Worker, reading/writing guest buffers
 * in the Wasm VirtIO-Metal 64-bit SHM BAR4 aperture with zero server proxy.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

import { toUnsharedBytes } from "./mips-hud.js";
import {
  KMTL_GFX_CMD,
  MTL_FUNCTION_TYPE,
  SAMPLER_BINDING_BASE,
  TEXTURE_BINDING_BASE,
  WebGpuGraphicsEngine,
  decodeGraphicsCmd,
  filterBindingsForEntryPoint,
  reflectWgslModule,
} from "./webgpu-graphics.js";

export { KMTL_GFX_CMD, MTL_FUNCTION_TYPE, WebGpuGraphicsEngine };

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
  ...KMTL_GFX_CMD,
});

export const KMTL_STATUS = Object.freeze({
  OK: 0,
  ERR_PERM: -1,
  ERR_NOENT: -2,
  ERR_IO: -5,
  ERR_NOMEM: -12,
  ERR_BUSY: -16,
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
export const WEBGPU_FEATURE_SUBGROUP_SIZE_CONTROL = "subgroup-size-control";
export const WEBGPU_FEATURE_TEXTURE_COMPRESSION_BC = "texture-compression-bc";

const MAX_SET_BYTES = 4096;
const MAX_PSO_CACHE_ENTRIES = 64;
const MAX_CMDS = 8192;
const MAX_COMPILED_KERNEL_HISTORY = 64;
export const DIRTY_CHUNK_BYTES = 16384;
const DIRTY_CHUNK_SHIFT = 14;
const MAX_STAGING_POOL_BUFFERS = 4;
const MAX_STAGING_POOL_TOTAL_BYTES = 32 * 1024 * 1024;
const MAX_STAGING_BATCH_BYTES = 64 * 1024 * 1024;
const LARGE_BUFFER_OOM_SCOPE_BYTES = 64 * 1024 * 1024;
const COMPUTE_INLINE_RING_BYTES = 256 * 1024;
export const KMGP_MAGIC = 0x50474d4b; // "KMGP"
export const KMGP_VERSION = 1;
const KMGP_HDR_LEN = 16;
const MAX_WGSL_CACHE = 256;

const _cpTextEnc = new TextEncoder();
const _cpTextDec = new TextDecoder();

function bytesToHex(u8) {
  let out = "";
  for (let i = 0; i < u8.byteLength; i++) {
    out += u8[i].toString(16).padStart(2, "0");
  }
  return out;
}

function fallbackHashHex(u8) {
  let h1 = 0x811c9dc5 | 0;
  let h2 = 0x9e3779b9 | 0;
  let h3 = 0x243f6a88 | 0;
  let h4 = 0x85a308d3 | 0;
  for (let i = 0; i < u8.byteLength; i++) {
    const b = u8[i];
    h1 = Math.imul(h1 ^ b, 0x01000193);
    h2 = Math.imul(h2 ^ (b + i), 0x85ebca6b);
    h3 = Math.imul(h3 ^ (b + (i << 1)), 0xc2b2ae35);
    h4 = Math.imul(h4 ^ (b ^ 0xa5), 0x27d4eb2f);
  }
  return (
    (h1 >>> 0).toString(16).padStart(8, "0") +
    (h2 >>> 0).toString(16).padStart(8, "0") +
    (h3 >>> 0).toString(16).padStart(8, "0") +
    (h4 >>> 0).toString(16).padStart(8, "0")
  );
}

async function sha256HexAsync(bytes) {
  const safe = toUnsharedBytes(bytes);
  try {
    const subtle = globalThis.crypto?.subtle;
    if (subtle && typeof subtle.digest === "function") {
      const digest = await subtle.digest("SHA-256", safe);
      return bytesToHex(new Uint8Array(digest));
    }
  } catch {
    // Fallback to deterministic hash if subtle crypto is unavailable.
  }
  return fallbackHashHex(safe);
}

function formatConstantsKey(constants) {
  if (!Array.isArray(constants) || constants.length === 0) return "";
  return constants
    .map((c) => `${c.index}:${c.dataType}:${bytesToHex(c.bytes || new Uint8Array(0))}`)
    .join(",");
}

/**
 * Fast 4-lane MSB-safe 64-bit fingerprint over a Uint32Array word range.
 * Writes two unsigned 32-bit hash words into `out[0]` and `out[1]`.
 *
 * @param {Uint32Array} u32
 * @param {number} start
 * @param {number} end
 * @param {Uint32Array} out
 */
export function computeChunkHash64(u32, start, end, out) {
  let h1 = 0x811c9dc5 | 0;
  let h2 = 0x9e3779b9 | 0;
  let h3 = 0x243f6a88 | 0;
  let h4 = 0x85a308d3 | 0;
  let i = start;
  const end8 = end - 7;
  for (; i < end8; i += 8) {
    h1 = Math.imul((h1 ^ u32[i]) ^ (h1 >>> 15), 0x85ebca6b);
    h2 = Math.imul((h2 ^ u32[i + 1]) ^ (h2 >>> 15), 0xc2b2ae35);
    h3 = Math.imul((h3 ^ u32[i + 2]) ^ (h3 >>> 15), 0x27d4eb2f);
    h4 = Math.imul((h4 ^ u32[i + 3]) ^ (h4 >>> 15), 0x165667b1);
    h1 = Math.imul((h1 ^ u32[i + 4]) ^ (h1 >>> 15), 0x85ebca6b);
    h2 = Math.imul((h2 ^ u32[i + 5]) ^ (h2 >>> 15), 0xc2b2ae35);
    h3 = Math.imul((h3 ^ u32[i + 6]) ^ (h3 >>> 15), 0x27d4eb2f);
    h4 = Math.imul((h4 ^ u32[i + 7]) ^ (h4 >>> 15), 0x165667b1);
  }
  for (; i < end; i++) {
    h1 = Math.imul((h1 ^ u32[i]) ^ (h1 >>> 15), 0x85ebca6b);
    h2 = Math.imul(((h2 + u32[i]) | 0) ^ (h2 >>> 13), 0xc2b2ae35);
  }
  const lenMix = (end - start) | 0;
  h1 = Math.imul((h1 ^ h3 ^ lenMix) ^ ((h1 ^ h3) >>> 15), 0x85ebca6b);
  h2 = Math.imul((h2 ^ h4 ^ lenMix) ^ ((h2 ^ h4) >>> 13), 0xc2b2ae35);
  h1 = Math.imul(h1 ^ (h2 >>> 7), 0x27d4eb2f);
  h2 = Math.imul(h2 ^ (h1 >>> 11), 0x165667b1);
  out[0] = (h1 ^ (h1 >>> 16)) >>> 0;
  out[1] = (h2 ^ (h2 >>> 16)) >>> 0;
}

function nextPow2Min4096(n, maxCap) {
  let v = 4096;
  while (v < n && v < maxCap) {
    v *= 2;
  }
  return Math.min(Math.max(v, alignUp4(n)), maxCap);
}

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
  const fromAdapterInfo = source?.adapterInfo?.subgroupMinSize;
  if (typeof fromAdapterInfo === "number" && fromAdapterInfo > 0) {
    return fromAdapterInfo;
  }
  const fromLimits = source?.limits?.minSubgroupSize;
  if (typeof fromLimits === "number" && fromLimits > 0) {
    return fromLimits;
  }
  return 32;
}

function readMaxSubgroupSize(source) {
  const fromInfo = source?.info?.subgroupMaxSize;
  if (typeof fromInfo === "number" && fromInfo > 0) {
    return fromInfo;
  }
  const fromAdapterInfo = source?.adapterInfo?.subgroupMaxSize;
  if (typeof fromAdapterInfo === "number" && fromAdapterInfo > 0) {
    return fromAdapterInfo;
  }
  const fromLimits = source?.limits?.maxSubgroupSize;
  if (typeof fromLimits === "number" && fromLimits > 0) {
    return fromLimits;
  }
  return readMinSubgroupSize(source);
}

function canGuaranteeSubgroupSize32(minSubgroupSize, maxSubgroupSize, hasSubgroupSizeControl) {
  if (minSubgroupSize >= 32) {
    return true;
  }
  return Boolean(hasSubgroupSizeControl && maxSubgroupSize >= 32);
}

/**
 * Inject `enable subgroup_size_control;` and `@subgroup_size(32)` onto `@compute` entry points
 * when a device uses variable/narrow subgroups (e.g. Intel 8/16-lane or AMD 32/64-lane GPUs
 * with `subgroup-size-control`) and the shader enables WGSL `subgroups`.
 */
export function applySubgroupSizeControlWgsl(wgsl, enableSubgroupSize32) {
  if (!enableSubgroupSize32 || typeof wgsl !== "string") {
    return wgsl;
  }
  if (!/\benable\s+subgroups\s*;/.test(wgsl)) {
    return wgsl;
  }
  if (/\bsubgroup_size_control\b/.test(wgsl) || /@subgroup_size\s*\(/.test(wgsl)) {
    return wgsl;
  }
  let out = wgsl.replace(
    /(\benable\s+subgroups\s*;)/,
    "$1\nenable subgroup_size_control;",
  );
  out = out.replace(/@compute\b/g, "@compute @subgroup_size(32)");
  return out;
}

/**
 * Probe WebGPU adapter features in strict 3-tier priority order:
 *   Tier 0: chromium-experimental-subgroup-matrix
 *   Tier 1: subgroups with subgroupMinSize >= 32, OR narrow subgroups (8/16) with
 *           `subgroup-size-control` and subgroupMaxSize >= 32 (pins `@subgroup_size(32)`)
 *   Tier 2: baseline (portable WGSL)
 *
 * @param {GPUAdapter | null | undefined} adapter
 */
export function probeAdapterCapabilities(adapter) {
  const features = adapter?.features;
  const minSubgroupSize = readMinSubgroupSize(adapter);
  const maxSubgroupSize = readMaxSubgroupSize(adapter);
  const hasSubgroupMatrix = featureSetHas(features, WEBGPU_FEATURE_SUBGROUP_MATRIX);
  const hasRawSubgroups = featureSetHas(features, WEBGPU_FEATURE_SUBGROUPS);
  const hasSubgroupSizeControl = featureSetHas(features, WEBGPU_FEATURE_SUBGROUP_SIZE_CONTROL);
  const hasTextureCompressionBc = featureSetHas(features, WEBGPU_FEATURE_TEXTURE_COMPRESSION_BC);
  const hasSubgroups =
    hasRawSubgroups &&
    canGuaranteeSubgroupSize32(minSubgroupSize, maxSubgroupSize, hasSubgroupSizeControl);
  const needsSubgroupSize32 =
    hasSubgroups &&
    hasSubgroupSizeControl &&
    minSubgroupSize <= 32 &&
    maxSubgroupSize >= 32 &&
    (minSubgroupSize < 32 || maxSubgroupSize > 32);

  if (hasSubgroupMatrix) {
    const requiredFeatures = [WEBGPU_FEATURE_SUBGROUP_MATRIX];
    if (hasSubgroups) {
      requiredFeatures.push(WEBGPU_FEATURE_SUBGROUPS);
      if (hasSubgroupSizeControl) {
        requiredFeatures.push(WEBGPU_FEATURE_SUBGROUP_SIZE_CONTROL);
      }
    }
    return {
      tier: WEBGPU_MATRIX_TIER.SUBGROUP_MATRIX,
      tierCode: "T0",
      tierLabel: formatWebGpuTierLabel(WEBGPU_MATRIX_TIER.SUBGROUP_MATRIX),
      requiredFeatures,
      hasSubgroupMatrix: true,
      hasSubgroups,
      hasRawSubgroups,
      hasSubgroupSizeControl: hasSubgroups && hasSubgroupSizeControl,
      hasTextureCompressionBc,
      needsSubgroupSize32,
      narrowSubgroup: hasRawSubgroups && !hasSubgroups,
      minSubgroupSize,
      maxSubgroupSize,
    };
  }
  if (hasSubgroups) {
    const requiredFeatures = hasSubgroupSizeControl
      ? [WEBGPU_FEATURE_SUBGROUPS, WEBGPU_FEATURE_SUBGROUP_SIZE_CONTROL]
      : [WEBGPU_FEATURE_SUBGROUPS];
    return {
      tier: WEBGPU_MATRIX_TIER.SUBGROUPS,
      tierCode: "T1",
      tierLabel: formatWebGpuTierLabel(WEBGPU_MATRIX_TIER.SUBGROUPS),
      requiredFeatures,
      hasSubgroupMatrix: false,
      hasSubgroups: true,
      hasRawSubgroups,
      hasSubgroupSizeControl,
      hasTextureCompressionBc,
      needsSubgroupSize32,
      narrowSubgroup: false,
      minSubgroupSize,
      maxSubgroupSize,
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
    hasSubgroupSizeControl: false,
    hasTextureCompressionBc,
    needsSubgroupSize32: false,
    narrowSubgroup: hasRawSubgroups && minSubgroupSize < 32,
    minSubgroupSize,
    maxSubgroupSize,
  };
}

function buildRequestedLimits(adapter) {
  const al = adapter?.limits;
  if (!al) return undefined;
  const req = {};
  if (typeof al.maxBufferSize === "number" && al.maxBufferSize > 256 * 1024 * 1024) {
    req.maxBufferSize = al.maxBufferSize;
  }
  if (
    typeof al.maxStorageBufferBindingSize === "number" &&
    al.maxStorageBufferBindingSize > 128 * 1024 * 1024
  ) {
    req.maxStorageBufferBindingSize = al.maxStorageBufferBindingSize;
  }
  if (typeof al.maxTextureDimension2D === "number" && al.maxTextureDimension2D > 8192) {
    req.maxTextureDimension2D = al.maxTextureDimension2D;
  }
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
    req.maxComputeWorkgroupStorageSize = al.maxComputeWorkgroupStorageSize;
  }
  if (typeof al.maxStorageBuffersPerShaderStage === "number" && al.maxStorageBuffersPerShaderStage > 8) {
    req.maxStorageBuffersPerShaderStage = Math.min(31, al.maxStorageBuffersPerShaderStage);
  }
  return Object.keys(req).length > 0 ? req : undefined;
}

async function requestTieredDevice(adapter, options = null) {
  const probed = probeAdapterCapabilities(adapter);
  const forceSwBc = Boolean(options?.forceSwBc);
  const wantBcFeature = probed.hasTextureCompressionBc && !forceSwBc;
  const requiredLimits = buildRequestedLimits(adapter);
  const attempts = [];
  const pushAttempt = (tier, baseFeatures, limits) => {
    if (wantBcFeature) {
      attempts.push({
        tier,
        requiredFeatures: [...baseFeatures, WEBGPU_FEATURE_TEXTURE_COMPRESSION_BC],
        requiredLimits: limits,
      });
    }
    attempts.push({
      tier,
      requiredFeatures: baseFeatures,
      requiredLimits: limits,
    });
  };
  const t1Features = probed.hasSubgroupSizeControl
    ? [WEBGPU_FEATURE_SUBGROUPS, WEBGPU_FEATURE_SUBGROUP_SIZE_CONTROL]
    : [WEBGPU_FEATURE_SUBGROUPS];
  const canDropSizeControl = probed.minSubgroupSize >= 32;

  if (probed.tier === WEBGPU_MATRIX_TIER.SUBGROUP_MATRIX) {
    pushAttempt(WEBGPU_MATRIX_TIER.SUBGROUP_MATRIX, probed.requiredFeatures, requiredLimits);
    if (probed.hasSubgroupSizeControl && canDropSizeControl) {
      pushAttempt(
        WEBGPU_MATRIX_TIER.SUBGROUP_MATRIX,
        [WEBGPU_FEATURE_SUBGROUP_MATRIX, WEBGPU_FEATURE_SUBGROUPS],
        requiredLimits,
      );
    }
    if (probed.hasSubgroups) {
      pushAttempt(WEBGPU_MATRIX_TIER.SUBGROUPS, t1Features, requiredLimits);
      if (probed.hasSubgroupSizeControl && canDropSizeControl) {
        pushAttempt(WEBGPU_MATRIX_TIER.SUBGROUPS, [WEBGPU_FEATURE_SUBGROUPS], requiredLimits);
      }
    }
  } else if (probed.tier === WEBGPU_MATRIX_TIER.SUBGROUPS) {
    pushAttempt(WEBGPU_MATRIX_TIER.SUBGROUPS, t1Features, requiredLimits);
    if (probed.hasSubgroupSizeControl && canDropSizeControl) {
      pushAttempt(WEBGPU_MATRIX_TIER.SUBGROUPS, [WEBGPU_FEATURE_SUBGROUPS], requiredLimits);
    }
    if (requiredLimits) {
      pushAttempt(WEBGPU_MATRIX_TIER.SUBGROUPS, t1Features, undefined);
      if (probed.hasSubgroupSizeControl && canDropSizeControl) {
        pushAttempt(WEBGPU_MATRIX_TIER.SUBGROUPS, [WEBGPU_FEATURE_SUBGROUPS], undefined);
      }
    }
  }
  if (requiredLimits) {
    pushAttempt(WEBGPU_MATRIX_TIER.BASELINE, [], requiredLimits);
  }
  pushAttempt(WEBGPU_MATRIX_TIER.BASELINE, [], undefined);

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
      const devMaxSubgroup =
        typeof device?.adapterInfo?.subgroupMaxSize === "number" && device.adapterInfo.subgroupMaxSize > 0
          ? device.adapterInfo.subgroupMaxSize
          : typeof device?.limits?.maxSubgroupSize === "number" && device.limits.maxSubgroupSize > 0
            ? device.limits.maxSubgroupSize
            : probed.maxSubgroupSize;
      const devHasSizeControl =
        devFeatures && (typeof devFeatures.has === "function" || Array.isArray(devFeatures))
          ? featureSetHas(devFeatures, WEBGPU_FEATURE_SUBGROUP_SIZE_CONTROL)
          : attempt.requiredFeatures.includes(WEBGPU_FEATURE_SUBGROUP_SIZE_CONTROL);
      const devHasBc =
        !forceSwBc &&
        (devFeatures && (typeof devFeatures.has === "function" || Array.isArray(devFeatures))
          ? featureSetHas(devFeatures, WEBGPU_FEATURE_TEXTURE_COMPRESSION_BC)
          : attempt.requiredFeatures.includes(WEBGPU_FEATURE_TEXTURE_COMPRESSION_BC));
      const devCanGuarantee32 = canGuaranteeSubgroupSize32(
        devMinSubgroup,
        devMaxSubgroup,
        devHasSizeControl,
      );
      let effectiveTier = attempt.tier;
      let effectiveFeatures = [...attempt.requiredFeatures];
      if (devFeatures && (typeof devFeatures.has === "function" || Array.isArray(devFeatures))) {
        if (featureSetHas(devFeatures, WEBGPU_FEATURE_SUBGROUP_MATRIX)) {
          effectiveTier = WEBGPU_MATRIX_TIER.SUBGROUP_MATRIX;
        } else if (featureSetHas(devFeatures, WEBGPU_FEATURE_SUBGROUPS) && devCanGuarantee32) {
          effectiveTier = WEBGPU_MATRIX_TIER.SUBGROUPS;
        } else {
          effectiveTier = WEBGPU_MATRIX_TIER.BASELINE;
          effectiveFeatures = devHasBc ? [WEBGPU_FEATURE_TEXTURE_COMPRESSION_BC] : [];
        }
      }
      const devNeedsSubgroupSize32 =
        effectiveTier !== WEBGPU_MATRIX_TIER.BASELINE &&
        devHasSizeControl &&
        devMinSubgroup <= 32 &&
        devMaxSubgroup >= 32 &&
        (devMinSubgroup < 32 || devMaxSubgroup > 32);
      const bcMode = forceSwBc ? "sw-forced" : devHasBc ? "hw" : "sw";
      if (typeof self !== "undefined" && typeof self.navigator !== "undefined" && typeof console !== "undefined") {
        const adapterFeatList = adapter?.features ? Array.from(adapter.features) : [];
        console.info(
          `[kido-webgpu] tier=${formatWebGpuTierCode(effectiveTier)} bc=${bcMode} subgroup=[${devMinSubgroup},${devMaxSubgroup}] sizeCtrl=${devHasSizeControl} pin32=${devNeedsSubgroupSize32} requested=${JSON.stringify(effectiveFeatures)} adapterFeatures=${JSON.stringify(adapterFeatList)}`,
        );
      }
      return {
        device,
        tier: effectiveTier,
        tierCode: formatWebGpuTierCode(effectiveTier),
        tierLabel: formatWebGpuTierLabel(effectiveTier),
        requestedFeatures: effectiveFeatures,
        minSubgroupSize: devMinSubgroup,
        maxSubgroupSize: devMaxSubgroup,
        hasSubgroupSizeControl: devHasSizeControl,
        hasTextureCompressionBc: devHasBc,
        forceSwBc,
        bcMode,
        needsSubgroupSize32: devNeedsSubgroupSize32,
        narrowSubgroup:
          effectiveTier === WEBGPU_MATRIX_TIER.BASELINE &&
          (probed.narrowSubgroup || (probed.hasRawSubgroups && !devCanGuarantee32)),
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
    const flags = view.getUint16(pos + 2, true);
    const size = view.getUint32(pos + 4, true);
    if (size < 8 || (size & 7) !== 0 || size > bytes.byteLength - pos) {
      throw new RangeError("invalid or misaligned command size");
    }
    const flagsAllowed =
      flags === 0 ||
      (op === KMTL_CMD.BEGIN_COMPUTE && flags === 1) ||
      (op === KMTL_GFX_CMD.SET_STENCIL_REF && flags === 1);
    if (!flagsAllowed) {
      throw new RangeError(`invalid command flags ${flags} for opcode ${op}`);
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
      default: {
        const gfxCmd = decodeGraphicsCmd(op, flags, size, view, bytes, pos);
        if (gfxCmd) {
          cmds.push(gfxCmd);
          break;
        }
        throw new Error(`unsupported kmtl_cmd opcode ${op}`);
      }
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
    this.maxSubgroupSize =
      typeof options.maxSubgroupSize === "number"
        ? options.maxSubgroupSize
        : probed.maxSubgroupSize;
    this.hasSubgroupSizeControl = Boolean(
      options.hasSubgroupSizeControl ?? probed.hasSubgroupSizeControl,
    );
    this.forceSwBc = Boolean(options.forceSwBc);
    this.hasHardwareBc =
      !this.forceSwBc &&
      Boolean(options.hasTextureCompressionBc ?? probed.hasTextureCompressionBc);
    this.bcMode = this.forceSwBc ? "sw-forced" : this.hasHardwareBc ? "hw" : "sw";
    this.needsSubgroupSize32 = Boolean(
      options.needsSubgroupSize32 ?? probed.needsSubgroupSize32,
    );
    this.narrowSubgroup = Boolean(options.narrowSubgroup ?? probed.narrowSubgroup);

    this._registerLibrary =
      typeof options.registerLibraryFn === "function" ? options.registerLibraryFn : null;
    this._unregisterLibrary =
      typeof options.unregisterLibraryFn === "function" ? options.unregisterLibraryFn : null;
    this._getLibraryBytes =
      typeof options.getLibraryBytesFn === "function" ? options.getLibraryBytesFn : null;
    this._listLibraryFunctions =
      typeof options.listLibraryFunctionsFn === "function"
        ? options.listLibraryFunctionsFn
        : null;
    this._compileLibraryKernel =
      typeof options.compileLibraryKernelFn === "function"
        ? options.compileLibraryKernelFn
        : null;
    this._compileLibraryShader =
      typeof options.compileLibraryShaderFn === "function"
        ? options.compileLibraryShaderFn
        : null;
    this._onKernelCompiled =
      typeof options.onKernelCompiled === "function" ? options.onKernelCompiled : null;

    this.compiledKernelCount = 0;
    this.compiledKernelNames = [];
    this._wgslCache = new Map();
    this._wgslCacheHits = 0;

    this._debugValidation = Boolean(
      options.debugValidation ||
        (typeof globalThis !== "undefined" && globalThis.__KIDO_WEBGPU_DEBUG__),
    );
    this._nextGen = 1;
    this._resetGen = 1;
    this._commitSeq = 0;
    this._commitChain = Promise.resolve();
    this._lostReason = null;
    this._uncapturedErrors = 0;
    this._epochMs = performance.now();
    this._lastTiming = { startNs: 0n, endNs: 0n };

    this._cachedShmBuffer = null;
    this._cachedShmU32 = null;
    this._hashOut = new Uint32Array(2);
    this._stagingPool = [];
    this._stagingPoolBytes = 0;
    this._computeInlineBuf = null;
    this._computeInlineOffset = 0;
    this._perf = {
      commits: 0,
      totalCommitMs: 0,
      uploadBytes: 0,
      skippedUploadBytes: 0,
      uploadCalls: 0,
      skippedUploadChunks: 0,
      readbackBatches: 0,
      readbackSlices: 0,
      readbackBytes: 0,
      readbackMapMs: 0,
      errorScopes: 0,
      submits: 0,
      presentFused: 0,
      inlineRingHits: 0,
      stagingPoolHits: 0,
      stagingPoolAllocs: 0,
      computeDispatches: 0,
    };

    this.buffers = new Map();
    this.libraries = new Map();
    this._retainedLibraries = new Map();
    this.functions = new Map();
    this.pipelines = new Map();
    this.graphics = new WebGpuGraphicsEngine(this, {
      onFramePresented: options.onFramePresented,
    });

    if (device.lost && typeof device.lost.then === "function") {
      device.lost.then((info) => {
        this._lostReason = info?.message || "WebGPU device lost";
      });
    }
    if (typeof device.addEventListener === "function") {
      device.addEventListener("uncapturederror", (ev) => {
        this._uncapturedErrors++;
        if (ev?.error?.message && !this._lostReason) {
          // Record fatal device-level OOM/internal errors without crashing the worker.
          if (ev.error.constructor?.name === "GPUInternalError") {
            this._lostReason = ev.error.message;
          }
        }
      });
    }
    if (typeof globalThis !== "undefined") {
      globalThis.__kidoWebGpuBridge = this;
    }
  }

  setDebugValidation(enabled) {
    this._debugValidation = Boolean(enabled);
  }

  getPerfStats() {
    return {
      ...this._perf,
      uncapturedErrors: this._uncapturedErrors,
      stagingPoolCount: this._stagingPool.length,
      stagingPoolBytes: this._stagingPoolBytes,
      debugValidation: this._debugValidation,
    };
  }

  getGraphicsStats() {
    const gfx = this.graphics?.getStats ? this.graphics.getStats() : null;
    return {
      frameCount: gfx ? gfx.frameCount : 0,
      fps: gfx ? gfx.fps : 0,
      drawCalls: gfx ? gfx.drawCalls : 0,
      frameDrawCalls: gfx ? gfx.frameDrawCalls : 0,
      computeDispatches: this._perf.computeDispatches || 0,
    };
  }

  resetPerfStats() {
    for (const k of Object.keys(this._perf)) {
      this._perf[k] = 0;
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
    const negotiated = await requestTieredDevice(adapter, options);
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
        maxSubgroupSize: negotiated.maxSubgroupSize,
        hasSubgroupSizeControl: negotiated.hasSubgroupSizeControl,
        hasTextureCompressionBc: negotiated.hasTextureCompressionBc,
        forceSwBc: negotiated.forceSwBc,
        needsSubgroupSize32: negotiated.needsSubgroupSize32,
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
      maxSubgroupSize: this.maxSubgroupSize,
      hasSubgroupSizeControl: this.hasSubgroupSizeControl,
      hasHardwareBc: this.hasHardwareBc,
      bcMode: this.bcMode,
      needsSubgroupSize32: this.needsSubgroupSize32,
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
      maxTgMem: Math.max(16384, lim.maxComputeWorkgroupStorageSize || 16384),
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

  async createBuffer(handle, shmOffset, alignedLen, options = 0) {
    this._assertAlive();
    const isPrivate = ((Number(options) >> 4) & 0xf) === 2;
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
    const useOomScope = this._debugValidation || size >= LARGE_BUFFER_OOM_SCOPE_BYTES;
    let scopePopped = !useOomScope;
    let gpuBuffer = null;
    if (useOomScope) {
      this.device.pushErrorScope("out-of-memory");
      this._perf.errorScopes++;
    }
    try {
      gpuBuffer = this.device.createBuffer({
        label: `kmtl-buf-${handle}`,
        size,
        usage:
          GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_DST |
          GPUBufferUsage.COPY_SRC |
          (GPUBufferUsage.VERTEX || 0) |
          (GPUBufferUsage.INDEX || 0) |
          (GPUBufferUsage.UNIFORM || 0) |
          (GPUBufferUsage.INDIRECT || 0),
      });
      if (useOomScope) {
        scopePopped = true;
        const oomErr = await this.device.popErrorScope();
        if (oomErr) {
          gpuBuffer.destroy();
          gpuBuffer = null;
          const e = new Error(`WebGPU buffer OOM: ${oomErr.message}`);
          e.kmtlStatus = KMTL_STATUS.ERR_NOMEM;
          throw e;
        }
      }
      if (this._resetGen !== rg) {
        gpuBuffer.destroy();
        gpuBuffer = null;
        throw new Error("WebGPU bridge reset while creating buffer");
      }
      const gen = this._nextGen++;
      const numChunks = Math.ceil(size / DIRTY_CHUNK_BYTES);
      this.buffers.set(handle, {
        shmOffset,
        size,
        gen,
        gpuBuffer,
        isPrivate,
        options: Number(options) >>> 0,
        numChunks,
        chunkHashes: new Uint32Array(numChunks * 2),
        chunkSynced: new Uint8Array(numChunks),
        chunkCheckedCommit: new Uint32Array(numChunks),
      });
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

  _getShmU32(shm) {
    if (this._cachedShmBuffer !== shm.buffer) {
      this._cachedShmBuffer = shm.buffer;
      this._cachedShmU32 = new Uint32Array(shm.buffer);
    }
    return this._cachedShmU32;
  }

  _invalidateBufferChunks(brec, byteOffset, byteLen) {
    if (!brec || byteLen <= 0) return;
    const lo = Math.max(0, byteOffset);
    const hi = Math.min(brec.size, byteOffset + byteLen);
    if (lo >= hi) return;
    const startChunk = lo >>> DIRTY_CHUNK_SHIFT;
    const endChunk = (hi + DIRTY_CHUNK_BYTES - 1) >>> DIRTY_CHUNK_SHIFT;
    for (let c = startChunk; c < endChunk && c < brec.numChunks; c++) {
      brec.chunkSynced[c] = 0;
      brec.chunkCheckedCommit[c] = 0;
    }
  }

  _syncReadbackHashes(brec, shm, byteOffset, byteLen) {
    if (!brec || byteLen <= 0) return;
    const lo = Math.max(0, byteOffset);
    const hi = Math.min(brec.size, byteOffset + byteLen);
    if (lo >= hi) return;
    if (((shm.byteOffset + brec.shmOffset) & 3) !== 0) {
      this._invalidateBufferChunks(brec, lo, hi - lo);
      return;
    }
    const u32 = this._getShmU32(shm);
    const baseWord = (shm.byteOffset + brec.shmOffset) >>> 2;
    const out = this._hashOut;
    const startChunk = lo >>> DIRTY_CHUNK_SHIFT;
    const endChunk = Math.min(brec.numChunks, (hi + DIRTY_CHUNK_BYTES - 1) >>> DIRTY_CHUNK_SHIFT);
    for (let c = startChunk; c < endChunk; c++) {
      const cStart = c << DIRTY_CHUNK_SHIFT;
      const cEnd = Math.min(brec.size, cStart + DIRTY_CHUNK_BYTES);
      // Only mark synced if the chunk was already uploaded prior to GPU write OR was fully overwritten.
      if (brec.chunkSynced[c] === 1 || (lo <= cStart && hi >= cEnd)) {
        computeChunkHash64(u32, baseWord + (cStart >>> 2), baseWord + (cEnd >>> 2), out);
        brec.chunkHashes[c * 2] = out[0];
        brec.chunkHashes[c * 2 + 1] = out[1];
        brec.chunkSynced[c] = 1;
      }
      brec.chunkCheckedCommit[c] = 0;
    }
  }

  _syncBufferRangeToGpu(brec, shm, commitSeq, minByte = 0, maxByte = brec.size) {
    if (brec.shmOffset + brec.size > shm.byteLength) {
      throw new RangeError("buffer SHM slice out of bounds");
    }
    const lo = Math.max(0, minByte);
    const hi = Math.min(brec.size, maxByte);
    if (lo >= hi) return;

    // Fallback for synthetically unaligned SHM views (never occurs in Wasm linear memory).
    if (((shm.byteOffset + brec.shmOffset) & 3) !== 0) {
      if (brec.chunkCheckedCommit[0] === commitSeq) return;
      this.device.queue.writeBuffer(
        brec.gpuBuffer,
        0,
        toUnsharedBytes(shm.subarray(brec.shmOffset, brec.shmOffset + brec.size)),
      );
      brec.chunkCheckedCommit[0] = commitSeq;
      this._perf.uploadCalls++;
      this._perf.uploadBytes += brec.size;
      return;
    }

    const u32 = this._getShmU32(shm);
    const baseWord = (shm.byteOffset + brec.shmOffset) >>> 2;
    const out = this._hashOut;
    const startChunk = lo >>> DIRTY_CHUNK_SHIFT;
    const endChunk = Math.min(brec.numChunks, (hi + DIRTY_CHUNK_BYTES - 1) >>> DIRTY_CHUNK_SHIFT);

    let runStart = -1;
    let runEnd = -1;

    const flushRun = () => {
      if (runStart < 0) return;
      const runLen = runEnd - runStart;
      this.device.queue.writeBuffer(
        brec.gpuBuffer,
        runStart,
        toUnsharedBytes(shm.subarray(brec.shmOffset + runStart, brec.shmOffset + runEnd)),
      );
      this._perf.uploadCalls++;
      this._perf.uploadBytes += runLen;
      runStart = -1;
      runEnd = -1;
    };

    for (let c = startChunk; c < endChunk; c++) {
      if (brec.chunkCheckedCommit[c] === commitSeq) {
        flushRun();
        continue;
      }
      const cStart = c << DIRTY_CHUNK_SHIFT;
      const cEnd = Math.min(brec.size, cStart + DIRTY_CHUNK_BYTES);
      computeChunkHash64(u32, baseWord + (cStart >>> 2), baseWord + (cEnd >>> 2), out);
      const h0 = out[0];
      const h1 = out[1];
      if (
        brec.chunkSynced[c] === 1 &&
        brec.chunkHashes[c * 2] === h0 &&
        brec.chunkHashes[c * 2 + 1] === h1
      ) {
        brec.chunkCheckedCommit[c] = commitSeq;
        this._perf.skippedUploadBytes += cEnd - cStart;
        this._perf.skippedUploadChunks++;
        flushRun();
      } else {
        brec.chunkHashes[c * 2] = h0;
        brec.chunkHashes[c * 2 + 1] = h1;
        brec.chunkSynced[c] = 1;
        brec.chunkCheckedCommit[c] = commitSeq;
        if (runStart < 0) {
          runStart = cStart;
        }
        runEnd = cEnd;
      }
    }
    flushRun();
  }

  _acquireStagingBuffer(neededSize, liveStaging) {
    const aligned = alignUp4(neededSize);
    let bestIdx = -1;
    let bestSize = Infinity;
    for (let i = 0; i < this._stagingPool.length; i++) {
      const cand = this._stagingPool[i];
      if (cand.size >= aligned && cand.size < bestSize) {
        bestIdx = i;
        bestSize = cand.size;
      }
    }
    if (bestIdx >= 0) {
      const entry = this._stagingPool.splice(bestIdx, 1)[0];
      this._stagingPoolBytes -= entry.size;
      liveStaging.add(entry.buffer);
      this._perf.stagingPoolHits++;
      return entry;
    }
    const maxBuf = this.device.limits?.maxBufferSize ?? 256 * 1024 * 1024;
    const allocSize = nextPow2Min4096(aligned, maxBuf);
    const buffer = this.device.createBuffer({
      label: "kmtl-readback-staging",
      size: allocSize,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    liveStaging.add(buffer);
    this._perf.stagingPoolAllocs++;
    return { buffer, size: allocSize };
  }

  _releaseStagingBuffer(entry, expectedResetGen, liveStaging) {
    entry.buffer.unmap();
    liveStaging.delete(entry.buffer);
    if (
      this._resetGen === expectedResetGen &&
      this._stagingPool.length < MAX_STAGING_POOL_BUFFERS &&
      this._stagingPoolBytes + entry.size <= MAX_STAGING_POOL_TOTAL_BYTES
    ) {
      this._stagingPool.push(entry);
      this._stagingPoolBytes += entry.size;
    } else {
      entry.buffer.destroy();
    }
  }

  _allocComputeInlineSlice(data, isUniform, align, tempBuffers) {
    const aligned = alignUp4(data.byteLength);
    const effAlign = Math.max(4, align | 0);
    const alignedOff = Math.ceil(this._computeInlineOffset / effAlign) * effAlign;
    const src =
      data.byteLength === aligned
        ? toUnsharedBytes(data)
        : (() => {
            const padded = new Uint8Array(aligned);
            padded.set(data);
            return padded;
          })();
    if (aligned <= COMPUTE_INLINE_RING_BYTES && alignedOff + aligned <= COMPUTE_INLINE_RING_BYTES) {
      if (!this._computeInlineBuf) {
        this._computeInlineBuf = this.device.createBuffer({
          label: "kmtl-compute-inline-ring",
          size: COMPUTE_INLINE_RING_BYTES,
          usage:
            (GPUBufferUsage.UNIFORM || 0x40) |
            GPUBufferUsage.STORAGE |
            GPUBufferUsage.COPY_DST,
        });
      }
      this.device.queue.writeBuffer(this._computeInlineBuf, alignedOff, src);
      this._computeInlineOffset = alignedOff + aligned;
      this._perf.inlineRingHits++;
      return { buffer: this._computeInlineBuf, offset: alignedOff, size: aligned };
    }
    const tmp = this.device.createBuffer({
      size: aligned,
      usage:
        (isUniform ? GPUBufferUsage.UNIFORM || 0x40 : GPUBufferUsage.STORAGE) |
        GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(tmp, 0, src);
    tempBuffers.push(tmp);
    return { buffer: tmp, offset: 0, size: aligned };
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

  _getCachedWgsl(key) {
    if (!key) return null;
    const hit = this._wgslCache.get(key);
    if (hit) {
      this._wgslCacheHits++;
      return hit;
    }
    return null;
  }

  _putCachedWgsl(key, entry) {
    if (!key || !entry || typeof entry.wgsl !== "string") return;
    if (this._wgslCache.size >= MAX_WGSL_CACHE && !this._wgslCache.has(key)) {
      const oldest = this._wgslCache.keys().next().value;
      this._wgslCache.delete(oldest);
    }
    this._wgslCache.set(key, entry);
  }

  _buildGraphicsWgslCacheKey(fnRec, stage, varyingLocations) {
    const sha = fnRec?.libRec?.sha256;
    if (!sha) return null;
    const constsKey = formatConstantsKey(fnRec.constants);
    const varyKey =
      varyingLocations && typeof varyingLocations === "object"
        ? Object.keys(varyingLocations)
            .sort()
            .map((k) => `${k}=${varyingLocations[k]}`)
            .join(",")
        : "";
    return `g:${sha}:${fnRec.name}:s${stage}:${constsKey}:${varyKey}:t${this.tier}`;
  }

  _attachLibSha256(rec, bytes) {
    const p = sha256HexAsync(bytes).then((hex) => {
      rec.sha256 = hex;
      return hex;
    });
    rec._sha256Promise = p;
  }

  createLibraryData(handle, metallibBytes) {
    this._assertAlive();
    if (this._registerLibrary && this._compileLibraryKernel) {
      const nulSeparatedNames = this._registerLibrary(handle, metallibBytes);
      let functionStages = null;
      if (this._listLibraryFunctions) {
        try {
          const entries = this._listLibraryFunctions(handle);
          if (Array.isArray(entries)) {
            functionStages = new Map();
            for (const entry of entries) {
              if (entry && typeof entry.name === "string" && typeof entry.stage === "number") {
                functionStages.set(entry.name, entry.stage);
              }
            }
          }
        } catch {
          functionStages = null;
        }
      }
      const rec = {
        handle,
        kind: "metallib",
        cachedInWasm: true,
        functionStages,
        bytes: null,
        byteLength: metallibBytes.byteLength,
        sha256: null,
        _sha256Promise: null,
      };
      this._attachLibSha256(rec, metallibBytes);
      this.libraries.set(handle, rec);
      return nulSeparatedNames;
    }
    const copy = new Uint8Array(metallibBytes);
    const nulSeparatedNames = this.listKernels(copy);
    const rec = {
      handle,
      kind: "metallib",
      cachedInWasm: false,
      functionStages: null,
      bytes: copy,
      byteLength: copy.byteLength,
      sha256: null,
      _sha256Promise: null,
    };
    this._attachLibSha256(rec, copy);
    this.libraries.set(handle, rec);
    return nulSeparatedNames;
  }

  createLibrarySource(handle, sourceOrBytes) {
    this._assertAlive();
    const source =
      typeof sourceOrBytes === "string"
        ? sourceOrBytes
        : new TextDecoder().decode(toUnsharedBytes(sourceOrBytes));
    const reflected = reflectWgslModule(source);
    if (reflected.entryPoints.size === 0) {
      const err = new Error(
        "CreateLibrarySource requires WGSL entry points (@vertex/@fragment/@compute) on browser WebGPU",
      );
      err.kmtlStatus = KMTL_STATUS.ERR_COMPILE;
      throw err;
    }
    const rec = {
      handle,
      kind: "wgsl",
      cachedInWasm: false,
      source,
      reflected,
      bytes: null,
      byteLength: source.length,
      sha256: null,
      _sha256Promise: null,
    };
    this._attachLibSha256(rec, _cpTextEnc.encode(source));
    this.libraries.set(handle, rec);
    const names = Array.from(reflected.entryPoints.keys());
    return new TextEncoder().encode(names.length > 0 ? `${names.join("\0")}\0` : "");
  }

  _findLibrary(handle) {
    return this.libraries.get(handle) || this._retainedLibraries.get(handle) || null;
  }

  _isLibraryReferenced(handle) {
    for (const fnRec of this.functions.values()) {
      const h = fnRec.libHandle !== undefined ? fnRec.libHandle : fnRec.libRec?.handle;
      if (h === handle) return true;
    }
    for (const pso of this.pipelines.values()) {
      if (pso.libRec?.handle === handle) return true;
    }
    if (this.graphics && this.graphics.renderPipelines) {
      for (const rp of this.graphics.renderPipelines.values()) {
        if (rp.vtxFnRec?.libRec?.handle === handle || rp.fragFnRec?.libRec?.handle === handle) {
          return true;
        }
      }
    }
    return false;
  }

  _gcRetainedLibrary(handle) {
    if (handle === undefined || handle === null) return;
    const rec = this._retainedLibraries.get(handle);
    if (!rec) return;
    if (this._isLibraryReferenced(handle)) return;
    if (rec.cachedInWasm && this._unregisterLibrary) {
      try {
        this._unregisterLibrary(handle);
      } catch {
        // Ignore teardown errors when Wasm state was already reset.
      }
    }
    this._retainedLibraries.delete(handle);
  }

  destroyLibrary(handle) {
    const rec = this.libraries.get(handle);
    if (rec) {
      this.libraries.delete(handle);
      const retained = this._isLibraryReferenced(handle);
      if (retained && rec.kind === "metallib" && !rec.bytes && rec.cachedInWasm && this._getLibraryBytes) {
        try {
          const bytes = this._getLibraryBytes(handle);
          if (bytes && bytes.byteLength > 0) {
            rec.bytes = new Uint8Array(bytes);
          }
        } catch {
          // Best-effort retain copy.
        }
      }
      if (rec.cachedInWasm && this._unregisterLibrary) {
        try {
          this._unregisterLibrary(handle);
        } catch {
          // Ignore teardown errors when Wasm state was already reset.
        }
        rec.cachedInWasm = false;
      }
      if (retained) {
        // Retain library backing until all functions/pipelines referencing it are destroyed.
        this._retainedLibraries.set(handle, rec);
      }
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
    if (libRec.kind === "wgsl") {
      const functionType = libRec.reflected?.entryPoints?.get(name);
      if (!functionType) {
        const err = new Error(`WGSL entry point '${name}' not found in library ${libHandle}`);
        err.kmtlStatus = KMTL_STATUS.ERR_COMPILE;
        throw err;
      }
      this.functions.set(handle, {
        libHandle,
        libRec,
        name,
        constants: copiedConsts,
        functionType,
      });
      return functionType;
    }
    // Probe air2-naga lowering immediately so missing or invalid shaders fail at CreateFunction.
    let functionType = MTL_FUNCTION_TYPE.KERNEL;
    const knownStage = libRec.functionStages?.get(name) || 0;
    if (
      (knownStage === MTL_FUNCTION_TYPE.VERTEX || knownStage === MTL_FUNCTION_TYPE.FRAGMENT) &&
      this._compileLibraryShader &&
      libRec.cachedInWasm
    ) {
      const compiled = this._compileLibraryShader(
        libRec.handle,
        name,
        knownStage,
        copiedConsts,
        this.tier,
        null,
      );
      functionType = compiled?.stage || knownStage;
    } else {
      try {
        const compiled = this._compileKernelFromLib(libRec, name, [64, 1, 1], copiedConsts, 0);
        if (typeof compiled?.stage === "number" && compiled.stage !== 0) {
          functionType = compiled.stage;
        }
      } catch (computeErr) {
        if (this._compileLibraryShader && libRec.cachedInWasm) {
          let matched = 0;
          for (const stage of [MTL_FUNCTION_TYPE.VERTEX, MTL_FUNCTION_TYPE.FRAGMENT]) {
            try {
              const compiled = this._compileLibraryShader(
                libRec.handle,
                name,
                stage,
                copiedConsts,
                this.tier,
                null,
              );
              matched = compiled?.stage || stage;
              break;
            } catch {
              // Try next stage.
            }
          }
          if (matched !== 0) {
            functionType = matched;
          } else {
            throw computeErr;
          }
        } else {
          throw computeErr;
        }
      }
    }
    this.functions.set(handle, {
      libHandle,
      libRec,
      name,
      constants: copiedConsts,
      functionType,
    });
    return functionType;
  }

  destroyFunction(handle) {
    const rec = this.functions.get(handle);
    if (rec) {
      this.functions.delete(handle);
      this._gcRetainedLibrary(rec.libHandle !== undefined ? rec.libHandle : rec.libRec?.handle);
    }
  }

  // --- Graphics & Live Canvas Display Delegation ---

  attachCanvas(canvas, scaleMilli = 1000) {
    return this.graphics.attachCanvas(canvas, scaleMilli);
  }

  updateDisplayGeometry(width, height, scaleMilli = 0) {
    this.graphics.updateDisplayGeometry(width, height, scaleMilli);
  }

  setDisplayHidden(hidden) {
    this.graphics.setDisplayHidden(hidden);
  }

  hasDisplayCanvas() {
    return this.graphics.hasDisplayCanvas();
  }

  presentTexture(texHandle, width = 0, height = 0) {
    return this.graphics.presentTexture(texHandle, width, height);
  }

  clearDisplay() {
    this.graphics.clearDisplay();
  }

  createSurface(handle, descBytes, texHandles = null) {
    return this.graphics.createSurface(handle, descBytes, texHandles);
  }

  destroySurface(handle) {
    return this.graphics.destroySurface(handle);
  }

  configureSurface(handle, descBytes, newTexHandles = null) {
    return this.graphics.configureSurface(handle, descBytes, newTexHandles);
  }

  acquireDrawable(surfaceHandle, flags = 0, forcedDrawableId = 0n, forcedTexHandle = 0n) {
    return this.graphics.acquireDrawable(surfaceHandle, flags, forcedDrawableId, forcedTexHandle);
  }

  async presentDrawable(surfaceHandle, reqBytes) {
    await this.waitQueue();
    return this.graphics.presentDrawable(surfaceHandle, reqBytes);
  }

  createTexture(handle, descBytes) {
    return this.graphics.createTexture(handle, descBytes);
  }

  destroyTexture(handle) {
    return this.graphics.destroyTexture(handle);
  }

  textureReplaceRegion(handle, payloadBytes) {
    return this.graphics.textureReplaceRegion(handle, payloadBytes);
  }

  textureGetBytes(handle, reqBytes) {
    return this.graphics.textureGetBytes(handle, reqBytes);
  }

  createSampler(handle, descBytes) {
    return this.graphics.createSampler(handle, descBytes);
  }

  destroySampler(handle) {
    return this.graphics.destroySampler(handle);
  }

  createDepthStencil(handle, descBytes) {
    return this.graphics.createDepthStencil(handle, descBytes);
  }

  destroyDepthStencil(handle) {
    return this.graphics.destroyDepthStencil(handle);
  }

  createRenderPipeline(handle, descBytes) {
    return this.graphics.createRenderPipeline(handle, descBytes);
  }

  destroyRenderPipeline(handle) {
    return this.graphics.destroyRenderPipeline(handle);
  }

  createComputePipeline(handle, fnHandle, requestedMaxThreads) {
    this._assertAlive();
    const fnRec = this.functions.get(fnHandle);
    if (!fnRec) {
      throw new Error(`unknown function handle ${fnHandle}`);
    }
    this.pipelines.set(handle, {
      fnHandle,
      requestedMaxThreads: requestedMaxThreads || 0,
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
    const pso = this.pipelines.get(handle);
    if (pso) {
      this.pipelines.delete(handle);
      this._gcRetainedLibrary(pso.libRec?.handle);
    }
  }

  closeClient(
    pipelines,
    functions,
    libraries,
    buffers,
    renderPipelines = [],
    depthStencils = [],
    samplers = [],
    textures = [],
    surfaces = [],
  ) {
    this.graphics.closeClient(renderPipelines, depthStencils, samplers, textures, surfaces);
    for (const h of pipelines) this.destroyPipeline(h);
    for (const h of functions) this.destroyFunction(h);
    for (const h of libraries) this.destroyLibrary(h);
    for (const h of buffers) this.destroyBuffer(h);
  }

  reset() {
    this._resetGen++;
    this.graphics.reset();
    for (const rec of this.buffers.values()) {
      rec.gpuBuffer.destroy();
    }
    for (const entry of this._stagingPool) {
      entry.buffer.destroy();
    }
    this._stagingPool.length = 0;
    this._stagingPoolBytes = 0;
    if (this._computeInlineBuf && typeof this._computeInlineBuf.destroy === "function") {
      this._computeInlineBuf.destroy();
    }
    this._computeInlineBuf = null;
    this._computeInlineOffset = 0;
    this._cachedShmBuffer = null;
    this._cachedShmU32 = null;
    if (this._unregisterLibrary) {
      for (const map of [this.libraries, this._retainedLibraries]) {
        for (const [handle, rec] of map.entries()) {
          if (rec.cachedInWasm) {
            try {
              this._unregisterLibrary(handle);
            } catch {
              // Ignore teardown errors when Wasm state was already reset.
            }
          }
        }
      }
    }
    this.buffers.clear();
    this.libraries.clear();
    this._retainedLibraries.clear();
    this.functions.clear();
    this.pipelines.clear();
    this.compiledKernelCount = 0;
    this.compiledKernelNames.length = 0;
    this._perf.computeDispatches = 0;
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
    const wgslCacheKey =
      pso.libRec.kind !== "wgsl" && pso.libRec.sha256
        ? `c:${pso.libRec.sha256}:${pso.name}:${key}:${formatConstantsKey(pso.constants)}:t${this.tier}`
        : null;
    let compiled = wgslCacheKey ? this._getCachedWgsl(wgslCacheKey) : null;
    if (!compiled) {
      compiled =
        pso.libRec.kind === "wgsl"
          ? {
              entryPoint: pso.name,
              wgsl: pso.libRec.source,
              workgroupSize: wgSize,
              bindings: filterBindingsForEntryPoint(pso.libRec.reflected, pso.name).filter(
                (b) => b.group === 0,
              ),
            }
          : this._compileKernelFromLib(
              pso.libRec,
              pso.name,
              wgSize,
              pso.constants,
              dynamicTgBytes,
              gridSize,
            );
      if (wgslCacheKey) {
        this._putCachedWgsl(wgslCacheKey, {
          entryPoint: compiled.entryPoint,
          wgsl: compiled.wgsl,
          workgroupSize: compiled.workgroupSize || wgSize,
          bindings: compiled.bindings || [],
          stage: compiled.stage || MTL_FUNCTION_TYPE.KERNEL,
        });
      }
    }
    this.device.pushErrorScope("validation");
    this._perf.errorScopes++;
    let scopePopped = false;
    let pipeline;
    let bindGroupLayout = null;
    try {
      const shaderWgsl = applySubgroupSizeControlWgsl(
        compiled.wgsl,
        this.needsSubgroupSize32,
      );
      const module = this.device.createShaderModule({
        label: pso.name,
        code: shaderWgsl,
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
          entries: (compiled.bindings || []).map((b) => {
            if (b.kind === "sampler") {
              return {
                binding: b.binding,
                visibility: shaderStageCompute,
                sampler: { type: b.samplerType || "filtering" },
              };
            }
            if (b.kind === "storageTexture") {
              return {
                binding: b.binding,
                visibility: shaderStageCompute,
                storageTexture: {
                  access: b.access || "write-only",
                  format: b.format,
                  viewDimension: b.viewDimension || "2d",
                },
              };
            }
            if (b.kind === "texture") {
              return {
                binding: b.binding,
                visibility: shaderStageCompute,
                texture: {
                  sampleType: b.sampleType || "float",
                  viewDimension: b.viewDimension || "2d",
                  multisampled: Boolean(b.multisampled),
                },
              };
            }
            return {
              binding: b.binding,
              visibility: shaderStageCompute,
              buffer: {
                type: b.bufferType || (b.readOnly ? "read-only-storage" : "storage"),
              },
            };
          }),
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
    this._recordCompiledShader(pso.name, compiled.entryPoint, compileMs, {
      wgSize: entry.workgroupSize,
      dynamicTgBytes,
    });
    return entry;
  }

  _recordCompiledShader(
    name,
    entryPoint,
    compileMs,
    { wgSize = [0, 0, 0], dynamicTgBytes = 0 } = {},
  ) {
    this.compiledKernelCount++;
    if (!this.compiledKernelNames.includes(name)) {
      this.compiledKernelNames.push(name);
      if (this.compiledKernelNames.length > MAX_COMPILED_KERNEL_HISTORY) {
        this.compiledKernelNames.shift();
      }
    }
    if (this._onKernelCompiled) {
      try {
        this._onKernelCompiled({
          name,
          entryPoint,
          wgSize,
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

  hasLiveResources() {
    return (
      this.buffers.size > 0 ||
      this.libraries.size > 0 ||
      this.functions.size > 0 ||
      this.pipelines.size > 0 ||
      this.graphics.hasLiveResources()
    );
  }

  /**
   * Quiesce GPU work and export all live WebGPU Metal objects, deduplicated `.metallib`/WGSL
   * libraries (by SHA-256), live color texture pixels, display surfaces, and cached WGSL shaders
   * into a compact self-contained binary `"KMGP"` v1 envelope.
   *
   * Returns `null` when no live GPU resources exist.
   */
  async exportCheckpoint() {
    this._assertAlive();
    await this.waitQueue();
    if (!this.hasLiveResources()) {
      return null;
    }

    const binParts = [];
    let binOffset = 0;
    const pushBin = (u8) => {
      const bytes = u8 instanceof Uint8Array ? u8 : new Uint8Array(u8);
      const off = binOffset;
      const len = bytes.byteLength;
      if (len > 0) {
        binParts.push(bytes);
        binOffset += len;
      }
      return { off, len };
    };

    const libBlobMap = new Map();
    const libBlobs = [];
    const liveShaSet = new Set();
    const libraries = [];
    const retainedLibraries = [];
    const exportedLibHandles = new Set();

    const exportLibRec = async (handle, rec, isRetainedOnly) => {
      if (exportedLibHandles.has(handle)) return;
      exportedLibHandles.add(handle);
      if (rec._sha256Promise) {
        try {
          await rec._sha256Promise;
        } catch {
          // Ignore and compute below if needed.
        }
      }
      const target = isRetainedOnly ? retainedLibraries : libraries;
      if (rec.kind === "wgsl") {
        const srcBytes = _cpTextEnc.encode(rec.source || "");
        const sha256 = rec.sha256 || (await sha256HexAsync(srcBytes));
        rec.sha256 = sha256;
        liveShaSet.add(sha256);
        const ref = pushBin(srcBytes);
        target.push({
          h: handle.toString(),
          kind: "wgsl",
          sha256,
          sourceOff: ref.off,
          sourceLen: ref.len,
        });
      } else {
        const rawBytes =
          rec.bytes ||
          (rec.cachedInWasm && this._getLibraryBytes ? this._getLibraryBytes(handle) : null);
        if (!rawBytes || rawBytes.byteLength === 0) {
          throw new Error(`unable to read cached library bytes for handle ${handle}`);
        }
        const sha256 = rec.sha256 || (await sha256HexAsync(rawBytes));
        rec.sha256 = sha256;
        liveShaSet.add(sha256);
        if (!libBlobMap.has(sha256)) {
          const ref = pushBin(new Uint8Array(rawBytes));
          libBlobMap.set(sha256, ref);
          libBlobs.push({ sha256, off: ref.off, len: ref.len });
        }
        const stages = rec.functionStages ? Array.from(rec.functionStages.entries()) : null;
        target.push({
          h: handle.toString(),
          kind: "metallib",
          sha256,
          byteLength: rawBytes.byteLength,
          functionStages: stages,
        });
      }
    };

    for (const [handle, rec] of this.libraries.entries()) {
      await exportLibRec(handle, rec, false);
    }
    for (const fnRec of this.functions.values()) {
      if (fnRec.libRec) {
        await exportLibRec(fnRec.libRec.handle, fnRec.libRec, true);
      }
    }
    for (const pso of this.pipelines.values()) {
      if (pso.libRec) {
        await exportLibRec(pso.libRec.handle, pso.libRec, true);
      }
    }
    if (this.graphics && this.graphics.renderPipelines) {
      for (const rp of this.graphics.renderPipelines.values()) {
        if (rp.vtxFnRec?.libRec) {
          await exportLibRec(rp.vtxFnRec.libRec.handle, rp.vtxFnRec.libRec, true);
        }
        if (rp.fragFnRec?.libRec) {
          await exportLibRec(rp.fragFnRec.libRec.handle, rp.fragFnRec.libRec, true);
        }
      }
    }

    const encodeConsts = (list) =>
      (list || []).map((c) => {
        const ref = pushBin(c.bytes || new Uint8Array(0));
        return {
          index: c.index >>> 0,
          dataType: c.dataType >>> 0,
          off: ref.off,
          len: ref.len,
        };
      });

    const functions = [];
    for (const [handle, fnRec] of this.functions.entries()) {
      const libH =
        fnRec.libHandle !== undefined ? fnRec.libHandle : fnRec.libRec?.handle ?? 0n;
      functions.push({
        h: handle.toString(),
        libH: libH.toString(),
        name: fnRec.name,
        fnType: (fnRec.functionType || MTL_FUNCTION_TYPE.KERNEL) >>> 0,
        consts: encodeConsts(fnRec.constants),
      });
    }

    const computePipelines = [];
    for (const [handle, pso] of this.pipelines.entries()) {
      computePipelines.push({
        h: handle.toString(),
        fnH: (pso.fnHandle ?? 0n).toString(),
        libH: (pso.libRec?.handle ?? 0n).toString(),
        name: pso.name,
        consts: encodeConsts(pso.constants),
        maxThreads: pso.requestedMaxThreads >>> 0,
      });
    }

    const buffers = [];
    for (const [handle, brec] of this.buffers.entries()) {
      buffers.push({
        h: handle.toString(),
        shmOffset: brec.shmOffset,
        size: brec.size,
      });
    }

    const graphics = await this.graphics.exportCheckpoint(pushBin);

    const wgslCache = [];
    for (const [key, entry] of this._wgslCache.entries()) {
      const parts = key.split(":");
      const sha = parts.length >= 2 ? parts[1] : "";
      if (!sha || !liveShaSet.has(sha)) continue;
      const wgslBytes = _cpTextEnc.encode(entry.wgsl);
      const ref = pushBin(wgslBytes);
      wgslCache.push({
        key,
        entryPoint: entry.entryPoint,
        wgslOff: ref.off,
        wgslLen: ref.len,
        workgroupSize: entry.workgroupSize || null,
        bindings: entry.bindings || [],
        varyingLocations: entry.varyingLocations || null,
        stage: entry.stage || MTL_FUNCTION_TYPE.KERNEL,
      });
    }

    const meta = {
      v: KMGP_VERSION,
      tier: this.tier,
      libBlobs,
      libraries,
      retainedLibraries,
      functions,
      computePipelines,
      buffers,
      graphics,
      wgslCache,
    };
    const jsonBytes = _cpTextEnc.encode(JSON.stringify(meta));
    const totalLen = KMGP_HDR_LEN + jsonBytes.byteLength + binOffset;
    const out = new Uint8Array(totalLen);
    const hdr = new DataView(out.buffer);
    hdr.setUint32(0, KMGP_MAGIC, true);
    hdr.setUint32(4, KMGP_VERSION, true);
    hdr.setUint32(8, jsonBytes.byteLength >>> 0, true);
    hdr.setUint32(12, binOffset >>> 0, true);
    out.set(jsonBytes, KMGP_HDR_LEN);
    let pos = KMGP_HDR_LEN + jsonBytes.byteLength;
    for (const part of binParts) {
      out.set(part, pos);
      pos += part.byteLength;
    }
    return out;
  }

  /**
   * Restore live WebGPU Metal objects from a `"KMGP"` v1 checkpoint blob with identical
   * guest handle IDs, pre-warming the SHA-256 WGSL cache for instant post-fork/resume execution.
   */
  async importCheckpoint(bytes) {
    this._assertAlive();
    const raw = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    if (raw.byteLength < KMGP_HDR_LEN) {
      throw new Error("truncated KMGP checkpoint header");
    }
    const hdr = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    const magic = hdr.getUint32(0, true);
    const version = hdr.getUint32(4, true);
    const jsonLen = hdr.getUint32(8, true);
    const binLen = hdr.getUint32(12, true);
    if (magic !== KMGP_MAGIC || version !== KMGP_VERSION) {
      throw new Error(`invalid KMGP checkpoint header (magic=${magic.toString(16)}, v=${version})`);
    }
    if (KMGP_HDR_LEN + jsonLen + binLen !== raw.byteLength) {
      throw new Error("KMGP checkpoint length mismatch");
    }
    const meta = JSON.parse(
      _cpTextDec.decode(raw.subarray(KMGP_HDR_LEN, KMGP_HDR_LEN + jsonLen)),
    );
    const binBuf = raw.subarray(KMGP_HDR_LEN + jsonLen, raw.byteLength);

    await this.waitQueue().catch(() => {});
    this.reset();

    // 1. Pre-warm content-addressed WGSL cache (same WebGPU tier only so subgroup/MMA tiers match).
    let wgslCached = 0;
    if (Array.isArray(meta.wgslCache) && meta.tier === this.tier) {
      for (const item of meta.wgslCache) {
        if (typeof item.key !== "string" || typeof item.wgslOff !== "number") continue;
        const wgsl = _cpTextDec.decode(binBuf.subarray(item.wgslOff, item.wgslOff + item.wgslLen));
        this._putCachedWgsl(item.key, {
          entryPoint: item.entryPoint,
          wgsl,
          workgroupSize: item.workgroupSize || null,
          bindings: item.bindings || [],
          varyingLocations: item.varyingLocations || null,
          stage: item.stage || MTL_FUNCTION_TYPE.KERNEL,
        });
        wgslCached++;
      }
    }

    // 2. Restore deduplicated library blobs and library handles (live + retained-only).
    const blobsBySha = new Map();
    for (const b of meta.libBlobs || []) {
      blobsBySha.set(b.sha256, binBuf.subarray(b.off, b.off + b.len));
    }
    const restoreLib = (lib, targetMap) => {
      const handle = BigInt(lib.h);
      if (lib.kind === "wgsl") {
        const src = _cpTextDec.decode(
          binBuf.subarray(lib.sourceOff, lib.sourceOff + lib.sourceLen),
        );
        const reflected = reflectWgslModule(src);
        targetMap.set(handle, {
          handle,
          kind: "wgsl",
          cachedInWasm: false,
          source: src,
          reflected,
          bytes: null,
          byteLength: src.length,
          sha256: lib.sha256 || null,
          _sha256Promise: null,
        });
      } else {
        const blob = blobsBySha.get(lib.sha256);
        if (!blob) {
          throw new Error(`missing metallib blob for sha256 ${lib.sha256}`);
        }
        const functionStages = Array.isArray(lib.functionStages)
          ? new Map(lib.functionStages)
          : null;
        if (this._registerLibrary && this._compileLibraryKernel) {
          this._registerLibrary(handle, blob);
          targetMap.set(handle, {
            handle,
            kind: "metallib",
            cachedInWasm: true,
            functionStages,
            bytes: null,
            byteLength: blob.byteLength,
            sha256: lib.sha256,
            _sha256Promise: null,
          });
        } else {
          const copy = new Uint8Array(blob);
          targetMap.set(handle, {
            handle,
            kind: "metallib",
            cachedInWasm: false,
            functionStages,
            bytes: copy,
            byteLength: copy.byteLength,
            sha256: lib.sha256,
            _sha256Promise: null,
          });
        }
      }
    };
    for (const lib of meta.libraries || []) {
      restoreLib(lib, this.libraries);
    }
    for (const lib of meta.retainedLibraries || []) {
      restoreLib(lib, this._retainedLibraries);
    }

    const decodeConsts = (list) =>
      (list || []).map((c) => ({
        index: c.index >>> 0,
        dataType: c.dataType >>> 0,
        bytes: new Uint8Array(binBuf.subarray(c.off, c.off + c.len)),
      }));

    // 3. Restore functions directly with their saved functionType (skipping redundant air2-naga probe).
    for (const fn of meta.functions || []) {
      const handle = BigInt(fn.h);
      const libHandle = BigInt(fn.libH);
      const libRec = this._findLibrary(libHandle);
      if (!libRec) {
        throw new Error(`checkpoint function ${handle} references missing library ${libHandle}`);
      }
      this.functions.set(handle, {
        libHandle,
        libRec,
        name: fn.name,
        constants: decodeConsts(fn.consts),
        functionType: fn.fnType || MTL_FUNCTION_TYPE.KERNEL,
      });
    }

    // 4. Restore compute pipelines (supporting released MTLFunction / MTLLibrary handles).
    for (const pso of meta.computePipelines || []) {
      const handle = BigInt(pso.h);
      const fnHandle = BigInt(pso.fnH || "0");
      if (typeof pso.name === "string" && pso.libH !== undefined) {
        const libHandle = BigInt(pso.libH);
        const libRec = this._findLibrary(libHandle);
        if (!libRec) {
          throw new Error(`checkpoint pipeline ${handle} references missing library ${libHandle}`);
        }
        this.pipelines.set(handle, {
          fnHandle,
          requestedMaxThreads: pso.maxThreads || 0,
          libRec,
          name: pso.name,
          constants: decodeConsts(pso.consts),
          cache: new Map(),
        });
      } else {
        this.createComputePipeline(handle, fnHandle, pso.maxThreads || 0);
      }
    }

    // 5. Restore GPU buffers backed by already-restored BAR4 SHM.
    for (const b of meta.buffers || []) {
      await this.createBuffer(BigInt(b.h), b.shmOffset, b.size, b.options || 0);
    }

    // 6. Restore graphics and display objects (surfaces, textures + pixels, samplers, DS, render PSOs).
    this.graphics.importCheckpoint(meta.graphics, binBuf);

    return {
      libraries: this.libraries.size,
      functions: this.functions.size,
      pipelines: this.pipelines.size,
      buffers: this.buffers.size,
      surfaces: this.graphics.surfaces.size,
      textures: this.graphics.textures.size,
      renderPipelines: this.graphics.renderPipelines.size,
      lastPresentedWidth: this.graphics._lastPresentedWidth || 0,
      lastPresentedHeight: this.graphics._lastPresentedHeight || 0,
      wgslCached,
    };
  }

  async _commitImpl(commands) {
    this._assertAlive();
    const tCommit0 = performance.now();
    const rg = this._resetGen;
    this._commitSeq = (this._commitSeq + 1) >>> 0;
    if (this._commitSeq === 0) {
      this._commitSeq = 1;
      for (const rec of this.buffers.values()) {
        rec.chunkCheckedCommit.fill(0);
      }
    }
    const commitSeq = this._commitSeq;
    const startNs = BigInt(Math.max(0, Math.round((tCommit0 - this._epochMs) * 1e6)));
    const limits = this.device.limits || {};
    const maxGroups = limits.maxComputeWorkgroupsPerDimension ?? 65535;
    const minOffsetAlign = limits.minStorageBufferOffsetAlignment ?? 256;
    const maxBindingSize = limits.maxStorageBufferBindingSize ?? 128 * 1024 * 1024;
    const maxTgMem = Math.max(16384, limits.maxComputeWorkgroupStorageSize ?? 16384);
    const maxBufSize = limits.maxBufferSize ?? 256 * 1024 * 1024;
    const maxBatchBytes = Math.min(maxBufSize, MAX_STAGING_BATCH_BYTES);

    this.graphics.beginCommitFrame();
    this._computeInlineOffset = 0;

    let encoder = null;
    let activeRenderPass = null;
    const touchedWritable = new Map();
    const tempBuffers = [];
    const liveStaging = new Set();
    const unalignedTexReadbacks = [];

    const ensureEncoder = () => {
      if (!encoder) {
        encoder = this.device.createCommandEncoder({ label: "kmtl-commit" });
      }
      return encoder;
    };

    const ensureBufferUploaded = (handle, minByte = 0, maxByte = Infinity) => {
      const brec = this.buffers.get(handle);
      if (!brec) {
        throw new Error(`unknown buffer handle ${handle}`);
      }
      if (brec.isPrivate) {
        return;
      }
      const shm = this._getShm();
      const hi = maxByte === Infinity ? brec.size : Math.min(brec.size, maxByte);
      this._syncBufferRangeToGpu(brec, shm, commitSeq, minByte, hi);
    };

    const markBufferWritable = (handle, gen, minByte = 0, maxByte = Infinity) => {
      const brec = this.buffers.get(handle);
      if (!brec || brec.gen !== gen || brec.isPrivate) return;
      const lo = Math.max(0, minByte & ~3);
      const hi = Math.min(brec.size, maxByte === Infinity ? brec.size : alignUp4(maxByte));
      if (lo >= hi) return;
      const prev = touchedWritable.get(handle);
      if (prev && prev.gen === gen) {
        if (lo < prev.minOffset) prev.minOffset = lo;
        if (hi > prev.maxEnd) prev.maxEnd = hi;
      } else {
        touchedWritable.set(handle, { gen, minOffset: lo, maxEnd: hi });
      }
    };

    const gfxCtx = {
      ensureBufferUploaded,
      markBufferWritable,
      getShm: () => this._getShm(),
      tempBuffers,
      liveStaging,
      unalignedTexReadbacks,
    };

    const flushGpuBatch = async () => {
      if (activeRenderPass) {
        activeRenderPass.pass.end();
        activeRenderPass = null;
      }
      if (!encoder) {
        return;
      }
      if (this._resetGen !== rg) {
        encoder = null;
        throw new Error("WebGPU bridge reset while flushing batch");
      }

      // Pack all GPU-written buffer ranges into coalesced pooled staging batches
      // so a commit incurs a single mapAsync round-trip (or parallel Promise.all).
      const readbackBatches = [];
      let curBatch = null;
      for (const [handle, info] of touchedWritable.entries()) {
        const brec = this.buffers.get(handle);
        if (!brec || brec.gen !== info.gen) continue;
        const bufOffset = info.minOffset;
        const copySize = alignUp4(Math.min(brec.size, info.maxEnd) - bufOffset);
        if (copySize <= 0) continue;
        if (!curBatch || (curBatch.totalSize > 0 && curBatch.totalSize + copySize > maxBatchBytes)) {
          curBatch = { totalSize: 0, slices: [], staging: null };
          readbackBatches.push(curBatch);
        }
        curBatch.slices.push({
          handle,
          gen: info.gen,
          bufOffset,
          size: copySize,
          stagingOffset: curBatch.totalSize,
        });
        curBatch.totalSize += copySize;
      }

      for (const batch of readbackBatches) {
        batch.staging = this._acquireStagingBuffer(batch.totalSize, liveStaging);
        for (const sl of batch.slices) {
          const brec = this.buffers.get(sl.handle);
          encoder.copyBufferToBuffer(
            brec.gpuBuffer,
            sl.bufOffset,
            batch.staging.buffer,
            sl.stagingOffset,
            sl.size,
          );
        }
      }

      const texReadbacks = unalignedTexReadbacks.splice(0);
      this.device.queue.submit([encoder.finish()]);
      this._perf.submits++;
      encoder = null;
      touchedWritable.clear();
      this._computeInlineOffset = 0;

      if (readbackBatches.length > 0 || texReadbacks.length > 0) {
        const tMap0 = performance.now();
        const mapPromises = [];
        for (const batch of readbackBatches) {
          mapPromises.push(batch.staging.buffer.mapAsync(GPUMapMode.READ, 0, batch.totalSize));
        }
        for (const rb of texReadbacks) {
          mapPromises.push(rb.staging.mapAsync(GPUMapMode.READ));
        }
        await Promise.all(mapPromises);
        this._perf.readbackMapMs += performance.now() - tMap0;

        if (this._resetGen !== rg) {
          for (const batch of readbackBatches) {
            try { batch.staging.buffer.unmap(); } catch {}
            batch.staging.buffer.destroy();
            liveStaging.delete(batch.staging.buffer);
          }
          for (const rb of texReadbacks) {
            try { rb.staging.unmap(); } catch {}
            rb.staging.destroy();
            liveStaging.delete(rb.staging);
          }
          throw new Error("WebGPU bridge reset during readback");
        }

        // Re-fetch live Wasm SHM view after await in case linear memory grew.
        const shm = this._getShm();
        for (const batch of readbackBatches) {
          const mapped = new Uint8Array(batch.staging.buffer.getMappedRange(0, batch.totalSize));
          this._perf.readbackBatches++;
          for (const sl of batch.slices) {
            const live = this.buffers.get(sl.handle);
            if (
              live &&
              live.gen === sl.gen &&
              live.shmOffset + sl.bufOffset + sl.size <= shm.byteLength
            ) {
              shm.set(
                mapped.subarray(sl.stagingOffset, sl.stagingOffset + sl.size),
                live.shmOffset + sl.bufOffset,
              );
              this._syncReadbackHashes(live, shm, sl.bufOffset, sl.size);
              this._perf.readbackSlices++;
              this._perf.readbackBytes += sl.size;
            }
          }
          this._releaseStagingBuffer(batch.staging, rg, liveStaging);
        }

        for (const rb of texReadbacks) {
          const mapped = new Uint8Array(rb.staging.getMappedRange());
          const live = this.buffers.get(rb.handle);
          if (live && live.gen === rb.gen) {
            let maxTouchedEnd = rb.bufOffset;
            for (let z = 0; z < rb.d; z++) {
              for (let y = 0; y < rb.h; y++) {
                const srcOff = z * rb.alignedBpi + y * rb.alignedBpr;
                const dstRel = rb.bufOffset + z * rb.dstBpi + y * rb.dstBpr;
                const dstOff = live.shmOffset + dstRel;
                if (dstOff + rb.minRowBytes <= shm.byteLength) {
                  shm.set(mapped.subarray(srcOff, srcOff + rb.minRowBytes), dstOff);
                  if (dstRel + rb.minRowBytes > maxTouchedEnd) {
                    maxTouchedEnd = dstRel + rb.minRowBytes;
                  }
                }
              }
            }
            // Texture readback wrote directly to SHM without updating live.gpuBuffer.
            this._invalidateBufferChunks(live, rb.bufOffset, maxTouchedEnd - rb.bufOffset);
          }
          rb.staging.unmap();
          rb.staging.destroy();
          liveStaging.delete(rb.staging);
        }
      }
    };

    let curPso = null;
    const slotBindings = new Map();
    const computeTextures = new Map();
    const computeSamplers = new Map();
    const tgMemLengths = new Map();

    const useValidationScope = this._debugValidation;
    let scopePopped = !useValidationScope;
    if (useValidationScope) {
      this.device.pushErrorScope("validation");
      this._perf.errorScopes++;
    }
    try {
      for (const cmd of commands) {
        switch (cmd.op) {
          case KMTL_CMD.BEGIN_COMPUTE:
            if (activeRenderPass) {
              activeRenderPass.pass.end();
              activeRenderPass = null;
            }
            slotBindings.clear();
            computeTextures.clear();
            computeSamplers.clear();
            tgMemLengths.clear();
            curPso = null;
            break;
          case KMTL_CMD.BEGIN_BLIT:
            if (activeRenderPass) {
              activeRenderPass.pass.end();
              activeRenderPass = null;
            }
            await flushGpuBatch();
            slotBindings.clear();
            computeTextures.clear();
            computeSamplers.clear();
            tgMemLengths.clear();
            curPso = null;
            break;
          case KMTL_CMD.BEGIN_RENDER_PASS:
            if (activeRenderPass) {
              activeRenderPass.pass.end();
              activeRenderPass = null;
            }
            ensureEncoder();
            activeRenderPass = this.graphics.beginRenderPass(encoder, cmd);
            break;
          case KMTL_CMD.END_ENCODER:
            if (activeRenderPass) {
              activeRenderPass.pass.end();
              activeRenderPass = null;
            }
            slotBindings.clear();
            computeTextures.clear();
            computeSamplers.clear();
            tgMemLengths.clear();
            curPso = null;
            break;
          case KMTL_CMD.SET_COMPUTE_TEXTURE:
            if (cmd.texHandle === 0n || cmd.texHandle === 0) {
              computeTextures.delete(cmd.slot);
            } else {
              computeTextures.set(cmd.slot, cmd.texHandle);
            }
            break;
          case KMTL_CMD.SET_COMPUTE_SAMPLER:
            if (cmd.samplerHandle === 0n || cmd.samplerHandle === 0) {
              computeSamplers.delete(cmd.slot);
            } else {
              computeSamplers.set(cmd.slot, cmd.samplerHandle);
            }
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
              if ((!binfo.kind || binfo.kind === "buffer") && !binfo.readOnly) {
                const bound = slotBindings.get(binfo.binding);
                if (bound && bound.type === "buf") {
                  writableInDispatch.add(bound.handle);
                }
              }
            }

            for (const binfo of compiled.bindings) {
              if (binfo.kind === "texture" || binfo.kind === "storageTexture") {
                const texSlot = binfo.binding - TEXTURE_BINDING_BASE;
                const texHandle = computeTextures.get(texSlot);
                const trec = texHandle ? this.graphics.textures.get(texHandle) : null;
                if (!trec) {
                  throw new Error(`missing compute texture at slot ${texSlot}`);
                }
                bgEntries.push({
                  binding: binfo.binding,
                  resource: trec.defaultView,
                });
                continue;
              }
              if (binfo.kind === "sampler") {
                const sampSlot = binfo.binding - SAMPLER_BINDING_BASE;
                const sampHandle = computeSamplers.get(sampSlot);
                const srec = sampHandle ? this.graphics.samplers.get(sampHandle) : null;
                if (!srec) {
                  throw new Error(`missing compute sampler at slot ${sampSlot}`);
                }
                bgEntries.push({
                  binding: binfo.binding,
                  resource: srec.gpuSampler,
                });
                continue;
              }
              const bound = slotBindings.get(binfo.binding);
              if (!bound) {
                throw new Error(`missing binding at slot ${binfo.binding}`);
              }
              const isUniform = binfo.bufferType === "uniform";
              const effMaxBind = isUniform
                ? limits.maxUniformBufferBindingSize ?? 65536
                : maxBindingSize;
              if (bound.type === "buf") {
                const brec = this.buffers.get(bound.handle);
                if (!brec) {
                  throw new Error(`unknown buffer handle ${bound.handle}`);
                }
                if (bound.offset >= brec.size) {
                  throw new RangeError("SetBuffer offset out of bounds");
                }
                const bindSize = isUniform
                  ? Math.min(brec.size - bound.offset, effMaxBind)
                  : brec.size - bound.offset;
                if (bindSize === 0 || bindSize > effMaxBind) {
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

                if (!sub4) {
                  ensureBufferUploaded(bound.handle, bound.offset, bound.offset + bindSize);
                }
                if (!binfo.readOnly && !sub4) {
                  markBufferWritable(bound.handle, brec.gen, bound.offset, bound.offset + bindSize);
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
                if (binfo.readOnly || isUniform) {
                  const sliceAlign = isUniform
                    ? limits.minUniformBufferOffsetAlignment ?? 256
                    : minOffsetAlign;
                  const slice = this._allocComputeInlineSlice(
                    bound.data,
                    isUniform,
                    sliceAlign,
                    tempBuffers,
                  );
                  bgEntries.push({
                    binding: binfo.binding,
                    resource: {
                      buffer: slice.buffer,
                      offset: slice.offset,
                      size: slice.size,
                    },
                  });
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
            }

            const bg = this.device.createBindGroup({
              layout: compiled.bindGroupLayout || compiled.pipeline.getBindGroupLayout(0),
              entries: bgEntries,
            });
            const pass = encoder.beginComputePass();
            pass.setPipeline(compiled.pipeline);
            pass.setBindGroup(0, bg);
            pass.dispatchWorkgroups(groups[0], groups[1], groups[2]);
            this._perf.computeDispatches++;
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
              await Promise.all(sub4Readbacks.map((rb) => rb.staging.mapAsync(GPUMapMode.READ)));
              if (this._resetGen !== rg) {
                for (const rb of sub4Readbacks) {
                  try { rb.staging.unmap(); } catch {}
                  rb.staging.destroy();
                  liveStaging.delete(rb.staging);
                }
                throw new Error("WebGPU bridge reset during sub-4-byte readback");
              }
              const liveShm = this._getShm();
              for (const rb of sub4Readbacks) {
                const mapped = new Uint8Array(rb.staging.getMappedRange());
                const live = this.buffers.get(rb.handle);
                if (live && live.gen === rb.gen && rb.dstShmOffset + rb.size <= liveShm.byteLength) {
                  liveShm.set(mapped.subarray(0, rb.size), rb.dstShmOffset);
                  this._invalidateBufferChunks(live, rb.dstShmOffset - live.shmOffset, rb.size);
                }
                rb.staging.unmap();
                rb.staging.destroy();
                liveStaging.delete(rb.staging);
              }
            }
            break;
          }
          case KMTL_CMD.BLIT_COPY_BUFFER: {
            if (encoder) {
              await flushGpuBatch();
            }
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
            this._invalidateBufferChunks(d, cmd.dstOffset, cmd.size);
            break;
          }
          case KMTL_CMD.BLIT_FILL_BUFFER: {
            if (encoder) {
              await flushGpuBatch();
            }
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
            this._invalidateBufferChunks(d, cmd.offset, cmd.size);
            break;
          }
          case KMTL_CMD.BLIT_COPY_BUFFER_TO_TEXTURE: {
            const trec = this.graphics.textures.get(cmd.texHandle);
            const minRowBytes = trec
              ? trec.fmtInfo.compressed
                ? ((cmd.w + 3) >>> 2) * trec.fmtInfo.blockBytes
                : cmd.w * trec.fmtInfo.bpp
              : 0;
            const srcBpr = cmd.bytesPerRow > 0 ? cmd.bytesPerRow : minRowBytes;
            const needsShmRepack =
              Boolean(trec?.swBcMtlFormat) ||
              (cmd.bufOffset & 3) !== 0 ||
              srcBpr < minRowBytes ||
              srcBpr % 256 !== 0;
            if (needsShmRepack && touchedWritable.has(cmd.bufHandle)) {
              await flushGpuBatch();
            }
            ensureEncoder();
            this.graphics.encodeCopyBufferToTexture(encoder, cmd, gfxCtx);
            break;
          }
          case KMTL_CMD.BLIT_COPY_TEXTURE_TO_BUFFER: {
            ensureEncoder();
            this.graphics.encodeCopyTextureToBuffer(encoder, cmd, gfxCtx);
            break;
          }
          case KMTL_CMD.BLIT_COPY_TEXTURE_TO_TEXTURE: {
            ensureEncoder();
            this.graphics.encodeCopyTextureToTexture(encoder, cmd);
            break;
          }
          case KMTL_CMD.BLIT_GENERATE_MIPMAPS: {
            ensureEncoder();
            this.graphics.encodeGenerateMipmaps(encoder, cmd.texHandle);
            break;
          }
          case KMTL_CMD.PRESENT_DRAWABLE: {
            if (activeRenderPass) {
              activeRenderPass.pass.end();
              activeRenderPass = null;
            }
            if (touchedWritable.size === 0 && unalignedTexReadbacks.length === 0) {
              ensureEncoder();
              this.graphics.presentSurfaceDrawable(
                cmd.surfaceHandle,
                cmd.drawableId,
                cmd.flags,
                cmd.targetTimeNs,
                cmd.minDurationNs,
                encoder,
              );
              this._perf.presentFused++;
            } else {
              await flushGpuBatch();
              this.graphics.presentSurfaceDrawable(
                cmd.surfaceHandle,
                cmd.drawableId,
                cmd.flags,
                cmd.targetTimeNs,
                cmd.minDurationNs,
              );
            }
            break;
          }
          default:
            if (activeRenderPass) {
              this.graphics.executeRenderCmd(activeRenderPass, cmd, gfxCtx);
            }
            break;
        }
      }

      await flushGpuBatch();
      if (useValidationScope) {
        scopePopped = true;
        const valErr = await this.device.popErrorScope();
        if (valErr) {
          throw new Error(`WebGPU commit validation failed: ${valErr.message}`);
        }
      }
      const tCommit1 = performance.now();
      this._perf.commits++;
      this._perf.totalCommitMs += tCommit1 - tCommit0;
      const endNs = BigInt(Math.max(0, Math.round((tCommit1 - this._epochMs) * 1e6)));
      this._lastTiming = {
        startNs,
        endNs: endNs > startNs ? endNs : startNs + 1n,
      };
      return this._lastTiming;
    } finally {
      if (activeRenderPass) {
        try {
          activeRenderPass.pass.end();
        } catch {
          // Ignore pass cleanup errors after an exception.
        }
        activeRenderPass = null;
      }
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
