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

const MAX_SET_BYTES = 4096;
const MAX_PSO_CACHE_ENTRIES = 64;
const MAX_CMDS = 8192;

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
   * @param {(metallibBytes: Uint8Array, fnName: string, wgSize: [number, number, number], constants: Array<{index: number, dataType: number, bytes: Uint8Array}>, dynamicTgBytes: number) => { entryPoint: string, wgsl: string, bindings: Array<{ group: number, binding: number, readOnly: boolean, atomic: boolean }> }} compileMetallibFn
   * @param {(metallibBytes: Uint8Array) => Uint8Array} listKernelsFn
   */
  constructor(device, adapterName, shmSource, compileMetallibFn, listKernelsFn) {
    if (typeof shmSource !== "function" && !(shmSource instanceof Uint8Array)) {
      throw new TypeError("shmSource must be a Uint8Array or () => Uint8Array");
    }
    this.device = device;
    this.adapterName = adapterName || "Browser WebGPU";
    this._getShm = typeof shmSource === "function" ? shmSource : () => shmSource;
    this.compileMetallib = compileMetallibFn;
    this.listKernels = listKernelsFn;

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

  static async create(shmSource, compileMetallibFn, listKernelsFn) {
    if (typeof self === "undefined" || !self.navigator || !self.navigator.gpu) {
      return null;
    }
    const adapter = await self.navigator.gpu.requestAdapter({
      powerPreference: "high-performance",
    });
    if (!adapter) {
      return null;
    }
    const device = await adapter.requestDevice();
    const adapterName = WebGpuMetalBridge.formatAdapterName(adapter);
    return new WebGpuMetalBridge(
      device,
      adapterName,
      shmSource,
      compileMetallibFn,
      listKernelsFn,
    );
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
      minBufAlign: Math.max(4, lim.minStorageBufferOffsetAlignment || 256),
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

  createLibraryData(handle, metallibBytes) {
    this._assertAlive();
    const copy = new Uint8Array(metallibBytes);
    const nulSeparatedNames = this.listKernels(copy);
    this.libraries.set(handle, copy);
    return nulSeparatedNames;
  }

  destroyLibrary(handle) {
    this.libraries.delete(handle);
  }

  createFunction(handle, libHandle, name, constants = []) {
    this._assertAlive();
    const libBytes = this.libraries.get(libHandle);
    if (!libBytes) {
      throw new Error(`unknown library handle ${libHandle}`);
    }
    const copiedConsts = constants.map((c) => ({
      index: c.index,
      dataType: c.dataType,
      bytes: new Uint8Array(c.bytes),
    }));
    // Probe air2-naga lowering immediately so missing or invalid kernels fail at CreateFunction.
    this.compileMetallib(libBytes, name, [64, 1, 1], copiedConsts, 0);
    this.functions.set(handle, {
      libBytes,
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
      libBytes: fnRec.libBytes,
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
    this.buffers.clear();
    this.libraries.clear();
    this.functions.clear();
    this.pipelines.clear();
  }

  async _getOrCompilePipeline(psoHandle, wgSize, dynamicTgBytes, expectedResetGen) {
    this._assertAlive();
    if (this._resetGen !== expectedResetGen) {
      throw new Error("WebGPU bridge reset while compiling pipeline");
    }
    const pso = this.pipelines.get(psoHandle);
    if (!pso) {
      throw new Error(`unknown pipeline handle ${psoHandle}`);
    }
    const key = `${wgSize[0]}x${wgSize[1]}x${wgSize[2]}:${dynamicTgBytes}`;
    const cached = pso.cache.get(key);
    if (cached) {
      return cached;
    }
    const compiled = this.compileMetallib(
      pso.libBytes,
      pso.name,
      wgSize,
      pso.constants,
      dynamicTgBytes,
    );
    this.device.pushErrorScope("validation");
    let scopePopped = false;
    let pipeline;
    try {
      const module = this.device.createShaderModule({
        label: pso.name,
        code: compiled.wgsl,
      });
      pipeline = await this.device.createComputePipelineAsync({
        label: pso.name,
        layout: "auto",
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
    const entry = {
      pipeline,
      entryPoint: compiled.entryPoint,
      bindings: compiled.bindings,
    };
    if (pso.cache.size >= MAX_PSO_CACHE_ENTRIES) {
      const oldestKey = pso.cache.keys().next().value;
      pso.cache.delete(oldestKey);
    }
    pso.cache.set(key, entry);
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
            const groups = [0, 0, 0];
            for (let d = 0; d < 3; d++) {
              assertSafeNonNegInt(rawGrid[d], "dispatch grid");
              if (rawGrid[d] === 0) {
                throw new RangeError("dispatch grid components must be > 0");
              }
              groups[d] =
                cmd.op === KMTL_CMD.DISPATCH_THREADGROUPS
                  ? rawGrid[d]
                  : Math.ceil(rawGrid[d] / wgSize[d]);
              if (groups[d] > maxGroups) {
                throw new RangeError(`dispatch workgroup count exceeds ${maxGroups}`);
              }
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
              wgSize,
              dynamicTgBytes,
              rg,
            );
            if (this._resetGen !== rg) {
              throw new Error("WebGPU bridge reset while preparing dispatch");
            }
            if (!encoder) {
              encoder = this.device.createCommandEncoder({ label: "kmtl-commit" });
            }
            const bgEntries = [];
            const shm = this._getShm();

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
                if (
                  bound.offset >= brec.size ||
                  bound.offset % minOffsetAlign !== 0
                ) {
                  throw new RangeError("SetBuffer offset out of bounds or misaligned");
                }
                const bindSize = brec.size - bound.offset;
                if (bindSize === 0 || bindSize > maxBindingSize) {
                  throw new RangeError("storage buffer binding size out of limits");
                }
                if (!uploadedInBatch.has(bound.handle)) {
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
                if (!binfo.readOnly) {
                  touchedWritable.set(bound.handle, brec.gen);
                }
                bgEntries.push({
                  binding: binfo.binding,
                  resource: {
                    buffer: brec.gpuBuffer,
                    offset: bound.offset,
                    size: bindSize,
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

            const bg = this.device.createBindGroup({
              layout: compiled.pipeline.getBindGroupLayout(0),
              entries: bgEntries,
            });
            const pass = encoder.beginComputePass();
            pass.setPipeline(compiled.pipeline);
            pass.setBindGroup(0, bg);
            pass.dispatchWorkgroups(groups[0], groups[1], groups[2]);
            pass.end();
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
