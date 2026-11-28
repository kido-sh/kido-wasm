/**
 * Browser WebGPU bridge prototype for `kido-virtio-metal` + `air2-naga`.
 *
 * Connects the Wasm-hosted `VirtioMetal` device (`kmtl_proto`) and pure-Rust
 * `air2-naga` Apple `.metallib` -> WGSL translator directly to `navigator.gpu`
 * inside a browser Worker with zero server-side GPU proxy.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

const KMTL_CMD = Object.freeze({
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

const MAX_SET_BYTES = 4096;
const MAX_PSO_CACHE_ENTRIES = 64;

function assertSafeNonNegInt(v, label) {
  if (typeof v !== "number" || !Number.isSafeInteger(v) || v < 0) {
    throw new RangeError(`${label} must be a non-negative safe integer`);
  }
}

function alignUp4(len) {
  return Math.max(4, Math.ceil(len / 4) * 4);
}

export class WebGpuMetalBridge {
  /**
   * @param {GPUDevice} device - WebGPU device from `navigator.gpu.requestAdapter()`.
   * @param {Uint8Array} shmView - Guest-visible 64-bit SHM BAR4 backing memory view.
   * @param {(metallibBytes: Uint8Array, fnName: string, wgSize: [number, number, number], constants: Array<{index: number, dataType: number, bytes: Uint8Array}>, dynamicTgBytes: number) => { entryPoint: string, wgsl: string, bindings: Array<{ group: number, binding: number, readOnly: boolean, atomic: boolean }> }} compileMetallibFn - Exported Wasm `air2-naga` translator.
   */
  constructor(device, shmView, compileMetallibFn) {
    if (!(shmView instanceof Uint8Array)) {
      throw new TypeError("shmView must be a Uint8Array");
    }
    this.device = device;
    this.shm = shmView;
    this.compileMetallib = compileMetallibFn;

    this._nextGen = 1;
    this._commitChain = Promise.resolve();

    /** @type {Map<bigint, { shmOffset: number, size: number, gen: number, gpuBuffer: GPUBuffer }>} */
    this.buffers = new Map();
    /** @type {Map<bigint, Uint8Array>} */
    this.libraries = new Map();
    /** @type {Map<bigint, { libBytes: Uint8Array, name: string, constants: Array<{index: number, dataType: number, bytes: Uint8Array}> }>} */
    this.functions = new Map();
    /** @type {Map<bigint, { libBytes: Uint8Array, name: string, constants: Array<{index: number, dataType: number, bytes: Uint8Array}>, cache: Map<string, { pipeline: GPUComputePipeline, entryPoint: string, bindings: Array<{group: number, binding: number, readOnly: boolean, atomic: boolean}> }> }>} */
    this.pipelines = new Map();
  }

  /**
   * Initialize a browser WebGPU device and return a ready `WebGpuMetalBridge`.
   */
  static async create(shmView, compileMetallibFn) {
    if (typeof navigator === "undefined" || !navigator.gpu) {
      throw new Error("WebGPU (navigator.gpu) is unavailable in this environment");
    }
    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: "high-performance",
    });
    if (!adapter) {
      throw new Error("No WebGPU adapter available");
    }
    const device = await adapter.requestDevice();
    return new WebGpuMetalBridge(device, shmView, compileMetallibFn);
  }

  createBuffer(handle, shmOffset, alignedLen) {
    assertSafeNonNegInt(shmOffset, "shmOffset");
    assertSafeNonNegInt(alignedLen, "alignedLen");
    if (alignedLen === 0) {
      throw new RangeError("alignedLen must be > 0");
    }
    const size = alignUp4(alignedLen);
    const maxBuf = this.device.limits?.maxBufferSize ?? 256 * 1024 * 1024;
    if (size > maxBuf || shmOffset + size > this.shm.byteLength) {
      throw new RangeError("buffer exceeds SHM or WebGPU maxBufferSize bounds");
    }
    // Clean up any prior buffer if handle is reused.
    this.destroyBuffer(handle);
    const gpuBuffer = this.device.createBuffer({
      label: `kmtl-buf-${handle}`,
      size,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC,
    });
    const gen = this._nextGen++;
    this.buffers.set(handle, { shmOffset, size, gen, gpuBuffer });
  }

  destroyBuffer(handle) {
    const rec = this.buffers.get(handle);
    if (rec) {
      rec.gpuBuffer.destroy();
      this.buffers.delete(handle);
    }
  }

  createLibraryData(handle, metallibBytes) {
    this.libraries.set(handle, new Uint8Array(metallibBytes));
  }

  destroyLibrary(handle) {
    this.libraries.delete(handle);
  }

  createFunction(handle, libHandle, name, constants = []) {
    const libBytes = this.libraries.get(libHandle);
    if (!libBytes) {
      throw new Error(`unknown library handle ${libHandle}`);
    }
    // Retain library reference so destroying the library does not break live functions/pipelines.
    this.functions.set(handle, {
      libBytes,
      name,
      constants: constants.map((c) => ({
        index: c.index,
        dataType: c.dataType,
        bytes: new Uint8Array(c.bytes),
      })),
    });
  }

  destroyFunction(handle) {
    this.functions.delete(handle);
  }

  createComputePipeline(handle, fnHandle) {
    const fnRec = this.functions.get(fnHandle);
    if (!fnRec) {
      throw new Error(`unknown function handle ${fnHandle}`);
    }
    // Retain function metadata snapshot so destroying the function does not break live pipelines.
    this.pipelines.set(handle, {
      libBytes: fnRec.libBytes,
      name: fnRec.name,
      constants: fnRec.constants,
      cache: new Map(),
    });
  }

  destroyPipeline(handle) {
    this.pipelines.delete(handle);
  }

  reset() {
    for (const rec of this.buffers.values()) {
      rec.gpuBuffer.destroy();
    }
    this.buffers.clear();
    this.libraries.clear();
    this.functions.clear();
    this.pipelines.clear();
  }

  _getOrCompilePipeline(psoHandle, wgSize, dynamicTgBytes) {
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
      dynamicTgBytes
    );
    const module = this.device.createShaderModule({
      label: pso.name,
      code: compiled.wgsl,
    });
    const pipeline = this.device.createComputePipeline({
      label: pso.name,
      layout: "auto",
      compute: {
        module,
        entryPoint: compiled.entryPoint,
      },
    });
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

  /**
   * Execute a validated list of decoded `kmtl_proto` commands serialized against
   * the WebGPU queue and mirror modified buffers back to guest SHM BAR4.
   *
   * @param {Array<object>} commands
   */
  commit(commands) {
    const run = this._commitChain.then(() => this._commitImpl(commands));
    this._commitChain = run.catch(() => {});
    return run;
  }

  async _commitImpl(commands) {
    const limits = this.device.limits || {};
    const maxGroups = limits.maxComputeWorkgroupsPerDimension ?? 65535;
    const minOffsetAlign = limits.minStorageBufferOffsetAlignment ?? 256;
    const maxBindingSize = limits.maxStorageBufferBindingSize ?? 128 * 1024 * 1024;
    const maxTgMem = Math.max(16384, Math.min(32768, limits.maxComputeWorkgroupStorageSize ?? 16384));

    let encoder = null;
    const uploadedInBatch = new Set();
    const touchedWritable = new Map(); // handle -> gen
    const tempBuffers = [];
    const stagingBuffers = [];

    const flushGpuBatch = async () => {
      if (!encoder) {
        return;
      }
      const readbacks = [];
      for (const [handle, gen] of touchedWritable.entries()) {
        const brec = this.buffers.get(handle);
        if (!brec || brec.gen !== gen) continue;
        const staging = this.device.createBuffer({
          size: brec.size,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        stagingBuffers.push(staging);
        encoder.copyBufferToBuffer(brec.gpuBuffer, 0, staging, 0, brec.size);
        readbacks.push({ handle, gen, shmOffset: brec.shmOffset, size: brec.size, staging });
      }
      this.device.queue.submit([encoder.finish()]);
      encoder = null;
      uploadedInBatch.clear();
      touchedWritable.clear();

      for (const rb of readbacks) {
        await rb.staging.mapAsync(GPUMapMode.READ);
        const mapped = new Uint8Array(rb.staging.getMappedRange());
        // Re-check buffer generation so a buffer destroyed during await never corrupts SHM.
        const live = this.buffers.get(rb.handle);
        if (
          live &&
          live.gen === rb.gen &&
          live.shmOffset + rb.size <= this.shm.byteLength
        ) {
          this.shm.set(mapped.subarray(0, rb.size), live.shmOffset);
        }
        rb.staging.unmap();
        rb.staging.destroy();
      }
      stagingBuffers.length = 0;
    };

    let curPso = null;
    /** @type {Map<number, { type: "buf", handle: bigint, offset: number } | { type: "bytes", data: Uint8Array }>} */
    const slotBindings = new Map();
    /** @type {Map<number, number>} */
    const tgMemLengths = new Map();

    try {
      for (const cmd of commands) {
        switch (cmd.op) {
          case KMTL_CMD.BEGIN_COMPUTE:
            slotBindings.clear();
            tgMemLengths.clear();
            curPso = null;
            break;
          case KMTL_CMD.BEGIN_BLIT:
            // Flush prior compute dispatches so CPU SHM blits observe latest GPU writes.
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

            if (!encoder) {
              encoder = this.device.createCommandEncoder({ label: "kmtl-commit" });
            }
            const compiled = this._getOrCompilePipeline(curPso, wgSize, dynamicTgBytes);
            const bgEntries = [];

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
                  if (brec.shmOffset + brec.size > this.shm.byteLength) {
                    throw new RangeError("buffer SHM slice out of bounds");
                  }
                  this.device.queue.writeBuffer(
                    brec.gpuBuffer,
                    0,
                    this.shm.subarray(brec.shmOffset, brec.shmOffset + brec.size)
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
            assertSafeNonNegInt(cmd.srcOffset, "srcOffset");
            assertSafeNonNegInt(cmd.dstOffset, "dstOffset");
            assertSafeNonNegInt(cmd.size, "size");
            if (
              cmd.srcOffset + cmd.size > s.size ||
              cmd.dstOffset + cmd.size > d.size ||
              s.shmOffset + cmd.srcOffset + cmd.size > this.shm.byteLength ||
              d.shmOffset + cmd.dstOffset + cmd.size > this.shm.byteLength
            ) {
              throw new RangeError("BLIT_COPY_BUFFER out of buffer/SHM bounds");
            }
            this.shm.copyWithin(
              d.shmOffset + cmd.dstOffset,
              s.shmOffset + cmd.srcOffset,
              s.shmOffset + cmd.srcOffset + cmd.size
            );
            break;
          }
          case KMTL_CMD.BLIT_FILL_BUFFER: {
            const d = this.buffers.get(cmd.dstHandle);
            if (!d) {
              throw new Error("unknown buffer handle in BLIT_FILL_BUFFER");
            }
            assertSafeNonNegInt(cmd.offset, "offset");
            assertSafeNonNegInt(cmd.size, "size");
            if (
              cmd.offset + cmd.size > d.size ||
              d.shmOffset + cmd.offset + cmd.size > this.shm.byteLength
            ) {
              throw new RangeError("BLIT_FILL_BUFFER out of buffer/SHM bounds");
            }
            this.shm.fill(
              cmd.value & 0xff,
              d.shmOffset + cmd.offset,
              d.shmOffset + cmd.offset + cmd.size
            );
            break;
          }
          default:
            break;
        }
      }

      await flushGpuBatch();
    } finally {
      for (const sb of stagingBuffers) {
        sb.destroy();
      }
      for (const tmp of tempBuffers) {
        tmp.destroy();
      }
    }
  }
}
