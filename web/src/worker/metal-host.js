/* VirtIO-Metal async WebGPU host bridge, AIR2 metallib compilation, and display/input glue. */

import { KMTL_INPUT_EVENT_BYTES } from "../metal-input-ring.js";
import { toPtr } from "../wasm64-abi.js";
import { MTL_FUNCTION_TYPE } from "../webgpu-graphics.js";
import {
  KMTL_STATUS,
  WEBGPU_MATRIX_TIER,
  WebGpuMetalBridge,
  decodeKmtlCmdStream,
  formatWebGpuTierCode,
  formatWebGpuTierLabel,
} from "../webgpu-metal-bridge.js";
import { scheduleNextStep } from "./loop.js";
import {
  HOST_HDR_LEN,
  HOST_METAL_OP,
  REQ_ACQUIRE_LEN,
  REQ_BUF_LEN,
  REQ_COMMIT_LEN,
  REQ_DS_DESC_LEN,
  REQ_FN_CONST_LEN,
  REQ_FN_LEN,
  REQ_LEN_HDR,
  REQ_PRESENT_LEN,
  REQ_PSO_LEN,
  REQ_SAMPLER_LEN,
  REQ_SURF_DESC_LEN,
  REQ_TEX_DESC_LEN,
  REQ_TEX_READ_LEN,
  copyIntoWasm,
  readLastError,
  st,
  textDecoder,
  textEncoder,
} from "./state.js";

export function getMetalShmView() {
  if (!st.wasmExports || !st.wasmMemory || !st.wasmExports.vm_metal_shm_ptr) {
    throw new Error("VirtIO-Metal SHM is not active");
  }
  const ptr = toPtr(st.wasmExports.vm_metal_shm_ptr());
  const len = toPtr(st.wasmExports.vm_metal_shm_len());
  if (!ptr || !len) {
    throw new Error("VirtIO-Metal SHM pointer is null");
  }
  return new Uint8Array(st.wasmMemory.buffer, ptr, len);
}

export function listMetallibKernelsViaWasm(metallibBytes) {
  const dataPtr = copyIntoWasm(metallibBytes);
  try {
    const outLen = st.wasmExports.vm_metal_list_metallib_kernels(
      dataPtr,
      metallibBytes.byteLength,
    );
    if (outLen < 0) {
      throw new Error(readLastError());
    }
    if (outLen === 0) {
      return new Uint8Array(0);
    }
    const outPtr = toPtr(st.wasmExports.vm_metal_compile_out_ptr());
    const copy = new Uint8Array(outLen);
    copy.set(new Uint8Array(st.wasmMemory.buffer, outPtr, outLen));
    return copy;
  } finally {
    st.wasmExports.wasm_dealloc(dataPtr, metallibBytes.byteLength);
  }
}

export function encodeFunctionConstants(constants) {
  if (!constants || constants.length === 0) {
    return new Uint8Array(0);
  }
  let total = 4;
  for (const c of constants) {
    total += 12 + c.bytes.byteLength;
  }
  const buf = new Uint8Array(total);
  const view = new DataView(buf.buffer);
  view.setUint32(0, constants.length, true);
  let pos = 4;
  for (const c of constants) {
    view.setUint32(pos, c.index >>> 0, true);
    view.setUint32(pos + 4, c.dataType >>> 0, true);
    view.setUint32(pos + 8, c.bytes.byteLength >>> 0, true);
    pos += 12;
    buf.set(c.bytes, pos);
    pos += c.bytes.byteLength;
  }
  return buf;
}

export function compileMetallibViaWasm(
  metallibBytes,
  fnName,
  wgSize,
  constants,
  dynamicTgBytes = 0,
) {
  const nameBytes = textEncoder.encode(fnName);
  const constBytes = encodeFunctionConstants(constants);
  let dataPtr = 0;
  let namePtr = 0;
  let constPtr = 0;
  try {
    dataPtr = copyIntoWasm(metallibBytes);
    namePtr = copyIntoWasm(nameBytes);
    if (constBytes.byteLength > 0) {
      constPtr = copyIntoWasm(constBytes);
    }
    const outLen = st.wasmExports.vm_metal_compile_metallib(
      dataPtr,
      metallibBytes.byteLength,
      namePtr,
      nameBytes.byteLength,
      wgSize[0] >>> 0,
      wgSize[1] >>> 0,
      wgSize[2] >>> 0,
      constPtr,
      constBytes.byteLength,
      dynamicTgBytes >>> 0,
    );
    if (outLen < 0) {
      throw new Error(readLastError());
    }
    const outPtr = toPtr(st.wasmExports.vm_metal_compile_out_ptr());
    const jsonBytes = new Uint8Array(outLen);
    jsonBytes.set(new Uint8Array(st.wasmMemory.buffer, outPtr, outLen));
    return JSON.parse(textDecoder.decode(jsonBytes));
  } finally {
    if (constPtr) st.wasmExports.wasm_dealloc(constPtr, constBytes.byteLength);
    if (namePtr) st.wasmExports.wasm_dealloc(namePtr, nameBytes.byteLength);
    if (dataPtr) st.wasmExports.wasm_dealloc(dataPtr, metallibBytes.byteLength);
  }
}

export function registerMetallibViaWasm(handle, metallibBytes) {
  if (!st.wasmExports || !st.wasmExports.vm_metal_register_library) {
    return listMetallibKernelsViaWasm(metallibBytes);
  }
  const dataPtr = copyIntoWasm(metallibBytes);
  try {
    const outLen = st.wasmExports.vm_metal_register_library(
      BigInt(handle),
      dataPtr,
      metallibBytes.byteLength,
    );
    if (outLen < 0) {
      throw new Error(readLastError());
    }
    if (outLen === 0) {
      return new Uint8Array(0);
    }
    const outPtr = toPtr(st.wasmExports.vm_metal_compile_out_ptr());
    const copy = new Uint8Array(outLen);
    copy.set(new Uint8Array(st.wasmMemory.buffer, outPtr, outLen));
    return copy;
  } finally {
    st.wasmExports.wasm_dealloc(dataPtr, metallibBytes.byteLength);
  }
}

export function unregisterMetallibViaWasm(handle) {
  if (!st.wasmExports || !st.wasmExports.vm_metal_unregister_library) return;
  st.wasmExports.vm_metal_unregister_library(BigInt(handle));
}

export function getMetallibBytesViaWasm(handle) {
  if (!st.wasmExports || !st.wasmExports.vm_metal_get_library_len || !st.wasmExports.vm_metal_get_library_ptr) {
    return null;
  }
  const len = toPtr(st.wasmExports.vm_metal_get_library_len(BigInt(handle)));
  if (len === 0) return null;
  const ptr = toPtr(st.wasmExports.vm_metal_get_library_ptr(BigInt(handle)));
  if (!ptr) return null;
  const copy = new Uint8Array(len);
  copy.set(new Uint8Array(st.wasmMemory.buffer, ptr, len));
  return copy;
}

export function compileLibraryKernelViaWasm(
  libHandle,
  fnName,
  wgSize,
  constants,
  dynamicTgBytes = 0,
  matrixTier = WEBGPU_MATRIX_TIER.BASELINE,
  gridSize = null,
) {
  const nameBytes = textEncoder.encode(fnName);
  const constBytes = encodeFunctionConstants(constants);
  let namePtr = 0;
  let constPtr = 0;
  try {
    namePtr = copyIntoWasm(nameBytes);
    if (constBytes.byteLength > 0) {
      constPtr = copyIntoWasm(constBytes);
    }
    const useGrid =
      gridSize &&
      st.wasmExports.vm_metal_compile_library_kernel_grid;
    const outLen = useGrid
      ? st.wasmExports.vm_metal_compile_library_kernel_grid(
          BigInt(libHandle),
          namePtr,
          nameBytes.byteLength,
          wgSize[0] >>> 0,
          wgSize[1] >>> 0,
          wgSize[2] >>> 0,
          constPtr,
          constBytes.byteLength,
          dynamicTgBytes >>> 0,
          matrixTier >>> 0,
          gridSize[0] >>> 0,
          gridSize[1] >>> 0,
          gridSize[2] >>> 0,
        )
      : st.wasmExports.vm_metal_compile_library_kernel(
          BigInt(libHandle),
          namePtr,
          nameBytes.byteLength,
          wgSize[0] >>> 0,
          wgSize[1] >>> 0,
          wgSize[2] >>> 0,
          constPtr,
          constBytes.byteLength,
          dynamicTgBytes >>> 0,
          matrixTier >>> 0,
        );
    if (outLen < 0) {
      throw new Error(readLastError());
    }
    const outPtr = toPtr(st.wasmExports.vm_metal_compile_out_ptr());
    const jsonBytes = new Uint8Array(outLen);
    jsonBytes.set(new Uint8Array(st.wasmMemory.buffer, outPtr, outLen));
    return JSON.parse(textDecoder.decode(jsonBytes));
  } finally {
    if (constPtr) st.wasmExports.wasm_dealloc(constPtr, constBytes.byteLength);
    if (namePtr) st.wasmExports.wasm_dealloc(namePtr, nameBytes.byteLength);
  }
}

export function encodeVaryingLocations(varyingLocations) {
  if (!varyingLocations || typeof varyingLocations !== "object") {
    return new Uint8Array(0);
  }
  const lines = [];
  for (const [key, loc] of Object.entries(varyingLocations)) {
    if (key && Number.isInteger(loc) && loc >= 0 && loc <= 64) {
      lines.push(`${key}=${loc}`);
    }
  }
  if (lines.length === 0) {
    return new Uint8Array(0);
  }
  return textEncoder.encode(lines.join("\n"));
}

export function listLibraryFunctionsViaWasm(libHandle) {
  if (!st.wasmExports || !st.wasmExports.vm_metal_list_library_functions) {
    return null;
  }
  const outLen = st.wasmExports.vm_metal_list_library_functions(BigInt(libHandle));
  if (outLen < 0) {
    throw new Error(readLastError());
  }
  if (outLen === 0) {
    return [];
  }
  const outPtr = toPtr(st.wasmExports.vm_metal_compile_out_ptr());
  const jsonBytes = new Uint8Array(outLen);
  jsonBytes.set(new Uint8Array(st.wasmMemory.buffer, outPtr, outLen));
  return JSON.parse(textDecoder.decode(jsonBytes));
}

export function compileLibraryShaderViaWasm(
  libHandle,
  fnName,
  stage,
  constants,
  matrixTier = WEBGPU_MATRIX_TIER.BASELINE,
  varyingLocations = null,
) {
  const nameBytes = textEncoder.encode(fnName);
  const constBytes = encodeFunctionConstants(constants);
  const varyingBytes = encodeVaryingLocations(varyingLocations);
  let namePtr = 0;
  let constPtr = 0;
  let varyingPtr = 0;
  try {
    namePtr = copyIntoWasm(nameBytes);
    if (constBytes.byteLength > 0) {
      constPtr = copyIntoWasm(constBytes);
    }
    if (varyingBytes.byteLength > 0) {
      varyingPtr = copyIntoWasm(varyingBytes);
    }
    const useVaryings =
      varyingBytes.byteLength > 0 &&
      Boolean(st.wasmExports.vm_metal_compile_library_shader_with_varyings);
    const outLen = useVaryings
      ? st.wasmExports.vm_metal_compile_library_shader_with_varyings(
          BigInt(libHandle),
          namePtr,
          nameBytes.byteLength,
          stage >>> 0,
          constPtr,
          constBytes.byteLength,
          varyingPtr,
          varyingBytes.byteLength,
          matrixTier >>> 0,
        )
      : st.wasmExports.vm_metal_compile_library_shader(
          BigInt(libHandle),
          namePtr,
          nameBytes.byteLength,
          stage >>> 0,
          constPtr,
          constBytes.byteLength,
          matrixTier >>> 0,
        );
    if (outLen < 0) {
      throw new Error(readLastError());
    }
    const outPtr = toPtr(st.wasmExports.vm_metal_compile_out_ptr());
    const jsonBytes = new Uint8Array(outLen);
    jsonBytes.set(new Uint8Array(st.wasmMemory.buffer, outPtr, outLen));
    return JSON.parse(textDecoder.decode(jsonBytes));
  } finally {
    if (varyingPtr) st.wasmExports.wasm_dealloc(varyingPtr, varyingBytes.byteLength);
    if (constPtr) st.wasmExports.wasm_dealloc(constPtr, constBytes.byteLength);
    if (namePtr) st.wasmExports.wasm_dealloc(namePtr, nameBytes.byteLength);
  }
}

export function buildMetalBridgeOptions() {
  const hasCachedLibraryFfi =
    !st.wasmExports ||
    (Boolean(st.wasmExports?.vm_metal_register_library) &&
      Boolean(st.wasmExports?.vm_metal_compile_library_kernel));
  const hasGetLibraryFfi =
    !st.wasmExports ||
    (Boolean(st.wasmExports?.vm_metal_get_library_len) &&
      Boolean(st.wasmExports?.vm_metal_get_library_ptr));
  const hasShaderFfi = !st.wasmExports || Boolean(st.wasmExports?.vm_metal_compile_library_shader);
  const hasListFnsFfi = !st.wasmExports || Boolean(st.wasmExports?.vm_metal_list_library_functions);
  return {
    forceSwBc: st.forceSwBcByConfig,
    registerLibraryFn: hasCachedLibraryFfi ? registerMetallibViaWasm : null,
    unregisterLibraryFn: hasCachedLibraryFfi ? unregisterMetallibViaWasm : null,
    getLibraryBytesFn: hasGetLibraryFfi ? getMetallibBytesViaWasm : null,
    listLibraryFunctionsFn: hasListFnsFfi ? listLibraryFunctionsViaWasm : null,
    compileLibraryKernelFn: hasCachedLibraryFfi ? compileLibraryKernelViaWasm : null,
    compileLibraryShaderFn: hasShaderFfi ? compileLibraryShaderViaWasm : null,
    onKernelCompiled: (info) => {
      self.postMessage({
        type: "metal-kernel",
        name: info.name,
        entryPoint: info.entryPoint,
        wgSize: info.wgSize,
        dynamicTgBytes: info.dynamicTgBytes,
        compileMs: info.compileMs,
        totalCompiled: info.totalCompiled,
        tier: info.tier,
        tierCode: info.tierCode,
        tierLabel: info.tierLabel,
      });
    },
    onFramePresented: (info) => {
      self.postMessage({
        type: "gpu-frame",
        width: info.width,
        height: info.height,
        scaleMilli: info.scaleMilli || st.pendingCanvasScaleMilli,
        fps: info.fps,
        frameCount: info.frameCount,
        drawCalls: info.drawCalls || 0,
        frameDrawCalls: info.frameDrawCalls || 0,
      });
    },
  };
}

export function attachPendingCanvasToBridge() {
  if (!st.metalBridge) return false;
  if (!st.pendingOffscreenCanvas) {
    try {
      st.metalBridge.attachCanvas(null, st.pendingCanvasScaleMilli);
    } catch {
      // Ignore detach error.
    }
    return false;
  }
  try {
    const ok = st.metalBridge.attachCanvas(st.pendingOffscreenCanvas, st.pendingCanvasScaleMilli);
    if (st.pendingCanvasWidth > 0 && st.pendingCanvasHeight > 0) {
      st.metalBridge.updateDisplayGeometry?.(
        st.pendingCanvasWidth,
        st.pendingCanvasHeight,
        st.pendingCanvasScaleMilli,
      );
    }
    st.metalBridge.setDisplayHidden?.(st.pageHidden);
    return ok;
  } catch {
    // Non-fatal: keep headless compute/offscreen rendering working if swapchain configure fails.
    return false;
  }
}

export function syncMetalDisplayFeature() {
  if (!st.wasmExports || !st.wasmExports.vm_configure_metal_display) return;
  const enabled = Boolean(st.metalBridge && st.metalBridge.hasDisplayCanvas());
  try {
    st.wasmExports.vm_configure_metal_display(enabled ? 1 : 0);
  } catch {
    // Non-fatal if VM has not been configured yet.
  }
}

export function emitGpuSurfaceState(active, width = 0, height = 0, scaleMilli = st.pendingCanvasScaleMilli) {
  self.postMessage({
    type: "gpu-surface-state",
    active: Boolean(active),
    vmGen: st.metalBootGen,
    surfaceGen: st.metalSurfaceGen,
    width: width | 0,
    height: height | 0,
    scaleMilli: scaleMilli | 0,
  });
}

export function pushInputBytesToWasm(bytes) {
  if (
    !bytes ||
    bytes.byteLength < KMTL_INPUT_EVENT_BYTES ||
    !st.wasmExports?.vm_metal_push_input_events ||
    !st.wasmExports?.wasm_alloc ||
    !st.wasmExports?.wasm_dealloc
  ) {
    return 0;
  }
  if (st.stepInFlight || st.pausedForSnapshot) {
    st.pendingGpuInputChunks.push(new Uint8Array(bytes));
    return 0;
  }
  const ptr = copyIntoWasm(bytes);
  try {
    return st.wasmExports.vm_metal_push_input_events(ptr, bytes.byteLength) | 0;
  } finally {
    st.wasmExports.wasm_dealloc(ptr, bytes.byteLength);
  }
}

export function syncMetalInputCapsToWasm() {
  if (!st.metalInputReader || !st.wasmExports?.vm_metal_set_input_caps) return;
  const caps = st.metalInputReader.readCaps();
  try {
    st.wasmExports.vm_metal_set_input_caps(
      caps.tier >>> 0,
      caps.sourceMaxHz >>> 0,
      caps.capFlags >>> 0,
    );
  } catch {
    // Non-fatal if VM is not yet initialized.
  }
}

export function drainMetalInputToWasm() {
  if (!st.metalInputReader || st.activeMetalSurfaces.size === 0 || !st.wasmExports?.vm_metal_push_input_events) {
    return;
  }
  const nBytes = st.metalInputReader.drainInto(
    st.metalInputDrainBuf,
    64,
    st.metalBootGen,
    st.metalSurfaceGen,
  );
  if (nBytes > 0) {
    pushInputBytesToWasm(st.metalInputDrainBuf.subarray(0, nBytes));
  }
}

export function getMetalCapabilitySnapshot() {
  if (!st.metalBridge) {
    return {
      available: false,
      adapterName: null,
      tier: null,
      tierCode: formatWebGpuTierCode(null),
      tierLabel: formatWebGpuTierLabel(null),
      features: [],
      minSubgroupSize: null,
      narrowSubgroup: false,
      compiledKernelCount: 0,
    };
  }
  return st.metalBridge.getCapabilityInfo();
}

export function emitMetalInfo() {
  self.postMessage({
    type: "metal-info",
    ...getMetalCapabilitySnapshot(),
  });
}

export function prewarmWebGpuBridge() {
  if (st.metalBridge && !st.metalBridge.isLost() && Boolean(st.metalBridge.forceSwBc) === st.forceSwBcByConfig) {
    return Promise.resolve(st.metalBridge);
  }
  if (st.metalBridge && Boolean(st.metalBridge.forceSwBc) !== st.forceSwBcByConfig) {
    st.metalBridge.reset();
    st.metalBridge = null;
  }
  if (!st.pendingMetalCreatePromise) {
    st.pendingMetalCreatePromise = WebGpuMetalBridge.create(
      getMetalShmView,
      compileMetallibViaWasm,
      listMetallibKernelsViaWasm,
      buildMetalBridgeOptions(),
    )
      .then((b) => {
        st.metalBridge = b;
        return b;
      })
      .catch(() => {
        st.metalBridge = null;
        return null;
      })
      .finally(() => {
        st.pendingMetalCreatePromise = null;
      });
  }
  return st.pendingMetalCreatePromise;
}

export async function initWebGpuMetal(shmMib = 64) {
  if (!st.wasmExports || !st.wasmExports.vm_configure_metal) {
    st.metalBridge = null;
    emitMetalInfo();
    return null;
  }
  const reqShmMib = Math.max(16, Math.min(256, Math.trunc(Number(shmMib) || 64)));
  if (st.pendingMetalCreatePromise) {
    await st.pendingMetalCreatePromise;
  }
  if (st.metalBridge && !st.metalBridge.isLost()) {
    await st.metalBridge.waitQueue().catch(() => {});
    st.metalBridge.reset();
  } else {
    st.metalBridge = null;
    await prewarmWebGpuBridge();
  }
  if (!st.metalBridge) {
    st.wasmExports.vm_configure_metal(0, 0, 0, reqShmMib, 0n, 0, 0, 0, 0, 0, 0);
    syncMetalDisplayFeature();
    emitMetalInfo();
    return null;
  }
  attachPendingCanvasToBridge();
  const lim = st.metalBridge.getDeviceLimits();
  const nameBytes = textEncoder.encode(lim.name);
  const namePtr = nameBytes.byteLength > 0 ? copyIntoWasm(nameBytes) : 0;
  try {
    const rc = st.wasmExports.vm_configure_metal(
      1,
      namePtr,
      nameBytes.byteLength,
      reqShmMib,
      BigInt(lim.maxBufferBytes),
      lim.maxTgX >>> 0,
      lim.maxTgY >>> 0,
      lim.maxTgZ >>> 0,
      lim.maxTgMem >>> 0,
      lim.minBufAlign >>> 0,
      lim.maxWorkgroups >>> 0,
    );
    if (rc !== 0) {
      st.metalBridge = null;
      st.wasmExports.vm_configure_metal(0, 0, 0, reqShmMib, 0n, 0, 0, 0, 0, 0, 0);
      syncMetalDisplayFeature();
      emitMetalInfo();
      return null;
    }
  } finally {
    if (namePtr) st.wasmExports.wasm_dealloc(namePtr, nameBytes.byteLength);
  }
  syncMetalDisplayFeature();
  emitMetalInfo();
  return lim.name;
}

export function completeMetalReqInWasm(reqId, status, arg0, arg1, extraBytes) {
  let extraPtr = 0;
  const extraLen = extraBytes ? extraBytes.byteLength : 0;
  try {
    if (extraLen > 0) {
      extraPtr = copyIntoWasm(extraBytes);
    }
    const rc = st.wasmExports.vm_metal_complete_req(
      reqId,
      status | 0,
      arg0,
      arg1,
      extraPtr,
      extraLen,
    );
    if (rc !== 0) {
      throw new Error(`vm_metal_complete_req failed: ${readLastError()}`);
    }
  } finally {
    if (extraPtr) {
      st.wasmExports.wasm_dealloc(extraPtr, extraLen);
    }
  }
}

export function assertReqBytes(reqBuf, needed, label) {
  if (needed < 0 || needed > reqBuf.byteLength) {
    throw new RangeError(`truncated host metal request (${label})`);
  }
}

export function readU64List(view, pos) {
  if (pos + 4 > view.byteLength) {
    throw new RangeError("truncated u64 list length");
  }
  const count = view.getUint32(pos, true);
  pos += 4;
  if (pos + count * 8 > view.byteLength) {
    throw new RangeError("truncated u64 list entries");
  }
  const list = [];
  for (let i = 0; i < count; i++) {
    list.push(view.getBigUint64(pos, true));
    pos += 8;
  }
  return { list, nextPos: pos };
}

export async function executeOneHostMetalReq(reqBuf) {
  assertReqBytes(reqBuf, HOST_HDR_LEN, "header");
  const view = new DataView(reqBuf.buffer, reqBuf.byteOffset, reqBuf.byteLength);
  const reqId = view.getBigUint64(0, true);
  const op = view.getUint32(8, true);
  const handle = view.getBigUint64(16, true);

  let status = KMTL_STATUS.OK;
  let arg0 = 0n;
  let arg1 = 0n;
  let extra = null;

  st.metalRpcCount++;
  try {
    if (!st.metalBridge) {
      status = KMTL_STATUS.ERR_UNSUPP;
      extra = textEncoder.encode("WebGPU is unavailable");
    } else {
      switch (op) {
        case HOST_METAL_OP.CREATE_BUFFER: {
          assertReqBytes(reqBuf, REQ_BUF_LEN, "CREATE_BUFFER");
          const shmOffRaw = view.getBigUint64(HOST_HDR_LEN, true);
          const shmOff = shmOffRaw === 0xffffffffffffffffn ? -1 : Number(shmOffRaw);
          const alignedLen = Number(view.getBigUint64(HOST_HDR_LEN + 8, true));
          const bufOptions =
            reqBuf.byteLength >= HOST_HDR_LEN + 32
              ? Number(view.getBigUint64(HOST_HDR_LEN + 24, true) & 0xffffffffn)
              : 0;
          await st.metalBridge.createBuffer(handle, shmOff, alignedLen, bufOptions);
          break;
        }
        case HOST_METAL_OP.DESTROY_BUFFER:
          st.metalBridge.destroyBuffer(handle);
          break;
        case HOST_METAL_OP.CREATE_LIBRARY_DATA: {
          assertReqBytes(reqBuf, REQ_LEN_HDR, "CREATE_LIBRARY_DATA header");
          const dataLen = view.getUint32(HOST_HDR_LEN, true);
          assertReqBytes(reqBuf, REQ_LEN_HDR + dataLen, "CREATE_LIBRARY_DATA payload");
          const data = reqBuf.subarray(REQ_LEN_HDR, REQ_LEN_HDR + dataLen);
          if (dataLen >= 256 * 1024) {
            console.log(`[kido-metal] CREATE_LIBRARY_DATA handle=${handle} bytes=${dataLen}`);
          }
          extra = st.metalBridge.createLibraryData(handle, data);
          break;
        }
        case HOST_METAL_OP.CREATE_LIBRARY_SOURCE: {
          assertReqBytes(reqBuf, REQ_LEN_HDR, "CREATE_LIBRARY_SOURCE header");
          const srcLen = view.getUint32(HOST_HDR_LEN, true);
          assertReqBytes(reqBuf, REQ_LEN_HDR + srcLen, "CREATE_LIBRARY_SOURCE payload");
          const srcBytes = reqBuf.subarray(REQ_LEN_HDR, REQ_LEN_HDR + srcLen);
          extra = st.metalBridge.createLibrarySource(handle, srcBytes);
          break;
        }
        case HOST_METAL_OP.DESTROY_LIBRARY:
          st.metalBridge.destroyLibrary(handle);
          break;
        case HOST_METAL_OP.CREATE_FUNCTION: {
          assertReqBytes(reqBuf, REQ_FN_LEN, "CREATE_FUNCTION header");
          const libHandle = view.getBigUint64(HOST_HDR_LEN, true);
          const nameLen = view.getUint32(HOST_HDR_LEN + 8, true);
          const numConsts = view.getUint32(HOST_HDR_LEN + 12, true);
          if (numConsts > 256) {
            throw new RangeError("too many function constants");
          }
          let pos = REQ_FN_LEN;
          assertReqBytes(reqBuf, pos + nameLen, "CREATE_FUNCTION name");
          const name = textDecoder.decode(reqBuf.subarray(pos, pos + nameLen));
          pos += nameLen;
          const constants = [];
          for (let i = 0; i < numConsts; i++) {
            assertReqBytes(reqBuf, pos + REQ_FN_CONST_LEN, "CREATE_FUNCTION constant header");
            const index = view.getUint32(pos, true);
            const dataType = view.getUint32(pos + 4, true);
            const valLen = view.getUint32(pos + 8, true);
            pos += REQ_FN_CONST_LEN;
            assertReqBytes(reqBuf, pos + valLen, "CREATE_FUNCTION constant value");
            constants.push({
              index,
              dataType,
              bytes: reqBuf.slice(pos, pos + valLen),
            });
            pos += valLen;
          }
          const fnType = st.metalBridge.createFunction(handle, libHandle, name, constants);
          arg0 = BigInt((fnType || MTL_FUNCTION_TYPE.KERNEL) >>> 0);
          break;
        }
        case HOST_METAL_OP.DESTROY_FUNCTION:
          st.metalBridge.destroyFunction(handle);
          break;
        case HOST_METAL_OP.CREATE_COMPUTE_PIPELINE: {
          assertReqBytes(reqBuf, REQ_PSO_LEN, "CREATE_COMPUTE_PIPELINE");
          const fnHandle = view.getBigUint64(HOST_HDR_LEN, true);
          const reqMaxTg = view.getUint32(HOST_HDR_LEN + 8, true);
          const info = st.metalBridge.createComputePipeline(handle, fnHandle, reqMaxTg);
          arg0 = BigInt(info.maxTotalThreads >>> 0) | (BigInt(info.execWidth >>> 0) << 32n);
          break;
        }
        case HOST_METAL_OP.DESTROY_PIPELINE:
          st.metalBridge.destroyPipeline(handle);
          break;
        case HOST_METAL_OP.COMMIT: {
          assertReqBytes(reqBuf, REQ_COMMIT_LEN, "COMMIT header");
          const streamLen = view.getUint32(HOST_HDR_LEN + 8, true);
          assertReqBytes(reqBuf, REQ_COMMIT_LEN + streamLen, "COMMIT stream");
          const rawStream = reqBuf.subarray(REQ_COMMIT_LEN, REQ_COMMIT_LEN + streamLen);
          const cmds = decodeKmtlCmdStream(rawStream);
          const timing = await st.metalBridge.commit(cmds);
          arg0 = timing.startNs;
          arg1 = timing.endNs;
          break;
        }
        case HOST_METAL_OP.WAIT_QUEUE: {
          const timing = await st.metalBridge.waitQueue();
          arg0 = timing.startNs;
          arg1 = timing.endNs;
          break;
        }
        case HOST_METAL_OP.CLIENT_CLOSE: {
          let pos = HOST_HDR_LEN;
          const ps = readU64List(view, pos);
          pos = ps.nextPos;
          const fs = readU64List(view, pos);
          pos = fs.nextPos;
          const ls = readU64List(view, pos);
          pos = ls.nextPos;
          const bs = readU64List(view, pos);
          pos = bs.nextPos;
          let rps = [];
          let dss = [];
          let samps = [];
          let texs = [];
          let surfs = [];
          if (pos < view.byteLength) {
            const rpRes = readU64List(view, pos);
            pos = rpRes.nextPos;
            rps = rpRes.list;
            const dsRes = readU64List(view, pos);
            pos = dsRes.nextPos;
            dss = dsRes.list;
            const sRes = readU64List(view, pos);
            pos = sRes.nextPos;
            samps = sRes.list;
            const tRes = readU64List(view, pos);
            pos = tRes.nextPos;
            texs = tRes.list;
            if (pos < view.byteLength) {
              const surfRes = readU64List(view, pos);
              surfs = surfRes.list;
            }
          }
          st.metalBridge.closeClient(
            ps.list,
            fs.list,
            ls.list,
            bs.list,
            rps,
            dss,
            samps,
            texs,
            surfs,
          );
          break;
        }
        case HOST_METAL_OP.CREATE_TEXTURE: {
          assertReqBytes(reqBuf, HOST_HDR_LEN + REQ_TEX_DESC_LEN, "CREATE_TEXTURE");
          const info = st.metalBridge.createTexture(
            handle,
            reqBuf.subarray(HOST_HDR_LEN, HOST_HDR_LEN + REQ_TEX_DESC_LEN),
          );
          arg0 = info.allocatedSize;
          arg1 = BigInt(info.mipLevelCount >>> 0) | (BigInt(info.sampleCount >>> 0) << 32n);
          break;
        }
        case HOST_METAL_OP.DESTROY_TEXTURE:
          st.metalBridge.destroyTexture(handle);
          break;
        case HOST_METAL_OP.TEXTURE_REPLACE_REGION: {
          assertReqBytes(reqBuf, REQ_LEN_HDR, "TEXTURE_REPLACE_REGION header");
          const payloadLen = view.getUint32(HOST_HDR_LEN, true);
          assertReqBytes(reqBuf, REQ_LEN_HDR + payloadLen, "TEXTURE_REPLACE_REGION payload");
          st.metalBridge.textureReplaceRegion(
            handle,
            reqBuf.subarray(REQ_LEN_HDR, REQ_LEN_HDR + payloadLen),
          );
          break;
        }
        case HOST_METAL_OP.TEXTURE_GET_BYTES: {
          assertReqBytes(reqBuf, HOST_HDR_LEN + REQ_TEX_READ_LEN, "TEXTURE_GET_BYTES");
          extra = await st.metalBridge.textureGetBytes(
            handle,
            reqBuf.subarray(HOST_HDR_LEN, HOST_HDR_LEN + REQ_TEX_READ_LEN),
          );
          break;
        }
        case HOST_METAL_OP.CREATE_SAMPLER: {
          assertReqBytes(reqBuf, HOST_HDR_LEN + REQ_SAMPLER_LEN, "CREATE_SAMPLER");
          st.metalBridge.createSampler(
            handle,
            reqBuf.subarray(HOST_HDR_LEN, HOST_HDR_LEN + REQ_SAMPLER_LEN),
          );
          break;
        }
        case HOST_METAL_OP.DESTROY_SAMPLER:
          st.metalBridge.destroySampler(handle);
          break;
        case HOST_METAL_OP.CREATE_DEPTH_STENCIL: {
          assertReqBytes(reqBuf, HOST_HDR_LEN + REQ_DS_DESC_LEN, "CREATE_DEPTH_STENCIL");
          st.metalBridge.createDepthStencil(
            handle,
            reqBuf.subarray(HOST_HDR_LEN, HOST_HDR_LEN + REQ_DS_DESC_LEN),
          );
          break;
        }
        case HOST_METAL_OP.DESTROY_DEPTH_STENCIL:
          st.metalBridge.destroyDepthStencil(handle);
          break;
        case HOST_METAL_OP.CREATE_RENDER_PIPELINE: {
          assertReqBytes(reqBuf, REQ_LEN_HDR, "CREATE_RENDER_PIPELINE header");
          const descLen = view.getUint32(HOST_HDR_LEN, true);
          assertReqBytes(reqBuf, REQ_LEN_HDR + descLen, "CREATE_RENDER_PIPELINE payload");
          st.metalBridge.createRenderPipeline(
            handle,
            reqBuf.subarray(REQ_LEN_HDR, REQ_LEN_HDR + descLen),
          );
          break;
        }
        case HOST_METAL_OP.DESTROY_RENDER_PIPELINE:
          st.metalBridge.destroyRenderPipeline(handle);
          break;
        case HOST_METAL_OP.CREATE_SURFACE: {
          assertReqBytes(reqBuf, HOST_HDR_LEN + REQ_SURF_DESC_LEN + 4, "CREATE_SURFACE");
          const surfEnd = HOST_HDR_LEN + REQ_SURF_DESC_LEN;
          const descBytes = reqBuf.subarray(HOST_HDR_LEN, surfEnd);
          const texList = readU64List(view, surfEnd);
          const info = st.metalBridge.createSurface(handle, descBytes, texList.list);
          extra = info.infoBytes;
          arg0 = BigInt(info.width >>> 0) | (BigInt(info.height >>> 0) << 32n);
          arg1 = BigInt(info.scaleMilli >>> 0) | (BigInt(info.stateFlags >>> 0) << 32n);
          st.activeMetalSurfaces.add(handle);
          st.metalSurfaceGen++;
          syncMetalInputCapsToWasm();
          emitGpuSurfaceState(true, info.width, info.height, info.scaleMilli);
          break;
        }
        case HOST_METAL_OP.DESTROY_SURFACE:
          st.metalBridge.destroySurface(handle);
          st.activeMetalSurfaces.delete(handle);
          if (st.activeMetalSurfaces.size === 0) {
            st.metalSurfaceGen++;
            st.wasmExports?.vm_metal_clear_input_queue?.();
            emitGpuSurfaceState(false);
          }
          break;
        case HOST_METAL_OP.CONFIGURE_SURFACE: {
          assertReqBytes(reqBuf, HOST_HDR_LEN + REQ_SURF_DESC_LEN + 4, "CONFIGURE_SURFACE");
          const surfEnd = HOST_HDR_LEN + REQ_SURF_DESC_LEN;
          const descBytes = reqBuf.subarray(HOST_HDR_LEN, surfEnd);
          const newTexList = readU64List(view, surfEnd);
          const info = st.metalBridge.configureSurface(
            handle,
            descBytes,
            newTexList.list.length > 0 ? newTexList.list : null,
          );
          extra = info.infoBytes;
          arg0 = BigInt(info.width >>> 0) | (BigInt(info.height >>> 0) << 32n);
          arg1 = BigInt(info.scaleMilli >>> 0) | (BigInt(info.stateFlags >>> 0) << 32n);
          break;
        }
        case HOST_METAL_OP.ACQUIRE_DRAWABLE: {
          assertReqBytes(reqBuf, HOST_HDR_LEN + REQ_ACQUIRE_LEN, "ACQUIRE_DRAWABLE");
          const drawableId = view.getBigUint64(HOST_HDR_LEN, true);
          const texHandle = view.getBigUint64(HOST_HDR_LEN + 8, true);
          const flags = Number(view.getBigUint64(HOST_HDR_LEN + 16, true) & 0xffffffffn);
          const dinfo = st.metalBridge.acquireDrawable(handle, flags, drawableId, texHandle);
          arg0 = dinfo.drawableId;
          arg1 = BigInt(dinfo.stateFlags >>> 0);
          break;
        }
        case HOST_METAL_OP.PRESENT_DRAWABLE: {
          assertReqBytes(reqBuf, HOST_HDR_LEN + REQ_PRESENT_LEN, "PRESENT_DRAWABLE");
          const reqBytes = reqBuf.subarray(HOST_HDR_LEN, HOST_HDR_LEN + REQ_SURF_DESC_LEN);
          const directTexHandle = view.getBigUint64(HOST_HDR_LEN + REQ_SURF_DESC_LEN, true);
          const res = await st.metalBridge.presentDrawable(handle, reqBytes, directTexHandle);
          arg0 = res.presentedTimeNs;
          arg1 = BigInt(res.stateFlags >>> 0);
          break;
        }
        default:
          status = KMTL_STATUS.ERR_UNSUPP;
          extra = textEncoder.encode(`unsupported host metal op ${op}`);
          break;
      }
    }
  } catch (err) {
    if (typeof err?.kmtlStatus === "number") {
      status = err.kmtlStatus;
    } else {
      status =
        op === HOST_METAL_OP.CREATE_LIBRARY_DATA ||
        op === HOST_METAL_OP.CREATE_LIBRARY_SOURCE ||
        op === HOST_METAL_OP.CREATE_FUNCTION ||
        op === HOST_METAL_OP.CREATE_COMPUTE_PIPELINE ||
        op === HOST_METAL_OP.CREATE_RENDER_PIPELINE
          ? KMTL_STATUS.ERR_COMPILE
          : KMTL_STATUS.ERR_GPU;
    }
    const msg = err instanceof Error ? err.message : String(err);
    st.metalErrorCount++;
    st.lastMetalError = `op=${op} handle=${handle}: ${msg.slice(0, 240)}`;
    if (st.metalErrorCount <= 48) {
      console.warn(`[kido-metal] error #${st.metalErrorCount} ${st.lastMetalError}`);
    }
    extra = textEncoder.encode(msg.slice(0, 4096));
  }

  return { reqId, status, arg0, arg1, extra };
}

export async function syncMetalResetGen() {
  if (!st.wasmExports || !st.wasmExports.vm_metal_reset_gen) return;
  const curResetGen = st.wasmExports.vm_metal_reset_gen();
  if (curResetGen !== st.metalLastResetGen) {
    st.metalLastResetGen = curResetGen;
    if (st.metalBridge?.isLost()) {
      st.metalBridge = null;
      try {
        st.metalBridge = await WebGpuMetalBridge.create(
          getMetalShmView,
          compileMetallibViaWasm,
          listMetallibKernelsViaWasm,
          buildMetalBridgeOptions(),
        );
        attachPendingCanvasToBridge();
        syncMetalDisplayFeature();
        emitMetalInfo();
      } catch {
        st.metalBridge = null;
        syncMetalDisplayFeature();
      }
    } else {
      st.metalBridge?.reset();
    }
  }
}

export async function processPendingMetalRequests(gen) {
  try {
    while (
      st.running &&
      gen === st.metalBootGen &&
      st.wasmExports &&
      st.wasmExports.vm_metal_has_pending_req &&
      st.wasmExports.vm_metal_has_pending_req() !== 0
    ) {
      await syncMetalResetGen();
      st.lastMetalRpcMs = performance.now();
      if (!st.running || gen !== st.metalBootGen || !st.wasmExports) {
        return;
      }
      const len = toPtr(st.wasmExports.vm_metal_take_req());
      if (len === 0) break;
      const ptr = toPtr(st.wasmExports.vm_metal_req_ptr());
      if (!ptr) break;
      const reqBuf = new Uint8Array(len);
      reqBuf.set(new Uint8Array(st.wasmMemory.buffer, ptr, len));

      let reqIdForFallback = 0n;
      if (reqBuf.byteLength >= 8) {
        reqIdForFallback = new DataView(reqBuf.buffer).getBigUint64(0, true);
      }
      try {
        const res = await executeOneHostMetalReq(reqBuf);
        if (!st.running || gen !== st.metalBootGen || !st.wasmExports) {
          return;
        }
        drainMetalInputToWasm();
        if (res.reqId !== 0n) {
          completeMetalReqInWasm(res.reqId, res.status, res.arg0, res.arg1, res.extra);
        }
      } catch (err) {
        if (st.running && gen === st.metalBootGen && st.wasmExports && reqIdForFallback !== 0n) {
          try {
            const msg = textEncoder.encode(
              (err instanceof Error ? err.message : String(err)).slice(0, 256),
            );
            completeMetalReqInWasm(reqIdForFallback, KMTL_STATUS.ERR_GPU, 0n, 0n, msg);
          } catch {
            // Last resort: ignore if Wasm state was already torn down.
          }
        }
      }
    }
  } finally {
    if (gen === st.metalBootGen) {
      st.metalPumping = false;
      notifyMetalIdleWaiters();
      if (st.running && !st.pausedForSnapshot) {
        scheduleNextStep(false);
      }
    }
  }
}

export function notifyMetalIdleWaiters() {
  if (st.metalIdleWaiters.length === 0) return;
  const waiters = st.metalIdleWaiters.splice(0);
  for (const resolve of waiters) {
    resolve();
  }
}
