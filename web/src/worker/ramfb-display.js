/* Zero-copy linear UEFI GOP (`etc/ramfb`) framebuffer presenter for OffscreenCanvas. */

import { toPtr } from "../wasm64-abi.js";
import { st } from "./state.js";

const DRM_FORMAT_XRGB8888 = 0x34325258;
const DRM_FORMAT_ARGB8888 = 0x34325241;
const RAMFB_ACTIVE_POLL_INTERVAL_MS = 16; // ~60 Hz during UI motion or input
const RAMFB_IDLE_POLL_INTERVAL_MS = 50; // 20 Hz when framebuffer is static
const RAMFB_ACTIVE_WINDOW_MS = 500;

function readRamfbInfo() {
  if (!st.wasmExports?.vm_ramfb_info || !st.wasmMemory) return null;
  if (!st.ramfbInfoPtr) {
    st.ramfbInfoPtr = toPtr(st.wasmExports.wasm_alloc(64));
  }
  if (!st.ramfbInfoPtr) return null;
  const active = st.wasmExports.vm_ramfb_info(st.ramfbInfoPtr) >>> 0;
  if (active === 0) return null;
  const view = new DataView(st.wasmMemory.buffer, st.ramfbInfoPtr, 64);
  const width = Number(view.getBigUint64(8, true));
  const height = Number(view.getBigUint64(16, true));
  const stride = Number(view.getBigUint64(24, true));
  const fourcc = Number(view.getBigUint64(32, true)) >>> 0;
  const generation = view.getBigUint64(40, true);
  const hostPtr = Number(view.getBigUint64(48, true));
  const byteLen = Number(view.getBigUint64(56, true));
  if (
    width <= 0 ||
    height <= 0 ||
    width > 4096 ||
    height > 4096 ||
    stride < width * 4 ||
    hostPtr <= 0 ||
    byteLen < stride * height
  ) {
    return null;
  }
  return { width, height, stride, fourcc, generation, hostPtr, byteLen };
}

export class RamfbPresenter {
  constructor() {
    this.ctx2d = null;
    this.imageData = null;
    this.dstU32 = null;
    this.prevSrcU32 = null;
    this.prevSrcValid = false;
    this.forceFullRepaint = false;
    this._boundCanvas = null;
    this._onContextRestored = () => {
      this.prevSrcValid = false;
      this.forceFullRepaint = true;
    };
    this.width = 0;
    this.height = 0;
    this.lastGeneration = 0n;
    this.lastPollMs = 0;
    this.lastMotionMs = 0;
    this.lastInputMs = 0;
    this.frameCount = 0;
    this.fpsWindowStart = 0;
    this.fpsWindowFrames = 0;
    this.lastFps = 0;
    this.surfaceActive = false;
    this.lastNonBlack = 0;
    this.lastFourcc = 0;
    this.lastHostPtr = 0;
    this.scanCount = 0;
    this.totalScanMs = 0;
    this.lastScanMs = 0;
    this.lastDirtyRatio = 0;
  }

  noteInput(nowMs = performance.now()) {
    this.lastInputMs = nowMs;
  }

  isActiveMotion(nowMs = performance.now()) {
    return (
      (this.lastMotionMs > 0 && nowMs - this.lastMotionMs < RAMFB_ACTIVE_WINDOW_MS) ||
      (this.lastInputMs > 0 && nowMs - this.lastInputMs < RAMFB_ACTIVE_WINDOW_MS)
    );
  }

  reset() {
    this.imageData = null;
    this.dstU32 = null;
    this.prevSrcU32 = null;
    this.prevSrcValid = false;
    this.forceFullRepaint = false;
    if (this._boundCanvas && typeof this._boundCanvas.removeEventListener === "function") {
      this._boundCanvas.removeEventListener("contextrestored", this._onContextRestored);
    }
    this._boundCanvas = null;
    this.width = 0;
    this.height = 0;
    this.lastGeneration = 0n;
    this.lastPollMs = 0;
    this.lastMotionMs = 0;
    this.lastInputMs = 0;
    this.frameCount = 0;
    this.fpsWindowStart = 0;
    this.fpsWindowFrames = 0;
    this.lastFps = 0;
    this.lastNonBlack = 0;
    this.scanCount = 0;
    this.totalScanMs = 0;
    this.lastScanMs = 0;
    this.lastDirtyRatio = 0;
    if (this.surfaceActive) {
      this.surfaceActive = false;
      self.postMessage({
        type: "gpu-surface-state",
        active: false,
        vmGen: st.metalBootGen,
        surfaceGen: st.metalSurfaceGen,
        width: 0,
        height: 0,
        scaleMilli: 1000,
      });
    }
  }

  getStats() {
    return {
      active: this.surfaceActive,
      width: this.width,
      height: this.height,
      frameCount: this.frameCount,
      fps: this.lastFps,
      generation: Number(this.lastGeneration),
      nonBlack: this.lastNonBlack,
      fourcc: this.lastFourcc,
      hostPtr: this.lastHostPtr,
      lastScanMs: this.lastScanMs,
      avgScanMs: this.scanCount > 0 ? this.totalScanMs / this.scanCount : 0,
      lastDirtyRatio: this.lastDirtyRatio,
    };
  }

  poll(nowMs = performance.now(), force = false) {
    if (!st.uefiMode || !st.pendingOffscreenCanvas || !st.wasmMemory) return false;
    const pollInterval = this.isActiveMotion(nowMs)
      ? RAMFB_ACTIVE_POLL_INTERVAL_MS
      : RAMFB_IDLE_POLL_INTERVAL_MS;
    if (!force && this.lastPollMs > 0 && nowMs - this.lastPollMs < pollInterval) {
      return false;
    }
    this.lastPollMs = nowMs;

    const info = readRamfbInfo();
    if (!info) return false;

    const buf = st.wasmMemory.buffer;
    if (info.hostPtr + info.byteLen > buf.byteLength) return false;

    const canvas = st.pendingOffscreenCanvas;
    if (canvas !== this._boundCanvas) {
      if (this._boundCanvas && typeof this._boundCanvas.removeEventListener === "function") {
        this._boundCanvas.removeEventListener("contextrestored", this._onContextRestored);
      }
      this._boundCanvas = canvas;
      if (typeof canvas.addEventListener === "function") {
        canvas.addEventListener("contextrestored", this._onContextRestored);
      }
    }

    if (!this.ctx2d) {
      this.ctx2d = canvas.getContext("2d", { alpha: false });
      if (!this.ctx2d) return false;
    }

    const scanStartMs = performance.now();
    const forceRepaint = this.forceFullRepaint;
    this.forceFullRepaint = false;
    const resized =
      info.width !== this.width ||
      info.height !== this.height ||
      info.generation !== this.lastGeneration ||
      !this.imageData;
    const formatChanged = info.fourcc !== this.lastFourcc || info.hostPtr !== this.lastHostPtr;

    if (resized) {
      this.width = info.width;
      this.height = info.height;
      this.lastGeneration = info.generation;
      st.pendingOffscreenCanvas.width = info.width;
      st.pendingOffscreenCanvas.height = info.height;
      this.imageData = this.ctx2d.createImageData(info.width, info.height);
      this.dstU32 = new Uint32Array(
        this.imageData.data.buffer,
        this.imageData.data.byteOffset,
        this.imageData.data.byteLength >>> 2,
      );
      this.prevSrcU32 = new Uint32Array(info.width * info.height);
      this.prevSrcValid = false;
    } else if (formatChanged) {
      this.prevSrcValid = false;
    }

    const w = info.width;
    const h = info.height;
    const strideU32 = info.stride >>> 2;
    const srcAligned = (info.hostPtr & 3) === 0 && (info.stride & 3) === 0;
    const isBgr = info.fourcc === DRM_FORMAT_XRGB8888 || info.fourcc === DRM_FORMAT_ARGB8888;

    let dirty = false;
    let minX = w;
    let minY = h;
    let maxX = -1;
    let maxY = -1;
    let nonBlack = this.lastNonBlack;
    let fullBlit = resized || formatChanged || force || this.frameCount === 0;

    if (srcAligned) {
      const srcU32 = new Uint32Array(buf, info.hostPtr, strideU32 * h);
      const dst = this.dstU32;
      const prev = this.prevSrcU32;
      if (!this.prevSrcValid) {
        nonBlack = 0;
        let dstIdx = 0;
        if (isBgr) {
          for (let y = 0; y < h; y++) {
            let sIdx = y * strideU32;
            const sEnd = sIdx + w;
            for (; sIdx < sEnd; sIdx++, dstIdx++) {
              const px = srcU32[sIdx];
              prev[dstIdx] = px;
              if ((px & 0x00ffffff) !== 0) nonBlack++;
              dst[dstIdx] =
                (((px & 0x00ff0000) >>> 16) |
                  (px & 0x0000ff00) |
                  ((px & 0x000000ff) << 16) |
                  0xff000000) >>>
                0;
            }
          }
        } else {
          for (let y = 0; y < h; y++) {
            let sIdx = y * strideU32;
            const sEnd = sIdx + w;
            for (; sIdx < sEnd; sIdx++, dstIdx++) {
              const px = srcU32[sIdx];
              prev[dstIdx] = px;
              if ((px & 0x00ffffff) !== 0) nonBlack++;
              dst[dstIdx] = (px | 0xff000000) >>> 0;
            }
          }
        }
        this.prevSrcValid = true;
        dirty = true;
        fullBlit = true;
      } else {
        // Fast incremental scan: 4x-unrolled comparison skips untouched rows without swizzling.
        const w4 = w & ~3;
        for (let y = 0; y < h; y++) {
          const sRow = y * strideU32;
          const pRow = y * w;
          let x = 0;
          for (; x < w4; x += 4) {
            const s = sRow + x;
            const p = pRow + x;
            if (
              (((srcU32[s] ^ prev[p]) |
                (srcU32[s + 1] ^ prev[p + 1]) |
                (srcU32[s + 2] ^ prev[p + 2]) |
                (srcU32[s + 3] ^ prev[p + 3])) &
                0x00ffffff) !==
              0
            ) {
              break;
            }
          }
          if (x === w4) {
            for (; x < w; x++) {
              if (((srcU32[sRow + x] ^ prev[pRow + x]) & 0x00ffffff) !== 0) break;
            }
          }
          if (x === w) continue;

          // Row y has at least one changed RGB pixel starting at x.
          dirty = true;
          if (y < minY) minY = y;
          maxY = y;
          if (isBgr) {
            for (; x < w; x++) {
              const p = pRow + x;
              const px = srcU32[sRow + x];
              const oldPx = prev[p];
              if (((px ^ oldPx) & 0x00ffffff) === 0) continue;
              prev[p] = px;
              if ((oldPx & 0x00ffffff) !== 0) nonBlack--;
              if ((px & 0x00ffffff) !== 0) nonBlack++;
              dst[p] =
                (((px & 0x00ff0000) >>> 16) |
                  (px & 0x0000ff00) |
                  ((px & 0x000000ff) << 16) |
                  0xff000000) >>>
                0;
              if (x < minX) minX = x;
              if (x > maxX) maxX = x;
            }
          } else {
            for (; x < w; x++) {
              const p = pRow + x;
              const px = srcU32[sRow + x];
              const oldPx = prev[p];
              if (((px ^ oldPx) & 0x00ffffff) === 0) continue;
              prev[p] = px;
              if ((oldPx & 0x00ffffff) !== 0) nonBlack--;
              if ((px & 0x00ffffff) !== 0) nonBlack++;
              dst[p] = (px | 0xff000000) >>> 0;
              if (x < minX) minX = x;
              if (x > maxX) maxX = x;
            }
          }
        }
      }
    } else {
      this.prevSrcValid = false;
      nonBlack = 0;
      const srcU8 = new Uint8Array(buf, info.hostPtr, info.byteLen);
      const dstU8 = this.imageData.data;
      let dOff = 0;
      for (let y = 0; y < h; y++) {
        let sOff = y * info.stride;
        for (let x = 0; x < w; x++) {
          const s0 = srcU8[sOff];
          const s1 = srcU8[sOff + 1];
          const s2 = srcU8[sOff + 2];
          if (s0 | s1 | s2) nonBlack++;
          const r = isBgr ? s2 : s0;
          const g = s1;
          const b = isBgr ? s0 : s2;
          if (
            dstU8[dOff] !== r ||
            dstU8[dOff + 1] !== g ||
            dstU8[dOff + 2] !== b ||
            dstU8[dOff + 3] !== 255
          ) {
            dirty = true;
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
            dstU8[dOff] = r;
            dstU8[dOff + 1] = g;
            dstU8[dOff + 2] = b;
            dstU8[dOff + 3] = 255;
          }
          sOff += 4;
          dOff += 4;
        }
      }
    }

    const scanMs = performance.now() - scanStartMs;
    this.scanCount++;
    this.totalScanMs += scanMs;
    this.lastScanMs = scanMs;
    this.lastNonBlack = nonBlack;
    this.lastFourcc = info.fourcc;
    this.lastHostPtr = info.hostPtr;

    if (!force && !forceRepaint && !resized && this.frameCount > 0 && !dirty) {
      this.lastDirtyRatio = 0;
      return false;
    }

    if (dirty) {
      this.lastMotionMs = nowMs;
    }

    if (fullBlit || forceRepaint || minX > maxX || minY > maxY) {
      this.lastDirtyRatio = 1;
      this.ctx2d.putImageData(this.imageData, 0, 0);
    } else {
      const dirtyW = maxX - minX + 1;
      const dirtyH = maxY - minY + 1;
      this.lastDirtyRatio = (dirtyW * dirtyH) / (w * h);
      this.ctx2d.putImageData(this.imageData, 0, 0, minX, minY, dirtyW, dirtyH);
    }

    if (!this.surfaceActive) {
      this.surfaceActive = true;
      st.metalSurfaceGen++;
      self.postMessage({
        type: "gpu-surface-state",
        active: true,
        vmGen: st.metalBootGen,
        surfaceGen: st.metalSurfaceGen,
        width: w,
        height: h,
        scaleMilli: 1000,
      });
    }

    this.frameCount++;
    if (this.fpsWindowStart === 0) {
      this.fpsWindowStart = nowMs;
      this.fpsWindowFrames = 1;
      this.lastFps = 1;
    } else {
      this.fpsWindowFrames++;
      const dt = nowMs - this.fpsWindowStart;
      if (dt >= 250) {
        this.lastFps = Math.max(1, Math.round((this.fpsWindowFrames * 1000) / dt));
        this.fpsWindowStart = nowMs;
        this.fpsWindowFrames = 0;
      }
    }

    self.postMessage({
      type: "gpu-frame",
      width: w,
      height: h,
      scaleMilli: 1000,
      fps: this.lastFps,
      frameCount: this.frameCount,
      drawCalls: 0,
      frameDrawCalls: 0,
    });
    return true;
  }
}
