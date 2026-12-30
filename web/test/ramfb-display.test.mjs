import assert from "node:assert/strict";
import test from "node:test";

import { RamfbPresenter } from "../src/worker/ramfb-display.js";
import { st } from "../src/worker/state.js";

const DRM_FORMAT_XRGB8888 = 0x34325258;
const DRM_FORMAT_XBGR8888 = 0x34324258;

function createRamfbHarness({
  width = 128,
  height = 32,
  stride = width * 4,
  fourcc = DRM_FORMAT_XRGB8888,
  generation = 1n,
  hostPtr = 256,
}) {
  const memory = new WebAssembly.Memory({ initial: 4 });
  const byteLen = stride * height;
  const infoPtr = 64;
  let cfg = { width, height, stride, fourcc, generation, hostPtr, byteLen };

  const posted = [];
  const presentedFrames = [];

  const ctx2d = {
    createImageData(w, h) {
      return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) };
    },
    putImageData(imageData, dx, dy) {
      assert.equal(dx, 0);
      assert.equal(dy, 0);
      presentedFrames.push(new Uint8ClampedArray(imageData.data));
    },
  };

  const canvas = {
    width: 0,
    height: 0,
    getContext(kind, opts) {
      assert.equal(kind, "2d");
      assert.deepEqual(opts, { alpha: false });
      return ctx2d;
    },
  };

  const prevSelf = globalThis.self;
  const savedSt = {
    uefiMode: st.uefiMode,
    pendingOffscreenCanvas: st.pendingOffscreenCanvas,
    wasmMemory: st.wasmMemory,
    wasmExports: st.wasmExports,
    ramfbInfoPtr: st.ramfbInfoPtr,
    metalBootGen: st.metalBootGen,
    metalSurfaceGen: st.metalSurfaceGen,
  };

  globalThis.self = {
    postMessage(msg) {
      posted.push(msg);
    },
  };

  st.uefiMode = true;
  st.pendingOffscreenCanvas = canvas;
  st.wasmMemory = memory;
  st.ramfbInfoPtr = 0;
  st.metalBootGen = 1;
  st.metalSurfaceGen = 0;
  st.wasmExports = {
    wasm_alloc(size) {
      assert.equal(size, 64);
      return infoPtr;
    },
    vm_ramfb_info(ptr) {
      const dv = new DataView(memory.buffer, ptr, 64);
      dv.setBigUint64(0, 1n, true);
      dv.setBigUint64(8, BigInt(cfg.width), true);
      dv.setBigUint64(16, BigInt(cfg.height), true);
      dv.setBigUint64(24, BigInt(cfg.stride), true);
      dv.setBigUint64(32, BigInt(cfg.fourcc >>> 0), true);
      dv.setBigUint64(40, cfg.generation, true);
      dv.setBigUint64(48, BigInt(cfg.hostPtr), true);
      dv.setBigUint64(56, BigInt(cfg.byteLen), true);
      return 1;
    },
  };

  const setPixelU32 = (x, y, val) => {
    const dv = new DataView(memory.buffer);
    dv.setUint32(cfg.hostPtr + y * cfg.stride + x * 4, val >>> 0, true);
  };

  const setRawByte = (offset, val) => {
    new Uint8Array(memory.buffer)[cfg.hostPtr + offset] = val & 0xff;
  };

  const getPresentedRgba = (frameIdx, x, y) => {
    const frame = presentedFrames[frameIdx];
    const off = (y * cfg.width + x) * 4;
    return [frame[off], frame[off + 1], frame[off + 2], frame[off + 3]];
  };

  const restore = () => {
    if (prevSelf === undefined) {
      delete globalThis.self;
    } else {
      globalThis.self = prevSelf;
    }
    Object.assign(st, savedSt);
  };

  return {
    cfg,
    posted,
    presentedFrames,
    setPixelU32,
    setRawByte,
    getPresentedRgba,
    restore,
  };
}

test("RamfbPresenter detects single-pixel updates at non-sampled coordinates and skips identical frames", () => {
  const h = createRamfbHarness({ width: 128, height: 32, fourcc: DRM_FORMAT_XRGB8888 });
  try {
    const presenter = new RamfbPresenter();

    // Initial frame always presents.
    assert.equal(presenter.poll(100, false), true);
    assert.equal(h.presentedFrames.length, 1);
    assert.equal(presenter.getStats().frameCount, 1);
    assert.equal(presenter.getStats().nonBlack, 0);

    // Identical frame after poll interval is skipped.
    assert.equal(presenter.poll(150, false), false);
    assert.equal(h.presentedFrames.length, 1);
    assert.equal(presenter.getStats().frameCount, 1);

    // Single pixel at (17, 3) falls between sparse 64x8 grid points and must trigger a present.
    h.setPixelU32(17, 3, 0x00112233);
    assert.equal(presenter.poll(200, false), true);
    assert.equal(h.presentedFrames.length, 2);
    assert.equal(presenter.getStats().frameCount, 2);
    assert.equal(presenter.getStats().nonBlack, 1);
    assert.deepEqual(h.getPresentedRgba(1, 17, 3), [0x11, 0x22, 0x33, 0xff]);

    // Repeating the same frame skips again.
    assert.equal(presenter.poll(250, false), false);
    assert.equal(h.presentedFrames.length, 2);

    // Clearing that single pixel back to black (e.g. cursor blink off) must also present.
    h.setPixelU32(17, 3, 0x00000000);
    assert.equal(presenter.poll(300, false), true);
    assert.equal(h.presentedFrames.length, 3);
    assert.equal(presenter.getStats().nonBlack, 0);
    assert.deepEqual(h.getPresentedRgba(2, 17, 3), [0x00, 0x00, 0x00, 0xff]);

    // 1-bit blue-channel change at (63, 7) must not be missed.
    h.setPixelU32(63, 7, 0x00000001);
    assert.equal(presenter.poll(350, false), true);
    assert.equal(h.presentedFrames.length, 4);
    assert.deepEqual(h.getPresentedRgba(3, 63, 7), [0x00, 0x00, 0x01, 0xff]);
  } finally {
    h.restore();
  }
});

test("RamfbPresenter handles non-BGR padded stride, force flag, and generation changes", () => {
  const h = createRamfbHarness({
    width: 80,
    height: 16,
    stride: 80 * 4 + 32,
    fourcc: DRM_FORMAT_XBGR8888,
  });
  try {
    const presenter = new RamfbPresenter();
    assert.equal(presenter.poll(100, false), true);
    assert.equal(h.presentedFrames.length, 1);

    // Mutating off-screen row padding bytes must not trigger a repaint.
    h.setRawByte(80 * 4 + 4, 0xaa);
    assert.equal(presenter.poll(150, false), false);
    assert.equal(h.presentedFrames.length, 1);

    // Single visible pixel change at (19, 5) presents without BGR swap.
    h.setPixelU32(19, 5, 0x00112233);
    assert.equal(presenter.poll(200, false), true);
    assert.equal(h.presentedFrames.length, 2);
    assert.deepEqual(h.getPresentedRgba(1, 19, 5), [0x33, 0x22, 0x11, 0xff]);

    // force=true bypasses both poll interval throttling and dirty skipping.
    assert.equal(presenter.poll(205, true), true);
    assert.equal(h.presentedFrames.length, 3);

    // Generation bump forces a present even with identical pixels.
    h.cfg.generation = 2n;
    assert.equal(presenter.poll(260, false), true);
    assert.equal(h.presentedFrames.length, 4);

    // Reset clears active surface and notifies main thread.
    presenter.reset();
    assert.equal(presenter.getStats().active, false);
    assert.equal(presenter.getStats().frameCount, 0);
    const lastMsg = h.posted[h.posted.length - 1];
    assert.equal(lastMsg.type, "gpu-surface-state");
    assert.equal(lastMsg.active, false);
  } finally {
    h.restore();
  }
});

test("RamfbPresenter unaligned fallback catches single-pixel blue-channel changes and skips clean frames", () => {
  const h = createRamfbHarness({
    width: 72,
    height: 12,
    stride: 72 * 4,
    fourcc: DRM_FORMAT_XRGB8888,
    hostPtr: 257,
  });
  try {
    const presenter = new RamfbPresenter();
    assert.equal(presenter.poll(100, false), true);
    assert.equal(h.presentedFrames.length, 1);

    assert.equal(presenter.poll(150, false), false);
    assert.equal(h.presentedFrames.length, 1);

    // Change only the blue channel of pixel (17, 3) in XRGB8888 (byte 0 in memory).
    h.setRawByte(3 * h.cfg.stride + 17 * 4, 0x7f);
    assert.equal(presenter.poll(200, false), true);
    assert.equal(h.presentedFrames.length, 2);
    assert.deepEqual(h.getPresentedRgba(1, 17, 3), [0x00, 0x00, 0x7f, 0xff]);

    // Clean frame skips again.
    assert.equal(presenter.poll(250, false), false);
    assert.equal(h.presentedFrames.length, 2);
  } finally {
    h.restore();
  }
});

test("RamfbPresenter emits tight dirty-rect blits and adapts poll cadence to active motion and input", () => {
  const h = createRamfbHarness({ width: 128, height: 32, fourcc: DRM_FORMAT_XRGB8888 });
  const dirtyCalls = [];
  const origCanvas = st.pendingOffscreenCanvas;
  const origGetCtx = origCanvas.getContext.bind(origCanvas);
  origCanvas.getContext = (kind, opts) => {
    const ctx = origGetCtx(kind, opts);
    const origPut = ctx.putImageData.bind(ctx);
    ctx.putImageData = (img, dx, dy, dirtyX, dirtyY, dirtyW, dirtyH) => {
      dirtyCalls.push({ dx, dy, dirtyX, dirtyY, dirtyW, dirtyH });
      origPut(img, dx, dy);
    };
    return ctx;
  };
  try {
    const presenter = new RamfbPresenter();
    assert.equal(presenter.poll(100, false), true);
    assert.equal(dirtyCalls.length, 1);
    assert.equal(dirtyCalls[0].dirtyX, undefined);

    // Within 500ms of motion/input, 16ms active cadence allows polling at +20ms.
    h.setPixelU32(10, 4, 0x00aabbcc);
    h.setPixelU32(22, 9, 0x00112233);
    assert.equal(presenter.poll(120, false), true);
    assert.equal(dirtyCalls.length, 2);
    assert.deepEqual(dirtyCalls[1], { dx: 0, dy: 0, dirtyX: 10, dirtyY: 4, dirtyW: 13, dirtyH: 6 });
    assert.equal(presenter.getStats().nonBlack, 2);

    // After >500ms idle without motion or input, poll relaxes to 50ms cadence.
    assert.equal(presenter.poll(700, false), false);
    h.setPixelU32(10, 4, 0x00445566);
    assert.equal(presenter.poll(720, false), false); // throttled by 50ms idle interval
    presenter.noteInput(725);
    assert.equal(presenter.isActiveMotion(725), true);
    assert.equal(presenter.poll(725, false), true); // active input wakes 16ms cadence immediately
    assert.deepEqual(dirtyCalls[2], { dx: 0, dy: 0, dirtyX: 10, dirtyY: 4, dirtyW: 1, dirtyH: 1 });
  } finally {
    h.restore();
  }
});

test("RamfbPresenter repaints full framebuffer after OffscreenCanvas contextrestored event", () => {
  const h = createRamfbHarness({ width: 64, height: 16, fourcc: DRM_FORMAT_XRGB8888 });
  const listeners = new Map();
  const dirtyCalls = [];
  const origCanvas = st.pendingOffscreenCanvas;
  origCanvas.addEventListener = (type, fn) => listeners.set(type, fn);
  origCanvas.removeEventListener = (type, fn) => {
    if (listeners.get(type) === fn) listeners.delete(type);
  };
  const origGetCtx = origCanvas.getContext.bind(origCanvas);
  origCanvas.getContext = (kind, opts) => {
    const ctx = origGetCtx(kind, opts);
    const origPut = ctx.putImageData.bind(ctx);
    ctx.putImageData = (img, dx, dy, dirtyX, dirtyY, dirtyW, dirtyH) => {
      dirtyCalls.push({ dx, dy, dirtyX, dirtyY, dirtyW, dirtyH });
      origPut(img, dx, dy);
    };
    return ctx;
  };
  try {
    const presenter = new RamfbPresenter();
    h.setPixelU32(5, 5, 0x00112233);
    assert.equal(presenter.poll(100, false), true);
    assert.equal(dirtyCalls.length, 1);

    // Static frame skips normally.
    assert.equal(presenter.poll(200, false), false);

    // Simulate context loss & restore: next poll must do a full repaint even with unchanged pixels.
    const onRestore = listeners.get("contextrestored");
    assert.equal(typeof onRestore, "function");
    onRestore();
    assert.equal(presenter.poll(300, false), true);
    assert.equal(dirtyCalls.length, 2);
    assert.equal(dirtyCalls[1].dirtyX, undefined);
    presenter.reset();
    assert.equal(listeners.has("contextrestored"), false);
  } finally {
    h.restore();
  }
});
