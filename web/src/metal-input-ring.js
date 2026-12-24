/**
 * Native VirtIO-Metal Host->Guest Input Ring (SAB + postMessage fallback).
 *
 * Matches the 32-byte little-endian `kmtl_input_event_t` wire ABI in `kmtl_proto.h`
 * and `crates/virtio-metal/src/proto.rs`.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

export const KMTL_INPUT_EVENT_BYTES = 32;
export const KMTL_INPUT_RING_CAPACITY = 512;
export const KMTL_INPUT_RING_MASK = KMTL_INPUT_RING_CAPACITY - 1;
export const KMTL_INPUT_EDGE_RESERVE = 64;
export const KMTL_INPUT_SAB_HEADER_BYTES = 64;
export const KMTL_INPUT_SAB_TOTAL_BYTES =
  KMTL_INPUT_SAB_HEADER_BYTES + KMTL_INPUT_RING_CAPACITY * KMTL_INPUT_EVENT_BYTES;
export const KMTL_INPUT_SAB_MAGIC = 0x4b494e50; // "KINP"

export const KMTL_INPUT_TIER = Object.freeze({
  RAW_HID: 0,
  OS_SUBFRAME: 1,
  WEB_COALESCED: 2,
  FRAME_SYNC: 3,
});

export const KMTL_IN_EV = Object.freeze({
  NONE: 0,
  KEY_DOWN: 1,
  KEY_UP: 2,
  MODIFIERS: 3,
  PTR_MOVE: 4,
  BTN_DOWN: 5,
  BTN_UP: 6,
  SCROLL: 7,
  MAGNIFY: 8,
  TOUCH_DOWN: 9,
  TOUCH_MOVE: 10,
  TOUCH_UP: 11,
  FOCUS: 12,
});

export const KMTL_INPUT_FLAG = Object.freeze({
  RAW: 1 << 0,
  COALESCED: 1 << 1,
  SYNTHETIC: 1 << 2,
  REPEAT: 1 << 3,
  PRECISE: 1 << 4,
});

export const KMTL_INPUT_MOD = Object.freeze({
  SHIFT: 1 << 16,
  CTRL: 1 << 17,
  ALT: 1 << 18,
  META: 1 << 19,
  CAPS: 1 << 20,
});

export const KMTL_INPUT_CAP = Object.freeze({
  REL_PTR: 1 << 0,
  ABS_PTR: 1 << 1,
  SCROLL: 1 << 2,
  GESTURE: 1 << 3,
  TOUCH: 1 << 4,
});

// Header Int32 indices (16 x 4B = 64 bytes).
const HDR_MAGIC = 0;
const HDR_CAPACITY = 1;
const HDR_WRITE_IDX = 2;
const HDR_READ_IDX = 3;
const HDR_DROPPED = 4;
const HDR_COALESCED = 5;
const HDR_VM_GEN = 6;
const HDR_SURFACE_GEN = 7;
const HDR_CAPS_TIER = 8;
const HDR_CAPS_HZ = 9;
const HDR_CAPS_FLAGS = 10;
const HDR_OVERFLOW_GEN = 11;

const I32_MIN = -2147483648;
const I32_MAX = 2147483647;

/** Convert float coordinate/delta to saturating Q16.16 signed 32-bit integer. */
export function floatToQ16(val) {
  if (!Number.isFinite(val)) return 0;
  const scaled = Math.round(val * 65536);
  if (scaled >= I32_MAX) return I32_MAX;
  if (scaled <= I32_MIN) return I32_MIN;
  return scaled | 0;
}

/** Saturating signed 32-bit integer addition (matches Rust i32::saturating_add). */
export function satAddI32(a, b) {
  const sum = (a | 0) + (b | 0);
  if (sum >= I32_MAX) return I32_MAX;
  if (sum <= I32_MIN) return I32_MIN;
  return sum | 0;
}

/** Map browser physical `KeyboardEvent.code` to USB HID Usage Page 0x07 code. */
const DOM_CODE_TO_HID = Object.freeze({
  KeyA: 0x04,
  KeyB: 0x05,
  KeyC: 0x06,
  KeyD: 0x07,
  KeyE: 0x08,
  KeyF: 0x09,
  KeyG: 0x0a,
  KeyH: 0x0b,
  KeyI: 0x0c,
  KeyJ: 0x0d,
  KeyK: 0x0e,
  KeyL: 0x0f,
  KeyM: 0x10,
  KeyN: 0x11,
  KeyO: 0x12,
  KeyP: 0x13,
  KeyQ: 0x14,
  KeyR: 0x15,
  KeyS: 0x16,
  KeyT: 0x17,
  KeyU: 0x18,
  KeyV: 0x19,
  KeyW: 0x1a,
  KeyX: 0x1b,
  KeyY: 0x1c,
  KeyZ: 0x1d,
  Digit1: 0x1e,
  Digit2: 0x1f,
  Digit3: 0x20,
  Digit4: 0x21,
  Digit5: 0x22,
  Digit6: 0x23,
  Digit7: 0x24,
  Digit8: 0x25,
  Digit9: 0x26,
  Digit0: 0x27,
  Enter: 0x28,
  Escape: 0x29,
  Backspace: 0x2a,
  Tab: 0x2b,
  Space: 0x2c,
  Minus: 0x2d,
  Equal: 0x2e,
  BracketLeft: 0x2f,
  BracketRight: 0x30,
  Backslash: 0x31,
  Semicolon: 0x33,
  Quote: 0x34,
  Backquote: 0x35,
  Comma: 0x36,
  Period: 0x37,
  Slash: 0x38,
  CapsLock: 0x39,
  F1: 0x3a,
  F2: 0x3b,
  F3: 0x3c,
  F4: 0x3d,
  F5: 0x3e,
  F6: 0x3f,
  F7: 0x40,
  F8: 0x41,
  F9: 0x42,
  F10: 0x43,
  F11: 0x44,
  F12: 0x45,
  ArrowRight: 0x4f,
  ArrowLeft: 0x50,
  ArrowDown: 0x51,
  ArrowUp: 0x52,
  ControlLeft: 0xe0,
  ShiftLeft: 0xe1,
  AltLeft: 0xe2,
  MetaLeft: 0xe3,
  ControlRight: 0xe4,
  ShiftRight: 0xe5,
  AltRight: 0xe6,
  MetaRight: 0xe7,
});

const MODIFIER_HID_CODES = new Set([0xe0, 0xe1, 0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7]);

export function domCodeToHid(code) {
  return DOM_CODE_TO_HID[code] || 0;
}

export function charToHidCode(ch) {
  if (!ch || typeof ch !== "string") return 0;
  const c = ch.toLowerCase();
  if (c >= "a" && c <= "z") return 0x04 + (c.charCodeAt(0) - 97);
  if (c >= "1" && c <= "9") return 0x1e + (c.charCodeAt(0) - 49);
  if (c === "0") return 0x27;
  if (c === " ") return 0x2c;
  if (c === "-") return 0x2d;
  if (c === "=" || c === "+") return 0x2e;
  if (c === "\r" || c === "\n") return 0x28;
  if (c === "\x1b") return 0x29;
  return 0;
}

export function eventModifierFlags(ev) {
  let flags = 0;
  if (ev?.shiftKey) flags |= KMTL_INPUT_MOD.SHIFT;
  if (ev?.ctrlKey) flags |= KMTL_INPUT_MOD.CTRL;
  if (ev?.altKey) flags |= KMTL_INPUT_MOD.ALT;
  if (ev?.metaKey) flags |= KMTL_INPUT_MOD.META;
  if (typeof ev?.getModifierState === "function" && ev.getModifierState("CapsLock")) {
    flags |= KMTL_INPUT_MOD.CAPS;
  }
  return flags >>> 0;
}

export function nowMonotonicNs() {
  const ms = typeof performance !== "undefined" ? performance.now() : Date.now();
  return BigInt(Math.max(0, Math.round(ms * 1_000_000)));
}

export function encodeInputEventInto(dv, byteOffset, ev) {
  dv.setBigUint64(byteOffset, BigInt(ev.timestampNs ?? 0n), true);
  dv.setUint16(byteOffset + 8, (ev.type ?? 0) & 0xffff, true);
  dv.setUint16(byteOffset + 10, (ev.code ?? 0) & 0xffff, true);
  dv.setUint32(byteOffset + 12, (ev.flags ?? 0) >>> 0, true);
  dv.setInt32(byteOffset + 16, (ev.xQ16 ?? 0) | 0, true);
  dv.setInt32(byteOffset + 20, (ev.yQ16 ?? 0) | 0, true);
  dv.setInt32(byteOffset + 24, (ev.dxQ16 ?? 0) | 0, true);
  dv.setInt32(byteOffset + 28, (ev.dyQ16 ?? 0) | 0, true);
}

export function decodeInputEventFrom(dv, byteOffset) {
  return {
    timestampNs: dv.getBigUint64(byteOffset, true),
    type: dv.getUint16(byteOffset + 8, true),
    code: dv.getUint16(byteOffset + 10, true),
    flags: dv.getUint32(byteOffset + 12, true),
    xQ16: dv.getInt32(byteOffset + 16, true),
    yQ16: dv.getInt32(byteOffset + 20, true),
    dxQ16: dv.getInt32(byteOffset + 24, true),
    dyQ16: dv.getInt32(byteOffset + 28, true),
  };
}

function isMotionType(type) {
  return (
    type === KMTL_IN_EV.PTR_MOVE ||
    type === KMTL_IN_EV.SCROLL ||
    type === KMTL_IN_EV.TOUCH_MOVE
  );
}

/**
 * Create a SharedArrayBuffer-backed input ring when cross-origin isolated, or null.
 */
export function createMetalInputSab() {
  if (typeof SharedArrayBuffer !== "function") return null;
  try {
    const sab = new SharedArrayBuffer(KMTL_INPUT_SAB_TOTAL_BYTES);
    const hdr = new Int32Array(sab, 0, KMTL_INPUT_SAB_HEADER_BYTES / 4);
    Atomics.store(hdr, HDR_MAGIC, KMTL_INPUT_SAB_MAGIC);
    Atomics.store(hdr, HDR_CAPACITY, KMTL_INPUT_RING_CAPACITY);
    Atomics.store(hdr, HDR_WRITE_IDX, 0);
    Atomics.store(hdr, HDR_READ_IDX, 0);
    Atomics.store(hdr, HDR_DROPPED, 0);
    Atomics.store(hdr, HDR_COALESCED, 0);
    Atomics.store(hdr, HDR_VM_GEN, 0);
    Atomics.store(hdr, HDR_SURFACE_GEN, 0);
    Atomics.store(hdr, HDR_CAPS_TIER, KMTL_INPUT_TIER.WEB_COALESCED);
    Atomics.store(hdr, HDR_CAPS_HZ, 0);
    Atomics.store(
      hdr,
      HDR_CAPS_FLAGS,
      KMTL_INPUT_CAP.REL_PTR | KMTL_INPUT_CAP.ABS_PTR | KMTL_INPUT_CAP.SCROLL,
    );
    Atomics.store(hdr, HDR_OVERFLOW_GEN, 0);
    return sab;
  } catch {
    return null;
  }
}

/**
 * Main-thread input producer with adjacent motion coalescing, edge reservation,
 * authoritative pressed-state tracking, and lifecycle generation fencing.
 */
export class MetalInputRingWriter {
  constructor({ sab = null, onFallbackBatch = null } = {}) {
    this.sab = sab;
    this.hdr = sab ? new Int32Array(sab, 0, KMTL_INPUT_SAB_HEADER_BYTES / 4) : null;
    this.ringDv = sab ? new DataView(sab, KMTL_INPUT_SAB_HEADER_BYTES) : null;
    this.onFallbackBatch = onFallbackBatch;
    this.fallbackQueue = [];
    this.vmGen = 0;
    this.surfaceGen = 0;
    this.staged = null; // Adjacent motion/scroll staging slot before atomic publish
    this.pressedKeys = new Set();
    this.pressedButtons = new Set();
  }

  setLifecycle(vmGen, surfaceGen) {
    this.flush();
    this.vmGen = vmGen | 0;
    this.surfaceGen = surfaceGen | 0;
    if (this.hdr) {
      Atomics.store(this.hdr, HDR_VM_GEN, this.vmGen);
      Atomics.store(this.hdr, HDR_SURFACE_GEN, this.surfaceGen);
      // Reset indices cleanly on new surface/vm generation.
      const w = Atomics.load(this.hdr, HDR_WRITE_IDX);
      Atomics.store(this.hdr, HDR_READ_IDX, w);
    }
    this.fallbackQueue.length = 0;
    this.pressedKeys.clear();
    this.pressedButtons.clear();
  }

  setCaps(tier, sourceMaxHz, capFlags) {
    if (this.hdr) {
      Atomics.store(this.hdr, HDR_CAPS_TIER, (tier | 0) & 3);
      Atomics.store(this.hdr, HDR_CAPS_HZ, sourceMaxHz | 0);
      Atomics.store(this.hdr, HDR_CAPS_FLAGS, capFlags | 0);
    }
  }

  _commitEvent(ev) {
    if (this.hdr && this.ringDv) {
      const writeIdx = Atomics.load(this.hdr, HDR_WRITE_IDX) >>> 0;
      const readIdx = Atomics.load(this.hdr, HDR_READ_IDX) >>> 0;
      const used = (writeIdx - readIdx) >>> 0;
      const free = KMTL_INPUT_RING_CAPACITY - used;
      if (isMotionType(ev.type)) {
        if (free <= KMTL_INPUT_EDGE_RESERVE) {
          Atomics.add(this.hdr, HDR_DROPPED, 1);
          return false;
        }
      } else if (free === 0) {
        Atomics.add(this.hdr, HDR_DROPPED, 1);
        Atomics.add(this.hdr, HDR_OVERFLOW_GEN, 1);
        return false;
      }
      const slot = writeIdx & KMTL_INPUT_RING_MASK;
      encodeInputEventInto(this.ringDv, slot * KMTL_INPUT_EVENT_BYTES, ev);
      Atomics.store(this.hdr, HDR_WRITE_IDX, (writeIdx + 1) | 0);
      return true;
    }

    // Non-SAB fallback queue.
    if (isMotionType(ev.type)) {
      if (this.fallbackQueue.length >= KMTL_INPUT_RING_CAPACITY - KMTL_INPUT_EDGE_RESERVE) {
        return false;
      }
    } else if (this.fallbackQueue.length >= KMTL_INPUT_RING_CAPACITY) {
      const mIdx = this.fallbackQueue.findIndex((e) => isMotionType(e.type));
      if (mIdx >= 0) this.fallbackQueue.splice(mIdx, 1);
      else this.fallbackQueue.shift();
    }
    this.fallbackQueue.push(ev);
    return true;
  }

  push(ev) {
    const coalescable = ev.type === KMTL_IN_EV.PTR_MOVE || ev.type === KMTL_IN_EV.SCROLL;
    if (coalescable) {
      if (this.staged) {
        const cmpMask = ~KMTL_INPUT_FLAG.COALESCED;
        if (
          this.staged.type === ev.type &&
          this.staged.code === ev.code &&
          ((this.staged.flags & cmpMask) >>> 0) === ((ev.flags & cmpMask) >>> 0)
        ) {
          this.staged.timestampNs = ev.timestampNs;
          this.staged.flags = (this.staged.flags | KMTL_INPUT_FLAG.COALESCED) >>> 0;
          this.staged.xQ16 = ev.xQ16 | 0;
          this.staged.yQ16 = ev.yQ16 | 0;
          this.staged.dxQ16 = satAddI32(this.staged.dxQ16, ev.dxQ16);
          this.staged.dyQ16 = satAddI32(this.staged.dyQ16, ev.dyQ16);
          if (this.hdr) Atomics.add(this.hdr, HDR_COALESCED, 1);
          return true;
        }
        this._commitEvent(this.staged);
      }
      this.staged = { ...ev };
      return true;
    }

    if (this.staged) {
      this._commitEvent(this.staged);
      this.staged = null;
    }
    return this._commitEvent(ev);
  }

  flush() {
    if (this.staged) {
      this._commitEvent(this.staged);
      this.staged = null;
    }
    if (!this.hdr && this.fallbackQueue.length > 0 && typeof this.onFallbackBatch === "function") {
      const count = this.fallbackQueue.length;
      const buf = new Uint8Array(count * KMTL_INPUT_EVENT_BYTES);
      const dv = new DataView(buf.buffer);
      for (let i = 0; i < count; i++) {
        encodeInputEventInto(dv, i * KMTL_INPUT_EVENT_BYTES, this.fallbackQueue[i]);
      }
      this.fallbackQueue.length = 0;
      this.onFallbackBatch(buf, this.vmGen, this.surfaceGen);
    }
  }

  pushKeyDown(hidCode, flags = 0, timestampNs = nowMonotonicNs()) {
    if (!hidCode) return false;
    const isRepeat = this.pressedKeys.has(hidCode);
    this.pressedKeys.add(hidCode);
    const f = (flags | (isRepeat ? KMTL_INPUT_FLAG.REPEAT : 0)) >>> 0;
    const ok = this.push({
      timestampNs,
      type: KMTL_IN_EV.KEY_DOWN,
      code: hidCode,
      flags: f,
      xQ16: 0,
      yQ16: 0,
      dxQ16: 0,
      dyQ16: 0,
    });
    this.flush();
    return ok;
  }

  pushKeyUp(hidCode, flags = 0, timestampNs = nowMonotonicNs()) {
    if (!hidCode) return false;
    this.pressedKeys.delete(hidCode);
    const ok = this.push({
      timestampNs,
      type: KMTL_IN_EV.KEY_UP,
      code: hidCode,
      flags: flags >>> 0,
      xQ16: 0,
      yQ16: 0,
      dxQ16: 0,
      dyQ16: 0,
    });
    // macOS swallows keyup events for non-modifier keys while Meta (Cmd) is held.
    if (hidCode === 0xe3 || hidCode === 0xe7) {
      for (const held of Array.from(this.pressedKeys)) {
        if (!MODIFIER_HID_CODES.has(held)) {
          this.pressedKeys.delete(held);
          this.push({
            timestampNs,
            type: KMTL_IN_EV.KEY_UP,
            code: held,
            flags: (flags | KMTL_INPUT_FLAG.SYNTHETIC) >>> 0,
            xQ16: 0,
            yQ16: 0,
            dxQ16: 0,
            dyQ16: 0,
          });
        }
      }
    }
    this.flush();
    return ok;
  }

  pushSyntheticKeyTap(hidCode, flags = 0) {
    if (!hidCode) return false;
    const ts = nowMonotonicNs();
    const f = (flags | KMTL_INPUT_FLAG.SYNTHETIC) >>> 0;
    this.push({
      timestampNs: ts,
      type: KMTL_IN_EV.KEY_DOWN,
      code: hidCode,
      flags: f,
      xQ16: 0,
      yQ16: 0,
      dxQ16: 0,
      dyQ16: 0,
    });
    this.push({
      timestampNs: ts + 1000n,
      type: KMTL_IN_EV.KEY_UP,
      code: hidCode,
      flags: f,
      xQ16: 0,
      yQ16: 0,
      dxQ16: 0,
      dyQ16: 0,
    });
    this.flush();
    return true;
  }

  pushButtonDown(buttonCode, x, y, flags = 0, timestampNs = nowMonotonicNs()) {
    this.pressedButtons.add(buttonCode);
    const ok = this.push({
      timestampNs,
      type: KMTL_IN_EV.BTN_DOWN,
      code: buttonCode & 0xffff,
      flags: flags >>> 0,
      xQ16: floatToQ16(x),
      yQ16: floatToQ16(y),
      dxQ16: 0,
      dyQ16: 0,
    });
    this.flush();
    return ok;
  }

  pushButtonUp(buttonCode, x, y, flags = 0, timestampNs = nowMonotonicNs()) {
    this.pressedButtons.delete(buttonCode);
    const ok = this.push({
      timestampNs,
      type: KMTL_IN_EV.BTN_UP,
      code: buttonCode & 0xffff,
      flags: flags >>> 0,
      xQ16: floatToQ16(x),
      yQ16: floatToQ16(y),
      dxQ16: 0,
      dyQ16: 0,
    });
    this.flush();
    return ok;
  }

  pushPointerMove(x, y, dx, dy, flags = 0, timestampNs = nowMonotonicNs()) {
    return this.push({
      timestampNs,
      type: KMTL_IN_EV.PTR_MOVE,
      code: 0,
      flags: flags >>> 0,
      xQ16: floatToQ16(x),
      yQ16: floatToQ16(y),
      dxQ16: floatToQ16(dx),
      dyQ16: floatToQ16(dy),
    });
  }

  pushScroll(dx, dy, x, y, flags = 0, timestampNs = nowMonotonicNs()) {
    return this.push({
      timestampNs,
      type: KMTL_IN_EV.SCROLL,
      code: 0,
      flags: flags >>> 0,
      xQ16: floatToQ16(x),
      yQ16: floatToQ16(y),
      dxQ16: floatToQ16(dx),
      dyQ16: floatToQ16(dy),
    });
  }

  releaseAllOnFocusOut(synthetic = true) {
    const ts = nowMonotonicNs();
    const f = synthetic ? KMTL_INPUT_FLAG.SYNTHETIC : 0;
    for (const btn of Array.from(this.pressedButtons)) {
      this.pressedButtons.delete(btn);
      this.push({
        timestampNs: ts,
        type: KMTL_IN_EV.BTN_UP,
        code: btn & 0xffff,
        flags: f,
        xQ16: 0,
        yQ16: 0,
        dxQ16: 0,
        dyQ16: 0,
      });
    }
    for (const key of Array.from(this.pressedKeys)) {
      this.pressedKeys.delete(key);
      this.push({
        timestampNs: ts,
        type: KMTL_IN_EV.KEY_UP,
        code: key & 0xffff,
        flags: f,
        xQ16: 0,
        yQ16: 0,
        dxQ16: 0,
        dyQ16: 0,
      });
    }
    this.push({
      timestampNs: ts,
      type: KMTL_IN_EV.FOCUS,
      code: 0,
      flags: f,
      xQ16: 0,
      yQ16: 0,
      dxQ16: 0,
      dyQ16: 0,
    });
    this.flush();
  }
}

/**
 * Worker-side SAB consumer. Single atomic load fast-path when empty.
 */
export class MetalInputRingReader {
  constructor(sab) {
    this.sab = sab;
    this.hdr = new Int32Array(sab, 0, KMTL_INPUT_SAB_HEADER_BYTES / 4);
    this.ringBytes = new Uint8Array(
      sab,
      KMTL_INPUT_SAB_HEADER_BYTES,
      KMTL_INPUT_RING_CAPACITY * KMTL_INPUT_EVENT_BYTES,
    );
    this.lastOverflowGen = Atomics.load(this.hdr, HDR_OVERFLOW_GEN) >>> 0;
  }

  readCaps() {
    return {
      tier: Atomics.load(this.hdr, HDR_CAPS_TIER) >>> 0,
      sourceMaxHz: Atomics.load(this.hdr, HDR_CAPS_HZ) >>> 0,
      capFlags: Atomics.load(this.hdr, HDR_CAPS_FLAGS) >>> 0,
    };
  }

  /**
   * Drain up to `maxEvents` packed 32-byte events into `dstBytes`.
   * Returns number of bytes written (multiple of 32).
   */
  drainInto(dstBytes, maxEvents, expectedVmGen, expectedSurfaceGen) {
    const writeIdx = Atomics.load(this.hdr, HDR_WRITE_IDX) >>> 0;
    const readIdx = Atomics.load(this.hdr, HDR_READ_IDX) >>> 0;
    const overflowGen = Atomics.load(this.hdr, HDR_OVERFLOW_GEN) >>> 0;
    if (writeIdx === readIdx && overflowGen === this.lastOverflowGen) {
      return 0;
    }

    const ringVmGen = Atomics.load(this.hdr, HDR_VM_GEN) | 0;
    const ringSurfGen = Atomics.load(this.hdr, HDR_SURFACE_GEN) | 0;
    if (ringVmGen !== (expectedVmGen | 0) || ringSurfGen !== (expectedSurfaceGen | 0)) {
      // Drop stale events from an older VM or closed surface generation.
      Atomics.store(this.hdr, HDR_READ_IDX, writeIdx | 0);
      this.lastOverflowGen = overflowGen;
      return 0;
    }

    const avail = (writeIdx - readIdx) >>> 0;
    const cap = Math.min(maxEvents, Math.floor(dstBytes.byteLength / KMTL_INPUT_EVENT_BYTES));
    const needResync = overflowGen !== this.lastOverflowGen;
    const take = Math.min(avail, needResync ? Math.max(0, cap - 1) : cap);
    let outOff = 0;

    for (let i = 0; i < take; i++) {
      const slot = (readIdx + i) & KMTL_INPUT_RING_MASK;
      const srcOff = slot * KMTL_INPUT_EVENT_BYTES;
      dstBytes.set(this.ringBytes.subarray(srcOff, srcOff + KMTL_INPUT_EVENT_BYTES), outOff);
      outOff += KMTL_INPUT_EVENT_BYTES;
    }
    if (take > 0) {
      Atomics.store(this.hdr, HDR_READ_IDX, ((readIdx + take) >>> 0) | 0);
    }

    if (needResync && outOff + KMTL_INPUT_EVENT_BYTES <= dstBytes.byteLength) {
      this.lastOverflowGen = overflowGen;
      const dv = new DataView(dstBytes.buffer, dstBytes.byteOffset + outOff, KMTL_INPUT_EVENT_BYTES);
      encodeInputEventInto(dv, 0, {
        timestampNs: nowMonotonicNs(),
        type: KMTL_IN_EV.FOCUS,
        code: 0,
        flags: KMTL_INPUT_FLAG.SYNTHETIC,
        xQ16: 0,
        yQ16: 0,
        dxQ16: 0,
        dyQ16: 0,
      });
      outOff += KMTL_INPUT_EVENT_BYTES;
    }

    return outOff;
  }
}
