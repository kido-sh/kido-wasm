/**
 * VirtIO-Input absolute tablet coordinate mapping and pressed-state tracker.
 *
 * Keeps DOM pointer/keyboard events synchronized with VirtIO-Input tablet and
 * keyboard devices so CSS borders do not skew hit testing, chorded button presses
 * are forwarded, macOS Cmd+key releases do not strand keys, and pointercancel /
 * lostpointercapture / focus loss never leave guest buttons or keys stuck down.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

export const VIRTIO_ABS_MAX = 32767;

const MODIFIER_LINUX_KEYS = new Set([
  29, // KEY_LEFTCTRL
  42, // KEY_LEFTSHIFT
  54, // KEY_RIGHTSHIFT
  56, // KEY_LEFTALT
  97, // KEY_RIGHTCTRL
  100, // KEY_RIGHTALT
  125, // KEY_LEFTMETA
  126, // KEY_RIGHTMETA
]);

export function domButtonToVirtio(domButton) {
  if (domButton === 0) return 1;
  if (domButton === 2) return 2;
  if (domButton === 1) return 3;
  return 0;
}

function virtioButtonBit(virtioCode) {
  if (virtioCode === 1) return 1;
  if (virtioCode === 2) return 2;
  if (virtioCode === 3) return 4;
  return 0;
}

/**
 * Compute the inner content box of `<canvas>` (excluding CSS borders while
 * preserving any CSS transform scaling) in viewport pixels.
 */
export function getCanvasContentBox(canvasEl) {
  if (!canvasEl || typeof canvasEl.getBoundingClientRect !== "function") {
    return { originX: 0, originY: 0, width: 0, height: 0 };
  }
  const rect = canvasEl.getBoundingClientRect();
  const cLeft = Number(canvasEl.clientLeft) || 0;
  const cTop = Number(canvasEl.clientTop) || 0;
  const offsetW = Number(canvasEl.offsetWidth) || 0;
  const offsetH = Number(canvasEl.offsetHeight) || 0;
  const clientW = Number(canvasEl.clientWidth) || 0;
  const clientH = Number(canvasEl.clientHeight) || 0;

  let originX = rect.left;
  let width = rect.width;
  if (offsetW > 0 && clientW > 0 && rect.width > 0) {
    const scaleX = rect.width / offsetW;
    originX = rect.left + cLeft * scaleX;
    width = clientW * scaleX;
  }

  let originY = rect.top;
  let height = rect.height;
  if (offsetH > 0 && clientH > 0 && rect.height > 0) {
    const scaleY = rect.height / offsetH;
    originY = rect.top + cTop * scaleY;
    height = clientH * scaleY;
  }

  return { originX, originY, width, height };
}

/**
 * Map a pointer event's viewport coordinates `(clientX, clientY)` into VirtIO
 * absolute tablet coordinates `[0..32767]` against the element's inner content
 * box (excluding CSS borders while preserving any CSS transform scaling).
 */
export function computeCanvasAbsTablet(canvasEl, clientX, clientY) {
  const { originX, originY, width, height } = getCanvasContentBox(canvasEl);
  const nx = width > 0 ? Math.max(0, Math.min(1, (clientX - originX) / width)) : 0;
  const ny = height > 0 ? Math.max(0, Math.min(1, (clientY - originY) / height)) : 0;
  return {
    xAbs: Math.round(nx * VIRTIO_ABS_MAX),
    yAbs: Math.round(ny * VIRTIO_ABS_MAX),
  };
}

export class VirtioInputSession {
  constructor(postFn) {
    this.postFn = postFn;
    this.pressedButtons = new Set();
    this.pressedKeys = new Set();
    this.lastXAbs = 0;
    this.lastYAbs = 0;
    this.hasPointerPosition = false;
    this.lockedXAbs = Math.round(VIRTIO_ABS_MAX / 2);
    this.lockedYAbs = Math.round(VIRTIO_ABS_MAX / 2);
  }

  _emit(msg) {
    if (typeof this.postFn === "function") {
      this.postFn(msg);
    }
  }

  _recordPosition(xAbs, yAbs, locked) {
    this.hasPointerPosition = true;
    this.lastXAbs = xAbs;
    this.lastYAbs = yAbs;
    if (!locked) {
      this.lockedXAbs = xAbs;
      this.lockedYAbs = yAbs;
    }
  }

  enterPointerLock() {
    if (!this.hasPointerPosition) {
      const center = Math.round(VIRTIO_ABS_MAX / 2);
      this.lockedXAbs = center;
      this.lockedYAbs = center;
      this.lastXAbs = center;
      this.lastYAbs = center;
      this.hasPointerPosition = true;
    } else {
      this.lockedXAbs = this.lastXAbs;
      this.lockedYAbs = this.lastYAbs;
    }
    return this.getLockedPosition();
  }

  getLockedPosition() {
    return {
      xAbs: Math.max(0, Math.min(VIRTIO_ABS_MAX, Math.round(this.lockedXAbs))),
      yAbs: Math.max(0, Math.min(VIRTIO_ABS_MAX, Math.round(this.lockedYAbs))),
    };
  }

  advancePointerLock(movementX, movementY, contentWidth, contentHeight) {
    const dx = Number(movementX);
    const dy = Number(movementY);
    const width = Number(contentWidth);
    const height = Number(contentHeight);
    if (Number.isFinite(dx) && Number.isFinite(width) && width > 0) {
      this.lockedXAbs = Math.max(
        0,
        Math.min(VIRTIO_ABS_MAX, this.lockedXAbs + (dx / width) * VIRTIO_ABS_MAX),
      );
    }
    if (Number.isFinite(dy) && Number.isFinite(height) && height > 0) {
      this.lockedYAbs = Math.max(
        0,
        Math.min(VIRTIO_ABS_MAX, this.lockedYAbs + (dy / height) * VIRTIO_ABS_MAX),
      );
    }
    this.hasPointerPosition = true;
    return this.getLockedPosition();
  }

  handlePointerDown(xAbs, yAbs, domButton, { locked = false } = {}) {
    this._recordPosition(xAbs, yAbs, locked);
    const buttonCode = domButtonToVirtio(domButton);
    if (buttonCode !== 0) {
      this.pressedButtons.add(buttonCode);
    }
    this._emit({
      type: "virtio-input-pointer",
      xAbs,
      yAbs,
      buttonCode,
      buttonState: 1,
    });
  }

  handlePointerMove(xAbs, yAbs, buttonsMask, domButton = -1, { locked = false } = {}) {
    this._recordPosition(xAbs, yAbs, locked);
    let emittedButtonEdge = false;
    if (typeof buttonsMask === "number") {
      // Browsers report chorded second-button presses/releases as `pointermove`
      // with `button >= 0` and the updated `buttons` bitmask.
      const chordCode = domButtonToVirtio(domButton);
      if (chordCode !== 0) {
        const bit = virtioButtonBit(chordCode);
        if ((buttonsMask & bit) !== 0 && !this.pressedButtons.has(chordCode)) {
          this.pressedButtons.add(chordCode);
          this._emit({
            type: "virtio-input-pointer",
            xAbs,
            yAbs,
            buttonCode: chordCode,
            buttonState: 1,
          });
          emittedButtonEdge = true;
        }
      }
      if (this.pressedButtons.size > 0) {
        for (const code of Array.from(this.pressedButtons)) {
          const bit = virtioButtonBit(code);
          if (bit !== 0 && (buttonsMask & bit) === 0) {
            this.pressedButtons.delete(code);
            this._emit({
              type: "virtio-input-pointer",
              xAbs,
              yAbs,
              buttonCode: code,
              buttonState: 0,
            });
            emittedButtonEdge = true;
          }
        }
      }
    }
    if (!emittedButtonEdge) {
      this._emit({
        type: "virtio-input-pointer",
        xAbs,
        yAbs,
        buttonCode: 0,
        buttonState: 0,
      });
    }
  }

  handlePointerUp(xAbs, yAbs, domButton, { locked = false } = {}) {
    this._recordPosition(xAbs, yAbs, locked);
    const buttonCode = domButtonToVirtio(domButton);
    if (buttonCode !== 0) {
      this.pressedButtons.delete(buttonCode);
      this._emit({
        type: "virtio-input-pointer",
        xAbs,
        yAbs,
        buttonCode,
        buttonState: 0,
      });
      return;
    }
    this.releaseAllButtons(xAbs, yAbs);
  }

  releaseAllButtons(xAbs = this.lastXAbs, yAbs = this.lastYAbs) {
    if (this.pressedButtons.size === 0) return;
    for (const code of Array.from(this.pressedButtons)) {
      this.pressedButtons.delete(code);
      this._emit({
        type: "virtio-input-pointer",
        xAbs,
        yAbs,
        buttonCode: code,
        buttonState: 0,
      });
    }
  }

  handleKeyDown(linuxCode, repeat = false) {
    this.pressedKeys.add(linuxCode);
    this._emit({
      type: "virtio-input-key",
      linuxCode,
      pressed: repeat ? 2 : 1,
    });
  }

  handleKeyUp(linuxCode) {
    this.pressedKeys.delete(linuxCode);
    this._emit({
      type: "virtio-input-key",
      linuxCode,
      pressed: 0,
    });
    // macOS browsers suppress `keyup` for non-modifier keys pressed while Meta/Cmd is held;
    // synthesize clean releases for any stranded non-modifier keys when Meta lifts.
    if (linuxCode === 125 || linuxCode === 126) {
      this.releaseAllKeys((code) => MODIFIER_LINUX_KEYS.has(code));
    }
  }

  releaseAllKeys(keepPredicate = null) {
    if (this.pressedKeys.size === 0) return;
    for (const linuxCode of Array.from(this.pressedKeys)) {
      if (typeof keepPredicate === "function" && keepPredicate(linuxCode)) {
        continue;
      }
      this.pressedKeys.delete(linuxCode);
      this._emit({
        type: "virtio-input-key",
        linuxCode,
        pressed: 0,
      });
    }
  }

  releaseAll() {
    this.releaseAllButtons();
    this.releaseAllKeys();
  }
}
