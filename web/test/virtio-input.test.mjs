import assert from "node:assert/strict";
import test from "node:test";
import {
  VIRTIO_ABS_MAX,
  VirtioInputSession,
  computeCanvasAbsTablet,
  domButtonToVirtio,
  getCanvasContentBox,
} from "../src/virtio-input.js";

test("computeCanvasAbsTablet excludes CSS borders and preserves transform scaling", () => {
  const borderedCanvas = {
    clientLeft: 1,
    clientTop: 1,
    clientWidth: 800,
    clientHeight: 600,
    offsetWidth: 802,
    offsetHeight: 602,
    getBoundingClientRect: () => ({ left: 100, top: 50, width: 802, height: 602 }),
  };

  assert.deepEqual(computeCanvasAbsTablet(borderedCanvas, 101, 51), { xAbs: 0, yAbs: 0 });
  assert.deepEqual(computeCanvasAbsTablet(borderedCanvas, 901, 651), {
    xAbs: VIRTIO_ABS_MAX,
    yAbs: VIRTIO_ABS_MAX,
  });
  assert.deepEqual(computeCanvasAbsTablet(borderedCanvas, 501, 351), {
    xAbs: Math.round(0.5 * VIRTIO_ABS_MAX),
    yAbs: Math.round(0.5 * VIRTIO_ABS_MAX),
  });

  // 2x CSS transform scaling doubles visual border width and content dimensions.
  const scaledCanvas = {
    clientLeft: 2,
    clientTop: 2,
    clientWidth: 800,
    clientHeight: 600,
    offsetWidth: 804,
    offsetHeight: 604,
    getBoundingClientRect: () => ({ left: 10, top: 20, width: 1608, height: 1208 }),
  };
  assert.deepEqual(computeCanvasAbsTablet(scaledCanvas, 14, 24), { xAbs: 0, yAbs: 0 });
  assert.deepEqual(computeCanvasAbsTablet(scaledCanvas, 1614, 1224), {
    xAbs: VIRTIO_ABS_MAX,
    yAbs: VIRTIO_ABS_MAX,
  });
});

test("VirtioInputSession handles chorded buttons, pointercancel button -1, and external release", () => {
  assert.equal(domButtonToVirtio(0), 1);
  assert.equal(domButtonToVirtio(2), 2);
  assert.equal(domButtonToVirtio(1), 3);
  assert.equal(domButtonToVirtio(-1), 0);

  const sent = [];
  const session = new VirtioInputSession((msg) => sent.push(msg));

  session.handlePointerDown(1000, 2000, 0);
  assert.deepEqual(sent[0], {
    type: "virtio-input-pointer",
    xAbs: 1000,
    yAbs: 2000,
    buttonCode: 1,
    buttonState: 1,
  });

  // Chorded right-button press reported via pointermove with button=2, buttons=3.
  sent.length = 0;
  session.handlePointerMove(1010, 2010, 3, 2);
  assert.deepEqual(sent, [
    {
      type: "virtio-input-pointer",
      xAbs: 1010,
      yAbs: 2010,
      buttonCode: 2,
      buttonState: 1,
    },
  ]);

  // W3C pointercancel fires with button === -1; must synthesize releases for all held buttons.
  sent.length = 0;
  session.handlePointerUp(1020, 2030, -1);
  assert.deepEqual(sent, [
    { type: "virtio-input-pointer", xAbs: 1020, yAbs: 2030, buttonCode: 1, buttonState: 0 },
    { type: "virtio-input-pointer", xAbs: 1020, yAbs: 2030, buttonCode: 2, buttonState: 0 },
  ]);
  assert.equal(session.pressedButtons.size, 0);

  // Moving back with buttons === 0 after an off-window release reconciles stuck state.
  session.handlePointerDown(3000, 4000, 2);
  sent.length = 0;
  session.handlePointerMove(3100, 4100, 0, -1);
  assert.deepEqual(sent, [
    {
      type: "virtio-input-pointer",
      xAbs: 3100,
      yAbs: 4100,
      buttonCode: 2,
      buttonState: 0,
    },
  ]);
  assert.equal(session.pressedButtons.size, 0);
});

test("VirtioInputSession releases stranded non-modifier keys when Meta lifts and flushes on blur", () => {
  const sent = [];
  const session = new VirtioInputSession((msg) => sent.push(msg));

  // macOS Cmd+E drops keyup for E while Cmd (125) is held; lifting Shift+Cmd keeps Shift held
  // and releases E cleanly.
  session.handleKeyDown(42, false); // KEY_LEFTSHIFT
  session.handleKeyDown(125, false); // KEY_LEFTMETA
  session.handleKeyDown(18, false); // KEY_E
  sent.length = 0;

  session.handleKeyUp(125);
  assert.deepEqual(sent, [
    { type: "virtio-input-key", linuxCode: 125, pressed: 0 },
    { type: "virtio-input-key", linuxCode: 18, pressed: 0 },
  ]);
  assert.equal(session.pressedKeys.has(42), true);
  assert.equal(session.pressedKeys.has(18), false);

  session.handlePointerDown(500, 600, 0);
  session.handleKeyDown(46, true); // repeat KEY_C
  sent.length = 0;

  session.releaseAll();
  assert.deepEqual(sent, [
    { type: "virtio-input-pointer", xAbs: 500, yAbs: 600, buttonCode: 1, buttonState: 0 },
    { type: "virtio-input-key", linuxCode: 42, pressed: 0 },
    { type: "virtio-input-key", linuxCode: 46, pressed: 0 },
  ]);
  assert.equal(session.pressedButtons.size, 0);
  assert.equal(session.pressedKeys.size, 0);

  // Calling releaseAll again is a no-op.
  sent.length = 0;
  session.releaseAll();
  assert.equal(sent.length, 0);
});

test("VirtioInputSession accumulates Pointer Lock deltas with clamping and sub-pixel precision", () => {
  const sent = [];
  const session = new VirtioInputSession((msg) => sent.push(msg));

  // Entering lock before any prior pointer movement starts centered.
  assert.deepEqual(session.enterPointerLock(), {
    xAbs: Math.round(VIRTIO_ABS_MAX / 2),
    yAbs: Math.round(VIRTIO_ABS_MAX / 2),
  });

  // Content box extraction matches scaled bordered canvas dimensions.
  const box = getCanvasContentBox({
    clientLeft: 1,
    clientTop: 1,
    clientWidth: 1280,
    clientHeight: 720,
    offsetWidth: 1282,
    offsetHeight: 722,
    getBoundingClientRect: () => ({ left: 10, top: 20, width: 1282, height: 722 }),
  });
  assert.deepEqual(box, { originX: 11, originY: 21, width: 1280, height: 720 });

  // Moving by +320px horizontally and -180px vertically moves +25% X, -25% Y.
  const center = Math.round(VIRTIO_ABS_MAX / 2);
  const pos1 = session.advancePointerLock(320, -180, box.width, box.height);
  assert.equal(pos1.xAbs, Math.round(center + 0.25 * VIRTIO_ABS_MAX));
  assert.equal(pos1.yAbs, Math.round(center - 0.25 * VIRTIO_ABS_MAX));
  session.handlePointerMove(pos1.xAbs, pos1.yAbs, 0, -1, { locked: true });

  // Sub-pixel movements accumulate accurately without rounding drift when locked: true.
  const startX = session.lockedXAbs;
  for (let i = 0; i < 10; i++) {
    const p = session.advancePointerLock(0.1, 0, 1280, 720);
    session.handlePointerMove(p.xAbs, p.yAbs, 0, -1, { locked: true });
  }
  const expectedDelta = (1 / 1280) * VIRTIO_ABS_MAX;
  assert.ok(Math.abs(session.lockedXAbs - (startX + expectedDelta)) < 1e-6);

  // Overshooting past edges clamps cleanly to [0, VIRTIO_ABS_MAX].
  assert.deepEqual(session.advancePointerLock(5000, -5000, 1280, 720), {
    xAbs: VIRTIO_ABS_MAX,
    yAbs: 0,
  });
  assert.deepEqual(session.advancePointerLock(-5000, 5000, 1280, 720), {
    xAbs: 0,
    yAbs: VIRTIO_ABS_MAX,
  });

  // Entering lock after an unlocked move preserves the exact unlocked cursor position.
  session.handlePointerMove(12345, 23456, 0, -1);
  assert.deepEqual(session.enterPointerLock(), { xAbs: 12345, yAbs: 23456 });
});
