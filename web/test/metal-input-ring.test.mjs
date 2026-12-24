import test from "node:test";
import assert from "node:assert/strict";

import {
  KMTL_INPUT_EVENT_BYTES,
  KMTL_INPUT_FLAG,
  KMTL_INPUT_RING_CAPACITY,
  KMTL_IN_EV,
  MetalInputRingReader,
  MetalInputRingWriter,
  charToHidCode,
  createMetalInputSab,
  decodeInputEventFrom,
  domCodeToHid,
  floatToQ16,
  satAddI32,
} from "../src/metal-input-ring.js";

test("SAB ring coalesces adjacent motion, preserves edges, and enforces lifecycle generations", () => {
  const sab = createMetalInputSab();
  assert.ok(sab instanceof SharedArrayBuffer);

  const writer = new MetalInputRingWriter({ sab });
  const reader = new MetalInputRingReader(sab);
  writer.setLifecycle(1, 2);

  // Adjacent PtrMove with same flags coalesces cleanly with saturating Q16.16 delta.
  writer.pushPointerMove(10, 20, 32767, -1.5, KMTL_INPUT_FLAG.RAW, 100n);
  writer.pushPointerMove(15, 25, 32767, -2.5, KMTL_INPUT_FLAG.RAW, 200n);
  // KeyDown flushes staged motion before emitting edge.
  writer.pushKeyDown(domCodeToHid("KeyN"), 0, 300n);
  writer.pushKeyUp(domCodeToHid("KeyN"), 0, 400n);

  const out = new Uint8Array(64 * KMTL_INPUT_EVENT_BYTES);
  const nBytes = reader.drainInto(out, 64, 1, 2);
  assert.equal(nBytes, 3 * KMTL_INPUT_EVENT_BYTES);

  const dv = new DataView(out.buffer);
  const e0 = decodeInputEventFrom(dv, 0);
  assert.equal(e0.type, KMTL_IN_EV.PTR_MOVE);
  assert.equal(e0.timestampNs, 200n);
  assert.equal(e0.xQ16, floatToQ16(15));
  assert.equal(e0.dxQ16, 2147483647);
  assert.equal(e0.dyQ16, floatToQ16(-4));
  assert.notEqual(e0.flags & KMTL_INPUT_FLAG.COALESCED, 0);

  const e1 = decodeInputEventFrom(dv, 32);
  assert.equal(e1.type, KMTL_IN_EV.KEY_DOWN);
  assert.equal(e1.code, 0x11);
  const e2 = decodeInputEventFrom(dv, 64);
  assert.equal(e2.type, KMTL_IN_EV.KEY_UP);
  assert.equal(e2.code, 0x11);

  // Stale generation discards events cleanly.
  writer.pushSyntheticKeyTap(charToHidCode("c"));
  assert.equal(reader.drainInto(out, 64, 1, 3), 0);
});

test("macOS Meta release and focus-out synthesize clean key/button releases", () => {
  const sab = createMetalInputSab();
  const writer = new MetalInputRingWriter({ sab });
  const reader = new MetalInputRingReader(sab);
  writer.setLifecycle(2, 5);

  writer.pushKeyDown(domCodeToHid("MetaLeft"), 0, 10n);
  writer.pushKeyDown(domCodeToHid("KeyR"), 0, 20n);
  writer.pushKeyUp(domCodeToHid("MetaLeft"), 0, 30n);

  const out = new Uint8Array(32 * KMTL_INPUT_EVENT_BYTES);
  const nBytes = reader.drainInto(out, 32, 2, 5);
  assert.equal(nBytes, 4 * KMTL_INPUT_EVENT_BYTES);
  const dv = new DataView(out.buffer);
  const synUp = decodeInputEventFrom(dv, 3 * 32);
  assert.equal(synUp.type, KMTL_IN_EV.KEY_UP);
  assert.equal(synUp.code, domCodeToHid("KeyR"));
  assert.notEqual(synUp.flags & KMTL_INPUT_FLAG.SYNTHETIC, 0);

  // Focus-out releases held buttons & keys and emits synthetic FOCUS=0.
  writer.pushButtonDown(0, 100, 100, 0, 40n);
  writer.pushKeyDown(domCodeToHid("KeyW"), 0, 50n);
  writer.releaseAllOnFocusOut(true);

  const n2 = reader.drainInto(out, 32, 2, 5);
  assert.equal(n2, 5 * KMTL_INPUT_EVENT_BYTES);
  const tail = decodeInputEventFrom(dv, 4 * 32);
  assert.equal(tail.type, KMTL_IN_EV.FOCUS);
  assert.equal(tail.code, 0);
  assert.notEqual(tail.flags & KMTL_INPUT_FLAG.SYNTHETIC, 0);
});

test("motion flood respects 64-slot edge reservation and saturating math never wraps", () => {
  assert.equal(satAddI32(2147483640, 100), 2147483647);
  assert.equal(satAddI32(-2147483640, -100), -2147483648);

  const sab = createMetalInputSab();
  const writer = new MetalInputRingWriter({ sab });
  const reader = new MetalInputRingReader(sab);
  writer.setLifecycle(3, 1);

  for (let i = 0; i < KMTL_INPUT_RING_CAPACITY + 50; i++) {
    // Alternate flags so they do not coalesce, testing ring capacity cap.
    writer.pushPointerMove(i, i, 1, 0, i & 1, BigInt(i));
  }
  writer.pushKeyDown(domCodeToHid("Space"), 0, 9999n);

  const out = new Uint8Array(KMTL_INPUT_RING_CAPACITY * KMTL_INPUT_EVENT_BYTES);
  const nBytes = reader.drainInto(out, KMTL_INPUT_RING_CAPACITY, 3, 1);
  const count = nBytes / KMTL_INPUT_EVENT_BYTES;
  assert.ok(count <= KMTL_INPUT_RING_CAPACITY);
  const dv = new DataView(out.buffer);
  const last = decodeInputEventFrom(dv, (count - 1) * KMTL_INPUT_EVENT_BYTES);
  assert.equal(last.type, KMTL_IN_EV.KEY_DOWN);
  assert.equal(last.code, domCodeToHid("Space"));
});
