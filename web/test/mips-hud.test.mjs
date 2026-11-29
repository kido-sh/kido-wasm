import assert from "node:assert/strict";
import test from "node:test";
import {
  VCPU_STATE,
  canUseSharedMemory,
  formatCompactCount,
  formatMipsValue,
  isSharedBuffer,
  parseCpuParam,
  popcount32,
  resolveAutoVcpus,
  resolveCpuSelection,
  toUnsharedBytes,
  vcpuStateToken,
} from "../src/mips-hud.js";

test("resolveAutoVcpus leaves 2 host cores, clamps 1..=16, and falls back to 1 without SAB", () => {
  assert.equal(resolveAutoVcpus(16, true), 14);
  assert.equal(resolveAutoVcpus(24, true), 16);
  assert.equal(resolveAutoVcpus(8, true), 6);
  assert.equal(resolveAutoVcpus(4, true), 2);
  assert.equal(resolveAutoVcpus(2, true), 1);
  assert.equal(resolveAutoVcpus(1, true), 1);
  assert.equal(resolveAutoVcpus(undefined, true), 2);
  assert.equal(resolveAutoVcpus(16, false), 1);
  assert.equal(resolveAutoVcpus(8, false), 1);
});

test("parseCpuParam parses auto/1/2/4/8/16 and handles graceful 1-vCPU SAB fallback", () => {
  const def = parseCpuParam("", 10, true);
  assert.equal(def.selection, "auto");
  assert.equal(def.explicit, false);
  assert.equal(def.effectiveVcpus, 8);
  assert.equal(def.fallbackReason, null);

  const explicit8 = parseCpuParam("?cpus=8", 16, true);
  assert.equal(explicit8.selection, 8);
  assert.equal(explicit8.explicit, true);
  assert.equal(explicit8.requestedVcpus, 8);
  assert.equal(explicit8.effectiveVcpus, 8);
  assert.equal(explicit8.fallbackReason, null);

  const clamped = parseCpuParam("?cpus=32", 16, true);
  assert.equal(clamped.selection, 16);
  assert.equal(clamped.effectiveVcpus, 16);

  const noSab = parseCpuParam("?cpus=16", 16, false);
  assert.equal(noSab.selection, 16);
  assert.equal(noSab.requestedVcpus, 16);
  assert.equal(noSab.effectiveVcpus, 1);
  assert.ok(noSab.fallbackReason && noSab.fallbackReason.includes("1 vCPU"));

  const bogus = parseCpuParam("?cpus=banana", 12, true);
  assert.equal(bogus.selection, "auto");
  assert.equal(bogus.effectiveVcpus, 10);

  const explicit1 = resolveCpuSelection(1, 16, false);
  assert.equal(explicit1.effectiveVcpus, 1);
  assert.equal(explicit1.fallbackReason, null);
});

test("toUnsharedBytes copies SharedArrayBuffer views and stays zero-copy on regular ArrayBuffer", () => {
  const regular = new Uint8Array([1, 2, 3, 4]);
  const same = toUnsharedBytes(regular);
  assert.equal(same, regular);
  assert.equal(isSharedBuffer(same.buffer), false);

  if (typeof SharedArrayBuffer === "function") {
    const sab = new SharedArrayBuffer(8);
    const view = new Uint8Array(sab, 2, 4);
    view.set([10, 20, 30, 40]);
    assert.equal(isSharedBuffer(view.buffer), true);

    const safe = toUnsharedBytes(view);
    assert.notEqual(safe, view);
    assert.equal(isSharedBuffer(safe.buffer), false);
    assert.deepEqual(Array.from(safe), [10, 20, 30, 40]);
  }
});

test("canUseSharedMemory requires crossOriginIsolated and Atomics", () => {
  assert.equal(canUseSharedMemory({ SharedArrayBuffer, Atomics, crossOriginIsolated: true }), true);
  assert.equal(canUseSharedMemory({ SharedArrayBuffer, Atomics, crossOriginIsolated: false }), false);
  assert.equal(canUseSharedMemory({ Atomics, crossOriginIsolated: true }), false);
});

test("formatting and bitmask helpers work accurately", () => {
  assert.equal(formatMipsValue(0), "0.0");
  assert.equal(formatMipsValue(42.34), "42.3");
  assert.equal(formatMipsValue(184.7), "185");
  assert.equal(formatMipsValue(1180.5), "1.18k");

  assert.equal(formatCompactCount(0), "0");
  assert.equal(formatCompactCount(512), "512");
  assert.equal(formatCompactCount(1520), "1.52k");
  assert.equal(formatCompactCount(25400), "25.4k");

  assert.equal(popcount32(0), 0);
  assert.equal(popcount32(0xffff), 16);
  assert.equal(popcount32(0b10101), 3);

  assert.equal(vcpuStateToken(VCPU_STATE.RUNNING), "run");
  assert.equal(vcpuStateToken(VCPU_STATE.WFI), "wfi");
  assert.equal(vcpuStateToken(VCPU_STATE.BOOTING), "boot");
  assert.equal(vcpuStateToken(VCPU_STATE.OFF), "off");
});
