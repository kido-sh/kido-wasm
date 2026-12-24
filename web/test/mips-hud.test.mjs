import assert from "node:assert/strict";
import test from "node:test";
import {
  MipsHudController,
  VCPU_STATE,
  canInstantBootCpuSelection,
  canUseSharedMemory,
  formatCompactCount,
  formatMipsValue,
  isSharedBuffer,
  normalizeColdAutoCommand,
  parseCpuParam,
  popcount32,
  resolveAutoVcpus,
  resolveCpuSelection,
  selectBootStrategy,
  toUnsharedBytes,
  vcpuStateToken,
} from "../src/mips-hud.js";

test("resolveAutoVcpus defaults up to 8 host cores and falls back to 1 without SAB", () => {
  assert.equal(resolveAutoVcpus(16, true), 8);
  assert.equal(resolveAutoVcpus(24, true), 8);
  assert.equal(resolveAutoVcpus(8, true), 8);
  assert.equal(resolveAutoVcpus(4, true), 4);
  assert.equal(resolveAutoVcpus(2, true), 2);
  assert.equal(resolveAutoVcpus(1, true), 1);
  assert.equal(resolveAutoVcpus(undefined, true), 4);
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
  assert.equal(bogus.effectiveVcpus, 8);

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

test("selectBootStrategy picks SMP v2 snapshot, 1c snapshot, or exact cold boot cleanly", () => {
  const smp16 = { path: "snapshot-smp.kwsn", cpus: 16 };
  const smp8 = { path: "snapshot-smp.kwsn", cpus: 8 };

  // Auto on SAB-capable multi-core host with smpSnapshot -> instant SMP restore!
  assert.deepEqual(
    selectBootStrategy({
      requestedMode: "instant",
      cpuSelection: "auto",
      requestedVcpus: 16,
      sabAvailable: true,
      smpSnapshot: smp16,
    }),
    {
      effectiveMode: "instant",
      snapshotKind: "smp",
      wantSmpWasm: true,
      configureCpus: 16,
      smpSnapshotCpus: 16,
    },
  );

  // Auto on 8-core host (requestedVcpus=6) with 16c smpSnapshot -> instant 16c SMP restore!
  assert.deepEqual(
    selectBootStrategy({
      requestedMode: "instant",
      cpuSelection: "auto",
      requestedVcpus: 6,
      sabAvailable: true,
      smpSnapshot: smp16,
    }),
    {
      effectiveMode: "instant",
      snapshotKind: "smp",
      wantSmpWasm: true,
      configureCpus: 16,
      smpSnapshotCpus: 16,
    },
  );

  // Explicit 16 matching smpSnapshot(16) -> instant SMP restore!
  assert.deepEqual(
    selectBootStrategy({
      requestedMode: "instant",
      cpuSelection: 16,
      requestedVcpus: 16,
      sabAvailable: true,
      smpSnapshot: smp16,
    }),
    {
      effectiveMode: "instant",
      snapshotKind: "smp",
      wantSmpWasm: true,
      configureCpus: 16,
      smpSnapshotCpus: 16,
    },
  );

  // Explicit 8 not matching smpSnapshot(16) -> cold boot 8 vCPUs!
  assert.deepEqual(
    selectBootStrategy({
      requestedMode: "instant",
      cpuSelection: 8,
      requestedVcpus: 8,
      sabAvailable: true,
      smpSnapshot: smp16,
    }),
    {
      effectiveMode: "cold",
      snapshotKind: null,
      wantSmpWasm: true,
      configureCpus: 8,
      smpSnapshotCpus: 16,
    },
  );

  // Explicit 8 matching smpSnapshot(8) -> instant 8c SMP restore!
  assert.deepEqual(
    selectBootStrategy({
      requestedMode: "instant",
      cpuSelection: 8,
      requestedVcpus: 8,
      sabAvailable: true,
      smpSnapshot: smp8,
    }),
    {
      effectiveMode: "instant",
      snapshotKind: "smp",
      wantSmpWasm: true,
      configureCpus: 8,
      smpSnapshotCpus: 8,
    },
  );

  // Explicit 1 -> instant 1-vCPU fallback snapshot (never SMP).
  assert.deepEqual(
    selectBootStrategy({
      requestedMode: "instant",
      cpuSelection: 1,
      requestedVcpus: 1,
      sabAvailable: true,
      smpSnapshot: smp16,
    }),
    {
      effectiveMode: "instant",
      snapshotKind: "single",
      wantSmpWasm: false,
      configureCpus: 1,
      smpSnapshotCpus: 16,
    },
  );

  // No SharedArrayBuffer (Safari/non-isolated) -> instant 1-vCPU snapshot.
  assert.deepEqual(
    selectBootStrategy({
      requestedMode: "instant",
      cpuSelection: "auto",
      requestedVcpus: 16,
      sabAvailable: false,
      smpSnapshot: smp16,
    }),
    {
      effectiveMode: "instant",
      snapshotKind: "single",
      wantSmpWasm: false,
      configureCpus: 1,
      smpSnapshotCpus: 16,
    },
  );

  // Auto with no smpSnapshot in manifest -> cold boot requested multi-vCPU SMP.
  assert.deepEqual(
    selectBootStrategy({
      requestedMode: "instant",
      cpuSelection: "auto",
      requestedVcpus: 8,
      sabAvailable: true,
      smpSnapshot: null,
    }),
    {
      effectiveMode: "cold",
      snapshotKind: null,
      wantSmpWasm: true,
      configureCpus: 8,
      smpSnapshotCpus: 0,
    },
  );

  // Explicit cold mode always cold boots with requested vCPUs even when smpSnapshot matches.
  assert.deepEqual(
    selectBootStrategy({
      requestedMode: "cold",
      cpuSelection: 16,
      requestedVcpus: 16,
      sabAvailable: true,
      smpSnapshot: smp16,
    }),
    {
      effectiveMode: "cold",
      snapshotKind: null,
      wantSmpWasm: true,
      configureCpus: 16,
      smpSnapshotCpus: 16,
    },
  );

  // canInstantBootCpuSelection matches selectBootStrategy for HUD clicks.
  assert.equal(canInstantBootCpuSelection(resolveCpuSelection("auto", 18, true), 16), true);
  assert.equal(canInstantBootCpuSelection(resolveCpuSelection(16, 18, true), 16), true);
  assert.equal(canInstantBootCpuSelection(resolveCpuSelection(1, 18, true), 16), true);
  assert.equal(canInstantBootCpuSelection(resolveCpuSelection(8, 18, true), 16), false);
  assert.equal(canInstantBootCpuSelection(resolveCpuSelection(4, 18, true), 16), false);
  assert.equal(canInstantBootCpuSelection(resolveCpuSelection(8, 18, true), 8), true);
  assert.equal(canInstantBootCpuSelection(resolveCpuSelection(16, 18, false), 16), true);
  assert.equal(canInstantBootCpuSelection(resolveCpuSelection(2, 18, true), [2, 4, 8, 16]), true);
  assert.equal(canInstantBootCpuSelection(resolveCpuSelection(4, 18, true), [2, 4, 8, 16]), true);
  assert.equal(canInstantBootCpuSelection(resolveCpuSelection(16, 18, true), [2, 4, 8, 16]), true);
  assert.deepEqual(
    selectBootStrategy({
      requestedMode: "instant",
      cpuSelection: 4,
      requestedVcpus: 4,
      sabAvailable: true,
      smpSnapshots: {
        2: { path: "snapshot-2c.kwsn", cpus: 2 },
        4: { path: "snapshot-4c.kwsn", cpus: 4 },
        8: { path: "snapshot-smp.kwsn", cpus: 8 },
        16: { path: "snapshot-16c.kwsn", cpus: 16 },
      },
    }),
    {
      effectiveMode: "instant",
      snapshotKind: "smp",
      wantSmpWasm: true,
      configureCpus: 4,
      smpSnapshotCpus: 4,
    },
  );
});

test("normalizeColdAutoCommand validates and normalizes coldBoot.autoCommand", () => {
  assert.equal(normalizeColdAutoCommand(null), null);
  assert.equal(normalizeColdAutoCommand({}), null);
  assert.equal(normalizeColdAutoCommand({ autoCommand: "   " }), null);
  assert.equal(normalizeColdAutoCommand({ autoCommand: "foo\nbar" }), null);
  assert.equal(normalizeColdAutoCommand({ autoCommand: "foo\rbar" }), null);
  assert.deepEqual(
    normalizeColdAutoCommand({ autoCommand: " /usr/local/bin/emlx-iex " }),
    { command: "/usr/local/bin/emlx-iex", wait: "# " },
  );
  assert.deepEqual(
    normalizeColdAutoCommand({
      autoCommand: "/usr/local/bin/emlx-iex",
      autoCommandWait: "sh-3.2# ",
    }),
    { command: "/usr/local/bin/emlx-iex", wait: "sh-3.2# " },
  );
});

test("MipsHudController skips DOM writes while hidden and diff-skips unchanged idle updates", () => {
  function makeEl() {
    let textWrites = 0;
    let _text = "";
    const classes = new Set();
    return {
      hidden: false,
      title: "",
      dataset: {},
      style: { width: "" },
      attributes: Object.create(null),
      children: [],
      get textWrites() {
        return textWrites;
      },
      get textContent() {
        return _text;
      },
      set textContent(v) {
        textWrites++;
        _text = String(v);
      },
      classList: {
        toggle(name, force) {
          if (force) classes.add(name);
          else classes.delete(name);
        },
        add(name) {
          classes.add(name);
        },
        remove(name) {
          classes.delete(name);
        },
      },
      setAttribute(k, v) {
        this.attributes[k] = String(v);
      },
      addEventListener() {},
      querySelector() {
        return null;
      },
      querySelectorAll() {
        return [];
      },
      replaceChildren() {
        this.children.length = 0;
      },
      appendChild(c) {
        this.children.push(c);
      },
    };
  }

  const elTotal = makeEl();
  const elPeak = makeEl();
  const elOnline = makeEl();
  const elChunks = makeEl();
  const root = makeEl();
  root.querySelector = (sel) => {
    if (sel === "#hud-total-mips") return elTotal;
    if (sel === "#hud-peak-mips") return elPeak;
    if (sel === "#hud-online-label") return elOnline;
    if (sel === "#hud-chunks") return elChunks;
    return null;
  };

  const hud = new MipsHudController({
    root,
    toggleBtn: null,
    collapseBtn: null,
    stageEl: null,
    appEl: null,
  });

  // Hidden HUD must still record peakTotalMips without touching the DOM.
  hud.setVisible(false);
  hud.update({ totalMips: 123.4, numVcpus: 1, onlineMask: 1, fetchedChunks: 5 });
  assert.equal(hud.peakTotalMips, 123.4);
  assert.equal(elTotal.textWrites, 0);

  // Re-opening HUD immediately flushes the latest cached stats once.
  hud.setVisible(true);
  assert.equal(elTotal.textContent, "123");
  const writesAfterShow = elTotal.textWrites;

  // Repeated identical idle updates must NOT rewrite unchanged DOM nodes.
  const idleStats = { totalMips: 0, idle: true, numVcpus: 1, onlineMask: 1, fetchedChunks: 5 };
  hud.update(idleStats);
  const writesAfterFirstIdle = elTotal.textWrites;
  assert.equal(writesAfterFirstIdle, writesAfterShow + 1);
  hud.update(idleStats);
  hud.update(idleStats);
  assert.equal(elTotal.textWrites, writesAfterFirstIdle);
});
