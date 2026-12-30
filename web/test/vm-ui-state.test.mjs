#!/usr/bin/env node
import assert from "node:assert/strict";

import {
  CHROME_WEBGPU_FLAG_URL,
  EMLX_DEMO_CHIPS,
  FORK_TOOLTIP_CAP_REACHED,
  FORK_TOOLTIP_DEFAULT,
  METAL_3D_DEMO_CHIP,
  PLAYGROUND_PROFILE,
  buildWebGpuTierPopover,
  canSaveWorkspace,
  canStartFork,
  canStartRestore,
  canStartSnapshot,
  computeToolbarState,
  detectBrowserFamily,
  formatBrowserProcessorName,
  formatOpfsResumeBadge,
  formatOpfsSavedBadge,
  formatSnapshotFilename,
  normalizeFocusedVmId,
  normalizePlaygroundProfile,
  resolveInitialUrlConfig,
  resolveTargetVmId,
  shouldShowMetal3dChip,
} from "../src/vm-ui-state.js";

function makeState(overrides = {}) {
  return {
    vm1Ready: true,
    vm2Ready: false,
    forkOpen: false,
    focusedVmId: 1,
    hasPrimaryBootInfo: true,
    savedSnapshot: null,
    vmOpInFlight: null,
    ...overrides,
  };
}

// 1. Single-VM ready state: clean labels, Fork enabled, Restore disabled until snapshot exists.
const single = computeToolbarState(makeState());
assert.equal(single.targetVmId, 1);
assert.equal(single.snapshot.label, "Snapshot");
assert.equal(single.snapshot.disabled, false);
assert.equal(single.restore.label, "Restore");
assert.equal(single.restore.disabled, true);
assert.equal(single.restore.title, "Take a snapshot first");
assert.equal(single.fork.label, "Fork");
assert.equal(single.fork.disabled, false);
assert.equal(single.fork.title, FORK_TOOLTIP_DEFAULT);
assert.equal(single.panes.primaryActive, true);
assert.equal(single.panes.forkActive, false);
assert.equal(single.panes.primaryShowFocusedBadge, false);
assert.equal(single.panes.forkShowFocusedBadge, false);
assert.equal(canStartFork(makeState()), true);

// 2. Focus normalization falls back to VM 1 when split-screen is closed.
assert.equal(normalizeFocusedVmId(2, false), 1);
assert.equal(normalizeFocusedVmId(2, true), 2);
assert.equal(normalizeFocusedVmId(1, true), 1);
assert.equal(resolveTargetVmId(makeState({ forkOpen: false, focusedVmId: 2 })), 1);
assert.equal(resolveTargetVmId(makeState({ forkOpen: false }), 2), null);
assert.equal(resolveTargetVmId(makeState({ forkOpen: true, focusedVmId: 2 })), 2);

// 3. Split-screen open with VM 2 focused: Fork is disabled with 2-VM cap tooltip, labels target VM 2.
const splitVm2State = makeState({
  forkOpen: true,
  vm2Ready: true,
  focusedVmId: 2,
});
const splitVm2 = computeToolbarState(splitVm2State);
assert.equal(splitVm2.targetVmId, 2);
assert.equal(splitVm2.fork.disabled, true);
assert.equal(splitVm2.fork.title, FORK_TOOLTIP_CAP_REACHED);
assert.equal(canStartFork(splitVm2State), false);
assert.equal(splitVm2.snapshot.label, "Snapshot (VM 2)");
assert.equal(splitVm2.snapshot.disabled, false);
assert.match(splitVm2.snapshot.title, /VM 2/);
assert.equal(splitVm2.restore.label, "Restore (VM 2)");
assert.equal(splitVm2.restore.disabled, true);
assert.equal(splitVm2.panes.primaryActive, false);
assert.equal(splitVm2.panes.forkActive, true);
assert.equal(splitVm2.panes.primaryShowFocusedBadge, false);
assert.equal(splitVm2.panes.forkShowFocusedBadge, true);

// 4. Switching focus back to VM 1 in split-screen updates labels to VM 1 while keeping Fork disabled.
const splitVm1State = makeState({
  forkOpen: true,
  vm2Ready: true,
  focusedVmId: 1,
  savedSnapshot: {
    sourceVmId: 2,
    bytesLen: 34 * 1024 * 1024,
    captureMs: 142,
    filename: "kido-darwin-vm2-20261129-031500.kwsn",
  },
});
const splitVm1 = computeToolbarState(splitVm1State);
assert.equal(splitVm1.targetVmId, 1);
assert.equal(splitVm1.fork.disabled, true);
assert.equal(splitVm1.fork.title, FORK_TOOLTIP_CAP_REACHED);
assert.equal(splitVm1.snapshot.label, "Snapshot (VM 1)");
assert.equal(splitVm1.snapshot.disabled, false);
assert.equal(splitVm1.restore.label, "Restore (VM 1)");
assert.equal(splitVm1.restore.disabled, false);
assert.match(splitVm1.restore.title, /VM 2 checkpoint .* into VM 1/);
assert.equal(splitVm1.panes.primaryShowFocusedBadge, true);
assert.equal(splitVm1.panes.forkShowFocusedBadge, false);
assert.equal(splitVm1.snapPill.text, "VM 2 snap 142 ms (34.0 MB)");
assert.match(splitVm1.download.title, /kido-darwin-vm2-20261129-031500\.kwsn/);
assert.equal(canStartRestore(splitVm1State), true);

// 5. Cross-restore from VM 1 snapshot into VM 2 is allowed and clearly described.
const crossVm2State = makeState({
  forkOpen: true,
  vm2Ready: true,
  focusedVmId: 2,
  savedSnapshot: {
    sourceVmId: 1,
    bytesLen: 32 * 1024 * 1024,
    captureMs: 95,
    filename: "kido-darwin-vm1-20261129-031600.kwsn",
  },
});
const crossVm2 = computeToolbarState(crossVm2State);
assert.equal(crossVm2.restore.disabled, false);
assert.equal(crossVm2.restore.label, "Restore (VM 2)");
assert.match(crossVm2.restore.title, /VM 1 checkpoint .* into VM 2/);
assert.equal(canStartRestore(crossVm2State), true);

// 6. When VM 2 is halted or booting in split-screen, VM 2 actions disable while VM 1 remains usable.
const vm2NotReadyFocused2 = makeState({
  forkOpen: true,
  vm2Ready: false,
  focusedVmId: 2,
  savedSnapshot: crossVm2State.savedSnapshot,
});
assert.equal(canStartSnapshot(vm2NotReadyFocused2), false);
assert.equal(canStartRestore(vm2NotReadyFocused2), false);
assert.equal(computeToolbarState(vm2NotReadyFocused2).snapshot.disabled, true);
assert.equal(computeToolbarState(vm2NotReadyFocused2).restore.disabled, true);
assert.equal(computeToolbarState(vm2NotReadyFocused2).fork.disabled, true);

const vm2NotReadyFocused1 = makeState({
  forkOpen: true,
  vm2Ready: false,
  focusedVmId: 1,
  savedSnapshot: crossVm2State.savedSnapshot,
});
assert.equal(canStartSnapshot(vm2NotReadyFocused1), true);
assert.equal(canStartRestore(vm2NotReadyFocused1), true);
assert.equal(computeToolbarState(vm2NotReadyFocused1).snapshot.disabled, false);
assert.equal(computeToolbarState(vm2NotReadyFocused1).restore.disabled, false);
assert.equal(computeToolbarState(vm2NotReadyFocused1).fork.disabled, true);

// 7. Any operation in flight disables Snapshot, Restore, Fork, and Download across both VMs.
for (const vmOpInFlight of [
  { op: "snapshot", vmId: 2 },
  { op: "restore", vmId: 2 },
  { op: "fork", vmId: 2 },
]) {
  const busyState = makeState({
    forkOpen: true,
    vm2Ready: true,
    focusedVmId: 2,
    savedSnapshot: crossVm2State.savedSnapshot,
    vmOpInFlight,
  });
  const ui = computeToolbarState(busyState);
  assert.equal(ui.snapshot.disabled, true);
  assert.equal(ui.restore.disabled, true);
  assert.equal(ui.fork.disabled, true);
  assert.equal(ui.download.disabled, true);
  assert.equal(canStartSnapshot(busyState), false);
  assert.equal(canStartRestore(busyState), false);
  assert.equal(canStartFork(busyState), false);
}

// 8. Closing VM 2 resets focus to VM 1, re-enables Fork with normal tooltip, and restores clean labels.
const afterClose = computeToolbarState(
  makeState({
    forkOpen: false,
    vm2Ready: false,
    focusedVmId: 2,
    savedSnapshot: splitVm1State.savedSnapshot,
  }),
);
assert.equal(afterClose.targetVmId, 1);
assert.equal(afterClose.fork.disabled, false);
assert.equal(afterClose.fork.title, FORK_TOOLTIP_DEFAULT);
assert.equal(afterClose.snapshot.label, "Snapshot");
assert.equal(afterClose.restore.label, "Restore");
assert.equal(afterClose.restore.disabled, false);
assert.equal(afterClose.panes.primaryShowFocusedBadge, false);
assert.equal(afterClose.panes.forkShowFocusedBadge, false);

// 9. Snapshot filename formatting includes matching VM number and UTC timestamp.
const fixedDate = new Date("2026-11-29T03:15:42Z");
assert.equal(formatSnapshotFilename(1, fixedDate), "kido-darwin-vm1-20261129-031542.kwsn");
assert.equal(formatSnapshotFilename(2, fixedDate), "kido-darwin-vm2-20261129-031542.kwsn");

// 10. Mode switcher URL parsing, EMLX demo chips, and browser-aware WebGPU tier popovers.
assert.deepEqual(resolveInitialUrlConfig(""), {
  profile: PLAYGROUND_PROFILE.MINIMAL,
  bootMode: "instant",
});
assert.deepEqual(resolveInitialUrlConfig("?mode=cold"), {
  profile: PLAYGROUND_PROFILE.MINIMAL,
  bootMode: "cold",
});
assert.deepEqual(resolveInitialUrlConfig("?mode=emlx"), {
  profile: PLAYGROUND_PROFILE.EMLX,
  bootMode: "instant",
});
assert.deepEqual(resolveInitialUrlConfig("?mode=emlx&boot=cold"), {
  profile: PLAYGROUND_PROFILE.EMLX,
  bootMode: "cold",
});
assert.equal(normalizePlaygroundProfile("EMLX"), PLAYGROUND_PROFILE.EMLX);
assert.equal(normalizePlaygroundProfile("other"), PLAYGROUND_PROFILE.MINIMAL);
assert.equal(EMLX_DEMO_CHIPS.length, 4);
assert.deepEqual(
  EMLX_DEMO_CHIPS.map((c) => c.label),
  ["MicroGPT", "Autodiff Training", "Nx GPU Fractal", "Accelerate SVD"],
);

assert.equal(
  detectBrowserFamily(
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/135.0.0.0 Safari/537.36",
  ),
  "chromium",
);
assert.equal(
  detectBrowserFamily(
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Safari/605.1.15",
  ),
  "safari",
);

const popT0 = buildWebGpuTierPopover({ available: true, tier: 0, adapterName: "Kido Virtual GPU" }, "chromium");
assert.equal(popT0.pillText, "WebGPU | Matrix T0");
assert.equal(popT0.copyText, null);
assert.match(popT0.body, /Hardware matrix acceleration active/);

const popT1Chrome = buildWebGpuTierPopover({ available: true, tier: 1, adapterName: "Kido Virtual GPU" }, "chromium");
assert.equal(popT1Chrome.pillText, "WebGPU | Subgroups T1");
assert.equal(popT1Chrome.copyText, CHROME_WEBGPU_FLAG_URL);
assert.match(popT1Chrome.body, /chrome:\/\/flags\/#enable-unsafe-webgpu/);

const popT1Safari = buildWebGpuTierPopover({ available: true, tier: 1, adapterName: "Kido Virtual GPU" }, "safari");
assert.equal(popT1Safari.pillText, "WebGPU | Subgroups T1");
assert.equal(popT1Safari.copyText, null);
assert.match(popT1Safari.body, /Safari WebGPU Subgroups active/);

const popT2Narrow = buildWebGpuTierPopover({ available: true, tier: 2, narrowSubgroup: true, minSubgroupSize: 16 }, "chromium");
assert.equal(popT2Narrow.pillText, "WebGPU | Baseline T2");
assert.equal(popT2Narrow.copyText, null);
assert.match(popT2Narrow.body, /Narrow-subgroup GPU detected/);

const popT2Chrome = buildWebGpuTierPopover({ available: true, tier: 2, narrowSubgroup: false }, "chromium");
assert.equal(popT2Chrome.pillText, "WebGPU | Baseline T2");
assert.equal(popT2Chrome.copyText, CHROME_WEBGPU_FLAG_URL);

const popOff = buildWebGpuTierPopover(null, "chromium");
assert.equal(popOff.pillText, "WebGPU | Unavailable");

// 10b. Metal 3D demo chip gating: Minimal mode + WebGPU + manifest flag (or live GPU frames).
assert.equal(
  shouldShowMetal3dChip({
    profile: PLAYGROUND_PROFILE.MINIMAL,
    gpuAvailable: true,
    hasMetal3dDemo: false,
    hasGpuFrames: false,
  }),
  false,
);
assert.equal(
  shouldShowMetal3dChip({
    profile: PLAYGROUND_PROFILE.MINIMAL,
    gpuAvailable: false,
    hasMetal3dDemo: true,
    hasGpuFrames: false,
  }),
  false,
);
assert.equal(
  shouldShowMetal3dChip({
    profile: PLAYGROUND_PROFILE.EMLX,
    gpuAvailable: true,
    hasMetal3dDemo: true,
    hasGpuFrames: true,
  }),
  false,
);
assert.equal(
  shouldShowMetal3dChip({
    profile: PLAYGROUND_PROFILE.MINIMAL,
    gpuAvailable: true,
    hasMetal3dDemo: true,
    hasGpuFrames: false,
  }),
  true,
);
assert.equal(
  shouldShowMetal3dChip({
    profile: PLAYGROUND_PROFILE.MINIMAL,
    gpuAvailable: true,
    hasMetal3dDemo: false,
    hasGpuFrames: true,
  }),
  true,
);

// 10c. OPFS workspace Save button & badge formatting.
assert.equal(canSaveWorkspace(makeState({ vm1Ready: true, workspaceAvailable: true })), true);
assert.equal(canSaveWorkspace(makeState({ vm1Ready: true, workspaceAvailable: false })), false);
assert.equal(canSaveWorkspace(makeState({ vm1Ready: false, workspaceAvailable: true })), false);
assert.equal(
  canSaveWorkspace(makeState({ vm1Ready: true, vmOpInFlight: { op: "save-workspace", vmId: 1 } })),
  false,
);
const wsSavingUi = computeToolbarState(
  makeState({ vm1Ready: true, vmOpInFlight: { op: "save-workspace", vmId: 1 } }),
);
assert.equal(wsSavingUi.saveWorkspace.disabled, true);
assert.equal(wsSavingUi.saveWorkspace.label, "Saving...");
const wsUnavailUi = computeToolbarState(makeState({ vm1Ready: true, workspaceAvailable: false }));
assert.equal(wsUnavailUi.saveWorkspace.disabled, true);
const wsResumeBadge = formatOpfsResumeBadge(184.6);
assert.equal(wsResumeBadge, "Resumed from local OPFS in 185 ms");
const wsSavedBadge = formatOpfsSavedBadge(25 * 1024 * 1024, 210);
assert.equal(wsSavedBadge, "Saved OPFS (25.0 MB)");

// 10b. Browser-branded SMBIOS Type 4 processor name formatting.
assert.equal(
  formatBrowserProcessorName(
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.8154.113 Safari/537.36",
    true,
  ),
  "Google Chrome 159 (Kido Wasm64)",
);
assert.equal(
  formatBrowserProcessorName(
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/145.0.0.0 Safari/537.36 Edg/145.0.0.0",
    true,
  ),
  "Microsoft Edge 145 (Kido Wasm64)",
);
assert.equal(
  formatBrowserProcessorName(
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36 OPR/120.0.0.0",
    true,
  ),
  "Opera 120 (Kido Wasm64)",
);
assert.equal(
  formatBrowserProcessorName(
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:140.0) Gecko/20100101 Firefox/140.0",
    true,
  ),
  "Mozilla Firefox 140 (Kido Wasm64)",
);
assert.equal(
  formatBrowserProcessorName(
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.2 Safari/605.1.15",
    true,
  ),
  "Safari 26 (Kido Wasm64)",
);
assert.equal(
  formatBrowserProcessorName(
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/146.0.0.0 Safari/537.36",
    false,
  ),
  "Google Chrome 146 (Kido Wasm32)",
);
assert.equal(formatBrowserProcessorName("CustomAgent/1.0", true), "Web Browser (Kido Wasm64)");
assert.equal(formatBrowserProcessorName("", false), "Web Browser (Kido Wasm32)");

// 11. Plain ASCII punctuation check on UI strings (no em-dash, en-dash, or middle dot).
const forbiddenRe = /[\u2013\u2014\u00b7]/;
for (const sample of [
  FORK_TOOLTIP_DEFAULT,
  FORK_TOOLTIP_CAP_REACHED,
  METAL_3D_DEMO_CHIP.label,
  METAL_3D_DEMO_CHIP.cmd,
  METAL_3D_DEMO_CHIP.title,
  single.saveWorkspace.label,
  single.saveWorkspace.title,
  wsUnavailUi.saveWorkspace.title,
  wsResumeBadge,
  wsSavedBadge,
  single.snapshot.title,
  single.restore.title,
  splitVm2.snapshot.label,
  splitVm2.restore.label,
  splitVm1.restore.title,
  splitVm1.download.title,
  splitVm1.snapPill.text,
  ...EMLX_DEMO_CHIPS.flatMap((c) => [c.label, c.cmd, c.title]),
  ...[popT0, popT1Chrome, popT1Safari, popT2Narrow, popT2Chrome, popOff].flatMap((p) => [
    p.pillText,
    p.headline,
    p.body,
    p.adapterText,
  ]),
]) {
  assert.equal(forbiddenRe.test(sample), false, `disallowed punctuation in: ${sample}`);
}

console.log(
  "web/test/vm-ui-state.test.mjs: all focus tracking, 2-VM cap, mode switcher, WebGPU tier popover, and ASCII tests PASSED",
);
