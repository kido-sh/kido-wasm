import assert from "node:assert/strict";
import test from "node:test";

import {
  COW_PAGE_SIZE_BYTES,
  ForkTreeStore,
  MAX_BRANCH_NAME_LEN,
  ROOT_BRANCH_ID,
  computeForkTreeLayout,
  escapeHtml,
  formatBenchmarkMarkdown,
  formatByteSize,
  formatLatencyMs,
  formatTelemetryStrip,
  sanitizeBranchName,
  sanitizeMarkdownCell,
} from "../src/fork-tree.js";

test("ForkTreeStore creates nested parent/child links with hierarchical auto-naming", () => {
  let clock = 1000;
  const tree = new ForkTreeStore({ nowFn: () => (clock += 10) });

  assert.equal(tree.size(), 1);
  assert.equal(tree.activeBranchId, ROOT_BRANCH_ID);
  assert.equal(tree.getActiveBranch().name, "main");
  assert.equal(tree.getActiveBranch().storageKey, null);

  // Forking from un-snapshotted main assigns the shared storageKey to both main and branch-1.
  const k1 = tree.allocateStorageKey();
  const f1 = tree.forkBranch({
    parentId: ROOT_BRANCH_ID,
    storageKey: k1,
    persisted: "opfs",
    forkMs: 84.2,
    snapshotBytes: 25 * 1024 * 1024,
    opfsBytes: 25 * 1024 * 1024,
    dirtyBlocks: 16,
  });
  assert.equal(f1.branch.name, "branch-1");
  assert.equal(f1.branch.parentId, "main");
  assert.equal(tree.activeBranchId, f1.branch.id);
  assert.equal(tree.getBranch("main").storageKey, k1);
  assert.equal(tree.getSnapshotRefCount(k1), 2);
  // Shared OPFS storage key must be counted once, never double-counted.
  assert.equal(tree.getTotalOpfsBytes(), 25 * 1024 * 1024);

  // Nested fork off branch-1 creates branch-1a.
  const k2 = tree.allocateStorageKey();
  const f1a = tree.forkBranch({
    parentId: f1.branch.id,
    storageKey: k2,
    persisted: "opfs",
    forkMs: 62.5,
    snapshotBytes: 26 * 1024 * 1024,
    opfsBytes: 26 * 1024 * 1024,
    dirtyBlocks: 24,
  });
  assert.equal(f1a.branch.name, "branch-1a");
  assert.equal(f1a.branch.parentId, f1.branch.id);
  assert.equal(tree.getSnapshotRefCount(k1), 2);
  assert.equal(tree.getSnapshotRefCount(k2), 1);

  // Nested fork off branch-1a creates branch-1a-1.
  const k3 = tree.allocateStorageKey();
  const f1a1 = tree.forkBranch({
    parentId: f1a.branch.id,
    storageKey: k3,
    persisted: "opfs",
    forkMs: 51.0,
    snapshotBytes: 27 * 1024 * 1024,
    opfsBytes: 27 * 1024 * 1024,
    dirtyBlocks: 32,
  });
  assert.equal(f1a1.branch.name, "branch-1a-1");

  // Sibling fork off main creates branch-2 without disturbing main's clean snapshot.
  const k4 = tree.allocateStorageKey();
  const f2 = tree.forkBranch({
    parentId: ROOT_BRANCH_ID,
    storageKey: k4,
    persisted: "opfs",
    forkMs: 79.4,
    snapshotBytes: 25 * 1024 * 1024,
    opfsBytes: 25 * 1024 * 1024,
    dirtyBlocks: 16,
  });
  assert.equal(f2.branch.name, "branch-2");
  assert.equal(tree.getBranch("main").storageKey, k1);
  assert.deepEqual(
    tree.getChildren("main").map((n) => n.name),
    ["branch-1", "branch-2"],
  );

  // Duplicate custom name auto-disambiguates cleanly.
  const k5 = tree.allocateStorageKey();
  const dup = tree.forkBranch({
    parentId: ROOT_BRANCH_ID,
    name: "branch-2",
    storageKey: k5,
    persisted: "opfs",
  });
  assert.equal(dup.branch.name, "branch-2-2");

  // Layout produces deterministic pre-order rows, lanes, edges, and active lineage.
  const layout = computeForkTreeLayout(tree);
  assert.equal(layout.totalRows, 6);
  assert.equal(layout.rows[0].name, "main");
  assert.equal(layout.rows[0].lane, 0);
  assert.equal(layout.rows[1].name, "branch-1");
  assert.equal(layout.rows[1].lane, 0);
  assert.equal(layout.rows[2].name, "branch-1a");
  assert.equal(layout.rows[2].lane, 0);
  assert.equal(layout.rows[3].name, "branch-1a-1");
  assert.equal(layout.rows[3].lane, 0);
  assert.equal(layout.rows[4].name, "branch-2");
  assert.equal(layout.rows[4].lane, 1);
  assert.equal(layout.rows[5].name, "branch-2-2");
  assert.equal(layout.rows[5].lane, 2);
  assert.equal(layout.rows[5].isActive, true);
  assert.equal(layout.edges.length, 5);
  const activeEdges = layout.edges.filter((e) => e.isActivePath);
  assert.equal(activeEdges.length, 1);
  assert.equal(activeEdges[0].fromId, "main");
  assert.equal(activeEdges[0].toId, dup.branch.id);
});

test("ForkTreeStore handles branch switching, dirty tracking, and refcounted checkpoint GC", () => {
  const tree = new ForkTreeStore();
  const k1 = tree.allocateStorageKey();
  const { branch: univA } = tree.forkBranch({
    parentId: "main",
    name: "universe-a",
    storageKey: k1,
    persisted: "opfs",
    forkMs: 91,
    dirtyBlocks: 10,
  });
  assert.equal(tree.getSnapshotRefCount(k1), 2);

  // Mutating universe-a marks it dirty; checkpointing replaces its storageKey while keeping k1 alive for main.
  tree.markDirty(univA.id);
  assert.equal(tree.getBranch(univA.id).dirty, true);
  const k2 = tree.allocateStorageKey();
  const cpA = tree.checkpointBranch(univA.id, {
    storageKey: k2,
    persisted: "opfs",
    forkMs: 73,
    dirtyBlocks: 22,
    screenText: "UNIVERSE=A",
  });
  assert.deepEqual(cpA.freedStorageKeys, []);
  assert.equal(tree.getSnapshotRefCount(k1), 1);
  assert.equal(tree.getSnapshotRefCount(k2), 1);
  assert.equal(tree.getBranch(univA.id).dirty, false);
  assert.equal(tree.getBranch(univA.id).cowDeltaBytes, 22 * COW_PAGE_SIZE_BYTES);

  // Switching back to main records restore latency and clears dirty flag.
  tree.switchBranch("main", { restoreMs: 64.5, dirtyBlocks: 10 });
  assert.equal(tree.activeBranchId, "main");
  assert.equal(tree.getBranch("main").lastRestoreMs, 64.5);

  // Checkpointing universe-a a second time releases unreferenced k2 immediately.
  const k3 = tree.allocateStorageKey();
  const cpA2 = tree.checkpointBranch(univA.id, {
    storageKey: k3,
    persisted: "opfs",
    forkMs: 68,
    dirtyBlocks: 25,
  });
  assert.deepEqual(cpA2.freedStorageKeys, [k2]);
  assert.equal(tree.getSnapshotRefCount(k2), 0);
  assert.equal(tree.getSnapshotRefCount(k3), 1);

  // Forking off a dirty parent while reusing the parent's existing storageKey must NOT leak refcounts.
  tree.markDirty(univA.id);
  const reused = tree.forkBranch({
    parentId: univA.id,
    name: "reused-key-child",
    storageKey: k3,
    persisted: "opfs",
    opfsBytes: 10 * 1024 * 1024,
  });
  assert.deepEqual(reused.freedStorageKeys, []);
  assert.equal(tree.getSnapshotRefCount(k3), 2);
  const delChild = tree.deleteBranch(reused.branch.id);
  assert.equal(tree.getSnapshotRefCount(k3), 1);
  assert.deepEqual(delChild.freedStorageKeys, []);
  const delParent = tree.deleteBranch(univA.id);
  assert.equal(tree.getSnapshotRefCount(k3), 0);
  assert.deepEqual(delParent.freedStorageKeys, [k3]);
});

test("ForkTreeStore O(1) intermediate deletion reparents children in sibling order and protects root", () => {
  const tree = new ForkTreeStore();

  // Build: main -> [left, mid -> [c1, c2 -> [gc1]], right]
  const { branch: left } = tree.forkBranch({ parentId: "main", name: "left", storageKey: "s1", persisted: "opfs" });
  const { branch: mid } = tree.forkBranch({ parentId: "main", name: "mid", storageKey: "s2", persisted: "opfs" });
  const { branch: c1 } = tree.forkBranch({ parentId: mid.id, name: "c1", storageKey: "s3", persisted: "opfs" });
  const { branch: c2 } = tree.forkBranch({ parentId: mid.id, name: "c2", storageKey: "s4", persisted: "opfs" });
  const { branch: gc1 } = tree.forkBranch({ parentId: c2.id, name: "gc1", storageKey: "s5", persisted: "opfs" });
  const { branch: right } = tree.forkBranch({ parentId: "main", name: "right", storageKey: "s6", persisted: "opfs" });

  // Root cannot be deleted.
  const rootDel = tree.deleteBranch("main");
  assert.equal(rootDel.ok, false);
  assert.equal(tree.size(), 7);

  // Activate intermediate branch mid, then delete mid with default reparent mode.
  tree.switchBranch(mid.id, { restoreMs: 50 });
  const res = tree.deleteBranch(mid.id, { mode: "reparent" });
  assert.equal(res.ok, true);
  assert.deepEqual(res.deletedIds, [mid.id]);
  assert.deepEqual(res.reparentedChildIds, [c1.id, c2.id]);
  assert.equal(res.switchedActive, true);
  assert.equal(res.nextActiveId, "main");
  assert.equal(tree.activeBranchId, "main");
  assert.deepEqual(res.freedStorageKeys, ["s2"]);
  assert.equal(tree.getBranch(mid.id), null);

  // Sibling order under main must be preserved exactly: left, c1, c2, right.
  assert.deepEqual(
    tree.getChildren("main").map((n) => n.name),
    ["left", "c1", "c2", "right"],
  );
  assert.equal(tree.getBranch(c1.id).parentId, "main");
  assert.equal(tree.getBranch(c2.id).parentId, "main");
  // Grandchild gc1 remains attached to c2 untouched.
  assert.equal(tree.getBranch(gc1.id).parentId, c2.id);
  assert.deepEqual(
    tree.getChildren(c2.id).map((n) => n.name),
    ["gc1"],
  );
  assert.equal(tree.getBranch("main").childCount, 4);
  assert.equal(tree.size(), 6);

  // Deleting first sibling (left) and last sibling (right) maintains doubly-linked ends cleanly.
  const delLeft = tree.deleteBranch(left.id);
  assert.equal(delLeft.ok, true);
  assert.equal(tree.getBranch("main").firstChildId, c1.id);
  assert.equal(tree.getBranch(c1.id).prevSiblingId, null);

  const delRight = tree.deleteBranch(right.id);
  assert.equal(delRight.ok, true);
  assert.equal(tree.getBranch("main").lastChildId, c2.id);
  assert.equal(tree.getBranch(c2.id).nextSiblingId, null);
  assert.deepEqual(
    tree.getChildren("main").map((n) => n.name),
    ["c1", "c2"],
  );
});

test("ForkTreeStore subtree prune removes deep descendants iteratively and frees all storage keys", () => {
  const tree = new ForkTreeStore({ maxBranches: 40 });
  const { branch: top } = tree.forkBranch({ parentId: "main", name: "exp", storageKey: "k-top", persisted: "opfs" });
  let prevId = top.id;
  for (let i = 0; i < 12; i++) {
    const { branch } = tree.forkBranch({
      parentId: prevId,
      name: `deep-${i}`,
      storageKey: `k-deep-${i}`,
      persisted: "opfs",
    });
    prevId = branch.id;
  }
  assert.equal(tree.activeBranchId, prevId);
  assert.equal(tree.size(), 14);

  const pruned = tree.deleteBranch(top.id, { mode: "prune" });
  assert.equal(pruned.ok, true);
  assert.equal(pruned.deletedIds.length, 13);
  assert.equal(pruned.switchedActive, true);
  assert.equal(pruned.nextActiveId, "main");
  assert.equal(tree.size(), 1);
  assert.equal(tree.getChildren("main").length, 0);
  // k-top is still referenced by main (shared on initial fork), while all 12 deep keys are freed.
  assert.equal(tree.getSnapshotRefCount("k-top"), 1);
  assert.equal(pruned.freedStorageKeys.length, 12);

  // Reset clears the tree and returns remaining storage keys.
  const resetFreed = tree.reset();
  assert.deepEqual(resetFreed, ["k-top"]);
  assert.equal(tree.size(), 1);
});

test("ForkTreeStore enforces maxBranches cap cleanly", () => {
  const tree = new ForkTreeStore({ maxBranches: 3 });
  tree.forkBranch({ parentId: "main", storageKey: "s1" });
  tree.forkBranch({ parentId: "main", storageKey: "s2" });
  assert.throws(
    () => tree.forkBranch({ parentId: "main", storageKey: "s3" }),
    /Branch limit reached/,
  );
});

test("XSS-safe escaping and branch name sanitization neutralize HTML, SVG, control, and Markdown payloads", () => {
  const payloads = [
    '<script>alert("xss")</script>',
    '" onmouseover="alert(1)" data-x="',
    "<img src=x onerror=alert('pwn')>",
    "<svg/onload=alert(`1`)>",
    "a & b < c > d 'e' \"f\" `g`",
  ];

  for (const p of payloads) {
    const escaped = escapeHtml(p);
    assert.equal(/[<>'"`]/.test(escaped), false, `unescaped char in: ${escaped}`);
  }
  assert.equal(escapeHtml('<script>alert(1)</script>'), "&lt;script&gt;alert(1)&lt;/script&gt;");

  // Control characters, BiDi overrides, and excessive lengths are stripped/clamped.
  const nasty = "\u0000\u001b[31m\u202eevil   branch\r\nname\u007f" + "x".repeat(60);
  const clean = sanitizeBranchName(nasty, "fallback");
  assert.equal(/[\u0000-\u001f\u007f-\u009f\u202a-\u202e\u2066-\u2069\s]/.test(clean), false);
  assert.ok(clean.length <= MAX_BRANCH_NAME_LEN);
  assert.equal(sanitizeBranchName("   \r\n\t  ", "main"), "main");

  // Markdown cell sanitizer neutralizes backslashes, pipe delimiters, HTML tags, BiDi marks, and line breaks.
  assert.equal(sanitizeMarkdownCell("branch|injected\n| row |"), "branch\\|injected \\| row \\|");
  assert.equal(sanitizeMarkdownCell("a\\|b"), "a\\\\\\|b");
  assert.equal(
    sanitizeMarkdownCell("\u202e<img src=x onerror=alert(1)>"),
    "&lt;img src=x onerror=alert(1)&gt;",
  );

  // formatBenchmarkMarkdown must single-escape pipes (no \\| GFM breakout), escape HTML, and avoid duplicate arch.
  const hostileMd = formatBenchmarkMarkdown({
    ready: true,
    profile: "minimal",
    guestName: "Darwin arm64",
    guestArch: "arm64",
    gpuAvailable: true,
    gpuTierCode: "T1",
    gpuAdapterName: "GPU|vendor\\<tag>",
    activeBranchName: "a|b\\|c<img src=x>",
    branchCount: 2,
  });
  assert.equal(hostileMd.includes("arm64 arm64"), false);
  assert.equal(hostileMd.includes("a\\|b\\\\\\|c&lt;img src=x&gt;"), true);
  assert.equal(hostileMd.includes("a\\\\|b"), false);
  assert.equal(hostileMd.includes("<img"), false);
  assert.equal(hostileMd.includes("<tag>"), false);
  // Every data row must have strictly 2 unescaped cells (3 unescaped '|' delimiters).
  for (const line of hostileMd.split("\n").filter((l) => l.startsWith("|"))) {
    const unescapedPipes = line.replace(/\\\\/g, "").replace(/\\\|/g, "").match(/\|/g) || [];
    assert.equal(unescapedPipes.length, 3, `Markdown table breakout in row: ${line}`);
  }
});

test("Telemetry strip and Markdown summary never fabricate metrics and use plain ASCII", () => {
  // Unready / empty engine strictly shows n/a (never fake numbers).
  const empty = formatTelemetryStrip({
    ready: false,
    sabAvailable: false,
    crossOriginIsolated: false,
    gpuAvailable: false,
  });
  assert.equal(empty.vcpus, "n/a");
  assert.equal(empty.mips, "n/a");
  assert.equal(empty.latency, "n/a");
  assert.equal(empty.opfsDelta, "n/a");
  assert.equal(empty.webgpu, "n/a");
  assert.equal(empty.sab.ok, false);
  assert.equal(empty.sab.text, "SAB OFF");

  // Live active engine with real measured counters formats accurately.
  const liveInput = {
    ready: true,
    profile: "minimal",
    guestName: "Darwin 25.5.0",
    guestArch: "arm64",
    numVcpus: 16,
    onlineMask: 0xffff,
    smpMode: true,
    hasMipsSample: true,
    mips: 1420.5,
    peakMips: 3210.0,
    idle: false,
    jitBlocks: 842,
    ramMib: 512,
    lastSnapshotMs: 94.3,
    lastForkMs: 118.4,
    lastRestoreMs: 71.8,
    dirtyBlocks: 36,
    opfsAvailable: true,
    opfsSnapshotBytes: 25 * 1024 * 1024,
    gpuAvailable: true,
    gpuTierCode: "T1",
    gpuAdapterName: "Kido Virtual GPU",
    gpuFps: 120,
    gpuDrawCalls: 360,
    gpuFrameCount: 180,
    wgslCompiledCount: 6,
    sabAvailable: true,
    crossOriginIsolated: true,
    branchCount: 3,
    activeBranchName: "universe-b",
  };
  const live = formatTelemetryStrip(liveInput);
  assert.equal(live.vcpus, "16/16 SMP");
  assert.equal(live.mips, "1.42k MIPS (peak 3.21k)");
  assert.equal(live.latency, "fork 118 ms / snap 94 ms / switch 72 ms");
  assert.equal(live.opfsDelta, "144.0 KiB CoW / 25.0 MB OPFS");
  assert.equal(live.webgpu, "T1 / 120 fps / 360 draws");
  assert.equal(live.sab.ok, true);
  assert.equal(live.sab.text, "SAB ON");

  // Byte and latency formatters handle edge values cleanly.
  assert.equal(formatByteSize(null), "n/a");
  assert.equal(formatByteSize(-1), "n/a");
  assert.equal(formatByteSize(0), "0 B");
  assert.equal(formatByteSize(512), "512 B");
  assert.equal(formatByteSize(4096), "4.0 KiB");
  assert.equal(formatLatencyMs(null), "n/a");
  assert.equal(formatLatencyMs(0.45), "0.45 ms");
  assert.equal(formatLatencyMs(4.26), "4.3 ms");
  assert.equal(formatLatencyMs(88.6), "89 ms");

  // Shareable Markdown card includes all real telemetry rows and strict plain ASCII punctuation.
  const md = formatBenchmarkMarkdown(liveInput);
  assert.match(md, /### kido-wasm Live Browser MicroVM Telemetry/);
  assert.match(md, /\| Active vCPUs \| 16\/16 SMP \|/);
  assert.match(md, /\| CPU Throughput \| 1\.42k MIPS \(peak 3\.21k\) \|/);
  assert.match(md, /\| Snapshot \/ Fork Latency \| fork 118 ms \/ snap 94 ms \/ switch 72 ms \|/);
  assert.match(md, /\| OPFS CoW Delta \| 144\.0 KiB CoW \/ 25\.0 MB OPFS \|/);
  assert.match(md, /\| WebGPU \/ Metal \| T1 \/ 120 fps \/ 360 draws \/ 6 WGSL kernels \/ Kido Virtual GPU \|/);
  assert.match(md, /\| COOP\/COEP SAB \| SAB ON \(COOP\/COEP isolated\) \|/);
  assert.match(md, /\| Fork Tree \| 3 branches \(active: universe-b\) \|/);
  assert.equal(/[\u2013\u2014\u00b7]/.test(md), false);
});

test("ForkTreeStore preserves live RAM and GPU execution timelines across nested forks and switches", () => {
  const tree = new ForkTreeStore();

  // 1. main runs GPU frames with zero disk dirty blocks and forks branch-1 at frame 30.
  assert.equal(tree.noteLiveActivity("main", { gpuFrame: true }), true);
  assert.equal(tree.getBranch("main").dirty, true);
  const kFrame30 = tree.allocateStorageKey();
  const f1 = tree.forkBranch({
    parentId: "main",
    name: "branch-1",
    storageKey: kFrame30,
    persisted: "opfs",
    dirtyBlocks: 0,
    hasGpu: true,
    hasGpuSurfaces: true,
    insnCount: 100_000,
    screenText: "frame 30",
  });
  assert.equal(tree.getBranch("main").storageKey, kFrame30);
  assert.equal(f1.branch.storageKey, kFrame30);
  assert.equal(f1.branch.dirty, false);
  assert.equal(tree.getSnapshotRefCount(kFrame30), 2);

  // 2. branch-1 advances via GPU frames / CPU instructions only (no keyboard input, 0 dirtyBlocks)
  //    and forks branch-1a at frame 90. branch-1 MUST advance to kFrame90 while main stays at kFrame30.
  assert.equal(tree.noteLiveActivity(f1.branch.id, { insnCount: 100_000 }), false);
  assert.equal(tree.noteLiveActivity(f1.branch.id, { insnCount: 250_000 }), true);
  assert.equal(tree.getBranch(f1.branch.id).dirty, true);

  const kFrame90 = tree.allocateStorageKey();
  const f1a = tree.forkBranch({
    parentId: f1.branch.id,
    name: "branch-1a",
    storageKey: kFrame90,
    persisted: "opfs",
    dirtyBlocks: 0,
    hasGpu: true,
    hasGpuSurfaces: true,
    insnCount: 250_000,
    screenText: "frame 90",
  });
  assert.deepEqual(f1a.freedStorageKeys, []);
  assert.equal(tree.getBranch("main").storageKey, kFrame30);
  assert.equal(tree.getBranch(f1.branch.id).storageKey, kFrame90);
  assert.equal(tree.getBranch(f1a.branch.id).storageKey, kFrame90);
  assert.equal(tree.getSnapshotRefCount(kFrame30), 1);
  assert.equal(tree.getSnapshotRefCount(kFrame90), 2);

  // 3. branch-1a finishes rendering via console output / GPU completion and lands at prompt "# ".
  assert.equal(tree.noteLiveActivity(f1a.branch.id, { consoleOutput: true }), true);
  assert.equal(
    tree.shouldCheckpointBeforeSwitch(f1a.branch.id, { vmResumed: true, insnCount: 400_000 }),
    true,
  );

  // Switching branch-1a -> main checkpoints branch-1a's finished state and preserves kFrame90 for branch-1.
  const kFinished = tree.allocateStorageKey();
  const cpFinished = tree.checkpointBranch(f1a.branch.id, {
    storageKey: kFinished,
    persisted: "opfs",
    dirtyBlocks: 0,
    hasGpu: false,
    hasGpuSurfaces: false,
    insnCount: 400_000,
    screenText: "done\n# ",
  });
  assert.deepEqual(cpFinished.freedStorageKeys, []);
  assert.equal(tree.getSnapshotRefCount(kFrame90), 1);
  assert.equal(tree.getSnapshotRefCount(kFinished), 1);

  tree.switchBranch("main", { restoreMs: 65, dirtyBlocks: 0, insnCount: 100_000, hasGpuSurfaces: true });
  assert.equal(tree.activeBranchId, "main");
  assert.equal(tree.getBranch("main").dirty, false);

  // 4. Even before dirty flag flips, an active running branch with vmResumed=true must checkpoint on switch.
  assert.equal(
    tree.shouldCheckpointBeforeSwitch("main", { vmResumed: true, insnCount: 100_000 }),
    true,
  );
  assert.equal(
    tree.shouldCheckpointBeforeSwitch("main", { vmResumed: false, insnCount: 100_000 }),
    false,
  );
  assert.equal(
    tree.shouldCheckpointBeforeSwitch("main", { vmResumed: false, insnCount: 140_000 }),
    true,
  );
  assert.equal(
    tree.shouldCheckpointBeforeSwitch("main", { vmResumed: false, insnCount: 100_000, gpuFrameCount: 3 }),
    true,
  );

  // 5. Switching back to branch-1a retains its finished prompt state (kFinished), NOT the fork point (kFrame90).
  const kMainAdvanced = tree.allocateStorageKey();
  const cpMain = tree.checkpointBranch("main", {
    storageKey: kMainAdvanced,
    persisted: "opfs",
    dirtyBlocks: 0,
    hasGpu: true,
    hasGpuSurfaces: true,
    insnCount: 175_000,
    screenText: "frame 70",
    vtSnapshot: new Uint8Array([0x47, 0x48, 0x4f, 0x53, 0x54, 0x53, 0x4e, 0x50, 1]),
  });
  assert.deepEqual(cpMain.freedStorageKeys, [kFrame30]);
  assert.equal(tree.getBranch("main").vtSnapshot.byteLength, 9);
  tree.switchBranch(f1a.branch.id, {
    restoreMs: 58,
    dirtyBlocks: 0,
    insnCount: 400_000,
    hasGpuSurfaces: false,
  });
  assert.equal(tree.getActiveBranch().storageKey, kFinished);
  assert.equal(tree.getActiveBranch().screenText, "done\n# ");
  assert.equal(tree.getActiveBranch().hasGpuSurfaces, false);
});
