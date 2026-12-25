import assert from "node:assert/strict";
import test from "node:test";

import {
  KWSN_HEADER_LEN,
  KWSN_MAGIC_U32,
  buildBranchFileNames,
  buildWorkspaceFileNames,
  clearOpfsBranches,
  clearOpfsWorkspace,
  deleteOpfsBranchSnapshot,
  loadOpfsBranchSnapshot,
  loadOpfsWorkspace,
  saveOpfsBranchSnapshot,
  saveOpfsWorkspace,
  validateKwsnHeader,
} from "../src/opfs-workspace.js";

function makeFakeKwsn(payloadBytes, version = 2, flags = 0) {
  const out = new Uint8Array(KWSN_HEADER_LEN + payloadBytes.byteLength);
  const view = new DataView(out.buffer);
  view.setUint32(0, KWSN_MAGIC_U32, true);
  view.setUint32(4, version >>> 0, true);
  view.setUint32(8, flags >>> 0, true);
  view.setBigUint64(40, BigInt(payloadBytes.byteLength), true);
  out.set(payloadBytes, KWSN_HEADER_LEN);
  return out;
}

function makeMockOpfsStorage({
  supportMove = true,
  moveMode = "both", // "both" | "two-arg-only" (Safari WebKit) | "one-arg-only" | "throw"
  supportSync = true,
  throwOnGetDir = false,
} = {}) {
  const dirs = new Map();

  function makeDir(dirName) {
    let files = dirs.get(dirName);
    if (!files) {
      files = new Map();
      dirs.set(dirName, files);
    }

    const dirObj = {
      _files: files,
      async getFileHandle(name, opts = {}) {
        if (!files.has(name)) {
          if (!opts.create) {
            const err = new Error(`NotFoundError: ${name}`);
            err.name = "NotFoundError";
            throw err;
          }
          files.set(name, new Uint8Array(0));
        }
        const fh = {
          name,
          async getFile() {
            const data = files.get(this.name) || new Uint8Array(0);
            return {
              size: data.byteLength,
              async arrayBuffer() {
                return data.slice().buffer;
              },
            };
          },
          async createWritable() {
            let staged = new Uint8Array(0);
            return {
              async write(buf) {
                staged = new Uint8Array(buf);
              },
              async close() {
                files.set(fh.name, staged);
              },
              async abort() {},
            };
          },
        };
        if (supportSync) {
          fh.createSyncAccessHandle = async () => {
            let cur = new Uint8Array(files.get(fh.name) || 0);
            return {
              getSize() {
                return cur.byteLength;
              },
              truncate(n) {
                const next = new Uint8Array(n);
                next.set(cur.subarray(0, Math.min(n, cur.byteLength)));
                cur = next;
              },
              write(buf, { at = 0 } = {}) {
                const src = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
                const end = at + src.byteLength;
                if (end > cur.byteLength) {
                  const next = new Uint8Array(end);
                  next.set(cur);
                  cur = next;
                }
                cur.set(src, at);
                return src.byteLength;
              },
              read(buf, { at = 0 } = {}) {
                const avail = Math.max(0, cur.byteLength - at);
                const n = Math.min(avail, buf.byteLength);
                buf.set(cur.subarray(at, at + n));
                return n;
              },
              flush() {
                files.set(fh.name, new Uint8Array(cur));
              },
              close() {
                files.set(fh.name, new Uint8Array(cur));
              },
            };
          };
        }
        if (supportMove) {
          fh.move = async (...args) => {
            if (moveMode === "throw") {
              throw new Error("NotAllowedError: move disabled");
            }
            if (moveMode === "two-arg-only") {
              if (args.length < 2) {
                throw new TypeError("Not enough arguments");
              }
              if (args[0] !== dirObj || typeof args[1] !== "string") {
                throw new TypeError("Expected (dir, newName)");
              }
            } else if (moveMode === "one-arg-only") {
              if (args.length !== 1 || typeof args[0] !== "string") {
                throw new TypeError("Expected single string newName");
              }
            }
            const newName = args.length >= 2 ? args[1] : args[0];
            if (typeof newName !== "string") {
              throw new TypeError("Invalid destination name");
            }
            const data = files.get(fh.name);
            files.delete(fh.name);
            files.set(newName, data);
            fh.name = newName;
          };
        }
        return fh;
      },
      async removeEntry(name) {
        if (!files.delete(name)) {
          const err = new Error(`NotFoundError: ${name}`);
          err.name = "NotFoundError";
          throw err;
        }
      },
      async *entries() {
        for (const [k, v] of files.entries()) {
          yield [k, v];
        }
      },
    };
    return dirObj;
  }

  return {
    _dirs: dirs,
    async getDirectory() {
      if (throwOnGetDir) {
        throw new Error("SecurityError: OPFS unavailable in private browsing");
      }
      return {
        async getDirectoryHandle(name) {
          return makeDir(name);
        },
      };
    },
  };
}

test("buildWorkspaceFileNames isolates profiles and sanitizes manifest tags", () => {
  const min = buildWorkspaceFileNames("minimal", "abc123/../../bad");
  const emlx = buildWorkspaceFileNames("EMLX", "tag_v2");
  assert.equal(min.dataFile, "kido-ws-minimal-abc123_______bad.kwsn");
  assert.equal(min.tmpFile, "kido-ws-minimal-abc123_______bad.kwsn.tmp");
  assert.equal(emlx.dataFile, "kido-ws-emlx-tag_v2.kwsn");
  assert.notEqual(min.prefix, emlx.prefix);
});

test("save, load, profile isolation, stale pruning, and clear work atomically via move()", async () => {
  const storage = makeMockOpfsStorage({ supportMove: true, supportSync: true });
  const minSnap = makeFakeKwsn(new Uint8Array([1, 2, 3, 4, 5]), 2, 1);
  const emlxSnap = makeFakeKwsn(new Uint8Array([9, 8, 7]), 2, 1);

  const savedMin = await saveOpfsWorkspace({
    profile: "minimal",
    manifestTag: "m1",
    snapshotBytes: minSnap,
    meta: { dirtyBlocks: 12, hasGpu: true, screenText: "# echo hi\r\nhi\r\n# " },
    storage,
  });
  assert.equal(savedMin.ok, true);
  assert.equal(savedMin.available, true);
  assert.equal(savedMin.bytes, minSnap.byteLength);

  await saveOpfsWorkspace({
    profile: "emlx",
    manifestTag: "e1",
    snapshotBytes: emlxSnap,
    meta: { dirtyBlocks: 4, hasGpu: true, prompt: "iex(2)> " },
    storage,
  });

  // Verify no leftover .tmp files remain after atomic move().
  const wsFiles = storage._dirs.get("kido-workspace-v1");
  assert.equal(wsFiles.has("kido-ws-minimal-m1.kwsn.tmp"), false);
  assert.equal(wsFiles.has("kido-ws-minimal-m1.kwsn"), true);

  // Reload matches exact bytes and metadata per profile.
  const loadedMin = await loadOpfsWorkspace({ profile: "minimal", manifestTag: "m1", storage });
  assert.equal(loadedMin.found, true);
  assert.deepEqual(loadedMin.bytes, minSnap);
  assert.equal(loadedMin.meta.dirtyBlocks, 12);
  assert.equal(loadedMin.meta.hasGpu, true);
  assert.equal(loadedMin.meta.screenText, "# echo hi\r\nhi\r\n# ");

  // Saving a newer manifest tag for minimal prunes old m1 without touching emlx.
  const minSnap2 = makeFakeKwsn(new Uint8Array([42, 43]), 2, 0);
  await saveOpfsWorkspace({
    profile: "minimal",
    manifestTag: "m2",
    snapshotBytes: minSnap2,
    storage,
  });
  // Allow fire-and-forget prune microtask to settle.
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(wsFiles.has("kido-ws-minimal-m1.kwsn"), false);
  assert.equal(wsFiles.has("kido-ws-minimal-m2.kwsn"), true);
  assert.equal(wsFiles.has("kido-ws-emlx-e1.kwsn"), true);

  // Clear minimal workspace wipes minimal while keeping emlx intact!
  const cleared = await clearOpfsWorkspace({ profile: "minimal", storage });
  assert.equal(cleared.ok, true);
  assert.ok(cleared.removed >= 1);
  const afterClearMin = await loadOpfsWorkspace({ profile: "minimal", manifestTag: "m2", storage });
  assert.equal(afterClearMin.found, false);
  const stillEmlx = await loadOpfsWorkspace({ profile: "emlx", manifestTag: "e1", storage });
  assert.equal(stillEmlx.found, true);
  assert.deepEqual(stillEmlx.bytes, emlxSnap);
});

test("fallback write path without fh.move() and corrupt file auto-recovery work cleanly", async () => {
  const storage = makeMockOpfsStorage({ supportMove: false, supportSync: false });
  const snap = makeFakeKwsn(new Uint8Array([0xaa, 0xbb, 0xcc]), 1, 0);

  const saved = await saveOpfsWorkspace({
    profile: "minimal",
    manifestTag: "safari",
    snapshotBytes: snap,
    storage,
  });
  assert.equal(saved.ok, true);
  const loaded = await loadOpfsWorkspace({ profile: "minimal", manifestTag: "safari", storage });
  assert.equal(loaded.found, true);
  assert.deepEqual(loaded.bytes, snap);

  // Simulate truncated / corrupt file on disk -> loadOpfsWorkspace detects, deletes, returns found=false!
  const wsFiles = storage._dirs.get("kido-workspace-v1");
  wsFiles.set("kido-ws-minimal-safari.kwsn", new Uint8Array([1, 2, 3, 4]));
  const corrupt = await loadOpfsWorkspace({ profile: "minimal", manifestTag: "safari", storage });
  assert.equal(corrupt.found, false);
  assert.equal(corrupt.corrupted, true);
  assert.equal(wsFiles.has("kido-ws-minimal-safari.kwsn"), false);
});

test("Safari WebKit 2-arg fh.move(dir, name), 1-arg fallback, and throwing move() fallback work cleanly", async () => {
  const snap1 = makeFakeKwsn(new Uint8Array([0x11, 0x22, 0x33, 0x44]), 2, 1);
  const snap2 = makeFakeKwsn(new Uint8Array([0x55, 0x66, 0x77, 0x88]), 2, 1);

  // Safari 27.2 WebKit requires 2-arg fh.move(dir, finalName) and throws TypeError on 1-arg move(name).
  const safariStorage = makeMockOpfsStorage({
    supportMove: true,
    moveMode: "two-arg-only",
    supportSync: true,
  });
  const s1 = await saveOpfsWorkspace({
    profile: "emlx",
    manifestTag: "wk272",
    snapshotBytes: snap1,
    meta: { dirtyBlocks: 9, hasGpu: true, prompt: "iex(2)> " },
    storage: safariStorage,
  });
  assert.equal(s1.ok, true);
  // Overwrite existing file atomically via 2-arg move(dir, finalName).
  const s2 = await saveOpfsWorkspace({
    profile: "emlx",
    manifestTag: "wk272",
    snapshotBytes: snap2,
    meta: { dirtyBlocks: 14, hasGpu: true, prompt: "iex(3)> " },
    storage: safariStorage,
  });
  assert.equal(s2.ok, true);
  const wsSafari = safariStorage._dirs.get("kido-workspace-v1");
  assert.equal(wsSafari.has("kido-ws-emlx-wk272.kwsn.tmp"), false);
  const loadedSafari = await loadOpfsWorkspace({
    profile: "emlx",
    manifestTag: "wk272",
    storage: safariStorage,
  });
  assert.equal(loadedSafari.found, true);
  assert.deepEqual(loadedSafari.bytes, snap2);
  assert.equal(loadedSafari.meta.dirtyBlocks, 14);

  // Legacy 1-arg-only move(finalName) fallback.
  const oneArgStorage = makeMockOpfsStorage({
    supportMove: true,
    moveMode: "one-arg-only",
    supportSync: true,
  });
  const sOne = await saveOpfsWorkspace({
    profile: "minimal",
    manifestTag: "onearg",
    snapshotBytes: snap1,
    storage: oneArgStorage,
  });
  assert.equal(sOne.ok, true);
  const loadedOne = await loadOpfsWorkspace({
    profile: "minimal",
    manifestTag: "onearg",
    storage: oneArgStorage,
  });
  assert.equal(loadedOne.found, true);
  assert.deepEqual(loadedOne.bytes, snap1);

  // Throwing move() degrades cleanly to createWritable() and cleans up .tmp.
  const throwMoveStorage = makeMockOpfsStorage({
    supportMove: true,
    moveMode: "throw",
    supportSync: true,
  });
  const sThrow = await saveOpfsWorkspace({
    profile: "minimal",
    manifestTag: "throwmove",
    snapshotBytes: snap2,
    storage: throwMoveStorage,
  });
  assert.equal(sThrow.ok, true);
  const wsThrow = throwMoveStorage._dirs.get("kido-workspace-v1");
  assert.equal(wsThrow.has("kido-ws-minimal-throwmove.kwsn.tmp"), false);
  const loadedThrow = await loadOpfsWorkspace({
    profile: "minimal",
    manifestTag: "throwmove",
    storage: throwMoveStorage,
  });
  assert.equal(loadedThrow.found, true);
  assert.deepEqual(loadedThrow.bytes, snap2);
});

test("gracefully degrades with zero errors when OPFS is unavailable or throws SecurityError", async () => {
  const blockedStorage = makeMockOpfsStorage({ throwOnGetDir: true });
  const snap = makeFakeKwsn(new Uint8Array([7, 7, 7]), 2, 0);

  const saveRes = await saveOpfsWorkspace({
    profile: "minimal",
    manifestTag: "priv",
    snapshotBytes: snap,
    storage: blockedStorage,
  });
  assert.deepEqual(saveRes, { ok: false, available: false, writeMs: 0, bytes: 0, fileName: "" });

  const loadRes = await loadOpfsWorkspace({
    profile: "minimal",
    manifestTag: "priv",
    storage: blockedStorage,
  });
  assert.equal(loadRes.found, false);
  assert.equal(loadRes.available, false);

  const clearRes = await clearOpfsWorkspace({ profile: "minimal", storage: blockedStorage });
  assert.deepEqual(clearRes, { ok: false, available: false, removed: 0 });

  assert.equal(validateKwsnHeader(new Uint8Array(10)).valid, false);
});

test("OPFS branch snapshots isolate from workspace files and support save, load, delete, and clear", async () => {
  const storage = makeMockOpfsStorage({
    supportMove: true,
    moveMode: "two-arg-only",
    supportSync: true,
  });
  const wsSnap = makeFakeKwsn(new Uint8Array([0x01, 0x02]), 2, 1);
  const brSnapA = makeFakeKwsn(new Uint8Array([0xaa, 0xbb, 0xcc]), 2, 1);
  const brSnapB = makeFakeKwsn(new Uint8Array([0xdd, 0xee]), 2, 0);

  const names = buildBranchFileNames("minimal", "tag1", "snap/1..bad");
  assert.equal(names.dataFile, "kido-br-minimal-tag1-snap_1__bad.kwsn");
  assert.equal(names.tmpFile, "kido-br-minimal-tag1-snap_1__bad.kwsn.tmp");

  await saveOpfsWorkspace({
    profile: "minimal",
    manifestTag: "tag1",
    snapshotBytes: wsSnap,
    storage,
  });

  const savedA = await saveOpfsBranchSnapshot({
    profile: "minimal",
    manifestTag: "tag1",
    storageKey: "snap-1",
    snapshotBytes: brSnapA,
    storage,
  });
  assert.equal(savedA.ok, true);
  assert.equal(savedA.available, true);
  assert.equal(savedA.bytes, brSnapA.byteLength);

  await saveOpfsBranchSnapshot({
    profile: "minimal",
    manifestTag: "tag1",
    storageKey: "snap-2",
    snapshotBytes: brSnapB,
    storage,
  });

  // Saving a newer workspace manifest tag must NOT prune branch files.
  await saveOpfsWorkspace({
    profile: "minimal",
    manifestTag: "tag2",
    snapshotBytes: wsSnap,
    storage,
  });
  await new Promise((r) => setTimeout(r, 10));

  const loadedA = await loadOpfsBranchSnapshot({
    profile: "minimal",
    manifestTag: "tag1",
    storageKey: "snap-1",
    storage,
  });
  assert.equal(loadedA.found, true);
  assert.deepEqual(loadedA.bytes, brSnapA);

  // Saving workspace with binary libghostty-vt snapshot round-trips cleanly via meta sidecar.
  const vtSnap = new Uint8Array([0x47, 0x48, 0x4f, 0x53, 0x54, 0x53, 0x4e, 0x50, 0xde, 0xad, 0xbe, 0xef]);
  await saveOpfsWorkspace({
    profile: "minimal",
    manifestTag: "tag2",
    snapshotBytes: wsSnap,
    meta: { screenText: "# ok", vtSnapshot: vtSnap },
    storage,
  });
  const loadedWsVt = await loadOpfsWorkspace({
    profile: "minimal",
    manifestTag: "tag2",
    storage,
  });
  assert.equal(loadedWsVt.found, true);
  assert.deepEqual(loadedWsVt.meta.vtSnapshot, vtSnap);

  // Deleting snap-1 leaves snap-2 and workspace file untouched.
  const delA = await deleteOpfsBranchSnapshot({
    profile: "minimal",
    manifestTag: "tag1",
    storageKey: "snap-1",
    storage,
  });
  assert.equal(delA.ok, true);
  assert.equal(delA.removed, 1);
  const afterDelA = await loadOpfsBranchSnapshot({
    profile: "minimal",
    manifestTag: "tag1",
    storageKey: "snap-1",
    storage,
  });
  assert.equal(afterDelA.found, false);

  // Corrupt branch snapshot auto-purges cleanly.
  const dir = storage._dirs.get("kido-workspace-v1");
  dir.set("kido-br-minimal-tag1-snap-2.kwsn", new Uint8Array([0, 1, 2]));
  const corrupt = await loadOpfsBranchSnapshot({
    profile: "minimal",
    manifestTag: "tag1",
    storageKey: "snap-2",
    storage,
  });
  assert.equal(corrupt.found, false);
  assert.equal(corrupt.corrupted, true);
  assert.equal(dir.has("kido-br-minimal-tag1-snap-2.kwsn"), false);

  // clearOpfsBranches removes only branch files and leaves saved workspace intact.
  await saveOpfsBranchSnapshot({
    profile: "minimal",
    manifestTag: "tag2",
    storageKey: "snap-3",
    snapshotBytes: brSnapB,
    storage,
  });
  const clearedBr = await clearOpfsBranches({ profile: "minimal", storage });
  assert.equal(clearedBr.ok, true);
  assert.equal(clearedBr.removed, 1);
  const wsStillHere = await loadOpfsWorkspace({ profile: "minimal", manifestTag: "tag2", storage });
  assert.equal(wsStillHere.found, true);

  // Per-tab sessionPrefix clearing removes only that session's branch files across profiles without touching other tabs.
  await saveOpfsBranchSnapshot({
    profile: "minimal",
    manifestTag: "tag2",
    storageKey: "tabA-snap-1",
    snapshotBytes: brSnapA,
    storage,
  });
  await saveOpfsBranchSnapshot({
    profile: "emlx",
    manifestTag: "tag2",
    storageKey: "tabA-snap-2",
    snapshotBytes: brSnapB,
    storage,
  });
  await saveOpfsBranchSnapshot({
    profile: "minimal",
    manifestTag: "tag2",
    storageKey: "tabB-snap-1",
    snapshotBytes: brSnapA,
    storage,
  });
  const clearedTabA = await clearOpfsBranches({ sessionPrefix: "tabA", storage });
  assert.equal(clearedTabA.ok, true);
  assert.equal(clearedTabA.removed, 2);
  const tabBStillHere = await loadOpfsBranchSnapshot({
    profile: "minimal",
    manifestTag: "tag2",
    storageKey: "tabB-snap-1",
    storage,
  });
  assert.equal(tabBStillHere.found, true);
});

test("atomicWriteOpfsFile cleans up partial .tmp file on write error (QuotaExceededError)", async () => {
  const storage = makeMockOpfsStorage({ supportMove: true, supportSync: true });
  const dir = await (await storage.getDirectory()).getDirectoryHandle("kido-workspace-v1");
  const origGetFileHandle = dir.getFileHandle.bind(dir);
  dir.getFileHandle = async (name, opts) => {
    const fh = await origGetFileHandle(name, opts);
    fh.createSyncAccessHandle = async () => ({
      truncate() {},
      write() {
        const err = new Error("QuotaExceededError: OPFS full");
        err.name = "QuotaExceededError";
        throw err;
      },
      flush() {},
      close() {},
    });
    return fh;
  };
  const customStorage = {
    async getDirectory() {
      return {
        async getDirectoryHandle() {
          return dir;
        },
      };
    },
  };
  const snap = makeFakeKwsn(new Uint8Array([1, 2, 3, 4]), 2, 1);
  await assert.rejects(
    () =>
      saveOpfsBranchSnapshot({
        profile: "minimal",
        manifestTag: "q1",
        storageKey: "quota-snap",
        snapshotBytes: snap,
        storage: customStorage,
      }),
    /QuotaExceededError/,
  );
  assert.equal(dir._files.has("kido-br-minimal-q1-quota-snap.kwsn.tmp"), false);
  assert.equal(dir._files.has("kido-br-minimal-q1-quota-snap.kwsn"), false);
});
