import assert from "node:assert/strict";
import test from "node:test";

import {
  KWSN_HEADER_LEN,
  KWSN_MAGIC_U32,
  buildWorkspaceFileNames,
  clearOpfsWorkspace,
  loadOpfsWorkspace,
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

function makeMockOpfsStorage({ supportMove = true, supportSync = true, throwOnGetDir = false } = {}) {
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
          fh.move = async (newName) => {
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
