import test from "node:test";
import assert from "node:assert/strict";

import {
  BOOT_CACHE_MAX_RAW_ENTRIES,
  OpfsBootCache,
} from "../src/opfs-boot-cache.js";

function createMockOpfsStorage() {
  const files = new Map();
  const makeFileHandle = (name) => ({
    async createWritable() {
      const chunks = [];
      return {
        async write(data) {
          chunks.push(new Uint8Array(data));
        },
        async close() {
          let total = 0;
          for (const c of chunks) total += c.byteLength;
          const out = new Uint8Array(total);
          let off = 0;
          for (const c of chunks) {
            out.set(c, off);
            off += c.byteLength;
          }
          files.set(name, out);
        },
        async abort() {},
      };
    },
    async getFile() {
      const data = files.get(name);
      if (!data) throw new Error(`ENOENT: ${name}`);
      return {
        async arrayBuffer() {
          return data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength);
        },
      };
    },
  });

  const dirHandle = {
    async getFileHandle(name, opts) {
      if (!files.has(name) && !opts?.create) {
        throw new Error(`ENOENT: ${name}`);
      }
      if (!files.has(name)) {
        files.set(name, new Uint8Array(0));
      }
      return makeFileHandle(name);
    },
    async removeEntry(name) {
      files.delete(name);
    },
    async *entries() {
      for (const name of Array.from(files.keys())) {
        yield [name, makeFileHandle(name)];
      }
    },
  };

  return {
    files,
    storage: {
      async getDirectory() {
        return {
          async getDirectoryHandle() {
            return dirHandle;
          },
        };
      },
    },
  };
}

test("OpfsBootCache round-trips raw snapshots, enforces LRU=2, and rejects corruption", async () => {
  const mock = createMockOpfsStorage();
  const cache = new OpfsBootCache();
  assert.equal(await cache.open(mock.storage), true);

  // Manifest SWR cache round-trip.
  await cache.writeCachedManifests("r8", {
    manifest: { snapshot: { path: "s.kwsn" } },
    diskManifest: { totalBytes: 1024 },
    diskManifestEtag: '"etag-1"',
  });
  const mf = await cache.readCachedManifests("r8");
  assert.equal(mf.diskManifestEtag, '"etag-1"');
  assert.equal(mf.manifest.snapshot.path, "s.kwsn");

  // Chunked raw-sparse write & multi-tab safe read.
  const payload1 = new Uint8Array(128).fill(0x5a);
  const payload2 = new Uint8Array(160).fill(0x3c);
  const payload3 = new Uint8Array(192).fill(0x7e);
  assert.equal(
    await cache.writeRawSnapshotChunks("snap-a", [payload1.subarray(0, 64), payload1.subarray(64)]),
    true,
  );
  const r1 = await cache.readRawSnapshot("snap-a");
  assert.ok(r1 && r1.bytes.byteLength === 128);
  assert.deepEqual(r1.bytes, payload1);

  // Write 2 more -> LRU cap (2) must evict oldest ("snap-a").
  await new Promise((r) => setTimeout(r, 5));
  await cache.writeRawSnapshotChunks("snap-b", [payload2]);
  await new Promise((r) => setTimeout(r, 5));
  await cache.writeRawSnapshotChunks("snap-c", [payload3]);

  assert.equal(BOOT_CACHE_MAX_RAW_ENTRIES, 2);
  assert.equal(await cache.readRawSnapshot("snap-a"), null);
  assert.deepEqual((await cache.readRawSnapshot("snap-b")).bytes, payload2);
  assert.deepEqual((await cache.readRawSnapshot("snap-c")).bytes, payload3);

  // Corrupting footer magic must be detected and return null cleanly.
  for (const [name, data] of mock.files.entries()) {
    if (name.includes("snap-c")) {
      data[data.byteLength - 48] ^= 0xff;
    }
  }
  assert.equal(await cache.readRawSnapshot("snap-c"), null);

  // Reading with a tighter maxBytes cap must reject and evict oversized entries cleanly.
  assert.equal(await cache.readRawSnapshot("snap-b", 128), null);
  assert.equal(await cache.readRawSnapshot("snap-b"), null);
  assert.equal(
    Array.from(mock.files.keys()).some((name) => name.includes("snap-b")),
    false,
  );

  // Explicit eviction via deleteRawSnapshot removes target entry without disturbing peers.
  assert.equal(await cache.writeRawSnapshotChunks("snap-keep", [payload1]), true);
  assert.equal(await cache.writeRawSnapshotChunks("snap-drop", [payload2]), true);
  assert.equal(await cache.deleteRawSnapshot("snap-drop"), true);
  assert.equal(await cache.readRawSnapshot("snap-drop"), null);
  assert.deepEqual((await cache.readRawSnapshot("snap-keep")).bytes, payload1);
});
