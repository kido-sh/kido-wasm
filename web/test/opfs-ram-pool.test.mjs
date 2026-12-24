import test from "node:test";
import assert from "node:assert/strict";

import {
  OpfsRamCasPool,
  bytes16ToHex,
  decodeCasTable,
  hexToBytes16,
} from "../src/opfs-ram-pool.js";
import { formatRamLabel, parseRamParam } from "../src/mips-hud.js";

function createMockOpfsStorage() {
  const dirs = new Map();
  const makeDir = (name) => {
    const files = new Map();
    const dir = {
      name,
      async getFileHandle(fname, opts = {}) {
        if (!files.has(fname)) {
          if (!opts.create) throw new DOMException("NotFound", "NotFoundError");
          files.set(fname, new Uint8Array(0));
        }
        return {
          name: fname,
          async createSyncAccessHandle() {
            return {
              getSize() {
                return (files.get(fname) || new Uint8Array(0)).byteLength;
              },
              truncate(n) {
                const cur = files.get(fname) || new Uint8Array(0);
                const next = new Uint8Array(n);
                next.set(cur.subarray(0, Math.min(cur.byteLength, n)));
                files.set(fname, next);
              },
              read(buf, { at = 0 } = {}) {
                const cur = files.get(fname) || new Uint8Array(0);
                if (at >= cur.byteLength) return 0;
                const slice = cur.subarray(at, Math.min(cur.byteLength, at + buf.byteLength));
                buf.set(slice);
                return slice.byteLength;
              },
              write(buf, { at = 0 } = {}) {
                const cur = files.get(fname) || new Uint8Array(0);
                const end = at + buf.byteLength;
                const next = end > cur.byteLength ? new Uint8Array(end) : cur.slice();
                if (end > cur.byteLength) next.set(cur);
                next.set(buf, at);
                files.set(fname, next);
                return buf.byteLength;
              },
              flush() {},
              close() {},
            };
          },
        };
      },
      async removeEntry(fname) {
        files.delete(fname);
      },
      async *entries() {
        for (const [k, v] of files.entries()) {
          yield [k, v];
        }
      },
    };
    dirs.set(name, dir);
    return dir;
  };
  return {
    async getDirectory() {
      return {
        async getDirectoryHandle(name, opts = {}) {
          if (dirs.has(name)) return dirs.get(name);
          if (!opts.create) throw new DOMException("NotFound", "NotFoundError");
          return makeDir(name);
        },
      };
    },
  };
}

test("OpfsRamCasPool persists 64 KiB CAS chunks and boot bundles across reopen", async () => {
  const storage = createMockOpfsStorage();
  const pool = new OpfsRamCasPool();
  assert.equal(await pool.open(storage), true);

  const hashA = "0123456789abcdef0123456789abcdef";
  const hashB = "fedcba9876543210fedcba9876543210";
  const payloadA = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
  const payloadB = new Uint8Array(4096).fill(0x5a);

  assert.equal(pool.getSync(hashA), null);
  assert.equal(pool.putSync(hashA, payloadA), true);
  assert.equal(pool.putSync(hashB, payloadB), true);
  assert.deepEqual(pool.getSync(hashA), payloadA);
  assert.deepEqual(pool.getSync(hashB), payloadB);

  const bootPayload = new Uint8Array([0x4b, 0x57, 0x53, 0x42, 1, 2, 3, 4]);
  assert.equal(await pool.writeBootBundle("r4-512m-8c", bootPayload), true);
  assert.deepEqual(await pool.readBootBundle("r4-512m-8c"), bootPayload);

  pool.close();

  // Reopen fresh instance against the same OPFS storage and verify zero-miss persistence.
  const pool2 = new OpfsRamCasPool();
  assert.equal(await pool2.open(storage), true);
  assert.equal(pool2.stats().cachedChunks, 2);
  assert.deepEqual(pool2.getSync(hashA), payloadA);
  assert.deepEqual(pool2.getSync(hashB), payloadB);
  assert.deepEqual(await pool2.readBootBundle("r4-512m-8c"), bootPayload);
  pool2.close();
});

test("decodeCasTable and hex helpers roundtrip 24-byte Rust CAS records", () => {
  const buf = new Uint8Array(48);
  const view = new DataView(buf.buffer);
  view.setUint32(0, 42, true);
  const h0 = hexToBytes16("00112233445566778899aabbccddeeff");
  buf.set(h0, 4);
  view.setUint32(20, 12345, true);

  view.setUint32(24, 999, true);
  const h1 = hexToBytes16("ffeeddccbbaa99887766554433221100");
  buf.set(h1, 28);
  view.setUint32(44, 6789, true);

  const decoded = decodeCasTable(buf);
  assert.equal(decoded.length, 2);
  assert.deepEqual(decoded[0], {
    chunkIdx: 42,
    hashHex: "00112233445566778899aabbccddeeff",
    compBytes: 12345,
  });
  assert.deepEqual(decoded[1], {
    chunkIdx: 999,
    hashHex: "ffeeddccbbaa99887766554433221100",
    compBytes: 6789,
  });
  assert.equal(bytes16ToHex(h0, 0), "00112233445566778899aabbccddeeff");
});

test("parseRamParam and formatRamLabel normalize 512M, 1G, and 2G tiers", () => {
  assert.equal(parseRamParam(""), 512);
  assert.equal(parseRamParam("?ram=512"), 512);
  assert.equal(parseRamParam("?ram=1024"), 1024);
  assert.equal(parseRamParam("?ram=1g"), 1024);
  assert.equal(parseRamParam("?ram=2046"), 2046);
  assert.equal(parseRamParam("?ram=2048"), 2046);
  assert.equal(parseRamParam("?ram=2g"), 2046);
  assert.equal(formatRamLabel(512), "512 MiB");
  assert.equal(formatRamLabel(1024), "1 GiB");
  assert.equal(formatRamLabel(2046), "2 GiB");
});
