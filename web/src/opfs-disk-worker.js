/**
 * Dedicated OPFS SyncAccessHandle worker servicing SharedArrayBuffer disk RPCs
 * from all SMP vCPU workers without acquiring any vCPU or device locks.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  OPFS_SAB_CTRL_LOCK,
  OPFS_SAB_CTRL_LEN,
  OPFS_SAB_CTRL_OP,
  OPFS_SAB_CTRL_RC,
  OPFS_SAB_CTRL_STATE,
  OPFS_SAB_DATA_OFFSET,
  OPFS_SAB_OFFSET_U64_INDEX,
  OPFS_SAB_OP_FLUSH,
  OPFS_SAB_OP_GET_STATS,
  OPFS_SAB_OP_READ,
  OPFS_SAB_OP_WRITE,
  OPFS_SAB_STATE_CLOSED,
  OPFS_SAB_STATE_IDLE,
  OPFS_SAB_STATE_REQ,
  OPFS_SAB_STATE_RESP,
  OPFS_SAB_STATE_SHUTDOWN,
  ReadOnlyLocalFileDisk,
  createHttpRangeBaseReader,
  createLocalFileBaseReader,
  openOpfsSyncDisk,
} from "./opfs-sync-disk.js";

const textEncoder = new TextEncoder();

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg || msg.type !== "init") return;

  let disk = null;
  let ctrl = null;
  try {
    if (msg.diskFile && msg.readOnly && msg.directLocalFile) {
      disk = new ReadOnlyLocalFileDisk(msg.diskFile);
    } else {
      const baseReader = msg.diskFile
        ? createLocalFileBaseReader(msg.diskFile)
        : msg.diskUrl
          ? createHttpRangeBaseReader(msg.diskUrl, msg.totalBytes)
          : null;
      disk = await openOpfsSyncDisk({
        fileName: msg.fileName,
        totalBytes: msg.totalBytes,
        readOnly: Boolean(msg.readOnly),
        baseReader,
        reset: Boolean(msg.reset),
      });
    }
    const sab = msg.diskSab;
    ctrl = new Int32Array(sab, 0, 8);
    const args64 = new BigUint64Array(sab, 0, 8);
    const data = new Uint8Array(sab, OPFS_SAB_DATA_OFFSET);
    Atomics.store(ctrl, OPFS_SAB_CTRL_LOCK, 0);
    Atomics.store(ctrl, OPFS_SAB_CTRL_STATE, OPFS_SAB_STATE_IDLE);
    self.postMessage({ type: "ready" });

    while (true) {
      Atomics.wait(ctrl, OPFS_SAB_CTRL_STATE, OPFS_SAB_STATE_IDLE);
      const state = Atomics.load(ctrl, OPFS_SAB_CTRL_STATE);
      if (state === OPFS_SAB_STATE_SHUTDOWN) {
        break;
      }
      if (state !== OPFS_SAB_STATE_REQ) {
        continue;
      }
      const op = Atomics.load(ctrl, OPFS_SAB_CTRL_OP);
      const len = Atomics.load(ctrl, OPFS_SAB_CTRL_LEN) >>> 0;
      const offset = Number(Atomics.load(args64, OPFS_SAB_OFFSET_U64_INDEX));
      let rc = -1;
      try {
        if (op === OPFS_SAB_OP_READ) {
          rc = disk.readIntoUint8Array(offset, data, Math.min(len, data.byteLength));
        } else if (op === OPFS_SAB_OP_WRITE) {
          rc = disk.writeFromUint8Array(offset, data, Math.min(len, data.byteLength));
        } else if (op === OPFS_SAB_OP_FLUSH) {
          rc = disk.flush();
        } else if (op === OPFS_SAB_OP_GET_STATS) {
          const encoded = textEncoder.encode(JSON.stringify(disk.getStats()));
          const n = Math.min(encoded.byteLength, data.byteLength);
          data.set(encoded.subarray(0, n), 0);
          Atomics.store(ctrl, OPFS_SAB_CTRL_LEN, n);
          rc = 0;
        }
      } catch {
        rc = -9;
      }
      Atomics.store(ctrl, OPFS_SAB_CTRL_RC, rc | 0);
      Atomics.compareExchange(ctrl, OPFS_SAB_CTRL_STATE, OPFS_SAB_STATE_REQ, OPFS_SAB_STATE_RESP);
      Atomics.notify(ctrl, OPFS_SAB_CTRL_STATE, Infinity);
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      message: err instanceof Error ? err.message : String(err),
    });
  } finally {
    if (disk) {
      disk.close();
    }
    if (ctrl) {
      Atomics.store(ctrl, OPFS_SAB_CTRL_STATE, OPFS_SAB_STATE_CLOSED);
      Atomics.notify(ctrl, OPFS_SAB_CTRL_STATE, Infinity);
    }
    try {
      self.close();
    } catch {
      // Ignore worker close errors.
    }
  }
};
