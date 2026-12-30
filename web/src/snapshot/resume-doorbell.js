/**
 * SharedArrayBuffer + Atomics instant-resume doorbell for warm secondary vCPU workers.
 *
 * Eliminates cold Web Worker respawn, Wasm64 re-instantiation, stack/TLS reallocation,
 * and indirect table regrowth when switching Fork Tree branches or restoring snapshots
 * in-place with an unchanged vCPU topology.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

export const DOORBELL_CMD_RUN = 0;
export const DOORBELL_CMD_PARK = 1;
export const DOORBELL_CMD_SHUTDOWN = 2;

// Cache-line-separated Int32 indices (16 i32 = 64 bytes per cache line).
export const DOORBELL_IDX_CMD = 0;
export const DOORBELL_IDX_EPOCH = 16;
export const DOORBELL_IDX_GENERATION = 32;
export const DOORBELL_IDX_ACTIVE_CPUS = 48;
export const DOORBELL_IDX_PARKED_MASK = 64;
export const DOORBELL_IDX_READY_MASK = 80;
export const DOORBELL_SAB_BYTES = 512;

function isSharedArrayBuffer(value) {
  return typeof SharedArrayBuffer === "function" && value instanceof SharedArrayBuffer;
}

export function supportsResumeDoorbell() {
  return typeof SharedArrayBuffer === "function" && typeof Atomics === "object";
}

/**
 * Primary-worker (vCPU 0) coordinator for warm secondary vCPU park/resume handoffs.
 */
export class ResumeDoorbellHost {
  constructor(sabOverride = null) {
    this.sab = isSharedArrayBuffer(sabOverride)
      ? sabOverride
      : supportsResumeDoorbell()
        ? new SharedArrayBuffer(DOORBELL_SAB_BYTES)
        : null;
    this.i32 = this.sab ? new Int32Array(this.sab) : null;
    this.lastWakeLatencyMs = 0;
  }

  get buffer() {
    return this.sab;
  }

  isAvailable() {
    return Boolean(this.i32);
  }

  resetForFreshSpawn(generation, activeVcpus) {
    if (!this.i32) return;
    Atomics.store(this.i32, DOORBELL_IDX_CMD, DOORBELL_CMD_RUN);
    Atomics.store(this.i32, DOORBELL_IDX_GENERATION, generation | 0);
    Atomics.store(this.i32, DOORBELL_IDX_ACTIVE_CPUS, activeVcpus | 0);
    Atomics.store(this.i32, DOORBELL_IDX_PARKED_MASK, 0);
    Atomics.store(this.i32, DOORBELL_IDX_READY_MASK, 0);
    Atomics.add(this.i32, DOORBELL_IDX_EPOCH, 1);
    Atomics.notify(this.i32, DOORBELL_IDX_EPOCH);
  }

  /**
   * Command all active secondary workers to exit `vm_smp_worker_step`, drop their
   * `Arc<SmpMachine>` + Kirito table slots, and park at the doorbell awaiting the next
   * generation without terminating or losing their warm Wasm instance.
   */
  async parkWorkers({
    secondaryMask,
    stopVmFn,
    getActiveWorkersFn,
    timeoutMs = 1500,
  }) {
    if (!this.i32 || secondaryMask === 0) return true;

    Atomics.store(this.i32, DOORBELL_IDX_PARKED_MASK, 0);
    Atomics.store(this.i32, DOORBELL_IDX_READY_MASK, 0);
    Atomics.store(this.i32, DOORBELL_IDX_CMD, DOORBELL_CMD_PARK);
    Atomics.add(this.i32, DOORBELL_IDX_EPOCH, 1);
    Atomics.notify(this.i32, DOORBELL_IDX_EPOCH);

    if (typeof stopVmFn === "function") {
      stopVmFn();
    }

    const mask = secondaryMask >>> 0;
    const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());
    const deadline = now() + timeoutMs;

    while (now() < deadline) {
      const parked = Atomics.load(this.i32, DOORBELL_IDX_PARKED_MASK) >>> 0;
      const activeRust = typeof getActiveWorkersFn === "function" ? getActiveWorkersFn() >>> 0 : 0;
      if ((parked & mask) === mask && activeRust === 0) {
        return true;
      }
      if (typeof Atomics.waitAsync === "function" && (parked & mask) !== mask) {
        const res = Atomics.waitAsync(this.i32, DOORBELL_IDX_PARKED_MASK, parked | 0, 5);
        if (res.async) {
          await res.value;
          continue;
        }
      }
      await new Promise((r) => setTimeout(r, 1));
    }
    const finalParked = Atomics.load(this.i32, DOORBELL_IDX_PARKED_MASK) >>> 0;
    const finalActive = typeof getActiveWorkersFn === "function" ? getActiveWorkersFn() >>> 0 : 0;
    return (finalParked & mask) === mask && finalActive === 0;
  }

  /**
   * Wake all parked warm secondary workers via `Atomics.store` + `Atomics.notify`
   * to attach immediately to `generation`, returning `{ ok, wakeLatencyMs }`.
   */
  async wakeForGeneration({ generation, activeVcpus, secondaryMask, timeoutMs = 500 }) {
    if (!this.i32 || secondaryMask === 0) {
      this.lastWakeLatencyMs = 0;
      return { ok: true, wakeLatencyMs: 0 };
    }

    const mask = secondaryMask >>> 0;
    const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());
    const t0 = now();

    Atomics.store(this.i32, DOORBELL_IDX_READY_MASK, 0);
    Atomics.store(this.i32, DOORBELL_IDX_GENERATION, generation | 0);
    Atomics.store(this.i32, DOORBELL_IDX_ACTIVE_CPUS, activeVcpus | 0);
    Atomics.store(this.i32, DOORBELL_IDX_CMD, DOORBELL_CMD_RUN);
    Atomics.add(this.i32, DOORBELL_IDX_EPOCH, 1);
    Atomics.notify(this.i32, DOORBELL_IDX_EPOCH);

    const deadline = t0 + timeoutMs;
    while (now() < deadline) {
      const ready = Atomics.load(this.i32, DOORBELL_IDX_READY_MASK) >>> 0;
      if ((ready & mask) === mask) {
        const wakeLatencyMs = Math.max(0, now() - t0);
        this.lastWakeLatencyMs = wakeLatencyMs;
        return { ok: true, wakeLatencyMs };
      }
      if (typeof Atomics.waitAsync === "function") {
        const res = Atomics.waitAsync(this.i32, DOORBELL_IDX_READY_MASK, ready | 0, 5);
        if (res.async) {
          await res.value;
          continue;
        }
      }
      await new Promise((r) => setTimeout(r, 0));
    }

    const finalReady = Atomics.load(this.i32, DOORBELL_IDX_READY_MASK) >>> 0;
    const wakeLatencyMs = Math.max(0, now() - t0);
    this.lastWakeLatencyMs = wakeLatencyMs;
    return { ok: (finalReady & mask) === mask, wakeLatencyMs };
  }

  /**
   * Permanently wake and shut down any parked workers during full teardown or topology change.
   */
  shutdown() {
    if (!this.i32) return;
    Atomics.store(this.i32, DOORBELL_IDX_CMD, DOORBELL_CMD_SHUTDOWN);
    Atomics.add(this.i32, DOORBELL_IDX_EPOCH, 1);
    Atomics.notify(this.i32, DOORBELL_IDX_EPOCH);
  }
}

/**
 * Secondary-worker client attached to the shared doorbell SAB inside `smp-worker.js`.
 */
export class ResumeDoorbellWorker {
  constructor(sab, vcpuId) {
    this.i32 = isSharedArrayBuffer(sab) ? new Int32Array(sab) : null;
    this.vcpuId = vcpuId >>> 0;
    this.bit = 1 << this.vcpuId;
  }

  isAvailable() {
    return Boolean(this.i32);
  }

  currentCommand() {
    if (!this.i32) return DOORBELL_CMD_SHUTDOWN;
    return Atomics.load(this.i32, DOORBELL_IDX_CMD) | 0;
  }

  /**
   * Signal parked, wait with zero CPU burn on `DOORBELL_IDX_EPOCH`, and return
   * either `{ action: "run", generation, activeVcpus }` or `{ action: "shutdown" }`.
   */
  async parkAndWaitNextGeneration(isStoppedFn) {
    if (!this.i32) {
      return { action: "shutdown" };
    }

    Atomics.or(this.i32, DOORBELL_IDX_PARKED_MASK, this.bit);
    Atomics.notify(this.i32, DOORBELL_IDX_PARKED_MASK);

    for (;;) {
      if (typeof isStoppedFn === "function" && isStoppedFn()) {
        return { action: "shutdown" };
      }
      const epochBefore = Atomics.load(this.i32, DOORBELL_IDX_EPOCH);
      const cmd = Atomics.load(this.i32, DOORBELL_IDX_CMD) | 0;
      if (cmd === DOORBELL_CMD_SHUTDOWN) {
        return { action: "shutdown" };
      }
      if (cmd === DOORBELL_CMD_PARK) {
        // Re-assert our parked bit if the host issued a fresh parkWorkers() clearing PARKED_MASK.
        if (((Atomics.load(this.i32, DOORBELL_IDX_PARKED_MASK) >>> 0) & this.bit) === 0) {
          Atomics.or(this.i32, DOORBELL_IDX_PARKED_MASK, this.bit);
          Atomics.notify(this.i32, DOORBELL_IDX_PARKED_MASK);
        }
      }
      if (cmd === DOORBELL_CMD_RUN) {
        const generation = Atomics.load(this.i32, DOORBELL_IDX_GENERATION) >>> 0;
        const activeVcpus = Atomics.load(this.i32, DOORBELL_IDX_ACTIVE_CPUS) >>> 0;
        if (this.vcpuId >= activeVcpus || generation === 0) {
          return { action: "shutdown" };
        }
        Atomics.and(this.i32, DOORBELL_IDX_PARKED_MASK, ~this.bit);
        Atomics.or(this.i32, DOORBELL_IDX_READY_MASK, this.bit);
        Atomics.notify(this.i32, DOORBELL_IDX_READY_MASK);
        return { action: "run", generation, activeVcpus };
      }
      if (typeof Atomics.waitAsync === "function") {
        const res = Atomics.waitAsync(this.i32, DOORBELL_IDX_EPOCH, epochBefore, 250);
        if (res.async) {
          await res.value;
        }
      } else {
        Atomics.wait(this.i32, DOORBELL_IDX_EPOCH, epochBefore, 50);
        await new Promise((r) => setTimeout(r, 0));
      }
    }
  }
}
