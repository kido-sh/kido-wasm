/* Guest stepping loop, idle/visibility pacing, console I/O, and periodic telemetry. */

import { INITIAL_WISP_CREDITS, LocalKlMirrorHandler, encodeWispContinue } from "../kl-mirror.js";
import { normalizeColdAutoCommand } from "../mips-hud.js";
import { toPtr } from "../wasm64-abi.js";
import {
  cancelPendingJitCompiles,
  drainReadyCompiledJitUnits,
  hasReadyCompiledJitUnits,
  pollJitRuntime,
  setJitResultsReadyHook,
} from "./jit-compiler.js";
import {
  drainMetalInputToWasm,
  emitGpuSurfaceState,
  notifyMetalIdleWaiters,
  processPendingMetalRequests,
  pushInputBytesToWasm,
} from "./metal-host.js";
import {
  BATCH_INSNS_INITIAL,
  BATCH_INSNS_MAX,
  BATCH_INSNS_MIN,
  EXIT_WFI_IDLE,
  HIDDEN_IDLE_MAX_MS,
  HIDDEN_IDLE_MIN_MS,
  IDLE_FALLBACK_MS,
  IDLE_JIT_QUIET_MS,
  IDLE_MAX_MS,
  IDLE_STATS_MS,
  INTERACTIVE_BURST_BATCHES,
  JIT_RESUME_INSNS,
  METAL_HOT_POLL_MS,
  SMP_IDLE_MIPS,
  SMP_RESUME_MIPS,
  STATS_INTERVAL_MS,
  TARGET_BATCH_MS,
  copyIntoWasm,
  disposeSnapshotCodecPool,
  readCpuDiagnostics,
  readJitStats,
  readStats,
  st,
  textEncoder,
} from "./state.js";
import {
  parkSecondaryWorkersForFastRestore,
  readSmpTelemetry,
  teardownSecondaryWorkersAsync,
} from "./wasm-runtime.js";
import {
  connectWisp,
  disconnectWisp,
  drainWispTx,
  getStreamRxRoom,
  pollNetworkClock,
  pushWispFrameToWasm,
} from "./wisp-net.js";

export const stepChannel = typeof MessageChannel === "function" ? new MessageChannel() : null;

if (stepChannel) {
  stepChannel.port1.onmessage = (ev) => {
    if (ev.data !== st.stepGen) return;
    st.stepPendingKind = 0;
    pumpStep();
  };
}

export function clearColdAutoCommand() {
  if (st.pendingColdAutoCommand?.timer != null) {
    clearTimeout(st.pendingColdAutoCommand.timer);
  }
  st.pendingColdAutoCommand = null;
  st.coldAutoCommandDecoder = null;
}

export function pushConsoleInputBytes(bytes) {
  if (!st.running || !st.wasmExports || !bytes || bytes.byteLength === 0) return false;
  if (st.stepInFlight || st.pausedForSnapshot) {
    st.pendingConsoleInputChunks.push(new Uint8Array(bytes));
    st.interactiveBurstRemaining = INTERACTIVE_BURST_BATCHES;
    st.idleSinceMs = 0;
    st.idleBurstInsns = 0;
    return true;
  }
  let ptr = 0;
  try {
    ptr = copyIntoWasm(bytes);
    st.wasmExports.vm_push_console_input(ptr, bytes.byteLength);
  } finally {
    if (ptr) {
      st.wasmExports.wasm_dealloc(ptr, bytes.byteLength);
    }
  }
  st.interactiveBurstRemaining = INTERACTIVE_BURST_BATCHES;
  st.idleSinceMs = 0;
  st.idleBurstInsns = 0;
  setJitCompilePaused(false);
  wakeFromIdle();
  return true;
}

const MAX_PENDING_VIRTIO_INPUT_EVENTS = 2048;

export function pushVirtioInputEvent(ev) {
  if (!st.wasmExports || !ev) return false;
  if (st.stepInFlight || st.pausedForSnapshot) {
    const q = st.pendingVirtioInputEvents;
    // Coalesce consecutive button-less absolute pointer moves while paused.
    if (
      ev.kind === "pointer" &&
      ev.buttonCode === 0 &&
      q.length > 0 &&
      q[q.length - 1].kind === "pointer" &&
      q[q.length - 1].buttonCode === 0
    ) {
      q[q.length - 1] = ev;
      return true;
    }
    if (q.length < MAX_PENDING_VIRTIO_INPUT_EVENTS) {
      q.push(ev);
    } else {
      // Never drop key/button releases (prevents stuck keys or buttons after snapshot save).
      const isRelease =
        (ev.kind === "key" && ev.pressed === 0) ||
        (ev.kind === "pointer" && ev.buttonCode !== 0 && ev.buttonState === 0);
      if (isRelease) {
        const dropIdx = q.findIndex((e) => e.kind === "pointer" && e.buttonCode === 0);
        if (dropIdx >= 0) {
          q.splice(dropIdx, 1);
        } else {
          const nonRelIdx = q.findIndex(
            (e) =>
              !(e.kind === "key" && e.pressed === 0) &&
              !(e.kind === "pointer" && e.buttonCode !== 0 && e.buttonState === 0),
          );
          q.splice(nonRelIdx >= 0 ? nonRelIdx : 0, 1);
        }
        q.push(ev);
      }
    }
    return true;
  }
  if (ev.kind === "key") {
    if (!st.wasmExports.vm_virtio_input_key) return false;
    st.wasmExports.vm_virtio_input_key(ev.linuxCode >>> 0, ev.pressed >>> 0);
    st.ramfbPresenter?.noteInput(performance.now());
    st.interactiveBurstRemaining = INTERACTIVE_BURST_BATCHES;
    st.idleSinceMs = 0;
    setJitCompilePaused(false);
    wakeFromIdle();
    return true;
  }
  if (ev.kind === "pointer") {
    if (!st.wasmExports.vm_virtio_input_pointer_abs) return false;
    st.wasmExports.vm_virtio_input_pointer_abs(
      ev.xAbs >>> 0,
      ev.yAbs >>> 0,
      ev.buttonCode >>> 0,
      ev.buttonState ? 1 : 0,
    );
    st.ramfbPresenter?.noteInput(performance.now());
    if (ev.buttonCode !== 0 || st.lastIdle) {
      st.interactiveBurstRemaining = INTERACTIVE_BURST_BATCHES;
    }
    st.idleSinceMs = 0;
    setJitCompilePaused(false);
    wakeFromIdle();
    return true;
  }
  if (ev.kind === "scroll") {
    if (!st.wasmExports.vm_virtio_input_scroll) return false;
    st.wasmExports.vm_virtio_input_scroll(ev.dx | 0, ev.dy | 0);
    st.ramfbPresenter?.noteInput(performance.now());
    st.interactiveBurstRemaining = INTERACTIVE_BURST_BATCHES;
    st.idleSinceMs = 0;
    setJitCompilePaused(false);
    wakeFromIdle();
    return true;
  }
  return false;
}

export function flushPendingIngressToWasm() {
  if (st.stepInFlight || st.pausedForSnapshot || !st.wasmExports) return;
  if (st.pendingVisibilitySync) {
    st.pendingVisibilitySync = false;
    st.wasmExports.vm_smp_set_hidden?.(st.pageHidden ? 1 : 0);
    if (!st.pageHidden && st.running) {
      pollNetworkClock(performance.now(), true);
      st.wasmExports.vm_smp_wake_all?.();
      wakeFromIdle();
      scheduleStatsTick(STATS_INTERVAL_MS);
    }
  }
  if (st.pendingConsoleInputChunks.length > 0) {
    const chunks = st.pendingConsoleInputChunks.splice(0);
    for (const chunk of chunks) {
      pushConsoleInputBytes(chunk);
    }
  }
  if (st.pendingWispIngressFrames.length > 0) {
    const frames = st.pendingWispIngressFrames.splice(0);
    for (const frame of frames) {
      pushWispFrameToWasm(frame);
    }
  }
  if (st.pendingGpuInputChunks.length > 0) {
    const batches = st.pendingGpuInputChunks.splice(0);
    for (const batch of batches) {
      pushInputBytesToWasm(batch);
    }
  }
  if (st.pendingVirtioInputEvents.length > 0) {
    const events = st.pendingVirtioInputEvents.splice(0);
    for (const ev of events) {
      pushVirtioInputEvent(ev);
    }
  }
}

export function armColdAutoCommand(coldBoot, expectedBootGen) {
  clearColdAutoCommand();
  const cfg = normalizeColdAutoCommand(coldBoot);
  if (!cfg) return;
  st.coldAutoCommandDecoder = new TextDecoder("utf-8", { fatal: false });
  st.pendingColdAutoCommand = {
    command: cfg.command,
    wait: cfg.wait,
    bootGen: expectedBootGen,
    buf: "",
    matched: false,
    sent: false,
    timer: null,
  };
}

export function observeConsoleForAutoCommand(bytes) {
  const pending = st.pendingColdAutoCommand;
  if (!pending || pending.matched || pending.sent || !st.coldAutoCommandDecoder) return;
  const text = st.coldAutoCommandDecoder.decode(bytes, { stream: true });
  if (!text) return;
  pending.buf = (pending.buf + text).slice(-512);
  if (pending.buf.includes(pending.wait)) {
    pending.matched = true;
    const expectedGen = pending.bootGen;
    pending.timer = setTimeout(() => {
      if (
        !st.pendingColdAutoCommand ||
        st.pendingColdAutoCommand !== pending ||
        pending.sent ||
        expectedGen !== st.metalBootGen ||
        !st.running ||
        !st.wasmExports
      ) {
        return;
      }
      pending.sent = true;
      pending.timer = null;
      pushConsoleInputBytes(textEncoder.encode(`${pending.command}\n`));
      clearColdAutoCommand();
    }, 60);
  }
}

export function drainConsole() {
  const len = toPtr(st.wasmExports.vm_drain_console());
  if (len > 0) {
    const ptr = toPtr(st.wasmExports.vm_console_ptr());
    if (!ptr) return;
    const copy = new Uint8Array(len);
    copy.set(new Uint8Array(st.wasmMemory.buffer, ptr, len));
    if (st.pendingColdAutoCommand && !st.pendingColdAutoCommand.matched) {
      observeConsoleForAutoCommand(copy);
    }
    self.postMessage({ type: "console", data: copy }, [copy.buffer]);
  }
}

export function notifyStepIdleWaiters() {
  if (st.stepIdleWaiters.length === 0) return;
  const waiters = st.stepIdleWaiters.splice(0);
  for (const resolve of waiters) {
    resolve();
  }
}

export function waitForStepIdle(timeoutMs = 5000) {
  if (!st.stepInFlight) return Promise.resolve(true);
  return new Promise((resolve) => {
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      st.stepIdleWaiters = st.stepIdleWaiters.filter((fn) => fn !== onIdle);
      resolve(!st.stepInFlight);
    }, timeoutMs);
    const onIdle = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(!st.stepInFlight);
    };
    st.stepIdleWaiters.push(onIdle);
  });
}

export function waitForMetalPumpIdle(timeoutMs) {
  const waitMetal = !st.metalPumping
    ? Promise.resolve(true)
    : new Promise((resolve) => {
        let settled = false;
        const timer = setTimeout(() => {
          if (settled) return;
          settled = true;
          st.metalIdleWaiters = st.metalIdleWaiters.filter((fn) => fn !== onIdle);
          resolve(!st.metalPumping);
        }, timeoutMs);
        const onIdle = () => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          resolve(!st.metalPumping);
        };
        st.metalIdleWaiters.push(onIdle);
      });
  if (!st.stepInFlight) return waitMetal;
  return Promise.all([waitMetal, waitForStepIdle(timeoutMs)]).then(([a, b]) => Boolean(a && b));
}

export function getSharedFutexView() {
  if (!st.wasmMemory || !(st.wasmMemory.buffer instanceof SharedArrayBuffer)) {
    return null;
  }
  if (st.cachedFutexBuf !== st.wasmMemory.buffer) {
    st.cachedFutexBuf = st.wasmMemory.buffer;
    st.cachedFutexI32 = new Int32Array(st.cachedFutexBuf);
  }
  return st.cachedFutexI32;
}

export function stopStatsTimer() {
  if (st.statsTimer !== null) {
    clearTimeout(st.statsTimer);
    st.statsTimer = null;
  }
}

export function scheduleStatsTick(delayMs = STATS_INTERVAL_MS) {
  stopStatsTimer();
  if (!st.running || st.pageHidden) return;
  const clamped = Math.max(STATS_INTERVAL_MS, Math.round(delayMs));
  st.statsTimer = setTimeout(() => {
    st.statsTimer = null;
    if (!st.running || st.pageHidden) return;
    if (st.stepInFlight) {
      scheduleStatsTick(STATS_INTERVAL_MS);
      return;
    }
    const isIdleNow = emitStats(performance.now());
    scheduleStatsTick(isIdleNow ? IDLE_STATS_MS : STATS_INTERVAL_MS);
  }, clamped);
}

export function setJitCompilePaused(paused) {
  const next = Boolean(paused);
  if (next === st.jitCompilePaused) return;
  st.jitCompilePaused = next;
  if (!st.stepInFlight) {
    st.wasmExports?.vm_jit_set_compile_paused?.(next ? 1 : 0);
  }
}

export function setPageVisibility(hidden) {
  const next = Boolean(hidden);
  if (next === st.pageHidden) return;
  st.pageHidden = next;
  for (const sw of st.secondaryWorkers) {
    sw.worker.postMessage({ type: "visibility", hidden: st.pageHidden });
  }
  st.metalBridge?.setDisplayHidden?.(st.pageHidden);
  if (st.pausedForSnapshot) {
    st.pendingVisibilitySync = true;
    if (st.pageHidden) {
      stopStatsTimer();
    }
    return;
  }
  if (!st.stepInFlight) {
    st.wasmExports?.vm_smp_set_hidden?.(st.pageHidden ? 1 : 0);
  }
  if (st.pageHidden) {
    stopStatsTimer();
    if (st.lastIdle) {
      setJitCompilePaused(true);
    }
  } else if (st.running) {
    if (!st.stepInFlight) {
      pollNetworkClock(performance.now(), true);
    }
    if (
      st.wispUrl &&
      (!st.wispSocket || st.wispSocket.readyState === WebSocket.CLOSED)
    ) {
      connectWisp(st.wispUrl);
    }
    if (!st.stepInFlight) {
      st.wasmExports?.vm_smp_wake_all?.();
      wakeFromIdle();
      const isIdleNow = emitStats(performance.now(), true);
      scheduleStatsTick(isIdleNow ? IDLE_STATS_MS : STATS_INTERVAL_MS);
    } else {
      scheduleStatsTick(STATS_INTERVAL_MS);
    }
  }
}

export function cancelScheduledStep() {
  st.stepGen++;
  const wasWaitAsync = st.waitAsyncActive || st.stepPendingKind === 3;
  st.stepPendingKind = 0;
  st.waitAsyncActive = false;
  if (st.stepTimer !== null) {
    clearTimeout(st.stepTimer);
    st.stepTimer = null;
  }
  if (wasWaitAsync) {
    st.wasmExports?.vm_smp_wake_vcpu0?.();
  }
}

export function scheduleNextStep(idle, delayOverrideMs) {
  if (!st.running || st.pausedForSnapshot || st.metalPumping || st.stepInFlight) return;
  if (st.stepPendingKind !== 0) return;
  const gen = ++st.stepGen;
  if (!idle && stepChannel) {
    st.stepPendingKind = 2;
    stepChannel.port2.postMessage(gen);
    return;
  }
  const maxDelay = st.pageHidden ? HIDDEN_IDLE_MAX_MS : IDLE_MAX_MS;
  const delay = idle
    ? Math.max(1, Math.min(maxDelay, Math.round(delayOverrideMs ?? st.lastIdleDelayMs ?? 16)))
    : 0;
  if (
    idle &&
    st.wasmIsSmp &&
    st.activeVcpus > 1 &&
    typeof Atomics === "object" &&
    typeof Atomics.waitAsync === "function" &&
    st.wasmExports?.vm_smp_wake_futex_ptr &&
    st.wasmExports?.vm_smp_vcpu0_idle_seq
  ) {
    const seq = st.wasmExports.vm_smp_vcpu0_idle_seq();
    if (seq < 0) {
      if (stepChannel) {
        st.stepPendingKind = 2;
        stepChannel.port2.postMessage(gen);
      } else {
        st.stepPendingKind = 1;
        st.stepTimer = setTimeout(() => {
          st.stepTimer = null;
          if (gen !== st.stepGen) return;
          st.stepPendingKind = 0;
          pumpStep();
        }, 0);
      }
      return;
    }
    const futexPtr = toPtr(st.wasmExports.vm_smp_wake_futex_ptr());
    const i32 = futexPtr && st.wasmMemory ? new Int32Array(st.wasmMemory.buffer, futexPtr, 1) : null;
    if (i32) {
      const res = Atomics.waitAsync(i32, 0, seq | 0, delay);
      if (!res.async) {
        if (stepChannel) {
          st.stepPendingKind = 2;
          stepChannel.port2.postMessage(gen);
        } else {
          st.stepPendingKind = 1;
          st.stepTimer = setTimeout(() => {
            st.stepTimer = null;
            if (gen !== st.stepGen) return;
            st.stepPendingKind = 0;
            pumpStep();
          }, 0);
        }
        return;
      }
      st.stepPendingKind = 3;
      st.waitAsyncActive = true;
      const onWake = () => {
        if (gen !== st.stepGen) return;
        st.waitAsyncActive = false;
        st.stepPendingKind = 0;
        pumpStep();
      };
      res.value.then(onWake, onWake);
      return;
    }
  }
  st.stepPendingKind = 1;
  st.stepTimer = setTimeout(() => {
    st.stepTimer = null;
    if (gen !== st.stepGen) return;
    st.stepPendingKind = 0;
    pumpStep();
  }, delay);
}

export function stopLoop({ preserveWarmWorkers = false, disposeCodecPool = false } = {}) {
  st.running = false;
  st.pausedForSnapshot = false;
  st.idleSinceMs = 0;
  st.idleBurstInsns = 0;
  st.lastRawTotalMips = 0;
  st.hasSampledStats = false;
  setJitCompilePaused(false);
  clearColdAutoCommand();
  st.metalBootGen++;
  const stopBootGen = st.metalBootGen;
  const teardownPromise = preserveWarmWorkers
    ? parkSecondaryWorkersForFastRestore(stopBootGen)
    : teardownSecondaryWorkersAsync(true);
  if (disposeCodecPool) {
    disposeSnapshotCodecPool();
  }
  st.prevPerCpuInsns.fill(0n);
  st.prevSmpStatsTimeMs = 0;
  st.lastPerCpuMips = [0];
  st.lastPerCpuStates = [0];
  st.lastIdleStatsSig = "";
  cancelPendingJitCompiles();
  st.uefiMode = false;
  st.ramfbPresenter?.reset();
  if (st.activeMetalSurfaces.size > 0) {
    st.activeMetalSurfaces.clear();
    st.metalSurfaceGen++;
    emitGpuSurfaceState(false);
  }
  st.metalPumping = false;
  st.lastMetalRpcMs = 0;
  notifyMetalIdleWaiters();
  st.metalLastResetGen = 0n;
  st.metalBridge?.reset();
  if (st.klMirrorHandler) {
    st.klMirrorHandler.abortAll();
    st.klMirrorHandler = null;
  }
  disconnectWisp();
  if (st.wasmExports && st.wasmExports.vm_net_set_connected) {
    st.wasmExports.vm_net_set_connected(0);
  }
  cancelScheduledStep();
  stopStatsTimer();
  st.pendingConsoleInputChunks.length = 0;
  st.pendingWispIngressFrames.length = 0;
  st.pendingGpuInputChunks.length = 0;
  st.pendingVirtioInputEvents.length = 0;
  st.pendingVisibilitySync = false;
  if (st.stepInFlight) {
    return Promise.all([teardownPromise, waitForStepIdle(5000)]);
  }
  return teardownPromise;
}

export function wakeFromIdle() {
  if (
    st.running &&
    !st.pausedForSnapshot &&
    !st.metalPumping &&
    !st.stepInFlight &&
    (st.lastIdle || st.stepPendingKind === 1 || st.stepPendingKind === 3)
  ) {
    cancelScheduledStep();
    scheduleNextStep(false);
  }
}

setJitResultsReadyHook(wakeFromIdle);

export function pumpStep() {
  if (!st.running || st.pausedForSnapshot || !st.wasmExports || st.metalPumping || st.stepInFlight) return;
  flushPendingIngressToWasm();
  drainMetalInputToWasm();
  if (hasReadyCompiledJitUnits()) {
    drainReadyCompiledJitUnits();
  }
  const t0 = performance.now();
  const baseBudget =
    st.interactiveBurstRemaining > 0 ? BATCH_INSNS_INITIAL : st.currentBatchInsns;
  const inflightCap = st.jitOffVcpuActive ? 1_000_000 : 250_000;
  const batchBudget =
    st.jitInFlightPages.size > 0 ? Math.min(baseBudget, inflightCap) : baseBudget;
  if (st.interactiveBurstRemaining > 0) {
    st.interactiveBurstRemaining--;
  }

  const handleStepError = (err, expectedBootGen) => {
    if (expectedBootGen !== st.metalBootGen || !st.running) return;
    stopLoop();
    self.postMessage({
      type: "error",
      message: err instanceof Error ? err.message : String(err),
    });
  };

  const myBootGen = st.metalBootGen;
  const needsJspiStep = Boolean(st.diskBaseUrl || st.ramBaseUrl);
  if (st.jspiEnabled && needsJspiStep && (st.wasmStepBatchWithTimeAsync || st.wasmStepBatchAsync)) {
    st.stepInFlight = true;
    const p = st.wasmStepBatchWithTimeAsync
      ? st.wasmStepBatchWithTimeAsync(batchBudget >>> 0, t0 * 1e6)
      : st.wasmStepBatchAsync(batchBudget >>> 0);
    p.then(
      (rawExecuted) => {
        st.stepInFlight = false;
        notifyStepIdleWaiters();
        if (myBootGen !== st.metalBootGen || !st.running || !st.wasmExports) return;
        flushPendingIngressToWasm();
        finishPumpStep(rawExecuted >>> 0, t0, batchBudget);
      },
      (err) => {
        st.stepInFlight = false;
        notifyStepIdleWaiters();
        handleStepError(err, myBootGen);
      },
    );
    return;
  }

  let executed = 0;
  try {
    executed = st.wasmExports.vm_step_batch_with_time
      ? st.wasmExports.vm_step_batch_with_time(batchBudget >>> 0, t0 * 1e6) >>> 0
      : st.wasmExports.vm_step_batch(batchBudget >>> 0) >>> 0;
  } catch (err) {
    handleStepError(err, myBootGen);
    return;
  }
  finishPumpStep(executed, t0, batchBudget);
}

export function finishPumpStep(executed, t0, batchBudget) {
  if (!st.running || st.pausedForSnapshot || !st.wasmExports || st.metalPumping) return;
  const t1 = performance.now();
  const dt = t1 - t0;

  // Flush console TX first so interactive keystroke echo reaches the terminal with <1 ms latency.
  drainConsole();

  if (st.uefiMode && st.ramfbPresenter) {
    st.ramfbPresenter.poll(t1, false);
  }

  if (st.wasmExports.vm_net_drain_wisp) {
    pollNetworkClock(t1, false);
    drainWispTx();
    if (st.klMirrorHandler) {
      st.klMirrorHandler.notifyRxProgress();
    }
  }

  const vmStats = readStats();
  if (st.wasmExports?.vm_diag_undef_count || st.wasmExports?.vm_diag_unknown_sysreg_count) {
    const diag = readCpuDiagnostics(st.lastLoggedUndefCount, st.lastLoggedUnknownSysregCount);
    for (const entry of diag.undefs) {
      console.warn(
        `[kido-arm64] undefined instruction #${entry.index}: pc=${entry.pc} insn=${entry.insn}`,
      );
    }
    for (const entry of diag.unknownSysregs) {
      console.warn(
        `[kido-arm64] unknown sysreg #${entry.index}: ${entry.isWrite ? "MSR" : "MRS"} key=${entry.key} pc=${entry.pc}`,
      );
    }
    st.lastLoggedUndefCount = diag.undefCount;
    st.lastLoggedUnknownSysregCount = diag.unknownSysregCount;
  }
  const fetchedChunksNow = vmStats.fetchedChunks;
  const diskFetchedDuringBatch = fetchedChunksNow !== st.lastFetchedChunksCount;
  st.lastFetchedChunksCount = fetchedChunksNow;

  if (executed > 0 && dt > 0.05) {
    st.activeInsnsDelta += executed;
    st.activeTimeMs += dt;
  }
  st.lastIdle = vmStats.exitReason === EXIT_WFI_IDLE;
  const isSmpActiveNow = st.wasmIsSmp && st.activeVcpus > 1;
  const smpBusyNow = isSmpActiveNow && st.hasSampledStats && st.lastRawTotalMips >= SMP_IDLE_MIPS;
  const isQuietNow = executed < 250_000 && (!isSmpActiveNow ? st.lastIdle : !smpBusyNow);
  if (st.jitCompilePaused) {
    const resumeActive =
      executed >= 250_000 ||
      (isSmpActiveNow && st.hasSampledStats && st.lastRawTotalMips >= SMP_RESUME_MIPS);
    if (resumeActive) {
      st.idleBurstInsns += executed >= 250_000 ? executed : 100_000;
      if (st.idleBurstInsns >= JIT_RESUME_INSNS) {
        st.idleSinceMs = 0;
        st.idleBurstInsns = 0;
        setJitCompilePaused(false);
      }
    } else {
      st.idleBurstInsns = 0;
    }
  } else if (isQuietNow) {
    if (st.idleSinceMs === 0) {
      st.idleSinceMs = t1;
    }
    if (st.pageHidden || t1 - st.idleSinceMs >= IDLE_JIT_QUIET_MS) {
      st.idleBurstInsns = 0;
      setJitCompilePaused(true);
    }
  } else {
    st.idleSinceMs = 0;
    st.idleBurstInsns = 0;
  }
  pollJitRuntime(st.jitCompilePaused);

  // Safari WebKit prioritizes MessageChannel micro-loops over setInterval timers,
  // which can starve statsTimer during long 1-vCPU CPU bursts. Emit on elapsed wall
  // time directly so the live MIPS HUD stays responsive on Safari and Chrome alike.
  const statsCadence = st.lastIdle ? IDLE_STATS_MS : STATS_INTERVAL_MS;
  if (!st.pageHidden && t1 - st.lastStatsEmitMs >= statsCadence) {
    emitStats(t1);
  }

  if (
    !st.lastIdle &&
    !diskFetchedDuringBatch &&
    st.interactiveBurstRemaining === 0 &&
    executed >= batchBudget * 0.9
  ) {
    const effDt = Math.max(dt, 0.02);
    const ideal = Math.round((batchBudget * TARGET_BATCH_MS) / effDt);
    const smoothed =
      dt < 0.25
        ? Math.max(st.currentBatchInsns * 2, Math.round(st.currentBatchInsns * 0.5 + ideal * 0.5))
        : Math.round(st.currentBatchInsns * 0.7 + ideal * 0.3);
    st.currentBatchInsns = Math.max(BATCH_INSNS_MIN, Math.min(BATCH_INSNS_MAX, smoothed));
  }

  if (vmStats.halted) {
    stopLoop();
    self.postMessage({
      type: "halted",
      exitReason: vmStats.exitReason,
      pc: vmStats.pc,
      insnCount: vmStats.insnCount,
    });
    return;
  }

  if (st.wasmExports.vm_metal_reset_gen && st.metalLastResetGen !== 0n) {
    const curResetGen = st.wasmExports.vm_metal_reset_gen();
    if (curResetGen !== st.metalLastResetGen) {
      st.metalLastResetGen = curResetGen;
      st.metalBridge?.reset();
    }
  }

  if (st.wasmExports.vm_metal_has_pending_req && st.wasmExports.vm_metal_has_pending_req() !== 0) {
    st.idleSinceMs = 0;
    st.idleBurstInsns = 0;
    setJitCompilePaused(false);
    st.metalPumping = true;
    void processPendingMetalRequests(st.metalBootGen);
    return;
  }

  if (st.lastIdle) {
    const isSmpActive = st.wasmIsSmp && st.activeVcpus > 1;
    const metalHot =
      !st.pageHidden && isSmpActive && st.lastMetalRpcMs > 0 && t1 - st.lastMetalRpcMs < METAL_HOT_POLL_MS;
    if (metalHot) {
      scheduleNextStep(false);
    } else {
      const runningMask =
        isSmpActive && st.wasmExports.vm_smp_running_mask
          ? st.wasmExports.vm_smp_running_mask() >>> 0
          : 0;
      const allWfi = !isSmpActive || runningMask === 0;
      const deadlineNs = st.wasmExports.vm_next_timer_deadline_ns
        ? st.wasmExports.vm_next_timer_deadline_ns()
        : -1;
      if (st.pageHidden && allWfi) {
        const dlMs = deadlineNs >= 0 ? Math.ceil(deadlineNs / 1e6) : HIDDEN_IDLE_MAX_MS;
        st.lastIdleDelayMs = Math.max(HIDDEN_IDLE_MIN_MS, Math.min(HIDDEN_IDLE_MAX_MS, dlMs));
      } else {
        st.lastIdleDelayMs =
          deadlineNs >= 0
            ? Math.max(1, Math.min(IDLE_MAX_MS, Math.ceil(deadlineNs / 1e6)))
            : IDLE_FALLBACK_MS;
        if (st.uefiMode && !st.pageHidden && st.ramfbPresenter?.isActiveMotion(t1)) {
          st.lastIdleDelayMs = Math.min(st.lastIdleDelayMs, 16);
        }
      }
      scheduleNextStep(true, st.lastIdleDelayMs);
    }
  } else {
    scheduleNextStep(false);
  }
}

export function emitStats(nowMs = performance.now(), force = false) {
  if (!st.running || !st.wasmExports || st.stepInFlight) return st.lastIdle;
  pollNetworkClock(nowMs, false);
  if (st.pageHidden && !force) return st.lastIdle;
  let hadFreshActive = false;
  const elapsedStatsMs = Math.max(1, nowMs - st.lastStatsEmitMs);
  if (st.lastIdle && st.activeInsnsDelta > 0 && st.activeInsnsDelta / (elapsedStatsMs * 1000) < SMP_IDLE_MIPS) {
    st.activeInsnsDelta = 0;
    st.activeTimeMs = 0;
    st.lastMips = 0;
  } else if (st.activeTimeMs >= 10 && st.activeInsnsDelta > 0) {
    st.lastMips = st.activeInsnsDelta / (st.activeTimeMs * 1000);
    st.activeInsnsDelta = 0;
    st.activeTimeMs = 0;
    hadFreshActive = true;
  } else if (st.lastIdle && st.activeInsnsDelta === 0) {
    st.lastMips = 0;
  }
  const vmStats = readStats();
  const jst = readJitStats();
  const smp = readSmpTelemetry(nowMs);
  const numVcpus = smp ? smp.numVcpus : st.activeVcpus;
  const isSmpActive = Boolean(st.wasmIsSmp && numVcpus > 1);
  const singleMips = hadFreshActive ? st.lastMips : st.lastIdle ? 0 : st.lastMips;
  const totalMips = smp && isSmpActive ? smp.totalMips : singleMips;
  st.lastRawTotalMips = totalMips;
  st.hasSampledStats = true;
  const perCpuMips = smp && isSmpActive ? smp.perCpuMips : [singleMips];
  const perCpuStates = smp && isSmpActive ? smp.perCpuStates : [st.lastIdle && !hadFreshActive ? 3 : 2];
  const onlineMask = smp && isSmpActive ? smp.onlineMask : 1;
  const runningMask = smp && isSmpActive ? smp.runningMask : st.lastIdle && !hadFreshActive ? 0 : 1;
  const allIdle = isSmpActive
    ? totalMips < SMP_IDLE_MIPS && (runningMask === 0 || st.lastIdle)
    : st.lastIdle && !hadFreshActive;
  const displayTotalMips = allIdle ? 0 : totalMips;
  const displayPerCpuMips = allIdle ? new Array(numVcpus).fill(0) : perCpuMips;

  const gpuStats = st.metalBridge?.getGraphicsStats
    ? st.metalBridge.getGraphicsStats()
    : st.uefiMode && st.ramfbPresenter
      ? st.ramfbPresenter.getStats()
      : null;
  if (st.uefiMode && st.ramfbPresenter) {
    st.ramfbPresenter.poll(nowMs, false);
  }
  const gpuFrameCount = gpuStats ? gpuStats.frameCount : 0;
  const gpuFps = gpuStats ? gpuStats.fps : 0;
  const gpuDrawCalls = gpuStats ? gpuStats.drawCalls : 0;
  const gpuFrameDrawCalls = gpuStats ? gpuStats.frameDrawCalls : 0;
  const gpuComputeDispatches = gpuStats ? gpuStats.computeDispatches : 0;

  if (allIdle && !force && !hadFreshActive) {
    const sig = `${numVcpus}|${onlineMask}|${runningMask}|${vmStats.fetchedChunks}|${vmStats.dirtyBlocks}|${jst.jitBlocks}|${vmStats.ramMib}|${gpuFrameCount}|${gpuDrawCalls}|${gpuComputeDispatches}`;
    if (sig === st.lastIdleStatsSig && nowMs - st.lastStatsEmitMs < IDLE_STATS_MS) {
      return true;
    }
    st.lastIdleStatsSig = sig;
  } else {
    st.lastIdleStatsSig = "";
  }
  st.lastStatsEmitMs = nowMs;

  self.postMessage({
    type: "stats",
    mode: st.bootMode,
    mips: displayTotalMips,
    totalMips: displayTotalMips,
    idle: allIdle,
    batchInsns: st.currentBatchInsns,
    numVcpus,
    onlineMask,
    runningMask,
    smpMode: isSmpActive,
    perCpuMips: displayPerCpuMips,
    perCpuStates,
    opfsDiskEnabled: Boolean(st.opfsDiskCache),
    opfsDiskHits: st.opfsDiskHits,
    opfsDiskMisses: st.opfsDiskMisses,
    opfsAvgHitMs: st.opfsDiskHits > 0 ? st.opfsHitTotalMs / st.opfsDiskHits : 0,
    xhrAvgMissMs: st.opfsDiskMisses > 0 ? st.xhrMissTotalMs / st.opfsDiskMisses : 0,
    jitHotPages: st.jitHotPagesObserved,
    jitTableCapacity: st.jitTableCapacity,
    jitLiveModules: st.jitLiveModules,
    jitCodeBytes: st.jitCodeBytes,
    jitEvictions: st.jitEvictions,
    jitRecompiles: st.jitRecompiles,
    jitOffVcpuActive: st.jitOffVcpuActive,
    jitCompileCount: st.jitCompileCount,
    jitVcpu0CompileMs: st.jitVcpu0CompileMs,
    jitVcpu0InstallMs: st.jitVcpu0InstallMs,
    jitWorkerCompileMs: st.jitWorkerCompileMs,
    jitStaleDropped: st.jitStaleDropped,
    jitInFlight: st.jitInFlightPages.size,
    kiritoFeatureMask: st.activeKiritoFeatureMask,
    jspiEnabled: st.jspiEnabled,
    jspiDiskMisses: st.jspiDiskMisses,
    jspiRamMisses: st.jspiRamMisses,
    gpuFrameCount,
    gpuFps,
    gpuDrawCalls,
    gpuFrameDrawCalls,
    gpuComputeDispatches,
    wasmMemoryBytes: st.wasmMemory ? st.wasmMemory.buffer.byteLength : 0,
    wasmMemoryMaxPages: st.activeSmpMaxMemoryPages,
    wasm64Mode: st.wasmIs64,
    ...vmStats,
    ...jst,
  });
  return allIdle;
}

export function startLoop(targetWispUrl, mirrorBaseUrl, startPausedJit = false) {
  st.running = true;
  st.activeInsnsDelta = 0;
  st.activeTimeMs = 0;
  st.lastMips = 0;
  st.lastIdle = false;
  st.lastIdleDelayMs = 16;
  st.lastMetalRpcMs = 0;
  st.lastStatsEmitMs = performance.now();
  st.currentBatchInsns = BATCH_INSNS_INITIAL;
  st.interactiveBurstRemaining = 0;
  st.lastFetchedChunksCount = 0;
  st.lastLoggedUndefCount = 0;
  st.lastLoggedUnknownSysregCount = 0;

  if (st.klMirrorHandler) {
    st.klMirrorHandler.abortAll();
    st.klMirrorHandler = null;
  }
  if (mirrorBaseUrl) {
    st.klMirrorHandler = new LocalKlMirrorHandler({
      mirrorBaseUrl,
      fetchImpl: (url, opts) => fetch(url, opts),
      pushWispFrame: (frame) => {
        pushWispFrameToWasm(frame);
        drainWispTx();
      },
      getRxRoom: getStreamRxRoom,
      onWake: wakeFromIdle,
    });
  }

  // Always activate the local Wisp multiplexer inside Wasm so the browser-local
  // kl mirror works even when the remote Wisp relay is offline or disabled.
  st.lastNetPollMs = 0;
  if (st.wasmExports && st.wasmExports.vm_net_set_connected) {
    pollNetworkClock(performance.now(), true);
    st.wasmExports.vm_net_set_connected(1);
    pushWispFrameToWasm(encodeWispContinue(0, INITIAL_WISP_CREDITS));
    drainWispTx();
  }

  if (targetWispUrl) {
    connectWisp(targetWispUrl);
  }

  st.prevPerCpuInsns.fill(0n);
  st.prevSmpStatsTimeMs = 0;
  st.lastIdleStatsSig = "";
  st.idleSinceMs = 0;
  st.idleBurstInsns = 0;
  st.lastRawTotalMips = 0;
  st.hasSampledStats = false;
  st.jitCompilePaused = Boolean(startPausedJit);
  st.wasmExports?.vm_jit_set_compile_paused?.(st.jitCompilePaused ? 1 : 0);
  st.wasmExports?.vm_smp_set_hidden?.(st.pageHidden ? 1 : 0);
  // Seed initial per-vCPU instruction counters so the first 250ms sample computes a clean delta.
  readSmpTelemetry(performance.now());

  scheduleStatsTick(STATS_INTERVAL_MS);

  scheduleNextStep(false);
}
