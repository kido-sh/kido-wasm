/* Dedicated Web Worker entrypoint and message coordinator for the kido-wasm AArch64 runtime. */

import { MetalInputRingReader } from "./metal-input-ring.js";
import { clearOpfsBranches, clearOpfsWorkspace } from "./opfs-workspace.js";
import { bootVm } from "./worker/boot.js";
import { runJitTableSelfTest } from "./worker/jit-compiler.js";
import {
  pushConsoleInputBytes,
  setJitCompilePaused,
  setPageVisibility,
  stopLoop,
  wakeFromIdle,
} from "./worker/loop.js";
import {
  attachPendingCanvasToBridge,
  pushInputBytesToWasm,
  syncMetalDisplayFeature,
  syncMetalInputCapsToWasm,
} from "./worker/metal-host.js";
import {
  bootFromSnapshotBuffer,
  captureBranchSnapshot,
  captureLiveSnapshot,
  deleteBranchSnapshots,
  finishForkWithSnapshot,
  prepareForkWorker,
  restoreBranchSnapshot,
  restoreSnapshotInPlace,
  saveWorkspaceToOpfs,
} from "./worker/snapshot.js";
import { INTERACTIVE_BURST_BATCHES, readCpuDiagnostics, st } from "./worker/state.js";
import { bootUefi } from "./worker/uefi-loader.js";

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg || typeof msg.type !== "string") return;

  if (msg.type === "visibility") {
    setPageVisibility(Boolean(msg.hidden));
    return;
  }

  if (msg.type === "attach-canvas") {
    st.pendingOffscreenCanvas = msg.canvas || null;
    if (msg.inputSab instanceof SharedArrayBuffer) {
      st.metalInputReader = new MetalInputRingReader(msg.inputSab);
      syncMetalInputCapsToWasm();
    }
    if (typeof msg.width === "number" && msg.width > 0) {
      st.pendingCanvasWidth = Math.round(msg.width);
    }
    if (typeof msg.height === "number" && msg.height > 0) {
      st.pendingCanvasHeight = Math.round(msg.height);
    }
    if (typeof msg.scaleMilli === "number" && msg.scaleMilli > 0) {
      st.pendingCanvasScaleMilli = Math.round(msg.scaleMilli);
    }
    attachPendingCanvasToBridge();
    syncMetalDisplayFeature();
    return;
  }

  if (msg.type === "gpu-input-batch") {
    if (
      !st.running ||
      st.activeMetalSurfaces.size === 0 ||
      (msg.vmGen | 0) !== (st.metalBootGen | 0) ||
      (msg.surfaceGen | 0) !== (st.metalSurfaceGen | 0) ||
      !msg.bytes
    ) {
      return;
    }
    const bytes = msg.bytes instanceof Uint8Array ? msg.bytes : new Uint8Array(msg.bytes);
    pushInputBytesToWasm(bytes);
    return;
  }

  if (msg.type === "resize-canvas") {
    const w = typeof msg.width === "number" && msg.width > 0 ? Math.round(msg.width) : 0;
    const h = typeof msg.height === "number" && msg.height > 0 ? Math.round(msg.height) : 0;
    const sm =
      typeof msg.scaleMilli === "number" && msg.scaleMilli > 0
        ? Math.round(msg.scaleMilli)
        : st.pendingCanvasScaleMilli;
    if (w > 0 && h > 0) {
      st.pendingCanvasWidth = w;
      st.pendingCanvasHeight = h;
      st.pendingCanvasScaleMilli = sm;
      st.metalBridge?.updateDisplayGeometry?.(w, h, sm);
    }
    return;
  }

  if (msg.type === "present-texture") {
    if (st.metalBridge && msg.handle !== undefined) {
      try {
        st.metalBridge.presentTexture(BigInt(msg.handle), msg.width || 0, msg.height || 0);
      } catch {
        // Ignore presentation errors on stale texture handles.
      }
    }
    return;
  }

  if (msg.type === "input") {
    if (!st.running || !st.wasmExports || !msg.data) return;
    const bytes = msg.data instanceof Uint8Array ? msg.data : new Uint8Array(msg.data);
    pushConsoleInputBytes(bytes);
    return;
  }

  if (msg.type === "jit-self-test") {
    await runJitTableSelfTest(msg.requestId);
    return;
  }

  if (msg.type === "capture-snapshot") {
    await captureLiveSnapshot(msg);
    return;
  }

  if (msg.type === "save-workspace") {
    await saveWorkspaceToOpfs(msg);
    return;
  }

  if (msg.type === "clear-workspace") {
    const res = await clearOpfsWorkspace({ profile: msg.profile || st.currentProfile });
    await clearOpfsBranches({ profile: msg.profile || st.currentProfile });
    self.postMessage({
      type: "workspace-cleared",
      requestId: msg.requestId,
      ...res,
    });
    return;
  }

  if (msg.type === "branch-capture") {
    await captureBranchSnapshot(msg);
    return;
  }

  if (msg.type === "branch-restore") {
    await restoreBranchSnapshot(msg);
    return;
  }

  if (msg.type === "branch-delete") {
    await deleteBranchSnapshots(msg);
    return;
  }

  if (msg.type === "branch-clear") {
    const res = await clearOpfsBranches({
      profile: msg.profile || st.currentProfile,
      sessionPrefix: typeof msg.sessionPrefix === "string" ? msg.sessionPrefix : "",
    });
    self.postMessage({
      type: "branch-cleared",
      requestId: msg.requestId,
      ...res,
    });
    return;
  }

  if (msg.type === "restore-snapshot") {
    await restoreSnapshotInPlace(msg);
    return;
  }

  if (msg.type === "prepare-fork") {
    const prep = prepareForkWorker(msg);
    // Prevent unhandled rejection if the worker is terminated before finish-fork arrives.
    prep.catch(() => {});
    st.pendingForkPrepare = prep;
    return;
  }

  if (msg.type === "finish-fork") {
    try {
      await finishForkWithSnapshot(msg);
    } catch (err) {
      stopLoop();
      self.postMessage({
        type: "error",
        message: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === "boot-snapshot") {
    try {
      await bootFromSnapshotBuffer(msg);
    } catch (err) {
      stopLoop();
      self.postMessage({
        type: "error",
        message: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === "virtio-input-key") {
    if (st.wasmExports?.vm_virtio_input_key) {
      st.wasmExports.vm_virtio_input_key(msg.linuxCode >>> 0, msg.pressed >>> 0);
      st.ramfbPresenter?.noteInput(performance.now());
      st.interactiveBurstRemaining = INTERACTIVE_BURST_BATCHES;
      st.idleSinceMs = 0;
      setJitCompilePaused(false);
      wakeFromIdle();
    }
    return;
  }

  if (msg.type === "virtio-input-pointer") {
    if (st.wasmExports?.vm_virtio_input_pointer_abs) {
      const btnCode = (msg.buttonCode || 0) >>> 0;
      st.wasmExports.vm_virtio_input_pointer_abs(
        msg.xAbs >>> 0,
        msg.yAbs >>> 0,
        btnCode,
        msg.buttonState ? 1 : 0,
      );
      st.ramfbPresenter?.noteInput(performance.now());
      // Keep full throughput batch size during continuous mouse moves; only force short burst
      // on button press/release or when waking from WFI idle.
      if (btnCode !== 0 || st.lastIdle) {
        st.interactiveBurstRemaining = INTERACTIVE_BURST_BATCHES;
      }
      st.idleSinceMs = 0;
      setJitCompilePaused(false);
      wakeFromIdle();
    }
    return;
  }

  if (msg.type === "virtio-input-scroll") {
    if (st.wasmExports?.vm_virtio_input_scroll) {
      st.wasmExports.vm_virtio_input_scroll(msg.dx | 0, msg.dy | 0);
      st.ramfbPresenter?.noteInput(performance.now());
      st.interactiveBurstRemaining = INTERACTIVE_BURST_BATCHES;
      st.idleSinceMs = 0;
      setJitCompilePaused(false);
      wakeFromIdle();
    }
    return;
  }

  if (msg.type === "get-gpu-stats") {
    const g = st.metalBridge?.graphics || null;
    self.postMessage({
      type: "gpu-stats",
      requestId: msg.requestId,
      stats: st.metalBridge
        ? {
            capability: st.metalBridge.getCapabilityInfo(),
            graphics: st.metalBridge.getGraphicsStats ? st.metalBridge.getGraphicsStats() : null,
            rpcCount: st.metalRpcCount,
            errorCount: st.metalErrorCount,
            lastError: st.lastMetalError,
            libraries: st.metalBridge.libraries ? st.metalBridge.libraries.size : 0,
            functions: st.metalBridge.functions ? st.metalBridge.functions.size : 0,
            buffers: st.metalBridge.buffers ? st.metalBridge.buffers.size : 0,
            textures: g?.textures ? g.textures.size : 0,
            renderPipelines: g?.renderPipelines ? g.renderPipelines.size : 0,
            compiledKernelCount: st.metalBridge.compiledKernelCount || 0,
            compiledKernelNames: (st.metalBridge.compiledKernelNames || []).slice(-64),
            wgslCacheSize: st.metalBridge._wgslCache ? st.metalBridge._wgslCache.size : 0,
            wgslCacheHits: st.metalBridge._wgslCacheHits || 0,
            perf: st.metalBridge._perf ? { ...st.metalBridge._perf } : null,
            activeSurfaces: st.activeMetalSurfaces.size,
            hasCanvas: st.metalBridge.hasDisplayCanvas(),
          }
        : null,
    });
    return;
  }

  if (msg.type === "get-opfs-disk-stats") {
    self.postMessage({
      type: "opfs-disk-stats",
      requestId: msg.requestId,
      stats: st.opfsSyncDisk ? st.opfsSyncDisk.getStats() : null,
    });
    return;
  }

  if (msg.type === "get-ramfb-stats") {
    self.postMessage({
      type: "ramfb-stats",
      requestId: msg.requestId,
      stats: st.ramfbPresenter ? st.ramfbPresenter.getStats() : null,
    });
    return;
  }

  if (msg.type === "get-cpu-diagnostics") {
    self.postMessage({
      type: "cpu-diagnostics",
      requestId: msg.requestId,
      stats: readCpuDiagnostics(0, 0),
    });
    return;
  }

  if (msg.type === "boot-uefi") {
    try {
      await bootUefi(msg);
    } catch (err) {
      stopLoop();
      self.postMessage({
        type: "error",
        message: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === "boot-instant" || msg.type === "boot-cold") {
    const mode = msg.type === "boot-instant" ? "instant" : "cold";
    try {
      await bootVm(
        mode,
        msg.assetsBase,
        msg.wasmUrl,
        msg.wispUrl,
        msg.klMirrorBase,
        msg.wasmModule,
        msg.cpus,
        msg.smpWasmUrl,
        msg.smpWasmModule,
        msg.cpuSelection,
        msg.profile,
        Boolean(msg.resetWorkspace),
        typeof msg.branchSessionId === "string" ? msg.branchSessionId : "",
        msg.ramMib,
        Boolean(msg.enableJit),
        msg.kiritoFeatures || null,
        Boolean(msg.forceSwBc),
        Boolean(msg.wasm64),
        msg.smp64WasmUrl || null,
        msg.smp64WasmModule || null,
      );
    } catch (err) {
      stopLoop();
      self.postMessage({
        type: "error",
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }
};
