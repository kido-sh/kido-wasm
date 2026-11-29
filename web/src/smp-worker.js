/* Secondary vCPU Web Worker for kido-wasm up-to-16-vCPU SharedArrayBuffer SMP. */

const BATCH_INSNS = 250_000;
const IDLE_WAIT_MS = 40;
const CHUNK_TEMPLATE_RE = /^[a-zA-Z0-9._/-]*\{idx\}[a-zA-Z0-9._/-]*$/;

let wasmExports = null;
let wasmMemory = null;
let vcpuId = 0;
let generation = 0;
let originMs = 0;
let diskBaseUrl = null;
let chunkPathTemplate = "chunks/{idx}.bin";
let stopped = false;

const pumpChannel = typeof MessageChannel === "function" ? new MessageChannel() : null;
if (pumpChannel) {
  pumpChannel.port1.onmessage = () => {
    runSlice();
  };
}

function safeJoinUrl(baseUrl, relPath) {
  if (typeof relPath !== "string" || relPath.length === 0) {
    throw new Error("Empty relative asset path");
  }
  if (
    relPath.startsWith("/") ||
    relPath.includes("\\") ||
    relPath.includes("?") ||
    relPath.includes("#")
  ) {
    throw new Error(`Invalid relative asset path: ${relPath}`);
  }
  for (const seg of relPath.split("/")) {
    const decoded = decodeURIComponent(seg);
    if (decoded === ".." || decoded === "." || decoded.includes("/") || decoded.includes("\\")) {
      throw new Error(`Path traversal rejected: ${relPath}`);
    }
  }
  const resolved = new URL(relPath, baseUrl);
  if (resolved.origin !== baseUrl.origin || !resolved.pathname.startsWith(baseUrl.pathname)) {
    throw new Error(`Asset path escapes base directory: ${relPath}`);
  }
  return resolved.href;
}

/**
 * Synchronous VirtIO-Blk chunk fetch fallback if a secondary vCPU triggers a disk miss.
 * Copies from non-shared XHR ArrayBuffer into the shared Wasm linear memory (Safari safe).
 */
function hostFetchDiskChunk(rawChunkIdx, rawDstPtr, rawDstCap) {
  try {
    if (!diskBaseUrl || !wasmMemory) return -1;
    const chunkIdx = rawChunkIdx >>> 0;
    const dstPtr = rawDstPtr >>> 0;
    const dstCap = rawDstCap >>> 0;
    const rel = chunkPathTemplate.replace("{idx}", String(chunkIdx));
    const url = safeJoinUrl(diskBaseUrl, rel);
    const xhr = new XMLHttpRequest();
    xhr.open("GET", url, false);
    xhr.responseType = "arraybuffer";
    xhr.send(null);
    if (xhr.status < 200 || xhr.status >= 300 || !xhr.response) {
      return -1;
    }
    const data = new Uint8Array(xhr.response);
    if (data.byteLength > dstCap) {
      return -2;
    }
    new Uint8Array(wasmMemory.buffer, dstPtr, data.byteLength).set(data);
    return data.byteLength;
  } catch {
    return -1;
  }
}

function hostNowMs() {
  const now = performance.timeOrigin + performance.now() - originMs;
  return now > 0 ? now : 0;
}

function scheduleNext() {
  if (stopped) return;
  if (pumpChannel) {
    pumpChannel.port2.postMessage(0);
  } else {
    setTimeout(runSlice, 0);
  }
}

function runSlice() {
  if (stopped || !wasmExports) return;
  try {
    // Run up to 4 active slices per event-loop turn for tight multi-core throughput,
    // returning immediately whenever idle (already slept inside memory.atomic.wait32) or halted.
    for (let iter = 0; iter < 4; iter++) {
      if (stopped) return;
      const rc = wasmExports.vm_smp_worker_step(vcpuId, generation, BATCH_INSNS, IDLE_WAIT_MS);
      if (rc < 0) {
        stopped = true;
        self.postMessage({ type: "stopped", vcpuId, generation });
        return;
      }
      if (rc === 0) {
        break;
      }
    }
    scheduleNext();
  } catch (err) {
    stopped = true;
    self.postMessage({
      type: "error",
      vcpuId,
      generation,
      message: err instanceof Error ? err.message : String(err),
    });
  }
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg || typeof msg.type !== "string") return;

  if (msg.type === "stop") {
    stopped = true;
    return;
  }

  if (msg.type === "init") {
    stopped = false;
    vcpuId = msg.vcpuId >>> 0;
    generation = msg.generation >>> 0;
    originMs = Number(msg.originMs || 0);
    wasmMemory = msg.memory;
    diskBaseUrl = msg.diskBaseUrl ? new URL(msg.diskBaseUrl) : null;
    if (typeof msg.chunkPathTemplate === "string" && CHUNK_TEMPLATE_RE.test(msg.chunkPathTemplate)) {
      chunkPathTemplate = msg.chunkPathTemplate;
    }

    try {
      const imports = {
        env: {
          memory: wasmMemory,
          host_fetch_disk_chunk: hostFetchDiskChunk,
          host_now_ms: hostNowMs,
        },
      };
      const instance = await WebAssembly.instantiate(msg.wasmModule, imports);
      wasmExports = instance.exports;

      // Isolate this Worker's shadow stack and TLS block inside shared linear memory
      // BEFORE calling any Rust export.
      if (wasmExports.__stack_pointer && msg.stackTop) {
        wasmExports.__stack_pointer.value = msg.stackTop >>> 0;
      }
      if (typeof wasmExports.__wasm_init_tls === "function" && msg.tlsPtr) {
        wasmExports.__wasm_init_tls(msg.tlsPtr >>> 0);
      }

      self.postMessage({ type: "ready", vcpuId, generation });
      scheduleNext();
    } catch (err) {
      stopped = true;
      self.postMessage({
        type: "error",
        vcpuId,
        generation,
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }
};
