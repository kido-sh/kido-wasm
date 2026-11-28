/* Dedicated Web Worker driving the kido-wasm AArch64 Wasm runtime. */

const COMPRESSION_ID = {
  raw: 0,
  lz4: 1,
  deflate: 2,
};

const EXIT_WFI_IDLE = 1;
const BATCH_INSNS_ACTIVE = 250_000;
const STATS_INTERVAL_MS = 250;
const MAX_TOTAL_CHUNKS = 16_777_216;
const MAX_WISP_FRAME_BYTES = 65_536;
const WISP_BACKOFF_INITIAL_MS = 500;
const WISP_BACKOFF_MAX_MS = 15_000;
const CHUNK_TEMPLATE_RE = /^[a-zA-Z0-9._/-]*\{idx\}[a-zA-Z0-9._/-]*$/;

const textDecoder = new TextDecoder();
const textEncoder = new TextEncoder();

let wasmExports = null;
let wasmMemory = null;
let statsPtr = 0;

let diskBaseUrl = null;
let chunkPathTemplate = "chunks/{idx}.bin";

let running = false;
let stepTimer = null;
let statsTimer = null;
let bootMode = "instant";
let activeInsnsDelta = 0;
let activeTimeMs = 0;
let lastMips = 0;
let lastIdle = false;

let wispUrl = null;
let wispSocket = null;
let wispReconnectTimer = null;
let wispBackoffMs = WISP_BACKOFF_INITIAL_MS;
let wispGen = 0;

function assertSameOriginHttpUrl(rawUrl, requireDir) {
  const parsed = new URL(String(rawUrl), self.location.href);
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(`Unsupported URL protocol: ${parsed.protocol}`);
  }
  if (parsed.origin !== self.location.origin) {
    throw new Error(`Cross-origin asset URL blocked: ${parsed.origin}`);
  }
  parsed.search = "";
  parsed.hash = "";
  if (requireDir && !parsed.pathname.endsWith("/")) {
    parsed.pathname += "/";
  }
  return parsed;
}

function safeJoinUrl(baseUrl, relPath) {
  if (typeof relPath !== "string" || relPath.length === 0) {
    throw new Error("Empty relative asset path");
  }
  if (relPath.startsWith("/") || relPath.includes("\\") || relPath.includes("?") || relPath.includes("#")) {
    throw new Error(`Invalid relative asset path: ${relPath}`);
  }
  const segments = relPath.split("/");
  for (const seg of segments) {
    let decoded;
    try {
      decoded = decodeURIComponent(seg);
    } catch {
      throw new Error(`Malformed percent-encoding in path: ${relPath}`);
    }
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

function readLastError() {
  if (!wasmExports || !wasmMemory) return "unknown wasm error";
  const ptr = wasmExports.vm_last_error_ptr() >>> 0;
  const len = wasmExports.vm_last_error_len() >>> 0;
  if (!ptr || !len) return "unknown wasm error";
  const slice = new Uint8Array(wasmMemory.buffer, ptr, len);
  return textDecoder.decode(slice);
}

function copyIntoWasm(bytes) {
  const ptr = wasmExports.wasm_alloc(bytes.byteLength) >>> 0;
  if (!ptr) {
    throw new Error(`wasm_alloc failed for ${bytes.byteLength} bytes`);
  }
  new Uint8Array(wasmMemory.buffer, ptr, bytes.byteLength).set(bytes);
  return ptr;
}

function readStats() {
  wasmExports.vm_stats(statsPtr);
  const view = new BigUint64Array(wasmMemory.buffer, statsPtr, 8);
  return {
    pc: Number(view[0]),
    insnCount: Number(view[1]),
    exitReason: Number(view[2]),
    halted: view[3] !== 0n,
    fetchedChunks: Number(view[4]),
    fetchedBytes: Number(view[5]),
    dirtyBlocks: Number(view[6]),
    ramMib: Math.round(Number(view[7]) / (1024 * 1024)),
  };
}

function drainConsole() {
  const len = wasmExports.vm_drain_console() >>> 0;
  if (len > 0) {
    const ptr = wasmExports.vm_console_ptr() >>> 0;
    if (!ptr) return;
    const copy = new Uint8Array(len);
    copy.set(new Uint8Array(wasmMemory.buffer, ptr, len));
    self.postMessage({ type: "console", data: copy }, [copy.buffer]);
  }
}

/**
 * Synchronous host import called by VirtioBlk on cache misses inside the Worker.
 * Rust's ChunkedDisk caches each decompressed 256 KiB chunk in Wasm memory,
 * so each chunk is fetched at most once per VM instance.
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

async function openOpfsRoot() {
  try {
    if (!self.navigator?.storage?.getDirectory) return null;
    const root = await self.navigator.storage.getDirectory();
    return await root.getDirectoryHandle("kido-wasm-cache-v1", { create: true });
  } catch {
    return null;
  }
}

async function readOpfsAsset(key, expectedBytes) {
  try {
    const dir = await openOpfsRoot();
    if (!dir) return null;
    const fh = await dir.getFileHandle(key);
    const file = await fh.getFile();
    if (expectedBytes > 0 && file.size !== expectedBytes) {
      return null;
    }
    return new Uint8Array(await file.arrayBuffer());
  } catch {
    return null;
  }
}

async function writeOpfsAsset(key, bytes) {
  try {
    const dir = await openOpfsRoot();
    if (!dir) return;
    const fh = await dir.getFileHandle(key, { create: true });
    if (typeof fh.createSyncAccessHandle === "function") {
      const access = await fh.createSyncAccessHandle();
      try {
        access.truncate(0);
        access.write(bytes, { at: 0 });
        access.flush();
      } finally {
        access.close();
      }
      return;
    }
    if (typeof fh.createWritable === "function") {
      const w = await fh.createWritable();
      await w.write(bytes);
      await w.close();
    }
  } catch {
    // OPFS caching is best-effort.
  }
}

function sanitizeCacheTag(str) {
  return String(str).replace(/[^a-zA-Z0-9._-]/g, "_").slice(0, 64);
}

async function fetchBinaryWithProgress(url, cacheKey, expectedBytes, label) {
  if (cacheKey) {
    const cached = await readOpfsAsset(cacheKey, expectedBytes);
    if (cached) {
      self.postMessage({
        type: "progress",
        label,
        loaded: cached.byteLength,
        total: cached.byteLength,
        cached: true,
      });
      return { bytes: cached, cached: true };
    }
  }

  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${url}`);
  }
  const headerLen = Number(res.headers.get("content-length") || 0);
  const total = headerLen || expectedBytes || 0;

  if (!res.body) {
    const buf = new Uint8Array(await res.arrayBuffer());
    self.postMessage({
      type: "progress",
      label,
      loaded: buf.byteLength,
      total: total || buf.byteLength,
      cached: false,
    });
    if (cacheKey) {
      void writeOpfsAsset(cacheKey, buf);
    }
    return { bytes: buf, cached: false };
  }

  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  let lastEmit = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const now = performance.now();
    if (now - lastEmit >= 50 || (total > 0 && loaded >= total)) {
      lastEmit = now;
      self.postMessage({
        type: "progress",
        label,
        loaded,
        total: total || loaded,
        cached: false,
      });
    }
  }

  const merged = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    merged.set(c, off);
    off += c.byteLength;
  }
  self.postMessage({
    type: "progress",
    label,
    loaded,
    total: total || loaded,
    cached: false,
  });
  if (cacheKey) {
    void writeOpfsAsset(cacheKey, merged);
  }
  return { bytes: merged, cached: false };
}

async function ensureWasm(wasmUrl) {
  if (wasmExports) return;
  const validatedWasm = assertSameOriginHttpUrl(wasmUrl, false);
  const imports = {
    env: {
      host_fetch_disk_chunk: hostFetchDiskChunk,
    },
  };
  let result;
  const res = await fetch(validatedWasm.href);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${validatedWasm.href}`);
  }
  if (WebAssembly.instantiateStreaming) {
    try {
      result = await WebAssembly.instantiateStreaming(res.clone(), imports);
    } catch {
      const buf = await res.arrayBuffer();
      result = await WebAssembly.instantiate(buf, imports);
    }
  } else {
    const buf = await res.arrayBuffer();
    result = await WebAssembly.instantiate(buf, imports);
  }
  wasmExports = result.instance.exports;
  wasmMemory = wasmExports.memory;
  statsPtr = wasmExports.wasm_alloc(64) >>> 0;
  if (!statsPtr) {
    throw new Error("wasm_alloc failed for stats buffer");
  }
}

function configureDiskFromManifest(diskManifest, baseUrl) {
  diskBaseUrl = baseUrl;
  const tpl = diskManifest.chunkPathTemplate || "chunks/{idx}.bin";
  if (
    typeof tpl !== "string" ||
    !CHUNK_TEMPLATE_RE.test(tpl) ||
    tpl.startsWith("/") ||
    tpl.includes("..")
  ) {
    throw new Error(`Invalid chunkPathTemplate '${tpl}'`);
  }
  // Probe template with index 0 to ensure safeJoinUrl accepts it.
  safeJoinUrl(baseUrl, tpl.replace("{idx}", "0"));
  chunkPathTemplate = tpl;

  const compId = COMPRESSION_ID[diskManifest.compression];
  if (compId === undefined) {
    throw new Error(`Unsupported disk chunk compression '${diskManifest.compression}'`);
  }
  const totalChunks = Number(diskManifest.totalChunks);
  if (!Number.isInteger(totalChunks) || totalChunks <= 0 || totalChunks > MAX_TOTAL_CHUNKS) {
    throw new Error(`Invalid totalChunks ${diskManifest.totalChunks}`);
  }
  const bitmapLen = Math.ceil(totalChunks / 8);
  const bitmap = new Uint8Array(bitmapLen);
  const presentList = Array.isArray(diskManifest.presentChunks) ? diskManifest.presentChunks : [];
  for (const idx of presentList) {
    if (!Number.isInteger(idx) || idx < 0 || idx >= totalChunks) {
      throw new Error(`Invalid chunk index ${idx} in disk manifest`);
    }
    bitmap[idx >>> 3] |= 1 << (idx & 7);
  }
  const bmpPtr = copyIntoWasm(bitmap);
  try {
    const rc = wasmExports.vm_configure_disk(
      BigInt(diskManifest.totalBytes),
      diskManifest.chunkSize >>> 0,
      compId >>> 0,
      bmpPtr,
      bitmap.byteLength,
    );
    if (rc !== 0) {
      throw new Error(`vm_configure_disk failed: ${readLastError()}`);
    }
  } finally {
    wasmExports.wasm_dealloc(bmpPtr, bitmap.byteLength);
  }
}

function isLoopbackHost(hostname) {
  return hostname === "localhost" || hostname === "127.0.0.1" || hostname === "[::1]";
}

function validateWispUrl(rawUrl, allowUntrustedHost) {
  if (typeof rawUrl !== "string" || rawUrl.length === 0) return null;
  try {
    const parsed = new URL(rawUrl);
    const pageProto = self.location.protocol;
    const pageHost = self.location.hostname.toLowerCase();
    const pageLoopback = isLoopbackHost(pageHost);
    if (pageProto === "https:") {
      if (parsed.protocol !== "wss:") return null;
    } else if (parsed.protocol !== "ws:" && parsed.protocol !== "wss:") {
      return null;
    }
    if (!allowUntrustedHost && !pageLoopback) {
      const host = parsed.hostname.toLowerCase();
      const sameOrTrusted =
        host === pageHost || host === "kido.sh" || host.endsWith(".kido.sh");
      if (!sameOrTrusted) return null;
    }
    return parsed.href;
  } catch {
    // Ignore invalid Wisp relay URL.
  }
  return null;
}

function drainWispTx() {
  if (!wasmExports || !wasmMemory || !wasmExports.vm_net_drain_wisp) return;
  if (!wispSocket || wispSocket.readyState !== WebSocket.OPEN) return;
  for (let i = 0; i < 64; i++) {
    if (!wispSocket || wispSocket.readyState !== WebSocket.OPEN) break;
    const len = wasmExports.vm_net_drain_wisp() >>> 0;
    if (len === 0) break;
    const ptr = wasmExports.vm_net_wisp_ptr() >>> 0;
    if (!ptr) break;
    const copy = new Uint8Array(len);
    copy.set(new Uint8Array(wasmMemory.buffer, ptr, len));
    try {
      wispSocket.send(copy);
    } catch {
      break;
    }
  }
}

function disconnectWisp() {
  wispGen++;
  wispUrl = null;
  if (wispReconnectTimer !== null) {
    clearTimeout(wispReconnectTimer);
    wispReconnectTimer = null;
  }
  if (wispSocket) {
    const old = wispSocket;
    wispSocket = null;
    old.onopen = null;
    old.onmessage = null;
    old.onclose = null;
    old.onerror = null;
    try {
      old.close();
    } catch {
      // Ignore close errors during teardown.
    }
  }
  if (wasmExports && wasmExports.vm_net_set_connected) {
    wasmExports.vm_net_set_connected(0);
  }
}

function scheduleWispReconnect(url, gen) {
  if (!running || gen !== wispGen || wispUrl !== url) return;
  if (wispReconnectTimer !== null) return;
  const jitter = Math.floor(Math.random() * 250);
  const delay = Math.min(wispBackoffMs, WISP_BACKOFF_MAX_MS) + jitter;
  wispBackoffMs = Math.min(wispBackoffMs * 2, WISP_BACKOFF_MAX_MS);
  wispReconnectTimer = setTimeout(() => {
    wispReconnectTimer = null;
    if (running && gen === wispGen && wispUrl === url) {
      openWispSocket(url, gen);
    }
  }, delay);
}

function openWispSocket(url, gen) {
  if (!running || gen !== wispGen || wispUrl !== url) return;
  let ws;
  try {
    ws = new WebSocket(url);
  } catch {
    scheduleWispReconnect(url, gen);
    return;
  }
  ws.binaryType = "arraybuffer";
  wispSocket = ws;

  ws.onopen = () => {
    if (gen !== wispGen || wispSocket !== ws) {
      try {
        ws.close();
      } catch {
        // Ignore stale socket close.
      }
      return;
    }
    wispBackoffMs = WISP_BACKOFF_INITIAL_MS;
    if (wasmExports && wasmExports.vm_net_set_connected) {
      wasmExports.vm_net_set_connected(1);
      wasmExports.vm_net_poll(performance.now());
      drainWispTx();
    }
  };

  ws.onmessage = (event) => {
    if (gen !== wispGen || wispSocket !== ws || !wasmExports) return;
    if (!(event.data instanceof ArrayBuffer)) return;
    const bytes = new Uint8Array(event.data);
    if (bytes.byteLength === 0 || bytes.byteLength > MAX_WISP_FRAME_BYTES) return;
    let ptr = 0;
    try {
      ptr = copyIntoWasm(bytes);
      wasmExports.vm_net_push_wisp(ptr, bytes.byteLength);
    } catch {
      return;
    } finally {
      if (ptr) {
        wasmExports.wasm_dealloc(ptr, bytes.byteLength);
      }
    }
    wasmExports.vm_net_poll(performance.now());
    drainWispTx();
    wakeFromIdle();
  };

  const handleDrop = () => {
    if (gen !== wispGen) return;
    if (wispSocket === ws) {
      wispSocket = null;
    }
    if (wasmExports && wasmExports.vm_net_set_connected) {
      wasmExports.vm_net_set_connected(0);
      wasmExports.vm_net_poll(performance.now());
    }
    scheduleWispReconnect(url, gen);
  };

  ws.onclose = handleDrop;
  ws.onerror = () => {
    try {
      ws.close();
    } catch {
      handleDrop();
    }
  };
}

function connectWisp(validUrl) {
  disconnectWisp();
  if (!validUrl) return;
  wispUrl = validUrl;
  wispBackoffMs = WISP_BACKOFF_INITIAL_MS;
  const gen = ++wispGen;
  openWispSocket(validUrl, gen);
}

function stopLoop() {
  running = false;
  disconnectWisp();
  if (stepTimer !== null) {
    clearTimeout(stepTimer);
    stepTimer = null;
  }
  if (statsTimer !== null) {
    clearInterval(statsTimer);
    statsTimer = null;
  }
}

function wakeFromIdle() {
  if (running && lastIdle && stepTimer !== null) {
    clearTimeout(stepTimer);
    stepTimer = setTimeout(pumpStep, 0);
  }
}

function pumpStep() {
  if (!running || !wasmExports) return;
  const t0 = performance.now();
  if (wasmExports.vm_net_poll) {
    wasmExports.vm_net_poll(t0);
  }
  const executed = wasmExports.vm_step_batch(BATCH_INSNS_ACTIVE) >>> 0;
  const t1 = performance.now();
  const dt = t1 - t0;

  if (wasmExports.vm_net_poll) {
    wasmExports.vm_net_poll(t1);
    drainWispTx();
  }
  drainConsole();
  const st = readStats();
  if (executed > 0 && dt > 0.05) {
    activeInsnsDelta += executed;
    activeTimeMs += dt;
  }
  lastIdle = st.exitReason === EXIT_WFI_IDLE;

  if (st.halted) {
    stopLoop();
    self.postMessage({
      type: "halted",
      exitReason: st.exitReason,
      pc: st.pc,
      insnCount: st.insnCount,
    });
    return;
  }

  const delay = lastIdle ? 8 : 0;
  stepTimer = setTimeout(pumpStep, delay);
}

function startLoop(targetWispUrl) {
  running = true;
  activeInsnsDelta = 0;
  activeTimeMs = 0;
  lastMips = 0;
  lastIdle = false;

  if (targetWispUrl) {
    connectWisp(targetWispUrl);
  }

  statsTimer = setInterval(() => {
    if (!running || !wasmExports) return;
    if (activeTimeMs >= 10 && activeInsnsDelta > 0) {
      lastMips = activeInsnsDelta / (activeTimeMs * 1000);
      activeInsnsDelta = 0;
      activeTimeMs = 0;
    }
    const st = readStats();
    self.postMessage({
      type: "stats",
      mode: bootMode,
      mips: lastMips,
      idle: lastIdle,
      ...st,
    });
  }, STATS_INTERVAL_MS);

  stepTimer = setTimeout(pumpStep, 0);
}

async function bootVm(mode, rawAssetsBase, rawWasmUrl, explicitWispUrl) {
  stopLoop();
  bootMode = mode;

  const baseUrl = assertSameOriginHttpUrl(rawAssetsBase, true);
  const tTotal0 = performance.now();
  self.postMessage({
    type: "status",
    state: "loading",
    message: mode === "instant" ? "Fetching Darwin manifest..." : "Preparing cold boot...",
  });

  const [manifestRes, diskRes] = await Promise.all([
    fetch(safeJoinUrl(baseUrl, "manifest.json")),
    fetch(safeJoinUrl(baseUrl, "disk.manifest.json")),
  ]);
  if (!manifestRes.ok) {
    throw new Error(
      `Missing ${safeJoinUrl(baseUrl, "manifest.json")} (HTTP ${manifestRes.status}). Generate demo assets with scripts/build-demo-assets.sh.`,
    );
  }
  if (!diskRes.ok) {
    throw new Error(`Missing disk.manifest.json (HTTP ${diskRes.status}).`);
  }
  const [manifest, diskManifest] = await Promise.all([
    manifestRes.json(),
    diskRes.json(),
  ]);

  await ensureWasm(rawWasmUrl);
  configureDiskFromManifest(diskManifest, baseUrl);
  const baseTag = sanitizeCacheTag(baseUrl.pathname);
  const manifestWisp = validateWispUrl(manifest.wispUrl, true);
  const queryWisp = validateWispUrl(explicitWispUrl, false);
  const effectiveWispUrl = queryWisp || manifestWisp || null;

  if (mode === "instant") {
    const snap = manifest.snapshot;
    if (!snap || typeof snap.path !== "string") {
      throw new Error("manifest.json missing snapshot metadata");
    }
    const snapUrl = safeJoinUrl(baseUrl, snap.path);
    const verTag = sanitizeCacheTag(snap.sha256 || `${snap.bytes}-${snap.compression}`);
    const cacheKey = `snap-${baseTag}-${verTag}.kwsn`;
    const tDl0 = performance.now();
    const { bytes: snapBytes, cached } = await fetchBinaryWithProgress(
      snapUrl,
      cacheKey,
      Number(snap.bytes || 0),
      "Loading Darwin snapshot",
    );
    const downloadMs = performance.now() - tDl0;

    self.postMessage({
      type: "status",
      state: "loading",
      message: "Restoring Darwin memory...",
    });

    const tRestore0 = performance.now();
    let snapPtr = 0;
    try {
      snapPtr = copyIntoWasm(snapBytes);
      const rc = wasmExports.vm_restore_snapshot(snapPtr, snapBytes.byteLength);
      if (rc !== 0) {
        throw new Error(`vm_restore_snapshot failed: ${readLastError()}`);
      }
    } finally {
      if (snapPtr) {
        wasmExports.wasm_dealloc(snapPtr, snapBytes.byteLength);
      }
    }
    const restoreMs = performance.now() - tRestore0;
    const totalMs = performance.now() - tTotal0;
    const st = readStats();

    self.postMessage({
      type: "ready",
      mode: "instant",
      guestName: manifest.guest?.name || "Darwin 25.5.0",
      guestArch: manifest.guest?.arch || "arm64",
      prompt: snap.prompt || "# ",
      restoreMs,
      downloadMs,
      totalMs,
      cached,
      snapshotBytes: snapBytes.byteLength,
      ramMib: st.ramMib,
      diskPresentChunks: diskManifest.presentCount || 0,
      diskTotalChunks: diskManifest.totalChunks || 0,
    });
    startLoop(effectiveWispUrl);
    return;
  }

  // Cold boot from instruction 0: real xnu-loader + XNU kernel + initrd + sparse chunked disk.
  const cb = manifest.coldBoot;
  if (!cb || typeof cb.kernelPath !== "string" || typeof cb.initrdPath !== "string") {
    throw new Error("manifest.json does not include valid coldBoot assets");
  }
  const tDl0 = performance.now();
  const [kernelRes, initrdResult] = await Promise.all([
    fetch(safeJoinUrl(baseUrl, cb.kernelPath)),
    fetchBinaryWithProgress(
      safeJoinUrl(baseUrl, cb.initrdPath),
      `initrd-${baseTag}-${sanitizeCacheTag(cb.initrdBytes)}.bin`,
      Number(cb.initrdBytes || 0),
      "Loading XNU kernel & initrd",
    ),
  ]);
  if (!kernelRes.ok) {
    throw new Error(`HTTP ${kernelRes.status} fetching kernel`);
  }
  const kernelBytes = new Uint8Array(await kernelRes.arrayBuffer());
  const initrdBytes = initrdResult.bytes;
  const downloadMs = performance.now() - tDl0;

  self.postMessage({
    type: "status",
    state: "cold",
    message: "Cold booting Apple XNU...",
  });

  const bootArgsBytes = textEncoder.encode(cb.bootArgs || "serial=3 rd=disk0s2 -s");
  const rngSeed = new Uint8Array(32);
  crypto.getRandomValues(rngSeed);

  const tInit0 = performance.now();
  let kPtr = 0;
  let iPtr = 0;
  let bPtr = 0;
  let rPtr = 0;
  try {
    kPtr = copyIntoWasm(kernelBytes);
    iPtr = copyIntoWasm(initrdBytes);
    bPtr = copyIntoWasm(bootArgsBytes);
    rPtr = copyIntoWasm(rngSeed);
    const rc = wasmExports.vm_cold_boot(
      (cb.ramMib || 512) >>> 0,
      Math.floor(Date.now() / 1000),
      kPtr,
      kernelBytes.byteLength,
      iPtr,
      initrdBytes.byteLength,
      cb.initrdGzip ? 1 : 0,
      bPtr,
      bootArgsBytes.byteLength,
      rPtr,
      rngSeed.byteLength,
    );
    if (rc !== 0) {
      throw new Error(`vm_cold_boot failed: ${readLastError()}`);
    }
  } finally {
    if (kPtr) wasmExports.wasm_dealloc(kPtr, kernelBytes.byteLength);
    if (iPtr) wasmExports.wasm_dealloc(iPtr, initrdBytes.byteLength);
    if (bPtr) wasmExports.wasm_dealloc(bPtr, bootArgsBytes.byteLength);
    if (rPtr) wasmExports.wasm_dealloc(rPtr, rngSeed.byteLength);
  }
  const restoreMs = performance.now() - tInit0;
  const totalMs = performance.now() - tTotal0;
  const st = readStats();

  self.postMessage({
    type: "ready",
    mode: "cold",
    guestName: manifest.guest?.name || "Darwin 25.5.0",
    guestArch: manifest.guest?.arch || "arm64",
    restoreMs,
    downloadMs,
    totalMs,
    cached: initrdResult.cached,
    ramMib: st.ramMib,
    diskPresentChunks: diskManifest.presentCount || 0,
    diskTotalChunks: diskManifest.totalChunks || 0,
  });
  startLoop(effectiveWispUrl);
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg || typeof msg.type !== "string") return;

  if (msg.type === "input") {
    if (!wasmExports || !msg.data) return;
    const bytes = msg.data instanceof Uint8Array ? msg.data : new Uint8Array(msg.data);
    if (bytes.byteLength === 0) return;
    let ptr = 0;
    try {
      ptr = copyIntoWasm(bytes);
      wasmExports.vm_push_console_input(ptr, bytes.byteLength);
    } finally {
      if (ptr) {
        wasmExports.wasm_dealloc(ptr, bytes.byteLength);
      }
    }
    wakeFromIdle();
    return;
  }

  if (msg.type === "boot-instant" || msg.type === "boot-cold") {
    const mode = msg.type === "boot-instant" ? "instant" : "cold";
    try {
      await bootVm(mode, msg.assetsBase, msg.wasmUrl, msg.wispUrl);
    } catch (err) {
      stopLoop();
      self.postMessage({
        type: "error",
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }
};
