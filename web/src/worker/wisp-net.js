/* Wisp WebSocket transport, local kl-mirror routing, and network polling. */

import {
  INITIAL_WISP_CREDITS,
  MAX_WISP_FRAME_BYTES,
  WISP_CLOSE_NETWORK_ERROR,
  WISP_CLOSE_THROTTLED,
  WISP_CLOSE_TIMEOUT,
  WISP_CLOSE_UNREACHABLE,
  WISP_PKT_CLOSE,
  WISP_PKT_CONNECT,
  WISP_PKT_CONTINUE,
  WISP_PKT_DATA,
  decodeWispFrame,
  encodeWispClose,
  encodeWispContinue,
  isLocalKlMirrorConnect,
  isLoopbackHost,
} from "../kl-mirror.js";
import { toUnsharedBytes } from "../mips-hud.js";
import { toPtr } from "../wasm64-abi.js";
import { wakeFromIdle } from "./loop.js";
import {
  MAX_PENDING_REMOTE_BYTES,
  MAX_PENDING_REMOTE_FRAMES,
  REMOTE_CONNECT_WAIT_MS,
  WISP_BACKOFF_INITIAL_MS,
  WISP_BACKOFF_MAX_MS,
  copyIntoWasm,
  st,
} from "./state.js";

export function validateWispUrl(rawUrl, allowUntrustedHost) {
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

export function pollNetworkClock(nowMs = performance.now(), force = false) {
  if (!st.wasmExports || !st.wasmExports.vm_net_poll) return;
  if (st.stepInFlight || st.pausedForSnapshot) return;
  if (!force && nowMs - st.lastNetPollMs < 250) return;
  st.lastNetPollMs = nowMs;
  st.wasmExports.vm_net_poll(nowMs);
}

export function pushWispFrameToWasm(bytes) {
  if (!st.wasmExports || !st.wasmMemory || !st.wasmExports.vm_net_push_wisp) return;
  if (!bytes || bytes.byteLength === 0 || bytes.byteLength > MAX_WISP_FRAME_BYTES) return;
  if (st.stepInFlight || st.pausedForSnapshot) {
    st.pendingWispIngressFrames.push(new Uint8Array(bytes));
    return;
  }
  pollNetworkClock(performance.now(), true);
  let ptr = 0;
  try {
    ptr = copyIntoWasm(bytes);
    st.wasmExports.vm_net_push_wisp(ptr, bytes.byteLength);
  } catch {
    return;
  } finally {
    if (ptr) {
      st.wasmExports.wasm_dealloc(ptr, bytes.byteLength);
    }
  }
  pollNetworkClock(performance.now(), true);
}

export function getStreamRxRoom(streamId) {
  if (st.stepInFlight || st.pausedForSnapshot) {
    return 0;
  }
  if (!st.wasmExports || !st.wasmExports.vm_net_stream_rx_room) {
    return 65_536;
  }
  return st.wasmExports.vm_net_stream_rx_room(streamId >>> 0) | 0;
}

export function clearPendingRemoteQueue() {
  if (st.pendingRemoteTimer !== null) {
    clearTimeout(st.pendingRemoteTimer);
    st.pendingRemoteTimer = null;
  }
  st.pendingRemoteFrames.length = 0;
  st.pendingRemoteBytes = 0;
}

export function failAllRemoteStreams(reason) {
  clearPendingRemoteQueue();
  st.remoteWispHandshakeDone = false;
  if (st.remoteWispStreams.size === 0) return;
  const activeIds = Array.from(st.remoteWispStreams);
  st.remoteWispStreams.clear();
  for (const sid of activeIds) {
    pushWispFrameToWasm(encodeWispClose(sid, reason));
  }
  wakeFromIdle();
}

export function queuePendingRemoteFrame(streamId, frameBytes) {
  if (
    st.pendingRemoteFrames.length >= MAX_PENDING_REMOTE_FRAMES ||
    st.pendingRemoteBytes + frameBytes.byteLength > MAX_PENDING_REMOTE_BYTES
  ) {
    st.remoteWispStreams.delete(streamId);
    pushWispFrameToWasm(encodeWispClose(streamId, WISP_CLOSE_THROTTLED));
    wakeFromIdle();
    return;
  }
  st.pendingRemoteFrames.push({ streamId, bytes: frameBytes });
  st.pendingRemoteBytes += frameBytes.byteLength;
  if (st.pendingRemoteTimer === null) {
    st.pendingRemoteTimer = setTimeout(() => {
      st.pendingRemoteTimer = null;
      if (!st.remoteWispHandshakeDone) {
        failAllRemoteStreams(WISP_CLOSE_TIMEOUT);
      }
    }, REMOTE_CONNECT_WAIT_MS);
  }
}

export function flushPendingRemoteFrames() {
  if (st.pendingRemoteTimer !== null) {
    clearTimeout(st.pendingRemoteTimer);
    st.pendingRemoteTimer = null;
  }
  while (
    st.pendingRemoteFrames.length > 0 &&
    st.wispSocket &&
    st.wispSocket.readyState === WebSocket.OPEN &&
    st.remoteWispHandshakeDone
  ) {
    const item = st.pendingRemoteFrames.shift();
    st.pendingRemoteBytes = Math.max(0, st.pendingRemoteBytes - item.bytes.byteLength);
    if (!st.remoteWispStreams.has(item.streamId)) {
      continue;
    }
    try {
      st.wispSocket.send(toUnsharedBytes(item.bytes));
    } catch {
      failAllRemoteStreams(WISP_CLOSE_NETWORK_ERROR);
      break;
    }
  }
}

export function drainWispTx() {
  if (
    st.stepInFlight ||
    st.pausedForSnapshot ||
    !st.wasmExports ||
    !st.wasmMemory ||
    !st.wasmExports.vm_net_drain_wisp
  ) {
    return;
  }
  for (let i = 0; i < 64; i++) {
    const len = toPtr(st.wasmExports.vm_net_drain_wisp());
    if (len === 0) break;
    const ptr = toPtr(st.wasmExports.vm_net_wisp_ptr());
    if (!ptr) break;
    const copy = new Uint8Array(len);
    copy.set(new Uint8Array(st.wasmMemory.buffer, ptr, len));

    const pkt = decodeWispFrame(copy);
    if (!pkt) continue;

    switch (pkt.type) {
      case WISP_PKT_CONNECT: {
        if (st.klMirrorHandler && isLocalKlMirrorConnect(pkt)) {
          st.klMirrorHandler.openStream(pkt.streamId);
          break;
        }
        if (st.wispSocket && st.wispSocket.readyState === WebSocket.OPEN && st.remoteWispHandshakeDone) {
          st.remoteWispStreams.add(pkt.streamId);
          try {
            st.wispSocket.send(copy);
          } catch {
            failAllRemoteStreams(WISP_CLOSE_NETWORK_ERROR);
          }
        } else if (
          st.wispSocket &&
          (st.wispSocket.readyState === WebSocket.CONNECTING ||
            (st.wispSocket.readyState === WebSocket.OPEN && !st.remoteWispHandshakeDone))
        ) {
          st.remoteWispStreams.add(pkt.streamId);
          queuePendingRemoteFrame(pkt.streamId, copy);
        } else {
          pushWispFrameToWasm(encodeWispClose(pkt.streamId, WISP_CLOSE_UNREACHABLE));
          wakeFromIdle();
        }
        break;
      }
      case WISP_PKT_DATA: {
        if (st.klMirrorHandler && st.klMirrorHandler.hasStream(pkt.streamId)) {
          st.klMirrorHandler.feedData(pkt.streamId, pkt.payload);
          break;
        }
        if (!st.remoteWispStreams.has(pkt.streamId)) {
          break;
        }
        if (st.wispSocket && st.wispSocket.readyState === WebSocket.OPEN && st.remoteWispHandshakeDone) {
          try {
            st.wispSocket.send(copy);
          } catch {
            failAllRemoteStreams(WISP_CLOSE_NETWORK_ERROR);
          }
        } else if (
          st.wispSocket &&
          (st.wispSocket.readyState === WebSocket.CONNECTING || st.wispSocket.readyState === WebSocket.OPEN)
        ) {
          queuePendingRemoteFrame(pkt.streamId, copy);
        } else {
          st.remoteWispStreams.delete(pkt.streamId);
          pushWispFrameToWasm(encodeWispClose(pkt.streamId, WISP_CLOSE_NETWORK_ERROR));
          wakeFromIdle();
        }
        break;
      }
      case WISP_PKT_CLOSE: {
        if (st.klMirrorHandler && st.klMirrorHandler.hasStream(pkt.streamId)) {
          st.klMirrorHandler.closeStream(pkt.streamId);
          break;
        }
        if (st.remoteWispStreams.delete(pkt.streamId)) {
          if (st.wispSocket && st.wispSocket.readyState === WebSocket.OPEN && st.remoteWispHandshakeDone) {
            try {
              st.wispSocket.send(copy);
            } catch {
              // Ignore send error on closing stream.
            }
          }
        }
        break;
      }
      default:
        break;
    }
  }
}

export function disconnectWisp() {
  st.wispGen++;
  st.wispUrl = null;
  st.remoteWispHandshakeDone = false;
  clearPendingRemoteQueue();
  st.remoteWispStreams.clear();
  if (st.wispReconnectTimer !== null) {
    clearTimeout(st.wispReconnectTimer);
    st.wispReconnectTimer = null;
  }
  if (st.wispSocket) {
    const old = st.wispSocket;
    st.wispSocket = null;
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
}

export function scheduleWispReconnect(url, gen) {
  if (!st.running || gen !== st.wispGen || st.wispUrl !== url) return;
  if (st.wispReconnectTimer !== null) return;
  const jitter = Math.floor(Math.random() * 250);
  const delay = Math.min(st.wispBackoffMs, WISP_BACKOFF_MAX_MS) + jitter;
  st.wispBackoffMs = Math.min(st.wispBackoffMs * 2, WISP_BACKOFF_MAX_MS);
  st.wispReconnectTimer = setTimeout(() => {
    st.wispReconnectTimer = null;
    if (st.running && gen === st.wispGen && st.wispUrl === url) {
      openWispSocket(url, gen);
    }
  }, delay);
}

export function openWispSocket(url, gen) {
  if (!st.running || gen !== st.wispGen || st.wispUrl !== url) return;
  st.remoteWispHandshakeDone = false;
  let ws;
  try {
    ws = new WebSocket(url);
  } catch {
    failAllRemoteStreams(WISP_CLOSE_UNREACHABLE);
    scheduleWispReconnect(url, gen);
    return;
  }
  ws.binaryType = "arraybuffer";
  st.wispSocket = ws;

  ws.onopen = () => {
    if (gen !== st.wispGen || st.wispSocket !== ws) {
      try {
        ws.close();
      } catch {
        // Ignore stale socket close.
      }
      return;
    }
    st.wispBackoffMs = WISP_BACKOFF_INITIAL_MS;
  };

  ws.onmessage = (event) => {
    if (gen !== st.wispGen || st.wispSocket !== ws || !st.wasmExports) return;
    if (!(event.data instanceof ArrayBuffer)) return;
    const bytes = new Uint8Array(event.data);
    const pkt = decodeWispFrame(bytes);
    if (!pkt) return;

    if (pkt.type === WISP_PKT_CONTINUE && pkt.streamId === 0) {
      st.remoteWispHandshakeDone = true;
      const effectiveCredits = Math.max(1, Math.min(INITIAL_WISP_CREDITS, pkt.bufferRemaining));
      pushWispFrameToWasm(encodeWispContinue(0, effectiveCredits));
      flushPendingRemoteFrames();
      drainWispTx();
      wakeFromIdle();
      return;
    }

    if (pkt.streamId === 0 || !st.remoteWispStreams.has(pkt.streamId)) {
      return;
    }
    if (pkt.type === WISP_PKT_CLOSE) {
      st.remoteWispStreams.delete(pkt.streamId);
    }
    pushWispFrameToWasm(bytes);
    drainWispTx();
    wakeFromIdle();
  };

  const handleDrop = () => {
    if (gen !== st.wispGen) return;
    if (st.wispSocket === ws) {
      st.wispSocket = null;
    }
    // Tear down only remote Wisp streams so browser-local kl mirror stays online.
    failAllRemoteStreams(WISP_CLOSE_NETWORK_ERROR);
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

export function connectWisp(validUrl) {
  disconnectWisp();
  if (!validUrl) return;
  st.wispUrl = validUrl;
  st.wispBackoffMs = WISP_BACKOFF_INITIAL_MS;
  const gen = ++st.wispGen;
  openWispSocket(validUrl, gen);
}
