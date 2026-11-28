import { connect } from "cloudflare:sockets";
import {
  CONNECT_TIMEOUT_MS,
  INITIAL_BUFFER_SIZE,
  MAX_CONCURRENT_STREAMS,
  MAX_STREAM_QUEUE_BYTES,
  STREAM_IDLE_TIMEOUT_MS,
  WISP_CLOSE_BLOCKED,
  WISP_CLOSE_DATA_TIMEOUT,
  WISP_CLOSE_INVALID_INFO,
  WISP_CLOSE_NETWORK_ERROR,
  WISP_CLOSE_REFUSED,
  WISP_CLOSE_THROTTLED,
  WISP_CLOSE_TIMEOUT,
  WISP_CLOSE_UNREACHABLE,
  WISP_CLOSE_VOLUNTARY,
  WISP_PKT_CLOSE,
  WISP_PKT_CONNECT,
  WISP_PKT_DATA,
  WISP_STREAM_TCP,
  constantTimeEqual,
  decodeWispPacket,
  encodeClose,
  encodeContinue,
  encodeData,
  isOriginAllowed,
  parseAllowedOrigins,
  parseAllowedPorts,
  validateConnectTarget,
  validateResolvedIp,
} from "./policy.js";

const DOH_ENDPOINT = "https://cloudflare-dns.com/dns-query";
const DOH_TIMEOUT_MS = 5_000;
const MAX_WS_BUFFERED_BYTES = MAX_STREAM_QUEUE_BYTES * 2;

function mapSocketErrorReason(err) {
  const msg = String(err && err.message ? err.message : err).toLowerCase();
  if (msg.includes("refused")) return WISP_CLOSE_REFUSED;
  if (msg.includes("timeout") || msg.includes("timed out")) return WISP_CLOSE_TIMEOUT;
  if (msg.includes("block") || msg.includes("denied") || msg.includes("forbidden")) {
    return WISP_CLOSE_BLOCKED;
  }
  if (msg.includes("unreachable") || msg.includes("resolve") || msg.includes("dns")) {
    return WISP_CLOSE_UNREACHABLE;
  }
  return WISP_CLOSE_NETWORK_ERROR;
}

async function queryDohRecord(hostname, rrType, signal) {
  const url = `${DOH_ENDPOINT}?name=${encodeURIComponent(hostname)}&type=${rrType}`;
  const res = await fetch(url, {
    headers: { accept: "application/dns-json" },
    signal,
  });
  if (!res.ok) {
    throw new Error(`DoH HTTP ${res.status}`);
  }
  const body = await res.json();
  if (!body || body.Status !== 0 || !Array.isArray(body.Answer)) {
    return [];
  }
  const wantType = rrType === "A" ? 1 : 28;
  const ips = [];
  for (const ans of body.Answer) {
    if (ans && ans.type === wantType && typeof ans.data === "string") {
      ips.push(ans.data.trim());
    }
  }
  return ips;
}

/**
 * Resolve A/AAAA records via DoH and validate every returned IP against the SSRF blocklist
 * before connecting directly by IP (prevents DNS rebinding TOCTOU).
 */
async function resolveAndValidateHost(hostname) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), DOH_TIMEOUT_MS);
  try {
    const [v4s, v6s] = await Promise.all([
      queryDohRecord(hostname, "A", ctrl.signal),
      queryDohRecord(hostname, "AAAA", ctrl.signal),
    ]);
    const all = [...v4s, ...v6s];
    if (all.length === 0) {
      return { ok: false, reason: WISP_CLOSE_UNREACHABLE };
    }
    // Fail closed if ANY resolved record points to a private, loopback, or reserved IP.
    for (const ip of all) {
      if (!validateResolvedIp(ip, false)) {
        return { ok: false, reason: WISP_CLOSE_BLOCKED };
      }
    }
    const chosen = v4s.length > 0 ? v4s[0] : v6s[0];
    return { ok: true, ip: chosen };
  } catch {
    return { ok: false, reason: WISP_CLOSE_UNREACHABLE };
  } finally {
    clearTimeout(timer);
  }
}

function handleWispSession(ws, allowedPorts) {
  const streams = new Map();
  let wsClosed = false;

  const safeSend = (bytes) => {
    if (wsClosed) return false;
    try {
      ws.send(bytes);
      return true;
    } catch {
      teardownAll();
      return false;
    }
  };

  const closeStreamObj = (st, reason, notifyClient) => {
    if (!st || st.closed) return;
    st.closed = true;
    if (streams.get(st.id) === st) {
      streams.delete(st.id);
    }
    if (st.connectTimer !== null) {
      clearTimeout(st.connectTimer);
      st.connectTimer = null;
    }
    if (st.idleTimer !== null) {
      clearTimeout(st.idleTimer);
      st.idleTimer = null;
    }
    st.queue.length = 0;
    st.queuedBytes = 0;
    try {
      if (st.reader) {
        void st.reader.cancel().catch(() => {});
      }
    } catch {
      // Ignore cancel errors during teardown.
    }
    try {
      if (st.writer) {
        void st.writer.abort().catch(() => {});
      }
    } catch {
      // Ignore writer abort errors during teardown.
    }
    try {
      if (st.socket) {
        void st.socket.close().catch(() => {});
      }
    } catch {
      // Ignore socket close errors during teardown.
    }
    if (notifyClient) {
      safeSend(encodeClose(st.id, reason));
    }
  };

  const resetIdleTimer = (st) => {
    if (st.closed || streams.get(st.id) !== st) return;
    if (st.idleTimer !== null) {
      clearTimeout(st.idleTimer);
    }
    st.idleTimer = setTimeout(() => {
      closeStreamObj(st, WISP_CLOSE_DATA_TIMEOUT, true);
    }, STREAM_IDLE_TIMEOUT_MS);
  };

  const teardownAll = () => {
    if (wsClosed) return;
    wsClosed = true;
    for (const st of Array.from(streams.values())) {
      closeStreamObj(st, WISP_CLOSE_VOLUNTARY, false);
    }
  };

  const pumpWrites = async (st) => {
    if (st.writing || st.closed || !st.opened || !st.writer) return;
    st.writing = true;
    try {
      while (!st.closed && st.queue.length > 0) {
        const chunk = st.queue.shift();
        st.queuedBytes -= chunk.byteLength;
        await st.writer.write(chunk);
        if (st.closed || streams.get(st.id) !== st) return;
        resetIdleTimer(st);
        const remaining = Math.max(0, INITIAL_BUFFER_SIZE - st.queue.length);
        safeSend(encodeContinue(st.id, remaining));
      }
    } catch (err) {
      closeStreamObj(st, mapSocketErrorReason(err), true);
    } finally {
      st.writing = false;
    }
  };

  const pumpReads = async (st) => {
    try {
      while (!st.closed) {
        if (typeof ws.bufferedAmount === "number" && ws.bufferedAmount > MAX_WS_BUFFERED_BYTES) {
          closeStreamObj(st, WISP_CLOSE_THROTTLED, true);
          return;
        }
        const { value, done } = await st.reader.read();
        if (st.closed || streams.get(st.id) !== st) return;
        if (done) {
          closeStreamObj(st, WISP_CLOSE_VOLUNTARY, true);
          return;
        }
        if (value && value.byteLength > 0) {
          resetIdleTimer(st);
          for (let off = 0; off < value.byteLength; off += 16_384) {
            if (st.closed) return;
            if (
              typeof ws.bufferedAmount === "number" &&
              ws.bufferedAmount > MAX_WS_BUFFERED_BYTES
            ) {
              closeStreamObj(st, WISP_CLOSE_THROTTLED, true);
              return;
            }
            const slice = value.subarray(off, Math.min(value.byteLength, off + 16_384));
            if (!safeSend(encodeData(st.id, slice))) return;
          }
        }
      }
    } catch (err) {
      closeStreamObj(st, mapSocketErrorReason(err), true);
    }
  };

  const openStream = async (streamId, streamType, port, rawHost) => {
    if (streams.has(streamId)) {
      closeStreamObj(streams.get(streamId), WISP_CLOSE_INVALID_INFO, true);
      return;
    }
    if (streamType !== WISP_STREAM_TCP) {
      safeSend(encodeClose(streamId, WISP_CLOSE_INVALID_INFO));
      return;
    }
    if (streams.size >= MAX_CONCURRENT_STREAMS) {
      safeSend(encodeClose(streamId, WISP_CLOSE_UNREACHABLE));
      return;
    }

    const check = validateConnectTarget(rawHost, port, {
      allowedPorts,
      allowAllPorts: false,
      allowLoopback: false,
    });
    if (!check.ok) {
      safeSend(encodeClose(streamId, check.reason));
      return;
    }

    // Reserve stream slot synchronously before any async DoH lookup so concurrent CONNECTs
    // cannot race past MAX_CONCURRENT_STREAMS.
    const st = {
      id: streamId,
      socket: null,
      reader: null,
      writer: null,
      opened: false,
      queue: [],
      queuedBytes: 0,
      writing: false,
      closed: false,
      connectTimer: null,
      idleTimer: null,
    };
    streams.set(streamId, st);
    resetIdleTimer(st);

    st.connectTimer = setTimeout(() => {
      closeStreamObj(st, WISP_CLOSE_TIMEOUT, true);
    }, CONNECT_TIMEOUT_MS);

    let connectHost = check.host;
    if (!check.isIp) {
      const resolved = await resolveAndValidateHost(check.host);
      if (st.closed || streams.get(streamId) !== st) return;
      if (!resolved.ok) {
        closeStreamObj(st, resolved.reason, true);
        return;
      }
      connectHost = resolved.ip;
    }

    let socket;
    try {
      socket = connect({ hostname: connectHost, port: check.port });
      st.socket = socket;
      st.reader = socket.readable.getReader();
      st.writer = socket.writable.getWriter();
    } catch (err) {
      closeStreamObj(st, mapSocketErrorReason(err), true);
      return;
    }

    socket.opened.then(
      () => {
        if (st.closed || streams.get(streamId) !== st) return;
        st.opened = true;
        if (st.connectTimer !== null) {
          clearTimeout(st.connectTimer);
          st.connectTimer = null;
        }
        resetIdleTimer(st);
        void pumpWrites(st);
        void pumpReads(st);
      },
      (err) => {
        closeStreamObj(st, mapSocketErrorReason(err), true);
      },
    );
  };

  ws.accept();
  // Wisp v1 handshake: announce initial per-stream packet buffer credits on stream 0.
  safeSend(encodeContinue(0, INITIAL_BUFFER_SIZE));

  ws.addEventListener("message", (event) => {
    if (wsClosed) return;
    if (!(event.data instanceof ArrayBuffer)) {
      return;
    }
    const pkt = decodeWispPacket(new Uint8Array(event.data));
    if (!pkt.ok) {
      if (pkt.streamId) {
        const existing = streams.get(pkt.streamId);
        if (existing) {
          closeStreamObj(existing, WISP_CLOSE_INVALID_INFO, true);
        } else {
          safeSend(encodeClose(pkt.streamId, WISP_CLOSE_INVALID_INFO));
        }
      }
      return;
    }

    switch (pkt.type) {
      case WISP_PKT_CONNECT:
        void openStream(pkt.streamId, pkt.streamType, pkt.port, pkt.host);
        break;
      case WISP_PKT_DATA: {
        const st = streams.get(pkt.streamId);
        if (!st || st.closed) return;
        if (
          st.queue.length >= INITIAL_BUFFER_SIZE * 2 ||
          st.queuedBytes + pkt.payload.byteLength > MAX_STREAM_QUEUE_BYTES
        ) {
          closeStreamObj(st, WISP_CLOSE_THROTTLED, true);
          return;
        }
        if (pkt.payload.byteLength > 0) {
          const copy = new Uint8Array(pkt.payload.byteLength);
          copy.set(pkt.payload);
          st.queue.push(copy);
          st.queuedBytes += copy.byteLength;
          resetIdleTimer(st);
          void pumpWrites(st);
        }
        break;
      }
      case WISP_PKT_CLOSE: {
        const st = streams.get(pkt.streamId);
        if (st) {
          closeStreamObj(st, pkt.reason, false);
        }
        break;
      }
      default:
        break;
    }
  });

  ws.addEventListener("close", teardownAll);
  ws.addEventListener("error", teardownAll);
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method === "GET" && url.pathname === "/health") {
      return new Response("ok\n", {
        status: 200,
        headers: { "content-type": "text/plain; charset=utf-8" },
      });
    }

    if (request.method !== "GET") {
      return new Response("Method Not Allowed\n", { status: 405 });
    }

    const upgrade = request.headers.get("upgrade");
    if (!upgrade || upgrade.toLowerCase() !== "websocket") {
      return new Response("Expected WebSocket Upgrade\n", { status: 426 });
    }

    const allowedOrigins = parseAllowedOrigins(env?.ALLOWED_ORIGINS);
    const origin = request.headers.get("origin");
    if (!isOriginAllowed(origin, allowedOrigins)) {
      return new Response("Forbidden Origin\n", { status: 403 });
    }

    if (typeof env?.WISP_ACCESS_TOKEN === "string" && env.WISP_ACCESS_TOKEN.length > 0) {
      const provided = url.searchParams.get("token") || "";
      if (!constantTimeEqual(provided, env.WISP_ACCESS_TOKEN)) {
        return new Response("Unauthorized\n", { status: 401 });
      }
    }

    const allowedPorts = parseAllowedPorts(env?.ALLOWED_PORTS);
    const pair = new WebSocketPair();
    const client = pair[0];
    const server = pair[1];
    handleWispSession(server, allowedPorts);

    return new Response(null, {
      status: 101,
      webSocket: client,
    });
  },
};
