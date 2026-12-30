#!/usr/bin/env node
/* Zero-dependency local Node.js Wisp v1 test relay sharing worker/src/policy.js. */

import crypto from "node:crypto";
import dns from "node:dns/promises";
import http from "node:http";
import net from "node:net";
import { pathToFileURL } from "node:url";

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
  decodeWispPacket,
  encodeClose,
  encodeContinue,
  encodeData,
  isOriginAllowed,
  parseAllowedOrigins,
  parseAllowedPorts,
  validateConnectTarget,
  validateResolvedIp,
} from "./src/policy.js";

const WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const MAX_WS_FRAME_BYTES = 1024 * 1024;
const MAX_WS_BUFFER_BYTES = 2 * 1024 * 1024;
const MAX_WS_FRAG_CHUNKS = 256;
const MAX_CONTROL_FRAME_BYTES = 125;
const MAX_ACTIVE_CONNECTIONS = 64;

function encodeWsFrame(opcode, payload) {
  const data = payload instanceof Uint8Array ? payload : new Uint8Array(payload || 0);
  const len = data.byteLength;
  let hdrLen = 2;
  if (len >= 126 && len < 65536) hdrLen = 4;
  else if (len >= 65536) hdrLen = 10;
  const out = Buffer.allocUnsafe(hdrLen + len);
  out[0] = 0x80 | (opcode & 0x0f);
  if (len < 126) {
    out[1] = len;
  } else if (len < 65536) {
    out[1] = 126;
    out.writeUInt16BE(len, 2);
  } else {
    out[1] = 127;
    out.writeBigUInt64BE(BigInt(len), 2);
  }
  out.set(data, hdrLen);
  return out;
}

class SimpleWsConnection {
  constructor(socket, initialHead) {
    this.socket = socket;
    this.buf = Buffer.alloc(0);
    this.closed = false;
    this.fragOpcode = 0;
    this.fragChunks = [];
    this.fragBytes = 0;
    this.onBinary = () => {};
    this.onDrain = () => {};
    this.onClose = () => {};

    socket.on("data", (chunk) => this._onData(chunk));
    socket.on("drain", () => {
      if (!this.closed) this.onDrain();
    });
    socket.on("close", () => this._finish());
    socket.on("error", () => this._finish());

    if (initialHead && initialHead.length > 0) {
      if (initialHead.length > MAX_WS_BUFFER_BYTES) {
        this.close(1009);
        return;
      }
      this.buf = Buffer.from(initialHead);
      this._parseFrames();
    }
  }

  sendBinary(payload) {
    if (this.closed || this.socket.destroyed) return false;
    if (this.socket.writableLength > MAX_WS_BUFFER_BYTES) {
      this.close(1008);
      return false;
    }
    try {
      return this.socket.write(encodeWsFrame(0x02, payload));
    } catch {
      this._finish();
      return false;
    }
  }

  close(code = 1000) {
    if (this.closed) return;
    const body = Buffer.allocUnsafe(2);
    body.writeUInt16BE(code, 0);
    try {
      this.socket.write(encodeWsFrame(0x08, body));
    } catch {
      // Ignore write error on closing socket.
    }
    this.socket.end();
    this._finish();
  }

  _finish() {
    if (this.closed) return;
    this.closed = true;
    this.buf = Buffer.alloc(0);
    this.fragChunks.length = 0;
    this.onClose();
  }

  _onData(chunk) {
    if (this.closed) return;
    if (this.buf.length + chunk.length > MAX_WS_BUFFER_BYTES) {
      this.close(1009);
      return;
    }
    this.buf = this.buf.length === 0 ? Buffer.from(chunk) : Buffer.concat([this.buf, chunk]);
    this._parseFrames();
  }

  _parseFrames() {
    while (!this.closed && this.buf.length >= 2) {
      const b0 = this.buf[0];
      const b1 = this.buf[1];
      if ((b0 & 0x70) !== 0) {
        // Reject non-zero RSV1-3 bits (no extensions negotiated).
        this.close(1002);
        return;
      }
      const fin = (b0 & 0x80) !== 0;
      const opcode = b0 & 0x0f;
      const masked = (b1 & 0x80) !== 0;
      let payloadLen = b1 & 0x7f;
      let off = 2;

      if (!masked) {
        // RFC 6455 requires all client-to-server frames to be masked.
        this.close(1002);
        return;
      }

      const isControl = opcode >= 0x08;
      if (isControl && (!fin || payloadLen > MAX_CONTROL_FRAME_BYTES)) {
        // RFC 6455 section 5.5: control frames MUST NOT be fragmented and <= 125 bytes.
        this.close(1002);
        return;
      }

      if (payloadLen === 126) {
        if (this.buf.length < off + 2) return;
        payloadLen = this.buf.readUInt16BE(off);
        off += 2;
      } else if (payloadLen === 127) {
        if (this.buf.length < off + 8) return;
        const bigLen = this.buf.readBigUInt64BE(off);
        if (bigLen > BigInt(MAX_WS_FRAME_BYTES)) {
          this.close(1009);
          return;
        }
        payloadLen = Number(bigLen);
        off += 8;
      }

      if (payloadLen > MAX_WS_FRAME_BYTES) {
        this.close(1009);
        return;
      }

      const maskLen = 4;
      if (this.buf.length < off + maskLen + payloadLen) return;
      const mask = this.buf.subarray(off, off + 4);
      off += 4;
      const payload = Buffer.allocUnsafe(payloadLen);
      for (let i = 0; i < payloadLen; i++) {
        payload[i] = this.buf[off + i] ^ mask[i & 3];
      }
      const remaining = this.buf.length - (off + payloadLen);
      this.buf =
        remaining === 0
          ? Buffer.alloc(0)
          : Buffer.from(this.buf.subarray(off + payloadLen));

      if (opcode === 0x08) {
        this.close(1000);
        return;
      }
      if (opcode === 0x09) {
        if (!this.socket.destroyed && this.socket.writableLength <= MAX_WS_BUFFER_BYTES) {
          this.socket.write(encodeWsFrame(0x0a, payload));
        }
        continue;
      }
      if (opcode === 0x0a) {
        continue;
      }

      if (opcode === 0x00) {
        if (this.fragOpcode === 0) {
          this.close(1002);
          return;
        }
        if (this.fragChunks.length >= MAX_WS_FRAG_CHUNKS) {
          this.close(1009);
          return;
        }
        this.fragBytes += payload.length;
        if (this.fragBytes > MAX_WS_FRAME_BYTES) {
          this.close(1009);
          return;
        }
        this.fragChunks.push(payload);
        if (fin) {
          const full = Buffer.concat(this.fragChunks);
          const op = this.fragOpcode;
          this.fragOpcode = 0;
          this.fragChunks = [];
          this.fragBytes = 0;
          if (op === 0x02) {
            this.onBinary(new Uint8Array(full.buffer, full.byteOffset, full.byteLength));
          }
        }
      } else if (opcode === 0x02 || opcode === 0x01) {
        if (this.fragOpcode !== 0) {
          // Reject interleaved data frames while a fragmented message is open.
          this.close(1002);
          return;
        }
        if (fin) {
          if (opcode === 0x02) {
            this.onBinary(new Uint8Array(payload.buffer, payload.byteOffset, payload.byteLength));
          }
        } else {
          this.fragOpcode = opcode;
          this.fragChunks = [payload];
          this.fragBytes = payload.length;
        }
      } else {
        this.close(1002);
        return;
      }
    }
  }
}

function mapNetError(err) {
  const code = err && err.code ? String(err.code) : "";
  if (code === "ECONNREFUSED") return WISP_CLOSE_REFUSED;
  if (code === "ETIMEDOUT") return WISP_CLOSE_TIMEOUT;
  if (code === "ENOTFOUND" || code === "EHOSTUNREACH" || code === "ENETUNREACH") {
    return WISP_CLOSE_UNREACHABLE;
  }
  return WISP_CLOSE_NETWORK_ERROR;
}

export function createLocalWispServer(options = {}) {
  const {
    allowedOrigins = parseAllowedOrigins(options.allowedOriginsRaw),
    allowedPorts = parseAllowedPorts(options.allowedPortsRaw),
    allowLoopbackTest = false,
    allowAllPorts = false,
    allowAnyOrigin = false,
    maxStreams = MAX_CONCURRENT_STREAMS,
    maxConnections = MAX_ACTIVE_CONNECTIONS,
    hostMap = new Map(),
  } = options;

  const server = http.createServer((req, res) => {
    if (req.method === "GET" && req.url === "/health") {
      res.writeHead(200, { "content-type": "text/plain; charset=utf-8" });
      res.end("ok\n");
      return;
    }
    res.writeHead(426, { "content-type": "text/plain; charset=utf-8" });
    res.end("Expected WebSocket Upgrade\n");
  });

  const activeConnections = new Set();

  server.on("upgrade", (req, socket, head) => {
    const rejectHttp = (status, text) => {
      try {
        socket.write(
          `HTTP/1.1 ${status}\r\nConnection: close\r\nContent-Type: text/plain\r\nContent-Length: ${text.length}\r\n\r\n${text}`,
        );
      } catch {
        // Ignore socket error.
      }
      socket.destroy();
    };

    if (req.method !== "GET") {
      rejectHttp("405 Method Not Allowed", "Method Not Allowed\n");
      return;
    }
    if (activeConnections.size >= maxConnections) {
      rejectHttp("503 Service Unavailable", "Too Many Connections\n");
      return;
    }
    const upgrade = String(req.headers.upgrade || "").toLowerCase();
    const conn = String(req.headers.connection || "").toLowerCase();
    const version = String(req.headers["sec-websocket-version"] || "");
    const key = req.headers["sec-websocket-key"];
    if (
      upgrade !== "websocket" ||
      !conn.includes("upgrade") ||
      version !== "13" ||
      typeof key !== "string" ||
      key.length === 0
    ) {
      rejectHttp("400 Bad Request", "Bad WebSocket Request\n");
      return;
    }

    if (!(allowLoopbackTest && allowAnyOrigin)) {
      const origin = req.headers.origin;
      if (!isOriginAllowed(origin, allowedOrigins)) {
        rejectHttp("403 Forbidden", "Forbidden Origin\n");
        return;
      }
    }

    const accept = crypto.createHash("sha1").update(key + WS_GUID).digest("base64");
    socket.write(
      "HTTP/1.1 101 Switching Protocols\r\n" +
        "Upgrade: websocket\r\n" +
        "Connection: Upgrade\r\n" +
        `Sec-WebSocket-Accept: ${accept}\r\n\r\n`,
    );

    const ws = new SimpleWsConnection(socket, head);
    if (ws.closed) return;
    activeConnections.add(ws);

    const streams = new Map();
    let downlinkPaused = false;

    const pauseAllTcp = () => {
      if (downlinkPaused) return;
      downlinkPaused = true;
      for (const st of streams.values()) {
        if (st.tcp && !st.tcp.destroyed) {
          st.tcp.pause();
        }
      }
    };

    const resumeAllTcp = () => {
      if (!downlinkPaused) return;
      downlinkPaused = false;
      for (const st of streams.values()) {
        if (st.tcp && !st.tcp.destroyed) {
          st.tcp.resume();
        }
      }
    };

    ws.onDrain = resumeAllTcp;

    const closeStreamObj = (st, reason, notifyClient) => {
      if (!st || st.closed) return;
      st.closed = true;
      if (streams.get(st.id) === st) {
        streams.delete(st.id);
      }
      if (st.connectTimer) clearTimeout(st.connectTimer);
      if (st.idleTimer) clearTimeout(st.idleTimer);
      st.queue.length = 0;
      st.queuedBytes = 0;
      if (st.tcp && !st.tcp.destroyed) {
        st.tcp.destroy();
      }
      if (notifyClient) {
        ws.sendBinary(encodeClose(st.id, reason));
      }
    };

    const resetIdleTimer = (st) => {
      if (st.closed || streams.get(st.id) !== st) return;
      if (st.idleTimer) clearTimeout(st.idleTimer);
      st.idleTimer = setTimeout(() => {
        closeStreamObj(st, WISP_CLOSE_DATA_TIMEOUT, true);
      }, STREAM_IDLE_TIMEOUT_MS);
    };

    const flushStreamWrites = (st) => {
      if (st.closed || !st.connected || st.draining || !st.tcp || st.tcp.destroyed) return;
      while (!st.closed && st.queue.length > 0) {
        const chunk = st.queue.shift();
        st.queuedBytes -= chunk.byteLength;
        const ok = st.tcp.write(chunk);
        resetIdleTimer(st);
        if (!ok) {
          st.draining = true;
          break;
        }
        const remaining = Math.max(0, INITIAL_BUFFER_SIZE - st.queue.length);
        ws.sendBinary(encodeContinue(st.id, remaining));
      }
    };

    const openStream = async (streamId, streamType, port, rawHost) => {
      if (streams.has(streamId)) {
        closeStreamObj(streams.get(streamId), WISP_CLOSE_INVALID_INFO, true);
        return;
      }
      if (streamType !== WISP_STREAM_TCP) {
        ws.sendBinary(encodeClose(streamId, WISP_CLOSE_INVALID_INFO));
        return;
      }
      if (streams.size >= maxStreams) {
        ws.sendBinary(encodeClose(streamId, WISP_CLOSE_UNREACHABLE));
        return;
      }

      const lowerHost = typeof rawHost === "string" ? rawHost.replace(/\.$/, "").toLowerCase() : "";
      const mappedTarget = allowLoopbackTest && hostMap.has(lowerHost) ? hostMap.get(lowerHost) : null;
      const checkHost = mappedTarget || rawHost;

      const check = validateConnectTarget(checkHost, port, {
        allowedPorts,
        allowAllPorts: allowLoopbackTest && allowAllPorts,
        allowLoopback: allowLoopbackTest,
      });
      if (!check.ok) {
        ws.sendBinary(encodeClose(streamId, check.reason));
        return;
      }

      const st = {
        id: streamId,
        tcp: null,
        connected: false,
        draining: false,
        closed: false,
        queue: [],
        queuedBytes: 0,
        connectTimer: null,
        idleTimer: null,
      };
      streams.set(streamId, st);
      resetIdleTimer(st);

      st.connectTimer = setTimeout(() => {
        closeStreamObj(st, WISP_CLOSE_TIMEOUT, true);
      }, CONNECT_TIMEOUT_MS);

      let connectIp = check.host;
      let connectFamily = check.family;

      if (!check.isIp) {
        let records;
        try {
          // Append trailing dot to prevent OS search-domain suffix expansion.
          records = await dns.lookup(`${check.host}.`, { all: true });
        } catch {
          closeStreamObj(st, WISP_CLOSE_UNREACHABLE, true);
          return;
        }
        if (st.closed || streams.get(streamId) !== st) return;
        if (!Array.isArray(records) || records.length === 0) {
          closeStreamObj(st, WISP_CLOSE_UNREACHABLE, true);
          return;
        }
        // Reject if ANY resolved address is blocked (defeats dual-record DNS rebinding).
        for (const rec of records) {
          if (!validateResolvedIp(rec.address, allowLoopbackTest)) {
            closeStreamObj(st, WISP_CLOSE_BLOCKED, true);
            return;
          }
        }
        const preferred = records.find((r) => r.family === 4) || records[0];
        connectIp = preferred.address;
        connectFamily = preferred.family;
      }

      if (st.closed || streams.get(streamId) !== st) return;

      const tcp = net.createConnection({
        host: connectIp,
        port: check.port,
        family: connectFamily || undefined,
      });
      tcp.setNoDelay(true);
      st.tcp = tcp;
      if (downlinkPaused) {
        tcp.pause();
      }

      tcp.on("connect", () => {
        if (st.closed || streams.get(streamId) !== st) {
          tcp.destroy();
          return;
        }
        st.connected = true;
        if (st.connectTimer) {
          clearTimeout(st.connectTimer);
          st.connectTimer = null;
        }
        resetIdleTimer(st);
        flushStreamWrites(st);
      });

      tcp.on("drain", () => {
        if (st.closed || streams.get(streamId) !== st) return;
        st.draining = false;
        const remaining = Math.max(0, INITIAL_BUFFER_SIZE - st.queue.length);
        ws.sendBinary(encodeContinue(st.id, remaining));
        flushStreamWrites(st);
      });

      tcp.on("data", (chunk) => {
        if (st.closed || streams.get(streamId) !== st) return;
        resetIdleTimer(st);
        const bytes = new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength);
        for (let off = 0; off < bytes.byteLength; off += 16_384) {
          const ok = ws.sendBinary(
            encodeData(streamId, bytes.subarray(off, Math.min(bytes.byteLength, off + 16_384))),
          );
          if (!ok) {
            pauseAllTcp();
            break;
          }
        }
      });

      tcp.on("end", () => {
        closeStreamObj(st, WISP_CLOSE_VOLUNTARY, true);
      });

      tcp.on("error", (err) => {
        closeStreamObj(st, mapNetError(err), true);
      });

      tcp.on("close", () => {
        closeStreamObj(st, WISP_CLOSE_VOLUNTARY, true);
      });
    };

    ws.onBinary = (frame) => {
      const pkt = decodeWispPacket(frame);
      if (!pkt.ok) {
        if (pkt.streamId) {
          const existing = streams.get(pkt.streamId);
          if (existing) {
            closeStreamObj(existing, WISP_CLOSE_INVALID_INFO, true);
          } else {
            ws.sendBinary(encodeClose(pkt.streamId, WISP_CLOSE_INVALID_INFO));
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
          const socketBuffered = st.tcp ? st.tcp.writableLength : 0;
          if (
            st.queue.length >= INITIAL_BUFFER_SIZE * 2 ||
            st.queuedBytes + socketBuffered + pkt.payload.byteLength > MAX_STREAM_QUEUE_BYTES
          ) {
            closeStreamObj(st, WISP_CLOSE_THROTTLED, true);
            return;
          }
          if (pkt.payload.byteLength > 0) {
            const copy = Buffer.from(pkt.payload);
            st.queue.push(copy);
            st.queuedBytes += copy.byteLength;
            resetIdleTimer(st);
            flushStreamWrites(st);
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
    };

    ws.onClose = () => {
      activeConnections.delete(ws);
      for (const st of Array.from(streams.values())) {
        closeStreamObj(st, WISP_CLOSE_VOLUNTARY, false);
      }
    };

    ws.sendBinary(encodeContinue(0, INITIAL_BUFFER_SIZE));
  });

  const origClose = server.close.bind(server);
  server.closeAll = (cb) => {
    for (const ws of Array.from(activeConnections)) {
      ws.close(1001);
    }
    origClose(cb);
  };

  return server;
}

function parseCliArgs(argv) {
  const opts = {
    host: "127.0.0.1",
    port: 8787,
    allowedOriginsRaw: process.env.ALLOWED_ORIGINS || "https://play.kido.sh,http://localhost:4173,http://127.0.0.1:4173",
    allowedPortsRaw: process.env.ALLOWED_PORTS || "80,443",
    maxStreams: MAX_CONCURRENT_STREAMS,
    allowLoopbackTest: false,
    allowAllPorts: false,
    allowAnyOrigin: false,
    hostMap: new Map(),
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--allow-loopback-test") {
      opts.allowLoopbackTest = true;
    } else if (arg === "--allow-any-origin") {
      opts.allowAnyOrigin = true;
    } else if (arg === "--host" && i + 1 < argv.length) {
      opts.host = argv[++i];
    } else if (arg === "--port" && i + 1 < argv.length) {
      opts.port = Number(argv[++i]);
    } else if (arg === "--allowed-origins" && i + 1 < argv.length) {
      opts.allowedOriginsRaw = argv[++i];
    } else if (arg === "--allowed-ports" && i + 1 < argv.length) {
      const v = argv[++i];
      if (v === "all") {
        opts.allowAllPorts = true;
      } else {
        opts.allowedPortsRaw = v;
      }
    } else if (arg === "--max-streams" && i + 1 < argv.length) {
      const n = Number(argv[++i]);
      if (Number.isInteger(n) && n >= 1 && n <= 256) {
        opts.maxStreams = n;
      }
    } else if (arg === "--map-host" && i + 1 < argv.length) {
      const pair = argv[++i];
      const eq = pair.indexOf("=");
      if (eq > 0 && eq < pair.length - 1) {
        opts.hostMap.set(pair.slice(0, eq).toLowerCase(), pair.slice(eq + 1));
      }
    } else if (arg === "--help" || arg === "-h") {
      console.log(
        "Usage: node local-wisp-server.mjs [--host 127.0.0.1] [--port 8787]\n" +
          "  [--allowed-origins ORIGINS] [--allowed-ports 80,443,22|all]\n" +
          "  [--allow-loopback-test [--allow-any-origin] [--map-host host=127.0.0.1]]",
      );
      process.exit(0);
    }
  }
  return opts;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const opts = parseCliArgs(process.argv.slice(2));
  const srv = createLocalWispServer(opts);
  srv.listen(opts.port, opts.host, () => {
    const addr = srv.address();
    const bindHost = typeof addr === "object" && addr ? addr.address : opts.host;
    const bindPort = typeof addr === "object" && addr ? addr.port : opts.port;
    console.log(`LISTENING ws://${bindHost}:${bindPort}/`);
  });
  process.on("SIGINT", () => srv.closeAll(() => process.exit(0)));
  process.on("SIGTERM", () => srv.closeAll(() => process.exit(0)));
}
