/* Zero-trust browser-local HTTP/1.1 mirror for kl packages over VirtIO-Net Wisp v1. */

export const WISP_HEADER_LEN = 5;

export const WISP_PKT_CONNECT = 0x01;
export const WISP_PKT_DATA = 0x02;
export const WISP_PKT_CONTINUE = 0x03;
export const WISP_PKT_CLOSE = 0x04;

export const WISP_STREAM_TCP = 0x01;

export const WISP_CLOSE_VOLUNTARY = 0x02;
export const WISP_CLOSE_NETWORK_ERROR = 0x03;
export const WISP_CLOSE_INVALID_INFO = 0x41;
export const WISP_CLOSE_UNREACHABLE = 0x42;
export const WISP_CLOSE_TIMEOUT = 0x43;
export const WISP_CLOSE_REFUSED = 0x44;
export const WISP_CLOSE_BLOCKED = 0x48;
export const WISP_CLOSE_THROTTLED = 0x49;

export const INITIAL_WISP_CREDITS = 32;
export const MAX_WISP_FRAME_BYTES = 65_536;

export const LOCAL_KL_MIRROR_HOST = "10.0.2.2";
export const LOCAL_KL_MIRROR_PORT = 8080;
export const PRIMARY_KL_HOST = "kl.kido.sh";
export const PROD_KL_MIRROR_ORIGIN = "https://kl.kido.sh";

export const MAX_LOCAL_KL_STREAMS = 8;
export const MAX_REQ_HEADER_BYTES = 8_192;
export const MAX_REQ_HEADERS = 64;
export const MAX_REQ_PATH_LEN = 512;
export const MAX_MIRROR_RESPONSE_BYTES = 256 * 1024 * 1024;
export const MIRROR_DATA_SLICE_BYTES = 8_192;
export const REQ_HEADER_TIMEOUT_MS = 15_000;
export const UPSTREAM_FETCH_TIMEOUT_MS = 60_000;

const KL_PATH_RE = /^\/v1\/[A-Za-z0-9._/-]+$/;
const HTTP_HEADER_NAME_RE = /^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$/;
const DECIMAL_INT_RE = /^(?:0|[1-9][0-9]{0,14})$/;

const textEncoder = new TextEncoder();
const textDecoderFatal = new TextDecoder("utf-8", { fatal: true });
const HTTP_CHUNK_EOF = new Uint8Array([0x30, 0x0d, 0x0a, 0x0d, 0x0a]);

const STATUS_REASONS = Object.freeze({
  200: "OK",
  204: "No Content",
  206: "Partial Content",
  304: "Not Modified",
  400: "Bad Request",
  403: "Forbidden",
  404: "Not Found",
  405: "Method Not Allowed",
  408: "Request Timeout",
  413: "Content Too Large",
  431: "Request Header Fields Too Large",
  500: "Internal Server Error",
  502: "Bad Gateway",
  503: "Service Unavailable",
  504: "Gateway Timeout",
  505: "HTTP Version Not Supported",
});

export function isLoopbackHost(hostname) {
  const h = String(hostname || "").toLowerCase();
  return h === "localhost" || h === "127.0.0.1" || h === "[::1]";
}

export function encodeWispContinue(streamId, bufferRemaining) {
  const buf = new Uint8Array(9);
  const view = new DataView(buf.buffer);
  buf[0] = WISP_PKT_CONTINUE;
  view.setUint32(1, streamId >>> 0, true);
  view.setUint32(5, bufferRemaining >>> 0, true);
  return buf;
}

export function encodeWispData(streamId, payload) {
  const bytes = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
  const buf = new Uint8Array(WISP_HEADER_LEN + bytes.byteLength);
  const view = new DataView(buf.buffer);
  buf[0] = WISP_PKT_DATA;
  view.setUint32(1, streamId >>> 0, true);
  buf.set(bytes, WISP_HEADER_LEN);
  return buf;
}

export function encodeWispClose(streamId, reason) {
  const buf = new Uint8Array(6);
  const view = new DataView(buf.buffer);
  buf[0] = WISP_PKT_CLOSE;
  view.setUint32(1, streamId >>> 0, true);
  buf[5] = reason & 0xff;
  return buf;
}

export function decodeWispFrame(raw) {
  const bytes = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
  if (bytes.byteLength < WISP_HEADER_LEN || bytes.byteLength > MAX_WISP_FRAME_BYTES) {
    return null;
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const type = bytes[0];
  const streamId = view.getUint32(1, true);
  const payload = bytes.subarray(WISP_HEADER_LEN);

  switch (type) {
    case WISP_PKT_CONNECT: {
      if (streamId === 0 || payload.byteLength < 4 || payload.byteLength - 3 > 253) {
        return null;
      }
      const streamType = payload[0];
      const port = view.getUint16(WISP_HEADER_LEN + 1, true);
      let host;
      try {
        host = textDecoderFatal.decode(payload.subarray(3));
      } catch {
        return null;
      }
      return { type, streamId, streamType, port, host };
    }
    case WISP_PKT_DATA:
      if (streamId === 0) return null;
      return { type, streamId, payload };
    case WISP_PKT_CONTINUE: {
      if (payload.byteLength !== 4) return null;
      const bufferRemaining = view.getUint32(WISP_HEADER_LEN, true);
      return { type, streamId, bufferRemaining };
    }
    case WISP_PKT_CLOSE:
      if (streamId === 0 || payload.byteLength !== 1) return null;
      return { type, streamId, reason: payload[0] };
    default:
      return null;
  }
}

export function assertTrustedKlMirrorBaseUrl(rawUrl, pageLocation) {
  const baseHref = pageLocation?.href || "https://play.kido.sh/";
  const pageOrigin = pageLocation?.origin || new URL(baseHref).origin;
  const pageHost = (pageLocation?.hostname || new URL(baseHref).hostname).toLowerCase();
  const parsed = new URL(String(rawUrl || `${PROD_KL_MIRROR_ORIGIN}/`), baseHref);

  if (parsed.origin === PROD_KL_MIRROR_ORIGIN) {
    if (parsed.protocol !== "https:") {
      throw new Error(`Unsupported kl mirror protocol: ${parsed.protocol}`);
    }
  } else if (isLoopbackHost(pageHost)) {
    const okProto = parsed.protocol === "http:" || parsed.protocol === "https:";
    const okHost = parsed.origin === pageOrigin || isLoopbackHost(parsed.hostname);
    if (!okProto || !okHost) {
      throw new Error(`Untrusted kl mirror origin: ${parsed.origin}`);
    }
  } else {
    throw new Error(`Untrusted kl mirror origin: ${parsed.origin}`);
  }

  parsed.search = "";
  parsed.hash = "";
  if (!parsed.pathname.endsWith("/")) {
    parsed.pathname += "/";
  }
  return parsed;
}

/**
 * Strictly validate kl repository paths: must start with `/v1/`, contain only safe
 * ASCII path characters, and have no empty, `.`, or `..` segments.
 */
export function validateKlRepoPath(rawPath) {
  if (typeof rawPath !== "string" || rawPath.length < 5 || rawPath.length > MAX_REQ_PATH_LEN) {
    return null;
  }
  if (!KL_PATH_RE.test(rawPath) || rawPath.includes("//")) {
    return null;
  }
  const segments = rawPath.slice(1).split("/");
  if (segments.length < 2 || segments[0] !== "v1") {
    return null;
  }
  for (const seg of segments) {
    if (seg.length === 0 || seg === "." || seg === "..") {
      return null;
    }
  }
  return rawPath;
}

function findHeaderTerminator(buf) {
  for (let i = 0; i + 3 < buf.byteLength; i++) {
    if (buf[i] === 0x0d && buf[i + 1] === 0x0a && buf[i + 2] === 0x0d && buf[i + 3] === 0x0a) {
      return i;
    }
  }
  return -1;
}

/**
 * Parse and strictly validate a single HTTP/1.x GET/HEAD request for the kl mirror.
 * Rejects request smuggling (Transfer-Encoding, non-zero Content-Length, obs-fold,
 * bare CR/LF, duplicate Host, pipelined trailing bytes, non-v1 paths).
 */
export function parseMirrorHttpRequest(rawBytes) {
  const bytes = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes);
  const termIdx = findHeaderTerminator(bytes);
  if (termIdx === -1) {
    if (bytes.byteLength > MAX_REQ_HEADER_BYTES) {
      return { state: "error", status: 431, reason: "Request Header Fields Too Large" };
    }
    return { state: "incomplete" };
  }
  if (termIdx > MAX_REQ_HEADER_BYTES) {
    return { state: "error", status: 431, reason: "Request Header Fields Too Large" };
  }
  if (bytes.byteLength > termIdx + 4) {
    return { state: "error", status: 400, reason: "Bad Request" };
  }

  for (let i = 0; i < termIdx; i++) {
    const b = bytes[i];
    const allowed = b === 0x0d || b === 0x0a || b === 0x09 || (b >= 0x20 && b <= 0x7e);
    if (!allowed) {
      return { state: "error", status: 400, reason: "Bad Request" };
    }
  }

  const headText = textDecoderFatal.decode(bytes.subarray(0, termIdx));
  const lines = headText.split("\r\n");
  if (lines.length === 0 || lines.length - 1 > MAX_REQ_HEADERS) {
    return { state: "error", status: 431, reason: "Request Header Fields Too Large" };
  }

  for (const line of lines) {
    if (line.includes("\r") || line.includes("\n")) {
      return { state: "error", status: 400, reason: "Bad Request" };
    }
  }

  const reqParts = lines[0].split(" ");
  if (reqParts.length !== 3) {
    return { state: "error", status: 400, reason: "Bad Request" };
  }
  const [method, target, version] = reqParts;
  if (version !== "HTTP/1.1" && version !== "HTTP/1.0") {
    return { state: "error", status: 505, reason: "HTTP Version Not Supported" };
  }
  if (method !== "GET" && method !== "HEAD") {
    return { state: "error", status: 405, reason: "Method Not Allowed" };
  }

  let hostCount = 0;
  let contentLengthCount = 0;
  for (let i = 1; i < lines.length; i++) {
    const line = lines[i];
    if (line.length === 0 || line[0] === " " || line[0] === "\t") {
      return { state: "error", status: 400, reason: "Bad Request" };
    }
    const colon = line.indexOf(":");
    if (colon <= 0) {
      return { state: "error", status: 400, reason: "Bad Request" };
    }
    const name = line.slice(0, colon);
    if (!HTTP_HEADER_NAME_RE.test(name)) {
      return { state: "error", status: 400, reason: "Bad Request" };
    }
    const lower = name.toLowerCase();
    const val = line.slice(colon + 1).trim();

    if (lower === "transfer-encoding") {
      return { state: "error", status: 400, reason: "Bad Request" };
    }
    if (lower === "content-length") {
      contentLengthCount++;
      if (contentLengthCount > 1 || val !== "0") {
        return { state: "error", status: 400, reason: "Bad Request" };
      }
    }
    if (lower === "host") {
      hostCount++;
      if (hostCount > 1 || val.length === 0) {
        return { state: "error", status: 400, reason: "Bad Request" };
      }
    }
  }

  if (version === "HTTP/1.1" && hostCount !== 1) {
    return { state: "error", status: 400, reason: "Bad Request" };
  }

  const validPath = validateKlRepoPath(target);
  if (!validPath) {
    return { state: "error", status: 403, reason: "Forbidden" };
  }

  return { state: "ready", method, path: validPath, version };
}

function sanitizeHeaderValue(raw, fallback) {
  if (typeof raw !== "string" || raw.length === 0) return fallback;
  const cleaned = raw.replace(/[\r\n\u0000-\u001f\u007f]/g, "").trim();
  return cleaned.length > 0 ? cleaned.slice(0, 256) : fallback;
}

export function buildHttpErrorResponse(status, reason, bodyText) {
  const code = Number.isInteger(status) && status >= 400 && status <= 599 ? status : 500;
  const phrase = STATUS_REASONS[code] || sanitizeHeaderValue(reason, "Error");
  const body = textEncoder.encode(`${bodyText || phrase}\n`);
  const head = textEncoder.encode(
    `HTTP/1.1 ${code} ${phrase}\r\n` +
      "Content-Type: text/plain; charset=utf-8\r\n" +
      `Content-Length: ${body.byteLength}\r\n` +
      "Connection: close\r\n\r\n",
  );
  const out = new Uint8Array(head.byteLength + body.byteLength);
  out.set(head, 0);
  out.set(body, head.byteLength);
  return out;
}

export function buildUpstreamResponseHead(status, method, contentType, contentLengthHeader) {
  const code = Number.isInteger(status) && status >= 100 && status <= 599 ? status : 502;
  const phrase = STATUS_REASONS[code] || "Status";
  const ct = sanitizeHeaderValue(contentType, "application/octet-stream");
  const lines = [`HTTP/1.1 ${code} ${phrase}`, `Content-Type: ${ct}`];
  const noBody = method === "HEAD" || code === 204 || code === 304 || (code >= 100 && code < 200);
  if (noBody) {
    if (typeof contentLengthHeader === "string" && DECIMAL_INT_RE.test(contentLengthHeader.trim())) {
      lines.push(`Content-Length: ${contentLengthHeader.trim()}`);
    }
  } else {
    lines.push("Transfer-Encoding: chunked");
  }
  lines.push("Connection: close");
  return {
    bytes: textEncoder.encode(`${lines.join("\r\n")}\r\n\r\n`),
    chunked: !noBody,
  };
}

export function encodeHttpChunk(data) {
  const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
  const prefix = textEncoder.encode(`${bytes.byteLength.toString(16)}\r\n`);
  const out = new Uint8Array(prefix.byteLength + bytes.byteLength + 2);
  out.set(prefix, 0);
  out.set(bytes, prefix.byteLength);
  out[prefix.byteLength + bytes.byteLength] = 0x0d;
  out[prefix.byteLength + bytes.byteLength + 1] = 0x0a;
  return out;
}

export function isLocalKlMirrorConnect(pkt) {
  if (!pkt || pkt.type !== WISP_PKT_CONNECT || pkt.streamType !== WISP_STREAM_TCP) {
    return false;
  }
  const host = pkt.host.replace(/\.$/, "").toLowerCase();
  return host === LOCAL_KL_MIRROR_HOST && pkt.port === LOCAL_KL_MIRROR_PORT;
}

export function isPrimaryKlFastFailConnect(pkt) {
  if (!pkt || pkt.type !== WISP_PKT_CONNECT || pkt.streamType !== WISP_STREAM_TCP) {
    return false;
  }
  const host = pkt.host.replace(/\.$/, "").toLowerCase();
  return host === PRIMARY_KL_HOST && (pkt.port === 443 || pkt.port === 80);
}

export class LocalKlMirrorHandler {
  constructor({ mirrorBaseUrl, fetchImpl, pushWispFrame, getRxRoom, onWake }) {
    this.mirrorBaseUrl = mirrorBaseUrl;
    this.fetchImpl = fetchImpl;
    this.pushWispFrame = pushWispFrame;
    this.getRxRoom = getRxRoom;
    this.onWake = onWake || (() => {});
    this.streams = new Map();
  }

  hasStream(streamId) {
    return this.streams.has(streamId);
  }

  openStream(streamId) {
    if (this.streams.has(streamId)) {
      this._abortStream(streamId, WISP_CLOSE_INVALID_INFO, true);
      return;
    }
    if (this.streams.size >= MAX_LOCAL_KL_STREAMS) {
      this.pushWispFrame(encodeWispClose(streamId, WISP_CLOSE_UNREACHABLE));
      this.onWake();
      return;
    }

    const st = {
      id: streamId,
      reqChunks: [],
      reqBytes: 0,
      phase: "reading",
      closed: false,
      abortCtrl: null,
      headerTimer: null,
      fetchTimer: null,
      roomWaiter: null,
    };
    st.headerTimer = setTimeout(() => {
      if (!st.closed && st.phase === "reading") {
        void this._sendErrorAndClose(st, 408, "Request Timeout", "Request header timeout");
      }
    }, REQ_HEADER_TIMEOUT_MS);
    this.streams.set(streamId, st);
  }

  feedData(streamId, payload) {
    const st = this.streams.get(streamId);
    if (!st || st.closed) return;
    if (st.phase !== "reading") {
      this._abortStream(streamId, WISP_CLOSE_INVALID_INFO, true);
      return;
    }
    if (payload.byteLength === 0) return;

    if (st.reqBytes + payload.byteLength > MAX_REQ_HEADER_BYTES + 4) {
      st.phase = "responding";
      this._clearHeaderTimer(st);
      void this._sendErrorAndClose(st, 431, "Request Header Fields Too Large", "Request headers too large");
      return;
    }

    const copy = new Uint8Array(payload.byteLength);
    copy.set(payload);
    st.reqChunks.push(copy);
    st.reqBytes += copy.byteLength;

    const merged = new Uint8Array(st.reqBytes);
    let off = 0;
    for (const c of st.reqChunks) {
      merged.set(c, off);
      off += c.byteLength;
    }

    const parsed = parseMirrorHttpRequest(merged);
    if (parsed.state === "incomplete") {
      this.pushWispFrame(encodeWispContinue(streamId, INITIAL_WISP_CREDITS));
      return;
    }

    st.reqChunks.length = 0;
    st.phase = "responding";
    this._clearHeaderTimer(st);

    if (parsed.state === "error") {
      void this._sendErrorAndClose(st, parsed.status, parsed.reason, parsed.reason);
      return;
    }

    void this._handleUpstreamRequest(st, parsed.method, parsed.path);
  }

  closeStream(streamId) {
    this._abortStream(streamId, WISP_CLOSE_VOLUNTARY, false);
  }

  notifyRxProgress() {
    for (const st of this.streams.values()) {
      if (st.roomWaiter) {
        const wake = st.roomWaiter;
        st.roomWaiter = null;
        wake();
      }
    }
  }

  abortAll() {
    for (const id of Array.from(this.streams.keys())) {
      this._abortStream(id, WISP_CLOSE_VOLUNTARY, false);
    }
  }

  _clearHeaderTimer(st) {
    if (st.headerTimer !== null) {
      clearTimeout(st.headerTimer);
      st.headerTimer = null;
    }
  }

  _clearFetchTimer(st) {
    if (st.fetchTimer !== null) {
      clearTimeout(st.fetchTimer);
      st.fetchTimer = null;
    }
  }

  _abortStream(streamId, reason, notifyGuest) {
    const st = this.streams.get(streamId);
    if (!st) return;
    this.streams.delete(streamId);
    st.closed = true;
    this._clearHeaderTimer(st);
    this._clearFetchTimer(st);
    if (st.abortCtrl) {
      try {
        st.abortCtrl.abort();
      } catch {
        // Ignore abort errors.
      }
      st.abortCtrl = null;
    }
    if (st.roomWaiter) {
      const wake = st.roomWaiter;
      st.roomWaiter = null;
      wake();
    }
    if (notifyGuest) {
      this.pushWispFrame(encodeWispClose(streamId, reason));
      this.onWake();
    }
  }

  async _writeToGuest(st, data) {
    let off = 0;
    while (off < data.byteLength) {
      if (st.closed) return false;
      const sliceLen = Math.min(MIRROR_DATA_SLICE_BYTES, data.byteLength - off);
      while (!st.closed) {
        const room = this.getRxRoom(st.id);
        if (room < 0) {
          this._abortStream(st.id, WISP_CLOSE_VOLUNTARY, false);
          return false;
        }
        if (room >= sliceLen) {
          break;
        }
        this.onWake();
        await new Promise((resolve) => {
          const t = setTimeout(() => {
            if (st.roomWaiter === done) {
              st.roomWaiter = null;
            }
            resolve();
          }, 16);
          const done = () => {
            clearTimeout(t);
            resolve();
          };
          st.roomWaiter = done;
        });
      }
      if (st.closed) return false;
      const slice = data.subarray(off, off + sliceLen);
      this.pushWispFrame(encodeWispData(st.id, slice));
      this.onWake();
      off += sliceLen;
    }
    return true;
  }

  async _sendErrorAndClose(st, status, reason, bodyText) {
    const resp = buildHttpErrorResponse(status, reason, bodyText);
    const ok = await this._writeToGuest(st, resp);
    if (ok && !st.closed) {
      this._abortStream(st.id, WISP_CLOSE_VOLUNTARY, true);
    }
  }

  async _handleUpstreamRequest(st, method, validPath) {
    let targetUrl;
    try {
      const rel = validPath.slice(1);
      targetUrl = new URL(rel, this.mirrorBaseUrl);
      if (
        targetUrl.origin !== this.mirrorBaseUrl.origin ||
        !targetUrl.pathname.startsWith(this.mirrorBaseUrl.pathname)
      ) {
        await this._sendErrorAndClose(st, 403, "Forbidden", "Path escapes mirror base");
        return;
      }
    } catch {
      await this._sendErrorAndClose(st, 400, "Bad Request", "Invalid mirror URL");
      return;
    }

    const ctrl = new AbortController();
    st.abortCtrl = ctrl;
    const armIdleTimeout = () => {
      this._clearFetchTimer(st);
      if (!st.closed) {
        st.fetchTimer = setTimeout(() => ctrl.abort(), UPSTREAM_FETCH_TIMEOUT_MS);
      }
    };
    armIdleTimeout();

    let res;
    try {
      res = await this.fetchImpl(targetUrl.href, {
        method,
        mode: "cors",
        credentials: "omit",
        redirect: "error",
        signal: ctrl.signal,
      });
    } catch {
      this._clearFetchTimer(st);
      if (!st.closed) {
        await this._sendErrorAndClose(st, 502, "Bad Gateway", "Upstream kl mirror fetch failed");
      }
      return;
    }
    armIdleTimeout();

    if (st.closed) {
      this._clearFetchTimer(st);
      try {
        await res.body?.cancel();
      } catch {
        // Ignore cancel errors.
      }
      return;
    }

    const { bytes: headBytes, chunked } = buildUpstreamResponseHead(
      res.status,
      method,
      res.headers?.get("content-type"),
      res.headers?.get("content-length"),
    );
    if (!(await this._writeToGuest(st, headBytes))) {
      this._clearFetchTimer(st);
      try {
        await res.body?.cancel();
      } catch {
        // Ignore cancel errors.
      }
      return;
    }

    if (!chunked) {
      this._clearFetchTimer(st);
      if (!st.closed) {
        this._abortStream(st.id, WISP_CLOSE_VOLUNTARY, true);
      }
      return;
    }

    let totalSent = 0;
    try {
      if (res.body && typeof res.body.getReader === "function") {
        const reader = res.body.getReader();
        while (!st.closed) {
          armIdleTimeout();
          const { done, value } = await reader.read();
          if (done) break;
          if (!value || value.byteLength === 0) continue;
          totalSent += value.byteLength;
          if (totalSent > MAX_MIRROR_RESPONSE_BYTES) {
            try {
              await reader.cancel();
            } catch {
              // Ignore cancel errors.
            }
            this._abortStream(st.id, WISP_CLOSE_NETWORK_ERROR, true);
            return;
          }
          armIdleTimeout();
          const framed = encodeHttpChunk(value);
          if (!(await this._writeToGuest(st, framed))) {
            try {
              await reader.cancel();
            } catch {
              // Ignore cancel errors.
            }
            return;
          }
        }
      } else {
        const buf = new Uint8Array(await res.arrayBuffer());
        if (buf.byteLength > MAX_MIRROR_RESPONSE_BYTES) {
          this._abortStream(st.id, WISP_CLOSE_NETWORK_ERROR, true);
          return;
        }
        if (buf.byteLength > 0) {
          armIdleTimeout();
          if (!(await this._writeToGuest(st, encodeHttpChunk(buf)))) {
            return;
          }
        }
      }

      this._clearFetchTimer(st);
      if (!st.closed) {
        if (await this._writeToGuest(st, HTTP_CHUNK_EOF)) {
          this._abortStream(st.id, WISP_CLOSE_VOLUNTARY, true);
        }
      }
    } catch {
      this._clearFetchTimer(st);
      if (!st.closed) {
        // Omit HTTP_CHUNK_EOF on error so guest HTTP client detects truncation immediately.
        this._abortStream(st.id, WISP_CLOSE_NETWORK_ERROR, true);
      }
    }
  }
}
