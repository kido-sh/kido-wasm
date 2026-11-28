/* Shared Wisp v1 framing and SSRF/abuse policy for Cloudflare Workers and local relay. */

export const WISP_HEADER_LEN = 5;

export const WISP_PKT_CONNECT = 0x01;
export const WISP_PKT_DATA = 0x02;
export const WISP_PKT_CONTINUE = 0x03;
export const WISP_PKT_CLOSE = 0x04;

export const WISP_STREAM_TCP = 0x01;
export const WISP_STREAM_UDP = 0x02;

export const WISP_CLOSE_UNKNOWN = 0x01;
export const WISP_CLOSE_VOLUNTARY = 0x02;
export const WISP_CLOSE_NETWORK_ERROR = 0x03;
export const WISP_CLOSE_INVALID_INFO = 0x41;
export const WISP_CLOSE_UNREACHABLE = 0x42;
export const WISP_CLOSE_TIMEOUT = 0x43;
export const WISP_CLOSE_REFUSED = 0x44;
export const WISP_CLOSE_DATA_TIMEOUT = 0x47;
export const WISP_CLOSE_BLOCKED = 0x48;
export const WISP_CLOSE_THROTTLED = 0x49;

export const MAX_CONCURRENT_STREAMS = 6;
export const INITIAL_BUFFER_SIZE = 32;
export const MAX_WISP_FRAME_BYTES = 65_536;
export const MAX_DATA_PACKET_BYTES = MAX_WISP_FRAME_BYTES - WISP_HEADER_LEN;
export const MAX_STREAM_QUEUE_BYTES = 262_144;
export const MAX_HOST_LEN = 253;
export const CONNECT_TIMEOUT_MS = 10_000;
export const STREAM_IDLE_TIMEOUT_MS = 60_000;

export const DEFAULT_ALLOWED_ORIGINS = "https://play.kido.sh";
export const DEFAULT_ALLOWED_PORTS = "80,443,22";

const textDecoder = new TextDecoder("utf-8", { fatal: true });

const BLOCKED_EXACT_HOSTS = new Set([
  "localhost",
  "localhost.localdomain",
  "metadata.google.internal",
  "metadata.goog",
  "instance-data",
]);

const BLOCKED_HOST_SUFFIXES = [
  ".localhost",
  ".local",
  ".localdomain",
  ".internal",
  ".metadata.goog",
  ".home.arpa",
  ".arpa",
  ".lan",
  ".home",
  ".corp",
  ".intranet",
  ".private",
  ".nip.io",
  ".sslip.io",
  ".xip.io",
  ".localtest.me",
  ".lvh.me",
  ".traefik.me",
  ".vcap.me",
  ".localh.st",
];

const DNS_LABEL_RE = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/;
const NUMERIC_OR_HEX_LABEL_RE = /^(?:[0-9]+|0x[0-9a-f]+)$/i;
const CANONICAL_DEC_OCTET_RE = /^(?:0|[1-9][0-9]{0,2})$/;

export function encodeContinue(streamId, bufferRemaining) {
  const buf = new Uint8Array(9);
  const view = new DataView(buf.buffer);
  buf[0] = WISP_PKT_CONTINUE;
  view.setUint32(1, streamId >>> 0, true);
  view.setUint32(5, bufferRemaining >>> 0, true);
  return buf;
}

export function encodeData(streamId, payload) {
  const bytes = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
  const buf = new Uint8Array(WISP_HEADER_LEN + bytes.byteLength);
  const view = new DataView(buf.buffer);
  buf[0] = WISP_PKT_DATA;
  view.setUint32(1, streamId >>> 0, true);
  buf.set(bytes, WISP_HEADER_LEN);
  return buf;
}

export function encodeClose(streamId, reason) {
  const buf = new Uint8Array(6);
  const view = new DataView(buf.buffer);
  buf[0] = WISP_PKT_CLOSE;
  view.setUint32(1, streamId >>> 0, true);
  buf[5] = reason & 0xff;
  return buf;
}

export function decodeWispPacket(raw) {
  const bytes = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
  if (bytes.byteLength < WISP_HEADER_LEN) {
    return { ok: false, error: "frame too short" };
  }
  if (bytes.byteLength > MAX_WISP_FRAME_BYTES) {
    return { ok: false, error: "frame too large" };
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const type = bytes[0];
  const streamId = view.getUint32(1, true);
  const payload = bytes.subarray(WISP_HEADER_LEN);

  switch (type) {
    case WISP_PKT_CONNECT: {
      if (streamId === 0) {
        return { ok: false, error: "connect stream_id 0" };
      }
      if (payload.byteLength < 4 || payload.byteLength - 3 > MAX_HOST_LEN) {
        return { ok: false, streamId, error: "invalid connect payload length" };
      }
      const streamType = payload[0];
      const port = view.getUint16(WISP_HEADER_LEN + 1, true);
      let host;
      try {
        host = textDecoder.decode(payload.subarray(3));
      } catch {
        return { ok: false, streamId, error: "invalid UTF-8 host" };
      }
      return { ok: true, type, streamId, streamType, port, host };
    }
    case WISP_PKT_DATA: {
      if (streamId === 0) {
        return { ok: false, error: "data stream_id 0" };
      }
      return { ok: true, type, streamId, payload };
    }
    case WISP_PKT_CONTINUE: {
      if (payload.byteLength !== 4) {
        return { ok: false, streamId, error: "invalid continue payload length" };
      }
      const bufferRemaining = view.getUint32(WISP_HEADER_LEN, true);
      return { ok: true, type, streamId, bufferRemaining };
    }
    case WISP_PKT_CLOSE: {
      if (streamId === 0 || payload.byteLength !== 1) {
        return { ok: false, streamId, error: "invalid close frame" };
      }
      return { ok: true, type, streamId, reason: payload[0] };
    }
    default:
      return { ok: false, streamId, error: `unknown packet type ${type}` };
  }
}

export function parseAllowedOrigins(raw) {
  // Explicitly empty string fails closed; only undefined/null uses the default.
  const text = raw === undefined || raw === null ? DEFAULT_ALLOWED_ORIGINS : String(raw);
  const origins = new Set();
  for (const part of text.split(",")) {
    const trimmed = part.trim();
    if (!trimmed || trimmed === "*") continue;
    try {
      const parsed = new URL(trimmed);
      if (
        (parsed.protocol === "http:" || parsed.protocol === "https:") &&
        parsed.origin === trimmed
      ) {
        origins.add(parsed.origin);
      }
    } catch {
      // Ignore malformed origin entries.
    }
  }
  return origins;
}

export function isOriginAllowed(originHeader, allowedOrigins) {
  if (typeof originHeader !== "string" || originHeader.length === 0) {
    return false;
  }
  try {
    const parsed = new URL(originHeader);
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      return false;
    }
    // Reject Origin headers carrying paths, queries, fragments, or userinfo.
    if (parsed.origin !== originHeader) {
      return false;
    }
    return allowedOrigins.has(parsed.origin);
  } catch {
    return false;
  }
}

export function constantTimeEqual(a, b) {
  if (typeof a !== "string" || typeof b !== "string") return false;
  const enc = new TextEncoder();
  const ba = enc.encode(a);
  const bb = enc.encode(b);
  if (ba.byteLength !== bb.byteLength || ba.byteLength === 0) return false;
  let diff = 0;
  for (let i = 0; i < ba.byteLength; i++) {
    diff |= ba[i] ^ bb[i];
  }
  return diff === 0;
}

export function parseAllowedPorts(raw) {
  // Explicitly empty string fails closed; only undefined/null uses the default.
  const text = raw === undefined || raw === null ? DEFAULT_ALLOWED_PORTS : String(raw);
  const ports = new Set();
  for (const part of text.split(",")) {
    const trimmed = part.trim();
    if (!/^[0-9]+$/.test(trimmed)) continue;
    const n = Number(trimmed);
    if (Number.isInteger(n) && n >= 1 && n <= 65535) {
      ports.add(n);
    }
  }
  return ports;
}

export function parseCanonicalIpv4(host) {
  const parts = host.split(".");
  if (parts.length !== 4) return null;
  const octets = [0, 0, 0, 0];
  for (let i = 0; i < 4; i++) {
    if (!CANONICAL_DEC_OCTET_RE.test(parts[i])) {
      return null;
    }
    const v = Number(parts[i]);
    if (v < 0 || v > 255) return null;
    octets[i] = v;
  }
  return octets;
}

export function isBlockedIpv4Octets(a, b, c, d, allowLoopback = false) {
  if (a === 0) return true; // 0.0.0.0/8
  if (a === 10) return true; // 10.0.0.0/8 RFC 1918
  if (a === 100 && b >= 64 && b <= 127) return true; // 100.64.0.0/10 CGNAT
  if (a === 127) return !allowLoopback; // 127.0.0.0/8 loopback
  if (a === 169 && b === 254) return true; // 169.254.0.0/16 link-local & cloud metadata
  if (a === 172 && b >= 16 && b <= 31) return true; // 172.16.0.0/12 RFC 1918
  if (a === 192 && b === 0 && c === 0) return true; // 192.0.0.0/24 IETF protocol
  if (a === 192 && b === 0 && c === 2) return true; // 192.0.2.0/24 TEST-NET-1
  if (a === 192 && b === 88 && c === 99) return true; // 192.88.99.0/24 6to4 relay
  if (a === 192 && b === 168) return true; // 192.168.0.0/16 RFC 1918
  if (a === 198 && (b === 18 || b === 19)) return true; // 198.18.0.0/15 benchmark/synthetic DNS
  if (a === 198 && b === 51 && c === 100) return true; // 198.51.100.0/24 TEST-NET-2
  if (a === 203 && b === 0 && c === 113) return true; // 203.0.113.0/24 TEST-NET-3
  if (a >= 224) return true; // 224.0.0.0/4 multicast & 240.0.0.0/4 reserved & broadcast
  void d;
  return false;
}

export function parseIpv6Hextets(raw) {
  if (typeof raw !== "string" || raw.length < 2 || raw.length > 47) {
    return null;
  }
  if (raw.includes("%")) {
    return null;
  }
  let text = raw.toLowerCase();
  if (text.startsWith("[") || text.endsWith("]")) {
    if (!text.startsWith("[") || !text.endsWith("]")) return null;
    text = text.slice(1, -1);
  }
  if (text.length < 2 || text.length > 45) {
    return null;
  }
  if (!/^[0-9a-f:.]+$/.test(text)) {
    return null;
  }

  let embeddedIpv4 = null;
  const lastColon = text.lastIndexOf(":");
  if (lastColon === -1) return null;
  const tail = text.slice(lastColon + 1);
  if (tail.includes(".")) {
    embeddedIpv4 = parseCanonicalIpv4(tail);
    if (!embeddedIpv4) return null;
    const prefix = text.slice(0, lastColon);
    const hi = ((embeddedIpv4[0] << 8) | embeddedIpv4[1]).toString(16);
    const lo = ((embeddedIpv4[2] << 8) | embeddedIpv4[3]).toString(16);
    text = `${prefix}:${hi}:${lo}`;
  }

  const dblParts = text.split("::");
  if (dblParts.length > 2) return null;

  const parseGroups = (segment) => {
    if (segment === "") return [];
    const items = segment.split(":");
    const out = [];
    for (const item of items) {
      if (!/^[0-9a-f]{1,4}$/.test(item)) return null;
      out.push(Number.parseInt(item, 16));
    }
    return out;
  };

  if (dblParts.length === 1) {
    const groups = parseGroups(dblParts[0]);
    if (!groups || groups.length !== 8) return null;
    return groups;
  }

  const left = parseGroups(dblParts[0]);
  const right = parseGroups(dblParts[1]);
  if (!left || !right) return null;
  const missing = 8 - (left.length + right.length);
  if (missing < 1) return null;
  return [...left, ...new Array(missing).fill(0), ...right];
}

export function isBlockedIpv6Hextets(h, allowLoopback = false) {
  if (!Array.isArray(h) || h.length !== 8) return true;
  const isZeroPrefix6 = h[0] === 0 && h[1] === 0 && h[2] === 0 && h[3] === 0 && h[4] === 0 && h[5] === 0;
  // :: unspecified
  if (isZeroPrefix6 && h[6] === 0 && h[7] === 0) return true;
  // ::1 loopback
  if (isZeroPrefix6 && h[6] === 0 && h[7] === 1) return !allowLoopback;
  // IPv4-mapped ::ffff:0:0/96, IPv4-translated ::ffff:0:0:0/96, IPv4-compatible ::/96
  if (h[0] === 0 && h[1] === 0 && h[2] === 0 && h[3] === 0 && h[4] === 0 && h[5] === 0xffff) {
    return true;
  }
  if (h[0] === 0 && h[1] === 0 && h[2] === 0 && h[3] === 0 && h[4] === 0xffff && h[5] === 0) {
    return true;
  }
  if (isZeroPrefix6) return true;
  // NAT64 well-known 64:ff9b::/96 and local-use 64:ff9b:1::/48
  if (h[0] === 0x0064 && h[1] === 0xff9b) return true;
  // ULA fc00::/7
  if ((h[0] & 0xfe00) === 0xfc00) return true;
  // Link-local fe80::/10 and site-local fec0::/10
  if ((h[0] & 0xffc0) === 0xfe80 || (h[0] & 0xffc0) === 0xfec0) return true;
  // Multicast ff00::/8
  if ((h[0] & 0xff00) === 0xff00) return true;
  // Only allow global unicast 2000::/3, excluding IANA special-use sub-blocks
  if ((h[0] & 0xe000) !== 0x2000) return true;
  if (h[0] === 0x2001 && h[1] === 0x0000) return true; // Teredo
  if (h[0] === 0x2001 && h[1] === 0x0002 && h[2] === 0x0000) return true; // BMWG
  if (h[0] === 0x2001 && h[1] === 0x0003) return true; // AMT
  if (h[0] === 0x2001 && (h[1] & 0xffe0) === 0x0000) return true; // IETF protocol assignments 2001::/23
  if (h[0] === 0x2001 && (h[1] & 0xfff0) === 0x0010) return true; // ORCHID
  if (h[0] === 0x2001 && (h[1] & 0xfff0) === 0x0020) return true; // ORCHIDv2
  if (h[0] === 0x2001 && h[1] === 0x0db8) return true; // Documentation
  if (h[0] === 0x2002) return true; // 6to4
  if (h[0] === 0x3fff && (h[1] & 0xf000) === 0x0000) return true; // Documentation
  return false;
}

export function validateResolvedIp(ipString, allowLoopback = false) {
  const v4 = parseCanonicalIpv4(ipString);
  if (v4) {
    return !isBlockedIpv4Octets(v4[0], v4[1], v4[2], v4[3], allowLoopback);
  }
  const v6 = parseIpv6Hextets(ipString);
  if (v6) {
    return !isBlockedIpv6Hextets(v6, allowLoopback);
  }
  return false;
}

/**
 * Validate outbound TCP target (hostname or IP literal + port) against SSRF and abuse policy.
 */
export function validateConnectTarget(rawHost, port, options = {}) {
  const {
    allowedPorts = parseAllowedPorts(DEFAULT_ALLOWED_PORTS),
    allowAllPorts = false,
    allowLoopback = false,
  } = options;

  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    return { ok: false, reason: WISP_CLOSE_INVALID_INFO, detail: "invalid port" };
  }
  if (!allowAllPorts && !allowedPorts.has(port)) {
    return { ok: false, reason: WISP_CLOSE_BLOCKED, detail: "port not allowed" };
  }
  if (typeof rawHost !== "string" || rawHost.length === 0 || rawHost.length > MAX_HOST_LEN) {
    return { ok: false, reason: WISP_CLOSE_INVALID_INFO, detail: "invalid host length" };
  }
  // Reject control characters, whitespace, non-ASCII, and URL delimiters.
  if (!/^[\x21-\x7e]+$/.test(rawHost) || /[\/\\?#@%]/.test(rawHost)) {
    return { ok: false, reason: WISP_CLOSE_INVALID_INFO, detail: "invalid host characters" };
  }

  // IPv6 literal (with or without brackets).
  if (rawHost.includes(":") || rawHost.startsWith("[") || rawHost.endsWith("]")) {
    const hextets = parseIpv6Hextets(rawHost);
    if (!hextets) {
      return { ok: false, reason: WISP_CLOSE_INVALID_INFO, detail: "malformed IPv6 literal" };
    }
    if (isBlockedIpv6Hextets(hextets, allowLoopback)) {
      return { ok: false, reason: WISP_CLOSE_BLOCKED, detail: "blocked IPv6 address" };
    }
    const clean = rawHost.startsWith("[") ? rawHost.slice(1, -1).toLowerCase() : rawHost.toLowerCase();
    return { ok: true, host: clean, port, isIp: true, family: 6 };
  }

  // Allow at most a single trailing dot on DNS hostnames; reject leading/consecutive dots.
  if (rawHost.startsWith(".") || rawHost.includes("..")) {
    return { ok: false, reason: WISP_CLOSE_INVALID_INFO, detail: "malformed dots in host" };
  }
  const normalized = (rawHost.endsWith(".") ? rawHost.slice(0, -1) : rawHost).toLowerCase();
  if (normalized.length === 0) {
    return { ok: false, reason: WISP_CLOSE_INVALID_INFO, detail: "empty host" };
  }

  const labels = normalized.split(".");

  // Catch decimal/hex/octal/shorthand IPv4 encodings (e.g. 2130706433, 0x7f000001, 0177.0.0.1, 127.1).
  const allNumericLike = labels.every((l) => NUMERIC_OR_HEX_LABEL_RE.test(l));
  if (allNumericLike) {
    const v4 = parseCanonicalIpv4(normalized);
    if (!v4) {
      return { ok: false, reason: WISP_CLOSE_BLOCKED, detail: "non-canonical numeric IP rejected" };
    }
    if (isBlockedIpv4Octets(v4[0], v4[1], v4[2], v4[3], allowLoopback)) {
      return { ok: false, reason: WISP_CLOSE_BLOCKED, detail: "blocked IPv4 range" };
    }
    return { ok: true, host: normalized, port, isIp: true, family: 4 };
  }

  // Reject single-label hostnames (e.g. localhost, metadata, internal services) and numeric TLDs.
  if (labels.length < 2) {
    return { ok: false, reason: WISP_CLOSE_BLOCKED, detail: "single-label host blocked" };
  }
  if (NUMERIC_OR_HEX_LABEL_RE.test(labels[labels.length - 1])) {
    return { ok: false, reason: WISP_CLOSE_BLOCKED, detail: "numeric TLD blocked" };
  }

  for (const label of labels) {
    if (!DNS_LABEL_RE.test(label)) {
      return { ok: false, reason: WISP_CLOSE_INVALID_INFO, detail: "invalid DNS label" };
    }
  }

  if (BLOCKED_EXACT_HOSTS.has(normalized)) {
    return { ok: false, reason: WISP_CLOSE_BLOCKED, detail: "blocked hostname" };
  }
  for (const suffix of BLOCKED_HOST_SUFFIXES) {
    if (normalized.endsWith(suffix)) {
      return { ok: false, reason: WISP_CLOSE_BLOCKED, detail: "blocked hostname suffix" };
    }
  }

  return { ok: true, host: normalized, port, isIp: false, family: 0 };
}
