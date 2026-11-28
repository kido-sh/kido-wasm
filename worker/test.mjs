#!/usr/bin/env node
import assert from "node:assert/strict";
import crypto from "node:crypto";
import http from "node:http";
import net from "node:net";

import {
  INITIAL_BUFFER_SIZE,
  MAX_CONCURRENT_STREAMS,
  WISP_CLOSE_BLOCKED,
  WISP_CLOSE_INVALID_INFO,
  WISP_CLOSE_UNREACHABLE,
  WISP_CLOSE_VOLUNTARY,
  WISP_PKT_CLOSE,
  WISP_PKT_CONNECT,
  WISP_PKT_CONTINUE,
  WISP_PKT_DATA,
  WISP_STREAM_TCP,
  WISP_STREAM_UDP,
  decodeWispPacket,
  encodeClose,
  encodeContinue,
  encodeData,
  isOriginAllowed,
  parseAllowedOrigins,
  parseAllowedPorts,
  validateConnectTarget,
} from "./src/policy.js";
import { createLocalWispServer } from "./local-wisp-server.mjs";

function encodeConnect(streamId, streamType, port, host) {
  const hostBytes = new TextEncoder().encode(host);
  const out = new Uint8Array(8 + hostBytes.byteLength);
  const view = new DataView(out.buffer);
  out[0] = WISP_PKT_CONNECT;
  view.setUint32(1, streamId >>> 0, true);
  out[5] = streamType;
  view.setUint16(6, port, true);
  out.set(hostBytes, 8);
  return out;
}

function encodeClientWsBinary(payload) {
  const data = Buffer.from(payload);
  const mask = crypto.randomBytes(4);
  let hdr;
  if (data.length < 126) {
    hdr = Buffer.from([0x82, 0x80 | data.length]);
  } else {
    hdr = Buffer.alloc(4);
    hdr[0] = 0x82;
    hdr[1] = 0x80 | 126;
    hdr.writeUInt16BE(data.length, 2);
  }
  const masked = Buffer.allocUnsafe(data.length);
  for (let i = 0; i < data.length; i++) {
    masked[i] = data[i] ^ mask[i & 3];
  }
  return Buffer.concat([hdr, mask, masked]);
}

function connectTestWs(port, origin) {
  return new Promise((resolve, reject) => {
    const key = crypto.randomBytes(16).toString("base64");
    const sock = net.createConnection({ host: "127.0.0.1", port });
    let headerBuf = Buffer.alloc(0);
    let upgraded = false;
    let rxBuf = Buffer.alloc(0);
    const frames = [];
    const waiters = [];

    const drainFrames = () => {
      while (rxBuf.length >= 2) {
        const opcode = rxBuf[0] & 0x0f;
        let len = rxBuf[1] & 0x7f;
        let off = 2;
        if (len === 126) {
          if (rxBuf.length < 4) return;
          len = rxBuf.readUInt16BE(2);
          off = 4;
        } else if (len === 127) {
          if (rxBuf.length < 10) return;
          len = Number(rxBuf.readBigUInt64BE(2));
          off = 10;
        }
        if (rxBuf.length < off + len) return;
        const payload = Uint8Array.from(rxBuf.subarray(off, off + len));
        rxBuf = rxBuf.subarray(off + len);
        if (opcode === 0x02) {
          if (waiters.length > 0) {
            waiters.shift()(payload);
          } else {
            frames.push(payload);
          }
        }
      }
    };

    sock.on("connect", () => {
      const originLine = origin ? `Origin: ${origin}\r\n` : "";
      sock.write(
        "GET / HTTP/1.1\r\n" +
          `Host: 127.0.0.1:${port}\r\n` +
          "Upgrade: websocket\r\n" +
          "Connection: Upgrade\r\n" +
          originLine +
          `Sec-WebSocket-Key: ${key}\r\n` +
          "Sec-WebSocket-Version: 13\r\n\r\n",
      );
    });

    sock.on("data", (chunk) => {
      if (!upgraded) {
        headerBuf = Buffer.concat([headerBuf, chunk]);
        const idx = headerBuf.indexOf("\r\n\r\n");
        if (idx === -1) return;
        const headText = headerBuf.subarray(0, idx).toString("utf8");
        const statusLine = headText.split("\r\n")[0];
        if (!statusLine.includes("101")) {
          sock.destroy();
          resolve({ statusLine, upgraded: false });
          return;
        }
        upgraded = true;
        rxBuf = headerBuf.subarray(idx + 4);
        drainFrames();
        resolve({
          upgraded: true,
          send: (bytes) => sock.write(encodeClientWsBinary(bytes)),
          nextFrame: (timeoutMs = 3000) =>
            new Promise((res, rej) => {
              if (frames.length > 0) {
                res(frames.shift());
                return;
              }
              const t = setTimeout(() => rej(new Error("timeout waiting for WS frame")), timeoutMs);
              waiters.push((f) => {
                clearTimeout(t);
                res(f);
              });
            }),
          close: () => sock.destroy(),
        });
      } else {
        rxBuf = Buffer.concat([rxBuf, chunk]);
        drainFrames();
      }
    });

    sock.on("error", reject);
  });
}

// 1. Unit tests for SSRF blocklist, Origin allowlist, and port allowlist.
const origins = parseAllowedOrigins("https://play.kido.sh, http://localhost:4173");
assert.equal(isOriginAllowed("https://play.kido.sh", origins), true);
assert.equal(isOriginAllowed("http://localhost:4173", origins), true);
assert.equal(isOriginAllowed("https://evil.example", origins), false);
assert.equal(isOriginAllowed("https://play.kido.sh.evil.com", origins), false);
assert.equal(isOriginAllowed("https://user@play.kido.sh/path", origins), false);
assert.equal(isOriginAllowed(null, origins), false);
assert.equal(parseAllowedOrigins("").size, 0);
assert.equal(parseAllowedPorts("").size, 0);

const defaultPorts = parseAllowedPorts(undefined);
assert.equal(validateConnectTarget("example.com", 443, { allowedPorts: defaultPorts }).ok, true);
assert.equal(validateConnectTarget("1.1.1.1", 80, { allowedPorts: defaultPorts }).ok, true);
assert.equal(validateConnectTarget("example.com", 22, { allowedPorts: defaultPorts }).ok, false);
assert.equal(validateConnectTarget("example.com", 8080, { allowedPorts: defaultPorts }).ok, false);

const ports = parseAllowedPorts("80,443,22");
assert.equal(validateConnectTarget("example.com", 443, { allowedPorts: ports }).ok, true);
assert.equal(validateConnectTarget("1.1.1.1", 80, { allowedPorts: ports }).ok, true);
assert.equal(validateConnectTarget("example.com", 8080, { allowedPorts: ports }).ok, false);
assert.equal(validateConnectTarget("example.com", 25, { allowedPorts: ports }).ok, false);

const ssrfBlockedHosts = [
  "127.0.0.1",
  "127.1",
  "127.0.1",
  "0177.0.0.1",
  "0x7f.0.0.1",
  "0x7f000001",
  "2130706433",
  "017700000001",
  "10.0.0.1",
  "10.1",
  "172.16.0.1",
  "172.31.255.254",
  "192.168.1.1",
  "169.254.169.254",
  "100.64.0.1",
  "0.0.0.0",
  "198.18.0.1",
  "224.0.0.1",
  "255.255.255.255",
  "::1",
  "[::1]",
  "::",
  "fc00::1",
  "fd12:3456::1",
  "fe80::1",
  "::ffff:127.0.0.1",
  "[::ffff:169.254.169.254]",
  "::ffff:7f00:1",
  "64:ff9b::127.0.0.1",
  "localhost",
  "localhost.",
  "sub.localhost",
  "router.local",
  "metadata.google.internal",
  "metadata.goog",
  "sub.metadata.goog",
  "service.internal",
  "intranet",
  "127.0.0.1.nip.io",
  "169-254-169-254.sslip.io",
  "127-0-0-1.traefik.me",
  "example.com.",
];
for (const h of ssrfBlockedHosts) {
  const res = validateConnectTarget(h, 80, { allowedPorts: ports });
  if (h === "example.com.") {
    assert.equal(res.ok, true, "single trailing dot on public domain should normalize");
    assert.equal(res.host, "example.com");
  } else {
    assert.equal(res.ok, false, `SSRF host MUST be blocked: ${h}`);
  }
}

// 2. End-to-end test against local-wisp-server.mjs + local HTTP server.
const httpSrv = http.createServer((req, res) => {
  res.writeHead(200, { "content-type": "text/plain", connection: "close" });
  res.end(`KIDO-WISP-OK:${req.url}\n`);
});
await new Promise((r) => httpSrv.listen(0, "127.0.0.1", r));
const httpPort = httpSrv.address().port;

// 2a. Strict default mode rejects disallowed Origin and loopback SSRF.
const strictSrv = createLocalWispServer({
  allowedOriginsRaw: "https://play.kido.sh",
  allowedPortsRaw: "80,443,22",
});
await new Promise((r) => strictSrv.listen(0, "127.0.0.1", r));
const strictPort = strictSrv.address().port;

const badOrigin = await connectTestWs(strictPort, "https://evil.example");
assert.equal(badOrigin.upgraded, false);
assert.match(badOrigin.statusLine, /403/);

const goodOrigin = await connectTestWs(strictPort, "https://play.kido.sh");
assert.equal(goodOrigin.upgraded, true);
const initPkt = decodeWispPacket(await goodOrigin.nextFrame());
assert.equal(initPkt.ok, true);
assert.equal(initPkt.type, WISP_PKT_CONTINUE);
assert.equal(initPkt.streamId, 0);
assert.equal(initPkt.bufferRemaining, INITIAL_BUFFER_SIZE);

// Loopback SSRF rejected with WISP_CLOSE_BLOCKED (0x48).
goodOrigin.send(encodeConnect(1, WISP_STREAM_TCP, 80, "127.0.0.1"));
const blockedPkt = decodeWispPacket(await goodOrigin.nextFrame());
assert.equal(blockedPkt.type, WISP_PKT_CLOSE);
assert.equal(blockedPkt.streamId, 1);
assert.equal(blockedPkt.reason, WISP_CLOSE_BLOCKED);

// UDP CONNECT rejected with WISP_CLOSE_INVALID_INFO (0x41).
goodOrigin.send(encodeConnect(2, WISP_STREAM_UDP, 53, "1.1.1.1"));
const udpPkt = decodeWispPacket(await goodOrigin.nextFrame());
assert.equal(udpPkt.type, WISP_PKT_CLOSE);
assert.equal(udpPkt.reason, WISP_CLOSE_INVALID_INFO);
goodOrigin.close();

// 2b. Test mode (--allow-loopback-test) proxies HTTP over Wisp and enforces 6-socket cap (0x42).
const holdSrv = net.createServer(() => {});
await new Promise((r) => holdSrv.listen(0, "127.0.0.1", r));
const holdPort = holdSrv.address().port;

const testSrv = createLocalWispServer({
  allowLoopbackTest: true,
  allowAllPorts: true,
  allowAnyOrigin: true,
  hostMap: new Map([["localtest.kido.test", "127.0.0.1"]]),
});
await new Promise((r) => testSrv.listen(0, "127.0.0.1", r));
const testPort = testSrv.address().port;

const client = await connectTestWs(testPort, null);
assert.equal(client.upgraded, true);
const handshake = decodeWispPacket(await client.nextFrame());
assert.equal(handshake.type, WISP_PKT_CONTINUE);

// Proxy HTTP GET via mapped synthetic hostname -> 127.0.0.1:httpPort.
client.send(encodeConnect(10, WISP_STREAM_TCP, httpPort, "localtest.kido.test"));
client.send(
  encodeData(10, new TextEncoder().encode("GET /hello HTTP/1.0\r\nHost: localtest.kido.test\r\n\r\n")),
);

let body = "";
while (true) {
  const pkt = decodeWispPacket(await client.nextFrame());
  if (pkt.type === WISP_PKT_DATA && pkt.streamId === 10) {
    body += new TextDecoder().decode(pkt.payload);
  } else if (pkt.type === WISP_PKT_CLOSE && pkt.streamId === 10) {
    assert.equal(pkt.reason, WISP_CLOSE_VOLUNTARY);
    break;
  }
}
assert.match(body, /KIDO-WISP-OK:\/hello/);

// Enforce hard cap of 6 concurrent outbound TCP sockets -> 7th gets CLOSE 0x42.
for (let i = 1; i <= MAX_CONCURRENT_STREAMS; i++) {
  client.send(encodeConnect(100 + i, WISP_STREAM_TCP, holdPort, "127.0.0.1"));
}
client.send(encodeConnect(107, WISP_STREAM_TCP, holdPort, "127.0.0.1"));
const capPkt = decodeWispPacket(await client.nextFrame());
assert.equal(capPkt.type, WISP_PKT_CLOSE);
assert.equal(capPkt.streamId, 107);
assert.equal(capPkt.reason, WISP_CLOSE_UNREACHABLE);

client.close();
await new Promise((r) => testSrv.closeAll(r));
await new Promise((r) => strictSrv.closeAll(r));
await new Promise((r) => holdSrv.close(r));
await new Promise((r) => httpSrv.close(r));
console.log("worker/test.mjs: all SSRF, Origin, port, framing, cap, and HTTP Wisp proxy tests PASSED");
