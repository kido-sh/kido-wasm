#!/usr/bin/env node
import assert from "node:assert/strict";

import {
  INITIAL_WISP_CREDITS,
  LOCAL_KL_MIRROR_HOST,
  LOCAL_KL_MIRROR_PORT,
  LocalKlMirrorHandler,
  PRIMARY_KL_HOST,
  WISP_CLOSE_INVALID_INFO,
  WISP_CLOSE_NETWORK_ERROR,
  WISP_CLOSE_UNREACHABLE,
  WISP_CLOSE_VOLUNTARY,
  WISP_PKT_CLOSE,
  WISP_PKT_CONNECT,
  WISP_PKT_CONTINUE,
  WISP_PKT_DATA,
  WISP_STREAM_TCP,
  assertTrustedKlMirrorBaseUrl,
  decodeWispFrame,
  encodeWispClose,
  encodeWispContinue,
  encodeWispData,
  isLocalKlMirrorConnect,
  isPrimaryKlFastFailConnect,
  parseMirrorHttpRequest,
  validateKlRepoPath,
} from "../src/kl-mirror.js";

const enc = new TextEncoder();
const dec = new TextDecoder();

function encodeConnect(streamId, streamType, port, host) {
  const hostBytes = enc.encode(host);
  const out = new Uint8Array(8 + hostBytes.byteLength);
  const view = new DataView(out.buffer);
  out[0] = WISP_PKT_CONNECT;
  view.setUint32(1, streamId >>> 0, true);
  out[5] = streamType;
  view.setUint16(6, port, true);
  out.set(hostBytes, 8);
  return out;
}

// 1. Wisp codec and endpoint matching.
const mirrorConn = decodeWispFrame(encodeConnect(5, WISP_STREAM_TCP, LOCAL_KL_MIRROR_PORT, LOCAL_KL_MIRROR_HOST));
assert.equal(isLocalKlMirrorConnect(mirrorConn), true);
assert.equal(isPrimaryKlFastFailConnect(mirrorConn), false);

const primaryConn = decodeWispFrame(encodeConnect(6, WISP_STREAM_TCP, 443, PRIMARY_KL_HOST));
assert.equal(isLocalKlMirrorConnect(primaryConn), false);
assert.equal(isPrimaryKlFastFailConnect(primaryConn), true);

const otherConn = decodeWispFrame(encodeConnect(7, WISP_STREAM_TCP, 80, "example.com"));
assert.equal(isLocalKlMirrorConnect(otherConn), false);
assert.equal(isPrimaryKlFastFailConnect(otherConn), false);

// 2. Trusted mirror origin policy.
assert.equal(
  assertTrustedKlMirrorBaseUrl("https://kl.kido.sh", {
    href: "https://play.kido.sh/",
    origin: "https://play.kido.sh",
    hostname: "play.kido.sh",
  }).href,
  "https://kl.kido.sh/",
);
assert.throws(() =>
  assertTrustedKlMirrorBaseUrl("https://evil.example/", {
    href: "https://play.kido.sh/",
    origin: "https://play.kido.sh",
    hostname: "play.kido.sh",
  }),
);
assert.throws(() =>
  assertTrustedKlMirrorBaseUrl("http://kl.kido.sh/", {
    href: "https://play.kido.sh/",
    origin: "https://play.kido.sh",
    hostname: "play.kido.sh",
  }),
);
assert.equal(
  assertTrustedKlMirrorBaseUrl("/_kl_proxy/", {
    href: "http://127.0.0.1:8080/",
    origin: "http://127.0.0.1:8080",
    hostname: "127.0.0.1",
  }).href,
  "http://127.0.0.1:8080/_kl_proxy/",
);

// 3. Path validation against traversal, query/fragment injection, percent encoding, and non-v1 paths.
assert.equal(
  validateKlRepoPath("/v1/26/5/0/25F74/latest/timestamp.json"),
  "/v1/26/5/0/25F74/latest/timestamp.json",
);
assert.equal(
  validateKlRepoPath("/v1/blobs/sha256/0123456789abcdef"),
  "/v1/blobs/sha256/0123456789abcdef",
);
for (const badPath of [
  "/",
  "/v1/",
  "/v2/26/5/0/25F74/latest/timestamp.json",
  "/v1/../etc/passwd",
  "/v1/26/../../secret",
  "/v1/./timestamp.json",
  "/v1//timestamp.json",
  "/v1/%2e%2e/secret",
  "/v1/timestamp.json?foo=1",
  "/v1/timestamp.json#frag",
  "/v1/foo\\bar",
  "https://evil.example/v1/timestamp.json",
  "//evil.example/v1/timestamp.json",
]) {
  assert.equal(validateKlRepoPath(badPath), null, `path MUST be rejected: ${badPath}`);
}

// 4. Adversarial HTTP/1.1 request parser tests (smuggling, bad methods, oversized headers).
const okReq = parseMirrorHttpRequest(
  enc.encode("GET /v1/26/5/0/25F74/latest/timestamp.json HTTP/1.1\r\nHost: 10.0.2.2:8080\r\n\r\n"),
);
assert.equal(okReq.state, "ready");
assert.equal(okReq.method, "GET");
assert.equal(okReq.path, "/v1/26/5/0/25F74/latest/timestamp.json");

const smugglingCases = [
  ["POST /v1/26/5/0/25F74/latest/timestamp.json HTTP/1.1\r\nHost: 10.0.2.2:8080\r\n\r\n", 405],
  ["GET /v1/26/5/0/25F74/latest/timestamp.json HTTP/1.1\r\nHost: 10.0.2.2:8080\r\nTransfer-Encoding: chunked\r\n\r\n", 400],
  ["GET /v1/26/5/0/25F74/latest/timestamp.json HTTP/1.1\r\nHost: 10.0.2.2:8080\r\nContent-Length: 5\r\n\r\n", 400],
  ["GET /v1/26/5/0/25F74/latest/timestamp.json HTTP/1.1\r\nHost: 10.0.2.2:8080\r\n\r\nGET /v1/x HTTP/1.1\r\n\r\n", 400],
  ["GET /v1/26/5/0/25F74/latest/timestamp.json HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n", 400],
  ["GET /v1/26/5/0/25F74/latest/timestamp.json HTTP/1.1\r\n\r\n", 400],
  ["GET /v1/26/5/0/25F74/latest/timestamp.json HTTP/1.1\r\nHost: 10.0.2.2:8080\r\nX-Fold: a\r\n b\r\n\r\n", 400],
  ["GET /v1/26/5/0/25F74/latest/timestamp.json HTTP/1.1\r\nHost: 10.0.2.2:8080\nX-Bare: lf\r\n\r\n", 400],
  ["GET /etc/passwd HTTP/1.1\r\nHost: 10.0.2.2:8080\r\n\r\n", 403],
  ["GET /v1/../secret HTTP/1.1\r\nHost: 10.0.2.2:8080\r\n\r\n", 403],
  ["GET /v1/26/5/0/25F74/latest/timestamp.json HTTP/2.0\r\nHost: 10.0.2.2:8080\r\n\r\n", 505],
];
for (const [raw, expectedStatus] of smugglingCases) {
  const res = parseMirrorHttpRequest(enc.encode(raw));
  assert.equal(res.state, "error", `must reject: ${JSON.stringify(raw)}`);
  assert.equal(res.status, expectedStatus, `wrong status for ${JSON.stringify(raw)}`);
}

// Oversized header DoS rejected with 431.
const hugeHeader = `GET /v1/a HTTP/1.1\r\nHost: 10.0.2.2:8080\r\nX-Pad: ${"A".repeat(9000)}\r\n\r\n`;
assert.equal(parseMirrorHttpRequest(enc.encode(hugeHeader)).status, 431);

// 5. End-to-end streaming + backpressure test on LocalKlMirrorHandler.
let fetchedUrl = null;
let fetchedOpts = null;
const rxFrames = [];
let rxRoom = 0;

const handler = new LocalKlMirrorHandler({
  mirrorBaseUrl: new URL("https://kl.kido.sh/"),
  fetchImpl: async (url, opts) => {
    fetchedUrl = url;
    fetchedOpts = opts;
    const payload = enc.encode('{"version":2}');
    const stream = new ReadableStream({
      start(controller) {
        controller.enqueue(payload.subarray(0, 6));
        controller.enqueue(payload.subarray(6));
        controller.close();
      },
    });
    return new Response(stream, {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  },
  pushWispFrame: (frame) => rxFrames.push(decodeWispFrame(frame)),
  getRxRoom: () => rxRoom,
  onWake: () => {},
});

handler.openStream(11);
// Split request across two TCP DATA chunks.
handler.feedData(11, enc.encode("GET /v1/26/5/0/25F74/latest/timestamp.json HTTP/1.1\r\n"));
assert.equal(rxFrames.length, 1);
assert.equal(rxFrames[0].type, WISP_PKT_CONTINUE);
assert.equal(rxFrames[0].bufferRemaining, INITIAL_WISP_CREDITS);

handler.feedData(11, enc.encode("Host: 10.0.2.2:8080\r\n\r\n"));
// Give microtask a moment while rxRoom === 0 to confirm backpressure pauses emission.
await new Promise((r) => setTimeout(r, 25));
assert.equal(
  rxFrames.filter((f) => f.type === WISP_PKT_DATA).length,
  0,
  "backpressure must hold DATA while rxRoom == 0",
);

rxRoom = 65_536;
handler.notifyRxProgress();
await new Promise((r) => setTimeout(r, 25));

assert.equal(fetchedUrl, "https://kl.kido.sh/v1/26/5/0/25F74/latest/timestamp.json");
assert.equal(fetchedOpts.redirect, "error");
assert.equal(fetchedOpts.credentials, "omit");

const dataBytes = Buffer.concat(
  rxFrames.filter((f) => f.type === WISP_PKT_DATA).map((f) => Buffer.from(f.payload)),
);
const respText = dec.decode(dataBytes);
assert.match(respText, /^HTTP\/1\.1 200 OK\r\n/);
assert.match(respText, /Transfer-Encoding: chunked\r\n/);
assert.match(respText, /Connection: close\r\n\r\n6\r\n\{"vers\r\n7\r\nion":2\}\r\n0\r\n\r\n$/);
const closeFrame = rxFrames.find((f) => f.type === WISP_PKT_CLOSE);
assert.equal(closeFrame.reason, WISP_CLOSE_VOLUNTARY);

// 6. Mid-stream upstream failure closes with WISP_CLOSE_NETWORK_ERROR and omits 0\r\n\r\n.
const errFrames = [];
const errHandler = new LocalKlMirrorHandler({
  mirrorBaseUrl: new URL("https://kl.kido.sh/"),
  fetchImpl: async () => {
    const stream = new ReadableStream({
      start(controller) {
        controller.enqueue(enc.encode("partial"));
        controller.error(new Error("boom"));
      },
    });
    return new Response(stream, { status: 200 });
  },
  pushWispFrame: (frame) => errFrames.push(decodeWispFrame(frame)),
  getRxRoom: () => 65_536,
});
errHandler.openStream(22);
errHandler.feedData(22, enc.encode("GET /v1/blobs/sha256/deadbeef HTTP/1.1\r\nHost: 10.0.2.2:8080\r\n\r\n"));
await new Promise((r) => setTimeout(r, 25));
const errBody = dec.decode(
  Buffer.concat(errFrames.filter((f) => f.type === WISP_PKT_DATA).map((f) => Buffer.from(f.payload))),
);
assert.equal(errBody.endsWith("0\r\n\r\n"), false);
assert.equal(errFrames.at(-1).type, WISP_PKT_CLOSE);
assert.equal(errFrames.at(-1).reason, WISP_CLOSE_NETWORK_ERROR);

// 7. Concurrent local stream cap (9th stream gets WISP_CLOSE_UNREACHABLE).
const capFrames = [];
const capHandler = new LocalKlMirrorHandler({
  mirrorBaseUrl: new URL("https://kl.kido.sh/"),
  fetchImpl: async () => new Response("ok"),
  pushWispFrame: (frame) => capFrames.push(decodeWispFrame(frame)),
  getRxRoom: () => 65_536,
});
for (let i = 1; i <= 8; i++) capHandler.openStream(i);
capHandler.openStream(9);
assert.equal(capFrames.length, 1);
assert.equal(capFrames[0].type, WISP_PKT_CLOSE);
assert.equal(capFrames[0].streamId, 9);
assert.equal(capFrames[0].reason, WISP_CLOSE_UNREACHABLE);
capHandler.abortAll();

// Unused import sanity check.
assert.equal(encodeWispContinue(0, 1)[0], WISP_PKT_CONTINUE);
assert.equal(encodeWispData(1, new Uint8Array([1]))[0], WISP_PKT_DATA);
assert.equal(encodeWispClose(1, WISP_CLOSE_INVALID_INFO)[5], WISP_CLOSE_INVALID_INFO);

console.log("web/test/kl-mirror.test.mjs: all Wisp, SSRF, HTTP smuggling, streaming, and backpressure tests PASSED");
