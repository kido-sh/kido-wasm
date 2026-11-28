# kido-wisp-relay

Cloudflare Workers Wisp v1 TCP relay for `kido-wasm`, built on native `cloudflare:sockets` with zero external runtime dependencies.

## Pricing and Limits

- **Cloudflare Workers Free Plan ($0/month hard cap)**: 100,000 requests/day, 10 ms CPU per invocation, up to 6 concurrent outbound TCP sockets per WebSocket session. When a long-lived session exceeds the Free Plan CPU limit, `web/src/vm-worker.js` reconnects automatically with exponential backoff.
- **Cloudflare Workers Paid Plan ($5/month)**: Seamlessly scales the exact same Worker code with no changes required.

## Built-In Security Controls

- **Origin allowlist**: Only WebSocket upgrades whose `Origin` header matches `ALLOWED_ORIGINS` are accepted (default `https://play.kido.sh`).
- **Optional access token**: Set `WISP_ACCESS_TOKEN` as a Wrangler secret to require `?token=<secret>` on WebSocket upgrades, and enable Cloudflare WAF per-IP rate limiting on the Worker route in production.
- **Port allowlist**: Only outbound TCP ports in `ALLOWED_PORTS` are permitted (default `80,443`; add `22` if SSH is required).
- **SSRF blocklist and DNS rebinding defense**: Blocks loopback, RFC 1918 private networks, CGNAT `100.64.0.0/10`, link-local and cloud metadata `169.254.0.0/16`, `0.0.0.0/8`, multicast/reserved ranges, IPv6 private/link-local/loopback/IPv4-mapped/NAT64/IANA-special ranges, non-canonical integer/hex/octal IPv4 encodings, single-label hostnames, and internal suffixes (`localhost`, `*.local`, `*.internal`, `*.metadata.goog`, `*.home.arpa`). Hostnames are resolved via DNS-over-HTTPS (`cloudflare-dns.com`) before connecting, every returned IP is validated against the blocklist, and `cloudflare:sockets` connects directly to the validated IP.
- **Socket and queue bounds**: Caps concurrent outbound TCP sockets at 6 per WebSocket session (returning Wisp `CLOSE 0x42` gracefully), enforces per-stream write queue caps (`0x49`), connect timeouts (`10s`), and idle timeouts (`60s`).

## Deploy to Cloudflare Workers

```bash
cd worker
npx wrangler login
npx wrangler deploy
```

`wrangler.toml` binds the custom domain `wisp.play.kido.sh` and restricts `ALLOWED_ORIGINS` to `https://play.kido.sh`. To allow local development origins alongside production:

```bash
npx wrangler deploy --var ALLOWED_ORIGINS:https://play.kido.sh,http://localhost:4173
```

Then configure `wispUrl` in your demo `manifest.json` (or pass `?wisp=wss://<your-worker>.workers.dev` in the browser URL).

## Local Development Relay

Run the zero-dependency Node.js Wisp v1 relay locally:

```bash
node worker/local-wisp-server.mjs --port 8787 --allowed-origins http://localhost:4173,http://127.0.0.1:4173
```

Run the automated policy and relay tests:

```bash
node worker/test.mjs
```
