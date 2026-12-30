#!/usr/bin/env python3
"""Local static dev server with COOP/COEP/CORP isolation headers for kido-wasm."""

import argparse
import functools
import http.server
import mimetypes
import os
import posixpath
import re
import urllib.error
import urllib.parse
import urllib.request

KL_PROXY_PREFIX = "/_kl_proxy"
KL_PATH_RE = re.compile(r"^/v1/[A-Za-z0-9._/-]+$")


def validate_kl_proxy_path(raw_path: str) -> str | None:
    if len(raw_path) < 5 or len(raw_path) > 512 or "//" in raw_path:
        return None
    if not KL_PATH_RE.match(raw_path):
        return None
    segs = raw_path[1:].split("/")
    if len(segs) < 2 or segs[0] != "v1":
        return None
    for seg in segs:
        if not seg or seg in (".", ".."):
            return None
    return raw_path


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_KL_OPENER = urllib.request.build_opener(_NoRedirectHandler())


class IsolatedStaticHandler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def __init__(
        self,
        *args,
        root_dir: str,
        assets_dir: str | None,
        emlx_assets_dir: str | None,
        uefi_local_dir: str | None,
        kl_proxy_upstream: str | None,
        **kwargs,
    ):
        self.root_dir = os.path.realpath(root_dir)
        self.assets_dir = os.path.realpath(assets_dir) if assets_dir else None
        self.emlx_assets_dir = os.path.realpath(emlx_assets_dir) if emlx_assets_dir else None
        self.uefi_local_dir = os.path.realpath(uefi_local_dir) if uefi_local_dir else None
        self.kl_proxy_upstream = kl_proxy_upstream.rstrip("/") if kl_proxy_upstream else None
        super().__init__(*args, directory=self.root_dir, **kwargs)

    def _maybe_handle_kl_proxy(self, method: str) -> bool:
        parsed = urllib.parse.urlsplit(self.path)
        if not (parsed.path == KL_PROXY_PREFIX or parsed.path.startswith(KL_PROXY_PREFIX + "/")):
            return False
        if not self.kl_proxy_upstream:
            self.send_error(404, "kl proxy disabled")
            return True
        if parsed.query or parsed.fragment:
            self.send_error(400, "Query strings are not allowed on kl proxy")
            return True
        rel = parsed.path[len(KL_PROXY_PREFIX):]
        valid = validate_kl_proxy_path(rel)
        if not valid:
            self.send_error(403, "Invalid kl repository path")
            return True
        target = f"{self.kl_proxy_upstream}{valid}"
        req = urllib.request.Request(
            target,
            method=method,
            headers={"User-Agent": "kido-wasm-dev/0.2.0"},
        )
        try:
            with _KL_OPENER.open(req, timeout=30) as resp:
                max_bytes = 256 * 1024 * 1024
                body = b"" if method == "HEAD" else resp.read(max_bytes + 1)
                if len(body) > max_bytes:
                    self.send_error(502, "Upstream kl response too large")
                    return True
                self.send_response(resp.status)
                ct = resp.headers.get("Content-Type", "application/octet-stream")
                self.send_header("Content-Type", ct)
                if method == "HEAD":
                    cl = resp.headers.get("Content-Length")
                    if cl and cl.isdigit():
                        self.send_header("Content-Length", cl)
                else:
                    self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if method != "HEAD" and body:
                    self.wfile.write(body)
        except urllib.error.HTTPError as err:
            body = b"" if method == "HEAD" else err.read()
            self.send_response(err.code)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if method != "HEAD" and body:
                self.wfile.write(body)
        except Exception as err:
            msg = f"kl proxy error: {err}\n".encode("utf-8", errors="replace")
            self.send_response(502)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(msg)))
            self.end_headers()
            if method != "HEAD":
                self.wfile.write(msg)
        return True

    def _has_request_body(self) -> bool:
        if self.headers.get("Transfer-Encoding"):
            return True
        cl = self.headers.get("Content-Length")
        if cl:
            try:
                return int(cl.strip()) > 0
            except ValueError:
                return True
        return False

    def _maybe_handle_range(self, method: str) -> bool:
        range_hdr = self.headers.get("Range")
        if not range_hdr:
            return False
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            return False
        m = re.match(r"^bytes=(\d+)-(\d*)$", range_hdr.strip())
        if not m:
            self.send_error(416, "Unsupported Range header")
            return True
        try:
            f = open(path, "rb")
        except OSError:
            return False
        with f:
            file_size = os.fstat(f.fileno()).st_size
            start = int(m.group(1))
            end = int(m.group(2)) if m.group(2) else file_size - 1
            if start >= file_size or end < start:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return True
            end = min(end, file_size - 1)
            length = end - start + 1
            self.send_response(206)
            self.send_header("Content-Type", self.guess_type(path))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            if method != "HEAD":
                f.seek(start)
                rem = length
                while rem > 0:
                    chunk = f.read(min(rem, 1024 * 1024))
                    if not chunk:
                        self.close_connection = True
                        break
                    self.wfile.write(chunk)
                    rem -= len(chunk)
        return True

    def _maybe_handle_win11_redirect(self) -> bool:
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/win11/":
            loc = "/win11" + (f"?{parsed.query}" if parsed.query else "")
            self.send_response(302)
            self.send_header("Location", loc)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return True
        return False

    def do_GET(self) -> None:
        if self._has_request_body():
            self.close_connection = True
        if self._maybe_handle_win11_redirect():
            return
        if self._maybe_handle_kl_proxy("GET"):
            return
        if self._maybe_handle_range("GET"):
            return
        super().do_GET()

    def do_HEAD(self) -> None:
        if self._has_request_body():
            self.close_connection = True
        if self._maybe_handle_win11_redirect():
            return
        if self._maybe_handle_kl_proxy("HEAD"):
            return
        if self._maybe_handle_range("HEAD"):
            return
        super().do_HEAD()

    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def list_directory(self, path: str):
        self.send_error(403, "Directory listing disabled")
        return None

    def translate_path(self, path: str) -> str:
        parsed = urllib.parse.urlsplit(path).path
        clean = "/" + posixpath.normpath(urllib.parse.unquote(parsed)).lstrip("/")
        if self.uefi_local_dir and (clean == "/uefi-local" or clean.startswith("/uefi-local/")):
            rel = clean[len("/uefi-local"):].lstrip("/")
            base = self.uefi_local_dir
        elif self.emlx_assets_dir and (clean == "/vm-emlx" or clean.startswith("/vm-emlx/")):
            rel = clean[len("/vm-emlx"):].lstrip("/")
            base = self.emlx_assets_dir
        elif self.assets_dir and (clean == "/vm" or clean.startswith("/vm/")):
            rel = clean[len("/vm"):].lstrip("/")
            base = self.assets_dir
        elif clean == "/win11":
            rel = "win11.html" if os.path.isfile(os.path.join(self.root_dir, "win11.html")) else "index.html"
            base = self.root_dir
        else:
            rel = clean.lstrip("/")
            base = self.root_dir
        parts = [p for p in rel.split("/") if p and p not in (".", "..")]
        resolved = os.path.realpath(os.path.join(base, *parts))
        if os.path.commonpath([base, resolved]) != base:
            return os.path.join(base, "__invalid__")
        return resolved

    def guess_type(self, path: str) -> str:
        if path.endswith(".wasm"):
            return "application/wasm"
        if path.endswith(".kwsn") or path.endswith(".bin"):
            return "application/octet-stream"
        if path.endswith(".js") or path.endswith(".mjs"):
            return "text/javascript; charset=utf-8"
        return super().guess_type(path)


class FastThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True

    def server_bind(self) -> None:
        http.server.socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = host or "localhost"
        self.server_port = port


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve kido-wasm web app with COOP/COEP headers.")
    parser.add_argument("--root", default="web/dist", help="Web dist root directory")
    parser.add_argument("--assets", default=None, help="Optional demo-assets directory mounted at /vm")
    parser.add_argument(
        "--emlx-assets",
        default=None,
        help="Optional EMLX demo-assets directory mounted at /vm-emlx",
    )
    parser.add_argument(
        "--uefi-local",
        default=None,
        help="Optional local-only UEFI staging directory mounted at /uefi-local",
    )
    parser.add_argument(
        "--kl-proxy-upstream",
        default="https://kl.kido.sh",
        help="Dev-only upstream origin for /_kl_proxy/v1/... (empty string disables)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8080, help="Bind port")
    args = parser.parse_args()

    mimetypes.add_type("application/wasm", ".wasm")
    handler = functools.partial(
        IsolatedStaticHandler,
        root_dir=args.root,
        assets_dir=args.assets,
        emlx_assets_dir=args.emlx_assets,
        uefi_local_dir=args.uefi_local,
        kl_proxy_upstream=args.kl_proxy_upstream or None,
    )
    server = FastThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving {os.path.realpath(args.root)} on http://{args.host}:{args.port}/")
    if args.assets:
        print(f"Mounted /vm -> {os.path.realpath(args.assets)}")
    if args.emlx_assets:
        print(f"Mounted /vm-emlx -> {os.path.realpath(args.emlx_assets)}")
    if args.uefi_local:
        print(f"Mounted /uefi-local -> {os.path.realpath(args.uefi_local)}")
    if args.kl_proxy_upstream:
        print(f"Mounted {KL_PROXY_PREFIX}/v1/... -> {args.kl_proxy_upstream.rstrip('/')}/v1/...")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
