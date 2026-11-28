#!/usr/bin/env python3
"""Local static dev server with COOP/COEP/CORP isolation headers for kido-wasm."""

import argparse
import functools
import http.server
import mimetypes
import os
import posixpath
import urllib.parse


class IsolatedStaticHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, root_dir: str, assets_dir: str | None, **kwargs):
        self.root_dir = os.path.realpath(root_dir)
        self.assets_dir = os.path.realpath(assets_dir) if assets_dir else None
        super().__init__(*args, directory=self.root_dir, **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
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
        if self.assets_dir and (clean == "/vm" or clean.startswith("/vm/")):
            rel = clean[len("/vm"):].lstrip("/")
            base = self.assets_dir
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve kido-wasm web app with COOP/COEP headers.")
    parser.add_argument("--root", default="web/dist", help="Web dist root directory")
    parser.add_argument("--assets", default=None, help="Optional demo-assets directory mounted at /vm")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8080, help="Bind port")
    args = parser.parse_args()

    mimetypes.add_type("application/wasm", ".wasm")
    handler = functools.partial(
        IsolatedStaticHandler,
        root_dir=args.root,
        assets_dir=args.assets,
    )
    server = http.server.ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving {os.path.realpath(args.root)} on http://{args.host}:{args.port}/")
    if args.assets:
        print(f"Mounted /vm -> {os.path.realpath(args.assets)}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
