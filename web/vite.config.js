import fs from "node:fs";
import path from "node:path";
import { defineConfig } from "vite";

const repoRoot = path.resolve(import.meta.dirname, "..");
const kidoWasmSrc = path.join(
  repoRoot,
  "target",
  "wasm32-unknown-unknown",
  "release",
  "kido_wasm_entry.wasm",
);
const kidoWasmPublicSrc = path.join(
  import.meta.dirname,
  "public",
  "kido_wasm_entry.wasm",
);
const kidoWasmSmpSrc = path.join(
  repoRoot,
  "target",
  "wasm32-smp",
  "wasm32-unknown-unknown",
  "release",
  "kido_wasm_entry.wasm",
);
const kidoWasmSmpPublicSrc = path.join(
  import.meta.dirname,
  "public",
  "kido_wasm_entry_smp.wasm",
);
const kidoWasmSmp64Src = path.join(
  repoRoot,
  "target",
  "wasm64-smp",
  "wasm64-unknown-unknown",
  "release",
  "kido_wasm_entry.wasm",
);
const kidoWasmSmp64PublicSrc = path.join(
  import.meta.dirname,
  "public",
  "kido_wasm_entry_smp64.wasm",
);
const kidoLz4SimdSrc = path.join(
  repoRoot,
  "target",
  "wasm32-simd",
  "wasm32-unknown-unknown",
  "release",
  "kido_lz4_simd.wasm",
);
const kidoLz4SimdPublicSrc = path.join(
  import.meta.dirname,
  "public",
  "kido_lz4_simd.wasm",
);
const kiritoCompilerSrc = path.join(
  repoRoot,
  "target",
  "wasm32-unknown-unknown",
  "release",
  "kido_kirito_wasm.wasm",
);
const kiritoCompilerPublicSrc = path.join(
  import.meta.dirname,
  "public",
  "kido_kirito_compiler.wasm",
);
const ghosttyWasmSrc = path.join(
  import.meta.dirname,
  "vendor",
  "ghostty-vt",
  "ghostty-vt.wasm",
);

function pickFirstExisting(...paths) {
  for (const p of paths) {
    if (fs.existsSync(p)) return p;
  }
  return null;
}

const isolationHeaders = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
  "Cross-Origin-Resource-Policy": "same-origin",
};

function kidoWasmPlugin() {
  return {
    name: "kido-wasm-assets",
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const rawUrl = req.url || "/";
        const qIdx = rawUrl.indexOf("?");
        const pathname = qIdx >= 0 ? rawUrl.slice(0, qIdx) : rawUrl;
        const query = qIdx >= 0 ? rawUrl.slice(qIdx) : "";
        if (pathname === "/win11/") {
          res.statusCode = 302;
          res.setHeader("Location", `/win11${query}`);
          res.end();
          return;
        }
        if (pathname === "/win11") {
          req.url = `/index.html${query}`;
        }
        const serveWasm = (filePath) => {
          res.setHeader("Content-Type", "application/wasm");
          res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
          res.setHeader("X-Content-Type-Options", "nosniff");
          const stream = fs.createReadStream(filePath);
          stream.on("error", () => {
            if (!res.headersSent) res.statusCode = 500;
            res.end();
          });
          stream.pipe(res);
        };
        if (pathname === "/kido_wasm_entry.wasm") {
          const found = pickFirstExisting(kidoWasmSrc, kidoWasmPublicSrc);
          if (found) {
            serveWasm(found);
            return;
          }
        }
        if (pathname === "/kido_wasm_entry_smp.wasm") {
          const found = pickFirstExisting(kidoWasmSmpSrc, kidoWasmSmpPublicSrc);
          if (found) {
            serveWasm(found);
            return;
          }
        }
        if (pathname === "/kido_wasm_entry_smp64.wasm") {
          const found = pickFirstExisting(kidoWasmSmp64Src, kidoWasmSmp64PublicSrc);
          if (found) {
            serveWasm(found);
            return;
          }
        }
        if (pathname === "/kido_lz4_simd.wasm") {
          const found = pickFirstExisting(kidoLz4SimdSrc, kidoLz4SimdPublicSrc);
          if (found) {
            serveWasm(found);
            return;
          }
        }
        if (pathname === "/kido_kirito_compiler.wasm") {
          const found = pickFirstExisting(kiritoCompilerSrc, kiritoCompilerPublicSrc);
          if (found) {
            serveWasm(found);
            return;
          }
        }
        if (pathname === "/ghostty-vt.wasm" && fs.existsSync(ghosttyWasmSrc)) {
          serveWasm(ghosttyWasmSrc);
          return;
        }
        next();
      });
    },
    closeBundle() {
      const distDir = path.join(import.meta.dirname, "dist");
      if (!fs.existsSync(distDir)) {
        return;
      }
      const singleWasm = pickFirstExisting(kidoWasmSrc, kidoWasmPublicSrc);
      if (singleWasm) {
        fs.copyFileSync(singleWasm, path.join(distDir, "kido_wasm_entry.wasm"));
      }
      const smpWasm = pickFirstExisting(kidoWasmSmpSrc, kidoWasmSmpPublicSrc);
      if (smpWasm) {
        fs.copyFileSync(smpWasm, path.join(distDir, "kido_wasm_entry_smp.wasm"));
      }
      const smp64Wasm = pickFirstExisting(kidoWasmSmp64Src, kidoWasmSmp64PublicSrc);
      if (smp64Wasm) {
        fs.copyFileSync(smp64Wasm, path.join(distDir, "kido_wasm_entry_smp64.wasm"));
      }
      const lz4SimdWasm = pickFirstExisting(kidoLz4SimdSrc, kidoLz4SimdPublicSrc);
      if (lz4SimdWasm) {
        fs.copyFileSync(lz4SimdWasm, path.join(distDir, "kido_lz4_simd.wasm"));
      }
      const kiritoWasm = pickFirstExisting(kiritoCompilerSrc, kiritoCompilerPublicSrc);
      if (kiritoWasm) {
        fs.copyFileSync(kiritoWasm, path.join(distDir, "kido_kirito_compiler.wasm"));
      }
      if (fs.existsSync(ghosttyWasmSrc)) {
        fs.copyFileSync(ghosttyWasmSrc, path.join(distDir, "ghostty-vt.wasm"));
      }
      const indexHtmlPath = path.join(distDir, "index.html");
      if (fs.existsSync(indexHtmlPath)) {
        const win11Title = "kido play: Windows 11 ARM64 in your browser";
        const win11Desc =
          "Run full Windows 11 Pro ARM64 locally in Chrome with 8 vCPUs, 8 GB Wasm64 memory64 RAM, Edge networking over Wisp, and local OPFS disk. Bring your own ISO.";
        const win11Url = "https://play.kido.sh/win11";
        const win11Img = "https://play.kido.sh/og-win11.png?v=010";
        const win11Alt =
          "kido play running Windows 11 Pro ARM64 in Chrome showing Task Manager with Google Chrome 159 (Kido Wasm64), 8 live CPU graphs, 8 GB RAM, and live Ethernet traffic";
        let win11Html = fs.readFileSync(indexHtmlPath, "utf8");
        win11Html = win11Html
          .replace(/<title>[^<]*<\/title>/, `<title>${win11Title}</title>`)
          .replace(
            /(<meta\s+name="description"\s+content=")[^"]*(">)/,
            `$1${win11Desc}$2`,
          )
          .replace(
            /(<link\s+rel="canonical"\s+href=")[^"]*(">)/,
            `$1${win11Url}$2`,
          )
          .replace(
            /(<meta\s+property="og:title"\s+content=")[^"]*(">)/,
            `$1${win11Title}$2`,
          )
          .replace(
            /(<meta\s+property="og:description"\s+content=")[^"]*(">)/,
            `$1${win11Desc}$2`,
          )
          .replace(
            /(<meta\s+property="og:url"\s+content=")[^"]*(">)/,
            `$1${win11Url}$2`,
          )
          .replace(
            /(<meta\s+property="og:image"\s+content=")[^"]*(">)/,
            `$1${win11Img}$2`,
          )
          .replace(
            /(<meta\s+property="og:image:secure_url"\s+content=")[^"]*(">)/,
            `$1${win11Img}$2`,
          )
          .replace(
            /(<meta\s+property="og:image:alt"\s+content=")[^"]*(">)/,
            `$1${win11Alt}$2`,
          )
          .replace(
            /(<meta\s+name="twitter:title"\s+content=")[^"]*(">)/,
            `$1${win11Title}$2`,
          )
          .replace(
            /(<meta\s+name="twitter:description"\s+content=")[^"]*(">)/,
            `$1${win11Desc}$2`,
          )
          .replace(
            /(<meta\s+name="twitter:image"\s+content=")[^"]*(">)/,
            `$1${win11Img}$2`,
          )
          .replace(
            /(<meta\s+name="twitter:image:alt"\s+content=")[^"]*(">)/,
            `$1${win11Alt}$2`,
          )
          .replace(/(href|src)="\.\/assets\//g, `$1="/assets/`);
        fs.writeFileSync(path.join(distDir, "win11.html"), win11Html);
      }
    },
  };
}

export default defineConfig({
  base: "./",
  server: {
    headers: isolationHeaders,
  },
  preview: {
    headers: isolationHeaders,
  },
  worker: {
    format: "es",
  },
  build: {
    target: "es2022",
    outDir: "dist",
    assetsInlineLimit: 0,
  },
  plugins: [kidoWasmPlugin()],
});
