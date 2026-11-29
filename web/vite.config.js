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
const ghosttyWasmSrc = path.join(
  import.meta.dirname,
  "node_modules",
  "ghostty-web",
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
        const pathname = (req.url || "").split("?")[0];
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
      if (fs.existsSync(ghosttyWasmSrc)) {
        fs.copyFileSync(ghosttyWasmSrc, path.join(distDir, "ghostty-vt.wasm"));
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
