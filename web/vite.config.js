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
const ghosttyWasmSrc = path.join(
  import.meta.dirname,
  "node_modules",
  "ghostty-web",
  "ghostty-vt.wasm",
);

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
        if (pathname === "/kido_wasm_entry.wasm" && fs.existsSync(kidoWasmSrc)) {
          serveWasm(kidoWasmSrc);
          return;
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
      if (fs.existsSync(kidoWasmSrc)) {
        fs.copyFileSync(kidoWasmSrc, path.join(distDir, "kido_wasm_entry.wasm"));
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
