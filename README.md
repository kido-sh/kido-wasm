# kido-wasm

Live demo: **https://play.kido.sh**

Clean-room, Apache-2.0 full-system ARMv8-A (AArch64) emulator and WebAssembly VMM consuming the standalone Apache-2.0 Apple Metal AIR-to-WGSL compiler (`kido-sh/air2`: `air2-core` + `air2-naga`), running unmodified arm64 Darwin (XNU) and Apple Metal compute shaders inside Chrome and Safari with WebGPU.

## Workspace Layout

- `crates/arm64-core` (`kido-arm64-core`): Zero-dependency Rust AArch64 CPU core, A64 decoder/interpreter, Stage-1 MMU (4 KiB, 16 KiB, and 64 KiB granules with software TLB), EL0/EL1 synchronous/IRQ/FIQ exception delivery, exclusives, LSE atomics, ARMv8.3/8.4 RCPC (`LDAPR`/`LDAPUR`/`STLUR`), scalar FP and AdvSIMD (NEON), GICv2 and GICv3, ARM Generic Timer with `WFI` fast-forward, PSCI 1.0 over `HVC`, and full CPU/GIC/Timer state snapshots.
- `crates/devices` (`kido-devices`): Platform-agnostic machine assembly (`Machine`, `MachineBus`), flat guest RAM, FDT generator (`vm-fdt`), ARM64 Image and initrd loader, PL011 UART, PL031 RTC, PCIe ECAM (40-bit PA layout with 64-bit BAR4 shared memory), Modern VirtIO-PCI (`virtio-blk`, `virtio-net`, `virtio-metal`), and full device state snapshots.
- `crates/virtio-metal` (`kido-virtio-metal`): Guest VirtIO-PCI Metal compute device (`0x1af4:0x1090`) implementing the `kmtl_proto` RPC protocol with zero-Asyncify async host completion for browser `navigator.gpu` WebGPU and native `wgpu`, paired with `kido-sh/air2` (`air2-core` + `air2-naga`) for pure-Rust Apple `.metallib` to WGSL lowering.
- `crates/virtio-net` (`kido-virtio-net`): Guest VirtIO-PCI Ethernet device backed by pure-Rust `smoltcp` (DHCP, ARP, ICMP, synthetic DNS) and a bounded Wisp v1 TCP mux over WebSocket.
- `crates/snapshot` (`kido-snapshot`): Versioned, dual-CRC32-checksummed binary warm-boot snapshot format (`KWSN`) with sparse 4 KiB RAM page bitmap, idle `VirtioMetal` BAR4 preservation, streaming pure-Rust compression (`deflate`, `lz4`, `raw`), and sparse 256 KiB chunked disk packing with 4 KiB copy-on-write dirty overlay.
- `crates/cli-runner` (`kido-wasm-cli` / `kido-wasm-run`): Native CLI runner supporting cold boot, `--save-snapshot` / `--snapshot-wait`, sub-200ms `--restore-snapshot`, `--pack-disk`, and native `wgpu` Metal execution (`--gpu`).
- `crates/wasm-entry` (`kido-wasm-entry`): Raw `extern "C"` ABI WebAssembly `cdylib` targeting `wasm32-unknown-unknown` with zero `wasm-bindgen-cli` dependency, integrating warm snapshot restore, cold boot, on-demand disk chunk fetching, Wisp networking, and async WebGPU Metal bridge exports.
- `crates/kirito-wasm` (`kido-kirito-wasm`): Standalone private-memory `wasm32-unknown-unknown` Kirito snapshot compiler (`kido_kirito_compiler.wasm`) executed on a dedicated off-vCPU Web Worker for SMP guests.
- `crates/lz4-simd` (`kido-lz4-simd`): Wasm-SIMD128 zero-page scanner and chunked LZ4 codec (`kido_lz4_simd.wasm`) driving parallel browser snapshot save and instant resume.
- `demos/metal-demo/`: Portable arm64 Objective-C and Metal 4 compute demo (64x64 `matmul` verification and 24-bit TrueColor Mandelbrot) packaged as a real `.metallib`.
- `web/`: Cloudflare Pages dark-themed browser playground (`play.kido.sh`) powered by `ghostty-web` (MIT `libghostty` Wasm terminal), WebGPU Metal bridge, OPFS snapshot caching, COOP/COEP/CORP isolation headers, Instant warm-snapshot boot, Cold Boot mode, and a Wasm64 ARM64 UEFI Windows 11 BYO mode ([docs/windows11-arm64.md](docs/windows11-arm64.md)).
- `worker/`: Optional zero-VPS Cloudflare Workers Wisp v1 TCP relay (`cloudflare:sockets`) with SSRF protection and `Origin`/port allowlists.

## Hardware Contract

The virtual machine exposes a fixed ARM64 `virt`-compatible platform layout:

| Device | Base Address | Interrupt |
| --- | --- | --- |
| Guest RAM | `0x4000_0000` (FDT at `0x4000_0000`, kernel at `0x4020_0000`) | - |
| GIC Distributor (`GICD`) | `0x0800_0000` | - |
| GICv2 CPU Interface (`GICC`, `--gic v2`) | `0x0801_0000` | - |
| GICv3 Redistributor (`GICR`, default `--gic v3`) | `0x080A_0000` | - |
| ARM Generic Timer (24 MHz) | System registers | PPI 27 (virtual), PPI 30 (physical) |
| PL011 UART | `0x0900_0000` | SPI 1 (INTID 33) |
| PL031 RTC | `0x0901_0000` | SPI 2 (INTID 34) |
| PCIe ECAM (40-bit PA, 256 buses) | `0x40_1000_0000` | INTx SPI 3..6 (INTID 35..38) |
| PCIe MMIO32 Window | `0x1000_0000..0x3eff_0000` | - |
| PCIe 64-bit SHM Window (BAR4) | `0x80_0000_0000+` | - |

## Build and Test

Run unit tests, WebGPU E2E tests, worker tests, and lint checks:

```sh
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
node worker/test.mjs
```

Build the native CLI runner and WebAssembly modules:

```sh
cargo build --release -p kido-wasm-cli
bash scripts/build-wasm-smp.sh
```

## Warm Snapshots and Sparse Disk Packing

Capture a warm snapshot at the Darwin shell prompt with `VirtioMetal` ready and pack the sparse 8 GiB root disk:

```sh
./scripts/build-demo-assets.sh --gpu --image-dir ~/.kido/images/darwin/latest --out-dir ./demo-assets
```

Restore natively in under 200 ms without cold-booting XNU:

```sh
./target/release/kido-wasm-run \
  --restore-snapshot ./demo-assets/snapshot.kwsn \
  --packed-disk ./demo-assets \
  --max-steps 500000000 \
  --input-send "/usr/local/bin/metal-demo\r"
```

## Browser Playground (`web/`)

Copy the compiled Wasm modules (handled automatically by `bash scripts/build-wasm-smp.sh`) and build the static bundle (`web/dist/`):

```sh
cp target/wasm32-unknown-unknown/release/kido_wasm_entry.wasm web/public/kido_wasm_entry.wasm
cp target/wasm32-unknown-unknown/release/kido_kirito_wasm.wasm web/public/kido_kirito_compiler.wasm
cp target/wasm32-simd/wasm32-unknown-unknown/release/kido_lz4_simd.wasm web/public/kido_lz4_simd.wasm
cd web
npm ci
npm run build
```

Serve locally with `COOP`/`COEP`/`CORP` isolation headers and local demo assets:

```sh
python3 scripts/serve-local.py --root web/dist --assets ./demo-assets --port 8080
```

Open `http://127.0.0.1:8080/` in Chrome or Safari. Instant mode restores the warm snapshot straight into `# `, `metal-demo` executes real Apple Metal shaders on WebGPU, and `Cold Boot` boots unmodified Apple XNU from instruction 0.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
