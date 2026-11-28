# kido-wasm

Clean-room, Apache-2.0 full-system ARMv8-A (AArch64) emulator and WebAssembly VMM written in Rust, designed to run Darwin (XNU) and Linux guests both natively and inside a browser.

## Workspace Layout

- `crates/arm64-core` (`kido-arm64-core`): Zero-dependency Rust AArch64 CPU core, A64 decoder/interpreter, Stage-1 MMU (4 KiB, 16 KiB, and 64 KiB granules with software TLB), EL0/EL1 synchronous/IRQ/FIQ exception delivery, exclusives, LSE atomics, ARMv8.3/8.4 RCPC (`LDAPR`/`LDAPUR`/`STLUR`), scalar FP and AdvSIMD (NEON), GICv2 (`GICD`/`GICC`) and GICv3 (`GICD`/`GICR`/`ICC_*_EL1` with Group 0 FIQ and Group 1 IRQ), ARM Generic Timer with `WFI` fast-forward, PSCI 1.0 over `HVC`, and full CPU/GIC/Timer state snapshots.
- `crates/devices` (`kido-devices`): Platform-agnostic machine assembly (`Machine`, `MachineBus`), flat guest RAM, FDT generator (`vm-fdt`), ARM64 Image and initrd loader, PL011 UART, PL031 RTC, PCIe ECAM (40-bit PA layout), Modern VirtIO-PCI (`virtio-blk` over a generic `BlockBackend` trait with copy-on-write dirty block snapshot hooks), and full device state snapshots.
- `crates/snapshot` (`kido-snapshot`): Versioned, dual-CRC32-checksummed binary warm-boot snapshot format (`KWSN`) with sparse 4 KiB RAM page bitmap and streaming pure-Rust compression (`deflate`, `lz4`, `raw`), plus sparse chunked disk packing (`disk.manifest.json` + non-zero 256 KiB compressed chunks) and an on-demand `ChunkedDisk` `BlockBackend` with 4 KiB copy-on-write dirty overlay.
- `crates/cli-runner` (`kido-wasm-cli` / `kido-wasm-run`): Native CLI runner supporting cold boot, `--save-snapshot` / `--snapshot-wait`, sub-200ms `--restore-snapshot` over raw or packed disks, and `--pack-disk` for browser asset generation.
- `crates/wasm-entry` (`kido-wasm-entry`): Raw `extern "C"` ABI WebAssembly `cdylib` targeting `wasm32-unknown-unknown` with zero `wasm-bindgen-cli` dependency, supporting warm snapshot restore, cold boot from instruction 0, and synchronous on-demand disk chunk fetching inside a browser Web Worker.
- `web/`: Cloudflare Pages ready dark-themed browser playground (`play.kido.sh`) powered by `ghostty-web` (MIT `libghostty` VT100/Wasm terminal), OPFS snapshot caching, COOP/COEP/CORP isolation headers, Instant warm-snapshot boot, and Cold Boot mode.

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

## Build and Test

Run unit tests and lint checks:

```sh
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

Build the native CLI runner and WebAssembly module:

```sh
cargo build --release -p kido-wasm-cli
cargo build --target wasm32-unknown-unknown --release -p kido-wasm-entry
```

## Warm Snapshots and Sparse Disk Packing

Capture a warm snapshot at the Darwin shell prompt and pack the sparse 8 GiB root disk:

```sh
./scripts/build-demo-assets.sh --image-dir ~/.kido/images/darwin/latest --out-dir ./demo-assets
```

Restore natively in under 200 ms without cold-booting XNU:

```sh
./target/release/kido-wasm-run \
  --restore-snapshot ./demo-assets/snapshot.kwsn \
  --packed-disk ./demo-assets \
  --max-steps 500000000 \
  --input-send "uname -a; id; ls /\r"
```

## Browser Playground (`web/`)

Build the static bundle (`web/dist/`, deployable directly to Cloudflare Pages with `_headers`):

```sh
cd web
npm install
npm run build
```

Serve locally with `COOP`/`COEP`/`CORP` isolation headers and local demo assets:

```sh
python3 scripts/serve-local.py --root web/dist --assets ./demo-assets --port 8080
```

Open `http://127.0.0.1:8080/` in Chrome, Safari, or Firefox. Instant mode restores the warm snapshot straight into `# `, while the `Cold Boot` button boots unmodified Apple XNU from instruction 0.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
