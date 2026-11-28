# kido-wasm

Clean-room, Apache-2.0 full-system ARMv8-A (AArch64) emulator and WebAssembly VMM written in Rust, designed to run Darwin (XNU) and Linux guests both natively and inside a browser.

## Workspace Layout

- `crates/arm64-core` (`kido-arm64-core`): Zero-dependency Rust AArch64 CPU core, A64 decoder/interpreter, Stage-1 MMU (4 KiB, 16 KiB, and 64 KiB granules with software TLB), EL0/EL1 synchronous/IRQ/FIQ exception delivery, exclusives, LSE atomics, ARMv8.3/8.4 RCPC (`LDAPR`/`LDAPUR`/`STLUR`), scalar FP and AdvSIMD (NEON), GICv2 (`GICD`/`GICC`) and GICv3 (`GICD`/`GICR`/`ICC_*_EL1` with Group 0 FIQ and Group 1 IRQ), ARM Generic Timer with `WFI` fast-forward, and PSCI 1.0 over `HVC`.
- `crates/devices` (`kido-devices`): Platform-agnostic machine assembly (`Machine`, `MachineBus`), flat guest RAM, FDT generator (`vm-fdt`), ARM64 Image and initrd loader, PL011 UART, PL031 RTC (virtual clock driven by injected epoch), PCIe ECAM (40-bit PA layout), and Modern VirtIO-PCI (`virtio-blk` over a generic `BlockBackend` trait).
- `crates/cli-runner` (`kido-wasm-cli` / `kido-wasm-run`): Native CLI runner with a non-destructive read-only plus in-memory 4 KiB copy-on-write disk overlay, selectable `--gic v2|v3`, live serial output, scripted console input injection, and execution telemetry.
- `crates/wasm-entry` (`kido-wasm-entry`): `cdylib` crate targeting `wasm32-unknown-unknown` via `wasm-bindgen`, exporting a minimal `Vm` wrapper (`new`, `load_images`, `attach_memory_disk`, `step_batch`, `take_console_output`, `push_console_input`, `pc`, `insn_count`, `is_halted`).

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

Build the WebAssembly artifact:

```sh
cargo build --target wasm32-unknown-unknown --release -p kido-wasm-entry
```

Build and run the native CLI runner:

```sh
cargo build --release -p kido-wasm-cli
./target/release/kido-wasm-run \
  --kernel /path/to/kernel \
  --initrd /path/to/initrd.cpio \
  --disk /path/to/disk.img \
  --memory 512 \
  --boot-args "serial=3" \
  --max-steps 5000000000
```

The CLI runner opens `--disk` read-only and stores all guest writes in an in-memory 4 KiB copy-on-write overlay, so disk images on host storage are never modified.

## Current Status (Milestone 1)

- Pure-Rust AArch64 full-system interpreter and device model compile cleanly to both native targets and `wasm32-unknown-unknown` with zero warnings.
- Boots an unmodified Darwin (`arm64` XNU) kernel image, initrd bootloader, and ext4 root filesystem through EFI handoff, 16 KiB Stage-1 MMU setup, `corecrypto` self-tests, GICv2/GICv3 (Group 0 FIQ timer and Group 1 IRQ SPIs), PCIe ECAM, Modern VirtIO-PCI block storage, ext4 root mount, `dyld`, `launchd[1]`, and an interactive single-user shell.
- Future milestones will add browser Web Worker and OPFS/HTTP Range block storage wiring, interactive xterm.js terminal integration, and interpreter hot-path optimizations.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
