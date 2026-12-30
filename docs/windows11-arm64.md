# Windows 11 ARM64 in the Browser (BYO Image Guide)

Live entrypoint: **https://play.kido.sh/win11**

`kido-wasm` runs full ARM64 Windows 11 inside Chrome using WebAssembly Memory64 (`Wasm64`), `SharedArrayBuffer` multi-core SMP (up to 8 vCPUs), dynamic AArch64-to-Wasm JIT compilation (`kirito`), EDK2 ARM64 UEFI + ACPI 6.3, `ramfb` GOP display, VirtIO-Blk over OPFS, VirtIO-Input, and VirtIO-Net over Wisp.

Windows images are never hosted or uploaded. You bring your own local `.iso` or `.img` file, and all disk reads and writes stay inside your browser's local Origin Private File System (OPFS).

## Compatibility and Requirements

- **Tested guest OS**: Windows 11 Pro ARM64 (Version 26H2, Build 26300). Earlier Windows 11 ARM64 builds should work, but are not guaranteed.
- **Browser**: Desktop Chrome (or Chromium-based browser) with WebAssembly Memory64 (`Wasm64`), `SharedArrayBuffer` (COOP/COEP), and OPFS `FileSystemSyncAccessHandle`.
- **Host RAM**: 16 GB or more recommended when allocating 8 GB to the guest VM.
- **Local storage**: Enough free disk space for a sparse OPFS virtual disk (typically 18 to 32 GB once Windows is installed).

## What You Need to Download

`kido-wasm` automatically fetches BSD-licensed EDK2 ARM64 UEFI firmware (`AAVMF_CODE_*.fd` and `AAVMF_VARS_*.fd`) matching your chosen display resolution. Download the following two files yourself:

1. **Windows 11 ARM64 ISO** from Microsoft:
   https://www.microsoft.com/en-us/software-download/windows11arm64
2. **Fedora `virtio-win.iso`** (signed ARM64 `viostor` storage and `NetKVM` network drivers, required when installing from an `.iso`):
   https://fedorapeople.org/groups/virt/virtio-win/direct-downloads/stable-virtio/virtio-win.iso

## Quick Start on play.kido.sh/win11

1. Open **https://play.kido.sh/win11** in Chrome.
2. Verify the top-right badge reads `Wasm64 Ready | SAB ON`.
3. Drop your local **Windows 11 ARM64 `.iso`** (or a pre-installed raw `.img` disk) into the primary dropzone.
4. If installing from an `.iso`, also drop **`virtio-win.iso`** into the secondary VirtIO Drivers dropzone.
5. Choose VM settings:
   - **Guest RAM**: `8 GB (Recommended)` (supports integer `4` to `8 GB`; `4 GB` may run low on memory under multitasking).
   - **vCPUs**: `8` (default matches host core count, capped at `8`).
   - **Display Resolution**: `1280x720 (Default)`, `1920x1080`, or `800x600`.
   - **Network (Wisp)**: Enabled by default for VirtIO-Net TCP access over Wisp.
6. Click **Boot Windows 11**.

## Installing Windows 11 from ISO

1. At the UEFI prompt (`Press any key to boot from CD or DVD...`), click the display canvas and press Space or Enter.
2. Proceed through Windows Setup until the disk selection screen. Because Windows does not include `viostor` in-box, click **Load driver**.
3. Browse to the secondary VirtIO CD-ROM (`virtio-win.iso`) and select the ARM64 storage driver folder:
   `viostor\w11\ARM64`
4. After the 40 GB virtual disk appears, select it and continue installation.
5. During or after OOBE, install the ARM64 network driver from `virtio-win.iso`:
   `NetKVM\w11\ARM64`
   Once installed, Windows receives DHCP (`10.0.2.15`) automatically over the VirtIO-Net Wisp bridge.
6. Your installed Windows disk is persisted locally in OPFS (`win11-byo-disk.img`). Next time you open `/win11`, click **Resume Windows 11** to boot directly from your saved browser disk.

## Display, Cursor, and Mouse Lock

- Moving over the guest screen hides the host cursor so only the guest Windows cursor is visible.
- Use **Lock Mouse** in the top-right bar to confine the pointer inside the guest display (press `Esc` to unlock).
- Entering **Fullscreen** locks the pointer automatically so cursor motion stays inside the Windows desktop.

## Running Locally from Source

Build the Wasm binaries and web bundle:

```sh
bash scripts/build-wasm-smp.sh
cd web && npm ci && npm run build
```

Serve with `COOP`/`COEP`/`CORP` headers and optional local Wisp relay:

```sh
node worker/local-wisp-server.mjs --host 127.0.0.1 --port 8787 \
  --allowed-origins http://127.0.0.1:4173 --allowed-ports 80,443
python3 scripts/serve-local.py --root web/dist --host 127.0.0.1 --port 4173
```

Open `http://127.0.0.1:4173/win11` in Chrome.
