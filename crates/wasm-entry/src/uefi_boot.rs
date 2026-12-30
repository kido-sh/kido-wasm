//! ARM64 UEFI (`QEMU_EFI.fd` / `AAVMF`) staging, boot entrypoints, and `etc/ramfb` export.

use std::sync::Arc;

use kido_devices::virtio::blk::{SyncCallbackDisk, SECTOR_SIZE};
use kido_devices::virtio::input::VirtioInput;
use kido_devices::virtio::rng::VirtioRng;
use kido_devices::{Machine, SmpMachine};
use kido_virtio_net::{VirtioNet, DEFAULT_GUEST_MAC, DEFAULT_NET_PCI_SLOT};

use crate::smp::{clear_smp_machine, register_smp_machine, ActiveMachine};
use crate::{checked_slice, try_with_state, WasmExtraSyncDiskCallbacks};
use kido_devices::memory::PLATFORM_MAX_RAM_SIZE;
use kido_devices::uefi::PFLASH_SIZE_USIZE;

const MAX_UEFI_EXTRA_DISKS: usize = 4;

#[derive(Clone, Copy)]
struct ExtraSyncDiskSpec {
    disk_id: u32,
    total_bytes: u64,
    read_only: bool,
    block_size: u32,
}

#[derive(Default)]
pub(crate) struct UefiStageConfig {
    firmware_bytes: Vec<u8>,
    vars_bytes: Option<Vec<u8>>,
    sync_disk_block_size: u32,
    processor_name: Option<String>,
    extra_disks: Vec<ExtraSyncDiskSpec>,
}

impl UefiStageConfig {
    pub(crate) fn clear(&mut self) {
        self.firmware_bytes.clear();
        self.firmware_bytes.shrink_to_fit();
        self.vars_bytes = None;
        self.sync_disk_block_size = 512;
        self.processor_name = None;
        self.extra_disks.clear();
    }

    pub(crate) fn block_size(&self) -> u32 {
        match self.sync_disk_block_size {
            512 | 1024 | 2048 | 4096 => self.sync_disk_block_size,
            _ => 512,
        }
    }
}

/// Clear staged UEFI firmware, NVRAM vars, and block-size overrides.
#[no_mangle]
pub extern "C" fn vm_uefi_reset() -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.uefi_stage.clear();
        0
    })
}

/// Stage an ARM64 UEFI firmware image (`QEMU_EFI.fd` or `AAVMF_CODE.fd`, up to 64 MiB).
///
/// # Safety
/// `ptr` must be valid for `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn vm_load_uefi_firmware(ptr: *const u8, len: usize) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        if len == 0 {
            return st.set_error("empty UEFI firmware image".to_string());
        }
        match unsafe { checked_slice(ptr, len, PFLASH_SIZE_USIZE) } {
            Ok(s) => {
                st.uefi_stage.firmware_bytes = s.to_vec();
                0
            }
            Err(e) => st.set_error(e.to_string()),
        }
    })
}

/// Stage an optional ARM64 UEFI NVRAM variables image (`AAVMF_VARS.fd`, up to 64 MiB).
///
/// # Safety
/// `ptr` must be valid for `len` readable bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_load_uefi_vars(ptr: *const u8, len: usize) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        if len == 0 {
            st.uefi_stage.vars_bytes = None;
            return 0;
        }
        match unsafe { checked_slice(ptr, len, PFLASH_SIZE_USIZE) } {
            Ok(s) => {
                st.uefi_stage.vars_bytes = Some(s.to_vec());
                0
            }
            Err(e) => st.set_error(e.to_string()),
        }
    })
}

/// Override logical block size (`512`, `1024`, `2048`, `4096`) for the primary UEFI VirtIO-Blk
/// device (use `2048` when booting an ISO9660/El Torito CD-ROM image).
#[no_mangle]
pub extern "C" fn vm_set_uefi_disk_block_size(block_size: u32) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        if !matches!(block_size, 512 | 1024 | 2048 | 4096) {
            return st.set_error(format!("unsupported UEFI disk block_size {block_size}"));
        }
        st.uefi_stage.sync_disk_block_size = block_size;
        0
    })
}

/// Stage an additional UEFI VirtIO-Blk device (for example an OPFS install target disk or
/// secondary `virtio-win.iso`) serviced by `host_extra_disk_*` callbacks.
#[no_mangle]
pub extern "C" fn vm_uefi_add_extra_disk(
    disk_id: u32,
    total_bytes: u64,
    read_only: u32,
    block_size: u32,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        if disk_id == 0 {
            return st.set_error("extra UEFI disk_id must be >= 1".to_string());
        }
        if !matches!(block_size, 512 | 1024 | 2048 | 4096) {
            return st.set_error(format!("unsupported extra UEFI disk block_size {block_size}"));
        }
        let aligned = (total_bytes / SECTOR_SIZE) * SECTOR_SIZE;
        if aligned == 0 {
            return st.set_error("extra UEFI disk size must be at least 512 bytes".to_string());
        }
        if st.uefi_stage.extra_disks.iter().any(|d| d.disk_id == disk_id) {
            return st.set_error(format!("duplicate extra UEFI disk_id {disk_id}"));
        }
        if st.uefi_stage.extra_disks.len() >= MAX_UEFI_EXTRA_DISKS {
            return st.set_error(format!(
                "too many extra UEFI disks (max {MAX_UEFI_EXTRA_DISKS})"
            ));
        }
        st.uefi_stage.extra_disks.push(ExtraSyncDiskSpec {
            disk_id,
            total_bytes: aligned,
            read_only: read_only != 0,
            block_size,
        });
        0
    })
}

/// Stage an optional UTF-8 SMBIOS Type 4 processor version string (e.g.
/// `"Google Chrome 159 (Kido Wasm64)"`) prior to `vm_boot_uefi`.
///
/// # Safety
/// `ptr` must be valid for `len` readable bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_set_uefi_processor_name(ptr: *const u8, len: usize) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        if len == 0 {
            st.uefi_stage.processor_name = None;
            return 0;
        }
        match unsafe { checked_slice(ptr, len, 256) } {
            Ok(s) => {
                let text = String::from_utf8_lossy(s).into_owned();
                st.uefi_stage.processor_name = Some(text);
                0
            }
            Err(e) => st.set_error(e.to_string()),
        }
    })
}

/// Cold-boot an ARM64 UEFI guest (`QEMU_EFI.fd`) with ACPI 6.3, `pflash0`/`pflash1`, `fw_cfg`,
/// `etc/ramfb` UEFI GOP display, VirtIO-Blk, VirtIO-Input (keyboard + tablet), VirtIO-Rng, and
/// optional VirtIO-Net.
///
/// # Safety
/// `rng_seed_ptr` must be valid for `rng_seed_len` readable bytes when `rng_seed_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_boot_uefi(
    ram_mib: u32,
    epoch_secs: f64,
    rng_seed_ptr: *const u8,
    rng_seed_len: usize,
    enable_net: u32,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        clear_smp_machine();
        st.clear_parallel_snapshot_state();
        st.machine = None;
        st.metal_shm = None;
        st.reusable_ram = None;
        st.reusable_metal_shm = None;
        st.console_staging.clear();
        st.wisp_tx_staging.clear();
        st.metal_req_staging.clear();
        st.metal_compile_out.clear();
        st.metal_libraries.clear();
        st.metal_host_checkpoint.clear();
        st.halted = false;
        st.last_exit_code = 0;

        if st.uefi_stage.firmware_bytes.is_empty() {
            return st.set_error(
                "vm_load_uefi_firmware must be called before vm_boot_uefi".to_string(),
            );
        }

        let Some(ram_bytes) = (ram_mib as usize).checked_mul(1024 * 1024) else {
            return st.set_error("ram_mib overflow".to_string());
        };
        if ram_bytes == 0 || ram_bytes > PLATFORM_MAX_RAM_SIZE || ram_bytes > isize::MAX as usize {
            return st.set_error(format!(
                "UEFI ram_mib {ram_mib} out of supported range (max {} MiB)",
                PLATFORM_MAX_RAM_SIZE / (1024 * 1024)
            ));
        }

        let seed_raw = match unsafe { checked_slice(rng_seed_ptr, rng_seed_len, 1024) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let mut seed = [0u8; 32];
        let copy_n = seed_raw.len().min(32);
        seed[..copy_n].copy_from_slice(&seed_raw[..copy_n]);
        if copy_n < 32 {
            let mut state = (epoch_secs as u64) ^ 0x9e37_79b9_7f4a_7c15;
            for chunk in seed[copy_n..].chunks_mut(8) {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let bytes = state.to_le_bytes();
                chunk.copy_from_slice(&bytes[..chunk.len()]);
            }
        }
        let mut rng_seed64 = 0u64;
        for chunk in seed.as_chunks::<8>().0 {
            rng_seed64 ^= u64::from_le_bytes(*chunk);
        }

        let blk_size = st.uefi_stage.block_size();
        let disk_backend = match st.build_disk_backend() {
            Ok(b) => b,
            Err(e) => return st.set_error(e),
        };

        if st.configured_cpus > 1 {
            let smp = match SmpMachine::new(st.configured_cpus, ram_bytes, epoch_secs as i64) {
                Ok(m) => Arc::new(m),
                Err(e) => return st.set_error(e),
            };
            smp.enable_uefi_msi();
            if let Some(b) = disk_backend {
                if let Err(e) = smp.attach_blk_with_block_size(b, blk_size) {
                    return st.set_error(e);
                }
            }
            if enable_net != 0 {
                if let Err(e) = smp.attach_virtio_device(
                    DEFAULT_NET_PCI_SLOT,
                    Box::new(VirtioNet::new(DEFAULT_GUEST_MAC)),
                ) {
                    return st.set_error(e);
                }
            }
            if let Err(e) =
                smp.attach_virtio_device_with_shm(Box::new(VirtioRng::new(rng_seed64)), None)
            {
                return st.set_error(e);
            }
            if let Err(e) =
                smp.attach_virtio_device_with_shm(Box::new(VirtioInput::keyboard()), None)
            {
                return st.set_error(e);
            }
            if let Err(e) = smp.attach_virtio_device_with_shm(Box::new(VirtioInput::tablet()), None)
            {
                return st.set_error(e);
            }
            for extra in &st.uefi_stage.extra_disks {
                let backend = match SyncCallbackDisk::new(
                    WasmExtraSyncDiskCallbacks {
                        disk_id: extra.disk_id,
                    },
                    extra.total_bytes,
                    extra.read_only,
                ) {
                    Ok(d) => d,
                    Err(e) => return st.set_error(e),
                };
                if let Err(e) = smp.attach_blk_with_block_size(Box::new(backend), extra.block_size)
                {
                    return st.set_error(e);
                }
            }
            if let Err(e) = smp.load_uefi_with_processor_name(
                &st.uefi_stage.firmware_bytes,
                st.uefi_stage.vars_bytes.as_deref(),
                seed,
                st.uefi_stage.processor_name.as_deref(),
            ) {
                return st.set_error(e);
            }
            smp.shared.clock.set_wall_clock_enabled(true);
            let _ = register_smp_machine(Arc::clone(&smp));
            st.machine = Some(ActiveMachine::Smp(smp));
            st.uefi_stage.clear();
            return 0;
        }

        let mut machine = match Machine::new(ram_bytes, epoch_secs as i64) {
            Ok(m) => m,
            Err(e) => return st.set_error(e),
        };
        machine.enable_uefi_msi();
        if let Some(b) = disk_backend {
            if let Err(e) = machine.attach_blk_with_block_size(b, blk_size) {
                return st.set_error(e);
            }
        }
        if enable_net != 0 {
            if let Err(e) = machine.attach_virtio_device(
                DEFAULT_NET_PCI_SLOT,
                Box::new(VirtioNet::new(DEFAULT_GUEST_MAC)),
            ) {
                return st.set_error(e);
            }
        }
        if let Err(e) =
            machine.attach_virtio_device_with_shm(Box::new(VirtioRng::new(rng_seed64)), None)
        {
            return st.set_error(e);
        }
        if let Err(e) =
            machine.attach_virtio_device_with_shm(Box::new(VirtioInput::keyboard()), None)
        {
            return st.set_error(e);
        }
        if let Err(e) =
            machine.attach_virtio_device_with_shm(Box::new(VirtioInput::tablet()), None)
        {
            return st.set_error(e);
        }
        for extra in &st.uefi_stage.extra_disks {
            let backend = match SyncCallbackDisk::new(
                WasmExtraSyncDiskCallbacks {
                    disk_id: extra.disk_id,
                },
                extra.total_bytes,
                extra.read_only,
            ) {
                Ok(d) => d,
                Err(e) => return st.set_error(e),
            };
            if let Err(e) = machine.attach_blk_with_block_size(Box::new(backend), extra.block_size)
            {
                return st.set_error(e);
            }
        }
        if let Err(e) = machine.load_uefi_with_processor_name(
            &st.uefi_stage.firmware_bytes,
            st.uefi_stage.vars_bytes.as_deref(),
            seed,
            st.uefi_stage.processor_name.as_deref(),
        ) {
            return st.set_error(e);
        }
        st.machine = Some(ActiveMachine::Single(machine));
        st.uefi_stage.clear();
        0
    })
}

/// Write 8 `u64` descriptors for the active UEFI GOP `etc/ramfb` framebuffer into `out_ptr`:
/// `[enabled, width, height, stride, fourcc, generation, host_ram_ptr, byte_len]`.
/// Returns `1` when active and valid in guest RAM, `0` otherwise.
///
/// # Safety
/// `out_ptr` must be valid for 8 writable `u64` elements (64 bytes).
#[no_mangle]
pub unsafe extern "C" fn vm_ramfb_info(out_ptr: *mut u64) -> u32 {
    if out_ptr.is_null() || (out_ptr as usize).checked_add(64).is_none() {
        return 0;
    }
    let (active, vals) = try_with_state((0u32, [0u64; 8]), |st| {
        let Some(ref machine) = st.machine else {
            return (0, [0u64; 8]);
        };
        let Some((fb, host_ptr, byte_len)) = machine.ramfb_direct_view() else {
            return (0, [0u64; 8]);
        };
        (
            1,
            [
                1,
                fb.width as u64,
                fb.height as u64,
                fb.stride as u64,
                fb.fourcc as u64,
                fb.generation,
                host_ptr as u64,
                byte_len as u64,
            ],
        )
    });
    for (i, v) in vals.into_iter().enumerate() {
        unsafe { out_ptr.add(i).write_unaligned(v) };
    }
    active
}
