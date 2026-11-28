use std::alloc::{alloc, dealloc, Layout};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::slice;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use kido_arm64_core::ExitReason;
use kido_devices::memory::PLATFORM_MAX_RAM_SIZE;
use kido_devices::pci::{NullShmBarBackend, SharedMemoryRegion, ShmBarConfig};
use kido_devices::virtio::blk::{BlockBackend, BlockError};
use kido_devices::Machine;
use kido_metal_wgsl::{
    compile_metallib_kernel_to_wgsl, list_metallib_compute_kernels, CompileOptions,
    FunctionConstantValue,
};
use kido_snapshot::disk_pack::{
    validate_chunked_disk_params, ChunkCompression, ChunkFetcher, ChunkedDisk, ChunkedDiskCounters,
};
use kido_snapshot::{decompress_gzip_bounded, restore_snapshot_with_metal};
use kido_virtio_metal::{
    DeviceCaps, VirtioMetal, DEFAULT_METAL_PCI_SLOT, DEFAULT_METAL_SHM_MIB, KMTL_MAX_OUT_PAYLOAD,
};
use kido_virtio_net::{VirtioNet, DEFAULT_GUEST_MAC, DEFAULT_NET_PCI_SLOT};

const MAX_COLD_INITRD_BYTES: usize = 128 * 1024 * 1024;
const MAX_FFI_SLICE_LEN: usize = 512 * 1024 * 1024;
const MAX_WISP_FFI_FRAME_BYTES: usize = 65_536;
const MAX_METALLIB_FFI_BYTES: usize = 32 * 1024 * 1024;
const MAX_METAL_CONSTS_FFI_BYTES: usize = 64 * 1024;
const MAX_METAL_SHM_MIB: usize = 256;
const MIN_METAL_SHM_MIB: usize = 16;

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" {
    /// Synchronously fetch compressed chunk `chunk_idx` into Wasm linear memory.
    /// Returns bytes written (`>= 0`), or negative error code on failure.
    fn host_fetch_disk_chunk(chunk_idx: u32, dst_ptr: *mut u8, dst_cap: u32) -> i32;
}

#[cfg(not(target_arch = "wasm32"))]
unsafe fn host_fetch_disk_chunk(_chunk_idx: u32, _dst_ptr: *mut u8, _dst_cap: u32) -> i32 {
    -1
}

/// Validate a raw FFI byte slice pointer and length before constructing `&[u8]`.
///
/// # Safety
/// Caller must guarantee `ptr` points to `len` valid readable bytes when `len > 0`.
unsafe fn checked_slice<'a>(
    ptr: *const u8,
    len: usize,
    max_len: usize,
) -> Result<&'a [u8], &'static str> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err("null FFI buffer pointer");
    }
    if len > max_len || len > isize::MAX as usize {
        return Err("FFI buffer length exceeds limit");
    }
    if (ptr as usize).checked_add(len).is_none() {
        return Err("FFI buffer pointer + length overflow");
    }
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

struct WasmChunkFetcher;

impl ChunkFetcher for WasmChunkFetcher {
    fn fetch_chunk(&mut self, chunk_idx: u32, dst: &mut [u8]) -> Result<usize, BlockError> {
        let cap_i32 = i32::try_from(dst.len()).map_err(|_| BlockError::Io)?;
        let n = unsafe { host_fetch_disk_chunk(chunk_idx, dst.as_mut_ptr(), cap_i32 as u32) };
        if n < 0 {
            return Err(BlockError::Io);
        }
        let n_usize = n as usize;
        if n_usize > dst.len() {
            return Err(BlockError::Io);
        }
        Ok(n_usize)
    }
}

struct DiskConfig {
    total_bytes: u64,
    chunk_size: usize,
    compression: ChunkCompression,
    present_bitmap: Vec<u8>,
}

struct MetalConfig {
    enabled: bool,
    caps: DeviceCaps,
    shm_bytes: usize,
}

struct RuntimeState {
    disk_cfg: Option<DiskConfig>,
    metal_cfg: Option<MetalConfig>,
    counters: Option<Arc<ChunkedDiskCounters>>,
    machine: Option<Machine>,
    metal_shm: Option<SharedMemoryRegion>,
    last_exit_code: u64,
    halted: bool,
    console_staging: Vec<u8>,
    wisp_tx_staging: Vec<u8>,
    metal_req_staging: Vec<u8>,
    metal_compile_out: Vec<u8>,
    last_error: String,
}

impl RuntimeState {
    fn new() -> Self {
        Self {
            disk_cfg: None,
            metal_cfg: None,
            counters: None,
            machine: None,
            metal_shm: None,
            last_exit_code: 0,
            halted: false,
            console_staging: Vec::new(),
            wisp_tx_staging: Vec::new(),
            metal_req_staging: Vec::new(),
            metal_compile_out: Vec::new(),
            last_error: String::new(),
        }
    }

    fn set_error(&mut self, msg: String) -> i32 {
        self.last_error = msg;
        -1
    }

    fn build_disk_backend(&mut self) -> Result<Option<Box<dyn BlockBackend>>, String> {
        let Some(ref cfg) = self.disk_cfg else {
            self.counters = None;
            return Ok(None);
        };
        let counters = ChunkedDiskCounters::new();
        let disk = ChunkedDisk::new(
            WasmChunkFetcher,
            cfg.total_bytes,
            cfg.chunk_size,
            cfg.compression,
            cfg.present_bitmap.clone(),
            Arc::clone(&counters),
        )?;
        self.counters = Some(counters);
        Ok(Some(Box::new(disk)))
    }
}

thread_local! {
    static STATE: RefCell<RuntimeState> = RefCell::new(RuntimeState::new());
}

fn try_with_state<R>(default: R, f: impl FnOnce(&mut RuntimeState) -> R) -> R {
    STATE.with(|cell| match cell.try_borrow_mut() {
        Ok(mut guard) => f(&mut guard),
        Err(_) => default,
    })
}

fn exit_reason_code(reason: &ExitReason) -> u64 {
    match reason {
        ExitReason::StepLimit => 0,
        ExitReason::WfiIdle => 1,
        ExitReason::SystemOff => 2,
        ExitReason::SystemReset => 3,
        ExitReason::CpuOff => 4,
        ExitReason::UndefinedInstruction { .. } => 5,
        ExitReason::FaultLoop { .. } => 6,
    }
}

/// Allocate `size` bytes with 8-byte alignment in Wasm linear memory.
#[no_mangle]
pub extern "C" fn wasm_alloc(size: usize) -> *mut u8 {
    let alloc_size = size.max(1);
    if alloc_size > isize::MAX as usize {
        return std::ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(alloc_size, 8) else {
        return std::ptr::null_mut();
    };
    unsafe { alloc(layout) }
}

/// Free a buffer previously allocated by `wasm_alloc`.
///
/// # Safety
/// `ptr` must have been returned by `wasm_alloc(size)` and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn wasm_dealloc(ptr: *mut u8, size: usize) {
    if ptr.is_null() {
        return;
    }
    let alloc_size = size.max(1);
    if alloc_size > isize::MAX as usize {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(alloc_size, 8) {
        unsafe { dealloc(ptr, layout) };
    }
}

#[no_mangle]
pub extern "C" fn vm_last_error_ptr() -> *const u8 {
    try_with_state(std::ptr::null(), |st| st.last_error.as_ptr())
}

#[no_mangle]
pub extern "C" fn vm_last_error_len() -> usize {
    try_with_state(0, |st| st.last_error.len())
}

/// Configure the sparse chunked disk backing future `vm_restore_snapshot` or `vm_cold_boot` calls.
///
/// # Safety
/// `bitmap_ptr` must be valid for `bitmap_len` readable bytes when `bitmap_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_configure_disk(
    total_bytes: u64,
    chunk_size: u32,
    compression: u32,
    bitmap_ptr: *const u8,
    bitmap_len: usize,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        let Ok(comp_u8) = u8::try_from(compression) else {
            return st.set_error(format!("invalid compression id {compression}"));
        };
        let comp = match ChunkCompression::from_u8(comp_u8) {
            Ok(c) => c,
            Err(e) => return st.set_error(e),
        };
        if let Err(e) = validate_chunked_disk_params(total_bytes, chunk_size as usize, bitmap_len) {
            return st.set_error(e);
        }
        let bitmap = match unsafe { checked_slice(bitmap_ptr, bitmap_len, 4 * 1024 * 1024) } {
            Ok(s) => s.to_vec(),
            Err(e) => return st.set_error(e.to_string()),
        };
        st.disk_cfg = Some(DiskConfig {
            total_bytes,
            chunk_size: chunk_size as usize,
            compression: comp,
            present_bitmap: bitmap,
        });
        0
    })
}

/// Configure browser WebGPU VirtIO-Metal capabilities before `vm_restore_snapshot` or `vm_cold_boot`.
///
/// # Safety
/// `name_ptr` must be valid for `name_len` readable bytes when `name_len > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vm_configure_metal(
    enabled: u32,
    name_ptr: *const u8,
    name_len: usize,
    shm_mib: u32,
    max_buffer_bytes: u64,
    max_tg_x: u32,
    max_tg_y: u32,
    max_tg_z: u32,
    max_tg_mem: u32,
    min_buf_align: u32,
    max_workgroups: u32,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        if enabled == 0 {
            st.metal_cfg = Some(MetalConfig {
                enabled: false,
                caps: DeviceCaps::default(),
                shm_bytes: DEFAULT_METAL_SHM_MIB * 1024 * 1024,
            });
            return 0;
        }
        let name_bytes = match unsafe { checked_slice(name_ptr, name_len, 256) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let mut caps = DeviceCaps::default();
        if !name_bytes.is_empty() {
            let Ok(name_str) = std::str::from_utf8(name_bytes) else {
                return st.set_error("metal device name is not valid UTF-8".to_string());
            };
            let cleaned: String = name_str
                .chars()
                .filter(|c| !c.is_control())
                .take(127)
                .collect();
            if !cleaned.is_empty() {
                caps.name = cleaned;
            }
        }
        let clamped_mib = if shm_mib == 0 {
            DEFAULT_METAL_SHM_MIB
        } else {
            (shm_mib as usize).clamp(MIN_METAL_SHM_MIB, MAX_METAL_SHM_MIB)
        };
        let shm_bytes = clamped_mib * 1024 * 1024;
        if max_buffer_bytes > 0 {
            caps.max_buffer_length = max_buffer_bytes;
            caps.recommended_max_working_set_size = max_buffer_bytes;
        } else {
            caps.max_buffer_length = (MAX_METAL_SHM_MIB * 1024 * 1024) as u64;
            caps.recommended_max_working_set_size = caps.max_buffer_length;
        }
        if max_tg_x > 0 {
            caps.max_threads_per_threadgroup[0] = max_tg_x.clamp(1, 1024);
        }
        if max_tg_y > 0 {
            caps.max_threads_per_threadgroup[1] = max_tg_y.clamp(1, 1024);
        }
        if max_tg_z > 0 {
            caps.max_threads_per_threadgroup[2] = max_tg_z.clamp(1, 64);
        }
        if max_tg_mem > 0 {
            caps.max_threadgroup_memory_length = max_tg_mem.clamp(16384, 65536);
        }
        if min_buf_align > 0 {
            caps.min_buffer_offset_alignment = (min_buf_align as u64).clamp(4, 4096);
        }
        if max_workgroups > 0 {
            caps.max_workgroups_per_dimension = max_workgroups;
        }
        st.metal_cfg = Some(MetalConfig {
            enabled: true,
            caps,
            shm_bytes,
        });
        0
    })
}

/// Restore a complete VM from a `KWSN` warm snapshot buffer in linear memory.
///
/// # Safety
/// `snapshot_ptr` must be valid for `snapshot_len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn vm_restore_snapshot(
    snapshot_ptr: *const u8,
    snapshot_len: usize,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.machine = None;
        st.metal_shm = None;
        st.console_staging.clear();
        st.wisp_tx_staging.clear();
        st.metal_req_staging.clear();
        st.metal_compile_out.clear();
        st.halted = false;
        st.last_exit_code = 0;

        if snapshot_len == 0 {
            return st.set_error("empty snapshot buffer".to_string());
        }
        let bytes = match unsafe { checked_slice(snapshot_ptr, snapshot_len, MAX_FFI_SLICE_LEN) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };

        let mut backends = Vec::new();
        match st.build_disk_backend() {
            Ok(Some(b)) => backends.push(b),
            Ok(None) => {}
            Err(e) => return st.set_error(e),
        }

        let metal_enabled = st.metal_cfg.as_ref().is_some_and(|c| c.enabled);
        let metal_caps = st
            .metal_cfg
            .as_ref()
            .map(|c| c.caps.clone())
            .unwrap_or_default();
        let mut restored_shm: Option<SharedMemoryRegion> = None;

        match restore_snapshot_with_metal(bytes, backends, |metal_snap| {
            if metal_enabled {
                let shm_len = usize::try_from(metal_snap.shm_size)
                    .map_err(|_| "snapshot Metal SHM size overflows usize".to_string())?;
                let shm = SharedMemoryRegion::new(shm_len)?;
                let shm_cfg = ShmBarConfig::from_region(&shm)?;
                let dev = VirtioMetal::new_async(shm.clone(), metal_caps.clone());
                restored_shm = Some(shm);
                Ok((Box::new(dev), shm_cfg))
            } else {
                let dev = VirtioMetal::new_unavailable(
                    metal_snap.shm_size,
                    "WebGPU (navigator.gpu) is unavailable in this browser context",
                )?;
                let shm_cfg =
                    ShmBarConfig::new(metal_snap.shm_size, Arc::new(NullShmBarBackend))?;
                Ok((Box::new(dev), shm_cfg))
            }
        }) {
            Ok((machine, _hdr)) => {
                st.machine = Some(machine);
                st.metal_shm = restored_shm;
                0
            }
            Err(e) => st.set_error(e),
        }
    })
}

/// Cold-boot a fresh VM from an ARM64 kernel image, optional initrd (raw or gzipped), and boot args.
///
/// # Safety
/// All non-zero-length pointer/length pairs must point to valid readable linear memory.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vm_cold_boot(
    ram_mib: u32,
    epoch_secs: f64,
    kernel_ptr: *const u8,
    kernel_len: usize,
    initrd_ptr: *const u8,
    initrd_len: usize,
    initrd_is_gzip: u32,
    boot_args_ptr: *const u8,
    boot_args_len: usize,
    rng_seed_ptr: *const u8,
    rng_seed_len: usize,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.machine = None;
        st.metal_shm = None;
        st.console_staging.clear();
        st.wisp_tx_staging.clear();
        st.metal_req_staging.clear();
        st.metal_compile_out.clear();
        st.halted = false;
        st.last_exit_code = 0;

        let Some(ram_bytes) = (ram_mib as usize).checked_mul(1024 * 1024) else {
            return st.set_error("ram_mib overflow".to_string());
        };
        if ram_bytes == 0
            || ram_bytes > PLATFORM_MAX_RAM_SIZE
            || ram_bytes > isize::MAX as usize
        {
            return st.set_error(format!(
                "ram_mib {ram_mib} out of supported range (max {} MiB)",
                PLATFORM_MAX_RAM_SIZE / (1024 * 1024)
            ));
        }

        if kernel_len == 0 {
            return st.set_error("empty kernel image".to_string());
        }
        let kernel = match unsafe { checked_slice(kernel_ptr, kernel_len, 64 * 1024 * 1024) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let raw_initrd =
            match unsafe { checked_slice(initrd_ptr, initrd_len, MAX_COLD_INITRD_BYTES) } {
                Ok(s) => s,
                Err(e) => return st.set_error(e.to_string()),
            };
        let decompressed_initrd;
        let initrd: &[u8] = if initrd_is_gzip != 0 && !raw_initrd.is_empty() {
            match decompress_gzip_bounded(raw_initrd, MAX_COLD_INITRD_BYTES) {
                Ok(v) => {
                    decompressed_initrd = v;
                    &decompressed_initrd
                }
                Err(e) => return st.set_error(e),
            }
        } else {
            raw_initrd
        };
        let boot_args_raw = match unsafe { checked_slice(boot_args_ptr, boot_args_len, 4096) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let boot_args = match std::str::from_utf8(boot_args_raw) {
            Ok(s) => s,
            Err(_) => return st.set_error("boot_args is not valid UTF-8".to_string()),
        };
        let seed_raw = match unsafe { checked_slice(rng_seed_ptr, rng_seed_len, 1024) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let mut seed = [0u8; 32];
        let n = seed_raw.len().min(32);
        seed[..n].copy_from_slice(&seed_raw[..n]);

        let mut machine = match Machine::new(ram_bytes, epoch_secs as i64) {
            Ok(m) => m,
            Err(e) => return st.set_error(e),
        };
        match st.build_disk_backend() {
            Ok(Some(b)) => {
                if let Err(e) = machine.attach_blk(b) {
                    return st.set_error(e);
                }
            }
            Ok(None) => {}
            Err(e) => return st.set_error(e),
        }
        if let Err(e) = machine.attach_virtio_device(
            DEFAULT_NET_PCI_SLOT,
            Box::new(VirtioNet::new(DEFAULT_GUEST_MAC)),
        ) {
            return st.set_error(e);
        }
        let mut attached_shm: Option<SharedMemoryRegion> = None;
        if let Some(ref mcfg) = st.metal_cfg {
            if mcfg.enabled {
                let shm = match SharedMemoryRegion::new(mcfg.shm_bytes) {
                    Ok(s) => s,
                    Err(e) => return st.set_error(e),
                };
                let shm_cfg = match ShmBarConfig::from_region(&shm) {
                    Ok(c) => c,
                    Err(e) => return st.set_error(e),
                };
                let metal = VirtioMetal::new_async(shm.clone(), mcfg.caps.clone());
                if let Err(e) = machine.attach_virtio_device_at_with_shm(
                    DEFAULT_METAL_PCI_SLOT,
                    Box::new(metal),
                    Some(shm_cfg),
                ) {
                    return st.set_error(e);
                }
                attached_shm = Some(shm);
            }
        }
        if let Err(e) = machine.load_images(kernel, initrd, boot_args, seed) {
            return st.set_error(e);
        }
        st.machine = Some(machine);
        st.metal_shm = attached_shm;
        0
    })
}

#[no_mangle]
pub extern "C" fn vm_step_batch(max_insns: u32) -> u32 {
    try_with_state(0, |st| {
        let Some(ref mut machine) = st.machine else {
            return 0;
        };
        let out = machine.step_batch(max_insns as u64);
        st.last_exit_code = exit_reason_code(&out.reason);
        if !matches!(out.reason, ExitReason::StepLimit | ExitReason::WfiIdle) {
            st.halted = true;
        }
        out.executed as u32
    })
}

/// Drain PL011 TX bytes into the staging buffer and return the byte length.
#[no_mangle]
pub extern "C" fn vm_drain_console() -> usize {
    try_with_state(0, |st| {
        let Some(ref mut machine) = st.machine else {
            st.console_staging.clear();
            return 0;
        };
        st.console_staging = machine.take_console_output();
        st.console_staging.len()
    })
}

/// Pointer to the most recently drained PL011 TX bytes (valid until next `vm_drain_console`).
#[no_mangle]
pub extern "C" fn vm_console_ptr() -> *const u8 {
    try_with_state(std::ptr::null(), |st| st.console_staging.as_ptr())
}

/// Push keyboard/console RX bytes into the VM's PL011 UART.
///
/// # Safety
/// `ptr` must be valid for `len` readable bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_push_console_input(ptr: *const u8, len: usize) {
    let Ok(bytes) = (unsafe { checked_slice(ptr, len, 65_536) }) else {
        return;
    };
    if bytes.is_empty() {
        return;
    }
    try_with_state((), |st| {
        if let Some(ref mut machine) = st.machine {
            machine.push_console_input(bytes);
        }
    });
}

/// Write 8 `u64` telemetry counters into `out_ptr`:
/// `[pc, insn_count, exit_reason, halted, fetched_chunks, fetched_bytes, dirty_blocks, ram_size]`.
///
/// # Safety
/// `out_ptr` must be valid for 8 writable `u64` elements (64 bytes).
#[no_mangle]
pub unsafe extern "C" fn vm_stats(out_ptr: *mut u64) {
    if out_ptr.is_null() || (out_ptr as usize).checked_add(64).is_none() {
        return;
    }
    let vals = try_with_state([0u64; 8], |st| {
        let (pc, insn_count, ram_size) = match st.machine {
            Some(ref m) => (m.cpu.pc, m.cpu.insn_count, m.bus.ram.len() as u64),
            None => (0, 0, 0),
        };
        let (fetched_chunks, fetched_bytes, dirty_blocks) = match st.counters {
            Some(ref c) => (
                c.fetched_chunks.load(Ordering::Relaxed),
                c.fetched_bytes.load(Ordering::Relaxed),
                c.dirty_blocks.load(Ordering::Relaxed),
            ),
            None => (0, 0, 0),
        };
        [
            pc,
            insn_count,
            st.last_exit_code,
            u64::from(st.halted),
            fetched_chunks,
            fetched_bytes,
            dirty_blocks,
            ram_size,
        ]
    });
    for (i, v) in vals.into_iter().enumerate() {
        unsafe { out_ptr.add(i).write_unaligned(v) };
    }
}

/// Notify the VirtIO-Net Wisp bridge that the host WebSocket is connected (`1`) or disconnected (`0`).
#[no_mangle]
pub extern "C" fn vm_net_set_connected(connected: u32) {
    try_with_state((), |st| {
        if let Some(ref mut machine) = st.machine {
            machine.set_wisp_connected(connected != 0);
        }
    });
}

/// Advance VirtIO-Net timers and pump pending RX frames into guest memory.
#[no_mangle]
pub extern "C" fn vm_net_poll(now_ms: f64) {
    let clamped = if now_ms.is_finite() && now_ms > 0.0 {
        now_ms.min(u64::MAX as f64) as u64
    } else {
        0
    };
    try_with_state((), |st| {
        if let Some(ref mut machine) = st.machine {
            machine.poll_network(clamped);
        }
    });
}

/// Drain the next outbound Wisp v1 binary frame into the staging buffer and return its byte length.
#[no_mangle]
pub extern "C" fn vm_net_drain_wisp() -> usize {
    try_with_state(0, |st| {
        let Some(ref mut machine) = st.machine else {
            st.wisp_tx_staging.clear();
            return 0;
        };
        match machine.drain_wisp_tx_frame() {
            Some(frame) => {
                st.wisp_tx_staging = frame;
                st.wisp_tx_staging.len()
            }
            None => {
                st.wisp_tx_staging.clear();
                0
            }
        }
    })
}

/// Pointer to the most recently drained Wisp TX frame (valid until the next `vm_net_drain_wisp`).
#[no_mangle]
pub extern "C" fn vm_net_wisp_ptr() -> *const u8 {
    try_with_state(std::ptr::null(), |st| st.wisp_tx_staging.as_ptr())
}

/// Push an inbound Wisp v1 binary frame from the host WebSocket into VirtIO-Net.
///
/// # Safety
/// `ptr` must be valid for `len` readable bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_net_push_wisp(ptr: *const u8, len: usize) {
    let Ok(bytes) = (unsafe { checked_slice(ptr, len, MAX_WISP_FFI_FRAME_BYTES) }) else {
        return;
    };
    if bytes.is_empty() {
        return;
    }
    try_with_state((), |st| {
        if let Some(ref mut machine) = st.machine {
            machine.push_wisp_rx_frame(bytes);
        }
    });
}

/// Return remaining downlink buffer room in bytes for an active Wisp stream, or `-1` if closed.
#[no_mangle]
pub extern "C" fn vm_net_stream_rx_room(stream_id: u32) -> i32 {
    try_with_state(-1, |st| {
        let Some(ref machine) = st.machine else {
            return -1;
        };
        match machine.wisp_stream_rx_room(stream_id) {
            Some(room) => i32::try_from(room).unwrap_or(i32::MAX),
            None => -1,
        }
    })
}

/// Return pointer to the VirtIO-Metal 64-bit SHM BAR4 backing memory in Wasm linear memory.
/// Returns null if VirtIO-Metal WebGPU SHM is not active.
#[no_mangle]
pub extern "C" fn vm_metal_shm_ptr() -> *mut u8 {
    try_with_state(std::ptr::null_mut(), |st| {
        st.metal_shm
            .as_ref()
            // SAFETY: Wasm linear memory is single-threaded; JS reads/writes the SHM view
            // strictly between Wasm exports and re-fetches it before/after every `await`.
            .map_or(std::ptr::null_mut(), |s| unsafe { s.raw_ptr() })
    })
}

/// Return byte length of the VirtIO-Metal 64-bit SHM BAR4 backing memory.
#[no_mangle]
pub extern "C" fn vm_metal_shm_len() -> usize {
    try_with_state(0, |st| {
        st.metal_shm
            .as_ref()
            .map_or(0, |s| usize::try_from(s.size()).unwrap_or(0))
    })
}

/// Return the current VirtIO-Metal reset generation counter so JS can reset its WebGPU bridge.
#[no_mangle]
pub extern "C" fn vm_metal_reset_gen() -> u64 {
    try_with_state(0, |st| {
        st.machine.as_ref().map_or(0, Machine::metal_reset_gen)
    })
}

/// Return `1` if VirtIO-Metal has a pending async host-delegated request waiting for JS WebGPU.
#[no_mangle]
pub extern "C" fn vm_metal_has_pending_req() -> u32 {
    try_with_state(0, |st| {
        u32::from(st.machine.as_ref().is_some_and(Machine::has_pending_metal_req))
    })
}

/// Pop the next pending async VirtIO-Metal host request into the staging buffer and return its byte length.
#[no_mangle]
pub extern "C" fn vm_metal_take_req() -> usize {
    try_with_state(0, |st| {
        let Some(ref mut machine) = st.machine else {
            st.metal_req_staging.clear();
            return 0;
        };
        match machine.take_metal_req() {
            Some(req) => {
                st.metal_req_staging = req;
                st.metal_req_staging.len()
            }
            None => {
                st.metal_req_staging.clear();
                0
            }
        }
    })
}

/// Pointer to the most recently popped VirtIO-Metal host request (valid until next `vm_metal_take_req`).
#[no_mangle]
pub extern "C" fn vm_metal_req_ptr() -> *const u8 {
    try_with_state(std::ptr::null(), |st| st.metal_req_staging.as_ptr())
}

/// Complete an async VirtIO-Metal host request, writing the VQ0 used descriptor and asserting PCI INTx IRQ.
///
/// # Safety
/// `extra_ptr` must be valid for `extra_len` readable bytes when `extra_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_metal_complete_req(
    req_id: u64,
    status: i32,
    arg0: u64,
    arg1: u64,
    extra_ptr: *const u8,
    extra_len: usize,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        let extra = match unsafe { checked_slice(extra_ptr, extra_len, KMTL_MAX_OUT_PAYLOAD) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let Some(ref mut machine) = st.machine else {
            return st.set_error("no active VM instance".to_string());
        };
        match machine.complete_metal_req(req_id, status, arg0, arg1, extra) {
            Ok(()) => 0,
            Err(e) => st.set_error(e),
        }
    })
}

fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn parse_wasm_function_constants(
    raw: &[u8],
) -> Result<BTreeMap<u32, FunctionConstantValue>, String> {
    let mut map = BTreeMap::new();
    if raw.is_empty() {
        return Ok(map);
    }
    if raw.len() < 4 {
        return Err("truncated function constants header".to_string());
    }
    let count = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
    if count > 256 {
        return Err("too many function constants".to_string());
    }
    let mut pos = 4usize;
    for _ in 0..count {
        if raw.len().saturating_sub(pos) < 12 {
            return Err("truncated function constant entry".to_string());
        }
        let index = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap());
        let data_type = u32::from_le_bytes(raw[pos + 4..pos + 8].try_into().unwrap());
        let val_len = u32::from_le_bytes(raw[pos + 8..pos + 12].try_into().unwrap()) as usize;
        pos += 12;
        if val_len > raw.len().saturating_sub(pos) {
            return Err("truncated function constant value".to_string());
        }
        let val = &raw[pos..pos + val_len];
        pos += val_len;
        let parsed = match data_type {
            // MTLDataTypeBool (53)
            53 if val.len() == 1 => FunctionConstantValue::Bool(val[0] != 0),
            // MTLDataTypeFloat (3)
            3 if val.len() == 4 => FunctionConstantValue::F32(f32::from_le_bytes([
                val[0], val[1], val[2], val[3],
            ])),
            // MTLDataTypeInt (29)
            29 if val.len() == 4 => FunctionConstantValue::I32(i32::from_le_bytes([
                val[0], val[1], val[2], val[3],
            ])),
            // MTLDataTypeUInt (33)
            33 if val.len() == 4 => FunctionConstantValue::U32(u32::from_le_bytes([
                val[0], val[1], val[2], val[3],
            ])),
            // MTLDataTypeShort (37)
            37 if val.len() == 2 => {
                FunctionConstantValue::I32(i16::from_le_bytes([val[0], val[1]]) as i32)
            }
            // MTLDataTypeUShort (41)
            41 if val.len() == 2 => {
                FunctionConstantValue::U32(u16::from_le_bytes([val[0], val[1]]) as u32)
            }
            // MTLDataTypeChar (45)
            45 if val.len() == 1 => FunctionConstantValue::I32((val[0] as i8) as i32),
            // MTLDataTypeUChar (49)
            49 if val.len() == 1 => FunctionConstantValue::U32(val[0] as u32),
            _ => {
                return Err(format!(
                    "unsupported function constant data_type={data_type} len={}",
                    val.len()
                ));
            }
        };
        map.insert(index, parsed);
    }
    Ok(map)
}

/// List all compute kernel names inside an Apple `.metallib` as NUL-separated UTF-8 bytes.
/// Returns byte length (`>= 0`) stored in `vm_metal_compile_out_ptr()`, or `-1` on error.
///
/// # Safety
/// `data_ptr` must be valid for `data_len` readable bytes when `data_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_metal_list_metallib_kernels(
    data_ptr: *const u8,
    data_len: usize,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.metal_compile_out.clear();
        if data_len == 0 {
            return st.set_error("empty metallib payload".to_string());
        }
        let data = match unsafe { checked_slice(data_ptr, data_len, MAX_METALLIB_FFI_BYTES) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let names = match list_metallib_compute_kernels(data) {
            Ok(n) => n,
            Err(e) => return st.set_error(e.to_string()),
        };
        let mut out = Vec::new();
        for name in names {
            if name.is_empty() || out.len().saturating_add(name.len() + 1) > KMTL_MAX_OUT_PAYLOAD {
                break;
            }
            out.extend_from_slice(name.as_bytes());
            out.push(0);
        }
        let Ok(len_i32) = i32::try_from(out.len()) else {
            return st.set_error("kernel name list exceeds i32".to_string());
        };
        st.metal_compile_out = out;
        len_i32
    })
}

/// Translate an Apple `.metallib` compute kernel to validated WebGPU WGSL + JSON metadata via `air2naga`.
/// Returns JSON byte length (`>= 0`) stored in `vm_metal_compile_out_ptr()`, or `-1` on error.
///
/// # Safety
/// All non-zero-length pointer/length pairs must point to valid readable linear memory.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vm_metal_compile_metallib(
    data_ptr: *const u8,
    data_len: usize,
    name_ptr: *const u8,
    name_len: usize,
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
    consts_ptr: *const u8,
    consts_len: usize,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.metal_compile_out.clear();
        if data_len == 0 || name_len == 0 {
            return st.set_error("empty metallib or kernel name".to_string());
        }
        if wg_x == 0
            || wg_y == 0
            || wg_z == 0
            || wg_x > 1024
            || wg_y > 1024
            || wg_z > 64
            || (wg_x as u64)
                .saturating_mul(wg_y as u64)
                .saturating_mul(wg_z as u64)
                > 1024
        {
            return st.set_error("workgroup size dimensions out of valid range".to_string());
        }
        let data = match unsafe { checked_slice(data_ptr, data_len, MAX_METALLIB_FFI_BYTES) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let name_bytes = match unsafe { checked_slice(name_ptr, name_len, 256) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let Ok(name) = std::str::from_utf8(name_bytes) else {
            return st.set_error("kernel name is not valid UTF-8".to_string());
        };
        let consts_raw =
            match unsafe { checked_slice(consts_ptr, consts_len, MAX_METAL_CONSTS_FFI_BYTES) } {
                Ok(s) => s,
                Err(e) => return st.set_error(e.to_string()),
            };
        let function_constants = match parse_wasm_function_constants(consts_raw) {
            Ok(m) => m,
            Err(e) => return st.set_error(e),
        };
        let opts = CompileOptions {
            workgroup_size: [wg_x, wg_y, wg_z],
            function_constants,
            ..Default::default()
        };
        let compiled = match compile_metallib_kernel_to_wgsl(data, name, &opts) {
            Ok(c) => c,
            Err(e) => return st.set_error(e.to_string()),
        };

        let mut json = String::with_capacity(compiled.wgsl.len() + 256);
        json.push_str("{\"entryPoint\":");
        push_json_escaped(&mut json, &compiled.entry_point);
        let _ = write!(
            json,
            ",\"workgroupSize\":[{},{},{}],\"bindings\":[",
            compiled.workgroup_size[0], compiled.workgroup_size[1], compiled.workgroup_size[2]
        );
        for (i, b) in compiled.bindings.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            let _ = write!(
                json,
                "{{\"group\":{},\"binding\":{},\"readOnly\":{},\"atomic\":{}}}",
                b.group, b.binding, b.read_only, b.atomic
            );
        }
        json.push_str("],\"wgsl\":");
        push_json_escaped(&mut json, &compiled.wgsl);
        json.push('}');

        let bytes = json.into_bytes();
        let Ok(len_i32) = i32::try_from(bytes.len()) else {
            return st.set_error("compiled JSON exceeds i32".to_string());
        };
        st.metal_compile_out = bytes;
        len_i32
    })
}

/// Pointer to output from `vm_metal_list_metallib_kernels` or `vm_metal_compile_metallib`.
#[no_mangle]
pub extern "C" fn vm_metal_compile_out_ptr() -> *const u8 {
    try_with_state(std::ptr::null(), |st| st.metal_compile_out.as_ptr())
}

/// Destroy the current VM instance and release guest RAM.
#[no_mangle]
pub extern "C" fn vm_destroy() {
    try_with_state((), |st| {
        st.machine = None;
        st.metal_shm = None;
        st.counters = None;
        st.console_staging.clear();
        st.wisp_tx_staging.clear();
        st.metal_req_staging.clear();
        st.metal_compile_out.clear();
        st.halted = false;
        st.last_exit_code = 0;
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE_METALLIB: &[u8] =
        include_bytes!("../../metal-wgsl/tests/fixtures/real_apple_kernels.metallib");

    #[test]
    fn wasm_entry_lists_and_compiles_real_metallib() {
        let len = unsafe {
            vm_metal_list_metallib_kernels(FIXTURE_METALLIB.as_ptr(), FIXTURE_METALLIB.len())
        };
        assert!(len > 0, "expected kernel list bytes");
        let ptr = vm_metal_compile_out_ptr();
        let raw = unsafe { slice::from_raw_parts(ptr, len as usize) };
        let names: Vec<&str> = raw
            .split(|&b| b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| std::str::from_utf8(s).unwrap())
            .collect();
        assert!(!names.is_empty(), "expected at least one compute kernel");

        let first = names[0];
        let json_len = unsafe {
            vm_metal_compile_metallib(
                FIXTURE_METALLIB.as_ptr(),
                FIXTURE_METALLIB.len(),
                first.as_ptr(),
                first.len(),
                16,
                1,
                1,
                std::ptr::null(),
                0,
            )
        };
        assert!(json_len > 0, "expected compiled WGSL JSON");
        let json_ptr = vm_metal_compile_out_ptr();
        let json = std::str::from_utf8(unsafe { slice::from_raw_parts(json_ptr, json_len as usize) })
            .unwrap();
        assert!(json.contains("\"entryPoint\":"));
        assert!(json.contains("\"wgsl\":"));
        assert!(json.contains("@compute"));
    }

    #[test]
    fn wasm_entry_rejects_malformed_metallib_and_invalid_config() {
        let bad = b"not-a-metallib";
        let rc = unsafe { vm_metal_list_metallib_kernels(bad.as_ptr(), bad.len()) };
        assert_eq!(rc, -1);

        let name = b"foo";
        let rc = unsafe {
            vm_metal_compile_metallib(
                FIXTURE_METALLIB.as_ptr(),
                FIXTURE_METALLIB.len(),
                name.as_ptr(),
                name.len(),
                0,
                1,
                1,
                std::ptr::null(),
                0,
            )
        };
        assert_eq!(rc, -1);

        // Configure Metal rejects invalid UTF-8 device name.
        let bad_utf8: [u8; 2] = [0xff, 0xfe];
        let rc = unsafe {
            vm_configure_metal(
                1,
                bad_utf8.as_ptr(),
                bad_utf8.len(),
                64,
                64 * 1024 * 1024,
                256,
                256,
                64,
                32768,
                32,
                65535,
            )
        };
        assert_eq!(rc, -1);

        let adapter = b"Test Adapter";
        let rc = unsafe {
            vm_configure_metal(
                1,
                adapter.as_ptr(),
                adapter.len(),
                64,
                64 * 1024 * 1024,
                256,
                256,
                64,
                32768,
                32,
                65535,
            )
        };
        assert_eq!(rc, 0);
    }
}
