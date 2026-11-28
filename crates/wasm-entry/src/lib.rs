use std::alloc::{alloc, dealloc, Layout};
use std::cell::RefCell;
use std::slice;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use kido_arm64_core::ExitReason;
use kido_devices::memory::PLATFORM_MAX_RAM_SIZE;
use kido_devices::virtio::blk::{BlockBackend, BlockError};
use kido_devices::Machine;
use kido_snapshot::disk_pack::{
    validate_chunked_disk_params, ChunkCompression, ChunkFetcher, ChunkedDisk, ChunkedDiskCounters,
};
use kido_snapshot::{decompress_gzip_bounded, restore_snapshot};
use kido_virtio_net::{VirtioNet, DEFAULT_GUEST_MAC, DEFAULT_NET_PCI_SLOT};

const MAX_COLD_INITRD_BYTES: usize = 128 * 1024 * 1024;
const MAX_FFI_SLICE_LEN: usize = 512 * 1024 * 1024;
const MAX_WISP_FFI_FRAME_BYTES: usize = 65_536;

#[cfg(target_arch = "wasm32")]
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

struct RuntimeState {
    disk_cfg: Option<DiskConfig>,
    counters: Option<Arc<ChunkedDiskCounters>>,
    machine: Option<Machine>,
    last_exit_code: u64,
    halted: bool,
    console_staging: Vec<u8>,
    wisp_tx_staging: Vec<u8>,
    last_error: String,
}

impl RuntimeState {
    fn new() -> Self {
        Self {
            disk_cfg: None,
            counters: None,
            machine: None,
            last_exit_code: 0,
            halted: false,
            console_staging: Vec::new(),
            wisp_tx_staging: Vec::new(),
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
        st.console_staging.clear();
        st.wisp_tx_staging.clear();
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

        match restore_snapshot(bytes, backends) {
            Ok((machine, _hdr)) => {
                st.machine = Some(machine);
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
        st.console_staging.clear();
        st.wisp_tx_staging.clear();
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
        if let Err(e) = machine.load_images(kernel, initrd, boot_args, seed) {
            return st.set_error(e);
        }
        st.machine = Some(machine);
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

/// Destroy the current VM instance and release guest RAM.
#[no_mangle]
pub extern "C" fn vm_destroy() {
    try_with_state((), |st| {
        st.machine = None;
        st.counters = None;
        st.console_staging.clear();
        st.wisp_tx_staging.clear();
        st.halted = false;
        st.last_exit_code = 0;
    });
}
