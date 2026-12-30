mod jit_bridge;
mod metal_compile;
mod metal_host;
pub mod smp;
mod snapshot_io;
mod uefi_boot;

#[cfg(test)]
mod tests;

pub use jit_bridge::*;
pub use metal_compile::*;
pub use metal_host::*;
pub use snapshot_io::*;
pub use uefi_boot::*;

use std::alloc::{alloc, dealloc, Layout};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::slice;
use std::sync::atomic::Ordering;
use std::sync::Arc;

#[cfg(not(all(target_family = "wasm", not(target_feature = "atomics"))))]
use kido_arm64_core::MAX_VCPUS;
use kido_arm64_core::ExitReason;
use kido_devices::memory::{
    GuestRam, MemError, RamChunkFetcher, PLATFORM_MAX_RAM_SIZE, RAM_CHUNK_SIZE,
};
use kido_devices::pci::{SharedMemoryRegion, ShmBarConfig};
use kido_devices::virtio::blk::{
    BlockBackend, BlockError, SyncCallbackDisk, SyncDiskCallbacks, SECTOR_SIZE,
};
use kido_devices::virtio::input::{
    VirtioInputEvent, ABS_AXIS_MAX, ABS_X, ABS_Y, BTN_LEFT, BTN_MIDDLE, BTN_RIGHT,
    INPUT_PROFILE_KEYBOARD, INPUT_PROFILE_TABLET, REL_HWHEEL, REL_WHEEL,
};
use kido_devices::{Machine, SmpMachine};
use kido_snapshot::disk_pack::{
    validate_chunked_disk_params, ChunkCompression, ChunkFetcher, ChunkedDisk, ChunkedDiskCounters,
};
use kido_snapshot::ram_cas::decompress_ram_chunk_into;
use kido_snapshot::{decompress_gzip_bounded, ChunkedSnapshotBuf};
use kido_virtio_metal::{DeviceCaps, VirtioMetal, DEFAULT_METAL_PCI_SLOT};
use kido_virtio_net::{VirtioNet, DEFAULT_GUEST_MAC, DEFAULT_NET_PCI_SLOT};

use smp::{clear_smp_machine, register_smp_machine, ActiveMachine};
use uefi_boot::UefiStageConfig;

const MAX_COLD_INITRD_BYTES: usize = 128 * 1024 * 1024;
const MAX_SYNC_DISK_IO_CHUNK: usize = 1024 * 1024;
#[cfg(target_pointer_width = "64")]
const MAX_FFI_SLICE_LEN: usize = 2 * 1024 * 1024 * 1024;
#[cfg(not(target_pointer_width = "64"))]
const MAX_FFI_SLICE_LEN: usize = 640 * 1024 * 1024;
const MAX_WISP_FFI_FRAME_BYTES: usize = 65_536;
const MAX_METALLIB_FFI_BYTES: usize = 32 * 1024 * 1024;
const MAX_CACHED_METAL_LIBS: usize = 4096;
const MAX_TOTAL_CACHED_METAL_BYTES: usize = 64 * 1024 * 1024;
const MAX_METAL_CONSTS_FFI_BYTES: usize = 64 * 1024;
const MAX_DYNAMIC_TG_BYTES: u32 = 32 * 1024;
const MAX_METAL_SHM_MIB: usize = 256;
const MIN_METAL_SHM_MIB: usize = 16;

/// WebGPU matrix capability tiers negotiated by the browser worker.
pub const WEBGPU_MATRIX_TIER_SUBGROUP_MATRIX: u32 = 0;
pub const WEBGPU_MATRIX_TIER_SUBGROUPS: u32 = 1;
pub const WEBGPU_MATRIX_TIER_BASELINE: u32 = 2;

/// Generic failure return code for `vm_save_snapshot`.
pub const VM_SNAPSHOT_ERR_GENERIC: i32 = -1;
/// Distinct return code when VirtIO-Metal is busy (active client, in-flight GPU work, or non-zero SHM).
pub const VM_SNAPSHOT_ERR_METAL_BUSY: i32 = -2;

#[cfg(target_family = "wasm")]
#[link(wasm_import_module = "env")]
extern "C" {
    /// Synchronously fetch compressed disk chunk `chunk_idx` into Wasm linear memory.
    /// Returns bytes written (`>= 0`), or negative error code on failure.
    fn host_fetch_disk_chunk(chunk_idx: u32, dst_ptr: *mut u8, dst_cap: u32) -> i32;
    /// Synchronously fetch deflate-compressed 64 KiB RAM chunk `chunk_idx` into Wasm linear memory.
    /// Returns compressed bytes written (`>= 0`), or negative error code on failure.
    fn host_fetch_ram_chunk(chunk_idx: u32, dst_ptr: *mut u8, dst_cap: u32) -> i32;
    /// Synchronously read `len` bytes from the host writable disk (OPFS SyncAccessHandle) at `offset`.
    /// Returns `0` on success, or negative error code on failure.
    fn host_sync_disk_read(offset: u64, dst_ptr: *mut u8, len: u32) -> i32;
    /// Synchronously write `len` bytes to the host writable disk (OPFS SyncAccessHandle) at `offset`.
    /// Returns `0` on success, or negative error code on failure.
    fn host_sync_disk_write(offset: u64, src_ptr: *const u8, len: u32) -> i32;
    /// Synchronously flush pending writes on the host writable disk. Returns `0` on success.
    fn host_sync_disk_flush() -> i32;
    /// Synchronously read `len` bytes from secondary host disk `disk_id` at `offset`.
    fn host_extra_disk_read(disk_id: u32, offset: u64, dst_ptr: *mut u8, len: u32) -> i32;
    /// Synchronously write `len` bytes to secondary host disk `disk_id` at `offset`.
    fn host_extra_disk_write(disk_id: u32, offset: u64, src_ptr: *const u8, len: u32) -> i32;
    /// Synchronously flush pending writes on secondary host disk `disk_id`.
    fn host_extra_disk_flush(disk_id: u32) -> i32;
}

#[cfg(not(target_family = "wasm"))]
unsafe fn host_fetch_disk_chunk(_chunk_idx: u32, _dst_ptr: *mut u8, _dst_cap: u32) -> i32 {
    -1
}

#[cfg(not(target_family = "wasm"))]
unsafe fn host_fetch_ram_chunk(_chunk_idx: u32, _dst_ptr: *mut u8, _dst_cap: u32) -> i32 {
    -1
}

#[cfg(not(target_family = "wasm"))]
unsafe fn host_sync_disk_read(_offset: u64, _dst_ptr: *mut u8, _len: u32) -> i32 {
    -1
}

#[cfg(not(target_family = "wasm"))]
unsafe fn host_sync_disk_write(_offset: u64, _src_ptr: *const u8, _len: u32) -> i32 {
    -1
}

#[cfg(not(target_family = "wasm"))]
unsafe fn host_sync_disk_flush() -> i32 {
    0
}

#[cfg(not(target_family = "wasm"))]
unsafe fn host_extra_disk_read(_disk_id: u32, _offset: u64, _dst_ptr: *mut u8, _len: u32) -> i32 {
    -1
}

#[cfg(not(target_family = "wasm"))]
unsafe fn host_extra_disk_write(
    _disk_id: u32,
    _offset: u64,
    _src_ptr: *const u8,
    _len: u32,
) -> i32 {
    -1
}

#[cfg(not(target_family = "wasm"))]
unsafe fn host_extra_disk_flush(_disk_id: u32) -> i32 {
    0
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

struct WasmRamChunkFetcher;

impl RamChunkFetcher for WasmRamChunkFetcher {
    fn fetch_raw_chunk(&self, chunk_idx: u32, dst: &mut [u8]) -> Result<(), MemError> {
        let mut comp = vec![0u8; RAM_CHUNK_SIZE + 8192];
        let n = unsafe { host_fetch_ram_chunk(chunk_idx, comp.as_mut_ptr(), comp.len() as u32) };
        if n < 0 || (n as usize) > comp.len() {
            return Err(MemError::FaultIo { chunk_idx });
        }
        decompress_ram_chunk_into(&comp[..n as usize], dst)
            .map_err(|_| MemError::FaultIo { chunk_idx })
    }
}

struct WasmSyncDiskCallbacks;

impl SyncDiskCallbacks for WasmSyncDiskCallbacks {
    fn read_at(&mut self, mut offset: u64, mut dst: &mut [u8]) -> Result<(), BlockError> {
        while !dst.is_empty() {
            let take = dst.len().min(MAX_SYNC_DISK_IO_CHUNK);
            let rc = unsafe { host_sync_disk_read(offset, dst.as_mut_ptr(), take as u32) };
            if rc != 0 {
                return Err(BlockError::Io);
            }
            offset = offset.checked_add(take as u64).ok_or(BlockError::OutOfBounds)?;
            dst = &mut dst[take..];
        }
        Ok(())
    }

    fn write_at(&mut self, mut offset: u64, mut src: &[u8]) -> Result<(), BlockError> {
        while !src.is_empty() {
            let take = src.len().min(MAX_SYNC_DISK_IO_CHUNK);
            let rc = unsafe { host_sync_disk_write(offset, src.as_ptr(), take as u32) };
            if rc != 0 {
                return Err(BlockError::Io);
            }
            offset = offset.checked_add(take as u64).ok_or(BlockError::OutOfBounds)?;
            src = &src[take..];
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), BlockError> {
        let rc = unsafe { host_sync_disk_flush() };
        if rc == 0 {
            Ok(())
        } else {
            Err(BlockError::Io)
        }
    }
}

pub(crate) struct WasmExtraSyncDiskCallbacks {
    pub(crate) disk_id: u32,
}

impl SyncDiskCallbacks for WasmExtraSyncDiskCallbacks {
    fn read_at(&mut self, mut offset: u64, mut dst: &mut [u8]) -> Result<(), BlockError> {
        while !dst.is_empty() {
            let take = dst.len().min(MAX_SYNC_DISK_IO_CHUNK);
            let rc = unsafe {
                host_extra_disk_read(self.disk_id, offset, dst.as_mut_ptr(), take as u32)
            };
            if rc != 0 {
                return Err(BlockError::Io);
            }
            offset = offset.checked_add(take as u64).ok_or(BlockError::OutOfBounds)?;
            dst = &mut dst[take..];
        }
        Ok(())
    }

    fn write_at(&mut self, mut offset: u64, mut src: &[u8]) -> Result<(), BlockError> {
        while !src.is_empty() {
            let take = src.len().min(MAX_SYNC_DISK_IO_CHUNK);
            let rc = unsafe {
                host_extra_disk_write(self.disk_id, offset, src.as_ptr(), take as u32)
            };
            if rc != 0 {
                return Err(BlockError::Io);
            }
            offset = offset.checked_add(take as u64).ok_or(BlockError::OutOfBounds)?;
            src = &src[take..];
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), BlockError> {
        let rc = unsafe { host_extra_disk_flush(self.disk_id) };
        if rc == 0 {
            Ok(())
        } else {
            Err(BlockError::Io)
        }
    }
}

enum DiskConfig {
    Chunked {
        total_bytes: u64,
        chunk_size: usize,
        compression: ChunkCompression,
        present_bitmap: Vec<u8>,
    },
    SyncCallback {
        total_bytes: u64,
        read_only: bool,
    },
}

struct MetalConfig {
    enabled: bool,
    caps: DeviceCaps,
    shm_bytes: usize,
}

pub(crate) struct PendingParallelRestore {
    pub(crate) tx_id: u32,
    pub(crate) machine: ActiveMachine,
    pub(crate) metal_shm: Option<SharedMemoryRegion>,
    pub(crate) metal_host_checkpoint: Vec<u8>,
}

pub(crate) struct RuntimeState {
    disk_cfg: Option<DiskConfig>,
    uefi_stage: UefiStageConfig,
    metal_cfg: Option<MetalConfig>,
    configured_cpus: usize,
    counters: Option<Arc<ChunkedDiskCounters>>,
    pub(crate) machine: Option<ActiveMachine>,
    pub(crate) pending_parallel_restore: Option<PendingParallelRestore>,
    pub(crate) next_parallel_restore_tx_id: u32,
    metal_shm: Option<SharedMemoryRegion>,
    reusable_ram: Option<GuestRam>,
    reusable_metal_shm: Option<SharedMemoryRegion>,
    last_exit_code: u64,
    halted: bool,
    console_staging: Vec<u8>,
    wisp_tx_staging: Vec<u8>,
    metal_req_staging: Vec<u8>,
    metal_compile_out: Vec<u8>,
    metal_libraries: BTreeMap<u64, Vec<u8>>,
    metal_host_checkpoint: Vec<u8>,
    snapshot_staging: ChunkedSnapshotBuf,
    snapshot_flat_cache: Vec<u8>,
    pub(crate) parallel_snap_meta: [u64; 12],
    ram_cas_table: Vec<u8>,
    ram_missing_table: Vec<u8>,
    ram_reused_chunks: u32,
    pub(crate) last_error: String,
    pub(crate) jit_table_base: u32,
    pub(crate) jit_table_capacity: u32,
    pub(crate) kirito_wasm_out: Vec<u8>,
    pub(crate) kirito_entries_out: Vec<u32>,
    pub(crate) kirito_page_hash: u64,
    pub(crate) kirito_features: u32,
    pub(crate) kirito_pending_deps: PendingRegionDepsMap,
    pub(crate) last_jit_register_smc_epoch: u64,
}

pub(crate) type RegionDepSpec = (i32, u64, u64);
pub(crate) type PendingRegionDepsMap = std::collections::HashMap<(u64, u64), Vec<RegionDepSpec>>;

impl RuntimeState {
    fn new() -> Self {
        Self {
            disk_cfg: None,
            uefi_stage: UefiStageConfig::default(),
            metal_cfg: None,
            configured_cpus: 1,
            counters: None,
            machine: None,
            pending_parallel_restore: None,
            next_parallel_restore_tx_id: 0,
            metal_shm: None,
            reusable_ram: None,
            reusable_metal_shm: None,
            last_exit_code: 0,
            halted: false,
            console_staging: Vec::new(),
            wisp_tx_staging: Vec::new(),
            metal_req_staging: Vec::new(),
            metal_compile_out: Vec::new(),
            metal_libraries: BTreeMap::new(),
            metal_host_checkpoint: Vec::new(),
            snapshot_staging: ChunkedSnapshotBuf::new(),
            snapshot_flat_cache: Vec::new(),
            parallel_snap_meta: [0u64; 12],
            ram_cas_table: Vec::new(),
            ram_missing_table: Vec::new(),
            ram_reused_chunks: 0,
            last_error: String::new(),
            jit_table_base: 0,
            jit_table_capacity: 0,
            kirito_wasm_out: Vec::new(),
            kirito_entries_out: Vec::new(),
            kirito_page_hash: 0,
            kirito_features: jit_bridge::KIRITO_FEAT_BRANCH_HINTS,
            kirito_pending_deps: std::collections::HashMap::new(),
            last_jit_register_smc_epoch: 0,
        }
    }

    pub(crate) fn set_error(&mut self, msg: String) -> i32 {
        self.last_error = msg;
        -1
    }

    pub(crate) fn abort_pending_parallel_restore(&mut self, expected_tx_id: Option<u32>) -> bool {
        if let Some(tx_id) = expected_tx_id {
            if self
                .pending_parallel_restore
                .as_ref()
                .is_none_or(|p| p.tx_id != tx_id)
            {
                return false;
            }
        }
        if let Some(pending) = self.pending_parallel_restore.take() {
            match pending.machine {
                ActiveMachine::Single(m) => {
                    let ram = m.into_ram();
                    if ram.is_unique() {
                        self.reusable_ram = Some(ram);
                    }
                }
                ActiveMachine::Smp(arc) => {
                    if let Ok(smp) = Arc::try_unwrap(arc) {
                        let ram = smp.into_ram();
                        if ram.is_unique() {
                            self.reusable_ram = Some(ram);
                        }
                    }
                }
            }
            if let Some(shm) = pending.metal_shm {
                if shm.is_unique() {
                    self.reusable_metal_shm = Some(shm);
                }
            }
            return true;
        }
        false
    }

    pub(crate) fn clear_parallel_snapshot_state(&mut self) {
        self.pending_parallel_restore = None;
        self.parallel_snap_meta = [0u64; 12];
    }

    /// Release the active VM while parking uniquely owned GuestRam and VirtIO-Metal SHM
    /// buffers for zero-allocation in-place reuse in the immediately following restore.
    fn release_for_restore(&mut self) {
        self.abort_pending_parallel_restore(None);
        clear_smp_machine();
        if let Some(machine) = self.machine.take() {
            match machine {
                ActiveMachine::Single(m) => {
                    let ram = m.into_ram();
                    if ram.is_unique() {
                        self.reusable_ram = Some(ram);
                    }
                }
                ActiveMachine::Smp(arc) => {
                    if let Ok(smp) = Arc::try_unwrap(arc) {
                        let ram = smp.into_ram();
                        if ram.is_unique() {
                            self.reusable_ram = Some(ram);
                        }
                    }
                }
            }
        }
        if let Some(shm) = self.metal_shm.take() {
            if shm.is_unique() {
                self.reusable_metal_shm = Some(shm);
            }
        }
        self.console_staging.clear();
        self.wisp_tx_staging.clear();
        self.metal_req_staging.clear();
        self.metal_compile_out.clear();
        self.metal_libraries.clear();
        self.metal_host_checkpoint.clear();
        self.metal_host_checkpoint.shrink_to_fit();
        self.snapshot_staging.clear();
        self.snapshot_flat_cache.clear();
        self.snapshot_flat_cache.shrink_to_fit();
        self.parallel_snap_meta = [0u64; 12];
        self.ram_cas_table.clear();
        self.ram_missing_table.clear();
        self.ram_reused_chunks = 0;
        self.halted = false;
        self.last_exit_code = 0;
    }

    fn build_disk_backend(&mut self) -> Result<Option<Box<dyn BlockBackend>>, String> {
        let Some(ref cfg) = self.disk_cfg else {
            self.counters = None;
            return Ok(None);
        };
        match cfg {
            DiskConfig::Chunked {
                total_bytes,
                chunk_size,
                compression,
                present_bitmap,
            } => {
                let counters = ChunkedDiskCounters::new();
                let disk = ChunkedDisk::new(
                    WasmChunkFetcher,
                    *total_bytes,
                    *chunk_size,
                    *compression,
                    present_bitmap.clone(),
                    Arc::clone(&counters),
                )?;
                self.counters = Some(counters);
                Ok(Some(Box::new(disk)))
            }
            DiskConfig::SyncCallback {
                total_bytes,
                read_only,
            } => {
                self.counters = None;
                let disk =
                    SyncCallbackDisk::new(WasmSyncDiskCallbacks, *total_bytes, *read_only)?;
                Ok(Some(Box::new(disk)))
            }
        }
    }
}

thread_local! {
    static STATE: RefCell<RuntimeState> = RefCell::new(RuntimeState::new());
}

pub(crate) fn try_with_state<R>(default: R, f: impl FnOnce(&mut RuntimeState) -> R) -> R {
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

/// Allocate `size` bytes with 16-byte alignment in Wasm linear memory.
#[no_mangle]
pub extern "C" fn wasm_alloc(size: usize) -> *mut u8 {
    let alloc_size = size.max(1);
    if alloc_size > isize::MAX as usize {
        return std::ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(alloc_size, 16) else {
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
    if let Ok(layout) = Layout::from_size_align(alloc_size, 16) {
        unsafe { dealloc(ptr, layout) };
    }
}

/// Returns `1` if this Wasm binary was compiled for `wasm64` (Memory64), `0` otherwise.
#[no_mangle]
pub extern "C" fn vm_is_wasm64_build() -> u32 {
    #[cfg(target_arch = "wasm64")]
    {
        1
    }
    #[cfg(not(target_arch = "wasm64"))]
    {
        0
    }
}

/// Return the maximum guest RAM size in MiB supported by this build (`2046` on wasm32, `12288` on wasm64/64-bit).
#[no_mangle]
pub extern "C" fn vm_max_ram_mib() -> u32 {
    (PLATFORM_MAX_RAM_SIZE / (1024 * 1024)) as u32
}

/// Configure the number of vCPUs (`1..=16`) for future `vm_cold_boot` / `vm_restore_snapshot` calls.
/// On single-threaded Wasm builds (without `+atomics`), clamps automatically to `1`.
#[no_mangle]
pub extern "C" fn vm_configure_cpus(cpus: u32) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        #[cfg(all(target_family = "wasm", not(target_feature = "atomics")))]
        let effective = {
            let _ = cpus;
            1usize
        };
        #[cfg(not(all(target_family = "wasm", not(target_feature = "atomics"))))]
        let effective = (cpus as usize).clamp(1, MAX_VCPUS);
        st.configured_cpus = effective;
        effective as i32
    })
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
        st.disk_cfg = Some(DiskConfig::Chunked {
            total_bytes,
            chunk_size: chunk_size as usize,
            compression: comp,
            present_bitmap: bitmap,
        });
        0
    })
}

/// Configure a direct host-callback writable disk (backed by OPFS `FileSystemSyncAccessHandle`)
/// for future `vm_restore_snapshot`, `vm_cold_boot`, or `vm_boot_uefi` calls.
#[no_mangle]
pub extern "C" fn vm_configure_sync_disk(total_bytes: u64, read_only: u32) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        let aligned = (total_bytes / SECTOR_SIZE) * SECTOR_SIZE;
        if aligned == 0 {
            return st.set_error("sync disk size must be at least 512 bytes".to_string());
        }
        st.disk_cfg = Some(DiskConfig::SyncCallback {
            total_bytes: aligned,
            read_only: read_only != 0,
        });
        0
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

        if st.configured_cpus > 1 {
            let smp = match SmpMachine::new(st.configured_cpus, ram_bytes, epoch_secs as i64) {
                Ok(m) => Arc::new(m),
                Err(e) => return st.set_error(e),
            };
            match st.build_disk_backend() {
                Ok(Some(b)) => {
                    if let Err(e) = smp.attach_blk(b) {
                        return st.set_error(e);
                    }
                }
                Ok(None) => {}
                Err(e) => return st.set_error(e),
            }
            if let Err(e) = smp.attach_virtio_device(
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
                    if let Err(e) = smp.attach_virtio_device_at_with_shm(
                        DEFAULT_METAL_PCI_SLOT,
                        Box::new(metal),
                        Some(shm_cfg),
                    ) {
                        return st.set_error(e);
                    }
                    attached_shm = Some(shm);
                }
            }
            if let Err(e) = smp.load_images(kernel, initrd, boot_args, seed) {
                return st.set_error(e);
            }
            smp.shared.clock.set_wall_clock_enabled(true);
            let _ = register_smp_machine(Arc::clone(&smp));
            st.machine = Some(ActiveMachine::Smp(smp));
            st.metal_shm = attached_shm;
            return 0;
        }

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
        st.machine = Some(ActiveMachine::Single(machine));
        st.metal_shm = attached_shm;
        0
    })
}

fn step_machine_internal(max_insns: u32, host_now_ns: Option<u64>) -> u32 {
    // Take `machine` out of `STATE` before stepping so `RefCell` is never borrowed
    // across `call_indirect` JIT dispatch or re-entrant `env.jit_*` slow helpers.
    let Some(mut machine) = try_with_state(None, |st| st.machine.take()) else {
        return 0;
    };
    let out = machine.step_batch_with_time_and_jit(
        max_insns as u64,
        host_now_ns,
        &mut jit_bridge::invoke_jit_slot,
    );
    let executed = out.executed as u32;
    let exit_code = exit_reason_code(&out.reason);
    let halted = !matches!(out.reason, ExitReason::StepLimit | ExitReason::WfiIdle);
    try_with_state((), |st| {
        st.machine = Some(machine);
        st.last_exit_code = exit_code;
        if halted {
            st.halted = true;
        }
    });
    executed
}

#[no_mangle]
pub extern "C" fn vm_step_batch(max_insns: u32) -> u32 {
    step_machine_internal(max_insns, None)
}

/// Step the VM using monotonic host wall-clock time (`host_now_ns` from `performance.now() * 1e6`)
/// so CNTVCT_EL0 runs at real 24 MHz wall time and `WFI` returns `WfiIdle` instead of spinning.
#[no_mangle]
pub extern "C" fn vm_step_batch_with_time(max_insns: u32, host_now_ns: f64) -> u32 {
    let clamped_ns = if host_now_ns.is_finite() && host_now_ns > 0.0 {
        host_now_ns.min(u64::MAX as f64) as u64
    } else {
        0
    };
    step_machine_internal(max_insns, Some(clamped_ns))
}

/// Return remaining nanoseconds until the next armed timer interrupt when idle in `WfiIdle`,
/// or `-1.0` if no timer interrupt is armed.
#[no_mangle]
pub extern "C" fn vm_next_timer_deadline_ns() -> f64 {
    try_with_state(-1.0, |st| {
        let Some(ref machine) = st.machine else {
            return -1.0;
        };
        match machine.next_timer_deadline_ns() {
            Some(ns) => ns as f64,
            None => -1.0,
        }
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
            Some(ref m) => (m.pc(), m.insn_count(), m.ram_len() as u64),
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

/// Push a Linux `EV_KEY` event to the attached VirtIO-Input keyboard (`pressed`: 0=up, 1=down, 2=repeat).
#[no_mangle]
pub extern "C" fn vm_virtio_input_key(linux_code: u32, pressed: u32) -> i32 {
    try_with_state(-1, |st| {
        let Some(ref mut machine) = st.machine else {
            return 0;
        };
        let Ok(code) = u16::try_from(linux_code) else {
            return -1;
        };
        let events = [
            VirtioInputEvent::key(code, pressed.min(2)),
            VirtioInputEvent::syn_report(),
        ];
        i32::from(machine.push_virtio_input_events(INPUT_PROFILE_KEYBOARD, &events))
    })
}

/// Push an absolute pointer position (`0..=32767`) and optional button change to the VirtIO-Input tablet.
/// `button_code`: `0 = move only`, `1 = left`, `2 = right`, `3 = middle`; `button_state`: `0 = up`, `1 = down`.
#[no_mangle]
pub extern "C" fn vm_virtio_input_pointer_abs(
    x_abs: u32,
    y_abs: u32,
    button_code: u32,
    button_state: u32,
) -> i32 {
    try_with_state(-1, |st| {
        let Some(ref mut machine) = st.machine else {
            return 0;
        };
        let mut events = Vec::with_capacity(4);
        events.push(VirtioInputEvent::abs(ABS_X, x_abs.min(ABS_AXIS_MAX)));
        events.push(VirtioInputEvent::abs(ABS_Y, y_abs.min(ABS_AXIS_MAX)));
        let btn = match button_code {
            1 => Some(BTN_LEFT),
            2 => Some(BTN_RIGHT),
            3 => Some(BTN_MIDDLE),
            _ => None,
        };
        if let Some(code) = btn {
            events.push(VirtioInputEvent::key(code, u32::from(button_state != 0)));
        }
        events.push(VirtioInputEvent::syn_report());
        i32::from(machine.push_virtio_input_events(INPUT_PROFILE_TABLET, &events))
    })
}

/// Push relative scroll deltas (`dx` horizontal, `dy` vertical) to the VirtIO-Input tablet.
#[no_mangle]
pub extern "C" fn vm_virtio_input_scroll(dx: i32, dy: i32) -> i32 {
    try_with_state(-1, |st| {
        let Some(ref mut machine) = st.machine else {
            return 0;
        };
        let mut events = Vec::with_capacity(3);
        if dy != 0 {
            events.push(VirtioInputEvent::rel(REL_WHEEL, dy));
        }
        if dx != 0 {
            events.push(VirtioInputEvent::rel(REL_HWHEEL, dx));
        }
        if events.is_empty() {
            return 0;
        }
        events.push(VirtioInputEvent::syn_report());
        i32::from(machine.push_virtio_input_events(INPUT_PROFILE_TABLET, &events))
    })
}

/// Return the count of deduplicated undefined-instruction traps observed across all vCPUs.
#[no_mangle]
pub extern "C" fn vm_diag_undef_count() -> u32 {
    try_with_state(0, |st| match st.machine.as_ref() {
        Some(ActiveMachine::Single(m)) => m.cpu.undef_log.len() as u32,
        Some(ActiveMachine::Smp(s)) => s.shared.diag_undef_count(),
        None => 0,
    })
}

/// Return the guest PC for undefined-instruction diagnostic entry `idx`, or `0` if out of range.
#[no_mangle]
pub extern "C" fn vm_diag_undef_pc(idx: u32) -> u64 {
    try_with_state(0, |st| match st.machine.as_ref() {
        Some(ActiveMachine::Single(m)) => m
            .cpu
            .undef_log
            .get(idx as usize)
            .map_or(0, |&(pc, _)| pc),
        Some(ActiveMachine::Smp(s)) => s
            .shared
            .diag_undef_entry(idx as usize)
            .map_or(0, |(pc, _)| pc),
        None => 0,
    })
}

/// Return the raw 32-bit opcode for undefined-instruction diagnostic entry `idx`, or `0`.
#[no_mangle]
pub extern "C" fn vm_diag_undef_insn(idx: u32) -> u32 {
    try_with_state(0, |st| match st.machine.as_ref() {
        Some(ActiveMachine::Single(m)) => m
            .cpu
            .undef_log
            .get(idx as usize)
            .map_or(0, |&(_, insn)| insn),
        Some(ActiveMachine::Smp(s)) => s
            .shared
            .diag_undef_entry(idx as usize)
            .map_or(0, |(_, insn)| insn),
        None => 0,
    })
}

/// Return the count of deduplicated unknown system register accesses observed across all vCPUs.
#[no_mangle]
pub extern "C" fn vm_diag_unknown_sysreg_count() -> u32 {
    try_with_state(0, |st| match st.machine.as_ref() {
        Some(ActiveMachine::Single(m)) => m.cpu.unknown_sysregs.len() as u32,
        Some(ActiveMachine::Smp(s)) => s.shared.diag_unknown_sysreg_count(),
        None => 0,
    })
}

/// Return encoded `(is_write << 31) | key` for unknown-sysreg diagnostic entry `idx`, or `0`.
#[no_mangle]
pub extern "C" fn vm_diag_unknown_sysreg_key(idx: u32) -> u32 {
    try_with_state(0, |st| match st.machine.as_ref() {
        Some(ActiveMachine::Single(m)) => m
            .cpu
            .unknown_sysregs
            .get(idx as usize)
            .map_or(0, |&(key, is_write, _)| {
                (key & 0x7FFF_FFFF) | (u32::from(is_write) << 31)
            }),
        Some(ActiveMachine::Smp(s)) => s
            .shared
            .diag_unknown_sysreg_entry(idx as usize)
            .map_or(0, |(key, is_write, _)| {
                (key & 0x7FFF_FFFF) | (u32::from(is_write) << 31)
            }),
        None => 0,
    })
}

/// Return the guest PC for unknown-sysreg diagnostic entry `idx`, or `0`.
#[no_mangle]
pub extern "C" fn vm_diag_unknown_sysreg_pc(idx: u32) -> u64 {
    try_with_state(0, |st| match st.machine.as_ref() {
        Some(ActiveMachine::Single(m)) => m
            .cpu
            .unknown_sysregs
            .get(idx as usize)
            .map_or(0, |&(_, _, pc)| pc),
        Some(ActiveMachine::Smp(s)) => s
            .shared
            .diag_unknown_sysreg_entry(idx as usize)
            .map_or(0, |(_, _, pc)| pc),
        None => 0,
    })
}

/// Destroy the current VM instance and release guest RAM.
#[no_mangle]
pub extern "C" fn vm_destroy() {
    clear_smp_machine();
    try_with_state((), |st| {
        st.clear_parallel_snapshot_state();
        st.machine = None;
        st.metal_shm = None;
        st.reusable_ram = None;
        st.reusable_metal_shm = None;
        st.counters = None;
        st.console_staging.clear();
        st.wisp_tx_staging.clear();
        st.metal_req_staging.clear();
        st.metal_compile_out.clear();
        st.metal_libraries.clear();
        st.metal_host_checkpoint.clear();
        st.metal_host_checkpoint.shrink_to_fit();
        st.snapshot_staging.clear();
        st.snapshot_flat_cache.clear();
        st.snapshot_flat_cache.shrink_to_fit();
        st.halted = false;
        st.last_exit_code = 0;
    });
}
