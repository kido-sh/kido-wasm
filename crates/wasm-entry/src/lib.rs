mod jit_bridge;
pub mod smp;
pub use jit_bridge::*;

use std::alloc::{alloc, dealloc, Layout};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::slice;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use air2_core::{TargetCaps, TargetProfile};
use air2_naga::{
    compile_metallib_shader_to_wgsl, CompileOptions, FunctionConstantValue, MetallibArchive,
    ShaderStageKind, SubgroupMatrixTier, TextureAccess, TextureDim, TextureSampleKind,
    METALLIB_FN_COMPUTE, METALLIB_FN_FRAGMENT, METALLIB_FN_VERTEX,
};
#[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
use kido_arm64_core::MAX_VCPUS;
use kido_arm64_core::ExitReason;
use kido_devices::memory::{
    GuestRam, MemError, RamChunkFetcher, PLATFORM_MAX_RAM_SIZE, RAM_CHUNK_SIZE,
};
use kido_devices::pci::{NullShmBarBackend, SharedMemoryRegion, ShmBarConfig};
use kido_devices::virtio::blk::{BlockBackend, BlockError};
use kido_devices::{Machine, SmpMachine};
use kido_snapshot::disk_pack::{
    validate_chunked_disk_params, ChunkCompression, ChunkFetcher, ChunkedDisk, ChunkedDiskCounters,
};
use kido_snapshot::ram_cas::{
    decompress_ram_chunk_into, inspect_lazy_boot_header, is_lazy_boot_bundle,
    restore_lazy_snapshot_single, restore_lazy_snapshot_smp, CasChunkEntry, KWSB_CAS_ENTRY_BYTES,
};
use kido_snapshot::{
    decompress_gzip_bounded, inspect_snapshot_header, restore_smp_snapshot_with_metal_reusing_ram,
    restore_snapshot_with_metal_reusing_ram, transcode_kwsn_to_raw, ChunkedSnapshotBuf,
    SnapshotCompression, SNAPSHOT_VERSION_V2,
};
use kido_virtio_metal::{
    DeviceCaps, VirtioMetal, DEFAULT_METAL_PCI_SLOT, DEFAULT_METAL_SHM_MIB, KMTL_FEAT_DISPLAY,
    KMTL_FEAT_GRAPHICS, KMTL_FEAT_INPUT, KMTL_FN_TYPE_FRAGMENT, KMTL_FN_TYPE_KERNEL,
    KMTL_FN_TYPE_VERTEX, KMTL_MAX_OUT_PAYLOAD,
};
use kido_virtio_net::{VirtioNet, DEFAULT_GUEST_MAC, DEFAULT_NET_PCI_SLOT};

use smp::{clear_smp_machine, register_smp_machine, ActiveMachine};

const MAX_COLD_INITRD_BYTES: usize = 128 * 1024 * 1024;
const MAX_FFI_SLICE_LEN: usize = 640 * 1024 * 1024;
const MAX_WISP_FFI_FRAME_BYTES: usize = 65_536;
const MAX_METALLIB_FFI_BYTES: usize = 32 * 1024 * 1024;
const MAX_CACHED_METAL_LIBS: usize = 32;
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

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "env")]
extern "C" {
    /// Synchronously fetch compressed disk chunk `chunk_idx` into Wasm linear memory.
    /// Returns bytes written (`>= 0`), or negative error code on failure.
    fn host_fetch_disk_chunk(chunk_idx: u32, dst_ptr: *mut u8, dst_cap: u32) -> i32;
    /// Synchronously fetch deflate-compressed 64 KiB RAM chunk `chunk_idx` into Wasm linear memory.
    /// Returns compressed bytes written (`>= 0`), or negative error code on failure.
    fn host_fetch_ram_chunk(chunk_idx: u32, dst_ptr: *mut u8, dst_cap: u32) -> i32;
}

#[cfg(not(target_arch = "wasm32"))]
unsafe fn host_fetch_disk_chunk(_chunk_idx: u32, _dst_ptr: *mut u8, _dst_cap: u32) -> i32 {
    -1
}

#[cfg(not(target_arch = "wasm32"))]
unsafe fn host_fetch_ram_chunk(_chunk_idx: u32, _dst_ptr: *mut u8, _dst_cap: u32) -> i32 {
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

fn serialize_cas_entries(entries: &[CasChunkEntry]) -> Vec<u8> {
    let mut out = Vec::with_capacity(entries.len() * KWSB_CAS_ENTRY_BYTES);
    for e in entries {
        out.extend_from_slice(&e.chunk_idx.to_le_bytes());
        out.extend_from_slice(&e.hash16);
        out.extend_from_slice(&e.comp_bytes.to_le_bytes());
    }
    out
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

pub(crate) struct RuntimeState {
    disk_cfg: Option<DiskConfig>,
    metal_cfg: Option<MetalConfig>,
    configured_cpus: usize,
    counters: Option<Arc<ChunkedDiskCounters>>,
    pub(crate) machine: Option<ActiveMachine>,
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
}

pub(crate) type RegionDepSpec = (i32, u64, u64);
pub(crate) type PendingRegionDepsMap = std::collections::HashMap<(u64, u64), Vec<RegionDepSpec>>;

impl RuntimeState {
    fn new() -> Self {
        Self {
            disk_cfg: None,
            metal_cfg: None,
            configured_cpus: 1,
            counters: None,
            machine: None,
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
        }
    }

    pub(crate) fn set_error(&mut self, msg: String) -> i32 {
        self.last_error = msg;
        -1
    }

    /// Release the active VM while parking uniquely owned GuestRam and VirtIO-Metal SHM
    /// buffers for zero-allocation in-place reuse in the immediately following restore.
    fn release_for_restore(&mut self) {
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

/// Configure the number of vCPUs (`1..=16`) for future `vm_cold_boot` / `vm_restore_snapshot` calls.
/// On single-threaded Wasm builds (without `+atomics`), clamps automatically to `1`.
#[no_mangle]
pub extern "C" fn vm_configure_cpus(cpus: u32) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        #[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
        let effective = {
            let _ = cpus;
            1usize
        };
        #[cfg(not(all(target_arch = "wasm32", not(target_feature = "atomics"))))]
        let effective = (cpus as usize).clamp(1, MAX_VCPUS);
        st.configured_cpus = effective;
        effective as i32
    })
}

/// Inspect a `KWSN` snapshot header and return its format version (`1` or `2`), or `-1` on error.
///
/// # Safety
/// `snapshot_ptr` must be valid for `snapshot_len` readable bytes when `snapshot_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_snapshot_inspect_version(
    snapshot_ptr: *const u8,
    snapshot_len: usize,
) -> i32 {
    let Ok(bytes) = (unsafe { checked_slice(snapshot_ptr, snapshot_len, MAX_FFI_SLICE_LEN) }) else {
        return -1;
    };
    match inspect_snapshot_header(bytes) {
        Ok(hdr) => hdr.version as i32,
        Err(_) => -1,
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
            let mut caps = DeviceCaps::default();
            caps.flags &= !(KMTL_FEAT_GRAPHICS | KMTL_FEAT_DISPLAY | KMTL_FEAT_INPUT);
            st.metal_cfg = Some(MetalConfig {
                enabled: false,
                caps,
                shm_bytes: DEFAULT_METAL_SHM_MIB * 1024 * 1024,
            });
            return 0;
        }
        let name_bytes = match unsafe { checked_slice(name_ptr, name_len, 256) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let mut caps = DeviceCaps::default();
        caps.flags |= KMTL_FEAT_GRAPHICS;
        // Display presentation is opted in via vm_configure_metal_display once OffscreenCanvas is attached.
        caps.flags &= !(KMTL_FEAT_DISPLAY | KMTL_FEAT_INPUT);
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
            let min_tg_mem = TargetCaps::from_profile(TargetProfile::WebGpu)
                .max_workgroup_memory
                .max(16384);
            caps.max_threadgroup_memory_length = max_tg_mem.clamp(min_tg_mem, MAX_DYNAMIC_TG_BYTES);
        }
        if min_buf_align > 0 {
            caps.min_buffer_offset_alignment = (min_buf_align as u64).clamp(1, 4096);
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

/// Enable or disable `KMTL_FEAT_DISPLAY` (live `OffscreenCanvas` display presentation)
/// after `vm_configure_metal` and before VM boot/restore.
#[no_mangle]
pub extern "C" fn vm_configure_metal_display(enabled: u32) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        let Some(ref mut cfg) = st.metal_cfg else {
            return st.set_error("vm_configure_metal must be called first".to_string());
        };
        if enabled != 0 && cfg.enabled {
            cfg.caps.flags |= KMTL_FEAT_DISPLAY | KMTL_FEAT_INPUT;
        } else {
            cfg.caps.flags &= !(KMTL_FEAT_DISPLAY | KMTL_FEAT_INPUT);
        }
        0
    })
}

/// Explicitly enable or disable `KMTL_FEAT_INPUT` after `vm_configure_metal`.
#[no_mangle]
pub extern "C" fn vm_configure_metal_input(enabled: u32) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        let Some(ref mut cfg) = st.metal_cfg else {
            return st.set_error("vm_configure_metal must be called first".to_string());
        };
        if enabled != 0 && cfg.enabled {
            cfg.caps.flags |= KMTL_FEAT_INPUT;
        } else {
            cfg.caps.flags &= !KMTL_FEAT_INPUT;
        }
        0
    })
}

/// Release the active VM before copying a new snapshot buffer into Wasm linear memory,
/// parking uniquely owned GuestRam and VirtIO-Metal SHM buffers for in-place reuse.
#[no_mangle]
pub extern "C" fn vm_release_for_restore() {
    try_with_state((), |st| {
        st.release_for_restore();
    });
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
        st.release_for_restore();

        if snapshot_len == 0 {
            return st.set_error("empty snapshot buffer".to_string());
        }
        let bytes = match unsafe { checked_slice(snapshot_ptr, snapshot_len, MAX_FFI_SLICE_LEN) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };

        let is_lazy = is_lazy_boot_bundle(bytes);
        let use_smp = if is_lazy {
            let lhdr = match inspect_lazy_boot_header(bytes) {
                Ok(h) => h,
                Err(e) => return st.set_error(e),
            };
            lhdr.state_version == SNAPSHOT_VERSION_V2 || lhdr.num_vcpus > 1 || st.configured_cpus > 1
        } else {
            let hdr = match inspect_snapshot_header(bytes) {
                Ok(h) => h,
                Err(e) => return st.set_error(e),
            };
            hdr.version == SNAPSHOT_VERSION_V2 || st.configured_cpus > 1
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
        let mut restored_host_cp: Vec<u8> = Vec::new();
        let mut reusable_ram = st.reusable_ram.take();
        let mut reusable_shm = st.reusable_metal_shm.take();

        let mut metal_factory = |metal_snap: &kido_devices::virtio::VirtioMetalSnapshot| {
            if metal_enabled {
                let shm_len = usize::try_from(metal_snap.shm_size)
                    .map_err(|_| "snapshot Metal SHM size overflows usize".to_string())?;
                let shm = match reusable_shm.take() {
                    Some(prev) if prev.size() == metal_snap.shm_size && prev.is_unique() => {
                        prev.zero_all();
                        prev
                    }
                    other => {
                        drop(other);
                        SharedMemoryRegion::new(shm_len)?
                    }
                };
                let shm_cfg = ShmBarConfig::from_region(&shm)?;
                let dev = VirtioMetal::from_snapshot_async(
                    shm.clone(),
                    metal_caps.clone(),
                    metal_snap,
                )?;
                if let Some(ref live) = metal_snap.live {
                    restored_host_cp = live.host_state.clone();
                }
                restored_shm = Some(shm);
                Ok((Box::new(dev) as Box<dyn kido_devices::virtio::VirtioDevice>, shm_cfg))
            } else {
                reusable_shm = None;
                if metal_snap.live.is_some() {
                    return Err(
                        "Cannot restore live GPU snapshot without WebGPU (navigator.gpu)"
                            .to_string(),
                    );
                }
                let dev = VirtioMetal::new_unavailable(
                    metal_snap.shm_size,
                    "WebGPU (navigator.gpu) is unavailable in this browser context",
                )?;
                let shm_cfg =
                    ShmBarConfig::new(metal_snap.shm_size, Arc::new(NullShmBarBackend))?;
                Ok((Box::new(dev) as Box<dyn kido_devices::virtio::VirtioDevice>, shm_cfg))
            }
        };

        if is_lazy {
            let fetcher: Arc<dyn RamChunkFetcher> = Arc::new(WasmRamChunkFetcher);
            if use_smp {
                match restore_lazy_snapshot_smp(
                    bytes,
                    st.configured_cpus,
                    backends,
                    &mut metal_factory,
                    &mut reusable_ram,
                    fetcher,
                ) {
                    Ok((smp_machine, res)) => {
                        smp_machine.shared.clock.set_wall_clock_enabled(true);
                        let arc = Arc::new(smp_machine);
                        let _ = register_smp_machine(Arc::clone(&arc));
                        st.machine = Some(ActiveMachine::Smp(arc));
                        st.metal_shm = restored_shm;
                        st.metal_host_checkpoint = restored_host_cp;
                        st.ram_cas_table = serialize_cas_entries(&res.cas_entries);
                        st.ram_missing_table = serialize_cas_entries(&res.missing_entries);
                        st.ram_reused_chunks = res.reused_chunks;
                        0
                    }
                    Err(e) => {
                        st.reusable_ram = reusable_ram;
                        st.reusable_metal_shm = reusable_shm;
                        st.set_error(e)
                    }
                }
            } else {
                match restore_lazy_snapshot_single(
                    bytes,
                    backends,
                    &mut metal_factory,
                    &mut reusable_ram,
                    fetcher,
                ) {
                    Ok((machine, res)) => {
                        st.machine = Some(ActiveMachine::Single(machine));
                        st.metal_shm = restored_shm;
                        st.metal_host_checkpoint = restored_host_cp;
                        st.ram_cas_table = serialize_cas_entries(&res.cas_entries);
                        st.ram_missing_table = serialize_cas_entries(&res.missing_entries);
                        st.ram_reused_chunks = res.reused_chunks;
                        0
                    }
                    Err(e) => {
                        st.reusable_ram = reusable_ram;
                        st.reusable_metal_shm = reusable_shm;
                        st.set_error(e)
                    }
                }
            }
        } else if use_smp {
            match restore_smp_snapshot_with_metal_reusing_ram(
                bytes,
                st.configured_cpus,
                backends,
                &mut metal_factory,
                &mut reusable_ram,
            ) {
                Ok((smp_machine, _hdr)) => {
                    smp_machine.shared.clock.set_wall_clock_enabled(true);
                    let arc = Arc::new(smp_machine);
                    let _ = register_smp_machine(Arc::clone(&arc));
                    st.machine = Some(ActiveMachine::Smp(arc));
                    st.metal_shm = restored_shm;
                    st.metal_host_checkpoint = restored_host_cp;
                    0
                }
                Err(e) => {
                    st.reusable_ram = reusable_ram;
                    st.reusable_metal_shm = reusable_shm;
                    st.set_error(e)
                }
            }
        } else {
            match restore_snapshot_with_metal_reusing_ram(
                bytes,
                backends,
                &mut metal_factory,
                &mut reusable_ram,
            ) {
                Ok((machine, _hdr)) => {
                    st.machine = Some(ActiveMachine::Single(machine));
                    st.metal_shm = restored_shm;
                    st.metal_host_checkpoint = restored_host_cp;
                    0
                }
                Err(e) => {
                    st.reusable_ram = reusable_ram;
                    st.reusable_metal_shm = reusable_shm;
                    st.set_error(e)
                }
            }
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
        clear_smp_machine();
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

/// Pointer to the serialized 24-byte-per-entry CAS RAM table from the most recent `KWSB` restore.
#[no_mangle]
pub extern "C" fn vm_ram_cas_table_ptr() -> *const u8 {
    try_with_state(std::ptr::null(), |st| st.ram_cas_table.as_ptr())
}

/// Byte length of the serialized CAS RAM table (`count * 24`).
#[no_mangle]
pub extern "C" fn vm_ram_cas_table_len() -> usize {
    try_with_state(0, |st| st.ram_cas_table.len())
}

/// Pointer to the serialized 24-byte-per-entry list of cold RAM chunks still missing after restore.
#[no_mangle]
pub extern "C" fn vm_ram_missing_table_ptr() -> *const u8 {
    try_with_state(std::ptr::null(), |st| st.ram_missing_table.as_ptr())
}

/// Byte length of the serialized missing cold RAM chunks table (`count * 24`).
#[no_mangle]
pub extern "C" fn vm_ram_missing_table_len() -> usize {
    try_with_state(0, |st| st.ram_missing_table.len())
}

/// Inject a deflate-compressed 64 KiB cold RAM chunk prefetched in the background.
/// Returns `1` if injected, `0` if already resident, or `-1` on error.
///
/// # Safety
/// `comp_ptr` must be valid for `comp_len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn vm_ram_inject_chunk(
    chunk_idx: u32,
    comp_ptr: *const u8,
    comp_len: usize,
) -> i32 {
    try_with_state(-1, |st| {
        let comp = match unsafe { checked_slice(comp_ptr, comp_len, RAM_CHUNK_SIZE + 8192) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let Some(ref machine) = st.machine else {
            return 0;
        };
        let ram = match machine {
            ActiveMachine::Single(m) => &m.bus.ram,
            ActiveMachine::Smp(s) => &s.ram,
        };
        let Some(pager) = ram.pager() else {
            return 0;
        };
        if pager.is_chunk_present(chunk_idx as usize) {
            return 0;
        }
        let mut raw = vec![0u8; RAM_CHUNK_SIZE];
        if let Err(e) = decompress_ram_chunk_into(comp, &mut raw) {
            return st.set_error(e);
        }
        if ram.inject_chunk_raw(chunk_idx as usize, &raw) {
            1
        } else {
            0
        }
    })
}

/// Write `[total_chunks, unloaded_chunks, fault_count, reused_chunks]` to `out_ptr` (4 x u64).
///
/// # Safety
/// `out_ptr` must be valid for 4 writable `u64` entries.
#[no_mangle]
pub unsafe extern "C" fn vm_ram_pager_stats(out_ptr: *mut u64) -> i32 {
    if out_ptr.is_null() {
        return -1;
    }
    try_with_state(-1, |st| {
        let (total, unloaded, faults, reused) = match &st.machine {
            Some(ActiveMachine::Single(m)) => {
                if let Some(p) = m.bus.ram.pager() {
                    (
                        p.total_chunks() as u64,
                        p.unloaded_chunks() as u64,
                        p.fault_count(),
                        p.reused_chunks() as u64,
                    )
                } else {
                    (
                        (m.bus.ram.len() / RAM_CHUNK_SIZE) as u64,
                        0,
                        0,
                        st.ram_reused_chunks as u64,
                    )
                }
            }
            Some(ActiveMachine::Smp(s)) => {
                if let Some(p) = s.ram.pager() {
                    (
                        p.total_chunks() as u64,
                        p.unloaded_chunks() as u64,
                        p.fault_count(),
                        p.reused_chunks() as u64,
                    )
                } else {
                    (
                        (s.ram.len() / RAM_CHUNK_SIZE) as u64,
                        0,
                        0,
                        st.ram_reused_chunks as u64,
                    )
                }
            }
            None => (0, 0, 0, 0),
        };
        unsafe {
            *out_ptr.add(0) = total;
            *out_ptr.add(1) = unloaded;
            *out_ptr.add(2) = faults;
            *out_ptr.add(3) = reused;
        }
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
        st.machine.as_ref().map_or(0, ActiveMachine::metal_reset_gen)
    })
}

/// Return `1` if VirtIO-Metal has a pending async host-delegated request waiting for JS WebGPU.
#[no_mangle]
pub extern "C" fn vm_metal_has_pending_req() -> u32 {
    try_with_state(0, |st| {
        u32::from(
            st.machine
                .as_ref()
                .is_some_and(ActiveMachine::has_pending_metal_req),
        )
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

/// Flush any queued VirtIO-Metal completions into VQ0 and sync device IRQs without stepping vCPUs.
#[no_mangle]
pub extern "C" fn vm_metal_flush_completions() -> u32 {
    try_with_state(0, |st| {
        if let Some(ref mut machine) = st.machine {
            machine.flush_metal_completions();
            u32::from(machine.has_pending_metal_req())
        } else {
            0
        }
    })
}

/// Attach a serialized WebGPU host checkpoint blob (`KMGP`) to be embedded in the next `vm_save_snapshot`.
///
/// # Safety
/// `ptr` must be valid for `len` readable bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_metal_set_host_checkpoint(ptr: *const u8, len: usize) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        let data = match unsafe { checked_slice(ptr, len, 96 * 1024 * 1024) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let Some(ref mut machine) = st.machine else {
            return st.set_error("no active VM instance".to_string());
        };
        machine.set_metal_host_checkpoint(data.to_vec());
        0
    })
}

/// Pointer to the restored WebGPU host checkpoint blob extracted by `vm_restore_snapshot`.
#[no_mangle]
pub extern "C" fn vm_metal_host_checkpoint_ptr() -> *const u8 {
    try_with_state(std::ptr::null(), |st| st.metal_host_checkpoint.as_ptr())
}

/// Byte length of the restored WebGPU host checkpoint blob extracted by `vm_restore_snapshot`.
#[no_mangle]
pub extern "C" fn vm_metal_host_checkpoint_len() -> usize {
    try_with_state(0, |st| st.metal_host_checkpoint.len())
}

/// Release memory backing the restored WebGPU host checkpoint blob after JS import.
#[no_mangle]
pub extern "C" fn vm_metal_clear_host_checkpoint() {
    try_with_state((), |st| {
        st.metal_host_checkpoint.clear();
        st.metal_host_checkpoint.shrink_to_fit();
    });
}

/// Push a batch of packed 32-byte little-endian `KmtlInputEvent` records into VirtIO-Metal.
/// Returns the number of events accepted (`>= 0`) or `-1` on error.
///
/// # Safety
/// `ptr` must be valid for `len` readable bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_metal_push_input_events(ptr: *const u8, len: usize) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        let raw = match unsafe { checked_slice(ptr, len, 65_536) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let Some(ref mut machine) = st.machine else {
            return 0;
        };
        machine.metal_push_input_events(raw) as i32
    })
}

/// Update VirtIO-Metal input capability metadata (`tier`, `source_max_hz`, `cap_flags`).
#[no_mangle]
pub extern "C" fn vm_metal_set_input_caps(tier: u32, source_max_hz: u32, cap_flags: u32) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        let Some(ref mut machine) = st.machine else {
            return 0;
        };
        machine.metal_set_input_caps(tier, source_max_hz, cap_flags);
        0
    })
}

/// Clear all pending input events from VirtIO-Metal (e.g. on surface close or VM reset).
#[no_mangle]
pub extern "C" fn vm_metal_clear_input_queue() -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        let Some(ref mut machine) = st.machine else {
            return 0;
        };
        machine.metal_clear_input_queue();
        0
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
            // MTLDataTypeLong (81)
            81 if val.len() == 8 => FunctionConstantValue::I64(i64::from_le_bytes([
                val[0], val[1], val[2], val[3], val[4], val[5], val[6], val[7],
            ])),
            // MTLDataTypeULong (82)
            82 if val.len() == 8 => FunctionConstantValue::U64(u64::from_le_bytes([
                val[0], val[1], val[2], val[3], val[4], val[5], val[6], val[7],
            ])),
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

const MAX_VARYING_LOCS_FFI_BYTES: usize = 16 * 1024;

fn is_binary_air_payload(data: &[u8]) -> bool {
    if data.len() < 4 {
        return false;
    }
    matches!(
        &data[..4],
        b"MTLB"
            | [0xca, 0xfe, 0xba, 0xbe]
            | [0xbe, 0xba, 0xfe, 0xca]
            | [0xde, 0xc0, 0x17, 0x0b]
            | [0x42, 0x43, 0xc0, 0xde]
    ) || std::str::from_utf8(data).is_err()
}

fn stage_hint_from_kmtl(stage: u32) -> Result<Option<ShaderStageKind>, String> {
    match stage {
        0 => Ok(None),
        KMTL_FN_TYPE_VERTEX => Ok(Some(ShaderStageKind::Vertex)),
        KMTL_FN_TYPE_FRAGMENT => Ok(Some(ShaderStageKind::Fragment)),
        KMTL_FN_TYPE_KERNEL => Ok(Some(ShaderStageKind::Compute)),
        other => Err(format!("unsupported shader stage {other}")),
    }
}

fn kmtl_fn_type_from_stage(stage: ShaderStageKind) -> u32 {
    match stage {
        ShaderStageKind::Vertex => KMTL_FN_TYPE_VERTEX,
        ShaderStageKind::Fragment => KMTL_FN_TYPE_FRAGMENT,
        ShaderStageKind::Compute => KMTL_FN_TYPE_KERNEL,
    }
}

fn kmtl_fn_type_from_metallib(fn_type: u8) -> Option<u32> {
    match fn_type {
        METALLIB_FN_VERTEX => Some(KMTL_FN_TYPE_VERTEX),
        METALLIB_FN_FRAGMENT => Some(KMTL_FN_TYPE_FRAGMENT),
        METALLIB_FN_COMPUTE => Some(KMTL_FN_TYPE_KERNEL),
        _ => None,
    }
}

fn parse_wasm_varying_locations(raw: &[u8]) -> Result<BTreeMap<String, u32>, String> {
    let mut map = BTreeMap::new();
    if raw.is_empty() {
        return Ok(map);
    }
    let text = std::str::from_utf8(raw)
        .map_err(|_| "varying_locations payload is not valid UTF-8".to_string())?;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if map.len() >= 256 {
            return Err("too many varying location overrides".to_string());
        }
        let Some((key, val)) = trimmed.rsplit_once('=') else {
            return Err(format!("invalid varying location entry '{trimmed}'"));
        };
        let key = key.trim();
        if key.is_empty() {
            return Err("empty varying location key".to_string());
        }
        let loc: u32 = val
            .trim()
            .parse()
            .map_err(|_| format!("invalid varying location value for '{key}'"))?;
        if loc > 64 {
            return Err(format!("varying location {loc} out of range"));
        }
        map.insert(key.to_string(), loc);
    }
    Ok(map)
}

fn texture_view_dimension(dim: TextureDim, is_storage: bool) -> &'static str {
    match dim {
        TextureDim::D1 => "1d",
        TextureDim::D1Array => "2d-array",
        TextureDim::D2 | TextureDim::D2Ms => "2d",
        TextureDim::D2Array => "2d-array",
        TextureDim::D3 => "3d",
        TextureDim::Cube => {
            if is_storage {
                "2d-array"
            } else {
                "cube"
            }
        }
        TextureDim::CubeArray => {
            if is_storage {
                "2d-array"
            } else {
                "cube-array"
            }
        }
    }
}

fn texture_sample_type(sample_kind: TextureSampleKind, multisampled: bool) -> &'static str {
    match sample_kind {
        TextureSampleKind::Depth => "depth",
        TextureSampleKind::Uint => "uint",
        TextureSampleKind::Sint => "sint",
        TextureSampleKind::Float | TextureSampleKind::Half => {
            if multisampled {
                "unfilterable-float"
            } else {
                "float"
            }
        }
    }
}

fn storage_texture_access(access: TextureAccess) -> &'static str {
    match access {
        TextureAccess::Read => "read-only",
        TextureAccess::ReadWrite => "read-write",
        TextureAccess::Write | TextureAccess::Sample => "write-only",
    }
}

fn list_metallib_names_nul(data: &[u8]) -> Result<Vec<u8>, String> {
    let archive = MetallibArchive::parse(data).map_err(|e| e.to_string())?;
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for f in archive.functions {
        if kmtl_fn_type_from_metallib(f.fn_type).is_none() {
            continue;
        }
        if f.name.is_empty() || !seen.insert(f.name) {
            continue;
        }
        if out.len().saturating_add(f.name.len() + 1) > KMTL_MAX_OUT_PAYLOAD {
            break;
        }
        out.extend_from_slice(f.name.as_bytes());
        out.push(0);
    }
    Ok(out)
}

fn list_metallib_functions_json(data: &[u8]) -> Result<Vec<u8>, String> {
    let archive = MetallibArchive::parse(data).map_err(|e| e.to_string())?;
    let mut json = String::from("[");
    let mut first = true;
    for f in archive.functions {
        let Some(stage) = kmtl_fn_type_from_metallib(f.fn_type) else {
            continue;
        };
        if f.name.is_empty() {
            continue;
        }
        if !first {
            json.push(',');
        }
        first = false;
        json.push_str("{\"name\":");
        push_json_escaped(&mut json, f.name);
        let _ = write!(json, ",\"stage\":{stage}}}");
    }
    json.push(']');
    Ok(json.into_bytes())
}

#[allow(clippy::too_many_arguments)]
fn compile_metallib_slice_to_json(
    data: &[u8],
    name: &str,
    stage_hint: Option<ShaderStageKind>,
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
    consts_raw: &[u8],
    varying_locs_raw: &[u8],
    dynamic_threadgroup_bytes: u32,
    matrix_tier: u32,
    grid_size: Option<[u32; 3]>,
) -> Result<Vec<u8>, String> {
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
        return Err("workgroup size dimensions out of valid range".to_string());
    }
    if dynamic_threadgroup_bytes > MAX_DYNAMIC_TG_BYTES {
        return Err(format!(
            "dynamic threadgroup memory {dynamic_threadgroup_bytes} exceeds {MAX_DYNAMIC_TG_BYTES} bytes"
        ));
    }
    if matrix_tier > WEBGPU_MATRIX_TIER_BASELINE {
        return Err(format!("invalid WebGPU matrix tier {matrix_tier}"));
    }
    let normalized_tg_bytes = if dynamic_threadgroup_bytes == 0 {
        0
    } else {
        dynamic_threadgroup_bytes.next_multiple_of(4)
    };
    let function_constants = parse_wasm_function_constants(consts_raw)?;
    let varying_locations = parse_wasm_varying_locations(varying_locs_raw)?;
    let wgsl_matrix_tier = match matrix_tier {
        WEBGPU_MATRIX_TIER_SUBGROUP_MATRIX => SubgroupMatrixTier::SubgroupMatrix,
        WEBGPU_MATRIX_TIER_SUBGROUPS => SubgroupMatrixTier::Subgroups,
        WEBGPU_MATRIX_TIER_BASELINE => SubgroupMatrixTier::Baseline,
        _ => return Err(format!("invalid WebGPU matrix tier {matrix_tier}")),
    };
    let opts = CompileOptions {
        workgroup_size: [wg_x, wg_y, wg_z],
        function_constants,
        varying_locations,
        dynamic_threadgroup_bytes: normalized_tg_bytes,
        matrix_tier: wgsl_matrix_tier,
        grid_size,
        ..Default::default()
    };
    let compiled =
        compile_metallib_shader_to_wgsl(data, name, stage_hint, &opts).map_err(|e| e.to_string())?;
    let stage_u32 = kmtl_fn_type_from_stage(compiled.stage);

    let mut json = String::with_capacity(compiled.wgsl.len() + 512);
    json.push_str("{\"entryPoint\":");
    push_json_escaped(&mut json, &compiled.entry_point);
    let _ = write!(
        json,
        ",\"stage\":{},\"matrixTier\":{},\"workgroupSize\":[{},{},{}],\"bindings\":[",
        stage_u32,
        matrix_tier,
        compiled.workgroup_size[0],
        compiled.workgroup_size[1],
        compiled.workgroup_size[2]
    );
    let mut binding_count = 0usize;
    for b in &compiled.bindings {
        if binding_count > 0 {
            json.push(',');
        }
        binding_count += 1;
        let buffer_type = if b.read_only {
            "read-only-storage"
        } else {
            "storage"
        };
        let _ = write!(
            json,
            "{{\"kind\":\"buffer\",\"group\":{},\"binding\":{},\"readOnly\":{},\"atomic\":{},\"bufferType\":\"{}\"}}",
            b.group, b.binding, b.read_only, b.atomic, buffer_type
        );
    }
    for t in &compiled.graphics.textures {
        if binding_count > 0 {
            json.push(',');
        }
        binding_count += 1;
        let view_dim = texture_view_dimension(t.dim, t.is_storage);
        if t.is_storage {
            let fmt = t
                .storage_format
                .map(|sf| format!("{sf:?}").to_ascii_lowercase())
                .unwrap_or_else(|| "rgba32float".to_string());
            let access = storage_texture_access(t.access);
            let _ = write!(
                json,
                "{{\"kind\":\"storageTexture\",\"group\":{},\"binding\":{},\"viewDimension\":\"{}\",\"format\":\"{}\",\"access\":\"{}\"}}",
                t.group, t.binding, view_dim, fmt, access
            );
        } else {
            let multisampled = t.dim == TextureDim::D2Ms;
            let sample_type = texture_sample_type(t.sample_kind, multisampled);
            let _ = write!(
                json,
                "{{\"kind\":\"texture\",\"group\":{},\"binding\":{},\"viewDimension\":\"{}\",\"sampleType\":\"{}\",\"multisampled\":{}}}",
                t.group, t.binding, view_dim, sample_type, multisampled
            );
        }
    }
    for s in &compiled.graphics.samplers {
        if binding_count > 0 {
            json.push(',');
        }
        binding_count += 1;
        let sampler_type = if s.comparison {
            "comparison"
        } else {
            "filtering"
        };
        let _ = write!(
            json,
            "{{\"kind\":\"sampler\",\"group\":{},\"binding\":{},\"samplerType\":\"{}\",\"isConstexpr\":{}}}",
            s.group, s.binding, sampler_type, s.is_constexpr
        );
    }
    let _ = write!(
        json,
        "],\"graphics\":{{\"bindGroup\":{},\"writesDepth\":{},\"earlyFragmentTests\":{},\"vertexInputMask\":{},\"colorOutputMask\":{},\"textureMask\":{},\"samplerMask\":{},\"varyingLocations\":{{",
        compiled.graphics.bind_group,
        compiled.graphics.writes_depth,
        compiled.graphics.early_fragment_tests,
        compiled.graphics.vertex_input_mask(),
        compiled.graphics.color_output_mask(),
        compiled.texture_mask(),
        compiled.sampler_mask()
    );
    for (i, (k, loc)) in compiled.graphics.varying_location_map().iter().enumerate() {
        if i > 0 {
            json.push(',');
        }
        push_json_escaped(&mut json, k);
        let _ = write!(json, ":{loc}");
    }
    json.push_str("}},\"wgsl\":");
    push_json_escaped(&mut json, &compiled.wgsl);
    json.push('}');
    Ok(json.into_bytes())
}

/// Register and cache an Apple `.metallib` blob under `handle` in Wasm memory,
/// returning its NUL-separated compute kernel list in `vm_metal_compile_out_ptr()`.
/// Avoids copying multi-megabyte libraries across the JS/Wasm boundary on every compile.
///
/// # Safety
/// `data_ptr` must be valid for `data_len` readable bytes when `data_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn vm_metal_register_library(
    handle: u64,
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
        let replacing_len = st.metal_libraries.get(&handle).map_or(0, Vec::len);
        if replacing_len == 0 && st.metal_libraries.len() >= MAX_CACHED_METAL_LIBS {
            return st.set_error(format!(
                "cached metallib limit ({MAX_CACHED_METAL_LIBS}) exceeded"
            ));
        }
        let cur_total: usize = st.metal_libraries.values().map(Vec::len).sum();
        let next_total = cur_total.saturating_sub(replacing_len).saturating_add(data.len());
        if next_total > MAX_TOTAL_CACHED_METAL_BYTES {
            return st.set_error(format!(
                "cached metallib memory {next_total} exceeds {MAX_TOTAL_CACHED_METAL_BYTES} bytes"
            ));
        }
        let out = match list_metallib_names_nul(data) {
            Ok(v) => v,
            Err(e) => return st.set_error(e),
        };
        let Ok(len_i32) = i32::try_from(out.len()) else {
            return st.set_error("kernel name list exceeds i32".to_string());
        };
        st.metal_libraries.insert(handle, data.to_vec());
        st.metal_compile_out = out;
        len_i32
    })
}

/// Release a cached Apple `.metallib` previously registered with `vm_metal_register_library`.
#[no_mangle]
pub extern "C" fn vm_metal_unregister_library(handle: u64) {
    try_with_state((), |st| {
        st.metal_libraries.remove(&handle);
    });
}

/// Byte length of a cached `.metallib` previously registered under `handle` (0 if absent).
#[no_mangle]
pub extern "C" fn vm_metal_get_library_len(handle: u64) -> usize {
    try_with_state(0, |st| st.metal_libraries.get(&handle).map_or(0, Vec::len))
}

/// Pointer to a cached `.metallib` previously registered under `handle` (null if absent).
#[no_mangle]
pub extern "C" fn vm_metal_get_library_ptr(handle: u64) -> *const u8 {
    try_with_state(std::ptr::null(), |st| {
        st.metal_libraries
            .get(&handle)
            .map_or(std::ptr::null(), Vec::as_ptr)
    })
}

/// List all shader functions (`vertex=1`, `fragment=2`, `compute=3`) in a cached `.metallib`
/// as JSON `[{"name":"...","stage":1|2|3},...]`, stored in `vm_metal_compile_out_ptr()`.
#[no_mangle]
pub extern "C" fn vm_metal_list_library_functions(lib_handle: u64) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.metal_compile_out.clear();
        let Some(data) = st.metal_libraries.get(&lib_handle) else {
            return st.set_error(format!("unknown cached metallib handle {lib_handle}"));
        };
        let out = match list_metallib_functions_json(data) {
            Ok(v) => v,
            Err(e) => return st.set_error(e),
        };
        let Ok(len_i32) = i32::try_from(out.len()) else {
            return st.set_error("library function JSON exceeds i32".to_string());
        };
        st.metal_compile_out = out;
        len_i32
    })
}

/// Compile a compute kernel from a cached `.metallib` registered under `lib_handle`
/// with explicit function constants and negotiated WebGPU `matrix_tier` (0=T0, 1=T1, 2=T2).
/// Returns JSON byte length (`>= 0`) stored in `vm_metal_compile_out_ptr()`, or `-1` on error.
///
/// # Safety
/// All non-zero-length pointer/length pairs must point to valid readable linear memory.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vm_metal_compile_library_kernel(
    lib_handle: u64,
    name_ptr: *const u8,
    name_len: usize,
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
    consts_ptr: *const u8,
    consts_len: usize,
    dynamic_threadgroup_bytes: u32,
    matrix_tier: u32,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.metal_compile_out.clear();
        if name_len == 0 {
            return st.set_error("empty kernel name".to_string());
        }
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
        let Some(data) = st.metal_libraries.get(&lib_handle) else {
            return st.set_error(format!("unknown cached metallib handle {lib_handle}"));
        };
        let bytes = match compile_metallib_slice_to_json(
            data,
            name,
            Some(ShaderStageKind::Compute),
            wg_x,
            wg_y,
            wg_z,
            consts_raw,
            &[],
            dynamic_threadgroup_bytes,
            matrix_tier,
            None,
        ) {
            Ok(b) => b,
            Err(e) => return st.set_error(e),
        };
        let Ok(len_i32) = i32::try_from(bytes.len()) else {
            return st.set_error("compiled JSON exceeds i32".to_string());
        };
        st.metal_compile_out = bytes;
        len_i32
    })
}

/// Compile a compute kernel from a cached `.metallib` with optional exact Metal
/// `dispatchThreads` non-uniform grid bounds (`grid_x/y/z == 0` disables bounds).
///
/// # Safety
/// All non-zero-length pointer/length pairs must point to valid readable linear memory.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vm_metal_compile_library_kernel_grid(
    lib_handle: u64,
    name_ptr: *const u8,
    name_len: usize,
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
    consts_ptr: *const u8,
    consts_len: usize,
    dynamic_threadgroup_bytes: u32,
    matrix_tier: u32,
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.metal_compile_out.clear();
        if name_len == 0 {
            return st.set_error("empty kernel name".to_string());
        }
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
        let Some(data) = st.metal_libraries.get(&lib_handle) else {
            return st.set_error(format!("unknown cached metallib handle {lib_handle}"));
        };
        let grid_size = if grid_x > 0 && grid_y > 0 && grid_z > 0 {
            Some([grid_x, grid_y, grid_z])
        } else {
            None
        };
        let bytes = match compile_metallib_slice_to_json(
            data,
            name,
            Some(ShaderStageKind::Compute),
            wg_x,
            wg_y,
            wg_z,
            consts_raw,
            &[],
            dynamic_threadgroup_bytes,
            matrix_tier,
            grid_size,
        ) {
            Ok(b) => b,
            Err(e) => return st.set_error(e),
        };
        let Ok(len_i32) = i32::try_from(bytes.len()) else {
            return st.set_error("compiled JSON exceeds i32".to_string());
        };
        st.metal_compile_out = bytes;
        len_i32
    })
}

#[allow(clippy::too_many_arguments)]
fn compile_cached_library_shader_impl(
    st: &mut RuntimeState,
    lib_handle: u64,
    name: &str,
    stage: u32,
    consts_raw: &[u8],
    varying_locs_raw: &[u8],
    matrix_tier: u32,
) -> i32 {
    let stage_hint = match stage_hint_from_kmtl(stage) {
        Ok(h) => h,
        Err(e) => return st.set_error(e),
    };
    let Some(data) = st.metal_libraries.get(&lib_handle) else {
        return st.set_error(format!("unknown cached library handle {lib_handle}"));
    };
    if is_binary_air_payload(data) || stage == KMTL_FN_TYPE_KERNEL {
        let bytes = match compile_metallib_slice_to_json(
            data,
            name,
            stage_hint,
            64,
            1,
            1,
            consts_raw,
            varying_locs_raw,
            0,
            matrix_tier,
            None,
        ) {
            Ok(b) => b,
            Err(e) => return st.set_error(e),
        };
        let Ok(len_i32) = i32::try_from(bytes.len()) else {
            return st.set_error("compiled JSON exceeds i32".to_string());
        };
        st.metal_compile_out = bytes;
        return len_i32;
    }
    if let Ok(wgsl_src) = std::str::from_utf8(data) {
        let mut json = String::with_capacity(wgsl_src.len() + 128);
        json.push_str("{\"entryPoint\":");
        push_json_escaped(&mut json, name);
        let _ = write!(json, ",\"stage\":{stage},\"bindings\":[],\"wgsl\":");
        push_json_escaped(&mut json, wgsl_src);
        json.push('}');
        let bytes = json.into_bytes();
        let Ok(len_i32) = i32::try_from(bytes.len()) else {
            return st.set_error("WGSL JSON exceeds i32".to_string());
        };
        st.metal_compile_out = bytes;
        return len_i32;
    }
    st.set_error("unsupported binary graphics library payload".to_string())
}

/// Compile a vertex (`stage=1`), fragment (`stage=2`), compute (`stage=3`), or auto-detected
/// (`stage=0`) shader from a cached library registered under `lib_handle`.
///
/// Binary `.metallib` / AIR shaders compile via `air2-naga` (`compile_metallib_shader_to_wgsl`)
/// emitting complete buffer/texture/sampler bindings and `GraphicsReflection` metadata; direct WGSL
/// libraries pass through with metadata.
///
/// # Safety
/// All non-zero-length pointer/length pairs must point to valid readable linear memory.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vm_metal_compile_library_shader(
    lib_handle: u64,
    name_ptr: *const u8,
    name_len: usize,
    stage: u32,
    consts_ptr: *const u8,
    consts_len: usize,
    matrix_tier: u32,
) -> i32 {
    unsafe {
        vm_metal_compile_library_shader_with_varyings(
            lib_handle,
            name_ptr,
            name_len,
            stage,
            consts_ptr,
            consts_len,
            std::ptr::null(),
            0,
            matrix_tier,
        )
    }
}

/// Compile a vertex (`stage=1`), fragment (`stage=2`), compute (`stage=3`), or auto-detected
/// (`stage=0`) shader from a cached library with optional newline-separated `key=loc` inter-stage
/// varying location overrides (matching `CompileOptions::varying_locations`).
///
/// # Safety
/// All non-zero-length pointer/length pairs must point to valid readable linear memory.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn vm_metal_compile_library_shader_with_varyings(
    lib_handle: u64,
    name_ptr: *const u8,
    name_len: usize,
    stage: u32,
    consts_ptr: *const u8,
    consts_len: usize,
    varying_locs_ptr: *const u8,
    varying_locs_len: usize,
    matrix_tier: u32,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.metal_compile_out.clear();
        if name_len == 0 {
            return st.set_error("empty shader entry point name".to_string());
        }
        let name_bytes = match unsafe { checked_slice(name_ptr, name_len, 256) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        let Ok(name) = std::str::from_utf8(name_bytes) else {
            return st.set_error("shader name is not valid UTF-8".to_string());
        };
        let consts_raw =
            match unsafe { checked_slice(consts_ptr, consts_len, MAX_METAL_CONSTS_FFI_BYTES) } {
                Ok(s) => s,
                Err(e) => return st.set_error(e.to_string()),
            };
        let varying_locs_raw = match unsafe {
            checked_slice(varying_locs_ptr, varying_locs_len, MAX_VARYING_LOCS_FFI_BYTES)
        } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        compile_cached_library_shader_impl(
            st,
            lib_handle,
            name,
            stage,
            consts_raw,
            varying_locs_raw,
            matrix_tier,
        )
    })
}

/// List all shader function names (`vertex`, `fragment`, `compute`) inside an Apple `.metallib`
/// as NUL-separated UTF-8 bytes.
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
        let out = match list_metallib_names_nul(data) {
            Ok(v) => v,
            Err(e) => return st.set_error(e),
        };
        let Ok(len_i32) = i32::try_from(out.len()) else {
            return st.set_error("kernel name list exceeds i32".to_string());
        };
        st.metal_compile_out = out;
        len_i32
    })
}

/// Translate an Apple `.metallib` compute kernel to validated WebGPU WGSL + JSON metadata via `air2-naga`.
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
    dynamic_threadgroup_bytes: u32,
) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.metal_compile_out.clear();
        if data_len == 0 || name_len == 0 {
            return st.set_error("empty metallib or kernel name".to_string());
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
        let bytes = match compile_metallib_slice_to_json(
            data,
            name,
            Some(ShaderStageKind::Compute),
            wg_x,
            wg_y,
            wg_z,
            consts_raw,
            &[],
            dynamic_threadgroup_bytes,
            WEBGPU_MATRIX_TIER_BASELINE,
            None,
        ) {
            Ok(b) => b,
            Err(e) => return st.set_error(e),
        };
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

/// Capture a complete live `KWSN` snapshot of the running VM into the snapshot staging buffer.
///
/// `compression`: `0 = raw`, `1 = lz4`, `2 = deflate`.
/// Returns `0` on success (read via `vm_snapshot_ptr()` and `vm_snapshot_len()`, then release
/// with `vm_snapshot_clear()`), `-2` if VirtIO-Metal is currently busy, or `-1` on other errors.
#[no_mangle]
pub extern "C" fn vm_save_snapshot(compression: u32) -> i32 {
    try_with_state(VM_SNAPSHOT_ERR_GENERIC, |st| {
        st.last_error.clear();
        st.snapshot_staging.clear();
        st.snapshot_flat_cache.clear();
        st.snapshot_flat_cache.shrink_to_fit();

        let Some(ref mut machine) = st.machine else {
            return st.set_error("no active VM instance".to_string());
        };
        if let Err(e) = machine.check_metal_snapshot_idle() {
            machine.set_metal_host_checkpoint(Vec::new());
            st.last_error = e;
            return VM_SNAPSHOT_ERR_METAL_BUSY;
        }
        let Ok(comp_u8) = u8::try_from(compression) else {
            machine.set_metal_host_checkpoint(Vec::new());
            return st.set_error(format!("invalid snapshot compression id {compression}"));
        };
        let comp = match SnapshotCompression::from_u8(comp_u8) {
            Ok(c) => c,
            Err(e) => {
                machine.set_metal_host_checkpoint(Vec::new());
                return st.set_error(e);
            }
        };
        let res = machine.save_snapshot_chunked(comp);
        machine.set_metal_host_checkpoint(Vec::new());
        match res {
            Ok((buf, _stats)) => {
                st.snapshot_staging = buf;
                0
            }
            Err(e) => st.set_error(e),
        }
    })
}

/// Number of fixed-size staging chunks in the most recently captured `KWSN` snapshot.
#[no_mangle]
pub extern "C" fn vm_snapshot_chunk_count() -> usize {
    try_with_state(0, |st| st.snapshot_staging.chunks().len())
}

/// Pointer to chunk `idx` of the most recently captured `KWSN` snapshot.
#[no_mangle]
pub extern "C" fn vm_snapshot_chunk_ptr(idx: usize) -> *const u8 {
    try_with_state(std::ptr::null(), |st| {
        st.snapshot_staging
            .chunks()
            .get(idx)
            .map_or(std::ptr::null(), Vec::as_ptr)
    })
}

/// Byte length of chunk `idx` of the most recently captured `KWSN` snapshot.
#[no_mangle]
pub extern "C" fn vm_snapshot_chunk_len(idx: usize) -> usize {
    try_with_state(0, |st| {
        st.snapshot_staging.chunks().get(idx).map_or(0, Vec::len)
    })
}

/// Pointer to the most recently captured `KWSN` snapshot bytes as a contiguous slice
/// (lazily flattened from the chunked staging buffer).
///
/// Transcode any valid compressed `KWSN` snapshot in Wasm memory into an uncompressed
/// sparse (`Raw`) `KWSN` stored in the chunked snapshot staging buffer without touching
/// any live VM state. Returns `0` on success or `-1` on error.
///
/// # Safety
/// `ptr` must be valid for `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn vm_transcode_snapshot_raw(ptr: *const u8, len: usize) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.snapshot_staging.clear();
        st.snapshot_flat_cache.clear();
        st.snapshot_flat_cache.shrink_to_fit();

        let data = match unsafe { checked_slice(ptr, len, MAX_FFI_SLICE_LEN) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };
        match transcode_kwsn_to_raw(data) {
            Ok(buf) => {
                st.snapshot_staging = buf;
                0
            }
            Err(e) => st.set_error(e),
        }
    })
}

/// Pointer to the most recently captured `KWSN` snapshot bytes as a contiguous slice
/// (prefer `vm_snapshot_chunk_*` in Wasm to avoid flattening into a single large allocation).
#[no_mangle]
pub extern "C" fn vm_snapshot_ptr() -> *const u8 {
    try_with_state(std::ptr::null(), |st| {
        let chunks = st.snapshot_staging.chunks();
        if chunks.is_empty() {
            return std::ptr::null();
        }
        if chunks.len() == 1 {
            return chunks[0].as_ptr();
        }
        let total = st.snapshot_staging.total_len();
        if st.snapshot_flat_cache.len() != total {
            st.snapshot_flat_cache.clear();
            if st.snapshot_flat_cache.try_reserve_exact(total).is_err() {
                return std::ptr::null();
            }
            for c in chunks {
                st.snapshot_flat_cache.extend_from_slice(c);
            }
        }
        st.snapshot_flat_cache.as_ptr()
    })
}

/// Total byte length of the most recently captured `KWSN` snapshot in the staging buffer.
#[no_mangle]
pub extern "C" fn vm_snapshot_len() -> usize {
    try_with_state(0, |st| st.snapshot_staging.total_len())
}

/// Clear and release memory backing the captured `KWSN` snapshot staging buffer.
#[no_mangle]
pub extern "C" fn vm_snapshot_clear() {
    try_with_state((), |st| {
        st.snapshot_staging.clear();
        st.snapshot_flat_cache.clear();
        st.snapshot_flat_cache.shrink_to_fit();
    });
}

/// Destroy the current VM instance and release guest RAM.
#[no_mangle]
pub extern "C" fn vm_destroy() {
    clear_smp_machine();
    try_with_state((), |st| {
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

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE_METALLIB: &[u8] =
        include_bytes!("../../virtio-metal/tests/fixtures/real_apple_kernels.metallib");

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

        // Static threadgroup kernel compiles cleanly with dynamic_threadgroup_bytes = 0.
        let matmul = b"matmul_tiled";
        let matmul_len = unsafe {
            vm_metal_compile_metallib(
                FIXTURE_METALLIB.as_ptr(),
                FIXTURE_METALLIB.len(),
                matmul.as_ptr(),
                matmul.len(),
                16,
                16,
                1,
                std::ptr::null(),
                0,
                0,
            )
        };
        assert!(matmul_len > 0, "expected static-TG matmul_tiled WGSL JSON");
        let matmul_ptr = vm_metal_compile_out_ptr();
        let matmul_json =
            std::str::from_utf8(unsafe { slice::from_raw_parts(matmul_ptr, matmul_len as usize) })
                .unwrap();
        assert!(matmul_json.contains("var<workgroup>"));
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
                0,
            )
        };
        assert_eq!(rc, -1);

        // Reject dynamic_threadgroup_bytes above MAX_DYNAMIC_TG_BYTES (32768).
        let vec_add = b"vec_add";
        let rc = unsafe {
            vm_metal_compile_metallib(
                FIXTURE_METALLIB.as_ptr(),
                FIXTURE_METALLIB.len(),
                vec_add.as_ptr(),
                vec_add.len(),
                64,
                1,
                1,
                std::ptr::null(),
                0,
                MAX_DYNAMIC_TG_BYTES + 16,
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

    fn make_test_vm_for_wasm_entry(with_metal: bool) -> (Machine, Option<SharedMemoryRegion>) {
        use kido_arm64_core::SystemBus;
        use kido_devices::boot::{PCIE_ECAM_HIGH_BASE, PCIE_MMIO64_BASE};
        use kido_devices::memory::RAM_BASE;
        use kido_devices::pci::{VIRTIO_COMMON_OFF, VIRTIO_NOTIFY_OFF};
        use kido_devices::virtio::queue::{VRING_DESC_F_NEXT, VRING_DESC_F_WRITE};
        use kido_devices::virtio::{
            VIRTIO_STATUS_ACKNOWLEDGE, VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK,
            VIRTIO_STATUS_FEATURES_OK,
        };

        let mut vm = Machine::new(4 * 1024 * 1024, 1_750_000_000).unwrap();
        let counters = ChunkedDiskCounters::new();
        let disk = ChunkedDisk::new(
            WasmChunkFetcher,
            64 * 1024,
            16 * 1024,
            ChunkCompression::Lz4,
            vec![0u8; 1], // all chunks sparse/zero so base reads never invoke host fetch
            counters,
        )
        .unwrap();
        vm.attach_blk(Box::new(disk)).unwrap();
        vm.attach_virtio_device(
            DEFAULT_NET_PCI_SLOT,
            Box::new(VirtioNet::new(DEFAULT_GUEST_MAC)),
        )
        .unwrap();

        let mut metal_shm = None;
        if with_metal {
            let shm = SharedMemoryRegion::new(2 * 1024 * 1024).unwrap();
            let shm_cfg = ShmBarConfig::from_region(&shm).unwrap();
            let metal = VirtioMetal::new_async(shm.clone(), DeviceCaps::default());
            vm.attach_virtio_device_at_with_shm(
                DEFAULT_METAL_PCI_SLOT,
                Box::new(metal),
                Some(shm_cfg),
            )
            .unwrap();

            let ecam3 = PCIE_ECAM_HIGH_BASE + ((DEFAULT_METAL_PCI_SLOT as u64) << 15);
            let bar0_m: u64 = 0x1000_8000;
            let bar4_m: u64 = PCIE_MMIO64_BASE + 0x0400_0000;
            vm.bus.mmio_write(ecam3 + 0x10, 4, bar0_m);
            vm.bus.mmio_write(ecam3 + 0x20, 4, bar4_m as u32 as u64);
            vm.bus.mmio_write(ecam3 + 0x24, 4, (bar4_m >> 32) as u32 as u64);
            vm.bus.mmio_write(ecam3 + 0x04, 2, 0x0006);
            let common_m = bar0_m + VIRTIO_COMMON_OFF as u64;
            vm.bus.mmio_write(
                common_m + 0x14,
                1,
                (VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER) as u64,
            );
            vm.bus.mmio_write(common_m + 0x08, 4, 1);
            vm.bus.mmio_write(common_m + 0x0c, 4, 1);
            vm.bus.mmio_write(
                common_m + 0x14,
                1,
                (VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK)
                    as u64,
            );
            vm.bus.mmio_write(common_m + 0x16, 2, 0);
            vm.bus.mmio_write(common_m + 0x20, 8, RAM_BASE + 0x4_0000);
            vm.bus.mmio_write(common_m + 0x28, 8, RAM_BASE + 0x4_1000);
            vm.bus.mmio_write(common_m + 0x30, 8, RAM_BASE + 0x4_2000);
            vm.bus.mmio_write(common_m + 0x18, 2, 16);
            vm.bus.mmio_write(common_m + 0x1c, 2, 1);
            vm.bus.mmio_write(
                common_m + 0x14,
                1,
                (VIRTIO_STATUS_ACKNOWLEDGE
                    | VIRTIO_STATUS_DRIVER
                    | VIRTIO_STATUS_FEATURES_OK
                    | VIRTIO_STATUS_DRIVER_OK) as u64,
            );
            metal_shm = Some(shm);
        }

        // Probe VirtIO-Blk at slot 1 and write initial checkpoint data to sector 8.
        let ecam1 = PCIE_ECAM_HIGH_BASE + (1u64 << 15);
        let bar0: u64 = 0x1000_0000;
        vm.bus.mmio_write(ecam1 + 0x10, 4, bar0);
        vm.bus.mmio_write(ecam1 + 0x04, 2, 0x0006);
        let common = bar0 + VIRTIO_COMMON_OFF as u64;
        vm.bus.mmio_write(
            common + 0x14,
            1,
            (VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER) as u64,
        );
        vm.bus.mmio_write(common + 0x08, 4, 1);
        vm.bus.mmio_write(common + 0x0c, 4, 1);
        vm.bus.mmio_write(
            common + 0x14,
            1,
            (VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK) as u64,
        );
        vm.bus.mmio_write(common + 0x16, 2, 0);
        vm.bus.mmio_write(common + 0x20, 8, RAM_BASE + 0x1_0000);
        vm.bus.mmio_write(common + 0x28, 8, RAM_BASE + 0x1_1000);
        vm.bus.mmio_write(common + 0x30, 8, RAM_BASE + 0x1_2000);
        vm.bus.mmio_write(common + 0x18, 2, 16);
        vm.bus.mmio_write(common + 0x1c, 2, 1);
        vm.bus.mmio_write(
            common + 0x14,
            1,
            (VIRTIO_STATUS_ACKNOWLEDGE
                | VIRTIO_STATUS_DRIVER
                | VIRTIO_STATUS_FEATURES_OK
                | VIRTIO_STATUS_DRIVER_OK) as u64,
        );

        // Write "CHECKPOINT_V1" into disk sector 8 via VirtIO-Blk VQ0.
        let hdr_gpa = RAM_BASE + 0x1_5000;
        let buf_gpa = RAM_BASE + 0x1_6000;
        let status_gpa = RAM_BASE + 0x1_5100;
        let mut req = [0u8; 16];
        req[0..4].copy_from_slice(&1u32.to_le_bytes()); // VIRTIO_BLK_T_OUT
        req[8..16].copy_from_slice(&8u64.to_le_bytes());
        vm.bus.ram.write_slice(hdr_gpa, &req).unwrap();
        let mut sec = [0u8; 512];
        sec[0..13].copy_from_slice(b"CHECKPOINT_V1");
        vm.bus.ram.write_slice(buf_gpa, &sec).unwrap();
        vm.bus.ram.write_u8(status_gpa, 0xFF).unwrap();

        let desc = RAM_BASE + 0x1_0000;
        let mut write_d = |idx: u16, addr: u64, len: u32, flags: u16, next: u16| {
            let mut raw = [0u8; 16];
            raw[0..8].copy_from_slice(&addr.to_le_bytes());
            raw[8..12].copy_from_slice(&len.to_le_bytes());
            raw[12..14].copy_from_slice(&flags.to_le_bytes());
            raw[14..16].copy_from_slice(&next.to_le_bytes());
            vm.bus
                .ram
                .write_slice(desc + (idx as u64) * 16, &raw)
                .unwrap();
        };
        write_d(0, hdr_gpa, 16, VRING_DESC_F_NEXT, 1);
        write_d(1, buf_gpa, 512, VRING_DESC_F_NEXT, 2);
        write_d(2, status_gpa, 1, VRING_DESC_F_WRITE, 0);
        vm.bus.ram.store_u16_le(RAM_BASE + 0x1_1004, 0).unwrap();
        vm.bus.ram.store_u16_le(RAM_BASE + 0x1_1002, 1).unwrap();
        vm.bus.mmio_write(bar0 + VIRTIO_NOTIFY_OFF as u64, 2, 0);
        assert_eq!(vm.bus.ram.read_u8(status_gpa).unwrap(), 0);

        vm.bus.ram.write_slice(RAM_BASE + 0x8000, b"RAM_V1_MARKER").unwrap();
        vm.cpu.x[0] = 0xCAFE_0001;
        (vm, metal_shm)
    }

    fn blk_read_sector_in_state(sector: u64, next_avail: &mut u16) -> [u8; 512] {
        use kido_arm64_core::SystemBus;
        use kido_devices::memory::RAM_BASE;
        use kido_devices::pci::VIRTIO_NOTIFY_OFF;
        use kido_devices::virtio::queue::{VRING_DESC_F_NEXT, VRING_DESC_F_WRITE};

        let mut out = [0u8; 512];
        try_with_state((), |st| {
            let Some(ActiveMachine::Single(vm)) = st.machine.as_mut() else {
                panic!("expected single-vCPU machine");
            };
            let hdr_gpa = RAM_BASE + 0x1_5000;
            let buf_gpa = RAM_BASE + 0x1_6000;
            let status_gpa = RAM_BASE + 0x1_5100;
            let mut req = [0u8; 16];
            req[8..16].copy_from_slice(&sector.to_le_bytes());
            vm.bus.ram.write_slice(hdr_gpa, &req).unwrap();
            vm.bus.ram.zero_range(buf_gpa, 512).unwrap();
            vm.bus.ram.write_u8(status_gpa, 0xFF).unwrap();

            let desc = RAM_BASE + 0x1_0000;
            let mut write_d = |idx: u16, addr: u64, len: u32, flags: u16, next: u16| {
                let mut raw = [0u8; 16];
                raw[0..8].copy_from_slice(&addr.to_le_bytes());
                raw[8..12].copy_from_slice(&len.to_le_bytes());
                raw[12..14].copy_from_slice(&flags.to_le_bytes());
                raw[14..16].copy_from_slice(&next.to_le_bytes());
                vm.bus
                    .ram
                    .write_slice(desc + (idx as u64) * 16, &raw)
                    .unwrap();
            };
            write_d(0, hdr_gpa, 16, VRING_DESC_F_NEXT, 1);
            write_d(1, buf_gpa, 512, VRING_DESC_F_NEXT | VRING_DESC_F_WRITE, 2);
            write_d(2, status_gpa, 1, VRING_DESC_F_WRITE, 0);
            let slot = (*next_avail as u64) % 16;
            vm.bus
                .ram
                .store_u16_le(RAM_BASE + 0x1_1004 + slot * 2, 0)
                .unwrap();
            *next_avail = next_avail.wrapping_add(1);
            vm.bus
                .ram
                .store_u16_le(RAM_BASE + 0x1_1002, *next_avail)
                .unwrap();
            vm.bus.mmio_write(0x1000_0000 + VIRTIO_NOTIFY_OFF as u64, 2, 0);
            assert_eq!(vm.bus.ram.read_u8(status_gpa).unwrap(), 0);
            vm.bus.ram.read_slice(buf_gpa, &mut out).unwrap();
        });
        out
    }

    #[test]
    fn wasm_entry_live_snapshot_save_mutate_restore_rollback() {
        use kido_arm64_core::SystemBus;
        use kido_devices::memory::RAM_BASE;
        use kido_devices::pci::VIRTIO_NOTIFY_OFF;
        use kido_devices::virtio::queue::{VRING_DESC_F_NEXT, VRING_DESC_F_WRITE};

        vm_destroy();
        // Configure disk and metal matching the test VM so vm_restore_snapshot succeeds.
        let bmp = [0u8; 1];
        assert_eq!(
            unsafe { vm_configure_disk(64 * 1024, 16 * 1024, 1, bmp.as_ptr(), bmp.len()) },
            0
        );
        let adapter = b"Test GPU";
        assert_eq!(
            unsafe {
                vm_configure_metal(
                    1,
                    adapter.as_ptr(),
                    adapter.len(),
                    16,
                    16 * 1024 * 1024,
                    256,
                    256,
                    64,
                    32768,
                    32,
                    65535,
                )
            },
            0
        );

        let (vm, shm) = make_test_vm_for_wasm_entry(true);
        try_with_state((), |st| {
            st.machine = Some(ActiveMachine::Single(vm));
            st.metal_shm = shm;
        });

        // Capture live LZ4 snapshot via Wasm FFI export.
        assert_eq!(vm_save_snapshot(1), 0);
        let len = vm_snapshot_len();
        assert!(len > 56);
        let ptr = vm_snapshot_ptr();
        assert!(!ptr.is_null());
        let saved = unsafe { slice::from_raw_parts(ptr, len) }.to_vec();
        assert_eq!(&saved[0..4], b"KWSN");
        vm_snapshot_clear();
        assert_eq!(vm_snapshot_len(), 0);

        // Mutate live VM RAM, CPU, and dirty disk sector 8.
        try_with_state((), |st| {
            let Some(ActiveMachine::Single(vm)) = st.machine.as_mut() else {
                panic!("expected single-vCPU machine");
            };
            vm.cpu.x[0] = 0xDEAD_9999;
            vm.bus.ram.write_slice(RAM_BASE + 0x8000, b"RAM_V2_MUTATE").unwrap();

            let hdr_gpa = RAM_BASE + 0x1_5000;
            let buf_gpa = RAM_BASE + 0x1_6000;
            let status_gpa = RAM_BASE + 0x1_5100;
            let mut req = [0u8; 16];
            req[0..4].copy_from_slice(&1u32.to_le_bytes());
            req[8..16].copy_from_slice(&8u64.to_le_bytes());
            vm.bus.ram.write_slice(hdr_gpa, &req).unwrap();
            let mut sec = [0u8; 512];
            sec[0..10].copy_from_slice(b"MUTATED_V2");
            vm.bus.ram.write_slice(buf_gpa, &sec).unwrap();
            vm.bus.ram.write_u8(status_gpa, 0xFF).unwrap();

            let desc = RAM_BASE + 0x1_0000;
            let mut write_d = |idx: u16, addr: u64, len: u32, flags: u16, next: u16| {
                let mut raw = [0u8; 16];
                raw[0..8].copy_from_slice(&addr.to_le_bytes());
                raw[8..12].copy_from_slice(&len.to_le_bytes());
                raw[12..14].copy_from_slice(&flags.to_le_bytes());
                raw[14..16].copy_from_slice(&next.to_le_bytes());
                vm.bus
                    .ram
                    .write_slice(desc + (idx as u64) * 16, &raw)
                    .unwrap();
            };
            write_d(0, hdr_gpa, 16, VRING_DESC_F_NEXT, 1);
            write_d(1, buf_gpa, 512, VRING_DESC_F_NEXT, 2);
            write_d(2, status_gpa, 1, VRING_DESC_F_WRITE, 0);
            vm.bus.ram.store_u16_le(RAM_BASE + 0x1_1006, 0).unwrap();
            vm.bus.ram.store_u16_le(RAM_BASE + 0x1_1002, 2).unwrap();
            vm.bus.mmio_write(0x1000_0000 + VIRTIO_NOTIFY_OFF as u64, 2, 0);
            assert_eq!(vm.bus.ram.read_u8(status_gpa).unwrap(), 0);
        });

        let mut avail = 2u16;
        let mutated_sec = blk_read_sector_in_state(8, &mut avail);
        assert_eq!(&mutated_sec[0..10], b"MUTATED_V2");

        // Restore saved snapshot in-place and confirm exact rollback.
        assert_eq!(unsafe { vm_restore_snapshot(saved.as_ptr(), saved.len()) }, 0);
        try_with_state((), |st| {
            let Some(ActiveMachine::Single(vm)) = st.machine.as_ref() else {
                panic!("expected single-vCPU machine");
            };
            assert_eq!(vm.cpu.x[0], 0xCAFE_0001);
            let mut ram_got = [0u8; 13];
            vm.bus.ram.read_slice(RAM_BASE + 0x8000, &mut ram_got).unwrap();
            assert_eq!(&ram_got, b"RAM_V1_MARKER");
        });
        let mut restored_avail = 1u16;
        let rolled_back_sec = blk_read_sector_in_state(8, &mut restored_avail);
        assert_eq!(&rolled_back_sec[0..13], b"CHECKPOINT_V1");

        vm_destroy();
    }

    #[test]
    fn wasm_entry_live_snapshot_returns_distinct_metal_busy_error() {
        use kido_arm64_core::SystemBus;
        use kido_devices::memory::RAM_BASE;
        use kido_devices::pci::VIRTIO_NOTIFY_OFF;
        use kido_virtio_metal::{KmtlOpcode, KmtlReqHdr, KMTL_RESP_HDR_LEN};

        vm_destroy();
        // No active VM returns generic error (-1).
        assert_eq!(vm_save_snapshot(1), VM_SNAPSHOT_ERR_GENERIC);

        let (vm, shm) = make_test_vm_for_wasm_entry(true);
        try_with_state((), |st| {
            st.machine = Some(ActiveMachine::Single(vm));
            st.metal_shm = shm;
        });

        // Idle Metal VM snapshots cleanly.
        assert_eq!(vm_save_snapshot(1), 0);
        assert!(vm_snapshot_len() > 56);
        vm_snapshot_clear();
        assert_eq!(vm_snapshot_len(), 0);

        // Open a Metal client via VQ0 so VirtioMetal becomes busy.
        let send_metal_op = |avail_idx: u16, op: KmtlOpcode, arg0: u64| {
            try_with_state((), |st| {
                let Some(ActiveMachine::Single(vm)) = st.machine.as_mut() else {
                    panic!("expected single-vCPU machine");
                };
                let req = KmtlReqHdr::new(op, 7, 0, arg0, 0).encode();
                let req_gpa = RAM_BASE + 0x5_0000;
                let resp_gpa = RAM_BASE + 0x5_1000;
                vm.bus.ram.write_slice(req_gpa, &req).unwrap();
                vm.bus
                    .ram
                    .zero_range(resp_gpa, KMTL_RESP_HDR_LEN + 64)
                    .unwrap();
                let desc = RAM_BASE + 0x4_0000;
                vm.bus.ram.write_slice(desc, &req_gpa.to_le_bytes()).unwrap();
                vm.bus
                    .ram
                    .write_slice(desc + 8, &(req.len() as u32).to_le_bytes())
                    .unwrap();
                vm.bus.ram.write_slice(desc + 12, &1u16.to_le_bytes()).unwrap();
                vm.bus.ram.write_slice(desc + 14, &1u16.to_le_bytes()).unwrap();

                let d1 = desc + 16;
                vm.bus.ram.write_slice(d1, &resp_gpa.to_le_bytes()).unwrap();
                vm.bus
                    .ram
                    .write_slice(d1 + 8, &((KMTL_RESP_HDR_LEN + 64) as u32).to_le_bytes())
                    .unwrap();
                vm.bus.ram.write_slice(d1 + 12, &2u16.to_le_bytes()).unwrap();
                vm.bus.ram.write_slice(d1 + 14, &0u16.to_le_bytes()).unwrap();

                let slot = (avail_idx as u64) % 16;
                vm.bus
                    .ram
                    .store_u16_le(RAM_BASE + 0x4_1004 + slot * 2, 0)
                    .unwrap();
                vm.bus
                    .ram
                    .store_u16_le(RAM_BASE + 0x4_1002, avail_idx + 1)
                    .unwrap();
                vm.bus.mmio_write(0x1000_8000 + VIRTIO_NOTIFY_OFF as u64, 2, 0);
            });
        };

        send_metal_op(0, KmtlOpcode::ClientOpen, 0);
        // Live Metal client with no in-flight async RPC now checkpoints cleanly!
        let fake_host_cp = b"KMGP\x01\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00{}";
        assert_eq!(
            unsafe { vm_metal_set_host_checkpoint(fake_host_cp.as_ptr(), fake_host_cp.len()) },
            0
        );
        // Write non-zero sentinel into BAR4 SHM to verify SHM page round-trip.
        unsafe {
            let shm_ptr = vm_metal_shm_ptr();
            assert!(!shm_ptr.is_null());
            *shm_ptr.add(4096) = 0x5A;
            *shm_ptr.add(4097) = 0xA5;
        }
        assert_eq!(vm_save_snapshot(1), 0);
        assert!(vm_snapshot_len() > 56);
        let saved = unsafe { slice::from_raw_parts(vm_snapshot_ptr(), vm_snapshot_len()) }.to_vec();
        vm_snapshot_clear();

        // Configure disk and WebGPU Metal before restoring a live GPU snapshot.
        let bmp = [0u8; 1];
        assert_eq!(
            unsafe { vm_configure_disk(64 * 1024, 16 * 1024, 1, bmp.as_ptr(), bmp.len()) },
            0
        );
        let adapter = b"Test GPU";
        assert_eq!(
            unsafe {
                vm_configure_metal(
                    1,
                    adapter.as_ptr(),
                    adapter.len(),
                    2,
                    2 * 1024 * 1024,
                    256,
                    256,
                    64,
                    16384,
                    1,
                    65535,
                )
            },
            0
        );
        // Restore live Metal snapshot and verify SHM + host checkpoint survived intact.
        assert_eq!(
            unsafe { vm_restore_snapshot(saved.as_ptr(), saved.len()) },
            0
        );
        assert_eq!(vm_metal_host_checkpoint_len(), fake_host_cp.len());
        let restored_cp = unsafe {
            slice::from_raw_parts(
                vm_metal_host_checkpoint_ptr(),
                vm_metal_host_checkpoint_len(),
            )
        };
        assert_eq!(restored_cp, fake_host_cp);
        vm_metal_clear_host_checkpoint();
        assert_eq!(vm_metal_host_checkpoint_len(), 0);
        unsafe {
            let shm_ptr = vm_metal_shm_ptr();
            assert_eq!(*shm_ptr.add(4096), 0x5A);
            assert_eq!(*shm_ptr.add(4097), 0xA5);
        }

        // Verify CreateBuffer on the restored active client queues an async host request,
        // and snapshot returns VM_SNAPSHOT_ERR_METAL_BUSY while an async RPC is genuinely in-flight.
        send_metal_op(1, KmtlOpcode::CreateBuffer, 16384);
        assert_eq!(vm_metal_has_pending_req(), 1);
        assert_eq!(vm_save_snapshot(1), VM_SNAPSHOT_ERR_METAL_BUSY);
        assert_eq!(vm_snapshot_len(), 0);
        let err_len = vm_last_error_len();
        let err_str = std::str::from_utf8(unsafe {
            slice::from_raw_parts(vm_last_error_ptr(), err_len)
        })
        .unwrap();
        assert!(
            err_str.contains("pending async"),
            "unexpected err: {err_str}"
        );
        // Drain and complete the pending CreateBuffer request; quiesced snapshot succeeds again.
        let req_len = vm_metal_take_req();
        assert!(req_len >= 24);
        let req_id = unsafe {
            let p = vm_metal_req_ptr();
            u64::from_le_bytes(slice::from_raw_parts(p, 8).try_into().unwrap())
        };
        assert_eq!(
            unsafe { vm_metal_complete_req(req_id, 0, 0, 0, std::ptr::null(), 0) },
            0
        );
        assert_eq!(vm_metal_flush_completions(), 0);
        assert_eq!(vm_save_snapshot(1), 0);
        assert!(vm_snapshot_len() > 56);
        vm_snapshot_clear();
        vm_destroy();
    }

    #[test]
    fn wasm_entry_live_snapshot_raw_roundtrip() {
        use kido_devices::memory::RAM_BASE;

        vm_destroy();
        let bmp = [0u8; 1];
        assert_eq!(
            unsafe { vm_configure_disk(64 * 1024, 16 * 1024, 1, bmp.as_ptr(), bmp.len()) },
            0
        );
        let adapter = b"Test GPU";
        assert_eq!(
            unsafe {
                vm_configure_metal(
                    1,
                    adapter.as_ptr(),
                    adapter.len(),
                    16,
                    16 * 1024 * 1024,
                    256,
                    256,
                    64,
                    32768,
                    32,
                    65535,
                )
            },
            0
        );

        let (vm, shm) = make_test_vm_for_wasm_entry(true);
        try_with_state((), |st| {
            st.machine = Some(ActiveMachine::Single(vm));
            st.metal_shm = shm;
        });

        // Capture live Raw sparse snapshot (compression id 0) for fast worker-to-worker fork.
        assert_eq!(vm_save_snapshot(0), 0);
        let len = vm_snapshot_len();
        assert!(len > 56);
        let ptr = vm_snapshot_ptr();
        assert!(!ptr.is_null());
        let saved = unsafe { slice::from_raw_parts(ptr, len) }.to_vec();
        assert_eq!(&saved[0..4], b"KWSN");
        assert_eq!(saved[12], SnapshotCompression::Raw as u8);
        vm_snapshot_clear();

        // Mutate CPU and RAM, then restore from Raw snapshot and confirm exact rollback.
        try_with_state((), |st| {
            let Some(ActiveMachine::Single(vm)) = st.machine.as_mut() else {
                panic!("expected single-vCPU machine");
            };
            vm.cpu.x[0] = 0xBEEF_1234;
            vm.bus
                .ram
                .write_slice(RAM_BASE + 0x8000, b"RAW_MUTATED!!")
                .unwrap();
        });

        assert_eq!(
            unsafe { vm_restore_snapshot(saved.as_ptr(), saved.len()) },
            0
        );
        try_with_state((), |st| {
            let Some(ActiveMachine::Single(vm)) = st.machine.as_ref() else {
                panic!("expected single-vCPU machine");
            };
            assert_eq!(vm.cpu.x[0], 0xCAFE_0001);
            let mut ram_got = [0u8; 13];
            vm.bus
                .ram
                .read_slice(RAM_BASE + 0x8000, &mut ram_got)
                .unwrap();
            assert_eq!(&ram_got, b"RAM_V1_MARKER");
        });

        vm_destroy();
    }

    #[test]
    fn wasm_entry_cached_metallib_register_compile_and_tier_validation() {
        vm_destroy();
        let lib_handle = 42u64;
        let list_len = unsafe {
            vm_metal_register_library(lib_handle, FIXTURE_METALLIB.as_ptr(), FIXTURE_METALLIB.len())
        };
        assert!(list_len > 0, "expected kernel list from register_library");
        let list_ptr = vm_metal_compile_out_ptr();
        let list_raw = unsafe { slice::from_raw_parts(list_ptr, list_len as usize) };
        let names: Vec<&str> = list_raw
            .split(|&b| b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| std::str::from_utf8(s).unwrap())
            .collect();
        assert!(!names.is_empty());

        let kernel = names[0].to_string();
        // Compile with each valid WebGPU matrix tier (T0=0, T1=1, T2=2).
        for tier in [
            WEBGPU_MATRIX_TIER_SUBGROUP_MATRIX,
            WEBGPU_MATRIX_TIER_SUBGROUPS,
            WEBGPU_MATRIX_TIER_BASELINE,
        ] {
            let json_len = unsafe {
                vm_metal_compile_library_kernel(
                    lib_handle,
                    kernel.as_ptr(),
                    kernel.len(),
                    64,
                    1,
                    1,
                    std::ptr::null(),
                    0,
                    0,
                    tier,
                )
            };
            assert!(json_len > 0, "expected WGSL JSON for tier {tier}");
            let json_ptr = vm_metal_compile_out_ptr();
            let json = std::str::from_utf8(unsafe {
                slice::from_raw_parts(json_ptr, json_len as usize)
            })
            .unwrap();
            assert!(json.contains(&format!("\"matrixTier\":{tier}")));
            assert!(json.contains("@compute"));
        }

        // Invalid matrix tier (> 2) must fail cleanly.
        let bad_tier = unsafe {
            vm_metal_compile_library_kernel(
                lib_handle,
                kernel.as_ptr(),
                kernel.len(),
                64,
                1,
                1,
                std::ptr::null(),
                0,
                0,
                3,
            )
        };
        assert_eq!(bad_tier, -1);

        // Unregistering releases the cached library so subsequent compiles return -1.
        vm_metal_unregister_library(lib_handle);
        let after_unreg = unsafe {
            vm_metal_compile_library_kernel(
                lib_handle,
                kernel.as_ptr(),
                kernel.len(),
                64,
                1,
                1,
                std::ptr::null(),
                0,
                0,
                WEBGPU_MATRIX_TIER_BASELINE,
            )
        };
        assert_eq!(after_unreg, -1);
        vm_destroy();
    }

    const GRAPHICS_FIXTURE_METALLIB: &[u8] =
        include_bytes!("../../virtio-metal/tests/fixtures/real_graphics_shaders.metallib");

    #[test]
    fn wasm_entry_lists_and_compiles_graphics_metallib_vertex_fragment_and_compute() {
        vm_destroy();
        let lib_handle = 99u64;

        // 1. Register graphics metallib and verify all 6 functions (vertex, fragment, compute) are listed.
        let list_len = unsafe {
            vm_metal_register_library(
                lib_handle,
                GRAPHICS_FIXTURE_METALLIB.as_ptr(),
                GRAPHICS_FIXTURE_METALLIB.len(),
            )
        };
        assert!(list_len > 0, "expected NUL-separated shader names");
        let list_raw =
            unsafe { slice::from_raw_parts(vm_metal_compile_out_ptr(), list_len as usize) };
        let names: Vec<&str> = list_raw
            .split(|&b| b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| std::str::from_utf8(s).unwrap())
            .collect();
        for expected in [
            "cube_vertex",
            "quad_vertex",
            "cube_fragment",
            "textured_quad_fragment",
            "mrt_fragment",
            "texture_invert_compute",
        ] {
            assert!(
                names.contains(&expected),
                "missing '{expected}' in register_library list: {names:?}"
            );
        }

        // 2. Verify vm_metal_list_library_functions reports exact KMTL_FN_TYPE stages (1/2/3).
        let fn_json_len = vm_metal_list_library_functions(lib_handle);
        assert!(fn_json_len > 0);
        let fn_json = std::str::from_utf8(unsafe {
            slice::from_raw_parts(vm_metal_compile_out_ptr(), fn_json_len as usize)
        })
        .unwrap();
        assert!(fn_json.contains("{\"name\":\"cube_vertex\",\"stage\":1}"));
        assert!(fn_json.contains("{\"name\":\"cube_fragment\",\"stage\":2}"));
        assert!(fn_json.contains("{\"name\":\"textured_quad_fragment\",\"stage\":2}"));
        assert!(fn_json.contains("{\"name\":\"texture_invert_compute\",\"stage\":3}"));

        // 3. Strict compute entry point rejects vertex shader cleanly.
        let vs_name = b"cube_vertex";
        let compute_rc = unsafe {
            vm_metal_compile_library_kernel(
                lib_handle,
                vs_name.as_ptr(),
                vs_name.len(),
                64,
                1,
                1,
                std::ptr::null(),
                0,
                0,
                WEBGPU_MATRIX_TIER_BASELINE,
            )
        };
        assert_eq!(compute_rc, -1, "vertex shader must not compile as compute");

        // 4. Compile cube_vertex via vm_metal_compile_library_shader (stage=VERTEX).
        let vs_len = unsafe {
            vm_metal_compile_library_shader(
                lib_handle,
                vs_name.as_ptr(),
                vs_name.len(),
                KMTL_FN_TYPE_VERTEX,
                std::ptr::null(),
                0,
                WEBGPU_MATRIX_TIER_BASELINE,
            )
        };
        assert!(vs_len > 0, "cube_vertex compile failed");
        let vs_json = std::str::from_utf8(unsafe {
            slice::from_raw_parts(vm_metal_compile_out_ptr(), vs_len as usize)
        })
        .unwrap()
        .to_string();
        assert!(vs_json.contains("\"stage\":1"), "vs json: {vs_json}");
        assert!(vs_json.contains("\"kind\":\"buffer\""));
        assert!(vs_json.contains("\"bufferType\":\"read-only-storage\""));
        assert!(vs_json.contains("\"vertexInputMask\":7"));
        assert!(vs_json.contains("\"varyingLocations\":{"));
        assert!(vs_json.contains("@vertex"));
        assert!(vs_json.contains("@group(0) @binding(0)"));

        // 5. Compile paired cube_fragment with explicit varying_locations override.
        let fs_name = b"cube_fragment";
        let varyings = b"locn0=0\nlocn1=1\n";
        let fs_len = unsafe {
            vm_metal_compile_library_shader_with_varyings(
                lib_handle,
                fs_name.as_ptr(),
                fs_name.len(),
                KMTL_FN_TYPE_FRAGMENT,
                std::ptr::null(),
                0,
                varyings.as_ptr(),
                varyings.len(),
                WEBGPU_MATRIX_TIER_BASELINE,
            )
        };
        assert!(fs_len > 0, "cube_fragment compile failed");
        let fs_json = std::str::from_utf8(unsafe {
            slice::from_raw_parts(vm_metal_compile_out_ptr(), fs_len as usize)
        })
        .unwrap()
        .to_string();
        assert!(fs_json.contains("\"stage\":2"));
        assert!(fs_json.contains("\"bindGroup\":1"));
        assert!(fs_json.contains("\"colorOutputMask\":1"));
        assert!(fs_json.contains("@fragment"));
        assert!(fs_json.contains("@group(1) @binding(0)"));

        // 6. Compile textured_quad_fragment and verify texture (binding 32) + sampler (binding 48).
        let tex_fs = b"textured_quad_fragment";
        let tex_fs_len = unsafe {
            vm_metal_compile_library_shader(
                lib_handle,
                tex_fs.as_ptr(),
                tex_fs.len(),
                0, // auto-detect stage
                std::ptr::null(),
                0,
                WEBGPU_MATRIX_TIER_BASELINE,
            )
        };
        assert!(tex_fs_len > 0, "textured_quad_fragment compile failed");
        let tex_fs_json = std::str::from_utf8(unsafe {
            slice::from_raw_parts(vm_metal_compile_out_ptr(), tex_fs_len as usize)
        })
        .unwrap()
        .to_string();
        assert!(tex_fs_json.contains("\"stage\":2"));
        assert!(tex_fs_json.contains("\"kind\":\"texture\""));
        assert!(tex_fs_json.contains("\"binding\":32"));
        assert!(tex_fs_json.contains("\"kind\":\"sampler\""));
        assert!(tex_fs_json.contains("\"binding\":48"));
        assert!(tex_fs_json.contains("\"textureMask\":1"));
        assert!(tex_fs_json.contains("\"samplerMask\":1"));
        assert!(tex_fs_json.contains("textureSample("));

        // 7. Compile mrt_fragment and verify 2 color targets + frag_depth reflection.
        let mrt_fs = b"mrt_fragment";
        let mrt_len = unsafe {
            vm_metal_compile_library_shader(
                lib_handle,
                mrt_fs.as_ptr(),
                mrt_fs.len(),
                KMTL_FN_TYPE_FRAGMENT,
                std::ptr::null(),
                0,
                WEBGPU_MATRIX_TIER_BASELINE,
            )
        };
        assert!(mrt_len > 0, "mrt_fragment compile failed");
        let mrt_json = std::str::from_utf8(unsafe {
            slice::from_raw_parts(vm_metal_compile_out_ptr(), mrt_len as usize)
        })
        .unwrap()
        .to_string();
        assert!(mrt_json.contains("\"writesDepth\":true"));
        assert!(mrt_json.contains("\"colorOutputMask\":3"));

        // 8. Compile texture_invert_compute and verify storage texture bindings on group 0.
        let cs_name = b"texture_invert_compute";
        let cs_len = unsafe {
            vm_metal_compile_library_shader(
                lib_handle,
                cs_name.as_ptr(),
                cs_name.len(),
                KMTL_FN_TYPE_KERNEL,
                std::ptr::null(),
                0,
                WEBGPU_MATRIX_TIER_BASELINE,
            )
        };
        assert!(cs_len > 0, "texture_invert_compute compile failed");
        let cs_json = std::str::from_utf8(unsafe {
            slice::from_raw_parts(vm_metal_compile_out_ptr(), cs_len as usize)
        })
        .unwrap()
        .to_string();
        assert!(cs_json.contains("\"stage\":3"));
        assert!(cs_json.contains("\"kind\":\"texture\""));
        assert!(cs_json.contains("\"kind\":\"storageTexture\""));
        assert!(cs_json.contains("\"textureMask\":3"));
        assert!(cs_json.contains("@compute"));

        vm_metal_unregister_library(lib_handle);
        vm_destroy();
    }

    #[test]
    fn metal_3d_demo_metallib_compiles_all_shaders() {
        const DEMO3D_METALLIB: &[u8] = include_bytes!("../../../demos/metal-3d/demo3d.metallib");
        vm_destroy();
        let lib_handle = 0x3D01_u64;
        let list_len = unsafe {
            vm_metal_register_library(lib_handle, DEMO3D_METALLIB.as_ptr(), DEMO3D_METALLIB.len())
        };
        assert!(list_len > 0, "expected shader names from demo3d.metallib");

        let fn_json_len = vm_metal_list_library_functions(lib_handle);
        assert!(fn_json_len > 0);
        let fn_json = std::str::from_utf8(unsafe {
            slice::from_raw_parts(vm_metal_compile_out_ptr(), fn_json_len as usize)
        })
        .unwrap()
        .to_string();
        assert!(fn_json.contains("{\"name\":\"bg_vs\",\"stage\":1}"), "fn_json={fn_json}");
        assert!(fn_json.contains("{\"name\":\"bg_fs\",\"stage\":2}"), "fn_json={fn_json}");
        assert!(fn_json.contains("{\"name\":\"mesh_vs\",\"stage\":1}"), "fn_json={fn_json}");
        assert!(fn_json.contains("{\"name\":\"mesh_fs\",\"stage\":2}"), "fn_json={fn_json}");
        assert!(fn_json.contains("{\"name\":\"particles_init\",\"stage\":3}"), "fn_json={fn_json}");
        assert!(fn_json.contains("{\"name\":\"particles_step\",\"stage\":3}"), "fn_json={fn_json}");
        assert!(fn_json.contains("{\"name\":\"particles_vs\",\"stage\":1}"), "fn_json={fn_json}");
        assert!(fn_json.contains("{\"name\":\"particles_fs\",\"stage\":2}"), "fn_json={fn_json}");
        assert!(fn_json.contains("{\"name\":\"ripple_init\",\"stage\":3}"), "fn_json={fn_json}");
        assert!(fn_json.contains("{\"name\":\"ripple_step\",\"stage\":3}"), "fn_json={fn_json}");
        assert!(fn_json.contains("{\"name\":\"ripple_normals\",\"stage\":3}"), "fn_json={fn_json}");

        for (name, stage) in [
            ("bg_vs", KMTL_FN_TYPE_VERTEX),
            ("bg_fs", KMTL_FN_TYPE_FRAGMENT),
            ("mesh_vs", KMTL_FN_TYPE_VERTEX),
            ("mesh_fs", KMTL_FN_TYPE_FRAGMENT),
            ("particles_init", KMTL_FN_TYPE_KERNEL),
            ("particles_step", KMTL_FN_TYPE_KERNEL),
            ("particles_vs", KMTL_FN_TYPE_VERTEX),
            ("particles_fs", KMTL_FN_TYPE_FRAGMENT),
            ("ripple_init", KMTL_FN_TYPE_KERNEL),
            ("ripple_step", KMTL_FN_TYPE_KERNEL),
            ("ripple_normals", KMTL_FN_TYPE_KERNEL),
        ] {
            let nbytes = name.as_bytes();
            let out_len = unsafe {
                vm_metal_compile_library_shader(
                    lib_handle,
                    nbytes.as_ptr(),
                    nbytes.len(),
                    stage,
                    std::ptr::null(),
                    0,
                    WEBGPU_MATRIX_TIER_BASELINE,
                )
            };
            if out_len < 0 {
                let err_len = vm_last_error_len();
                let err = std::str::from_utf8(unsafe {
                    slice::from_raw_parts(vm_last_error_ptr(), err_len)
                })
                .unwrap_or("<non-utf8>");
                panic!("failed compiling demo3d shader {name}: {err}");
            }
            let wgsl_json = std::str::from_utf8(unsafe {
                slice::from_raw_parts(vm_metal_compile_out_ptr(), out_len as usize)
            })
            .unwrap();
            if name == "particles_vs" {
                assert!(
                    wgsl_json.contains("\"bufferType\":\"read-only-storage\"")
                        && !wgsl_json.contains("read_write"),
                    "particles_vs must emit read-only-storage for WebGPU vertex stage: {wgsl_json}"
                );
            }
            let out_json = std::str::from_utf8(unsafe {
                slice::from_raw_parts(vm_metal_compile_out_ptr(), out_len as usize)
            })
            .unwrap()
            .to_string();
            assert!(out_json.contains(&format!("\"stage\":{stage}")));
            if stage == KMTL_FN_TYPE_VERTEX {
                assert!(out_json.contains("@vertex"));
            } else if stage == KMTL_FN_TYPE_FRAGMENT {
                assert!(out_json.contains("@fragment"));
            } else {
                assert!(out_json.contains("@compute"));
            }
        }

        vm_metal_unregister_library(lib_handle);
        vm_destroy();
    }

    #[test]
    fn wasm_entry_jit_bridge_helpers_compile_queue_and_invalidation() {
        use kido_arm64_core::{JitCpuState, JIT_EXIT_BUDGET, JIT_EXIT_NONE, JIT_EXIT_SMC};
        use kido_devices::memory::RAM_BASE;

        vm_destroy();
        jit_bridge::clear_native_jit_fns();

        // Set up a minimal 64 MiB VM directly in STATE for testing the full JIT FFI surface.
        let mut machine = Machine::new(64 * 1024 * 1024, 1_700_000_000).unwrap();
        let page_a = RAM_BASE + 0x1000;
        let page_b = RAM_BASE + 0x2000;
        let data_pa = RAM_BASE + 0x10000;
        machine.cpu.reset_boot(page_a, 0);
        // page_a: add x1, x1, #1; b page_b
        // page_b: b page_a
        let mut code_a = [0u8; 8];
        code_a[0..4].copy_from_slice(&0x9100_0421u32.to_le_bytes());
        code_a[4..8].copy_from_slice(&0x1400_03FFu32.to_le_bytes());
        machine.bus.ram.write_slice(page_a, &code_a).unwrap();
        machine
            .bus
            .ram
            .write_slice(page_b, &0x17FF_FC00u32.to_le_bytes())
            .unwrap();
        machine
            .bus
            .ram
            .write_slice(data_pa, &0x1122_3344_5566_7788u64.to_le_bytes())
            .unwrap();

        try_with_state((), |st| {
            st.machine = Some(ActiveMachine::Single(machine));
        });

        assert_eq!(vm_jit_init(100, 1024, 3), 0);
        assert_ne!(vm_jit_get_cpu_state_ptr(), 0);

        // Step until page_a crosses hot_threshold=3 and enters compile queue.
        let ran = vm_step_batch_with_time(20, 1_000_000_000.0);
        assert_eq!(ran, 20);

        let mut req_pa = 0u64;
        let mut req_va = 0u64;
        let mut req_ram_ptr = 0u32;
        let mut req_len = 0u32;
        let got = unsafe {
            vm_jit_poll_compile_request(
                &mut req_pa,
                &mut req_va,
                &mut req_ram_ptr,
                &mut req_len,
            )
        };
        assert_eq!(got, 1);
        assert_eq!(req_pa, page_a);
        assert_eq!(req_va, page_a);
        assert_eq!(req_len, 4096);

        // Verify slow helpers work cleanly while ACTIVE_JIT_HOST is active during JIT dispatch!
        extern "C" fn mock_jit_page(_cpu_ptr: u32, _pc_off: u32) -> u32 {
            let page_a = RAM_BASE + 0x1000;
            let data_pa = RAM_BASE + 0x10000;
            let loaded = jit_slow_load(0, data_pa, 8);
            assert_eq!(loaded, 0x1122_3344_5566_7788);
            assert_eq!(
                jit_slow_store(0, data_pa + 8, loaded ^ 0xFF, 8),
                JIT_EXIT_NONE
            );
            assert_eq!(jit_slow_load_v128(0, data_pa, 2), JIT_EXIT_NONE);
            assert_eq!(jit_slow_store_v128(0, data_pa + 0x20, 2), JIT_EXIT_NONE);
            assert_eq!(jit_dc_zva(0, data_pa + 0x40), JIT_EXIT_NONE);
            // Execute 1 real instruction at current PC via jit_interp_one!
            assert_eq!(jit_interp_one(0, page_a), JIT_EXIT_NONE);
            JIT_EXIT_BUDGET
        }

        // Register mock JIT fn at slot 150 (within [100, 1124)) and step!
        jit_bridge::register_native_jit_fn(150, mock_jit_page);
        assert_eq!(vm_jit_register_compiled_page(page_a, page_a, 150), 0);
        // Out-of-range slot must be rejected.
        assert_eq!(vm_jit_register_compiled_page(page_b, page_b, 50), -1);

        // Reset PC to page_a and verify mock_jit_page executes via dispatch + slow helpers.
        try_with_state((), |st| {
            let Some(ActiveMachine::Single(m)) = st.machine.as_mut() else {
                panic!("expected Single machine");
            };
            m.cpu.pc = page_a;
            m.bus.ram.write_slice(data_pa + 0x40, &[0xAA; 64]).unwrap();
        });
        let ran2 = vm_step_batch_with_time(4, 1_001_000_000.0);
        assert!(ran2 >= 1);

        // Verify slow store, v128 copy, and dc_zva effects in guest RAM.
        try_with_state((), |st| {
            let Some(ActiveMachine::Single(m)) = st.machine.as_ref() else {
                panic!("expected Single machine");
            };
            let mut b8 = [0u8; 8];
            m.bus.ram.read_slice(data_pa + 8, &mut b8).unwrap();
            assert_eq!(u64::from_le_bytes(b8), 0x1122_3344_5566_7788 ^ 0xFF);
            let mut b16 = [0u8; 16];
            m.bus.ram.read_slice(data_pa + 0x20, &mut b16).unwrap();
            assert_eq!(u64::from_le_bytes(b16[0..8].try_into().unwrap()), 0x1122_3344_5566_7788);
            assert_eq!(
                u64::from_le_bytes(b16[8..16].try_into().unwrap()),
                0x1122_3344_5566_7788 ^ 0xFF
            );
            let mut z64 = [1u8; 64];
            m.bus.ram.read_slice(data_pa + 0x40, &mut z64).unwrap();
            assert_eq!(z64, [0u8; 64]);
        });

        // Trigger SMC via jit_slow_store on page_a -> must return JIT_EXIT_SMC and queue invalidation!
        let smc_rc = jit_slow_store(0, page_a, 0xD503_201F, 4);
        assert_eq!(smc_rc, JIT_EXIT_SMC);

        let mut inv_buf = [0u64; 8];
        let inv_n = unsafe { vm_jit_poll_invalidations(inv_buf.as_mut_ptr(), 8) };
        assert_eq!(inv_n, 1);
        assert_eq!(inv_buf[0], page_a);

        // Verify vm_jit_stats telemetry output.
        let mut jstats = [0u64; 8];
        unsafe { vm_jit_stats(jstats.as_mut_ptr()) };
        assert_eq!(jstats[0], 1, "jit_blocks");
        assert!(jstats[2] >= 20, "interp_insns");
        assert_eq!(jstats[5], 1, "jit_invalidations");
        assert_eq!(core::mem::size_of::<JitCpuState>(), 928);

        jit_bridge::clear_native_jit_fns();
        vm_destroy();
    }

    #[test]
    fn wasm_entry_repeated_smp_metal_restore_reuses_ram_and_shm() {
        use kido_devices::memory::RAM_BASE;
        use kido_devices::pci::{SharedMemoryRegion, ShmBarConfig};
        use kido_devices::virtio::VirtioDevice;
        use kido_devices::SmpMachine;
        use kido_snapshot::{save_smp_snapshot, SnapshotCompression};
        use kido_virtio_metal::{DeviceCaps, VirtioMetal, DEFAULT_METAL_PCI_SLOT};

        vm_destroy();
        assert_eq!(smp::vm_smp_active_workers(), 0);
        assert_eq!(vm_configure_cpus(4), 4);
        assert_eq!(
            unsafe {
                vm_configure_metal(
                    1,
                    std::ptr::null(),
                    0,
                    16,
                    16 * 1024 * 1024,
                    256,
                    256,
                    64,
                    32768,
                    256,
                    65535,
                )
            },
            0
        );

        let ram_size = 4 * 1024 * 1024;
        let shm_size = 16 * 1024 * 1024;
        let build_branch_snap = |ram_page_off: u64, ram_fill: u8, shm_off: u64, shm_fill: u8, cp: &[u8]| {
            let mut smp = SmpMachine::new(4, ram_size, 1_750_000_000).unwrap();
            smp.ram
                .write_slice(RAM_BASE + ram_page_off, &[ram_fill; 4096])
                .unwrap();
            let shm = SharedMemoryRegion::new(shm_size).unwrap();
            shm.write_bytes(shm_off, &[shm_fill; 64]).unwrap();
            let shm_cfg = ShmBarConfig::from_region(&shm).unwrap();
            let mut dev = VirtioMetal::new_async(shm, DeviceCaps::default());
            dev.set_metal_host_checkpoint(cp.to_vec());
            smp.attach_virtio_device_at_with_shm(
                DEFAULT_METAL_PCI_SLOT,
                Box::new(dev),
                Some(shm_cfg),
            )
            .unwrap();
            let (bytes, _stats) = save_smp_snapshot(&smp, SnapshotCompression::Lz4).unwrap();
            bytes
        };

        let snap_a = build_branch_snap(0x3000, 0xA5, 0x4000, 0x11, b"KMGP_BRANCH_A");
        let snap_b = build_branch_snap(0x6000, 0x5A, 0x8000, 0x22, b"KMGP_BRANCH_B");

        let rc0 = unsafe { vm_restore_snapshot(snap_a.as_ptr(), snap_a.len()) };
        assert_eq!(rc0, 0, "initial restore failed");

        let (initial_ram_ptr, initial_shm_ptr) = try_with_state((0usize, 0usize), |st| {
            let ram_ptr = match st.machine.as_ref().unwrap() {
                ActiveMachine::Smp(s) => s.ram.raw_ptr() as usize,
                ActiveMachine::Single(m) => m.bus.ram.raw_ptr() as usize,
            };
            let shm_ptr = unsafe { st.metal_shm.as_ref().unwrap().raw_ptr() as usize };
            (ram_ptr, shm_ptr)
        });
        assert_ne!(initial_ram_ptr, 0);
        assert_ne!(initial_shm_ptr, 0);

        // Simulate 16 rapid branch switches (save/release/restore alternating between A and B).
        for round in 0..16 {
            let use_b = (round % 2) == 0;
            let snap = if use_b { &snap_b } else { &snap_a };

            // Worker step with stale generation must exit cleanly and leave active workers at 0.
            assert_eq!(smp::vm_smp_worker_step(1, 0, 16, 0), -1);
            assert_eq!(smp::vm_smp_active_workers(), 0);

            vm_release_for_restore();
            let rc = unsafe { vm_restore_snapshot(snap.as_ptr(), snap.len()) };
            assert_eq!(rc, 0, "restore round {round} failed");

            let (ram_ptr, shm_ptr) = try_with_state((0usize, 0usize), |st| {
                let ram_ptr = match st.machine.as_ref().unwrap() {
                    ActiveMachine::Smp(s) => s.ram.raw_ptr() as usize,
                    ActiveMachine::Single(m) => m.bus.ram.raw_ptr() as usize,
                };
                let shm = st.metal_shm.as_ref().unwrap();
                let mut s_a = [0u8; 64];
                let mut s_b = [0u8; 64];
                shm.read_bytes(0x4000, &mut s_a).unwrap();
                shm.read_bytes(0x8000, &mut s_b).unwrap();
                if use_b {
                    assert_eq!(s_a, [0u8; 64], "stale SHM from branch A must be zeroed");
                    assert_eq!(s_b, [0x22u8; 64]);
                } else {
                    assert_eq!(s_a, [0x11u8; 64]);
                    assert_eq!(s_b, [0u8; 64], "stale SHM from branch B must be zeroed");
                }
                let shm_ptr = unsafe { shm.raw_ptr() as usize };
                (ram_ptr, shm_ptr)
            });
            assert_eq!(
                ram_ptr, initial_ram_ptr,
                "round {round} must reuse GuestRam in place"
            );
            assert_eq!(
                shm_ptr, initial_shm_ptr,
                "round {round} must reuse Metal SHM in place"
            );

            // Verify live save round-trip succeeds after every restore.
            let cp = if use_b { b"KMGP_ROUND_B" } else { b"KMGP_ROUND_A" };
            assert_eq!(
                unsafe { vm_metal_set_host_checkpoint(cp.as_ptr(), cp.len()) },
                0
            );
            assert_eq!(vm_save_snapshot(1), 0, "save round {round} failed");
            assert!(vm_snapshot_len() > 0);
            vm_snapshot_clear();
        }

        vm_destroy();
        assert_eq!(smp::vm_smp_active_workers(), 0);
    }
}
