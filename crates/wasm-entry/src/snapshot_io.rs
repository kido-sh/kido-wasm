//! Snapshot inspection, sparse/lazy KWSN/KWSB save and restore, and CAS RAM paging FFI.

use std::sync::Arc;

use kido_devices::memory::{RamChunkFetcher, RAM_CHUNK_SIZE};
use kido_devices::pci::{NullShmBarBackend, SharedMemoryRegion, ShmBarConfig};
use kido_snapshot::lz4_chunked::{
    begin_v1_parallel_restore, begin_v2_parallel_restore, export_v1_parallel_state,
    export_v2_parallel_state, parse_klz4_subheader, KLZ4_SUBHEADER_LEN,
};
use kido_snapshot::ram_cas::{
    decompress_ram_chunk_into, inspect_lazy_boot_header, is_lazy_boot_bundle,
    restore_lazy_snapshot_single, restore_lazy_snapshot_smp, CasChunkEntry, KWSB_CAS_ENTRY_BYTES,
};
use kido_snapshot::{
    inspect_snapshot_header, inspect_snapshot_header_bytes,
    restore_smp_snapshot_with_metal_reusing_ram, restore_snapshot_with_metal_reusing_ram,
    transcode_kwsn_to_raw, SnapshotCompression, HEADER_LEN, SNAPSHOT_VERSION_V2,
};
use kido_virtio_metal::VirtioMetal;

use crate::smp::{register_smp_machine, ActiveMachine};
use crate::{
    checked_slice, try_with_state, PendingParallelRestore, WasmRamChunkFetcher, MAX_FFI_SLICE_LEN,
    VM_SNAPSHOT_ERR_GENERIC, VM_SNAPSHOT_ERR_METAL_BUSY,
};

/// Distinct negative return code indicating snapshot format, header, LZ4, or CRC corruption
/// (as opposed to `-1` for environment/OOM/WebGPU/disk-backend failures).
const VM_SNAPSHOT_ERR_CORRUPT: i32 = -3;

fn classify_restore_error(msg: &str, env_failure: bool) -> i32 {
    if env_failure {
        return -1;
    }
    let lower = msg.to_ascii_lowercase();
    if lower.contains("out of memory")
        || lower.contains("webgpu")
        || lower.contains("navigator.gpu")
        || lower.contains("overflows usize")
        || lower.contains("failed to allocate")
        || lower.contains("backend")
    {
        return -1;
    }
    VM_SNAPSHOT_ERR_CORRUPT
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
            st.set_error("empty snapshot buffer".to_string());
            return VM_SNAPSHOT_ERR_CORRUPT;
        }
        let bytes = match unsafe { checked_slice(snapshot_ptr, snapshot_len, MAX_FFI_SLICE_LEN) } {
            Ok(s) => s,
            Err(e) => return st.set_error(e.to_string()),
        };

        let is_lazy = is_lazy_boot_bundle(bytes);
        let use_smp = if is_lazy {
            let lhdr = match inspect_lazy_boot_header(bytes) {
                Ok(h) => h,
                Err(e) => {
                    st.set_error(e);
                    return VM_SNAPSHOT_ERR_CORRUPT;
                }
            };
            lhdr.state_version == SNAPSHOT_VERSION_V2 || lhdr.num_vcpus > 1 || st.configured_cpus > 1
        } else {
            let hdr = match inspect_snapshot_header(bytes) {
                Ok(h) => h,
                Err(e) => {
                    st.set_error(e);
                    return VM_SNAPSHOT_ERR_CORRUPT;
                }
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
        let mut metal_env_failure = false;

        let mut metal_factory = |metal_snap: &kido_devices::virtio::VirtioMetalSnapshot| {
            if metal_enabled {
                let shm_len = usize::try_from(metal_snap.shm_size)
                    .map_err(|_| {
                        metal_env_failure = true;
                        "snapshot Metal SHM size overflows usize".to_string()
                    })?;
                let shm = match reusable_shm.take() {
                    Some(prev) if prev.size() == metal_snap.shm_size && prev.is_unique() => {
                        prev.zero_all();
                        prev
                    }
                    other => {
                        drop(other);
                        SharedMemoryRegion::new(shm_len).inspect_err(|_| {
                            metal_env_failure = true;
                        })?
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
                    metal_env_failure = true;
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
                        let code = classify_restore_error(&e, metal_env_failure);
                        st.reusable_ram = reusable_ram;
                        st.reusable_metal_shm = reusable_shm;
                        st.set_error(e);
                        code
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
                        let code = classify_restore_error(&e, metal_env_failure);
                        st.reusable_ram = reusable_ram;
                        st.reusable_metal_shm = reusable_shm;
                        st.set_error(e);
                        code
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
                    let code = classify_restore_error(&e, metal_env_failure);
                    st.reusable_ram = reusable_ram;
                    st.reusable_metal_shm = reusable_shm;
                    st.set_error(e);
                    code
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
                    let code = classify_restore_error(&e, metal_env_failure);
                    st.reusable_ram = reusable_ram;
                    st.reusable_metal_shm = reusable_shm;
                    st.set_error(e);
                    code
                }
            }
        }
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

/// Capture a complete live `KWSN` snapshot of the running VM into the snapshot staging buffer.
///
/// `compression`: `0 = raw`, `1 = lz4`, `2 = deflate`, `3 = zstd`.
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
        st.parallel_snap_meta = [0u64; 12];
    });
}

/// Export serialized, LZ4-compressed machine/device state for a parallel chunked snapshot
/// without copying guest RAM. Call `vm_snapshot_parallel_meta` to inspect the RAM pointer
/// and state buffer, then release with `vm_snapshot_clear` once workers finish compressing.
#[no_mangle]
pub extern "C" fn vm_snapshot_prepare_parallel_state(chunk_pages: u32) -> i32 {
    try_with_state(VM_SNAPSHOT_ERR_GENERIC, |st| {
        st.last_error.clear();
        st.snapshot_staging.clear();
        st.snapshot_flat_cache.clear();
        st.snapshot_flat_cache.shrink_to_fit();
        st.parallel_snap_meta = [0u64; 12];

        let Some(ref mut machine) = st.machine else {
            return st.set_error("no active VM instance".to_string());
        };
        if let Err(e) = machine.check_metal_snapshot_idle() {
            machine.set_metal_host_checkpoint(Vec::new());
            st.last_error = e;
            return VM_SNAPSHOT_ERR_METAL_BUSY;
        }
        let exported = match machine {
            ActiveMachine::Single(m) => export_v1_parallel_state(m, chunk_pages),
            ActiveMachine::Smp(s) => export_v2_parallel_state(s, chunk_pages),
        };
        machine.set_metal_host_checkpoint(Vec::new());
        match exported {
            Ok(exp) => {
                let state_stored_len = exp.state_stored.len();
                st.snapshot_flat_cache = exp.state_stored;
                st.parallel_snap_meta = [
                    exp.version as u64,
                    exp.flags as u64,
                    exp.ram_ptr as u64,
                    exp.ram_base,
                    exp.ram_size as u64,
                    exp.chunk_pages as u64,
                    exp.num_chunks as u64,
                    exp.state_codec as u64,
                    exp.state_uncompressed_len as u64,
                    state_stored_len as u64,
                    exp.state_uncompressed_crc32 as u64,
                    st.snapshot_flat_cache.as_ptr() as u64,
                ];
                0
            }
            Err(e) => st.set_error(e),
        }
    })
}

/// Write the 12 `u64` metadata words (96 bytes) produced by `vm_snapshot_prepare_parallel_state`:
/// `[version, flags, ram_ptr, ram_base, ram_size, chunk_pages, num_chunks, state_codec,
///   state_uncompressed_len, state_stored_len, state_uncompressed_crc32, state_stored_ptr]`.
///
/// # Safety
/// `out_ptr` must be valid for 12 writable `u64` entries.
#[no_mangle]
pub unsafe extern "C" fn vm_snapshot_parallel_meta(out_ptr: *mut u64) -> i32 {
    if out_ptr.is_null() {
        return -1;
    }
    try_with_state(-1, |st| {
        for (i, &val) in st.parallel_snap_meta.iter().enumerate() {
            unsafe { out_ptr.add(i).write_unaligned(val) };
        }
        0
    })
}

/// Begin a transactional parallel `Lz4Chunked` snapshot restore: validates header/subheader,
/// restores CPU/GIC/device state, reuses or allocates `GuestRam`, and returns RAM coordinates
/// via `out_meta_ptr` (`[ram_ptr, ram_size, reused_ram, num_vcpus, has_metal_cp, version, tx_id]`)
/// WITHOUT exposing the VM to secondary vCPUs until `vm_restore_snapshot_parallel_commit(tx_id)`.
///
/// # Safety
/// Pointer/length pairs must be valid readable slices; `out_meta_ptr` must hold 7 `u64`s.
#[no_mangle]
pub unsafe extern "C" fn vm_restore_snapshot_parallel_begin(
    hdr_ptr: *const u8,
    hdr_len: usize,
    sub_ptr: *const u8,
    sub_len: usize,
    state_ptr: *const u8,
    state_len: usize,
    out_meta_ptr: *mut u64,
) -> i32 {
    if out_meta_ptr.is_null() {
        return -1;
    }
    try_with_state(-1, |st| {
        st.last_error.clear();
        st.release_for_restore();

        if hdr_len != HEADER_LEN || sub_len != KLZ4_SUBHEADER_LEN {
            st.set_error("invalid parallel restore header/subheader length".to_string());
            return VM_SNAPSHOT_ERR_CORRUPT;
        }
        let Ok(hdr_bytes) = (unsafe { checked_slice(hdr_ptr, hdr_len, HEADER_LEN) }) else {
            return st.set_error("invalid header pointer".to_string());
        };
        let Ok(sub_bytes) = (unsafe { checked_slice(sub_ptr, sub_len, KLZ4_SUBHEADER_LEN) }) else {
            return st.set_error("invalid subheader pointer".to_string());
        };
        let Ok(state_bytes) = (unsafe { checked_slice(state_ptr, state_len, MAX_FFI_SLICE_LEN) })
        else {
            return st.set_error("invalid state pointer".to_string());
        };

        let hdr = match inspect_snapshot_header_bytes(hdr_bytes) {
            Ok(h) => h,
            Err(e) => {
                st.set_error(e);
                return VM_SNAPSHOT_ERR_CORRUPT;
            }
        };
        if hdr.compression != SnapshotCompression::Lz4Chunked {
            st.set_error(format!(
                "parallel restore requires Lz4Chunked compression, got {}",
                hdr.compression.name()
            ));
            return VM_SNAPSHOT_ERR_CORRUPT;
        }
        let sub = match parse_klz4_subheader(sub_bytes, &hdr) {
            Ok(s) => s,
            Err(e) => {
                st.set_error(e);
                return VM_SNAPSHOT_ERR_CORRUPT;
            }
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
        let mut metal_env_failure = false;

        let mut metal_factory = |metal_snap: &kido_devices::virtio::VirtioMetalSnapshot| {
            if metal_enabled {
                let shm_len = usize::try_from(metal_snap.shm_size).map_err(|_| {
                    metal_env_failure = true;
                    "snapshot Metal SHM size overflows usize".to_string()
                })?;
                let shm = match reusable_shm.take() {
                    Some(prev) if prev.size() == metal_snap.shm_size && prev.is_unique() => {
                        prev.zero_all();
                        prev
                    }
                    other => {
                        drop(other);
                        SharedMemoryRegion::new(shm_len).inspect_err(|_| {
                            metal_env_failure = true;
                        })?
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
                Ok((
                    Box::new(dev) as Box<dyn kido_devices::virtio::VirtioDevice>,
                    shm_cfg,
                ))
            } else {
                reusable_shm = None;
                if metal_snap.live.is_some() {
                    metal_env_failure = true;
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
                Ok((
                    Box::new(dev) as Box<dyn kido_devices::virtio::VirtioDevice>,
                    shm_cfg,
                ))
            }
        };

        let use_smp = hdr.version == SNAPSHOT_VERSION_V2 || st.configured_cpus > 1;
        let built = if use_smp {
            begin_v2_parallel_restore(
                &hdr,
                &sub,
                state_bytes,
                st.configured_cpus,
                backends,
                &mut metal_factory,
                &mut reusable_ram,
            )
            .map(|(smp, reused)| {
                let ram_ptr = smp.ram.raw_ptr() as usize;
                let ram_size = smp.ram.len();
                let num_vcpus = smp.num_vcpus;
                (ActiveMachine::Smp(Arc::new(smp)), ram_ptr, ram_size, reused, num_vcpus)
            })
        } else {
            begin_v1_parallel_restore(
                &hdr,
                &sub,
                state_bytes,
                backends,
                &mut metal_factory,
                &mut reusable_ram,
            )
            .map(|(m, reused)| {
                let ram_ptr = m.bus.ram.raw_ptr() as usize;
                let ram_size = m.bus.ram.len();
                (ActiveMachine::Single(m), ram_ptr, ram_size, reused, 1usize)
            })
        };

        match built {
            Ok((machine, ram_ptr, ram_size, reused, num_vcpus)) => {
                let has_metal_cp = u64::from(!restored_host_cp.is_empty());
                let tx_id = st.next_parallel_restore_tx_id.wrapping_add(1).max(1);
                st.next_parallel_restore_tx_id = tx_id;
                st.pending_parallel_restore = Some(PendingParallelRestore {
                    tx_id,
                    machine,
                    metal_shm: restored_shm,
                    metal_host_checkpoint: restored_host_cp,
                });
                let meta = [
                    ram_ptr as u64,
                    ram_size as u64,
                    u64::from(reused),
                    num_vcpus as u64,
                    has_metal_cp,
                    hdr.version as u64,
                    tx_id as u64,
                ];
                for (i, v) in meta.into_iter().enumerate() {
                    unsafe { out_meta_ptr.add(i).write_unaligned(v) };
                }
                0
            }
            Err(e) => {
                let code = classify_restore_error(&e, metal_env_failure);
                st.reusable_ram = reusable_ram;
                st.reusable_metal_shm = reusable_shm;
                st.set_error(e);
                code
            }
        }
    })
}

/// Commit a pending parallel snapshot restore matching `tx_id` after all RAM chunks pass CRC32.
/// Registers the restored `SmpMachine` globally and installs Metal SHM/checkpoint buffers.
#[no_mangle]
pub extern "C" fn vm_restore_snapshot_parallel_commit(tx_id: u32) -> i32 {
    try_with_state(-1, |st| {
        st.last_error.clear();
        if tx_id == 0
            || st
                .pending_parallel_restore
                .as_ref()
                .is_none_or(|p| p.tx_id != tx_id)
        {
            return st.set_error(format!(
                "parallel restore transaction {tx_id} is missing or superseded"
            ));
        }
        let pending = st
            .pending_parallel_restore
            .take()
            .expect("pending restore verified above");
        if let ActiveMachine::Smp(ref arc) = pending.machine {
            arc.shared.clock.set_wall_clock_enabled(true);
            let _ = register_smp_machine(Arc::clone(arc));
        }
        st.machine = Some(pending.machine);
        st.metal_shm = pending.metal_shm;
        st.metal_host_checkpoint = pending.metal_host_checkpoint;
        0
    })
}

/// Abort a pending parallel snapshot restore matching `tx_id` and park its GuestRam/SHM for reuse.
/// No-op when `tx_id` does not match the active pending transaction.
#[no_mangle]
pub extern "C" fn vm_restore_snapshot_parallel_abort(tx_id: u32) -> i32 {
    try_with_state(0, |st| {
        if tx_id == 0 {
            return 0;
        }
        i32::from(st.abort_pending_parallel_restore(Some(tx_id)))
    })
}
