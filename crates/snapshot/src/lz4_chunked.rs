//! Parallel-chunked LZ4 snapshot serialization (`SnapshotCompression::Lz4Chunked`).
//!
//! Layout inside a standard `.kwsn` v1/v2 payload (`bytes[HEADER_LEN..]`):
//! 1. `Klz4Subheader` (40 bytes, magic `"KLZ4"`, version `1`)
//! 2. `Klz4DirEntry` array (`num_chunks * 24` bytes, strictly contiguous data region)
//! 3. Machine/device state blob (`state_stored_len` bytes, Raw or LZ4 block)
//! 4. Contiguous RAM chunk records (`0..num_chunks` in ascending chunk index order)
//!
//! Both the single-threaded Rust codec here and the 4-worker Wasm-SIMD128 browser pool
//! produce and verify bit-identical `.kwsn` files, including exact full-payload CRC32s
//! combined via GF(2) `crc32_combine`.

use std::io::Write;

use kido_arm64_core::MAX_VCPUS;
use kido_devices::memory::GuestRam;
use kido_devices::pci::{ShmBarConfig, MAX_SNAPSHOT_METAL_SHM_BYTES};
use kido_devices::virtio::blk::BlockBackend;
use kido_devices::virtio::{VirtioDevice, VirtioMetalSnapshot};
use kido_devices::{Machine, MachineStateSnapshot, SmpMachine, SmpMachineStateSnapshot};
use kido_lz4_simd::{
    crc32_bytes, crc32_combine, decode_packed_ram_chunk, decode_ram_chunk_into,
    encode_ram_chunk_into, max_compressed_chunk_len, CHUNK_CODEC_LZ4, CHUNK_CODEC_RAW,
    CHUNK_CODEC_ZERO, MAX_CHUNK_PAGES, MIN_CHUNK_PAGES, PAGE_SIZE,
};
use kido_virtio_net::VirtioNet;

use crate::v2::{read_v2_state_only, write_v2_state_only, SNAPSHOT_VERSION_V2};
use crate::{
    read_v1_state_only, state_snapshot_flags, write_v1_state_only, BoundedCrcReader,
    ChunkedSnapshotBuf, CrcCountingWriter, SnapshotCompression, SnapshotHeader, SnapshotStats,
    HEADER_LEN, MAX_METAL_HOST_STATE, MAX_UNCOMPRESSED_OVERHEAD, SNAPSHOT_FLAG_METAL_LIVE,
    SNAPSHOT_MAGIC, SNAPSHOT_VERSION,
};

pub const KLZ4_SUB_MAGIC: [u8; 4] = *b"KLZ4";
pub const KLZ4_SUB_VERSION: u32 = 1;
pub const KLZ4_SUBHEADER_LEN: usize = 40;
pub const KLZ4_DIR_ENTRY_LEN: usize = 24;
pub const STATE_CODEC_RAW: u32 = 0;
pub const STATE_CODEC_LZ4: u32 = 1;
pub const MAX_LZ4_CHUNKS: u32 = 65_536;

/// Choose power-of-two chunk page count for a guest RAM byte size:
/// - `> 1 GiB`: 1024 pages (4 MiB per chunk)
/// - `<= 1 GiB`: 512 pages (2 MiB per chunk), clamped down for small test VMs.
#[inline]
pub fn default_chunk_pages(ram_bytes: usize) -> u32 {
    let total_pages = ram_bytes / PAGE_SIZE;
    let mut chosen = if total_pages > 262_144 {
        1024usize
    } else if total_pages >= 512 {
        512usize
    } else if total_pages <= MIN_CHUNK_PAGES {
        MIN_CHUNK_PAGES
    } else {
        (total_pages.next_power_of_two() / 2).clamp(MIN_CHUNK_PAGES, 512)
    };
    while total_pages.div_ceil(chosen) > MAX_LZ4_CHUNKS as usize && chosen < MAX_CHUNK_PAGES {
        chosen *= 2;
    }
    chosen as u32
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Klz4Subheader {
    pub page_size: u32,
    pub chunk_pages: u32,
    pub num_chunks: u32,
    pub state_codec: u32,
    pub state_uncompressed_len: u32,
    pub state_stored_len: u32,
    pub state_uncompressed_crc32: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Klz4DirEntry {
    pub codec: u8,
    pub present_pages: u16,
    pub bitmap_len: u32,
    pub stored_len: u32,
    pub raw_crc32: u32,
    pub stored_crc32: u32,
}

#[derive(Debug, Clone)]
pub struct ExportedParallelState {
    pub version: u32,
    pub flags: u32,
    pub ram_ptr: usize,
    pub ram_base: u64,
    pub ram_size: usize,
    pub chunk_pages: u32,
    pub num_chunks: u32,
    pub dirty_disk_blocks: usize,
    pub state_codec: u32,
    pub state_uncompressed_len: u32,
    pub state_uncompressed_crc32: u32,
    pub state_stored: Vec<u8>,
}

pub fn encode_klz4_subheader(sub: &Klz4Subheader) -> [u8; KLZ4_SUBHEADER_LEN] {
    let mut out = [0u8; KLZ4_SUBHEADER_LEN];
    out[0..4].copy_from_slice(&KLZ4_SUB_MAGIC);
    out[4..8].copy_from_slice(&KLZ4_SUB_VERSION.to_le_bytes());
    out[8..12].copy_from_slice(&sub.page_size.to_le_bytes());
    out[12..16].copy_from_slice(&sub.chunk_pages.to_le_bytes());
    out[16..20].copy_from_slice(&sub.num_chunks.to_le_bytes());
    out[20..24].copy_from_slice(&sub.state_codec.to_le_bytes());
    out[24..28].copy_from_slice(&sub.state_uncompressed_len.to_le_bytes());
    out[28..32].copy_from_slice(&sub.state_stored_len.to_le_bytes());
    out[32..36].copy_from_slice(&sub.state_uncompressed_crc32.to_le_bytes());
    out[36..40].copy_from_slice(&0u32.to_le_bytes());
    out
}

pub fn parse_klz4_subheader(
    bytes: &[u8],
    hdr: &SnapshotHeader,
) -> Result<Klz4Subheader, String> {
    if bytes.len() < KLZ4_SUBHEADER_LEN {
        return Err(format!(
            "KLZ4 subheader truncated: {} bytes (need {KLZ4_SUBHEADER_LEN})",
            bytes.len()
        ));
    }
    if bytes[0..4] != KLZ4_SUB_MAGIC {
        return Err("invalid KLZ4 subheader magic".to_string());
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if version != KLZ4_SUB_VERSION {
        return Err(format!("unsupported KLZ4 subheader version {version}"));
    }
    let page_size = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if page_size as usize != PAGE_SIZE {
        return Err(format!(
            "unsupported KLZ4 page size {page_size} (expected {PAGE_SIZE})"
        ));
    }
    let chunk_pages = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    if !(MIN_CHUNK_PAGES as u32..=MAX_CHUNK_PAGES as u32).contains(&chunk_pages)
        || !chunk_pages.is_power_of_two()
    {
        return Err(format!(
            "invalid KLZ4 chunk_pages {chunk_pages} (must be power of two in {MIN_CHUNK_PAGES}..={MAX_CHUNK_PAGES})"
        ));
    }
    let total_pages = (hdr.ram_size / PAGE_SIZE as u64) as usize;
    let expected_chunks = total_pages.div_ceil(chunk_pages as usize);
    let num_chunks = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    if num_chunks as usize != expected_chunks || num_chunks == 0 || num_chunks > MAX_LZ4_CHUNKS {
        return Err(format!(
            "KLZ4 num_chunks {num_chunks} disagrees with expected {expected_chunks}"
        ));
    }
    let state_codec = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
    if state_codec != STATE_CODEC_RAW && state_codec != STATE_CODEC_LZ4 {
        return Err(format!("unsupported KLZ4 state_codec {state_codec}"));
    }
    let state_uncompressed_len = u32::from_le_bytes(bytes[24..28].try_into().unwrap());
    let state_stored_len = u32::from_le_bytes(bytes[28..32].try_into().unwrap());
    let state_uncompressed_crc32 = u32::from_le_bytes(bytes[32..36].try_into().unwrap());
    let reserved = u32::from_le_bytes(bytes[36..40].try_into().unwrap());
    if reserved != 0 {
        return Err("non-zero reserved field in KLZ4 subheader".to_string());
    }

    let metal_extra = if (hdr.flags & SNAPSHOT_FLAG_METAL_LIVE) != 0 {
        MAX_SNAPSHOT_METAL_SHM_BYTES.saturating_add(MAX_METAL_HOST_STATE as u64)
    } else {
        0
    };
    let max_state = MAX_UNCOMPRESSED_OVERHEAD.saturating_add(metal_extra);
    if state_uncompressed_len == 0 || (state_uncompressed_len as u64) > max_state {
        return Err(format!(
            "KLZ4 state_uncompressed_len {state_uncompressed_len} out of bounds"
        ));
    }
    if state_codec == STATE_CODEC_RAW {
        if state_stored_len != state_uncompressed_len {
            return Err("KLZ4 raw state stored_len mismatch".to_string());
        }
    } else {
        let max_comp = lz4_flex::block::get_maximum_output_size(state_uncompressed_len as usize);
        if state_stored_len == 0 || (state_stored_len as usize) > max_comp {
            return Err(format!(
                "KLZ4 compressed state_stored_len {state_stored_len} out of bounds (max {max_comp})"
            ));
        }
    }

    let dir_bytes = (num_chunks as u64)
        .checked_mul(KLZ4_DIR_ENTRY_LEN as u64)
        .ok_or_else(|| "KLZ4 directory size overflow".to_string())?;
    let min_payload = (KLZ4_SUBHEADER_LEN as u64)
        .checked_add(dir_bytes)
        .and_then(|v| v.checked_add(state_stored_len as u64))
        .ok_or_else(|| "KLZ4 header section size overflow".to_string())?;
    if min_payload > hdr.compressed_len {
        return Err(format!(
            "KLZ4 payload truncated: compressed_len={} < minimum prefix {}",
            hdr.compressed_len, min_payload
        ));
    }

    Ok(Klz4Subheader {
        page_size,
        chunk_pages,
        num_chunks,
        state_codec,
        state_uncompressed_len,
        state_stored_len,
        state_uncompressed_crc32,
    })
}

pub fn encode_klz4_dir_entry(e: &Klz4DirEntry) -> [u8; KLZ4_DIR_ENTRY_LEN] {
    let mut out = [0u8; KLZ4_DIR_ENTRY_LEN];
    out[0] = e.codec;
    out[1] = 0; // reserved flags
    out[2..4].copy_from_slice(&e.present_pages.to_le_bytes());
    out[4..8].copy_from_slice(&e.bitmap_len.to_le_bytes());
    out[8..12].copy_from_slice(&e.stored_len.to_le_bytes());
    out[12..16].copy_from_slice(&e.raw_crc32.to_le_bytes());
    out[16..20].copy_from_slice(&e.stored_crc32.to_le_bytes());
    out[20..24].copy_from_slice(&0u32.to_le_bytes());
    out
}

pub fn parse_klz4_directory(
    dir_bytes: &[u8],
    sub: &Klz4Subheader,
    hdr: &SnapshotHeader,
) -> Result<Vec<Klz4DirEntry>, String> {
    let expected_len = (sub.num_chunks as usize)
        .checked_mul(KLZ4_DIR_ENTRY_LEN)
        .ok_or_else(|| "KLZ4 directory length overflow".to_string())?;
    if dir_bytes.len() != expected_len {
        return Err(format!(
            "KLZ4 directory length mismatch: got {}, expected {expected_len}",
            dir_bytes.len()
        ));
    }

    let total_pages = (hdr.ram_size / PAGE_SIZE as u64) as usize;
    let chunk_pages = sub.chunk_pages as usize;
    let mut entries = Vec::with_capacity(sub.num_chunks as usize);
    let mut total_stored: u64 = (KLZ4_SUBHEADER_LEN as u64)
        + (expected_len as u64)
        + (sub.state_stored_len as u64);
    let mut total_uncomp: u64 = sub.state_uncompressed_len as u64;
    let mut combined_uncomp_crc = sub.state_uncompressed_crc32;

    for idx in 0..(sub.num_chunks as usize) {
        let off = idx * KLZ4_DIR_ENTRY_LEN;
        let rec = &dir_bytes[off..off + KLZ4_DIR_ENTRY_LEN];
        let codec = rec[0];
        let flags = rec[1];
        if flags != 0 {
            return Err(format!("non-zero flags byte in KLZ4 chunk {idx}"));
        }
        let present_pages = u16::from_le_bytes(rec[2..4].try_into().unwrap());
        let bitmap_len = u32::from_le_bytes(rec[4..8].try_into().unwrap());
        let stored_len = u32::from_le_bytes(rec[8..12].try_into().unwrap());
        let raw_crc32 = u32::from_le_bytes(rec[12..16].try_into().unwrap());
        let stored_crc32 = u32::from_le_bytes(rec[16..20].try_into().unwrap());
        let reserved = u32::from_le_bytes(rec[20..24].try_into().unwrap());
        if reserved != 0 {
            return Err(format!("non-zero reserved field in KLZ4 chunk {idx}"));
        }

        let start_page = idx * chunk_pages;
        let pages_in_chunk = (total_pages - start_page).min(chunk_pages);
        let expected_bmp = pages_in_chunk.div_ceil(8) as u32;
        if (present_pages as usize) > pages_in_chunk {
            return Err(format!(
                "KLZ4 chunk {idx} present_pages {present_pages} exceeds {pages_in_chunk}"
            ));
        }

        match codec {
            CHUNK_CODEC_ZERO => {
                if present_pages != 0
                    || bitmap_len != 0
                    || stored_len != 0
                    || raw_crc32 != 0
                    || stored_crc32 != 0
                {
                    return Err(format!("invalid zero metadata in KLZ4 chunk {idx}"));
                }
            }
            CHUNK_CODEC_RAW => {
                if present_pages == 0 || bitmap_len != expected_bmp {
                    return Err(format!("invalid raw bitmap metadata in KLZ4 chunk {idx}"));
                }
                let raw_bytes = (present_pages as u32)
                    .checked_mul(PAGE_SIZE as u32)
                    .ok_or_else(|| "KLZ4 chunk raw size overflow".to_string())?;
                let expected_stored = bitmap_len
                    .checked_add(raw_bytes)
                    .ok_or_else(|| "KLZ4 chunk stored size overflow".to_string())?;
                if stored_len != expected_stored {
                    return Err(format!(
                        "KLZ4 raw chunk {idx} stored_len {stored_len} != {expected_stored}"
                    ));
                }
            }
            CHUNK_CODEC_LZ4 => {
                if present_pages == 0 || bitmap_len != expected_bmp {
                    return Err(format!("invalid lz4 bitmap metadata in KLZ4 chunk {idx}"));
                }
                let raw_bytes = (present_pages as usize) * PAGE_SIZE;
                let max_comp = lz4_flex::block::get_maximum_output_size(raw_bytes);
                if stored_len <= bitmap_len || ((stored_len - bitmap_len) as usize) > max_comp {
                    return Err(format!(
                        "KLZ4 chunk {idx} compressed length out of bounds: {stored_len}"
                    ));
                }
            }
            _ => {
                return Err(format!(
                    "unsupported codec {codec} in KLZ4 chunk {idx}"
                ));
            }
        }

        let raw_chunk_bytes = (present_pages as u64) * (PAGE_SIZE as u64);
        total_stored = total_stored
            .checked_add(stored_len as u64)
            .ok_or_else(|| "KLZ4 total stored length overflow".to_string())?;
        total_uncomp = total_uncomp
            .checked_add(raw_chunk_bytes)
            .ok_or_else(|| "KLZ4 total uncompressed length overflow".to_string())?;
        if raw_chunk_bytes > 0 {
            combined_uncomp_crc = crc32_combine(combined_uncomp_crc, raw_crc32, raw_chunk_bytes);
        }

        entries.push(Klz4DirEntry {
            codec,
            present_pages,
            bitmap_len,
            stored_len,
            raw_crc32,
            stored_crc32,
        });
    }

    if total_stored != hdr.compressed_len {
        return Err(format!(
            "KLZ4 payload length mismatch: directory sums to {total_stored}, header declared {}",
            hdr.compressed_len
        ));
    }
    if total_uncomp != hdr.uncompressed_len {
        return Err(format!(
            "KLZ4 uncompressed length mismatch: directory sums to {total_uncomp}, header declared {}",
            hdr.uncompressed_len
        ));
    }
    if combined_uncomp_crc != hdr.uncompressed_crc32 {
        return Err(format!(
            "KLZ4 uncompressed CRC32 mismatch: directory combined {combined_uncomp_crc:#010x}, header declared {:#010x}",
            hdr.uncompressed_crc32
        ));
    }

    Ok(entries)
}

fn compress_state_bytes(raw_state: &[u8]) -> Result<(u32, Vec<u8>), String> {
    if raw_state.is_empty() {
        return Err("empty machine state payload".to_string());
    }
    let max_comp = lz4_flex::block::get_maximum_output_size(raw_state.len());
    let mut comp = vec![0u8; max_comp];
    if let Ok(n) = lz4_flex::block::compress_into(raw_state, &mut comp) {
        if n < raw_state.len() {
            comp.truncate(n);
            return Ok((STATE_CODEC_LZ4, comp));
        }
    }
    Ok((STATE_CODEC_RAW, raw_state.to_vec()))
}

pub fn decode_state_bytes(
    stored: &[u8],
    sub: &Klz4Subheader,
) -> Result<Vec<u8>, String> {
    if stored.len() != sub.state_stored_len as usize {
        return Err(format!(
            "KLZ4 state byte length mismatch: got {}, expected {}",
            stored.len(),
            sub.state_stored_len
        ));
    }
    let raw = match sub.state_codec {
        STATE_CODEC_RAW => stored.to_vec(),
        STATE_CODEC_LZ4 => {
            let expected = sub.state_uncompressed_len as usize;
            let mut out = vec![0u8; expected];
            let n = lz4_flex::block::decompress_into(stored, &mut out)
                .map_err(|e| format!("KLZ4 state decompress failed: {e}"))?;
            if n != expected {
                return Err(format!(
                    "KLZ4 state decoded length {n} != expected {expected}"
                ));
            }
            out
        }
        other => return Err(format!("unsupported KLZ4 state_codec {other}")),
    };
    let actual_crc = crc32_bytes(&raw);
    if actual_crc != sub.state_uncompressed_crc32 {
        return Err(format!(
            "KLZ4 state CRC32 mismatch: expected {:#010x}, got {actual_crc:#010x}",
            sub.state_uncompressed_crc32
        ));
    }
    Ok(raw)
}

/// Export serialized, LZ4-compressed machine/device state for a v1 `Machine` so a parallel
/// 4-worker browser pool can compress guest RAM directly in-place from shared memory.
pub fn export_v1_parallel_state(
    vm: &Machine,
    requested_chunk_pages: u32,
) -> Result<ExportedParallelState, String> {
    vm.bus.ram.materialize_all();
    let state = vm.snapshot_state()?;
    let ram = vm.bus.ram.as_slice();
    let ram_base = vm.bus.ram.base();
    let ram_size = ram.len();
    let ram_ptr = vm.bus.ram.raw_ptr() as usize;
    if !ram_size.is_multiple_of(PAGE_SIZE) || ram_size == 0 {
        return Err("guest RAM size is not a non-zero multiple of 4 KiB".to_string());
    }
    let chunk_pages = resolve_chunk_pages(ram_size, requested_chunk_pages);
    let total_pages = ram_size / PAGE_SIZE;
    let num_chunks = total_pages.div_ceil(chunk_pages as usize) as u32;
    let flags = state_snapshot_flags(&state.pci);

    let mut raw_state = Vec::with_capacity(65_536);
    let mut w = CrcCountingWriter::new(&mut raw_state);
    let dirty_disk_blocks = write_v1_state_only(&mut w, &state, flags)?;
    let (_, uncomp_len_u64, uncomp_crc) = w.finish()?;
    drop(state);

    let state_uncompressed_len =
        u32::try_from(uncomp_len_u64).map_err(|_| "state uncompressed length overflow")?;
    let (state_codec, state_stored) = compress_state_bytes(&raw_state)?;

    Ok(ExportedParallelState {
        version: SNAPSHOT_VERSION,
        flags,
        ram_ptr,
        ram_base,
        ram_size,
        chunk_pages,
        num_chunks,
        dirty_disk_blocks,
        state_codec,
        state_uncompressed_len,
        state_uncompressed_crc32: uncomp_crc,
        state_stored,
    })
}

/// Export serialized, LZ4-compressed machine/device state for an SMP `SmpMachine` so a parallel
/// 4-worker browser pool can compress guest RAM directly in-place from shared memory.
pub fn export_v2_parallel_state(
    vm: &SmpMachine,
    requested_chunk_pages: u32,
) -> Result<ExportedParallelState, String> {
    vm.ram.materialize_all();
    let state = vm.snapshot_state()?;
    let ram = vm.ram.as_slice();
    let ram_base = vm.ram.base();
    let ram_size = ram.len();
    let ram_ptr = vm.ram.raw_ptr() as usize;
    if !ram_size.is_multiple_of(PAGE_SIZE) || ram_size == 0 {
        return Err("guest RAM size is not a non-zero multiple of 4 KiB".to_string());
    }
    let chunk_pages = resolve_chunk_pages(ram_size, requested_chunk_pages);
    let total_pages = ram_size / PAGE_SIZE;
    let num_chunks = total_pages.div_ceil(chunk_pages as usize) as u32;
    let flags = state_snapshot_flags(&state.pci);

    let mut raw_state = Vec::with_capacity(65_536);
    let mut w = CrcCountingWriter::new(&mut raw_state);
    let dirty_disk_blocks = write_v2_state_only(&mut w, &state, flags)?;
    let (_, uncomp_len_u64, uncomp_crc) = w.finish()?;
    drop(state);

    let state_uncompressed_len =
        u32::try_from(uncomp_len_u64).map_err(|_| "state uncompressed length overflow")?;
    let (state_codec, state_stored) = compress_state_bytes(&raw_state)?;

    Ok(ExportedParallelState {
        version: SNAPSHOT_VERSION_V2,
        flags,
        ram_ptr,
        ram_base,
        ram_size,
        chunk_pages,
        num_chunks,
        dirty_disk_blocks,
        state_codec,
        state_uncompressed_len,
        state_uncompressed_crc32: uncomp_crc,
        state_stored,
    })
}

fn resolve_chunk_pages(ram_size: usize, requested: u32) -> u32 {
    let total_pages = ram_size / PAGE_SIZE;
    if requested != 0
        && (MIN_CHUNK_PAGES as u32..=MAX_CHUNK_PAGES as u32).contains(&requested)
        && requested.is_power_of_two()
        && total_pages.div_ceil(requested as usize) <= MAX_LZ4_CHUNKS as usize
    {
        requested
    } else {
        default_chunk_pages(ram_size)
    }
}

#[cfg(test)]
pub(crate) fn resolve_chunk_pages_for_test(ram_size: usize, requested: u32) -> u32 {
    resolve_chunk_pages(ram_size, requested)
}

fn allocate_or_reuse_ram(
    ram_base: u64,
    ram_size: usize,
    reusable_ram: &mut Option<GuestRam>,
) -> Result<(GuestRam, bool), String> {
    if !ram_size.is_multiple_of(PAGE_SIZE) {
        return Err(format!(
            "snapshot ram_size {ram_size:#x} is not {PAGE_SIZE}-byte aligned"
        ));
    }
    let mut reused = false;
    let mut ram = match reusable_ram.take() {
        Some(mut prev) if prev.len() == ram_size && prev.is_unique() => {
            prev.set_pager(None);
            prev.set_access_tracker(None);
            prev.rebind_base(ram_base).map_err(|e| e.to_string())?;
            reused = true;
            prev
        }
        other => {
            drop(other);
            GuestRam::allocate(ram_base, ram_size).map_err(|e| e.to_string())?
        }
    };
    ram.invalidate_known_hashes();
    Ok((ram, reused))
}

/// Construct a `Machine` from validated `KLZ4` state bytes, parking/reusing `GuestRam`
/// so a parallel 4-worker pool can populate RAM chunks directly in-place before commit.
pub fn begin_v1_parallel_restore<FM>(
    hdr: &SnapshotHeader,
    sub: &Klz4Subheader,
    state_stored: &[u8],
    block_backends: Vec<Box<dyn BlockBackend>>,
    metal_factory: FM,
    reusable_ram: &mut Option<GuestRam>,
) -> Result<(Machine, bool), String>
where
    FM: FnMut(&VirtioMetalSnapshot) -> Result<(Box<dyn VirtioDevice>, ShmBarConfig), String>,
{
    let raw_state = decode_state_bytes(state_stored, sub)?;
    let v1_state: MachineStateSnapshot = if hdr.version == SNAPSHOT_VERSION_V2 {
        let mut reader = BoundedCrcReader::new(raw_state.as_slice(), raw_state.len() as u64);
        let smp_state = read_v2_state_only(&mut reader, hdr.flags)?;
        reader.finish_and_verify(sub.state_uncompressed_crc32)?;
        smp_state.to_v1()?
    } else {
        let mut reader = BoundedCrcReader::new(raw_state.as_slice(), raw_state.len() as u64);
        let st = read_v1_state_only(&mut reader, hdr.flags)?;
        reader.finish_and_verify(sub.state_uncompressed_crc32)?;
        st
    };

    let ram_size =
        usize::try_from(hdr.ram_size).map_err(|_| "snapshot ram_size overflows usize".to_string())?;
    let (ram, reused) = allocate_or_reuse_ram(hdr.ram_base, ram_size, reusable_ram)?;
    let machine = Machine::from_snapshot_with_devices(
        ram,
        v1_state,
        block_backends,
        |net| Ok(Box::new(VirtioNet::from_snapshot(net)?)),
        metal_factory,
    )?;
    Ok((machine, reused))
}

/// Construct an `SmpMachine` from validated `KLZ4` state bytes, parking/reusing `GuestRam`
/// so a parallel 4-worker pool can populate RAM chunks directly in-place before commit.
pub fn begin_v2_parallel_restore<FM>(
    hdr: &SnapshotHeader,
    sub: &Klz4Subheader,
    state_stored: &[u8],
    target_cpus: usize,
    block_backends: Vec<Box<dyn BlockBackend>>,
    metal_factory: FM,
    reusable_ram: &mut Option<GuestRam>,
) -> Result<(SmpMachine, bool), String>
where
    FM: FnMut(&VirtioMetalSnapshot) -> Result<(Box<dyn VirtioDevice>, ShmBarConfig), String>,
{
    let raw_state = decode_state_bytes(state_stored, sub)?;
    let smp_state: SmpMachineStateSnapshot = if hdr.version == SNAPSHOT_VERSION_V2 {
        let mut reader = BoundedCrcReader::new(raw_state.as_slice(), raw_state.len() as u64);
        let st = read_v2_state_only(&mut reader, hdr.flags)?;
        reader.finish_and_verify(sub.state_uncompressed_crc32)?;
        st
    } else {
        let mut reader = BoundedCrcReader::new(raw_state.as_slice(), raw_state.len() as u64);
        let st = read_v1_state_only(&mut reader, hdr.flags)?;
        reader.finish_and_verify(sub.state_uncompressed_crc32)?;
        SmpMachineStateSnapshot::from_v1(st, target_cpus.clamp(1, MAX_VCPUS))
    };

    let ram_size =
        usize::try_from(hdr.ram_size).map_err(|_| "snapshot ram_size overflows usize".to_string())?;
    let (ram, reused) = allocate_or_reuse_ram(hdr.ram_base, ram_size, reusable_ram)?;
    let machine = SmpMachine::from_snapshot_with_devices(
        ram,
        smp_state,
        block_backends,
        |net| Ok(Box::new(VirtioNet::from_snapshot(net)?)),
        metal_factory,
    )?;
    Ok((machine, reused))
}

fn assemble_lz4_chunked_snapshot(
    exported: ExportedParallelState,
    ram: &[u8],
) -> Result<(ChunkedSnapshotBuf, SnapshotStats), String> {
    let chunk_pages = exported.chunk_pages as usize;
    let total_pages = ram.len() / PAGE_SIZE;
    let num_chunks = exported.num_chunks as usize;
    let sub = Klz4Subheader {
        page_size: PAGE_SIZE as u32,
        chunk_pages: exported.chunk_pages,
        num_chunks: exported.num_chunks,
        state_codec: exported.state_codec,
        state_uncompressed_len: exported.state_uncompressed_len,
        state_stored_len: u32::try_from(exported.state_stored.len())
            .map_err(|_| "state stored length overflow")?,
        state_uncompressed_crc32: exported.state_uncompressed_crc32,
    };
    let sub_bytes = encode_klz4_subheader(&sub);
    let dir_bytes_len = num_chunks * KLZ4_DIR_ENTRY_LEN;

    let mut out = ChunkedSnapshotBuf::new_with_header_placeholder()?;
    out.write_all(&sub_bytes)
        .map_err(|e| format!("KLZ4 subheader write error: {e}"))?;
    let dir_offset = HEADER_LEN + KLZ4_SUBHEADER_LEN;
    out.write_zeros(dir_bytes_len)?;
    out.write_all(&exported.state_stored)
        .map_err(|e| format!("KLZ4 state write error: {e}"))?;

    let mut dir_entries = Vec::with_capacity(num_chunks);
    let max_out = max_compressed_chunk_len(chunk_pages);
    let mut chunk_out = vec![0u8; max_out];
    let mut pack_scratch = vec![0u8; chunk_pages * PAGE_SIZE];

    let mut total_present_pages = 0usize;
    let mut total_uncomp_bytes: u64 = exported.state_uncompressed_len as u64;
    let mut combined_uncomp_crc = exported.state_uncompressed_crc32;

    for idx in 0..num_chunks {
        let start_page = idx * chunk_pages;
        let pages_in_chunk = (total_pages - start_page).min(chunk_pages);
        let byte_start = start_page * PAGE_SIZE;
        let byte_len = pages_in_chunk * PAGE_SIZE;
        let res = encode_ram_chunk_into(
            &ram[byte_start..byte_start + byte_len],
            &mut chunk_out,
            &mut pack_scratch[..byte_len],
        )
        .map_err(|e| format!("KLZ4 chunk {idx} encode failed: {e}"))?;

        if res.stored_len > 0 {
            out.write_all(&chunk_out[..res.stored_len])
                .map_err(|e| format!("KLZ4 chunk {idx} buffer write error: {e}"))?;
        }
        let raw_chunk_bytes = (res.present_pages as u64) * (PAGE_SIZE as u64);
        total_present_pages += res.present_pages as usize;
        total_uncomp_bytes = total_uncomp_bytes
            .checked_add(raw_chunk_bytes)
            .ok_or_else(|| "KLZ4 uncompressed byte count overflow".to_string())?;
        if raw_chunk_bytes > 0 {
            combined_uncomp_crc =
                crc32_combine(combined_uncomp_crc, res.raw_crc32, raw_chunk_bytes);
        }

        dir_entries.push(Klz4DirEntry {
            codec: res.codec,
            present_pages: res.present_pages,
            bitmap_len: res.bitmap_len as u32,
            stored_len: res.stored_len as u32,
            raw_crc32: res.raw_crc32,
            stored_crc32: res.stored_crc32,
        });
    }

    let mut dir_buf = Vec::with_capacity(dir_bytes_len);
    for e in &dir_entries {
        dir_buf.extend_from_slice(&encode_klz4_dir_entry(e));
    }

    // Compute exact full-payload compressed CRC32 via GF(2) crc32_combine.
    let mut comp_crc = crc32_bytes(&sub_bytes);
    comp_crc = crc32_combine(comp_crc, crc32_bytes(&dir_buf), dir_buf.len() as u64);
    comp_crc = crc32_combine(
        comp_crc,
        crc32_bytes(&exported.state_stored),
        exported.state_stored.len() as u64,
    );
    for e in &dir_entries {
        if e.stored_len > 0 {
            comp_crc = crc32_combine(comp_crc, e.stored_crc32, e.stored_len as u64);
        }
    }

    out.patch_bytes(dir_offset, &dir_buf)?;

    let compressed_len = out.payload_len() as u64;
    let mut hdr = [0u8; HEADER_LEN];
    hdr[0..4].copy_from_slice(&SNAPSHOT_MAGIC);
    hdr[4..8].copy_from_slice(&exported.version.to_le_bytes());
    hdr[8..12].copy_from_slice(&exported.flags.to_le_bytes());
    hdr[12] = SnapshotCompression::Lz4Chunked as u8;
    hdr[16..24].copy_from_slice(&exported.ram_base.to_le_bytes());
    hdr[24..32].copy_from_slice(&(exported.ram_size as u64).to_le_bytes());
    hdr[32..40].copy_from_slice(&total_uncomp_bytes.to_le_bytes());
    hdr[40..48].copy_from_slice(&compressed_len.to_le_bytes());
    hdr[48..52].copy_from_slice(&comp_crc.to_le_bytes());
    hdr[52..56].copy_from_slice(&combined_uncomp_crc.to_le_bytes());
    out.write_header(&hdr);

    let stats = SnapshotStats {
        ram_bytes: exported.ram_size,
        total_pages,
        present_pages: total_present_pages,
        dirty_disk_blocks: exported.dirty_disk_blocks,
        uncompressed_bytes: total_uncomp_bytes,
        compressed_bytes: compressed_len,
        total_bytes: out.total_len(),
        compression: SnapshotCompression::Lz4Chunked,
    };
    Ok((out, stats))
}

pub fn save_v1_lz4_chunked(vm: &Machine) -> Result<(ChunkedSnapshotBuf, SnapshotStats), String> {
    let exported = export_v1_parallel_state(vm, 0)?;
    assemble_lz4_chunked_snapshot(exported, vm.bus.ram.as_slice())
}

pub fn save_v2_lz4_chunked(
    vm: &SmpMachine,
) -> Result<(ChunkedSnapshotBuf, SnapshotStats), String> {
    let exported = export_v2_parallel_state(vm, 0)?;
    assemble_lz4_chunked_snapshot(exported, vm.ram.as_slice())
}

pub(crate) fn decompress_lz4_chunked_v1_payload(
    hdr: &SnapshotHeader,
    compressed_payload: &[u8],
    ram_size: usize,
    reusable_ram: &mut Option<GuestRam>,
) -> Result<(MachineStateSnapshot, GuestRam), String> {
    let sub = parse_klz4_subheader(compressed_payload, hdr)?;
    let dir_start = KLZ4_SUBHEADER_LEN;
    let dir_end = dir_start + (sub.num_chunks as usize) * KLZ4_DIR_ENTRY_LEN;
    let entries = parse_klz4_directory(&compressed_payload[dir_start..dir_end], &sub, hdr)?;

    let state_start = dir_end;
    let state_end = state_start + sub.state_stored_len as usize;
    let raw_state = decode_state_bytes(&compressed_payload[state_start..state_end], &sub)?;
    let mut reader = BoundedCrcReader::new(raw_state.as_slice(), raw_state.len() as u64);
    let state = read_v1_state_only(&mut reader, hdr.flags)?;
    reader.finish_and_verify(sub.state_uncompressed_crc32)?;

    let ram = decode_all_ram_chunks(
        hdr,
        &sub,
        &entries,
        &compressed_payload[state_end..],
        ram_size,
        reusable_ram,
    )?;
    Ok((state, ram))
}

pub(crate) fn decompress_lz4_chunked_v2_payload(
    hdr: &SnapshotHeader,
    compressed_payload: &[u8],
    ram_size: usize,
    reusable_ram: &mut Option<GuestRam>,
) -> Result<(SmpMachineStateSnapshot, GuestRam), String> {
    let sub = parse_klz4_subheader(compressed_payload, hdr)?;
    let dir_start = KLZ4_SUBHEADER_LEN;
    let dir_end = dir_start + (sub.num_chunks as usize) * KLZ4_DIR_ENTRY_LEN;
    let entries = parse_klz4_directory(&compressed_payload[dir_start..dir_end], &sub, hdr)?;

    let state_start = dir_end;
    let state_end = state_start + sub.state_stored_len as usize;
    let raw_state = decode_state_bytes(&compressed_payload[state_start..state_end], &sub)?;
    let mut reader = BoundedCrcReader::new(raw_state.as_slice(), raw_state.len() as u64);
    let state = read_v2_state_only(&mut reader, hdr.flags)?;
    reader.finish_and_verify(sub.state_uncompressed_crc32)?;

    let ram = decode_all_ram_chunks(
        hdr,
        &sub,
        &entries,
        &compressed_payload[state_end..],
        ram_size,
        reusable_ram,
    )?;
    Ok((state, ram))
}

fn decode_all_ram_chunks(
    hdr: &SnapshotHeader,
    sub: &Klz4Subheader,
    entries: &[Klz4DirEntry],
    chunks_data: &[u8],
    ram_size: usize,
    reusable_ram: &mut Option<GuestRam>,
) -> Result<GuestRam, String> {
    let (mut ram, reused) = allocate_or_reuse_ram(hdr.ram_base, ram_size, reusable_ram)?;
    let ram_slice = ram.as_mut_slice();
    let total_pages = ram_size / PAGE_SIZE;
    let chunk_pages = sub.chunk_pages as usize;
    let mut unpack_scratch = vec![0u8; chunk_pages * PAGE_SIZE];
    let mut cursor = 0usize;

    for (idx, entry) in entries.iter().enumerate() {
        let start_page = idx * chunk_pages;
        let pages_in_chunk = (total_pages - start_page).min(chunk_pages);
        let byte_start = start_page * PAGE_SIZE;
        let byte_len = pages_in_chunk * PAGE_SIZE;
        let stored_end = cursor
            .checked_add(entry.stored_len as usize)
            .ok_or_else(|| "KLZ4 chunk offset overflow".to_string())?;
        if stored_end > chunks_data.len() {
            return Err(format!("KLZ4 chunk {idx} exceeds payload bounds"));
        }
        decode_ram_chunk_into(
            &chunks_data[cursor..stored_end],
            entry.codec,
            entry.present_pages,
            entry.raw_crc32,
            entry.stored_crc32,
            reused,
            &mut ram_slice[byte_start..byte_start + byte_len],
            &mut unpack_scratch[..byte_len],
        )
        .map_err(|e| format!("KLZ4 chunk {idx} decode failed: {e}"))?;
        cursor = stored_end;
    }
    if cursor != chunks_data.len() {
        return Err("KLZ4 payload contains trailing unconsumed chunk bytes".to_string());
    }
    Ok(ram)
}

/// Transcode a `SnapshotCompression::Lz4Chunked` `.kwsn` v1/v2 snapshot into a standard
/// uncompressed sparse (`SnapshotCompression::Raw`) `.kwsn` buffer.
pub(crate) fn transcode_lz4_chunked_to_raw(
    bytes: &[u8],
    hdr: &SnapshotHeader,
) -> Result<ChunkedSnapshotBuf, String> {
    let payload = &bytes[HEADER_LEN..];
    let sub = parse_klz4_subheader(payload, hdr)?;
    let dir_start = KLZ4_SUBHEADER_LEN;
    let dir_end = dir_start + (sub.num_chunks as usize) * KLZ4_DIR_ENTRY_LEN;
    let entries = parse_klz4_directory(&payload[dir_start..dir_end], &sub, hdr)?;

    let state_start = dir_end;
    let state_end = state_start + sub.state_stored_len as usize;
    let raw_state = decode_state_bytes(&payload[state_start..state_end], &sub)?;

    let total_pages = (hdr.ram_size / PAGE_SIZE as u64) as usize;
    let chunk_pages = sub.chunk_pages as usize;
    let global_bitmap_len = total_pages.div_ceil(8);
    let mut global_bitmap = vec![0u8; global_bitmap_len];
    let mut total_present_pages = 0usize;

    // Pass 1: validate stored chunk bitmaps and build global sparse RAM page bitmap.
    let chunks_data = &payload[state_end..];
    let mut cursor = 0usize;
    for (idx, entry) in entries.iter().enumerate() {
        let start_page = idx * chunk_pages;
        let pages_in_chunk = (total_pages - start_page).min(chunk_pages);
        let stored_end = cursor + entry.stored_len as usize;
        if stored_end > chunks_data.len() {
            return Err(format!("KLZ4 chunk {idx} exceeds payload bounds"));
        }
        if entry.present_pages > 0 {
            let chunk_bmp = &chunks_data[cursor..cursor + entry.bitmap_len as usize];
            for p in 0..pages_in_chunk {
                if (chunk_bmp[p / 8] & (1u8 << (p % 8))) != 0 {
                    let gp = start_page + p;
                    global_bitmap[gp / 8] |= 1u8 << (gp % 8);
                    total_present_pages += 1;
                }
            }
        }
        cursor = stored_end;
    }
    let declared_present: usize = entries.iter().map(|e| e.present_pages as usize).sum();
    if total_present_pages != declared_present {
        return Err(format!(
            "KLZ4 bitmap present page count {total_present_pages} disagrees with directory {declared_present}"
        ));
    }

    let mut out = ChunkedSnapshotBuf::new_with_header_placeholder()?;
    let (raw_len, raw_crc) = {
        let mut w = CrcCountingWriter::new(&mut out);
        w.write_bytes(&raw_state)?;
        w.write_u32(PAGE_SIZE as u32)?;
        w.write_u32(total_pages as u32)?;
        w.write_u32(total_present_pages as u32)?;
        w.write_u32(global_bitmap_len as u32)?;
        w.write_bytes(&global_bitmap)?;

        let mut bmp_scratch = vec![0u8; chunk_pages.div_ceil(8)];
        let mut unpack_scratch = vec![0u8; chunk_pages * PAGE_SIZE];
        let mut cpos = 0usize;
        for (idx, entry) in entries.iter().enumerate() {
            let start_page = idx * chunk_pages;
            let pages_in_chunk = (total_pages - start_page).min(chunk_pages);
            let stored_end = cpos + entry.stored_len as usize;
            if entry.present_pages > 0 {
                let info = decode_packed_ram_chunk(
                    &chunks_data[cpos..stored_end],
                    pages_in_chunk,
                    entry.codec,
                    entry.present_pages,
                    entry.raw_crc32,
                    entry.stored_crc32,
                    &mut bmp_scratch,
                    &mut unpack_scratch,
                )
                .map_err(|e| format!("KLZ4 chunk {idx} transcode failed: {e}"))?;
                w.write_bytes(&unpack_scratch[..info.raw_len])?;
            }
            cpos = stored_end;
        }
        let (_, len, crc) = w.finish()?;
        (len, crc)
    };

    let mut raw_hdr = [0u8; HEADER_LEN];
    raw_hdr.copy_from_slice(&bytes[..HEADER_LEN]);
    raw_hdr[12] = SnapshotCompression::Raw as u8;
    raw_hdr[32..40].copy_from_slice(&raw_len.to_le_bytes());
    raw_hdr[40..48].copy_from_slice(&raw_len.to_le_bytes());
    raw_hdr[48..52].copy_from_slice(&raw_crc.to_le_bytes());
    raw_hdr[52..56].copy_from_slice(&raw_crc.to_le_bytes());
    out.write_header(&raw_hdr);
    Ok(out)
}
