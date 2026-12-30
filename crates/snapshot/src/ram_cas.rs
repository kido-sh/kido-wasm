//! 64 KiB Content-Addressed RAM Chunk Store & Lazy Boot Bundle (`KWSB` v1).
//!
//! Splits guest RAM into 64 KiB chunks addressed by the first 16 bytes (32 hex chars)
//! of their SHA-256 digest. Only the compact machine/device state plus the exact
//! hot working set of 64 KiB chunks are embedded in the initial `boot-*.kwsb` bundle;
//! all remaining cold non-zero chunks fault in on demand or prefetch asynchronously
//! from a shared content-addressed pool (`ram-chunks/<32hex>.bin`).

use std::collections::BTreeSet;
use std::fs;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;

use crc32fast::Hasher as Crc32;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use flate2::Compression;
use kido_arm64_core::MAX_VCPUS;
use kido_devices::memory::{
    GuestRam, MemError, RamChunkFetcher, RamPager, CHUNK_STATE_MISSING, CHUNK_STATE_PRESENT,
    PLATFORM_MAX_RAM_SIZE, RAM_CHUNK_SHIFT, RAM_CHUNK_SIZE,
};
use kido_devices::pci::ShmBarConfig;
use kido_devices::virtio::blk::BlockBackend;
use kido_devices::virtio::{VirtioDevice, VirtioMetalSnapshot};
use kido_devices::{Machine, MachineStateSnapshot, SmpMachine, SmpMachineStateSnapshot};
use kido_virtio_net::VirtioNet;

use crate::v2::{
    decompress_v2_payload, read_v2_state_only, write_v2_state_only, SNAPSHOT_VERSION_V2,
};
use crate::{
    inspect_snapshot_header, read_payload, read_v1_state_only, state_snapshot_flags,
    write_v1_state_only, BoundedCrcReader, CrcCountingWriter, SnapshotCompression, HEADER_LEN,
    SNAPSHOT_VERSION, SUPPORTED_SNAPSHOT_FLAGS,
};

pub const KWSB_MAGIC: [u8; 4] = *b"KWSB";
pub const KWSB_VERSION: u32 = 1;
pub const KWSB_HEADER_LEN: usize = 64;
/// Binary record size for each entry in the chunk hash table: `(chunk_idx: u32, hash16: [u8; 16], comp_bytes: u32)`.
pub const KWSB_CAS_ENTRY_BYTES: usize = 24;

/// Maximum uncompressed state section size (32 MiB).
const MAX_KWSB_STATE_UNCOMPRESSED: u64 = 32 * 1024 * 1024;
/// Maximum hot working set chunk count (safety guard: 4096 chunks = 256 MiB raw).
const MAX_KWSB_HOT_CHUNKS: u32 = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LazyBootHeader {
    pub version: u32,
    pub state_version: u32,
    pub flags: u32,
    pub ram_base: u64,
    pub ram_size: u64,
    pub chunk_size: u32,
    pub total_chunks: u32,
    pub nonzero_chunks: u32,
    pub hot_chunks: u32,
    pub num_vcpus: u32,
    pub state_uncompressed_len: u32,
    pub state_compressed_len: u32,
    pub state_uncompressed_crc32: u32,
    pub hot_compressed_len: u32,
    pub hot_crc32: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CasChunkEntry {
    pub chunk_idx: u32,
    pub hash16: [u8; 16],
    pub comp_bytes: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LazyPackStats {
    pub ram_bytes: usize,
    pub total_chunks: usize,
    pub nonzero_chunks: usize,
    pub hot_chunks: usize,
    pub cold_chunks: usize,
    pub new_cas_chunks: usize,
    pub reused_cas_chunks: usize,
    pub state_comp_bytes: usize,
    pub hot_comp_bytes: usize,
    pub boot_bundle_bytes: usize,
    pub new_cas_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct LazyRestoreResult {
    pub header: LazyBootHeader,
    pub reused_chunks: u32,
    pub hot_chunks_loaded: u32,
    pub cold_chunks_missing: u32,
    /// Full CAS table (`nonzero_chunks` entries) for host-side chunk lookup & background prefetch.
    pub cas_entries: Vec<CasChunkEntry>,
    /// Subset of `cas_entries` that are currently `MISSING` and should be prefetched in background.
    pub missing_entries: Vec<CasChunkEntry>,
}

// ---------------------------------------------------------------------------
// Zero-dependency FIPS 180-4 SHA-256 (standard 32-byte digest + 16-byte CAS ID)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (i, slot) in w.iter_mut().take(16).enumerate() {
        let j = i * 4;
        *slot = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let (chunks, rem) = data.as_chunks::<64>();
    for arr in chunks {
        sha256_compress(&mut state, arr);
    }
    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let bit_len = (data.len() as u64).wrapping_mul(8);
    if rem.len() >= 56 {
        sha256_compress(&mut state, &tail);
        tail = [0u8; 64];
    }
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress(&mut state, &tail);

    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn sha256_chunk_16(chunk: &[u8]) -> [u8; 16] {
    let full = sha256(chunk);
    let mut out = [0u8; 16];
    out.copy_from_slice(&full[..16]);
    out
}

pub fn hash16_to_hex(hash: &[u8; 16]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(32);
    for &b in hash {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

#[inline]
pub fn is_chunk_all_zero(chunk: &[u8]) -> bool {
    kido_lz4_simd::is_zero_slice(chunk)
}

#[inline]
pub fn is_lazy_boot_bundle(bytes: &[u8]) -> bool {
    bytes.len() >= KWSB_HEADER_LEN && bytes[0..4] == KWSB_MAGIC
}

pub fn decompress_ram_chunk_into(compressed: &[u8], dst: &mut [u8]) -> Result<(), String> {
    let expected = dst.len();
    if expected == 0 || expected > RAM_CHUNK_SIZE {
        return Err(format!("invalid RAM chunk destination length {expected}"));
    }
    let mut dec = DeflateDecoder::new(compressed);
    let mut filled = 0usize;
    while filled < expected {
        let n = dec
            .read(&mut dst[filled..])
            .map_err(|e| format!("RAM chunk deflate read error: {e}"))?;
        if n == 0 {
            return Err(format!(
                "RAM chunk deflate truncated: got {filled}, expected {expected}"
            ));
        }
        filled += n;
    }
    let mut extra = [0u8; 1];
    let trailing = dec
        .read(&mut extra)
        .map_err(|e| format!("RAM chunk deflate trailing check error: {e}"))?;
    if trailing != 0 {
        return Err(format!(
            "RAM chunk deflate overflow: exceeds expected {expected} bytes"
        ));
    }
    Ok(())
}

/// Inspect and validate the 64-byte `KWSB` header and section bounds.
pub fn inspect_lazy_boot_header(bytes: &[u8]) -> Result<LazyBootHeader, String> {
    if bytes.len() < KWSB_HEADER_LEN {
        return Err(format!(
            "KWSB bundle too small: {} bytes (need >= {KWSB_HEADER_LEN})",
            bytes.len()
        ));
    }
    if bytes[0..4] != KWSB_MAGIC {
        return Err("invalid KWSB magic".to_string());
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if version != KWSB_VERSION {
        return Err(format!("unsupported KWSB version {version}"));
    }
    let state_version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if state_version != SNAPSHOT_VERSION && state_version != SNAPSHOT_VERSION_V2 {
        return Err(format!("unsupported KWSB state version {state_version}"));
    }
    let flags = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    if (flags & !SUPPORTED_SNAPSHOT_FLAGS) != 0 {
        return Err(format!("unsupported KWSB flags {flags:#x}"));
    }
    let ram_base = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    let ram_size = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
    let chunk_size = u32::from_le_bytes(bytes[32..36].try_into().unwrap());
    let nonzero_chunks = u32::from_le_bytes(bytes[36..40].try_into().unwrap());
    let hot_chunks = u32::from_le_bytes(bytes[40..44].try_into().unwrap());
    let num_vcpus = u32::from_le_bytes(bytes[44..48].try_into().unwrap());
    let state_uncompressed_len = u32::from_le_bytes(bytes[48..52].try_into().unwrap());
    let state_compressed_len = u32::from_le_bytes(bytes[52..56].try_into().unwrap());
    let state_uncompressed_crc32 = u32::from_le_bytes(bytes[56..60].try_into().unwrap());
    let hot_compressed_len = u32::from_le_bytes(bytes[60..64].try_into().unwrap());

    if chunk_size as usize != RAM_CHUNK_SIZE {
        return Err(format!(
            "unsupported KWSB chunk size {chunk_size} (expected {RAM_CHUNK_SIZE})"
        ));
    }
    if ram_size == 0
        || ram_size > PLATFORM_MAX_RAM_SIZE as u64
        || !(ram_size as usize).is_multiple_of(RAM_CHUNK_SIZE)
    {
        return Err(format!(
            "invalid KWSB ram_size {ram_size:#x} (max {PLATFORM_MAX_RAM_SIZE:#x})"
        ));
    }
    let total_chunks = (ram_size as usize / RAM_CHUNK_SIZE) as u32;
    if nonzero_chunks > total_chunks {
        return Err(format!(
            "KWSB nonzero_chunks {nonzero_chunks} exceeds total_chunks {total_chunks}"
        ));
    }
    if hot_chunks > nonzero_chunks || hot_chunks > MAX_KWSB_HOT_CHUNKS {
        return Err(format!(
            "KWSB hot_chunks {hot_chunks} invalid (nonzero={nonzero_chunks}, max={MAX_KWSB_HOT_CHUNKS})"
        ));
    }
    if num_vcpus == 0 || (num_vcpus as usize) > MAX_VCPUS {
        return Err(format!("invalid KWSB num_vcpus {num_vcpus}"));
    }
    if (state_uncompressed_len as u64) > MAX_KWSB_STATE_UNCOMPRESSED {
        return Err("KWSB state section exceeds limit".to_string());
    }

    let cas_table_bytes = (nonzero_chunks as usize)
        .checked_mul(KWSB_CAS_ENTRY_BYTES)
        .ok_or_else(|| "KWSB CAS table length overflow".to_string())?;
    let expected_total = KWSB_HEADER_LEN
        .checked_add(state_compressed_len as usize)
        .and_then(|v| v.checked_add(cas_table_bytes))
        .and_then(|v| v.checked_add(hot_compressed_len as usize))
        .and_then(|v| v.checked_add(4)) // trailing CRC32 over hot_compressed section
        .ok_or_else(|| "KWSB bundle size overflow".to_string())?;
    if bytes.len() != expected_total {
        return Err(format!(
            "KWSB bundle size mismatch: got {}, expected {expected_total}",
            bytes.len()
        ));
    }
    let hot_crc32 = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());

    Ok(LazyBootHeader {
        version,
        state_version,
        flags,
        ram_base,
        ram_size,
        chunk_size,
        total_chunks,
        nonzero_chunks,
        hot_chunks,
        num_vcpus,
        state_uncompressed_len,
        state_compressed_len,
        state_uncompressed_crc32,
        hot_compressed_len,
        hot_crc32,
    })
}

fn parse_cas_table(table_bytes: &[u8], total_chunks: u32) -> Result<Vec<CasChunkEntry>, String> {
    if !table_bytes.len().is_multiple_of(KWSB_CAS_ENTRY_BYTES) {
        return Err("misaligned KWSB CAS table".to_string());
    }
    let count = table_bytes.len() / KWSB_CAS_ENTRY_BYTES;
    let mut entries = Vec::with_capacity(count);
    let mut prev_idx: Option<u32> = None;
    for i in 0..count {
        let off = i * KWSB_CAS_ENTRY_BYTES;
        let chunk_idx = u32::from_le_bytes(table_bytes[off..off + 4].try_into().unwrap());
        if chunk_idx >= total_chunks {
            return Err(format!(
                "KWSB CAS entry chunk_idx {chunk_idx} out of range ({total_chunks})"
            ));
        }
        if let Some(prev) = prev_idx {
            if chunk_idx <= prev {
                return Err("KWSB CAS table chunk indices must be strictly ascending".to_string());
            }
        }
        prev_idx = Some(chunk_idx);
        let mut hash16 = [0u8; 16];
        hash16.copy_from_slice(&table_bytes[off + 4..off + 20]);
        let comp_bytes = u32::from_le_bytes(table_bytes[off + 20..off + 24].try_into().unwrap());
        entries.push(CasChunkEntry {
            chunk_idx,
            hash16,
            comp_bytes,
        });
    }
    Ok(entries)
}

fn prepare_lazy_ram(
    hdr: &LazyBootHeader,
    cas_entries: &[CasChunkEntry],
    hot_compressed: &[u8],
    reusable_ram: &mut Option<GuestRam>,
    fetcher: Arc<dyn RamChunkFetcher>,
) -> Result<(GuestRam, u32, u32, Vec<CasChunkEntry>), String> {
    let ram_size =
        usize::try_from(hdr.ram_size).map_err(|_| "KWSB ram_size overflows usize".to_string())?;
    let total_chunks = hdr.total_chunks as usize;

    let mut hash_by_chunk = vec![[0u8; 16]; total_chunks];
    let mut cas_pos_by_chunk = vec![u32::MAX; total_chunks];
    for (pos, entry) in cas_entries.iter().enumerate() {
        hash_by_chunk[entry.chunk_idx as usize] = entry.hash16;
        cas_pos_by_chunk[entry.chunk_idx as usize] = pos as u32;
    }

    let prev_clean_hashes: Option<Vec<Option<[u8; 16]>>>;
    let mut ram = match reusable_ram.take() {
        Some(mut prev) if prev.len() == ram_size && prev.is_unique() => {
            prev_clean_hashes = prev.reusable_chunk_hashes();
            prev.set_pager(None);
            prev.set_access_tracker(None);
            prev.rebind_base(hdr.ram_base).map_err(|e| e.to_string())?;
            prev
        }
        other => {
            drop(other);
            let fresh = GuestRam::allocate(hdr.ram_base, ram_size).map_err(|e| e.to_string())?;
            prev_clean_hashes = Some(vec![Some([0u8; 16]); total_chunks]);
            fresh
        }
    };

    let mut states = vec![CHUNK_STATE_PRESENT; total_chunks];
    let mut reused_chunks: u32 = 0;

    {
        let ram_slice = ram.as_mut_slice();
        for c in 0..total_chunks {
            let want_hash = hash_by_chunk[c];
            let prev_hash = prev_clean_hashes
                .as_ref()
                .and_then(|v| v.get(c).copied().flatten());
            if want_hash == [0u8; 16] {
                if prev_hash != Some([0u8; 16]) {
                    let off = c << RAM_CHUNK_SHIFT;
                    ram_slice[off..off + RAM_CHUNK_SIZE].fill(0);
                }
                states[c] = CHUNK_STATE_PRESENT;
            } else if prev_hash == Some(want_hash) {
                // Identical clean chunk already resident in GuestRam: keep in-place with zero I/O!
                states[c] = CHUNK_STATE_PRESENT;
                reused_chunks = reused_chunks.saturating_add(1);
            } else {
                states[c] = CHUNK_STATE_MISSING;
            }
        }
    }

    // Verify CRC32 over compressed hot section and stream inline hot chunks directly into RAM.
    let mut hot_hasher = Crc32::new();
    hot_hasher.update(hot_compressed);
    let actual_hot_crc = hot_hasher.finalize();
    if actual_hot_crc != hdr.hot_crc32 {
        return Err(format!(
            "KWSB hot section CRC32 mismatch: expected {:#010x}, got {actual_hot_crc:#010x}",
            hdr.hot_crc32
        ));
    }

    let mut hot_loaded: u32 = 0;
    if hdr.hot_chunks > 0 {
        let mut dec = DeflateDecoder::new(hot_compressed);
        let ram_slice = ram.as_mut_slice();
        let mut idx_buf = [0u8; 4];
        let mut scratch = vec![0u8; RAM_CHUNK_SIZE];
        for _ in 0..hdr.hot_chunks {
            dec.read_exact(&mut idx_buf)
                .map_err(|e| format!("KWSB hot chunk index read error: {e}"))?;
            let cidx = u32::from_le_bytes(idx_buf) as usize;
            if cidx >= total_chunks {
                return Err(format!("KWSB hot chunk_idx {cidx} out of range"));
            }
            if states[cidx] == CHUNK_STATE_PRESENT {
                // Already matched in-place in RAM; still advance deflate stream.
                dec.read_exact(&mut scratch)
                    .map_err(|e| format!("KWSB hot chunk skip error: {e}"))?;
            } else {
                let off = cidx << RAM_CHUNK_SHIFT;
                dec.read_exact(&mut ram_slice[off..off + RAM_CHUNK_SIZE])
                    .map_err(|e| format!("KWSB hot chunk data read error: {e}"))?;
                states[cidx] = CHUNK_STATE_PRESENT;
                hot_loaded = hot_loaded.saturating_add(1);
            }
        }
        let mut extra = [0u8; 1];
        if dec
            .read(&mut extra)
            .map_err(|e| format!("KWSB hot deflate trailing check error: {e}"))?
            != 0
        {
            return Err("KWSB hot section has trailing bytes".to_string());
        }
    }

    let mut missing_entries = Vec::new();
    for entry in cas_entries {
        if states[entry.chunk_idx as usize] != CHUNK_STATE_PRESENT {
            missing_entries.push(*entry);
        }
    }

    ram.set_known_chunk_hashes(Some(hash_by_chunk));
    if !missing_entries.is_empty() {
        let pager = Arc::new(RamPager::new(states, reused_chunks, fetcher));
        ram.set_pager(Some(pager));
    } else {
        ram.set_pager(None);
    }

    Ok((ram, reused_chunks, hot_loaded, missing_entries))
}

/// Restore a `KWSB` lazy boot bundle into a single-vCPU `Machine` with demand-paged `GuestRam`.
pub fn restore_lazy_snapshot_single<FM>(
    bytes: &[u8],
    block_backends: Vec<Box<dyn BlockBackend>>,
    metal_factory: FM,
    reusable_ram: &mut Option<GuestRam>,
    fetcher: Arc<dyn RamChunkFetcher>,
) -> Result<(Machine, LazyRestoreResult), String>
where
    FM: FnMut(&VirtioMetalSnapshot) -> Result<(Box<dyn VirtioDevice>, ShmBarConfig), String>,
{
    let hdr = inspect_lazy_boot_header(bytes)?;
    let state_start = KWSB_HEADER_LEN;
    let state_end = state_start + hdr.state_compressed_len as usize;
    let cas_start = state_end;
    let cas_end = cas_start + (hdr.nonzero_chunks as usize) * KWSB_CAS_ENTRY_BYTES;
    let hot_start = cas_end;
    let hot_end = hot_start + hdr.hot_compressed_len as usize;

    let state_comp = &bytes[state_start..state_end];
    let cas_entries = parse_cas_table(&bytes[cas_start..cas_end], hdr.total_chunks)?;
    let hot_comp = &bytes[hot_start..hot_end];

    let v1_state: MachineStateSnapshot = if hdr.state_version == SNAPSHOT_VERSION_V2 {
        let dec = DeflateDecoder::new(state_comp);
        let mut reader = BoundedCrcReader::new(dec, hdr.state_uncompressed_len as u64);
        let smp_state = read_v2_state_only(&mut reader, hdr.flags)?;
        reader.finish_and_verify(hdr.state_uncompressed_crc32)?;
        smp_state.to_v1()?
    } else {
        let dec = DeflateDecoder::new(state_comp);
        let mut reader = BoundedCrcReader::new(dec, hdr.state_uncompressed_len as u64);
        let st = read_v1_state_only(&mut reader, hdr.flags)?;
        reader.finish_and_verify(hdr.state_uncompressed_crc32)?;
        st
    };

    let (ram, reused_chunks, hot_chunks_loaded, missing_entries) =
        prepare_lazy_ram(&hdr, &cas_entries, hot_comp, reusable_ram, fetcher)?;
    let cold_chunks_missing = missing_entries.len() as u32;

    let machine = Machine::from_snapshot_with_devices(
        ram,
        v1_state,
        block_backends,
        |net| Ok(Box::new(VirtioNet::from_snapshot(net)?)),
        metal_factory,
    )?;

    Ok((
        machine,
        LazyRestoreResult {
            header: hdr,
            reused_chunks,
            hot_chunks_loaded,
            cold_chunks_missing,
            cas_entries,
            missing_entries,
        },
    ))
}

/// Restore a `KWSB` lazy boot bundle into a multi-vCPU `SmpMachine` with demand-paged `GuestRam`.
pub fn restore_lazy_snapshot_smp<FM>(
    bytes: &[u8],
    target_cpus: usize,
    block_backends: Vec<Box<dyn BlockBackend>>,
    metal_factory: FM,
    reusable_ram: &mut Option<GuestRam>,
    fetcher: Arc<dyn RamChunkFetcher>,
) -> Result<(SmpMachine, LazyRestoreResult), String>
where
    FM: FnMut(&VirtioMetalSnapshot) -> Result<(Box<dyn VirtioDevice>, ShmBarConfig), String>,
{
    let hdr = inspect_lazy_boot_header(bytes)?;
    let state_start = KWSB_HEADER_LEN;
    let state_end = state_start + hdr.state_compressed_len as usize;
    let cas_start = state_end;
    let cas_end = cas_start + (hdr.nonzero_chunks as usize) * KWSB_CAS_ENTRY_BYTES;
    let hot_start = cas_end;
    let hot_end = hot_start + hdr.hot_compressed_len as usize;

    let state_comp = &bytes[state_start..state_end];
    let cas_entries = parse_cas_table(&bytes[cas_start..cas_end], hdr.total_chunks)?;
    let hot_comp = &bytes[hot_start..hot_end];

    let smp_state: SmpMachineStateSnapshot = if hdr.state_version == SNAPSHOT_VERSION_V2 {
        let dec = DeflateDecoder::new(state_comp);
        let mut reader = BoundedCrcReader::new(dec, hdr.state_uncompressed_len as u64);
        let st = read_v2_state_only(&mut reader, hdr.flags)?;
        reader.finish_and_verify(hdr.state_uncompressed_crc32)?;
        st
    } else {
        let dec = DeflateDecoder::new(state_comp);
        let mut reader = BoundedCrcReader::new(dec, hdr.state_uncompressed_len as u64);
        let st = read_v1_state_only(&mut reader, hdr.flags)?;
        reader.finish_and_verify(hdr.state_uncompressed_crc32)?;
        SmpMachineStateSnapshot::from_v1(st, target_cpus.clamp(1, MAX_VCPUS))
    };

    let (ram, reused_chunks, hot_chunks_loaded, missing_entries) =
        prepare_lazy_ram(&hdr, &cas_entries, hot_comp, reusable_ram, fetcher)?;
    let cold_chunks_missing = missing_entries.len() as u32;

    let machine = SmpMachine::from_snapshot_with_devices(
        ram,
        smp_state,
        block_backends,
        |net| Ok(Box::new(VirtioNet::from_snapshot(net)?)),
        metal_factory,
    )?;

    Ok((
        machine,
        LazyRestoreResult {
            header: hdr,
            reused_chunks,
            hot_chunks_loaded,
            cold_chunks_missing,
            cas_entries,
            missing_entries,
        },
    ))
}

/// Convert any existing `.kwsn` v1 or v2 snapshot into a deduplicated 64 KiB CAS pool
/// (`out_dir/ram-chunks/<32hex>.bin`) plus a tiny `out_dir/boot-<stem>.kwsb` boot bundle
/// containing only state + chunk hash table + inline hot working set chunks.
pub fn pack_lazy_snapshot_from_kwsn(
    kwsn_bytes: &[u8],
    hot_chunk_indices: &[u32],
    out_dir: &Path,
    stem: &str,
) -> Result<LazyPackStats, String> {
    let hdr = inspect_snapshot_header(kwsn_bytes)?;
    let compressed_payload = &kwsn_bytes[HEADER_LEN..];
    let actual_comp_crc = crc32fast::hash(compressed_payload);
    if actual_comp_crc != hdr.compressed_crc32 {
        return Err(format!(
            "snapshot compressed CRC32 mismatch: expected {:#010x}, got {actual_comp_crc:#010x}",
            hdr.compressed_crc32
        ));
    }
    let ram_size =
        usize::try_from(hdr.ram_size).map_err(|_| "snapshot ram_size overflows usize".to_string())?;
    if !ram_size.is_multiple_of(RAM_CHUNK_SIZE) {
        return Err(format!(
            "snapshot ram_size {ram_size:#x} is not {RAM_CHUNK_SIZE}-byte aligned"
        ));
    }

    let mut no_reuse = None;
    let (state_version, num_vcpus, flags, state_comp, state_uncomp_len, state_uncomp_crc, ram) =
        if hdr.version == SNAPSHOT_VERSION_V2 {
            let (smp_state, ram) =
                decompress_v2_payload(&hdr, compressed_payload, ram_size, &mut no_reuse)?;
            let nv = smp_state.num_vcpus;
            let fl = state_snapshot_flags(&smp_state.pci);
            let mut comp_buf = Vec::new();
            let enc = DeflateEncoder::new(&mut comp_buf, Compression::default());
            let mut w = CrcCountingWriter::new(enc);
            write_v2_state_only(&mut w, &smp_state, fl)?;
            let (enc, uncomp_len, uncomp_crc) = w.finish()?;
            enc.finish()
                .map_err(|e| format!("KWSB state deflate finish error: {e}"))?;
            (SNAPSHOT_VERSION_V2, nv, fl, comp_buf, uncomp_len, uncomp_crc, ram)
        } else {
            let (v1_state, ram) = match hdr.compression {
                SnapshotCompression::Raw => {
                    let mut r = BoundedCrcReader::new(compressed_payload, hdr.uncompressed_len);
                    let res = read_payload(&mut r, hdr.ram_base, ram_size, hdr.flags, &mut no_reuse)?;
                    r.finish_and_verify(hdr.uncompressed_crc32)?;
                    res
                }
                SnapshotCompression::Lz4 => {
                    let dec = lz4_flex::frame::FrameDecoder::new(compressed_payload);
                    let mut r = BoundedCrcReader::new(dec, hdr.uncompressed_len);
                    let res = read_payload(&mut r, hdr.ram_base, ram_size, hdr.flags, &mut no_reuse)?;
                    r.finish_and_verify(hdr.uncompressed_crc32)?;
                    res
                }
                SnapshotCompression::Deflate => {
                    let dec = DeflateDecoder::new(compressed_payload);
                    let mut r = BoundedCrcReader::new(dec, hdr.uncompressed_len);
                    let res = read_payload(&mut r, hdr.ram_base, ram_size, hdr.flags, &mut no_reuse)?;
                    r.finish_and_verify(hdr.uncompressed_crc32)?;
                    res
                }
                SnapshotCompression::Zstd => {
                    let dec = zstd_native::Decoder::with_buffer(compressed_payload);
                    let mut r = BoundedCrcReader::new(dec, hdr.uncompressed_len);
                    let res = read_payload(&mut r, hdr.ram_base, ram_size, hdr.flags, &mut no_reuse)?;
                    r.finish_and_verify(hdr.uncompressed_crc32)?;
                    res
                }
                SnapshotCompression::Lz4Chunked => {
                    crate::lz4_chunked::decompress_lz4_chunked_v1_payload(
                        &hdr,
                        compressed_payload,
                        ram_size,
                        &mut no_reuse,
                    )?
                }
            };
            let fl = state_snapshot_flags(&v1_state.pci);
            let mut comp_buf = Vec::new();
            let enc = DeflateEncoder::new(&mut comp_buf, Compression::default());
            let mut w = CrcCountingWriter::new(enc);
            write_v1_state_only(&mut w, &v1_state, fl)?;
            let (enc, uncomp_len, uncomp_crc) = w.finish()?;
            enc.finish()
                .map_err(|e| format!("KWSB state deflate finish error: {e}"))?;
            (SNAPSHOT_VERSION, 1u32, fl, comp_buf, uncomp_len, uncomp_crc, ram)
        };

    let chunks_dir = out_dir.join("ram-chunks");
    fs::create_dir_all(&chunks_dir)
        .map_err(|e| format!("failed to create {}: {e}", chunks_dir.display()))?;

    let ram_slice = ram.as_slice();
    let total_chunks = ram_size / RAM_CHUNK_SIZE;
    let hot_set: BTreeSet<u32> = hot_chunk_indices
        .iter()
        .copied()
        .filter(|&c| (c as usize) < total_chunks)
        .collect();

    let mut cas_entries = Vec::new();
    let mut hot_entries: Vec<u32> = Vec::new();
    let mut new_cas_chunks = 0usize;
    let mut reused_cas_chunks = 0usize;
    let mut new_cas_bytes = 0usize;

    for c in 0..total_chunks {
        let off = c << RAM_CHUNK_SHIFT;
        let chunk = &ram_slice[off..off + RAM_CHUNK_SIZE];
        if is_chunk_all_zero(chunk) {
            continue;
        }
        let hash16 = sha256_chunk_16(chunk);
        let hex = hash16_to_hex(&hash16);
        let chunk_path = chunks_dir.join(format!("{hex}.bin"));
        let comp_bytes = if let Ok(meta) = fs::metadata(&chunk_path) {
            reused_cas_chunks += 1;
            meta.len() as u32
        } else {
            let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
            enc.write_all(chunk)
                .map_err(|e| format!("RAM chunk deflate write error: {e}"))?;
            let comp = enc
                .finish()
                .map_err(|e| format!("RAM chunk deflate finish error: {e}"))?;
            fs::write(&chunk_path, &comp)
                .map_err(|e| format!("failed to write {}: {e}", chunk_path.display()))?;
            new_cas_chunks += 1;
            new_cas_bytes += comp.len();
            comp.len() as u32
        };

        cas_entries.push(CasChunkEntry {
            chunk_idx: c as u32,
            hash16,
            comp_bytes,
        });
        if hot_set.contains(&(c as u32)) {
            hot_entries.push(c as u32);
        }
    }

    // Compress inline hot working set chunks together for maximum cross-chunk deflate ratio.
    let mut hot_comp = Vec::new();
    if !hot_entries.is_empty() {
        let mut enc = DeflateEncoder::new(&mut hot_comp, Compression::default());
        for &cidx in &hot_entries {
            enc.write_all(&cidx.to_le_bytes())
                .map_err(|e| format!("hot chunk idx write error: {e}"))?;
            let off = (cidx as usize) << RAM_CHUNK_SHIFT;
            enc.write_all(&ram_slice[off..off + RAM_CHUNK_SIZE])
                .map_err(|e| format!("hot chunk data write error: {e}"))?;
        }
        enc.finish()
            .map_err(|e| format!("hot chunk deflate finish error: {e}"))?;
    }
    let mut hot_hasher = Crc32::new();
    hot_hasher.update(&hot_comp);
    let hot_crc = hot_hasher.finalize();

    let state_uncomp_u32 =
        u32::try_from(state_uncomp_len).map_err(|_| "KWSB state uncompressed length overflow")?;
    let state_comp_u32 =
        u32::try_from(state_comp.len()).map_err(|_| "KWSB state compressed length overflow")?;
    let hot_comp_u32 =
        u32::try_from(hot_comp.len()).map_err(|_| "KWSB hot compressed length overflow")?;

    let mut bundle = Vec::with_capacity(
        KWSB_HEADER_LEN
            + state_comp.len()
            + cas_entries.len() * KWSB_CAS_ENTRY_BYTES
            + hot_comp.len()
            + 4,
    );
    let mut out_hdr = [0u8; KWSB_HEADER_LEN];
    out_hdr[0..4].copy_from_slice(&KWSB_MAGIC);
    out_hdr[4..8].copy_from_slice(&KWSB_VERSION.to_le_bytes());
    out_hdr[8..12].copy_from_slice(&state_version.to_le_bytes());
    out_hdr[12..16].copy_from_slice(&flags.to_le_bytes());
    out_hdr[16..24].copy_from_slice(&hdr.ram_base.to_le_bytes());
    out_hdr[24..32].copy_from_slice(&hdr.ram_size.to_le_bytes());
    out_hdr[32..36].copy_from_slice(&(RAM_CHUNK_SIZE as u32).to_le_bytes());
    out_hdr[36..40].copy_from_slice(&(cas_entries.len() as u32).to_le_bytes());
    out_hdr[40..44].copy_from_slice(&(hot_entries.len() as u32).to_le_bytes());
    out_hdr[44..48].copy_from_slice(&num_vcpus.to_le_bytes());
    out_hdr[48..52].copy_from_slice(&state_uncomp_u32.to_le_bytes());
    out_hdr[52..56].copy_from_slice(&state_comp_u32.to_le_bytes());
    out_hdr[56..60].copy_from_slice(&state_uncomp_crc.to_le_bytes());
    out_hdr[60..64].copy_from_slice(&hot_comp_u32.to_le_bytes());

    bundle.extend_from_slice(&out_hdr);
    bundle.extend_from_slice(&state_comp);
    for e in &cas_entries {
        bundle.extend_from_slice(&e.chunk_idx.to_le_bytes());
        bundle.extend_from_slice(&e.hash16);
        bundle.extend_from_slice(&e.comp_bytes.to_le_bytes());
    }
    bundle.extend_from_slice(&hot_comp);
    bundle.extend_from_slice(&hot_crc.to_le_bytes());

    let boot_path = out_dir.join(format!("boot-{stem}.kwsb"));
    fs::write(&boot_path, &bundle)
        .map_err(|e| format!("failed to write {}: {e}", boot_path.display()))?;

    let nonzero_chunks = cas_entries.len();
    let hot_chunks = hot_entries.len();
    Ok(LazyPackStats {
        ram_bytes: ram_size,
        total_chunks,
        nonzero_chunks,
        hot_chunks,
        cold_chunks: nonzero_chunks.saturating_sub(hot_chunks),
        new_cas_chunks,
        reused_cas_chunks,
        state_comp_bytes: state_comp.len(),
        hot_comp_bytes: hot_comp.len(),
        boot_bundle_bytes: bundle.len(),
        new_cas_bytes,
    })
}

/// Filesystem-backed `RamChunkFetcher` for native CLI verification and tests.
pub struct DirRamChunkFetcher {
    chunks_dir: std::path::PathBuf,
    hash_by_chunk: Vec<Option<[u8; 16]>>,
}

impl DirRamChunkFetcher {
    pub fn new(chunks_dir: std::path::PathBuf, total_chunks: usize, entries: &[CasChunkEntry]) -> Self {
        let mut hash_by_chunk = vec![None; total_chunks];
        for e in entries {
            if (e.chunk_idx as usize) < total_chunks {
                hash_by_chunk[e.chunk_idx as usize] = Some(e.hash16);
            }
        }
        Self {
            chunks_dir,
            hash_by_chunk,
        }
    }
}

impl RamChunkFetcher for DirRamChunkFetcher {
    fn fetch_raw_chunk(&self, chunk_idx: u32, dst: &mut [u8]) -> Result<(), MemError> {
        let Some(Some(hash16)) = self.hash_by_chunk.get(chunk_idx as usize) else {
            dst.fill(0);
            return Ok(());
        };
        let path = self.chunks_dir.join(format!("{}.bin", hash16_to_hex(hash16)));
        let comp = fs::read(&path).map_err(|_| MemError::FaultIo { chunk_idx })?;
        decompress_ram_chunk_into(&comp, dst).map_err(|_| MemError::FaultIo { chunk_idx })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kido_devices::memory::RAM_BASE;

    #[test]
    fn sha256_matches_nist_test_vectors() {
        let empty = sha256(b"");
        let empty_hex: String = empty.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            empty_hex,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let abc = sha256(b"abc");
        let abc_hex: String = abc.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            abc_hex,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn pack_restore_demand_fault_prefetch_and_in_ram_reuse() {
        let mut vm = Machine::new(64 * 1024 * 1024, 0).unwrap();
        // Populate 3 distinct 64 KiB chunks: chunk 0 (hot), chunk 5 (cold shared), chunk 10 (cold unique).
        let c0 = vec![0xA5u8; RAM_CHUNK_SIZE];
        let c5 = vec![0x5Au8; RAM_CHUNK_SIZE];
        let c10 = vec![0x3Cu8; RAM_CHUNK_SIZE];
        vm.bus.ram.write_slice(RAM_BASE, &c0).unwrap();
        vm.bus
            .ram
            .write_slice(RAM_BASE + (5 * RAM_CHUNK_SIZE) as u64, &c5)
            .unwrap();
        vm.bus
            .ram
            .write_slice(RAM_BASE + (10 * RAM_CHUNK_SIZE) as u64, &c10)
            .unwrap();

        let (kwsn, _) = crate::save_snapshot(&vm, SnapshotCompression::Deflate).unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "kido-ram-cas-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);

        let stats = pack_lazy_snapshot_from_kwsn(&kwsn, &[0], &tmp, "1c").unwrap();
        assert_eq!(stats.nonzero_chunks, 3);
        assert_eq!(stats.hot_chunks, 1);
        assert_eq!(stats.cold_chunks, 2);
        assert_eq!(stats.new_cas_chunks, 3);
        assert_eq!(stats.reused_cas_chunks, 0);

        // Packing a second snapshot with chunk 0 & chunk 5 unchanged reuses both CAS files!
        let mut c10_b = vec![0x77u8; RAM_CHUNK_SIZE];
        c10_b[0] = 0x99;
        vm.bus
            .ram
            .write_slice(RAM_BASE + (10 * RAM_CHUNK_SIZE) as u64, &c10_b)
            .unwrap();
        let (kwsn_b, _) = crate::save_snapshot(&vm, SnapshotCompression::Deflate).unwrap();
        let stats_b = pack_lazy_snapshot_from_kwsn(&kwsn_b, &[0], &tmp, "2c").unwrap();
        assert_eq!(stats_b.reused_cas_chunks, 2);
        assert_eq!(stats_b.new_cas_chunks, 1);

        // Restore snapshot A lazily into fresh RAM.
        let boot_a = fs::read(tmp.join("boot-1c.kwsb")).unwrap();
        let hdr_a = inspect_lazy_boot_header(&boot_a).unwrap();
        assert_eq!(hdr_a.hot_chunks, 1);
        assert_eq!(hdr_a.nonzero_chunks, 3);

        let cas_start = KWSB_HEADER_LEN + hdr_a.state_compressed_len as usize;
        let cas_end = cas_start + (hdr_a.nonzero_chunks as usize) * KWSB_CAS_ENTRY_BYTES;
        let entries_a = parse_cas_table(&boot_a[cas_start..cas_end], hdr_a.total_chunks).unwrap();
        let fetcher_a = Arc::new(DirRamChunkFetcher::new(
            tmp.join("ram-chunks"),
            hdr_a.total_chunks as usize,
            &entries_a,
        ));
        let mut reusable = None;
        let (mut vm_a, res_a) = restore_lazy_snapshot_single(
            &boot_a,
            Vec::new(),
            |_| unreachable!(),
            &mut reusable,
            fetcher_a,
        )
        .unwrap();
        assert_eq!(res_a.hot_chunks_loaded, 1);
        assert_eq!(res_a.cold_chunks_missing, 2);
        assert_eq!(vm_a.bus.ram.pager().unwrap().unloaded_chunks(), 2);

        // Hot chunk 0 reads with 0 faults!
        assert_eq!(vm_a.bus.ram.read_u8(RAM_BASE).unwrap(), 0xA5);
        assert_eq!(vm_a.bus.ram.pager().unwrap().fault_count(), 0);

        // Cold chunk 5 faults on demand!
        assert_eq!(
            vm_a.bus
                .ram
                .read_u8(RAM_BASE + (5 * RAM_CHUNK_SIZE) as u64)
                .unwrap(),
            0x5A
        );
        assert_eq!(vm_a.bus.ram.pager().unwrap().fault_count(), 1);
        assert_eq!(vm_a.bus.ram.pager().unwrap().unloaded_chunks(), 1);

        // Mutate chunk 0 (marks dirty!), leave chunk 5 clean and present!
        vm_a.bus.ram.write_u8(RAM_BASE, 0xFF).unwrap();

        // Park vm_a's RAM and restore snapshot B into the SAME GuestRam allocation!
        let old_ptr = vm_a.bus.ram.raw_ptr();
        let mut reusable = Some(vm_a.bus.ram);
        let boot_b = fs::read(tmp.join("boot-2c.kwsb")).unwrap();
        let hdr_b = inspect_lazy_boot_header(&boot_b).unwrap();
        let cas_start_b = KWSB_HEADER_LEN + hdr_b.state_compressed_len as usize;
        let cas_end_b = cas_start_b + (hdr_b.nonzero_chunks as usize) * KWSB_CAS_ENTRY_BYTES;
        let entries_b = parse_cas_table(&boot_b[cas_start_b..cas_end_b], hdr_b.total_chunks).unwrap();
        let fetcher_b = Arc::new(DirRamChunkFetcher::new(
            tmp.join("ram-chunks"),
            hdr_b.total_chunks as usize,
            &entries_b,
        ));
        let (vm_b, res_b) = restore_lazy_snapshot_single(
            &boot_b,
            Vec::new(),
            |_| unreachable!(),
            &mut reusable,
            fetcher_b,
        )
        .unwrap();

        // Exact same GuestRam pointer reused; clean chunk 5 reused in-place; dirty chunk 0 refreshed!
        assert_eq!(vm_b.bus.ram.raw_ptr(), old_ptr);
        assert_eq!(res_b.reused_chunks, 1); // chunk 5 reused in-place!
        assert_eq!(res_b.hot_chunks_loaded, 1); // dirty chunk 0 overwritten with clean 0xA5!
        assert_eq!(res_b.cold_chunks_missing, 1); // only chunk 10 (changed) is missing!
        assert_eq!(vm_b.bus.ram.read_u8(RAM_BASE).unwrap(), 0xA5);
        assert_eq!(
            vm_b.bus
                .ram
                .read_u8(RAM_BASE + (5 * RAM_CHUNK_SIZE) as u64)
                .unwrap(),
            0x5A
        );
        assert_eq!(vm_b.bus.ram.pager().unwrap().fault_count(), 0);
        // Chunk 10 faults on demand and reads new snapshot B byte 0x99!
        assert_eq!(
            vm_b.bus
                .ram
                .read_u8(RAM_BASE + (10 * RAM_CHUNK_SIZE) as u64)
                .unwrap(),
            0x99
        );
        assert_eq!(vm_b.bus.ram.pager().unwrap().fault_count(), 1);

        let _ = fs::remove_dir_all(&tmp);
    }
}
