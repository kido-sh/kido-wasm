use std::collections::HashMap;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use flate2::Compression;
use kido_devices::virtio::blk::{BlockBackend, BlockError, COW_BLOCK_SIZE, SECTOR_SIZE};

pub const DEFAULT_CHUNK_SIZE: usize = 256 * 1024;
pub const MIN_CHUNK_SIZE: usize = 4096;
pub const MAX_CHUNK_SIZE: usize = 4 * 1024 * 1024;
pub const MAX_TOTAL_CHUNKS: u32 = 16_777_216; // up to 4 TiB at 256 KiB chunks (max 2 MiB bitmap)

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ChunkCompression {
    Raw = 0,
    Lz4 = 1,
    Deflate = 2,
}

impl ChunkCompression {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Raw),
            1 => Ok(Self::Lz4),
            2 => Ok(Self::Deflate),
            _ => Err(format!("invalid chunk compression id {v}")),
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s {
            "raw" | "none" => Ok(Self::Raw),
            "lz4" => Ok(Self::Lz4),
            "deflate" => Ok(Self::Deflate),
            other => Err(format!("unsupported chunk compression '{other}'")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Lz4 => "lz4",
            Self::Deflate => "deflate",
        }
    }
}

pub fn compress_chunk(data: &[u8], compression: ChunkCompression) -> Result<Vec<u8>, String> {
    match compression {
        ChunkCompression::Raw => Ok(data.to_vec()),
        ChunkCompression::Lz4 => Ok(lz4_flex::block::compress(data)),
        ChunkCompression::Deflate => {
            let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
            enc.write_all(data)
                .map_err(|e| format!("chunk deflate write error: {e}"))?;
            enc.finish()
                .map_err(|e| format!("chunk deflate finish error: {e}"))
        }
    }
}

pub fn decompress_chunk(
    compressed: &[u8],
    expected_len: usize,
    compression: ChunkCompression,
) -> Result<Vec<u8>, String> {
    if expected_len == 0 || expected_len > MAX_CHUNK_SIZE {
        return Err(format!(
            "invalid expected chunk length {expected_len} (max {MAX_CHUNK_SIZE})"
        ));
    }
    match compression {
        ChunkCompression::Raw => {
            if compressed.len() != expected_len {
                return Err(format!(
                    "raw chunk size mismatch: got {}, expected {expected_len}",
                    compressed.len()
                ));
            }
            Ok(compressed.to_vec())
        }
        ChunkCompression::Lz4 => {
            let out = lz4_flex::block::decompress(compressed, expected_len)
                .map_err(|e| format!("lz4 chunk decompress error: {e}"))?;
            if out.len() != expected_len {
                return Err(format!(
                    "lz4 chunk size mismatch: got {}, expected {expected_len}",
                    out.len()
                ));
            }
            Ok(out)
        }
        ChunkCompression::Deflate => {
            let mut dec = DeflateDecoder::new(compressed);
            let mut out = Vec::with_capacity(expected_len);
            let mut limited = (&mut dec).take((expected_len as u64).saturating_add(1));
            limited
                .read_to_end(&mut out)
                .map_err(|e| format!("deflate chunk decompress error: {e}"))?;
            if out.len() != expected_len {
                return Err(format!(
                    "deflate chunk size mismatch: got {}, expected {expected_len}",
                    out.len()
                ));
            }
            Ok(out)
        }
    }
}

/// Pluggable synchronous chunk fetcher (implemented via HTTP/OPFS in Web Worker or filesystem natively).
pub trait ChunkFetcher {
    /// Fetch compressed bytes for `chunk_idx` into `dst`, returning the number of bytes written.
    fn fetch_chunk(&mut self, chunk_idx: u32, dst: &mut [u8]) -> Result<usize, BlockError>;
}

/// Thread/Wasm-safe live counters exposed to telemetry callers without downcasting the backend.
#[derive(Debug, Default)]
pub struct ChunkedDiskCounters {
    pub fetched_chunks: AtomicU64,
    pub fetched_bytes: AtomicU64,
    pub cache_hits: AtomicU64,
    pub zero_reads: AtomicU64,
    pub dirty_blocks: AtomicU64,
}

impl ChunkedDiskCounters {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }
}

/// On-demand sparse chunked `BlockBackend` with 4 KiB copy-on-write dirty overlay.
pub struct ChunkedDisk<F: ChunkFetcher> {
    fetcher: F,
    total_bytes: u64,
    chunk_size: usize,
    total_chunks: u32,
    compression: ChunkCompression,
    present_bitmap: Vec<u8>,
    chunk_cache: HashMap<u32, Box<[u8]>>,
    dirty: HashMap<u64, [u8; COW_BLOCK_SIZE]>,
    scratch: Vec<u8>,
    counters: Arc<ChunkedDiskCounters>,
}

/// Validate `ChunkedDisk` geometry parameters without allocating any buffers.
pub fn validate_chunked_disk_params(
    total_bytes: u64,
    chunk_size: usize,
    bitmap_len: usize,
) -> Result<u32, String> {
    if total_bytes < SECTOR_SIZE {
        return Err(format!("chunked disk too small: {total_bytes} bytes"));
    }
    if !(MIN_CHUNK_SIZE..=MAX_CHUNK_SIZE).contains(&chunk_size) || !chunk_size.is_power_of_two() {
        return Err(format!(
            "invalid chunk_size {chunk_size} (must be power of two in {MIN_CHUNK_SIZE}..={MAX_CHUNK_SIZE})"
        ));
    }
    let total_chunks_u64 = total_bytes.div_ceil(chunk_size as u64);
    let total_chunks = u32::try_from(total_chunks_u64)
        .map_err(|_| format!("disk chunk count {total_chunks_u64} exceeds u32::MAX"))?;
    if total_chunks > MAX_TOTAL_CHUNKS {
        return Err(format!(
            "disk chunk count {total_chunks} exceeds maximum {MAX_TOTAL_CHUNKS}"
        ));
    }
    let needed_bitmap = (total_chunks as usize).div_ceil(8);
    if bitmap_len < needed_bitmap || bitmap_len > (MAX_TOTAL_CHUNKS as usize).div_ceil(8) {
        return Err(format!(
            "present_bitmap length {bitmap_len} out of bounds (need >= {needed_bitmap})"
        ));
    }
    Ok(total_chunks)
}

impl<F: ChunkFetcher> ChunkedDisk<F> {
    pub fn new(
        fetcher: F,
        total_bytes: u64,
        chunk_size: usize,
        compression: ChunkCompression,
        present_bitmap: Vec<u8>,
        counters: Arc<ChunkedDiskCounters>,
    ) -> Result<Self, String> {
        let total_chunks =
            validate_chunked_disk_params(total_bytes, chunk_size, present_bitmap.len())?;
        // Compressed worst-case buffer: raw chunk + generous overhead for deflate/lz4 expansion.
        let scratch_cap = chunk_size + 65_536;
        Ok(Self {
            fetcher,
            total_bytes,
            chunk_size,
            total_chunks,
            compression,
            present_bitmap,
            chunk_cache: HashMap::new(),
            dirty: HashMap::new(),
            scratch: vec![0u8; scratch_cap],
            counters,
        })
    }

    #[inline]
    fn is_chunk_present(&self, chunk_idx: u32) -> bool {
        let idx = chunk_idx as usize;
        if chunk_idx >= self.total_chunks {
            return false;
        }
        (self.present_bitmap[idx / 8] & (1u8 << (idx % 8))) != 0
    }

    #[inline]
    fn expected_chunk_len(&self, chunk_idx: u32) -> usize {
        let start = (chunk_idx as u64) * (self.chunk_size as u64);
        let remain = self.total_bytes.saturating_sub(start);
        remain.min(self.chunk_size as u64) as usize
    }

    fn ensure_chunk_cached(&mut self, chunk_idx: u32) -> Result<&[u8], BlockError> {
        if self.chunk_cache.contains_key(&chunk_idx) {
            self.counters.cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(&self.chunk_cache[&chunk_idx]);
        }
        let expected_len = self.expected_chunk_len(chunk_idx);
        let fetched_len = self.fetcher.fetch_chunk(chunk_idx, &mut self.scratch)?;
        if fetched_len > self.scratch.len() {
            return Err(BlockError::Io);
        }
        let decompressed =
            decompress_chunk(&self.scratch[..fetched_len], expected_len, self.compression)
                .map_err(|_| BlockError::Io)?;
        self.counters.fetched_chunks.fetch_add(1, Ordering::Relaxed);
        self.counters
            .fetched_bytes
            .fetch_add(fetched_len as u64, Ordering::Relaxed);
        self.chunk_cache
            .insert(chunk_idx, decompressed.into_boxed_slice());
        Ok(&self.chunk_cache[&chunk_idx])
    }

    fn read_base_into(&mut self, mut offset: u64, mut dst: &mut [u8]) -> Result<(), BlockError> {
        while !dst.is_empty() {
            let chunk_idx = (offset / (self.chunk_size as u64)) as u32;
            let in_chunk = (offset % (self.chunk_size as u64)) as usize;
            let take = dst.len().min(self.chunk_size - in_chunk);
            if !self.is_chunk_present(chunk_idx) {
                dst[..take].fill(0);
                self.counters.zero_reads.fetch_add(1, Ordering::Relaxed);
            } else {
                let chunk = self.ensure_chunk_cached(chunk_idx)?;
                if in_chunk + take > chunk.len() {
                    return Err(BlockError::OutOfBounds);
                }
                dst[..take].copy_from_slice(&chunk[in_chunk..in_chunk + take]);
            }
            offset += take as u64;
            dst = &mut dst[take..];
        }
        Ok(())
    }
}

impl<F: ChunkFetcher> BlockBackend for ChunkedDisk<F> {
    fn len_bytes(&self) -> u64 {
        self.total_bytes
    }

    fn read_at(&mut self, mut offset: u64, mut dst: &mut [u8]) -> Result<(), BlockError> {
        if offset
            .checked_add(dst.len() as u64)
            .is_none_or(|end| end > self.total_bytes)
        {
            return Err(BlockError::OutOfBounds);
        }
        while !dst.is_empty() {
            let blk = offset / (COW_BLOCK_SIZE as u64);
            let in_blk = (offset % (COW_BLOCK_SIZE as u64)) as usize;
            let take = dst.len().min(COW_BLOCK_SIZE - in_blk);
            if let Some(page) = self.dirty.get(&blk) {
                dst[..take].copy_from_slice(&page[in_blk..in_blk + take]);
            } else {
                self.read_base_into(offset, &mut dst[..take])?;
            }
            offset += take as u64;
            dst = &mut dst[take..];
        }
        Ok(())
    }

    fn write_at(&mut self, mut offset: u64, mut src: &[u8]) -> Result<(), BlockError> {
        if offset
            .checked_add(src.len() as u64)
            .is_none_or(|end| end > self.total_bytes)
        {
            return Err(BlockError::OutOfBounds);
        }
        while !src.is_empty() {
            let blk = offset / (COW_BLOCK_SIZE as u64);
            let in_blk = (offset % (COW_BLOCK_SIZE as u64)) as usize;
            let take = src.len().min(COW_BLOCK_SIZE - in_blk);
            if !self.dirty.contains_key(&blk) {
                let mut page = [0u8; COW_BLOCK_SIZE];
                let blk_off = blk * (COW_BLOCK_SIZE as u64);
                let valid = (self.total_bytes - blk_off).min(COW_BLOCK_SIZE as u64) as usize;
                // Skip reading the base chunk if the write overwrites the entire valid block.
                if !(in_blk == 0 && take == valid) {
                    self.read_base_into(blk_off, &mut page[..valid])?;
                }
                self.dirty.insert(blk, page);
                self.counters
                    .dirty_blocks
                    .store(self.dirty.len() as u64, Ordering::Relaxed);
            }
            let page = self.dirty.get_mut(&blk).unwrap();
            page[in_blk..in_blk + take].copy_from_slice(&src[..take]);
            offset += take as u64;
            src = &src[take..];
        }
        Ok(())
    }

    fn snapshot_dirty_blocks(&self) -> Vec<(u64, [u8; COW_BLOCK_SIZE])> {
        let mut out: Vec<(u64, [u8; COW_BLOCK_SIZE])> =
            self.dirty.iter().map(|(&k, &v)| (k, v)).collect();
        out.sort_unstable_by_key(|&(k, _)| k);
        out
    }

    fn restore_dirty_blocks(
        &mut self,
        blocks: &[(u64, [u8; COW_BLOCK_SIZE])],
    ) -> Result<(), BlockError> {
        let max_blk = self.total_bytes.div_ceil(COW_BLOCK_SIZE as u64);
        for &(blk_idx, page) in blocks {
            if blk_idx >= max_blk {
                return Err(BlockError::OutOfBounds);
            }
            self.dirty.insert(blk_idx, page);
        }
        self.counters
            .dirty_blocks
            .store(self.dirty.len() as u64, Ordering::Relaxed);
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub mod native {
    use std::fs::{self, File};
    use std::io::Read;
    use std::path::{Path, PathBuf};

    use super::*;

    #[derive(Debug, Clone)]
    pub struct DiskPackReport {
        pub total_bytes: u64,
        pub total_sectors: u64,
        pub chunk_size: usize,
        pub total_chunks: u32,
        pub present_chunks: usize,
        pub packed_bytes: u64,
        pub compression: ChunkCompression,
    }

    fn is_all_zero(buf: &[u8]) -> bool {
        let mut chunks = buf.chunks_exact(8);
        for c in &mut chunks {
            if u64::from_ne_bytes(c.try_into().unwrap()) != 0 {
                return false;
            }
        }
        chunks.remainder().iter().all(|&b| b == 0)
    }

    /// Pack a sparse raw disk image (read-only) into `out_dir/disk.manifest.json` +
    /// `out_dir/chunks/<idx>.bin` containing only non-zero compressed chunks.
    pub fn pack_disk_file(
        disk_path: &Path,
        out_dir: &Path,
        chunk_size: usize,
        compression: ChunkCompression,
    ) -> Result<DiskPackReport, String> {
        if !(MIN_CHUNK_SIZE..=MAX_CHUNK_SIZE).contains(&chunk_size)
            || !chunk_size.is_power_of_two()
        {
            return Err(format!(
                "invalid chunk_size {chunk_size} (must be power of two in {MIN_CHUNK_SIZE}..={MAX_CHUNK_SIZE})"
            ));
        }

        let mut file = File::open(disk_path)
            .map_err(|e| format!("open disk '{}': {e}", disk_path.display()))?;
        let total_bytes = file
            .metadata()
            .map_err(|e| format!("stat disk '{}': {e}", disk_path.display()))?
            .len();
        if total_bytes < SECTOR_SIZE {
            return Err(format!(
                "disk '{}' too small ({total_bytes} bytes)",
                disk_path.display()
            ));
        }

        let total_chunks_u64 = total_bytes.div_ceil(chunk_size as u64);
        let total_chunks = u32::try_from(total_chunks_u64)
            .map_err(|_| format!("disk chunk count {total_chunks_u64} exceeds u32::MAX"))?;

        let chunks_dir = out_dir.join("chunks");
        fs::create_dir_all(&chunks_dir)
            .map_err(|e| format!("create '{}': {e}", chunks_dir.display()))?;

        let mut buf = vec![0u8; chunk_size];
        let mut present: Vec<u32> = Vec::new();
        let mut packed_bytes: u64 = 0;

        for idx in 0..total_chunks {
            let start = (idx as u64) * (chunk_size as u64);
            let want = (total_bytes - start).min(chunk_size as u64) as usize;
            let slice = &mut buf[..want];
            file.read_exact(slice)
                .map_err(|e| format!("read chunk {idx} from '{}': {e}", disk_path.display()))?;
            if is_all_zero(slice) {
                continue;
            }
            let compressed = compress_chunk(slice, compression)?;
            let chunk_path = chunks_dir.join(format!("{idx}.bin"));
            fs::write(&chunk_path, &compressed)
                .map_err(|e| format!("write '{}': {e}", chunk_path.display()))?;
            packed_bytes += compressed.len() as u64;
            present.push(idx);
        }

        let total_sectors = total_bytes / SECTOR_SIZE;
        let mut json = String::with_capacity(present.len() * 6 + 256);
        json.push_str("{\n");
        json.push_str("  \"version\": 1,\n");
        json.push_str(&format!("  \"totalBytes\": {total_bytes},\n"));
        json.push_str(&format!("  \"sectorSize\": {SECTOR_SIZE},\n"));
        json.push_str(&format!("  \"totalSectors\": {total_sectors},\n"));
        json.push_str(&format!("  \"chunkSize\": {chunk_size},\n"));
        json.push_str(&format!("  \"totalChunks\": {total_chunks},\n"));
        json.push_str(&format!(
            "  \"compression\": \"{}\",\n",
            compression.as_str()
        ));
        json.push_str("  \"chunkPathTemplate\": \"chunks/{idx}.bin\",\n");
        json.push_str(&format!("  \"presentCount\": {},\n", present.len()));
        json.push_str(&format!("  \"packedBytes\": {packed_bytes},\n"));
        json.push_str("  \"presentChunks\": [");
        for (i, idx) in present.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            json.push_str(&idx.to_string());
        }
        json.push_str("]\n}\n");

        let manifest_path = out_dir.join("disk.manifest.json");
        fs::write(&manifest_path, json)
            .map_err(|e| format!("write '{}': {e}", manifest_path.display()))?;

        Ok(DiskPackReport {
            total_bytes,
            total_sectors,
            chunk_size,
            total_chunks,
            present_chunks: present.len(),
            packed_bytes,
            compression,
        })
    }

    /// Native filesystem fetcher reading packed `chunks/<idx>.bin` files for testing/CLI restore.
    pub struct PackedDiskDirFetcher {
        chunks_dir: PathBuf,
    }

    impl PackedDiskDirFetcher {
        pub fn new(pack_dir: &Path) -> Self {
            Self {
                chunks_dir: pack_dir.join("chunks"),
            }
        }
    }

    impl ChunkFetcher for PackedDiskDirFetcher {
        fn fetch_chunk(&mut self, chunk_idx: u32, dst: &mut [u8]) -> Result<usize, BlockError> {
            let path = self.chunks_dir.join(format!("{chunk_idx}.bin"));
            let file = File::open(&path).map_err(|_| BlockError::Io)?;
            let max_read = (dst.len() as u64).saturating_add(1);
            let mut buf = Vec::with_capacity(dst.len().min(262_144));
            file.take(max_read)
                .read_to_end(&mut buf)
                .map_err(|_| BlockError::Io)?;
            if buf.len() > dst.len() {
                return Err(BlockError::Io);
            }
            dst[..buf.len()].copy_from_slice(&buf);
            Ok(buf.len())
        }
    }

    /// Parse a `disk.manifest.json` produced by `pack_disk_file` and build a `ChunkedDisk`.
    pub fn open_packed_disk_dir(
        pack_dir: &Path,
    ) -> Result<(ChunkedDisk<PackedDiskDirFetcher>, Arc<ChunkedDiskCounters>), String> {
        let manifest_path = pack_dir.join("disk.manifest.json");
        let text = fs::read_to_string(&manifest_path)
            .map_err(|e| format!("read '{}': {e}", manifest_path.display()))?;

        let extract_u64 = |key: &str| -> Result<u64, String> {
            let needle = format!("\"{key}\":");
            let pos = text
                .find(&needle)
                .ok_or_else(|| format!("missing '{key}' in disk.manifest.json"))?;
            let rest = text[pos + needle.len()..].trim_start();
            let end = rest
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(rest.len());
            rest[..end]
                .parse::<u64>()
                .map_err(|_| format!("invalid integer for '{key}'"))
        };
        let extract_str = |key: &str| -> Result<String, String> {
            let needle = format!("\"{key}\":");
            let pos = text
                .find(&needle)
                .ok_or_else(|| format!("missing '{key}' in disk.manifest.json"))?;
            let rest = text[pos + needle.len()..].trim_start();
            let rest = rest
                .strip_prefix('"')
                .ok_or_else(|| format!("expected string for '{key}'"))?;
            let end = rest
                .find('"')
                .ok_or_else(|| format!("unterminated string for '{key}'"))?;
            Ok(rest[..end].to_string())
        };

        let total_bytes = extract_u64("totalBytes")?;
        let chunk_size_u64 = extract_u64("chunkSize")?;
        let chunk_size = usize::try_from(chunk_size_u64)
            .map_err(|_| format!("chunkSize {chunk_size_u64} overflows usize"))?;
        if !(MIN_CHUNK_SIZE..=MAX_CHUNK_SIZE).contains(&chunk_size)
            || !chunk_size.is_power_of_two()
        {
            return Err(format!("invalid chunkSize {chunk_size} in manifest"));
        }
        if total_bytes < SECTOR_SIZE {
            return Err(format!("invalid totalBytes {total_bytes} in manifest"));
        }
        let expected_chunks = total_bytes.div_ceil(chunk_size as u64);
        let declared_chunks = extract_u64("totalChunks")?;
        if declared_chunks != expected_chunks {
            return Err(format!(
                "manifest totalChunks {declared_chunks} disagrees with totalBytes/chunkSize ({expected_chunks})"
            ));
        }
        if declared_chunks > MAX_TOTAL_CHUNKS as u64 {
            return Err(format!(
                "manifest totalChunks {declared_chunks} exceeds maximum {MAX_TOTAL_CHUNKS}"
            ));
        }
        let total_chunks = declared_chunks as usize;
        let comp_str = extract_str("compression")?;
        let compression = ChunkCompression::from_str_name(&comp_str)?;

        let arr_key = "\"presentChunks\":";
        let arr_pos = text
            .find(arr_key)
            .ok_or_else(|| "missing 'presentChunks' in disk.manifest.json".to_string())?;
        let rest = text[arr_pos + arr_key.len()..].trim_start();
        let rest = rest
            .strip_prefix('[')
            .ok_or_else(|| "expected '[' for presentChunks".to_string())?;
        let arr_end = rest
            .find(']')
            .ok_or_else(|| "unterminated presentChunks array".to_string())?;
        let inner = rest[..arr_end].trim();

        let mut bitmap = vec![0u8; total_chunks.div_ceil(8)];
        if !inner.is_empty() {
            for tok in inner.split(',') {
                let idx = tok
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("invalid chunk index '{tok}'"))?;
                if idx >= total_chunks {
                    return Err(format!("chunk index {idx} >= totalChunks {total_chunks}"));
                }
                bitmap[idx / 8] |= 1u8 << (idx % 8);
            }
        }

        let counters = ChunkedDiskCounters::new();
        let disk = ChunkedDisk::new(
            PackedDiskDirFetcher::new(pack_dir),
            total_bytes,
            chunk_size,
            compression,
            bitmap,
            Arc::clone(&counters),
        )?;
        Ok((disk, counters))
    }
}
