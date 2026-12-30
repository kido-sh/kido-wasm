//! Sparse 4 KiB page packing and LZ4 block compression/decompression for RAM chunks.

use crate::crc32_util::crc32_bytes;
use crate::simd_scan::is_zero_page_4k;

pub const PAGE_SIZE: usize = 4096;
pub const MIN_CHUNK_PAGES: usize = 16; // 64 KiB
pub const MAX_CHUNK_PAGES: usize = 4096; // 16 MiB

pub const CHUNK_CODEC_ZERO: u8 = 0;
pub const CHUNK_CODEC_RAW: u8 = 1;
pub const CHUNK_CODEC_LZ4: u8 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkEncodeResult {
    pub codec: u8,
    pub present_pages: u16,
    pub bitmap_len: usize,
    pub stored_len: usize,
    pub raw_crc32: u32,
    pub stored_crc32: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedChunkInfo {
    pub bitmap_len: usize,
    pub raw_len: usize,
}

/// Maximum possible stored bytes for a chunk of `chunk_pages` 4 KiB pages.
#[inline]
pub fn max_compressed_chunk_len(chunk_pages: usize) -> usize {
    let bitmap_len = chunk_pages.div_ceil(8);
    let raw_bytes = chunk_pages.saturating_mul(PAGE_SIZE);
    bitmap_len.saturating_add(lz4_flex::block::get_maximum_output_size(raw_bytes))
}

/// Compress already-packed non-zero pages (`pack_len = present_pages * PAGE_SIZE`)
/// with the page bitmap already placed in `out_buf[..bitmap_len]`.
pub fn encode_packed_ram_chunk_into(
    chunk_pages: usize,
    present_pages: usize,
    packed_pages: &[u8],
    out_buf: &mut [u8],
) -> Result<ChunkEncodeResult, &'static str> {
    if chunk_pages == 0 || chunk_pages > MAX_CHUNK_PAGES {
        return Err("chunk page count out of range");
    }
    if present_pages > chunk_pages {
        return Err("present page count exceeds chunk page count");
    }
    if present_pages == 0 {
        return Ok(ChunkEncodeResult {
            codec: CHUNK_CODEC_ZERO,
            present_pages: 0,
            bitmap_len: 0,
            stored_len: 0,
            raw_crc32: 0,
            stored_crc32: 0,
        });
    }
    let bitmap_len = chunk_pages.div_ceil(8);
    let raw_len = present_pages
        .checked_mul(PAGE_SIZE)
        .ok_or("chunk raw length overflow")?;
    if packed_pages.len() != raw_len {
        return Err("packed page slice length mismatch");
    }
    let max_lz4 = lz4_flex::block::get_maximum_output_size(raw_len);
    let min_out = bitmap_len
        .checked_add(max_lz4.max(raw_len))
        .ok_or("chunk output capacity overflow")?;
    if out_buf.len() < min_out {
        return Err("chunk output buffer too small");
    }

    let raw_crc32 = crc32_bytes(packed_pages);
    let comp_res = lz4_flex::block::compress_into(packed_pages, &mut out_buf[bitmap_len..]);
    let (codec, payload_len) = match comp_res {
        Ok(comp_len) if comp_len < raw_len => (CHUNK_CODEC_LZ4, comp_len),
        _ => {
            out_buf[bitmap_len..bitmap_len + raw_len].copy_from_slice(packed_pages);
            (CHUNK_CODEC_RAW, raw_len)
        }
    };
    let stored_len = bitmap_len + payload_len;
    let stored_crc32 = crc32_bytes(&out_buf[..stored_len]);
    Ok(ChunkEncodeResult {
        codec,
        present_pages: present_pages as u16,
        bitmap_len,
        stored_len,
        raw_crc32,
        stored_crc32,
    })
}

/// Scan `raw_chunk` (4 KiB-aligned) with SIMD128 zero-page skipping, pack non-zero pages
/// into `pack_scratch`, and write `[bitmap | lz4_or_raw_pages]` into `out_buf`.
pub fn encode_ram_chunk_into(
    raw_chunk: &[u8],
    out_buf: &mut [u8],
    pack_scratch: &mut [u8],
) -> Result<ChunkEncodeResult, &'static str> {
    if raw_chunk.is_empty() || !raw_chunk.len().is_multiple_of(PAGE_SIZE) {
        return Err("RAM chunk length must be a non-zero multiple of 4 KiB");
    }
    let chunk_pages = raw_chunk.len() / PAGE_SIZE;
    if chunk_pages > MAX_CHUNK_PAGES {
        return Err("RAM chunk exceeds maximum page count");
    }
    let bitmap_len = chunk_pages.div_ceil(8);
    if out_buf.len() < bitmap_len {
        return Err("chunk output buffer smaller than bitmap");
    }
    if pack_scratch.len() < raw_chunk.len() {
        return Err("chunk pack scratch buffer too small");
    }

    out_buf[..bitmap_len].fill(0);
    let mut present_pages = 0usize;
    let (pages, _) = raw_chunk.as_chunks::<PAGE_SIZE>();
    for (p, page) in pages.iter().enumerate() {
        if !is_zero_page_4k(page) {
            out_buf[p / 8] |= 1u8 << (p % 8);
            let dst_off = present_pages * PAGE_SIZE;
            pack_scratch[dst_off..dst_off + PAGE_SIZE].copy_from_slice(page);
            present_pages += 1;
        }
    }

    encode_packed_ram_chunk_into(
        chunk_pages,
        present_pages,
        &pack_scratch[..present_pages * PAGE_SIZE],
        out_buf,
    )
}

/// Validate a stored chunk record (`[bitmap | payload]`), verify `stored_crc32`,
/// decode its packed non-zero 4 KiB pages into `packed_out`, and verify `raw_crc32`.
#[allow(clippy::too_many_arguments)]
pub fn decode_packed_ram_chunk(
    stored: &[u8],
    chunk_pages: usize,
    codec: u8,
    present_pages: u16,
    expected_raw_crc32: u32,
    expected_stored_crc32: u32,
    bitmap_out: &mut [u8],
    packed_out: &mut [u8],
) -> Result<DecodedChunkInfo, &'static str> {
    if chunk_pages == 0 || chunk_pages > MAX_CHUNK_PAGES {
        return Err("chunk page count out of range");
    }
    let present = present_pages as usize;
    if present > chunk_pages {
        return Err("chunk present_pages exceeds chunk_pages");
    }

    if codec == CHUNK_CODEC_ZERO {
        if present != 0
            || !stored.is_empty()
            || expected_raw_crc32 != 0
            || expected_stored_crc32 != 0
        {
            return Err("invalid zero-chunk metadata");
        }
        return Ok(DecodedChunkInfo {
            bitmap_len: 0,
            raw_len: 0,
        });
    }

    if codec != CHUNK_CODEC_RAW && codec != CHUNK_CODEC_LZ4 {
        return Err("unsupported RAM chunk codec id");
    }
    if present == 0 {
        return Err("non-zero chunk codec has zero present pages");
    }

    let bitmap_len = chunk_pages.div_ceil(8);
    if stored.len() < bitmap_len {
        return Err("chunk data truncated before page bitmap");
    }
    if bitmap_out.len() < bitmap_len {
        return Err("bitmap output buffer too small");
    }

    let actual_stored_crc = crc32_bytes(stored);
    if actual_stored_crc != expected_stored_crc32 {
        return Err("RAM chunk stored CRC32 mismatch");
    }

    let bitmap = &stored[..bitmap_len];
    let rem_bits = chunk_pages % 8;
    if rem_bits != 0 {
        let pad_mask = !((1u8 << rem_bits) - 1);
        if (bitmap[bitmap_len - 1] & pad_mask) != 0 {
            return Err("RAM chunk bitmap has non-zero padding bits");
        }
    }
    let popcount: usize = bitmap.iter().map(|b| b.count_ones() as usize).sum();
    if popcount != present {
        return Err("RAM chunk bitmap popcount disagrees with present_pages");
    }

    let raw_len = present
        .checked_mul(PAGE_SIZE)
        .ok_or("RAM chunk raw length overflow")?;
    if packed_out.len() < raw_len {
        return Err("packed page output buffer too small");
    }

    let payload = &stored[bitmap_len..];
    if codec == CHUNK_CODEC_RAW {
        if payload.len() != raw_len {
            return Err("raw RAM chunk payload length mismatch");
        }
        packed_out[..raw_len].copy_from_slice(payload);
    } else {
        if payload.is_empty() {
            return Err("empty LZ4 RAM chunk payload");
        }
        let max_comp = lz4_flex::block::get_maximum_output_size(raw_len);
        if payload.len() > max_comp {
            return Err("LZ4 RAM chunk payload exceeds maximum bound");
        }
        let decoded = lz4_flex::block::decompress_into(payload, &mut packed_out[..raw_len])
            .map_err(|_| "LZ4 RAM chunk decompress failed")?;
        if decoded != raw_len {
            return Err("LZ4 RAM chunk decoded length mismatch");
        }
    }

    let actual_raw_crc = crc32_bytes(&packed_out[..raw_len]);
    if actual_raw_crc != expected_raw_crc32 {
        return Err("RAM chunk uncompressed CRC32 mismatch");
    }

    bitmap_out[..bitmap_len].copy_from_slice(bitmap);
    Ok(DecodedChunkInfo {
        bitmap_len,
        raw_len,
    })
}

/// Decode a stored RAM chunk directly into `dst_chunk` (`chunk_pages * PAGE_SIZE`),
/// skipping zeroing untouched pages when `ram_reused == false`.
#[allow(clippy::too_many_arguments)]
pub fn decode_ram_chunk_into(
    stored: &[u8],
    codec: u8,
    present_pages: u16,
    expected_raw_crc32: u32,
    expected_stored_crc32: u32,
    ram_reused: bool,
    dst_chunk: &mut [u8],
    unpack_scratch: &mut [u8],
) -> Result<(), &'static str> {
    if dst_chunk.is_empty() || !dst_chunk.len().is_multiple_of(PAGE_SIZE) {
        return Err("destination RAM chunk length must be a non-zero multiple of 4 KiB");
    }
    let chunk_pages = dst_chunk.len() / PAGE_SIZE;
    if chunk_pages > MAX_CHUNK_PAGES {
        return Err("destination RAM chunk exceeds maximum page count");
    }

    if codec == CHUNK_CODEC_ZERO {
        if present_pages != 0
            || !stored.is_empty()
            || expected_raw_crc32 != 0
            || expected_stored_crc32 != 0
        {
            return Err("invalid zero-chunk metadata");
        }
        if ram_reused {
            let (pages, _) = dst_chunk.as_chunks_mut::<PAGE_SIZE>();
            for page in pages {
                if !is_zero_page_4k(page) {
                    page.fill(0);
                }
            }
        }
        return Ok(());
    }

    let mut bitmap_buf = [0u8; MAX_CHUNK_PAGES / 8];
    let info = decode_packed_ram_chunk(
        stored,
        chunk_pages,
        codec,
        present_pages,
        expected_raw_crc32,
        expected_stored_crc32,
        &mut bitmap_buf,
        unpack_scratch,
    )?;

    let bitmap = &bitmap_buf[..info.bitmap_len];
    let packed = &unpack_scratch[..info.raw_len];
    let mut src_idx = 0usize;
    let (pages, _) = dst_chunk.as_chunks_mut::<PAGE_SIZE>();

    if !ram_reused {
        for (byte_idx, &bits) in bitmap.iter().enumerate() {
            let mut m = bits;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                let p = byte_idx * 8 + bit;
                let src_off = src_idx * PAGE_SIZE;
                pages[p].copy_from_slice(&packed[src_off..src_off + PAGE_SIZE]);
                src_idx += 1;
                m &= m - 1;
            }
        }
    } else {
        for (p, page) in pages.iter_mut().enumerate() {
            if (bitmap[p / 8] & (1u8 << (p % 8))) != 0 {
                let src_off = src_idx * PAGE_SIZE;
                page.copy_from_slice(&packed[src_off..src_off + PAGE_SIZE]);
                src_idx += 1;
            } else if !is_zero_page_4k(page) {
                page.fill(0);
            }
        }
    }
    Ok(())
}
