#![cfg_attr(target_arch = "wasm64", feature(simd_wasm64))]

pub mod chunk_codec;
pub mod crc32_util;
pub mod simd_scan;
pub mod wasm_ffi;

#[cfg(test)]
mod tests;

pub use chunk_codec::{
    decode_packed_ram_chunk, decode_ram_chunk_into, encode_packed_ram_chunk_into,
    encode_ram_chunk_into, max_compressed_chunk_len, ChunkEncodeResult, DecodedChunkInfo,
    CHUNK_CODEC_LZ4, CHUNK_CODEC_RAW, CHUNK_CODEC_ZERO, MAX_CHUNK_PAGES, MIN_CHUNK_PAGES,
    PAGE_SIZE,
};
pub use crc32_util::{crc32_bytes, crc32_combine};
pub use simd_scan::{has_wasm_simd128, is_zero_page_4k, is_zero_slice, scan_pages_bitmap};
