//! C ABI exports for the standalone Wasm-SIMD128 LZ4 snapshot codec worker module.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::slice;

use crate::chunk_codec::{
    decode_packed_ram_chunk, encode_packed_ram_chunk_into, max_compressed_chunk_len,
    MAX_CHUNK_PAGES, PAGE_SIZE,
};
use crate::simd_scan::{has_wasm_simd128, is_zero_page_4k};

const MAX_CODEC_SLICE: usize = 64 * 1024 * 1024;

unsafe fn checked_slice<'a>(ptr: *const u8, len: usize) -> Result<&'a [u8], i32> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() || len > MAX_CODEC_SLICE || (ptr as usize).checked_add(len).is_none() {
        return Err(-1);
    }
    Ok(unsafe { slice::from_raw_parts(ptr, len) })
}

unsafe fn checked_slice_mut<'a>(ptr: *mut u8, len: usize) -> Result<&'a mut [u8], i32> {
    if len == 0 {
        return Ok(&mut []);
    }
    if ptr.is_null() || len > MAX_CODEC_SLICE || (ptr as usize).checked_add(len).is_none() {
        return Err(-1);
    }
    Ok(unsafe { slice::from_raw_parts_mut(ptr, len) })
}

/// Returns `1` if compiled with Wasm SIMD128 (`+simd128`), `0` otherwise.
#[cfg_attr(feature = "wasm-exports", no_mangle)]
pub extern "C" fn codec_has_simd128() -> u32 {
    u32::from(has_wasm_simd128())
}

/// Allocate `size` zero-initialized bytes aligned to 16 bytes for SIMD128 codec buffers.
#[cfg_attr(feature = "wasm-exports", no_mangle)]
pub extern "C" fn codec_alloc(size: usize) -> *mut u8 {
    let alloc_size = size.max(1);
    if alloc_size > MAX_CODEC_SLICE {
        return std::ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(alloc_size, 16) else {
        return std::ptr::null_mut();
    };
    unsafe { alloc_zeroed(layout) }
}

/// Free a buffer previously allocated by `codec_alloc`.
///
/// # Safety
/// `ptr` must have been returned by `codec_alloc(size)` and not yet freed.
#[cfg_attr(feature = "wasm-exports", no_mangle)]
pub unsafe extern "C" fn codec_dealloc(ptr: *mut u8, size: usize) {
    if ptr.is_null() {
        return;
    }
    let alloc_size = size.max(1);
    if alloc_size > MAX_CODEC_SLICE {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(alloc_size, 16) {
        unsafe { dealloc(ptr, layout) };
    }
}

/// Return maximum stored chunk output bytes for `chunk_pages` 4 KiB pages.
#[cfg_attr(feature = "wasm-exports", no_mangle)]
pub extern "C" fn codec_max_chunk_out_len(chunk_pages: u32) -> usize {
    let pages = (chunk_pages as usize).min(MAX_CHUNK_PAGES);
    max_compressed_chunk_len(pages)
}

/// Scan a 4 KiB-aligned L1 strip of pages, set bits in `bitmap_ptr` starting at `base_page_idx`,
/// and append non-zero 4 KiB pages into `pack_ptr` starting at `pack_page_offset`.
/// Returns the updated `present_pages` count (`>= 0`) or `-1` on error.
///
/// # Safety
/// All pointers must be valid for their declared capacities.
#[cfg_attr(feature = "wasm-exports", no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn codec_scan_strip_pack(
    strip_ptr: *const u8,
    strip_len: usize,
    base_page_idx: u32,
    chunk_pages: u32,
    bitmap_ptr: *mut u8,
    bitmap_cap: usize,
    pack_ptr: *mut u8,
    pack_cap: usize,
    present_so_far: u32,
) -> i32 {
    if strip_len == 0 || !strip_len.is_multiple_of(PAGE_SIZE) {
        return -1;
    }
    let strip_pages = strip_len / PAGE_SIZE;
    let total_pages = chunk_pages as usize;
    let base_page = base_page_idx as usize;
    let mut present = present_so_far as usize;
    if total_pages == 0
        || total_pages > MAX_CHUNK_PAGES
        || base_page.checked_add(strip_pages).is_none_or(|e| e > total_pages)
    {
        return -1;
    }
    let Ok(strip) = (unsafe { checked_slice(strip_ptr, strip_len) }) else {
        return -1;
    };
    let Ok(bitmap) = (unsafe { checked_slice_mut(bitmap_ptr, bitmap_cap) }) else {
        return -1;
    };
    let Ok(pack) = (unsafe { checked_slice_mut(pack_ptr, pack_cap) }) else {
        return -1;
    };
    let bitmap_len = total_pages.div_ceil(8);
    if bitmap.len() < bitmap_len {
        return -1;
    }

    let (pages, _) = strip.as_chunks::<PAGE_SIZE>();
    for (i, page) in pages.iter().enumerate() {
        if !is_zero_page_4k(page) {
            let p = base_page + i;
            bitmap[p / 8] |= 1u8 << (p % 8);
            let Some(dst_off) = present.checked_mul(PAGE_SIZE) else {
                return -1;
            };
            if dst_off.checked_add(PAGE_SIZE).is_none_or(|e| e > pack.len()) {
                return -1;
            }
            pack[dst_off..dst_off + PAGE_SIZE].copy_from_slice(page);
            present += 1;
        }
    }
    i32::try_from(present).unwrap_or(-1)
}

/// Finalize a chunk whose bitmap is already at `out_ptr[..bitmap_len]` and whose
/// `present_pages` non-zero pages are packed in `pack_ptr[..present_pages * 4096]`.
/// Writes `[codec, present_pages, bitmap_len, stored_len, raw_crc32, stored_crc32]` into `meta_out_ptr`.
///
/// # Safety
/// All pointers must be valid for their declared capacities; `meta_out_ptr` must hold 6 `u32`s.
#[cfg_attr(feature = "wasm-exports", no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn codec_finalize_packed_chunk(
    chunk_pages: u32,
    present_pages: u32,
    pack_ptr: *const u8,
    pack_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
    meta_out_ptr: *mut u32,
) -> i32 {
    if meta_out_ptr.is_null() {
        return -1;
    }
    let Ok(packed) = (unsafe { checked_slice(pack_ptr, pack_len) }) else {
        return -1;
    };
    let Ok(out) = (unsafe { checked_slice_mut(out_ptr, out_cap) }) else {
        return -1;
    };
    match encode_packed_ram_chunk_into(chunk_pages as usize, present_pages as usize, packed, out) {
        Ok(res) => {
            unsafe {
                *meta_out_ptr.add(0) = res.codec as u32;
                *meta_out_ptr.add(1) = res.present_pages as u32;
                *meta_out_ptr.add(2) = res.bitmap_len as u32;
                *meta_out_ptr.add(3) = res.stored_len as u32;
                *meta_out_ptr.add(4) = res.raw_crc32;
                *meta_out_ptr.add(5) = res.stored_crc32;
            }
            0
        }
        Err(_) => -2,
    }
}

/// Validate and decode a stored RAM chunk into `(bitmap_out_ptr, packed_out_ptr)`.
/// Returns `0` on success or negative error code on validation/CRC/LZ4 failure.
///
/// # Safety
/// All pointers must be valid for their declared capacities.
#[cfg_attr(feature = "wasm-exports", no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn codec_decompress_packed_chunk(
    stored_ptr: *const u8,
    stored_len: usize,
    chunk_pages: u32,
    codec: u32,
    present_pages: u32,
    expected_raw_crc32: u32,
    expected_stored_crc32: u32,
    bitmap_out_ptr: *mut u8,
    bitmap_out_cap: usize,
    packed_out_ptr: *mut u8,
    packed_out_cap: usize,
) -> i32 {
    let Ok(codec_u8) = u8::try_from(codec) else {
        return -1;
    };
    let Ok(present_u16) = u16::try_from(present_pages) else {
        return -1;
    };
    let Ok(stored) = (unsafe { checked_slice(stored_ptr, stored_len) }) else {
        return -1;
    };
    let Ok(bitmap_out) = (unsafe { checked_slice_mut(bitmap_out_ptr, bitmap_out_cap) }) else {
        return -1;
    };
    let Ok(packed_out) = (unsafe { checked_slice_mut(packed_out_ptr, packed_out_cap) }) else {
        return -1;
    };
    match decode_packed_ram_chunk(
        stored,
        chunk_pages as usize,
        codec_u8,
        present_u16,
        expected_raw_crc32,
        expected_stored_crc32,
        bitmap_out,
        packed_out,
    ) {
        Ok(_) => 0,
        Err(_) => -2,
    }
}
