//! Wasm-SIMD128 (`v128`) and scalar 64-bit zero-page memory scanners.

use crate::PAGE_SIZE;

/// Returns `true` when compiled with WebAssembly SIMD128 (`+simd128`) enabled.
#[inline]
pub const fn has_wasm_simd128() -> bool {
    #[cfg(all(
        any(target_arch = "wasm32", target_arch = "wasm64"),
        target_feature = "simd128"
    ))]
    {
        true
    }
    #[cfg(not(all(
        any(target_arch = "wasm32", target_arch = "wasm64"),
        target_feature = "simd128"
    )))]
    {
        false
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn is_zero_simd(slice: &[u8]) -> bool {
    use core::arch::wasm32::{v128_any_true, v128_load, v128_or};
    let len = slice.len();
    let ptr = slice.as_ptr();
    let mut off = 0usize;
    while off + 64 <= len {
        // SAFETY: `off + 64 <= len`; Wasm `v128.load` supports arbitrary byte alignment.
        let non_zero = unsafe {
            let v0 = v128_load(ptr.add(off).cast());
            let v1 = v128_load(ptr.add(off + 16).cast());
            let v2 = v128_load(ptr.add(off + 32).cast());
            let v3 = v128_load(ptr.add(off + 48).cast());
            v128_any_true(v128_or(v128_or(v0, v1), v128_or(v2, v3)))
        };
        if non_zero {
            return false;
        }
        off += 64;
    }
    while off + 16 <= len {
        // SAFETY: `off + 16 <= len`; Wasm `v128.load` supports arbitrary byte alignment.
        let non_zero = unsafe { v128_any_true(v128_load(ptr.add(off).cast())) };
        if non_zero {
            return false;
        }
        off += 16;
    }
    let mut tail = 0u8;
    while off < len {
        tail |= slice[off];
        off += 1;
    }
    tail == 0
}

#[cfg(all(target_arch = "wasm64", target_feature = "simd128"))]
#[inline]
fn is_zero_simd(slice: &[u8]) -> bool {
    use core::arch::wasm64::{v128_any_true, v128_load, v128_or};
    let len = slice.len();
    let ptr = slice.as_ptr();
    let mut off = 0usize;
    while off + 64 <= len {
        // SAFETY: `off + 64 <= len`; Wasm `v128.load` supports arbitrary byte alignment.
        let non_zero = unsafe {
            let v0 = v128_load(ptr.add(off).cast());
            let v1 = v128_load(ptr.add(off + 16).cast());
            let v2 = v128_load(ptr.add(off + 32).cast());
            let v3 = v128_load(ptr.add(off + 48).cast());
            v128_any_true(v128_or(v128_or(v0, v1), v128_or(v2, v3)))
        };
        if non_zero {
            return false;
        }
        off += 64;
    }
    while off + 16 <= len {
        // SAFETY: `off + 16 <= len`; Wasm `v128.load` supports arbitrary byte alignment.
        let non_zero = unsafe { v128_any_true(v128_load(ptr.add(off).cast())) };
        if non_zero {
            return false;
        }
        off += 16;
    }
    let mut tail = 0u8;
    while off < len {
        tail |= slice[off];
        off += 1;
    }
    tail == 0
}

#[cfg(not(all(
    any(target_arch = "wasm32", target_arch = "wasm64"),
    target_feature = "simd128"
)))]
#[inline]
fn is_zero_simd(slice: &[u8]) -> bool {
    let (chunks, rem) = slice.as_chunks::<32>();
    for c in chunks {
        let a = u64::from_ne_bytes(c[0..8].try_into().unwrap());
        let b = u64::from_ne_bytes(c[8..16].try_into().unwrap());
        let d = u64::from_ne_bytes(c[16..24].try_into().unwrap());
        let e = u64::from_ne_bytes(c[24..32].try_into().unwrap());
        if (a | b | d | e) != 0 {
            return false;
        }
    }
    let (wchunks, tail) = rem.as_chunks::<8>();
    for w in wchunks {
        if u64::from_ne_bytes(*w) != 0 {
            return false;
        }
    }
    let mut acc = 0u8;
    for &b in tail {
        acc |= b;
    }
    acc == 0
}

/// Returns `true` if every byte in `slice` is zero.
/// Works for any length and alignment (4 KiB, 64 KiB, 256 KiB, or unaligned tails).
#[inline]
pub fn is_zero_slice(slice: &[u8]) -> bool {
    is_zero_simd(slice)
}

/// Returns `true` if a fixed 4 KiB guest page is all zeros.
#[inline]
pub fn is_zero_page_4k(page: &[u8; PAGE_SIZE]) -> bool {
    is_zero_simd(page)
}

/// Scan a 4 KiB-aligned guest RAM slice, populating `bitmap` (1 bit per non-zero page)
/// and returning `(total_pages, present_pages)`.
pub fn scan_pages_bitmap(ram: &[u8], bitmap: &mut [u8]) -> Result<(usize, usize), &'static str> {
    if !ram.len().is_multiple_of(PAGE_SIZE) {
        return Err("guest RAM slice is not 4 KiB aligned");
    }
    let total_pages = ram.len() / PAGE_SIZE;
    let needed = total_pages.div_ceil(8);
    if bitmap.len() < needed {
        return Err("page bitmap buffer too small");
    }
    bitmap[..needed].fill(0);
    let mut present_pages = 0usize;
    let (pages, _) = ram.as_chunks::<PAGE_SIZE>();
    for (p, page) in pages.iter().enumerate() {
        if !is_zero_page_4k(page) {
            bitmap[p / 8] |= 1u8 << (p % 8);
            present_pages += 1;
        }
    }
    Ok((total_pages, present_pages))
}
