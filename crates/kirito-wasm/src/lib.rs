//! Standalone private-memory WebAssembly compiler entrypoint for off-vCPU Kirito compilation.
//!
//! Runs inside a dedicated Web Worker with zero shared linear memory, zero VM locks, and zero
//! imports. Receives a 4 KiB or 16 KiB guest code snapshot and emits a complete Wasm module
//! targeting either Wasm32 or Wasm64 (single-vCPU or SMP).

use std::alloc::{alloc, dealloc, Layout};
use std::cell::RefCell;
use std::slice;

use kido_kirito::{
    compile_code_snapshot, SnapshotCompileRequest, KIRITO_ABI_VERSION, KIRITO_MAX_EXTRA_ENTRIES,
    KIRITO_PAGE_SIZE, KIRITO_REGION_16K_SIZE,
};

struct CompilerWorkerState {
    wasm_out: Vec<u8>,
    entries_out: Vec<u32>,
    page_hash: u64,
    used_16k: bool,
}

impl CompilerWorkerState {
    const fn new() -> Self {
        Self {
            wasm_out: Vec::new(),
            entries_out: Vec::new(),
            page_hash: 0,
            used_16k: false,
        }
    }
}

thread_local! {
    static STATE: RefCell<CompilerWorkerState> = const { RefCell::new(CompilerWorkerState::new()) };
}

fn with_state<R>(default: R, f: impl FnOnce(&mut CompilerWorkerState) -> R) -> R {
    STATE.with(|cell| match cell.try_borrow_mut() {
        Ok(mut guard) => f(&mut guard),
        Err(_) => default,
    })
}

fn clear_output_state() {
    with_state((), |st| {
        st.wasm_out.clear();
        st.entries_out.clear();
        st.page_hash = 0;
        st.used_16k = false;
    });
}

/// Binary ABI version shared with `kido-wasm-entry::vm_kirito_abi_version`.
#[no_mangle]
pub extern "C" fn kirito_abi_version() -> u32 {
    KIRITO_ABI_VERSION
}

/// Allocate `size` bytes with 16-byte alignment in the compiler worker's private linear memory.
#[no_mangle]
pub extern "C" fn kirito_alloc(size: usize) -> *mut u8 {
    let alloc_size = size.max(1);
    if alloc_size > isize::MAX as usize {
        return std::ptr::null_mut();
    }
    let Ok(layout) = Layout::from_size_align(alloc_size, 16) else {
        return std::ptr::null_mut();
    };
    unsafe { alloc(layout) }
}

/// Free a buffer previously allocated by `kirito_alloc`.
///
/// # Safety
/// `ptr` must have been returned by `kirito_alloc(size)` and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn kirito_dealloc(ptr: *mut u8, size: usize) {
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

/// Compile a 4 KiB or 16 KiB guest code snapshot from `code_ptr[..code_len]`.
///
/// Returns emitted `.wasm` byte length (`> 0`), `0` if skipped, or `-1` on invalid arguments.
///
/// # Safety
/// `code_ptr` must be valid for `code_len` readable bytes, and `entries_ptr` must be valid for
/// `entries_len` readable `u32` elements when `entries_len > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn kirito_compile_snapshot(
    code_ptr: *const u8,
    code_len: u32,
    pa: u64,
    va: u64,
    entries_ptr: *const u32,
    entries_len: u32,
    flags: u32,
    features: u32,
    shared_memory_max_pages: u32,
) -> i32 {
    let len_usize = code_len as usize;
    if code_ptr.is_null() || (len_usize != KIRITO_PAGE_SIZE && len_usize != KIRITO_REGION_16K_SIZE) {
        clear_output_state();
        return -1;
    }
    if (code_ptr as usize).checked_add(len_usize).is_none() {
        clear_output_state();
        return -1;
    }
    let code = unsafe { slice::from_raw_parts(code_ptr, len_usize) };
    let extra_entries: &[u32] = if entries_len == 0 {
        &[]
    } else {
        if entries_ptr.is_null() || !(entries_ptr as usize).is_multiple_of(4) {
            clear_output_state();
            return -1;
        }
        let count = (entries_len as usize).min(KIRITO_MAX_EXTRA_ENTRIES);
        if (entries_ptr as usize).checked_add(count * 4).is_none() {
            clear_output_state();
            return -1;
        }
        unsafe { slice::from_raw_parts(entries_ptr, count) }
    };

    with_state(-1, |st| {
        st.wasm_out.clear();
        st.entries_out.clear();
        st.page_hash = 0;
        st.used_16k = false;

        let req = SnapshotCompileRequest {
            pa,
            va,
            code,
            extra_entries,
            flags,
            features,
            shared_memory_max_pages,
        };
        match compile_code_snapshot(&req) {
            Ok(out) => {
                let Ok(out_len) = i32::try_from(out.compiled.wasm_bytes.len()) else {
                    return 0;
                };
                st.wasm_out = out.compiled.wasm_bytes;
                st.entries_out = out
                    .compiled
                    .block_entries
                    .iter()
                    .map(|&(off, _)| off)
                    .collect();
                st.page_hash = out.page_hash;
                st.used_16k = out.used_16k_region;
                out_len
            }
            Err(_) => 0,
        }
    })
}

/// Pointer to the most recently emitted Kirito `.wasm` binary bytes.
#[no_mangle]
pub extern "C" fn kirito_out_ptr() -> *const u8 {
    with_state(std::ptr::null(), |st| st.wasm_out.as_ptr())
}

/// Pointer to the compiled `block_entries` byte offsets (`u32` array) for the last snapshot.
#[no_mangle]
pub extern "C" fn kirito_entries_ptr() -> *const u32 {
    with_state(std::ptr::null(), |st| st.entries_out.as_ptr())
}

/// Number of `u32` entry offsets in `kirito_entries_ptr()`.
#[no_mangle]
pub extern "C" fn kirito_entries_len() -> u32 {
    with_state(0, |st| st.entries_out.len() as u32)
}

/// 64-bit granule content hash of the compiled snapshot (`0` if skipped/failed).
#[no_mangle]
pub extern "C" fn kirito_page_hash() -> u64 {
    with_state(0, |st| st.page_hash)
}

/// Returns `1` if the last snapshot compiled as a 16 KiB region, `0` if 4 KiB.
#[no_mangle]
pub extern "C" fn kirito_used_16k() -> u32 {
    with_state(0, |st| u32::from(st.used_16k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use kido_kirito::{
        KIRITO_FEAT_BRANCH_HINTS, KIRITO_FLAG_ALLOW_16K_REGION, KIRITO_FLAG_MEMORY64,
        KIRITO_FLAG_SMP, KIRITO_FLAG_TG_16K,
    };

    #[test]
    fn ffi_compiles_4k_and_16k_snapshots_and_rejects_bad_lengths() {
        let mut page_4k = [0u8; KIRITO_PAGE_SIZE];
        page_4k[0..4].copy_from_slice(&0xD280_0540u32.to_le_bytes()); // mov x0, #42
        page_4k[4..8].copy_from_slice(&0xD65F_03C0u32.to_le_bytes()); // ret
        let entries = [0u32];

        let bad = unsafe {
            kirito_compile_snapshot(
                page_4k.as_ptr(),
                512,
                0x4000_0000,
                0x4000_0000,
                entries.as_ptr(),
                1,
                0,
                0,
                0,
            )
        };
        assert_eq!(bad, -1);

        let len = unsafe {
            kirito_compile_snapshot(
                page_4k.as_ptr(),
                KIRITO_PAGE_SIZE as u32,
                0x4000_0000,
                0x4000_0000,
                entries.as_ptr(),
                1,
                KIRITO_FLAG_SMP | KIRITO_FLAG_MEMORY64,
                KIRITO_FEAT_BRANCH_HINTS,
                131_072,
            )
        };
        assert!(len > 8);
        let out_ptr = kirito_out_ptr();
        assert!(!out_ptr.is_null());
        let bytes = unsafe { slice::from_raw_parts(out_ptr, len as usize) };
        assert_eq!(&bytes[0..4], b"\0asm");
        assert!(kirito_entries_len() >= 1);
        assert_ne!(kirito_page_hash(), 0);
        assert_eq!(kirito_used_16k(), 0);

        let mut region_16k = [0u8; KIRITO_REGION_16K_SIZE];
        region_16k[0..4].copy_from_slice(&0x1400_0400u32.to_le_bytes()); // b +0x1000
        region_16k[0x1000..0x1004].copy_from_slice(&0xD280_0020u32.to_le_bytes()); // mov x0, #1
        region_16k[0x1004..0x1008].copy_from_slice(&0xD65F_03C0u32.to_le_bytes()); // ret

        let len_16k = unsafe {
            kirito_compile_snapshot(
                region_16k.as_ptr(),
                KIRITO_REGION_16K_SIZE as u32,
                0x4004_0000,
                0xFFFF_8000_0004_0000,
                entries.as_ptr(),
                1,
                KIRITO_FLAG_SMP
                    | KIRITO_FLAG_MEMORY64
                    | KIRITO_FLAG_TG_16K
                    | KIRITO_FLAG_ALLOW_16K_REGION,
                KIRITO_FEAT_BRANCH_HINTS,
                131_072,
            )
        };
        assert!(len_16k > 8);
        assert_eq!(kirito_used_16k(), 1);
        assert_eq!(kirito_page_hash() & 1, 1);
        assert_eq!(kirito_abi_version(), KIRITO_ABI_VERSION);

        // Null entries_ptr with non-zero entries_len must fail and clear prior output state.
        let bad_null_entries = unsafe {
            kirito_compile_snapshot(
                page_4k.as_ptr(),
                KIRITO_PAGE_SIZE as u32,
                0x4000_0000,
                0x4000_0000,
                std::ptr::null(),
                1,
                0,
                0,
                0,
            )
        };
        assert_eq!(bad_null_entries, -1);
        assert_eq!(kirito_page_hash(), 0);
        assert_eq!(kirito_entries_len(), 0);
        assert_eq!(kirito_used_16k(), 0);
    }
}
