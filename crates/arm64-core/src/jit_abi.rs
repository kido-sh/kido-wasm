//! Shared C-ABI structures between `kido-arm64-core`, `kido-wasm-entry`, and
//! dynamically-compiled ARM64-to-Wasm JIT modules (`kido-kirito`).
//!
//! Every struct layout and field offset is verified at compile time so Rust and
//! emitted Wasm code agree byte-for-byte on `wasm32` and native test hosts.

use core::mem::{align_of, offset_of, size_of};

/// Bit 7 of `FastTlbEntry::meta`: set when any 4 KiB subpage within this TLB
/// page currently has compiled JIT code (stores must trap to invalidate SMC).
pub const FAST_TLB_FLAG_HAS_JIT_CODE: u32 = 1 << 7;

/// Bit 6 of `FastTlbEntry::meta` (`perms_u7`): set when the page is NOT blocked
/// by EL1 PAN (i.e. kernel-only page with AP[1] == 0). Cleared for EL0-accessible
/// pages so a single `(meta & mask) == expected` check enforces `tlb_gen`, EL,
/// R/W, PAN, and `!has_jit_code`.
pub const FAST_TLB_PERM_PAN_OK: u8 = 1 << 6;

/// Mask covering the 24-bit shifted TLB generation in `FastTlbEntry::meta`.
pub const FAST_TLB_GEN_MASK: u32 = 0xFFFF_FF00;

/// Maximum valid 24-bit TLB generation (wraps back to 1 on overflow).
pub const FAST_TLB_MAX_GEN: u32 = 0x00FF_FFFF;

/// Number of entries in the direct-mapped inter-page JIT chain table (512 KiB, matches `kido-kirito`).
pub const JIT_CHAIN_SIZE: usize = 32768;
pub const JIT_CHAIN_MASK: u32 = (JIT_CHAIN_SIZE - 1) as u32;

/// Direct-mapped index into `[JitChainEntry; JIT_CHAIN_SIZE]` for exact-PC chaining.
/// Mixes 16 KiB page number (`va >> 14`) with 16-bit golden-ratio multiplier `40503` across all 15 bits.
#[inline(always)]
pub const fn jit_chain_index_pc(va: u64) -> usize {
    (((va >> 2) as u32).wrapping_add(((va >> 14) as u32).wrapping_mul(40503)) as usize)
        & (JIT_CHAIN_SIZE - 1)
}

/// Default physical page granularity (4 KiB) used for PA-keyed JIT code cache
/// and per-page SMC / `IC IVAU` dirty tracking.
pub const JIT_CODE_PAGE_SHIFT: u32 = 12;
pub const JIT_CODE_PAGE_SIZE: usize = 1 << JIT_CODE_PAGE_SHIFT;

/// Default hot-page execution threshold before enqueuing a 4 KiB page for async
/// JIT compilation.
pub const JIT_DEFAULT_HOT_THRESHOLD: u32 = 4;

/// Per-page SMC invalidation thrash limit: if a physical 4 KiB page is SMC-invalidated
/// more than this many times, permanently mark it `no_jit` so self-modifying / BEAM code
/// never loops endlessly recompiling.
pub const JIT_SMC_THRASH_LIMIT: u8 = 8;

/// Slow-helper success return code (`env.jit_slow_*`, `env.jit_interp_one`, `env.jit_dc_zva`).
pub const JIT_HELPER_OK: u32 = 0;

/// Exit reasons written to `JitCpuState::exit_reason` and returned by Kirito `run(cpu_ptr, off)`.
/// Matches `kido_kirito::abi::EXIT_*` numerically byte-for-byte!
pub const JIT_EXIT_NONE: u32 = 0;
pub const JIT_EXIT_BUDGET: u32 = 0;
pub const JIT_EXIT_INTERP_ONE: u32 = 1;
pub const JIT_EXIT_FALLBACK: u32 = JIT_EXIT_INTERP_ONE;
pub const JIT_EXIT_BRANCH_MISS: u32 = 2;
pub const JIT_EXIT_FAULT: u32 = 3;
pub const JIT_EXIT_SMC: u32 = 4;
pub const JIT_EXIT_WFI: u32 = 5;
pub const JIT_EXIT_YIELD: u32 = 6;

/// Function signature of compiled JIT page entrypoints stored in Wasm
/// `__indirect_function_table`: `(cpu_state_ptr, entry_pc_offset) -> exit_reason`.
pub type JitEntryFn = extern "C" fn(usize, u32) -> u32;

/// Encode a guest RAM page base pointer into `FastTlbEntry::host_ram_ptr` (`u32`).
/// On 64-bit targets (`wasm64` and native 64-bit hosts), stores the 4 KiB page frame index
/// (`addr >> 12`, covering up to 16 TiB while keeping `FastTlbEntry` 16 bytes / 32 KiB L1d).
/// On 32-bit targets (`wasm32`), stores the 32-bit byte address.
#[inline(always)]
pub fn encode_fast_tlb_host_ptr(ram_raw_ptr: *mut u8, ram_off: usize) -> u32 {
    let addr = (ram_raw_ptr as usize).wrapping_add(ram_off);
    #[cfg(target_pointer_width = "64")]
    {
        debug_assert_eq!(
            ram_off & 0xFFF,
            0,
            "64-bit FastTlbEntry guest RAM offset must be 4 KiB aligned"
        );
        #[cfg(target_arch = "wasm64")]
        debug_assert_eq!(
            addr & 0xFFF,
            0,
            "wasm64 FastTlbEntry host pointer must be 4 KiB aligned"
        );
        (addr >> 12) as u32
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        addr as u32
    }
}

/// Recover guest RAM byte offset (`ram_off`) from `FastTlbEntry::host_ram_ptr`.
#[inline(always)]
pub fn decode_fast_tlb_ram_off(host_ram_ptr: u32, ram_raw_ptr: *mut u8) -> usize {
    #[cfg(target_pointer_width = "64")]
    {
        let base_pfn = ((ram_raw_ptr as usize) >> 12) as u32;
        (host_ram_ptr.wrapping_sub(base_pfn) as usize) << 12
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        host_ram_ptr.wrapping_sub(ram_raw_ptr as usize as u32) as usize
    }
}

/// 16-byte software TLB entry shared directly between Rust and inline Wasm JIT
/// load/store fast paths (2048 entries = 32 KiB, fits in L1d).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FastTlbEntry {
    /// Guest virtual page number (`va >> tlb_page_shift`), matching `kido-kirito`.
    pub va_page: u64,
    /// Linear memory base pointer of the translated guest RAM page (`ram_base_ptr + ram_off`).
    pub host_ram_ptr: u32,
    /// Packed metadata: `(tlb_gen_24 << 8) | (has_jit_code << 7) | perms_u7`.
    pub meta: u32,
}

impl FastTlbEntry {
    #[inline(always)]
    pub const fn empty() -> Self {
        Self {
            va_page: u64::MAX,
            host_ram_ptr: 0,
            meta: 0,
        }
    }
}

/// 16-byte direct-mapped inter-page JIT chain cache entry for indirect branches
/// and cross-page tail calls (`return_call_indirect`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JitChainEntry {
    /// Target virtual address (page-aligned or exact entry VA).
    pub va: u64,
    /// Slot index in Wasm `__indirect_function_table` (0 = empty).
    pub slot: u32,
    /// `jit_epoch` when this entry was populated (must match `JitCpuState::jit_epoch`).
    pub epoch: u32,
}

impl JitChainEntry {
    #[inline(always)]
    pub const fn empty() -> Self {
        Self {
            va: u64::MAX,
            slot: 0,
            epoch: 0,
        }
    }
}

/// Flat 992-byte 16-byte-aligned CPU state struct passed by linear-memory pointer
/// to compiled Wasm JIT modules (offsets `0..928` are byte-for-byte invariant across `wasm32`,
/// `wasm64`, and native hosts; offsets `928..992` hold full 64-bit host pointers for `wasm64`).
#[repr(C, align(16))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JitCpuState {
    pub x: [u64; 31],
    pub sp_el0: u64,
    pub sp_el1: u64,
    pub sp_active: u64,
    pub pc: u64,
    pub pstate: u64,
    pub v: [u128; 32],
    pub insn_count: u64,
    pub insn_budget: i32,
    pub tlb_gen_shifted: u32,
    pub tlb_ptr: u32,
    pub tlb_mask: u32,
    pub tlb_page_shift: u32,
    pub ram_base_ptr: u32,
    pub el_perm_read: u32,
    pub el_perm_write: u32,
    pub exit_reason: u32,
    pub _pad0: u32,
    pub exit_arg: u64,
    pub jit_chain_ptr: u32,
    pub jit_epoch: u32,
    pub fpcr: u32,
    pub fpsr: u32,
    pub excl_valid: u32,
    pub excl_host_granule: u32,
    pub tpidr_el1: u64,
    pub tpidrro_el0: u64,
    pub cnt_base: u64,
    pub cnt_start_insn: u64,
    pub cnt_shift: u32,
    pub wfe_waiters_ptr: u32,
    pub sev_epoch_ptr: u32,
    pub smp_cnt_ptr: u32,
    pub tlb_ptr64: u64,
    pub ram_base_ptr64: u64,
    pub jit_chain_ptr64: u64,
    pub excl_host_granule64: u64,
    pub wfe_waiters_ptr64: u64,
    pub sev_epoch_ptr64: u64,
    pub smp_cnt_ptr64: u64,
    pub jit_kernel_epoch: u32,
    pub pending_tlbi_ish: u32,
}

impl Default for JitCpuState {
    fn default() -> Self {
        Self::new()
    }
}

impl JitCpuState {
    pub const fn new() -> Self {
        Self {
            x: [0; 31],
            sp_el0: 0,
            sp_el1: 0,
            sp_active: 0,
            pc: 0,
            pstate: 0,
            v: [0; 32],
            insn_count: 0,
            insn_budget: 0,
            tlb_gen_shifted: 0,
            tlb_ptr: 0,
            tlb_mask: 0,
            tlb_page_shift: 12,
            ram_base_ptr: 0,
            el_perm_read: 0,
            el_perm_write: 0,
            exit_reason: 0,
            _pad0: 0,
            exit_arg: 0,
            jit_chain_ptr: 0,
            jit_epoch: 1,
            fpcr: 0,
            fpsr: 0,
            excl_valid: 0,
            excl_host_granule: u32::MAX,
            tpidr_el1: 0,
            tpidrro_el0: 0,
            cnt_base: 0,
            cnt_start_insn: 0,
            cnt_shift: u32::MAX,
            wfe_waiters_ptr: 0,
            sev_epoch_ptr: 0,
            smp_cnt_ptr: 0,
            tlb_ptr64: 0,
            ram_base_ptr64: 0,
            jit_chain_ptr64: 0,
            excl_host_granule64: u64::MAX,
            wfe_waiters_ptr64: 0,
            sev_epoch_ptr64: 0,
            smp_cnt_ptr64: 0,
            jit_kernel_epoch: 1,
            pending_tlbi_ish: 0,
        }
    }
}

// Compile-time ABI layout assertions (exact byte-for-byte contract with arm64-jit).
const _: () = {
    assert!(size_of::<FastTlbEntry>() == 16);
    assert!(align_of::<FastTlbEntry>() == 8);
    assert!(offset_of!(FastTlbEntry, va_page) == 0);
    assert!(offset_of!(FastTlbEntry, host_ram_ptr) == 8);
    assert!(offset_of!(FastTlbEntry, meta) == 12);

    assert!(size_of::<JitChainEntry>() == 16);
    assert!(align_of::<JitChainEntry>() == 8);
    assert!(offset_of!(JitChainEntry, va) == 0);
    assert!(offset_of!(JitChainEntry, slot) == 8);
    assert!(offset_of!(JitChainEntry, epoch) == 12);

    assert!(size_of::<JitCpuState>() == 992);
    assert!(align_of::<JitCpuState>() == 16);
    assert!(offset_of!(JitCpuState, x) == 0);
    assert!(offset_of!(JitCpuState, sp_el0) == 248);
    assert!(offset_of!(JitCpuState, sp_el1) == 256);
    assert!(offset_of!(JitCpuState, sp_active) == 264);
    assert!(offset_of!(JitCpuState, pc) == 272);
    assert!(offset_of!(JitCpuState, pstate) == 280);
    assert!(offset_of!(JitCpuState, v) == 288);
    assert!(offset_of!(JitCpuState, insn_count) == 800);
    assert!(offset_of!(JitCpuState, insn_budget) == 808);
    assert!(offset_of!(JitCpuState, tlb_gen_shifted) == 812);
    assert!(offset_of!(JitCpuState, tlb_ptr) == 816);
    assert!(offset_of!(JitCpuState, tlb_mask) == 820);
    assert!(offset_of!(JitCpuState, tlb_page_shift) == 824);
    assert!(offset_of!(JitCpuState, ram_base_ptr) == 828);
    assert!(offset_of!(JitCpuState, el_perm_read) == 832);
    assert!(offset_of!(JitCpuState, el_perm_write) == 836);
    assert!(offset_of!(JitCpuState, exit_reason) == 840);
    assert!(offset_of!(JitCpuState, _pad0) == 844);
    assert!(offset_of!(JitCpuState, exit_arg) == 848);
    assert!(offset_of!(JitCpuState, jit_chain_ptr) == 856);
    assert!(offset_of!(JitCpuState, jit_epoch) == 860);
    assert!(offset_of!(JitCpuState, fpcr) == 864);
    assert!(offset_of!(JitCpuState, fpsr) == 868);
    assert!(offset_of!(JitCpuState, excl_valid) == 872);
    assert!(offset_of!(JitCpuState, excl_host_granule) == 876);
    assert!(offset_of!(JitCpuState, tpidr_el1) == 880);
    assert!(offset_of!(JitCpuState, tpidrro_el0) == 888);
    assert!(offset_of!(JitCpuState, cnt_base) == 896);
    assert!(offset_of!(JitCpuState, cnt_start_insn) == 904);
    assert!(offset_of!(JitCpuState, cnt_shift) == 912);
    assert!(offset_of!(JitCpuState, wfe_waiters_ptr) == 916);
    assert!(offset_of!(JitCpuState, sev_epoch_ptr) == 920);
    assert!(offset_of!(JitCpuState, smp_cnt_ptr) == 924);
    assert!(offset_of!(JitCpuState, tlb_ptr64) == 928);
    assert!(offset_of!(JitCpuState, ram_base_ptr64) == 936);
    assert!(offset_of!(JitCpuState, jit_chain_ptr64) == 944);
    assert!(offset_of!(JitCpuState, excl_host_granule64) == 952);
    assert!(offset_of!(JitCpuState, wfe_waiters_ptr64) == 960);
    assert!(offset_of!(JitCpuState, sev_epoch_ptr64) == 968);
    assert!(offset_of!(JitCpuState, smp_cnt_ptr64) == 976);
    assert!(offset_of!(JitCpuState, jit_kernel_epoch) == 984);
};
