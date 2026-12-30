//! Shared binary ABI contract between `kido-kirito`, `kido-arm64-core`, and `kido-wasm-entry`.
//!
//! All field offsets are fixed and verified at compile time with `offset_of!` assertions so
//! native (`aarch64`/`x86_64`) and `wasm32-unknown-unknown` builds agree byte-for-byte.

use core::mem::{align_of, offset_of, size_of};

/// Default direct-mapped fast TLB slot count (must be a power of two).
#[cfg(target_pointer_width = "64")]
pub const FAST_TLB_SIZE: usize = 4096;
#[cfg(not(target_pointer_width = "64"))]
pub const FAST_TLB_SIZE: usize = 2048;
pub const FAST_TLB_MASK: u32 = (FAST_TLB_SIZE as u32) - 1;

/// Direct-mapped cross-page chaining hash table slot count (must be a power of two).
pub const JIT_CHAIN_SIZE: usize = 32768;
pub const JIT_CHAIN_MASK: u32 = (JIT_CHAIN_SIZE as u32) - 1;

// Exit reasons returned by `run(cpu_ptr, entry_pc_off) -> i32` and stored in `JitCpuState.exit_reason`.
pub const EXIT_BUDGET_EXPIRED: u32 = 0;
pub const EXIT_INTERP_ONE: u32 = 1;
pub const EXIT_BRANCH_MISS: u32 = 2;
pub const EXIT_FAULT_OR_TRAP: u32 = 3;
pub const EXIT_SMC_WRITE: u32 = 4;
pub const EXIT_WFI: u32 = 5;
pub const EXIT_YIELD: u32 = 6;

// `FastTlbEntry.meta` bit layout: `(tlb_gen_24 << 8) | (has_jit_code << 7) | perms_u7`.
pub const TLB_META_GEN_MASK: u32 = 0xFFFF_FF00;
pub const TLB_META_HAS_JIT_CODE: u32 = 1 << 7;
pub const TLB_META_PERMS_MASK: u32 = 0x7F;

// Permission bits matching `kido-arm64-core::mmu`.
pub const PERM_EL1_R: u32 = 1 << 0;
pub const PERM_EL1_W: u32 = 1 << 1;
pub const PERM_EL1_X: u32 = 1 << 2;
pub const PERM_EL0_R: u32 = 1 << 3;
pub const PERM_EL0_W: u32 = 1 << 4;
pub const PERM_EL0_X: u32 = 1 << 5;
pub const PERM_PAN_BLOCK: u32 = 1 << 6;

// Fixed byte offsets within `JitCpuState`.
pub const OFF_X: u32 = 0;
pub const OFF_SP_EL0: u32 = 248;
pub const OFF_SP_EL1: u32 = 256;
pub const OFF_SP_ACTIVE: u32 = 264;
pub const OFF_PC: u32 = 272;
pub const OFF_PSTATE: u32 = 280;
pub const OFF_V: u32 = 288;
pub const OFF_INSN_COUNT: u32 = 800;
pub const OFF_INSN_BUDGET: u32 = 808;
pub const OFF_TLB_GEN_SHIFTED: u32 = 812;
pub const OFF_TLB_PTR: u32 = 816;
pub const OFF_TLB_MASK: u32 = 820;
pub const OFF_TLB_PAGE_SHIFT: u32 = 824;
pub const OFF_RAM_BASE_PTR: u32 = 828;
pub const OFF_EL_PERM_READ: u32 = 832;
pub const OFF_EL_PERM_WRITE: u32 = 836;
pub const OFF_EXIT_REASON: u32 = 840;
pub const OFF_EXIT_ARG: u32 = 848;
pub const OFF_JIT_CHAIN_PTR: u32 = 856;
pub const OFF_JIT_EPOCH: u32 = 860;
pub const OFF_FPCR: u32 = 864;
pub const OFF_FPSR: u32 = 868;
pub const OFF_EXCL_VALID: u32 = 872;
pub const OFF_EXCL_HOST_GRANULE: u32 = 876;
pub const OFF_TPIDR_EL1: u32 = 880;
pub const OFF_TPIDRRO_EL0: u32 = 888;
pub const OFF_CNT_BASE: u32 = 896;
pub const OFF_CNT_START_INSN: u32 = 904;
pub const OFF_CNT_SHIFT: u32 = 912;
pub const OFF_WFE_WAITERS_PTR: u32 = 916;
pub const OFF_SEV_EPOCH_PTR: u32 = 920;
pub const OFF_SMP_CNT_PTR: u32 = 924;
pub const OFF_TLB_PTR64: u32 = 928;
pub const OFF_RAM_BASE_PTR64: u32 = 936;
pub const OFF_JIT_CHAIN_PTR64: u32 = 944;
pub const OFF_EXCL_HOST_GRANULE64: u32 = 952;
pub const OFF_WFE_WAITERS_PTR64: u32 = 960;
pub const OFF_SEV_EPOCH_PTR64: u32 = 968;
pub const OFF_SMP_CNT_PTR64: u32 = 976;
pub const OFF_JIT_KERNEL_EPOCH: u32 = 984;
pub const OFF_PENDING_TLBI_ISH: u32 = 988;
pub const JIT_CPU_STATE_SIZE: usize = 992;

/// Binary ABI fingerprint shared by `kido-wasm-entry` and `kido-kirito-wasm`.
pub const KIRITO_ABI_VERSION: u32 = 0x0001_0000
    ^ (JIT_CPU_STATE_SIZE as u32)
    ^ (OFF_PENDING_TLBI_ISH << 4)
    ^ (OFF_JIT_CHAIN_PTR64 << 8);

// Fixed byte offsets within `FastTlbEntry` (16 bytes).
pub const TLB_OFF_VA_PAGE: u32 = 0;
pub const TLB_OFF_HOST_RAM_PTR: u32 = 8;
pub const TLB_OFF_META: u32 = 12;
pub const FAST_TLB_ENTRY_SIZE: u32 = 16;

// Fixed byte offsets within `JitChainEntry` (16 bytes).
pub const CHAIN_OFF_VA: u32 = 0;
pub const CHAIN_OFF_SLOT: u32 = 8;
pub const CHAIN_OFF_EPOCH: u32 = 12;
pub const JIT_CHAIN_ENTRY_SIZE: u32 = 16;

/// Shared JIT-visible CPU state block laid out in Wasm linear memory.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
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
    pub _pad_844: u32,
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
            tlb_mask: FAST_TLB_MASK,
            tlb_page_shift: 14,
            ram_base_ptr: 0,
            el_perm_read: PERM_EL1_R,
            el_perm_write: PERM_EL1_W,
            exit_reason: EXIT_BUDGET_EXPIRED,
            _pad_844: 0,
            exit_arg: 0,
            jit_chain_ptr: 0,
            jit_epoch: 0,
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

/// 16-byte direct-mapped inline fast-TLB entry.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FastTlbEntry {
    /// Guest virtual page number (`va >> tlb_page_shift`).
    pub va_page: u64,
    /// Direct Wasm linear memory address of guest page start.
    pub host_ram_ptr: u32,
    /// `(tlb_gen_24 << 8) | (has_jit_code << 7) | perms_u7`.
    pub meta: u32,
}

impl FastTlbEntry {
    pub const fn empty() -> Self {
        Self {
            va_page: u64::MAX,
            host_ram_ptr: 0,
            meta: 0,
        }
    }
}

/// 16-byte direct-mapped cross-page `return_call_indirect` chain table entry.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JitChainEntry {
    /// Target VA (exact PC in `ChainMode::ExactPc`, or page-aligned VA in `ChainMode::PageBase`).
    pub va: u64,
    /// Slot index in `env.jit_table` (0 = empty/invalid).
    pub slot: u32,
    /// Epoch that must match `JitCpuState.jit_epoch`.
    pub epoch: u32,
}

impl JitChainEntry {
    pub const fn empty() -> Self {
        Self {
            va: u64::MAX,
            slot: 0,
            epoch: 0,
        }
    }
}

/// Direct-mapped index into `[JitChainEntry; JIT_CHAIN_SIZE]` for exact-PC chaining.
/// Mixes 16 KiB page number (`va >> 14`) with 16-bit golden-ratio multiplier `40503` across all 15 bits.
#[inline(always)]
pub const fn jit_chain_index_pc(va: u64) -> usize {
    (((va >> 2) as u32).wrapping_add(((va >> 14) as u32).wrapping_mul(40503)) as usize)
        & (JIT_CHAIN_SIZE - 1)
}

/// Byte offset of GPR `r` (`0..31`) in `JitCpuState`.
#[inline(always)]
pub const fn off_x(r: u32) -> u32 {
    OFF_X + r * 8
}

/// Byte offset of SIMD/FP register `v` (`0..32`) in `JitCpuState`.
#[inline(always)]
pub const fn off_v(v: u32) -> u32 {
    OFF_V + v * 16
}

// Compile-time layout verification across all targets (native + wasm32).
const _: () = {
    assert!(align_of::<JitCpuState>() == 16);
    assert!(size_of::<JitCpuState>() == JIT_CPU_STATE_SIZE);
    assert!(offset_of!(JitCpuState, x) == OFF_X as usize);
    assert!(offset_of!(JitCpuState, sp_el0) == OFF_SP_EL0 as usize);
    assert!(offset_of!(JitCpuState, sp_el1) == OFF_SP_EL1 as usize);
    assert!(offset_of!(JitCpuState, sp_active) == OFF_SP_ACTIVE as usize);
    assert!(offset_of!(JitCpuState, pc) == OFF_PC as usize);
    assert!(offset_of!(JitCpuState, pstate) == OFF_PSTATE as usize);
    assert!(offset_of!(JitCpuState, v) == OFF_V as usize);
    assert!(offset_of!(JitCpuState, insn_count) == OFF_INSN_COUNT as usize);
    assert!(offset_of!(JitCpuState, insn_budget) == OFF_INSN_BUDGET as usize);
    assert!(offset_of!(JitCpuState, tlb_gen_shifted) == OFF_TLB_GEN_SHIFTED as usize);
    assert!(offset_of!(JitCpuState, tlb_ptr) == OFF_TLB_PTR as usize);
    assert!(offset_of!(JitCpuState, tlb_mask) == OFF_TLB_MASK as usize);
    assert!(offset_of!(JitCpuState, tlb_page_shift) == OFF_TLB_PAGE_SHIFT as usize);
    assert!(offset_of!(JitCpuState, ram_base_ptr) == OFF_RAM_BASE_PTR as usize);
    assert!(offset_of!(JitCpuState, el_perm_read) == OFF_EL_PERM_READ as usize);
    assert!(offset_of!(JitCpuState, el_perm_write) == OFF_EL_PERM_WRITE as usize);
    assert!(offset_of!(JitCpuState, exit_reason) == OFF_EXIT_REASON as usize);
    assert!(offset_of!(JitCpuState, exit_arg) == OFF_EXIT_ARG as usize);
    assert!(offset_of!(JitCpuState, jit_chain_ptr) == OFF_JIT_CHAIN_PTR as usize);
    assert!(offset_of!(JitCpuState, jit_epoch) == OFF_JIT_EPOCH as usize);
    assert!(offset_of!(JitCpuState, fpcr) == OFF_FPCR as usize);
    assert!(offset_of!(JitCpuState, fpsr) == OFF_FPSR as usize);
    assert!(offset_of!(JitCpuState, excl_valid) == OFF_EXCL_VALID as usize);
    assert!(offset_of!(JitCpuState, excl_host_granule) == OFF_EXCL_HOST_GRANULE as usize);
    assert!(offset_of!(JitCpuState, cnt_base) == OFF_CNT_BASE as usize);
    assert!(offset_of!(JitCpuState, cnt_start_insn) == OFF_CNT_START_INSN as usize);
    assert!(offset_of!(JitCpuState, cnt_shift) == OFF_CNT_SHIFT as usize);
    assert!(offset_of!(JitCpuState, wfe_waiters_ptr) == OFF_WFE_WAITERS_PTR as usize);
    assert!(offset_of!(JitCpuState, sev_epoch_ptr) == OFF_SEV_EPOCH_PTR as usize);
    assert!(offset_of!(JitCpuState, smp_cnt_ptr) == OFF_SMP_CNT_PTR as usize);
    assert!(offset_of!(JitCpuState, tlb_ptr64) == OFF_TLB_PTR64 as usize);
    assert!(offset_of!(JitCpuState, ram_base_ptr64) == OFF_RAM_BASE_PTR64 as usize);
    assert!(offset_of!(JitCpuState, jit_chain_ptr64) == OFF_JIT_CHAIN_PTR64 as usize);
    assert!(offset_of!(JitCpuState, excl_host_granule64) == OFF_EXCL_HOST_GRANULE64 as usize);
    assert!(offset_of!(JitCpuState, wfe_waiters_ptr64) == OFF_WFE_WAITERS_PTR64 as usize);
    assert!(offset_of!(JitCpuState, sev_epoch_ptr64) == OFF_SEV_EPOCH_PTR64 as usize);
    assert!(offset_of!(JitCpuState, smp_cnt_ptr64) == OFF_SMP_CNT_PTR64 as usize);
    assert!(offset_of!(JitCpuState, jit_kernel_epoch) == OFF_JIT_KERNEL_EPOCH as usize);
    assert!(offset_of!(JitCpuState, pending_tlbi_ish) == OFF_PENDING_TLBI_ISH as usize);

    assert!(size_of::<FastTlbEntry>() == FAST_TLB_ENTRY_SIZE as usize);
    assert!(offset_of!(FastTlbEntry, va_page) == TLB_OFF_VA_PAGE as usize);
    assert!(offset_of!(FastTlbEntry, host_ram_ptr) == TLB_OFF_HOST_RAM_PTR as usize);
    assert!(offset_of!(FastTlbEntry, meta) == TLB_OFF_META as usize);

    assert!(size_of::<JitChainEntry>() == JIT_CHAIN_ENTRY_SIZE as usize);
    assert!(offset_of!(JitChainEntry, va) == CHAIN_OFF_VA as usize);
    assert!(offset_of!(JitChainEntry, slot) == CHAIN_OFF_SLOT as usize);
    assert!(offset_of!(JitChainEntry, epoch) == CHAIN_OFF_EPOCH as usize);
};
