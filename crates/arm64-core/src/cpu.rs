use std::collections::{HashMap, HashSet, VecDeque};

use crate::exception::{self, ExceptionClass};
use crate::jit_abi::{
    jit_chain_index_pc, FastTlbEntry, JitChainEntry, JitCpuState, FAST_TLB_FLAG_HAS_JIT_CODE,
    FAST_TLB_MAX_GEN, JIT_CHAIN_SIZE, JIT_CODE_PAGE_SHIFT, JIT_CODE_PAGE_SIZE,
    JIT_DEFAULT_HOT_THRESHOLD, JIT_EXIT_BRANCH_MISS, JIT_EXIT_BUDGET, JIT_EXIT_FAULT,
    JIT_EXIT_INTERP_ONE, JIT_EXIT_NONE, JIT_EXIT_SMC, JIT_EXIT_WFI, JIT_EXIT_YIELD,
    JIT_SMC_THRASH_LIMIT,
};
use crate::mmu::{self, AccessType, TlbAux, TLB_MASK, TLB_SIZE};
use crate::smp::SmpShared;
use crate::sysreg::SysRegs;
use crate::timer::{GenericTimer, TimerSnapshot, TIMER_FREQ_HZ};
use crate::SystemBus;

pub const PSTATE_N: u64 = 1 << 31;
pub const PSTATE_Z: u64 = 1 << 30;
pub const PSTATE_C: u64 = 1 << 29;
pub const PSTATE_V: u64 = 1 << 28;
pub const PSTATE_PAN: u64 = 1 << 22;
pub const PSTATE_D: u64 = 1 << 9;
pub const PSTATE_A: u64 = 1 << 8;
pub const PSTATE_I: u64 = 1 << 7;
pub const PSTATE_F: u64 = 1 << 6;
pub const PSTATE_EL_MASK: u64 = 0x3 << 2;
pub const PSTATE_SP_SEL: u64 = 1 << 0;

/// EL1h with DAIF all masked (standard Linux/Darwin ARM64 boot state).
pub const PSTATE_EL1H_MASKED: u64 =
    PSTATE_D | PSTATE_A | PSTATE_I | PSTATE_F | (1 << 2) | PSTATE_SP_SEL;

/// Timer/IRQ check interval inside the interpreter hot loop (1024 insns -> +5% MIPS, ~6 us latency).
const CHECK_COUNTDOWN_INTERVAL: u32 = 1024;
/// Maximum JIT instruction budget per entry before returning to Rust for timer/IRQ/yield checks.
const JIT_MAX_BUDGET_INSNS_SINGLE: u64 = 65_536;
const JIT_MAX_BUDGET_INSNS_SMP: u64 = 131_072;
/// Maximum timer warp (100 ms at 24 MHz) allowed for the 0 ms interactive console RX WFI wake trick.
const CONSOLE_WFI_WAKE_MAX_TICKS: u64 = TIMER_FREQ_HZ / 10;
/// Maximum sub-millisecond timer warp (250 us at 24 MHz) fast-forwarded inline per batch in
/// wall-clock mode so microsecond scheduler WFIs are not inflated into 4-16 ms browser `setTimeout`
/// sleeps, while >= 1 ms idle deadlines still yield cleanly to true `WfiIdle`.
const SHORT_WFI_FAST_FORWARD_MAX_TICKS: u64 = (TIMER_FREQ_HZ * 250) / 1_000_000;
/// Cap on queued hot-page compile requests awaiting JS/JIT compilation.
const JIT_MAX_COMPILE_QUEUE: usize = 1024;
/// Maximum ASLR VA rebinds per 4 KiB physical page (allows repeat `execve`, stops alias ping-pong).
const JIT_MAX_VA_REBINDS: u8 = 64;
/// Byte offset mask within a 4 KiB JIT code page.
const JIT_PAGE_MASK: u64 = (JIT_CODE_PAGE_SIZE as u64) - 1;
/// 4-byte aligned instruction offset mask within a 4 KiB JIT code page.
const JIT_INSN_MASK: u32 = ((JIT_CODE_PAGE_SIZE as u32) - 1) & !3;
/// Bit shift of `CPACR_EL1.FPEN[21:20]`.
const CPACR_FPEN_SHIFT: u32 = 20;
/// 64-bit FNV-1a basis and prime for fast code-page content hashing.
const FNV1A_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x1000_0000_01b3;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExitReason {
    StepLimit,
    SystemOff,
    SystemReset,
    CpuOff,
    WfiIdle,
    UndefinedInstruction { pc: u64, insn: u32 },
    FaultLoop { pc: u64, esr: u64, far: u64 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepOutcome {
    pub executed: u64,
    pub reason: ExitReason,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExclusiveMonitor {
    pub valid: bool,
    pub pa_granule: u64,
}

/// Maximum cached inactive ASID TLB + JIT-chain banks per vCPU for zero-flush KPTI switches.
#[cfg(target_pointer_width = "64")]
const MAX_SAVED_ASID_BANKS: usize = 16;
#[cfg(not(target_pointer_width = "64"))]
const MAX_SAVED_ASID_BANKS: usize = 12;
/// Direct-mapped per-entry PA heat table size (65,536 entries).
const JIT_ENTRY_HEAT_SIZE: usize = 65_536;
const JIT_ENTRY_HEAT_MASK: usize = JIT_ENTRY_HEAT_SIZE - 1;

/// Cached inactive address-space TLB bank keyed by `(asid, baddr)`.
/// Each bank retains its own globally unique `jit_epoch` so entries coexist in `Cpu::jit_chain`.
pub struct AsidTlbBank {
    pub asid: u16,
    pub baddr: u64,
    pub tlb_gen: u32,
    pub jit_epoch: u32,
    pub fast_tlb: Box<[FastTlbEntry; TLB_SIZE]>,
    pub tlb_aux: Box<[TlbAux; TLB_SIZE]>,
    pub non_global_tlb_mask: [u64; TLB_SIZE / 64],
}

/// Complete serializable architectural CPU state (excluding software TLB / fetch caches).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuSnapshot {
    pub x: [u64; 31],
    pub sp_el0: u64,
    pub sp_el1: u64,
    pub pc: u64,
    pub pstate: u64,
    pub v: [u128; 32],
    pub fpcr: u32,
    pub fpsr: u32,
    pub sys: SysRegs,
    pub timer: TimerSnapshot,
    pub excl: ExclusiveMonitor,
    pub insn_count: u64,
    pub halt_reason: Option<ExitReason>,
    pub wfi_waiting: bool,
    pub stop_on_undef: bool,
}

pub struct Cpu {
    /// General-purpose registers X0..X30.
    pub x: [u64; 31],
    /// Stack pointers: sp[0] = SP_EL0, sp[1] = SP_EL1.
    pub sp_el0: u64,
    pub sp_el1: u64,
    /// Program counter.
    pub pc: u64,
    /// PSTATE (NZCV, PAN, DAIF, EL, SPSel).
    pub pstate: u64,
    /// 128-bit SIMD/FP registers V0..V31 stored as little-endian u128.
    pub v: [u128; 32],
    /// Floating-point control and status registers.
    pub fpcr: u32,
    pub fpsr: u32,
    /// System registers.
    pub sys: SysRegs,
    /// ARM Generic Timer state.
    pub timer: GenericTimer,
    /// Local exclusive monitor for LDXR/STXR/LDXP/STXP.
    pub excl: ExclusiveMonitor,
    /// SMP runtime exclusive monitor metadata (not serialized in v1 snapshots).
    pub excl_pa: u64,
    pub excl_size: u8,
    pub excl_is_pair: bool,
    pub excl_expected_lo: u64,
    pub excl_expected_hi: u64,
    pub excl_stripe_gen: u32,
    /// SMP vCPU index and cross-vCPU TLB shootdown state.
    pub vcpu_id: u32,
    pub local_tlb_epoch: u64,
    pub pending_tlbi_ish: bool,
    pub pending_tlbi_epoch: u64,
    /// Direct-mapped 16-byte software Fast-TLB (2048 entries = 32 KiB, shared directly with JIT).
    pub fast_tlb: Box<[FastTlbEntry; TLB_SIZE]>,
    /// Companion cold TLB metadata (ASID, global, PA, MMIO cache, block flag).
    pub tlb_aux: Box<[TlbAux; TLB_SIZE]>,
    /// Compact 256-byte bitmap tracking which TLB slots hold non-global entries for O(popcount) ASID flushes.
    pub non_global_tlb_mask: [u64; TLB_SIZE / 64],
    /// 24-bit TLB generation counter (`1..=0x00FF_FFFF`).
    pub tlb_gen: u32,
    /// Pre-shifted `tlb_gen << 8` matching `FastTlbEntry::meta[31:8]`.
    pub tlb_gen_shifted: u32,
    /// Dynamic TLB granule shift (`12` = 4 KiB, `14` = 16 KiB under XNU, `16` = 64 KiB).
    pub tlb_page_shift: u32,
    /// Precomputed `1usize << tlb_page_shift` and `(1u64 << tlb_page_shift) - 1`.
    pub tlb_page_size: usize,
    pub tlb_page_mask: u64,
    /// Last observed guest RAM linear memory pointer (flushes Fast-TLB if RAM base ever changes).
    pub last_ram_base_ptr: usize,
    /// Last observed guest physical RAM base address (used to decode `excl_host_granule`).
    pub last_ram_base: u64,
    /// Single-page instruction fetch cache (16 KiB under XNU; clamped to 4 KiB if a sibling 4K page has JIT).
    pub fetch_va_page: u64,
    pub fetch_pa_page: u64,
    pub fetch_page_mask: u64,
    pub fetch_ram_off: usize,
    pub fetch_gen: u32,
    pub fetch_el: u8,
    /// Total executed instructions.
    pub insn_count: u64,
    /// Set by PSCI SYSTEM_OFF / SYSTEM_RESET / CPU_OFF.
    pub halt_reason: Option<ExitReason>,
    /// Set when executing WFI with no pending IRQ.
    pub wfi_waiting: bool,
    /// Remaining nanoseconds until next armed timer interrupt when exiting in `WfiIdle`.
    pub next_timer_deadline_ns: Option<u64>,
    /// Bounded budget of single-WFI warps granted when interactive console RX arrives while idle.
    pub console_rx_wake_budget: u32,
    /// Optional trap-on-undefined mode (default false: delivers architectural undef exception).
    pub stop_on_undef: bool,
    /// Diagnostic counters for unknown sysregs / unimplemented opcodes.
    pub unknown_sysregs: Vec<(u32, bool, u64)>,
    pub undef_log: Vec<(u64, u32)>,

    // --- JIT runtime bridge state (stable heap addresses for Wasm linear memory sharing) ---
    pub jit_state: Box<JitCpuState>,
    pub jit_chain: Box<[JitChainEntry]>,
    pub jit_enabled: bool,
    /// When true, skip profiling/enqueueing new cold pages while still running compiled JIT code.
    pub jit_compile_paused: bool,
    pub jit_epoch: u32,
    pub jit_kernel_epoch: u32,
    pub next_jit_epoch: u32,
    pub next_jit_kernel_epoch: u32,
    /// True whenever any non-global (`nG=1`) TTBR1 mapping has been loaded since the last `TLBI ALL`.
    pub has_non_global_kernel_tlb: bool,
    /// True whenever any global (`nG=0`) TTBR0 mapping has been loaded since the last `TLBI ALL`.
    pub has_global_user_tlb: bool,
    /// Cached multi-page block mappings `(block_shift, block_base, is_global)` present in active
    /// or banked TLBs so `TLBI VA` on an uncached base address still evicts sibling entries.
    pub cached_tlb_blocks: Vec<(u8, u64, bool)>,
    /// Set when `cached_tlb_blocks` exceeds its bounded cap (forces `flush_tlb_all()` on `TLBI VA`).
    pub cached_tlb_blocks_overflow: bool,
    pub asid_banks: Vec<AsidTlbBank>,
    pub local_jit_smc_epoch: u64,
    pub jit_hot_threshold: u16,
    /// 1 bit per 4 KiB physical RAM page indicating compiled JIT code presence (for SMC & IC IVAU).
    pub jit_code_bitmap: Vec<u64>,
    /// Wasm `__indirect_function_table` slot per 4 KiB physical RAM page (0 = not compiled).
    pub jit_page_slots: Vec<u32>,
    /// Per-compiled-page 1024-entry immutable slot table (`pc_off >> 2` -> Wasm table slot).
    pub jit_entry_slots: Vec<Option<Box<[u32; 1024]>>>,
    /// TLB VA pages (`va & !tlb_page_mask`) with live entries in `jit_chain` (for targeted `TLBI VA`).
    pub jit_va_live: HashSet<u64>,
    /// Direct-mapped per-entry PA heat counter table `(pa >> 2, hit_count)`.
    pub jit_entry_heat: Vec<(u32, u16)>,
    /// Multi-page region dependency table: `root_p4k -> [(va_delta, dep_pa_4k)]`.
    pub jit_region_deps: HashMap<usize, Vec<(i32, u64)>>,
    /// Reverse index for SMC/DMA invalidation: `dep_p4k -> [root_p4k]`.
    pub jit_dep_to_roots: HashMap<usize, Vec<usize>>,
    /// Expected 64-bit content hashes of dependency pages (for DMA dirty verification).
    pub jit_dep_hashes: HashMap<usize, u64>,
    /// Reverse index for `TLBI VA`: `tlb_va_page -> [root_p4k]` so unmapping a member page
    /// triggers lazy re-verification of any multi-page region referencing it.
    pub jit_va_region_roots: HashMap<u64, Vec<usize>>,
    /// Multi-page regions whose member VA mappings need 20ns re-verification before next dispatch.
    pub jit_region_needs_verify: HashSet<usize>,
    /// Compiled guest virtual base address (`va & !0xFFF`) per 4 KiB physical RAM page (VA-alias guard).
    pub jit_page_vas: Vec<u64>,
    /// 64-bit content hash of each compiled 4 KiB physical RAM page (`0` = unhashed/test mock).
    /// Used by `verify_ic_all` on `IC IALLU` / `IC IALLUIS` to retain unchanged code pages.
    pub jit_page_hashes: Vec<u64>,
    /// Dense list of currently compiled 4 KiB page indices for O(compiled_pages) `IC IALLUIS` checks.
    pub jit_compiled_p4ks: Vec<usize>,
    /// Per-compiled-page 1024-bit entry offset bitmap (128 bytes allocated ONLY for compiled pages)
    /// so uncompiled mid-page offsets skip `sync_to_jit_state` + `call_indirect` in O(1) with 0 memcpy!
    pub jit_entry_bitmaps: Vec<Option<Box<[u64; 16]>>>,
    /// Hotness execution counter per 4 KiB physical RAM page (`u16::MAX` = queued, compiled, or no_jit).
    pub jit_hot_counts: Vec<u16>,
    /// Per-4K-page SMC invalidation count (thrash breaker: `> JIT_SMC_THRASH_LIMIT` -> permanent no_jit).
    pub jit_smc_counts: Vec<u8>,
    /// Per-4K-page miss-offset recompile counter (caps recompiles for extra entry points).
    pub jit_page_recompiles: Vec<u8>,
    /// Per-4K-page ASLR VA rebind counter (prevents concurrent dual-VA alias thrashing).
    pub jit_va_rebinds: Vec<u8>,
    /// Queue of `(pa_4k, va_4k, entry_off)` pages awaiting async JIT compilation.
    pub jit_compile_queue: VecDeque<(u64, u64, u32)>,
    /// Queue of invalidated 4 KiB PAs (`u64::MAX` = flush all) to recycle table slots in JS.
    pub jit_invalidations: VecDeque<u64>,

    // --- Runtime telemetry counters ---
    pub jit_blocks_compiled: u64,
    pub jit_insns_executed: u64,
    pub interp_insns_executed: u64,
    pub tlb_misses: u64,
    pub wfi_idle_count: u64,
    pub jit_invalidations_total: u64,
    /// Last `bus.dma_write_gen()` verified by `verify_ic_all` (avoids redundant O(N) CRC32 scans).
    pub last_ic_verified_dma_gen: u64,
}

impl Default for Cpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Cpu {
    pub fn new() -> Self {
        Self {
            x: [0; 31],
            sp_el0: 0,
            sp_el1: 0,
            pc: 0,
            pstate: PSTATE_EL1H_MASKED,
            v: [0; 32],
            fpcr: 0,
            fpsr: 0,
            sys: SysRegs::new(),
            timer: GenericTimer::new(),
            excl: ExclusiveMonitor::default(),
            excl_pa: 0,
            excl_size: 0,
            excl_is_pair: false,
            excl_expected_lo: 0,
            excl_expected_hi: 0,
            excl_stripe_gen: 0,
            vcpu_id: 0,
            local_tlb_epoch: 0,
            pending_tlbi_ish: false,
            pending_tlbi_epoch: 0,
            fast_tlb: Box::new([FastTlbEntry::empty(); TLB_SIZE]),
            tlb_aux: Box::new([TlbAux::empty(); TLB_SIZE]),
            non_global_tlb_mask: [0; TLB_SIZE / 64],
            tlb_gen: 1,
            tlb_gen_shifted: 1 << 8,
            tlb_page_shift: 12,
            tlb_page_size: 4096,
            tlb_page_mask: 0xFFF,
            last_ram_base_ptr: 0,
            last_ram_base: 0,
            fetch_va_page: u64::MAX,
            fetch_pa_page: 0,
            fetch_page_mask: 0xFFF,
            fetch_ram_off: usize::MAX,
            fetch_gen: 0,
            fetch_el: 0xFF,
            insn_count: 0,
            halt_reason: None,
            wfi_waiting: false,
            next_timer_deadline_ns: None,
            console_rx_wake_budget: 0,
            stop_on_undef: false,
            unknown_sysregs: Vec::new(),
            undef_log: Vec::new(),
            jit_state: Box::new(JitCpuState::new()),
            jit_chain: vec![JitChainEntry::empty(); JIT_CHAIN_SIZE].into_boxed_slice(),
            jit_enabled: false,
            jit_compile_paused: false,
            jit_epoch: 1,
            jit_kernel_epoch: 0x8000_0001,
            next_jit_epoch: 2,
            next_jit_kernel_epoch: 0x8000_0002,
            has_non_global_kernel_tlb: false,
            has_global_user_tlb: false,
            cached_tlb_blocks: Vec::new(),
            cached_tlb_blocks_overflow: false,
            asid_banks: Vec::new(),
            local_jit_smc_epoch: 1,
            jit_hot_threshold: JIT_DEFAULT_HOT_THRESHOLD as u16,
            jit_code_bitmap: Vec::new(),
            jit_page_slots: Vec::new(),
            jit_entry_slots: Vec::new(),
            jit_va_live: HashSet::new(),
            jit_entry_heat: Vec::new(),
            jit_region_deps: HashMap::new(),
            jit_dep_to_roots: HashMap::new(),
            jit_dep_hashes: HashMap::new(),
            jit_va_region_roots: HashMap::new(),
            jit_region_needs_verify: HashSet::new(),
            jit_page_vas: Vec::new(),
            jit_page_hashes: Vec::new(),
            jit_compiled_p4ks: Vec::new(),
            jit_entry_bitmaps: Vec::new(),
            jit_hot_counts: Vec::new(),
            jit_smc_counts: Vec::new(),
            jit_page_recompiles: Vec::new(),
            jit_va_rebinds: Vec::new(),
            jit_compile_queue: VecDeque::new(),
            jit_invalidations: VecDeque::new(),
            jit_blocks_compiled: 0,
            jit_insns_executed: 0,
            interp_insns_executed: 0,
            tlb_misses: 0,
            wfi_idle_count: 0,
            jit_invalidations_total: 0,
            last_ic_verified_dma_gen: u64::MAX,
        }
    }

    /// Configure vCPU0 for standard ARM64 Linux/Darwin boot protocol.
    pub fn reset_boot(&mut self, entry_pc: u64, fdt_gpa: u64) {
        self.reset_secondary(0, entry_pc, fdt_gpa);
    }

    /// Configure vCPU `vcpu_id` for boot or `PSCI_CPU_ON` entry:
    /// EL1h, DAIF masked, MMU disabled, `PC = entry_pc`, `X0 = context_id`,
    /// `MPIDR_EL1 = 0x8000_0000 | vcpu_id`.
    pub fn reset_secondary(&mut self, vcpu_id: u32, entry_pc: u64, context_id: u64) {
        self.vcpu_id = vcpu_id;
        self.x = [0; 31];
        self.x[0] = context_id;
        self.sp_el0 = 0;
        self.sp_el1 = 0;
        self.pc = entry_pc;
        self.pstate = PSTATE_EL1H_MASKED;
        self.v = [0; 32];
        self.fpcr = 0;
        self.fpsr = 0;
        self.sys = SysRegs::new();
        self.sys.mpidr_el1 = 0x8000_0000 | (vcpu_id as u64);
        self.timer = GenericTimer::new();
        self.excl = ExclusiveMonitor::default();
        self.excl_pa = 0;
        self.excl_size = 0;
        self.excl_is_pair = false;
        self.excl_expected_lo = 0;
        self.excl_expected_hi = 0;
        self.excl_stripe_gen = 0;
        self.pending_tlbi_ish = false;
        self.pending_tlbi_epoch = 0;
        self.tlb_page_shift = 12;
        self.tlb_page_size = 4096;
        self.tlb_page_mask = 0xFFF;
        self.fetch_page_mask = 0xFFF;
        self.flush_tlb_all();
        if vcpu_id == 0 {
            self.invalidate_ic_all();
        } else {
            self.invalidate_fetch_cache();
            self.bump_jit_epoch();
        }
        self.insn_count = 0;
        self.halt_reason = None;
        self.wfi_waiting = false;
        self.next_timer_deadline_ns = None;
        self.console_rx_wake_budget = 0;
        self.unknown_sysregs.clear();
        self.undef_log.clear();
    }

    #[inline(always)]
    pub fn current_el(&self) -> u8 {
        ((self.pstate >> 2) & 0x3) as u8
    }

    #[inline(always)]
    pub fn sp_sel(&self) -> bool {
        (self.pstate & PSTATE_SP_SEL) != 0
    }

    #[inline(always)]
    pub fn read_sp(&self) -> u64 {
        if self.current_el() == 0 || !self.sp_sel() {
            self.sp_el0
        } else {
            self.sp_el1
        }
    }

    #[inline(always)]
    pub fn write_sp(&mut self, val: u64) {
        if self.current_el() == 0 || !self.sp_sel() {
            self.sp_el0 = val;
        } else {
            self.sp_el1 = val;
        }
    }

    #[inline(always)]
    pub fn reg(&self, idx: u32) -> u64 {
        if idx == 31 {
            0
        } else {
            self.x[idx as usize]
        }
    }

    #[inline(always)]
    pub fn set_reg(&mut self, idx: u32, val: u64) {
        if idx < 31 {
            self.x[idx as usize] = val;
        }
    }

    #[inline(always)]
    pub fn reg_sp(&self, idx: u32) -> u64 {
        if idx == 31 {
            self.read_sp()
        } else {
            self.x[idx as usize]
        }
    }

    #[inline(always)]
    pub fn set_reg_sp(&mut self, idx: u32, val: u64) {
        if idx == 31 {
            self.write_sp(val);
        } else {
            self.x[idx as usize] = val;
        }
    }

    #[inline(always)]
    pub fn flag_n(&self) -> bool {
        (self.pstate & PSTATE_N) != 0
    }
    #[inline(always)]
    pub fn flag_z(&self) -> bool {
        (self.pstate & PSTATE_Z) != 0
    }
    #[inline(always)]
    pub fn flag_c(&self) -> bool {
        (self.pstate & PSTATE_C) != 0
    }
    #[inline(always)]
    pub fn flag_v(&self) -> bool {
        (self.pstate & PSTATE_V) != 0
    }

    #[inline(always)]
    pub fn set_nzcv(&mut self, n: bool, z: bool, c: bool, v: bool) {
        let mut flags = 0u64;
        if n {
            flags |= PSTATE_N;
        }
        if z {
            flags |= PSTATE_Z;
        }
        if c {
            flags |= PSTATE_C;
        }
        if v {
            flags |= PSTATE_V;
        }
        self.pstate = (self.pstate & !0xF000_0000) | flags;
    }

    #[inline(always)]
    pub fn eval_cond(&self, cond: u32) -> bool {
        let base = match cond >> 1 {
            0 => self.flag_z(),                                      // EQ / NE
            1 => self.flag_c(),                                      // CS / CC
            2 => self.flag_n(),                                      // MI / PL
            3 => self.flag_v(),                                      // VS / VC
            4 => self.flag_c() && !self.flag_z(),                    // HI / LS
            5 => self.flag_n() == self.flag_v(),                     // GE / LT
            6 => !self.flag_z() && (self.flag_n() == self.flag_v()), // GT / LE
            _ => true,                                               // AL / NV
        };
        if (cond & 1) != 0 && (cond & 0xE) != 0xE {
            !base
        } else {
            base
        }
    }

    #[inline(always)]
    pub fn mmu_enabled(&self) -> bool {
        (self.sys.sctlr_el1 & 1) != 0
    }

    /// Compile-time architectural `FEAT_PAuth` activity flag.
    /// `ID_AA64ISAR1_EL1.{APA,API,GPA,GPI}` are currently 0 (direct PAuth pass-through), so
    /// `SCTLR_EL1.{EnIA,EnIB,EnDA,EnDB}` do not sign or authenticate pointers.
    pub const PAUTH_ACTIVE: bool = false;

    /// Returns true if architectural pointer authentication (`FEAT_PAuth`) is active for the guest.
    #[inline(always)]
    pub const fn pauth_active(&self) -> bool {
        Self::PAUTH_ACTIVE
    }

    #[inline(always)]
    pub fn active_asid(&self) -> u16 {
        if (self.sys.tcr_el1 & (1 << 22)) != 0 {
            (self.sys.ttbr1_el1 >> 48) as u16
        } else {
            (self.sys.ttbr0_el1 >> 48) as u16
        }
    }

    #[inline]
    pub fn update_tlb_granule(&mut self) {
        let shift = mmu::compute_tlb_page_shift(self.sys.tcr_el1);
        self.tlb_page_shift = shift;
        self.tlb_page_size = 1usize << shift;
        self.tlb_page_mask = (self.tlb_page_size as u64) - 1;
        self.fetch_page_mask = self.tlb_page_mask;
    }

    #[inline(always)]
    pub fn set_non_global_tlb_slot(&mut self, idx: usize, is_non_global: bool) {
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        if is_non_global {
            self.non_global_tlb_mask[word] |= bit;
        } else {
            self.non_global_tlb_mask[word] &= !bit;
        }
    }

    #[inline]
    fn alloc_jit_epoch(&mut self) -> u32 {
        let ep = self.next_jit_epoch;
        if ep == 0 || ep >= 0x7FFF_FFFF {
            for e in self.jit_chain.iter_mut() {
                *e = JitChainEntry::empty();
            }
            self.jit_va_live.clear();
            let mut next = 1u32;
            for bank in self.asid_banks.iter_mut() {
                bank.jit_epoch = next;
                next += 1;
            }
            self.jit_epoch = next;
            self.next_jit_epoch = next + 2;
            return next + 1;
        }
        self.next_jit_epoch = ep.wrapping_add(1);
        ep
    }

    #[inline]
    fn alloc_jit_kernel_epoch(&mut self) -> u32 {
        let ep = self.next_jit_kernel_epoch;
        if ep < 0x8000_0001 || ep == u32::MAX {
            for e in self.jit_chain.iter_mut() {
                *e = JitChainEntry::empty();
            }
            self.jit_va_live.clear();
            self.jit_kernel_epoch = 0x8000_0001;
            self.next_jit_kernel_epoch = 0x8000_0003;
            return 0x8000_0002;
        }
        self.next_jit_kernel_epoch = ep.wrapping_add(1);
        ep
    }

    #[inline(always)]
    pub fn jit_epoch_for_va(&self, va: u64) -> u32 {
        if ((va >> 55) & 1) != 0 {
            self.jit_kernel_epoch
        } else {
            self.jit_epoch
        }
    }

    #[inline]
    pub fn bump_jit_epoch(&mut self) {
        self.jit_va_live.clear();
        self.jit_epoch = self.alloc_jit_epoch();
        self.jit_kernel_epoch = self.alloc_jit_kernel_epoch();
        for i in 0..self.asid_banks.len() {
            let ep = self.alloc_jit_epoch();
            self.asid_banks[i].jit_epoch = ep;
        }
    }

    /// Increment per-entry PA heat counter; returns `true` when `pa` reaches `jit_hot_threshold`.
    #[inline]
    fn bump_entry_heat(&mut self, pa: u64) -> bool {
        if self.jit_entry_heat.is_empty() {
            return false;
        }
        let key = (pa >> 2) as u32;
        let idx = ((key ^ (key >> 16)) as usize) & JIT_ENTRY_HEAT_MASK;
        let slot = &mut self.jit_entry_heat[idx];
        if slot.0 != key {
            if slot.1 > 1 {
                slot.1 >>= 1;
                return false;
            }
            *slot = (key, 0);
        }
        slot.1 = slot.1.saturating_add(1);
        if slot.1 >= self.jit_hot_threshold {
            slot.1 = 0;
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn invalidate_fetch_cache(&mut self) {
        self.fetch_gen = 0;
        self.fetch_va_page = u64::MAX;
        self.fetch_pa_page = 0;
        self.fetch_ram_off = usize::MAX;
    }

    #[inline]
    pub fn flush_tlb_all(&mut self) {
        self.asid_banks.clear();
        self.tlb_gen = self.tlb_gen.wrapping_add(1);
        if self.tlb_gen == 0 || self.tlb_gen > FAST_TLB_MAX_GEN {
            for e in self.fast_tlb.iter_mut() {
                *e = FastTlbEntry::empty();
            }
            for a in self.tlb_aux.iter_mut() {
                *a = TlbAux::empty();
            }
            self.tlb_gen = 1;
        }
        self.tlb_gen_shifted = self.tlb_gen << 8;
        self.non_global_tlb_mask = [0; TLB_SIZE / 64];
        self.has_non_global_kernel_tlb = false;
        self.has_global_user_tlb = false;
        self.cached_tlb_blocks.clear();
        self.cached_tlb_blocks_overflow = false;
        self.invalidate_fetch_cache();
        self.bump_jit_epoch();
    }

    /// Record a cached multi-page block mapping `(block_shift, va_page, is_global)` so
    /// `flush_tlb_va` can evict sibling sub-entries even if the exact invalidated VA page
    /// was never cached, while avoiding full-span bank scans for non-global user blocks.
    #[inline]
    pub fn note_tlb_block(&mut self, block_shift: u8, va_page: u64, is_global: bool) {
        if block_shift == 0 || (block_shift as u32) >= 64 || self.cached_tlb_blocks_overflow {
            return;
        }
        let bmask = (1u64 << block_shift) - 1;
        let block_base = va_page & !bmask;
        for entry in self.cached_tlb_blocks.iter_mut() {
            if entry.0 == block_shift && entry.1 == block_base {
                entry.2 |= is_global;
                return;
            }
        }
        if self.cached_tlb_blocks.len() >= 64 {
            self.cached_tlb_blocks_overflow = true;
            return;
        }
        self.cached_tlb_blocks.push((block_shift, block_base, is_global));
    }

    /// Targeted VA invalidation (`TLBI VAE1*`, `VAAE1*`, `VALE1*`, `VAALE1*`).
    /// Preserves all unrelated global kernel `TTBR1` and user `TTBR0` TLB entries.
    #[inline]
    pub fn flush_tlb_va(&mut self, raw_va: u64, asid: Option<u16>) {
        if self.cached_tlb_blocks_overflow {
            self.flush_tlb_all();
            return;
        }
        let va = mmu::untag_va(self.sys.tcr_el1, raw_va, false);
        let page_shift = self.tlb_page_shift;
        let page_mask = (1u64 << page_shift) - 1;
        let va_page = va & !page_mask;
        let idx = ((va >> page_shift) as usize) & TLB_MASK;
        let is_global_va = ((va >> 55) & 1) != 0;
        let active_asid = self.active_asid();
        let aux = self.tlb_aux[idx];

        let (mut matched_block_shift, mut block_is_global) =
            if aux.gen == self.tlb_gen && aux.va_page == va_page {
                (aux.block_shift, aux.global)
            } else {
                (0, false)
            };
        for &(bshift, bbase, bglobal) in &self.cached_tlb_blocks {
            if (bshift as u32) > page_shift && (bshift as u32) < 64 {
                let bmask = (1u64 << bshift) - 1;
                if (va & !bmask) == bbase {
                    if bshift > matched_block_shift {
                        matched_block_shift = bshift;
                    }
                    block_is_global |= bglobal;
                }
            }
        }

        if (matched_block_shift as u32) > page_shift && (matched_block_shift as u32) < 64 {
            // Multi-page block mapping unmap: evict only entries inside this block's VA span
            // instead of flushing all unrelated kernel/user TLB entries and ASID banks.
            let bmask = (1u64 << matched_block_shift) - 1;
            let block_base = va & !bmask;
            let span_pages = (1usize << (matched_block_shift as u32 - page_shift)).min(TLB_SIZE);
            let start_idx = ((block_base >> page_shift) as usize) & TLB_MASK;
            let mut evicted_active = false;
            let mut any_block_entry_survived = false;
            for off_i in 0..span_pages {
                let sidx = (start_idx + off_i) & TLB_MASK;
                let a = self.tlb_aux[sidx];
                if a.gen == self.tlb_gen && (a.va_page & !bmask) == block_base {
                    let matches = match asid {
                        None => true,
                        Some(target_asid) => a.global || a.asid == target_asid,
                    };
                    if matches {
                        self.fast_tlb[sidx] = FastTlbEntry::empty();
                        self.tlb_aux[sidx] = TlbAux::empty();
                        self.set_non_global_tlb_slot(sidx, false);
                        evicted_active = true;
                    } else {
                        any_block_entry_survived = true;
                    }
                }
            }
            if !self.jit_va_region_roots.is_empty() {
                let mut covered_vas: Vec<u64> = Vec::new();
                for &v in self.jit_va_region_roots.keys() {
                    if (v & !bmask) == block_base {
                        covered_vas.push(v);
                    }
                }
                for v in covered_vas {
                    if let Some(roots) = self.jit_va_region_roots.remove(&v) {
                        for root_p4k in roots {
                            self.jit_region_needs_verify.insert(root_p4k);
                        }
                    }
                }
            }
            if self.jit_enabled {
                if is_global_va {
                    self.jit_kernel_epoch = self.alloc_jit_kernel_epoch();
                } else if asid.is_none()
                    || asid == Some(active_asid)
                    || evicted_active
                    || self.has_global_user_tlb
                {
                    self.jit_epoch = self.alloc_jit_epoch();
                }
            }
            for i in 0..self.asid_banks.len() {
                let bank_asid_matches = is_global_va
                    || match asid {
                        None => true,
                        Some(target_asid) => self.asid_banks[i].asid == target_asid,
                    };
                let mut evicted_in_bank = false;
                let (scan_start, scan_len) = if bank_asid_matches || block_is_global {
                    (start_idx, span_pages)
                } else {
                    (idx, 1)
                };
                for off_i in 0..scan_len {
                    let sidx = (scan_start + off_i) & TLB_MASK;
                    let a = self.asid_banks[i].tlb_aux[sidx];
                    if a.gen == self.asid_banks[i].tlb_gen && (a.va_page & !bmask) == block_base {
                        let matches = match asid {
                            None => true,
                            Some(target_asid) => a.global || a.asid == target_asid,
                        };
                        if matches {
                            self.asid_banks[i].fast_tlb[sidx] = FastTlbEntry::empty();
                            self.asid_banks[i].tlb_aux[sidx] = TlbAux::empty();
                            self.asid_banks[i].non_global_tlb_mask[sidx >> 6] &=
                                !(1u64 << (sidx & 63));
                            evicted_in_bank = true;
                        } else {
                            any_block_entry_survived = true;
                        }
                    }
                }
                if !bank_asid_matches && !block_is_global {
                    // Other non-matching banks may still hold non-global sub-entries of this block.
                    any_block_entry_survived = true;
                }
                if self.jit_enabled
                    && !is_global_va
                    && (bank_asid_matches || evicted_in_bank || self.has_global_user_tlb)
                {
                    let ep = self.alloc_jit_epoch();
                    self.asid_banks[i].jit_epoch = ep;
                }
            }
            if asid.is_none() || !any_block_entry_survived {
                self.cached_tlb_blocks.retain(|&(bs, bb, _)| {
                    !(bs <= matched_block_shift && (bb & !bmask) == block_base)
                });
            }
            if (self.fetch_va_page & !bmask) == block_base {
                self.invalidate_fetch_cache();
            }
            return;
        }

        let mut evicted_active = false;
        if aux.gen == self.tlb_gen && aux.va_page == va_page {
            let matches = match asid {
                None => true,
                Some(target_asid) => aux.global || aux.asid == target_asid,
            };
            if matches {
                self.fast_tlb[idx] = FastTlbEntry::empty();
                self.tlb_aux[idx] = TlbAux::empty();
                self.set_non_global_tlb_slot(idx, false);
                evicted_active = true;
            }
        }
        // If `va_page` belongs to any multi-page region, mark those regions for lazy re-verification
        // (preserving compiled TurboFan Wasm across process teardown / ASLR slides!).
        if let Some(roots) = self.jit_va_region_roots.remove(&va_page) {
            for root_p4k in roots {
                self.jit_region_needs_verify.insert(root_p4k);
            }
        }
        // Only bump the matching address-space half's `jit_epoch` when `va_page` has live chain entries!
        let va_has_live_jit = self.jit_enabled && self.jit_va_live.contains(&va_page);
        if va_has_live_jit {
            if is_global_va {
                self.jit_kernel_epoch = self.alloc_jit_kernel_epoch();
            } else if asid.is_none()
                || asid == Some(active_asid)
                || evicted_active
                || self.has_global_user_tlb
            {
                self.jit_epoch = self.alloc_jit_epoch();
            }
        }
        // Propagate targeted VA invalidation to all saved ASID banks (always checking global
        // entries across every bank, including global TTBR0 mappings, per ARMv8 TLBI VAE1 semantics).
        let mut drop_all_banks = false;
        for i in 0..self.asid_banks.len() {
            let bank_asid_matches = is_global_va
                || match asid {
                    None => true,
                    Some(target_asid) => self.asid_banks[i].asid == target_asid,
                };
            let mut evicted_in_bank = false;
            let b_aux = self.asid_banks[i].tlb_aux[idx];
            if b_aux.gen == self.asid_banks[i].tlb_gen && b_aux.va_page == va_page {
                let entry_matches = match asid {
                    None => true,
                    Some(target_asid) => b_aux.global || b_aux.asid == target_asid,
                };
                if entry_matches {
                    if b_aux.block_shift > 0 {
                        drop_all_banks = true;
                        break;
                    }
                    self.asid_banks[i].fast_tlb[idx] = FastTlbEntry::empty();
                    self.asid_banks[i].tlb_aux[idx] = TlbAux::empty();
                    self.asid_banks[i].non_global_tlb_mask[idx >> 6] &= !(1u64 << (idx & 63));
                    evicted_in_bank = true;
                }
            }
            if va_has_live_jit
                && !is_global_va
                && (bank_asid_matches || evicted_in_bank || self.has_global_user_tlb)
            {
                let ep = self.alloc_jit_epoch();
                self.asid_banks[i].jit_epoch = ep;
            }
        }
        if va_has_live_jit && (is_global_va || asid.is_none()) {
            self.jit_va_live.remove(&va_page);
        }
        if drop_all_banks {
            self.asid_banks.clear();
        }
        if self.fetch_va_page == va_page {
            self.invalidate_fetch_cache();
        }
    }

    /// Apply a granular cross-vCPU TLB / IC shootdown operation locally.
    pub fn apply_tlb_shootdown_op(&mut self, op: crate::TlbShootdownOp, ram_base: u64) {
        match op {
            crate::TlbShootdownOp::All => self.flush_tlb_all(),
            crate::TlbShootdownOp::Asid(asid) => self.flush_tlb_asid(asid),
            crate::TlbShootdownOp::Va { va, asid } => self.flush_tlb_va(va, asid),
            crate::TlbShootdownOp::IcSync => self.invalidate_fetch_cache(),
            crate::TlbShootdownOp::ProtectPa(pa_4k) => self.protect_pa_in_fast_tlb(pa_4k, ram_base),
        }
    }

    /// Mark any active or banked Fast-TLB entry covering 4 KiB physical page `pa_4k` with
    /// `FAST_TLB_FLAG_HAS_JIT_CODE` so subsequent stores trap to SMC invalidation.
    pub fn protect_pa_in_fast_tlb(&mut self, pa_4k: u64, ram_base: u64) {
        let Some(off) = pa_4k.checked_sub(ram_base) else {
            return;
        };
        let pa_tlb_page = pa_4k & !self.tlb_page_mask;
        let target_ram_off = (pa_tlb_page - ram_base) as usize;
        let _ = off;
        for idx in 0..TLB_SIZE {
            let aux = self.tlb_aux[idx];
            if aux.gen == self.tlb_gen && aux.ram_off == target_ram_off {
                self.fast_tlb[idx].meta |= FAST_TLB_FLAG_HAS_JIT_CODE;
            }
        }
        for bank in self.asid_banks.iter_mut() {
            for idx in 0..TLB_SIZE {
                let aux = bank.tlb_aux[idx];
                if aux.gen == bank.tlb_gen && aux.ram_off == target_ram_off {
                    bank.fast_tlb[idx].meta |= FAST_TLB_FLAG_HAS_JIT_CODE;
                }
            }
        }
    }

    /// Targeted ASID invalidation (`TLBI ASIDE1*`).
    /// Invalidates ONLY non-global entries matching `target_asid`, leaving global kernel entries hot.
    pub fn flush_tlb_asid(&mut self, target_asid: u16) {
        let active_asid = self.active_asid();
        if active_asid == target_asid {
            let mut evicted_kernel_ng = false;
            for (word_idx, word) in self.non_global_tlb_mask.iter_mut().enumerate() {
                let mut bits = *word;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let idx = (word_idx << 6) | bit;
                    let aux = self.tlb_aux[idx];
                    if aux.gen != self.tlb_gen {
                        *word &= !(1u64 << bit);
                        continue;
                    }
                    if !aux.global && aux.asid == target_asid {
                        if (aux.va_page >> 55) != 0 {
                            evicted_kernel_ng = true;
                        }
                        self.fast_tlb[idx] = FastTlbEntry::empty();
                        self.tlb_aux[idx] = TlbAux::empty();
                        *word &= !(1u64 << bit);
                    }
                }
            }
            self.invalidate_fetch_cache();
            if self.jit_enabled {
                self.jit_epoch = self.alloc_jit_epoch();
                if self.has_non_global_kernel_tlb || evicted_kernel_ng {
                    self.jit_kernel_epoch = self.alloc_jit_kernel_epoch();
                }
            }
        } else if self.jit_enabled && self.has_non_global_kernel_tlb {
            self.jit_kernel_epoch = self.alloc_jit_kernel_epoch();
        }
        // Evict any cached inactive bank for `target_asid` so stale entries can never be restored.
        self.asid_banks.retain(|b| b.asid != target_asid);
    }

    /// Switch `TTBR0_EL1` between address spaces using per-ASID TLB + `jit_chain` banks so
    /// KPTI `user <-> kernel_pmap` transitions preserve both TLB entries and inline JIT chains.
    pub fn switch_ttbr0(&mut self, old: u64, new: u64) {
        if old == new {
            return;
        }
        if (self.sys.tcr_el1 & (1 << 22)) != 0 {
            self.flush_tlb_all();
            return;
        }
        let old_asid = (old >> 48) as u16;
        let new_asid = (new >> 48) as u16;
        if old_asid == new_asid {
            self.flush_tlb_all();
            return;
        }
        self.invalidate_fetch_cache();
        if self.jit_enabled && self.has_non_global_kernel_tlb {
            self.jit_kernel_epoch = self.alloc_jit_kernel_epoch();
        }
        let old_baddr = old & 0x0000_FFFF_FFFF_FFFF;
        let new_baddr = new & 0x0000_FFFF_FFFF_FFFF;

        // Fast hit: exact `(new_asid, new_baddr)` already cached in an inactive bank.
        if let Some(pos) = self
            .asid_banks
            .iter()
            .position(|b| b.asid == new_asid && b.baddr == new_baddr)
        {
            let mut bank = self.asid_banks.remove(pos);
            core::mem::swap(&mut self.fast_tlb, &mut bank.fast_tlb);
            core::mem::swap(&mut self.tlb_aux, &mut bank.tlb_aux);
            core::mem::swap(&mut self.non_global_tlb_mask, &mut bank.non_global_tlb_mask);
            core::mem::swap(&mut self.tlb_gen, &mut bank.tlb_gen);
            core::mem::swap(&mut self.jit_epoch, &mut bank.jit_epoch);
            self.tlb_gen_shifted = self.tlb_gen << 8;
            bank.asid = old_asid;
            bank.baddr = old_baddr;
            self.asid_banks.push(bank);
            return;
        }

        // Reuse an existing stale bank for `new_asid`, or evict the LRU bank when at capacity.
        let reuse_pos = self
            .asid_banks
            .iter()
            .position(|b| b.asid == new_asid)
            .or(if self.asid_banks.len() >= MAX_SAVED_ASID_BANKS {
                Some(0)
            } else {
                None
            });

        if let Some(pos) = reuse_pos {
            let mut bank = self.asid_banks.remove(pos);
            for word_idx in 0..bank.non_global_tlb_mask.len() {
                let mut bits = bank.non_global_tlb_mask[word_idx];
                if bits == 0 {
                    continue;
                }
                bank.non_global_tlb_mask[word_idx] = 0;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let idx = (word_idx << 6) | bit;
                    bank.fast_tlb[idx] = FastTlbEntry::empty();
                    bank.tlb_aux[idx] = TlbAux::empty();
                }
            }
            bank.jit_epoch = self.alloc_jit_epoch();
            core::mem::swap(&mut self.fast_tlb, &mut bank.fast_tlb);
            core::mem::swap(&mut self.tlb_aux, &mut bank.tlb_aux);
            core::mem::swap(&mut self.non_global_tlb_mask, &mut bank.non_global_tlb_mask);
            core::mem::swap(&mut self.tlb_gen, &mut bank.tlb_gen);
            core::mem::swap(&mut self.jit_epoch, &mut bank.jit_epoch);
            self.tlb_gen_shifted = self.tlb_gen << 8;
            bank.asid = old_asid;
            bank.baddr = old_baddr;
            self.asid_banks.push(bank);
        } else {
            // Cold ASID bank: inherit active global kernel TTBR1 TLB entries so newly scheduled
            // processes avoid a cold kernel TLB miss storm, while clearing non-global TTBR0 slots.
            let new_epoch = self.alloc_jit_epoch();
            let mut inherited_fast = self.fast_tlb.clone();
            let mut inherited_aux = self.tlb_aux.clone();
            for (word_idx, &word) in self.non_global_tlb_mask.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let idx = (word_idx << 6) | bit;
                    inherited_fast[idx] = FastTlbEntry::empty();
                    inherited_aux[idx] = TlbAux::empty();
                }
            }
            let mut bank = AsidTlbBank {
                asid: old_asid,
                baddr: old_baddr,
                tlb_gen: self.tlb_gen,
                jit_epoch: new_epoch,
                fast_tlb: inherited_fast,
                tlb_aux: inherited_aux,
                non_global_tlb_mask: [0; TLB_SIZE / 64],
            };
            core::mem::swap(&mut self.fast_tlb, &mut bank.fast_tlb);
            core::mem::swap(&mut self.tlb_aux, &mut bank.tlb_aux);
            core::mem::swap(&mut self.non_global_tlb_mask, &mut bank.non_global_tlb_mask);
            core::mem::swap(&mut self.tlb_gen, &mut bank.tlb_gen);
            core::mem::swap(&mut self.jit_epoch, &mut bank.jit_epoch);
            self.tlb_gen_shifted = self.tlb_gen << 8;
            self.asid_banks.push(bank);
        }
    }

    /// Invalidate all non-global TLB entries on `TTBR0_EL1` ASID switch while keeping
    /// global kernel `TTBR1` entries hot in `FastTlbEntry`.
    pub fn flush_tlb_non_global(&mut self) {
        self.asid_banks.clear();
        for word_idx in 0..self.non_global_tlb_mask.len() {
            let mut bits = self.non_global_tlb_mask[word_idx];
            if bits == 0 {
                continue;
            }
            self.non_global_tlb_mask[word_idx] = 0;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let idx = (word_idx << 6) | bit;
                self.fast_tlb[idx] = FastTlbEntry::empty();
                self.tlb_aux[idx] = TlbAux::empty();
            }
        }
        if self.jit_enabled {
            self.jit_epoch = self.alloc_jit_epoch();
            if self.has_non_global_kernel_tlb {
                self.jit_kernel_epoch = self.alloc_jit_kernel_epoch();
            }
        }
    }

    // --- JIT code cache & SMC tracking ---

    /// Initialize per-4K-physical-page JIT metadata tables for `ram_bytes` of guest RAM.
    pub fn init_jit_for_ram(&mut self, ram_bytes: usize, hot_threshold: u32) {
        let num_4k = ram_bytes >> JIT_CODE_PAGE_SHIFT;
        self.jit_code_bitmap.clear();
        self.jit_code_bitmap.resize(num_4k.div_ceil(64), 0);
        self.jit_page_slots.clear();
        self.jit_page_slots.resize(num_4k, 0);
        self.jit_entry_slots.clear();
        self.jit_entry_slots.resize(num_4k, None);
        self.jit_va_live.clear();
        self.jit_entry_heat.clear();
        self.jit_entry_heat.resize(JIT_ENTRY_HEAT_SIZE, (0, 0));
        self.jit_region_deps.clear();
        self.jit_dep_to_roots.clear();
        self.jit_dep_hashes.clear();
        self.jit_va_region_roots.clear();
        self.jit_region_needs_verify.clear();
        self.jit_page_vas.clear();
        self.jit_page_vas.resize(num_4k, u64::MAX);
        self.jit_page_hashes.clear();
        self.jit_page_hashes.resize(num_4k, 0);
        self.jit_compiled_p4ks.clear();
        self.jit_entry_bitmaps.clear();
        self.jit_entry_bitmaps.resize(num_4k, None);
        self.jit_hot_counts.clear();
        self.jit_hot_counts.resize(num_4k, 0);
        self.jit_smc_counts.clear();
        self.jit_smc_counts.resize(num_4k, 0);
        self.jit_page_recompiles.clear();
        self.jit_page_recompiles.resize(num_4k, 0);
        self.jit_va_rebinds.clear();
        self.jit_va_rebinds.resize(num_4k, 0);
        self.jit_compile_queue.clear();
        self.jit_invalidations.clear();
        for e in self.jit_chain.iter_mut() {
            *e = JitChainEntry::empty();
        }
        for e in self.fast_tlb.iter_mut() {
            e.meta &= !FAST_TLB_FLAG_HAS_JIT_CODE;
        }
        for bank in self.asid_banks.iter_mut() {
            for e in bank.fast_tlb.iter_mut() {
                e.meta &= !FAST_TLB_FLAG_HAS_JIT_CODE;
            }
        }
        let clamped = if hot_threshold == 0 {
            JIT_DEFAULT_HOT_THRESHOLD
        } else {
            hot_threshold
        };
        self.jit_hot_threshold = clamped.clamp(1, (u16::MAX - 1) as u32) as u16;
        self.jit_enabled = true;
        self.bump_jit_epoch();
        self.invalidate_fetch_cache();
    }

    /// Returns true if ANY 4 KiB subpage within the `1 << page_shift` physical page at `pa_page`
    /// currently has compiled JIT code (checking both local CPU and shared SMP bitmap).
    #[inline(always)]
    pub fn pa_page_has_jit_code_with_bus<B: SystemBus>(
        &self,
        bus: &B,
        pa_page: u64,
        page_shift: u32,
    ) -> bool {
        let ram_base = bus.ram_base();
        if self.pa_page_has_jit_code(pa_page, page_shift, ram_base) {
            return true;
        }
        if let Some(shared) = bus.smp_shared() {
            return shared.pa_page_has_jit_code(pa_page, page_shift, ram_base);
        }
        false
    }

    /// Returns true if ANY 4 KiB subpage within the `1 << page_shift` physical page at `pa_page`
    /// currently has compiled JIT code locally.
    #[inline(always)]
    pub fn pa_page_has_jit_code(&self, pa_page: u64, page_shift: u32, ram_base: u64) -> bool {
        if self.jit_code_bitmap.is_empty() {
            return false;
        }
        let Some(off) = pa_page.checked_sub(ram_base) else {
            return false;
        };
        let start_4k = (off >> JIT_CODE_PAGE_SHIFT) as usize;
        let word = start_4k >> 6;
        if word >= self.jit_code_bitmap.len() {
            return false;
        }
        let count_4k = 1usize << page_shift.saturating_sub(JIT_CODE_PAGE_SHIFT);
        let mask = if count_4k >= 64 {
            u64::MAX
        } else {
            ((1u64 << count_4k) - 1) << (start_4k & 63)
        };
        (self.jit_code_bitmap[word] & mask) != 0
    }

    /// Register a compiled Wasm JIT page at physical 4 KiB page `pa` (with virtual base `va`)
    /// mapped to `__indirect_function_table` index `table_slot`, seeding `entry_offsets` into
    /// `jit_chain` using `jit_chain_index_pc` for zero-collision cross-page tail calls.
    pub fn register_jit_page_entries(
        &mut self,
        pa: u64,
        va: u64,
        table_slot: u32,
        entry_offsets: &[u32],
        ram_base: u64,
    ) -> Result<(), &'static str> {
        if table_slot == 0 {
            return Err("JIT table slot must be non-zero");
        }
        let Some(off) = pa.checked_sub(ram_base) else {
            return Err("JIT page PA below RAM base");
        };
        let p4k = (off >> JIT_CODE_PAGE_SHIFT) as usize;
        if p4k >= self.jit_page_slots.len() {
            return Err("JIT page PA out of guest RAM range");
        }

        let va_4k = va & !JIT_PAGE_MASK;
        let was_compiled = self.jit_page_slots[p4k] != 0;
        let same_addr_half = was_compiled && (((self.jit_page_vas[p4k] ^ va_4k) >> 55) & 1) == 0;
        let cross_half_change = was_compiled && !same_addr_half;
        self.jit_page_slots[p4k] = table_slot;
        self.jit_page_vas[p4k] = va_4k;
        self.jit_hot_counts[p4k] = 0;
        self.jit_code_bitmap[p4k >> 6] |= 1u64 << (p4k & 63);
        if !was_compiled {
            self.jit_blocks_compiled += 1;
            self.jit_compiled_p4ks.push(p4k);
        } else if cross_half_change {
            // Cross user/kernel address-space rebind: invalidate stale slots and bump epoch.
            self.bump_jit_epoch();
            if p4k < self.jit_page_recompiles.len() {
                self.jit_page_recompiles[p4k] = 0;
            }
        }

        if cross_half_change || self.jit_entry_slots[p4k].is_none() {
            self.jit_entry_slots[p4k] = Some(Box::new([0u32; 1024]));
            if p4k < self.jit_entry_bitmaps.len() {
                self.jit_entry_bitmaps[p4k] = Some(Box::new([0u64; 16]));
            }
        }
        let es = self.jit_entry_slots[p4k].as_mut().unwrap();
        let mut bits_opt = self.jit_entry_bitmaps.get_mut(p4k).and_then(|o| o.as_deref_mut());
        if entry_offsets.is_empty() {
            es.fill(table_slot);
            if let Some(bits) = bits_opt {
                bits.fill(u64::MAX);
            }
        } else {
            for &entry_off in entry_offsets {
                let aligned = (entry_off & JIT_INSN_MASK) as usize;
                let bit_idx = aligned >> 2;
                // Immutable per-entry slots: never overwrite an already-compiled entry's slot.
                if es[bit_idx] == 0 {
                    es[bit_idx] = table_slot;
                    if let Some(bits) = bits_opt.as_deref_mut() {
                        bits[bit_idx >> 6] |= 1u64 << (bit_idx & 63);
                    }
                }
            }
        }
        // Do NOT eagerly seed `self.jit_chain` here: async compilation and SMP broadcasts
        // frequently complete while a vCPU is executing a different ASID/process where `va`
        // may map to a completely different physical page. `step_batch_inner` and
        // `resolve_compiled_jit_target_fast` populate `jit_chain` lazily only after verifying
        // `va -> pa` in the active address space.

        // Mark FAST_TLB_FLAG_HAS_JIT_CODE on any active or banked TLB entry covering this PA
        // on first compilation of `pa` so future stores (including aliased writable VAs) trap
        // cleanly for SMC invalidation. Re-registrations for extra entry points on an already-
        // compiled page already have `jit_code_bitmap[p4k]` set and all TLB fills protected.
        if !was_compiled {
            let page_mask = (1u64 << self.tlb_page_shift) - 1;
            let tlb_pa_page = pa & !page_mask;
            for i in 0..TLB_SIZE {
                if self.tlb_aux[i].gen == self.tlb_gen
                    && self.tlb_aux[i].ram_off != usize::MAX
                    && self.tlb_aux[i].pa_page == tlb_pa_page
                {
                    self.fast_tlb[i].meta |= FAST_TLB_FLAG_HAS_JIT_CODE;
                }
            }
            for bank in self.asid_banks.iter_mut() {
                for i in 0..TLB_SIZE {
                    if bank.tlb_aux[i].gen == bank.tlb_gen
                        && bank.tlb_aux[i].ram_off != usize::MAX
                        && bank.tlb_aux[i].pa_page == tlb_pa_page
                    {
                        bank.fast_tlb[i].meta |= FAST_TLB_FLAG_HAS_JIT_CODE;
                    }
                }
            }
        }
        self.invalidate_fetch_cache();
        Ok(())
    }

    /// Register member dependency pages `(va_delta, dep_pa_4k, dep_hash)` for a compiled
    /// multi-page region rooted at `(root_pa, root_va)` so SMC, DMA, and `TLBI VA` on any
    /// member page stay 100% coherent.
    pub fn register_jit_region_deps(
        &mut self,
        root_pa: u64,
        root_va: u64,
        deps: &[(i32, u64, u64)],
        ram_base: u64,
    ) {
        if deps.is_empty() {
            return;
        }
        let Some(root_off) = root_pa.checked_sub(ram_base) else {
            return;
        };
        let root_p4k = (root_off >> JIT_CODE_PAGE_SHIFT) as usize;
        let root_va_4k = root_va & !JIT_PAGE_MASK;
        let tlb_mask = self.tlb_page_mask;
        let entry = self.jit_region_deps.entry(root_p4k).or_default();

        for &(delta, dep_pa, dep_hash) in deps {
            let dep_pa_4k = dep_pa & !JIT_PAGE_MASK;
            let Some(dep_off) = dep_pa_4k.checked_sub(ram_base) else {
                continue;
            };
            let dep_p4k = (dep_off >> JIT_CODE_PAGE_SHIFT) as usize;
            if dep_p4k >= self.jit_page_slots.len() {
                continue;
            }
            if !entry.iter().any(|&(d, p)| d == delta && p == dep_pa_4k) {
                entry.push((delta, dep_pa_4k));
            }
            let roots = self.jit_dep_to_roots.entry(dep_p4k).or_default();
            if !roots.contains(&root_p4k) {
                roots.push(root_p4k);
            }
            if dep_hash != 0 {
                self.jit_dep_hashes.insert(dep_p4k, dep_hash);
            }
            // Mark `jit_code_bitmap` and `FAST_TLB_FLAG_HAS_JIT_CODE` on `dep_pa_4k` so stores trap!
            self.jit_code_bitmap[dep_p4k >> 6] |= 1u64 << (dep_p4k & 63);
            let tlb_pa_page = dep_pa_4k & !tlb_mask;
            for i in 0..TLB_SIZE {
                if self.tlb_aux[i].gen == self.tlb_gen
                    && self.tlb_aux[i].ram_off != usize::MAX
                    && self.tlb_aux[i].pa_page == tlb_pa_page
                {
                    self.fast_tlb[i].meta |= FAST_TLB_FLAG_HAS_JIT_CODE;
                }
            }
            for bank in self.asid_banks.iter_mut() {
                for i in 0..TLB_SIZE {
                    if bank.tlb_aux[i].gen == bank.tlb_gen
                        && bank.tlb_aux[i].ram_off != usize::MAX
                        && bank.tlb_aux[i].pa_page == tlb_pa_page
                    {
                        bank.fast_tlb[i].meta |= FAST_TLB_FLAG_HAS_JIT_CODE;
                    }
                }
            }
            let dep_va_page = root_va_4k.wrapping_add(delta as i64 as u64) & !tlb_mask;
            self.jit_va_live.insert(dep_va_page);
            let va_roots = self.jit_va_region_roots.entry(dep_va_page).or_default();
            if !va_roots.contains(&root_p4k) {
                va_roots.push(root_p4k);
            }
        }
    }

    /// Backwards-compatible wrapper registering a single entry point at `va`.
    pub fn register_jit_page(
        &mut self,
        pa: u64,
        va: u64,
        table_slot: u32,
        ram_base: u64,
    ) -> Result<(), &'static str> {
        let entry_off = (va as u32) & JIT_INSN_MASK;
        self.register_jit_page_entries(pa, va, table_slot, &[entry_off], ram_base)
    }

    /// Invalidate a single 4 KiB physical page on both local CPU and shared SMP registry.
    #[inline]
    pub fn invalidate_jit_code_pa_with_bus<B: SystemBus>(&mut self, bus: &B, pa: u64) -> bool {
        let ram_base = bus.ram_base();
        if let Some(s) = bus.smp_shared() {
            let pa_4k = pa & !JIT_PAGE_MASK;
            let pa_16k = pa & !0x3FFF;
            let cascade_16k = self.tlb_page_shift >= 14
                || pa_16k.checked_sub(ram_base).is_some_and(|off_16k| {
                    let base_p4k = (off_16k >> JIT_CODE_PAGE_SHIFT) as usize;
                    (0..4usize).any(|sub| {
                        let idx = base_p4k + sub;
                        idx < self.jit_page_hashes.len() && (self.jit_page_hashes[idx] & 1) != 0
                    })
                });
            let mut any_local = false;
            let mut any_shared = false;
            if cascade_16k {
                // Aligned 16 KiB SMP regions may span sibling 4 KiB subpages inside the same
                // 16 KiB guest page; cascade across all 4 subpages.
                for sub in 0..4u64 {
                    let sub_pa = pa_16k + (sub << JIT_CODE_PAGE_SHIFT);
                    any_local |= self.invalidate_jit_code_pa_inner(sub_pa, ram_base, false, true);
                    any_shared |= s.invalidate_jit_pa(sub_pa, ram_base);
                }
            } else {
                // 4 KiB page SMP guests compile independent 4 KiB code pages; invalidate only `pa_4k`.
                any_local |= self.invalidate_jit_code_pa_inner(pa_4k, ram_base, false, true);
                any_shared |= s.invalidate_jit_pa(pa_4k, ram_base);
            }
            if any_shared && !any_local {
                self.bump_jit_epoch();
                self.invalidate_fetch_cache();
            }
            return any_local || any_shared;
        }
        self.invalidate_jit_code_pa_inner(pa, ram_base, true, true)
    }

    /// Invalidate compiled JIT code for the single 4 KiB physical page containing `pa`.
    /// Returns `true` if the page actually had JIT code (zero-cost no-op for non-JIT pages!).
    #[inline]
    pub fn invalidate_jit_code_pa(&mut self, pa: u64, ram_base: u64) -> bool {
        self.invalidate_jit_code_pa_inner(pa, ram_base, true, true)
    }

    /// Invalidate compiled JIT code for `pa` locally on this vCPU without enqueuing
    /// a duplicate host invalidation event (used when rolling back a rejected SMP install).
    #[inline]
    pub fn invalidate_jit_code_pa_local(&mut self, pa: u64, ram_base: u64) -> bool {
        self.invalidate_jit_code_pa_inner(pa, ram_base, false, false)
    }

    fn invalidate_jit_code_pa_inner(
        &mut self,
        pa: u64,
        ram_base: u64,
        enqueue_host_invalidation: bool,
        count_as_smc: bool,
    ) -> bool {
        if self.jit_code_bitmap.is_empty() {
            return false;
        }
        let Some(off) = pa.checked_sub(ram_base) else {
            return false;
        };
        let p4k = (off >> JIT_CODE_PAGE_SHIFT) as usize;
        let word = p4k >> 6;
        let bit = 1u64 << (p4k & 63);
        if word >= self.jit_code_bitmap.len() || (self.jit_code_bitmap[word] & bit) == 0 {
            return false;
        }
        self.jit_code_bitmap[word] &= !bit;
        self.jit_page_slots[p4k] = 0;
        if p4k < self.jit_entry_slots.len() {
            self.jit_entry_slots[p4k] = None;
        }
        self.jit_page_vas[p4k] = u64::MAX;
        self.jit_region_deps.remove(&p4k);
        self.jit_region_needs_verify.remove(&p4k);
        self.jit_dep_hashes.remove(&p4k);
        let cascade_roots = self.jit_dep_to_roots.remove(&p4k);
        if p4k < self.jit_page_hashes.len() {
            self.jit_page_hashes[p4k] = 0;
        }
        if p4k < self.jit_entry_bitmaps.len() {
            self.jit_entry_bitmaps[p4k] = None;
        }
        if p4k < self.jit_page_recompiles.len() {
            self.jit_page_recompiles[p4k] = 0;
        }
        if p4k < self.jit_va_rebinds.len() {
            self.jit_va_rebinds[p4k] = 0;
        }
        let thrashing = if count_as_smc && p4k < self.jit_smc_counts.len() {
            let next = self.jit_smc_counts[p4k].saturating_add(1);
            self.jit_smc_counts[p4k] = next;
            next > JIT_SMC_THRASH_LIMIT
        } else if p4k < self.jit_smc_counts.len() {
            self.jit_smc_counts[p4k] > JIT_SMC_THRASH_LIMIT
        } else {
            false
        };
        // Thrash breaker: after > 8 SMC invalidations, permanently pin `u16::MAX` (`no_jit`).
        self.jit_hot_counts[p4k] = if thrashing { u16::MAX } else { 0 };
        if enqueue_host_invalidation {
            self.jit_invalidations.push_back(pa & !JIT_PAGE_MASK);
        }
        if count_as_smc {
            self.jit_invalidations_total += 1;
        }
        self.bump_jit_epoch();
        self.invalidate_fetch_cache();
        if let Some(roots) = cascade_roots {
            for root_p4k in roots {
                if root_p4k != p4k {
                    let root_pa = ram_base.wrapping_add((root_p4k as u64) << JIT_CODE_PAGE_SHIFT);
                    self.invalidate_jit_code_pa_inner(
                        root_pa,
                        ram_base,
                        enqueue_host_invalidation,
                        count_as_smc,
                    );
                }
            }
        }
        true
    }

    /// Apply any missed cross-core SMP SMC invalidations onto this vCPU's local tables.
    pub fn sync_smp_jit_invalidations(&mut self, shared: &SmpShared, ram_base: u64) {
        let observed = shared
            .jit_smc_epoch
            .load(std::sync::atomic::Ordering::Acquire);
        if observed == self.local_jit_smc_epoch {
            return;
        }
        let mut pas: Vec<u64> = Vec::new();
        let (latest, flush_all) = shared.drain_jit_smc_events(self.local_jit_smc_epoch, &mut pas);
        self.local_jit_smc_epoch = latest;
        if flush_all {
            self.invalidate_ic_all_local();
            return;
        }
        for raw_pa in pas {
            let is_rebind = (raw_pa & crate::smp::JIT_SMC_EVENT_REBIND_FLAG) != 0;
            let pa_4k = raw_pa & !JIT_PAGE_MASK;
            if self.invalidate_jit_code_pa_inner(pa_4k, ram_base, false, !is_rebind) {
                let page_shift = self.tlb_page_shift;
                let page_mask = (1u64 << page_shift) - 1;
                let tlb_pa_page = pa_4k & !page_mask;
                if !self.pa_page_has_jit_code(tlb_pa_page, page_shift, ram_base)
                    && !shared.pa_page_has_jit_code(tlb_pa_page, page_shift, ram_base)
                {
                    for i in 0..TLB_SIZE {
                        if self.tlb_aux[i].gen == self.tlb_gen
                            && self.tlb_aux[i].pa_page == tlb_pa_page
                        {
                            self.fast_tlb[i].meta &= !FAST_TLB_FLAG_HAS_JIT_CODE;
                        }
                    }
                    for bank in self.asid_banks.iter_mut() {
                        for i in 0..TLB_SIZE {
                            if bank.tlb_aux[i].gen == bank.tlb_gen
                                && bank.tlb_aux[i].pa_page == tlb_pa_page
                            {
                                bank.fast_tlb[i].meta &= !FAST_TLB_FLAG_HAS_JIT_CODE;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Handle `IC IVAU, Xt`: translate VA -> PA without faulting and invalidate ONLY that
    /// 4 KiB physical page if it has compiled JIT code (BEAM issues 30k+ `IC IVAU` across ~7 pages).
    pub fn invalidate_ic_va<B: SystemBus>(&mut self, bus: &mut B, va: u64) {
        self.invalidate_fetch_cache();
        let has_any = !self.jit_code_bitmap.is_empty()
            || bus
                .smp_shared()
                .is_some_and(|s| s.jit_code_bitmap.get().is_some());
        if !has_any {
            return;
        }
        if let Some(pa) = mmu::translate_va_to_pa_nofault(self, bus, va) {
            if self.invalidate_jit_code_pa_with_bus(bus, pa) {
                let page_shift = self.tlb_page_shift;
                let page_mask = (1u64 << page_shift) - 1;
                let tlb_pa_page = pa & !page_mask;
                if !self.pa_page_has_jit_code_with_bus(bus, tlb_pa_page, page_shift) {
                    let va_untagged = mmu::untag_va(self.sys.tcr_el1, va, false);
                    let idx = ((va_untagged >> page_shift) as usize) & TLB_MASK;
                    if self.tlb_aux[idx].gen == self.tlb_gen
                        && self.tlb_aux[idx].pa_page == tlb_pa_page
                    {
                        self.fast_tlb[idx].meta &= !FAST_TLB_FLAG_HAS_JIT_CODE;
                    }
                }
            }
        }
    }

    fn invalidate_ic_all_local(&mut self) {
        self.invalidate_fetch_cache();
        if self.jit_code_bitmap.iter().any(|&w| w != 0) {
            self.jit_code_bitmap.fill(0);
            self.jit_page_slots.fill(0);
            self.jit_entry_slots.fill(None);
            self.jit_va_live.clear();
            self.jit_region_deps.clear();
            self.jit_dep_to_roots.clear();
            self.jit_dep_hashes.clear();
            self.jit_va_region_roots.clear();
            self.jit_region_needs_verify.clear();
            self.jit_page_vas.fill(u64::MAX);
            self.jit_page_hashes.fill(0);
            self.jit_compiled_p4ks.clear();
            self.jit_entry_bitmaps.fill(None);
            self.jit_page_recompiles.fill(0);
            self.jit_va_rebinds.fill(0);
            for (i, cnt) in self.jit_hot_counts.iter_mut().enumerate() {
                if i < self.jit_smc_counts.len() && self.jit_smc_counts[i] > JIT_SMC_THRASH_LIMIT {
                    *cnt = u16::MAX;
                } else {
                    *cnt = 0;
                }
            }
            self.jit_compile_queue.clear();
            self.bump_jit_epoch();
            for e in self.fast_tlb.iter_mut() {
                e.meta &= !FAST_TLB_FLAG_HAS_JIT_CODE;
            }
            for bank in self.asid_banks.iter_mut() {
                for e in bank.fast_tlb.iter_mut() {
                    e.meta &= !FAST_TLB_FLAG_HAS_JIT_CODE;
                }
            }
        }
    }

    /// Compute a fast non-zero 64-bit content hash over a 4 KiB guest RAM code page.
    #[inline]
    pub fn hash_code_page_bytes(page: &[u8]) -> u64 {
        let mut h: u64 = FNV1A_OFFSET;
        let mut i = 0usize;
        while i + 8 <= page.len() {
            let w = u64::from_le_bytes([
                page[i],
                page[i + 1],
                page[i + 2],
                page[i + 3],
                page[i + 4],
                page[i + 5],
                page[i + 6],
                page[i + 7],
            ]);
            h = (h ^ w).wrapping_mul(FNV1A_PRIME);
            i += 8;
        }
        if h == 0 {
            1
        } else {
            h
        }
    }

    /// Compute the same 64-bit content hash directly from guest RAM via `SystemBus`.
    #[inline]
    pub fn hash_code_page_bus<B: SystemBus>(bus: &B, ram_off_4k: usize) -> u64 {
        let mut h: u64 = FNV1A_OFFSET;
        let mut off = ram_off_4k;
        for _ in 0..512 {
            let w = bus.ram_read_u64(off);
            h = (h ^ w).wrapping_mul(FNV1A_PRIME);
            off += 8;
        }
        if h == 0 {
            1
        } else {
            h
        }
    }

    /// Compute the 64-bit content hash of an aligned 16 KiB guest RAM granule directly via `SystemBus`.
    #[inline]
    pub fn hash_code_page_16k_bus<B: SystemBus>(bus: &B, ram_off_16k: usize) -> u64 {
        let mut h: u64 = FNV1A_OFFSET;
        let mut off = ram_off_16k;
        for _ in 0..2048 {
            let w = bus.ram_read_u64(off);
            h = (h ^ w).wrapping_mul(FNV1A_PRIME);
            off += 8;
        }
        if h == 0 {
            1
        } else {
            h
        }
    }

    /// Tag a non-zero 64-bit SMP code page hash with bit 0 = `is_16k` so `verify_ic_all`
    /// and secondary registration always verify the exact compiled granule (4 KiB vs 16 KiB).
    #[inline]
    pub fn tag_smp_code_page_hash(raw_hash: u64, is_16k: bool) -> u64 {
        if raw_hash == 0 {
            return 0;
        }
        if is_16k {
            raw_hash | 1
        } else {
            (raw_hash & !1).max(2)
        }
    }

    /// Record the verified 64-bit content hash for a compiled 4 KiB physical page.
    #[inline]
    pub fn set_jit_page_hash(&mut self, pa: u64, hash: u64, ram_base: u64) {
        if let Some(off) = pa.checked_sub(ram_base) {
            let p4k = (off >> JIT_CODE_PAGE_SHIFT) as usize;
            if p4k < self.jit_page_hashes.len() {
                self.jit_page_hashes[p4k] = hash;
            }
        }
    }

    /// Handle `IC IALLU` / `IC IALLUIS` without needlessly wiping unchanged kernel / shared-cache
    /// JIT pages (XNU emits 50+ `IC IALLUIS` per `execve` while faulting in fresh pages).
    /// Verifies the 64-bit content hash of each compiled 4 KiB page in O(compiled_pages) and
    /// invalidates ONLY pages whose RAM contents actually changed (or unhashed mock pages).
    pub fn verify_ic_all<B: SystemBus>(&mut self, bus: &B) {
        self.invalidate_fetch_cache();
        if self.jit_compiled_p4ks.is_empty() {
            return;
        }
        let ram_base = bus.ram_base();
        let ram_len = bus.ram_len();

        // Fast path (single-core `MachineBus`): rehash ONLY 4 KiB pages touched by DMA writes!
        let mut dma_dirty_p4ks: Vec<usize> = Vec::new();
        if bus.drain_dma_dirty_4k(&mut dma_dirty_p4ks) {
            for p4k in dma_dirty_p4ks {
                let is_compiled = p4k < self.jit_page_slots.len() && self.jit_page_slots[p4k] != 0;
                let dep_hash = self.jit_dep_hashes.get(&p4k).copied().unwrap_or(0);
                if is_compiled || dep_hash != 0 {
                    let stored = if is_compiled {
                        self.jit_page_hashes.get(p4k).copied().unwrap_or(0)
                    } else {
                        dep_hash
                    };
                    let ram_off = p4k << JIT_CODE_PAGE_SHIFT;
                    let unchanged = stored != 0
                        && ram_off + JIT_CODE_PAGE_SIZE <= ram_len
                        && Self::hash_code_page_bus(bus, ram_off) == stored;
                    if !unchanged {
                        self.invalidate_jit_code_pa_with_bus(
                            bus,
                            ram_base.wrapping_add(ram_off as u64),
                        );
                    }
                }
            }
            return;
        }

        let dma_gen = bus.dma_write_gen();
        if dma_gen != u64::MAX && dma_gen == self.last_ic_verified_dma_gen {
            return;
        }
        let is_smp = bus.is_smp();
        if is_smp {
            if let Some(new_gen) =
                bus.collect_dma_dirty_4k_since(self.last_ic_verified_dma_gen, &mut dma_dirty_p4ks)
            {
                let mut checked_16k: usize = usize::MAX;
                for p4k in dma_dirty_p4ks {
                    // Check exact 4 KiB compiled page if hashed at 4 KiB granule (bit 0 == 0).
                    if p4k < self.jit_page_slots.len() && self.jit_page_slots[p4k] != 0 {
                        let stored = self.jit_page_hashes.get(p4k).copied().unwrap_or(0);
                        if stored == 0 {
                            self.invalidate_jit_code_pa_with_bus(
                                bus,
                                ram_base.wrapping_add((p4k << JIT_CODE_PAGE_SHIFT) as u64),
                            );
                        } else if (stored & 1) == 0 {
                            let ram_off = p4k << JIT_CODE_PAGE_SHIFT;
                            let unchanged = ram_off + JIT_CODE_PAGE_SIZE <= ram_len
                                && Self::tag_smp_code_page_hash(
                                    Self::hash_code_page_bus(bus, ram_off),
                                    false,
                                ) == stored;
                            if !unchanged {
                                self.invalidate_jit_code_pa_with_bus(
                                    bus,
                                    ram_base.wrapping_add(ram_off as u64),
                                );
                            }
                        }
                    }

                    // Also check enclosing 16 KiB frame if any subpage was compiled as a 16 KiB
                    // region (bit 0 == 1).
                    let base_p4k = p4k & !3;
                    if base_p4k == checked_16k {
                        continue;
                    }
                    checked_16k = base_p4k;
                    let mut compiled_16k_sub = None;
                    for sub in 0..4usize {
                        let idx = base_p4k + sub;
                        if idx < self.jit_page_slots.len() && self.jit_page_slots[idx] != 0 {
                            let h = self.jit_page_hashes.get(idx).copied().unwrap_or(0);
                            if (h & 1) != 0 {
                                compiled_16k_sub = Some(h);
                                break;
                            }
                        }
                    }
                    if let Some(stored_16k) = compiled_16k_sub {
                        let off_16k = base_p4k << JIT_CODE_PAGE_SHIFT;
                        let unchanged = off_16k + 0x4000 <= ram_len
                            && Self::tag_smp_code_page_hash(
                                Self::hash_code_page_16k_bus(bus, off_16k),
                                true,
                            ) == stored_16k;
                        if !unchanged {
                            self.invalidate_jit_code_pa_with_bus(
                                bus,
                                ram_base.wrapping_add(off_16k as u64),
                            );
                        }
                    }
                }
                self.last_ic_verified_dma_gen = new_gen;
                return;
            }
        }
        // Pages recompiled after an eviction or SMC are listed once per compilation.
        self.jit_compiled_p4ks.sort_unstable();
        self.jit_compiled_p4ks.dedup();
        let mut stale: Vec<u64> = Vec::new();
        let mut kept: Vec<usize> = Vec::with_capacity(self.jit_compiled_p4ks.len());
        let mut last_16k_off: usize = usize::MAX;
        let mut last_16k_hash: u64 = 0;
        for &p4k in &self.jit_compiled_p4ks {
            if p4k >= self.jit_page_slots.len() || self.jit_page_slots[p4k] == 0 {
                continue;
            }
            let stored = self.jit_page_hashes.get(p4k).copied().unwrap_or(0);
            let ram_off = p4k << JIT_CODE_PAGE_SHIFT;
            let unchanged = if stored == 0 {
                false
            } else if is_smp && (stored & 1) != 0 && (ram_off & !0x3FFF) + 0x4000 <= ram_len {
                let off_16k = ram_off & !0x3FFF;
                let h = if off_16k == last_16k_off {
                    last_16k_hash
                } else {
                    let computed = Self::tag_smp_code_page_hash(
                        Self::hash_code_page_16k_bus(bus, off_16k),
                        true,
                    );
                    last_16k_off = off_16k;
                    last_16k_hash = computed;
                    computed
                };
                h == stored
            } else if is_smp {
                ram_off + JIT_CODE_PAGE_SIZE <= ram_len
                    && Self::tag_smp_code_page_hash(
                        Self::hash_code_page_bus(bus, ram_off),
                        false,
                    ) == stored
            } else {
                ram_off + JIT_CODE_PAGE_SIZE <= ram_len
                    && Self::hash_code_page_bus(bus, ram_off) == stored
            };
            if unchanged {
                kept.push(p4k);
            } else {
                stale.push(ram_base.wrapping_add(ram_off as u64));
            }
        }
        self.jit_compiled_p4ks = kept;
        self.last_ic_verified_dma_gen = dma_gen;
        for pa_4k in stale {
            self.invalidate_jit_code_pa_with_bus(bus, pa_4k);
        }
    }

    /// Handle `IC IALLU` / `IC IALLUIS` (full flush, used on reset/snapshot restore).
    pub fn invalidate_ic_all(&mut self) {
        let had = self.jit_code_bitmap.iter().any(|&w| w != 0);
        self.invalidate_ic_all_local();
        if had {
            self.jit_invalidations.clear();
            self.jit_invalidations.push_back(u64::MAX);
            self.jit_invalidations_total += 1;
        }
    }

    /// Copy live architectural CPU registers and Fast-TLB pointers into `self.jit_state`
    /// before entering a compiled Wasm JIT block.
    pub fn sync_to_jit_state<B: SystemBus>(&mut self, bus: &B, insn_budget: i32) {
        let ram_base_addr = bus.ram_raw_ptr() as usize;
        let ram_base_ptr = ram_base_addr as u32;
        let ram_base = bus.ram_base();
        let ram_len = bus.ram_len() as u64;
        self.last_ram_base = ram_base;
        if self.last_ram_base_ptr != ram_base_addr {
            if self.last_ram_base_ptr != 0 {
                self.flush_tlb_all();
            }
            self.last_ram_base_ptr = ram_base_addr;
        }
        let el = self.current_el();
        let pan_active = el == 1 && (self.pstate & PSTATE_PAN) != 0;
        let tlb_addr = self.fast_tlb.as_ptr() as usize;
        let tlb_ptr = tlb_addr as u32;
        let chain_addr = self.jit_chain.as_ptr() as usize;
        let chain_ptr = chain_addr as u32;
        let sp_active = self.read_sp();
        let tlb_gen_shifted = if self.mmu_enabled() {
            self.tlb_gen << 8
        } else {
            0
        };
        let (excl_host_granule, excl_host_granule64) = if self.excl.valid
            && self.excl.pa_granule >= ram_base
            && (self.excl.pa_granule - ram_base) < ram_len
        {
            let off = self.excl.pa_granule - ram_base;
            (
                ram_base_ptr.wrapping_add(off as u32),
                (ram_base_addr as u64).wrapping_add(off),
            )
        } else {
            (u32::MAX, u64::MAX)
        };
        let (cnt_base, cnt_start_insn, cnt_shift) = if bus.is_smp() {
            (0, 0, u32::MAX)
        } else if self.timer.is_wall_clock_enabled() && self.timer.is_wall_clock_anchored() {
            (
                self.timer.wall_batch_base_counter(),
                self.timer.wall_batch_start_insn(),
                6u32,
            )
        } else {
            (self.timer.wfi_offset(), 0u64, 1u32)
        };
        let (wfe_waiters_addr, sev_epoch_addr, smp_cnt_addr) = if let Some(shared) = bus.smp_shared() {
            (
                (&shared.wfe_waiters as *const std::sync::atomic::AtomicU32) as usize,
                (&shared.sev_epoch as *const std::sync::atomic::AtomicU32) as usize,
                shared.clock.virtual_ticks_ptr() as usize,
            )
        } else {
            (0usize, 0usize, 0usize)
        };
        let st = &mut *self.jit_state;
        st.x = self.x;
        st.sp_el0 = self.sp_el0;
        st.sp_el1 = self.sp_el1;
        st.sp_active = sp_active;
        st.pc = self.pc;
        st.pstate = self.pstate;
        st.v = self.v;
        st.insn_count = self.insn_count;
        st.insn_budget = insn_budget;
        st.tlb_gen_shifted = tlb_gen_shifted;
        st.tlb_ptr = tlb_ptr;
        st.tlb_mask = TLB_MASK as u32;
        st.tlb_page_shift = self.tlb_page_shift;
        st.ram_base_ptr = ram_base_ptr;
        st.el_perm_read = mmu::fast_tlb_req_perm(el, AccessType::Read, pan_active);
        st.el_perm_write = mmu::fast_tlb_req_perm(el, AccessType::Write, pan_active);
        st.exit_reason = JIT_EXIT_NONE;
        st.exit_arg = 0;
        st.jit_chain_ptr = chain_ptr;
        st.jit_epoch = self.jit_epoch;
        st.fpcr = self.fpcr;
        st.fpsr = self.fpsr;
        st.excl_valid = u32::from(self.excl.valid);
        st.excl_host_granule = excl_host_granule;
        st.tpidr_el1 = self.sys.tpidr_el1;
        st.tpidrro_el0 = self.sys.tpidrro_el0;
        st.cnt_base = cnt_base;
        st.cnt_start_insn = cnt_start_insn;
        st.cnt_shift = cnt_shift;
        st.wfe_waiters_ptr = wfe_waiters_addr as u32;
        st.sev_epoch_ptr = sev_epoch_addr as u32;
        st.smp_cnt_ptr = smp_cnt_addr as u32;
        st.tlb_ptr64 = tlb_addr as u64;
        st.ram_base_ptr64 = ram_base_addr as u64;
        st.jit_chain_ptr64 = chain_addr as u64;
        st.excl_host_granule64 = excl_host_granule64;
        st.wfe_waiters_ptr64 = wfe_waiters_addr as u64;
        st.sev_epoch_ptr64 = sev_epoch_addr as u64;
        st.smp_cnt_ptr64 = smp_cnt_addr as u64;
        st.jit_kernel_epoch = self.jit_kernel_epoch;
        st.pending_tlbi_ish = u32::from(self.pending_tlbi_ish);
    }

    /// Fast O(1) lookup for a compiled Kirito JIT target `pc` using only the inline Fast-TLB
    /// and per-entry slot table (no 992-byte state sync and no `fetch_insn_slow`).
    /// When `heal_chain` is true, also updates `self.jit_chain` so subsequent jumps stay inside Wasm.
    #[inline]
    pub fn resolve_compiled_jit_target_fast<B: SystemBus>(
        &mut self,
        bus: &B,
        pc: u64,
        pstate: u64,
        heal_chain: bool,
    ) -> Option<(u32, u32)> {
        if !self.jit_enabled || self.jit_page_slots.is_empty() || (pc & 3) != 0 {
            return None;
        }
        if let Some(s) = bus.smp_shared() {
            if s.tlb_global_epoch.load(std::sync::atomic::Ordering::Acquire) != self.local_tlb_epoch
                || s.jit_smc_epoch.load(std::sync::atomic::Ordering::Acquire)
                    != self.local_jit_smc_epoch
            {
                return None;
            }
        }
        let ram_base = bus.ram_base();
        let ram_len = bus.ram_len();
        let ram_off = if self.mmu_enabled() {
            let vp = pc >> self.tlb_page_shift;
            let idx = (vp as usize) & TLB_MASK;
            let e = self.fast_tlb[idx];
            if e.va_page != vp {
                return None;
            }
            let el = ((pstate >> 2) & 3) as u8;
            let req_exec = mmu::fast_tlb_req_perm(el, AccessType::Exec, false);
            let mask = crate::jit_abi::FAST_TLB_GEN_MASK | req_exec;
            let expected = (self.tlb_gen << 8) | req_exec;
            if (e.meta & mask) != expected {
                return None;
            }
            let page_ram_off =
                crate::jit_abi::decode_fast_tlb_ram_off(e.host_ram_ptr, bus.ram_raw_ptr());
            page_ram_off.wrapping_add((pc & self.tlb_page_mask) as usize)
        } else {
            let off_u64 = pc.checked_sub(ram_base)?;
            usize::try_from(off_u64).ok()?
        };
        if ram_off >= ram_len {
            return None;
        }
        let p4k = ram_off >> JIT_CODE_PAGE_SHIFT;
        if p4k >= self.jit_page_slots.len() {
            return None;
        }
        let slot = self.jit_page_slots[p4k];
        if slot == 0 {
            return None;
        }
        let va_4k = pc & !JIT_PAGE_MASK;
        if (((self.jit_page_vas[p4k] ^ va_4k) >> 55) & 1) != 0 {
            return None;
        }
        if self.jit_region_needs_verify.contains(&p4k)
            || (self.jit_page_vas[p4k] != va_4k && self.jit_region_deps.contains_key(&p4k))
        {
            return None;
        }
        let pc_off = (pc & JIT_PAGE_MASK) as u32;
        let bit_idx = ((pc_off & JIT_INSN_MASK) >> 2) as usize;
        let entry_slot = self
            .jit_entry_slots
            .get(p4k)
            .and_then(|opt| opt.as_deref())
            .map_or(slot, |es| es[bit_idx]);
        if entry_slot == 0 {
            return None;
        }
        if heal_chain {
            let ep = self.jit_epoch_for_va(pc);
            let cidx = jit_chain_index_pc(pc);
            let cur = self.jit_chain[cidx];
            if cur.va != pc || cur.slot != entry_slot || cur.epoch != ep {
                self.jit_chain[cidx] = JitChainEntry {
                    va: pc,
                    slot: entry_slot,
                    epoch: ep,
                };
                self.jit_va_live.insert(pc & !self.tlb_page_mask);
            }
        }
        Some((entry_slot, pc_off))
    }

    /// Copy modified architectural state from `self.jit_state` back into `Cpu`
    /// upon exiting a compiled Wasm JIT block or entering a slow helper.
    pub fn sync_from_jit_state(&mut self) {
        let sp_active = {
            let st = &*self.jit_state;
            self.x = st.x;
            self.sp_el0 = st.sp_el0;
            self.sp_el1 = st.sp_el1;
            self.pc = st.pc;
            self.pstate = st.pstate;
            self.v = st.v;
            self.insn_count = st.insn_count;
            self.fpcr = st.fpcr;
            self.fpsr = st.fpsr;
            self.excl.valid = st.excl_valid != 0;
            #[cfg(target_arch = "wasm64")]
            if self.excl.valid && st.excl_host_granule64 != u64::MAX {
                self.excl.pa_granule = self
                    .last_ram_base
                    .wrapping_add(st.excl_host_granule64.wrapping_sub(st.ram_base_ptr64));
            }
            #[cfg(not(target_arch = "wasm64"))]
            if self.excl.valid && st.excl_host_granule != u32::MAX {
                self.excl.pa_granule = self
                    .last_ram_base
                    .wrapping_add(st.excl_host_granule.wrapping_sub(st.ram_base_ptr) as u64);
            }
            st.sp_active
        };
        self.write_sp(sp_active);
    }

    /// Arm the 0 ms interactive console RX WFI wakeup budget when host pushes console input.
    #[inline]
    pub fn arm_console_wfi_wake(&mut self, bytes_pushed: u32) {
        if bytes_pushed > 0 {
            self.console_rx_wake_budget =
                self.console_rx_wake_budget.saturating_add(bytes_pushed).min(64);
        }
    }

    #[inline]
    pub fn clear_exclusive(&mut self) {
        self.excl.valid = false;
    }

    #[inline]
    pub fn check_fp_trapped(&mut self) -> bool {
        let fpen = (self.sys.cpacr_el1 >> CPACR_FPEN_SHIFT) & 3;
        let el = self.current_el();
        let trapped = match fpen {
            0 | 2 => true,
            1 => el == 0,
            _ => false,
        };
        if trapped {
            exception::take_sync_exception(self, ExceptionClass::FpSimdTrap, 0x01e0_0000, None);
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn record_unknown_sysreg(&mut self, key: u32, is_write: bool) {
        if self.unknown_sysregs.len() < 128
            && !self
                .unknown_sysregs
                .iter()
                .any(|&(k, w, _)| k == key && w == is_write)
        {
            self.unknown_sysregs.push((key, is_write, self.pc));
        }
    }

    #[inline]
    pub fn record_undef(&mut self, pc: u64, insn: u32) {
        if self.undef_log.len() < 64 && !self.undef_log.iter().any(|&(_, i)| i == insn) {
            self.undef_log.push((pc, insn));
        }
    }

    /// Execute up to `max_steps` instructions using deterministic synthetic timer mode
    /// (backwards-compatible default for CLI runner and unit tests).
    pub fn step_batch<B: SystemBus>(&mut self, bus: &mut B, max_steps: u64) -> StepOutcome {
        self.step_batch_inner(bus, max_steps, None, &mut |_cpu, _bus, _slot, _pc_off| {
            JIT_EXIT_INTERP_ONE
        })
    }

    /// Execute up to `max_steps` instructions with monotonic host wall-clock time (`host_now_ns`)
    /// and true `WfiIdle` sleeping (used by browser runtime and JIT).
    pub fn step_batch_with_time<B: SystemBus>(
        &mut self,
        bus: &mut B,
        max_steps: u64,
        host_now_ns: u64,
    ) -> StepOutcome {
        self.step_batch_inner(
            bus,
            max_steps,
            Some(host_now_ns),
            &mut |_cpu, _bus, _slot, _pc_off| JIT_EXIT_INTERP_ONE,
        )
    }

    /// Execute up to `max_steps` instructions with optional wall-clock time and a JIT block
    /// dispatch callback (`(cpu, bus, table_slot, pc_offset_in_4k) -> exit_reason`).
    pub fn step_batch_with_time_and_jit<B, F>(
        &mut self,
        bus: &mut B,
        max_steps: u64,
        host_now_ns: Option<u64>,
        jit_invoke: &mut F,
    ) -> StepOutcome
    where
        B: SystemBus,
        F: FnMut(&mut Cpu, &mut B, u32, u32) -> u32,
    {
        self.step_batch_inner(bus, max_steps, host_now_ns, jit_invoke)
    }

    fn step_batch_inner<B, F>(
        &mut self,
        bus: &mut B,
        max_steps: u64,
        host_now_ns: Option<u64>,
        jit_invoke: &mut F,
    ) -> StepOutcome
    where
        B: SystemBus,
        F: FnMut(&mut Cpu, &mut B, u32, u32) -> u32,
    {
        if let Some(reason) = self.halt_reason.clone() {
            return StepOutcome {
                executed: 0,
                reason,
            };
        }

        let ram_base_addr = bus.ram_raw_ptr() as usize;
        if self.last_ram_base_ptr != ram_base_addr {
            if self.last_ram_base_ptr != 0 {
                self.flush_tlb_all();
            }
            self.last_ram_base_ptr = ram_base_addr;
        }

        if let Some(now_ns) = host_now_ns {
            self.timer.begin_wall_clock_batch(now_ns, self.insn_count);
        }

        bus.smp_enter_batch(self);

        let start_count = self.insn_count;
        let target_count = start_count.saturating_add(max_steps);
        let mut check_countdown: u32 = 1;
        let mut batch_jit_insns: u64 = 0;
        let mut batch_short_wfi_budget: u64 = SHORT_WFI_FAST_FORWARD_MAX_TICKS;

        let finish_reason = loop {
            if self.insn_count >= target_count {
                break ExitReason::StepLimit;
            }
            if let Some(reason) = self.halt_reason.clone() {
                break reason;
            }

            check_countdown -= 1;
            if check_countdown == 0 {
                let is_smp = bus.is_smp();
                check_countdown = if is_smp {
                    64
                } else {
                    CHECK_COUNTDOWN_INTERVAL
                };
                bus.smp_safepoint(self);
                bus.sync_timer_to_gic(self);
                if self.jit_enabled && (!is_smp || (self.insn_count & 1023) < 64) {
                    // Periodically re-enter page-entry JIT dispatcher (~every 1024 insns in both
                    // single-core and SMP!) without thrashing the fetch cache every 64 insns in SMP.
                    self.invalidate_fetch_cache();
                }
                if bus.should_yield_batch() {
                    break ExitReason::StepLimit;
                }
                if self.wfi_waiting {
                    if bus.has_pending_any() {
                        self.wfi_waiting = false;
                        self.next_timer_deadline_ns = None;
                        if !bus.has_pending_console_rx() {
                            self.console_rx_wake_budget = 0;
                        }
                    } else if bus.is_smp() {
                        self.next_timer_deadline_ns = None;
                        self.wfi_idle_count += 1;
                        break ExitReason::WfiIdle;
                    } else if self.console_rx_wake_budget > 0 && bus.has_pending_console_rx() {
                        // 0 ms CLI echo trick: warp ONLY this single WFI straight to XNU's
                        // armed 16 ms serial_keyboard_poll timer deadline.
                        self.console_rx_wake_budget -= 1;
                        if self.timer.fast_forward_wfi_capped(
                            self.insn_count,
                            bus.gic_mut(),
                            CONSOLE_WFI_WAKE_MAX_TICKS,
                        ) {
                            self.wfi_waiting = false;
                            self.next_timer_deadline_ns = None;
                        } else {
                            self.next_timer_deadline_ns =
                                self.timer.next_deadline_ns(self.insn_count, bus.gic());
                            self.wfi_idle_count += 1;
                            break ExitReason::WfiIdle;
                        }
                    } else if !self.timer.is_wall_clock_enabled() {
                        // Deterministic synthetic mode (CLI / unit tests).
                        if self.timer.fast_forward_wfi(self.insn_count, bus.gic_mut()) {
                            self.wfi_waiting = false;
                            self.next_timer_deadline_ns = None;
                        } else {
                            self.next_timer_deadline_ns = None;
                            self.wfi_idle_count += 1;
                            break ExitReason::WfiIdle;
                        }
                    } else {
                        // Wall-clock mode: fast-forward sub-millisecond (<= 250 us) WFI deadlines
                        // inline to avoid 4-16 ms browser setTimeout clamping, while sleeping
                        // cleanly in true WfiIdle for >= 1 ms idle deadlines.
                        let before_cnt = self.timer.counter(self.insn_count);
                        if batch_short_wfi_budget > 0
                            && self.timer.fast_forward_wfi_capped(
                                self.insn_count,
                                bus.gic_mut(),
                                batch_short_wfi_budget,
                            )
                        {
                            let warped = self
                                .timer
                                .counter(self.insn_count)
                                .saturating_sub(before_cnt)
                                .max(1);
                            batch_short_wfi_budget = batch_short_wfi_budget.saturating_sub(warped);
                            self.wfi_waiting = false;
                            self.next_timer_deadline_ns = None;
                        } else {
                            if !bus.has_pending_console_rx() {
                                self.console_rx_wake_budget = 0;
                            }
                            self.next_timer_deadline_ns =
                                self.timer.next_deadline_ns(self.insn_count, bus.gic());
                            self.wfi_idle_count += 1;
                            break ExitReason::WfiIdle;
                        }
                    }
                }
                if (self.pstate & PSTATE_F) == 0 && bus.has_pending_fiq() {
                    exception::take_fiq(self);
                } else if (self.pstate & PSTATE_I) == 0 && bus.has_pending_irq() {
                    exception::take_irq(self);
                }
            }

            if self.wfi_waiting {
                check_countdown = 1;
                continue;
            }

            // Fast-path instruction fetch (16 KiB granule under XNU; zero JIT checks on fetch hit!).
            let pc = self.pc;
            let fmask = self.fetch_page_mask;
            let insn = if (pc & !fmask) == self.fetch_va_page
                && self.fetch_gen == self.tlb_gen
                && self.fetch_el == self.current_el()
                && (pc & 3) == 0
            {
                let off = self.fetch_ram_off + (pc & fmask) as usize;
                bus.ram_read_u32(off)
            } else {
                let fetched = match mmu::fetch_insn_slow(self, bus, pc) {
                    Some(w) => w,
                    None => {
                        self.insn_count += 1;
                        continue;
                    }
                };

                // Page-entry JIT dispatch & hot-page profiler (runs ONLY on page transition or safepoint!).
                if self.jit_enabled
                    && !self.jit_page_slots.is_empty()
                    && self.fetch_ram_off != usize::MAX
                {
                    let pa = self.fetch_pa_page.wrapping_add(pc & self.fetch_page_mask);
                    let pa_4k = pa & !JIT_PAGE_MASK;
                    let va_4k = pc & !JIT_PAGE_MASK;
                    let pc_off = (pc & JIT_PAGE_MASK) as u32;
                    let ram_base = bus.ram_base();
                    if let Some(off_4k) = pa_4k.checked_sub(ram_base) {
                        let p4k = (off_4k >> JIT_CODE_PAGE_SHIFT) as usize;
                        if p4k < self.jit_page_slots.len() {
                            let compile_paused = self.jit_compile_paused
                                || bus.smp_shared().is_some_and(|s| {
                                    s.jit_compile_paused
                                        .load(std::sync::atomic::Ordering::Relaxed)
                                        != 0
                                });
                            let mut slot = self.jit_page_slots[p4k];
                            // If a multi-page region is reused at a new ASLR VA or after a `TLBI VA`,
                            // verify once that every member page still maps to its compiled PA!
                            let needs_region_check = slot != 0
                                && (((self.jit_page_vas[p4k] ^ va_4k) >> 55) & 1) == 0
                                && (self.jit_page_vas[p4k] != va_4k
                                    || self.jit_region_needs_verify.contains(&p4k));
                            if needs_region_check {
                                self.jit_region_needs_verify.remove(&p4k);
                                if let Some(deps) = self.jit_region_deps.get(&p4k).cloned() {
                                    let mut all_match = true;
                                    for &(delta, dep_pa) in &deps {
                                        let check_va = va_4k.wrapping_add(delta as i64 as u64);
                                        if mmu::translate_va_to_pa_exec_nofault(self, bus, check_va)
                                            != Some(dep_pa)
                                        {
                                            all_match = false;
                                            break;
                                        }
                                    }
                                    if all_match {
                                        self.jit_page_vas[p4k] = va_4k;
                                        let tlb_mask = self.tlb_page_mask;
                                        for &(delta, _) in &deps {
                                            let dvp = va_4k.wrapping_add(delta as i64 as u64)
                                                & !tlb_mask;
                                            self.jit_va_live.insert(dvp);
                                            let r = self
                                                .jit_va_region_roots
                                                .entry(dvp)
                                                .or_default();
                                            if !r.contains(&p4k) {
                                                r.push(p4k);
                                            }
                                        }
                                    } else {
                                        self.invalidate_jit_code_pa_with_bus(bus, pa_4k);
                                        slot = 0;
                                    }
                                }
                            }
                            if slot != 0 && (((self.jit_page_vas[p4k] ^ va_4k) >> 55) & 1) == 0 {
                                // Position-independent per-entry dispatch: O(1) lookup in `jit_entry_slots`.
                                let bit_idx = ((pc_off & JIT_INSN_MASK) >> 2) as usize;
                                let entry_slot = self
                                    .jit_entry_slots
                                    .get(p4k)
                                    .and_then(|opt| opt.as_deref())
                                    .map_or(slot, |es| es[bit_idx]);
                                if entry_slot == 0 {
                                    if !compile_paused
                                        && self.jit_hot_counts[p4k] != u16::MAX
                                        && self.bump_entry_heat(pa)
                                    {
                                        let req = (pa_4k, va_4k, pc_off);
                                        if let Some(shared) = bus.smp_shared() {
                                            let mut q = shared
                                                .jit_compile_queue
                                                .lock()
                                                .unwrap_or_else(|e| e.into_inner());
                                            if q.len() < JIT_MAX_COMPILE_QUEUE
                                                && !q.contains(&req)
                                            {
                                                q.push_back(req);
                                                shared.jit_compile_yield_hint.store(
                                                    1,
                                                    std::sync::atomic::Ordering::Release,
                                                );
                                                drop(q);
                                                shared.wake_vcpu(0);
                                            }
                                        } else if self.jit_compile_queue.len()
                                            < JIT_MAX_COMPILE_QUEUE
                                            && !self.jit_compile_queue.contains(&req)
                                        {
                                            self.jit_compile_queue.push_back(req);
                                        }
                                    }
                                    // Keep fetch cache HOT so interpreter runs at full 125+ MIPS!
                                } else {
                                    if bus.smp_shared().is_some_and(|s| {
                                        s.tlb_global_epoch
                                            .load(std::sync::atomic::Ordering::Acquire)
                                            != self.local_tlb_epoch
                                            || s.jit_smc_epoch
                                                .load(std::sync::atomic::Ordering::Acquire)
                                                != self.local_jit_smc_epoch
                                    }) {
                                        self.invalidate_fetch_cache();
                                        bus.smp_safepoint(self);
                                        continue;
                                    }
                                    // Seed `jit_chain` and `jit_va_live` BEFORE invoking the block
                                    // while `pc -> p4k -> entry_slot` is verified in this exact
                                    // address space, so any mid-block `TLBI VAE1` for `pc` sees
                                    // `jit_va_live` and bumps `jit_epoch` to invalidate the entry.
                                    let pre_epoch = self.jit_epoch_for_va(pc);
                                    let cidx = jit_chain_index_pc(pc);
                                    let cur = self.jit_chain[cidx];
                                    if cur.va != pc
                                        || cur.slot != entry_slot
                                        || cur.epoch != pre_epoch
                                    {
                                        self.jit_chain[cidx] = JitChainEntry {
                                            va: pc,
                                            slot: entry_slot,
                                            epoch: pre_epoch,
                                        };
                                        self.jit_va_live.insert(pc & !self.tlb_page_mask);
                                    }
                                    let remaining = target_count.saturating_sub(self.insn_count);
                                    let cap = if bus.is_smp() {
                                        JIT_MAX_BUDGET_INSNS_SMP
                                    } else {
                                        JIT_MAX_BUDGET_INSNS_SINGLE
                                    };
                                    let budget = remaining.min(cap) as i32;
                                    self.sync_to_jit_state(bus, budget);
                                    let pre_insns = self.insn_count;
                                    let exit = jit_invoke(self, bus, entry_slot, pc_off);
                                    let ran = self.insn_count.saturating_sub(pre_insns);
                                    batch_jit_insns += ran;
                                    if exit == JIT_EXIT_WFI {
                                        self.invalidate_fetch_cache();
                                        self.wfi_waiting = true;
                                        check_countdown = 1;
                                        continue;
                                    }
                                    if exit == JIT_EXIT_INTERP_ONE && self.pc != pc {
                                        // Mid-block `$SlowMemExit` (e.g. Fast-TLB miss, pending SMP
                                        // TLB shootdown, or MMIO): drain any pending shootdown BEFORE
                                        // interpreting this instruction so `fetch_insn_slow` and
                                        // `execute_insn` never observe stale Fast-TLB entries.
                                        self.invalidate_fetch_cache();
                                        if bus.needs_immediate_safepoint()
                                            || bus.smp_shared().is_some_and(|s| {
                                                s.tlb_global_epoch
                                                    .load(std::sync::atomic::Ordering::Acquire)
                                                    != self.local_tlb_epoch
                                            })
                                        {
                                            bus.smp_safepoint(self);
                                        }
                                        if self.insn_count < target_count {
                                            if let Some(slow_insn) =
                                                mmu::fetch_insn_slow(self, bus, self.pc)
                                            {
                                                self.insn_count += 1;
                                                crate::exec::execute_insn(self, bus, slow_insn);
                                            } else {
                                                self.insn_count += 1;
                                            }
                                        }
                                        if bus.needs_immediate_safepoint() {
                                            bus.smp_safepoint(self);
                                        }
                                        if bus.should_yield_batch() {
                                            self.invalidate_fetch_cache();
                                            check_countdown = 1;
                                        } else if self
                                            .resolve_compiled_jit_target_fast(
                                                bus,
                                                self.pc,
                                                self.pstate,
                                                false,
                                            )
                                            .is_some()
                                        {
                                            self.invalidate_fetch_cache();
                                        } else {
                                            check_countdown = check_countdown.min(16);
                                        }
                                        continue;
                                    }
                                    if exit == JIT_EXIT_BRANCH_MISS && ran == 0 && self.pc == pc {
                                        // Keep fetch cache HOT on miss!
                                    } else if exit == JIT_EXIT_FAULT
                                        || exit == JIT_EXIT_YIELD
                                        || exit == JIT_EXIT_SMC
                                        || self.pc != pc
                                        || (exit != JIT_EXIT_INTERP_ONE && ran > 0)
                                    {
                                        self.invalidate_fetch_cache();
                                        if matches!(
                                            exit,
                                            JIT_EXIT_BUDGET
                                                | JIT_EXIT_FAULT
                                                | JIT_EXIT_SMC
                                                | JIT_EXIT_YIELD
                                        ) || bus.should_yield_batch()
                                            || bus.needs_immediate_safepoint()
                                        {
                                            check_countdown = 1;
                                        }
                                        continue;
                                    }
                                    // Fallback (`JIT_EXIT_INTERP_ONE`) with ran == 0 and PC unchanged:
                                    // execute `fetched` once in interpreter (keeping fetch cache valid).
                                }
                            } else if slot != 0 {
                                // Cross user/kernel address-space half remap: profile briefly then rebind.
                                let can_rebind = !compile_paused
                                    && p4k < self.jit_va_rebinds.len()
                                    && self.jit_va_rebinds[p4k] < JIT_MAX_VA_REBINDS;
                                let cnt = self.jit_hot_counts[p4k];
                                if can_rebind && cnt != u16::MAX {
                                    let next = cnt.saturating_add(1);
                                    if next >= self.jit_hot_threshold {
                                        let req = (pa_4k, va_4k, pc_off);
                                        if let Some(shared) = bus.smp_shared() {
                                            let mut q = shared
                                                .jit_compile_queue
                                                .lock()
                                                .unwrap_or_else(|e| e.into_inner());
                                            if q.contains(&req) {
                                                self.jit_hot_counts[p4k] = u16::MAX;
                                            } else if q.len() < JIT_MAX_COMPILE_QUEUE {
                                                self.jit_hot_counts[p4k] = u16::MAX;
                                                self.jit_va_rebinds[p4k] =
                                                    self.jit_va_rebinds[p4k].saturating_add(1);
                                                q.push_back(req);
                                                shared.jit_compile_yield_hint.store(
                                                    1,
                                                    std::sync::atomic::Ordering::Release,
                                                );
                                                drop(q);
                                                shared.wake_vcpu(0);
                                            }
                                        } else if self.jit_compile_queue.contains(&req) {
                                            self.jit_hot_counts[p4k] = u16::MAX;
                                        } else if self.jit_compile_queue.len()
                                            < JIT_MAX_COMPILE_QUEUE
                                        {
                                            self.jit_hot_counts[p4k] = u16::MAX;
                                            self.jit_va_rebinds[p4k] =
                                                self.jit_va_rebinds[p4k].saturating_add(1);
                                            self.jit_compile_queue.push_back(req);
                                        }
                                    } else {
                                        self.jit_hot_counts[p4k] = next;
                                    }
                                }
                            } else if !compile_paused
                                && self.jit_hot_counts[p4k] != u16::MAX
                                && self.bump_entry_heat(pa)
                            {
                                let req = (pa_4k, va_4k, pc_off);
                                if let Some(shared) = bus.smp_shared() {
                                    let mut q = shared
                                        .jit_compile_queue
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner());
                                    if q.len() < JIT_MAX_COMPILE_QUEUE && !q.contains(&req) {
                                        q.push_back(req);
                                        shared.jit_compile_yield_hint.store(
                                            1,
                                            std::sync::atomic::Ordering::Release,
                                        );
                                        drop(q);
                                        shared.wake_vcpu(0);
                                    }
                                } else if self.jit_compile_queue.len() < JIT_MAX_COMPILE_QUEUE
                                    && !self.jit_compile_queue.contains(&req)
                                {
                                    self.jit_compile_queue.push_back(req);
                                }
                            }
                        }
                    }
                }
                fetched
            };

            self.insn_count += 1;
            crate::exec::execute_insn(self, bus, insn);

            if self.wfi_waiting || bus.needs_immediate_safepoint() {
                // Immediately check whether WFI can wake/fast-forward or flush pending TLB shootdown.
                check_countdown = 1;
            }
        };

        let total_batch_insns = self.insn_count - start_count;
        let batch_interp_insns = total_batch_insns.saturating_sub(batch_jit_insns);
        self.jit_insns_executed += batch_jit_insns;
        self.interp_insns_executed += batch_interp_insns;
        if let Some(shared) = bus.smp_shared() {
            if batch_jit_insns > 0 {
                shared
                    .jit_insns_executed
                    .fetch_add(batch_jit_insns, std::sync::atomic::Ordering::Relaxed);
            }
            if batch_interp_insns > 0 {
                shared
                    .interp_insns_executed
                    .fetch_add(batch_interp_insns, std::sync::atomic::Ordering::Relaxed);
            }
        }

        if host_now_ns.is_some() {
            self.timer.end_wall_clock_batch(self.insn_count);
        }
        // Sync timer at end of batch so callers observing GIC see up-to-date PPIs.
        bus.sync_timer_to_gic(self);
        bus.smp_leave_batch(self);

        StepOutcome {
            executed: total_batch_insns,
            reason: finish_reason,
        }
    }

    pub fn snapshot(&self) -> CpuSnapshot {
        CpuSnapshot {
            x: self.x,
            sp_el0: self.sp_el0,
            sp_el1: self.sp_el1,
            pc: self.pc,
            pstate: self.pstate,
            v: self.v,
            fpcr: self.fpcr,
            fpsr: self.fpsr,
            sys: self.sys.clone(),
            timer: self.timer.snapshot(),
            excl: self.excl,
            insn_count: self.insn_count,
            halt_reason: self.halt_reason.clone(),
            wfi_waiting: self.wfi_waiting,
            stop_on_undef: self.stop_on_undef,
        }
    }

    pub fn restore(&mut self, snap: CpuSnapshot) {
        self.x = snap.x;
        self.sp_el0 = snap.sp_el0;
        self.sp_el1 = snap.sp_el1;
        self.pc = snap.pc;
        self.pstate = snap.pstate;
        self.v = snap.v;
        self.fpcr = snap.fpcr;
        self.fpsr = snap.fpsr;
        self.sys = snap.sys;
        self.timer.restore(snap.timer);
        self.excl = snap.excl;
        self.excl_pa = 0;
        self.excl_size = 0;
        self.excl_is_pair = false;
        self.excl_expected_lo = 0;
        self.excl_expected_hi = 0;
        self.excl_stripe_gen = 0;
        self.pending_tlbi_ish = false;
        self.pending_tlbi_epoch = 0;
        self.insn_count = snap.insn_count;
        self.halt_reason = snap.halt_reason;
        self.wfi_waiting = snap.wfi_waiting;
        self.next_timer_deadline_ns = None;
        self.console_rx_wake_budget = 0;
        self.stop_on_undef = snap.stop_on_undef;
        self.unknown_sysregs.clear();
        self.undef_log.clear();
        self.update_tlb_granule();
        self.flush_tlb_all();
        self.invalidate_ic_all();
    }
}

/// Sentinel referencing `jit_chain_index_pc` so shared ABI constants stay linked and verified.
pub const fn jit_chain_index_for_va(va: u64) -> usize {
    jit_chain_index_pc(va)
}
