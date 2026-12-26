//! Main ARM64-to-WebAssembly superblock page compiler.
//!
//! Lowers an analyzed `PageCfg` into a complete, self-contained WebAssembly 2.0 binary module
//! implementing the shared `kido-kirito` ABI contract.

use crate::abi::*;
use crate::cfg::{
    build_page_cfg, build_region_cfg, is_clrex, is_dc_zva, is_dmb, is_dsb, is_mrs_cntvct_or_cntpct,
    is_mrs_daif, is_mrs_fpcr, is_mrs_fpsr, is_mrs_tpidr_el1, is_mrs_tpidrro_el0, is_msr_daifset,
    is_pure_nop_sys_for, is_sev,
    BasicBlock, BlockTerm, PageCfg,
};
use crate::decode::{decode_bitmasks, sign_extend};
use crate::wasm_emit::{
    BlockType, FuncBuilder, ModuleBuilder, ValType, BRANCH_HINT_LIKELY, BRANCH_HINT_UNLIKELY,
};
use std::collections::HashMap;

/// Keying convention for `JitChainEntry.va` in `jit_chain_ptr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainMode {
    /// `JitChainEntry.va` holds the exact target PC; index = `jit_chain_index_pc(va)`.
    ExactPc,
    /// `JitChainEntry.va` holds the page-aligned target base VA (`va & !page_mask`);
    /// index = `(va >> page_shift) & 4095`.
    PageBase,
    /// Disable `return_call_indirect` cross-page chaining (always exit with `EXIT_BRANCH_MISS`).
    Disabled,
}

/// Compilation options for `compile_page`.
#[derive(Clone, Debug)]
pub struct CompileOptions {
    /// Guest virtual address of the start of the code page (page-aligned).
    pub base_va: u64,
    /// Guest code page size in bytes (`4096` or `16384`).
    pub page_size: u32,
    /// Known entry byte offsets inside the page (4-byte aligned, `< page_size`).
    pub entry_offsets: Vec<u32>,
    /// Enable WebAssembly SIMD128 (`v128`) lowering for AdvSIMD and Q loads/stores.
    pub enable_simd: bool,
    /// Enable `return_call_indirect` cross-page chaining and 2-way inline PIC caches.
    pub enable_tail_call_chaining: bool,
    /// Keying mode for `JitChainEntry` lookup.
    pub chain_mode: ChainMode,
    /// Maximum basic blocks compiled per page module.
    pub max_blocks: usize,
    /// Maximum instructions per basic block before splitting.
    pub max_insns_per_block: usize,
    /// If true, FP/SIMD instructions trap via `CPACR_EL1` and delegate to `jit_interp_one`.
    pub fp_trapped: bool,
    /// Enable dedicated `SP`, `X29`, and MRU same-page host pointer caches.
    pub enable_base_cache: bool,
    /// Enable direct structured Wasm `loop` emission for self-loops and natural loops.
    pub enable_structured_loops: bool,
    /// Emit Fast-TLB miss / slow memory paths as compact side exits (`EXIT_INTERP_ONE`) instead
    /// of inline `call jit_slow_*`, eliminating call-clobber register spills in hot loops.
    pub side_exit_slow_mem: bool,
    /// On a Fast-TLB miss inside `emit_fast_tlb_lookup`, attempt a pure no-fault
    /// `env.jit_tlb_refill(cpu_ptr, va, is_write)` refill-and-retry before taking `$SlowMemExit`.
    pub enable_tlb_refill: bool,
    /// Emit WebAssembly `"metadata.code.branch_hint"` custom section marking hot/cold branches.
    pub enable_branch_hints: bool,
    /// Emit WebAssembly Relaxed SIMD FMA (`f32x4.relaxed_{madd,nmadd}`, `f64x2.relaxed_{madd,nmadd}`)
    /// when single-rounding hardware FMA has been runtime-probed on the host engine.
    pub enable_relaxed_simd: bool,
    /// Emit WebAssembly `wide-arithmetic` (`i64.mul_wide_{s,u}`) for `SMULH`/`UMULH` when
    /// supported by the host engine.
    pub enable_wide_arithmetic: bool,
    /// Enable multi-vCPU SharedArrayBuffer SMP memory model (atomic loads/stores, `atomic.fence`,
    /// and safe `jit_interp_one` delegation for `DSB`/`SEV`/LSE/`CAS`).
    pub smp: bool,
    /// When compiling for shared Wasm memory (`SharedArrayBuffer`), declare `env.memory`
    /// with the shared flag (`0x03`, min=1, max=`max_pages`).
    pub shared_memory_max_pages: Option<u32>,
    /// Safety cap on emitted Wasm binary size in bytes (`0` = unlimited).
    pub max_wasm_bytes: usize,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            base_va: 0,
            page_size: 4096,
            entry_offsets: vec![0],
            enable_simd: true,
            enable_tail_call_chaining: true,
            chain_mode: ChainMode::ExactPc,
            max_blocks: 256,
            max_insns_per_block: 128,
            fp_trapped: false,
            enable_base_cache: true,
            enable_structured_loops: true,
            side_exit_slow_mem: false,
            enable_tlb_refill: false,
            enable_branch_hints: true,
            enable_relaxed_simd: false,
            enable_wide_arithmetic: false,
            smp: false,
            shared_memory_max_pages: None,
            max_wasm_bytes: 0,
        }
    }
}

/// Compiler diagnostics and coverage counters for a compiled page.
#[derive(Clone, Debug, Default)]
pub struct CompileStats {
    pub num_blocks: usize,
    pub num_insns: usize,
    pub num_native_insns: usize,
    pub num_fallbacks: usize,
    pub num_fused_conds: usize,
    pub num_dead_nzcv_elims: usize,
    pub num_self_loops: usize,
    pub num_natural_loops: usize,
    pub num_pic_sites: usize,
    pub num_locals: usize,
    pub wasm_bytes_len: usize,
}

/// Compilation output for one guest code page.
#[derive(Clone, Debug)]
pub struct CompiledPage {
    pub wasm_bytes: Vec<u8>,
    pub base_va: u64,
    pub page_size: u32,
    /// Sorted list of `(entry_pc_off, block_id)` directly dispatchable by `run(cpu_ptr, entry_pc_off)`.
    pub block_entries: Vec<(u32, u32)>,
    pub stats: CompileStats,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileError {
    InvalidPageSize(u32),
    EmptyCode,
    NoReachableBlocks,
    OutputTooLarge { bytes: usize, limit: usize },
}

/// Imported function indices in the emitted Wasm module (fixed by ABI).
pub(crate) const FN_SLOW_LOAD: u32 = 0;
pub(crate) const FN_SLOW_STORE: u32 = 1;
pub(crate) const FN_SLOW_LOAD_V128: u32 = 2;
pub(crate) const FN_SLOW_STORE_V128: u32 = 3;
pub(crate) const FN_INTERP_ONE: u32 = 4;
pub(crate) const FN_DC_ZVA: u32 = 5;
pub(crate) const FN_TLB_REFILL: u32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LabelKind {
    SlowMemExit,
    FaultExit,
    BudgetExit,
    TailCallExit,
    DispatchLoop,
    BlockCase(usize),
    NaturalLoop(usize),
    SelfLoop(usize),
    InnerBlock(usize),
    Temp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LazyFlags {
    Materialized,
    Sub { is_64: bool },
    SubImm { is_64: bool, res_local: u32, imm: u64 },
    CmpImm { is_64: bool, lhs_local: u32, imm: u64 },
    CmpReg { is_64: bool, lhs_local: u32, rhs_local: u32 },
    Add { is_64: bool },
    AddImm { is_64: bool, res_local: u32, imm: u64 },
    Logic { is_64: bool, res_local: u32 },
    Fcmp { is_64: bool },
    FcmpZero { is_64: bool },
}

#[derive(Clone, Copy)]
pub(crate) struct PicGlobals {
    pub epoch: u32,
    pub va0: u32,
    pub slot0: u32,
    pub va1: u32,
    pub slot1: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct BaseCacheLocals {
    pub page: u32,
    pub host: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BaseCacheSlot {
    Sp,
    Fp,
    Mru,
}

/// Active intra-block translated base pointer for folding consecutive same-base constant-offset
/// loads/stores directly into Wasm memarg offsets (`host_addr + delta`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockMemAnchor {
    pub rn: u32,
    pub rn_local: Option<u32>,
    pub base_off: i64,
    pub is_write: bool,
}

pub(crate) struct CompilerCtx<'a> {
    pub cfg: &'a PageCfg,
    pub opts: &'a CompileOptions,
    pub fb: FuncBuilder,
    pub stats: CompileStats,

    // Type / helper function indices
    pub ty_run: u32,
    pub fn_fma_f32: Option<u32>,
    pub fn_fma_f64: Option<u32>,
    pub fn_crc32: Option<u32>,
    pub fn_lookup_bid: Option<u32>,
    pub g_fma_fallback: Option<u32>,
    pub pic_globals: Vec<PicGlobals>,

    // Fixed parameter locals
    pub l_cpu: u32,
    pub l_entry_off: u32,
    pub l_base: u32,

    // Core control locals
    pub l_bid: u32,
    pub l_loop_entry: Option<u32>,
    pub l_budget: u32,
    pub l_budget_start: u32,

    // Lazy NZCV locals (allocated iff cfg.uses_nzcv)
    pub l_nzcv: Option<u32>,
    pub l_fl_lhs: Option<u32>,
    pub l_fl_rhs: Option<u32>,
    pub l_fl_res: Option<u32>,
    pub l_fl_f32_a: Option<u32>,
    pub l_fl_f32_b: Option<u32>,
    pub l_fl_f64_a: Option<u32>,
    pub l_fl_f64_b: Option<u32>,
    pub lazy_flags: LazyFlags,

    // Scratch locals
    pub l_t64_a: u32,
    pub l_t64_b: u32,
    pub l_t64_c: u32,
    pub l_t64_d: u32,
    pub l_t32_a: u32,
    pub l_t32_b: u32,
    pub l_t32_c: u32,
    pub l_f32_a: Option<u32>,
    pub l_f32_b: Option<u32>,
    pub l_f64_a: Option<u32>,
    pub l_f64_b: Option<u32>,
    pub l_v128_a: Option<u32>,
    pub l_v128_b: Option<u32>,

    // Memory / FastTLB locals (allocated iff cfg.uses_memory)
    pub l_tlb_ptr: Option<u32>,
    pub l_tlb_mask: Option<u32>,
    pub l_page_shift: Option<u32>,
    pub l_page_mask: Option<u32>,
    pub l_read_mask: Option<u32>,
    pub l_read_exp: Option<u32>,
    pub l_write_mask: Option<u32>,
    pub l_write_exp: Option<u32>,
    pub l_excl_valid: Option<u32>,
    pub l_va: Option<u32>,
    pub l_va_page: Option<u32>,
    pub l_page_off: Option<u32>,
    pub l_host_addr: Option<u32>,
    pub l_tlb_entry: Option<u32>,

    pub cache_sp_r: Option<BaseCacheLocals>,
    pub cache_sp_w: Option<BaseCacheLocals>,
    pub cache_fp_r: Option<BaseCacheLocals>,
    pub cache_fp_w: Option<BaseCacheLocals>,
    pub cache_mru_r: Option<BaseCacheLocals>,
    pub cache_mru_w: Option<BaseCacheLocals>,

    // Promoted GPR locals (0..30 = X0..X30, 31 = SP)
    pub gpr_locals: [Option<u32>; 32],
    // Promoted VREG locals (v128, only when opts.enable_simd)
    pub vreg_locals: [Option<u32>; 32],

    // Control flow label stack
    pub labels: Vec<LabelKind>,
    // Top-level dispatchable blocks `(block_id -> dispatch_idx)`
    pub dispatch_map: HashMap<usize, u32>,
    pub dispatch_blocks: Vec<usize>,
    // Interior entries of multi-entry NaturalLoops `(interior_bid -> (header_d_idx, sub_idx >= 1))`
    pub loop_entry_map: HashMap<usize, (u32, u32)>,
    // Sorted `(start_off, packed_dispatch_code)` where `code = (sub_idx << 16) | d_idx`
    pub all_entries: Vec<(i32, u32)>,
    // Primary entry `(offset, dispatch_code)` for 1-compare fast-path dispatch before `fn_lookup_bid`
    pub primary_entry: Option<(i32, u32)>,
    // Return-site entries `(rel_off, dispatch_code)` for intra-region `BL`/`BLR` calls (fast `RET`!)
    pub ret_entries: Vec<(i32, u32)>,
    // Uncommitted instruction count inside current basic block
    pub pending_insns: u32,
    // Intra-block translated base pointer anchor (cleared on block entry, rn write, or any other mem op)
    pub block_mem_anchor: Option<BlockMemAnchor>,
}

/// Emit a compact internal ARMv8 CRC32 / CRC32C helper `(acc: i32, data: i64, nbits: i32, poly: i32) -> i32`.
fn build_crc32_helper() -> Vec<u8> {
    let mut fb = FuncBuilder::new(4);
    // params: 0=acc(i32), 1=data(i64), 2=nbits(i32), 3=poly(i32)
    let l_bit = fb.add_local(ValType::I32);
    fb.loop_(BlockType::Void);
    // l_bit = (acc ^ (data as i32)) & 1
    fb.local_get(0);
    fb.local_get(1);
    fb.i32_wrap_i64();
    fb.i32_xor();
    fb.i32_const(1);
    fb.i32_and();
    fb.local_set(l_bit);
    // acc = (acc >>u 1) ^ (if l_bit != 0 { poly } else { 0 })
    fb.local_get(0);
    fb.i32_const(1);
    fb.i32_shr_u();
    fb.local_get(3);
    fb.i32_const(0);
    fb.local_get(l_bit);
    fb.select();
    fb.i32_xor();
    fb.local_set(0);
    // data >>= 1
    fb.local_get(1);
    fb.i64_const(1);
    fb.i64_shr_u();
    fb.local_set(1);
    // nbits -= 1; br_if 0 (nbits > 0)
    fb.local_get(2);
    fb.i32_const(1);
    fb.i32_sub();
    fb.local_tee(2);
    fb.br_if(0);
    fb.end();
    fb.local_get(0);
    fb.finish_body()
}

/// Evaluate ARM64 condition `cond` (`0..15`) against a compile-time 4-bit `nzcv_imm` (`N=bit3, Z=bit2, C=bit1, V=bit0`).
#[inline]
fn eval_const_nzcv(cond: u32, nzcv_imm: u32) -> bool {
    let n = ((nzcv_imm >> 3) & 1) != 0;
    let z = ((nzcv_imm >> 2) & 1) != 0;
    let c = ((nzcv_imm >> 1) & 1) != 0;
    let v = (nzcv_imm & 1) != 0;
    match cond & 0xF {
        0 => z,
        1 => !z,
        2 => c,
        3 => !c,
        4 => n,
        5 => !n,
        6 => v,
        7 => !v,
        8 => c && !z,
        9 => !c || z,
        10 => n == v,
        11 => n != v,
        12 => !z && (n == v),
        13 => z || (n != v),
        _ => true,
    }
}

/// Emit a compact balanced binary-search helper `(entry_off: i32) -> i32` returning the packed
/// dispatch code `>= 0` (`(sub_idx << 16) | d_idx`) or `-1` on miss.
fn build_lookup_bid_helper(entries: &[(i32, u32)]) -> Vec<u8> {
    fn emit_search(fb: &mut FuncBuilder, entries: &[(i32, u32)]) {
        if entries.len() <= 4 {
            for &(off, code) in entries {
                fb.local_get(0);
                fb.i32_const(off);
                fb.i32_eq();
                fb.if_(BlockType::Void);
                fb.i32_const(code as i32);
                fb.return_();
                fb.end();
            }
            return;
        }
        let mid = entries.len() / 2;
        let (mid_off, mid_code) = entries[mid];
        fb.local_get(0);
        fb.i32_const(mid_off);
        fb.i32_lt_s();
        fb.if_(BlockType::Void);
        emit_search(fb, &entries[..mid]);
        fb.else_();
        fb.local_get(0);
        fb.i32_const(mid_off);
        fb.i32_eq();
        fb.if_(BlockType::Void);
        fb.i32_const(mid_code as i32);
        fb.return_();
        fb.end();
        emit_search(fb, &entries[mid + 1..]);
        fb.end();
    }

    let mut fb = FuncBuilder::new(1);
    emit_search(&mut fb, entries);
    fb.i32_const(-1);
    fb.finish_body()
}

/// Compile a 4 KiB or 16 KiB guest ARM64 code page into a WebAssembly binary module.
pub fn compile_page(code: &[u8], opts: &CompileOptions) -> Result<CompiledPage, CompileError> {
    if opts.page_size == 0 || !opts.page_size.is_power_of_two() || opts.page_size < 4096 || opts.page_size > 65536 {
        return Err(CompileError::InvalidPageSize(opts.page_size));
    }
    if code.len() < 4 {
        return Err(CompileError::EmptyCode);
    }

    let cfg = build_page_cfg(
        code,
        opts.base_va,
        opts.page_size,
        &opts.entry_offsets,
        opts.max_blocks.max(1),
        opts.max_insns_per_block.max(1),
        opts.enable_simd,
        opts.fp_trapped,
        opts.enable_structured_loops,
    );

    compile_from_cfg(cfg, opts)
}

/// Compile a position-independent single-page or multi-page guest ARM64 region into a WebAssembly
/// binary module using `fetch_insn(va)` to read instructions across mapped pages.
pub fn compile_region<F: FnMut(u64) -> Option<u32>>(
    opts: &CompileOptions,
    fetch_insn: F,
) -> Result<CompiledPage, CompileError> {
    if opts.page_size == 0 || !opts.page_size.is_power_of_two() || opts.page_size < 4096 || opts.page_size > 65536 {
        return Err(CompileError::InvalidPageSize(opts.page_size));
    }
    let cfg = build_region_cfg(
        opts.base_va,
        opts.page_size,
        &opts.entry_offsets,
        opts.max_blocks.max(1),
        opts.max_insns_per_block.max(1),
        opts.enable_simd,
        opts.fp_trapped,
        opts.enable_structured_loops,
        fetch_insn,
    );
    compile_from_cfg(cfg, opts)
}

fn compile_from_cfg(cfg: PageCfg, opts: &CompileOptions) -> Result<CompiledPage, CompileError> {

    if cfg.blocks.is_empty() {
        return Err(CompileError::NoReachableBlocks);
    }

    let mut mb = ModuleBuilder::new();

    // Register shared ABI function types.
    let ty_run = mb.add_type(&[ValType::I32, ValType::I32], &[ValType::I32]);
    let ty_slow_load = mb.add_type(&[ValType::I32, ValType::I64, ValType::I32], &[ValType::I64]);
    let ty_slow_store = mb.add_type(
        &[ValType::I32, ValType::I64, ValType::I64, ValType::I32],
        &[ValType::I32],
    );
    let ty_slow_v128 = mb.add_type(&[ValType::I32, ValType::I64, ValType::I32], &[ValType::I32]);
    let ty_interp_dc = mb.add_type(&[ValType::I32, ValType::I64], &[ValType::I32]);

    // Register ABI imports (`env`).
    if let Some(max_pages) = opts.shared_memory_max_pages {
        mb.import_memory_shared("env", "memory", 1, max_pages.max(1));
    } else {
        mb.import_memory("env", "memory", 1, None);
    }
    mb.import_table("env", "jit_table", ValType::FuncRef, 0, None);
    let f0 = mb.import_func("env", "jit_slow_load", ty_slow_load);
    let f1 = mb.import_func("env", "jit_slow_store", ty_slow_store);
    let f2 = mb.import_func("env", "jit_slow_load_v128", ty_slow_v128);
    let f3 = mb.import_func("env", "jit_slow_store_v128", ty_slow_v128);
    let f4 = mb.import_func("env", "jit_interp_one", ty_interp_dc);
    let f5 = mb.import_func("env", "jit_dc_zva", ty_interp_dc);
    let f6 = mb.import_func("env", "jit_tlb_refill", ty_slow_v128);
    debug_assert_eq!(
        (f0, f1, f2, f3, f4, f5, f6),
        (
            FN_SLOW_LOAD,
            FN_SLOW_STORE,
            FN_SLOW_LOAD_V128,
            FN_SLOW_STORE_V128,
            FN_INTERP_ONE,
            FN_DC_ZVA,
            FN_TLB_REFILL
        )
    );

    // Optional globals for exact f64 FMA fallback and 2-way inline PIC caches.
    let use_relaxed_fma = opts.enable_simd && opts.enable_relaxed_simd;
    let g_fma_fallback = if cfg.uses_fma_f64 && !opts.fp_trapped && !use_relaxed_fma {
        Some(mb.add_global_i32(true, 0))
    } else {
        None
    };

    let mut pic_globals = Vec::new();
    if opts.enable_tail_call_chaining && opts.chain_mode != ChainMode::Disabled {
        for _ in 0..cfg.num_pic_sites {
            let epoch = mb.add_global_i32(true, 0);
            let va0 = mb.add_global_i64(true, -1);
            let slot0 = mb.add_global_i32(true, 0);
            let va1 = mb.add_global_i64(true, -1);
            let slot1 = mb.add_global_i32(true, 0);
            pic_globals.push(PicGlobals {
                epoch,
                va0,
                slot0,
                va1,
                slot1,
            });
        }
    }

    // Optional internal exact IEEE-754 FMA helpers (omitted when Relaxed SIMD hardware FMA is active).
    let fn_fma_f32 = if cfg.uses_fma_f32 && !opts.fp_trapped && !use_relaxed_fma {
        let ty = mb.add_type(&[ValType::F32, ValType::F32, ValType::F32], &[ValType::F32]);
        let body = crate::fp_simd::build_fma_f32_helper();
        Some(mb.add_func(ty, body))
    } else {
        None
    };

    let fn_fma_f64 = if cfg.uses_fma_f64 && !opts.fp_trapped && !use_relaxed_fma {
        let ty = mb.add_type(&[ValType::F64, ValType::F64, ValType::F64], &[ValType::F64]);
        let body = crate::fp_simd::build_fma_f64_helper(g_fma_fallback.unwrap());
        Some(mb.add_func(ty, body))
    } else {
        None
    };

    let fn_crc32 = if cfg.uses_crc32 {
        let ty = mb.add_type(&[ValType::I32, ValType::I64, ValType::I32, ValType::I32], &[ValType::I32]);
        let body = build_crc32_helper();
        Some(mb.add_func(ty, body))
    } else {
        None
    };

    // Build dispatch tables (top-level blocks + multi-entry NaturalLoop interior entries).
    let mut dispatch_blocks = Vec::new();
    let mut dispatch_map = HashMap::new();
    for blk in &cfg.blocks {
        if !cfg.interior_blocks[blk.id] {
            let d_idx = dispatch_blocks.len() as u32;
            dispatch_map.insert(blk.id, d_idx);
            dispatch_blocks.push(blk.id);
        }
    }
    let mut loop_entry_map: HashMap<usize, (u32, u32)> = HashMap::new();
    for (&h, entries) in &cfg.loop_interior_entries {
        let d_h = dispatch_map[&h];
        for (idx, &k) in entries.iter().enumerate() {
            loop_entry_map.insert(k, (d_h, (idx + 1) as u32));
        }
    }
    let mut all_entries: Vec<(i32, u32)> =
        Vec::with_capacity(dispatch_blocks.len() + loop_entry_map.len());
    for (d_idx, &bid) in dispatch_blocks.iter().enumerate() {
        all_entries.push((cfg.blocks[bid].start_off, d_idx as u32));
    }
    for (&k, &(d_h, sub_idx)) in &loop_entry_map {
        all_entries.push((cfg.blocks[k].start_off, (sub_idx << 16) | d_h));
    }
    all_entries.sort_unstable_by_key(|&(off, _)| off);

    // Emit ONE shared entry lookup helper per module (eliminates O(blocks * indirect_branches) bloat!).
    let fn_lookup_bid = if all_entries.len() > 2 {
        let ty = mb.add_type(&[ValType::I32], &[ValType::I32]);
        let body = build_lookup_bid_helper(&all_entries);
        Some(mb.add_func(ty, body))
    } else {
        None
    };

    // Build `run(cpu_ptr: i32, entry_pc_off: i32) -> i32`.
    let mut ctx = CompilerCtx::new(
        &cfg,
        opts,
        ty_run,
        fn_fma_f32,
        fn_fma_f64,
        fn_crc32,
        fn_lookup_bid,
        g_fma_fallback,
        pic_globals,
        dispatch_blocks,
        dispatch_map,
        loop_entry_map,
        all_entries,
    );
    ctx.compile_run_function();

    let (run_body, run_hints) = ctx.fb.finish_body_with_hints();
    let run_fn_idx = mb.add_func_with_hints(ty_run, run_body, run_hints);
    mb.export_func("run", run_fn_idx);

    let wasm_bytes = mb.finish();
    if opts.max_wasm_bytes > 0 && wasm_bytes.len() > opts.max_wasm_bytes {
        return Err(CompileError::OutputTooLarge {
            bytes: wasm_bytes.len(),
            limit: opts.max_wasm_bytes,
        });
    }
    let mut stats = ctx.stats;
    stats.num_blocks = cfg.blocks.len();
    stats.num_natural_loops = cfg.natural_loops.len();
    stats.num_self_loops = cfg.blocks.iter().filter(|b| b.is_self_loop).count();
    stats.num_pic_sites = ctx.pic_globals.len();
    stats.num_locals = ctx.fb.local_count();
    stats.wasm_bytes_len = wasm_bytes.len();

    // External entry points returned to the runtime cover ONLY the root page (`0..page_size`).
    let block_entries: Vec<(u32, u32)> = ctx
        .all_entries
        .into_iter()
        .filter_map(|(off, code)| {
            if off >= 0 && (off as u32) < opts.page_size {
                Some((off as u32, code))
            } else {
                None
            }
        })
        .collect();

    Ok(CompiledPage {
        wasm_bytes,
        base_va: opts.base_va,
        page_size: opts.page_size,
        block_entries,
        stats,
    })
}

impl<'a> CompilerCtx<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        cfg: &'a PageCfg,
        opts: &'a CompileOptions,
        ty_run: u32,
        fn_fma_f32: Option<u32>,
        fn_fma_f64: Option<u32>,
        fn_crc32: Option<u32>,
        fn_lookup_bid: Option<u32>,
        g_fma_fallback: Option<u32>,
        pic_globals: Vec<PicGlobals>,
        dispatch_blocks: Vec<usize>,
        dispatch_map: HashMap<usize, u32>,
        loop_entry_map: HashMap<usize, (u32, u32)>,
        all_entries: Vec<(i32, u32)>,
    ) -> Self {
        let mut fb = FuncBuilder::new(2);
        let l_cpu = 0;
        let l_entry_off = 1;
        let l_base = fb.add_local(ValType::I64);

        let l_bid = fb.add_local(ValType::I32);
        let l_loop_entry = if loop_entry_map.is_empty() {
            None
        } else {
            Some(fb.add_local(ValType::I32))
        };
        let l_budget = fb.add_local(ValType::I32);
        let l_budget_start = fb.add_local(ValType::I32);

        let (l_nzcv, l_fl_lhs, l_fl_rhs, l_fl_res, l_fl_f32_a, l_fl_f32_b, l_fl_f64_a, l_fl_f64_b) =
            if cfg.uses_nzcv {
                let (fa, fb32, da, db) = if cfg.used_vregs != 0 {
                    (
                        Some(fb.add_local(ValType::F32)),
                        Some(fb.add_local(ValType::F32)),
                        Some(fb.add_local(ValType::F64)),
                        Some(fb.add_local(ValType::F64)),
                    )
                } else {
                    (None, None, None, None)
                };
                (
                    Some(fb.add_local(ValType::I32)),
                    Some(fb.add_local(ValType::I64)),
                    Some(fb.add_local(ValType::I64)),
                    Some(fb.add_local(ValType::I64)),
                    fa,
                    fb32,
                    da,
                    db,
                )
            } else {
                (None, None, None, None, None, None, None, None)
            };

        let l_t64_a = fb.add_local(ValType::I64);
        let l_t64_b = fb.add_local(ValType::I64);
        let l_t64_c = fb.add_local(ValType::I64);
        let l_t64_d = fb.add_local(ValType::I64);
        let l_t32_a = fb.add_local(ValType::I32);
        let l_t32_b = fb.add_local(ValType::I32);
        let l_t32_c = fb.add_local(ValType::I32);

        let (l_f32_a, l_f32_b, l_f64_a, l_f64_b) = if cfg.used_vregs != 0 {
            (
                Some(fb.add_local(ValType::F32)),
                Some(fb.add_local(ValType::F32)),
                Some(fb.add_local(ValType::F64)),
                Some(fb.add_local(ValType::F64)),
            )
        } else {
            (None, None, None, None)
        };

        let (l_v128_a, l_v128_b) = if opts.enable_simd && cfg.used_vregs != 0 {
            (
                Some(fb.add_local(ValType::V128)),
                Some(fb.add_local(ValType::V128)),
            )
        } else {
            (None, None)
        };

        let (
            l_tlb_ptr,
            l_tlb_mask,
            l_page_shift,
            l_page_mask,
            l_read_mask,
            l_read_exp,
            l_write_mask,
            l_write_exp,
            l_excl_valid,
            l_va,
            l_va_page,
            l_page_off,
            l_host_addr,
            l_tlb_entry,
            cache_sp_r,
            cache_sp_w,
            cache_fp_r,
            cache_fp_w,
            cache_mru_r,
            cache_mru_w,
        ) = if cfg.uses_memory {
            let m = cfg.mem_usage;
            let mk_pair = |fb: &mut FuncBuilder| BaseCacheLocals {
                page: fb.add_local(ValType::I64),
                host: fb.add_local(ValType::I32),
            };
            (
                Some(fb.add_local(ValType::I32)),
                Some(fb.add_local(ValType::I32)),
                Some(fb.add_local(ValType::I64)),
                Some(fb.add_local(ValType::I32)),
                if m.read { Some(fb.add_local(ValType::I32)) } else { None },
                if m.read { Some(fb.add_local(ValType::I32)) } else { None },
                if m.write { Some(fb.add_local(ValType::I32)) } else { None },
                if m.write { Some(fb.add_local(ValType::I32)) } else { None },
                if m.write || m.exclusive { Some(fb.add_local(ValType::I32)) } else { None },
                Some(fb.add_local(ValType::I64)),
                Some(fb.add_local(ValType::I64)),
                Some(fb.add_local(ValType::I32)),
                Some(fb.add_local(ValType::I32)),
                Some(fb.add_local(ValType::I32)),
                if opts.enable_base_cache && m.sp_read { Some(mk_pair(&mut fb)) } else { None },
                if opts.enable_base_cache && m.sp_write { Some(mk_pair(&mut fb)) } else { None },
                if opts.enable_base_cache && m.fp_read { Some(mk_pair(&mut fb)) } else { None },
                if opts.enable_base_cache && m.fp_write { Some(mk_pair(&mut fb)) } else { None },
                if opts.enable_base_cache && m.other_read { Some(mk_pair(&mut fb)) } else { None },
                if opts.enable_base_cache && m.other_write { Some(mk_pair(&mut fb)) } else { None },
            )
        } else {
            (
                None, None, None, None, None, None, None, None, None, None, None, None, None, None,
                None, None, None, None, None, None,
            )
        };

        let has_loop =
            !cfg.natural_loops.is_empty() || cfg.blocks.iter().any(|b| b.is_self_loop);
        // Loop units amortize full register promotion over many iterations. Non-loop units only
        // promote GPRs referenced >= 3 times (plus SP when used as memory base), cutting cold-reg
        // prologue/epilogue traffic on call-heavy functions while keeping hot BEAM/awk/ABI regs fast!
        let mut gpr_locals = [None; 32];
        for r in 0..32u32 {
            let hot = has_loop
                || cfg.gpr_use_counts[r as usize] >= 3
                || (r == 31 && cfg.uses_sp_mem);
            if hot && (cfg.used_gprs & (1u32 << r)) != 0 {
                gpr_locals[r as usize] = Some(fb.add_local(ValType::I64));
            }
        }

        let mut vreg_locals = [None; 32];
        if opts.enable_simd && has_loop {
            for r in 0..32u32 {
                if (cfg.used_vregs & (1u32 << r)) != 0 {
                    vreg_locals[r as usize] = Some(fb.add_local(ValType::V128));
                }
            }
        }

        let primary_entry = opts
            .entry_offsets
            .first()
            .and_then(|&off| all_entries.iter().find(|&&(o, _)| o == off as i32).copied())
            .or_else(|| all_entries.first().copied());

        // Collect all intra-region `BL`/`BLR` return sites (`pc + 4`) for zero-call `RET` dispatch!
        let mut ret_entries: Vec<(i32, u32)> = Vec::new();
        for blk in &cfg.blocks {
            let is_call = matches!(
                blk.term,
                BlockTerm::BranchImm { is_bl: true, .. } | BlockTerm::Indirect { is_link: true, .. }
            );
            if is_call {
                let ret_off = blk.start_off.wrapping_add((blk.insns.len() as i32) * 4);
                if let Ok(idx) = all_entries.binary_search_by_key(&ret_off, |&(o, _)| o) {
                    let pair = all_entries[idx];
                    if !ret_entries.contains(&pair) {
                        ret_entries.push(pair);
                    }
                }
            }
        }

        Self {
            cfg,
            opts,
            fb,
            stats: CompileStats::default(),
            ty_run,
            fn_fma_f32,
            fn_fma_f64,
            fn_crc32,
            fn_lookup_bid,
            g_fma_fallback,
            pic_globals,
            l_cpu,
            l_entry_off,
            l_base,
            l_bid,
            l_loop_entry,
            l_budget,
            l_budget_start,
            l_nzcv,
            l_fl_lhs,
            l_fl_rhs,
            l_fl_res,
            l_fl_f32_a,
            l_fl_f32_b,
            l_fl_f64_a,
            l_fl_f64_b,
            lazy_flags: LazyFlags::Materialized,
            l_t64_a,
            l_t64_b,
            l_t64_c,
            l_t64_d,
            l_t32_a,
            l_t32_b,
            l_t32_c,
            l_f32_a,
            l_f32_b,
            l_f64_a,
            l_f64_b,
            l_v128_a,
            l_v128_b,
            l_tlb_ptr,
            l_tlb_mask,
            l_page_shift,
            l_page_mask,
            l_read_mask,
            l_read_exp,
            l_write_mask,
            l_write_exp,
            l_excl_valid,
            l_va,
            l_va_page,
            l_page_off,
            l_host_addr,
            l_tlb_entry,
            cache_sp_r,
            cache_sp_w,
            cache_fp_r,
            cache_fp_w,
            cache_mru_r,
            cache_mru_w,
            gpr_locals,
            vreg_locals,
            labels: Vec::new(),
            dispatch_map,
            dispatch_blocks,
            loop_entry_map,
            all_entries,
            primary_entry,
            ret_entries,
            pending_insns: 0,
            block_mem_anchor: None,
        }
    }

    // ---- Label stack helpers ----
    #[inline]
    pub(crate) fn push_block(&mut self, kind: LabelKind, bt: BlockType) {
        self.fb.block(bt);
        self.labels.push(kind);
    }
    #[inline]
    pub(crate) fn push_loop(&mut self, kind: LabelKind, bt: BlockType) {
        self.fb.loop_(bt);
        self.labels.push(kind);
    }
    #[inline]
    pub(crate) fn push_if(&mut self, bt: BlockType) {
        self.fb.if_(bt);
        self.labels.push(LabelKind::Temp);
    }
    #[inline]
    pub(crate) fn push_if_hinted(&mut self, bt: BlockType, hint: u8) {
        if self.opts.enable_branch_hints {
            self.fb.if_hinted(bt, hint);
        } else {
            self.fb.if_(bt);
        }
        self.labels.push(LabelKind::Temp);
    }
    #[inline]
    pub(crate) fn emit_br_if_hinted(&mut self, depth: u32, hint: u8) {
        if self.opts.enable_branch_hints {
            self.fb.br_if_hinted(depth, hint);
        } else {
            self.fb.br_if(depth);
        }
    }
    #[inline]
    pub(crate) fn pop_end(&mut self) {
        self.fb.end();
        let popped = self.labels.pop();
        debug_assert!(popped.is_some());
    }
    #[inline]
    pub(crate) fn depth_of(&self, target: LabelKind) -> Option<u32> {
        self.labels
            .iter()
            .rev()
            .position(|k| *k == target)
            .map(|p| p as u32)
    }

    // ---- Register load/store helpers ----
    #[inline]
    pub(crate) fn emit_read_gpr(&mut self, r: u32) {
        if r == 31 {
            self.fb.i64_const(0);
        } else if let Some(loc) = self.gpr_locals[r as usize] {
            self.fb.local_get(loc);
        } else {
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, off_x(r));
        }
    }

    #[inline]
    pub(crate) fn emit_read_gpr_sp(&mut self, r: u32) {
        if let Some(loc) = self.gpr_locals[r as usize] {
            self.fb.local_get(loc);
        } else if r == 31 {
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, OFF_SP_ACTIVE);
        } else {
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, off_x(r));
        }
    }

    /// Ensure lazy flags do not alias `loc` before `loc` is overwritten.
    pub(crate) fn detach_lazy_if_uses(&mut self, loc: u32) {
        if let Some(a) = self.block_mem_anchor {
            if a.rn_local == Some(loc) {
                self.block_mem_anchor = None;
            }
        }
        match self.lazy_flags {
            LazyFlags::SubImm { is_64, res_local, imm } if res_local == loc => {
                let dst = self.l_fl_res.unwrap();
                self.fb.local_get(loc);
                self.fb.local_set(dst);
                self.lazy_flags = LazyFlags::SubImm { is_64, res_local: dst, imm };
            }
            LazyFlags::AddImm { is_64, res_local, imm } if res_local == loc => {
                let dst = self.l_fl_res.unwrap();
                self.fb.local_get(loc);
                self.fb.local_set(dst);
                self.lazy_flags = LazyFlags::AddImm { is_64, res_local: dst, imm };
            }
            LazyFlags::Logic { is_64, res_local } if res_local == loc => {
                let dst = self.l_fl_res.unwrap();
                self.fb.local_get(loc);
                self.fb.local_set(dst);
                self.lazy_flags = LazyFlags::Logic { is_64, res_local: dst };
            }
            LazyFlags::CmpImm { is_64, lhs_local, imm } if lhs_local == loc => {
                let dst = self.l_fl_lhs.unwrap();
                self.fb.local_get(loc);
                self.fb.local_set(dst);
                self.lazy_flags = LazyFlags::CmpImm { is_64, lhs_local: dst, imm };
            }
            LazyFlags::CmpReg { is_64, mut lhs_local, mut rhs_local }
                if lhs_local == loc || rhs_local == loc =>
            {
                if lhs_local == loc {
                    let dst = self.l_fl_lhs.unwrap();
                    self.fb.local_get(loc);
                    self.fb.local_set(dst);
                    lhs_local = dst;
                }
                if rhs_local == loc {
                    let dst = self.l_fl_rhs.unwrap();
                    self.fb.local_get(loc);
                    self.fb.local_set(dst);
                    rhs_local = dst;
                }
                self.lazy_flags = LazyFlags::CmpReg { is_64, lhs_local, rhs_local };
            }
            _ => {}
        }
    }

    /// Write top-of-stack `i64` to GPR `r` (drops if `r == 31`).
    #[inline]
    pub(crate) fn emit_write_gpr(&mut self, r: u32) {
        if r == 31 {
            self.fb.drop();
            return;
        }
        if let Some(a) = self.block_mem_anchor {
            if a.rn == r {
                self.block_mem_anchor = None;
            }
        }
        if let Some(loc) = self.gpr_locals[r as usize] {
            // Note: value is ALREADY on stack! Save to temp if detach needs to emit code, or detach safely:
            // Since `detach_lazy_if_uses` leaves stack height unchanged, it's safe even with value on stack!
            self.detach_lazy_if_uses(loc);
            self.fb.local_set(loc);
        } else {
            self.fb.local_set(self.l_t64_d);
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(self.l_t64_d);
            self.fb.i64_store(3, off_x(r));
        }
    }

    /// Write top-of-stack `i64` to GPR `r` or `SP` (`r == 31`).
    #[inline]
    pub(crate) fn emit_write_gpr_sp(&mut self, r: u32) {
        if let Some(a) = self.block_mem_anchor {
            if a.rn == r {
                self.block_mem_anchor = None;
            }
        }
        if let Some(loc) = self.gpr_locals[r as usize] {
            self.detach_lazy_if_uses(loc);
            self.fb.local_set(loc);
        } else {
            self.fb.local_set(self.l_t64_d);
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(self.l_t64_d);
            self.fb.i64_store(3, if r == 31 { OFF_SP_ACTIVE } else { off_x(r) });
        }
    }

    /// Emit position-independent guest virtual address `l_base + (va - cfg.base_va)`.
    #[inline]
    pub(crate) fn emit_va(&mut self, va: u64) {
        self.fb.local_get(self.l_base);
        let delta = va.wrapping_sub(self.cfg.base_va) as i64;
        if delta != 0 {
            self.fb.i64_const(delta);
            self.fb.i64_add();
        }
    }

    // ---- State load / flush / reload ----
    fn emit_load_promoted_state(&mut self) {
        for r in 0..32u32 {
            if let Some(loc) = self.gpr_locals[r as usize] {
                self.fb.local_get(self.l_cpu);
                self.fb.i64_load(3, if r == 31 { OFF_SP_ACTIVE } else { off_x(r) });
                self.fb.local_set(loc);
            }
        }
        if self.opts.enable_simd {
            for r in 0..32u32 {
                if let Some(loc) = self.vreg_locals[r as usize] {
                    self.fb.local_get(self.l_cpu);
                    self.fb.v128_load(4, off_v(r));
                    self.fb.local_set(loc);
                }
            }
        }
        if let Some(l_nzcv) = self.l_nzcv {
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_PSTATE);
            self.fb.i32_const(0xF000_0000u32 as i32);
            self.fb.i32_and();
            self.fb.local_set(l_nzcv);
        }
        self.lazy_flags = LazyFlags::Materialized;
    }

    fn emit_load_tlb_state(&mut self) {
        if !self.cfg.uses_memory {
            return;
        }
        let l_tlb_ptr = self.l_tlb_ptr.unwrap();
        let l_tlb_mask = self.l_tlb_mask.unwrap();
        let l_page_shift = self.l_page_shift.unwrap();
        let l_page_mask = self.l_page_mask.unwrap();

        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_TLB_PTR);
        self.fb.local_set(l_tlb_ptr);

        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_TLB_MASK);
        self.fb.local_set(l_tlb_mask);

        // page_shift & page_mask = (1 << shift) - 1
        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_TLB_PAGE_SHIFT);
        self.fb.local_tee(self.l_t32_a);
        self.fb.i64_extend_i32_u();
        self.fb.local_set(l_page_shift);

        self.fb.i32_const(1);
        self.fb.local_get(self.l_t32_a);
        self.fb.i32_shl();
        self.fb.i32_const(1);
        self.fb.i32_sub();
        self.fb.local_set(l_page_mask);

        // tlb_gen_shifted -> t32_a
        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_TLB_GEN_SHIFTED);
        self.fb.local_set(self.l_t32_a);

        // read_mask = 0xFFFF_FF00 | el_perm_read; read_exp = tlb_gen_shifted | el_perm_read
        if let (Some(l_read_mask), Some(l_read_exp)) = (self.l_read_mask, self.l_read_exp) {
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_EL_PERM_READ);
            self.fb.local_tee(l_read_exp);
            self.fb.i32_const(TLB_META_GEN_MASK as i32);
            self.fb.i32_or();
            self.fb.local_set(l_read_mask);

            self.fb.local_get(self.l_t32_a);
            self.fb.local_get(l_read_exp);
            self.fb.i32_or();
            self.fb.local_set(l_read_exp);
        }

        // write_mask = 0xFFFF_FF80 | el_perm_write; write_exp = tlb_gen_shifted | el_perm_write
        if let (Some(l_write_mask), Some(l_write_exp)) = (self.l_write_mask, self.l_write_exp) {
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_EL_PERM_WRITE);
            self.fb.local_tee(l_write_exp);
            self.fb.i32_const((TLB_META_GEN_MASK | TLB_META_HAS_JIT_CODE) as i32);
            self.fb.i32_or();
            self.fb.local_set(l_write_mask);

            self.fb.local_get(self.l_t32_a);
            self.fb.local_get(l_write_exp);
            self.fb.i32_or();
            self.fb.local_set(l_write_exp);
        }

        if let Some(l_excl_valid) = self.l_excl_valid {
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_EXCL_VALID);
            self.fb.local_set(l_excl_valid);
        }

        self.emit_invalidate_base_caches();
    }

    pub(crate) fn emit_invalidate_base_caches(&mut self) {
        let caches = [
            self.cache_sp_r,
            self.cache_sp_w,
            self.cache_fp_r,
            self.cache_fp_w,
            self.cache_mru_r,
            self.cache_mru_w,
        ];
        for c in caches.into_iter().flatten() {
            self.fb.i64_const(-1);
            self.fb.local_set(c.page);
        }
    }

    /// Commit `self.pending_insns` into `l_budget` (executed count is derived as `l_budget_start - l_budget`!).
    pub(crate) fn emit_commit_pending_insns(&mut self) {
        if self.pending_insns == 0 {
            return;
        }
        let n = self.pending_insns;
        self.pending_insns = 0;
        self.fb.local_get(self.l_budget);
        self.fb.i32_const(n as i32);
        self.fb.i32_sub();
        self.fb.local_set(self.l_budget);
    }

    /// Flush written GPRs, written Vregs, NZCV (materializing lazy flags), `insn_count`, and `insn_budget`.
    /// Note: preserves `self.lazy_flags` if `keep_lazy == true` (for cold exit branches!).
    pub(crate) fn emit_flush_state(&mut self, keep_lazy: bool) {
        let saved_lazy = self.lazy_flags;
        self.emit_materialize_lazy_flags();
        if keep_lazy {
            self.lazy_flags = saved_lazy;
        }

        for r in 0..32u32 {
            if (self.cfg.written_gprs & (1u32 << r)) != 0 {
                if let Some(loc) = self.gpr_locals[r as usize] {
                    self.fb.local_get(self.l_cpu);
                    self.fb.local_get(loc);
                    self.fb.i64_store(3, if r == 31 { OFF_SP_ACTIVE } else { off_x(r) });
                }
            }
        }
        if self.opts.enable_simd {
            for r in 0..32u32 {
                if (self.cfg.written_vregs & (1u32 << r)) != 0 {
                    if let Some(loc) = self.vreg_locals[r as usize] {
                        self.fb.local_get(self.l_cpu);
                        self.fb.local_get(loc);
                        self.fb.v128_store(4, off_v(r));
                    }
                }
            }
        }
        if let Some(l_nzcv) = self.l_nzcv {
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_PSTATE);
            self.fb.i32_const(0x0FFF_FFFF);
            self.fb.i32_and();
            self.fb.local_get(l_nzcv);
            self.fb.i32_or();
            self.fb.i32_store(2, OFF_PSTATE);
        }
        // insn_count += (l_budget_start - l_budget); l_budget_start = l_budget; insn_budget = l_budget
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_cpu);
        self.fb.i64_load(3, OFF_INSN_COUNT);
        self.fb.local_get(self.l_budget_start);
        self.fb.local_get(self.l_budget);
        self.fb.i32_sub();
        self.fb.i64_extend_i32_u();
        self.fb.i64_add();
        self.fb.i64_store(3, OFF_INSN_COUNT);

        self.fb.local_get(self.l_budget);
        self.fb.local_set(self.l_budget_start);

        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_budget);
        self.fb.i32_store(2, OFF_INSN_BUDGET);
    }

    /// Flush state, store `pc` from `target_loc: i64`, `exit_reason`, `exit_arg` = `target_loc`, and `return`.
    pub(crate) fn emit_exit_dynamic_pc(&mut self, target_loc: u32, reason: u32, keep_lazy: bool) {
        self.emit_flush_state(keep_lazy);
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(target_loc);
        self.fb.i64_store(3, OFF_PC);
        self.fb.local_get(self.l_cpu);
        self.fb.i32_const(reason as i32);
        self.fb.i32_store(2, OFF_EXIT_REASON);
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(target_loc);
        self.fb.i64_store(3, OFF_EXIT_ARG);
        self.fb.i32_const(reason as i32);
        self.fb.return_();
    }

    /// Unpack a non-negative `dispatch_code` in `l_t32_a` into `l_bid` (and `l_loop_entry` if present).
    fn emit_unpack_dispatch_code(&mut self) {
        if let Some(l_le) = self.l_loop_entry {
            self.fb.local_get(self.l_t32_a);
            self.fb.i32_const(0xFFFF);
            self.fb.i32_and();
            self.fb.local_set(self.l_bid);
            self.fb.local_get(self.l_t32_a);
            self.fb.i32_const(16);
            self.fb.i32_shr_u();
            self.fb.local_set(l_le);
        } else if self.dispatch_blocks.len() > 1 {
            self.fb.local_get(self.l_t32_a);
            self.fb.local_set(self.l_bid);
        }
    }

    /// Emit compact `l_entry_off` lookup leaving `l_t32_a >= 0` on hit or `-1` on miss.
    fn emit_lookup_entry_off(&mut self) {
        if let Some((p_off, p_code)) = self.primary_entry {
            self.fb.local_get(self.l_entry_off);
            self.fb.i32_const(p_off);
            self.fb.i32_eq();
            self.push_if(BlockType::Void);
            self.fb.i32_const(p_code as i32);
            self.fb.local_set(self.l_t32_a);
            self.fb.else_();
            if self.all_entries.len() <= 1 {
                self.fb.i32_const(-1);
                self.fb.local_set(self.l_t32_a);
            } else if let Some(f) = self.fn_lookup_bid {
                self.fb.local_get(self.l_entry_off);
                self.fb.call(f);
                self.fb.local_set(self.l_t32_a);
            } else {
                self.fb.i32_const(-1);
                self.fb.local_set(self.l_t32_a);
                let entries = self.all_entries.clone();
                for &(off, code) in &entries {
                    if off == p_off {
                        continue;
                    }
                    self.fb.local_get(self.l_entry_off);
                    self.fb.i32_const(off);
                    self.fb.i32_eq();
                    self.push_if(BlockType::Void);
                    self.fb.i32_const(code as i32);
                    self.fb.local_set(self.l_t32_a);
                    self.pop_end();
                }
            }
            self.pop_end();
            return;
        }
        if let Some(f) = self.fn_lookup_bid {
            self.fb.local_get(self.l_entry_off);
            self.fb.call(f);
            self.fb.local_set(self.l_t32_a);
        } else {
            self.fb.i32_const(-1);
            self.fb.local_set(self.l_t32_a);
            let entries = self.all_entries.clone();
            for &(off, code) in &entries {
                self.fb.local_get(self.l_entry_off);
                self.fb.i32_const(off);
                self.fb.i32_eq();
                self.push_if(BlockType::Void);
                self.fb.i32_const(code as i32);
                self.fb.local_set(self.l_t32_a);
                self.pop_end();
            }
        }
    }

    /// Emit branch to shared `$BudgetExit` epilogue (materializing NZCV while optionally keeping lazy_flags).
    fn emit_br_budget_exit_const(&mut self, next_pc: u64, keep_lazy: bool) {
        let saved_lazy = self.lazy_flags;
        self.emit_materialize_lazy_flags();
        if keep_lazy {
            self.lazy_flags = saved_lazy;
        }
        self.emit_va(next_pc);
        self.fb.local_set(self.l_t64_a);
        let depth = self.depth_of(LabelKind::BudgetExit).unwrap();
        self.fb.br(depth);
    }

    fn emit_br_budget_exit_dynamic(&mut self, target_loc: u32, keep_lazy: bool) {
        let saved_lazy = self.lazy_flags;
        self.emit_materialize_lazy_flags();
        if keep_lazy {
            self.lazy_flags = saved_lazy;
        }
        if target_loc != self.l_t64_a {
            self.fb.local_get(target_loc);
            self.fb.local_set(self.l_t64_a);
        }
        let depth = self.depth_of(LabelKind::BudgetExit).unwrap();
        self.fb.br(depth);
    }

    /// Emit the complete `run(cpu_ptr, entry_pc_off) -> i32` function body.
    fn compile_run_function(&mut self) {
        // 0. Derive position-independent page base VA from live `JitCpuState.pc` so compiled
        // physical code pages survive ASLR slides across `fork`/`execve` with zero recompiles.
        self.fb.local_get(self.l_cpu);
        self.fb.i64_load(3, OFF_PC);
        self.fb.i64_const(!((self.opts.page_size as i64) - 1));
        self.fb.i64_and();
        self.fb.local_set(self.l_base);

        // 1. Fast entry offset lookup BEFORE loading GPRs (zero overhead on miss!).
        self.emit_lookup_entry_off();
        self.fb.local_get(self.l_t32_a);
        self.fb.i32_const(0);
        self.fb.i32_lt_s();
        self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
        // Miss: write BranchMiss without clobbering any GPRs!
        self.fb.local_get(self.l_cpu);
        self.emit_va(self.cfg.base_va);
        self.fb.local_get(self.l_entry_off);
        self.fb.i64_extend_i32_u();
        self.fb.i64_add();
        self.fb.local_tee(self.l_t64_a);
        self.fb.i64_store(3, OFF_PC);

        self.fb.local_get(self.l_cpu);
        self.fb.i32_const(EXIT_BRANCH_MISS as i32);
        self.fb.i32_store(2, OFF_EXIT_REASON);

        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_t64_a);
        self.fb.i64_store(3, OFF_EXIT_ARG);

        self.fb.i32_const(EXIT_BRANCH_MISS as i32);
        self.fb.return_();
        self.pop_end();
        self.emit_unpack_dispatch_code();

        // 2. Prologue: load budget, promoted GPRs, Vregs, NZCV, and TLB state.
        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_INSN_BUDGET);
        self.fb.local_tee(self.l_budget);
        self.fb.local_set(self.l_budget_start);

        self.emit_load_promoted_state();
        self.emit_load_tlb_state();

        // 3. Shared exit blocks (`SlowMemExit` -> `FaultExit` -> `BudgetExit` -> `TailCallExit`) enclosing `DispatchLoop`.
        let dispatch_blocks = self.dispatch_blocks.clone();
        let num_d = dispatch_blocks.len();
        let has_mem = self.cfg.uses_memory;
        let has_side_exit = self.opts.side_exit_slow_mem;

        if has_side_exit {
            self.push_block(LabelKind::SlowMemExit, BlockType::Void);
        }
        if has_mem && !has_side_exit {
            self.push_block(LabelKind::FaultExit, BlockType::Void);
        }
        self.push_block(LabelKind::BudgetExit, BlockType::Void);
        self.push_block(LabelKind::TailCallExit, BlockType::Void);
        self.push_loop(LabelKind::DispatchLoop, BlockType::Void);

        // Open nested blocks from last dispatch block down to 0 so ending BlockCase(bid) enters `bid`.
        for &bid in dispatch_blocks.iter().rev() {
            self.push_block(LabelKind::BlockCase(bid), BlockType::Void);
        }

        // Dispatch `br_table` on `l_bid`.
        if num_d == 1 {
            // Single block: fall straight into BlockCase(0)!
        } else {
            self.fb.local_get(self.l_bid);
            let targets: Vec<u32> = (0..num_d as u32).collect();
            self.fb.br_table(&targets, 0);
        }

        // Emit each top-level dispatch block (and any natural loop rooted at it!).
        for (d_idx, &bid) in dispatch_blocks.iter().enumerate() {
            self.pop_end(); // closes BlockCase(bid) -> code for `bid` starts here!
            let next_top_bid = dispatch_blocks.get(d_idx + 1).copied();

            if let Some(&tail_bid) = self.cfg.natural_loops.get(&bid) {
                // Multi-block reducible natural loop `[bid..=tail_bid]` (supports nested SelfLoops
                // and multi-entry interior dispatch with zero overhead on back-edges!).
                self.push_loop(LabelKind::NaturalLoop(bid), BlockType::Void);
                for inner_bid in ((bid + 1)..=tail_bid).rev() {
                    self.push_block(LabelKind::InnerBlock(inner_bid), BlockType::Void);
                }
                if let Some(int_entries) = self.cfg.loop_interior_entries.get(&bid) {
                    if let Some(l_le) = self.l_loop_entry {
                        self.fb.local_get(l_le);
                        self.push_if(BlockType::Void);
                        self.fb.local_get(l_le);
                        self.fb.i32_const(1);
                        self.fb.i32_sub();
                        self.fb.local_set(self.l_t32_a);
                        self.fb.i32_const(0);
                        self.fb.local_set(l_le);
                        if int_entries.len() == 1 {
                            let target_depth = self
                                .depth_of(LabelKind::InnerBlock(int_entries[0]))
                                .unwrap();
                            self.fb.br(target_depth);
                        } else {
                            self.fb.local_get(self.l_t32_a);
                            let targets: Vec<u32> = int_entries
                                .iter()
                                .map(|&k| self.depth_of(LabelKind::InnerBlock(k)).unwrap())
                                .collect();
                            let default_target = *targets.last().unwrap();
                            self.fb.br_table(&targets, default_target);
                        }
                        self.pop_end();
                    }
                }
                for cur_bid in bid..=tail_bid {
                    if cur_bid > bid {
                        self.pop_end(); // closes InnerBlock(cur_bid)
                    }
                    let fallthrough_next = if cur_bid < tail_bid {
                        Some(cur_bid + 1)
                    } else {
                        next_top_bid
                    };
                    if cur_bid > bid && self.cfg.blocks[cur_bid].is_self_loop {
                        self.push_loop(LabelKind::SelfLoop(cur_bid), BlockType::Void);
                        self.compile_block(cur_bid, fallthrough_next, Some(bid));
                        self.pop_end(); // closes nested SelfLoop(cur_bid)
                    } else {
                        self.compile_block(cur_bid, fallthrough_next, Some(bid));
                    }
                }
                self.pop_end(); // closes NaturalLoop(bid)
            } else if self.opts.enable_structured_loops && self.cfg.blocks[bid].is_self_loop {
                // Tight single-block self-loop!
                self.push_loop(LabelKind::SelfLoop(bid), BlockType::Void);
                self.compile_block(bid, next_top_bid, None);
                self.pop_end(); // closes SelfLoop(bid)
            } else {
                self.compile_block(bid, next_top_bid, None);
            }
        }

        self.pop_end(); // closes DispatchLoop
        self.fb.i32_const(EXIT_BUDGET_EXPIRED as i32);
        self.fb.return_();

        // Shared `$TailCallExit`: `l_t64_a` holds target VA, NZCV is materialized, pending_insns committed.
        self.pop_end(); // closes TailCallExit
        self.lazy_flags = LazyFlags::Materialized;
        self.emit_cross_page_tail_call(self.l_t64_a, None, true);

        // Shared `$BudgetExit`: `l_t64_a` holds next PC, NZCV is materialized, pending_insns committed.
        self.pop_end(); // closes BudgetExit
        self.lazy_flags = LazyFlags::Materialized;
        self.emit_exit_dynamic_pc(self.l_t64_a, EXIT_BUDGET_EXPIRED, false);

        // Shared `$FaultExit`: `l_t32_c` holds `extra` insn count; helper already updated PC/PSTATE/SP_ACTIVE!
        if has_mem && !has_side_exit {
            self.pop_end(); // closes FaultExit
            self.lazy_flags = LazyFlags::Materialized;
            self.emit_shared_fault_epilogue();
        }

        // Shared `$SlowMemExit`: `l_t64_a` holds faulting/missing `pc`, `l_t32_c` holds `pending_insns`
        // (instructions completed BEFORE `pc`), NZCV already materialized!
        if has_side_exit {
            self.pop_end(); // closes SlowMemExit
            self.lazy_flags = LazyFlags::Materialized;
            self.fb.local_get(self.l_budget);
            self.fb.local_get(self.l_t32_c);
            self.fb.i32_sub();
            self.fb.local_set(self.l_budget);
            self.emit_exit_dynamic_pc(self.l_t64_a, EXIT_INTERP_ONE, false);
        }
    }

    /// Branch to the shared `$SlowMemExit` epilogue BEFORE executing `pc` (zero call in hot loop!).
    fn emit_br_slow_mem_exit(&mut self, pc: u64) {
        let saved_lazy = self.lazy_flags;
        self.emit_materialize_lazy_flags();
        self.lazy_flags = saved_lazy;
        self.emit_va(pc);
        self.fb.local_set(self.l_t64_a);
        self.fb.i32_const(self.pending_insns as i32);
        self.fb.local_set(self.l_t32_c);
        let depth = self.depth_of(LabelKind::SlowMemExit).unwrap();
        self.fb.br(depth);
    }

    /// Emit the single shared `$FaultExit` epilogue per module:
    /// commits `OFF_INSN_COUNT` & `OFF_INSN_BUDGET` using `l_t32_c` (`extra`), flushes `x[0..30]`
    /// and `v[0..31]` WITHOUT clobbering exception-updated `OFF_SP_ACTIVE`, `OFF_PC`, or `OFF_PSTATE`,
    /// and returns `OFF_EXIT_REASON` (or `EXIT_FAULT_OR_TRAP` if zero).
    fn emit_shared_fault_epilogue(&mut self) {
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_cpu);
        self.fb.i64_load(3, OFF_INSN_COUNT);
        self.fb.local_get(self.l_budget_start);
        self.fb.local_get(self.l_budget);
        self.fb.i32_sub();
        self.fb.local_get(self.l_t32_c);
        self.fb.i32_add();
        self.fb.i64_extend_i32_u();
        self.fb.i64_add();
        self.fb.i64_store(3, OFF_INSN_COUNT);

        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_budget);
        self.fb.local_get(self.l_t32_c);
        self.fb.i32_sub();
        self.fb.i32_store(2, OFF_INSN_BUDGET);

        // Flush only GPRs x0..x30 (NOT r==31 SP_ACTIVE, which was stored before helper & switched to SP_EL1 on fault!)
        for r in 0..31u32 {
            if (self.cfg.written_gprs & (1u32 << r)) != 0 {
                if let Some(loc) = self.gpr_locals[r as usize] {
                    self.fb.local_get(self.l_cpu);
                    self.fb.local_get(loc);
                    self.fb.i64_store(3, off_x(r));
                }
            }
        }
        if self.opts.enable_simd {
            for r in 0..32u32 {
                if (self.cfg.written_vregs & (1u32 << r)) != 0 {
                    if let Some(loc) = self.vreg_locals[r as usize] {
                        self.fb.local_get(self.l_cpu);
                        self.fb.local_get(loc);
                        self.fb.v128_store(4, off_v(r));
                    }
                }
            }
        }
        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_EXIT_REASON);
        self.fb.local_tee(self.l_t32_a);
        self.fb.i32_eqz();
        self.push_if(BlockType::Void);
        self.fb.i32_const(EXIT_FAULT_OR_TRAP as i32);
        self.fb.return_();
        self.pop_end();
        self.fb.local_get(self.l_t32_a);
        self.fb.return_();
    }

    fn compile_block(&mut self, bid: usize, physical_next_bid: Option<usize>, enclosing_nat_loop: Option<usize>) {
        let blk = &self.cfg.blocks[bid];
        let num_insns = blk.insns.len();
        self.lazy_flags = LazyFlags::Materialized;
        self.pending_insns = 0;
        self.block_mem_anchor = None;

        let mut i = 0usize;
        while i < num_insns {
            let insn = blk.insns[i];
            let pc = self
                .cfg
                .base_va
                .wrapping_add((blk.start_off as i64).wrapping_add((i as i64) * 4) as u64);
            let is_last = i + 1 == num_insns;
            self.stats.num_insns += 1;

            // Zero-branch `CCMP`/`CCMN` + `B.cond` fusion when NZCV is dead on both outgoing edges!
            if i + 2 == num_insns {
                if let BlockTerm::BranchCond {
                    taken_va,
                    fallthrough_va,
                } = blk.term
                {
                    let br_insn = blk.insns[i + 1];
                    let is_b_cond = ((br_insn >> 24) & 0xFF) == 0x54 && ((br_insn >> 4) & 1) == 0;
                    if is_b_cond
                        && !self.edge_nzcv_live(taken_va)
                        && !self.edge_nzcv_live(fallthrough_va)
                        && self.try_emit_fused_ccmp_bcond(
                            bid,
                            insn,
                            br_insn,
                            taken_va,
                            fallthrough_va,
                            physical_next_bid,
                            enclosing_nat_loop,
                        )
                    {
                        self.stats.num_insns += 1;
                        self.stats.num_native_insns += 2;
                        return;
                    }
                }
            }

            if is_last {
                // Check if this last instruction is a branch/trap terminator.
                match &blk.term {
                    BlockTerm::BranchImm { target_va, is_bl } => {
                        let target_va = *target_va;
                        let is_bl = *is_bl;
                        self.pending_insns += 1;
                        self.stats.num_native_insns += 1;
                        if is_bl {
                            self.emit_va(pc.wrapping_add(4));
                            self.emit_write_gpr(30);
                        }
                        self.emit_commit_pending_insns();
                        self.emit_branch_to_const(bid, target_va, blk.nzcv_live_out, physical_next_bid, enclosing_nat_loop);
                        return;
                    }
                    BlockTerm::BranchCond {
                        taken_va,
                        fallthrough_va,
                    } => {
                        let taken_va = *taken_va;
                        let fallthrough_va = *fallthrough_va;
                        self.pending_insns += 1;
                        self.stats.num_native_insns += 1;
                        self.emit_cond_branch(
                            bid,
                            insn,
                            taken_va,
                            fallthrough_va,
                            blk.nzcv_live_out,
                            physical_next_bid,
                            enclosing_nat_loop,
                        );
                        return;
                    }
                    BlockTerm::Indirect { is_link, pic_site } => {
                        let is_link = *is_link;
                        let pic_site = *pic_site;
                        self.pending_insns += 1;
                        self.stats.num_native_insns += 1;
                        self.emit_indirect_branch(insn, pc, is_link, pic_site, blk.nzcv_live_out);
                        return;
                    }
                    BlockTerm::TrapExit => {
                        self.emit_interp_fallback(pc, true);
                        return;
                    }
                    BlockTerm::Fallthrough { .. } => {
                        self.compile_non_term_insn(blk, i, insn, pc);
                    }
                }
            } else {
                self.compile_non_term_insn(blk, i, insn, pc);
            }
            i += 1;
        }

        // Fallthrough terminator at end of block.
        if let BlockTerm::Fallthrough { next_va } = blk.term {
            self.emit_commit_pending_insns();
            self.emit_branch_to_const(bid, next_va, blk.nzcv_live_out, physical_next_bid, enclosing_nat_loop);
        }
    }

    /// Resolve `target_va` to an intra-region block ID if compiled inside this unit.
    #[inline]
    fn region_target_bid(&self, target_va: u64) -> Option<usize> {
        if (target_va & 3) != 0 {
            return None;
        }
        let rel = target_va.wrapping_sub(self.cfg.base_va) as i64;
        let rel_i32 = i32::try_from(rel).ok()?;
        self.cfg.off_to_block.get(&rel_i32).copied()
    }

    /// Returns true if NZCV may be read along the edge targeting `target_va`.
    #[inline]
    fn edge_nzcv_live(&self, target_va: u64) -> bool {
        if let Some(tbid) = self.region_target_bid(target_va) {
            return self.cfg.nzcv_live_in[tbid];
        }
        true
    }

    /// Try to fuse `CCMP`/`CCMN` + `B.cond` into a single zero-branch predicate (`c1 & c2` or `!c1 | c2`)
    /// when NZCV is dead on both outgoing edges of `B.cond`.
    #[allow(clippy::too_many_arguments)]
    fn try_emit_fused_ccmp_bcond(
        &mut self,
        from_bid: usize,
        ccmp_insn: u32,
        br_insn: u32,
        taken_va: u64,
        fallthrough_va: u64,
        physical_next_bid: Option<usize>,
        enclosing_nat_loop: Option<usize>,
    ) -> bool {
        let top = (ccmp_insn >> 25) & 0xF;
        if top != 0b0101 && top != 0b1101 {
            return false;
        }
        let op1 = (ccmp_insn >> 28) & 1;
        let op2 = (ccmp_insn >> 21) & 0xF;
        let s = ((ccmp_insn >> 29) & 1) != 0;
        let o2 = (ccmp_insn >> 10) & 1;
        let o3 = (ccmp_insn >> 4) & 1;
        if op1 != 1 || op2 != 0b0010 || !s || o2 != 0 || o3 != 0 {
            return false;
        }
        let sf = (ccmp_insn >> 31) != 0;
        let is_sub = ((ccmp_insn >> 30) & 1) != 0; // true = CCMP, false = CCMN
        let is_imm = ((ccmp_insn >> 11) & 1) != 0;
        let cond1 = (ccmp_insn >> 12) & 0xF;
        let nzcv_imm = ccmp_insn & 0xF;
        let rn = (ccmp_insn >> 5) & 0x1F;
        let rm_or_imm = (ccmp_insn >> 16) & 0x1F;
        let cond2 = br_insn & 0xF;

        // For CCMN, only fuse conditions that evaluate directly without materialization (0..=7).
        if !is_sub && (8..14).contains(&cond2) {
            return false;
        }

        self.stats.num_fused_conds += 1;
        self.pending_insns += 2;
        self.emit_commit_pending_insns();

        if (cond2 & 0xE) == 0xE {
            self.fb.i32_const(1);
        } else {
            let c2_false = eval_const_nzcv(cond2, nzcv_imm);
            // Evaluate `cond1` (0/1) -> `l_t32_b`
            self.emit_eval_cond(cond1);
            self.fb.local_set(self.l_t32_b);

            // Evaluate `cond2` on `rn - rhs` (CCMP) or `rn + rhs` (CCMN) -> stack (0/1)
            let fl_lhs = self.l_fl_lhs.unwrap();
            self.emit_read_gpr(rn);
            self.fb.local_set(fl_lhs);

            if is_sub {
                if is_imm {
                    self.emit_eval_sub_cond(sf, cond2, Some(fl_lhs), None, Some(rm_or_imm as u64), None);
                } else {
                    let fl_rhs = self.l_fl_rhs.unwrap();
                    self.emit_read_gpr(rm_or_imm);
                    self.fb.local_set(fl_rhs);
                    self.emit_eval_sub_cond(sf, cond2, Some(fl_lhs), Some(fl_rhs), None, None);
                }
            } else {
                let fl_rhs = self.l_fl_rhs.unwrap();
                let fl_res = self.l_fl_res.unwrap();
                if is_imm {
                    self.fb.i64_const(rm_or_imm as i64);
                } else {
                    self.emit_read_gpr(rm_or_imm);
                }
                self.fb.local_set(fl_rhs);
                self.fb.local_get(fl_lhs);
                self.fb.local_get(fl_rhs);
                self.fb.i64_add();
                self.fb.local_set(fl_res);
                if cond2 <= 5 {
                    self.emit_eval_add_fast_cond(sf, cond2, fl_lhs, fl_res);
                } else {
                    self.emit_eval_add_overflow_cond(sf, cond2, fl_lhs, fl_rhs, fl_res);
                }
            }

            if c2_false {
                // (!c1) | c2_true
                self.fb.local_get(self.l_t32_b);
                self.fb.i32_eqz();
                self.fb.i32_or();
            } else {
                // c1 & c2_true
                self.fb.local_get(self.l_t32_b);
                self.fb.i32_and();
            }
        }

        self.lazy_flags = LazyFlags::Materialized;
        self.emit_cond_branch_dispatch(
            from_bid,
            taken_va,
            fallthrough_va,
            false,
            false,
            physical_next_bid,
            enclosing_nat_loop,
        );
        true
    }

    // ---- Intra-page & cross-page control transfer ----
    fn emit_branch_to_const(
        &mut self,
        from_bid: usize,
        target_va: u64,
        _nzcv_live_out: bool,
        physical_next_bid: Option<usize>,
        enclosing_nat_loop: Option<usize>,
    ) {
        let target_bid = self.region_target_bid(target_va);

        if let Some(tbid) = target_bid {
            let edge_live = self.cfg.nzcv_live_in[tbid];
            // Check whether this is a back-edge (needs budget check!).
            let is_back_edge = tbid <= from_bid;
            if is_back_edge {
                // Check budget <= 0 -> shared `$BudgetExit` (materializes exact NZCV!).
                self.fb.local_get(self.l_budget);
                self.fb.i32_const(0);
                self.fb.i32_le_s();
                self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
                self.emit_br_budget_exit_const(target_va, true);
                self.pop_end();
            }

            if edge_live {
                self.emit_materialize_lazy_flags();
            } else {
                self.lazy_flags = LazyFlags::Materialized;
            }

            // Direct fallthrough to physically adjacent next block -> ZERO instructions!
            if !is_back_edge && physical_next_bid == Some(tbid) {
                return;
            }

            // Direct self-loop back-edge!
            if tbid == from_bid {
                if let Some(depth) = self.depth_of(LabelKind::SelfLoop(tbid)) {
                    self.fb.br(depth);
                    return;
                }
            }
            // Direct natural loop back-edge!
            if enclosing_nat_loop == Some(tbid) {
                if let Some(depth) = self.depth_of(LabelKind::NaturalLoop(tbid)) {
                    self.fb.br(depth);
                    return;
                }
            }
            // Direct forward jump to an InnerBlock or BlockCase!
            if tbid > from_bid {
                if let Some(depth) = self.depth_of(LabelKind::InnerBlock(tbid)) {
                    self.fb.br(depth);
                    return;
                }
                if let Some(depth) = self.depth_of(LabelKind::BlockCase(tbid)) {
                    self.fb.br(depth);
                    return;
                }
            }
            // General intra-page jump via outer DispatchLoop!
            if let Some(&d_idx) = self.dispatch_map.get(&tbid) {
                self.fb.i32_const(d_idx as i32);
                self.fb.local_set(self.l_bid);
                let depth = self.depth_of(LabelKind::DispatchLoop).unwrap();
                self.fb.br(depth);
                return;
            }
            if let Some(&(d_h, sub_idx)) = self.loop_entry_map.get(&tbid) {
                self.fb.i32_const(d_h as i32);
                self.fb.local_set(self.l_bid);
                if let Some(l_le) = self.l_loop_entry {
                    self.fb.i32_const(sub_idx as i32);
                    self.fb.local_set(l_le);
                }
                let depth = self.depth_of(LabelKind::DispatchLoop).unwrap();
                self.fb.br(depth);
                return;
            }
        }

        // Cross-page branch: jump to single shared `$TailCallExit` epilogue!
        self.emit_materialize_lazy_flags();
        self.emit_va(target_va);
        self.fb.local_set(self.l_t64_a);
        let depth = self.depth_of(LabelKind::TailCallExit).unwrap();
        self.fb.br(depth);
    }

    /// Emit conditional branch (`B.cond`, `CBZ`/`CBNZ`, `TBZ`/`TBNZ`) with direct hot-loop `br_if`!
    #[allow(clippy::too_many_arguments)]
    fn emit_cond_branch(
        &mut self,
        from_bid: usize,
        insn: u32,
        taken_va: u64,
        fallthrough_va: u64,
        _nzcv_live_out: bool,
        physical_next_bid: Option<usize>,
        enclosing_nat_loop: Option<usize>,
    ) {
        // Commit pending insns FIRST so the branch condition stays directly on the Wasm operand stack!
        self.emit_commit_pending_insns();

        // Push branch condition (i32 non-zero = taken) directly onto the Wasm operand stack.
        let op0 = (insn >> 29) & 0x7;
        match op0 {
            0b010 => {
                // B.cond
                let cond = insn & 0xF;
                self.emit_eval_cond(cond);
            }
            0b001 | 0b101 if ((insn >> 25) & 1) == 0 => {
                // CBZ / CBNZ
                let sf = (insn >> 31) != 0;
                let is_cbnz = ((insn >> 24) & 1) != 0;
                let rt = insn & 0x1F;
                self.emit_read_gpr(rt);
                if sf {
                    if is_cbnz {
                        self.fb.i64_const(0);
                        self.fb.i64_ne();
                    } else {
                        self.fb.i64_eqz();
                    }
                } else {
                    self.fb.i32_wrap_i64();
                    if !is_cbnz {
                        self.fb.i32_eqz();
                    }
                }
            }
            _ => {
                // TBZ / TBNZ
                let b5 = (insn >> 31) & 1;
                let is_tbnz = ((insn >> 24) & 1) != 0;
                let b40 = (insn >> 19) & 0x1F;
                let bit_pos = (b5 << 5) | b40;
                let rt = insn & 0x1F;
                self.emit_read_gpr(rt);
                if bit_pos < 32 {
                    self.fb.i32_wrap_i64();
                    self.fb.i32_const((1u32 << bit_pos) as i32);
                    self.fb.i32_and();
                    if !is_tbnz {
                        self.fb.i32_eqz();
                    }
                } else {
                    self.fb.i64_const(bit_pos as i64);
                    self.fb.i64_shr_u();
                    self.fb.i32_wrap_i64();
                    self.fb.i32_const(1);
                    self.fb.i32_and();
                    if !is_tbnz {
                        self.fb.i32_eqz();
                    }
                }
            }
        }

        let taken_live = self.edge_nzcv_live(taken_va);
        let fall_live = self.edge_nzcv_live(fallthrough_va);
        self.emit_cond_branch_dispatch(
            from_bid,
            taken_va,
            fallthrough_va,
            taken_live,
            fall_live,
            physical_next_bid,
            enclosing_nat_loop,
        );
    }

    /// Consumes top-of-stack `i32` condition (non-zero = taken) and dispatches to `taken_va` or `fallthrough_va`.
    #[allow(clippy::too_many_arguments)]
    fn emit_cond_branch_dispatch(
        &mut self,
        from_bid: usize,
        taken_va: u64,
        fallthrough_va: u64,
        taken_live: bool,
        fall_live: bool,
        physical_next_bid: Option<usize>,
        enclosing_nat_loop: Option<usize>,
    ) {
        // Check if `taken_va` is a direct hot loop back-edge (SelfLoop or NaturalLoop) AND NZCV is dead on taken edge!
        let taken_bid = self.region_target_bid(taken_va);

        let direct_loop_depth = taken_bid.and_then(|tbid| {
            if tbid == from_bid {
                self.depth_of(LabelKind::SelfLoop(tbid))
            } else if enclosing_nat_loop == Some(tbid) {
                self.depth_of(LabelKind::NaturalLoop(tbid))
            } else {
                None
            }
        });

        if let Some(loop_depth) = direct_loop_depth {
            if !taken_live {
                // Ultra-hot structured loop back-edge!
                // If (cond) { br_if $loop (budget > 0); cold exit_budget; } -> compiles to `cbz; subs; b.gt`!
                self.push_if(BlockType::Void);
                self.fb.local_get(self.l_budget);
                self.fb.i32_const(0);
                self.fb.i32_gt_s();
                self.emit_br_if_hinted(loop_depth + 1, BRANCH_HINT_LIKELY);
                self.emit_br_budget_exit_const(taken_va, true);
                self.pop_end();

                // Fallthrough (loop exited).
                self.emit_branch_to_const(from_bid, fallthrough_va, fall_live, physical_next_bid, enclosing_nat_loop);
                return;
            }
        }

        // Direct forward `br_if` optimization when taken target is a forward block and NZCV is dead on taken edge!
        if !taken_live {
            if let Some(tbid) = taken_bid {
                if tbid > from_bid {
                    let fwd_depth = self
                        .depth_of(LabelKind::InnerBlock(tbid))
                        .or_else(|| self.depth_of(LabelKind::BlockCase(tbid)));
                    if let Some(d) = fwd_depth {
                        self.fb.br_if(d);
                        self.emit_branch_to_const(
                            from_bid,
                            fallthrough_va,
                            fall_live,
                            physical_next_bid,
                            enclosing_nat_loop,
                        );
                        return;
                    }
                }
            }
        }

        // General 2-way conditional branch.
        let saved_lazy = self.lazy_flags;
        self.push_if(BlockType::Void);
        self.emit_branch_to_const(from_bid, taken_va, taken_live, None, enclosing_nat_loop);
        self.pop_end();
        self.lazy_flags = saved_lazy;
        self.emit_branch_to_const(
            from_bid,
            fallthrough_va,
            fall_live,
            physical_next_bid,
            enclosing_nat_loop,
        );
    }

    /// Indirect branch (`BR`, `BLR`, `RET`, `BRAA*`, `BLRAA*`, `RETAA`, `RETAB`):
    /// 1. Check intra-page first (dispatches inside same Wasm function if target is a compiled block!).
    /// 2. Otherwise try 2-way inline PIC + `jit_chain_ptr` -> `return_call_indirect`!
    fn emit_indirect_branch(
        &mut self,
        insn: u32,
        pc: u64,
        is_link: bool,
        pic_site: Option<usize>,
        _nzcv_live_out: bool,
    ) {
        let opc = (insn >> 21) & 0xF;
        let op3 = (insn >> 10) & 0x3F;
        let rn = (insn >> 5) & 0x1F;
        // Read target register BEFORE writing X30 (for `BLR X30`!)
        if (op3 == 2 || op3 == 3) && opc == 2 && rn == 31 {
            // RETAA / RETAB -> X30
            self.emit_read_gpr(30);
        } else {
            self.emit_read_gpr(rn);
        }
        self.fb.local_set(self.l_t64_a);

        if is_link {
            self.emit_va(pc.wrapping_add(4));
            self.emit_write_gpr(30);
        }

        self.emit_commit_pending_insns();

        // Check budget <= 0 first (indirect branch could form a cycle!).
        self.fb.local_get(self.l_budget);
        self.fb.i32_const(0);
        self.fb.i32_le_s();
        self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
        self.emit_br_budget_exit_dynamic(self.l_t64_a, true);
        self.pop_end();

        // Check if target lies within this unit's region VA span (`(target - (l_base + min_rel_off)) < region_span`).
        // Leaf units with zero intra-region `BL`/`BLR` return sites skip intra-region lookup on `RET`!
        let is_ret = opc == 2;
        if !(is_ret && self.ret_entries.is_empty()) {
            self.fb.local_get(self.l_t64_a);
            self.emit_va(self.cfg.base_va);
            self.fb.i64_sub();
            self.fb.local_tee(self.l_t64_b);
            if self.cfg.min_rel_off != 0 {
                self.fb.i64_const(self.cfg.min_rel_off as i64);
                self.fb.i64_sub();
            }
            self.fb.i64_const(self.cfg.region_span as i64);
            self.fb.i64_lt_u();
            self.push_if(BlockType::Void);
            // Materialize NZCV before intra-region indirect jump (`RET` / `BR` / `BLR`).
            let saved_lazy = self.lazy_flags;
            self.emit_materialize_lazy_flags();
            self.fb.local_get(self.l_t64_b);
            self.fb.i32_wrap_i64();
            self.fb.local_set(self.l_entry_off);

            if is_ret && self.ret_entries.len() <= 6 {
                // Fast inline return-site dispatch (zero call to `fn_lookup_bid`!).
                let rets = self.ret_entries.clone();
                self.fb.i32_const(-1);
                self.fb.local_set(self.l_t32_a);
                for &(off, code) in &rets {
                    self.fb.local_get(self.l_entry_off);
                    self.fb.i32_const(off);
                    self.fb.i32_eq();
                    self.push_if(BlockType::Void);
                    self.fb.i32_const(code as i32);
                    self.fb.local_set(self.l_t32_a);
                    self.pop_end();
                }
            } else {
                self.emit_lookup_entry_off();
            }
            self.fb.local_get(self.l_t32_a);
            self.fb.i32_const(0);
            self.fb.i32_ge_s();
            self.push_if(BlockType::Void);
            self.emit_unpack_dispatch_code();
            let d = self.depth_of(LabelKind::DispatchLoop).unwrap();
            self.fb.br(d);
            self.pop_end();
            // Target is within the VA span but in a sibling unit: probe `jit_chain` via `$TailCallExit`!
            let depth = self.depth_of(LabelKind::TailCallExit).unwrap();
            self.fb.br(depth);
            self.pop_end();
            self.lazy_flags = saved_lazy;
        }

        // Cross-page indirect branch: 2-way inline PIC (if allocated) or shared `$TailCallExit`!
        let pic = pic_site.and_then(|s| self.pic_globals.get(s).copied());
        if pic.is_some() {
            self.emit_cross_page_tail_call(self.l_t64_a, pic, false);
        } else {
            self.emit_materialize_lazy_flags();
            let depth = self.depth_of(LabelKind::TailCallExit).unwrap();
            self.fb.br(depth);
        }
    }

    /// Emit cross-page `return_call_indirect` lookup via optional 2-way inline PIC + `jit_chain_ptr`.
    fn emit_cross_page_tail_call(&mut self, target_loc: u32, pic: Option<PicGlobals>, check_budget: bool) {
        if check_budget {
            self.fb.local_get(self.l_budget);
            self.fb.i32_const(0);
            self.fb.i32_le_s();
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
            self.emit_exit_dynamic_pc(target_loc, EXIT_BUDGET_EXPIRED, true);
            self.pop_end();
        }

        if !self.opts.enable_tail_call_chaining || self.opts.chain_mode == ChainMode::Disabled {
            self.emit_exit_dynamic_pc(target_loc, EXIT_BRANCH_MISS, false);
            return;
        }

        // Flush CPU state once before tail-call or BranchMiss exit!
        self.emit_flush_state(false);
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(target_loc);
        self.fb.i64_store(3, OFF_PC);

        // Compute `entry_pc_off = (target_va as i32) & (page_size - 1)` -> l_t32_c
        // Note: use `JitCpuState.tlb_page_shift` or `opts.page_size - 1` (code page size is fixed for this module/engine).
        let page_mask = (self.opts.page_size - 1) as i32;
        self.fb.local_get(target_loc);
        self.fb.i32_wrap_i64();
        self.fb.i32_const(page_mask);
        self.fb.i32_and();
        self.fb.local_set(self.l_t32_c);

        // Load cur_jit_epoch -> l_t32_a, jit_chain_ptr -> l_t32_b
        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_JIT_EPOCH);
        self.fb.local_set(self.l_t32_a);

        // 1. Check 2-way inline PIC cache (if present)!
        if let Some(pg) = pic {
            self.fb.global_get(pg.epoch);
            self.fb.local_get(self.l_t32_a);
            self.fb.i32_eq();
            self.push_if(BlockType::Void);
            // Way 0
            self.fb.global_get(pg.va0);
            self.fb.local_get(target_loc);
            self.fb.i64_eq();
            self.push_if(BlockType::Void);
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(self.l_t32_c);
            self.fb.global_get(pg.slot0);
            self.fb.return_call_indirect(self.ty_run, 0);
            self.pop_end();
            // Way 1
            self.fb.global_get(pg.va1);
            self.fb.local_get(target_loc);
            self.fb.i64_eq();
            self.push_if(BlockType::Void);
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(self.l_t32_c);
            self.fb.global_get(pg.slot1);
            self.fb.return_call_indirect(self.ty_run, 0);
            self.pop_end();
            self.pop_end();
        }

        // 2. Probe direct-mapped `jit_chain_ptr` table (only if non-null!).
        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_JIT_CHAIN_PTR);
        self.fb.local_tee(self.l_t32_b);
        self.push_if(BlockType::Void);

        // Compute key -> l_t64_b and entry_addr -> l_t32_b
        match self.opts.chain_mode {
            ChainMode::ExactPc => {
                self.fb.local_get(target_loc);
                self.fb.local_set(self.l_t64_b);

                // entry_addr = jit_chain_ptr + ((((target >> 2) + (target >> 14) * 40503) & JIT_CHAIN_MASK) << 4)
                self.fb.local_get(self.l_t32_b);
                self.fb.local_get(target_loc);
                self.fb.i64_const(2);
                self.fb.i64_shr_u();
                self.fb.i32_wrap_i64();
                self.fb.local_get(target_loc);
                self.fb.i64_const(14);
                self.fb.i64_shr_u();
                self.fb.i32_wrap_i64();
                self.fb.i32_const(40503);
                self.fb.i32_mul();
                self.fb.i32_add();
                self.fb.i32_const(JIT_CHAIN_MASK as i32);
                self.fb.i32_and();
                self.fb.i32_const(4);
                self.fb.i32_shl();
                self.fb.i32_add();
                self.fb.local_set(self.l_t32_b);
            }
            ChainMode::PageBase => {
                let shift = self.opts.page_size.trailing_zeros();
                let base_mask = !((self.opts.page_size as u64) - 1);
                self.fb.local_get(target_loc);
                self.fb.i64_const(base_mask as i64);
                self.fb.i64_and();
                self.fb.local_set(self.l_t64_b);

                self.fb.local_get(self.l_t32_b);
                self.fb.local_get(target_loc);
                self.fb.i64_const(shift as i64);
                self.fb.i64_shr_u();
                self.fb.i32_wrap_i64();
                self.fb.i32_const(JIT_CHAIN_MASK as i32);
                self.fb.i32_and();
                self.fb.i32_const(4);
                self.fb.i32_shl();
                self.fb.i32_add();
                self.fb.local_set(self.l_t32_b);
            }
            ChainMode::Disabled => unreachable!(),
        }

        // Check `entry.va == key && entry.epoch == cur_epoch && entry.slot != 0`
        self.fb.local_get(self.l_t32_b);
        self.fb.i64_load(3, CHAIN_OFF_VA);
        self.fb.local_get(self.l_t64_b);
        self.fb.i64_eq();

        self.fb.local_get(self.l_t32_b);
        self.fb.i32_load(2, CHAIN_OFF_EPOCH);
        self.fb.local_get(self.l_t32_a);
        self.fb.i32_eq();
        self.fb.i32_and();

        self.fb.local_get(self.l_t32_b);
        self.fb.i32_load(2, CHAIN_OFF_SLOT);
        self.fb.local_tee(self.l_bid); // reuse l_bid temporarily to hold slot!
        self.fb.i32_const(0);
        self.fb.i32_ne();
        self.fb.i32_and();

        self.push_if(BlockType::Void);
        // Update 2-way inline PIC on hit!
        if let Some(pg) = pic {
            self.fb.global_get(pg.epoch);
            self.fb.local_get(self.l_t32_a);
            self.fb.i32_ne();
            self.push_if(BlockType::Void);
            self.fb.local_get(self.l_t32_a);
            self.fb.global_set(pg.epoch);
            self.fb.local_get(target_loc);
            self.fb.global_set(pg.va0);
            self.fb.local_get(self.l_bid);
            self.fb.global_set(pg.slot0);
            self.fb.i64_const(-1);
            self.fb.global_set(pg.va1);
            self.fb.i32_const(0);
            self.fb.global_set(pg.slot1);
            self.fb.else_();
            self.fb.global_get(pg.va0);
            self.fb.global_set(pg.va1);
            self.fb.global_get(pg.slot0);
            self.fb.global_set(pg.slot1);
            self.fb.local_get(target_loc);
            self.fb.global_set(pg.va0);
            self.fb.local_get(self.l_bid);
            self.fb.global_set(pg.slot0);
            self.pop_end();
        }
        // Tail-call directly into target module!
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_t32_c);
        self.fb.local_get(self.l_bid);
        self.fb.return_call_indirect(self.ty_run, 0);
        self.pop_end();
        self.pop_end();

        // Chain miss -> exit cleanly with `EXIT_BRANCH_MISS`.
        self.fb.local_get(self.l_cpu);
        self.fb.i32_const(EXIT_BRANCH_MISS as i32);
        self.fb.i32_store(2, OFF_EXIT_REASON);
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(target_loc);
        self.fb.i64_store(3, OFF_EXIT_ARG);
        self.fb.i32_const(EXIT_BRANCH_MISS as i32);
        self.fb.return_();
    }

    // ---- Fallback to `env.jit_interp_one(cpu_ptr, pc)` ----
    pub(crate) fn emit_interp_fallback(&mut self, pc: u64, is_block_terminator: bool) {
        self.block_mem_anchor = None;
        self.stats.num_fallbacks += 1;
        // Commit all instructions BEFORE this fallback instruction (jit_interp_one executes & counts this insn).
        self.emit_commit_pending_insns();
        self.emit_flush_state(false);
        self.fb.local_get(self.l_cpu);
        self.emit_va(pc);
        self.fb.i64_store(3, OFF_PC);

        self.fb.local_get(self.l_cpu);
        self.emit_va(pc);
        self.fb.call(FN_INTERP_ONE);
        self.push_if(BlockType::Void);
        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_EXIT_REASON);
        self.fb.return_();
        self.pop_end();

        if is_block_terminator {
            // If a trap/HVC returned 0 (continue), exit with BranchMiss to resume at new PC.
            self.fb.local_get(self.l_cpu);
            self.fb.i32_const(EXIT_BRANCH_MISS as i32);
            self.fb.i32_store(2, OFF_EXIT_REASON);
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, OFF_PC);
            self.fb.i64_store(3, OFF_EXIT_ARG);
            self.fb.i32_const(EXIT_BRANCH_MISS as i32);
            self.fb.return_();
            return;
        }

        // Reload budget, promoted GPRs, Vregs, NZCV, and TLB state (and verify PC == pc + 4!).
        self.fb.local_get(self.l_cpu);
        self.fb.i64_load(3, OFF_PC);
        self.emit_va(pc.wrapping_add(4));
        self.fb.i64_ne();
        self.push_if(BlockType::Void);
        self.fb.local_get(self.l_cpu);
        self.fb.i32_const(EXIT_BRANCH_MISS as i32);
        self.fb.i32_store(2, OFF_EXIT_REASON);
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_cpu);
        self.fb.i64_load(3, OFF_PC);
        self.fb.i64_store(3, OFF_EXIT_ARG);
        self.fb.i32_const(EXIT_BRANCH_MISS as i32);
        self.fb.return_();
        self.pop_end();

        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_INSN_BUDGET);
        self.fb.i32_const(1);
        self.fb.i32_sub();
        self.fb.local_tee(self.l_budget);
        self.fb.local_set(self.l_budget_start);

        self.emit_load_promoted_state();
        self.emit_load_tlb_state();
    }

    // ---- Lazy NZCV evaluation & materialization ----
    pub(crate) fn emit_eval_cond(&mut self, cond: u32) {
        if (cond & 0xE) == 0xE {
            self.fb.i32_const(1);
            return;
        }
        match self.lazy_flags {
            LazyFlags::Materialized => {
                self.emit_eval_cond_from_nzcv(cond);
            }
            LazyFlags::CmpImm { is_64, lhs_local, imm } => {
                self.stats.num_fused_conds += 1;
                self.emit_eval_sub_cond(is_64, cond, Some(lhs_local), None, Some(imm), None);
            }
            LazyFlags::CmpReg { is_64, lhs_local, rhs_local } => {
                self.stats.num_fused_conds += 1;
                self.emit_eval_sub_cond(is_64, cond, Some(lhs_local), Some(rhs_local), None, None);
            }
            LazyFlags::Sub { is_64 } => {
                self.stats.num_fused_conds += 1;
                self.emit_eval_sub_cond(
                    is_64,
                    cond,
                    Some(self.l_fl_lhs.unwrap()),
                    Some(self.l_fl_rhs.unwrap()),
                    None,
                    Some(self.l_fl_res.unwrap()),
                );
            }
            LazyFlags::SubImm { is_64, res_local, imm } => {
                self.stats.num_fused_conds += 1;
                // Reconstruct lhs only when needed; EQ/NE/MI/PL directly inspect `res_local`!
                match cond {
                    0 => {
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_eqz(); } else { self.fb.i32_wrap_i64(); self.fb.i32_eqz(); }
                    }
                    1 => {
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_const(0); self.fb.i64_ne(); }
                        else { self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_ne(); }
                    }
                    4 => {
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_const(0); self.fb.i64_lt_s(); }
                        else { self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_lt_s(); }
                    }
                    5 => {
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_const(0); self.fb.i64_ge_s(); }
                        else { self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_ge_s(); }
                    }
                    6 | 7 if imm > 0 && (if is_64 { (imm as i64) > 0 } else { (imm as u32 as i32) > 0 }) => {
                        // Fast constant-sub overflow: `lhs - imm` overflows signed iff
                        // `res in [INT_MIN - imm, INT_MIN - 1]` <=> `(res - (INT_MIN - imm)) <u imm`!
                        self.fb.local_get(res_local);
                        if is_64 {
                            let lo = (i64::MIN as u64).wrapping_sub(imm);
                            self.fb.i64_const(lo as i64);
                            self.fb.i64_sub();
                            self.fb.i64_const(imm as i64);
                            if cond == 6 { self.fb.i64_lt_u(); } else { self.fb.i64_ge_u(); }
                        } else {
                            let imm32 = imm as u32;
                            let lo = (i32::MIN as u32).wrapping_sub(imm32);
                            self.fb.i32_wrap_i64();
                            self.fb.i32_const(lo as i32);
                            self.fb.i32_sub();
                            self.fb.i32_const(imm32 as i32);
                            if cond == 6 { self.fb.i32_lt_u(); } else { self.fb.i32_ge_u(); }
                        }
                    }
                    _ => {
                        // Reconstruct lhs = res + imm into l_t64_c
                        self.fb.local_get(res_local);
                        self.fb.i64_const(imm as i64);
                        self.fb.i64_add();
                        self.fb.local_set(self.l_t64_c);
                        self.emit_eval_sub_cond(is_64, cond, Some(self.l_t64_c), None, Some(imm), Some(res_local));
                    }
                }
            }
            LazyFlags::Logic { is_64, res_local } => {
                self.stats.num_fused_conds += 1;
                match cond {
                    0 => {
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_eqz(); } else { self.fb.i32_wrap_i64(); self.fb.i32_eqz(); }
                    }
                    1 => {
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_const(0); self.fb.i64_ne(); }
                        else { self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_ne(); }
                    }
                    2 | 6 | 8 => self.fb.i32_const(0), // C=0, V=0
                    3 | 7 | 9 => self.fb.i32_const(1),
                    4 | 11 => {
                        // MI / LT (since V=0, N!=V <=> N==1)
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_const(0); self.fb.i64_lt_s(); }
                        else { self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_lt_s(); }
                    }
                    5 | 10 => {
                        // PL / GE (since V=0, N==V <=> N==0)
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_const(0); self.fb.i64_ge_s(); }
                        else { self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_ge_s(); }
                    }
                    12 => {
                        // GT: res >s 0
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_const(0); self.fb.i64_gt_s(); }
                        else { self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_gt_s(); }
                    }
                    13 => {
                        // LE: res <=s 0
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_const(0); self.fb.i64_le_s(); }
                        else { self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_le_s(); }
                    }
                    _ => self.fb.i32_const(1),
                }
            }
            LazyFlags::Add { is_64 } => {
                let res_local = self.l_fl_res.unwrap();
                let lhs_local = self.l_fl_lhs.unwrap();
                let rhs_local = self.l_fl_rhs.unwrap();
                match cond {
                    0..=5 => {
                        self.stats.num_fused_conds += 1;
                        self.emit_eval_add_fast_cond(is_64, cond, lhs_local, res_local);
                    }
                    6 | 7 => {
                        self.stats.num_fused_conds += 1;
                        self.emit_eval_add_overflow_cond(is_64, cond, lhs_local, rhs_local, res_local);
                    }
                    _ => {
                        self.emit_materialize_lazy_flags();
                        self.emit_eval_cond_from_nzcv(cond);
                    }
                }
            }
            LazyFlags::AddImm { is_64, res_local, imm } => {
                match cond {
                    0 | 1 | 4 | 5 => {
                        self.stats.num_fused_conds += 1;
                        self.emit_eval_add_fast_cond(is_64, cond, res_local, res_local);
                    }
                    2 | 3 => {
                        self.stats.num_fused_conds += 1;
                        self.fb.local_get(res_local);
                        self.fb.i64_const(imm as i64);
                        self.fb.i64_sub();
                        self.fb.local_set(self.l_t64_c);
                        self.emit_eval_add_fast_cond(is_64, cond, self.l_t64_c, res_local);
                    }
                    6 | 7 if imm > 0 && (if is_64 { (imm as i64) > 0 } else { (imm as u32 as i32) > 0 }) => {
                        // Fast constant-add overflow: `lhs + imm` overflows signed iff
                        // `res in [INT_MIN, INT_MIN + imm - 1]` <=> `(res - INT_MIN) <u imm`!
                        self.stats.num_fused_conds += 1;
                        self.fb.local_get(res_local);
                        if is_64 {
                            self.fb.i64_const(i64::MIN);
                            self.fb.i64_sub();
                            self.fb.i64_const(imm as i64);
                            if cond == 6 { self.fb.i64_lt_u(); } else { self.fb.i64_ge_u(); }
                        } else {
                            self.fb.i32_wrap_i64();
                            self.fb.i32_const(i32::MIN);
                            self.fb.i32_sub();
                            self.fb.i32_const(imm as u32 as i32);
                            if cond == 6 { self.fb.i32_lt_u(); } else { self.fb.i32_ge_u(); }
                        }
                    }
                    _ => {
                        self.emit_materialize_lazy_flags();
                        self.emit_eval_cond_from_nzcv(cond);
                    }
                }
            }
            LazyFlags::Fcmp { is_64 } => {
                self.stats.num_fused_conds += 1;
                self.emit_eval_fcmp_cond(is_64, false, cond);
            }
            LazyFlags::FcmpZero { is_64 } => {
                self.stats.num_fused_conds += 1;
                self.emit_eval_fcmp_cond(is_64, true, cond);
            }
        }
    }

    /// Evaluate ARM64 condition `cond` (`0..13`) directly from lazy `FCMP` operands with exact
    /// IEEE-754 NaN semantics (`EQ: ZC`, `LT: N`, `GT: C`, `NaN: CV`).
    fn emit_eval_fcmp_cond(&mut self, is_64: bool, cmp_zero: bool, cond: u32) {
        let a = if is_64 {
            self.l_fl_f64_a.unwrap()
        } else {
            self.l_fl_f32_a.unwrap()
        };
        let b_opt = if cmp_zero {
            None
        } else {
            Some(if is_64 {
                self.l_fl_f64_b.unwrap()
            } else {
                self.l_fl_f32_b.unwrap()
            })
        };
        let push_pair = |ctx: &mut Self| {
            ctx.fb.local_get(a);
            if let Some(b) = b_opt {
                ctx.fb.local_get(b);
            } else if is_64 {
                ctx.fb.f64_const(0.0);
            } else {
                ctx.fb.f32_const(0.0);
            }
        };
        match cond {
            0 => {
                // EQ: a == b
                push_pair(self);
                if is_64 { self.fb.f64_eq(); } else { self.fb.f32_eq(); }
            }
            1 => {
                // NE: a != b (true on NaN)
                push_pair(self);
                if is_64 { self.fb.f64_ne(); } else { self.fb.f32_ne(); }
            }
            2 | 5 => {
                // CS/HS / PL: !(a < b) (EQ, GT, NaN)
                push_pair(self);
                if is_64 { self.fb.f64_lt(); } else { self.fb.f32_lt(); }
                self.fb.i32_eqz();
            }
            3 | 4 => {
                // CC/LO / MI: a < b
                push_pair(self);
                if is_64 { self.fb.f64_lt(); } else { self.fb.f32_lt(); }
            }
            6 => {
                // VS (unordered / NaN): a != a || b != b
                self.fb.local_get(a);
                self.fb.local_get(a);
                if is_64 { self.fb.f64_ne(); } else { self.fb.f32_ne(); }
                if let Some(b) = b_opt {
                    self.fb.local_get(b);
                    self.fb.local_get(b);
                    if is_64 { self.fb.f64_ne(); } else { self.fb.f32_ne(); }
                    self.fb.i32_or();
                }
            }
            7 => {
                // VC (ordered): a == a && b == b
                self.fb.local_get(a);
                self.fb.local_get(a);
                if is_64 { self.fb.f64_eq(); } else { self.fb.f32_eq(); }
                if let Some(b) = b_opt {
                    self.fb.local_get(b);
                    self.fb.local_get(b);
                    if is_64 { self.fb.f64_eq(); } else { self.fb.f32_eq(); }
                    self.fb.i32_and();
                }
            }
            8 => {
                // HI: !(a <= b) (GT, NaN)
                push_pair(self);
                if is_64 { self.fb.f64_le(); } else { self.fb.f32_le(); }
                self.fb.i32_eqz();
            }
            9 => {
                // LS: a <= b (LT, EQ)
                push_pair(self);
                if is_64 { self.fb.f64_le(); } else { self.fb.f32_le(); }
            }
            10 => {
                // GE: a >= b (EQ, GT)
                push_pair(self);
                if is_64 { self.fb.f64_ge(); } else { self.fb.f32_ge(); }
            }
            11 => {
                // LT: !(a >= b) (LT, NaN)
                push_pair(self);
                if is_64 { self.fb.f64_ge(); } else { self.fb.f32_ge(); }
                self.fb.i32_eqz();
            }
            12 => {
                // GT: a > b (GT only)
                push_pair(self);
                if is_64 { self.fb.f64_gt(); } else { self.fb.f32_gt(); }
            }
            13 => {
                // LE: !(a > b) (LT, EQ, NaN)
                push_pair(self);
                if is_64 { self.fb.f64_gt(); } else { self.fb.f32_gt(); }
                self.fb.i32_eqz();
            }
            _ => self.fb.i32_const(1),
        }
    }

    /// Evaluate `VS` (6) or `VC` (7) directly for `res = lhs + rhs`: `V = ((lhs ^ res) & (rhs ^ res)) <s 0`.
    fn emit_eval_add_overflow_cond(&mut self, is_64: bool, cond: u32, lhs_loc: u32, rhs_loc: u32, res_loc: u32) {
        if is_64 {
            self.fb.local_get(lhs_loc);
            self.fb.local_get(res_loc);
            self.fb.i64_xor();
            self.fb.local_get(rhs_loc);
            self.fb.local_get(res_loc);
            self.fb.i64_xor();
            self.fb.i64_and();
            self.fb.i64_const(0);
            if cond == 6 { self.fb.i64_lt_s(); } else { self.fb.i64_ge_s(); }
        } else {
            self.fb.local_get(lhs_loc);
            self.fb.i32_wrap_i64();
            self.fb.local_get(res_loc);
            self.fb.i32_wrap_i64();
            self.fb.i32_xor();
            self.fb.local_get(rhs_loc);
            self.fb.i32_wrap_i64();
            self.fb.local_get(res_loc);
            self.fb.i32_wrap_i64();
            self.fb.i32_xor();
            self.fb.i32_and();
            self.fb.i32_const(0);
            if cond == 6 { self.fb.i32_lt_s(); } else { self.fb.i32_ge_s(); }
        }
    }

    fn emit_eval_add_fast_cond(&mut self, is_64: bool, cond: u32, lhs_loc: u32, res_loc: u32) {
        if is_64 {
            match cond {
                0 => { self.fb.local_get(res_loc); self.fb.i64_eqz(); }
                1 => { self.fb.local_get(res_loc); self.fb.i64_const(0); self.fb.i64_ne(); }
                2 => { self.fb.local_get(res_loc); self.fb.local_get(lhs_loc); self.fb.i64_lt_u(); }
                3 => { self.fb.local_get(res_loc); self.fb.local_get(lhs_loc); self.fb.i64_ge_u(); }
                4 => { self.fb.local_get(res_loc); self.fb.i64_const(0); self.fb.i64_lt_s(); }
                _ => { self.fb.local_get(res_loc); self.fb.i64_const(0); self.fb.i64_ge_s(); }
            }
        } else {
            match cond {
                0 => { self.fb.local_get(res_loc); self.fb.i32_wrap_i64(); self.fb.i32_eqz(); }
                1 => { self.fb.local_get(res_loc); self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_ne(); }
                2 => { self.fb.local_get(res_loc); self.fb.i32_wrap_i64(); self.fb.local_get(lhs_loc); self.fb.i32_wrap_i64(); self.fb.i32_lt_u(); }
                3 => { self.fb.local_get(res_loc); self.fb.i32_wrap_i64(); self.fb.local_get(lhs_loc); self.fb.i32_wrap_i64(); self.fb.i32_ge_u(); }
                4 => { self.fb.local_get(res_loc); self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_lt_s(); }
                _ => { self.fb.local_get(res_loc); self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_ge_s(); }
            }
        }
    }

    fn emit_eval_sub_cond(
        &mut self,
        is_64: bool,
        cond: u32,
        lhs_loc: Option<u32>,
        rhs_loc: Option<u32>,
        rhs_imm: Option<u64>,
        res_loc: Option<u32>,
    ) {
        let push_lhs = |ctx: &mut Self| {
            ctx.fb.local_get(lhs_loc.unwrap());
            if !is_64 {
                ctx.fb.i32_wrap_i64();
            }
        };
        let push_rhs = |ctx: &mut Self| {
            if let Some(rl) = rhs_loc {
                ctx.fb.local_get(rl);
                if !is_64 {
                    ctx.fb.i32_wrap_i64();
                }
            } else {
                let imm = rhs_imm.unwrap();
                if is_64 {
                    ctx.fb.i64_const(imm as i64);
                } else {
                    ctx.fb.i32_const(imm as u32 as i32);
                }
            }
        };
        let push_res = |ctx: &mut Self| {
            if let Some(rl) = res_loc {
                ctx.fb.local_get(rl);
                if !is_64 {
                    ctx.fb.i32_wrap_i64();
                }
            } else {
                push_lhs(ctx);
                push_rhs(ctx);
                if is_64 { ctx.fb.i64_sub(); } else { ctx.fb.i32_sub(); }
            }
        };

        if matches!(cond, 6 | 7) {
            // VS / VC: V = ((lhs ^ rhs) & (lhs ^ res)) <s 0
            push_lhs(self);
            push_rhs(self);
            if is_64 { self.fb.i64_xor(); } else { self.fb.i32_xor(); }
            push_lhs(self);
            push_res(self);
            if is_64 {
                self.fb.i64_xor();
                self.fb.i64_and();
                self.fb.i64_const(0);
                if cond == 6 { self.fb.i64_lt_s(); } else { self.fb.i64_ge_s(); }
            } else {
                self.fb.i32_xor();
                self.fb.i32_and();
                self.fb.i32_const(0);
                if cond == 6 { self.fb.i32_lt_s(); } else { self.fb.i32_ge_s(); }
            }
            return;
        }
        if matches!(cond, 4 | 5) {
            // MI / PL: res <s 0 / res >=s 0
            push_res(self);
            if is_64 {
                self.fb.i64_const(0);
                if cond == 4 { self.fb.i64_lt_s(); } else { self.fb.i64_ge_s(); }
            } else {
                self.fb.i32_const(0);
                if cond == 4 { self.fb.i32_lt_s(); } else { self.fb.i32_ge_s(); }
            }
            return;
        }

        push_lhs(self);
        push_rhs(self);
        if is_64 {
            match cond {
                0 => self.fb.i64_eq(),
                1 => self.fb.i64_ne(),
                2 => self.fb.i64_ge_u(),
                3 => self.fb.i64_lt_u(),
                8 => self.fb.i64_gt_u(),
                9 => self.fb.i64_le_u(),
                10 => self.fb.i64_ge_s(),
                11 => self.fb.i64_lt_s(),
                12 => self.fb.i64_gt_s(),
                13 => self.fb.i64_le_s(),
                _ => { self.fb.drop(); self.fb.drop(); self.fb.i32_const(1); }
            }
        } else {
            match cond {
                0 => self.fb.i32_eq(),
                1 => self.fb.i32_ne(),
                2 => self.fb.i32_ge_u(),
                3 => self.fb.i32_lt_u(),
                8 => self.fb.i32_gt_u(),
                9 => self.fb.i32_le_u(),
                10 => self.fb.i32_ge_s(),
                11 => self.fb.i32_lt_s(),
                12 => self.fb.i32_gt_s(),
                13 => self.fb.i32_le_s(),
                _ => { self.fb.drop(); self.fb.drop(); self.fb.i32_const(1); }
            }
        }
    }

    fn emit_eval_cond_from_nzcv(&mut self, cond: u32) {
        let nzcv = self.l_nzcv.unwrap();
        match cond {
            0 => {
                // EQ: Z == 1
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x4000_0000);
                self.fb.i32_and();
                self.fb.i32_const(0);
                self.fb.i32_ne();
            }
            1 => {
                // NE: Z == 0
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x4000_0000);
                self.fb.i32_and();
                self.fb.i32_eqz();
            }
            2 => {
                // CS: C == 1
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x2000_0000);
                self.fb.i32_and();
                self.fb.i32_const(0);
                self.fb.i32_ne();
            }
            3 => {
                // CC: C == 0
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x2000_0000);
                self.fb.i32_and();
                self.fb.i32_eqz();
            }
            4 => {
                // MI: N == 1 (bit 31)
                self.fb.local_get(nzcv);
                self.fb.i32_const(0);
                self.fb.i32_lt_s();
            }
            5 => {
                // PL: N == 0
                self.fb.local_get(nzcv);
                self.fb.i32_const(0);
                self.fb.i32_ge_s();
            }
            6 => {
                // VS: V == 1
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x1000_0000);
                self.fb.i32_and();
                self.fb.i32_const(0);
                self.fb.i32_ne();
            }
            7 => {
                // VC: V == 0
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x1000_0000);
                self.fb.i32_and();
                self.fb.i32_eqz();
            }
            8 => {
                // HI: C == 1 && Z == 0
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x6000_0000);
                self.fb.i32_and();
                self.fb.i32_const(0x2000_0000);
                self.fb.i32_eq();
            }
            9 => {
                // LS: C == 0 || Z == 1
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x6000_0000);
                self.fb.i32_and();
                self.fb.i32_const(0x2000_0000);
                self.fb.i32_ne();
            }
            10 => {
                // GE: N == V
                self.fb.local_get(nzcv);
                self.fb.local_get(nzcv);
                self.fb.i32_const(3);
                self.fb.i32_shl();
                self.fb.i32_xor();
                self.fb.i32_const(0);
                self.fb.i32_ge_s();
            }
            11 => {
                // LT: N != V
                self.fb.local_get(nzcv);
                self.fb.local_get(nzcv);
                self.fb.i32_const(3);
                self.fb.i32_shl();
                self.fb.i32_xor();
                self.fb.i32_const(0);
                self.fb.i32_lt_s();
            }
            12 => {
                // GT: Z == 0 && N == V
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x4000_0000);
                self.fb.i32_and();
                self.fb.i32_eqz();
                self.fb.local_get(nzcv);
                self.fb.local_get(nzcv);
                self.fb.i32_const(3);
                self.fb.i32_shl();
                self.fb.i32_xor();
                self.fb.i32_const(0);
                self.fb.i32_ge_s();
                self.fb.i32_and();
            }
            13 => {
                // LE: Z == 1 || N != V
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x4000_0000);
                self.fb.i32_and();
                self.fb.i32_const(0);
                self.fb.i32_ne();
                self.fb.local_get(nzcv);
                self.fb.local_get(nzcv);
                self.fb.i32_const(3);
                self.fb.i32_shl();
                self.fb.i32_xor();
                self.fb.i32_const(0);
                self.fb.i32_lt_s();
                self.fb.i32_or();
            }
            _ => self.fb.i32_const(1),
        }
    }

    /// Materialize `self.lazy_flags` into `l_nzcv` (bits `[31:28]`).
    pub(crate) fn emit_materialize_lazy_flags(&mut self) {
        let Some(l_nzcv) = self.l_nzcv else {
            self.lazy_flags = LazyFlags::Materialized;
            return;
        };
        match self.lazy_flags {
            LazyFlags::Materialized => return,
            LazyFlags::Logic { is_64, res_local } => {
                // N = sign(res), Z = (res == 0), C = 0, V = 0
                self.fb.local_get(res_local);
                if is_64 {
                    self.fb.i64_const(32);
                    self.fb.i64_shr_u();
                    self.fb.i32_wrap_i64();
                    self.fb.i32_const(0x8000_0000u32 as i32);
                    self.fb.i32_and();
                    self.fb.local_get(res_local);
                    self.fb.i64_eqz();
                } else {
                    self.fb.i32_wrap_i64();
                    self.fb.i32_const(0x8000_0000u32 as i32);
                    self.fb.i32_and();
                    self.fb.local_get(res_local);
                    self.fb.i32_wrap_i64();
                    self.fb.i32_eqz();
                }
                self.fb.i32_const(30);
                self.fb.i32_shl();
                self.fb.i32_or();
                self.fb.local_set(l_nzcv);
            }
            LazyFlags::Sub { is_64 } => {
                self.emit_materialize_sub_nzcv(
                    is_64,
                    self.l_fl_lhs.unwrap(),
                    self.l_fl_rhs.unwrap(),
                    self.l_fl_res.unwrap(),
                );
            }
            LazyFlags::SubImm { is_64, res_local, imm } => {
                let l_lhs = self.l_fl_lhs.unwrap();
                let l_rhs = self.l_fl_rhs.unwrap();
                self.fb.local_get(res_local);
                self.fb.i64_const(imm as i64);
                self.fb.i64_add();
                self.fb.local_set(l_lhs);
                self.fb.i64_const(imm as i64);
                self.fb.local_set(l_rhs);
                self.emit_materialize_sub_nzcv(is_64, l_lhs, l_rhs, res_local);
            }
            LazyFlags::CmpImm { is_64, lhs_local, imm } => {
                let l_rhs = self.l_fl_rhs.unwrap();
                let l_res = self.l_fl_res.unwrap();
                self.fb.i64_const(imm as i64);
                self.fb.local_set(l_rhs);
                self.fb.local_get(lhs_local);
                self.fb.i64_const(imm as i64);
                self.fb.i64_sub();
                self.fb.local_set(l_res);
                self.emit_materialize_sub_nzcv(is_64, lhs_local, l_rhs, l_res);
            }
            LazyFlags::CmpReg { is_64, lhs_local, rhs_local } => {
                let l_res = self.l_fl_res.unwrap();
                self.fb.local_get(lhs_local);
                self.fb.local_get(rhs_local);
                self.fb.i64_sub();
                self.fb.local_set(l_res);
                self.emit_materialize_sub_nzcv(is_64, lhs_local, rhs_local, l_res);
            }
            LazyFlags::Add { is_64 } => {
                self.emit_materialize_add_nzcv(
                    is_64,
                    self.l_fl_lhs.unwrap(),
                    self.l_fl_rhs.unwrap(),
                    self.l_fl_res.unwrap(),
                );
            }
            LazyFlags::AddImm { is_64, res_local, imm } => {
                let l_lhs = self.l_fl_lhs.unwrap();
                let l_rhs = self.l_fl_rhs.unwrap();
                self.fb.local_get(res_local);
                self.fb.i64_const(imm as i64);
                self.fb.i64_sub();
                self.fb.local_set(l_lhs);
                self.fb.i64_const(imm as i64);
                self.fb.local_set(l_rhs);
                self.emit_materialize_add_nzcv(is_64, l_lhs, l_rhs, res_local);
            }
            LazyFlags::Fcmp { is_64 } => {
                self.emit_materialize_fcmp_nzcv(is_64, false);
            }
            LazyFlags::FcmpZero { is_64 } => {
                self.emit_materialize_fcmp_nzcv(is_64, true);
            }
        }
        self.lazy_flags = LazyFlags::Materialized;
    }

    /// Branchlessly materialize ARM64 `FCMP` NZCV (`EQ=0x6000_0000`, `LT=0x8000_0000`,
    /// `GT=0x2000_0000`, `NaN=0x3000_0000`) from lazy FP locals into `l_nzcv`.
    fn emit_materialize_fcmp_nzcv(&mut self, is_64: bool, cmp_zero: bool) {
        let l_nzcv = self.l_nzcv.unwrap();
        let a = if is_64 {
            self.l_fl_f64_a.unwrap()
        } else {
            self.l_fl_f32_a.unwrap()
        };
        let b_opt = if cmp_zero {
            None
        } else {
            Some(if is_64 {
                self.l_fl_f64_b.unwrap()
            } else {
                self.l_fl_f32_b.unwrap()
            })
        };
        let push_pair = |ctx: &mut Self| {
            ctx.fb.local_get(a);
            if let Some(b) = b_opt {
                ctx.fb.local_get(b);
            } else if is_64 {
                ctx.fb.f64_const(0.0);
            } else {
                ctx.fb.f32_const(0.0);
            }
        };

        // select(EQ, select(LT, select(GT, NaN, a > b), a < b), a == b)
        self.fb.i32_const(0x6000_0000);
        self.fb.i32_const(0x8000_0000u32 as i32);
        self.fb.i32_const(0x2000_0000);
        self.fb.i32_const(0x3000_0000);
        push_pair(self);
        if is_64 { self.fb.f64_gt(); } else { self.fb.f32_gt(); }
        self.fb.select();
        push_pair(self);
        if is_64 { self.fb.f64_lt(); } else { self.fb.f32_lt(); }
        self.fb.select();
        push_pair(self);
        if is_64 { self.fb.f64_eq(); } else { self.fb.f32_eq(); }
        self.fb.select();
        self.fb.local_set(l_nzcv);
    }

    pub(crate) fn emit_materialize_sub_nzcv(&mut self, is_64: bool, lhs: u32, rhs: u32, res: u32) {
        let l_nzcv = self.l_nzcv.unwrap();
        if is_64 {
            // N (bit 31)
            self.fb.local_get(res);
            self.fb.i64_const(32);
            self.fb.i64_shr_u();
            self.fb.i32_wrap_i64();
            self.fb.i32_const(0x8000_0000u32 as i32);
            self.fb.i32_and();
            // Z (bit 30)
            self.fb.local_get(res);
            self.fb.i64_eqz();
            self.fb.i32_const(30);
            self.fb.i32_shl();
            self.fb.i32_or();
            // C = (lhs >=u rhs) (bit 29)
            self.fb.local_get(lhs);
            self.fb.local_get(rhs);
            self.fb.i64_ge_u();
            self.fb.i32_const(29);
            self.fb.i32_shl();
            self.fb.i32_or();
            // V = (((lhs ^ rhs) & (lhs ^ res)) <s 0) (bit 28)
            self.fb.local_get(lhs);
            self.fb.local_get(rhs);
            self.fb.i64_xor();
            self.fb.local_get(lhs);
            self.fb.local_get(res);
            self.fb.i64_xor();
            self.fb.i64_and();
            self.fb.i64_const(0);
            self.fb.i64_lt_s();
            self.fb.i32_const(28);
            self.fb.i32_shl();
            self.fb.i32_or();
            self.fb.local_set(l_nzcv);
        } else {
            // 32-bit SUB NZCV
            self.fb.local_get(res);
            self.fb.i32_wrap_i64();
            self.fb.local_tee(self.l_t32_b);
            self.fb.i32_const(0x8000_0000u32 as i32);
            self.fb.i32_and();

            self.fb.local_get(self.l_t32_b);
            self.fb.i32_eqz();
            self.fb.i32_const(30);
            self.fb.i32_shl();
            self.fb.i32_or();

            self.fb.local_get(lhs);
            self.fb.i32_wrap_i64();
            self.fb.local_tee(self.l_t32_c);
            self.fb.local_get(rhs);
            self.fb.i32_wrap_i64();
            self.fb.i32_ge_u();
            self.fb.i32_const(29);
            self.fb.i32_shl();
            self.fb.i32_or();

            self.fb.local_get(self.l_t32_c);
            self.fb.local_get(rhs);
            self.fb.i32_wrap_i64();
            self.fb.i32_xor();
            self.fb.local_get(self.l_t32_c);
            self.fb.local_get(self.l_t32_b);
            self.fb.i32_xor();
            self.fb.i32_and();
            self.fb.i32_const(0);
            self.fb.i32_lt_s();
            self.fb.i32_const(28);
            self.fb.i32_shl();
            self.fb.i32_or();
            self.fb.local_set(l_nzcv);
        }
    }

    pub(crate) fn emit_materialize_add_nzcv(&mut self, is_64: bool, lhs: u32, rhs: u32, res: u32) {
        let l_nzcv = self.l_nzcv.unwrap();
        if is_64 {
            // N (bit 31)
            self.fb.local_get(res);
            self.fb.i64_const(32);
            self.fb.i64_shr_u();
            self.fb.i32_wrap_i64();
            self.fb.i32_const(0x8000_0000u32 as i32);
            self.fb.i32_and();
            // Z (bit 30)
            self.fb.local_get(res);
            self.fb.i64_eqz();
            self.fb.i32_const(30);
            self.fb.i32_shl();
            self.fb.i32_or();
            // C = (res <u lhs) (bit 29)
            self.fb.local_get(res);
            self.fb.local_get(lhs);
            self.fb.i64_lt_u();
            self.fb.i32_const(29);
            self.fb.i32_shl();
            self.fb.i32_or();
            // V = (((!(lhs ^ rhs)) & (lhs ^ res)) <s 0) (bit 28)
            self.fb.local_get(lhs);
            self.fb.local_get(rhs);
            self.fb.i64_xor();
            self.fb.i64_const(-1);
            self.fb.i64_xor();
            self.fb.local_get(lhs);
            self.fb.local_get(res);
            self.fb.i64_xor();
            self.fb.i64_and();
            self.fb.i64_const(0);
            self.fb.i64_lt_s();
            self.fb.i32_const(28);
            self.fb.i32_shl();
            self.fb.i32_or();
            self.fb.local_set(l_nzcv);
        } else {
            self.fb.local_get(res);
            self.fb.i32_wrap_i64();
            self.fb.local_tee(self.l_t32_b);
            self.fb.i32_const(0x8000_0000u32 as i32);
            self.fb.i32_and();

            self.fb.local_get(self.l_t32_b);
            self.fb.i32_eqz();
            self.fb.i32_const(30);
            self.fb.i32_shl();
            self.fb.i32_or();

            self.fb.local_get(self.l_t32_b);
            self.fb.local_get(lhs);
            self.fb.i32_wrap_i64();
            self.fb.local_tee(self.l_t32_c);
            self.fb.i32_lt_u();
            self.fb.i32_const(29);
            self.fb.i32_shl();
            self.fb.i32_or();

            self.fb.local_get(self.l_t32_c);
            self.fb.local_get(rhs);
            self.fb.i32_wrap_i64();
            self.fb.i32_xor();
            self.fb.i32_const(-1);
            self.fb.i32_xor();
            self.fb.local_get(self.l_t32_c);
            self.fb.local_get(self.l_t32_b);
            self.fb.i32_xor();
            self.fb.i32_and();
            self.fb.i32_const(0);
            self.fb.i32_lt_s();
            self.fb.i32_const(28);
            self.fb.i32_shl();
            self.fb.i32_or();
            self.fb.local_set(l_nzcv);
        }
    }

    // ---- Instruction dispatcher ----
    fn compile_non_term_insn(&mut self, blk: &BasicBlock, idx: usize, insn: u32, pc: u64) {
        let nzcv_live_after = blk.nzcv_live_after[idx];
        let compiled = match (insn >> 25) & 0xF {
            0b1000 | 0b1001 => self.compile_dp_imm(insn, pc, nzcv_live_after),
            0b1010 | 0b1011 => self.compile_sys_non_branch(insn, pc),
            0b0100 | 0b0110 | 0b1100 | 0b1110 => self.compile_ldst(blk, idx, insn, pc),
            0b0101 | 0b1101 => self.compile_dp_reg(insn, nzcv_live_after),
            0b0111 | 0b1111 => self.compile_fp_simd(insn, pc, nzcv_live_after),
            _ => false,
        };
        if compiled {
            self.pending_insns += 1;
            self.stats.num_native_insns += 1;
        } else {
            self.emit_interp_fallback(pc, false);
        }
    }

    // =========================================================================
    // Data Processing - Immediate (op0 = 100x)
    // =========================================================================
    fn compile_dp_imm(&mut self, insn: u32, pc: u64, nzcv_live_after: bool) -> bool {
        let op0 = (insn >> 23) & 0x7;
        match op0 {
            // ADR / ADRP
            0b000 | 0b001 => {
                let rd = insn & 0x1F;
                let immlo = ((insn >> 29) & 0x3) as u64;
                let immhi = ((insn >> 5) & 0x7_FFFF) as u64;
                let imm21 = (immhi << 2) | immlo;
                let is_adrp = (insn >> 31) != 0;
                let offset = if is_adrp {
                    sign_extend(imm21 << 12, 33)
                } else {
                    sign_extend(imm21, 21)
                };
                let base = if is_adrp { pc & !0xFFF } else { pc };
                self.emit_va(base.wrapping_add(offset));
                self.emit_write_gpr(rd);
                true
            }
            // ADD / SUB / ADDS / SUBS (immediate)
            0b010 | 0b011 => {
                let sf = (insn >> 31) != 0;
                let op = ((insn >> 30) & 1) != 0; // 0=ADD, 1=SUB
                let s = ((insn >> 29) & 1) != 0;
                let sh = (insn >> 22) & 3;
                if sh >= 2 {
                    return false;
                }
                let imm12 = ((insn >> 10) & 0xFFF) as u64;
                let imm = if sh == 1 { imm12 << 12 } else { imm12 };
                let rn = (insn >> 5) & 0x1F;
                let rd = insn & 0x1F;

                if s && !nzcv_live_after {
                    self.stats.num_dead_nzcv_elims += 1;
                }

                // Special ultra-fast case: CMP (SUBS XZR/WZR, Xn/SP, #imm) when NZCV is live!
                if s && op && rd == 31 {
                    if nzcv_live_after {
                        let lhs_loc = if let Some(loc) = self.gpr_locals[rn as usize] {
                            loc
                        } else {
                            let tmp = self.l_fl_lhs.unwrap();
                            self.emit_read_gpr_sp(rn);
                            self.fb.local_set(tmp);
                            tmp
                        };
                        self.lazy_flags = LazyFlags::CmpImm {
                            is_64: sf,
                            lhs_local: lhs_loc,
                            imm: if sf { imm } else { imm & 0xFFFF_FFFF },
                        };
                    }
                    return true;
                }

                self.emit_read_gpr_sp(rn);
                if sf {
                    if imm != 0 {
                        self.fb.i64_const(imm as i64);
                        if op { self.fb.i64_sub(); } else { self.fb.i64_add(); }
                    }
                } else {
                    self.fb.i32_wrap_i64();
                    if imm != 0 {
                        self.fb.i32_const(imm as u32 as i32);
                        if op { self.fb.i32_sub(); } else { self.fb.i32_add(); }
                    }
                    self.fb.i64_extend_i32_u();
                }

                if s {
                    if nzcv_live_after {
                        if rd < 31 {
                            if let Some(rd_loc) = self.gpr_locals[rd as usize] {
                                self.detach_lazy_if_uses(rd_loc);
                                self.fb.local_set(rd_loc);
                                self.lazy_flags = if op {
                                    LazyFlags::SubImm {
                                        is_64: sf,
                                        res_local: rd_loc,
                                        imm: if sf { imm } else { imm & 0xFFFF_FFFF },
                                    }
                                } else {
                                    LazyFlags::AddImm {
                                        is_64: sf,
                                        res_local: rd_loc,
                                        imm: if sf { imm } else { imm & 0xFFFF_FFFF },
                                    }
                                };
                                return true;
                            }
                        }
                        let fl_res = self.l_fl_res.unwrap();
                        self.fb.local_tee(fl_res);
                        self.emit_write_gpr(rd);
                        self.lazy_flags = if op {
                            LazyFlags::SubImm {
                                is_64: sf,
                                res_local: fl_res,
                                imm: if sf { imm } else { imm & 0xFFFF_FFFF },
                            }
                        } else {
                            LazyFlags::AddImm {
                                is_64: sf,
                                res_local: fl_res,
                                imm: if sf { imm } else { imm & 0xFFFF_FFFF },
                            }
                        };
                    } else {
                        self.emit_write_gpr(rd);
                    }
                } else {
                    self.emit_write_gpr_sp(rd);
                }
                true
            }
            // Logical (immediate): AND / ORR / EOR / ANDS
            0b100 => {
                let sf = (insn >> 31) != 0;
                let opc = (insn >> 29) & 3;
                let n = (insn >> 22) & 1;
                let immr = (insn >> 16) & 0x3F;
                let imms = (insn >> 10) & 0x3F;
                let rn = (insn >> 5) & 0x1F;
                let rd = insn & 0x1F;
                if !sf && n != 0 {
                    return false;
                }
                let Some((wmask, _)) = decode_bitmasks(n, imms, immr, true) else {
                    return false;
                };
                let imm = if sf { wmask } else { wmask & 0xFFFF_FFFF };

                self.emit_read_gpr(rn);
                if !sf {
                    self.fb.i64_const(0xFFFF_FFFF);
                    self.fb.i64_and();
                }
                self.fb.i64_const(imm as i64);
                match opc {
                    0 | 3 => self.fb.i64_and(),
                    1 => self.fb.i64_or(),
                    _ => self.fb.i64_xor(),
                }
                if opc == 3 {
                    if nzcv_live_after {
                        if rd < 31 {
                            if let Some(rd_loc) = self.gpr_locals[rd as usize] {
                                self.detach_lazy_if_uses(rd_loc);
                                self.fb.local_set(rd_loc);
                                self.lazy_flags = LazyFlags::Logic { is_64: sf, res_local: rd_loc };
                                return true;
                            }
                        }
                        let fl_res = self.l_fl_res.unwrap();
                        self.fb.local_tee(fl_res);
                        self.emit_write_gpr(rd);
                        self.lazy_flags = LazyFlags::Logic { is_64: sf, res_local: fl_res };
                    } else {
                        self.stats.num_dead_nzcv_elims += 1;
                        self.emit_write_gpr(rd);
                    }
                } else {
                    self.emit_write_gpr_sp(rd);
                }
                true
            }
            // MOVN / MOVZ / MOVK
            0b101 => {
                let sf = (insn >> 31) != 0;
                let opc = (insn >> 29) & 3;
                let hw = (insn >> 21) & 3;
                let imm16 = ((insn >> 5) & 0xFFFF) as u64;
                let rd = insn & 0x1F;
                if (!sf && hw >= 2) || opc == 1 {
                    return false;
                }
                let pos = hw * 16;
                let mask32 = if sf { u64::MAX } else { 0xFFFF_FFFF };
                match opc {
                    0 => {
                        let val = (!(imm16 << pos)) & mask32;
                        self.fb.i64_const(val as i64);
                    }
                    2 => {
                        let val = (imm16 << pos) & mask32;
                        self.fb.i64_const(val as i64);
                    }
                    3 => {
                        let keep_mask = (!(0xFFFFu64 << pos)) & mask32;
                        self.emit_read_gpr(rd);
                        self.fb.i64_const(keep_mask as i64);
                        self.fb.i64_and();
                        if imm16 != 0 {
                            self.fb.i64_const((imm16 << pos) as i64);
                            self.fb.i64_or();
                        }
                    }
                    _ => return false,
                }
                self.emit_write_gpr(rd);
                true
            }
            // Bitfield: SBFM / BFM / UBFM
            0b110 => {
                let sf = (insn >> 31) != 0;
                let opc = (insn >> 29) & 3;
                let n = (insn >> 22) & 1;
                let immr = (insn >> 16) & 0x3F;
                let imms = (insn >> 10) & 0x3F;
                let rn = (insn >> 5) & 0x1F;
                let rd = insn & 0x1F;
                if (sf && n == 0) || (!sf && (n != 0 || immr >= 32 || imms >= 32)) || opc == 3 {
                    return false;
                }
                let Some((wmask, tmask)) = decode_bitmasks(n, imms, immr, false) else {
                    return false;
                };
                let width = if sf { 64 } else { 32 };
                let reg_mask = if sf { u64::MAX } else { 0xFFFF_FFFF };

                // Fast-path common aliases: LSL, LSR, ASR, UXTB, UXTH, SXTB, SXTH, SXTW!
                if opc == 2 && imms == width - 1 {
                    // LSR #immr
                    self.emit_read_gpr(rn);
                    if sf {
                        if immr != 0 {
                            self.fb.i64_const(immr as i64);
                            self.fb.i64_shr_u();
                        }
                    } else {
                        self.fb.i32_wrap_i64();
                        if immr != 0 {
                            self.fb.i32_const(immr as i32);
                            self.fb.i32_shr_u();
                        }
                        self.fb.i64_extend_i32_u();
                    }
                    self.emit_write_gpr(rd);
                    return true;
                }
                if opc == 2 && imms + 1 == immr {
                    // LSL #(width - immr)
                    let sh = width - immr;
                    self.emit_read_gpr(rn);
                    if sf {
                        self.fb.i64_const(sh as i64);
                        self.fb.i64_shl();
                    } else {
                        self.fb.i32_wrap_i64();
                        self.fb.i32_const(sh as i32);
                        self.fb.i32_shl();
                        self.fb.i64_extend_i32_u();
                    }
                    self.emit_write_gpr(rd);
                    return true;
                }
                if opc == 2 && immr == 0 && (imms == 7 || imms == 15) {
                    // UXTB / UXTH
                    self.emit_read_gpr(rn);
                    self.fb.i64_const(if imms == 7 { 0xFF } else { 0xFFFF });
                    self.fb.i64_and();
                    self.emit_write_gpr(rd);
                    return true;
                }
                if opc == 0 && imms == width - 1 {
                    // ASR #immr
                    self.emit_read_gpr(rn);
                    if sf {
                        if immr != 0 {
                            self.fb.i64_const(immr as i64);
                            self.fb.i64_shr_s();
                        }
                    } else {
                        self.fb.i32_wrap_i64();
                        if immr != 0 {
                            self.fb.i32_const(immr as i32);
                            self.fb.i32_shr_s();
                        }
                        self.fb.i64_extend_i32_u();
                    }
                    self.emit_write_gpr(rd);
                    return true;
                }
                if opc == 0 && immr == 0 && (imms == 7 || imms == 15 || (sf && imms == 31)) {
                    // SXTB / SXTH / SXTW
                    self.emit_read_gpr(rn);
                    if sf {
                        match imms {
                            7 => self.fb.i64_extend8_s(),
                            15 => self.fb.i64_extend16_s(),
                            _ => self.fb.i64_extend32_s(),
                        }
                    } else {
                        self.fb.i32_wrap_i64();
                        if imms == 7 { self.fb.i32_extend8_s(); } else { self.fb.i32_extend16_s(); }
                        self.fb.i64_extend_i32_u();
                    }
                    self.emit_write_gpr(rd);
                    return true;
                }

                // General SBFM / BFM / UBFM
                self.emit_read_gpr(rn);
                if sf {
                    self.fb.local_tee(self.l_t64_a);
                    if immr != 0 {
                        self.fb.i64_const(immr as i64);
                        self.fb.i64_rotr();
                    }
                } else {
                    self.fb.i32_wrap_i64();
                    self.fb.local_tee(self.l_t32_a);
                    if immr != 0 {
                        self.fb.i32_const(immr as i32);
                        self.fb.i32_rotr();
                    }
                    self.fb.i64_extend_i32_u();
                }
                self.fb.local_set(self.l_t64_b); // ror_src

                match opc {
                    0 => {
                        // SBFM: ((top & !tmask) | ((ror_src & wmask) & tmask)) & reg_mask
                        let bot_mask = wmask & tmask & reg_mask;
                        let top_mask = (!tmask) & reg_mask;
                        self.fb.local_get(self.l_t64_b);
                        self.fb.i64_const(bot_mask as i64);
                        self.fb.i64_and();
                        if top_mask != 0 {
                            // sign_bit = (src >> imms) & 1 -> arithmetic sign mask
                            if sf {
                                self.fb.local_get(self.l_t64_a);
                                self.fb.i64_const((63 - imms) as i64);
                                self.fb.i64_shl();
                                self.fb.i64_const(63);
                                self.fb.i64_shr_s();
                            } else {
                                self.fb.local_get(self.l_t32_a);
                                self.fb.i32_const((31 - imms) as i32);
                                self.fb.i32_shl();
                                self.fb.i32_const(31);
                                self.fb.i32_shr_s();
                                self.fb.i64_extend_i32_u();
                            }
                            self.fb.i64_const(top_mask as i64);
                            self.fb.i64_and();
                            self.fb.i64_or();
                        }
                    }
                    1 => {
                        // BFM: dst_keep = (!tmask | !wmask) & reg_mask; src_keep = (wmask & tmask) & reg_mask
                        let src_keep = wmask & tmask & reg_mask;
                        let dst_keep = (!src_keep) & reg_mask;
                        self.emit_read_gpr(rd);
                        self.fb.i64_const(dst_keep as i64);
                        self.fb.i64_and();
                        self.fb.local_get(self.l_t64_b);
                        self.fb.i64_const(src_keep as i64);
                        self.fb.i64_and();
                        self.fb.i64_or();
                    }
                    2 => {
                        // UBFM
                        let m = wmask & tmask & reg_mask;
                        self.fb.local_get(self.l_t64_b);
                        self.fb.i64_const(m as i64);
                        self.fb.i64_and();
                    }
                    _ => return false,
                }
                self.emit_write_gpr(rd);
                true
            }
            // EXTR (and ROR immediate when rn == rm!)
            0b111 => {
                let sf = (insn >> 31) != 0;
                let op21 = (insn >> 29) & 3;
                let n = (insn >> 22) & 1;
                let o0 = (insn >> 21) & 1;
                let rm = (insn >> 16) & 0x1F;
                let imms = (insn >> 10) & 0x3F;
                let rn = (insn >> 5) & 0x1F;
                let rd = insn & 0x1F;
                if op21 != 0 || o0 != 0 || (sf != (n == 1)) || (!sf && imms >= 32) {
                    return false;
                }
                if rn == rm {
                    // ROR!
                    self.emit_read_gpr(rm);
                    if sf {
                        if imms != 0 {
                            self.fb.i64_const(imms as i64);
                            self.fb.i64_rotr();
                        }
                    } else {
                        self.fb.i32_wrap_i64();
                        if imms != 0 {
                            self.fb.i32_const(imms as i32);
                            self.fb.i32_rotr();
                        }
                        self.fb.i64_extend_i32_u();
                    }
                } else if imms == 0 {
                    self.emit_read_gpr(rm);
                    if !sf {
                        self.fb.i64_const(0xFFFF_FFFF);
                        self.fb.i64_and();
                    }
                } else if sf {
                    self.emit_read_gpr(rm);
                    self.fb.i64_const(imms as i64);
                    self.fb.i64_shr_u();
                    self.emit_read_gpr(rn);
                    self.fb.i64_const((64 - imms) as i64);
                    self.fb.i64_shl();
                    self.fb.i64_or();
                } else {
                    self.emit_read_gpr(rm);
                    self.fb.i32_wrap_i64();
                    self.fb.i32_const(imms as i32);
                    self.fb.i32_shr_u();
                    self.emit_read_gpr(rn);
                    self.fb.i32_wrap_i64();
                    self.fb.i32_const((32 - imms) as i32);
                    self.fb.i32_shl();
                    self.fb.i32_or();
                    self.fb.i64_extend_i32_u();
                }
                self.emit_write_gpr(rd);
                true
            }
            _ => false,
        }
    }

    // =========================================================================
    // System / Hints / Barriers / DC ZVA (non-branch `101x`)
    // =========================================================================
    fn compile_sys_non_branch(&mut self, insn: u32, pc: u64) -> bool {
        if self.opts.smp {
            if is_dmb(insn) {
                if self.opts.shared_memory_max_pages.is_some() {
                    self.fb.atomic_fence();
                    return true;
                }
                return false;
            }
            if is_dsb(insn) || is_sev(insn) {
                // DSB ISH synchronizes cross-core TLBI shootdowns; SEV wakes WFE waiters.
                return false;
            }
        }
        if is_pure_nop_sys_for(insn, self.opts.smp) {
            return true;
        }
        // DRPS (0xD6BF_03E0) -> NOP at EL1
        if insn == 0xD6BF_03E0 {
            return true;
        }
        if is_clrex(insn) {
            self.block_mem_anchor = None;
            self.fb.local_get(self.l_cpu);
            self.fb.i32_const(0);
            self.fb.i32_store(2, OFF_EXCL_VALID);
            if let Some(l_excl) = self.l_excl_valid {
                self.fb.i32_const(0);
                self.fb.local_set(l_excl);
            }
            return true;
        }
        if is_dc_zva(insn) {
            let rt = insn & 0x1F;
            self.emit_dc_zva(rt, pc);
            return true;
        }
        // Inline `MRS Xt, TPIDRRO_EL0` (readable at EL0 & EL1; libSystem pthread/malloc hotpath!)
        if is_mrs_tpidrro_el0(insn) {
            let rt = insn & 0x1F;
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, OFF_TPIDRRO_EL0);
            self.emit_write_gpr(rt);
            return true;
        }
        // Inline `MRS Xt, TPIDR_EL1` for kernel TTBR1 pages (EL1 guaranteed; XNU current_thread()!)
        if is_mrs_tpidr_el1(insn) && (self.cfg.base_va >> 55) != 0 {
            let rt = insn & 0x1F;
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, OFF_TPIDR_EL1);
            self.emit_write_gpr(rt);
            return true;
        }
        // Inline `MRS Xt, DAIF` for kernel TTBR1 pages (EL1 guaranteed; XNU ml_set_interrupts_enabled!)
        if is_mrs_daif(insn) && (self.cfg.base_va >> 55) != 0 {
            let rt = insn & 0x1F;
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_PSTATE);
            self.fb.i32_const(0x3C0);
            self.fb.i32_and();
            self.fb.i64_extend_i32_u();
            self.emit_write_gpr(rt);
            return true;
        }
        // Inline `MSR DAIFSet, #imm4` for kernel TTBR1 pages (setting mask bits can never wake an IRQ/FIQ!)
        if is_msr_daifset(insn) && (self.cfg.base_va >> 55) != 0 {
            let imm4 = (insn >> 8) & 0xF;
            if imm4 != 0 {
                self.fb.local_get(self.l_cpu);
                self.fb.local_get(self.l_cpu);
                self.fb.i32_load(2, OFF_PSTATE);
                self.fb.i32_const((imm4 << 6) as i32);
                self.fb.i32_or();
                self.fb.i32_store(2, OFF_PSTATE);
            }
            return true;
        }
        // Inline `MRS Xt, FPCR` / `FPSR` when FP is not trapped (hot in libm/BEAM/Swift float paths).
        if !self.opts.fp_trapped && is_mrs_fpcr(insn) {
            let rt = insn & 0x1F;
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_FPCR);
            self.fb.i64_extend_i32_u();
            self.emit_write_gpr(rt);
            return true;
        }
        if !self.opts.fp_trapped && is_mrs_fpsr(insn) {
            let rt = insn & 0x1F;
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_FPSR);
            self.fb.i64_extend_i32_u();
            self.emit_write_gpr(rt);
            return true;
        }
        // Inline `MRS Xt, CNTVCT_EL0` / `CNTPCT_EL0` in SMP mode via 1 atomic load of `SmpClock.virtual_ticks`.
        if is_mrs_cntvct_or_cntpct(insn) && self.opts.smp && self.opts.shared_memory_max_pages.is_some() {
            let rt = insn & 0x1F;
            self.emit_materialize_lazy_flags();
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_SMP_CNT_PTR);
            self.fb.local_tee(self.l_t32_a);
            self.fb.i32_eqz();
            self.push_if(BlockType::Void);
            self.emit_interp_fallback_inline(pc);
            self.fb.else_();
            self.fb.local_get(self.l_t32_a);
            self.fb.i64_atomic_load(0);
            self.emit_write_gpr(rt);
            self.pop_end();
            return true;
        }
        // Inline `MRS Xt, CNTVCT_EL0` / `CNTPCT_EL0` in single-core mode (BEAM scheduler / rtclock hotpath!).
        if is_mrs_cntvct_or_cntpct(insn) && !self.opts.smp {
            let rt = insn & 0x1F;
            self.emit_materialize_lazy_flags();
            // Load cnt_shift -> l_t32_a (`6` = wall-clock, `1` = synthetic, `-1` = fallback)
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_CNT_SHIFT);
            self.fb.local_tee(self.l_t32_a);
            self.fb.i32_const(-1);
            self.fb.i32_eq();
            self.push_if(BlockType::Void);
            self.emit_interp_fallback_inline(pc);
            self.fb.else_();
            // cur_insn = OFF_INSN_COUNT + (l_budget_start - l_budget) + (pending_insns + 1) -> l_t64_a
            // (matches the interpreter, which increments `insn_count` before executing the instruction).
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, OFF_INSN_COUNT);
            self.fb.local_get(self.l_budget_start);
            self.fb.local_get(self.l_budget);
            self.fb.i32_sub();
            self.fb.i32_const((self.pending_insns + 1) as i32);
            self.fb.i32_add();
            self.fb.i64_extend_i32_u();
            self.fb.i64_add();
            self.fb.local_set(self.l_t64_a);

            self.fb.local_get(self.l_t32_a);
            self.fb.i32_const(6);
            self.fb.i32_eq();
            self.push_if(BlockType::I64);
            // Wall-clock mode: cnt_base + min(saturating_sub(cur_insn, cnt_start_insn) >> 6, 24000)
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, OFF_CNT_START_INSN);
            self.fb.local_set(self.l_t64_b);
            self.fb.local_get(self.l_t64_a);
            self.fb.local_get(self.l_t64_b);
            self.fb.i64_ge_u();
            self.push_if(BlockType::I64);
            self.fb.local_get(self.l_t64_a);
            self.fb.local_get(self.l_t64_b);
            self.fb.i64_sub();
            self.fb.i64_const(6);
            self.fb.i64_shr_u();
            self.fb.local_tee(self.l_t64_c);
            self.fb.i64_const(24_000);
            self.fb.i64_gt_u();
            self.push_if(BlockType::I64);
            self.fb.i64_const(24_000);
            self.fb.else_();
            self.fb.local_get(self.l_t64_c);
            self.pop_end();
            self.fb.else_();
            self.fb.i64_const(0);
            self.pop_end();
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, OFF_CNT_BASE);
            self.fb.i64_add();
            self.fb.else_();
            // Synthetic mode: cnt_base + (cur_insn >> 1)
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, OFF_CNT_BASE);
            self.fb.local_get(self.l_t64_a);
            self.fb.i64_const(1);
            self.fb.i64_shr_u();
            self.fb.i64_add();
            self.pop_end();
            self.emit_write_gpr(rt);
            self.pop_end();
            return true;
        }
        false
    }

    // =========================================================================
    // Data Processing - Register (op0 = x101)
    // =========================================================================
    fn emit_shift_reg(&mut self, rm: u32, shift_type: u32, amount: u32, sf: bool) {
        self.emit_read_gpr(rm);
        if sf {
            if amount == 0 {
                return;
            }
            self.fb.i64_const((amount & 63) as i64);
            match shift_type {
                0 => self.fb.i64_shl(),
                1 => self.fb.i64_shr_u(),
                2 => self.fb.i64_shr_s(),
                _ => self.fb.i64_rotr(),
            }
        } else {
            self.fb.i32_wrap_i64();
            if amount != 0 {
                self.fb.i32_const((amount & 31) as i32);
                match shift_type {
                    0 => self.fb.i32_shl(),
                    1 => self.fb.i32_shr_u(),
                    2 => self.fb.i32_shr_s(),
                    _ => self.fb.i32_rotr(),
                }
            }
            self.fb.i64_extend_i32_u();
        }
    }

    fn emit_extend_reg(&mut self, rm: u32, option: u32, shift: u32, sf: bool) {
        self.emit_read_gpr(rm);
        match option {
            0 => { self.fb.i64_const(0xFF); self.fb.i64_and(); }       // UXTB
            1 => { self.fb.i64_const(0xFFFF); self.fb.i64_and(); }     // UXTH
            2 => { self.fb.i64_const(0xFFFF_FFFF); self.fb.i64_and(); }// UXTW
            3 => {}                                                    // UXTX
            4 => self.fb.i64_extend8_s(),                              // SXTB
            5 => self.fb.i64_extend16_s(),                             // SXTH
            6 => self.fb.i64_extend32_s(),                             // SXTW
            _ => {}                                                    // SXTX
        }
        if shift != 0 {
            self.fb.i64_const(shift as i64);
            self.fb.i64_shl();
        }
        if !sf {
            self.fb.i64_const(0xFFFF_FFFF);
            self.fb.i64_and();
        }
    }

    fn emit_shift_reg_i32(&mut self, rm: u32, shift_type: u32, amount: u32) {
        self.emit_read_gpr(rm);
        self.fb.i32_wrap_i64();
        if amount != 0 {
            self.fb.i32_const((amount & 31) as i32);
            match shift_type {
                0 => self.fb.i32_shl(),
                1 => self.fb.i32_shr_u(),
                2 => self.fb.i32_shr_s(),
                _ => self.fb.i32_rotr(),
            }
        }
    }

    fn emit_extend_reg_i32(&mut self, rm: u32, option: u32, shift: u32) {
        self.emit_read_gpr(rm);
        self.fb.i32_wrap_i64();
        match option {
            0 => { self.fb.i32_const(0xFF); self.fb.i32_and(); }     // UXTB
            1 => { self.fb.i32_const(0xFFFF); self.fb.i32_and(); }   // UXTH
            4 => self.fb.i32_extend8_s(),                            // SXTB
            5 => self.fb.i32_extend16_s(),                           // SXTH
            _ => {}                                                  // UXTW/UXTX/SXTW/SXTX
        }
        if shift != 0 {
            self.fb.i32_const(shift as i32);
            self.fb.i32_shl();
        }
    }

    fn compile_dp_reg(&mut self, insn: u32, nzcv_live_after: bool) -> bool {
        let op0 = (insn >> 30) & 1;
        let op1 = (insn >> 28) & 1;
        let op2 = (insn >> 21) & 0xF;
        let sf = (insn >> 31) != 0;

        if op1 == 0 {
            if (op2 & 0b1000) == 0 {
                // Logical (shifted register): AND/BIC/ORR/ORN/EOR/EON/ANDS/BICS
                let opc = (insn >> 29) & 3;
                let shift_type = (insn >> 22) & 3;
                let n_inv = ((insn >> 21) & 1) != 0;
                let rm = (insn >> 16) & 0x1F;
                let imm6 = (insn >> 10) & 0x3F;
                let rn = (insn >> 5) & 0x1F;
                let rd = insn & 0x1F;
                if !sf && imm6 >= 32 {
                    return false;
                }
                // Fast alias: MOV Xd/Wd, Xm/Wm (`ORR Rd, XZR, Rm, LSL #0`)
                if opc == 1 && !n_inv && rn == 31 && shift_type == 0 && imm6 == 0 {
                    self.emit_read_gpr(rm);
                    if !sf {
                        self.fb.i32_wrap_i64();
                        self.fb.i64_extend_i32_u();
                    }
                    self.emit_write_gpr(rd);
                    return true;
                }
                if sf {
                    self.emit_read_gpr(rn);
                    self.emit_shift_reg(rm, shift_type, imm6, true);
                    if n_inv {
                        self.fb.i64_const(-1);
                        self.fb.i64_xor();
                    }
                    match opc {
                        0 | 3 => self.fb.i64_and(),
                        1 => self.fb.i64_or(),
                        _ => self.fb.i64_xor(),
                    }
                } else {
                    self.emit_read_gpr(rn);
                    self.fb.i32_wrap_i64();
                    self.emit_shift_reg_i32(rm, shift_type, imm6);
                    if n_inv {
                        self.fb.i32_const(-1);
                        self.fb.i32_xor();
                    }
                    match opc {
                        0 | 3 => self.fb.i32_and(),
                        1 => self.fb.i32_or(),
                        _ => self.fb.i32_xor(),
                    }
                    self.fb.i64_extend_i32_u();
                }
                if opc == 3 {
                    if nzcv_live_after {
                        if rd < 31 {
                            if let Some(rd_loc) = self.gpr_locals[rd as usize] {
                                self.detach_lazy_if_uses(rd_loc);
                                self.fb.local_set(rd_loc);
                                self.lazy_flags = LazyFlags::Logic { is_64: sf, res_local: rd_loc };
                                return true;
                            }
                        }
                        let fl_res = self.l_fl_res.unwrap();
                        self.fb.local_tee(fl_res);
                        self.emit_write_gpr(rd);
                        self.lazy_flags = LazyFlags::Logic { is_64: sf, res_local: fl_res };
                    } else {
                        self.stats.num_dead_nzcv_elims += 1;
                        self.emit_write_gpr(rd);
                    }
                } else {
                    self.emit_write_gpr(rd);
                }
                return true;
            } else if (op2 & 1) == 0 {
                // Add/subtract (shifted register)
                let op = ((insn >> 30) & 1) != 0;
                let s = ((insn >> 29) & 1) != 0;
                let shift_type = (insn >> 22) & 3;
                let rm = (insn >> 16) & 0x1F;
                let imm6 = (insn >> 10) & 0x3F;
                let rn = (insn >> 5) & 0x1F;
                let rd = insn & 0x1F;
                if shift_type == 3 || (!sf && imm6 >= 32) {
                    return false;
                }
                // Ultra-fast CMP Xn, Xm (`SUBS XZR, Xn, Xm, LSL #0`)!
                if s && op && rd == 31 && imm6 == 0 {
                    if nzcv_live_after {
                        let lhs_loc = if rn < 31 && self.gpr_locals[rn as usize].is_some() {
                            self.gpr_locals[rn as usize].unwrap()
                        } else {
                            let tmp = self.l_fl_lhs.unwrap();
                            self.emit_read_gpr(rn);
                            self.fb.local_set(tmp);
                            tmp
                        };
                        let rhs_loc = if rm < 31 && self.gpr_locals[rm as usize].is_some() {
                            self.gpr_locals[rm as usize].unwrap()
                        } else {
                            let tmp = self.l_fl_rhs.unwrap();
                            self.emit_read_gpr(rm);
                            self.fb.local_set(tmp);
                            tmp
                        };
                        self.lazy_flags = LazyFlags::CmpReg { is_64: sf, lhs_local: lhs_loc, rhs_local: rhs_loc };
                    } else {
                        self.stats.num_dead_nzcv_elims += 1;
                    }
                    return true;
                }

                if s && nzcv_live_after {
                    let fl_lhs = self.l_fl_lhs.unwrap();
                    let fl_rhs = self.l_fl_rhs.unwrap();
                    let fl_res = self.l_fl_res.unwrap();
                    if sf {
                        self.emit_read_gpr(rn);
                        self.fb.local_tee(fl_lhs);
                        self.emit_shift_reg(rm, shift_type, imm6, true);
                        self.fb.local_tee(fl_rhs);
                        if op { self.fb.i64_sub(); } else { self.fb.i64_add(); }
                    } else {
                        self.emit_read_gpr(rn);
                        self.fb.local_tee(fl_lhs);
                        self.fb.i32_wrap_i64();
                        self.emit_shift_reg(rm, shift_type, imm6, false);
                        self.fb.local_tee(fl_rhs);
                        self.fb.i32_wrap_i64();
                        if op { self.fb.i32_sub(); } else { self.fb.i32_add(); }
                        self.fb.i64_extend_i32_u();
                    }
                    self.fb.local_tee(fl_res);
                    self.emit_write_gpr(rd);
                    self.lazy_flags = if op { LazyFlags::Sub { is_64: sf } } else { LazyFlags::Add { is_64: sf } };
                } else {
                    if s {
                        self.stats.num_dead_nzcv_elims += 1;
                    }
                    if sf {
                        self.emit_read_gpr(rn);
                        self.emit_shift_reg(rm, shift_type, imm6, true);
                        if op { self.fb.i64_sub(); } else { self.fb.i64_add(); }
                    } else {
                        self.emit_read_gpr(rn);
                        self.fb.i32_wrap_i64();
                        self.emit_shift_reg_i32(rm, shift_type, imm6);
                        if op { self.fb.i32_sub(); } else { self.fb.i32_add(); }
                        self.fb.i64_extend_i32_u();
                    }
                    self.emit_write_gpr(rd);
                }
                return true;
            } else {
                // Add/subtract (extended register)
                let op = ((insn >> 30) & 1) != 0;
                let s = ((insn >> 29) & 1) != 0;
                let opt = (insn >> 22) & 3;
                let rm = (insn >> 16) & 0x1F;
                let option = (insn >> 13) & 7;
                let imm3 = (insn >> 10) & 7;
                let rn = (insn >> 5) & 0x1F;
                let rd = insn & 0x1F;
                if opt != 0 || imm3 > 4 {
                    return false;
                }
                if s && nzcv_live_after {
                    let fl_lhs = self.l_fl_lhs.unwrap();
                    let fl_rhs = self.l_fl_rhs.unwrap();
                    let fl_res = self.l_fl_res.unwrap();
                    if sf {
                        self.emit_read_gpr_sp(rn);
                        self.fb.local_tee(fl_lhs);
                        self.emit_extend_reg(rm, option, imm3, true);
                        self.fb.local_tee(fl_rhs);
                        if op { self.fb.i64_sub(); } else { self.fb.i64_add(); }
                    } else {
                        self.emit_read_gpr_sp(rn);
                        self.fb.local_tee(fl_lhs);
                        self.fb.i32_wrap_i64();
                        self.emit_extend_reg(rm, option, imm3, false);
                        self.fb.local_tee(fl_rhs);
                        self.fb.i32_wrap_i64();
                        if op { self.fb.i32_sub(); } else { self.fb.i32_add(); }
                        self.fb.i64_extend_i32_u();
                    }
                    self.fb.local_tee(fl_res);
                    self.emit_write_gpr(rd);
                    self.lazy_flags = if op { LazyFlags::Sub { is_64: sf } } else { LazyFlags::Add { is_64: sf } };
                } else {
                    if s {
                        self.stats.num_dead_nzcv_elims += 1;
                    }
                    if sf {
                        self.emit_read_gpr_sp(rn);
                        self.emit_extend_reg(rm, option, imm3, true);
                        if op { self.fb.i64_sub(); } else { self.fb.i64_add(); }
                    } else {
                        self.emit_read_gpr_sp(rn);
                        self.fb.i32_wrap_i64();
                        self.emit_extend_reg_i32(rm, option, imm3);
                        if op { self.fb.i32_sub(); } else { self.fb.i32_add(); }
                        self.fb.i64_extend_i32_u();
                    }
                    if s { self.emit_write_gpr(rd); } else { self.emit_write_gpr_sp(rd); }
                }
                return true;
            }
        }

        // op1 == 1
        if (op2 & 0b1000) != 0 {
            // Data processing (3 source): MADD/MSUB/SMADDL/SMSUBL/SMULH/UMADDL/UMSUBL/UMULH
            let op54 = (insn >> 29) & 3;
            let op31 = (insn >> 21) & 7;
            let rm = (insn >> 16) & 0x1F;
            let o0 = (insn >> 15) & 1;
            let ra = (insn >> 10) & 0x1F;
            let rn = (insn >> 5) & 0x1F;
            let rd = insn & 0x1F;
            if op54 != 0 {
                return false;
            }
            match (sf, op31, o0) {
                (false, 0, 0) | (false, 0, 1) => {
                    // MADD / MSUB 32
                    if ra == 31 && o0 == 0 {
                        // MUL Wd, Wn, Wm
                        self.emit_read_gpr(rn);
                        self.fb.i32_wrap_i64();
                        self.emit_read_gpr(rm);
                        self.fb.i32_wrap_i64();
                        self.fb.i32_mul();
                    } else {
                        self.emit_read_gpr(ra);
                        self.fb.i32_wrap_i64();
                        self.emit_read_gpr(rn);
                        self.fb.i32_wrap_i64();
                        self.emit_read_gpr(rm);
                        self.fb.i32_wrap_i64();
                        self.fb.i32_mul();
                        if o0 == 0 { self.fb.i32_add(); } else { self.fb.i32_sub(); }
                    }
                    self.fb.i64_extend_i32_u();
                }
                (true, 0, 0) | (true, 0, 1) => {
                    // MADD / MSUB 64
                    if ra == 31 && o0 == 0 {
                        self.emit_read_gpr(rn);
                        self.emit_read_gpr(rm);
                        self.fb.i64_mul();
                    } else {
                        self.emit_read_gpr(ra);
                        self.emit_read_gpr(rn);
                        self.emit_read_gpr(rm);
                        self.fb.i64_mul();
                        if o0 == 0 { self.fb.i64_add(); } else { self.fb.i64_sub(); }
                    }
                }
                (true, 1, 0) | (true, 1, 1) => {
                    // SMADDL / SMSUBL
                    if ra == 31 && o0 == 0 {
                        self.emit_read_gpr(rn);
                        self.fb.i64_extend32_s();
                        self.emit_read_gpr(rm);
                        self.fb.i64_extend32_s();
                        self.fb.i64_mul();
                    } else {
                        self.emit_read_gpr(ra);
                        self.emit_read_gpr(rn);
                        self.fb.i64_extend32_s();
                        self.emit_read_gpr(rm);
                        self.fb.i64_extend32_s();
                        self.fb.i64_mul();
                        if o0 == 0 { self.fb.i64_add(); } else { self.fb.i64_sub(); }
                    }
                }
                (true, 5, 0) | (true, 5, 1) => {
                    // UMADDL / UMSUBL
                    if ra == 31 && o0 == 0 {
                        self.emit_read_gpr(rn);
                        self.fb.i64_const(0xFFFF_FFFF);
                        self.fb.i64_and();
                        self.emit_read_gpr(rm);
                        self.fb.i64_const(0xFFFF_FFFF);
                        self.fb.i64_and();
                        self.fb.i64_mul();
                    } else {
                        self.emit_read_gpr(ra);
                        self.emit_read_gpr(rn);
                        self.fb.i64_const(0xFFFF_FFFF);
                        self.fb.i64_and();
                        self.emit_read_gpr(rm);
                        self.fb.i64_const(0xFFFF_FFFF);
                        self.fb.i64_and();
                        self.fb.i64_mul();
                        if o0 == 0 { self.fb.i64_add(); } else { self.fb.i64_sub(); }
                    }
                }
                (true, 2, 0) | (true, 6, 0) => {
                    // SMULH (op31=2) / UMULH (op31=6)
                    self.emit_mulh(rn, rm, op31 == 2);
                }
                _ => return false,
            }
            self.emit_write_gpr(rd);
            return true;
        }

        // op1 == 1, op2[3] == 0
        match op2 {
            0b0000 => {
                // ADC / ADCS / SBC / SBCS
                if ((insn >> 10) & 0x3F) != 0 {
                    return false;
                }
                let op = ((insn >> 30) & 1) != 0;
                let s = ((insn >> 29) & 1) != 0;
                let rm = (insn >> 16) & 0x1F;
                let rn = (insn >> 5) & 0x1F;
                let rd = insn & 0x1F;

                // Evaluate carry-in (CS = cond 2) -> l_t32_a (0 or 1)
                self.emit_eval_cond(2);
                self.fb.local_set(self.l_t32_a);

                self.emit_read_gpr(rn);
                self.fb.local_set(self.l_t64_a);
                self.emit_read_gpr(rm);
                if op {
                    self.fb.i64_const(-1);
                    self.fb.i64_xor();
                }
                self.fb.local_set(self.l_t64_b);

                if sf {
                    // t1 = lhs + y; c1 = t1 <u lhs
                    self.fb.local_get(self.l_t64_a);
                    self.fb.local_get(self.l_t64_b);
                    self.fb.i64_add();
                    self.fb.local_set(self.l_t64_c);

                    // res = t1 + cin; c2 = res <u t1
                    self.fb.local_get(self.l_t64_c);
                    self.fb.local_get(self.l_t32_a);
                    self.fb.i64_extend_i32_u();
                    self.fb.i64_add();
                    self.fb.local_set(self.l_t64_d);

                    if s && nzcv_live_after {
                        let l_nzcv = self.l_nzcv.unwrap();
                        // N
                        self.fb.local_get(self.l_t64_d);
                        self.fb.i64_const(32);
                        self.fb.i64_shr_u();
                        self.fb.i32_wrap_i64();
                        self.fb.i32_const(0x8000_0000u32 as i32);
                        self.fb.i32_and();
                        // Z
                        self.fb.local_get(self.l_t64_d);
                        self.fb.i64_eqz();
                        self.fb.i32_const(30);
                        self.fb.i32_shl();
                        self.fb.i32_or();
                        // C = (t1 <u lhs) | (res <u t1)
                        self.fb.local_get(self.l_t64_c);
                        self.fb.local_get(self.l_t64_a);
                        self.fb.i64_lt_u();
                        self.fb.local_get(self.l_t64_d);
                        self.fb.local_get(self.l_t64_c);
                        self.fb.i64_lt_u();
                        self.fb.i32_or();
                        self.fb.i32_const(29);
                        self.fb.i32_shl();
                        self.fb.i32_or();
                        // V = ((!(lhs ^ y)) & (lhs ^ res)) <s 0
                        self.fb.local_get(self.l_t64_a);
                        self.fb.local_get(self.l_t64_b);
                        self.fb.i64_xor();
                        self.fb.i64_const(-1);
                        self.fb.i64_xor();
                        self.fb.local_get(self.l_t64_a);
                        self.fb.local_get(self.l_t64_d);
                        self.fb.i64_xor();
                        self.fb.i64_and();
                        self.fb.i64_const(0);
                        self.fb.i64_lt_s();
                        self.fb.i32_const(28);
                        self.fb.i32_shl();
                        self.fb.i32_or();
                        self.fb.local_set(l_nzcv);
                        self.lazy_flags = LazyFlags::Materialized;
                    }
                    self.fb.local_get(self.l_t64_d);
                    self.emit_write_gpr(rd);
                } else {
                    // 32-bit in 64-bit: exact sum = (lhs & u32) + (y & u32) + cin
                    self.fb.local_get(self.l_t64_a);
                    self.fb.i64_const(0xFFFF_FFFF);
                    self.fb.i64_and();
                    self.fb.local_tee(self.l_t64_a);
                    self.fb.local_get(self.l_t64_b);
                    self.fb.i64_const(0xFFFF_FFFF);
                    self.fb.i64_and();
                    self.fb.local_tee(self.l_t64_b);
                    self.fb.i64_add();
                    self.fb.local_get(self.l_t32_a);
                    self.fb.i64_extend_i32_u();
                    self.fb.i64_add();
                    self.fb.local_tee(self.l_t64_c); // full sum (bit 32 = C!)
                    self.fb.i64_const(0xFFFF_FFFF);
                    self.fb.i64_and();
                    self.fb.local_set(self.l_t64_d); // res32 zero-extended

                    if s && nzcv_live_after {
                        let l_nzcv = self.l_nzcv.unwrap();
                        self.fb.local_get(self.l_t64_d);
                        self.fb.i32_wrap_i64();
                        self.fb.local_tee(self.l_t32_b);
                        self.fb.i32_const(0x8000_0000u32 as i32);
                        self.fb.i32_and();

                        self.fb.local_get(self.l_t32_b);
                        self.fb.i32_eqz();
                        self.fb.i32_const(30);
                        self.fb.i32_shl();
                        self.fb.i32_or();

                        // C = (sum >> 32) & 1
                        self.fb.local_get(self.l_t64_c);
                        self.fb.i64_const(32);
                        self.fb.i64_shr_u();
                        self.fb.i32_wrap_i64();
                        self.fb.i32_const(29);
                        self.fb.i32_shl();
                        self.fb.i32_or();

                        // V
                        self.fb.local_get(self.l_t64_a);
                        self.fb.i32_wrap_i64();
                        self.fb.local_tee(self.l_t32_c);
                        self.fb.local_get(self.l_t64_b);
                        self.fb.i32_wrap_i64();
                        self.fb.i32_xor();
                        self.fb.i32_const(-1);
                        self.fb.i32_xor();
                        self.fb.local_get(self.l_t32_c);
                        self.fb.local_get(self.l_t32_b);
                        self.fb.i32_xor();
                        self.fb.i32_and();
                        self.fb.i32_const(0);
                        self.fb.i32_lt_s();
                        self.fb.i32_const(28);
                        self.fb.i32_shl();
                        self.fb.i32_or();
                        self.fb.local_set(l_nzcv);
                        self.lazy_flags = LazyFlags::Materialized;
                    }
                    self.fb.local_get(self.l_t64_d);
                    self.emit_write_gpr(rd);
                }
                true
            }
            0b0010 => {
                // CCMP / CCMN (register / immediate)
                let op = ((insn >> 30) & 1) != 0;
                let s = ((insn >> 29) & 1) != 0;
                let is_imm = ((insn >> 11) & 1) != 0;
                let o2 = (insn >> 10) & 1;
                let o3 = (insn >> 4) & 1;
                if !s || o2 != 0 || o3 != 0 {
                    return false;
                }
                let cond = (insn >> 12) & 0xF;
                let nzcv_imm = (insn & 0xF) << 28;
                let rn = (insn >> 5) & 0x1F;
                let rm_or_imm = (insn >> 16) & 0x1F;

                if !nzcv_live_after {
                    self.stats.num_dead_nzcv_elims += 1;
                    return true;
                }

                self.emit_eval_cond(cond);
                self.push_if(BlockType::Void);
                let fl_lhs = self.l_fl_lhs.unwrap();
                let fl_rhs = self.l_fl_rhs.unwrap();
                let fl_res = self.l_fl_res.unwrap();
                self.emit_read_gpr(rn);
                self.fb.local_tee(fl_lhs);
                if is_imm {
                    self.fb.i64_const(rm_or_imm as i64);
                } else {
                    self.emit_read_gpr(rm_or_imm);
                }
                self.fb.local_tee(fl_rhs);
                if op { self.fb.i64_sub(); } else { self.fb.i64_add(); }
                self.fb.local_set(fl_res);
                if op {
                    self.emit_materialize_sub_nzcv(sf, fl_lhs, fl_rhs, fl_res);
                } else {
                    self.emit_materialize_add_nzcv(sf, fl_lhs, fl_rhs, fl_res);
                }
                self.fb.else_();
                self.fb.i32_const(nzcv_imm as i32);
                self.fb.local_set(self.l_nzcv.unwrap());
                self.pop_end();
                self.lazy_flags = LazyFlags::Materialized;
                true
            }
            0b0100 => {
                // Conditional select: CSEL / CSINC / CSINV / CSNEG
                let op = ((insn >> 30) & 1) != 0;
                let s = ((insn >> 29) & 1) != 0;
                let op2_sel = (insn >> 10) & 3;
                if s || (op2_sel & 2) != 0 {
                    return false;
                }
                let rm = (insn >> 16) & 0x1F;
                let cond = (insn >> 12) & 0xF;
                let rn = (insn >> 5) & 0x1F;
                let rd = insn & 0x1F;
                let inc = (op2_sel & 1) != 0;

                // Fast alias: `CSET Rd, inv(cond)` = `CSINC Rd, XZR, XZR, cond` -> `eval_cond(cond ^ 1)`!
                if rn == 31 && rm == 31 && !op && inc {
                    if cond < 14 {
                        self.emit_eval_cond(cond ^ 1);
                        self.fb.i64_extend_i32_u();
                    } else {
                        self.fb.i64_const(0);
                    }
                    self.emit_write_gpr(rd);
                    return true;
                }

                // Evaluate true value (rn), false value (op/inc on rm), and fused cond -> Wasm `select`!
                if rn == 31 {
                    self.fb.i64_const(0);
                } else {
                    self.emit_read_gpr(rn);
                    if !sf {
                        self.fb.i32_wrap_i64();
                        self.fb.i64_extend_i32_u();
                    }
                }
                if rm == 31 {
                    let mut val = 0u64;
                    if op {
                        val = !val;
                    }
                    if inc {
                        val = val.wrapping_add(1);
                    }
                    if !sf {
                        val &= 0xFFFF_FFFF;
                    }
                    self.fb.i64_const(val as i64);
                } else {
                    self.emit_read_gpr(rm);
                    if op {
                        self.fb.i64_const(-1);
                        self.fb.i64_xor();
                    }
                    if inc {
                        self.fb.i64_const(1);
                        self.fb.i64_add();
                    }
                    if !sf {
                        self.fb.i32_wrap_i64();
                        self.fb.i64_extend_i32_u();
                    }
                }
                self.emit_eval_cond(cond);
                self.fb.select();
                self.emit_write_gpr(rd);
                true
            }
            0b0110 => {
                let s = ((insn >> 29) & 1) != 0;
                if s {
                    return false;
                }
                let rn = (insn >> 5) & 0x1F;
                let rd = insn & 0x1F;
                if op0 == 0 {
                    // 2-source: UDIV / SDIV / LSLV / LSRV / ASRV / RORV
                    let rm = (insn >> 16) & 0x1F;
                    let opcode = (insn >> 10) & 0x3F;
                    match opcode {
                        0b000010 => {
                            // UDIV (0 if rhs == 0)
                            self.emit_read_gpr(rm);
                            if sf {
                                self.fb.local_tee(self.l_t64_b);
                                self.fb.i64_eqz();
                                self.push_if(BlockType::I64);
                                self.fb.i64_const(0);
                                self.fb.else_();
                                self.emit_read_gpr(rn);
                                self.fb.local_get(self.l_t64_b);
                                self.fb.i64_div_u();
                                self.pop_end();
                            } else {
                                self.fb.i32_wrap_i64();
                                self.fb.local_tee(self.l_t32_b);
                                self.fb.i32_eqz();
                                self.push_if(BlockType::I64);
                                self.fb.i64_const(0);
                                self.fb.else_();
                                self.emit_read_gpr(rn);
                                self.fb.i32_wrap_i64();
                                self.fb.local_get(self.l_t32_b);
                                self.fb.i32_div_u();
                                self.fb.i64_extend_i32_u();
                                self.pop_end();
                            }
                            self.emit_write_gpr(rd);
                            true
                        }
                        0b000011 => {
                            // SDIV (0 if rhs == 0; MIN if lhs == MIN && rhs == -1)
                            self.emit_read_gpr(rn);
                            self.fb.local_set(self.l_t64_a);
                            self.emit_read_gpr(rm);
                            if sf {
                                self.fb.local_tee(self.l_t64_b);
                                self.fb.i64_eqz();
                                self.push_if(BlockType::I64);
                                self.fb.i64_const(0);
                                self.fb.else_();
                                self.fb.local_get(self.l_t64_a);
                                self.fb.i64_const(i64::MIN);
                                self.fb.i64_eq();
                                self.fb.local_get(self.l_t64_b);
                                self.fb.i64_const(-1);
                                self.fb.i64_eq();
                                self.fb.i32_and();
                                self.push_if(BlockType::I64);
                                self.fb.i64_const(i64::MIN);
                                self.fb.else_();
                                self.fb.local_get(self.l_t64_a);
                                self.fb.local_get(self.l_t64_b);
                                self.fb.i64_div_s();
                                self.pop_end();
                                self.pop_end();
                            } else {
                                self.fb.i32_wrap_i64();
                                self.fb.local_tee(self.l_t32_b);
                                self.fb.i32_eqz();
                                self.push_if(BlockType::I64);
                                self.fb.i64_const(0);
                                self.fb.else_();
                                self.fb.local_get(self.l_t64_a);
                                self.fb.i32_wrap_i64();
                                self.fb.local_tee(self.l_t32_a);
                                self.fb.i32_const(i32::MIN);
                                self.fb.i32_eq();
                                self.fb.local_get(self.l_t32_b);
                                self.fb.i32_const(-1);
                                self.fb.i32_eq();
                                self.fb.i32_and();
                                self.push_if(BlockType::I64);
                                self.fb.i64_const((i32::MIN as u32) as i64);
                                self.fb.else_();
                                self.fb.local_get(self.l_t32_a);
                                self.fb.local_get(self.l_t32_b);
                                self.fb.i32_div_s();
                                self.fb.i64_extend_i32_u();
                                self.pop_end();
                                self.pop_end();
                            }
                            self.emit_write_gpr(rd);
                            true
                        }
                        0b001000..=0b001011 => {
                            // LSLV / LSRV / ASRV / RORV
                            self.emit_read_gpr(rn);
                            if sf {
                                self.emit_read_gpr(rm);
                                match opcode & 3 {
                                    0 => self.fb.i64_shl(),
                                    1 => self.fb.i64_shr_u(),
                                    2 => self.fb.i64_shr_s(),
                                    _ => self.fb.i64_rotr(),
                                }
                            } else {
                                self.fb.i32_wrap_i64();
                                self.emit_read_gpr(rm);
                                self.fb.i32_wrap_i64();
                                match opcode & 3 {
                                    0 => self.fb.i32_shl(),
                                    1 => self.fb.i32_shr_u(),
                                    2 => self.fb.i32_shr_s(),
                                    _ => self.fb.i32_rotr(),
                                }
                                self.fb.i64_extend_i32_u();
                            }
                            self.emit_write_gpr(rd);
                            true
                        }
                        0b010000..=0b010111 => {
                            // CRC32{B,H,W,X} & CRC32C{B,H,W,X}
                            let is_x = (opcode & 3) == 3;
                            if sf != is_x {
                                return false;
                            }
                            let Some(fn_crc) = self.fn_crc32 else {
                                return false;
                            };
                            let nbits: i32 = 8 << (opcode & 3);
                            let poly: i32 = if (opcode & 4) != 0 {
                                0x82F6_3B78u32 as i32
                            } else {
                                0xEDB8_8320u32 as i32
                            };
                            self.emit_read_gpr(rn);
                            self.fb.i32_wrap_i64();
                            self.emit_read_gpr(rm);
                            self.fb.i32_const(nbits);
                            self.fb.i32_const(poly);
                            self.fb.call(fn_crc);
                            self.fb.i64_extend_i32_u();
                            self.emit_write_gpr(rd);
                            true
                        }
                        _ => false,
                    }
                } else {
                    // 1-source: RBIT / REV16 / REV32 / REV / CLZ / CLS / PAC* pass-through
                    let opcode2 = (insn >> 16) & 0x1F;
                    let opcode = (insn >> 10) & 0x3F;
                    if opcode2 == 1 && sf && opcode <= 0b010001 {
                        // PAC*/AUT*/XPAC* pass-through (matches arm64-core!)
                        return true;
                    }
                    if opcode2 != 0 {
                        return false;
                    }
                    match opcode {
                        0b000000 => {
                            // RBIT
                            self.emit_rbit(rn, sf);
                            self.emit_write_gpr(rd);
                            true
                        }
                        0b000001 => {
                            // REV16
                            self.emit_rev16(rn, sf);
                            self.emit_write_gpr(rd);
                            true
                        }
                        0b000010 => {
                            // REV (32-bit) or REV32 (64-bit)
                            self.emit_rev32(rn, sf);
                            self.emit_write_gpr(rd);
                            true
                        }
                        0b000011 if sf => {
                            // REV (64-bit)
                            self.emit_rev64(rn);
                            self.emit_write_gpr(rd);
                            true
                        }
                        0b000100 => {
                            // CLZ
                            self.emit_read_gpr(rn);
                            if sf {
                                self.fb.i64_clz();
                            } else {
                                self.fb.i32_wrap_i64();
                                self.fb.i32_clz();
                                self.fb.i64_extend_i32_u();
                            }
                            self.emit_write_gpr(rd);
                            true
                        }
                        0b000101 => {
                            // CLS: clz(x ^ (x >>s (w - 1))) - 1
                            self.emit_read_gpr(rn);
                            if sf {
                                self.fb.local_tee(self.l_t64_a);
                                self.fb.local_get(self.l_t64_a);
                                self.fb.i64_const(63);
                                self.fb.i64_shr_s();
                                self.fb.i64_xor();
                                self.fb.i64_clz();
                                self.fb.i64_const(1);
                                self.fb.i64_sub();
                            } else {
                                self.fb.i32_wrap_i64();
                                self.fb.local_tee(self.l_t32_a);
                                self.fb.local_get(self.l_t32_a);
                                self.fb.i32_const(31);
                                self.fb.i32_shr_s();
                                self.fb.i32_xor();
                                self.fb.i32_clz();
                                self.fb.i32_const(1);
                                self.fb.i32_sub();
                                self.fb.i64_extend_i32_u();
                            }
                            self.emit_write_gpr(rd);
                            true
                        }
                        _ => false,
                    }
                }
            }
            _ => false,
        }
    }

    /// Exact 64x64 -> high 64 bits (`UMULH` / `SMULH`).
    fn emit_mulh(&mut self, rn: u32, rm: u32, signed: bool) {
        if self.opts.enable_wide_arithmetic {
            self.emit_read_gpr(rn);
            self.emit_read_gpr(rm);
            if signed {
                self.fb.i64_mul_wide_s();
            } else {
                self.fb.i64_mul_wide_u();
            }
            // Stack returns `(lo, hi)` with `hi` on top.
            self.fb.local_set(self.l_t64_a);
            self.fb.drop();
            self.fb.local_get(self.l_t64_a);
            return;
        }

        self.emit_read_gpr(rn);
        self.fb.local_set(self.l_t64_a); // a
        self.emit_read_gpr(rm);
        self.fb.local_set(self.l_t64_b); // b

        // p0 = a_lo * b_lo -> l_t64_c
        self.fb.local_get(self.l_t64_a);
        self.fb.i64_const(0xFFFF_FFFF);
        self.fb.i64_and();
        self.fb.local_get(self.l_t64_b);
        self.fb.i64_const(0xFFFF_FFFF);
        self.fb.i64_and();
        self.fb.i64_mul();
        self.fb.i64_const(32);
        self.fb.i64_shr_u(); // p0 >> 32
        self.fb.local_set(self.l_t64_c);

        // p1 = a_lo * b_hi -> l_t64_d
        self.fb.local_get(self.l_t64_a);
        self.fb.i64_const(0xFFFF_FFFF);
        self.fb.i64_and();
        self.fb.local_get(self.l_t64_b);
        self.fb.i64_const(32);
        self.fb.i64_shr_u();
        self.fb.i64_mul();
        self.fb.local_set(self.l_t64_d);

        // mid = (p0 >> 32) + (p1 & 0xFFFF_FFFF) -> l_t64_c
        self.fb.local_get(self.l_t64_c);
        self.fb.local_get(self.l_t64_d);
        self.fb.i64_const(0xFFFF_FFFF);
        self.fb.i64_and();
        self.fb.i64_add();
        self.fb.local_set(self.l_t64_c);

        // hi_acc = (p1 >> 32) + a_hi * b_hi -> on stack
        self.fb.local_get(self.l_t64_d);
        self.fb.i64_const(32);
        self.fb.i64_shr_u();

        self.fb.local_get(self.l_t64_a);
        self.fb.i64_const(32);
        self.fb.i64_shr_u();
        self.fb.local_get(self.l_t64_b);
        self.fb.i64_const(32);
        self.fb.i64_shr_u();
        self.fb.i64_mul();
        self.fb.i64_add();

        // p2 = a_hi * b_lo -> l_t64_d
        self.fb.local_get(self.l_t64_a);
        self.fb.i64_const(32);
        self.fb.i64_shr_u();
        self.fb.local_get(self.l_t64_b);
        self.fb.i64_const(0xFFFF_FFFF);
        self.fb.i64_and();
        self.fb.i64_mul();
        self.fb.local_tee(self.l_t64_d);
        self.fb.i64_const(32);
        self.fb.i64_shr_u();
        self.fb.i64_add(); // + (p2 >> 32)

        // + ((mid + (p2 & 0xFFFF_FFFF)) >> 32)
        self.fb.local_get(self.l_t64_c);
        self.fb.local_get(self.l_t64_d);
        self.fb.i64_const(0xFFFF_FFFF);
        self.fb.i64_and();
        self.fb.i64_add();
        self.fb.i64_const(32);
        self.fb.i64_shr_u();
        self.fb.i64_add();

        if signed {
            // smulh = umulh - ((a >>s 63) & b) - ((b >>s 63) & a)
            self.fb.local_get(self.l_t64_a);
            self.fb.i64_const(63);
            self.fb.i64_shr_s();
            self.fb.local_get(self.l_t64_b);
            self.fb.i64_and();
            self.fb.i64_sub();

            self.fb.local_get(self.l_t64_b);
            self.fb.i64_const(63);
            self.fb.i64_shr_s();
            self.fb.local_get(self.l_t64_a);
            self.fb.i64_and();
            self.fb.i64_sub();
        }
    }

    fn emit_rev16(&mut self, rn: u32, sf: bool) {
        self.emit_read_gpr(rn);
        if sf {
            self.fb.local_tee(self.l_t64_a);
            self.fb.i64_const(0x00FF_00FF_00FF_00FFu64 as i64);
            self.fb.i64_and();
            self.fb.i64_const(8);
            self.fb.i64_shl();
            self.fb.local_get(self.l_t64_a);
            self.fb.i64_const(8);
            self.fb.i64_shr_u();
            self.fb.i64_const(0x00FF_00FF_00FF_00FFu64 as i64);
            self.fb.i64_and();
            self.fb.i64_or();
        } else {
            self.fb.i32_wrap_i64();
            self.fb.local_tee(self.l_t32_a);
            self.fb.i32_const(0x00FF_00FF);
            self.fb.i32_and();
            self.fb.i32_const(8);
            self.fb.i32_shl();
            self.fb.local_get(self.l_t32_a);
            self.fb.i32_const(8);
            self.fb.i32_shr_u();
            self.fb.i32_const(0x00FF_00FF);
            self.fb.i32_and();
            self.fb.i32_or();
            self.fb.i64_extend_i32_u();
        }
    }

    fn emit_rev32(&mut self, rn: u32, sf: bool) {
        self.emit_rev16(rn, sf);
        if sf {
            self.fb.local_tee(self.l_t64_a);
            self.fb.i64_const(0x0000_FFFF_0000_FFFFu64 as i64);
            self.fb.i64_and();
            self.fb.i64_const(16);
            self.fb.i64_shl();
            self.fb.local_get(self.l_t64_a);
            self.fb.i64_const(16);
            self.fb.i64_shr_u();
            self.fb.i64_const(0x0000_FFFF_0000_FFFFu64 as i64);
            self.fb.i64_and();
            self.fb.i64_or();
        } else {
            self.fb.i32_wrap_i64();
            self.fb.i32_const(16);
            self.fb.i32_rotr();
            self.fb.i64_extend_i32_u();
        }
    }

    fn emit_rev64(&mut self, rn: u32) {
        self.emit_rev32(rn, true);
        self.fb.i64_const(32);
        self.fb.i64_rotr();
    }

    fn emit_rbit(&mut self, rn: u32, sf: bool) {
        // First reverse bytes (REV64 or REV32), then swap nibbles, pairs, bits!
        if sf {
            self.emit_rev64(rn);
            for &(mask, sh) in &[
                (0x0F0F_0F0F_0F0F_0F0Fu64, 4i64),
                (0x3333_3333_3333_3333u64, 2i64),
                (0x5555_5555_5555_5555u64, 1i64),
            ] {
                self.fb.local_tee(self.l_t64_a);
                self.fb.i64_const(mask as i64);
                self.fb.i64_and();
                self.fb.i64_const(sh);
                self.fb.i64_shl();
                self.fb.local_get(self.l_t64_a);
                self.fb.i64_const(sh);
                self.fb.i64_shr_u();
                self.fb.i64_const(mask as i64);
                self.fb.i64_and();
                self.fb.i64_or();
            }
        } else {
            self.emit_rev32(rn, false);
            self.fb.i32_wrap_i64();
            for &(mask, sh) in &[(0x0F0F_0F0Fu32, 4i32), (0x3333_3333u32, 2i32), (0x5555_5555u32, 1i32)] {
                self.fb.local_tee(self.l_t32_a);
                self.fb.i32_const(mask as i32);
                self.fb.i32_and();
                self.fb.i32_const(sh);
                self.fb.i32_shl();
                self.fb.local_get(self.l_t32_a);
                self.fb.i32_const(sh);
                self.fb.i32_shr_u();
                self.fb.i32_const(mask as i32);
                self.fb.i32_and();
                self.fb.i32_or();
            }
            self.fb.i64_extend_i32_u();
        }
    }

    // =========================================================================
    // Inline Fast-TLB + Dedicated SP/X29/MRU Base-Page Cache
    // =========================================================================
    fn base_cache_for(&self, slot: BaseCacheSlot, is_write: bool) -> Option<BaseCacheLocals> {
        match (slot, is_write) {
            (BaseCacheSlot::Sp, false) => self.cache_sp_r,
            (BaseCacheSlot::Sp, true) => self.cache_sp_w,
            (BaseCacheSlot::Fp, false) => self.cache_fp_r,
            (BaseCacheSlot::Fp, true) => self.cache_fp_w,
            (BaseCacheSlot::Mru, false) => self.cache_mru_r,
            (BaseCacheSlot::Mru, true) => self.cache_mru_w,
        }
    }

    #[inline]
    pub(crate) fn base_slot_for_reg(rn: u32) -> BaseCacheSlot {
        match rn {
            31 => BaseCacheSlot::Sp,
            29 => BaseCacheSlot::Fp,
            _ => BaseCacheSlot::Mru,
        }
    }

    /// Translate guest VA in `l_va` for an access of `access_bytes` bytes (`1, 2, 4, 8, 16, 32, 64`).
    /// Leaves `i32` (`1` = fastpath hit with `l_host_addr` populated, `0` = slowpath needed) on stack!
    pub(crate) fn emit_fast_tlb_lookup(&mut self, slot: BaseCacheSlot, is_write: bool, access_bytes: u32) {
        self.emit_fast_tlb_lookup_inner(slot, is_write, access_bytes, true);
    }

    fn emit_fast_tlb_lookup_inner(
        &mut self,
        slot: BaseCacheSlot,
        is_write: bool,
        access_bytes: u32,
        check_excl: bool,
    ) {
        self.block_mem_anchor = None;
        let l_va = self.l_va.unwrap();
        let l_va_page = self.l_va_page.unwrap();
        let l_page_off = self.l_page_off.unwrap();
        let l_host_addr = self.l_host_addr.unwrap();
        let l_tlb_entry = self.l_tlb_entry.unwrap();
        let l_page_shift = self.l_page_shift.unwrap();
        let l_page_mask = self.l_page_mask.unwrap();
        let l_tlb_ptr = self.l_tlb_ptr.unwrap();
        let l_tlb_mask = self.l_tlb_mask.unwrap();

        // va_page = va >> page_shift
        self.fb.local_get(l_va);
        self.fb.local_get(l_page_shift);
        self.fb.i64_shr_u();
        self.fb.local_set(l_va_page);

        // page_off = (va as i32) & page_mask
        self.fb.local_get(l_va);
        self.fb.i32_wrap_i64();
        self.fb.local_get(l_page_mask);
        self.fb.i32_and();
        self.fb.local_set(l_page_off);

        let cache = self.base_cache_for(slot, is_write);
        let need_cross_check = access_bytes > 1 && access_bytes != 64; // 64B DC ZVA is already 64B aligned

        self.push_block(LabelKind::Temp, BlockType::I32);

        // If write and excl_valid != 0 -> bail to slow path (0)!
        if is_write && check_excl {
            self.fb.local_get(self.l_excl_valid.unwrap());
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
            self.fb.i32_const(0);
            self.fb.br(1);
            self.pop_end();
        }

        // Page-crossing guard: if page_off > (page_mask - (access_bytes - 1)) -> bail to slow path (0)!
        if need_cross_check {
            self.fb.local_get(l_page_off);
            self.fb.local_get(l_page_mask);
            self.fb.i32_const((access_bytes - 1) as i32);
            self.fb.i32_sub();
            self.fb.i32_gt_u();
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
            self.fb.i32_const(0);
            self.fb.br(1);
            self.pop_end();
        }

        // 1. Check dedicated SP/FP/MRU same-page host pointer cache (1 register compare!)
        // Leave unhinted so MRU misses into the inline Fast-TLB probe remain hot on pointer-chasing workloads.
        if let Some(c) = cache {
            self.fb.local_get(l_va_page);
            self.fb.local_get(c.page);
            self.fb.i64_eq();
            self.push_if(BlockType::Void);
            self.fb.local_get(c.host);
            self.fb.local_get(l_page_off);
            self.fb.i32_add();
            self.fb.local_set(l_host_addr);
            self.fb.i32_const(1);
            self.fb.br(1);
            self.pop_end();
        }

        // 2. Inline 16-byte Fast-TLB probe!
        // entry_ptr = tlb_ptr + (((va_page as i32) & tlb_mask) << 4)
        self.fb.local_get(l_tlb_ptr);
        self.fb.local_get(l_va_page);
        self.fb.i32_wrap_i64();
        self.fb.local_get(l_tlb_mask);
        self.fb.i32_and();
        self.fb.i32_const(4);
        self.fb.i32_shl();
        self.fb.i32_add();
        self.fb.local_set(l_tlb_entry);

        // Check `entry.va_page == va_page && (entry.meta & mask) == expected`
        self.fb.local_get(l_tlb_entry);
        self.fb.i64_load(3, TLB_OFF_VA_PAGE);
        self.fb.local_get(l_va_page);
        self.fb.i64_eq();

        self.fb.local_get(l_tlb_entry);
        self.fb.i32_load(2, TLB_OFF_META);
        self.fb.local_get(if is_write {
            self.l_write_mask.unwrap()
        } else {
            self.l_read_mask.unwrap()
        });
        self.fb.i32_and();
        self.fb.local_get(if is_write {
            self.l_write_exp.unwrap()
        } else {
            self.l_read_exp.unwrap()
        });
        self.fb.i32_eq();
        self.fb.i32_and();

        self.push_if_hinted(BlockType::I32, BRANCH_HINT_LIKELY);
        // Fast-TLB HIT! Load host_ram_ptr, populate base cache, compute host_addr = host_ram_ptr + page_off!
        self.fb.local_get(l_tlb_entry);
        self.fb.i32_load(2, TLB_OFF_HOST_RAM_PTR);
        if let Some(c) = cache {
            self.fb.local_tee(c.host);
            self.fb.local_get(l_va_page);
            self.fb.local_set(c.page);
        }
        self.fb.local_get(l_page_off);
        self.fb.i32_add();
        self.fb.local_set(l_host_addr);
        self.fb.i32_const(1);
        self.fb.else_();
        if self.opts.enable_tlb_refill {
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(l_va);
            self.fb.i32_const(if is_write { 1 } else { 0 });
            self.fb.call(FN_TLB_REFILL);
            self.fb.local_tee(l_host_addr);
            self.push_if_hinted(BlockType::I32, BRANCH_HINT_LIKELY);
            if let Some(c) = cache {
                self.fb.local_get(l_host_addr);
                self.fb.local_set(c.host);
                self.fb.local_get(l_va_page);
                self.fb.local_set(c.page);
            }
            self.fb.local_get(l_host_addr);
            self.fb.local_get(l_page_off);
            self.fb.i32_add();
            self.fb.local_set(l_host_addr);
            self.fb.i32_const(1);
            self.fb.else_();
            self.fb.i32_const(0);
            self.pop_end();
        } else {
            self.fb.i32_const(0);
        }
        self.pop_end();

        self.pop_end();
    }

    /// Fast-path inline SMP WFE wakeup after a release store or atomic RMW:
    /// checks `wfe_waiters_ptr != 0 && *wfe_waiters_ptr != 0` (~0.7 ns when idle) and only then
    /// bumps `sev_epoch` and executes `memory.atomic.notify` directly in Wasm.
    pub(crate) fn emit_smp_wake_wfe_waiters(&mut self) {
        if !self.opts.smp {
            return;
        }
        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_WFE_WAITERS_PTR);
        self.fb.local_tee(self.l_t32_a);
        self.push_if(BlockType::Void);
        self.fb.local_get(self.l_t32_a);
        self.fb.i32_atomic_load(0);
        self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_SEV_EPOCH_PTR);
        self.fb.local_tee(self.l_t32_b);
        self.push_if(BlockType::Void);
        self.fb.local_get(self.l_t32_b);
        self.fb.i32_const(1);
        self.fb.i32_atomic_rmw_add(0);
        self.fb.drop();
        self.fb.local_get(self.l_t32_b);
        self.fb.i32_const(-1);
        self.fb.memory_atomic_notify(0);
        self.fb.drop();
        self.pop_end();
        self.pop_end();
        self.pop_end();
    }

    /// Flush state for a cold slow-load/store helper call at `pc`.
    /// Commits `pending_insns + 1` (this faulting/slow instruction counts as executed) and keeps `lazy_flags` intact
    /// for the fast path!
    pub(crate) fn emit_prepare_slow_mem_call(&mut self, pc: u64) {
        let extra = self.pending_insns + 1;
        // Write insn_count + l_executed + extra, insn_budget - extra WITHOUT mutating l_executed/l_budget on fast path!
        // Instead, on slow path we DO update l_executed & l_budget if we return 0? Wait: on fast path, `pending_insns`
        // will be committed at the end of the block! So on the slow path we MUST leave `l_executed` and `l_budget`
        // consistent with the fast path!
        // Look how clean that is:
        //   Before helper: store `insn_count + l_executed + extra` and `l_budget - extra` to JitCpuState (keep l_executed, l_budget unchanged!).
        //   Wait: if the helper aborts (returns != 0), JitCpuState already has the EXACT insn_count & insn_budget!
        //   If the helper succeeds (returns == 0), we continue in the block where `pending_insns` will STILL be added at block end,
        //   so we MUST NOT double-add! Just restore `JitCpuState.insn_count` back (by not clearing `l_executed`, and letting the next flush add `l_executed` ONLY once)!
        //   WAIT: if `jit_slow_load` does NOT modify `JitCpuState.insn_count`, then storing `old_count + l_executed + extra` before calling
        //   and subtracting `l_executed + extra` back on return 0 is messy - MUCH SIMPLER:
        //   Just commit `pending_insns` BEFORE the `if fastpath {} else { slowpath }` split? No, committing `pending_insns` once at block end is faster!
        //   Instead: inside the cold slowpath:
        //     1. Save `old_insn_count = mem[OFF_INSN_COUNT]` -> `l_t64_d`
        //     2. Store `old_insn_count + l_executed + extra` -> `mem[OFF_INSN_COUNT]`
        //     3. Store `l_budget - extra` -> `mem[OFF_INSN_BUDGET]`
        //     4. Flush GPRs, Vregs, NZCV (with `keep_lazy = true`), PC = pc!
        //     5. Call slow helper!
        //     6. If error/abort -> return `exit_reason` (JitCpuState has EXACT count & budget!)
        //     7. If ok (0) -> restore `mem[OFF_INSN_COUNT] = l_t64_d` (so normal end-of-block commit adds `l_executed + pending_insns` cleanly with ZERO double-counting!!),
        //        reload TLB state + invalidate base caches!
        let saved_lazy = self.lazy_flags;
        self.emit_materialize_lazy_flags();
        self.lazy_flags = saved_lazy;

        for r in 0..32u32 {
            if (self.cfg.written_gprs & (1u32 << r)) != 0 {
                if let Some(loc) = self.gpr_locals[r as usize] {
                    self.fb.local_get(self.l_cpu);
                    self.fb.local_get(loc);
                    self.fb.i64_store(3, if r == 31 { OFF_SP_ACTIVE } else { off_x(r) });
                }
            }
        }
        if self.opts.enable_simd {
            for r in 0..32u32 {
                if (self.cfg.written_vregs & (1u32 << r)) != 0 {
                    if let Some(loc) = self.vreg_locals[r as usize] {
                        self.fb.local_get(self.l_cpu);
                        self.fb.local_get(loc);
                        self.fb.v128_store(4, off_v(r));
                    }
                }
            }
        }
        if let Some(l_nzcv) = self.l_nzcv {
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_PSTATE);
            self.fb.i32_const(0x0FFF_FFFF);
            self.fb.i32_and();
            self.fb.local_get(l_nzcv);
            self.fb.i32_or();
            self.fb.i32_store(2, OFF_PSTATE);
        }
        // Save original insn_count -> l_t64_d, write accurate insn_count + budget + pc for potential abort!
        self.fb.local_get(self.l_cpu);
        self.fb.i64_load(3, OFF_INSN_COUNT);
        self.fb.local_set(self.l_t64_d);

        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_t64_d);
        self.fb.local_get(self.l_budget_start);
        self.fb.local_get(self.l_budget);
        self.fb.i32_sub();
        self.fb.i32_const(extra as i32);
        self.fb.i32_add();
        self.fb.i64_extend_i32_u();
        self.fb.i64_add();
        self.fb.i64_store(3, OFF_INSN_COUNT);

        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_budget);
        self.fb.i32_const(extra as i32);
        self.fb.i32_sub();
        self.fb.i32_store(2, OFF_INSN_BUDGET);

        self.fb.local_get(self.l_cpu);
        self.emit_va(pc);
        self.fb.i64_store(3, OFF_PC);
    }

    /// Lightweight pre-call sync for pure memory helpers (`jit_slow_load*`, `jit_slow_store*`, `jit_dc_zva`).
    /// Those helpers ONLY read `OFF_PC`, `OFF_PSTATE` (NZCV), `OFF_SP_ACTIVE`, and `OFF_EXCL_VALID`,
    /// never `x[0..30]` or other `v[0..31]`. On an actual fault, we branch to the single shared
    /// `$FaultExit` block at the end of `run()` which flushes `x[0..30]`, `v[0..31]`, and `insn_count` ONCE!
    pub(crate) fn emit_prepare_slow_mem_call_light(&mut self, pc: u64) {
        if self.l_nzcv.is_some() {
            let saved_lazy = self.lazy_flags;
            self.emit_materialize_lazy_flags();
            self.lazy_flags = saved_lazy;
            let l_nzcv = self.l_nzcv.unwrap();
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_PSTATE);
            self.fb.i32_const(0x0FFF_FFFF);
            self.fb.i32_and();
            self.fb.local_get(l_nzcv);
            self.fb.i32_or();
            self.fb.i32_store(2, OFF_PSTATE);
        }
        if (self.cfg.written_gprs & (1u32 << 31)) != 0 {
            if let Some(sp_loc) = self.gpr_locals[31] {
                self.fb.local_get(self.l_cpu);
                self.fb.local_get(sp_loc);
                self.fb.i64_store(3, OFF_SP_ACTIVE);
            }
        }
        self.fb.local_get(self.l_cpu);
        self.emit_va(pc);
        self.fb.i64_store(3, OFF_PC);
    }

    /// Jump to the single shared `$FaultExit` block with `extra = pending_insns + 1`.
    fn emit_br_fault_exit(&mut self) {
        let extra = self.pending_insns + 1;
        self.fb.i32_const(extra as i32);
        self.fb.local_set(self.l_t32_c);
        let depth = self.depth_of(LabelKind::FaultExit).unwrap();
        self.fb.br(depth);
    }

    /// Lightweight post-call refresh after a successful `jit_slow_load*`/`jit_slow_store*`/`jit_dc_zva`.
    /// Avoids emitting 150B of full `emit_load_tlb_state` at every memory instruction!
    pub(crate) fn emit_finish_slow_mem_ok_light(&mut self) {
        // Reload `excl_valid` (1 load) and invalidate base caches.
        if let Some(l_excl_valid) = self.l_excl_valid {
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_EXCL_VALID);
            self.fb.local_set(l_excl_valid);
        }
        self.emit_invalidate_base_caches();

        // Refresh `l_read_exp`/`l_write_exp` ONLY if `tlb_gen_shifted` wrapped (1 in 16M flushes!).
        let Some(ref_exp) = self.l_read_exp.or(self.l_write_exp) else {
            return;
        };
        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_TLB_GEN_SHIFTED);
        self.fb.local_tee(self.l_t32_a);
        self.fb.local_get(ref_exp);
        self.fb.i32_const(TLB_META_GEN_MASK as i32);
        self.fb.i32_and();
        self.fb.i32_ne();
        self.push_if(BlockType::Void);
        if let Some(l_read_exp) = self.l_read_exp {
            self.fb.local_get(self.l_t32_a);
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_EL_PERM_READ);
            self.fb.i32_or();
            self.fb.local_set(l_read_exp);
        }
        if let Some(l_write_exp) = self.l_write_exp {
            self.fb.local_get(self.l_t32_a);
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_EL_PERM_WRITE);
            self.fb.i32_or();
            self.fb.local_set(l_write_exp);
        }
        self.pop_end();
    }

    /// Direct slow scalar load (skips FastTLB probe, used by `emit_load_scalar_u` and `LDP` slow path).
    fn emit_slow_load_scalar_u_direct(&mut self, size: u32, pc: u64) {
        let l_va = self.l_va.unwrap();
        self.emit_prepare_slow_mem_call_light(pc);
        self.fb.local_get(self.l_cpu);
        self.fb.i32_const(0);
        self.fb.i32_store(2, OFF_EXIT_REASON);

        self.fb.local_get(self.l_cpu);
        self.fb.local_get(l_va);
        self.fb.i32_const(size as i32);
        self.fb.call(FN_SLOW_LOAD);
        self.fb.local_set(self.l_t64_c);

        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_EXIT_REASON);
        self.push_if(BlockType::Void);
        self.emit_br_fault_exit();
        self.pop_end();

        self.emit_finish_slow_mem_ok_light();
        self.fb.local_get(self.l_t64_c);
    }

    /// Direct slow scalar store (skips FastTLB probe, used by `emit_store_scalar` and `STP` slow path).
    fn emit_slow_store_scalar_direct(&mut self, size: u32, val_loc: u32, pc: u64) {
        let l_va = self.l_va.unwrap();
        self.emit_prepare_slow_mem_call_light(pc);
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(l_va);
        self.fb.local_get(val_loc);
        self.fb.i32_const(size as i32);
        self.fb.call(FN_SLOW_STORE);
        self.fb.local_tee(self.l_t32_a);
        self.fb.i32_const(0);
        self.fb.i32_ne();
        self.fb.local_get(self.l_t32_a);
        self.fb.i32_const(EXIT_SMC_WRITE as i32);
        self.fb.i32_ne();
        self.fb.i32_and();
        self.push_if(BlockType::Void);
        self.emit_br_fault_exit();
        self.pop_end();
        self.emit_finish_slow_mem_ok_light();
    }

    /// Direct operand-stack Fast-TLB lookup for `side_exit_slow_mem && !enable_tlb_refill`.
    /// Leaves `host_addr: i32` directly on the Wasm operand stack on hit, or jumps directly to
    /// `$SlowMemExit` on miss (eliminating boolean hit/miss materialization, outer `if/else`,
    /// and `l_host_addr` local traffic on single loads/stores).
    fn emit_fast_tlb_addr_side_exit(
        &mut self,
        slot: BaseCacheSlot,
        is_write: bool,
        access_bytes: u32,
        check_excl: bool,
        pc: u64,
    ) {
        self.block_mem_anchor = None;
        let l_va = self.l_va.unwrap();
        let l_va_page = self.l_va_page.unwrap();
        let l_page_off = self.l_page_off.unwrap();
        let l_tlb_entry = self.l_tlb_entry.unwrap();
        let l_page_shift = self.l_page_shift.unwrap();
        let l_page_mask = self.l_page_mask.unwrap();
        let l_tlb_ptr = self.l_tlb_ptr.unwrap();
        let l_tlb_mask = self.l_tlb_mask.unwrap();

        // va_page = va >> page_shift
        self.fb.local_get(l_va);
        self.fb.local_get(l_page_shift);
        self.fb.i64_shr_u();
        self.fb.local_set(l_va_page);

        // page_off = (va as i32) & page_mask
        self.fb.local_get(l_va);
        self.fb.i32_wrap_i64();
        self.fb.local_get(l_page_mask);
        self.fb.i32_and();
        self.fb.local_set(l_page_off);

        let cache = self.base_cache_for(slot, is_write);
        let need_cross_check = access_bytes > 1 && access_bytes != 64;

        // block $hit (result i32) { block $miss { ... } <SlowMemExit>; }
        self.push_block(LabelKind::Temp, BlockType::I32);
        self.push_block(LabelKind::Temp, BlockType::Void);

        if is_write && check_excl {
            self.fb.local_get(self.l_excl_valid.unwrap());
            self.emit_br_if_hinted(0, BRANCH_HINT_UNLIKELY);
        }

        if need_cross_check {
            self.fb.local_get(l_page_off);
            self.fb.local_get(l_page_mask);
            self.fb.i32_const((access_bytes - 1) as i32);
            self.fb.i32_sub();
            self.fb.i32_gt_u();
            self.emit_br_if_hinted(0, BRANCH_HINT_UNLIKELY);
        }

        // 1. Dedicated SP/FP/MRU same-page host pointer cache (leave unhinted for pointer-chasing)
        if let Some(c) = cache {
            self.fb.local_get(l_va_page);
            self.fb.local_get(c.page);
            self.fb.i64_eq();
            self.push_if(BlockType::Void);
            self.fb.local_get(c.host);
            self.fb.local_get(l_page_off);
            self.fb.i32_add();
            self.fb.br(2);
            self.pop_end();
        }

        // 2. Inline 16-byte Fast-TLB probe
        self.fb.local_get(l_tlb_ptr);
        self.fb.local_get(l_va_page);
        self.fb.i32_wrap_i64();
        self.fb.local_get(l_tlb_mask);
        self.fb.i32_and();
        self.fb.i32_const(4);
        self.fb.i32_shl();
        self.fb.i32_add();
        self.fb.local_set(l_tlb_entry);

        self.fb.local_get(l_tlb_entry);
        self.fb.i64_load(3, TLB_OFF_VA_PAGE);
        self.fb.local_get(l_va_page);
        self.fb.i64_eq();

        self.fb.local_get(l_tlb_entry);
        self.fb.i32_load(2, TLB_OFF_META);
        self.fb.local_get(if is_write {
            self.l_write_mask.unwrap()
        } else {
            self.l_read_mask.unwrap()
        });
        self.fb.i32_and();
        self.fb.local_get(if is_write {
            self.l_write_exp.unwrap()
        } else {
            self.l_read_exp.unwrap()
        });
        self.fb.i32_eq();
        self.fb.i32_and();

        self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
        self.fb.local_get(l_tlb_entry);
        self.fb.i32_load(2, TLB_OFF_HOST_RAM_PTR);
        if let Some(c) = cache {
            self.fb.local_tee(c.host);
            self.fb.local_get(l_va_page);
            self.fb.local_set(c.page);
        }
        self.fb.local_get(l_page_off);
        self.fb.i32_add();
        self.fb.br(2);
        self.pop_end();

        // $miss -> shared cold $SlowMemExit (unconditional br makes $hit result polymorphic)
        self.pop_end();
        self.emit_br_slow_mem_exit(pc);
        self.pop_end();
    }

    /// Perform scalar integer load of `size` bytes (`1, 2, 4, 8`) from `l_va` into stack (`i64`, unsigned!).
    pub(crate) fn emit_load_scalar_u(&mut self, slot: BaseCacheSlot, size: u32, pc: u64) {
        if self.opts.side_exit_slow_mem && !self.opts.enable_tlb_refill {
            self.emit_fast_tlb_addr_side_exit(slot, false, size, true, pc);
            match size {
                1 => self.fb.i64_load8_u(0),
                2 => self.fb.i64_load16_u(0, 0),
                4 => self.fb.i64_load32_u(0, 0),
                _ => self.fb.i64_load(0, 0),
            }
            return;
        }
        let l_host = self.l_host_addr.unwrap();

        self.emit_fast_tlb_lookup(slot, false, size);
        self.push_if_hinted(BlockType::I64, BRANCH_HINT_LIKELY);
        self.fb.local_get(l_host);
        match size {
            1 => self.fb.i64_load8_u(0),
            2 => self.fb.i64_load16_u(0, 0),
            4 => self.fb.i64_load32_u(0, 0),
            _ => self.fb.i64_load(0, 0),
        }
        self.fb.else_();
        if self.opts.side_exit_slow_mem {
            self.emit_br_slow_mem_exit(pc);
        } else {
            self.emit_slow_load_scalar_u_direct(size, pc);
        }
        self.pop_end();
    }

    /// Perform scalar integer store of `size` bytes (`1, 2, 4, 8`) of `val_loc: i64` to `l_va`.
    pub(crate) fn emit_store_scalar(&mut self, slot: BaseCacheSlot, size: u32, val_loc: u32, pc: u64) {
        if self.opts.side_exit_slow_mem && !self.opts.enable_tlb_refill {
            self.emit_fast_tlb_addr_side_exit(slot, true, size, true, pc);
            self.fb.local_get(val_loc);
            match size {
                1 => self.fb.i64_store8(0),
                2 => self.fb.i64_store16(0, 0),
                4 => self.fb.i64_store32(0, 0),
                _ => self.fb.i64_store(0, 0),
            }
            return;
        }
        let l_host = self.l_host_addr.unwrap();

        self.emit_fast_tlb_lookup(slot, true, size);
        self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
        self.fb.local_get(l_host);
        self.fb.local_get(val_loc);
        match size {
            1 => self.fb.i64_store8(0),
            2 => self.fb.i64_store16(0, 0),
            4 => self.fb.i64_store32(0, 0),
            _ => self.fb.i64_store(0, 0),
        }
        self.fb.else_();
        if self.opts.side_exit_slow_mem {
            self.emit_br_slow_mem_exit(pc);
        } else {
            self.emit_slow_store_scalar_direct(size, val_loc, pc);
        }
        self.pop_end();
    }

    /// Perform `DC ZVA Xt` (64-byte aligned zero via `memory.fill` fastpath + `env.jit_dc_zva` slowpath).
    fn emit_dc_zva(&mut self, rt: u32, pc: u64) {
        let l_va = self.l_va.unwrap();
        self.emit_read_gpr(rt);
        self.fb.i64_const(!63u64 as i64);
        self.fb.i64_and();
        self.fb.local_set(l_va);

        let slot = Self::base_slot_for_reg(rt);
        if self.opts.side_exit_slow_mem && !self.opts.enable_tlb_refill {
            self.emit_fast_tlb_addr_side_exit(slot, true, 64, true, pc);
            self.fb.i32_const(0);
            self.fb.i32_const(64);
            self.fb.memory_fill();
            return;
        }
        let l_host = self.l_host_addr.unwrap();
        self.emit_fast_tlb_lookup(slot, true, 64);
        self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
        self.fb.local_get(l_host);
        self.fb.i32_const(0);
        self.fb.i32_const(64);
        self.fb.memory_fill();
        self.fb.else_();
        if self.opts.side_exit_slow_mem {
            self.emit_br_slow_mem_exit(pc);
        } else {
            self.emit_prepare_slow_mem_call_light(pc);
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(l_va);
            self.fb.call(FN_DC_ZVA);
            self.fb.local_tee(self.l_t32_a);
            self.fb.i32_const(0);
            self.fb.i32_ne();
            self.fb.local_get(self.l_t32_a);
            self.fb.i32_const(EXIT_SMC_WRITE as i32);
            self.fb.i32_ne();
            self.fb.i32_and();
            self.push_if(BlockType::Void);
            self.emit_br_fault_exit();
            self.pop_end();
            self.emit_finish_slow_mem_ok_light();
        }
        self.pop_end();
    }

    /// Load 128-bit Q value from `l_va` into V-register `rt` (promoted `v128` local or `JitCpuState.v[rt]`).
    pub(crate) fn emit_load_v128(&mut self, slot: BaseCacheSlot, rt: u32, pc: u64) {
        let l_va = self.l_va.unwrap();

        if self.opts.enable_simd {
            if self.opts.side_exit_slow_mem && !self.opts.enable_tlb_refill {
                self.emit_fast_tlb_addr_side_exit(slot, false, 16, true, pc);
                self.fb.v128_load(0, 0);
                self.emit_write_v128(rt);
                return;
            }
            let l_host = self.l_host_addr.unwrap();
            self.emit_fast_tlb_lookup(slot, false, 16);
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
            self.fb.local_get(l_host);
            self.fb.v128_load(0, 0);
            self.emit_write_v128(rt);
            self.fb.else_();
            if self.opts.side_exit_slow_mem {
                self.emit_br_slow_mem_exit(pc);
            } else {
                self.emit_prepare_slow_mem_call_light(pc);
                self.fb.local_get(self.l_cpu);
                self.fb.local_get(l_va);
                self.fb.i32_const(rt as i32);
                self.fb.call(FN_SLOW_LOAD_V128);
                self.push_if(BlockType::Void);
                self.emit_br_fault_exit();
                self.pop_end();
                self.emit_finish_slow_mem_ok_light();
                // Reload V[rt] from JitCpuState.v[rt] into promoted v128 local!
                if let Some(vloc) = self.vreg_locals[rt as usize] {
                    self.fb.local_get(self.l_cpu);
                    self.fb.v128_load(4, off_v(rt));
                    self.fb.local_set(vloc);
                }
            }
            self.pop_end();
        } else {
            // Non-SIMD fallback: two 64-bit loads into JitCpuState.v[rt] (preserve l_t64_a for wb!)
            self.emit_load_scalar_u(slot, 8, pc);
            self.fb.local_set(self.l_t64_b);
            self.fb.local_get(l_va);
            self.fb.i64_const(8);
            self.fb.i64_add();
            self.fb.local_set(l_va);
            self.emit_load_scalar_u(slot, 8, pc);
            self.fb.local_set(self.l_t64_c);

            self.fb.local_get(self.l_cpu);
            self.fb.local_get(self.l_t64_b);
            self.fb.i64_store(3, off_v(rt));
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(self.l_t64_c);
            self.fb.i64_store(3, off_v(rt) + 8);
        }
    }

    /// Store 128-bit Q value from V-register `rt` to `l_va`.
    pub(crate) fn emit_store_v128(&mut self, slot: BaseCacheSlot, rt: u32, pc: u64) {
        let l_va = self.l_va.unwrap();

        if self.opts.enable_simd {
            if self.opts.side_exit_slow_mem && !self.opts.enable_tlb_refill {
                self.emit_fast_tlb_addr_side_exit(slot, true, 16, true, pc);
                self.emit_read_v128(rt);
                self.fb.v128_store(0, 0);
                return;
            }
            let l_host = self.l_host_addr.unwrap();
            self.emit_fast_tlb_lookup(slot, true, 16);
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
            self.fb.local_get(l_host);
            self.emit_read_v128(rt);
            self.fb.v128_store(0, 0);
            self.fb.else_();
            if self.opts.side_exit_slow_mem {
                self.emit_br_slow_mem_exit(pc);
            } else {
                // Ensure JitCpuState.v[rt] has the latest value before jit_slow_store_v128!
                if let Some(vloc) = self.vreg_locals[rt as usize] {
                    self.fb.local_get(self.l_cpu);
                    self.fb.local_get(vloc);
                    self.fb.v128_store(4, off_v(rt));
                }
                self.emit_prepare_slow_mem_call_light(pc);
                self.fb.local_get(self.l_cpu);
                self.fb.local_get(l_va);
                self.fb.i32_const(rt as i32);
                self.fb.call(FN_SLOW_STORE_V128);
                self.fb.local_tee(self.l_t32_a);
                self.fb.i32_const(0);
                self.fb.i32_ne();
                self.fb.local_get(self.l_t32_a);
                self.fb.i32_const(EXIT_SMC_WRITE as i32);
                self.fb.i32_ne();
                self.fb.i32_and();
                self.push_if(BlockType::Void);
                self.emit_br_fault_exit();
                self.pop_end();
                self.emit_finish_slow_mem_ok_light();
            }
            self.pop_end();
        } else {
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, off_v(rt));
            self.fb.local_set(self.l_t64_b);
            self.emit_store_scalar(slot, 8, self.l_t64_b, pc);
            self.fb.local_get(l_va);
            self.fb.i64_const(8);
            self.fb.i64_add();
            self.fb.local_set(l_va);
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, off_v(rt) + 8);
            self.fb.local_set(self.l_t64_b);
            self.emit_store_scalar(slot, 8, self.l_t64_b, pc);
        }
    }

    /// Try to reuse the active intra-block translated base pointer (`l_host_addr`, `l_page_off`)
    /// for a same-base, same-direction constant-offset access `[rn, #off]` of `access_bytes` bytes.
    /// On match, emits a single page-boundary guard (`l_page_off > l_page_mask - (delta + size - 1)`),
    /// pushes `l_host_addr` onto the Wasm operand stack, and returns `Some(delta)` for the Wasm memarg.
    fn try_emit_anchored_addr(
        &mut self,
        rn: u32,
        off: i64,
        is_write: bool,
        access_bytes: u32,
        pc: u64,
    ) -> Option<u32> {
        if !self.opts.side_exit_slow_mem || self.opts.enable_tlb_refill {
            return None;
        }
        let anchor = self.block_mem_anchor?;
        if anchor.rn != rn || anchor.is_write != is_write || access_bytes == 0 || access_bytes > 32 {
            return None;
        }
        let delta = off.checked_sub(anchor.base_off)?;
        if !(0..=2048).contains(&delta) {
            return None;
        }
        let delta_u32 = delta as u32;
        let guard_sub = delta_u32 + access_bytes - 1;
        if guard_sub > 0 {
            self.fb.local_get(self.l_page_off.unwrap());
            self.fb.local_get(self.l_page_mask.unwrap());
            self.fb.i32_const(guard_sub as i32);
            self.fb.i32_sub();
            self.fb.i32_gt_u();
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
            self.emit_br_slow_mem_exit(pc);
            self.pop_end();
        }
        self.fb.local_get(self.l_host_addr.unwrap());
        Some(delta_u32)
    }

    /// Look ahead within the current basic block to decide whether seeding `block_mem_anchor`
    /// (`local.tee(l_host_addr)`) will be reused by a subsequent same-base constant-offset access.
    fn has_same_base_mem_ahead(
        blk: &BasicBlock,
        idx: usize,
        rn: u32,
        base_off: i64,
        is_write: bool,
    ) -> bool {
        let end = (idx + 9).min(blk.insns.len());
        for &w in &blk.insns[idx + 1..end] {
            let top = (w >> 25) & 0xF;
            if matches!(top, 0b0100 | 0b0110 | 0b1100 | 0b1110) {
                let w_rn = (w >> 5) & 0x1F;
                // LDP / STP (non-writeback)
                if (w & 0x3A00_0000) == 0x2800_0000 {
                    let mode = (w >> 23) & 3;
                    if (mode == 0 || mode == 2) && w_rn == rn {
                        let w_write = ((w >> 22) & 1) == 0;
                        let opc = (w >> 30) & 3;
                        let is_simd = ((w >> 26) & 1) != 0;
                        let scale = if is_simd {
                            match opc { 0 => 2, 1 => 3, 2 => 4, _ => return false }
                        } else {
                            match (opc, !w_write) { (0, _) => 2, (1, true) => 2, (2, _) => 3, _ => return false }
                        };
                        let off2 = sign_extend(((w >> 15) & 0x7F) as u64, 7).wrapping_shl(scale) as i64;
                        if w_write == is_write && (0..=2048).contains(&(off2.wrapping_sub(base_off))) {
                            return true;
                        }
                    }
                    return false;
                }
                // LDR / STR (uimm or LDUR/STUR)
                if (w & 0x3B00_0000) == 0x3800_0000 || (w & 0x3B00_0000) == 0x3900_0000 {
                    let is_simd = ((w >> 26) & 1) != 0;
                    let is_uimm = ((w >> 24) & 1) != 0;
                    let opc = (w >> 22) & 3;
                    let size = (w >> 30) & 3;
                    if !is_simd && size == 3 && opc == 2 && is_uimm {
                        continue; // PRFM -> NOP
                    }
                    if w_rn == rn && (is_uimm || (((w >> 21) & 1) == 0 && ((w >> 10) & 3) == 0)) {
                        let w_write = if is_simd { (opc & 1) == 0 } else { opc == 0 };
                        let scale = if is_simd && (opc & 2) != 0 {
                            if size == 0 { 4 } else { return false }
                        } else {
                            size
                        };
                        let off2 = if is_uimm {
                            (((w >> 10) & 0xFFF) as i64) << scale
                        } else {
                            sign_extend(((w >> 12) & 0x1FF) as u64, 9) as i64
                        };
                        if w_write == is_write && (0..=2048).contains(&(off2.wrapping_sub(base_off))) {
                            return true;
                        }
                    }
                    return false;
                }
                return false;
            }
        }
        false
    }

    // =========================================================================
    // Loads and Stores (op0 = x1x0)
    // =========================================================================
    fn compile_ldst(&mut self, blk: &BasicBlock, idx: usize, insn: u32, pc: u64) -> bool {
        // 1. Load/Store Exclusive, Ordered (LDAR/STLR), and CAS/CASP: [29:24] = 001000
        if (insn & 0x3F00_0000) == 0x0800_0000 {
            return self.compile_ldst_ordered_cas(insn, pc);
        }
        // 2. AdvSIMD load/store multiple/single structures: [29:24] = 001100 or 001101
        if (insn & 0x3E00_0000) == 0x0C00_0000 {
            return self.compile_simd_ldst_struct(insn, pc);
        }
        // 3. Load register (literal): [29:27] = 011, [25:24] = 00
        if (insn & 0x3B00_0000) == 0x1800_0000 {
            return self.compile_ldr_literal(insn, pc);
        }
        // 3b. LDAPUR / STLUR
        if (insn & 0x3F20_0C00) == 0x1900_0000 {
            return self.compile_ldapur_stlur(insn, pc);
        }
        // 4. Load/Store Pair (LDP / STP / LDNP / STNP / LDPSW)
        if (insn & 0x3A00_0000) == 0x2800_0000 {
            return self.compile_ldst_pair(blk, idx, insn, pc);
        }
        // 5. Load/Store Register (uimm, unscaled, post/pre-idx, reg-offset, LSE atomics, LDAPR)
        if (insn & 0x3B00_0000) == 0x3800_0000 || (insn & 0x3B00_0000) == 0x3900_0000 {
            return self.compile_ldst_reg(blk, idx, insn, pc);
        }
        false
    }

    fn apply_load_sign_ext(&mut self, size: u32, opc: u32) -> bool {
        match (size, opc) {
            (_, 1) => true, // unsigned
            (0, 2) => { self.fb.i64_extend8_s(); true }
            (0, 3) => { self.fb.i32_wrap_i64(); self.fb.i32_extend8_s(); self.fb.i64_extend_i32_u(); true }
            (1, 2) => { self.fb.i64_extend16_s(); true }
            (1, 3) => { self.fb.i32_wrap_i64(); self.fb.i32_extend16_s(); self.fb.i64_extend_i32_u(); true }
            (2, 2) => { self.fb.i64_extend32_s(); true }
            _ => false,
        }
    }

    fn compile_ldst_ordered_cas(&mut self, insn: u32, pc: u64) -> bool {
        let size = (insn >> 30) & 3;
        let o2 = (insn >> 23) & 1;
        let l = (insn >> 22) & 1;
        let o1 = (insn >> 21) & 1;
        let rs = (insn >> 16) & 0x1F;
        let rn = (insn >> 5) & 0x1F;
        let rt = insn & 0x1F;

        // Non-exclusive Load-Acquire / Store-Release: o2 == 1, o1 == 0
        if o2 == 1 && o1 == 0 {
            let bytes = 1u32 << size;
            let slot = Self::base_slot_for_reg(rn);
            if self.opts.smp {
                if self.opts.shared_memory_max_pages.is_none() {
                    return false;
                }
                let l_host = self.l_host_addr.unwrap();
                self.emit_read_gpr_sp(rn);
                self.fb.local_set(self.l_va.unwrap());
                self.emit_materialize_lazy_flags();
                self.emit_fast_tlb_lookup(slot, l == 0, bytes);
                if bytes > 1 {
                    self.fb.local_get(l_host);
                    self.fb.i32_const((bytes - 1) as i32);
                    self.fb.i32_and();
                    self.fb.i32_eqz();
                    self.fb.i32_and();
                }
                self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
                if l == 1 {
                    self.fb.local_get(l_host);
                    match bytes {
                        1 => {
                            self.fb.i32_atomic_load8_u(0);
                            self.fb.i64_extend_i32_u();
                        }
                        2 => {
                            self.fb.i32_atomic_load16_u(0);
                            self.fb.i64_extend_i32_u();
                        }
                        4 => {
                            self.fb.i32_atomic_load(0);
                            self.fb.i64_extend_i32_u();
                        }
                        _ => self.fb.i64_atomic_load(0),
                    }
                    self.emit_write_gpr(rt);
                } else {
                    self.fb.local_get(l_host);
                    self.emit_read_gpr(rt);
                    match bytes {
                        1 => {
                            self.fb.i32_wrap_i64();
                            self.fb.i32_atomic_store8(0);
                        }
                        2 => {
                            self.fb.i32_wrap_i64();
                            self.fb.i32_atomic_store16(0);
                        }
                        4 => {
                            self.fb.i32_wrap_i64();
                            self.fb.i32_atomic_store(0);
                        }
                        _ => self.fb.i64_atomic_store(0),
                    }
                    // Wake any vCPU parked in `smp_wfe` (ticket-lock handoff!) via 1-cycle predictable check.
                    self.emit_smp_wake_wfe_waiters();
                }
                self.fb.else_();
                self.emit_interp_fallback_inline(pc);
                self.pop_end();
                return true;
            }
            self.emit_read_gpr_sp(rn);
            self.fb.local_set(self.l_va.unwrap());
            if l == 1 {
                self.emit_load_scalar_u(slot, bytes, pc);
                self.emit_write_gpr(rt);
            } else {
                self.emit_read_gpr(rt);
                self.fb.local_set(self.l_t64_a);
                self.emit_store_scalar(slot, bytes, self.l_t64_a, pc);
            }
            return true;
        }

        // CAS / CASA / CASL / CASAL: o2 == 1, o1 == 1
        if o2 == 1 && o1 == 1 {
            let bytes = 1u32 << size;
            let slot = Self::base_slot_for_reg(rn);
            let l_host = self.l_host_addr.unwrap();
            if self.opts.smp {
                if self.opts.shared_memory_max_pages.is_none() {
                    return false;
                }
                self.emit_read_gpr_sp(rn);
                self.fb.local_set(self.l_va.unwrap());
                self.emit_materialize_lazy_flags();
                self.emit_fast_tlb_lookup(slot, true, bytes);
                if bytes > 1 {
                    self.fb.local_get(l_host);
                    self.fb.i32_const((bytes - 1) as i32);
                    self.fb.i32_and();
                    self.fb.i32_eqz();
                    self.fb.i32_and();
                }
                self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
                // expected (masked for subword comparison) -> l_t64_b
                self.emit_read_gpr(rs);
                if bytes < 8 {
                    let mask = (1u64 << (bytes * 8)) - 1;
                    self.fb.i64_const(mask as i64);
                    self.fb.i64_and();
                }
                self.fb.local_set(self.l_t64_b);

                self.fb.local_get(l_host);
                match bytes {
                    1 => {
                        self.fb.local_get(self.l_t64_b);
                        self.fb.i32_wrap_i64();
                        self.emit_read_gpr(rt);
                        self.fb.i32_wrap_i64();
                        self.fb.i32_atomic_rmw8_cmpxchg_u(0);
                        self.fb.i64_extend_i32_u();
                    }
                    2 => {
                        self.fb.local_get(self.l_t64_b);
                        self.fb.i32_wrap_i64();
                        self.emit_read_gpr(rt);
                        self.fb.i32_wrap_i64();
                        self.fb.i32_atomic_rmw16_cmpxchg_u(0);
                        self.fb.i64_extend_i32_u();
                    }
                    4 => {
                        self.fb.local_get(self.l_t64_b);
                        self.fb.i32_wrap_i64();
                        self.emit_read_gpr(rt);
                        self.fb.i32_wrap_i64();
                        self.fb.i32_atomic_rmw_cmpxchg(0);
                        self.fb.i64_extend_i32_u();
                    }
                    _ => {
                        self.fb.local_get(self.l_t64_b);
                        self.emit_read_gpr(rt);
                        self.fb.i64_atomic_rmw_cmpxchg(0);
                    }
                }
                self.fb.local_tee(self.l_t64_a); // old
                self.emit_write_gpr(rs);
                // Wake WFE lock waiters only when CAS actually wrote the replacement value.
                self.fb.local_get(self.l_t64_a);
                self.fb.local_get(self.l_t64_b);
                self.fb.i64_eq();
                self.push_if(BlockType::Void);
                self.emit_smp_wake_wfe_waiters();
                self.pop_end();
                self.fb.else_();
                self.emit_interp_fallback_inline(pc);
                self.pop_end();
                return true;
            }
            self.emit_read_gpr_sp(rn);
            self.fb.local_set(self.l_va.unwrap());

            self.emit_materialize_lazy_flags();
            self.emit_fast_tlb_lookup(slot, true, bytes);
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
            self.fb.local_get(l_host);
            match bytes {
                1 => self.fb.i64_load8_u(0),
                2 => self.fb.i64_load16_u(0, 0),
                4 => self.fb.i64_load32_u(0, 0),
                _ => self.fb.i64_load(0, 0),
            }
            self.fb.local_tee(self.l_t64_a); // old
            self.emit_read_gpr(rs);
            if bytes < 8 {
                let mask = (1u64 << (bytes * 8)) - 1;
                self.fb.i64_const(mask as i64);
                self.fb.i64_and();
            }
            self.fb.i64_eq();
            self.push_if(BlockType::Void);
            self.fb.local_get(l_host);
            self.emit_read_gpr(rt);
            match bytes {
                1 => self.fb.i64_store8(0),
                2 => self.fb.i64_store16(0, 0),
                4 => self.fb.i64_store32(0, 0),
                _ => self.fb.i64_store(0, 0),
            }
            self.pop_end();
            self.fb.local_get(self.l_t64_a);
            self.emit_write_gpr(rs);
            self.fb.else_();
            self.emit_interp_fallback_inline(pc);
            self.pop_end();
            return true;
        }

        // Single-core Load/Store Exclusive (`LDXR`/`LDAXR`/`STXR`/`STLXR`): o2 == 0, o1 == 0
        if o2 == 0 && o1 == 0 && !self.opts.smp {
            let bytes = 1u32 << size;
            let slot = Self::base_slot_for_reg(rn);
            let l_host = self.l_host_addr.unwrap();
            let l_excl = self.l_excl_valid.unwrap();
            self.emit_read_gpr_sp(rn);
            self.fb.local_set(self.l_va.unwrap());
            self.emit_materialize_lazy_flags();

            if l == 1 {
                self.emit_fast_tlb_lookup_inner(slot, false, bytes, false);
                self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
                self.fb.local_get(l_host);
                match bytes {
                    1 => self.fb.i64_load8_u(0),
                    2 => self.fb.i64_load16_u(0, 0),
                    4 => self.fb.i64_load32_u(0, 0),
                    _ => self.fb.i64_load(0, 0),
                }
                self.emit_write_gpr(rt);
                self.fb.i32_const(1);
                self.fb.local_set(l_excl);
                self.fb.local_get(self.l_cpu);
                self.fb.i32_const(1);
                self.fb.i32_store(2, OFF_EXCL_VALID);
                self.fb.local_get(self.l_cpu);
                self.fb.local_get(l_host);
                self.fb.i32_const(!63i32);
                self.fb.i32_and();
                self.fb.i32_store(2, OFF_EXCL_HOST_GRANULE);
                self.fb.else_();
                self.emit_interp_fallback_inline(pc);
                self.pop_end();
            } else {
                // `STXR`/`STLXR`: check write permissions & !SMC (skipping `excl_valid != 0` guard!).
                self.emit_fast_tlb_lookup_inner(slot, true, bytes, false);
                self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
                self.fb.local_get(l_excl);
                self.fb.local_get(l_host);
                self.fb.i32_const(!63i32);
                self.fb.i32_and();
                self.fb.local_get(self.l_cpu);
                self.fb.i32_load(2, OFF_EXCL_HOST_GRANULE);
                self.fb.i32_eq();
                self.fb.i32_and();
                self.push_if(BlockType::Void);
                self.fb.local_get(l_host);
                self.emit_read_gpr(rt);
                match bytes {
                    1 => self.fb.i64_store8(0),
                    2 => self.fb.i64_store16(0, 0),
                    4 => self.fb.i64_store32(0, 0),
                    _ => self.fb.i64_store(0, 0),
                }
                self.fb.i64_const(0);
                self.emit_write_gpr(rs);
                self.fb.else_();
                self.fb.i64_const(1);
                self.emit_write_gpr(rs);
                self.pop_end();
                self.fb.i32_const(0);
                self.fb.local_set(l_excl);
                self.fb.local_get(self.l_cpu);
                self.fb.i32_const(0);
                self.fb.i32_store(2, OFF_EXCL_VALID);
                self.fb.else_();
                self.emit_interp_fallback_inline(pc);
                self.pop_end();
            }
            return true;
        }

        // SMP exclusives / LDXP / STXP / CASP -> jit_interp_one
        false
    }

    /// Cold-branch inline fallback to `jit_interp_one` inside an `else` of an instruction (keeps `pending_insns` accurate!).
    /// Callers MUST materialize lazy flags BEFORE the enclosing `if/else` so fast and slow paths agree on `l_nzcv`!
    fn emit_interp_fallback_inline(&mut self, pc: u64) {
        self.block_mem_anchor = None;
        if self.opts.side_exit_slow_mem {
            self.emit_br_slow_mem_exit(pc);
            return;
        }
        debug_assert_eq!(
            self.lazy_flags,
            LazyFlags::Materialized,
            "lazy_flags must be materialized before branching to emit_interp_fallback_inline"
        );
        self.emit_prepare_slow_mem_call(pc);
        // Correct insn_count for jit_interp_one (which will increment by 1 itself): subtract 1 from what prepare wrote.
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_cpu);
        self.fb.i64_load(3, OFF_INSN_COUNT);
        self.fb.i64_const(1);
        self.fb.i64_sub();
        self.fb.i64_store(3, OFF_INSN_COUNT);

        self.fb.local_get(self.l_cpu);
        self.emit_va(pc);
        self.fb.call(FN_INTERP_ONE);
        self.push_if(BlockType::Void);
        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_EXIT_REASON);
        self.fb.return_();
        self.pop_end();

        // Restore original insn_count (since end-of-block commit will count this instruction too!).
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_t64_d);
        self.fb.i64_store(3, OFF_INSN_COUNT);
        self.emit_load_promoted_state();
        self.emit_load_tlb_state();
    }

    fn compile_ldapur_stlur(&mut self, insn: u32, pc: u64) -> bool {
        let size = (insn >> 30) & 3;
        let opc = (insn >> 22) & 3;
        let imm9 = ((insn >> 12) & 0x1FF) as u64;
        let rn = (insn >> 5) & 0x1F;
        let rt = insn & 0x1F;
        let bytes = 1u32 << size;
        let slot = Self::base_slot_for_reg(rn);

        if opc != 0 && !matches!((size, opc), (_, 1) | (0, 2) | (0, 3) | (1, 2) | (1, 3) | (2, 2)) {
            return false;
        }

        if self.opts.smp {
            if self.opts.shared_memory_max_pages.is_none() {
                return false;
            }
            let l_host = self.l_host_addr.unwrap();
            self.emit_read_gpr_sp(rn);
            let off = sign_extend(imm9, 9);
            if off != 0 {
                self.fb.i64_const(off as i64);
                self.fb.i64_add();
            }
            self.fb.local_set(self.l_va.unwrap());
            self.emit_materialize_lazy_flags();
            self.emit_fast_tlb_lookup(slot, opc == 0, bytes);
            if bytes > 1 {
                self.fb.local_get(l_host);
                self.fb.i32_const((bytes - 1) as i32);
                self.fb.i32_and();
                self.fb.i32_eqz();
                self.fb.i32_and();
            }
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
            if opc == 0 {
                self.fb.local_get(l_host);
                self.emit_read_gpr(rt);
                match bytes {
                    1 => {
                        self.fb.i32_wrap_i64();
                        self.fb.i32_atomic_store8(0);
                    }
                    2 => {
                        self.fb.i32_wrap_i64();
                        self.fb.i32_atomic_store16(0);
                    }
                    4 => {
                        self.fb.i32_wrap_i64();
                        self.fb.i32_atomic_store(0);
                    }
                    _ => self.fb.i64_atomic_store(0),
                }
            } else {
                self.fb.local_get(l_host);
                match bytes {
                    1 => {
                        self.fb.i32_atomic_load8_u(0);
                        self.fb.i64_extend_i32_u();
                    }
                    2 => {
                        self.fb.i32_atomic_load16_u(0);
                        self.fb.i64_extend_i32_u();
                    }
                    4 => {
                        self.fb.i32_atomic_load(0);
                        self.fb.i64_extend_i32_u();
                    }
                    _ => self.fb.i64_atomic_load(0),
                }
                self.apply_load_sign_ext(size, opc);
                self.emit_write_gpr(rt);
            }
            self.fb.else_();
            self.emit_interp_fallback_inline(pc);
            self.pop_end();
            return true;
        }

        self.emit_read_gpr_sp(rn);
        let off = sign_extend(imm9, 9);
        if off != 0 {
            self.fb.i64_const(off as i64);
            self.fb.i64_add();
        }
        self.fb.local_set(self.l_va.unwrap());

        if opc == 0 {
            self.emit_read_gpr(rt);
            self.fb.local_set(self.l_t64_a);
            self.emit_store_scalar(slot, bytes, self.l_t64_a, pc);
        } else {
            self.emit_load_scalar_u(slot, bytes, pc);
            self.apply_load_sign_ext(size, opc);
            self.emit_write_gpr(rt);
        }
        true
    }

    fn compile_ldr_literal(&mut self, insn: u32, pc: u64) -> bool {
        let opc = (insn >> 30) & 3;
        let is_simd = ((insn >> 26) & 1) != 0;
        let imm19 = ((insn >> 5) & 0x7_FFFF) as u64;
        let rt = insn & 0x1F;
        let addr = pc.wrapping_add(sign_extend(imm19 << 2, 21));

        if is_simd {
            if self.opts.fp_trapped || opc == 3 {
                return false;
            }
            self.emit_va(addr);
            self.fb.local_set(self.l_va.unwrap());
            match opc {
                0 => {
                    self.emit_load_scalar_u(BaseCacheSlot::Mru, 4, pc);
                    self.emit_write_v_scalar_u64(rt);
                }
                1 => {
                    self.emit_load_scalar_u(BaseCacheSlot::Mru, 8, pc);
                    self.emit_write_v_scalar_u64(rt);
                }
                2 => {
                    self.emit_load_v128(BaseCacheSlot::Mru, rt, pc);
                }
                _ => return false,
            }
            return true;
        }

        if opc == 3 {
            return true; // PRFM literal -> NOP
        }
        self.emit_va(addr);
        self.fb.local_set(self.l_va.unwrap());
        match opc {
            0 => {
                self.emit_load_scalar_u(BaseCacheSlot::Mru, 4, pc);
                self.emit_write_gpr(rt);
            }
            1 => {
                self.emit_load_scalar_u(BaseCacheSlot::Mru, 8, pc);
                self.emit_write_gpr(rt);
            }
            2 => {
                self.emit_load_scalar_u(BaseCacheSlot::Mru, 4, pc);
                self.fb.i64_extend32_s();
                self.emit_write_gpr(rt);
            }
            _ => return false,
        }
        true
    }

    fn compile_ldst_pair(&mut self, blk: &BasicBlock, idx: usize, insn: u32, pc: u64) -> bool {
        let opc = (insn >> 30) & 3;
        let is_simd = ((insn >> 26) & 1) != 0;
        let mode = (insn >> 23) & 3; // 0=LDNP/STNP, 1=post-idx, 2=signed-off, 3=pre-idx
        let is_load = ((insn >> 22) & 1) != 0;
        let imm7 = ((insn >> 15) & 0x7F) as u64;
        let rt2 = (insn >> 10) & 0x1F;
        let rn = (insn >> 5) & 0x1F;
        let rt = insn & 0x1F;

        if is_simd && self.opts.fp_trapped {
            return false;
        }
        let scale = if is_simd {
            match opc {
                0 => 2u32,
                1 => 3u32,
                2 => 4u32,
                _ => return false,
            }
        } else {
            match (opc, is_load) {
                (0, _) => 2u32,
                (1, true) => 2u32, // LDPSW
                (2, _) => 3u32,
                _ => return false,
            }
        };

        let dbytes = 1u32 << scale;
        let total_bytes = dbytes * 2;
        let offset = sign_extend(imm7, 7).wrapping_shl(scale);
        let wb = mode == 1 || mode == 3;
        let slot = Self::base_slot_for_reg(rn);
        let l_va = self.l_va.unwrap();
        let l_host = self.l_host_addr.unwrap();
        let direct_side_exit = self.opts.side_exit_slow_mem && !self.opts.enable_tlb_refill;

        // Fast intra-block same-base memarg folding for non-writeback LDP/STP!
        if direct_side_exit && !wb {
            let off_i64 = offset as i64;
            let mem_off = if let Some(delta) = self.try_emit_anchored_addr(rn, off_i64, !is_load, total_bytes, pc) {
                // l_host already holds the anchor host address and is on top of stack!
                delta
            } else {
                self.emit_read_gpr_sp(rn);
                if offset != 0 {
                    self.fb.i64_const(off_i64);
                    self.fb.i64_add();
                }
                self.fb.local_set(l_va);
                self.emit_fast_tlb_addr_side_exit(slot, !is_load, total_bytes, true, pc);
                self.fb.local_tee(l_host);
                if Self::has_same_base_mem_ahead(blk, idx, rn, off_i64, !is_load) {
                    self.block_mem_anchor = Some(BlockMemAnchor {
                        rn,
                        rn_local: self.gpr_locals[rn as usize],
                        base_off: off_i64,
                        is_write: !is_load,
                    });
                }
                0u32
            };

            if is_simd {
                if is_load {
                    match scale {
                        2 => {
                            self.fb.i64_load32_u(0, mem_off);
                            self.emit_write_v_scalar_u64(rt);
                            self.fb.local_get(l_host);
                            self.fb.i64_load32_u(0, mem_off + 4);
                            self.emit_write_v_scalar_u64(rt2);
                        }
                        3 => {
                            self.fb.i64_load(0, mem_off);
                            self.emit_write_v_scalar_u64(rt);
                            self.fb.local_get(l_host);
                            self.fb.i64_load(0, mem_off + 8);
                            self.emit_write_v_scalar_u64(rt2);
                        }
                        4 => {
                            if self.opts.enable_simd {
                                self.fb.v128_load(0, mem_off);
                                self.emit_write_v128(rt);
                                self.fb.local_get(l_host);
                                self.fb.v128_load(0, mem_off + 16);
                                self.emit_write_v128(rt2);
                            } else {
                                self.fb.drop();
                                for (idx_b, reg) in [(mem_off, rt), (mem_off + 16, rt2)] {
                                    self.fb.local_get(self.l_cpu);
                                    self.fb.local_get(l_host);
                                    self.fb.i64_load(0, idx_b);
                                    self.fb.i64_store(3, off_v(reg));
                                    self.fb.local_get(self.l_cpu);
                                    self.fb.local_get(l_host);
                                    self.fb.i64_load(0, idx_b + 8);
                                    self.fb.i64_store(3, off_v(reg) + 8);
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                } else {
                    match scale {
                        2 => {
                            self.emit_read_v_scalar_u64(rt);
                            self.fb.i64_store32(0, mem_off);
                            self.fb.local_get(l_host);
                            self.emit_read_v_scalar_u64(rt2);
                            self.fb.i64_store32(0, mem_off + 4);
                        }
                        3 => {
                            self.emit_read_v_scalar_u64(rt);
                            self.fb.i64_store(0, mem_off);
                            self.fb.local_get(l_host);
                            self.emit_read_v_scalar_u64(rt2);
                            self.fb.i64_store(0, mem_off + 8);
                        }
                        4 => {
                            if self.opts.enable_simd {
                                self.emit_read_v128(rt);
                                self.fb.v128_store(0, mem_off);
                                self.fb.local_get(l_host);
                                self.emit_read_v128(rt2);
                                self.fb.v128_store(0, mem_off + 16);
                            } else {
                                self.fb.drop();
                                for (idx_b, reg) in [(mem_off, rt), (mem_off + 16, rt2)] {
                                    self.fb.local_get(l_host);
                                    self.fb.local_get(self.l_cpu);
                                    self.fb.i64_load(3, off_v(reg));
                                    self.fb.i64_store(0, idx_b);
                                    self.fb.local_get(l_host);
                                    self.fb.local_get(self.l_cpu);
                                    self.fb.i64_load(3, off_v(reg) + 8);
                                    self.fb.i64_store(0, idx_b + 8);
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                }
            } else if is_load {
                if scale == 2 {
                    if opc == 1 { self.fb.i64_load32_s(0, mem_off); } else { self.fb.i64_load32_u(0, mem_off); }
                } else {
                    self.fb.i64_load(0, mem_off);
                }
                if rt != rt2 {
                    self.emit_write_gpr(rt);
                    self.fb.local_get(l_host);
                    if scale == 2 {
                        if opc == 1 { self.fb.i64_load32_s(0, mem_off + 4); } else { self.fb.i64_load32_u(0, mem_off + 4); }
                    } else {
                        self.fb.i64_load(0, mem_off + 8);
                    }
                    self.emit_write_gpr(rt2);
                } else {
                    self.fb.drop();
                    self.fb.local_get(l_host);
                    if scale == 2 {
                        if opc == 1 { self.fb.i64_load32_s(0, mem_off + 4); } else { self.fb.i64_load32_u(0, mem_off + 4); }
                    } else {
                        self.fb.i64_load(0, mem_off + 8);
                    }
                    self.emit_write_gpr(rt2);
                }
            } else {
                self.emit_read_gpr(rt);
                if scale == 2 { self.fb.i64_store32(0, mem_off); } else { self.fb.i64_store(0, mem_off); }
                self.fb.local_get(l_host);
                self.emit_read_gpr(rt2);
                if scale == 2 { self.fb.i64_store32(0, mem_off + 4); } else { self.fb.i64_store(0, mem_off + 8); }
            }
            return true;
        }

        // Compute base -> l_t64_a, addr -> l_va
        self.emit_read_gpr_sp(rn);
        self.fb.local_tee(self.l_t64_a);
        if mode != 1 && offset != 0 {
            self.fb.i64_const(offset as i64);
            self.fb.i64_add();
        }
        self.fb.local_set(l_va);

        // Single Fast-TLB/base-cache lookup for the whole pair (`total_bytes`)!
        if is_simd {
            if direct_side_exit {
                self.emit_fast_tlb_addr_side_exit(slot, !is_load, total_bytes, true, pc);
                self.fb.local_tee(l_host);
                if is_load {
                    match scale {
                        2 => {
                            self.fb.i64_load32_u(0, 0);
                            self.emit_write_v_scalar_u64(rt);
                            self.fb.local_get(l_host);
                            self.fb.i64_load32_u(0, 4);
                            self.emit_write_v_scalar_u64(rt2);
                        }
                        3 => {
                            self.fb.i64_load(0, 0);
                            self.emit_write_v_scalar_u64(rt);
                            self.fb.local_get(l_host);
                            self.fb.i64_load(0, 8);
                            self.emit_write_v_scalar_u64(rt2);
                        }
                        4 => {
                            if self.opts.enable_simd {
                                self.fb.v128_load(0, 0);
                                self.emit_write_v128(rt);
                                self.fb.local_get(l_host);
                                self.fb.v128_load(0, 16);
                                self.emit_write_v128(rt2);
                            } else {
                                self.fb.drop();
                                for (idx, reg) in [(0u32, rt), (16u32, rt2)] {
                                    self.fb.local_get(self.l_cpu);
                                    self.fb.local_get(l_host);
                                    self.fb.i64_load(0, idx);
                                    self.fb.i64_store(3, off_v(reg));
                                    self.fb.local_get(self.l_cpu);
                                    self.fb.local_get(l_host);
                                    self.fb.i64_load(0, idx + 8);
                                    self.fb.i64_store(3, off_v(reg) + 8);
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                } else {
                    match scale {
                        2 => {
                            self.emit_read_v_scalar_u64(rt);
                            self.fb.i64_store32(0, 0);
                            self.fb.local_get(l_host);
                            self.emit_read_v_scalar_u64(rt2);
                            self.fb.i64_store32(0, 4);
                        }
                        3 => {
                            self.emit_read_v_scalar_u64(rt);
                            self.fb.i64_store(0, 0);
                            self.fb.local_get(l_host);
                            self.emit_read_v_scalar_u64(rt2);
                            self.fb.i64_store(0, 8);
                        }
                        4 => {
                            if self.opts.enable_simd {
                                self.emit_read_v128(rt);
                                self.fb.v128_store(0, 0);
                                self.fb.local_get(l_host);
                                self.emit_read_v128(rt2);
                                self.fb.v128_store(0, 16);
                            } else {
                                self.fb.drop();
                                for (idx, reg) in [(0u32, rt), (16u32, rt2)] {
                                    self.fb.local_get(l_host);
                                    self.fb.local_get(self.l_cpu);
                                    self.fb.i64_load(3, off_v(reg));
                                    self.fb.i64_store(0, idx);
                                    self.fb.local_get(l_host);
                                    self.fb.local_get(self.l_cpu);
                                    self.fb.i64_load(3, off_v(reg) + 8);
                                    self.fb.i64_store(0, idx + 8);
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                }
                if wb {
                    self.fb.local_get(self.l_t64_a);
                    self.fb.i64_const(offset as i64);
                    self.fb.i64_add();
                    self.emit_write_gpr_sp(rn);
                }
                return true;
            }
            // Materialize lazy flags BEFORE the fast/slow branch so `emit_interp_fallback_inline`
            // (which calls `emit_load_promoted_state()`) never leaves fast path with stale `l_nzcv`!
            self.emit_materialize_lazy_flags();
            if is_load {
                self.emit_fast_tlb_lookup(slot, false, total_bytes);
                self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
                match scale {
                    2 => {
                        self.fb.local_get(l_host);
                        self.fb.i64_load32_u(0, 0);
                        self.emit_write_v_scalar_u64(rt);
                        self.fb.local_get(l_host);
                        self.fb.i64_load32_u(0, 4);
                        self.emit_write_v_scalar_u64(rt2);
                    }
                    3 => {
                        self.fb.local_get(l_host);
                        self.fb.i64_load(0, 0);
                        self.emit_write_v_scalar_u64(rt);
                        self.fb.local_get(l_host);
                        self.fb.i64_load(0, 8);
                        self.emit_write_v_scalar_u64(rt2);
                    }
                    4 => {
                        if self.opts.enable_simd {
                            self.fb.local_get(l_host);
                            self.fb.v128_load(0, 0);
                            self.emit_write_v128(rt);
                            self.fb.local_get(l_host);
                            self.fb.v128_load(0, 16);
                            self.emit_write_v128(rt2);
                        } else {
                            for (idx, reg) in [(0u32, rt), (16u32, rt2)] {
                                self.fb.local_get(self.l_cpu);
                                self.fb.local_get(l_host);
                                self.fb.i64_load(0, idx);
                                self.fb.i64_store(3, off_v(reg));
                                self.fb.local_get(self.l_cpu);
                                self.fb.local_get(l_host);
                                self.fb.i64_load(0, idx + 8);
                                self.fb.i64_store(3, off_v(reg) + 8);
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                if wb {
                    self.fb.local_get(self.l_t64_a);
                    self.fb.i64_const(offset as i64);
                    self.fb.i64_add();
                    self.emit_write_gpr_sp(rn);
                }
                self.fb.else_();
                self.emit_interp_fallback_inline(pc);
                self.pop_end();
            } else {
                // SIMD STP
                self.emit_fast_tlb_lookup(slot, true, total_bytes);
                self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
                match scale {
                    2 => {
                        self.fb.local_get(l_host);
                        self.emit_read_v_scalar_u64(rt);
                        self.fb.i64_store32(0, 0);
                        self.fb.local_get(l_host);
                        self.emit_read_v_scalar_u64(rt2);
                        self.fb.i64_store32(0, 4);
                    }
                    3 => {
                        self.fb.local_get(l_host);
                        self.emit_read_v_scalar_u64(rt);
                        self.fb.i64_store(0, 0);
                        self.fb.local_get(l_host);
                        self.emit_read_v_scalar_u64(rt2);
                        self.fb.i64_store(0, 8);
                    }
                    4 => {
                        if self.opts.enable_simd {
                            self.fb.local_get(l_host);
                            self.emit_read_v128(rt);
                            self.fb.v128_store(0, 0);
                            self.fb.local_get(l_host);
                            self.emit_read_v128(rt2);
                            self.fb.v128_store(0, 16);
                        } else {
                            for (idx, reg) in [(0u32, rt), (16u32, rt2)] {
                                self.fb.local_get(l_host);
                                self.fb.local_get(self.l_cpu);
                                self.fb.i64_load(3, off_v(reg));
                                self.fb.i64_store(0, idx);
                                self.fb.local_get(l_host);
                                self.fb.local_get(self.l_cpu);
                                self.fb.i64_load(3, off_v(reg) + 8);
                                self.fb.i64_store(0, idx + 8);
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                if wb {
                    self.fb.local_get(self.l_t64_a);
                    self.fb.i64_const(offset as i64);
                    self.fb.i64_add();
                    self.emit_write_gpr_sp(rn);
                }
                self.fb.else_();
                self.emit_interp_fallback_inline(pc);
                self.pop_end();
            }
            return true;
        }

        // Integer LDP / STP / LDPSW / LDNP / STNP
        if is_load {
            if direct_side_exit {
                self.emit_fast_tlb_addr_side_exit(slot, false, total_bytes, true, pc);
                self.fb.local_tee(l_host);
                if scale == 2 {
                    if opc == 1 { self.fb.i64_load32_s(0, 0); } else { self.fb.i64_load32_u(0, 0); }
                } else {
                    self.fb.i64_load(0, 0);
                }
                if !wb && rt != rt2 {
                    self.emit_write_gpr(rt);
                    self.fb.local_get(l_host);
                    if scale == 2 {
                        if opc == 1 { self.fb.i64_load32_s(0, 4); } else { self.fb.i64_load32_u(0, 4); }
                    } else {
                        self.fb.i64_load(0, 8);
                    }
                    self.emit_write_gpr(rt2);
                } else {
                    self.fb.local_set(self.l_t64_b);
                    self.fb.local_get(l_host);
                    if scale == 2 {
                        if opc == 1 { self.fb.i64_load32_s(0, 4); } else { self.fb.i64_load32_u(0, 4); }
                    } else {
                        self.fb.i64_load(0, 8);
                    }
                    self.fb.local_set(self.l_t64_c);
                    if wb {
                        self.fb.local_get(self.l_t64_a);
                        self.fb.i64_const(offset as i64);
                        self.fb.i64_add();
                        self.emit_write_gpr_sp(rn);
                    }
                    self.fb.local_get(self.l_t64_b);
                    self.emit_write_gpr(rt);
                    self.fb.local_get(self.l_t64_c);
                    self.emit_write_gpr(rt2);
                }
                return true;
            }
            self.emit_fast_tlb_lookup(slot, false, total_bytes);
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
            self.fb.local_get(l_host);
            if scale == 2 {
                if opc == 1 { self.fb.i64_load32_s(0, 0); } else { self.fb.i64_load32_u(0, 0); }
            } else {
                self.fb.i64_load(0, 0);
            }
            self.fb.local_set(self.l_t64_b);

            self.fb.local_get(l_host);
            if scale == 2 {
                if opc == 1 { self.fb.i64_load32_s(0, 4); } else { self.fb.i64_load32_u(0, 4); }
            } else {
                self.fb.i64_load(0, 8);
            }
            self.fb.local_set(self.l_t64_c);
            self.fb.else_();
            if self.opts.side_exit_slow_mem {
                self.emit_br_slow_mem_exit(pc);
            } else {
                // Slow path (TLB miss, MMIO, or pair straddling a page boundary):
                // Load both halves directly via jit_slow_load; writeback only after both succeed!
                self.emit_slow_load_scalar_u_direct(dbytes, pc);
                if scale == 2 && opc == 1 {
                    self.fb.i64_extend32_s();
                }
                self.fb.local_set(self.l_t64_b);
                self.fb.local_get(l_va);
                self.fb.i64_const(dbytes as i64);
                self.fb.i64_add();
                self.fb.local_set(l_va);
                self.emit_slow_load_scalar_u_direct(dbytes, pc);
                if scale == 2 && opc == 1 {
                    self.fb.i64_extend32_s();
                }
                self.fb.local_set(self.l_t64_c);
            }
            self.pop_end();
            // Emit register writes AFTER the join so `detach_lazy_if_uses` runs unconditionally on both paths!
            // Exact arm64-core order: wb first, then rt, then rt2.
            if wb {
                self.fb.local_get(self.l_t64_a);
                self.fb.i64_const(offset as i64);
                self.fb.i64_add();
                self.emit_write_gpr_sp(rn);
            }
            self.fb.local_get(self.l_t64_b);
            self.emit_write_gpr(rt);
            self.fb.local_get(self.l_t64_c);
            self.emit_write_gpr(rt2);
        } else {
            // Integer STP / STNP
            if direct_side_exit {
                self.emit_fast_tlb_addr_side_exit(slot, true, total_bytes, true, pc);
                self.fb.local_tee(l_host);
                self.emit_read_gpr(rt);
                if scale == 2 { self.fb.i64_store32(0, 0); } else { self.fb.i64_store(0, 0); }
                self.fb.local_get(l_host);
                self.emit_read_gpr(rt2);
                if scale == 2 { self.fb.i64_store32(0, 4); } else { self.fb.i64_store(0, 8); }
                if wb {
                    self.fb.local_get(self.l_t64_a);
                    self.fb.i64_const(offset as i64);
                    self.fb.i64_add();
                    self.emit_write_gpr_sp(rn);
                }
                return true;
            }
            self.emit_read_gpr(rt);
            self.fb.local_set(self.l_t64_b);
            self.emit_read_gpr(rt2);
            self.fb.local_set(self.l_t64_c);

            self.emit_fast_tlb_lookup(slot, true, total_bytes);
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
            self.fb.local_get(l_host);
            self.fb.local_get(self.l_t64_b);
            if scale == 2 { self.fb.i64_store32(0, 0); } else { self.fb.i64_store(0, 0); }
            self.fb.local_get(l_host);
            self.fb.local_get(self.l_t64_c);
            if scale == 2 { self.fb.i64_store32(0, 4); } else { self.fb.i64_store(0, 8); }
            self.fb.else_();
            if self.opts.side_exit_slow_mem {
                self.emit_br_slow_mem_exit(pc);
            } else {
                self.emit_slow_store_scalar_direct(dbytes, self.l_t64_b, pc);
                self.fb.local_get(l_va);
                self.fb.i64_const(dbytes as i64);
                self.fb.i64_add();
                self.fb.local_set(l_va);
                self.emit_slow_store_scalar_direct(dbytes, self.l_t64_c, pc);
            }
            self.pop_end();
            if wb {
                self.fb.local_get(self.l_t64_a);
                self.fb.i64_const(offset as i64);
                self.fb.i64_add();
                self.emit_write_gpr_sp(rn);
            }
        }
        true
    }

    fn compile_ldst_reg(&mut self, blk: &BasicBlock, idx: usize, insn: u32, pc: u64) -> bool {
        let size = (insn >> 30) & 3;
        let is_simd = ((insn >> 26) & 1) != 0;
        let is_uimm = ((insn >> 24) & 1) != 0;
        let opc = (insn >> 22) & 3;
        let rn = (insn >> 5) & 0x1F;
        let rt = insn & 0x1F;
        let slot = Self::base_slot_for_reg(rn);
        let l_va = self.l_va.unwrap();

        // LDAPR (ARMv8.3-RCPC)
        if !is_simd && !is_uimm && (insn & 0x3FFF_FC00) == 0x38BF_C000 {
            let bytes = 1u32 << size;
            if self.opts.smp {
                if self.opts.shared_memory_max_pages.is_none() {
                    return false;
                }
                let l_host = self.l_host_addr.unwrap();
                self.emit_read_gpr_sp(rn);
                self.fb.local_set(l_va);
                self.emit_materialize_lazy_flags();
                self.emit_fast_tlb_lookup(slot, false, bytes);
                if bytes > 1 {
                    self.fb.local_get(l_host);
                    self.fb.i32_const((bytes - 1) as i32);
                    self.fb.i32_and();
                    self.fb.i32_eqz();
                    self.fb.i32_and();
                }
                self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
                self.fb.local_get(l_host);
                match bytes {
                    1 => {
                        self.fb.i32_atomic_load8_u(0);
                        self.fb.i64_extend_i32_u();
                    }
                    2 => {
                        self.fb.i32_atomic_load16_u(0);
                        self.fb.i64_extend_i32_u();
                    }
                    4 => {
                        self.fb.i32_atomic_load(0);
                        self.fb.i64_extend_i32_u();
                    }
                    _ => self.fb.i64_atomic_load(0),
                }
                self.emit_write_gpr(rt);
                self.fb.else_();
                self.emit_interp_fallback_inline(pc);
                self.pop_end();
                return true;
            }
            self.emit_read_gpr_sp(rn);
            self.fb.local_set(l_va);
            self.emit_load_scalar_u(slot, bytes, pc);
            self.emit_write_gpr(rt);
            return true;
        }

        // LSE Atomics (`SWP`, `LDADD`, `LDCLR`, `LDEOR`, `LDSET`, `LDSMAX`, `LDSMIN`, `LDUMAX`, `LDUMIN`)
        if !is_simd && !is_uimm && ((insn >> 21) & 1) != 0 && ((insn >> 10) & 3) == 0 {
            return self.compile_lse_atomic(insn, pc);
        }

        if is_simd && self.opts.fp_trapped {
            return false;
        }

        let scale = if is_simd && (opc & 2) != 0 {
            if size != 0 {
                return false;
            }
            4u32 // 128-bit Q
        } else {
            size
        };

        // PRFM -> NOP
        if !is_simd && size == 3 && opc == 2 && (is_uimm || ((insn >> 21) & 1) != 0 || ((insn >> 10) & 3) == 0) {
            return true;
        }

        // Reject unprivileged LDTR/STTR (fallback to jit_interp_one for exact EL0 perm check!)
        if !is_uimm && ((insn >> 21) & 1) == 0 && ((insn >> 10) & 3) == 2 {
            return false;
        }
        // Reject invalid reg-offset sub-encoding
        if !is_uimm && ((insn >> 21) & 1) != 0 && ((insn >> 10) & 3) != 2 {
            return false;
        }
        if !is_simd && opc != 0 && !matches!((size, opc), (_, 1) | (0, 2) | (0, 3) | (1, 2) | (1, 3) | (2, 2)) {
            return false;
        }

        // Fast intra-block same-base memarg folding for non-writeback immediate LDR/STR/LDUR/STUR!
        let direct_side_exit = self.opts.side_exit_slow_mem && !self.opts.enable_tlb_refill;
        let const_no_wb_off: Option<i64> = if is_uimm {
            Some((((insn >> 10) & 0xFFF) as i64) << scale)
        } else if ((insn >> 21) & 1) == 0 && ((insn >> 10) & 3) == 0 {
            Some(sign_extend(((insn >> 12) & 0x1FF) as u64, 9) as i64)
        } else {
            None
        };
        if direct_side_exit {
            if let Some(off_i64) = const_no_wb_off {
                let is_write = if is_simd { (opc & 1) == 0 } else { opc == 0 };
                let bytes = 1u32 << scale;
                let mem_off = if let Some(delta) = self.try_emit_anchored_addr(rn, off_i64, is_write, bytes, pc) {
                    delta
                } else {
                    self.emit_read_gpr_sp(rn);
                    if off_i64 != 0 {
                        self.fb.i64_const(off_i64);
                        self.fb.i64_add();
                    }
                    self.fb.local_set(l_va);
                    self.emit_fast_tlb_addr_side_exit(slot, is_write, bytes, true, pc);
                    if Self::has_same_base_mem_ahead(blk, idx, rn, off_i64, is_write) {
                        self.fb.local_tee(self.l_host_addr.unwrap());
                        self.block_mem_anchor = Some(BlockMemAnchor {
                            rn,
                            rn_local: self.gpr_locals[rn as usize],
                            base_off: off_i64,
                            is_write,
                        });
                    }
                    0u32
                };

                if is_simd {
                    if !is_write {
                        if scale == 4 {
                            if self.opts.enable_simd {
                                self.fb.v128_load(0, mem_off);
                                self.emit_write_v128(rt);
                            } else {
                                let l_host = self.l_host_addr.unwrap();
                                self.fb.local_set(l_host);
                                self.fb.local_get(self.l_cpu);
                                self.fb.local_get(l_host);
                                self.fb.i64_load(0, mem_off);
                                self.fb.i64_store(3, off_v(rt));
                                self.fb.local_get(self.l_cpu);
                                self.fb.local_get(l_host);
                                self.fb.i64_load(0, mem_off + 8);
                                self.fb.i64_store(3, off_v(rt) + 8);
                            }
                        } else {
                            match bytes {
                                1 => self.fb.i64_load8_u(mem_off),
                                2 => self.fb.i64_load16_u(0, mem_off),
                                4 => self.fb.i64_load32_u(0, mem_off),
                                _ => self.fb.i64_load(0, mem_off),
                            }
                            self.emit_write_v_scalar_u64(rt);
                        }
                    } else if scale == 4 {
                        if self.opts.enable_simd {
                            self.emit_read_v128(rt);
                            self.fb.v128_store(0, mem_off);
                        } else {
                            let l_host = self.l_host_addr.unwrap();
                            self.fb.local_set(l_host);
                            self.fb.local_get(l_host);
                            self.fb.local_get(self.l_cpu);
                            self.fb.i64_load(3, off_v(rt));
                            self.fb.i64_store(0, mem_off);
                            self.fb.local_get(l_host);
                            self.fb.local_get(self.l_cpu);
                            self.fb.i64_load(3, off_v(rt) + 8);
                            self.fb.i64_store(0, mem_off + 8);
                        }
                    } else {
                        self.emit_read_v_scalar_u64(rt);
                        match bytes {
                            1 => self.fb.i64_store8(mem_off),
                            2 => self.fb.i64_store16(0, mem_off),
                            4 => self.fb.i64_store32(0, mem_off),
                            _ => self.fb.i64_store(0, mem_off),
                        }
                    }
                    return true;
                }

                if is_write {
                    self.emit_read_gpr(rt);
                    match bytes {
                        1 => self.fb.i64_store8(mem_off),
                        2 => self.fb.i64_store16(0, mem_off),
                        4 => self.fb.i64_store32(0, mem_off),
                        _ => self.fb.i64_store(0, mem_off),
                    }
                } else {
                    match bytes {
                        1 => self.fb.i64_load8_u(mem_off),
                        2 => self.fb.i64_load16_u(0, mem_off),
                        4 => self.fb.i64_load32_u(0, mem_off),
                        _ => self.fb.i64_load(0, mem_off),
                    }
                    self.apply_load_sign_ext(size, opc);
                    self.emit_write_gpr(rt);
                }
                return true;
            }
        }

        // Compute effective address -> `l_va`, optional writeback address -> `l_t64_a`.
        let mut has_wb = false;
        self.emit_read_gpr_sp(rn);
        if is_uimm {
            let imm12 = ((insn >> 10) & 0xFFF) as u64;
            let off = imm12 << scale;
            if off != 0 {
                self.fb.i64_const(off as i64);
                self.fb.i64_add();
            }
            self.fb.local_set(l_va);
        } else if ((insn >> 21) & 1) != 0 {
            // Register offset
            let rm = (insn >> 16) & 0x1F;
            let option = (insn >> 13) & 7;
            let s_bit = (insn >> 12) & 1;
            let shift = if s_bit != 0 { scale } else { 0 };
            self.emit_extend_reg(rm, option, shift, true);
            self.fb.i64_add();
            self.fb.local_set(l_va);
        } else {
            let imm9 = ((insn >> 12) & 0x1FF) as u64;
            let off = sign_extend(imm9, 9);
            match (insn >> 10) & 3 {
                0b00 => {
                    // LDUR / STUR
                    if off != 0 {
                        self.fb.i64_const(off as i64);
                        self.fb.i64_add();
                    }
                    self.fb.local_set(l_va);
                }
                0b01 => {
                    // Post-indexed: addr = base, wb = base + off
                    has_wb = true;
                    self.fb.local_tee(l_va);
                    self.fb.i64_const(off as i64);
                    self.fb.i64_add();
                    self.fb.local_set(self.l_t64_a);
                }
                0b11 => {
                    // Pre-indexed: addr = base + off, wb = addr
                    has_wb = true;
                    if off != 0 {
                        self.fb.i64_const(off as i64);
                        self.fb.i64_add();
                    }
                    self.fb.local_tee(l_va);
                    self.fb.local_set(self.l_t64_a);
                }
                _ => return false,
            }
        }

        if is_simd {
            let is_load = (opc & 1) != 0;
            if is_load {
                if scale == 4 {
                    self.emit_load_v128(slot, rt, pc);
                } else {
                    self.emit_load_scalar_u(slot, 1u32 << scale, pc);
                    self.emit_write_v_scalar_u64(rt);
                }
                if has_wb {
                    self.fb.local_get(self.l_t64_a);
                    self.emit_write_gpr_sp(rn);
                }
            } else {
                if scale == 4 {
                    self.emit_store_v128(slot, rt, pc);
                } else if self.opts.side_exit_slow_mem && !self.opts.enable_tlb_refill {
                    let bytes = 1u32 << scale;
                    self.emit_fast_tlb_addr_side_exit(slot, true, bytes, true, pc);
                    self.emit_read_v_scalar_u64(rt);
                    match bytes {
                        1 => self.fb.i64_store8(0),
                        2 => self.fb.i64_store16(0, 0),
                        4 => self.fb.i64_store32(0, 0),
                        _ => self.fb.i64_store(0, 0),
                    }
                } else {
                    self.emit_read_v_scalar_u64(rt);
                    self.fb.local_set(self.l_t64_b);
                    self.emit_store_scalar(slot, 1u32 << scale, self.l_t64_b, pc);
                }
                if has_wb {
                    self.fb.local_get(self.l_t64_a);
                    self.emit_write_gpr_sp(rn);
                }
            }
            return true;
        }

        let bytes = 1u32 << size;
        if opc == 0 {
            // Store (read old rt before writeback!)
            if self.opts.side_exit_slow_mem && !self.opts.enable_tlb_refill {
                self.emit_fast_tlb_addr_side_exit(slot, true, bytes, true, pc);
                self.emit_read_gpr(rt);
                match bytes {
                    1 => self.fb.i64_store8(0),
                    2 => self.fb.i64_store16(0, 0),
                    4 => self.fb.i64_store32(0, 0),
                    _ => self.fb.i64_store(0, 0),
                }
            } else {
                self.emit_read_gpr(rt);
                self.fb.local_set(self.l_t64_b);
                self.emit_store_scalar(slot, bytes, self.l_t64_b, pc);
            }
            if has_wb {
                self.fb.local_get(self.l_t64_a);
                self.emit_write_gpr_sp(rn);
            }
        } else {
            // Load
            self.emit_load_scalar_u(slot, bytes, pc);
            self.apply_load_sign_ext(size, opc);
            if has_wb {
                self.fb.local_set(self.l_t64_b);
                self.fb.local_get(self.l_t64_a);
                self.emit_write_gpr_sp(rn);
                self.fb.local_get(self.l_t64_b);
            }
            self.emit_write_gpr(rt);
        }
        true
    }

    fn compile_lse_atomic(&mut self, insn: u32, pc: u64) -> bool {
        let size = (insn >> 30) & 3;
        let rs = (insn >> 16) & 0x1F;
        let o3 = (insn >> 15) & 1;
        let opc = (insn >> 12) & 7;
        let rn = (insn >> 5) & 0x1F;
        let rt = insn & 0x1F;
        if !(o3 == 0 || (o3 == 1 && opc == 0)) {
            return false;
        }
        let bytes = 1u32 << size;
        let bits = 8u32 << size;
        let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        let slot = Self::base_slot_for_reg(rn);
        let l_host = self.l_host_addr.unwrap();

        if self.opts.smp {
            if self.opts.shared_memory_max_pages.is_none() {
                return false;
            }
            // In SMP mode inline SWP and LDADD/LDCLR/LDEOR/LDSET via native Wasm atomic RMW;
            // keep signed/unsigned min/max (`opc = 4..=7`) on the exact interpreter slow path.
            if o3 == 0 && opc > 3 {
                return false;
            }
            self.emit_read_gpr_sp(rn);
            self.fb.local_set(self.l_va.unwrap());
            self.emit_materialize_lazy_flags();
            self.emit_fast_tlb_lookup(slot, true, bytes);
            if bytes > 1 {
                self.fb.local_get(l_host);
                self.fb.i32_const((bytes - 1) as i32);
                self.fb.i32_and();
                self.fb.i32_eqz();
                self.fb.i32_and();
            }
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
            self.fb.local_get(l_host);
            self.emit_read_gpr(rs);
            if o3 == 0 && opc == 1 {
                // LDCLR: old & !rs
                self.fb.i64_const(-1);
                self.fb.i64_xor();
            }
            if bytes <= 4 {
                self.fb.i32_wrap_i64();
            }
            match (o3, opc, bytes) {
                (1, 0, 1) => { self.fb.i32_atomic_rmw8_xchg_u(0); self.fb.i64_extend_i32_u(); }
                (1, 0, 2) => { self.fb.i32_atomic_rmw16_xchg_u(0); self.fb.i64_extend_i32_u(); }
                (1, 0, 4) => { self.fb.i32_atomic_rmw_xchg(0); self.fb.i64_extend_i32_u(); }
                (1, 0, _) => self.fb.i64_atomic_rmw_xchg(0),
                (0, 0, 1) => { self.fb.i32_atomic_rmw8_add_u(0); self.fb.i64_extend_i32_u(); }
                (0, 0, 2) => { self.fb.i32_atomic_rmw16_add_u(0); self.fb.i64_extend_i32_u(); }
                (0, 0, 4) => { self.fb.i32_atomic_rmw_add(0); self.fb.i64_extend_i32_u(); }
                (0, 0, _) => self.fb.i64_atomic_rmw_add(0),
                (0, 1, 1) => { self.fb.i32_atomic_rmw8_and_u(0); self.fb.i64_extend_i32_u(); }
                (0, 1, 2) => { self.fb.i32_atomic_rmw16_and_u(0); self.fb.i64_extend_i32_u(); }
                (0, 1, 4) => { self.fb.i32_atomic_rmw_and(0); self.fb.i64_extend_i32_u(); }
                (0, 1, _) => self.fb.i64_atomic_rmw_and(0),
                (0, 2, 1) => { self.fb.i32_atomic_rmw8_xor_u(0); self.fb.i64_extend_i32_u(); }
                (0, 2, 2) => { self.fb.i32_atomic_rmw16_xor_u(0); self.fb.i64_extend_i32_u(); }
                (0, 2, 4) => { self.fb.i32_atomic_rmw_xor(0); self.fb.i64_extend_i32_u(); }
                (0, 2, _) => self.fb.i64_atomic_rmw_xor(0),
                (0, 3, 1) => { self.fb.i32_atomic_rmw8_or_u(0); self.fb.i64_extend_i32_u(); }
                (0, 3, 2) => { self.fb.i32_atomic_rmw16_or_u(0); self.fb.i64_extend_i32_u(); }
                (0, 3, 4) => { self.fb.i32_atomic_rmw_or(0); self.fb.i64_extend_i32_u(); }
                (0, 3, _) => self.fb.i64_atomic_rmw_or(0),
                _ => unreachable!(),
            }
            self.emit_write_gpr(rt);
            self.emit_smp_wake_wfe_waiters();
            self.fb.else_();
            self.emit_interp_fallback_inline(pc);
            self.pop_end();
            return true;
        }

        self.emit_read_gpr_sp(rn);
        self.fb.local_set(self.l_va.unwrap());

        self.emit_materialize_lazy_flags();
        self.emit_fast_tlb_lookup(slot, true, bytes);
        self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);

        // old -> l_t64_a
        self.fb.local_get(l_host);
        match bytes {
            1 => self.fb.i64_load8_u(0),
            2 => self.fb.i64_load16_u(0, 0),
            4 => self.fb.i64_load32_u(0, 0),
            _ => self.fb.i64_load(0, 0),
        }
        self.fb.local_set(self.l_t64_a);

        // operand & mask -> l_t64_b
        self.emit_read_gpr(rs);
        if bits < 64 {
            self.fb.i64_const(mask as i64);
            self.fb.i64_and();
        }
        self.fb.local_set(self.l_t64_b);

        // Compute new_val and store to [l_host]
        self.fb.local_get(l_host);
        if o3 == 1 && opc == 0 {
            // SWP
            self.fb.local_get(self.l_t64_b);
        } else {
            match opc {
                0 => {
                    // LDADD
                    self.fb.local_get(self.l_t64_a);
                    self.fb.local_get(self.l_t64_b);
                    self.fb.i64_add();
                }
                1 => {
                    // LDCLR: a & !b
                    self.fb.local_get(self.l_t64_a);
                    self.fb.local_get(self.l_t64_b);
                    self.fb.i64_const(-1);
                    self.fb.i64_xor();
                    self.fb.i64_and();
                }
                2 => {
                    // LDEOR
                    self.fb.local_get(self.l_t64_a);
                    self.fb.local_get(self.l_t64_b);
                    self.fb.i64_xor();
                }
                3 => {
                    // LDSET
                    self.fb.local_get(self.l_t64_a);
                    self.fb.local_get(self.l_t64_b);
                    self.fb.i64_or();
                }
                4 | 5 => {
                    // LDSMAX (4) / LDSMIN (5)
                    self.fb.local_get(self.l_t64_a);
                    match bytes {
                        1 => self.fb.i64_extend8_s(),
                        2 => self.fb.i64_extend16_s(),
                        4 => self.fb.i64_extend32_s(),
                        _ => {}
                    }
                    self.fb.local_tee(self.l_t64_c);
                    self.fb.local_get(self.l_t64_b);
                    match bytes {
                        1 => self.fb.i64_extend8_s(),
                        2 => self.fb.i64_extend16_s(),
                        4 => self.fb.i64_extend32_s(),
                        _ => {}
                    }
                    self.fb.local_tee(self.l_t64_d);
                    self.fb.local_get(self.l_t64_c);
                    self.fb.local_get(self.l_t64_d);
                    if opc == 4 { self.fb.i64_gt_s(); } else { self.fb.i64_lt_s(); }
                    self.fb.select();
                }
                _ => {
                    // LDUMAX (6) / LDUMIN (7)
                    self.fb.local_get(self.l_t64_a);
                    self.fb.local_get(self.l_t64_b);
                    self.fb.local_get(self.l_t64_a);
                    self.fb.local_get(self.l_t64_b);
                    if opc == 6 { self.fb.i64_gt_u(); } else { self.fb.i64_lt_u(); }
                    self.fb.select();
                }
            }
        }
        match bytes {
            1 => self.fb.i64_store8(0),
            2 => self.fb.i64_store16(0, 0),
            4 => self.fb.i64_store32(0, 0),
            _ => self.fb.i64_store(0, 0),
        }
        self.fb.local_get(self.l_t64_a);
        self.emit_write_gpr(rt);

        self.fb.else_();
        self.emit_interp_fallback_inline(pc);
        self.pop_end();
        true
    }

    /// AdvSIMD `LD1`/`ST1` multiple structures (`selem == 1`, 1..4 regs, Q=0/1, with/without post-index).
    fn compile_simd_ldst_struct(&mut self, insn: u32, pc: u64) -> bool {
        if self.opts.fp_trapped {
            return false;
        }
        let q = ((insn >> 30) & 1) != 0;
        let is_single = ((insn >> 24) & 1) != 0;
        let is_post = ((insn >> 23) & 1) != 0;
        let is_load = ((insn >> 22) & 1) != 0;
        let rm = (insn >> 16) & 0x1F;
        let rn = (insn >> 5) & 0x1F;
        let rt = insn & 0x1F;

        if is_single || ((insn >> 21) & 1) != 0 {
            return false;
        }
        let opcode = (insn >> 12) & 0xF;
        let nregs: u32 = match opcode {
            0b0111 => 1,
            0b1010 => 2,
            0b0110 => 3,
            0b0010 => 4,
            _ => return false, // LD2/LD3/LD4 interleaved -> jit_interp_one
        };
        let datasize = if q { 16u32 } else { 8u32 };
        let total_bytes = nregs * datasize;
        let slot = Self::base_slot_for_reg(rn);
        let l_va = self.l_va.unwrap();
        let l_host = self.l_host_addr.unwrap();

        self.emit_read_gpr_sp(rn);
        self.fb.local_tee(self.l_t64_a);
        self.fb.local_set(l_va);

        self.emit_materialize_lazy_flags();
        self.emit_fast_tlb_lookup(slot, !is_load, total_bytes);
        self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
        for r in 0..nregs {
            let vreg = (rt + r) & 31;
            let byte_off = r * datasize;
            if is_load {
                if q {
                    if self.opts.enable_simd {
                        self.fb.local_get(l_host);
                        self.fb.v128_load(0, byte_off);
                        self.emit_write_v128(vreg);
                    } else {
                        self.fb.local_get(self.l_cpu);
                        self.fb.local_get(l_host);
                        self.fb.i64_load(0, byte_off);
                        self.fb.i64_store(3, off_v(vreg));
                        self.fb.local_get(self.l_cpu);
                        self.fb.local_get(l_host);
                        self.fb.i64_load(0, byte_off + 8);
                        self.fb.i64_store(3, off_v(vreg) + 8);
                    }
                } else {
                    self.fb.local_get(l_host);
                    self.fb.i64_load(0, byte_off);
                    self.emit_write_v_scalar_u64(vreg);
                }
            } else if q {
                if self.opts.enable_simd {
                    self.fb.local_get(l_host);
                    self.emit_read_v128(vreg);
                    self.fb.v128_store(0, byte_off);
                } else {
                    self.fb.local_get(l_host);
                    self.fb.local_get(self.l_cpu);
                    self.fb.i64_load(3, off_v(vreg));
                    self.fb.i64_store(0, byte_off);
                    self.fb.local_get(l_host);
                    self.fb.local_get(self.l_cpu);
                    self.fb.i64_load(3, off_v(vreg) + 8);
                    self.fb.i64_store(0, byte_off + 8);
                }
            } else {
                self.fb.local_get(l_host);
                self.emit_read_v_scalar_u64(vreg);
                self.fb.i64_store(0, byte_off);
            }
        }
        if is_post {
            self.fb.local_get(self.l_t64_a);
            if rm == 31 {
                self.fb.i64_const(total_bytes as i64);
            } else {
                self.emit_read_gpr(rm);
            }
            self.fb.i64_add();
            self.emit_write_gpr_sp(rn);
        }
        self.fb.else_();
        self.emit_interp_fallback_inline(pc);
        self.pop_end();
        true
    }
}
