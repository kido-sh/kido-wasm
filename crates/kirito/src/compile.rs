//! Main ARM64-to-WebAssembly superblock page compiler.
//!
//! Lowers an analyzed `PageCfg` into a complete, self-contained WebAssembly 2.0 binary module
//! implementing the shared `kido-kirito` ABI contract.

use crate::abi::*;
use crate::cfg::{
    build_page_cfg_with_opts, build_region_cfg_with_opts, is_clrex, is_dc_zva, is_dmb, is_dsb,
    is_mrs_cntvct_or_cntpct, is_mrs_daif, is_mrs_fpcr, is_mrs_fpsr, is_mrs_tpidr_el1,
    is_mrs_tpidrro_el0, is_msr_daifset, is_pauth_1src_insn, is_pauth_hint, is_pure_nop_sys_ex,
    is_sev, BasicBlock, BlockTerm, CfgOptions, PageCfg,
};
use crate::decode::{decode_bitmasks, sign_extend};
pub(crate) use crate::flags::{eval_const_nzcv, LazyFlags};
pub(crate) use crate::mem::{BaseCacheLocals, BlockMemAnchor};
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
    /// If true, architectural `FEAT_PAuth` is active and PAC/AUT/XPAC/LDRAA/BRAA*/RETAA*
    /// instructions must delegate to `jit_interp_one` instead of folding as pass-through NOPs.
    pub pauth_enabled: bool,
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
    /// with the shared flag (`0x03` / `0x07`, min=1, max=`max_pages`).
    pub shared_memory_max_pages: Option<u32>,
    /// Emit WebAssembly Memory64 (`i64` linear memory addresses + `table64` indirect function table).
    pub memory64: bool,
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
            pauth_enabled: false,
            enable_base_cache: true,
            enable_structured_loops: true,
            side_exit_slow_mem: false,
            enable_tlb_refill: false,
            enable_branch_hints: true,
            enable_relaxed_simd: false,
            enable_wide_arithmetic: false,
            smp: false,
            shared_memory_max_pages: None,
            memory64: false,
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
    pub num_pauth_nops: usize,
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

#[derive(Clone, Copy)]
pub(crate) struct PicGlobals {
    pub epoch: u32,
    pub va0: u32,
    pub slot0: u32,
    pub va1: u32,
    pub slot1: u32,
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
    pub fn_sha256h: Option<u32>,
    pub fn_sha256su0: Option<u32>,
    pub fn_sha256su1: Option<u32>,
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
    pub l_v128_c: Option<u32>,
    pub l_v128_d: Option<u32>,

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
    // Epilogue liveness tracking (unused epilogue blocks emit 1-byte `unreachable`)
    pub used_slow_mem_exit: bool,
    pub used_fault_exit: bool,
    pub used_budget_exit: bool,
    pub used_tail_call_exit: bool,
    pub tail_call_needs_budget_check: bool,
    // Share ONE `$TailCallExit` flush + `jit_chain` probe across `>= 2` PIC sites
    pub use_shared_pic_tail_call: bool,
}

/// Evaluate ARM64 condition `cond` (`0..15`) against a compile-time 4-bit `nzcv_imm` (`N=bit3, Z=bit2, C=bit1, V=bit0`).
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

    let cfg = build_page_cfg_with_opts(
        code,
        opts.base_va,
        opts.page_size,
        &opts.entry_offsets,
        CfgOptions {
            max_blocks: opts.max_blocks.max(1),
            max_insns_per_block: opts.max_insns_per_block.max(1),
            enable_simd: opts.enable_simd,
            fp_trapped: opts.fp_trapped,
            enable_structured_loops: opts.enable_structured_loops,
            pauth_enabled: opts.pauth_enabled,
        },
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
    let cfg = build_region_cfg_with_opts(
        opts.base_va,
        opts.page_size,
        &opts.entry_offsets,
        CfgOptions {
            max_blocks: opts.max_blocks.max(1),
            max_insns_per_block: opts.max_insns_per_block.max(1),
            enable_simd: opts.enable_simd,
            fp_trapped: opts.fp_trapped,
            enable_structured_loops: opts.enable_structured_loops,
            pauth_enabled: opts.pauth_enabled,
        },
        fetch_insn,
    );
    compile_from_cfg(cfg, opts)
}

fn compile_from_cfg(cfg: PageCfg, opts: &CompileOptions) -> Result<CompiledPage, CompileError> {

    if cfg.blocks.is_empty() {
        return Err(CompileError::NoReachableBlocks);
    }

    let mut mb = ModuleBuilder::new();

    // Register shared ABI function types (`i32` host pointers on wasm32, `i64` on wasm64).
    let ptr_ty = if opts.memory64 { ValType::I64 } else { ValType::I32 };
    let ty_run = mb.add_type(&[ptr_ty, ValType::I32], &[ValType::I32]);
    let ty_slow_load = mb.add_type(&[ptr_ty, ValType::I64, ValType::I32], &[ValType::I64]);
    let ty_slow_store = mb.add_type(
        &[ptr_ty, ValType::I64, ValType::I64, ValType::I32],
        &[ValType::I32],
    );
    let ty_slow_v128 = mb.add_type(&[ptr_ty, ValType::I64, ValType::I32], &[ValType::I32]);
    let ty_interp_dc = mb.add_type(&[ptr_ty, ValType::I64], &[ValType::I32]);
    let ty_tlb_refill = mb.add_type(&[ptr_ty, ValType::I64, ValType::I32], &[ptr_ty]);

    // Register ABI imports (`env`).
    if opts.memory64 {
        if let Some(max_pages) = opts.shared_memory_max_pages {
            mb.import_memory64_shared("env", "memory", 1, u64::from(max_pages.max(1)));
        } else {
            mb.import_memory64("env", "memory", 1, None);
        }
        mb.import_table64("env", "jit_table", ValType::FuncRef, 0, None);
    } else {
        if let Some(max_pages) = opts.shared_memory_max_pages {
            mb.import_memory_shared("env", "memory", 1, max_pages.max(1));
        } else {
            mb.import_memory("env", "memory", 1, None);
        }
        mb.import_table("env", "jit_table", ValType::FuncRef, 0, None);
    }
    let f0 = mb.import_func("env", "jit_slow_load", ty_slow_load);
    let f1 = mb.import_func("env", "jit_slow_store", ty_slow_store);
    let f2 = mb.import_func("env", "jit_slow_load_v128", ty_slow_v128);
    let f3 = mb.import_func("env", "jit_slow_store_v128", ty_slow_v128);
    let f4 = mb.import_func("env", "jit_interp_one", ty_interp_dc);
    let f5 = mb.import_func("env", "jit_dc_zva", ty_interp_dc);
    let f6 = mb.import_func("env", "jit_tlb_refill", ty_tlb_refill);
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
        let body = crate::crypto::build_crc32_helper();
        Some(mb.add_func(ty, body))
    } else {
        None
    };

    let (fn_sha256h, fn_sha256su0, fn_sha256su1) =
        if opts.enable_simd && !opts.fp_trapped && cfg.uses_sha256 {
            let ty_h = mb.add_type(
                &[ValType::V128, ValType::V128, ValType::V128, ValType::I32],
                &[ValType::V128],
            );
            let ty_su0 = mb.add_type(&[ValType::V128, ValType::V128], &[ValType::V128]);
            let ty_su1 = mb.add_type(
                &[ValType::V128, ValType::V128, ValType::V128],
                &[ValType::V128],
            );
            (
                Some(mb.add_func(ty_h, crate::crypto::build_sha256h_helper())),
                Some(mb.add_func(ty_su0, crate::crypto::build_sha256su0_helper())),
                Some(mb.add_func(ty_su1, crate::crypto::build_sha256su1_helper())),
            )
        } else {
            (None, None, None)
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
        fn_sha256h,
        fn_sha256su0,
        fn_sha256su1,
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
        fn_sha256h: Option<u32>,
        fn_sha256su0: Option<u32>,
        fn_sha256su1: Option<u32>,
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

        let l_nzcv = if cfg.uses_nzcv {
            Some(fb.add_local(ValType::I32))
        } else {
            None
        };
        let (l_fl_lhs, l_fl_rhs, l_fl_res, l_fl_f32_a, l_fl_f32_b, l_fl_f64_a, l_fl_f64_b) =
            if cfg.writes_nzcv {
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
                    Some(fb.add_local(ValType::I64)),
                    Some(fb.add_local(ValType::I64)),
                    Some(fb.add_local(ValType::I64)),
                    fa,
                    fb32,
                    da,
                    db,
                )
            } else {
                (None, None, None, None, None, None, None)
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

        let (l_v128_a, l_v128_b, l_v128_c, l_v128_d) = if opts.enable_simd && cfg.used_vregs != 0 {
            (
                Some(fb.add_local(ValType::V128)),
                Some(fb.add_local(ValType::V128)),
                Some(fb.add_local(ValType::V128)),
                Some(fb.add_local(ValType::V128)),
            )
        } else {
            (None, None, None, None)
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
            let ptr_ty = if opts.memory64 { ValType::I64 } else { ValType::I32 };
            let mk_pair = |fb: &mut FuncBuilder| BaseCacheLocals {
                page: fb.add_local(ValType::I64),
                host: fb.add_local(ptr_ty),
            };
            (
                Some(fb.add_local(ptr_ty)),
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
                Some(fb.add_local(ptr_ty)),
                Some(fb.add_local(ptr_ty)),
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
        if opts.enable_simd && (has_loop || cfg.uses_sha256) {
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

        let use_shared_pic_tail_call = opts.enable_tail_call_chaining
            && opts.chain_mode != ChainMode::Disabled
            && pic_globals.len() >= 2;

        Self {
            cfg,
            opts,
            fb,
            stats: CompileStats::default(),
            ty_run,
            fn_fma_f32,
            fn_fma_f64,
            fn_crc32,
            fn_sha256h,
            fn_sha256su0,
            fn_sha256su1,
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
            l_v128_c,
            l_v128_d,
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
            used_slow_mem_exit: false,
            used_fault_exit: false,
            used_budget_exit: false,
            used_tail_call_exit: false,
            tail_call_needs_budget_check: false,
            use_shared_pic_tail_call,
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
    pub(crate) fn emit_load_promoted_state(&mut self) {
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

    pub(crate) fn emit_load_tlb_state(&mut self) {
        if !self.cfg.uses_memory {
            return;
        }
        let l_tlb_ptr = self.l_tlb_ptr.unwrap();
        let l_tlb_mask = self.l_tlb_mask.unwrap();
        let l_page_shift = self.l_page_shift.unwrap();
        let l_page_mask = self.l_page_mask.unwrap();

        self.fb.local_get(self.l_cpu);
        if self.opts.memory64 {
            self.fb.i64_load(3, OFF_TLB_PTR64);
        } else {
            self.fb.i32_load(2, OFF_TLB_PTR);
        }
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

    /// Flush `l_nzcv` back to `JitCpuState.pstate[31:28]` iff this unit actually writes NZCV.
    #[inline]
    pub(crate) fn emit_flush_nzcv(&mut self) {
        if !self.cfg.writes_nzcv {
            return;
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
        self.emit_flush_nzcv();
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
        self.used_budget_exit = true;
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
        self.used_budget_exit = true;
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
        if self.used_tail_call_exit {
            if self.tail_call_needs_budget_check {
                self.used_budget_exit = true;
                self.fb.local_get(self.l_budget);
                self.fb.i32_const(0);
                self.fb.i32_le_s();
                self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
                let depth = self.depth_of(LabelKind::BudgetExit).unwrap();
                self.fb.br(depth);
                self.pop_end();
            }
            if self.use_shared_pic_tail_call {
                self.emit_shared_pic_tail_call_epilogue();
            } else {
                self.emit_cross_page_tail_call(self.l_t64_a, None);
            }
        } else {
            self.fb.unreachable();
        }

        // Shared `$BudgetExit`: `l_t64_a` holds next PC, NZCV is materialized, pending_insns committed.
        self.pop_end(); // closes BudgetExit
        self.lazy_flags = LazyFlags::Materialized;
        if self.used_budget_exit {
            self.emit_exit_dynamic_pc(self.l_t64_a, EXIT_BUDGET_EXPIRED, false);
        } else {
            self.fb.unreachable();
        }

        // Shared `$FaultExit`: `l_t32_c` holds `extra` insn count; helper already updated PC/PSTATE/SP_ACTIVE!
        if has_mem && !has_side_exit {
            self.pop_end(); // closes FaultExit
            self.lazy_flags = LazyFlags::Materialized;
            if self.used_fault_exit {
                self.emit_shared_fault_epilogue();
            } else {
                self.fb.unreachable();
            }
        }

        // Shared `$SlowMemExit`: `l_t32_b` holds signed PC delta from `l_base`, `l_t32_c` holds
        // `pending_insns` (instructions completed BEFORE `pc`), NZCV already materialized!
        if has_side_exit {
            self.pop_end(); // closes SlowMemExit
            self.lazy_flags = LazyFlags::Materialized;
            if self.used_slow_mem_exit {
                self.fb.local_get(self.l_base);
                self.fb.local_get(self.l_t32_b);
                self.fb.i64_extend_i32_s();
                self.fb.i64_add();
                self.fb.local_set(self.l_t64_a);
                self.fb.local_get(self.l_budget);
                self.fb.local_get(self.l_t32_c);
                self.fb.i32_sub();
                self.fb.local_set(self.l_budget);
                self.emit_exit_dynamic_pc(self.l_t64_a, EXIT_INTERP_ONE, false);
            } else {
                self.fb.unreachable();
            }
        }
    }

    /// Branch to the shared `$SlowMemExit` epilogue BEFORE executing `pc` (zero call in hot loop!).
    pub(crate) fn emit_br_slow_mem_exit(&mut self, pc: u64) {
        self.used_slow_mem_exit = true;
        let saved_lazy = self.lazy_flags;
        self.emit_materialize_lazy_flags();
        self.lazy_flags = saved_lazy;
        let delta = pc.wrapping_sub(self.cfg.base_va) as i64;
        debug_assert!(
            i32::try_from(delta).is_ok(),
            "SlowMemExit PC delta {} out of i32 region range",
            delta
        );
        self.fb.i32_const(delta as i32);
        self.fb.local_set(self.l_t32_b);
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
        self.used_tail_call_exit = true;
        self.tail_call_needs_budget_check = true;
        self.emit_materialize_lazy_flags();
        self.emit_va(target_va);
        self.fb.local_set(self.l_t64_a);
        if self.use_shared_pic_tail_call {
            self.fb.i32_const(0);
            self.fb.local_set(self.l_bid);
            self.fb.i32_const(-1);
            self.fb.local_set(self.l_entry_off);
        }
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

    /// Load active JIT epoch (`jit_kernel_epoch` for TTBR1 VA < 0, else per-ASID `jit_epoch`) into `l_t32_a`.
    fn emit_load_cur_jit_epoch(&mut self, target_loc: u32) {
        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_JIT_KERNEL_EPOCH);
        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_JIT_EPOCH);
        self.fb.local_get(target_loc);
        self.fb.i64_const(0);
        self.fb.i64_lt_s();
        self.fb.select();
        self.fb.local_set(self.l_t32_a);
    }

    /// Update 2-way inline PIC globals `pg` with `(l_t32_a = cur_epoch, target_loc = va, l_bid = slot)`.
    fn emit_update_pic_globals(&mut self, pg: PicGlobals, target_loc: u32) {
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

    /// Compact inline 2-way PIC hit check for multi-PIC modules: resolves `pg.slot{0,1}` into
    /// `l_bid` on hit (or sets `l_bid = 0, l_entry_off = site_idx` on miss) and branches to the
    /// single shared `$TailCallExit` epilogue.
    fn emit_shared_pic_probe(&mut self, site_idx: usize, pg: PicGlobals) {
        self.used_tail_call_exit = true;
        self.emit_load_cur_jit_epoch(self.l_t64_a);
        self.fb.i32_const(0);
        self.fb.local_set(self.l_bid);
        self.fb.i32_const(site_idx as i32);
        self.fb.local_set(self.l_entry_off);

        self.fb.global_get(pg.epoch);
        self.fb.local_get(self.l_t32_a);
        self.fb.i32_eq();
        self.push_if(BlockType::Void);
        self.fb.global_get(pg.va0);
        self.fb.local_get(self.l_t64_a);
        self.fb.i64_eq();
        self.push_if(BlockType::Void);
        self.fb.global_get(pg.slot0);
        self.fb.local_set(self.l_bid);
        let d = self.depth_of(LabelKind::TailCallExit).unwrap();
        self.fb.br(d);
        self.pop_end();

        self.fb.global_get(pg.va1);
        self.fb.local_get(self.l_t64_a);
        self.fb.i64_eq();
        self.push_if(BlockType::Void);
        self.fb.global_get(pg.slot1);
        self.fb.local_set(self.l_bid);
        self.pop_end();
        self.pop_end();

        let d = self.depth_of(LabelKind::TailCallExit).unwrap();
        self.fb.br(d);
    }

    /// Single shared `$TailCallExit` epilogue for modules with `>= 2` PIC sites:
    /// flushes CPU state ONCE, fast-dispatches pre-resolved PIC hits (`l_bid != 0`), and on
    /// miss probes `jit_chain_ptr` and updates `pic_globals[l_entry_off]` when `l_entry_off >= 0`.
    fn emit_shared_pic_tail_call_epilogue(&mut self) {
        let target_loc = self.l_t64_a;
        self.emit_flush_state(false);
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(target_loc);
        self.fb.i64_store(3, OFF_PC);

        let page_mask = (self.opts.page_size - 1) as i32;
        self.fb.local_get(target_loc);
        self.fb.i32_wrap_i64();
        self.fb.i32_const(page_mask);
        self.fb.i32_and();
        self.fb.local_set(self.l_t32_c);

        // 1. Pre-resolved 2-way inline PIC hit (`l_bid != 0`) -> direct tail-call!
        self.fb.local_get(self.l_bid);
        self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_t32_c);
        self.fb.local_get(self.l_bid);
        if self.opts.memory64 {
            self.fb.i64_extend_i32_u();
        }
        self.fb.return_call_indirect(self.ty_run, 0);
        self.pop_end();

        // 2. PIC miss / direct cross-page exit -> probe `jit_chain_ptr` ONCE for the module!
        self.emit_load_cur_jit_epoch(target_loc);
        self.emit_jit_chain_probe_and_dispatch(target_loc, None, true);
    }

    /// Indirect branch (`BR`, `BLR`, `RET`, `BRAA*`, `BLRAA*`, `RETAA`, `RETAB`):
    /// 1. Check intra-region first with exact per-target / region NZCV liveness (skipping dead
    ///    lazy-flag materialization when return targets never read NZCV!).
    /// 2. Fall through to 2-way inline PIC + `jit_chain_ptr` -> `return_call_indirect` (always
    ///    materializing exact NZCV for cross-unit callers).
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
            let inline_rets = is_ret && self.ret_entries.len() <= 6;
            // Only skip lazy-flag materialization when the target block unconditionally kills NZCV
            // via a live pure native instruction BEFORE any memory op, fault, fallback, or branch
            // (preserving exact `SPSR_EL1.NZCV` on faulting return-site loads and `$SlowMemExit`).
            let target_needs_nzcv = |off: i32| -> bool {
                self.cfg
                    .off_to_block
                    .get(&off)
                    .is_none_or(|&bid| !self.cfg.nzcv_pure_kill_in_block[bid])
            };
            let hoist_materialize = if inline_rets {
                let live_cnt = self
                    .ret_entries
                    .iter()
                    .filter(|&&(off, _)| target_needs_nzcv(off))
                    .count();
                let dead_cnt = self.ret_entries.len() - live_cnt;
                // Hoist once before region dispatch when no target is pure-dead or >= 2 targets need NZCV!
                dead_cnt == 0 || live_cnt >= 2
            } else {
                self.all_entries.iter().any(|&(off, _)| target_needs_nzcv(off))
            };
            if hoist_materialize {
                self.emit_materialize_lazy_flags();
            }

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

            if inline_rets {
                // Fast inline per-target return-site dispatch: zero `fn_lookup_bid` call, early
                // jump on first match, and skip lazy-flag materialization on pure-dead callers!
                self.fb.local_get(self.l_t64_b);
                self.fb.i32_wrap_i64();
                self.fb.local_set(self.l_t32_a);
                let rets = self.ret_entries.clone();
                let had_lazy = self.lazy_flags != LazyFlags::Materialized;
                let mut skipped_any = false;
                for &(off, code) in &rets {
                    let needs_nzcv = target_needs_nzcv(off);
                    self.fb.local_get(self.l_t32_a);
                    self.fb.i32_const(off);
                    self.fb.i32_eq();
                    self.push_if(BlockType::Void);
                    if needs_nzcv {
                        let saved = self.lazy_flags;
                        self.emit_materialize_lazy_flags();
                        self.lazy_flags = saved;
                    } else if had_lazy {
                        skipped_any = true;
                    }
                    let d_idx = (code & 0xFFFF) as i32;
                    let sub_idx = (code >> 16) as i32;
                    if let Some(l_le) = self.l_loop_entry {
                        self.fb.i32_const(d_idx);
                        self.fb.local_set(self.l_bid);
                        self.fb.i32_const(sub_idx);
                        self.fb.local_set(l_le);
                    } else if self.dispatch_blocks.len() > 1 {
                        self.fb.i32_const(d_idx);
                        self.fb.local_set(self.l_bid);
                    }
                    let d = self.depth_of(LabelKind::DispatchLoop).unwrap();
                    self.fb.br(d);
                    self.pop_end();
                }
                if skipped_any {
                    self.stats.num_dead_nzcv_elims += 1;
                }
            } else {
                self.fb.local_get(self.l_t64_b);
                self.fb.i32_wrap_i64();
                self.fb.local_set(self.l_entry_off);
                self.emit_lookup_entry_off();
                self.fb.local_get(self.l_t32_a);
                self.fb.i32_const(0);
                self.fb.i32_ge_s();
                self.push_if(BlockType::Void);
                if !hoist_materialize && self.lazy_flags != LazyFlags::Materialized {
                    self.stats.num_dead_nzcv_elims += 1;
                }
                self.emit_unpack_dispatch_code();
                let d = self.depth_of(LabelKind::DispatchLoop).unwrap();
                self.fb.br(d);
                self.pop_end();
            }
            // Intra-region miss falls through directly into the 2-way PIC / `$TailCallExit` path!
            self.pop_end();
        }

        // Cross-page (or sibling-unit) indirect branch: ALWAYS materialize exact NZCV before exit!
        self.emit_materialize_lazy_flags();
        if let Some(site_idx) = pic_site {
            if let Some(pg) = self.pic_globals.get(site_idx).copied() {
                if self.use_shared_pic_tail_call {
                    self.emit_shared_pic_probe(site_idx, pg);
                } else {
                    self.emit_cross_page_tail_call(self.l_t64_a, Some(pg));
                }
                return;
            }
        }
        self.used_tail_call_exit = true;
        if self.use_shared_pic_tail_call {
            self.fb.i32_const(0);
            self.fb.local_set(self.l_bid);
            self.fb.i32_const(-1);
            self.fb.local_set(self.l_entry_off);
        }
        let depth = self.depth_of(LabelKind::TailCallExit).unwrap();
        self.fb.br(depth);
    }

    /// Emit cross-page `return_call_indirect` lookup via optional 2-way inline PIC + `jit_chain_ptr`.
    fn emit_cross_page_tail_call(&mut self, target_loc: u32, pic: Option<PicGlobals>) {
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
        let page_mask = (self.opts.page_size - 1) as i32;
        self.fb.local_get(target_loc);
        self.fb.i32_wrap_i64();
        self.fb.i32_const(page_mask);
        self.fb.i32_and();
        self.fb.local_set(self.l_t32_c);

        self.emit_load_cur_jit_epoch(target_loc);

        // 1. Check 2-way inline PIC cache (if present)!
        if let Some(pg) = pic {
            self.fb.global_get(pg.epoch);
            self.fb.local_get(self.l_t32_a);
            self.fb.i32_eq();
            self.push_if(BlockType::Void);
            // Way 0 (guard `slot0 != 0` so an uninitialized `-1` sentinel never traps on `va == u64::MAX`)
            self.fb.global_get(pg.va0);
            self.fb.local_get(target_loc);
            self.fb.i64_eq();
            self.push_if(BlockType::Void);
            self.fb.global_get(pg.slot0);
            self.fb.local_tee(self.l_bid);
            self.push_if(BlockType::Void);
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(self.l_t32_c);
            self.fb.local_get(self.l_bid);
            if self.opts.memory64 {
                self.fb.i64_extend_i32_u();
            }
            self.fb.return_call_indirect(self.ty_run, 0);
            self.pop_end();
            self.pop_end();
            // Way 1 (guard `slot1 != 0` so an uninitialized `-1` sentinel never traps on `va == u64::MAX`)
            self.fb.global_get(pg.va1);
            self.fb.local_get(target_loc);
            self.fb.i64_eq();
            self.push_if(BlockType::Void);
            self.fb.global_get(pg.slot1);
            self.fb.local_tee(self.l_bid);
            self.push_if(BlockType::Void);
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(self.l_t32_c);
            self.fb.local_get(self.l_bid);
            if self.opts.memory64 {
                self.fb.i64_extend_i32_u();
            }
            self.fb.return_call_indirect(self.ty_run, 0);
            self.pop_end();
            self.pop_end();
            self.pop_end();
        }

        // 2. Probe direct-mapped `jit_chain_ptr` table and exit on miss.
        self.emit_jit_chain_probe_and_dispatch(target_loc, pic, false);
    }

    /// Probe direct-mapped `jit_chain_ptr` (using `l_t32_a = cur_epoch`, `l_t32_c = entry_pc_off`),
    /// update inline PIC cache on hit (single `pic` or dynamic `l_entry_off` dispatch when
    /// `shared_pic_dispatch`), tail-call into target module, or exit with `EXIT_BRANCH_MISS`.
    fn emit_jit_chain_probe_and_dispatch(
        &mut self,
        target_loc: u32,
        pic: Option<PicGlobals>,
        shared_pic_dispatch: bool,
    ) {
        let chain_entry_loc = if self.opts.memory64 {
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, OFF_JIT_CHAIN_PTR64);
            self.fb.local_tee(self.l_t64_c);
            self.fb.i64_const(0);
            self.fb.i64_ne();
            self.l_t64_c
        } else {
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_JIT_CHAIN_PTR);
            self.fb.local_tee(self.l_t32_b);
            self.l_t32_b
        };
        self.push_if(BlockType::Void);

        // Compute key -> l_t64_b and entry_addr -> chain_entry_loc
        match self.opts.chain_mode {
            ChainMode::ExactPc => {
                self.fb.local_get(target_loc);
                self.fb.local_set(self.l_t64_b);

                // entry_addr = jit_chain_ptr + ((((target >> 2) + (target >> 14) * 40503) & JIT_CHAIN_MASK) << 4)
                self.fb.local_get(chain_entry_loc);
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
                if self.opts.memory64 {
                    self.fb.i64_extend_i32_u();
                    self.fb.i64_add();
                } else {
                    self.fb.i32_add();
                }
                self.fb.local_set(chain_entry_loc);
            }
            ChainMode::PageBase => {
                let shift = self.opts.page_size.trailing_zeros();
                let base_mask = !((self.opts.page_size as u64) - 1);
                self.fb.local_get(target_loc);
                self.fb.i64_const(base_mask as i64);
                self.fb.i64_and();
                self.fb.local_set(self.l_t64_b);

                self.fb.local_get(chain_entry_loc);
                self.fb.local_get(target_loc);
                self.fb.i64_const(shift as i64);
                self.fb.i64_shr_u();
                self.fb.i32_wrap_i64();
                self.fb.i32_const(JIT_CHAIN_MASK as i32);
                self.fb.i32_and();
                self.fb.i32_const(4);
                self.fb.i32_shl();
                if self.opts.memory64 {
                    self.fb.i64_extend_i32_u();
                    self.fb.i64_add();
                } else {
                    self.fb.i32_add();
                }
                self.fb.local_set(chain_entry_loc);
            }
            ChainMode::Disabled => unreachable!(),
        }

        // Check `entry.va == key && entry.epoch == cur_epoch && entry.slot != 0`
        self.fb.local_get(chain_entry_loc);
        self.fb.i64_load(3, CHAIN_OFF_VA);
        self.fb.local_get(self.l_t64_b);
        self.fb.i64_eq();

        self.fb.local_get(chain_entry_loc);
        self.fb.i32_load(2, CHAIN_OFF_EPOCH);
        self.fb.local_get(self.l_t32_a);
        self.fb.i32_eq();
        self.fb.i32_and();

        self.fb.local_get(chain_entry_loc);
        self.fb.i32_load(2, CHAIN_OFF_SLOT);
        self.fb.local_tee(self.l_bid); // reuse l_bid temporarily to hold slot!
        self.fb.i32_const(0);
        self.fb.i32_ne();
        self.fb.i32_and();

        self.push_if(BlockType::Void);
        // Update 2-way inline PIC on hit!
        if let Some(pg) = pic {
            self.emit_update_pic_globals(pg, target_loc);
        } else if shared_pic_dispatch && !self.pic_globals.is_empty() {
            let pics = self.pic_globals.clone();
            let n = pics.len();
            self.push_block(LabelKind::Temp, BlockType::Void); // $done
            self.fb.local_get(self.l_entry_off);
            self.fb.i32_const(0);
            self.fb.i32_lt_s();
            self.fb.br_if(0);
            for _ in 0..n {
                self.push_block(LabelKind::Temp, BlockType::Void);
            }
            self.fb.local_get(self.l_entry_off);
            let targets: Vec<u32> = (0..n as u32).collect();
            self.fb.br_table(&targets, (n - 1) as u32);
            for (idx, pg) in pics.into_iter().enumerate() {
                self.pop_end();
                self.emit_update_pic_globals(pg, target_loc);
                let rem = n - 1 - idx;
                if rem > 0 {
                    self.fb.br(rem as u32);
                }
            }
            self.pop_end(); // $done
        }
        // Tail-call directly into target module!
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_t32_c);
        self.fb.local_get(self.l_bid);
        if self.opts.memory64 {
            self.fb.i64_extend_i32_u();
        }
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
                    self.lazy_flags = LazyFlags::Materialized;
                    // Pure dead `CMP` / `CMN` (`SUBS`/`ADDS` to XZR/WZR) -> 0 Wasm ops!
                    if rd == 31 {
                        return true;
                    }
                }

                // Special ultra-fast case: CMP (SUBS XZR/WZR, Xn/SP, #imm) when NZCV is live!
                if s && op && rd == 31 {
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
                    // Old lazy flags are dead once this flag-setting op writes NZCV; clear
                    // before writing `rd` so `detach_lazy_if_uses` cannot clobber `l_fl_*`.
                    self.lazy_flags = LazyFlags::Materialized;
                    if nzcv_live_after {
                        if rd < 31 {
                            if let Some(rd_loc) = self.gpr_locals[rd as usize] {
                                self.emit_write_gpr(rd);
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

                // Dead `TST Xn, #imm` (`ANDS XZR/WZR`) -> 0 Wasm ops!
                if opc == 3 && rd == 31 && !nzcv_live_after {
                    self.lazy_flags = LazyFlags::Materialized;
                    self.stats.num_dead_nzcv_elims += 1;
                    return true;
                }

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
                    self.lazy_flags = LazyFlags::Materialized;
                    if nzcv_live_after {
                        if rd < 31 {
                            if let Some(rd_loc) = self.gpr_locals[rd as usize] {
                                self.emit_write_gpr(rd);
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
            if is_dsb(insn) {
                if self.opts.shared_memory_max_pages.is_some() {
                    // Always emit atomic fence; only trap to `jit_interp_one` when a prior `TLBI *IS`
                    // left `pending_tlbi_ish != 0` (safe across both EL0 and EL1 identity-mapped boot).
                    self.fb.atomic_fence();
                    if !self.opts.side_exit_slow_mem {
                        self.emit_materialize_lazy_flags();
                    }
                    self.fb.local_get(self.l_cpu);
                    self.fb.i32_load(2, OFF_PENDING_TLBI_ISH);
                    self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
                    self.emit_interp_fallback_inline(pc);
                    self.pop_end();
                    return true;
                }
                return false;
            }
            if is_sev(insn) {
                if self.opts.shared_memory_max_pages.is_some() {
                    self.fb.atomic_fence();
                    self.emit_smp_wake_wfe_waiters();
                    return true;
                }
                return false;
            }
        }
        if is_pure_nop_sys_ex(insn, self.opts.smp, self.opts.pauth_enabled) {
            if is_pauth_hint(insn) {
                self.stats.num_pauth_nops += 1;
            }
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
            if !self.opts.side_exit_slow_mem {
                self.emit_materialize_lazy_flags();
            }
            if self.opts.memory64 {
                self.fb.local_get(self.l_cpu);
                self.fb.i64_load(3, OFF_SMP_CNT_PTR64);
                self.fb.local_tee(self.l_t64_c);
                self.fb.i64_eqz();
                self.push_if(BlockType::Void);
                self.emit_interp_fallback_inline(pc);
                self.fb.else_();
                self.fb.local_get(self.l_t64_c);
                self.fb.i64_atomic_load(0);
                self.emit_write_gpr(rt);
                self.pop_end();
            } else {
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
            }
            return true;
        }
        // Inline `MRS Xt, CNTVCT_EL0` / `CNTPCT_EL0` in single-core mode (BEAM scheduler / rtclock hotpath!).
        if is_mrs_cntvct_or_cntpct(insn) && !self.opts.smp {
            let rt = insn & 0x1F;
            if !self.opts.side_exit_slow_mem {
                self.emit_materialize_lazy_flags();
            }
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

    pub(crate) fn emit_extend_reg(&mut self, rm: u32, option: u32, shift: u32, sf: bool) {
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
                // Dead `TST`/`BICS` to XZR/WZR -> 0 Wasm ops!
                if opc == 3 && rd == 31 && !nzcv_live_after {
                    self.lazy_flags = LazyFlags::Materialized;
                    self.stats.num_dead_nzcv_elims += 1;
                    return true;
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
                    self.lazy_flags = LazyFlags::Materialized;
                    if nzcv_live_after {
                        if rd < 31 {
                            if let Some(rd_loc) = self.gpr_locals[rd as usize] {
                                self.emit_write_gpr(rd);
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
                // Dead `CMP`/`CMN` (shifted) to XZR/WZR -> 0 Wasm ops!
                if s && rd == 31 && !nzcv_live_after {
                    self.lazy_flags = LazyFlags::Materialized;
                    self.stats.num_dead_nzcv_elims += 1;
                    return true;
                }
                // Ultra-fast CMP Xn, Xm (`SUBS XZR, Xn, Xm, LSL #0`)!
                if s && op && rd == 31 && imm6 == 0 {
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
                    return true;
                }

                if s && nzcv_live_after {
                    // Clear prior lazy flags before populating `l_fl_*` and writing `rd` so
                    // `detach_lazy_if_uses` cannot overwrite `l_fl_lhs`/`l_fl_rhs`/`l_fl_res`
                    // with the stale value of `rd`.
                    self.lazy_flags = LazyFlags::Materialized;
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
                        self.lazy_flags = LazyFlags::Materialized;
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
                // Dead `CMP`/`CMN` (extended) to XZR/WZR -> 0 Wasm ops!
                if s && rd == 31 && !nzcv_live_after {
                    self.lazy_flags = LazyFlags::Materialized;
                    self.stats.num_dead_nzcv_elims += 1;
                    return true;
                }
                if s && nzcv_live_after {
                    self.lazy_flags = LazyFlags::Materialized;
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
                        self.lazy_flags = LazyFlags::Materialized;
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

                if s && rd == 31 && !nzcv_live_after {
                    self.lazy_flags = LazyFlags::Materialized;
                    self.stats.num_dead_nzcv_elims += 1;
                    return true;
                }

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
                    } else if s {
                        self.lazy_flags = LazyFlags::Materialized;
                        self.stats.num_dead_nzcv_elims += 1;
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
                    } else if s {
                        self.lazy_flags = LazyFlags::Materialized;
                        self.stats.num_dead_nzcv_elims += 1;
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
                    self.lazy_flags = LazyFlags::Materialized;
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
                        0b001100 if sf => {
                            if self.opts.pauth_enabled {
                                return false;
                            }
                            // PACGA pass-through (PAC disabled: Xd = 0)
                            self.fb.i64_const(0);
                            self.emit_write_gpr(rd);
                            self.stats.num_pauth_nops += 1;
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
                    if is_pauth_1src_insn(insn) {
                        if self.opts.pauth_enabled {
                            return false;
                        }
                        // PAC*/AUT*/XPAC* pass-through (matches arm64-core!)
                        self.stats.num_pauth_nops += 1;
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
}
