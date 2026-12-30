//! Pure-Rust, zero-dependency ARM64 (AArch64) to WebAssembly superblock + AdvSIMD `v128` JIT compiler.
//!
//! Compiles 4 KiB or 16 KiB guest code pages into compact WebAssembly 2.0 modules (`simd128`,
//! `tail-call`, `bulk-memory`, `sign-ext`) targeting V8 TurboFan and WebKit JSC FTL.

pub mod abi;
pub mod cfg;
pub mod compile;
pub mod crypto;
pub mod decode;
pub mod flags;
pub mod fp_simd;
pub mod mem;
pub mod snapshot;
pub mod wasm_emit;

pub use abi::{
    FastTlbEntry, JitChainEntry, JitCpuState, EXIT_BRANCH_MISS, EXIT_BUDGET_EXPIRED,
    EXIT_FAULT_OR_TRAP, EXIT_INTERP_ONE, EXIT_SMC_WRITE, EXIT_WFI, EXIT_YIELD, FAST_TLB_MASK,
    FAST_TLB_SIZE, JIT_CHAIN_MASK, JIT_CHAIN_SIZE, KIRITO_ABI_VERSION,
};
pub use compile::{
    compile_page, compile_region, ChainMode, CompileError, CompileOptions, CompileStats,
    CompiledPage,
};
pub use snapshot::{
    compile_code_snapshot, hash_code_bytes, tag_smp_code_hash, SnapshotCompileOutput,
    SnapshotCompileRequest, KIRITO_FALLBACK_BLOCKS, KIRITO_FEAT_BRANCH_HINTS,
    KIRITO_FEAT_KNOWN_MASK, KIRITO_FEAT_RELAXED_SIMD, KIRITO_FEAT_TLB_REFILL,
    KIRITO_FEAT_WIDE_ARITHMETIC, KIRITO_FLAG_ALLOW_16K_REGION, KIRITO_FLAG_FP_TRAPPED,
    KIRITO_FLAG_MEMORY64, KIRITO_FLAG_PAUTH_ENABLED, KIRITO_FLAG_SMP, KIRITO_FLAG_TG_16K, KIRITO_MAX_EXTRA_ENTRIES,
    KIRITO_MAX_WASM_BYTES, KIRITO_PAGE_SIZE, KIRITO_REGION_16K_SIZE, KIRITO_REGION_MAX_BLOCKS,
    KIRITO_REGION_MAX_WASM_BYTES, KIRITO_RETRY_BLOCKS, KIRITO_SMP_PAGE_MAX_BLOCKS,
    KIRITO_SMP_REGION_MAX_BLOCKS, KIRITO_SMP_REGION_MAX_WASM_BYTES,
};
