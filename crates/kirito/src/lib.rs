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
pub mod wasm_emit;

pub use abi::{
    FastTlbEntry, JitChainEntry, JitCpuState, EXIT_BRANCH_MISS, EXIT_BUDGET_EXPIRED,
    EXIT_FAULT_OR_TRAP, EXIT_INTERP_ONE, EXIT_SMC_WRITE, EXIT_WFI, EXIT_YIELD, FAST_TLB_MASK,
    FAST_TLB_SIZE, JIT_CHAIN_MASK, JIT_CHAIN_SIZE,
};
pub use compile::{
    compile_page, compile_region, ChainMode, CompileError, CompileOptions, CompileStats,
    CompiledPage,
};
