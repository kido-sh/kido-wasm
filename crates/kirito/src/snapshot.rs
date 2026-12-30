//! Pure-Rust snapshot compilation entrypoint shared by the standalone Kirito compiler
//! WebAssembly module and the in-process runtime fallback.

use crate::compile::{compile_page, compile_region, ChainMode, CompileError, CompileOptions, CompiledPage};

/// Guest 4 KiB code page size in bytes.
pub const KIRITO_PAGE_SIZE: usize = 4096;

/// Guest 16 KiB aligned code region size in bytes.
pub const KIRITO_REGION_16K_SIZE: usize = 16384;

/// Maximum emitted Wasm binary size for single-page fallback compiles.
pub const KIRITO_MAX_WASM_BYTES: usize = 256 * 1024;

/// Maximum emitted Wasm binary size for single-vCPU multi-page regions.
pub const KIRITO_REGION_MAX_WASM_BYTES: usize = 32 * 1024;

/// Maximum basic blocks for single-vCPU multi-page regions.
pub const KIRITO_REGION_MAX_BLOCKS: usize = 40;

/// Maximum emitted Wasm binary size for SMP 16 KiB regions.
pub const KIRITO_SMP_REGION_MAX_WASM_BYTES: usize = 64 * 1024;

/// Maximum basic blocks for SMP 16 KiB regions.
pub const KIRITO_SMP_REGION_MAX_BLOCKS: usize = 80;

/// Maximum basic blocks for SMP 4 KiB pages before retry fallback.
pub const KIRITO_SMP_PAGE_MAX_BLOCKS: usize = 48;

/// First retry block cap when a region or page exceeds the Wasm size ceiling.
pub const KIRITO_RETRY_BLOCKS: usize = 24;

/// Final fallback block cap when a 4 KiB page still exceeds the Wasm size ceiling.
pub const KIRITO_FALLBACK_BLOCKS: usize = 16;

/// Maximum extra entry offsets accepted per snapshot compile call.
pub const KIRITO_MAX_EXTRA_ENTRIES: usize = 64;

/// Snapshot compile flag: target multi-vCPU shared-memory SMP ABI.
pub const KIRITO_FLAG_SMP: u32 = 1 << 0;

/// Snapshot compile flag: emit WebAssembly Memory64 / Table64 code.
pub const KIRITO_FLAG_MEMORY64: u32 = 1 << 1;

/// Snapshot compile flag: guest translation granule for this VA half is 16 KiB.
pub const KIRITO_FLAG_TG_16K: u32 = 1 << 2;

/// Snapshot compile flag: FP/SIMD access currently traps via CPACR_EL1.
pub const KIRITO_FLAG_FP_TRAPPED: u32 = 1 << 3;

/// Snapshot compile flag: 16 KiB buffer is eligible for contiguous 16 KiB region compilation.
pub const KIRITO_FLAG_ALLOW_16K_REGION: u32 = 1 << 4;

/// Snapshot compile flag: architectural FEAT_PAuth is active and must delegate to interpreter.
pub const KIRITO_FLAG_PAUTH_ENABLED: u32 = 1 << 5;

/// Runtime-probed Kirito compiler feature bitmask flags.
pub const KIRITO_FEAT_BRANCH_HINTS: u32 = 1 << 0;
pub const KIRITO_FEAT_RELAXED_SIMD: u32 = 1 << 1;
pub const KIRITO_FEAT_WIDE_ARITHMETIC: u32 = 1 << 2;
pub const KIRITO_FEAT_TLB_REFILL: u32 = 1 << 3;
pub const KIRITO_FEAT_KNOWN_MASK: u32 = KIRITO_FEAT_BRANCH_HINTS
    | KIRITO_FEAT_RELAXED_SIMD
    | KIRITO_FEAT_WIDE_ARITHMETIC
    | KIRITO_FEAT_TLB_REFILL;

const KIRITO_PAGE_MASK: u64 = (KIRITO_PAGE_SIZE as u64) - 1;
const KIRITO_INSN_MASK: u32 = ((KIRITO_PAGE_SIZE as u32) - 1) & !3;
const FNV1A_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x1000_0000_01b3;

/// Self-contained input for compiling a 4 KiB or 16 KiB guest code snapshot.
#[derive(Debug)]
pub struct SnapshotCompileRequest<'a> {
    pub pa: u64,
    pub va: u64,
    pub code: &'a [u8],
    pub extra_entries: &'a [u32],
    pub flags: u32,
    pub features: u32,
    pub shared_memory_max_pages: u32,
}

/// Output of `compile_code_snapshot`, including the exact granule content hash.
#[derive(Debug)]
pub struct SnapshotCompileOutput {
    pub compiled: CompiledPage,
    pub page_hash: u64,
    pub used_16k_region: bool,
}

/// Compute a fast non-zero 64-bit FNV-1a content hash over an 8-byte-aligned code snapshot.
/// Matches `kido_arm64_core::Cpu::hash_code_page_bytes` bit-for-bit.
#[inline]
pub fn hash_code_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = FNV1A_OFFSET;
    let (chunks, _) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let w = u64::from_le_bytes(*chunk);
        h = (h ^ w).wrapping_mul(FNV1A_PRIME);
    }
    if h == 0 {
        1
    } else {
        h
    }
}

/// Tag a non-zero 64-bit SMP code hash with bit 0 = `is_16k`.
/// Matches `kido_arm64_core::Cpu::tag_smp_code_page_hash` bit-for-bit.
#[inline]
pub fn tag_smp_code_hash(raw_hash: u64, is_16k: bool) -> u64 {
    if raw_hash == 0 {
        return 0;
    }
    if is_16k {
        raw_hash | 1
    } else {
        (raw_hash & !1).max(2)
    }
}

fn compile_4k_with_retry(page_4k: &[u8], opts: &mut CompileOptions, initial_blocks: usize) -> Result<CompiledPage, CompileError> {
    opts.max_blocks = initial_blocks;
    opts.max_wasm_bytes = KIRITO_MAX_WASM_BYTES;
    match compile_page(page_4k, opts) {
        Ok(c) => Ok(c),
        Err(CompileError::OutputTooLarge { .. }) if initial_blocks > KIRITO_RETRY_BLOCKS => {
            opts.max_blocks = KIRITO_RETRY_BLOCKS;
            match compile_page(page_4k, opts) {
                Ok(c) => Ok(c),
                Err(CompileError::OutputTooLarge { .. }) => {
                    opts.max_blocks = KIRITO_FALLBACK_BLOCKS;
                    compile_page(page_4k, opts)
                }
                Err(e) => Err(e),
            }
        }
        Err(CompileError::OutputTooLarge { .. }) if initial_blocks > KIRITO_FALLBACK_BLOCKS => {
            opts.max_blocks = KIRITO_FALLBACK_BLOCKS;
            compile_page(page_4k, opts)
        }
        Err(e) => Err(e),
    }
}

/// Compile a 4 KiB or 16 KiB guest code snapshot into a standalone Kirito Wasm module.
pub fn compile_code_snapshot(
    req: &SnapshotCompileRequest<'_>,
) -> Result<SnapshotCompileOutput, CompileError> {
    let pa_4k = req.pa & !KIRITO_PAGE_MASK;
    let va_4k = req.va & !KIRITO_PAGE_MASK;
    let trigger_off = (req.va as u32) & KIRITO_INSN_MASK;

    let (page_4k, region_16k): (&[u8], Option<&[u8]>) = match req.code.len() {
        KIRITO_PAGE_SIZE => (req.code, None),
        KIRITO_REGION_16K_SIZE => {
            let sub_off = (pa_4k & 0x3FFF) as usize;
            (&req.code[sub_off..sub_off + KIRITO_PAGE_SIZE], Some(req.code))
        }
        other => return Err(CompileError::InvalidPageSize(other as u32)),
    };

    let mut entry_offsets: Vec<u32> =
        Vec::with_capacity(req.extra_entries.len().min(KIRITO_MAX_EXTRA_ENTRIES) + 1);
    entry_offsets.push(trigger_off);
    for &off in req.extra_entries.iter().take(KIRITO_MAX_EXTRA_ENTRIES) {
        let aligned = off & KIRITO_INSN_MASK;
        if aligned < (KIRITO_PAGE_SIZE as u32) && !entry_offsets.contains(&aligned) {
            entry_offsets.push(aligned);
        }
    }

    let is_smp = (req.flags & KIRITO_FLAG_SMP) != 0;
    let memory64 = (req.flags & KIRITO_FLAG_MEMORY64) != 0;
    let tg_is_16k = (req.flags & KIRITO_FLAG_TG_16K) != 0;
    let fp_trapped = (req.flags & KIRITO_FLAG_FP_TRAPPED) != 0;
    let pauth_enabled = (req.flags & KIRITO_FLAG_PAUTH_ENABLED) != 0;
    let allow_16k = is_smp
        && (req.flags & KIRITO_FLAG_ALLOW_16K_REGION) != 0
        && tg_is_16k
        && region_16k.is_some()
        && (pa_4k & 0x3FFF) == (va_4k & 0x3FFF);
    let feats = req.features & KIRITO_FEAT_KNOWN_MASK;

    let mut opts = CompileOptions {
        base_va: va_4k,
        page_size: KIRITO_PAGE_SIZE as u32,
        entry_offsets,
        enable_simd: true,
        enable_tail_call_chaining: true,
        chain_mode: ChainMode::ExactPc,
        max_blocks: if is_smp {
            KIRITO_SMP_REGION_MAX_BLOCKS
        } else {
            KIRITO_REGION_MAX_BLOCKS
        },
        max_insns_per_block: 128,
        fp_trapped,
        pauth_enabled,
        enable_base_cache: true,
        enable_structured_loops: true,
        side_exit_slow_mem: true,
        enable_tlb_refill: (feats & KIRITO_FEAT_TLB_REFILL) != 0 || !tg_is_16k,
        enable_branch_hints: (feats & KIRITO_FEAT_BRANCH_HINTS) != 0,
        enable_relaxed_simd: (feats & KIRITO_FEAT_RELAXED_SIMD) != 0,
        enable_wide_arithmetic: (feats & KIRITO_FEAT_WIDE_ARITHMETIC) != 0,
        smp: is_smp,
        shared_memory_max_pages: if req.shared_memory_max_pages > 0 {
            Some(req.shared_memory_max_pages)
        } else {
            None
        },
        memory64,
        max_wasm_bytes: if is_smp {
            KIRITO_SMP_REGION_MAX_WASM_BYTES
        } else {
            KIRITO_REGION_MAX_WASM_BYTES
        },
    };

    if allow_16k {
        let region_buf = region_16k.expect("checked region_16k");
        let va_16k = va_4k & !0x3FFF;
        let region_res = compile_region(&opts, |target_va| {
            if (target_va & 3) != 0 {
                return None;
            }
            if (target_va & !0x3FFF) != va_16k {
                return None;
            }
            let off = (target_va - va_16k) as usize;
            Some(u32::from_le_bytes([
                region_buf[off],
                region_buf[off + 1],
                region_buf[off + 2],
                region_buf[off + 3],
            ]))
        });
        match region_res {
            Ok(compiled) => {
                let page_hash = tag_smp_code_hash(hash_code_bytes(region_buf), true);
                return Ok(SnapshotCompileOutput {
                    compiled,
                    page_hash,
                    used_16k_region: true,
                });
            }
            Err(CompileError::OutputTooLarge { .. }) => {
                let compiled = compile_4k_with_retry(page_4k, &mut opts, KIRITO_RETRY_BLOCKS)?;
                let raw_4k = hash_code_bytes(page_4k);
                let page_hash = if is_smp {
                    tag_smp_code_hash(raw_4k, false)
                } else {
                    raw_4k
                };
                return Ok(SnapshotCompileOutput {
                    compiled,
                    page_hash,
                    used_16k_region: false,
                });
            }
            Err(e) => return Err(e),
        }
    }

    let initial_blocks = if is_smp {
        KIRITO_SMP_PAGE_MAX_BLOCKS
    } else {
        KIRITO_RETRY_BLOCKS
    };
    let compiled = compile_4k_with_retry(page_4k, &mut opts, initial_blocks)?;
    let raw_4k = hash_code_bytes(page_4k);
    let page_hash = if is_smp {
        tag_smp_code_hash(raw_4k, false)
    } else {
        raw_4k
    };
    Ok(SnapshotCompileOutput {
        compiled,
        page_hash,
        used_16k_region: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use kido_arm64_core::Cpu;

    #[test]
    fn snapshot_hash_matches_arm64_core_cpu_bit_for_bit() {
        let mut page_4k = [0u8; KIRITO_PAGE_SIZE];
        for (i, byte) in page_4k.iter_mut().enumerate() {
            *byte = ((i * 37) ^ 0x5A) as u8;
        }
        assert_eq!(hash_code_bytes(&page_4k), Cpu::hash_code_page_bytes(&page_4k));
        assert_eq!(
            tag_smp_code_hash(hash_code_bytes(&page_4k), false),
            Cpu::tag_smp_code_page_hash(Cpu::hash_code_page_bytes(&page_4k), false)
        );
        assert_eq!(
            tag_smp_code_hash(hash_code_bytes(&page_4k), true),
            Cpu::tag_smp_code_page_hash(Cpu::hash_code_page_bytes(&page_4k), true)
        );

        let mut region_16k = [0u8; KIRITO_REGION_16K_SIZE];
        for (i, byte) in region_16k.iter_mut().enumerate() {
            *byte = ((i * 19 + 7) & 0xFF) as u8;
        }
        assert_eq!(
            hash_code_bytes(&region_16k),
            Cpu::hash_code_page_bytes(&region_16k)
        );
    }

    #[test]
    fn compile_snapshot_emits_valid_4k_and_16k_smp_wasm64_modules() {
        let mut page_4k = [0u8; KIRITO_PAGE_SIZE];
        // mov x0, #42; ret
        page_4k[0..4].copy_from_slice(&0xD280_0540u32.to_le_bytes());
        page_4k[4..8].copy_from_slice(&0xD65F_03C0u32.to_le_bytes());

        let out_4k = compile_code_snapshot(&SnapshotCompileRequest {
            pa: 0x4001_0000,
            va: 0xFFFF_8000_0001_0000,
            code: &page_4k,
            extra_entries: &[0],
            flags: KIRITO_FLAG_SMP | KIRITO_FLAG_MEMORY64,
            features: KIRITO_FEAT_BRANCH_HINTS | KIRITO_FEAT_TLB_REFILL,
            shared_memory_max_pages: 131_072,
        })
        .expect("4K SMP wasm64 snapshot compile");
        assert!(!out_4k.used_16k_region);
        assert_eq!(out_4k.page_hash & 1, 0);
        assert_eq!(&out_4k.compiled.wasm_bytes[0..4], b"\0asm");
        assert!(out_4k.compiled.block_entries.iter().any(|&(off, _)| off == 0));

        // Build a 16 KiB region where subpage 0 branches directly into subpage 1 (+0x1000).
        let mut region_16k = [0u8; KIRITO_REGION_16K_SIZE];
        // subpage 0 @ 0x0000: b +0x1000 (imm26 = 0x400 -> 0x1400_0400)
        region_16k[0..4].copy_from_slice(&0x1400_0400u32.to_le_bytes());
        // subpage 1 @ 0x1000: mov x0, #99; ret
        region_16k[0x1000..0x1004].copy_from_slice(&0xD280_0C60u32.to_le_bytes());
        region_16k[0x1004..0x1008].copy_from_slice(&0xD65F_03C0u32.to_le_bytes());

        let out_16k = compile_code_snapshot(&SnapshotCompileRequest {
            pa: 0x4002_0000,
            va: 0xFFFF_8000_0002_0000,
            code: &region_16k,
            extra_entries: &[0],
            flags: KIRITO_FLAG_SMP
                | KIRITO_FLAG_MEMORY64
                | KIRITO_FLAG_TG_16K
                | KIRITO_FLAG_ALLOW_16K_REGION,
            features: KIRITO_FEAT_BRANCH_HINTS,
            shared_memory_max_pages: 131_072,
        })
        .expect("16K SMP wasm64 snapshot compile");
        assert!(out_16k.used_16k_region);
        assert_eq!(out_16k.page_hash & 1, 1);
        assert_eq!(
            out_16k.page_hash,
            tag_smp_code_hash(hash_code_bytes(&region_16k), true)
        );
        assert_eq!(&out_16k.compiled.wasm_bytes[0..4], b"\0asm");
    }

    #[test]
    fn compile_snapshot_rejects_invalid_buffer_size() {
        let bad = [0u8; 1024];
        let err = compile_code_snapshot(&SnapshotCompileRequest {
            pa: 0x4000_0000,
            va: 0x4000_0000,
            code: &bad,
            extra_entries: &[],
            flags: 0,
            features: 0,
            shared_memory_max_pages: 0,
        })
        .expect_err("invalid size must fail");
        assert_eq!(err, CompileError::InvalidPageSize(1024));
    }

    #[test]
    fn compile_snapshot_handles_immediate_prfm_without_other_mem_ops() {
        let mut page_4k = [0u8; KIRITO_PAGE_SIZE];
        // prfm pldl1keep, [x0] (0xF980_0000); mov x0, #7 (0xD280_00E0); ret (0xD65F_03C0)
        page_4k[0..4].copy_from_slice(&0xF980_0000u32.to_le_bytes());
        page_4k[4..8].copy_from_slice(&0xD280_00E0u32.to_le_bytes());
        page_4k[8..12].copy_from_slice(&0xD65F_03C0u32.to_le_bytes());

        let out = compile_code_snapshot(&SnapshotCompileRequest {
            pa: 0x4005_0000,
            va: 0xFFFF_8000_0005_0000,
            code: &page_4k,
            extra_entries: &[0],
            flags: KIRITO_FLAG_SMP | KIRITO_FLAG_MEMORY64,
            features: KIRITO_FEAT_BRANCH_HINTS,
            shared_memory_max_pages: 131_072,
        })
        .expect("immediate PRFM block must compile without panicking");
        assert_eq!(&out.compiled.wasm_bytes[0..4], b"\0asm");
    }

    #[test]
    fn compile_snapshot_disallows_non_smp_16k_and_handles_top_va_page() {
        let mut region_16k = [0u8; KIRITO_REGION_16K_SIZE];
        // subpage 0: b +0x1000; subpage 1: mov x0, #1; ret
        region_16k[0..4].copy_from_slice(&0x1400_0400u32.to_le_bytes());
        region_16k[0x1000..0x1004].copy_from_slice(&0xD280_0020u32.to_le_bytes());
        region_16k[0x1004..0x1008].copy_from_slice(&0xD65F_03C0u32.to_le_bytes());

        // Non-SMP must stay 4 KiB so the 4 KiB page hash always matches all compiled code.
        let non_smp = compile_code_snapshot(&SnapshotCompileRequest {
            pa: 0x4002_0000,
            va: 0xFFFF_8000_0002_0000,
            code: &region_16k,
            extra_entries: &[0],
            flags: KIRITO_FLAG_TG_16K | KIRITO_FLAG_ALLOW_16K_REGION,
            features: 0,
            shared_memory_max_pages: 0,
        })
        .expect("non-SMP 4K fallback compile");
        assert!(!non_smp.used_16k_region);

        // Top 16 KiB VA region (0xFFFF_FFFF_FFFF_C000) must not wrap to 0 on bounds check.
        let top_va = compile_code_snapshot(&SnapshotCompileRequest {
            pa: 0x4002_0000,
            va: 0xFFFF_FFFF_FFFF_C000,
            code: &region_16k,
            extra_entries: &[0],
            flags: KIRITO_FLAG_SMP
                | KIRITO_FLAG_MEMORY64
                | KIRITO_FLAG_TG_16K
                | KIRITO_FLAG_ALLOW_16K_REGION,
            features: 0,
            shared_memory_max_pages: 131_072,
        })
        .expect("top-of-VA 16K compile");
        assert!(top_va.used_16k_region);
    }

    #[test]
    fn compile_snapshot_respects_pauth_enabled_flag() {
        let mut page_4k = [0u8; KIRITO_PAGE_SIZE];
        // pacibsp (0xD503_237F); mov x0, #42 (0xD280_0540); retab (0xD65F_0FFF)
        page_4k[0..4].copy_from_slice(&0xD503_237Fu32.to_le_bytes());
        page_4k[4..8].copy_from_slice(&0xD280_0540u32.to_le_bytes());
        page_4k[8..12].copy_from_slice(&0xD65F_0FFFu32.to_le_bytes());

        let folded = compile_code_snapshot(&SnapshotCompileRequest {
            pa: 0x4006_0000,
            va: 0xFFFF_8000_0006_0000,
            code: &page_4k,
            extra_entries: &[0],
            flags: KIRITO_FLAG_SMP | KIRITO_FLAG_MEMORY64,
            features: KIRITO_FEAT_BRANCH_HINTS,
            shared_memory_max_pages: 131_072,
        })
        .expect("PAuth-disabled snapshot compile");
        let delegated = compile_code_snapshot(&SnapshotCompileRequest {
            pa: 0x4006_0000,
            va: 0xFFFF_8000_0006_0000,
            code: &page_4k,
            extra_entries: &[0],
            flags: KIRITO_FLAG_SMP | KIRITO_FLAG_MEMORY64 | KIRITO_FLAG_PAUTH_ENABLED,
            features: KIRITO_FEAT_BRANCH_HINTS,
            shared_memory_max_pages: 131_072,
        })
        .expect("PAuth-enabled snapshot compile");

        assert!(
            folded.compiled.stats.num_native_insns > delegated.compiled.stats.num_native_insns,
            "PAuth-disabled compile must fold PAC instructions natively (folded={}, delegated={})",
            folded.compiled.stats.num_native_insns,
            delegated.compiled.stats.num_native_insns,
        );
    }
}
