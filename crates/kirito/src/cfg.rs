//! Page-batched superblock CFG builder, natural loop detector, register scanner, and NZCV liveness analysis.

use crate::decode::{decode_bitmasks, sign_extend};
use std::collections::{BTreeSet, HashMap, VecDeque};

/// Control-flow terminator of a basic block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockTerm {
    /// Straight-line fallthrough to `next_va` (either another block on this page or page end).
    Fallthrough { next_va: u64 },
    /// Unconditional immediate branch (`B` or `BL`).
    BranchImm { target_va: u64, is_bl: bool },
    /// Conditional branch (`B.cond`, `CBZ`/`CBNZ`, `TBZ`/`TBNZ`).
    BranchCond { taken_va: u64, fallthrough_va: u64 },
    /// Indirect / return branch (`BR`, `BLR`, `RET`, `BRAA*`, `BLRAA*`, `RETAA`, `RETAB`).
    Indirect { is_link: bool, pic_site: Option<usize> },
    /// System trap / exit terminator (`SVC`, `HVC`, `SMC`, `BRK`, `HLT`, `ERET`, `WFI`, `UDF`).
    TrapExit,
}

/// One decoded basic block within a compiled guest code page or multi-page region.
#[derive(Clone, Debug)]
pub struct BasicBlock {
    pub id: usize,
    /// Signed byte offset from `base_va` (0..page_size for single-page, signed delta for regions).
    pub start_off: i32,
    /// Raw 32-bit AArch64 instructions in this block.
    pub insns: Vec<u32>,
    /// Block terminator kind.
    pub term: BlockTerm,
    /// Intra-page successor block IDs (if any).
    pub succ_blocks: Vec<usize>,
    /// Whether this block can exit the page (cross-page branch, indirect branch, trap, or page end).
    pub can_exit_page: bool,
    /// Whether NZCV is live on exit from this block.
    pub nzcv_live_out: bool,
    /// Per-instruction flag: true if NZCV may be read after instruction `i`.
    pub nzcv_live_after: Vec<bool>,
    /// True if this block has a direct self-loop edge (`id -> id`).
    pub is_self_loop: bool,
    /// True if this block is an externally-reachable entry point (in `block_entries`).
    pub is_external_entry: bool,
}

/// Natural single-entry multi-block loop spanning `header..=tail` (with `header < tail`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NaturalLoop {
    pub header: usize,
    pub tail: usize,
}

/// Complete analyzed CFG and usage summary for one guest code page or multi-page region.
#[derive(Clone, Debug)]
pub struct PageCfg {
    pub base_va: u64,
    pub page_size: u32,
    /// Minimum signed relative offset (`start_off`) across all blocks in this region (0 for single-page).
    pub min_rel_off: i32,
    /// Total VA span from `base_va + min_rel_off` covering all blocks in this region (`page_size` for single-page).
    pub region_span: u64,
    pub blocks: Vec<BasicBlock>,
    /// Map from signed byte offset relative to `base_va` to block ID.
    pub off_to_block: HashMap<i32, usize>,
    /// Natural loops keyed by header block ID (`header -> tail`).
    pub natural_loops: HashMap<usize, usize>,
    /// Interior blocks `(h+1)..=tail` of a natural loop that can be entered from outside `h..=tail`
    /// (e.g. `trigger_off`, `BL` return sites, or external branches).
    pub loop_interior_entries: HashMap<usize, Vec<usize>>,
    /// Set of blocks that are private interiors of a natural loop (`header+1..=tail`).
    pub interior_blocks: Vec<bool>,
    /// GPR usage bitmask (bits 0..30 = X0..X30, bit 31 = SP).
    pub used_gprs: u32,
    /// Per-GPR static instruction reference count across all blocks in this unit.
    pub gpr_use_counts: [u16; 32],
    /// GPR write bitmask (bits 0..30 = X0..X30, bit 31 = SP).
    pub written_gprs: u32,
    /// SIMD/FP V-register usage bitmask (bits 0..31 = V0..V31).
    pub used_vregs: u32,
    /// SIMD/FP V-register write bitmask (bits 0..31 = V0..V31).
    pub written_vregs: u32,
    /// Whether the page touches any memory (loads, stores, atomics, DC ZVA).
    pub uses_memory: bool,
    pub uses_sp_mem: bool,
    pub uses_fp_mem: bool,
    pub uses_other_mem: bool,
    pub mem_usage: MemUsage,
    /// Whether the page uses scalar/vector `f32` or `f64` fused multiply-add.
    pub uses_fma_f32: bool,
    pub uses_fma_f64: bool,
    /// Whether the page uses ARMv8 `CRC32*` / `CRC32C*` instructions.
    pub uses_crc32: bool,
    /// Whether the page uses ARMv8 `SHA256H` / `SHA256H2` / `SHA256SU0` / `SHA256SU1`.
    pub uses_sha256: bool,
    /// Number of indirect branch PIC sites allocated (capped at `MAX_PIC_SITES`).
    pub num_pic_sites: usize,
    /// Whether any native Kirito instruction reads or writes `l_nzcv`.
    pub uses_nzcv: bool,
    /// Whether any live native Kirito instruction writes `l_nzcv` (requiring `OFF_PSTATE` flush).
    pub writes_nzcv: bool,
    /// Per-block NZCV live-in flag (for exact per-edge dead-flag elimination!).
    pub nzcv_live_in: Vec<bool>,
    /// Per-block guarantee that entering the block unconditionally overwrites all 4 NZCV bits
    /// via a live pure native ALU/FP compare before any memory access, fault, trap, fallback, or branch.
    pub nzcv_pure_kill_in_block: Vec<bool>,
}

/// Configuration options for CFG discovery and liveness analysis.
#[derive(Clone, Copy, Debug)]
pub struct CfgOptions {
    pub max_blocks: usize,
    pub max_insns_per_block: usize,
    pub enable_simd: bool,
    pub fp_trapped: bool,
    pub enable_structured_loops: bool,
    pub pauth_enabled: bool,
}

pub const MAX_PIC_SITES: usize = 16;

#[inline]
fn read_insn(code: &[u8], off: u32) -> u32 {
    let i = off as usize;
    u32::from_le_bytes([code[i], code[i + 1], code[i + 2], code[i + 3]])
}

#[inline]
fn in_page(va: u64, base_va: u64, page_size: u32) -> Option<u32> {
    if va >= base_va && va < base_va.wrapping_add(page_size as u64) && (va & 3) == 0 {
        Some((va - base_va) as u32)
    } else {
        None
    }
}

/// Maximum signed VA distance (`+/- 2 MiB`) allowed within a position-independent multi-page region.
const MAX_REGION_REL_OFF: i64 = 2 * 1024 * 1024;

#[inline]
fn rel_off_checked(va: u64, base_va: u64) -> Option<i32> {
    if (va & 3) != 0 {
        return None;
    }
    let delta = va.wrapping_sub(base_va) as i64;
    if (-MAX_REGION_REL_OFF..=MAX_REGION_REL_OFF).contains(&delta) {
        Some(delta as i32)
    } else {
        None
    }
}

/// Classification of control-flow instructions for CFG discovery.
enum CfKind {
    None,
    BranchImm { target_va: u64, is_bl: bool },
    BranchCond { taken_va: u64, fallthrough_va: u64 },
    Indirect { is_link: bool },
    TrapExit { seed_next: bool },
}

fn classify_cf(insn: u32, pc: u64, pauth_enabled: bool) -> CfKind {
    if insn == 0 {
        return CfKind::TrapExit { seed_next: false };
    }
    let top = (insn >> 25) & 0xF;
    if top != 0b1010 && top != 0b1011 {
        return CfKind::None;
    }
    let op0 = (insn >> 29) & 0x7;
    match op0 {
        // B / BL
        0b000 | 0b100 => {
            let is_bl = (insn >> 31) != 0;
            let imm26 = (insn & 0x03FF_FFFF) as u64;
            let target_va = pc.wrapping_add(sign_extend(imm26 << 2, 28));
            CfKind::BranchImm { target_va, is_bl }
        }
        // CBZ / CBNZ
        0b001 | 0b101 if ((insn >> 25) & 1) == 0 => {
            let imm19 = ((insn >> 5) & 0x7_FFFF) as u64;
            let taken_va = pc.wrapping_add(sign_extend(imm19 << 2, 21));
            CfKind::BranchCond {
                taken_va,
                fallthrough_va: pc.wrapping_add(4),
            }
        }
        // TBZ / TBNZ
        0b001 | 0b101 => {
            let imm14 = ((insn >> 5) & 0x3FFF) as u64;
            let taken_va = pc.wrapping_add(sign_extend(imm14 << 2, 16));
            CfKind::BranchCond {
                taken_va,
                fallthrough_va: pc.wrapping_add(4),
            }
        }
        // B.cond
        0b010 if ((insn >> 24) & 3) == 0 && ((insn >> 4) & 1) == 0 => {
            let imm19 = ((insn >> 5) & 0x7_FFFF) as u64;
            let taken_va = pc.wrapping_add(sign_extend(imm19 << 2, 21));
            CfKind::BranchCond {
                taken_va,
                fallthrough_va: pc.wrapping_add(4),
            }
        }
        // Exception generation, System, Unconditional branch (register)
        0b110 => {
            let bit25 = (insn >> 25) & 1;
            let bit24 = (insn >> 24) & 1;
            if bit25 == 0 && bit24 == 0 {
                // SVC / HVC / SMC / BRK / HLT
                let opc = (insn >> 21) & 0x7;
                let ll = insn & 0x3;
                let seed_next = opc == 0 && (ll == 1 || ll == 2 || ll == 3);
                CfKind::TrapExit { seed_next }
            } else if bit25 == 0 && bit24 == 1 {
                // System: check WFI (0xD503_207F)
                if insn == 0xD503_207F {
                    CfKind::TrapExit { seed_next: true }
                } else {
                    CfKind::None
                }
            } else {
                // bit25 == 1 (covers both bit24==0 and bit24==1 for BRAA/BLRAA!)
                let opc = (insn >> 21) & 0xF;
                let op2 = (insn >> 16) & 0x1F;
                let op3 = (insn >> 10) & 0x3F;
                let rn = (insn >> 5) & 0x1F;
                let op4 = insn & 0x1F;
                if op2 != 0x1F {
                    return CfKind::TrapExit { seed_next: false };
                }
                if op3 == 0 && op4 == 0 {
                    match opc {
                        0 | 2 => CfKind::Indirect { is_link: false }, // BR / RET
                        1 => CfKind::Indirect { is_link: true },      // BLR
                        4 => CfKind::TrapExit { seed_next: false },   // ERET
                        5 => CfKind::None,                            // DRPS -> NOP
                        _ => CfKind::TrapExit { seed_next: false },
                    }
                } else if op3 == 2 || op3 == 3 {
                    match (opc, op4) {
                        (0, 31) | (8, _) => {
                            if pauth_enabled {
                                CfKind::TrapExit { seed_next: false }
                            } else {
                                CfKind::Indirect { is_link: false } // BRAAZ/BRABZ/BRAA/BRAB
                            }
                        }
                        (1, 31) | (9, _) => {
                            if pauth_enabled {
                                CfKind::TrapExit { seed_next: true }
                            } else {
                                CfKind::Indirect { is_link: true } // BLRAAZ/BLRABZ/BLRAA/BLRAB
                            }
                        }
                        (2, 31) if rn == 31 => {
                            if pauth_enabled {
                                CfKind::TrapExit { seed_next: false }
                            } else {
                                CfKind::Indirect { is_link: false } // RETAA/RETAB
                            }
                        }
                        (4, 31) if rn == 31 => CfKind::TrapExit { seed_next: false }, // ERETAA/ERETAB
                        _ => CfKind::TrapExit { seed_next: false },
                    }
                } else {
                    CfKind::TrapExit { seed_next: false }
                }
            }
        }
        _ => CfKind::TrapExit { seed_next: false },
    }
}

/// Detailed NZCV read/kill classification separating architectural liveness from native `l_nzcv` usage.
#[derive(Clone, Copy, Debug)]
struct NzcvEffect {
    /// True if this instruction (or its interpreter fallback / exception) may observe NZCV.
    reads: bool,
    /// True if this instruction unconditionally overwrites all 4 NZCV bits.
    kills: bool,
    /// True if native Kirito lowering reads `l_nzcv`.
    native_reads: bool,
    /// True if native Kirito lowering writes `l_nzcv` or produces non-Materialized lazy flags.
    native_writes: bool,
}

impl NzcvEffect {
    const NONE: Self = Self {
        reads: false,
        kills: false,
        native_reads: false,
        native_writes: false,
    };
    const CONSERVATIVE_READ: Self = Self {
        reads: true,
        kills: false,
        native_reads: false,
        native_writes: false,
    };
}

fn classify_nzcv_effect(
    insn: u32,
    enable_simd: bool,
    fp_trapped: bool,
    is_kernel: bool,
    pauth_enabled: bool,
) -> NzcvEffect {
    let top = (insn >> 25) & 0xF;
    match top {
        0b1000 | 0b1001 => {
            let op0 = (insn >> 23) & 0x7;
            match op0 {
                0b010 | 0b011 => {
                    // ADD/SUB/ADDS/SUBS imm
                    let s = ((insn >> 29) & 1) != 0;
                    NzcvEffect {
                        reads: false,
                        kills: s,
                        native_reads: false,
                        native_writes: s,
                    }
                }
                0b100 => {
                    // Logical imm: opc == 3 is ANDS
                    let is_ands = ((insn >> 29) & 3) == 3;
                    NzcvEffect {
                        reads: false,
                        kills: is_ands,
                        native_reads: false,
                        native_writes: is_ands,
                    }
                }
                _ => NzcvEffect::NONE,
            }
        }
        0b1010 | 0b1011 => {
            let op0 = (insn >> 29) & 0x7;
            match op0 {
                0b010 if ((insn >> 24) & 3) == 0 && ((insn >> 4) & 1) == 0 => {
                    // B.cond (AL=14 / NV=15 do not read NZCV)
                    let cond = insn & 0xF;
                    if (cond & 0xE) == 0xE {
                        NzcvEffect::NONE
                    } else {
                        NzcvEffect {
                            reads: true,
                            kills: false,
                            native_reads: true,
                            native_writes: false,
                        }
                    }
                }
                0b110 => {
                    // System / Exception / Indirect branch
                    let bit25 = (insn >> 25) & 1;
                    let bit24 = (insn >> 24) & 1;
                    if bit25 == 1 {
                        if pauth_enabled && is_pauth_branch(insn) {
                            NzcvEffect::CONSERVATIVE_READ
                        } else {
                            // BR/BLR/RET: doesn't read NZCV inside itself, page exit handles live-out
                            NzcvEffect::NONE
                        }
                    } else if bit24 == 1 {
                        // System: hints/barriers/DC ZVA/DC maint/inlined sysreg ops don't touch NZCV.
                        if is_pure_nop_sys_ex(insn, false, pauth_enabled)
                            || is_dc_zva(insn)
                            || is_clrex(insn)
                            || is_mrs_tpidrro_el0(insn)
                            || is_mrs_cntvct_or_cntpct(insn)
                            || (!fp_trapped && (is_mrs_fpcr(insn) || is_mrs_fpsr(insn)))
                            || (is_kernel
                                && (is_mrs_tpidr_el1(insn)
                                    || is_mrs_daif(insn)
                                    || is_msr_daifset(insn)))
                        {
                            NzcvEffect::NONE
                        } else if matches!(insn, 0xD500_403F | 0xD500_405F) {
                            // XAFLAG / AXFLAG (interpreter fallback): read and overwrite all 4 NZCV bits.
                            NzcvEffect {
                                reads: true,
                                kills: true,
                                native_reads: false,
                                native_writes: false,
                            }
                        } else {
                            // CFINV (preserves N/Z/V), MSR/MRS/TLBI/WFI/WFE/PAC-hint when enabled -> interp.
                            NzcvEffect::CONSERVATIVE_READ
                        }
                    } else {
                        // SVC/HVC/BRK -> calls jit_interp_one -> reads NZCV (saved into SPSR_EL1!)
                        NzcvEffect::CONSERVATIVE_READ
                    }
                }
                _ => NzcvEffect::NONE,
            }
        }
        0b0101 | 0b1101 => {
            let op1 = (insn >> 28) & 1;
            let op2 = (insn >> 21) & 0xF;
            if op1 == 0 {
                if (op2 & 0b1000) == 0 {
                    // Logical shifted reg
                    let is_ands = ((insn >> 29) & 3) == 3;
                    NzcvEffect {
                        reads: false,
                        kills: is_ands,
                        native_reads: false,
                        native_writes: is_ands,
                    }
                } else {
                    // Add/Sub shifted or extended reg
                    let s = ((insn >> 29) & 1) != 0;
                    NzcvEffect {
                        reads: false,
                        kills: s,
                        native_reads: false,
                        native_writes: s,
                    }
                }
            } else if (op2 & 0b1000) != 0 {
                // 3-source mul
                NzcvEffect::NONE
            } else {
                match op2 {
                    0b0000 => {
                        if ((insn >> 10) & 0x3F) != 0 {
                            // SETF8 / SETF16 / RMIF fall back to interpreter and preserve subset of NZCV.
                            NzcvEffect::CONSERVATIVE_READ
                        } else {
                            // ADC/ADCS/SBC/SBCS
                            let s = ((insn >> 29) & 1) != 0;
                            NzcvEffect {
                                reads: true,
                                kills: s,
                                native_reads: true,
                                native_writes: s,
                            }
                        }
                    }
                    0b0010 => NzcvEffect {
                        reads: true,
                        kills: true,
                        native_reads: true,
                        native_writes: true,
                    }, // CCMP / CCMN
                    0b0100 => {
                        // CSEL / CSINC / CSINV / CSNEG (cond AL/NV do not read NZCV)
                        let cond = (insn >> 12) & 0xF;
                        if (cond & 0xE) == 0xE {
                            NzcvEffect::NONE
                        } else {
                            NzcvEffect {
                                reads: true,
                                kills: false,
                                native_reads: true,
                                native_writes: false,
                            }
                        }
                    }
                    0b0110 => {
                        if pauth_enabled && (is_pauth_1src_insn(insn) || is_pacga_insn(insn)) {
                            NzcvEffect::CONSERVATIVE_READ
                        } else {
                            NzcvEffect::NONE
                        }
                    }
                    _ => NzcvEffect::CONSERVATIVE_READ,
                }
            }
        }
        0b0111 | 0b1111 => {
            if fp_trapped {
                return NzcvEffect::CONSERVATIVE_READ;
            }
            if (insn & 0x5E00_0000) == 0x1E00_0000 {
                // FJCVTZS Wd, Dn (interpreter fallback) writes all 4 NZCV bits (0, Z, 0, 0).
                if (insn & 0xFFFF_FC00) == 0x1E7E_0000 {
                    return NzcvEffect {
                        reads: false,
                        kills: true,
                        native_reads: false,
                        native_writes: false,
                    };
                }
                let m = (insn >> 31) & 1;
                let s = (insn >> 29) & 1;
                let bit24 = (insn >> 24) & 1;
                let bit21 = (insn >> 21) & 1;
                if m == 0 && s == 0 && bit24 == 0 && bit21 == 1 {
                    let bits11_10 = (insn >> 10) & 3;
                    if bits11_10 == 0b11 {
                        // FCSEL
                        let cond = (insn >> 12) & 0xF;
                        if (cond & 0xE) == 0xE {
                            return NzcvEffect::NONE;
                        }
                        return NzcvEffect {
                            reads: true,
                            kills: false,
                            native_reads: true,
                            native_writes: false,
                        };
                    }
                    if bits11_10 == 0b01 {
                        return NzcvEffect {
                            reads: true,
                            kills: true,
                            native_reads: true,
                            native_writes: true,
                        }; // FCCMP / FCCMPE
                    }
                    if bits11_10 == 0b00 && ((insn >> 12) & 1) == 0 && ((insn >> 13) & 3) == 0b01 {
                        return NzcvEffect {
                            reads: false,
                            kills: true,
                            native_reads: false,
                            native_writes: true,
                        }; // FCMP / FCMPE
                    }
                }
            }
            let _ = enable_simd;
            NzcvEffect::NONE
        }
        0b0100 | 0b0110 | 0b1100 | 0b1110 => {
            if pauth_enabled && is_pauth_ldst(insn) {
                return NzcvEffect::CONSERVATIVE_READ;
            }
            // Loads/stores don't read/write NZCV directly (faults flush NZCV on slow path!)
            NzcvEffect::NONE
        }
        _ => NzcvEffect::CONSERVATIVE_READ,
    }
}

#[inline]
pub fn is_dc_zva(insn: u32) -> bool {
    (insn & 0xFFFF_FFE0) == 0xD50B_7420
}

#[inline]
pub fn is_clrex(insn: u32) -> bool {
    (insn & 0xFFFF_F0FF) == 0xD503_305F
}

#[inline]
pub fn is_dmb(insn: u32) -> bool {
    (insn & 0xFFFF_F0FF) == 0xD503_30BF
}

#[inline]
pub fn is_dsb(insn: u32) -> bool {
    (insn & 0xFFFF_F0FF) == 0xD503_309F
}

#[inline]
pub fn is_sev(insn: u32) -> bool {
    insn == 0xD503_209F
}

#[inline]
pub fn is_mrs_tpidr_el1(insn: u32) -> bool {
    (insn & 0xFFFF_FFE0) == 0xD538_D080
}

#[inline]
pub fn is_mrs_tpidrro_el0(insn: u32) -> bool {
    (insn & 0xFFFF_FFE0) == 0xD53B_D060
}

#[inline]
pub fn is_mrs_daif(insn: u32) -> bool {
    (insn & 0xFFFF_FFE0) == 0xD53B_4220
}

#[inline]
pub fn is_mrs_cntvct_or_cntpct(insn: u32) -> bool {
    let masked = insn & 0xFFFF_FFE0;
    masked == 0xD53B_E040
        || masked == 0xD53B_E020
        || masked == 0xD53B_E0C0
        || masked == 0xD53B_E0A0
}

#[inline]
pub fn is_mrs_fpcr(insn: u32) -> bool {
    (insn & 0xFFFF_FFE0) == 0xD53B_4400
}

#[inline]
pub fn is_mrs_fpsr(insn: u32) -> bool {
    (insn & 0xFFFF_FFE0) == 0xD53B_4420
}

#[inline]
pub fn is_msr_daifset(insn: u32) -> bool {
    (insn & 0xFFFF_F0FF) == 0xD503_40DF
}

#[inline]
pub fn is_crc32_insn(insn: u32) -> bool {
    // Data processing (2 source): op0=0, op1=1, op2=0b0110, s=0, opcode=0b010000..=0b010111
    let top = (insn >> 25) & 0xF;
    if top != 0b0101 && top != 0b1101 {
        return false;
    }
    let sf = (insn >> 31) != 0;
    let op0 = (insn >> 30) & 1;
    let s = (insn >> 29) & 1;
    let op1 = (insn >> 28) & 1;
    let op2 = (insn >> 21) & 0xF;
    let opcode = (insn >> 10) & 0x3F;
    if op0 != 0 || s != 0 || op1 != 1 || op2 != 0b0110 {
        return false;
    }
    match opcode {
        0b010000 | 0b010001 | 0b010010 | 0b010100 | 0b010101 | 0b010110 => !sf,
        0b010011 | 0b010111 => sf,
        _ => false,
    }
}

#[inline]
pub fn is_sha256_insn(insn: u32) -> bool {
    // SHA256SU0: 01011110 00101000 001010 Rn Rd
    if (insn & 0xFFFF_FC00) == 0x5E28_2800 {
        return true;
    }
    // SHA256H (op=0), SHA256H2 (op=1), SHA256SU1 (op=2): 01011110 000 Rm 01 op 00 Rn Rd
    (insn & 0xFFE0_CC00) == 0x5E00_4000 && ((insn >> 12) & 3) <= 2
}

/// Hint-space Pointer Authentication instructions (`XPACLRI`, `PACI*`/`AUTI*`, `PACM`).
#[inline]
pub fn is_pauth_hint(insn: u32) -> bool {
    if (insn & 0xFFFF_F01F) != 0xD503_201F {
        return false;
    }
    let crm = (insn >> 8) & 0xF;
    let op2 = (insn >> 5) & 0x7;
    matches!(
        (crm, op2),
        (0, 7) | (1, 0 | 2 | 4 | 6) | (3, _) | (4, 7)
    )
}

/// 1-source Pointer Authentication instructions (`PACIA`..`AUTDZB`, `XPACI`, `XPACD`).
#[inline]
pub fn is_pauth_1src_insn(insn: u32) -> bool {
    if (insn & 0xFFFF_0000) != 0xDAC1_0000 {
        return false;
    }
    let opcode = (insn >> 10) & 0x3F;
    let rn = (insn >> 5) & 0x1F;
    opcode <= 0b000111 || ((0b001000..=0b010001).contains(&opcode) && rn == 31)
}

/// 2-source `PACGA Xd, Xn, Xm` instruction.
#[inline]
pub fn is_pacga_insn(insn: u32) -> bool {
    (insn & 0xFFE0_FC00) == 0x9AC0_3000
}

/// Authenticated branch/return instructions (`BRAA*`, `BRAB*`, `BLRAA*`, `BLRAB*`, `RETAA`, `RETAB`, `ERETAA`, `ERETAB`).
#[inline]
pub fn is_pauth_branch(insn: u32) -> bool {
    if (insn & 0xFE1F_0000) != 0xD61F_0000 {
        return false;
    }
    let opc = (insn >> 21) & 0xF;
    let op3 = (insn >> 10) & 0x3F;
    let rn = (insn >> 5) & 0x1F;
    let op4 = insn & 0x1F;
    if op3 != 2 && op3 != 3 {
        return false;
    }
    matches!((opc, rn, op4), (0 | 1, _, 31) | (8 | 9, _, _) | (2 | 4, 31, 31))
}

/// Authenticated 64-bit load (`LDRAA` / `LDRAB`).
#[inline]
pub fn is_pauth_ldst(insn: u32) -> bool {
    (insn & 0xFF20_0400) == 0xF820_0400
}

#[inline]
pub fn is_pure_nop_sys_ex(insn: u32, smp: bool, pauth_enabled: bool) -> bool {
    // System group: 0xD500_0000..0xD5FF_FFFF
    if (insn & 0xFF00_0000) != 0xD500_0000 {
        return false;
    }
    let l = (insn >> 21) & 1;
    let op0 = (insn >> 19) & 0x3;
    let op1 = (insn >> 16) & 0x7;
    let crn = (insn >> 12) & 0xF;
    let crm = (insn >> 8) & 0xF;
    let op2 = (insn >> 5) & 0x7;
    let rt = insn & 0x1F;
    if op0 == 0 && l == 0 && op1 == 3 && rt == 31 {
        if crn == 2 {
            // Hints except WFI (crm=0, op2=3) and WFE (crm=0, op2=2);
            // in SMP mode, SEV (crm=0, op2=4) must wake sleeping WFE peers.
            if crm == 0 && (op2 == 2 || op2 == 3 || (smp && op2 == 4)) {
                return false;
            }
            if pauth_enabled && is_pauth_hint(insn) {
                return false;
            }
            return true;
        }
        if crn == 3 {
            // In SMP mode, DMB (op2=5) emits atomic.fence and DSB (op2=4) waits for TLBI *IS.
            // CLREX (op2=2) is handled explicitly in both modes.
            if op2 == 2 || (smp && (op2 == 4 || op2 == 5)) {
                return false;
            }
            return true;
        }
    }
    // DC maintenance ops (CVAC, CIVAC, CVAU, IVAC, CSW, CISW, ISW): coherent no-op in arm64-core
    if op0 == 1 && l == 0 && crn == 7 {
        return matches!(crm, 6 | 10 | 11 | 12 | 13 | 14);
    }
    false
}

/// Direction- and base-register-aware memory usage summary for one compiled unit.
#[derive(Clone, Copy, Debug, Default)]
pub struct MemUsage {
    pub read: bool,
    pub write: bool,
    pub exclusive: bool,
    pub sp_read: bool,
    pub sp_write: bool,
    pub fp_read: bool,
    pub fp_write: bool,
    pub other_read: bool,
    pub other_write: bool,
}

impl MemUsage {
    #[inline]
    pub fn any(&self) -> bool {
        self.read || self.write
    }
    #[inline]
    pub fn sp_any(&self) -> bool {
        self.sp_read || self.sp_write
    }
    #[inline]
    pub fn fp_any(&self) -> bool {
        self.fp_read || self.fp_write
    }
    #[inline]
    pub fn other_any(&self) -> bool {
        self.other_read || self.other_write
    }
    #[inline]
    fn note_read(&mut self, rn: u32) {
        self.read = true;
        match rn {
            31 => self.sp_read = true,
            29 => self.fp_read = true,
            _ => self.other_read = true,
        }
    }
    #[inline]
    fn note_write(&mut self, rn: u32) {
        self.write = true;
        match rn {
            31 => self.sp_write = true,
            29 => self.fp_write = true,
            _ => self.other_write = true,
        }
    }
}

/// Scan register usage & memory / FMA properties of a single instruction.
#[allow(clippy::too_many_arguments)]
fn scan_insn_usage(
    insn: u32,
    pauth_enabled: bool,
    used_gprs: &mut u32,
    written_gprs: &mut u32,
    used_vregs: &mut u32,
    written_vregs: &mut u32,
    mem: &mut MemUsage,
    uses_fma_f32: &mut bool,
    uses_fma_f64: &mut bool,
) {
    let rd_gpr = |r: u32, u: &mut u32| {
        if r < 31 {
            *u |= 1u32 << r;
        }
    };
    let wr_gpr = |r: u32, u: &mut u32, w: &mut u32| {
        if r < 31 {
            *u |= 1u32 << r;
            *w |= 1u32 << r;
        }
    };
    let rd_sp = |r: u32, u: &mut u32| {
        *u |= 1u32 << r; // bit 31 = SP
    };
    let wr_sp = |r: u32, u: &mut u32, w: &mut u32| {
        *u |= 1u32 << r;
        *w |= 1u32 << r;
    };

    let top = (insn >> 25) & 0xF;
    match top {
        0b1000 | 0b1001 => {
            let op0 = (insn >> 23) & 0x7;
            let rn = (insn >> 5) & 0x1F;
            let rd = insn & 0x1F;
            match op0 {
                0b000 | 0b001 => wr_gpr(rd, used_gprs, written_gprs),
                0b010 | 0b011 => {
                    let s = ((insn >> 29) & 1) != 0;
                    rd_sp(rn, used_gprs);
                    if s {
                        wr_gpr(rd, used_gprs, written_gprs);
                    } else {
                        wr_sp(rd, used_gprs, written_gprs);
                    }
                }
                0b100 => {
                    let opc = (insn >> 29) & 3;
                    rd_gpr(rn, used_gprs);
                    if opc == 3 {
                        wr_gpr(rd, used_gprs, written_gprs);
                    } else {
                        wr_sp(rd, used_gprs, written_gprs);
                    }
                }
                0b101 => {
                    wr_gpr(rd, used_gprs, written_gprs);
                }
                0b110 => {
                    rd_gpr(rn, used_gprs);
                    wr_gpr(rd, used_gprs, written_gprs);
                }
                0b111 => {
                    let rm = (insn >> 16) & 0x1F;
                    rd_gpr(rn, used_gprs);
                    rd_gpr(rm, used_gprs);
                    wr_gpr(rd, used_gprs, written_gprs);
                }
                _ => {}
            }
        }
        0b1010 | 0b1011 => {
            let op0 = (insn >> 29) & 0x7;
            match op0 {
                0b100 => wr_gpr(30, used_gprs, written_gprs), // BL writes X30
                0b001 | 0b101 => rd_gpr(insn & 0x1F, used_gprs), // CBZ/CBNZ/TBZ/TBNZ
                0b110 => {
                    let bit25 = (insn >> 25) & 1;
                    let bit24 = (insn >> 24) & 1;
                    if bit25 == 1 {
                        let opc = (insn >> 21) & 0xF;
                        let op3 = (insn >> 10) & 0x3F;
                        let rn = (insn >> 5) & 0x1F;
                        if (op3 == 2 || op3 == 3) && opc == 2 && rn == 31 {
                            rd_gpr(30, used_gprs); // RETAA/RETAB
                        } else {
                            rd_gpr(rn, used_gprs);
                            if opc == 1 || opc == 9 {
                                wr_gpr(30, used_gprs, written_gprs); // BLR / BLRAA*
                            }
                        }
                    } else if bit24 == 1 && is_dc_zva(insn) {
                        let rt = insn & 0x1F;
                        rd_gpr(rt, used_gprs);
                        mem.note_write(rt);
                    } else if bit24 == 1
                        && (is_mrs_tpidr_el1(insn)
                            || is_mrs_tpidrro_el0(insn)
                            || is_mrs_daif(insn)
                            || is_mrs_cntvct_or_cntpct(insn)
                            || is_mrs_fpcr(insn)
                            || is_mrs_fpsr(insn))
                    {
                        let rt = insn & 0x1F;
                        wr_gpr(rt, used_gprs, written_gprs);
                    }
                }
                _ => {}
            }
        }
        0b0101 | 0b1101 => {
            let op1 = (insn >> 28) & 1;
            let op2 = (insn >> 21) & 0xF;
            let rm = (insn >> 16) & 0x1F;
            let rn = (insn >> 5) & 0x1F;
            let rd = insn & 0x1F;
            if op1 == 0 {
                if (op2 & 0b1000) == 0 || (op2 & 1) == 0 {
                    rd_gpr(rn, used_gprs);
                    rd_gpr(rm, used_gprs);
                    wr_gpr(rd, used_gprs, written_gprs);
                } else {
                    // Add/Sub extended reg
                    let s = ((insn >> 29) & 1) != 0;
                    rd_sp(rn, used_gprs);
                    rd_gpr(rm, used_gprs);
                    if s {
                        wr_gpr(rd, used_gprs, written_gprs);
                    } else {
                        wr_sp(rd, used_gprs, written_gprs);
                    }
                }
            } else if (op2 & 0b1000) != 0 {
                let ra = (insn >> 10) & 0x1F;
                rd_gpr(rn, used_gprs);
                rd_gpr(rm, used_gprs);
                rd_gpr(ra, used_gprs);
                wr_gpr(rd, used_gprs, written_gprs);
            } else {
                match op2 {
                    0b0000 => {
                        if (insn & 0xFFFF_BC1F) == 0x3A00_080D || (insn & 0xFFE0_7C10) == 0xBA00_0400 {
                            // SETF8 / SETF16 / RMIF read Rn only (do not write Rd)
                            rd_gpr(rn, used_gprs);
                        } else {
                            rd_gpr(rn, used_gprs);
                            rd_gpr(rm, used_gprs);
                            wr_gpr(rd, used_gprs, written_gprs);
                        }
                    }
                    0b0100 => {
                        rd_gpr(rn, used_gprs);
                        rd_gpr(rm, used_gprs);
                        wr_gpr(rd, used_gprs, written_gprs);
                    }
                    0b0010 => {
                        rd_gpr(rn, used_gprs);
                        if ((insn >> 11) & 1) == 0 {
                            rd_gpr(rm, used_gprs);
                        }
                    }
                    0b0110 => {
                        if !pauth_enabled {
                            // 1-source PAC*/AUT*/XPAC* fold to NOP (zero register reads/writes).
                            if is_pauth_1src_insn(insn) {
                                return;
                            }
                            // PACGA writes 0 to Rd without reading Rn/Rm.
                            if is_pacga_insn(insn) {
                                wr_gpr(rd, used_gprs, written_gprs);
                                return;
                            }
                        }
                        let op0 = (insn >> 30) & 1;
                        rd_gpr(rn, used_gprs);
                        if op0 == 0 {
                            rd_gpr(rm, used_gprs);
                        }
                        wr_gpr(rd, used_gprs, written_gprs);
                    }
                    _ => {}
                }
            }
        }
        0b0100 | 0b0110 | 0b1100 | 0b1110 => {
            let rn = (insn >> 5) & 0x1F;
            let rt = insn & 0x1F;
            if (insn & 0x3F00_0000) == 0x0800_0000 {
                // Exclusive / Ordered / CAS
                rd_sp(rn, used_gprs);
                let o2 = (insn >> 23) & 1;
                let l = (insn >> 22) & 1;
                let o1 = (insn >> 21) & 1;
                if o2 == 0 && o1 == 0 {
                    mem.exclusive = true;
                    if l == 1 {
                        mem.note_read(rn);
                    } else {
                        mem.note_write(rn);
                    }
                } else if o2 == 1 && o1 == 0 {
                    if l == 1 {
                        mem.note_read(rn);
                    } else {
                        mem.note_write(rn);
                    }
                } else {
                    mem.note_write(rn);
                }
                let rs = (insn >> 16) & 0x1F;
                let rt2 = (insn >> 10) & 0x1F;
                wr_gpr(rt, used_gprs, written_gprs);
                wr_gpr(rs, used_gprs, written_gprs);
                wr_gpr(rt2, used_gprs, written_gprs);
            } else if (insn & 0x3E00_0000) == 0x0C00_0000 {
                // AdvSIMD load/store structures
                let is_post = ((insn >> 23) & 1) != 0;
                let is_load = ((insn >> 22) & 1) != 0;
                let rm = (insn >> 16) & 0x1F;
                rd_sp(rn, used_gprs);
                if is_post {
                    wr_sp(rn, used_gprs, written_gprs);
                    if rm != 31 {
                        rd_gpr(rm, used_gprs);
                    }
                }
                if is_load {
                    mem.note_read(rn);
                } else {
                    mem.note_write(rn);
                }
                for k in 0..4u32 {
                    let vr = (rt + k) & 31;
                    *used_vregs |= 1u32 << vr;
                    *written_vregs |= 1u32 << vr;
                }
            } else if (insn & 0x3B00_0000) == 0x1800_0000 {
                // LDR literal
                let is_simd = ((insn >> 26) & 1) != 0;
                mem.note_read(0);
                if is_simd {
                    *used_vregs |= 1u32 << rt;
                    *written_vregs |= 1u32 << rt;
                } else {
                    wr_gpr(rt, used_gprs, written_gprs);
                }
            } else if (insn & 0x3F20_0C00) == 0x1900_0000 {
                // LDAPUR / STLUR
                let opc = (insn >> 22) & 3;
                rd_sp(rn, used_gprs);
                if opc == 0 {
                    mem.note_write(rn);
                    rd_gpr(rt, used_gprs);
                } else {
                    mem.note_read(rn);
                    wr_gpr(rt, used_gprs, written_gprs);
                }
            } else if (insn & 0x3A00_0000) == 0x2800_0000 {
                // LDP / STP
                let is_simd = ((insn >> 26) & 1) != 0;
                let mode = (insn >> 23) & 3;
                let is_load = ((insn >> 22) & 1) != 0;
                let rt2 = (insn >> 10) & 0x1F;
                rd_sp(rn, used_gprs);
                if mode == 1 || mode == 3 {
                    wr_sp(rn, used_gprs, written_gprs);
                }
                if is_load {
                    mem.note_read(rn);
                } else {
                    mem.note_write(rn);
                }
                if is_simd {
                    *used_vregs |= (1u32 << rt) | (1u32 << rt2);
                    if is_load {
                        *written_vregs |= (1u32 << rt) | (1u32 << rt2);
                    }
                } else if is_load {
                    wr_gpr(rt, used_gprs, written_gprs);
                    wr_gpr(rt2, used_gprs, written_gprs);
                } else {
                    rd_gpr(rt, used_gprs);
                    rd_gpr(rt2, used_gprs);
                }
            } else if (insn & 0x3B00_0000) == 0x3800_0000 || (insn & 0x3B00_0000) == 0x3900_0000 {
                let is_simd = ((insn >> 26) & 1) != 0;
                let is_uimm = ((insn >> 24) & 1) != 0;
                let opc = (insn >> 22) & 3;
                let size = (insn >> 30) & 3;
                // LDRAA / LDRAB (ARMv8.3-PAuth authenticated 64-bit load)
                if (insn & 0xFF20_0400) == 0xF820_0400 {
                    rd_sp(rn, used_gprs);
                    mem.note_read(rn);
                    if ((insn >> 11) & 1) != 0 {
                        wr_sp(rn, used_gprs, written_gprs);
                    }
                    wr_gpr(rt, used_gprs, written_gprs);
                    return;
                }
                // PRFM -> no memory touch needed
                if !is_simd && size == 3 && opc == 2 && is_uimm {
                    return;
                }
                rd_sp(rn, used_gprs);
                if !is_simd && !is_uimm && (insn & 0x3FFF_FC00) == 0x38BF_C000 {
                    mem.note_read(rn);
                } else if !is_simd && !is_uimm && ((insn >> 21) & 1) != 0 && ((insn >> 10) & 3) == 0 {
                    mem.note_write(rn);
                } else if is_simd {
                    if (opc & 1) != 0 {
                        mem.note_read(rn);
                    } else {
                        mem.note_write(rn);
                    }
                } else if opc == 0 {
                    mem.note_write(rn);
                } else {
                    mem.note_read(rn);
                }
                if !is_uimm {
                    if ((insn >> 21) & 1) != 0 {
                        let rm = (insn >> 16) & 0x1F;
                        rd_gpr(rm, used_gprs);
                    } else {
                        let idx_mode = (insn >> 10) & 3;
                        if idx_mode == 1 || idx_mode == 3 {
                            wr_sp(rn, used_gprs, written_gprs);
                        }
                    }
                }
                if is_simd {
                    *used_vregs |= 1u32 << rt;
                    if (opc & 1) != 0 {
                        *written_vregs |= 1u32 << rt;
                    }
                } else if !is_uimm && ((insn >> 21) & 1) != 0 && ((insn >> 10) & 3) == 0 {
                    // LSE atomic or LDAPR
                    wr_gpr(rt, used_gprs, written_gprs);
                } else if opc == 0 {
                    rd_gpr(rt, used_gprs);
                } else {
                    wr_gpr(rt, used_gprs, written_gprs);
                }
            }
        }
        0b0111 | 0b1111 => {
            let rn = (insn >> 5) & 0x1F;
            let rd = insn & 0x1F;
            let rm = (insn >> 16) & 0x1F;
            if (insn & 0x5E00_0000) == 0x1E00_0000 {
                // Scalar FP
                let ftype = (insn >> 22) & 3;
                if (insn & 0xFF00_0000) == 0x1F00_0000 {
                    // FMADD/FMSUB/FNMADD/FNMSUB
                    let ra = (insn >> 10) & 0x1F;
                    *used_vregs |= (1u32 << rn) | (1u32 << rm) | (1u32 << ra) | (1u32 << rd);
                    *written_vregs |= 1u32 << rd;
                    if ftype == 0 {
                        *uses_fma_f32 = true;
                    } else if ftype == 1 {
                        *uses_fma_f64 = true;
                    }
                } else if (insn & 0x7F20_FC00) == 0x1E20_0000 {
                    // Conversion / FMOV GP<->FP
                    let opcode = (insn >> 16) & 7;
                    if opcode == 2 || opcode == 3 || opcode == 7 {
                        // GP -> FP
                        rd_gpr(rn, used_gprs);
                        *used_vregs |= 1u32 << rd;
                        *written_vregs |= 1u32 << rd;
                    } else {
                        // FP -> GP
                        *used_vregs |= 1u32 << rn;
                        wr_gpr(rd, used_gprs, written_gprs);
                    }
                } else if (insn & 0x7F20_0000) == 0x1E00_0000 {
                    // Conversion between fixed-point and FP
                    let rmode = (insn >> 19) & 3;
                    let opcode = (insn >> 16) & 7;
                    if rmode == 0 && (opcode == 2 || opcode == 3) {
                        // Fixed-point GP -> FP (SCVTF / UCVTF)
                        rd_gpr(rn, used_gprs);
                        *used_vregs |= 1u32 << rd;
                        *written_vregs |= 1u32 << rd;
                    } else if rmode == 3 && (opcode == 0 || opcode == 1) {
                        // FP -> Fixed-point GP (FCVTZS / FCVTZU)
                        *used_vregs |= 1u32 << rn;
                        wr_gpr(rd, used_gprs, written_gprs);
                    } else {
                        *used_vregs |= (1u32 << rn) | (1u32 << rd);
                        *written_vregs |= 1u32 << rd;
                    }
                } else {
                    *used_vregs |= (1u32 << rn) | (1u32 << rm) | (1u32 << rd);
                    *written_vregs |= 1u32 << rd;
                }
            } else {
                // AdvSIMD (vector and scalar)
                if (insn & 0xBFE0_8C00) == 0x0E00_0000 {
                    // TBL / TBX: reads Vm, {Vn .. V(n+len-1)}, and (for TBX) Vd; writes Vd.
                    let len = ((insn >> 13) & 3) + 1;
                    for k in 0..len {
                        *used_vregs |= 1u32 << ((rn + k) & 31);
                    }
                    *used_vregs |= (1u32 << rm) | (1u32 << rd);
                    *written_vregs |= 1u32 << rd;
                } else if (insn & 0xFFFF_FC00) == 0x5E28_2800 {
                    // SHA256SU0 Vd.4S, Vn.4S (2-reg; bits [20:16] are fixed 0b01000, not Rm)
                    *used_vregs |= (1u32 << rn) | (1u32 << rd);
                    *written_vregs |= 1u32 << rd;
                } else if (insn & 0x9FE0_8400) == 0x0E00_0400 {
                    // Copy: DUP/INS/UMOV/SMOV
                    let op = ((insn >> 29) & 1) != 0;
                    let imm4 = (insn >> 11) & 0xF;
                    if !op && (imm4 == 0b0001 || imm4 == 0b0011) {
                        rd_gpr(rn, used_gprs);
                        *used_vregs |= 1u32 << rd;
                        *written_vregs |= 1u32 << rd;
                    } else if !op && (imm4 == 0b0101 || imm4 == 0b0111) {
                        *used_vregs |= 1u32 << rn;
                        wr_gpr(rd, used_gprs, written_gprs);
                    } else {
                        *used_vregs |= (1u32 << rn) | (1u32 << rd);
                        *written_vregs |= 1u32 << rd;
                    }
                } else if (insn & 0xFFE0_FC00) == 0x5E00_0400
                    || (insn & 0xDF3E_0C00) == 0x5E20_0800
                {
                    // AdvSIMD Scalar Copy (DUP) / Scalar Two-Register Misc
                    *used_vregs |= (1u32 << rn) | (1u32 << rd);
                    *written_vregs |= 1u32 << rd;
                } else {
                    *used_vregs |= (1u32 << rn) | (1u32 << rm) | (1u32 << rd);
                    *written_vregs |= 1u32 << rd;
                    // Check vector FMLA/FMLS (three same: opcode == 0b11001, u == 0)
                    if (insn & 0x9F20_0400) == 0x0E20_0400 {
                        let u = ((insn >> 29) & 1) != 0;
                        let opcode = (insn >> 11) & 0x1F;
                        let size = (insn >> 22) & 3;
                        if !u && opcode == 0b11001 {
                            if (size & 1) == 0 {
                                *uses_fma_f32 = true;
                            } else {
                                *uses_fma_f64 = true;
                            }
                        }
                    } else if (insn & 0x9F00_0400) == 0x0F00_0000
                        || (insn & 0xDF00_0400) == 0x5F00_0000
                    {
                        // AdvSIMD vector/scalar by-element (H/FP16 uses 4-bit Rm in bits [19:16])
                        let u = ((insn >> 29) & 1) != 0;
                        let opcode = (insn >> 12) & 0xF;
                        let size = (insn >> 22) & 3;
                        if size <= 1 {
                            *used_vregs |= 1u32 << (rm & 0xF);
                        }
                        if !u && (opcode == 0b0001 || opcode == 0b0101) {
                            if size == 2 {
                                *uses_fma_f32 = true;
                            } else if size == 3 {
                                *uses_fma_f64 = true;
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

/// Build the complete analyzed `PageCfg` from a single guest code page slice.
#[allow(clippy::too_many_arguments)]
pub fn build_page_cfg(
    code: &[u8],
    base_va: u64,
    page_size: u32,
    entry_offsets: &[u32],
    max_blocks: usize,
    max_insns_per_block: usize,
    enable_simd: bool,
    fp_trapped: bool,
    enable_structured_loops: bool,
) -> PageCfg {
    build_page_cfg_with_opts(
        code,
        base_va,
        page_size,
        entry_offsets,
        CfgOptions {
            max_blocks,
            max_insns_per_block,
            enable_simd,
            fp_trapped,
            enable_structured_loops,
            pauth_enabled: false,
        },
    )
}

/// Build the complete analyzed `PageCfg` from a single guest code page slice with explicit `CfgOptions`.
pub fn build_page_cfg_with_opts(
    code: &[u8],
    base_va: u64,
    page_size: u32,
    entry_offsets: &[u32],
    opts: CfgOptions,
) -> PageCfg {
    let limit = (code.len() as u32).min(page_size) & !3;
    let mut cfg = build_region_cfg_with_opts(
        base_va,
        page_size,
        entry_offsets,
        opts,
        |va| in_page(va, base_va, limit).map(|off| read_insn(code, off)),
    );
    cfg.min_rel_off = 0;
    cfg.region_span = page_size as u64;
    cfg
}

/// Build an analyzed `PageCfg` over a single page or multi-page region using `fetch_insn(va)`.
/// Follows direct `B`, `B.cond`, `CBZ`/`CBNZ`, `TBZ`/`TBNZ`, and `BL` across page boundaries
/// whenever `fetch_insn(target_va)` returns `Some(insn)`.
#[allow(clippy::too_many_arguments)]
pub fn build_region_cfg<F: FnMut(u64) -> Option<u32>>(
    base_va: u64,
    page_size: u32,
    entry_offsets: &[u32],
    max_blocks: usize,
    max_insns_per_block: usize,
    enable_simd: bool,
    fp_trapped: bool,
    enable_structured_loops: bool,
    fetch_insn: F,
) -> PageCfg {
    build_region_cfg_with_opts(
        base_va,
        page_size,
        entry_offsets,
        CfgOptions {
            max_blocks,
            max_insns_per_block,
            enable_simd,
            fp_trapped,
            enable_structured_loops,
            pauth_enabled: false,
        },
        fetch_insn,
    )
}

/// Build an analyzed `PageCfg` over a single page or multi-page region with explicit `CfgOptions`.
pub fn build_region_cfg_with_opts<F: FnMut(u64) -> Option<u32>>(
    base_va: u64,
    page_size: u32,
    entry_offsets: &[u32],
    opts: CfgOptions,
    mut fetch_insn: F,
) -> PageCfg {
    let CfgOptions {
        max_blocks,
        max_insns_per_block,
        enable_simd,
        fp_trapped,
        enable_structured_loops,
        pauth_enabled,
    } = opts;
    let is_kernel = (base_va >> 55) != 0;
    let mut starts: BTreeSet<i32> = BTreeSet::new();
    let mut external_entries: BTreeSet<i32> = BTreeSet::new();
    let mut worklist: VecDeque<i32> = VecDeque::new();
    let mut visited_starts: BTreeSet<i32> = BTreeSet::new();

    if entry_offsets.is_empty() {
        if fetch_insn(base_va).is_some() {
            starts.insert(0);
            external_entries.insert(0);
            worklist.push_back(0);
        }
    } else {
        for &off in entry_offsets {
            if off < page_size && (off & 3) == 0 && starts.len() < max_blocks {
                let va = base_va.wrapping_add(off as u64);
                if fetch_insn(va).is_some() {
                    let roff = off as i32;
                    starts.insert(roff);
                    external_entries.insert(roff);
                    worklist.push_back(roff);
                }
            }
        }
    }

    // Pass 1: Discover all reachable basic block start offsets across the region.
    while let Some(start_off) = worklist.pop_front() {
        if !visited_starts.insert(start_off) {
            continue;
        }
        let mut off = start_off;
        let mut count = 0usize;
        while count < max_insns_per_block {
            let pc = base_va.wrapping_add(off as i64 as u64);
            let Some(insn) = fetch_insn(pc) else {
                break;
            };
            count += 1;
            match classify_cf(insn, pc, pauth_enabled) {
                CfKind::None => {
                    let Some(next_off) = off.checked_add(4) else {
                        break;
                    };
                    if (next_off as i64) > MAX_REGION_REL_OFF {
                        break;
                    }
                    off = next_off;
                }
                CfKind::BranchImm { target_va, is_bl } => {
                    if let Some(t_off) = rel_off_checked(target_va, base_va) {
                        if fetch_insn(target_va).is_some()
                            && starts.len() < max_blocks
                            && starts.insert(t_off)
                        {
                            worklist.push_back(t_off);
                        }
                    }
                    if is_bl {
                        let ret_va = pc.wrapping_add(4);
                        if let Some(ret_off) = rel_off_checked(ret_va, base_va) {
                            if fetch_insn(ret_va).is_some() {
                                external_entries.insert(ret_off);
                                if starts.len() < max_blocks && starts.insert(ret_off) {
                                    worklist.push_back(ret_off);
                                }
                            }
                        }
                    }
                    break;
                }
                CfKind::BranchCond {
                    taken_va,
                    fallthrough_va,
                } => {
                    for va in [taken_va, fallthrough_va] {
                        if let Some(t_off) = rel_off_checked(va, base_va) {
                            if fetch_insn(va).is_some()
                                && starts.len() < max_blocks
                                && starts.insert(t_off)
                            {
                                worklist.push_back(t_off);
                            }
                        }
                    }
                    break;
                }
                CfKind::Indirect { is_link } => {
                    if is_link {
                        let ret_va = pc.wrapping_add(4);
                        if let Some(ret_off) = rel_off_checked(ret_va, base_va) {
                            if fetch_insn(ret_va).is_some() {
                                external_entries.insert(ret_off);
                                if starts.len() < max_blocks && starts.insert(ret_off) {
                                    worklist.push_back(ret_off);
                                }
                            }
                        }
                    }
                    break;
                }
                CfKind::TrapExit { seed_next } => {
                    if seed_next {
                        let next_va = pc.wrapping_add(4);
                        if let Some(next_off) = rel_off_checked(next_va, base_va) {
                            if let Some(w) = fetch_insn(next_va) {
                                if w != 0 {
                                    external_entries.insert(next_off);
                                    if starts.len() < max_blocks && starts.insert(next_off) {
                                        worklist.push_back(next_off);
                                    }
                                }
                            }
                        }
                    }
                    break;
                }
            }
        }
        // If we hit max_insns_per_block without a terminator, split a continuation block.
        if count == max_insns_per_block {
            let cont_va = base_va.wrapping_add(off as i64 as u64);
            if fetch_insn(cont_va).is_some()
                && starts.len() < max_blocks
                && starts.insert(off)
            {
                worklist.push_back(off);
            }
        }
    }

    // Pass 2: Materialize sorted maximal basic blocks.
    let sorted_starts: Vec<i32> = starts.iter().copied().collect();
    let mut off_to_block: HashMap<i32, usize> = HashMap::with_capacity(sorted_starts.len());
    for (id, &off) in sorted_starts.iter().enumerate() {
        off_to_block.insert(off, id);
    }

    let mut blocks: Vec<BasicBlock> = Vec::with_capacity(sorted_starts.len());
    let mut used_gprs = 0u32;
    let mut gpr_use_counts = [0u16; 32];
    let mut written_gprs = 0u32;
    let mut used_vregs = 0u32;
    let mut written_vregs = 0u32;
    let mut mem_usage = MemUsage::default();
    let mut uses_fma_f32 = false;
    let mut uses_fma_f64 = false;
    let mut uses_crc32 = false;
    let mut uses_sha256 = false;
    let mut num_pic_sites = 0usize;
    let mut min_rel_off = i32::MAX;
    let mut max_rel_end = i32::MIN;

    for (id, &start_off) in sorted_starts.iter().enumerate() {
        if start_off < min_rel_off {
            min_rel_off = start_off;
        }
        let mut insns = Vec::new();
        let mut off = start_off;
        let term = loop {
            let pc = base_va.wrapping_add(off as i64 as u64);
            if insns.len() >= max_insns_per_block {
                break BlockTerm::Fallthrough { next_va: pc };
            }
            if off != start_off && starts.contains(&off) {
                break BlockTerm::Fallthrough { next_va: pc };
            }
            let Some(insn) = fetch_insn(pc) else {
                break BlockTerm::Fallthrough { next_va: pc };
            };
            insns.push(insn);
            if is_crc32_insn(insn) {
                uses_crc32 = true;
            }
            if is_sha256_insn(insn) {
                uses_sha256 = true;
            }
            let mut insn_used_gprs = 0u32;
            scan_insn_usage(
                insn,
                pauth_enabled,
                &mut insn_used_gprs,
                &mut written_gprs,
                &mut used_vregs,
                &mut written_vregs,
                &mut mem_usage,
                &mut uses_fma_f32,
                &mut uses_fma_f64,
            );
            used_gprs |= insn_used_gprs;
            let mut m = insn_used_gprs;
            while m != 0 {
                let r = m.trailing_zeros() as usize;
                gpr_use_counts[r] = gpr_use_counts[r].saturating_add(1);
                m &= m - 1;
            }
            off = off.wrapping_add(4);
            if off > max_rel_end {
                max_rel_end = off;
            }
            match classify_cf(insn, pc, pauth_enabled) {
                CfKind::None => {}
                CfKind::BranchImm { target_va, is_bl } => {
                    break BlockTerm::BranchImm { target_va, is_bl };
                }
                CfKind::BranchCond {
                    taken_va,
                    fallthrough_va,
                } => {
                    break BlockTerm::BranchCond {
                        taken_va,
                        fallthrough_va,
                    };
                }
                CfKind::Indirect { is_link } => {
                    let pic_site = if num_pic_sites < MAX_PIC_SITES {
                        let s = num_pic_sites;
                        num_pic_sites += 1;
                        Some(s)
                    } else {
                        None
                    };
                    break BlockTerm::Indirect { is_link, pic_site };
                }
                CfKind::TrapExit { .. } => {
                    break BlockTerm::TrapExit;
                }
            }
        };

        let mut succ_blocks = Vec::new();
        let mut can_exit_page = false;
        match &term {
            BlockTerm::Fallthrough { next_va } => {
                if let Some(o) = rel_off_checked(*next_va, base_va) {
                    if let Some(&bid) = off_to_block.get(&o) {
                        succ_blocks.push(bid);
                    } else {
                        can_exit_page = true;
                    }
                } else {
                    can_exit_page = true;
                }
            }
            BlockTerm::BranchImm { target_va, .. } => {
                if let Some(o) = rel_off_checked(*target_va, base_va) {
                    if let Some(&bid) = off_to_block.get(&o) {
                        succ_blocks.push(bid);
                    } else {
                        can_exit_page = true;
                    }
                } else {
                    can_exit_page = true;
                }
            }
            BlockTerm::BranchCond {
                taken_va,
                fallthrough_va,
            } => {
                for &va in &[taken_va, fallthrough_va] {
                    if let Some(o) = rel_off_checked(*va, base_va) {
                        if let Some(&bid) = off_to_block.get(&o) {
                            if !succ_blocks.contains(&bid) {
                                succ_blocks.push(bid);
                            }
                        } else {
                            can_exit_page = true;
                        }
                    } else {
                        can_exit_page = true;
                    }
                }
            }
            BlockTerm::Indirect { .. } | BlockTerm::TrapExit => {
                can_exit_page = true;
            }
        }

        let is_self_loop = succ_blocks.contains(&id);
        let insn_count = insns.len();
        blocks.push(BasicBlock {
            id,
            start_off,
            insns,
            term,
            succ_blocks,
            can_exit_page,
            nzcv_live_out: can_exit_page,
            nzcv_live_after: vec![false; insn_count],
            is_self_loop,
            is_external_entry: external_entries.contains(&start_off),
        });
    }

    // Pass 3: Exact backward NZCV liveness dataflow across the CFG.
    // Iterates per-instruction backward so elided dead `ADCS`/`SBCS XZR` (`!live`) neither
    // keeps incoming carry live nor forces `reads_nzcv_native`.
    let n = blocks.len();
    let is_adcs_sbcs_xzr = |insn: u32| -> bool {
        let top = (insn >> 25) & 0xF;
        (top == 0b0101 || top == 0b1101)
            && ((insn >> 28) & 1) == 1
            && ((insn >> 21) & 0xF) == 0b0000
            && ((insn >> 10) & 0x3F) == 0
            && ((insn >> 29) & 1) != 0
            && (insn & 0x1F) == 31
    };
    let block_effects: Vec<Vec<(NzcvEffect, bool)>> = blocks
        .iter()
        .map(|blk| {
            blk.insns
                .iter()
                .map(|&insn| {
                    (
                        classify_nzcv_effect(insn, enable_simd, fp_trapped, is_kernel, pauth_enabled),
                        is_adcs_sbcs_xzr(insn),
                    )
                })
                .collect()
        })
        .collect();

    let mut live_in = vec![false; n];
    let mut live_out = vec![false; n];
    loop {
        let mut changed = false;
        for b_idx in (0..n).rev() {
            let mut out = blocks[b_idx].can_exit_page;
            for &succ in &blocks[b_idx].succ_blocks {
                if live_in[succ] {
                    out = true;
                }
            }
            let mut live = out;
            for &(eff, dead_adc_xzr) in block_effects[b_idx].iter().rev() {
                if dead_adc_xzr && !live {
                    continue;
                }
                if eff.kills {
                    live = false;
                }
                if eff.reads {
                    live = true;
                }
            }
            if out != live_out[b_idx] || live != live_in[b_idx] {
                live_out[b_idx] = out;
                live_in[b_idx] = live;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut reads_nzcv_native = false;
    let mut writes_nzcv = false;
    let mut nzcv_pure_kill_in_block = vec![false; n];
    for (b_idx, blk) in blocks.iter_mut().enumerate() {
        blk.nzcv_live_out = live_out[b_idx];
        let mut live = live_out[b_idx];
        for i in (0..blk.insns.len()).rev() {
            blk.nzcv_live_after[i] = live;
            let (eff, dead_adc_xzr) = block_effects[b_idx][i];
            if dead_adc_xzr && !live {
                continue;
            }
            if eff.native_reads {
                reads_nzcv_native = true;
            }
            if eff.native_writes && live {
                writes_nzcv = true;
            }
            if eff.kills {
                live = false;
            }
            if eff.reads {
                live = true;
            }
        }
        if !live_in[b_idx] {
            for (i, &insn) in blk.insns.iter().enumerate() {
                match classify_pure_nzcv_step(insn, fp_trapped, pauth_enabled) {
                    PureNzcvStep::Kill => {
                        if blk.nzcv_live_after[i] {
                            nzcv_pure_kill_in_block[b_idx] = true;
                            break;
                        }
                    }
                    PureNzcvStep::PurePrefix => {}
                    PureNzcvStep::Impure => break,
                }
            }
        }
    }
    let uses_nzcv = writes_nzcv || reads_nzcv_native;

    // Pass 4: Detect reducible natural loops `[h..=tail]` (including multi-entry loops with
    // interior external entries such as `trigger_off` or `BL` return sites, and nested SelfLoops!).
    let mut natural_loops: HashMap<usize, usize> = HashMap::new();
    let mut loop_interior_entries: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut interior_blocks = vec![false; n];

    if enable_structured_loops && n >= 2 {
        // Compute predecessor lists.
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for b in &blocks {
            for &s in &b.succ_blocks {
                preds[s].push(b.id);
            }
        }
        // Scan for back-edges `tail -> h` with `h < tail`.
        let mut claimed = vec![false; n];
        for h in 0..n {
            if claimed[h] {
                continue;
            }
            // Find the largest `tail > h` that jumps back to `h`.
            let mut max_tail = None;
            for (b, blk) in blocks.iter().enumerate().skip(h + 1) {
                if blk.succ_blocks.contains(&h) {
                    max_tail = Some(b);
                }
            }
            let Some(tail) = max_tail else { continue };
            // Structural invariants for Wasm structured `loop`:
            // - No block in `h..=tail` is already claimed by another natural loop.
            // - No block `k` in `h..=tail` has a back-edge to a DIFFERENT interior block `v` (`h < v < k`),
            //   so every intra-loop edge targets either `h` (NaturalLoop), `k` (SelfLoop), or forward `v > k`.
            let mut valid = true;
            let mut int_entries: Vec<usize> = Vec::new();
            for k in h..=tail {
                if claimed[k] {
                    valid = false;
                    break;
                }
                if blocks[k].succ_blocks.iter().any(|&v| v > h && v < k) {
                    valid = false;
                    break;
                }
                if k > h {
                    let has_external_pred = preds[k].is_empty()
                        || preds[k].iter().any(|&p| p < h || p > tail);
                    if blocks[k].is_external_entry
                        || blocks[k].is_self_loop
                        || has_external_pred
                    {
                        int_entries.push(k);
                    }
                }
            }
            if valid {
                natural_loops.insert(h, tail);
                if !int_entries.is_empty() {
                    loop_interior_entries.insert(h, int_entries);
                }
                for k in h..=tail {
                    claimed[k] = true;
                    if k > h {
                        interior_blocks[k] = true;
                    }
                }
            }
        }
    }

    // Every non-interior block is dispatchable from `entry_pc_off` / `br_table`.
    for (b_idx, blk) in blocks.iter_mut().enumerate() {
        if !interior_blocks[b_idx] {
            blk.is_external_entry = true;
        }
    }
    for entries in loop_interior_entries.values() {
        for &k in entries {
            blocks[k].is_external_entry = true;
        }
    }

    let (min_rel_off, region_span) = if min_rel_off <= max_rel_end {
        (min_rel_off, (max_rel_end as i64 - min_rel_off as i64) as u64)
    } else {
        (0, page_size as u64)
    };

    PageCfg {
        base_va,
        page_size,
        min_rel_off,
        region_span,
        blocks,
        off_to_block,
        natural_loops,
        loop_interior_entries,
        interior_blocks,
        used_gprs,
        gpr_use_counts,
        written_gprs,
        used_vregs,
        written_vregs,
        uses_memory: mem_usage.any(),
        uses_sp_mem: mem_usage.sp_any(),
        uses_fp_mem: mem_usage.fp_any(),
        uses_other_mem: mem_usage.other_any(),
        mem_usage,
        uses_fma_f32,
        uses_fma_f64,
        uses_crc32,
        uses_sha256,
        num_pic_sites,
        uses_nzcv,
        writes_nzcv,
        nzcv_live_in: live_in,
        nzcv_pure_kill_in_block,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PureNzcvStep {
    Kill,
    PurePrefix,
    Impure,
}

/// Classify whether `insn` is a guaranteed pure native NZCV kill, a guaranteed non-faulting
/// non-memory non-fallback prefix that does not read NZCV, or potentially faulting/observing.
fn classify_pure_nzcv_step(insn: u32, fp_trapped: bool, pauth_enabled: bool) -> PureNzcvStep {
    let top = (insn >> 25) & 0xF;
    match top {
        0b1000 | 0b1001 => {
            let op0 = (insn >> 23) & 0x7;
            let sf = (insn >> 31) != 0;
            match op0 {
                0b000 | 0b001 => PureNzcvStep::PurePrefix, // ADR / ADRP
                0b010 | 0b011 => {
                    if ((insn >> 22) & 3) > 1 {
                        return PureNzcvStep::Impure;
                    }
                    if ((insn >> 29) & 1) != 0 {
                        PureNzcvStep::Kill
                    } else {
                        PureNzcvStep::PurePrefix
                    }
                }
                0b100 => {
                    let n = (insn >> 22) & 1;
                    let immr = (insn >> 16) & 0x3F;
                    let imms = (insn >> 10) & 0x3F;
                    if (!sf && n != 0) || decode_bitmasks(n, imms, immr, true).is_none() {
                        return PureNzcvStep::Impure;
                    }
                    if ((insn >> 29) & 3) == 3 {
                        PureNzcvStep::Kill
                    } else {
                        PureNzcvStep::PurePrefix
                    }
                }
                0b101 => {
                    let opc = (insn >> 29) & 3;
                    let hw = (insn >> 21) & 3;
                    if opc != 1 && (sf || hw < 2) {
                        PureNzcvStep::PurePrefix
                    } else {
                        PureNzcvStep::Impure
                    }
                }
                0b110 => {
                    let opc = (insn >> 29) & 3;
                    let n = (insn >> 22) & 1;
                    let immr = (insn >> 16) & 0x3F;
                    let imms = (insn >> 10) & 0x3F;
                    if opc <= 2
                        && (sf == (n != 0))
                        && (sf || (immr < 32 && imms < 32))
                        && decode_bitmasks(n, imms, immr, false).is_some()
                    {
                        PureNzcvStep::PurePrefix
                    } else {
                        PureNzcvStep::Impure
                    }
                }
                _ => PureNzcvStep::Impure,
            }
        }
        0b0101 | 0b1101 => {
            let sf = (insn >> 31) != 0;
            let op1 = (insn >> 28) & 1;
            let op2 = (insn >> 21) & 0xF;
            if op1 == 0 {
                if (op2 & 0b1000) == 0 {
                    let imm6 = (insn >> 10) & 0x3F;
                    if !sf && imm6 >= 32 {
                        return PureNzcvStep::Impure;
                    }
                    if ((insn >> 29) & 3) == 3 {
                        PureNzcvStep::Kill
                    } else {
                        PureNzcvStep::PurePrefix
                    }
                } else if (op2 & 1) == 0 {
                    let shift = (insn >> 22) & 3;
                    let imm6 = (insn >> 10) & 0x3F;
                    if shift == 3 || (!sf && imm6 >= 32) {
                        return PureNzcvStep::Impure;
                    }
                    if ((insn >> 29) & 1) != 0 {
                        PureNzcvStep::Kill
                    } else {
                        PureNzcvStep::PurePrefix
                    }
                } else {
                    let opt = (insn >> 22) & 3;
                    let imm3 = (insn >> 10) & 7;
                    if opt != 0 || imm3 > 4 {
                        return PureNzcvStep::Impure;
                    }
                    if ((insn >> 29) & 1) != 0 {
                        PureNzcvStep::Kill
                    } else {
                        PureNzcvStep::PurePrefix
                    }
                }
            } else if (op2 & 0b1000) != 0 {
                if ((insn >> 29) & 3) == 0 && ((insn >> 21) & 7) == 0 {
                    PureNzcvStep::PurePrefix
                } else {
                    PureNzcvStep::Impure
                }
            } else if op2 == 0b0110 && !pauth_enabled && (is_pauth_1src_insn(insn) || is_pacga_insn(insn)) {
                PureNzcvStep::PurePrefix
            } else {
                PureNzcvStep::Impure
            }
        }
        0b1010 | 0b1011 => {
            if is_pure_nop_sys_ex(insn, true, pauth_enabled) {
                PureNzcvStep::PurePrefix
            } else {
                PureNzcvStep::Impure
            }
        }
        0b0111 | 0b1111 => {
            if !fp_trapped && (insn & 0x5E00_0000) == 0x1E00_0000 {
                let m = (insn >> 31) & 1;
                let s = (insn >> 29) & 1;
                let ftype = (insn >> 22) & 3;
                let bit24 = (insn >> 24) & 1;
                let bit21 = (insn >> 21) & 1;
                let bits14_10 = (insn >> 10) & 0x1F;
                if m == 0 && s == 0 && bit24 == 0 && bit21 == 1 && (ftype == 0 || ftype == 1) && bits14_10 == 0b01000 {
                    return PureNzcvStep::Kill;
                }
            }
            PureNzcvStep::Impure
        }
        _ => PureNzcvStep::Impure,
    }
}
