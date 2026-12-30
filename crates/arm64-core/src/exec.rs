use crate::cpu::{Cpu, ExitReason};
use crate::decode::{
    add_with_carry_32, add_with_carry_64, crc32_update, decode_bitmasks, extend_reg, ror_n,
    shift_reg, sign_extend,
};
use crate::exception::{self, ExceptionClass};
use crate::mmu::{self, AccessType};
use crate::psci;
use crate::sysreg;
use crate::SystemBus;

#[cold]
pub fn undefined_insn(cpu: &mut Cpu, insn: u32) {
    let pc = cpu.pc;
    cpu.record_undef(pc, insn);
    if cpu.stop_on_undef {
        cpu.halt_reason = Some(ExitReason::UndefinedInstruction { pc, insn });
        return;
    }
    exception::take_sync_exception(cpu, ExceptionClass::Unknown, 0, None);
}

#[inline(always)]
pub fn execute_insn<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, insn: u32) {
    match (insn >> 25) & 0xF {
        0b1000 | 0b1001 => exec_dp_imm(cpu, insn),
        0b1010 | 0b1011 => exec_branch_sys(cpu, bus, insn),
        0b0100 | 0b0110 | 0b1100 | 0b1110 => exec_ldst(cpu, bus, insn),
        0b0101 | 0b1101 => exec_dp_reg(cpu, insn),
        0b0111 | 0b1111 => crate::exec_fp::exec_fp_simd(cpu, insn),
        _ => undefined_insn(cpu, insn),
    }
}

// ============================================================================
// Data Processing - Immediate (op0 = 100x)
// ============================================================================
#[inline(always)]
fn exec_dp_imm(cpu: &mut Cpu, insn: u32) {
    let op0 = (insn >> 23) & 0x7;
    match op0 {
        // PC-rel addressing: ADR / ADRP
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
            let base = if is_adrp { cpu.pc & !0xFFF } else { cpu.pc };
            cpu.set_reg(rd, base.wrapping_add(offset));
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        // Add/subtract (immediate)
        0b010 | 0b011 => {
            let sf = (insn >> 31) != 0;
            let op = ((insn >> 30) & 1) != 0; // 0=ADD, 1=SUB
            let s = ((insn >> 29) & 1) != 0;
            let sh = (insn >> 22) & 3;
            if sh >= 2 {
                undefined_insn(cpu, insn);
                return;
            }
            let imm12 = ((insn >> 10) & 0xFFF) as u64;
            let imm = if sh == 1 { imm12 << 12 } else { imm12 };
            let rn = (insn >> 5) & 0x1F;
            let rd = insn & 0x1F;
            let lhs = cpu.reg_sp(rn);

            let res = if sf {
                let (r, n, z, c, v) = if op {
                    add_with_carry_64(lhs, !imm, true)
                } else {
                    add_with_carry_64(lhs, imm, false)
                };
                if s {
                    cpu.set_nzcv(n, z, c, v);
                }
                r
            } else {
                let (r, n, z, c, v) = if op {
                    add_with_carry_32(lhs as u32, !(imm as u32), true)
                } else {
                    add_with_carry_32(lhs as u32, imm as u32, false)
                };
                if s {
                    cpu.set_nzcv(n, z, c, v);
                }
                r as u64
            };

            if s {
                cpu.set_reg(rd, res);
            } else {
                cpu.set_reg_sp(rd, res);
            }
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        // Logical (immediate)
        0b100 => {
            let sf = (insn >> 31) != 0;
            let opc = (insn >> 29) & 3;
            let n = (insn >> 22) & 1;
            let immr = (insn >> 16) & 0x3F;
            let imms = (insn >> 10) & 0x3F;
            let rn = (insn >> 5) & 0x1F;
            let rd = insn & 0x1F;
            if !sf && n != 0 {
                undefined_insn(cpu, insn);
                return;
            }
            let Some((wmask, _)) = decode_bitmasks(n, imms, immr, true) else {
                undefined_insn(cpu, insn);
                return;
            };
            let imm = if sf { wmask } else { wmask & 0xFFFF_FFFF };
            let lhs = if sf {
                cpu.reg(rn)
            } else {
                cpu.reg(rn) & 0xFFFF_FFFF
            };
            let res = match opc {
                0 => lhs & imm,
                1 => lhs | imm,
                2 => lhs ^ imm,
                _ => {
                    let r = lhs & imm;
                    let neg = if sf { (r >> 63) != 0 } else { (r >> 31) != 0 };
                    cpu.set_nzcv(neg, r == 0, false, false);
                    r
                }
            };
            if opc == 3 {
                cpu.set_reg(rd, res);
            } else {
                cpu.set_reg_sp(rd, res);
            }
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        // Move wide (immediate): MOVN / MOVZ / MOVK
        0b101 => {
            let sf = (insn >> 31) != 0;
            let opc = (insn >> 29) & 3;
            let hw = (insn >> 21) & 3;
            let imm16 = ((insn >> 5) & 0xFFFF) as u64;
            let rd = insn & 0x1F;
            if (!sf && hw >= 2) || opc == 1 {
                undefined_insn(cpu, insn);
                return;
            }
            let pos = hw * 16;
            let mut res = match opc {
                0 => !(imm16 << pos), // MOVN
                2 => imm16 << pos,    // MOVZ
                3 => {
                    // MOVK
                    let old = cpu.reg(rd);
                    (old & !(0xFFFFu64 << pos)) | (imm16 << pos)
                }
                _ => unreachable!(),
            };
            if !sf {
                res &= 0xFFFF_FFFF;
            }
            cpu.set_reg(rd, res);
            cpu.pc = cpu.pc.wrapping_add(4);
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
                undefined_insn(cpu, insn);
                return;
            }
            let Some((wmask, tmask)) = decode_bitmasks(n, imms, immr, false) else {
                undefined_insn(cpu, insn);
                return;
            };
            let width = if sf { 64 } else { 32 };
            let reg_mask = if sf { u64::MAX } else { 0xFFFF_FFFF };
            let src = cpu.reg(rn) & reg_mask;
            let ror_src = ror_n(src, immr, width);
            let res = match opc {
                0 => {
                    // SBFM
                    let bot = ror_src & wmask;
                    let sign_bit = (src >> imms) & 1;
                    let top = if sign_bit != 0 { u64::MAX } else { 0 };
                    ((top & !tmask) | (bot & tmask)) & reg_mask
                }
                1 => {
                    // BFM
                    let dst = cpu.reg(rd) & reg_mask;
                    let bot = (dst & !wmask) | (ror_src & wmask);
                    ((dst & !tmask) | (bot & tmask)) & reg_mask
                }
                2 => {
                    // UBFM
                    (ror_src & wmask & tmask) & reg_mask
                }
                _ => unreachable!(),
            };
            cpu.set_reg(rd, res);
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        // Extract: EXTR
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
                undefined_insn(cpu, insn);
                return;
            }
            let res = if sf {
                let hi = cpu.reg(rn);
                let lo = cpu.reg(rm);
                if imms == 0 {
                    lo
                } else {
                    (lo >> imms) | (hi << (64 - imms))
                }
            } else {
                let hi = (cpu.reg(rn) as u32) as u64;
                let lo = (cpu.reg(rm) as u32) as u64;
                let combined = (hi << 32) | lo;
                ((combined >> imms) as u32) as u64
            };
            cpu.set_reg(rd, res);
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        _ => unreachable!(),
    }
}

// ============================================================================
// Branches, Exception Generating, and System Instructions (op0 = 101x)
// ============================================================================
#[inline(always)]
fn exec_branch_sys<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, insn: u32) {
    let op0 = (insn >> 29) & 0x7;
    match op0 {
        // Unconditional branch (immediate): B / BL
        0b000 | 0b100 => {
            let is_bl = (insn >> 31) != 0;
            let imm26 = (insn & 0x03FF_FFFF) as u64;
            let offset = sign_extend(imm26 << 2, 28);
            if is_bl {
                cpu.x[30] = cpu.pc.wrapping_add(4);
            }
            cpu.pc = cpu.pc.wrapping_add(offset);
        }
        // Compare and branch (immediate): CBZ / CBNZ
        0b001 | 0b101 if ((insn >> 25) & 1) == 0 => {
            let sf = (insn >> 31) != 0;
            let is_cbnz = ((insn >> 24) & 1) != 0;
            let imm19 = ((insn >> 5) & 0x7_FFFF) as u64;
            let rt = insn & 0x1F;
            let val = if sf {
                cpu.reg(rt)
            } else {
                cpu.reg(rt) & 0xFFFF_FFFF
            };
            let take = if is_cbnz { val != 0 } else { val == 0 };
            if take {
                cpu.pc = cpu.pc.wrapping_add(sign_extend(imm19 << 2, 21));
            } else {
                cpu.pc = cpu.pc.wrapping_add(4);
            }
        }
        // Test and branch (immediate): TBZ / TBNZ
        0b001 | 0b101 => {
            let b5 = (insn >> 31) & 1;
            let is_tbnz = ((insn >> 24) & 1) != 0;
            let b40 = (insn >> 19) & 0x1F;
            let bit_pos = (b5 << 5) | b40;
            let imm14 = ((insn >> 5) & 0x3FFF) as u64;
            let rt = insn & 0x1F;
            let bit = (cpu.reg(rt) >> bit_pos) & 1;
            let take = if is_tbnz { bit != 0 } else { bit == 0 };
            if take {
                cpu.pc = cpu.pc.wrapping_add(sign_extend(imm14 << 2, 16));
            } else {
                cpu.pc = cpu.pc.wrapping_add(4);
            }
        }
        // Conditional branch (immediate): B.cond
        0b010 if ((insn >> 24) & 3) == 0 => {
            let o0 = (insn >> 4) & 1;
            if o0 != 0 {
                undefined_insn(cpu, insn);
                return;
            }
            let cond = insn & 0xF;
            let imm19 = ((insn >> 5) & 0x7_FFFF) as u64;
            if cpu.eval_cond(cond) {
                cpu.pc = cpu.pc.wrapping_add(sign_extend(imm19 << 2, 21));
            } else {
                cpu.pc = cpu.pc.wrapping_add(4);
            }
        }
        // Exception generation, System, Unconditional branch (register)
        0b110 => {
            let bit25 = (insn >> 25) & 1;
            let bit24 = (insn >> 24) & 1;
            if bit25 == 0 && bit24 == 0 {
                // Exception generation: SVC / HVC / SMC / BRK / HLT
                let opc = (insn >> 21) & 0x7;
                let imm16 = (insn >> 5) & 0xFFFF;
                let ll = insn & 0x3;
                let op2 = (insn >> 2) & 0x7;
                if op2 != 0 {
                    undefined_insn(cpu, insn);
                    return;
                }
                match (opc, ll) {
                    (0, 1) => {
                        // SVC #imm16
                        exception::take_sync_exception(cpu, ExceptionClass::SvcAArch64, imm16, None);
                    }
                    (0, 2) => {
                        // HVC #imm16 -> PSCI 1.0 handler
                        psci::handle_hvc(cpu, bus);
                    }
                    (0, 3) => {
                        // SMC #imm16 -> route as PSCI/SMCCC
                        psci::handle_hvc(cpu, bus);
                    }
                    (1, 0) => {
                        // BRK #imm16
                        exception::take_sync_exception(cpu, ExceptionClass::BrkAArch64, imm16, None);
                    }
                    (2, 0) => {
                        // HLT #imm16
                        exception::take_sync_exception(cpu, ExceptionClass::Unknown, 0, None);
                    }
                    _ => undefined_insn(cpu, insn),
                }
            } else if bit25 == 0 && bit24 == 1 {
                // System instructions (0xD500_0000..0xD5FF_FFFF)
                exec_system(cpu, bus, insn);
            } else if bit25 == 1 {
                // Unconditional branch (register): BR / BLR / RET / ERET / DRPS and PAC variants
                // Note: bit24 is opc[3] (1 for BRAA/BRAB/BLRAA/BLRAB, 0 for non-PAC and *Z/RETAA/ERETAA).
                let opc = (insn >> 21) & 0xF;
                let op2 = (insn >> 16) & 0x1F;
                let op3 = (insn >> 10) & 0x3F;
                let rn = (insn >> 5) & 0x1F;
                let op4 = insn & 0x1F;
                if op2 != 0x1F {
                    undefined_insn(cpu, insn);
                    return;
                }
                if op3 == 0 && op4 == 0 {
                    match opc {
                        0 => {
                            // BR Xn
                            cpu.pc = cpu.reg(rn);
                        }
                        1 => {
                            // BLR Xn
                            let target = cpu.reg(rn);
                            cpu.x[30] = cpu.pc.wrapping_add(4);
                            cpu.pc = target;
                        }
                        2 => {
                            // RET Xn (default X30)
                            cpu.pc = cpu.reg(rn);
                        }
                        4 => {
                            // ERET
                            exception::eret(cpu);
                        }
                        5 => {
                            // DRPS -> NOP at EL1
                            cpu.pc = cpu.pc.wrapping_add(4);
                        }
                        _ => undefined_insn(cpu, insn),
                    }
                } else if op3 == 2 || op3 == 3 {
                    // Pointer authentication branch/return variants (pass-through when PAC disabled)
                    match (opc, op4) {
                        (0, 31) | (8, _) => {
                            // BRAAZ / BRABZ / BRAA / BRAB
                            cpu.pc = cpu.reg(rn);
                        }
                        (1, 31) | (9, _) => {
                            // BLRAAZ / BLRABZ / BLRAA / BLRAB
                            let target = cpu.reg(rn);
                            cpu.x[30] = cpu.pc.wrapping_add(4);
                            cpu.pc = target;
                        }
                        (2, 31) if rn == 31 => {
                            // RETAA / RETAB
                            cpu.pc = cpu.x[30];
                        }
                        (4, 31) if rn == 31 => {
                            // ERETAA / ERETAB
                            exception::eret(cpu);
                        }
                        _ => undefined_insn(cpu, insn),
                    }
                } else {
                    undefined_insn(cpu, insn);
                }
            } else {
                undefined_insn(cpu, insn);
            }
        }
        _ => undefined_insn(cpu, insn),
    }
}

fn exec_system<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, insn: u32) {
    let l = (insn >> 21) & 1;
    let op0 = (insn >> 19) & 0x3;
    let op1 = (insn >> 16) & 0x7;
    let crn = (insn >> 12) & 0xF;
    let crm = (insn >> 8) & 0xF;
    let op2 = (insn >> 5) & 0x7;
    let rt = insn & 0x1F;

    if op0 == 0 && l == 0 {
        if crn == 2 && rt == 31 && op1 == 3 {
            // Hints: NOP, YIELD, WFE, WFI, SEV, SEVL, BTI, etc.
            match (crm, op2) {
                (0, 3) => {
                    // WFI
                    cpu.pc = cpu.pc.wrapping_add(4);
                    cpu.wfi_waiting = true;
                }
                (0, 2) => {
                    // WFE: in single-vCPU mode nudge virtual timer; in SMP yield cleanly so
                    // spinlock waiters never starve the lock holder on contended hosts.
                    cpu.pc = cpu.pc.wrapping_add(4);
                    if bus.is_smp() {
                        bus.smp_wfe(cpu);
                    } else if (cpu.pstate & (crate::cpu::PSTATE_I | crate::cpu::PSTATE_F)) != 0
                        && !bus.gic().has_pending_any()
                    {
                        cpu.timer.nudge_wfe();
                        cpu.timer.sync_to_gic(cpu.insn_count, bus.gic_mut());
                    }
                }
                (0, 4) => {
                    // SEV
                    if bus.is_smp() {
                        bus.smp_sev();
                    }
                    cpu.pc = cpu.pc.wrapping_add(4);
                }
                _ => {
                    // NOP / YIELD / SEVL / BTI / XPACLRI / CSDB / etc.
                    cpu.pc = cpu.pc.wrapping_add(4);
                }
            }
            return;
        }
        if crn == 3 && rt == 31 && op1 == 3 {
            // Barriers: CLREX, DSB, DMB, ISB, SB
            match op2 {
                2 => cpu.clear_exclusive(), // CLREX
                4 => {
                    // DSB
                    if bus.is_smp() {
                        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                        if cpu.pending_tlbi_ish {
                            bus.smp_dsb_ish(cpu);
                        }
                    }
                }
                5 => {
                    // DMB
                    if bus.is_smp() {
                        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    }
                }
                6 => cpu.invalidate_fetch_cache(), // ISB
                _ => {} // SB / other
            }
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        if crn == 4 && rt == 31 {
            // MSR <pstatefield>, #imm
            sysreg::msr_imm(cpu, op1, crm, op2);
            return;
        }
        undefined_insn(cpu, insn);
        return;
    }

    if op0 == 1 {
        if l == 0 {
            sysreg::sys_op(cpu, bus, op1, crn, crm, op2, rt);
        } else {
            // SYSL
            cpu.set_reg(rt, 0);
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        return;
    }

    // op0 == 2 or 3: MSR / MRS
    if l == 1 {
        sysreg::mrs(cpu, bus, op0, op1, crn, crm, op2, rt);
    } else {
        sysreg::msr(cpu, bus, op0, op1, crn, crm, op2, rt);
    }
}

// ============================================================================
// Data Processing - Register (op0 = x101)
// ============================================================================
#[inline(always)]
fn exec_dp_reg(cpu: &mut Cpu, insn: u32) {
    let op0 = (insn >> 30) & 1;
    let op1 = (insn >> 28) & 1;
    let op2 = (insn >> 21) & 0xF;

    if op1 == 0 {
        if (op2 & 0b1000) == 0 {
            // Logical (shifted register)
            let sf = (insn >> 31) != 0;
            let opc = (insn >> 29) & 3;
            let shift_type = (insn >> 22) & 3;
            let n_inv = ((insn >> 21) & 1) != 0;
            let rm = (insn >> 16) & 0x1F;
            let imm6 = (insn >> 10) & 0x3F;
            let rn = (insn >> 5) & 0x1F;
            let rd = insn & 0x1F;
            if !sf && imm6 >= 32 {
                undefined_insn(cpu, insn);
                return;
            }
            let mask = if sf { u64::MAX } else { 0xFFFF_FFFF };
            let lhs = cpu.reg(rn) & mask;
            let mut rhs = shift_reg(cpu.reg(rm), shift_type, imm6, sf);
            if n_inv {
                rhs = (!rhs) & mask;
            }
            let res = match opc {
                0 => lhs & rhs,
                1 => lhs | rhs,
                2 => lhs ^ rhs,
                _ => {
                    let r = lhs & rhs;
                    let neg = if sf { (r >> 63) != 0 } else { (r >> 31) != 0 };
                    cpu.set_nzcv(neg, r == 0, false, false);
                    r
                }
            };
            cpu.set_reg(rd, res & mask);
            cpu.pc = cpu.pc.wrapping_add(4);
        } else if (op2 & 1) == 0 {
            // Add/subtract (shifted register)
            let sf = (insn >> 31) != 0;
            let op = ((insn >> 30) & 1) != 0;
            let s = ((insn >> 29) & 1) != 0;
            let shift_type = (insn >> 22) & 3;
            let rm = (insn >> 16) & 0x1F;
            let imm6 = (insn >> 10) & 0x3F;
            let rn = (insn >> 5) & 0x1F;
            let rd = insn & 0x1F;
            if shift_type == 3 || (!sf && imm6 >= 32) {
                undefined_insn(cpu, insn);
                return;
            }
            let lhs = cpu.reg(rn);
            let rhs = shift_reg(cpu.reg(rm), shift_type, imm6, sf);
            let res = if sf {
                let (r, n, z, c, v) = if op {
                    add_with_carry_64(lhs, !rhs, true)
                } else {
                    add_with_carry_64(lhs, rhs, false)
                };
                if s {
                    cpu.set_nzcv(n, z, c, v);
                }
                r
            } else {
                let (r, n, z, c, v) = if op {
                    add_with_carry_32(lhs as u32, !(rhs as u32), true)
                } else {
                    add_with_carry_32(lhs as u32, rhs as u32, false)
                };
                if s {
                    cpu.set_nzcv(n, z, c, v);
                }
                r as u64
            };
            cpu.set_reg(rd, res);
            cpu.pc = cpu.pc.wrapping_add(4);
        } else {
            // Add/subtract (extended register)
            let sf = (insn >> 31) != 0;
            let op = ((insn >> 30) & 1) != 0;
            let s = ((insn >> 29) & 1) != 0;
            let opt = (insn >> 22) & 3;
            let rm = (insn >> 16) & 0x1F;
            let option = (insn >> 13) & 7;
            let imm3 = (insn >> 10) & 7;
            let rn = (insn >> 5) & 0x1F;
            let rd = insn & 0x1F;
            if opt != 0 || imm3 > 4 {
                undefined_insn(cpu, insn);
                return;
            }
            let lhs = cpu.reg_sp(rn);
            let rhs = extend_reg(cpu.reg(rm), option, imm3, sf);
            let res = if sf {
                let (r, n, z, c, v) = if op {
                    add_with_carry_64(lhs, !rhs, true)
                } else {
                    add_with_carry_64(lhs, rhs, false)
                };
                if s {
                    cpu.set_nzcv(n, z, c, v);
                }
                r
            } else {
                let (r, n, z, c, v) = if op {
                    add_with_carry_32(lhs as u32, !(rhs as u32), true)
                } else {
                    add_with_carry_32(lhs as u32, rhs as u32, false)
                };
                if s {
                    cpu.set_nzcv(n, z, c, v);
                }
                r as u64
            };
            if s {
                cpu.set_reg(rd, res);
            } else {
                cpu.set_reg_sp(rd, res);
            }
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        return;
    }

    // op1 == 1
    let sf = (insn >> 31) != 0;
    if (op2 & 0b1000) != 0 {
        // Data processing (3 source): MADD / MSUB / SMADDL / SMSUBL / SMULH / UMADDL / UMSUBL / UMULH
        let op54 = (insn >> 29) & 3;
        let op31 = (insn >> 21) & 7;
        let rm = (insn >> 16) & 0x1F;
        let o0 = (insn >> 15) & 1;
        let ra = (insn >> 10) & 0x1F;
        let rn = (insn >> 5) & 0x1F;
        let rd = insn & 0x1F;
        if op54 != 0 {
            undefined_insn(cpu, insn);
            return;
        }
        let res = match (sf, op31, o0) {
            (false, 0, 0) => {
                // MADD 32
                let a = cpu.reg(ra) as u32;
                let n = cpu.reg(rn) as u32;
                let m = cpu.reg(rm) as u32;
                a.wrapping_add(n.wrapping_mul(m)) as u64
            }
            (false, 0, 1) => {
                // MSUB 32
                let a = cpu.reg(ra) as u32;
                let n = cpu.reg(rn) as u32;
                let m = cpu.reg(rm) as u32;
                a.wrapping_sub(n.wrapping_mul(m)) as u64
            }
            (true, 0, 0) => {
                // MADD 64
                cpu.reg(ra).wrapping_add(cpu.reg(rn).wrapping_mul(cpu.reg(rm)))
            }
            (true, 0, 1) => {
                // MSUB 64
                cpu.reg(ra).wrapping_sub(cpu.reg(rn).wrapping_mul(cpu.reg(rm)))
            }
            (true, 1, 0) => {
                // SMADDL
                let n = (cpu.reg(rn) as u32 as i32) as i64;
                let m = (cpu.reg(rm) as u32 as i32) as i64;
                cpu.reg(ra).wrapping_add((n.wrapping_mul(m)) as u64)
            }
            (true, 1, 1) => {
                // SMSUBL
                let n = (cpu.reg(rn) as u32 as i32) as i64;
                let m = (cpu.reg(rm) as u32 as i32) as i64;
                cpu.reg(ra).wrapping_sub((n.wrapping_mul(m)) as u64)
            }
            (true, 2, 0) => {
                // SMULH
                let n = (cpu.reg(rn) as i64) as i128;
                let m = (cpu.reg(rm) as i64) as i128;
                ((n.wrapping_mul(m)) >> 64) as u64
            }
            (true, 5, 0) => {
                // UMADDL
                let n = (cpu.reg(rn) as u32) as u64;
                let m = (cpu.reg(rm) as u32) as u64;
                cpu.reg(ra).wrapping_add(n.wrapping_mul(m))
            }
            (true, 5, 1) => {
                // UMSUBL
                let n = (cpu.reg(rn) as u32) as u64;
                let m = (cpu.reg(rm) as u32) as u64;
                cpu.reg(ra).wrapping_sub(n.wrapping_mul(m))
            }
            (true, 6, 0) => {
                // UMULH
                let n = cpu.reg(rn) as u128;
                let m = cpu.reg(rm) as u128;
                ((n.wrapping_mul(m)) >> 64) as u64
            }
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        cpu.set_reg(rd, res);
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // op1 == 1, op2[3] == 0
    match op2 {
        0b0000 => {
            // FlagM: SETF8 / SETF16 (0011_1010_0000_0000_0 sz 00_10_Rn_01101)
            if (insn & 0xFFFF_BC1F) == 0x3A00_080D {
                let rn = (insn >> 5) & 0x1F;
                let xn = cpu.reg(rn);
                let top = if (insn & 0x4000) != 0 { 15u32 } else { 7u32 };
                let sign = ((xn >> top) & 1) != 0;
                let next = ((xn >> (top + 1)) & 1) != 0;
                let is_zero = (xn & ((2u64 << top) - 1)) == 0;
                cpu.set_nzcv(sign, is_zero, cpu.flag_c(), sign ^ next);
                cpu.pc = cpu.pc.wrapping_add(4);
                return;
            }
            // FlagM: RMIF Xn, #shift, #mask (1011_1010_000_imm6_00001_Rn_0_mask4)
            if (insn & 0xFFE0_7C10) == 0xBA00_0400 {
                let rn = (insn >> 5) & 0x1F;
                let shift = (insn >> 15) & 63;
                let mask = insn & 0xF;
                let rot = cpu.reg(rn).rotate_right(shift) as u32;
                let old_nzcv = ((cpu.pstate >> 28) as u32) & 0xF;
                let new_nzcv = (old_nzcv & !mask) | (rot & mask);
                cpu.set_nzcv(
                    (new_nzcv & 8) != 0,
                    (new_nzcv & 4) != 0,
                    (new_nzcv & 2) != 0,
                    (new_nzcv & 1) != 0,
                );
                cpu.pc = cpu.pc.wrapping_add(4);
                return;
            }
            // Add/subtract with carry: ADC / ADCS / SBC / SBCS
            if ((insn >> 10) & 0x3F) != 0 {
                undefined_insn(cpu, insn);
                return;
            }
            let op = ((insn >> 30) & 1) != 0;
            let s = ((insn >> 29) & 1) != 0;
            let rm = (insn >> 16) & 0x1F;
            let rn = (insn >> 5) & 0x1F;
            let rd = insn & 0x1F;
            let cin = cpu.flag_c();
            let lhs = cpu.reg(rn);
            let rhs = cpu.reg(rm);
            let res = if sf {
                let (r, n, z, c, v) = if op {
                    add_with_carry_64(lhs, !rhs, cin)
                } else {
                    add_with_carry_64(lhs, rhs, cin)
                };
                if s {
                    cpu.set_nzcv(n, z, c, v);
                }
                r
            } else {
                let (r, n, z, c, v) = if op {
                    add_with_carry_32(lhs as u32, !(rhs as u32), cin)
                } else {
                    add_with_carry_32(lhs as u32, rhs as u32, cin)
                };
                if s {
                    cpu.set_nzcv(n, z, c, v);
                }
                r as u64
            };
            cpu.set_reg(rd, res);
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        0b0010 => {
            // Conditional compare (register / immediate): CCMN / CCMP
            let op = ((insn >> 30) & 1) != 0;
            let s = ((insn >> 29) & 1) != 0;
            let is_imm = ((insn >> 11) & 1) != 0;
            let o2 = (insn >> 10) & 1;
            let o3 = (insn >> 4) & 1;
            if !s || o2 != 0 || o3 != 0 {
                undefined_insn(cpu, insn);
                return;
            }
            let cond = (insn >> 12) & 0xF;
            let nzcv = insn & 0xF;
            let rn = (insn >> 5) & 0x1F;
            let rm_or_imm = (insn >> 16) & 0x1F;
            if cpu.eval_cond(cond) {
                let lhs = cpu.reg(rn);
                let rhs = if is_imm { rm_or_imm as u64 } else { cpu.reg(rm_or_imm) };
                if sf {
                    let (_, n, z, c, v) = if op {
                        add_with_carry_64(lhs, !rhs, true)
                    } else {
                        add_with_carry_64(lhs, rhs, false)
                    };
                    cpu.set_nzcv(n, z, c, v);
                } else {
                    let (_, n, z, c, v) = if op {
                        add_with_carry_32(lhs as u32, !(rhs as u32), true)
                    } else {
                        add_with_carry_32(lhs as u32, rhs as u32, false)
                    };
                    cpu.set_nzcv(n, z, c, v);
                }
            } else {
                cpu.set_nzcv(
                    (nzcv & 8) != 0,
                    (nzcv & 4) != 0,
                    (nzcv & 2) != 0,
                    (nzcv & 1) != 0,
                );
            }
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        0b0100 => {
            // Conditional select: CSEL / CSINC / CSINV / CSNEG
            let op = ((insn >> 30) & 1) != 0;
            let s = ((insn >> 29) & 1) != 0;
            let op2_sel = (insn >> 10) & 3;
            if s || (op2_sel & 2) != 0 {
                undefined_insn(cpu, insn);
                return;
            }
            let rm = (insn >> 16) & 0x1F;
            let cond = (insn >> 12) & 0xF;
            let rn = (insn >> 5) & 0x1F;
            let rd = insn & 0x1F;
            let mask = if sf { u64::MAX } else { 0xFFFF_FFFF };
            let res = if cpu.eval_cond(cond) {
                cpu.reg(rn) & mask
            } else {
                let mut v = cpu.reg(rm);
                if op {
                    v = !v;
                }
                if (op2_sel & 1) != 0 {
                    v = v.wrapping_add(1);
                }
                v & mask
            };
            cpu.set_reg(rd, res);
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        0b0110 => {
            let s = ((insn >> 29) & 1) != 0;
            if s {
                undefined_insn(cpu, insn);
                return;
            }
            if op0 == 0 {
                // Data-processing (2 source): UDIV / SDIV / LSLV / LSRV / ASRV / RORV / CRC32*
                let rm = (insn >> 16) & 0x1F;
                let opcode = (insn >> 10) & 0x3F;
                let rn = (insn >> 5) & 0x1F;
                let rd = insn & 0x1F;
                let lhs = cpu.reg(rn);
                let rhs = cpu.reg(rm);
                let res = match opcode {
                    0b000010 => {
                        // UDIV
                        if sf {
                            lhs.checked_div(rhs).unwrap_or(0)
                        } else {
                            (lhs as u32).checked_div(rhs as u32).unwrap_or(0) as u64
                        }
                    }
                    0b000011 => {
                        // SDIV
                        if sf {
                            let n = lhs as i64;
                            let d = rhs as i64;
                            if d == 0 {
                                0
                            } else if n == i64::MIN && d == -1 {
                                i64::MIN as u64
                            } else {
                                (n / d) as u64
                            }
                        } else {
                            let n = lhs as u32 as i32;
                            let d = rhs as u32 as i32;
                            if d == 0 {
                                0
                            } else if n == i32::MIN && d == -1 {
                                (i32::MIN as u32) as u64
                            } else {
                                ((n / d) as u32) as u64
                            }
                        }
                    }
                    0b001000 => shift_reg(lhs, 0, rhs as u32, sf), // LSLV
                    0b001001 => shift_reg(lhs, 1, rhs as u32, sf), // LSRV
                    0b001010 => shift_reg(lhs, 2, rhs as u32, sf), // ASRV
                    0b001011 => shift_reg(lhs, 3, rhs as u32, sf), // RORV
                    0b001100 if sf => 0,                           // PACGA pass-through (PAC disabled)
                    // CRC32B/H/W/X & CRC32CB/CH/CW/CX
                    0b010000..=0b010111 => {
                        let castagnoli = (opcode & 4) != 0;
                        let sz = opcode & 3;
                        if (sz == 3 && !sf) || (sz < 3 && sf) {
                            undefined_insn(cpu, insn);
                            return;
                        }
                        let bytes = 1usize << sz;
                        crc32_update(lhs as u32, rhs, bytes, castagnoli) as u64
                    }
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                };
                cpu.set_reg(rd, res);
                cpu.pc = cpu.pc.wrapping_add(4);
            } else {
                // Data-processing (1 source): RBIT / REV16 / REV32 / REV / CLZ / CLS
                let opcode2 = (insn >> 16) & 0x1F;
                let opcode = (insn >> 10) & 0x3F;
                let rn = (insn >> 5) & 0x1F;
                let rd = insn & 0x1F;
                if opcode2 == 1 && sf && opcode <= 0b010001 {
                    // Pointer authentication 1-source ops (PAC*/AUT*/XPAC*): pass-through when PAC disabled
                    cpu.pc = cpu.pc.wrapping_add(4);
                    return;
                }
                if opcode2 != 0 {
                    undefined_insn(cpu, insn);
                    return;
                }
                let src = cpu.reg(rn);
                let res = match opcode {
                    0b000000 => {
                        // RBIT
                        if sf {
                            src.reverse_bits()
                        } else {
                            (src as u32).reverse_bits() as u64
                        }
                    }
                    0b000001 => {
                        // REV16
                        if sf {
                            let mut out = 0u64;
                            for i in 0..4 {
                                let hw = ((src >> (i * 16)) & 0xFFFF) as u16;
                                out |= (hw.swap_bytes() as u64) << (i * 16);
                            }
                            out
                        } else {
                            let lo = ((src & 0xFFFF) as u16).swap_bytes() as u32;
                            let hi = (((src >> 16) & 0xFFFF) as u16).swap_bytes() as u32;
                            ((hi << 16) | lo) as u64
                        }
                    }
                    0b000010 => {
                        // REV (32-bit) or REV32 (64-bit)
                        if sf {
                            let lo = (src as u32).swap_bytes() as u64;
                            let hi = ((src >> 32) as u32).swap_bytes() as u64;
                            (hi << 32) | lo
                        } else {
                            (src as u32).swap_bytes() as u64
                        }
                    }
                    0b000011 if sf => {
                        // REV (64-bit)
                        src.swap_bytes()
                    }
                    0b000100 => {
                        // CLZ
                        if sf {
                            src.leading_zeros() as u64
                        } else {
                            (src as u32).leading_zeros() as u64
                        }
                    }
                    0b000101 => {
                        // CLS (count leading sign bits minus 1)
                        if sf {
                            let x = src ^ ((src as i64) >> 63) as u64;
                            x.leading_zeros().saturating_sub(1) as u64
                        } else {
                            let v = src as u32;
                            let x = v ^ ((v as i32) >> 31) as u32;
                            x.leading_zeros().saturating_sub(1) as u64
                        }
                    }
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                };
                cpu.set_reg(rd, res);
                cpu.pc = cpu.pc.wrapping_add(4);
            }
        }
        _ => undefined_insn(cpu, insn),
    }
}

// ============================================================================
// Loads and Stores (op0 = x1x0)
// ============================================================================
#[inline(always)]
fn exec_ldst<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, insn: u32) {
    let op0 = (insn >> 28) & 0xF;
    let op1 = (insn >> 26) & 1;
    let op2 = (insn >> 23) & 3;
    let op3 = (insn >> 16) & 0x3F;
    let op4 = (insn >> 10) & 3;

    // 1. Load/Store Exclusive, Ordered (LDAR/STLR), and CAS/CASP: op0 = xx00, op1 = 0, op2 = 1x -> bit[29:24] = 001000
    if (insn & 0x3F00_0000) == 0x0800_0000 {
        exec_ldst_exclusive_cas(cpu, bus, insn);
        return;
    }

    // 2. AdvSIMD load/store multiple/single structures: [29:24] = 001100 or 001101
    if (insn & 0x3E00_0000) == 0x0C00_0000 {
        exec_simd_ldst_struct(cpu, bus, insn);
        return;
    }

    // 3. Load register (literal): [29:27] = 011, [25:24] = 00
    if (insn & 0x3B00_0000) == 0x1800_0000 {
        exec_ldr_literal(cpu, bus, insn);
        return;
    }

    // 3b. ARMv8.4-RCPC2 LDAPUR / STLUR: size 011001 opc 0 imm9 00 Rn Rt
    if (insn & 0x3F20_0C00) == 0x1900_0000 {
        exec_ldapur_stlur(cpu, bus, insn);
        return;
    }

    // 4. Load/Store Pair (no-alloc, post-idx, offset, pre-idx): [29:27] = 101
    if (insn & 0x3A00_0000) == 0x2800_0000 {
        exec_ldst_pair(cpu, bus, insn);
        return;
    }

    // 5. Load/Store Register (unsigned immediate, unscaled, post/pre-idx, unpriv, reg-offset, LSE atomics): [29:27] = 111
    if (insn & 0x3B00_0000) == 0x3800_0000 || (insn & 0x3B00_0000) == 0x3900_0000 {
        let _ = (op0, op1, op2, op3, op4);
        exec_ldst_reg(cpu, bus, insn);
        return;
    }

    undefined_insn(cpu, insn);
}

fn exec_ldapur_stlur<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, insn: u32) {
    let size = (insn >> 30) & 3;
    let opc = (insn >> 22) & 3;
    let imm9 = ((insn >> 12) & 0x1FF) as u64;
    let rn = (insn >> 5) & 0x1F;
    let rt = insn & 0x1F;
    let addr = cpu.reg_sp(rn).wrapping_add(sign_extend(imm9, 9));

    if opc == 0 {
        // STLUR
        let val = cpu.reg(rt);
        let ok = match size {
            0 => mmu::store_u8(cpu, bus, addr, val as u8),
            1 => mmu::store_u16(cpu, bus, addr, val as u16),
            2 => mmu::store_u32(cpu, bus, addr, val as u32),
            _ => mmu::store_u64(cpu, bus, addr, val),
        };
        if !ok {
            return;
        }
    } else {
        // LDAPUR / LDAPURSB / LDAPURSH / LDAPURSW
        let raw = match size {
            0 => match mmu::load_u8(cpu, bus, addr) {
                Some(v) => v as u64,
                None => return,
            },
            1 => match mmu::load_u16(cpu, bus, addr) {
                Some(v) => v as u64,
                None => return,
            },
            2 => match mmu::load_u32(cpu, bus, addr) {
                Some(v) => v as u64,
                None => return,
            },
            _ => match mmu::load_u64(cpu, bus, addr) {
                Some(v) => v,
                None => return,
            },
        };
        let val = match (size, opc) {
            (_, 1) => raw,
            (0, 2) => (raw as u8 as i8) as i64 as u64,
            (0, 3) => ((raw as u8 as i8) as i32 as u32) as u64,
            (1, 2) => (raw as u16 as i16) as i64 as u64,
            (1, 3) => ((raw as u16 as i16) as i32 as u32) as u64,
            (2, 2) => (raw as u32 as i32) as i64 as u64,
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        cpu.set_reg(rt, val);
    }
    cpu.pc = cpu.pc.wrapping_add(4);
}

fn exec_ldr_literal<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, insn: u32) {
    let opc = (insn >> 30) & 3;
    let is_simd = ((insn >> 26) & 1) != 0;
    let imm19 = ((insn >> 5) & 0x7_FFFF) as u64;
    let rt = insn & 0x1F;
    let addr = cpu.pc.wrapping_add(sign_extend(imm19 << 2, 21));

    if is_simd {
        if cpu.check_fp_trapped() {
            return;
        }
        match opc {
            0 => {
                let Some(v) = mmu::load_u32(cpu, bus, addr) else { return };
                cpu.v[rt as usize] = v as u128;
            }
            1 => {
                let Some(v) = mmu::load_u64(cpu, bus, addr) else { return };
                cpu.v[rt as usize] = v as u128;
            }
            2 => {
                let Some(v) = mmu::load_u128(cpu, bus, addr) else { return };
                cpu.v[rt as usize] = v;
            }
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        }
    } else {
        match opc {
            0 => {
                let Some(v) = mmu::load_u32(cpu, bus, addr) else { return };
                cpu.set_reg(rt, v as u64);
            }
            1 => {
                let Some(v) = mmu::load_u64(cpu, bus, addr) else { return };
                cpu.set_reg(rt, v);
            }
            2 => {
                let Some(v) = mmu::load_u32(cpu, bus, addr) else { return };
                cpu.set_reg(rt, (v as i32) as i64 as u64);
            }
            3 => {
                // PRFM (literal) -> NOP
            }
            _ => unreachable!(),
        }
    }
    cpu.pc = cpu.pc.wrapping_add(4);
}

fn exec_ldst_pair<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, insn: u32) {
    let opc = (insn >> 30) & 3;
    let is_simd = ((insn >> 26) & 1) != 0;
    let mode = (insn >> 23) & 3; // 0=no-alloc, 1=post-idx, 2=signed-off, 3=pre-idx
    let is_load = ((insn >> 22) & 1) != 0;
    let imm7 = ((insn >> 15) & 0x7F) as u64;
    let rt2 = (insn >> 10) & 0x1F;
    let rn = (insn >> 5) & 0x1F;
    let rt = insn & 0x1F;

    if is_simd && cpu.check_fp_trapped() {
        return;
    }

    let scale = if is_simd {
        match opc {
            0 => 2u32,
            1 => 3u32,
            2 => 4u32,
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        }
    } else {
        match (opc, is_load) {
            (0, _) => 2u32,
            (1, true) => 2u32, // LDPSW
            (2, _) => 3u32,
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        }
    };

    let dbytes = 1u64 << scale;
    let offset = sign_extend(imm7, 7).wrapping_shl(scale);
    let base = cpu.reg_sp(rn);
    let addr = if mode == 1 {
        base
    } else {
        base.wrapping_add(offset)
    };
    let wb = mode == 1 || mode == 3;

    if is_simd {
        if is_load {
            match scale {
                2 => {
                    let Some(v1) = mmu::load_u32(cpu, bus, addr) else { return };
                    let Some(v2) = mmu::load_u32(cpu, bus, addr.wrapping_add(4)) else { return };
                    if wb {
                        cpu.set_reg_sp(rn, base.wrapping_add(offset));
                    }
                    cpu.v[rt as usize] = v1 as u128;
                    cpu.v[rt2 as usize] = v2 as u128;
                }
                3 => {
                    let Some(v1) = mmu::load_u64(cpu, bus, addr) else { return };
                    let Some(v2) = mmu::load_u64(cpu, bus, addr.wrapping_add(8)) else { return };
                    if wb {
                        cpu.set_reg_sp(rn, base.wrapping_add(offset));
                    }
                    cpu.v[rt as usize] = v1 as u128;
                    cpu.v[rt2 as usize] = v2 as u128;
                }
                4 => {
                    let Some(v1) = mmu::load_u128(cpu, bus, addr) else { return };
                    let Some(v2) = mmu::load_u128(cpu, bus, addr.wrapping_add(16)) else { return };
                    if wb {
                        cpu.set_reg_sp(rn, base.wrapping_add(offset));
                    }
                    cpu.v[rt as usize] = v1;
                    cpu.v[rt2 as usize] = v2;
                }
                _ => unreachable!(),
            }
        } else {
            let ok = match scale {
                2 => {
                    mmu::store_u32(cpu, bus, addr, cpu.v[rt as usize] as u32)
                        && mmu::store_u32(cpu, bus, addr.wrapping_add(4), cpu.v[rt2 as usize] as u32)
                }
                3 => {
                    mmu::store_u64(cpu, bus, addr, cpu.v[rt as usize] as u64)
                        && mmu::store_u64(cpu, bus, addr.wrapping_add(8), cpu.v[rt2 as usize] as u64)
                }
                4 => {
                    mmu::store_u128(cpu, bus, addr, cpu.v[rt as usize])
                        && mmu::store_u128(cpu, bus, addr.wrapping_add(16), cpu.v[rt2 as usize])
                }
                _ => unreachable!(),
            };
            if !ok {
                return;
            }
            if wb {
                cpu.set_reg_sp(rn, base.wrapping_add(offset));
            }
        }
    } else if is_load {
        if scale == 2 {
            let Some(v1) = mmu::load_u32(cpu, bus, addr) else { return };
            let Some(v2) = mmu::load_u32(cpu, bus, addr.wrapping_add(dbytes)) else { return };
            if wb {
                cpu.set_reg_sp(rn, base.wrapping_add(offset));
            }
            if opc == 1 {
                // LDPSW
                cpu.set_reg(rt, (v1 as i32) as i64 as u64);
                cpu.set_reg(rt2, (v2 as i32) as i64 as u64);
            } else {
                cpu.set_reg(rt, v1 as u64);
                cpu.set_reg(rt2, v2 as u64);
            }
        } else {
            let Some(v1) = mmu::load_u64(cpu, bus, addr) else { return };
            let Some(v2) = mmu::load_u64(cpu, bus, addr.wrapping_add(dbytes)) else { return };
            if wb {
                cpu.set_reg_sp(rn, base.wrapping_add(offset));
            }
            cpu.set_reg(rt, v1);
            cpu.set_reg(rt2, v2);
        }
    } else {
        let ok = if scale == 2 {
            mmu::store_u32(cpu, bus, addr, cpu.reg(rt) as u32)
                && mmu::store_u32(cpu, bus, addr.wrapping_add(dbytes), cpu.reg(rt2) as u32)
        } else {
            mmu::store_u64(cpu, bus, addr, cpu.reg(rt))
                && mmu::store_u64(cpu, bus, addr.wrapping_add(dbytes), cpu.reg(rt2))
        };
        if !ok {
            return;
        }
        if wb {
            cpu.set_reg_sp(rn, base.wrapping_add(offset));
        }
    }

    cpu.pc = cpu.pc.wrapping_add(4);
}

fn exec_ldst_reg<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, insn: u32) {
    let size = (insn >> 30) & 3;
    let is_simd = ((insn >> 26) & 1) != 0;
    let is_unsigned_imm = ((insn >> 24) & 1) != 0;
    let opc = (insn >> 22) & 3;
    let rn = (insn >> 5) & 0x1F;
    let rt = insn & 0x1F;

    // Check LDRAA / LDRAB (ARMv8.3-PAuth authenticated 64-bit load: 1111_1000_0M1S_imm9_W1_Rn_Rt)
    if (insn & 0xFF20_0400) == 0xF820_0400 {
        let sbit = ((insn >> 22) & 1) as u64;
        let imm9 = ((insn >> 12) & 0x1FF) as u64;
        let wb = ((insn >> 11) & 1) != 0;
        let simm = sign_extend((sbit << 9) | imm9, 10);
        let addr = cpu.reg_sp(rn).wrapping_add(simm.wrapping_shl(3));
        let Some(val) = mmu::load_u64(cpu, bus, addr) else { return };
        if wb {
            cpu.set_reg_sp(rn, addr);
        }
        cpu.set_reg(rt, val);
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // Check LDAPR (ARMv8.3-RCPC: size 111000 101 11111 110000 Rn Rt) BEFORE LSE atomics!
    if !is_simd && !is_unsigned_imm && (insn & 0x3FFF_FC00) == 0x38BF_C000 {
        let addr = cpu.reg_sp(rn);
        if bus.is_smp() {
            crate::smp::exec_ldar_stlr_smp(cpu, bus, size, true, rt, addr);
            return;
        }
        let val = match size {
            0 => mmu::load_u8(cpu, bus, addr).map(|v| v as u64),
            1 => mmu::load_u16(cpu, bus, addr).map(|v| v as u64),
            2 => mmu::load_u32(cpu, bus, addr).map(|v| v as u64),
            _ => mmu::load_u64(cpu, bus, addr),
        };
        let Some(v) = val else { return };
        cpu.set_reg(rt, v);
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // Check LSE Atomic memory operations (V=0, bit24=0, bit21=1, bits[11:10]=00)
    if !is_simd && !is_unsigned_imm && ((insn >> 21) & 1) != 0 && ((insn >> 10) & 3) == 0 {
        exec_lse_atomic(cpu, bus, insn);
        return;
    }

    // Check LDAPUR / STLUR (ARMv8.4-RCPC2: size 011001 opc 0 imm9 00 Rn Rt) - not in this block
    if is_simd && cpu.check_fp_trapped() {
        return;
    }

    let scale = if is_simd && (opc & 2) != 0 {
        if size != 0 {
            undefined_insn(cpu, insn);
            return;
        }
        4u32 // 128-bit Q load/store
    } else {
        size
    };

    // Determine effective address, writeback, and unprivileged mode.
    let base = cpu.reg_sp(rn);
    let mut wb_addr: Option<u64> = None;
    let mut unpriv = false;
    let addr = if is_unsigned_imm {
        let imm12 = ((insn >> 10) & 0xFFF) as u64;
        base.wrapping_add(imm12 << scale)
    } else if ((insn >> 21) & 1) != 0 {
        // Register offset (bits[11:10] == 10)
        if ((insn >> 10) & 3) != 2 {
            undefined_insn(cpu, insn);
            return;
        }
        let rm = (insn >> 16) & 0x1F;
        let option = (insn >> 13) & 7;
        let s_bit = (insn >> 12) & 1;
        let shift = if s_bit != 0 { scale } else { 0 };
        let off = extend_reg(cpu.reg(rm), option, shift, true);
        base.wrapping_add(off)
    } else {
        let imm9 = ((insn >> 12) & 0x1FF) as u64;
        let offset = sign_extend(imm9, 9);
        match (insn >> 10) & 3 {
            0b00 => base.wrapping_add(offset), // LDUR / STUR (unscaled)
            0b01 => {
                // Post-indexed
                wb_addr = Some(base.wrapping_add(offset));
                base
            }
            0b10 => {
                // Unprivileged: LDTR / STTR
                unpriv = true;
                base.wrapping_add(offset)
            }
            0b11 => {
                // Pre-indexed
                let a = base.wrapping_add(offset);
                wb_addr = Some(a);
                a
            }
            _ => unreachable!(),
        }
    };

    if is_simd {
        let is_load = (opc & 1) != 0;
        if is_load {
            let val: u128 = match scale {
                0 => match mmu::load_u8(cpu, bus, addr) {
                    Some(v) => v as u128,
                    None => return,
                },
                1 => match mmu::load_u16(cpu, bus, addr) {
                    Some(v) => v as u128,
                    None => return,
                },
                2 => match mmu::load_u32(cpu, bus, addr) {
                    Some(v) => v as u128,
                    None => return,
                },
                3 => match mmu::load_u64(cpu, bus, addr) {
                    Some(v) => v as u128,
                    None => return,
                },
                4 => match mmu::load_u128(cpu, bus, addr) {
                    Some(v) => v,
                    None => return,
                },
                _ => unreachable!(),
            };
            if let Some(wb) = wb_addr {
                cpu.set_reg_sp(rn, wb);
            }
            cpu.v[rt as usize] = val;
        } else {
            let v = cpu.v[rt as usize];
            let ok = match scale {
                0 => mmu::store_u8(cpu, bus, addr, v as u8),
                1 => mmu::store_u16(cpu, bus, addr, v as u16),
                2 => mmu::store_u32(cpu, bus, addr, v as u32),
                3 => mmu::store_u64(cpu, bus, addr, v as u64),
                4 => mmu::store_u128(cpu, bus, addr, v),
                _ => unreachable!(),
            };
            if !ok {
                return;
            }
            if let Some(wb) = wb_addr {
                cpu.set_reg_sp(rn, wb);
            }
        }
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // PRFM (size == 3 && opc == 2) -> NOP
    if size == 3 && opc == 2 {
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    if opc == 0 {
        // Store: STRB / STRH / STR (32) / STR (64)
        let val = cpu.reg(rt);
        let ok = if unpriv {
            mmu::store_unpriv(cpu, bus, addr, 1usize << size, val)
        } else {
            match size {
                0 => mmu::store_u8(cpu, bus, addr, val as u8),
                1 => mmu::store_u16(cpu, bus, addr, val as u16),
                2 => mmu::store_u32(cpu, bus, addr, val as u32),
                _ => mmu::store_u64(cpu, bus, addr, val),
            }
        };
        if !ok {
            return;
        }
        if let Some(wb) = wb_addr {
            cpu.set_reg_sp(rn, wb);
        }
    } else {
        // Load: unsigned (opc=1), sign-ext 64 (opc=2), sign-ext 32 (opc=3)
        let raw = if unpriv {
            match mmu::load_unpriv_u64(cpu, bus, addr, 1usize << size) {
                Some(v) => v,
                None => return,
            }
        } else {
            match size {
                0 => match mmu::load_u8(cpu, bus, addr) {
                    Some(v) => v as u64,
                    None => return,
                },
                1 => match mmu::load_u16(cpu, bus, addr) {
                    Some(v) => v as u64,
                    None => return,
                },
                2 => match mmu::load_u32(cpu, bus, addr) {
                    Some(v) => v as u64,
                    None => return,
                },
                _ => match mmu::load_u64(cpu, bus, addr) {
                    Some(v) => v,
                    None => return,
                },
            }
        };
        let val = match (size, opc) {
            (_, 1) => raw,
            (0, 2) => (raw as u8 as i8) as i64 as u64,
            (0, 3) => ((raw as u8 as i8) as i32 as u32) as u64,
            (1, 2) => (raw as u16 as i16) as i64 as u64,
            (1, 3) => ((raw as u16 as i16) as i32 as u32) as u64,
            (2, 2) => (raw as u32 as i32) as i64 as u64,
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        if let Some(wb) = wb_addr {
            cpu.set_reg_sp(rn, wb);
        }
        cpu.set_reg(rt, val);
    }

    cpu.pc = cpu.pc.wrapping_add(4);
}

fn exec_lse_atomic<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, insn: u32) {
    let size = (insn >> 30) & 3;
    let rs = (insn >> 16) & 0x1F;
    let o3 = (insn >> 15) & 1;
    let opc = (insn >> 12) & 7;
    let rn = (insn >> 5) & 0x1F;
    let rt = insn & 0x1F;
    let addr = cpu.reg_sp(rn);

    if bus.is_smp() {
        if !(o3 == 0 || (o3 == 1 && opc == 0)) {
            undefined_insn(cpu, insn);
            return;
        }
        crate::smp::exec_lse_atomic_smp(cpu, bus, size, o3, opc, rs, rt, addr);
        return;
    }

    let old = match size {
        0 => match mmu::load_u8(cpu, bus, addr) {
            Some(v) => v as u64,
            None => return,
        },
        1 => match mmu::load_u16(cpu, bus, addr) {
            Some(v) => v as u64,
            None => return,
        },
        2 => match mmu::load_u32(cpu, bus, addr) {
            Some(v) => v as u64,
            None => return,
        },
        _ => match mmu::load_u64(cpu, bus, addr) {
            Some(v) => v,
            None => return,
        },
    };

    let operand = cpu.reg(rs);
    let new_val = if o3 == 1 && opc == 0 {
        // SWP
        operand
    } else if o3 == 0 {
        let bits = 8u32 << size;
        let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        let a = old & mask;
        let b = operand & mask;
        match opc {
            0 => a.wrapping_add(b) & mask, // LDADD
            1 => a & !b,                   // LDCLR
            2 => a ^ b,                    // LDEOR
            3 => a | b,                    // LDSET
            4 => {
                // LDSMAX
                let sa = sign_extend(a, bits) as i64;
                let sb = sign_extend(b, bits) as i64;
                (sa.max(sb) as u64) & mask
            }
            5 => {
                // LDSMIN
                let sa = sign_extend(a, bits) as i64;
                let sb = sign_extend(b, bits) as i64;
                (sa.min(sb) as u64) & mask
            }
            6 => a.max(b), // LDUMAX
            7 => a.min(b), // LDUMIN
            _ => unreachable!(),
        }
    } else {
        undefined_insn(cpu, insn);
        return;
    };

    let ok = match size {
        0 => mmu::store_u8(cpu, bus, addr, new_val as u8),
        1 => mmu::store_u16(cpu, bus, addr, new_val as u16),
        2 => mmu::store_u32(cpu, bus, addr, new_val as u32),
        _ => mmu::store_u64(cpu, bus, addr, new_val),
    };
    if !ok {
        return;
    }
    cpu.set_reg(rt, old);
    cpu.pc = cpu.pc.wrapping_add(4);
}

fn exec_ldst_exclusive_cas<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, insn: u32) {
    let size = (insn >> 30) & 3;
    let o2 = (insn >> 23) & 1;
    let l = (insn >> 22) & 1;
    let o1 = (insn >> 21) & 1;
    let rs = (insn >> 16) & 0x1F;
    let o0 = (insn >> 15) & 1;
    let rt2 = (insn >> 10) & 0x1F;
    let rn = (insn >> 5) & 0x1F;
    let rt = insn & 0x1F;
    let addr = cpu.reg_sp(rn);

    // CASP: bit31 == 0, o2 == 0, o1 == 1
    if (size & 2) == 0 && o2 == 0 && o1 == 1 {
        let is_64 = (size & 1) != 0;
        if bus.is_smp() {
            crate::smp::exec_casp_smp(cpu, bus, is_64, rs, rt, addr);
            return;
        }
        if is_64 {
            let Some(m0) = mmu::load_u64(cpu, bus, addr) else { return };
            let Some(m1) = mmu::load_u64(cpu, bus, addr.wrapping_add(8)) else { return };
            let c0 = cpu.reg(rs);
            let c1 = cpu.reg(rs + 1);
            if m0 == c0
                && m1 == c1
                && (!mmu::store_u64(cpu, bus, addr, cpu.reg(rt))
                    || !mmu::store_u64(cpu, bus, addr.wrapping_add(8), cpu.reg(rt + 1)))
            {
                return;
            }
            cpu.set_reg(rs, m0);
            cpu.set_reg(rs + 1, m1);
        } else {
            let Some(m0) = mmu::load_u32(cpu, bus, addr) else { return };
            let Some(m1) = mmu::load_u32(cpu, bus, addr.wrapping_add(4)) else { return };
            let c0 = cpu.reg(rs) as u32;
            let c1 = cpu.reg(rs + 1) as u32;
            if m0 == c0
                && m1 == c1
                && (!mmu::store_u32(cpu, bus, addr, cpu.reg(rt) as u32)
                    || !mmu::store_u32(cpu, bus, addr.wrapping_add(4), cpu.reg(rt + 1) as u32))
            {
                return;
            }
            cpu.set_reg(rs, m0 as u64);
            cpu.set_reg(rs + 1, m1 as u64);
        }
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // CAS / CASA / CASL / CASAL: o2 == 1, o1 == 1
    if o2 == 1 && o1 == 1 {
        if bus.is_smp() {
            crate::smp::exec_cas_smp(cpu, bus, size, rs, rt, addr);
            return;
        }
        let old = match size {
            0 => match mmu::load_u8(cpu, bus, addr) {
                Some(v) => v as u64,
                None => return,
            },
            1 => match mmu::load_u16(cpu, bus, addr) {
                Some(v) => v as u64,
                None => return,
            },
            2 => match mmu::load_u32(cpu, bus, addr) {
                Some(v) => v as u64,
                None => return,
            },
            _ => match mmu::load_u64(cpu, bus, addr) {
                Some(v) => v,
                None => return,
            },
        };
        let mask = match size {
            0 => 0xFF,
            1 => 0xFFFF,
            2 => 0xFFFF_FFFF,
            _ => u64::MAX,
        };
        if (old & mask) == (cpu.reg(rs) & mask) {
            let new_val = cpu.reg(rt);
            let ok = match size {
                0 => mmu::store_u8(cpu, bus, addr, new_val as u8),
                1 => mmu::store_u16(cpu, bus, addr, new_val as u16),
                2 => mmu::store_u32(cpu, bus, addr, new_val as u32),
                _ => mmu::store_u64(cpu, bus, addr, new_val),
            };
            if !ok {
                return;
            }
        }
        cpu.set_reg(rs, old);
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // Non-exclusive Load-Acquire / Store-Release: o2 == 1, o1 == 0
    if o2 == 1 && o1 == 0 {
        let _ = o0;
        if bus.is_smp() {
            crate::smp::exec_ldar_stlr_smp(cpu, bus, size, l == 1, rt, addr);
            return;
        }
        if l == 1 {
            // LDAR / LDLAR
            let val = match size {
                0 => mmu::load_u8(cpu, bus, addr).map(|v| v as u64),
                1 => mmu::load_u16(cpu, bus, addr).map(|v| v as u64),
                2 => mmu::load_u32(cpu, bus, addr).map(|v| v as u64),
                _ => mmu::load_u64(cpu, bus, addr),
            };
            let Some(v) = val else { return };
            cpu.set_reg(rt, v);
        } else {
            // STLR / STLLR
            let val = cpu.reg(rt);
            let ok = match size {
                0 => mmu::store_u8(cpu, bus, addr, val as u8),
                1 => mmu::store_u16(cpu, bus, addr, val as u16),
                2 => mmu::store_u32(cpu, bus, addr, val as u32),
                _ => mmu::store_u64(cpu, bus, addr, val),
            };
            if !ok {
                return;
            }
        }
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // Exclusive Load/Store (o2 == 0)
    if o1 == 0 {
        // Single exclusive: LDXR / LDAXR / STXR / STLXR
        if bus.is_smp() {
            crate::smp::exec_excl_single_smp(cpu, bus, size, l == 1, rs, rt, addr);
            return;
        }
        if l == 1 {
            let el = cpu.current_el();
            let Ok((pa, _)) = mmu::translate(cpu, bus, addr, el, AccessType::Read) else {
                // Trigger data abort via normal load path
                let _ = mmu::load_u8(cpu, bus, addr);
                return;
            };
            let val = match size {
                0 => mmu::load_u8(cpu, bus, addr).map(|v| v as u64),
                1 => mmu::load_u16(cpu, bus, addr).map(|v| v as u64),
                2 => mmu::load_u32(cpu, bus, addr).map(|v| v as u64),
                _ => mmu::load_u64(cpu, bus, addr),
            };
            let Some(v) = val else { return };
            cpu.excl.valid = true;
            cpu.excl.pa_granule = pa & !0x3F;
            cpu.set_reg(rt, v);
        } else {
            let el = cpu.current_el();
            let pa = match mmu::translate(cpu, bus, addr, el, AccessType::Write) {
                Ok((pa, _)) => pa,
                Err(_) => {
                    let _ = mmu::store_u8(cpu, bus, addr, 0);
                    return;
                }
            };
            if cpu.excl.valid && cpu.excl.pa_granule == (pa & !0x3F) {
                cpu.excl.valid = false;
                let val = cpu.reg(rt);
                let ok = match size {
                    0 => mmu::store_u8(cpu, bus, addr, val as u8),
                    1 => mmu::store_u16(cpu, bus, addr, val as u16),
                    2 => mmu::store_u32(cpu, bus, addr, val as u32),
                    _ => mmu::store_u64(cpu, bus, addr, val),
                };
                if !ok {
                    return;
                }
                cpu.set_reg(rs, 0);
            } else {
                cpu.excl.valid = false;
                cpu.set_reg(rs, 1);
            }
        }
    } else {
        // Pair exclusive: LDXP / LDAXP / STXP / STLXP (size = 10 or 11)
        let is_64 = size == 3;
        if bus.is_smp() {
            crate::smp::exec_excl_pair_smp(cpu, bus, is_64, l == 1, rs, rt, rt2, addr);
            return;
        }
        if l == 1 {
            let el = cpu.current_el();
            let Ok((pa, _)) = mmu::translate(cpu, bus, addr, el, AccessType::Read) else {
                let _ = mmu::load_u8(cpu, bus, addr);
                return;
            };
            if is_64 {
                let Some(v1) = mmu::load_u64(cpu, bus, addr) else { return };
                let Some(v2) = mmu::load_u64(cpu, bus, addr.wrapping_add(8)) else { return };
                cpu.excl.valid = true;
                cpu.excl.pa_granule = pa & !0x3F;
                cpu.set_reg(rt, v1);
                cpu.set_reg(rt2, v2);
            } else {
                let Some(v1) = mmu::load_u32(cpu, bus, addr) else { return };
                let Some(v2) = mmu::load_u32(cpu, bus, addr.wrapping_add(4)) else { return };
                cpu.excl.valid = true;
                cpu.excl.pa_granule = pa & !0x3F;
                cpu.set_reg(rt, v1 as u64);
                cpu.set_reg(rt2, v2 as u64);
            }
        } else {
            let el = cpu.current_el();
            let pa = match mmu::translate(cpu, bus, addr, el, AccessType::Write) {
                Ok((pa, _)) => pa,
                Err(_) => {
                    let _ = mmu::store_u8(cpu, bus, addr, 0);
                    return;
                }
            };
            if cpu.excl.valid && cpu.excl.pa_granule == (pa & !0x3F) {
                cpu.excl.valid = false;
                let ok = if is_64 {
                    mmu::store_u64(cpu, bus, addr, cpu.reg(rt))
                        && mmu::store_u64(cpu, bus, addr.wrapping_add(8), cpu.reg(rt2))
                } else {
                    mmu::store_u32(cpu, bus, addr, cpu.reg(rt) as u32)
                        && mmu::store_u32(cpu, bus, addr.wrapping_add(4), cpu.reg(rt2) as u32)
                };
                if !ok {
                    return;
                }
                cpu.set_reg(rs, 0);
            } else {
                cpu.excl.valid = false;
                cpu.set_reg(rs, 1);
            }
        }
    }
    cpu.pc = cpu.pc.wrapping_add(4);
}

/// AdvSIMD load/store multiple and single structures (LD1..LD4, ST1..ST4, LD1R..LD4R).
fn exec_simd_ldst_struct<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, insn: u32) {
    if cpu.check_fp_trapped() {
        return;
    }
    let q = ((insn >> 30) & 1) != 0;
    let is_single = ((insn >> 24) & 1) != 0;
    let is_post = ((insn >> 23) & 1) != 0;
    let is_load = ((insn >> 22) & 1) != 0;
    let rm = (insn >> 16) & 0x1F;
    let rn = (insn >> 5) & 0x1F;
    let rt = insn & 0x1F;

    let base = cpu.reg_sp(rn);

    if !is_single {
        if ((insn >> 21) & 1) != 0 {
            undefined_insn(cpu, insn);
            return;
        }
        // Multiple structures
        let opcode = (insn >> 12) & 0xF;
        let size = (insn >> 10) & 3;
        let (nregs, selem): (usize, usize) = match opcode {
            0b0000 => (4, 4), // LD4/ST4
            0b0010 => (4, 1), // LD1/ST1 (4 regs)
            0b0100 => (3, 3), // LD3/ST3
            0b0110 => (3, 1), // LD1/ST1 (3 regs)
            0b0111 => (1, 1), // LD1/ST1 (1 reg)
            0b1000 => (2, 2), // LD2/ST2
            0b1010 => (2, 1), // LD1/ST1 (2 regs)
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        let esize = 1usize << size; // 1, 2, 4, 8 bytes
        let datasize = if q { 16usize } else { 8usize };
        let elements = datasize / esize;
        let total_bytes = (nregs * datasize) as u64;

        if is_load {
            let mut vals = [0u128; 4];
            let mut cur = base;
            if selem == 1 {
                for slot in vals.iter_mut().take(nregs) {
                    let v = if q {
                        match mmu::load_u128(cpu, bus, cur) {
                            Some(x) => x,
                            None => return,
                        }
                    } else {
                        match mmu::load_u64(cpu, bus, cur) {
                            Some(x) => x as u128,
                            None => return,
                        }
                    };
                    *slot = v;
                    cur = cur.wrapping_add(datasize as u64);
                }
            } else {
                for e in 0..elements {
                    for slot in vals.iter_mut().take(selem) {
                        let elem_val = match load_elem(cpu, bus, cur, esize) {
                            Some(v) => v,
                            None => return,
                        };
                        *slot |= (elem_val as u128) << (e * esize * 8);
                        cur = cur.wrapping_add(esize as u64);
                    }
                }
            }
            for (r, &v) in vals.iter().enumerate().take(nregs) {
                cpu.v[((rt as usize) + r) & 31] = v;
            }
        } else {
            let mut cur = base;
            if selem == 1 {
                for r in 0..nregs {
                    let v = cpu.v[((rt as usize) + r) & 31];
                    let ok = if q {
                        mmu::store_u128(cpu, bus, cur, v)
                    } else {
                        mmu::store_u64(cpu, bus, cur, v as u64)
                    };
                    if !ok {
                        return;
                    }
                    cur = cur.wrapping_add(datasize as u64);
                }
            } else {
                for e in 0..elements {
                    for s in 0..selem {
                        let v = cpu.v[((rt as usize) + s) & 31];
                        let elem = (v >> (e * esize * 8)) as u64;
                        if !store_elem(cpu, bus, cur, esize, elem) {
                            return;
                        }
                        cur = cur.wrapping_add(esize as u64);
                    }
                }
            }
        }

        if is_post {
            let off = if rm == 31 { total_bytes } else { cpu.reg(rm) };
            cpu.set_reg_sp(rn, base.wrapping_add(off));
        }
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // Single structure: LD1/ST1..LD4/ST4 single lane OR LD1R..LD4R replicate ([24]==1)
    let r_bit = (insn >> 21) & 1;
    let opcode = (insn >> 13) & 7;
    let s_bit = (insn >> 12) & 1;
    let size = (insn >> 10) & 3;
    let selem = ((((opcode & 1) << 1) | r_bit) + 1) as usize;
    let replicate = is_load && (opcode >> 1) == 3;

    if replicate {
        let esize = 1usize << size;
        let esize_bits = (esize * 8) as u32;
        let lanes = if q { 128 / esize_bits } else { 64 / esize_bits };
        let mut cur = base;
        let mut loaded = [0u64; 4];
        for item in loaded.iter_mut().take(selem) {
            let Some(v) = load_elem(cpu, bus, cur, esize) else { return };
            *item = v;
            cur = cur.wrapping_add(esize as u64);
        }
        for (s, &v) in loaded.iter().enumerate().take(selem) {
            let mut reg_val = 0u128;
            for l in 0..lanes {
                reg_val |= (v as u128) << (l * esize_bits);
            }
            cpu.v[((rt as usize) + s) & 31] = reg_val;
        }
        if is_post {
            let off = if rm == 31 { (selem * esize) as u64 } else { cpu.reg(rm) };
            cpu.set_reg_sp(rn, base.wrapping_add(off));
        }
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    let (esize, lane_idx) = match opcode >> 1 {
        0 => (1usize, ((u32::from(q) << 3) | (s_bit << 2) | size)),
        1 => (2usize, ((u32::from(q) << 2) | (s_bit << 1) | (size >> 1))),
        2 if (size & 1) == 0 => (4usize, ((u32::from(q) << 1) | s_bit)),
        2 if size == 1 && s_bit == 0 => (8usize, u32::from(q)),
        _ => {
            undefined_insn(cpu, insn);
            return;
        }
    };
    let esize_bits = (esize * 8) as u32;
    let mask = if esize_bits == 64 { u64::MAX as u128 } else { (1u128 << esize_bits) - 1 };
    let shift = lane_idx * esize_bits;
    let mut cur = base;
    if is_load {
        let mut vals = [0u64; 4];
        for item in vals.iter_mut().take(selem) {
            let Some(v) = load_elem(cpu, bus, cur, esize) else { return };
            *item = v;
            cur = cur.wrapping_add(esize as u64);
        }
        for (s, &v) in vals.iter().enumerate().take(selem) {
            let r = ((rt as usize) + s) & 31;
            cpu.v[r] = (cpu.v[r] & !(mask << shift)) | (((v as u128) & mask) << shift);
        }
    } else {
        for s in 0..selem {
            let r = ((rt as usize) + s) & 31;
            let elem = ((cpu.v[r] >> shift) & mask) as u64;
            if !store_elem(cpu, bus, cur, esize, elem) {
                return;
            }
            cur = cur.wrapping_add(esize as u64);
        }
    }
    if is_post {
        let off = if rm == 31 { (selem * esize) as u64 } else { cpu.reg(rm) };
        cpu.set_reg_sp(rn, base.wrapping_add(off));
    }
    cpu.pc = cpu.pc.wrapping_add(4);
}

#[inline]
fn load_elem<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, addr: u64, esize: usize) -> Option<u64> {
    match esize {
        1 => mmu::load_u8(cpu, bus, addr).map(|v| v as u64),
        2 => mmu::load_u16(cpu, bus, addr).map(|v| v as u64),
        4 => mmu::load_u32(cpu, bus, addr).map(|v| v as u64),
        8 => mmu::load_u64(cpu, bus, addr),
        _ => None,
    }
}

#[inline]
fn store_elem<B: SystemBus>(cpu: &mut Cpu, bus: &mut B, addr: u64, esize: usize, val: u64) -> bool {
    match esize {
        1 => mmu::store_u8(cpu, bus, addr, val as u8),
        2 => mmu::store_u16(cpu, bus, addr, val as u16),
        4 => mmu::store_u32(cpu, bus, addr, val as u32),
        8 => mmu::store_u64(cpu, bus, addr, val),
        _ => false,
    }
}
