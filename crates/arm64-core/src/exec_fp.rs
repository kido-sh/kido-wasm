use crate::cpu::Cpu;
use crate::decode::{vfp_expand_imm_f32, vfp_expand_imm_f64};
use crate::exec::undefined_insn;

/// Execute Data Processing - Scalar Floating-Point and Advanced SIMD (op0 = x111).
pub fn exec_fp_simd(cpu: &mut Cpu, insn: u32) {
    if cpu.check_fp_trapped() {
        return;
    }

    // Scalar Floating-Point family: bit[30]==0 and bits[28:24]==1111x (0x1E/0x1F/0x9E/0x9F)
    if (insn & 0x5E00_0000) == 0x1E00_0000 {
        exec_scalar_fp(cpu, insn);
        return;
    }

    // Advanced SIMD Vector (bit[28]==0) and Scalar (bit[31]==0, bit[30]==1, bit[28]==1)
    if (insn & 0x1E00_0000) == 0x0E00_0000 || (insn & 0xDE00_0000) == 0x5E00_0000 {
        exec_advsimd(cpu, insn);
        return;
    }

    undefined_insn(cpu, insn);
}

// ============================================================================
// Scalar Floating-Point (bits[28:24] == 11110 or 11111)
// ============================================================================
fn exec_scalar_fp(cpu: &mut Cpu, insn: u32) {
    let m = (insn >> 31) & 1;
    let s = (insn >> 29) & 1;
    let ftype = (insn >> 22) & 3; // 00=f32, 01=f64, 11=f16
    let bit24 = (insn >> 24) & 1;
    let bit21 = (insn >> 21) & 1;

    // Floating-point data-processing (3 source): FMADD/FMSUB/FNMADD/FNMSUB
    // Encoding: M=0, 0, S=0, 11111, ftype, o1(bit21), Rm, o0(bit15), Ra, Rn, Rd
    if (insn & 0xFF00_0000) == 0x1F00_0000 {
        let o1 = (insn >> 21) & 1;
        let rm = ((insn >> 16) & 0x1F) as usize;
        let o0 = (insn >> 15) & 1;
        let ra = ((insn >> 10) & 0x1F) as usize;
        let rn = ((insn >> 5) & 0x1F) as usize;
        let rd = (insn & 0x1F) as usize;
        match ftype {
            0 => {
                let a = f32::from_bits(cpu.v[ra] as u32);
                let n = f32::from_bits(cpu.v[rn] as u32);
                let m = f32::from_bits(cpu.v[rm] as u32);
                let r = match (o1, o0) {
                    (0, 0) => n.mul_add(m, a),     // FMADD
                    (0, 1) => (-n).mul_add(m, a),  // FMSUB
                    (1, 0) => (-n).mul_add(m, -a), // FNMADD
                    _ => n.mul_add(m, -a),         // FNMSUB
                };
                cpu.v[rd] = r.to_bits() as u128;
            }
            1 => {
                let a = f64::from_bits(cpu.v[ra] as u64);
                let n = f64::from_bits(cpu.v[rn] as u64);
                let m = f64::from_bits(cpu.v[rm] as u64);
                let r = match (o1, o0) {
                    (0, 0) => n.mul_add(m, a),
                    (0, 1) => (-n).mul_add(m, a),
                    (1, 0) => (-n).mul_add(m, -a),
                    _ => n.mul_add(m, -a),
                };
                cpu.v[rd] = r.to_bits() as u128;
            }
            3 => {
                let a = f16_to_f32(cpu.v[ra] as u16);
                let n = f16_to_f32(cpu.v[rn] as u16);
                let m = f16_to_f32(cpu.v[rm] as u16);
                let r = match (o1, o0) {
                    (0, 0) => n.mul_add(m, a),
                    (0, 1) => (-n).mul_add(m, a),
                    (1, 0) => (-n).mul_add(m, -a),
                    _ => n.mul_add(m, -a),
                };
                cpu.v[rd] = f32_to_f16(r) as u128;
            }
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        }
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    if m == 0 && s == 0 && bit24 == 0 && bit21 == 1 {
        let bits11_10 = (insn >> 10) & 3;
        match bits11_10 {
            // Floating-point data-processing (2 source): FMUL/FDIV/FADD/FSUB/FMAX/FMIN/FMAXNM/FMINNM/FNMUL
            0b10 => {
                let rm = ((insn >> 16) & 0x1F) as usize;
                let opcode = (insn >> 12) & 0xF;
                let rn = ((insn >> 5) & 0x1F) as usize;
                let rd = (insn & 0x1F) as usize;
                match ftype {
                    0 => {
                        let a = f32::from_bits(cpu.v[rn] as u32);
                        let b = f32::from_bits(cpu.v[rm] as u32);
                        let r = match opcode {
                            0 => a * b,
                            1 => a / b,
                            2 => a + b,
                            3 => a - b,
                            4 => fp_max_f32(a, b),
                            5 => fp_min_f32(a, b),
                            6 => a.max(b),
                            7 => a.min(b),
                            8 => -(a * b),
                            _ => {
                                undefined_insn(cpu, insn);
                                return;
                            }
                        };
                        cpu.v[rd] = r.to_bits() as u128;
                    }
                    1 => {
                        let a = f64::from_bits(cpu.v[rn] as u64);
                        let b = f64::from_bits(cpu.v[rm] as u64);
                        let r = match opcode {
                            0 => a * b,
                            1 => a / b,
                            2 => a + b,
                            3 => a - b,
                            4 => fp_max_f64(a, b),
                            5 => fp_min_f64(a, b),
                            6 => a.max(b),
                            7 => a.min(b),
                            8 => -(a * b),
                            _ => {
                                undefined_insn(cpu, insn);
                                return;
                            }
                        };
                        cpu.v[rd] = r.to_bits() as u128;
                    }
                    3 => {
                        let a = f16_to_f32(cpu.v[rn] as u16);
                        let b = f16_to_f32(cpu.v[rm] as u16);
                        let r = match opcode {
                            0 => a * b,
                            1 => a / b,
                            2 => a + b,
                            3 => a - b,
                            4 => fp_max_f32(a, b),
                            5 => fp_min_f32(a, b),
                            6 => a.max(b),
                            7 => a.min(b),
                            8 => -(a * b),
                            _ => {
                                undefined_insn(cpu, insn);
                                return;
                            }
                        };
                        cpu.v[rd] = f32_to_f16(r) as u128;
                    }
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                }
                cpu.pc = cpu.pc.wrapping_add(4);
                return;
            }
            // Floating-point conditional select: FCSEL
            0b11 => {
                let rm = ((insn >> 16) & 0x1F) as usize;
                let cond = (insn >> 12) & 0xF;
                let rn = ((insn >> 5) & 0x1F) as usize;
                let rd = (insn & 0x1F) as usize;
                let src = if cpu.eval_cond(cond) { rn } else { rm };
                cpu.v[rd] = match ftype {
                    0 => (cpu.v[src] as u32) as u128,
                    1 => (cpu.v[src] as u64) as u128,
                    3 => (cpu.v[src] as u16) as u128,
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                };
                cpu.pc = cpu.pc.wrapping_add(4);
                return;
            }
            // Floating-point conditional compare: FCCMP / FCCMPE
            0b01 => {
                let rm = ((insn >> 16) & 0x1F) as usize;
                let cond = (insn >> 12) & 0xF;
                let rn = ((insn >> 5) & 0x1F) as usize;
                let nzcv = insn & 0xF;
                if cpu.eval_cond(cond) {
                    match ftype {
                        0 => fcmp_f32(cpu, f32::from_bits(cpu.v[rn] as u32), f32::from_bits(cpu.v[rm] as u32)),
                        1 => fcmp_f64(cpu, f64::from_bits(cpu.v[rn] as u64), f64::from_bits(cpu.v[rm] as u64)),
                        3 => fcmp_f32(cpu, f16_to_f32(cpu.v[rn] as u16), f16_to_f32(cpu.v[rm] as u16)),
                        _ => {
                            undefined_insn(cpu, insn);
                            return;
                        }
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
                return;
            }
            // 0b00: 1-source, FCMP, FMOV imm
            0b00 => {
                let bit12 = (insn >> 12) & 1;
                let bits14_13 = (insn >> 13) & 3;
                if bit12 == 1 {
                    // FMOV (immediate)
                    let imm8 = (insn >> 13) & 0xFF;
                    let rd = (insn & 0x1F) as usize;
                    match ftype {
                        0 => cpu.v[rd] = vfp_expand_imm_f32(imm8).to_bits() as u128,
                        1 => cpu.v[rd] = vfp_expand_imm_f64(imm8).to_bits() as u128,
                        3 => cpu.v[rd] = vfp_expand_imm_f16(imm8) as u128,
                        _ => {
                            undefined_insn(cpu, insn);
                            return;
                        }
                    }
                    cpu.pc = cpu.pc.wrapping_add(4);
                    return;
                }
                if bits14_13 == 0b01 {
                    // FCMP / FCMPE
                    let rm = ((insn >> 16) & 0x1F) as usize;
                    let rn = ((insn >> 5) & 0x1F) as usize;
                    let cmp_zero = ((insn >> 3) & 1) != 0;
                    match ftype {
                        0 => {
                            let a = f32::from_bits(cpu.v[rn] as u32);
                            let b = if cmp_zero { 0.0f32 } else { f32::from_bits(cpu.v[rm] as u32) };
                            fcmp_f32(cpu, a, b);
                        }
                        1 => {
                            let a = f64::from_bits(cpu.v[rn] as u64);
                            let b = if cmp_zero { 0.0f64 } else { f64::from_bits(cpu.v[rm] as u64) };
                            fcmp_f64(cpu, a, b);
                        }
                        3 => {
                            let a = f16_to_f32(cpu.v[rn] as u16);
                            let b = if cmp_zero { 0.0f32 } else { f16_to_f32(cpu.v[rm] as u16) };
                            fcmp_f32(cpu, a, b);
                        }
                        _ => {
                            undefined_insn(cpu, insn);
                            return;
                        }
                    }
                    cpu.pc = cpu.pc.wrapping_add(4);
                    return;
                }
                if ((insn >> 10) & 0x1F) == 0b10000 {
                    // Floating-point data-processing (1 source)
                    let opcode = (insn >> 15) & 0x3F;
                    let rn = ((insn >> 5) & 0x1F) as usize;
                    let rd = (insn & 0x1F) as usize;
                    match (ftype, opcode) {
                        (0, 0b000000) => cpu.v[rd] = (cpu.v[rn] as u32) as u128, // FMOV S
                        (1, 0b000000) => cpu.v[rd] = (cpu.v[rn] as u64) as u128, // FMOV D
                        (3, 0b000000) => cpu.v[rd] = (cpu.v[rn] as u16) as u128, // FMOV H
                        (0, 0b000001) => cpu.v[rd] = ((cpu.v[rn] as u32) & 0x7FFF_FFFF) as u128,
                        (1, 0b000001) => cpu.v[rd] = ((cpu.v[rn] as u64) & 0x7FFF_FFFF_FFFF_FFFF) as u128,
                        (3, 0b000001) => cpu.v[rd] = ((cpu.v[rn] as u16) & 0x7FFF) as u128,
                        (0, 0b000010) => cpu.v[rd] = ((cpu.v[rn] as u32) ^ 0x8000_0000) as u128,
                        (1, 0b000010) => cpu.v[rd] = ((cpu.v[rn] as u64) ^ 0x8000_0000_0000_0000) as u128,
                        (3, 0b000010) => cpu.v[rd] = ((cpu.v[rn] as u16) ^ 0x8000) as u128,
                        (0, 0b000011) => cpu.v[rd] = f32::from_bits(cpu.v[rn] as u32).sqrt().to_bits() as u128,
                        (1, 0b000011) => cpu.v[rd] = f64::from_bits(cpu.v[rn] as u64).sqrt().to_bits() as u128,
                        (3, 0b000011) => cpu.v[rd] = f32_to_f16(f16_to_f32(cpu.v[rn] as u16).sqrt()) as u128,
                        // FCVT between f16, f32, and f64
                        (0, 0b000101) => cpu.v[rd] = (f32::from_bits(cpu.v[rn] as u32) as f64).to_bits() as u128,
                        (0, 0b000111) => cpu.v[rd] = f32_to_f16(f32::from_bits(cpu.v[rn] as u32)) as u128,
                        (1, 0b000100) => cpu.v[rd] = (f64::from_bits(cpu.v[rn] as u64) as f32).to_bits() as u128,
                        (1, 0b000111) => cpu.v[rd] = f64_to_f16(f64::from_bits(cpu.v[rn] as u64)) as u128,
                        (3, 0b000100) => cpu.v[rd] = f16_to_f32(cpu.v[rn] as u16).to_bits() as u128,
                        (3, 0b000101) => cpu.v[rd] = (f16_to_f32(cpu.v[rn] as u16) as f64).to_bits() as u128,
                        // FRINTN/P/M/Z/A/I/X
                        (0, 0b001000..=0b001111) => {
                            let x = f32::from_bits(cpu.v[rn] as u32);
                            let r = match opcode & 7 {
                                0 => x.round_ties_even(), // FRINTN
                                1 => x.ceil(),            // FRINTP
                                2 => x.floor(),           // FRINTM
                                3 => x.trunc(),           // FRINTZ
                                4 => x.round(),           // FRINTA
                                _ => x.round_ties_even(), // FRINTX / FRINTI
                            };
                            cpu.v[rd] = r.to_bits() as u128;
                        }
                        (1, 0b001000..=0b001111) => {
                            let x = f64::from_bits(cpu.v[rn] as u64);
                            let r = match opcode & 7 {
                                0 => x.round_ties_even(),
                                1 => x.ceil(),
                                2 => x.floor(),
                                3 => x.trunc(),
                                4 => x.round(),
                                _ => x.round_ties_even(),
                            };
                            cpu.v[rd] = r.to_bits() as u128;
                        }
                        (3, 0b001000..=0b001111) => {
                            let x = f16_to_f32(cpu.v[rn] as u16);
                            let r = match opcode & 7 {
                                0 => x.round_ties_even(),
                                1 => x.ceil(),
                                2 => x.floor(),
                                3 => x.trunc(),
                                4 => x.round(),
                                _ => x.round_ties_even(),
                            };
                            cpu.v[rd] = f32_to_f16(r) as u128;
                        }
                        // FRINT32Z(0x10) / FRINT32X(0x11) / FRINT64Z(0x12) / FRINT64X(0x13)
                        (0 | 1, 0b010000..=0b010011) => {
                            let is_f64 = ftype == 1;
                            let limit = if (opcode & 2) != 0 { 63 } else { 31 };
                            let rmode = if (opcode & 1) != 0 { (cpu.fpcr >> 22) & 3 } else { 3 };
                            let flush = (cpu.fpcr & (1 << 24)) != 0;
                            let mut flags = 0u32;
                            let res = if is_f64 {
                                round_ieee_int(cpu.v[rn] as u64, 52, 11, limit, rmode, flush, &mut flags)
                            } else {
                                round_ieee_int((cpu.v[rn] as u32) as u64, 23, 8, limit, rmode, flush, &mut flags)
                            };
                            cpu.fpsr |= flags;
                            cpu.v[rd] = res as u128;
                        }
                        _ => {
                            undefined_insn(cpu, insn);
                            return;
                        }
                    }
                    cpu.pc = cpu.pc.wrapping_add(4);
                    return;
                }
            }
            _ => {}
        }
    }

    // Conversion between FP and integer (bits[30:29]=00, [28:24]=11110, [21]=1, [15:10]=000000)
    if (insn & 0x7F20_FC00) == 0x1E20_0000 {
        let sf = (insn >> 31) != 0;
        let rmode = (insn >> 19) & 3;
        let opcode = (insn >> 16) & 7;
        let rn = (insn >> 5) & 0x1F;
        let rd = insn & 0x1F;

        match (rmode, opcode) {
            // SCVTF / UCVTF (int -> float)
            (0, 2) | (0, 3) => {
                let unsigned = opcode == 3;
                let src = cpu.reg(rn);
                match ftype {
                    0 => {
                        let f = match (sf, unsigned) {
                            (false, false) => (src as u32 as i32) as f32,
                            (false, true) => (src as u32) as f32,
                            (true, false) => (src as i64) as f32,
                            (true, true) => src as f32,
                        };
                        cpu.v[rd as usize] = f.to_bits() as u128;
                    }
                    1 => {
                        let f = match (sf, unsigned) {
                            (false, false) => (src as u32 as i32) as f64,
                            (false, true) => (src as u32) as f64,
                            (true, false) => (src as i64) as f64,
                            (true, true) => src as f64,
                        };
                        cpu.v[rd as usize] = f.to_bits() as u128;
                    }
                    3 => {
                        let f = match (sf, unsigned) {
                            (false, false) => (src as u32 as i32) as f64,
                            (false, true) => (src as u32) as f64,
                            (true, false) => (src as i64) as f64,
                            (true, true) => src as f64,
                        };
                        cpu.v[rd as usize] = f64_to_f16(f) as u128;
                    }
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                }
            }
            // FMOV (general <-> FP)
            (0, 6) => {
                // FP -> GP (16-bit H -> W/X, 32-bit S -> W, 64-bit D -> X)
                let val = match (sf, ftype) {
                    (false, 0) => (cpu.v[rn as usize] as u32) as u64,
                    (true, 1) => cpu.v[rn as usize] as u64,
                    (_, 3) => (cpu.v[rn as usize] as u16) as u64,
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                };
                cpu.set_reg(rd, val);
            }
            (0, 7) => {
                // GP -> FP (W/X -> H, W -> S, X -> D)
                match (sf, ftype) {
                    (false, 0) => cpu.v[rd as usize] = (cpu.reg(rn) as u32) as u128,
                    (true, 1) => cpu.v[rd as usize] = cpu.reg(rn) as u128,
                    (_, 3) => cpu.v[rd as usize] = (cpu.reg(rn) as u16) as u128,
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                }
            }
            (1, 6) if sf && ftype == 2 => {
                // FMOV Xd, Vn.D[1]
                cpu.set_reg(rd, (cpu.v[rn as usize] >> 64) as u64);
            }
            (1, 7) if sf && ftype == 2 => {
                // FMOV Vd.D[1], Xn
                let lo = cpu.v[rd as usize] & u64::MAX as u128;
                cpu.v[rd as usize] = lo | ((cpu.reg(rn) as u128) << 64);
            }
            // FJCVTZS Wd, Dn (ARMv8.3-JSCVT: sf=0, ftype=1, rmode=3, opcode=6)
            (3, 6) if !sf && ftype == 1 => {
                let flush = (cpu.fpcr & (1 << 24)) != 0;
                let mut z_flag = false;
                let mut flags = 0u32;
                let res = fjcvtzs_core(cpu.v[rn as usize] as u64, flush, &mut z_flag, &mut flags);
                cpu.set_reg(rd, res as u64);
                cpu.set_nzcv(false, z_flag, false, false);
                cpu.fpsr |= flags;
            }
            // FCVTNS/NU/PS/PU/MS/MU/ZS/ZU/AS/AU (float -> int)
            (_, 0) | (_, 1) | (0, 4) | (0, 5) => {
                let unsigned = (opcode & 1) != 0;
                let mode = if opcode >= 4 { 4 } else { rmode };
                let fval: f64 = match ftype {
                    0 => f32::from_bits(cpu.v[rn as usize] as u32) as f64,
                    1 => f64::from_bits(cpu.v[rn as usize] as u64),
                    3 => f16_to_f32(cpu.v[rn as usize] as u16) as f64,
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                };
                let rounded = match mode {
                    0 => fval.round_ties_even(), // N
                    1 => fval.ceil(),            // P
                    2 => fval.floor(),           // M
                    3 => fval.trunc(),           // Z
                    _ => fval.round(),           // A
                };
                let res = float_to_int(rounded, sf, unsigned);
                cpu.set_reg(rd, res);
            }
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        }
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // Conversion between fixed-point and FP (SF 0 0 11110 ftype 0 rmode opcode scale Rn Rd)
    if (insn & 0x5F20_0000) == 0x1E00_0000 {
        let sf = (insn >> 31) != 0;
        let rmode = (insn >> 19) & 3;
        let opcode = (insn >> 16) & 7;
        let scale = 64 - ((insn >> 10) & 0x3F);
        let rn = (insn >> 5) & 0x1F;
        let rd = insn & 0x1F;
        let factor = 2.0f64.powi(scale as i32);
        match (rmode, opcode) {
            (0, 2) | (0, 3) => {
                let unsigned = opcode == 3;
                let src = cpu.reg(rn);
                let base_f = match (sf, unsigned) {
                    (false, false) => (src as u32 as i32) as f64,
                    (false, true) => (src as u32) as f64,
                    (true, false) => (src as i64) as f64,
                    (true, true) => src as f64,
                };
                let res_f = base_f / factor;
                match ftype {
                    0 => cpu.v[rd as usize] = (res_f as f32).to_bits() as u128,
                    1 => cpu.v[rd as usize] = res_f.to_bits() as u128,
                    3 => cpu.v[rd as usize] = f64_to_f16(res_f) as u128,
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                }
            }
            (3, 0) | (3, 1) => {
                let unsigned = opcode == 1;
                let fval = match ftype {
                    0 => f32::from_bits(cpu.v[rn as usize] as u32) as f64,
                    1 => f64::from_bits(cpu.v[rn as usize] as u64),
                    3 => f16_to_f32(cpu.v[rn as usize] as u16) as f64,
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                };
                let res = float_to_int((fval * factor).trunc(), sf, unsigned);
                cpu.set_reg(rd, res);
            }
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        }
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    undefined_insn(cpu, insn);
}

#[inline]
fn fcmp_f32(cpu: &mut Cpu, a: f32, b: f32) {
    if a.is_nan() || b.is_nan() {
        cpu.set_nzcv(false, false, true, true);
    } else if a == b {
        cpu.set_nzcv(false, true, true, false);
    } else if a < b {
        cpu.set_nzcv(true, false, false, false);
    } else {
        cpu.set_nzcv(false, false, true, false);
    }
}

#[inline]
fn fcmp_f64(cpu: &mut Cpu, a: f64, b: f64) {
    if a.is_nan() || b.is_nan() {
        cpu.set_nzcv(false, false, true, true);
    } else if a == b {
        cpu.set_nzcv(false, true, true, false);
    } else if a < b {
        cpu.set_nzcv(true, false, false, false);
    } else {
        cpu.set_nzcv(false, false, true, false);
    }
}

#[inline]
fn fp_max_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() { 0.0 } else { -0.0 }
    } else if a > b { a } else { b }
}

#[inline]
fn fp_min_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() { -0.0 } else { 0.0 }
    } else if a < b { a } else { b }
}

#[inline]
fn fp_max_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() { 0.0 } else { -0.0 }
    } else if a > b { a } else { b }
}

#[inline]
fn fp_min_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() { -0.0 } else { 0.0 }
    } else if a < b { a } else { b }
}

#[inline]
fn fp_maxnm_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() && b.is_nan() {
        f32::NAN
    } else if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else {
        fp_max_f32(a, b)
    }
}

#[inline]
fn fp_minnm_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() && b.is_nan() {
        f32::NAN
    } else if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else {
        fp_min_f32(a, b)
    }
}

#[inline]
fn fp_maxnm_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() && b.is_nan() {
        f64::NAN
    } else if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else {
        fp_max_f64(a, b)
    }
}

#[inline]
fn fp_minnm_f64(a: f64, b: f64) -> f64 {
    if a.is_nan() && b.is_nan() {
        f64::NAN
    } else if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else {
        fp_min_f64(a, b)
    }
}

#[inline]
fn float_to_int(x: f64, sf: bool, unsigned: bool) -> u64 {
    if x.is_nan() {
        return 0;
    }
    match (sf, unsigned) {
        (false, false) => {
            if x >= i32::MAX as f64 {
                i32::MAX as u32 as u64
            } else if x <= i32::MIN as f64 {
                i32::MIN as u32 as u64
            } else {
                (x as i32 as u32) as u64
            }
        }
        (false, true) => {
            if x <= 0.0 {
                0
            } else if x >= u32::MAX as f64 {
                u32::MAX as u64
            } else {
                (x as u32) as u64
            }
        }
        (true, false) => {
            if x >= 9223372036854775808.0 {
                i64::MAX as u64
            } else if x <= -9223372036854775808.0 {
                i64::MIN as u64
            } else {
                (x as i64) as u64
            }
        }
        (true, true) => {
            if x <= 0.0 {
                0
            } else if x >= 18446744073709551616.0 {
                u64::MAX
            } else {
                x as u64
            }
        }
    }
}

// ============================================================================
// Advanced SIMD (NEON) - Essential 64/128-bit vector ops for Darwin & XNU
// ============================================================================
#[inline(always)]
fn get_lane(v: u128, esize_bits: u32, lane: u32) -> u64 {
    let shift = lane * esize_bits;
    if esize_bits == 64 {
        (v >> shift) as u64
    } else {
        ((v >> shift) as u64) & ((1u64 << esize_bits) - 1)
    }
}

#[inline(always)]
fn set_lane(v: u128, esize_bits: u32, lane: u32, val: u64) -> u128 {
    let shift = lane * esize_bits;
    let mask = if esize_bits == 64 {
        u64::MAX as u128
    } else {
        (1u128 << esize_bits) - 1
    };
    (v & !(mask << shift)) | (((val as u128) & mask) << shift)
}

#[inline(always)]
fn sign_ext_lane(val: u64, bits: u32) -> i64 {
    let sh = 64 - bits;
    ((val << sh) as i64) >> sh
}

const AES_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

const AES_INV_SBOX: [u8; 256] = {
    let mut inv = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        inv[AES_SBOX[i] as usize] = i as u8;
        i += 1;
    }
    inv
};

const AES_SHIFT_ROWS: [usize; 16] = [0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11];
const AES_INV_SHIFT_ROWS: [usize; 16] = [0, 13, 10, 7, 4, 1, 14, 11, 8, 5, 2, 15, 12, 9, 6, 3];

#[inline(always)]
fn gf256_xtime(x: u8) -> u8 {
    (x << 1) ^ if (x & 0x80) != 0 { 0x1b } else { 0 }
}

#[inline(always)]
fn gf256_mul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    while b != 0 {
        if (b & 1) != 0 {
            p ^= a;
        }
        a = gf256_xtime(a);
        b >>= 1;
    }
    p
}

fn aes_mix_columns(src: [u8; 16]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for c in 0..4 {
        let off = c * 4;
        let s0 = src[off];
        let s1 = src[off + 1];
        let s2 = src[off + 2];
        let s3 = src[off + 3];
        let x0 = gf256_xtime(s0);
        let x1 = gf256_xtime(s1);
        let x2 = gf256_xtime(s2);
        let x3 = gf256_xtime(s3);
        out[off] = x0 ^ (x1 ^ s1) ^ s2 ^ s3;
        out[off + 1] = s0 ^ x1 ^ (x2 ^ s2) ^ s3;
        out[off + 2] = s0 ^ s1 ^ x2 ^ (x3 ^ s3);
        out[off + 3] = (x0 ^ s0) ^ s1 ^ s2 ^ x3;
    }
    out
}

fn aes_inv_mix_columns(src: [u8; 16]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for c in 0..4 {
        let off = c * 4;
        let s0 = src[off];
        let s1 = src[off + 1];
        let s2 = src[off + 2];
        let s3 = src[off + 3];
        out[off] = gf256_mul(s0, 0x0e)
            ^ gf256_mul(s1, 0x0b)
            ^ gf256_mul(s2, 0x0d)
            ^ gf256_mul(s3, 0x09);
        out[off + 1] = gf256_mul(s0, 0x09)
            ^ gf256_mul(s1, 0x0e)
            ^ gf256_mul(s2, 0x0b)
            ^ gf256_mul(s3, 0x0d);
        out[off + 2] = gf256_mul(s0, 0x0d)
            ^ gf256_mul(s1, 0x09)
            ^ gf256_mul(s2, 0x0e)
            ^ gf256_mul(s3, 0x0b);
        out[off + 3] = gf256_mul(s0, 0x0b)
            ^ gf256_mul(s1, 0x0d)
            ^ gf256_mul(s2, 0x09)
            ^ gf256_mul(s3, 0x0e);
    }
    out
}

fn poly_mul_u64(a: u64, b: u64) -> u128 {
    let mut res = 0u128;
    let a128 = a as u128;
    for i in 0..64 {
        if ((b >> i) & 1) != 0 {
            res ^= a128 << i;
        }
    }
    res
}

fn poly_mul_u8(a: u8, b: u8) -> u16 {
    let mut res = 0u16;
    let a16 = a as u16;
    for i in 0..8 {
        if ((b >> i) & 1) != 0 {
            res ^= a16 << i;
        }
    }
    res
}

fn sha256_hash_4rounds(abcd: u128, efgh: u128, wk: u128, part1: bool) -> u128 {
    let mut a = abcd as u32;
    let mut b = (abcd >> 32) as u32;
    let mut c = (abcd >> 64) as u32;
    let mut d = (abcd >> 96) as u32;
    let mut e = efgh as u32;
    let mut f = (efgh >> 32) as u32;
    let mut g = (efgh >> 64) as u32;
    let mut h = (efgh >> 96) as u32;

    for i in 0..4u32 {
        let w = (wk >> (i * 32)) as u32;
        let ch = ((f ^ g) & e) ^ g;
        let maj = (a & b) | ((a | b) & c);
        let sum1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let t1 = h.wrapping_add(sum1).wrapping_add(ch).wrapping_add(w);
        let t2 = sum0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }

    if part1 {
        (a as u128) | ((b as u128) << 32) | ((c as u128) << 64) | ((d as u128) << 96)
    } else {
        (e as u128) | ((f as u128) << 32) | ((g as u128) << 64) | ((h as u128) << 96)
    }
}

fn sha256_su0(vd: u128, vn: u128) -> u128 {
    let x0 = vd as u32;
    let x1 = (vd >> 32) as u32;
    let x2 = (vd >> 64) as u32;
    let x3 = (vd >> 96) as u32;
    let y0 = vn as u32;
    let s0 = |w: u32| w.rotate_right(7) ^ w.rotate_right(18) ^ (w >> 3);
    let r0 = x0.wrapping_add(s0(x1));
    let r1 = x1.wrapping_add(s0(x2));
    let r2 = x2.wrapping_add(s0(x3));
    let r3 = x3.wrapping_add(s0(y0));
    (r0 as u128) | ((r1 as u128) << 32) | ((r2 as u128) << 64) | ((r3 as u128) << 96)
}

fn sha256_su1(vd: u128, vn: u128, vm: u128) -> u128 {
    let x0 = vd as u32;
    let x1 = (vd >> 32) as u32;
    let x2 = (vd >> 64) as u32;
    let x3 = (vd >> 96) as u32;
    let y1 = (vn >> 32) as u32;
    let y2 = (vn >> 64) as u32;
    let y3 = (vn >> 96) as u32;
    let z0 = vm as u32;
    let z2 = (vm >> 64) as u32;
    let z3 = (vm >> 96) as u32;
    let s1 = |w: u32| w.rotate_right(17) ^ w.rotate_right(19) ^ (w >> 10);
    let r0 = x0.wrapping_add(y1).wrapping_add(s1(z2));
    let r1 = x1.wrapping_add(y2).wrapping_add(s1(z3));
    let r2 = x2.wrapping_add(y3).wrapping_add(s1(r0));
    let r3 = x3.wrapping_add(z0).wrapping_add(s1(r1));
    (r0 as u128) | ((r1 as u128) << 32) | ((r2 as u128) << 64) | ((r3 as u128) << 96)
}

fn exec_advsimd(cpu: &mut Cpu, insn: u32) {
    let q = ((insn >> 30) & 1) != 0;
    let u = ((insn >> 29) & 1) != 0;
    let rn = ((insn >> 5) & 0x1F) as usize;
    let rd = (insn & 0x1F) as usize;
    let datasize_mask: u128 = if q { u128::MAX } else { u64::MAX as u128 };

    // 0. Cryptographic AES (AESE / AESD / AESMC / AESIMC):
    // 01001110 00101000 01 op[1:0] 10 Rn Rd (mask 0xFFFF_CC00 == 0x4E28_4800)
    if (insn & 0xFFFF_CC00) == 0x4E28_4800 {
        let op = (insn >> 12) & 3;
        let out = match op {
            0 => {
                // AESE Vd.16B, Vn.16B: ShiftRows(SubBytes(Vd ^ Vn))
                let state = (cpu.v[rd] ^ cpu.v[rn]).to_le_bytes();
                let mut res = [0u8; 16];
                for i in 0..16 {
                    res[i] = AES_SBOX[state[AES_SHIFT_ROWS[i]] as usize];
                }
                res
            }
            1 => {
                // AESD Vd.16B, Vn.16B: InvShiftRows(InvSubBytes(Vd ^ Vn))
                let state = (cpu.v[rd] ^ cpu.v[rn]).to_le_bytes();
                let mut res = [0u8; 16];
                for i in 0..16 {
                    res[i] = AES_INV_SBOX[state[AES_INV_SHIFT_ROWS[i]] as usize];
                }
                res
            }
            2 => aes_mix_columns(cpu.v[rn].to_le_bytes()),
            3 => aes_inv_mix_columns(cpu.v[rn].to_le_bytes()),
            _ => unreachable!(),
        };
        cpu.v[rd] = u128::from_le_bytes(out);
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // 0b. Cryptographic SHA-1 & SHA-256 two-register:
    // SHA1H (0x5E28_0800), SHA1SU1 (0x5E28_1800), SHA256SU0 (0x5E28_2800)
    if (insn & 0xFFFF_FC00) == 0x5E28_0800 {
        cpu.v[rd] = (cpu.v[rn] as u32).rotate_left(30) as u128;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }
    if (insn & 0xFFFF_FC00) == 0x5E28_1800 {
        cpu.v[rd] = sha1_su1(cpu.v[rd], cpu.v[rn]);
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }
    if (insn & 0xFFFF_FC00) == 0x5E28_2800 {
        cpu.v[rd] = sha256_su0(cpu.v[rd], cpu.v[rn]);
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // 0c. Cryptographic SHA-1 three-register: SHA1C / SHA1P / SHA1M / SHA1SU0
    // 01011110 000 Rm 00 op[1:0] 00 Rn Rd (mask 0xFFE0_CC00 == 0x5E00_0000)
    if (insn & 0xFFE0_CC00) == 0x5E00_0000 {
        let rm = ((insn >> 16) & 0x1F) as usize;
        let op = (insn >> 12) & 3;
        cpu.v[rd] = match op {
            0..=2 => sha1_hash_4rounds(cpu.v[rd], cpu.v[rn] as u32, cpu.v[rm], op),
            _ => sha1_su0(cpu.v[rd], cpu.v[rn], cpu.v[rm]),
        };
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // 0d. Cryptographic SHA-256 three-register: SHA256H / SHA256H2 / SHA256SU1
    // 01011110 000 Rm 01 op[1:0] 00 Rn Rd (mask 0xFFE0_CC00 == 0x5E00_4000)
    if (insn & 0xFFE0_CC00) == 0x5E00_4000 {
        let rm = ((insn >> 16) & 0x1F) as usize;
        let op = (insn >> 12) & 3;
        match op {
            0 => {
                // SHA256H Qd, Qn, Vm.4S
                cpu.v[rd] = sha256_hash_4rounds(cpu.v[rd], cpu.v[rn], cpu.v[rm], true);
            }
            1 => {
                // SHA256H2 Qd, Qn, Vm.4S (Vn = abcd, Vd = efgh)
                cpu.v[rd] = sha256_hash_4rounds(cpu.v[rn], cpu.v[rd], cpu.v[rm], false);
            }
            2 => {
                // SHA256SU1 Vd.4S, Vn.4S, Vm.4S
                cpu.v[rd] = sha256_su1(cpu.v[rd], cpu.v[rn], cpu.v[rm]);
            }
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        }
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // 0e. Cryptographic SHA-3 (EOR3 / BCAX / RAX1 / XAR) & SHA-512 (SHA512H / H2 / SU0 / SU1):
    // top byte 0xCE
    if (insn >> 24) == 0xCE {
        if exec_crypto_sha3_sha512(cpu, insn) {
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        undefined_insn(cpu, insn);
        return;
    }

    // 1. AdvSIMD modified immediate (MOVI / MVNI / ORR / BIC / FMOV): [31]=0, [28:19]=0111100000
    if (insn & 0x9FF8_0000) == 0x0F00_0000 && ((insn >> 10) & 1) == 1 {
        let op = u;
        let o2 = ((insn >> 11) & 1) != 0;
        let abc = (insn >> 16) & 7;
        let cmode = (insn >> 12) & 0xF;
        let defgh = (insn >> 5) & 0x1F;
        let imm8 = ((abc << 5) | defgh) as u64;

        // o2=1 is only allocated for AdvSIMD FP16 FMOV Vd.4H/8H, #imm (op=0, cmode=0xF).
        // op=1, cmode=0xF, Q=0 is unallocated in ARMv8-A.
        if (o2 && (op || cmode != 0xF)) || (op && cmode == 0xF && !q) {
            undefined_insn(cpu, insn);
            return;
        }

        let val64: u64 = match (op, cmode, o2) {
            // MOVI / ORR 32-bit shifted left
            (false, 0x0..=0x7, false) => {
                let shift = ((cmode >> 1) & 3) * 8;
                let w = (imm8 as u32) << shift;
                ((w as u64) << 32) | (w as u64)
            }
            // MOVI / ORR 16-bit
            (false, 0x8..=0xB, false) => {
                let shift = ((cmode >> 1) & 1) * 8;
                let h = ((imm8 as u16) << shift) as u64;
                h | (h << 16) | (h << 32) | (h << 48)
            }
            // MOVI 32-bit shifting ones
            (false, 0xC, false) => {
                let w = ((imm8 as u32) << 8) | 0xFF;
                ((w as u64) << 32) | (w as u64)
            }
            (false, 0xD, false) => {
                let w = ((imm8 as u32) << 16) | 0xFFFF;
                ((w as u64) << 32) | (w as u64)
            }
            // MOVI 8-bit replicated
            (false, 0xE, false) => imm8 * 0x0101_0101_0101_0101,
            // FMOV 32-bit vector (o2=0)
            (false, 0xF, false) => {
                let w = vfp_expand_imm_f32(imm8 as u32).to_bits() as u64;
                (w << 32) | w
            }
            // FMOV 16-bit vector (FEAT_FP16: op=0, cmode=0xF, o2=1)
            (false, 0xF, true) => {
                let h = vfp_expand_imm_f16(imm8 as u32) as u64;
                h | (h << 16) | (h << 32) | (h << 48)
            }
            // MVNI / BIC 32-bit
            (true, 0x0..=0x7, false) => {
                let shift = ((cmode >> 1) & 3) * 8;
                let w = !((imm8 as u32) << shift);
                ((w as u64) << 32) | (w as u64)
            }
            // MVNI / BIC 16-bit
            (true, 0x8..=0xB, false) => {
                let shift = ((cmode >> 1) & 1) * 8;
                let h = (!((imm8 as u16) << shift)) as u64;
                h | (h << 16) | (h << 32) | (h << 48)
            }
            // MVNI 32-bit shifting ones
            (true, 0xC, false) => {
                let w = !(((imm8 as u32) << 8) | 0xFF);
                ((w as u64) << 32) | (w as u64)
            }
            (true, 0xD, false) => {
                let w = !(((imm8 as u32) << 16) | 0xFFFF);
                ((w as u64) << 32) | (w as u64)
            }
            // MOVI 64-bit bytemask (op=1, cmode=1110) - used constantly for MOVI Vd.2D, #0!
            (true, 0xE, false) => {
                let mut v = 0u64;
                for i in 0..8 {
                    if ((imm8 >> i) & 1) != 0 {
                        v |= 0xFFu64 << (i * 8);
                    }
                }
                v
            }
            // FMOV 64-bit vector (op=1, cmode=1111, Q=1)
            (true, 0xF, false) => vfp_expand_imm_f64(imm8 as u32).to_bits(),
            _ => unreachable!(),
        };

        let imm128 = if q {
            (val64 as u128) | ((val64 as u128) << 64)
        } else {
            val64 as u128
        };

        let is_orr = !op && (cmode & 1) == 1 && cmode < 0xC;
        let is_bic = op && (cmode & 1) == 1 && cmode < 0xC;
        cpu.v[rd] = if is_orr {
            (cpu.v[rd] | imm128) & datasize_mask
        } else if is_bic {
            // Note: for BIC we already inverted val64 above!
            (cpu.v[rd] & imm128) & datasize_mask
        } else {
            imm128
        };
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // 2. AdvSIMD Copy: DUP (element/general), SMOV, UMOV, INS (general/element): [31]=0, [28:21]=01110000, [15]=0, [10]=1
    if (insn & 0x9FE0_8400) == 0x0E00_0400 {
        let op = u;
        let imm5 = (insn >> 16) & 0x1F;
        let imm4 = (insn >> 11) & 0xF;
        if imm5 == 0 {
            undefined_insn(cpu, insn);
            return;
        }
        let tz = imm5.trailing_zeros();
        let esize_bits = 8u32 << tz;
        let index = imm5 >> (tz + 1);
        let lanes = if q { 128 / esize_bits } else { 64 / esize_bits };

        if !op {
            match imm4 {
                0b0000 => {
                    // DUP Vd.T, Vn.Ts[index]
                    let elem = get_lane(cpu.v[rn], esize_bits, index);
                    let mut out = 0u128;
                    for i in 0..lanes {
                        out = set_lane(out, esize_bits, i, elem);
                    }
                    cpu.v[rd] = out;
                }
                0b0001 => {
                    // DUP Vd.T, Rn
                    let elem = cpu.reg(rn as u32);
                    let mut out = 0u128;
                    for i in 0..lanes {
                        out = set_lane(out, esize_bits, i, elem);
                    }
                    cpu.v[rd] = out;
                }
                0b0011 => {
                    // INS Vd.Ts[index], Rn
                    let val = cpu.reg(rn as u32);
                    cpu.v[rd] = set_lane(cpu.v[rd], esize_bits, index, val);
                }
                0b0101 => {
                    // SMOV Rd, Vn.Ts[index]
                    let elem = get_lane(cpu.v[rn], esize_bits, index);
                    let signed = sign_ext_lane(elem, esize_bits) as u64;
                    let res = if q { signed } else { (signed as u32) as u64 };
                    cpu.set_reg(rd as u32, res);
                }
                0b0111 => {
                    // UMOV Rd, Vn.Ts[index]
                    let elem = get_lane(cpu.v[rn], esize_bits, index);
                    let res = if q { elem } else { (elem as u32) as u64 };
                    cpu.set_reg(rd as u32, res);
                }
                _ => {
                    undefined_insn(cpu, insn);
                    return;
                }
            }
        } else {
            // INS Vd.Ts[dst_idx], Vn.Ts[src_idx]
            let src_idx = imm4 >> tz;
            let elem = get_lane(cpu.v[rn], esize_bits, src_idx);
            cpu.v[rd] = set_lane(cpu.v[rd], esize_bits, index, elem);
        }
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // 3. AdvSIMD Scalar Copy: DUP Sd/Dd, Vn.Ts[idx]: 0 1 0 11110 000 imm5 000001 Rn Rd
    if (insn & 0xFFE0_FC00) == 0x5E00_0400 {
        let imm5 = (insn >> 16) & 0x1F;
        if imm5 == 0 {
            undefined_insn(cpu, insn);
            return;
        }
        let tz = imm5.trailing_zeros();
        let esize_bits = 8u32 << tz;
        let index = imm5 >> (tz + 1);
        cpu.v[rd] = get_lane(cpu.v[rn], esize_bits, index) as u128;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // 4. AdvSIMD Extract: EXT Vd, Vn, Vm, #imm4: 0 Q 101110 000 Rm 0 imm4 0 Rn Rd
    if (insn & 0xBFE0_8400) == 0x2E00_0000 {
        let rm = ((insn >> 16) & 0x1F) as usize;
        let imm4 = (insn >> 11) & 0xF;
        let shift_bytes = if q { imm4 } else { imm4 & 7 };
        let res = if q {
            let lo = cpu.v[rn];
            let hi = cpu.v[rm];
            if shift_bytes == 0 {
                lo
            } else {
                (lo >> (shift_bytes * 8)) | (hi << ((16 - shift_bytes) * 8))
            }
        } else {
            let lo = (cpu.v[rn] as u64) as u128;
            let hi = (cpu.v[rm] as u64) as u128;
            let comb = lo | (hi << 64);
            ((comb >> (shift_bytes * 8)) as u64) as u128
        };
        cpu.v[rd] = res;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // 5. AdvSIMD Table lookup: TBL / TBX: 0 Q 001110 000 Rm 0 len op 00 Rn Rd
    if (insn & 0xBFE0_8C00) == 0x0E00_0000 {
        let rm = ((insn >> 16) & 0x1F) as usize;
        let len = (((insn >> 13) & 3) + 1) as usize;
        let is_tbx = ((insn >> 12) & 1) != 0;
        let nbytes = if q { 16usize } else { 8usize };
        let mut table = [0u8; 64];
        for r in 0..len {
            let v = cpu.v[(rn + r) & 31].to_le_bytes();
            table[r * 16..(r + 1) * 16].copy_from_slice(&v);
        }
        let indices = cpu.v[rm].to_le_bytes();
        let mut out = if is_tbx {
            cpu.v[rd].to_le_bytes()
        } else {
            [0u8; 16]
        };
        if !q {
            out[8..16].fill(0);
        }
        let max_idx = len * 16;
        for i in 0..nbytes {
            let idx = indices[i] as usize;
            if idx < max_idx {
                out[i] = table[idx];
            } else if !is_tbx {
                out[i] = 0;
            }
        }
        cpu.v[rd] = u128::from_le_bytes(out) & datasize_mask;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // 6. AdvSIMD Permute: UZP1/TRN1/ZIP1/UZP2/TRN2/ZIP2: 0 Q 001110 size 0 Rm 0 opc 10 Rn Rd
    if (insn & 0xBF20_8C00) == 0x0E00_0800 {
        let size = (insn >> 22) & 3;
        let rm = ((insn >> 16) & 0x1F) as usize;
        let opc = (insn >> 12) & 7;
        let esize = 8u32 << size;
        let lanes = if q { 128 / esize } else { 64 / esize };
        let vn = cpu.v[rn];
        let vm = cpu.v[rm];
        let mut out = 0u128;
        match opc {
            1 => {
                // UZP1
                let half = lanes / 2;
                for i in 0..half {
                    out = set_lane(out, esize, i, get_lane(vn, esize, i * 2));
                    out = set_lane(out, esize, i + half, get_lane(vm, esize, i * 2));
                }
            }
            2 => {
                // TRN1
                let pairs = lanes / 2;
                for i in 0..pairs {
                    out = set_lane(out, esize, i * 2, get_lane(vn, esize, i * 2));
                    out = set_lane(out, esize, i * 2 + 1, get_lane(vm, esize, i * 2));
                }
            }
            3 => {
                // ZIP1
                let pairs = lanes / 2;
                for i in 0..pairs {
                    out = set_lane(out, esize, i * 2, get_lane(vn, esize, i));
                    out = set_lane(out, esize, i * 2 + 1, get_lane(vm, esize, i));
                }
            }
            5 => {
                // UZP2
                let half = lanes / 2;
                for i in 0..half {
                    out = set_lane(out, esize, i, get_lane(vn, esize, i * 2 + 1));
                    out = set_lane(out, esize, i + half, get_lane(vm, esize, i * 2 + 1));
                }
            }
            6 => {
                // TRN2
                let pairs = lanes / 2;
                for i in 0..pairs {
                    out = set_lane(out, esize, i * 2, get_lane(vn, esize, i * 2 + 1));
                    out = set_lane(out, esize, i * 2 + 1, get_lane(vm, esize, i * 2 + 1));
                }
            }
            7 => {
                // ZIP2
                let pairs = lanes / 2;
                for i in 0..pairs {
                    out = set_lane(out, esize, i * 2, get_lane(vn, esize, i + pairs));
                    out = set_lane(out, esize, i * 2 + 1, get_lane(vm, esize, i + pairs));
                }
            }
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        }
        cpu.v[rd] = out & datasize_mask;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // 7. AdvSIMD Three Same (vector): 0 Q U 01110 size 1 Rm opcode 1 Rn Rd
    if (insn & 0x9F20_0400) == 0x0E20_0400 {
        exec_advsimd_three_same(cpu, insn);
        return;
    }

    // 7a. AdvSIMD Three Same Extra (RDM SQRDMLAH/SH, DotProd SDOT/UDOT, FCMA FCMLA/FCADD):
    //     0 Q U 01110 size 0 Rm 1xxxx 1 Rn Rd (size != 0, bit21 = 0, bit15 = 1, bit10 = 1)
    if (insn & 0x9F20_8400) == 0x0E00_8400 && ((insn >> 22) & 3) != 0 {
        exec_advsimd_three_same_extra(cpu, insn);
        return;
    }

    // 7a2. AdvSIMD Three Same FP16 (vector): 0 Q U 01110 a 1 0 Rm 00 opc 1 Rn Rd
    if (insn & 0x9F60_C400) == 0x0E40_0400 {
        exec_advsimd_three_same_fp16(cpu, insn);
        return;
    }

    // 7a3. AdvSIMD Scalar Three Same Extra (RDM SQRDMLAH/SH scalar):
    //      0 1 1 11110 size 0 Rm 1000 op 1 Rn Rd
    if (insn & 0xFF20_F400) == 0x7E00_8400 {
        let size = (insn >> 22) & 3;
        let rm = ((insn >> 16) & 0x1F) as usize;
        let is_sub = ((insn >> 11) & 1) != 0;
        let esize = match size {
            1 => 16u32,
            2 => 32u32,
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        let a = get_lane(cpu.v[rn], esize, 0);
        let b = get_lane(cpu.v[rm], esize, 0);
        let d = get_lane(cpu.v[rd], esize, 0);
        let (res, sat) = sqrdmlah_lane(d, a, b, esize, is_sub);
        if sat {
            cpu.fpsr |= 1 << 27;
        }
        cpu.v[rd] = res as u128;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // 7b. AdvSIMD Three Different (vector): 0 Q U 01110 size 1 Rm opcode 00 Rn Rd
    if (insn & 0x9F20_0C00) == 0x0E20_0000 {
        exec_advsimd_three_diff(cpu, insn);
        return;
    }

    // 8. AdvSIMD Two-Register Miscellaneous (vector): 0 Q U 01110 size 10000 opcode 10 Rn Rd
    if (insn & 0x9F3E_0C00) == 0x0E20_0800 {
        exec_advsimd_two_reg_misc(cpu, insn);
        return;
    }

    // 8a. AdvSIMD Two-Register Miscellaneous FP16 (vector): 0 Q U 01110 a 1 11100 opcode 10 Rn Rd
    if (insn & 0x9F7E_0C00) == 0x0E78_0800 {
        exec_advsimd_two_reg_misc_fp16(cpu, insn);
        return;
    }

    // 9. AdvSIMD Across Lanes (ADDV, UMAXV, UMINV, SMAXV, SMINV, SADDLV, UADDLV): 0 Q U 01110 size 11000 opcode 10 Rn Rd
    if (insn & 0x9F3E_0C00) == 0x0E30_0800 {
        exec_advsimd_across_lanes(cpu, insn);
        return;
    }

    // 10. AdvSIMD Shift by Immediate (vector): 0 Q U 01111 0 immh immb opcode 1 Rn Rd
    if (insn & 0x9F80_0400) == 0x0F00_0400 && ((insn >> 19) & 0xF) != 0 {
        exec_advsimd_shift_imm(cpu, insn);
        return;
    }

    // 10b. AdvSIMD Vector x Indexed Element: 0 Q U 01111 size L M Rm opcode H 0 Rn Rd
    if (insn & 0x9F00_0400) == 0x0F00_0000 {
        exec_advsimd_vec_indexed(cpu, insn);
        return;
    }

    // 10c. AdvSIMD Scalar x Indexed Element: 0 1 U 11111 size L M Rm opcode H 0 Rn Rd
    if (insn & 0xDF00_0400) == 0x5F00_0000 {
        exec_advsimd_scalar_indexed(cpu, insn);
        return;
    }

    // 11. AdvSIMD Scalar Three Same: 0 1 U 11110 size 1 Rm opcode 1 Rn Rd
    if (insn & 0xDF20_0400) == 0x5E20_0400 {
        let size = (insn >> 22) & 3;
        let rm = ((insn >> 16) & 0x1F) as usize;
        let opcode = (insn >> 11) & 0x1F;
        // Scalar FP three-same (size = 2 for S, 3 for D)
        if matches!(opcode, 0b11010..=0b11111) && (size == 2 || size == 3) {
            let res: u64 = if size == 2 {
                let a = f32::from_bits(cpu.v[rn] as u32);
                let b = f32::from_bits(cpu.v[rm] as u32);
                let bits = match (u, opcode) {
                    (true, 0b11010) => (a - b).abs().to_bits(),                 // FABD
                    (false, 0b11011) => {
                        let r = if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                            if a.is_sign_negative() ^ b.is_sign_negative() { -2.0 } else { 2.0 }
                        } else {
                            a * b
                        };
                        r.to_bits()
                    }
                    (false, 0b11100) => if a == b { u32::MAX } else { 0 },      // FCMEQ
                    (true, 0b11100) => if a > b { u32::MAX } else { 0 },        // FCMGT (size[1]=1)
                    (true, 0b11101) => if a.abs() > b.abs() { u32::MAX } else { 0 }, // FACGT
                    (false, 0b11111) => {
                        let r = if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                            1.5f32
                        } else {
                            (3.0f32 - a * b) * 0.5
                        };
                        r.to_bits()
                    } // FRSQRTS (size[1]=1)
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                };
                bits as u64
            } else {
                let a = f64::from_bits(cpu.v[rn] as u64);
                let b = f64::from_bits(cpu.v[rm] as u64);
                match (u, opcode) {
                    (true, 0b11010) => (a - b).abs().to_bits(),
                    (false, 0b11011) => {
                        let r = if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                            if a.is_sign_negative() ^ b.is_sign_negative() { -2.0 } else { 2.0 }
                        } else {
                            a * b
                        };
                        r.to_bits()
                    }
                    (false, 0b11100) => if a == b { u64::MAX } else { 0 },
                    (true, 0b11100) => if a > b { u64::MAX } else { 0 },
                    (true, 0b11101) => if a.abs() > b.abs() { u64::MAX } else { 0 },
                    (false, 0b11111) => {
                        let r = if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                            1.5f64
                        } else {
                            (3.0f64 - a * b) * 0.5
                        };
                        r.to_bits()
                    }
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                }
            };
            cpu.v[rd] = res as u128;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        // Scalar FP three-same with size[1]=0 (size=0 S, size=1 D): FCMEQ, FCMGE, FACGE, FMULX, FRECPS
        if matches!(opcode, 0b11011..=0b11111) && (size == 0 || size == 1) {
            let res: u64 = if size == 0 {
                let a = f32::from_bits(cpu.v[rn] as u32);
                let b = f32::from_bits(cpu.v[rm] as u32);
                let bits = match (u, opcode) {
                    (false, 0b11011) => {
                        let r = if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                            if a.is_sign_negative() ^ b.is_sign_negative() { -2.0 } else { 2.0 }
                        } else {
                            a * b
                        };
                        r.to_bits()
                    }
                    (false, 0b11100) => if a == b { u32::MAX } else { 0 },      // FCMEQ
                    (true, 0b11100) => if a >= b { u32::MAX } else { 0 },       // FCMGE
                    (true, 0b11101) => if a.abs() >= b.abs() { u32::MAX } else { 0 }, // FACGE
                    (false, 0b11111) => {
                        let r = if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                            2.0f32
                        } else {
                            2.0f32 - a * b
                        };
                        r.to_bits()
                    } // FRECPS
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                };
                bits as u64
            } else {
                let a = f64::from_bits(cpu.v[rn] as u64);
                let b = f64::from_bits(cpu.v[rm] as u64);
                match (u, opcode) {
                    (false, 0b11011) => {
                        let r = if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                            if a.is_sign_negative() ^ b.is_sign_negative() { -2.0 } else { 2.0 }
                        } else {
                            a * b
                        };
                        r.to_bits()
                    }
                    (false, 0b11100) => if a == b { u64::MAX } else { 0 },
                    (true, 0b11100) => if a >= b { u64::MAX } else { 0 },
                    (true, 0b11101) => if a.abs() >= b.abs() { u64::MAX } else { 0 },
                    (false, 0b11111) => {
                        let r = if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                            2.0f64
                        } else {
                            2.0f64 - a * b
                        };
                        r.to_bits()
                    }
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                }
            };
            cpu.v[rd] = res as u128;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        // Scalar integer three-same (all sizes for SQADD/UQADD/SQSUB/UQSUB/SQSHL/UQSHL/SQRSHL/UQRSHL,
        // size 1/2 for SQDMULH/SQRDMULH, size 3 for ADD/SUB/CM*/SSHL/USHL/SRSHL/URSHL)
        let esize = 8u32 << size;
        let a = get_lane(cpu.v[rn], esize, 0);
        let b = get_lane(cpu.v[rm], esize, 0);
        let mut sat = false;
        let res = match (u, opcode) {
            (false, 0b00001) => {
                let (v, s) = sat_signed(
                    sign_ext_lane(a, esize) as i128 + sign_ext_lane(b, esize) as i128,
                    esize,
                );
                sat = s;
                v
            }
            (true, 0b00001) => {
                let (v, s) = sat_unsigned(a as i128 + b as i128, esize);
                sat = s;
                v
            }
            (false, 0b00101) => {
                let (v, s) = sat_signed(
                    sign_ext_lane(a, esize) as i128 - sign_ext_lane(b, esize) as i128,
                    esize,
                );
                sat = s;
                v
            }
            (true, 0b00101) => {
                let (v, s) = sat_unsigned(a as i128 - b as i128, esize);
                sat = s;
                v
            }
            (false, 0b01001) => {
                let (v, s) = var_shift_lane(a, b as u8 as i8, esize, false, false, true);
                sat = s;
                v
            }
            (true, 0b01001) => {
                let (v, s) = var_shift_lane(a, b as u8 as i8, esize, true, false, true);
                sat = s;
                v
            }
            (false, 0b01011) => {
                let (v, s) = var_shift_lane(a, b as u8 as i8, esize, false, true, true);
                sat = s;
                v
            }
            (true, 0b01011) => {
                let (v, s) = var_shift_lane(a, b as u8 as i8, esize, true, true, true);
                sat = s;
                v
            }
            (_, 0b10110) if size == 1 || size == 2 => {
                let (v, s) = sqdmulh_lane(a, b, esize, u);
                sat = s;
                v
            }
            (false, 0b10000) if size == 3 => a.wrapping_add(b),
            (true, 0b10000) if size == 3 => a.wrapping_sub(b),
            (true, 0b10001) if size == 3 => if a == b { u64::MAX } else { 0 },
            (false, 0b00110) if size == 3 => if (a as i64) > (b as i64) { u64::MAX } else { 0 },
            (false, 0b00111) if size == 3 => if (a as i64) >= (b as i64) { u64::MAX } else { 0 },
            (true, 0b00110) if size == 3 => if a > b { u64::MAX } else { 0 },
            (true, 0b00111) if size == 3 => if a >= b { u64::MAX } else { 0 },
            (false, 0b10001) if size == 3 => if (a & b) != 0 { u64::MAX } else { 0 },
            (false, 0b01000) if size == 3 => var_shift_lane(a, b as u8 as i8, 64, false, false, false).0,
            (true, 0b01000) if size == 3 => var_shift_lane(a, b as u8 as i8, 64, true, false, false).0,
            (false, 0b01010) if size == 3 => var_shift_lane(a, b as u8 as i8, 64, false, true, false).0,
            (true, 0b01010) if size == 3 => var_shift_lane(a, b as u8 as i8, 64, true, true, false).0,
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        if sat {
            cpu.fpsr |= 1 << 27;
        }
        cpu.v[rd] = res as u128;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // 11b. AdvSIMD Scalar Two-Register Miscellaneous: 0 1 U 11110 size 10000 opcode 10 Rn Rd
    if (insn & 0xDF3E_0C00) == 0x5E20_0800 {
        exec_advsimd_scalar_two_reg_misc(cpu, insn);
        return;
    }

    // 12. AdvSIMD Scalar Pairwise (ADDP, FADDP, FMAXP, FMINP, FMAXNMP, FMINNMP):
    //     0 1 U 11110 size 11000 opcode[4:0] 10 Rn Rd
    if (insn & 0xDF3E_0C00) == 0x5E30_0800 {
        let size = (insn >> 22) & 3;
        let opcode = (insn >> 12) & 0x1F;
        let vn = cpu.v[rn];
        let res: u64 = match (u, size, opcode) {
            (false, 3, 0b11011) => {
                // ADDP Dd, Vn.2D
                (vn as u64).wrapping_add((vn >> 64) as u64)
            }
            (true, 0, 0b01101) => {
                // FADDP Sd, Vn.2S
                let a = f32::from_bits(vn as u32);
                let b = f32::from_bits((vn >> 32) as u32);
                (a + b).to_bits() as u64
            }
            (true, 1, 0b01101) => {
                // FADDP Dd, Vn.2D
                let a = f64::from_bits(vn as u64);
                let b = f64::from_bits((vn >> 64) as u64);
                (a + b).to_bits()
            }
            (true, 0, 0b01111) => {
                // FMAXP Sd, Vn.2S
                let a = f32::from_bits(vn as u32);
                let b = f32::from_bits((vn >> 32) as u32);
                fp_max_f32(a, b).to_bits() as u64
            }
            (true, 1, 0b01111) => {
                // FMAXP Dd, Vn.2D
                let a = f64::from_bits(vn as u64);
                let b = f64::from_bits((vn >> 64) as u64);
                fp_max_f64(a, b).to_bits()
            }
            (true, 2, 0b01111) => {
                // FMINP Sd, Vn.2S
                let a = f32::from_bits(vn as u32);
                let b = f32::from_bits((vn >> 32) as u32);
                fp_min_f32(a, b).to_bits() as u64
            }
            (true, 3, 0b01111) => {
                // FMINP Dd, Vn.2D
                let a = f64::from_bits(vn as u64);
                let b = f64::from_bits((vn >> 64) as u64);
                fp_min_f64(a, b).to_bits()
            }
            (true, 0, 0b01100) => {
                // FMAXNMP Sd, Vn.2S
                let a = f32::from_bits(vn as u32);
                let b = f32::from_bits((vn >> 32) as u32);
                fp_maxnm_f32(a, b).to_bits() as u64
            }
            (true, 1, 0b01100) => {
                // FMAXNMP Dd, Vn.2D
                let a = f64::from_bits(vn as u64);
                let b = f64::from_bits((vn >> 64) as u64);
                fp_maxnm_f64(a, b).to_bits()
            }
            (true, 2, 0b01100) => {
                // FMINNMP Sd, Vn.2S
                let a = f32::from_bits(vn as u32);
                let b = f32::from_bits((vn >> 32) as u32);
                fp_minnm_f32(a, b).to_bits() as u64
            }
            (true, 3, 0b01100) => {
                // FMINNMP Dd, Vn.2D
                let a = f64::from_bits(vn as u64);
                let b = f64::from_bits((vn >> 64) as u64);
                fp_minnm_f64(a, b).to_bits()
            }
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        cpu.v[rd] = res as u128;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // 13. AdvSIMD Scalar Shift by Immediate: 0 1 U 11111 0 immh immb opcode 1 Rn Rd
    if (insn & 0xDF80_0400) == 0x5F00_0400 && ((insn >> 19) & 0xF) != 0 {
        let immh = (insn >> 19) & 0xF;
        let immb = (insn >> 16) & 7;
        let opcode = (insn >> 11) & 0x1F;
        let highest = 31 - immh.leading_zeros(); // 0=B, 1=H, 2=S, 3=D
        let esize = 8u32 << highest;
        let immhb = (immh << 3) | immb;
        let shift_right = (2 * esize) - immhb;
        let shift_left = immhb - esize;

        // Narrowing saturating right shifts (scalar): SQSHRN, SQRSHRN, UQSHRN, UQRSHRN, SQSHRUN, SQRSHRUN
        if matches!(opcode, 0b10000..=0b10011) && esize < 64 {
            let round = (opcode & 1) != 0;
            let src_esize = esize * 2;
            let nshift = src_esize - immhb;
            let raw = get_lane(cpu.v[rn], src_esize, 0);
            let (res, sat) = match (u, opcode >> 1) {
                (true, 0b1000) => {
                    // SQSHRUN / SQRSHRUN
                    let s = sign_ext_lane(raw, src_esize) as i128;
                    let r = if round { s + (1i128 << (nshift - 1)) } else { s } >> nshift;
                    sat_unsigned(r, esize)
                }
                (false, 0b1001) => {
                    // SQSHRN / SQRSHRN
                    let s = sign_ext_lane(raw, src_esize) as i128;
                    let r = if round { s + (1i128 << (nshift - 1)) } else { s } >> nshift;
                    sat_signed(r, esize)
                }
                (true, 0b1001) => {
                    // UQSHRN / UQRSHRN
                    let r = if round {
                        ((raw as u128) + (1u128 << (nshift - 1))) >> nshift
                    } else {
                        (raw as u128) >> nshift
                    };
                    sat_unsigned(r as i128, esize)
                }
                _ => {
                    undefined_insn(cpu, insn);
                    return;
                }
            };
            if sat {
                cpu.fpsr |= 1 << 27;
            }
            cpu.v[rd] = res as u128;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }

        // Scalar fixed-point SCVTF/UCVTF (0b11100) and FCVTZS/FCVTZU (0b11111)
        if (opcode == 0b11100 || opcode == 0b11111) && (esize == 32 || esize == 64) {
            let fbits = (2 * esize) - immhb;
            let factor = 2.0f64.powi(fbits as i32);
            let a = get_lane(cpu.v[rn], esize, 0);
            let r = match (esize, opcode, u) {
                (32, 0b11100, false) => (((a as u32 as i32) as f64 / factor) as f32).to_bits() as u64,
                (32, 0b11100, true) => (((a as u32) as f64 / factor) as f32).to_bits() as u64,
                (64, 0b11100, false) => ((a as i64) as f64 / factor).to_bits(),
                (64, 0b11100, true) => (a as f64 / factor).to_bits(),
                (32, 0b11111, false) => float_to_int((f32::from_bits(a as u32) as f64 * factor).trunc(), false, false),
                (32, 0b11111, true) => float_to_int((f32::from_bits(a as u32) as f64 * factor).trunc(), false, true),
                (64, 0b11111, false) => float_to_int((f64::from_bits(a) * factor).trunc(), true, false),
                (64, 0b11111, true) => float_to_int((f64::from_bits(a) * factor).trunc(), true, true),
                _ => unreachable!(),
            };
            cpu.v[rd] = r as u128;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }

        // Scalar saturating shift left: SQSHL (u=0, 0b01110), UQSHL (u=1, 0b01110), SQSHLU (u=1, 0b01100)
        if opcode == 0b01110 || (u && opcode == 0b01100) {
            let a = get_lane(cpu.v[rn], esize, 0);
            let (v, sat) = if opcode == 0b01100 {
                let sa = sign_ext_lane(a, esize) as i128;
                sat_unsigned(sa << shift_left, esize)
            } else if u {
                sat_unsigned((a as i128) << shift_left, esize)
            } else {
                let sa = sign_ext_lane(a, esize) as i128;
                sat_signed(sa << shift_left, esize)
            };
            if sat {
                cpu.fpsr |= 1 << 27;
            }
            cpu.v[rd] = v as u128;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }

        if (immh & 8) != 0 {
            let val = cpu.v[rn] as u64;
            let d = cpu.v[rd] as u64;
            let res = match (u, opcode) {
                (false, 0b00000) => ((val as i64) >> shift_right) as u64, // SSHR D
                (true, 0b00000) => val >> shift_right,                    // USHR D
                (false, 0b00010) => d.wrapping_add(((val as i64) >> shift_right) as u64), // SSRA D
                (true, 0b00010) => d.wrapping_add(val >> shift_right),    // USRA D
                (false, 0b00100) => rshr_signed(val, shift_right, 64),    // SRSHR D
                (true, 0b00100) => rshr_unsigned(val, shift_right, 64),   // URSHR D
                (false, 0b00110) => d.wrapping_add(rshr_signed(val, shift_right, 64)), // SRSRA D
                (true, 0b00110) => d.wrapping_add(rshr_unsigned(val, shift_right, 64)), // URSRA D
                (false, 0b01010) => val << shift_left,                    // SHL D
                (true, 0b01010) => {
                    // SLI D
                    let mask = u64::MAX << shift_left;
                    (d & !mask) | (val << shift_left)
                }
                (true, 0b01000) => {
                    // SRI D
                    let mask = u64::MAX >> shift_right;
                    (d & !mask) | (val >> shift_right)
                }
                _ => {
                    undefined_insn(cpu, insn);
                    return;
                }
            };
            cpu.v[rd] = res as u128;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
    }

    undefined_insn(cpu, insn);
}

fn exec_advsimd_three_same(cpu: &mut Cpu, insn: u32) {
    let q = ((insn >> 30) & 1) != 0;
    let u = ((insn >> 29) & 1) != 0;
    let size = (insn >> 22) & 3;
    let rm = ((insn >> 16) & 0x1F) as usize;
    let opcode = (insn >> 11) & 0x1F;
    let rn = ((insn >> 5) & 0x1F) as usize;
    let rd = (insn & 0x1F) as usize;
    let mask = if q { u128::MAX } else { u64::MAX as u128 };
    let vn = cpu.v[rn] & mask;
    let vm = cpu.v[rm] & mask;

    // Bitwise logic (opcode == 0b00011): AND/BIC/ORR/ORN/EOR/BSL/BIT/BIF
    if opcode == 0b00011 {
        let vd = cpu.v[rd] & mask;
        let res = match (u, size) {
            (false, 0) => vn & vm,                     // AND
            (false, 1) => vn & !vm,                    // BIC
            (false, 2) => vn | vm,                     // ORR (also MOV Vd, Vn!)
            (false, 3) => vn | !vm,                    // ORN
            (true, 0) => vn ^ vm,                      // EOR
            (true, 1) => (vn & vd) | (vm & !vd),       // BSL
            (true, 2) => (vn & vm) | (vd & !vm),       // BIT
            (true, 3) => (vn & !vm) | (vd & vm),       // BIF
            _ => unreachable!(),
        };
        cpu.v[rd] = res & mask;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    let esize = 8u32 << size;
    let lanes = if q { 128 / esize } else { 64 / esize };
    let lane_mask = if esize == 64 { u64::MAX } else { (1u64 << esize) - 1 };

    // Vector FP ops (FADD, FSUB, FMUL, FMULX, FDIV, FMLA, FMLS, FMAX, FMIN, FMAXNM, FMINNM,
    // FADDP, FMAXP, FMINP, FMAXNMP, FMINNMP, FCMEQ, FCMGT, FCMGE, FACGE, FACGT, FABD, FRECPS, FRSQRTS)
    if matches!(opcode, 0b11000..=0b11111) {
        let sz_bit = (size & 1) != 0; // 0 = f32, 1 = f64
        let is_sub_variant = (size & 2) != 0;
        if sz_bit && !q {
            undefined_insn(cpu, insn);
            return;
        }
        let is_pairwise = u
            && ((opcode == 0b11010 && !is_sub_variant)
                || opcode == 0b11110
                || opcode == 0b11000);
        let mut out = 0u128;
        if is_pairwise {
            if !sz_bit {
                let n = if q { 4usize } else { 2usize };
                let half = n / 2;
                for i in 0..n {
                    let (src, idx) = if i < half { (vn, i * 2) } else { (vm, (i - half) * 2) };
                    let a = f32::from_bits(get_lane(src, 32, idx as u32) as u32);
                    let b = f32::from_bits(get_lane(src, 32, (idx + 1) as u32) as u32);
                    let r = match (is_sub_variant, opcode) {
                        (false, 0b11010) => a + b,
                        (false, 0b11110) => fp_max_f32(a, b),
                        (true, 0b11110) => fp_min_f32(a, b),
                        (false, 0b11000) => fp_maxnm_f32(a, b),
                        (true, 0b11000) => fp_minnm_f32(a, b),
                        _ => unreachable!(),
                    };
                    out = set_lane(out, 32, i as u32, r.to_bits() as u64);
                }
            } else {
                for i in 0..2usize {
                    let src = if i == 0 { vn } else { vm };
                    let a = f64::from_bits(get_lane(src, 64, 0));
                    let b = f64::from_bits(get_lane(src, 64, 1));
                    let r = match (is_sub_variant, opcode) {
                        (false, 0b11010) => a + b,
                        (false, 0b11110) => fp_max_f64(a, b),
                        (true, 0b11110) => fp_min_f64(a, b),
                        (false, 0b11000) => fp_maxnm_f64(a, b),
                        (true, 0b11000) => fp_minnm_f64(a, b),
                        _ => unreachable!(),
                    };
                    out = set_lane(out, 64, i as u32, r.to_bits());
                }
            }
            cpu.v[rd] = out & mask;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        if !sz_bit {
            let n = if q { 4 } else { 2 };
            for i in 0..n {
                let a = f32::from_bits(get_lane(vn, 32, i) as u32);
                let b = f32::from_bits(get_lane(vm, 32, i) as u32);
                let d = f32::from_bits(get_lane(cpu.v[rd], 32, i) as u32);
                let bits = match (u, is_sub_variant, opcode) {
                    (false, false, 0b11000) => fp_maxnm_f32(a, b).to_bits(), // FMAXNM
                    (false, true, 0b11000) => fp_minnm_f32(a, b).to_bits(),  // FMINNM
                    (false, false, 0b11010) => (a + b).to_bits(),            // FADD
                    (false, true, 0b11010) => (a - b).to_bits(),             // FSUB
                    (true, true, 0b11010) => (a - b).abs().to_bits(),        // FABD
                    (true, false, 0b11011) => (a * b).to_bits(),             // FMUL
                    (false, false, 0b11011) => {
                        let r = if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                            if a.is_sign_negative() ^ b.is_sign_negative() { -2.0 } else { 2.0 }
                        } else {
                            a * b
                        };
                        r.to_bits()
                    }
                    (true, false, 0b11111) => (a / b).to_bits(),             // FDIV
                    (false, false, 0b11111) => {
                        let r = if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                            2.0f32
                        } else {
                            2.0f32 - a * b
                        };
                        r.to_bits()
                    } // FRECPS
                    (false, true, 0b11111) => {
                        let r = if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                            1.5f32
                        } else {
                            (3.0f32 - a * b) * 0.5
                        };
                        r.to_bits()
                    } // FRSQRTS
                    (false, false, 0b11001) => a.mul_add(b, d).to_bits(),    // FMLA
                    (false, true, 0b11001) => (-a).mul_add(b, d).to_bits(),  // FMLS
                    (false, false, 0b11110) => fp_max_f32(a, b).to_bits(),   // FMAX
                    (false, true, 0b11110) => fp_min_f32(a, b).to_bits(),    // FMIN
                    (false, false, 0b11100) => if a == b { u32::MAX } else { 0 }, // FCMEQ
                    (true, false, 0b11100) => if a >= b { u32::MAX } else { 0 },  // FCMGE
                    (true, true, 0b11100) => if a > b { u32::MAX } else { 0 },    // FCMGT
                    (true, false, 0b11101) => if a.abs() >= b.abs() { u32::MAX } else { 0 }, // FACGE
                    (true, true, 0b11101) => if a.abs() > b.abs() { u32::MAX } else { 0 },   // FACGT
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                };
                out = set_lane(out, 32, i, bits as u64);
            }
        } else {
            for i in 0..2 {
                let a = f64::from_bits(get_lane(vn, 64, i));
                let b = f64::from_bits(get_lane(vm, 64, i));
                let d = f64::from_bits(get_lane(cpu.v[rd], 64, i));
                let bits = match (u, is_sub_variant, opcode) {
                    (false, false, 0b11000) => fp_maxnm_f64(a, b).to_bits(),
                    (false, true, 0b11000) => fp_minnm_f64(a, b).to_bits(),
                    (false, false, 0b11010) => (a + b).to_bits(),
                    (false, true, 0b11010) => (a - b).to_bits(),
                    (true, true, 0b11010) => (a - b).abs().to_bits(),
                    (true, false, 0b11011) => (a * b).to_bits(),
                    (false, false, 0b11011) => {
                        let r = if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                            if a.is_sign_negative() ^ b.is_sign_negative() { -2.0 } else { 2.0 }
                        } else {
                            a * b
                        };
                        r.to_bits()
                    }
                    (true, false, 0b11111) => (a / b).to_bits(),
                    (false, false, 0b11111) => {
                        let r = if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                            2.0f64
                        } else {
                            2.0f64 - a * b
                        };
                        r.to_bits()
                    }
                    (false, true, 0b11111) => {
                        let r = if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                            1.5f64
                        } else {
                            (3.0f64 - a * b) * 0.5
                        };
                        r.to_bits()
                    }
                    (false, false, 0b11001) => a.mul_add(b, d).to_bits(),
                    (false, true, 0b11001) => (-a).mul_add(b, d).to_bits(),
                    (false, false, 0b11110) => fp_max_f64(a, b).to_bits(),
                    (false, true, 0b11110) => fp_min_f64(a, b).to_bits(),
                    (false, false, 0b11100) => if a == b { u64::MAX } else { 0 },
                    (true, false, 0b11100) => if a >= b { u64::MAX } else { 0 },
                    (true, true, 0b11100) => if a > b { u64::MAX } else { 0 },
                    (true, false, 0b11101) => if a.abs() >= b.abs() { u64::MAX } else { 0 },
                    (true, true, 0b11101) => if a.abs() > b.abs() { u64::MAX } else { 0 },
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                };
                out = set_lane(out, 64, i, bits);
            }
        }
        cpu.v[rd] = out & mask;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    let mut out = 0u128;
    let mut sat_any = false;
    for i in 0..lanes {
        let a = get_lane(vn, esize, i);
        let b = get_lane(vm, esize, i);
        let d = get_lane(cpu.v[rd], esize, i);
        let r = match (u, opcode) {
            (false, 0b00000) if size < 3 => {
                // SHADD
                ((sign_ext_lane(a, esize) as i128 + sign_ext_lane(b, esize) as i128) >> 1) as i64 as u64
            }
            (true, 0b00000) if size < 3 => {
                // UHADD
                (((a as u128) + (b as u128)) >> 1) as u64
            }
            (false, 0b00001) => {
                // SQADD
                let (v, s) = sat_signed(
                    sign_ext_lane(a, esize) as i128 + sign_ext_lane(b, esize) as i128,
                    esize,
                );
                sat_any |= s;
                v
            }
            (true, 0b00001) => {
                // UQADD
                let (v, s) = sat_unsigned(a as i128 + b as i128, esize);
                sat_any |= s;
                v
            }
            (false, 0b00010) if size < 3 => {
                // SRHADD
                ((sign_ext_lane(a, esize) as i128 + sign_ext_lane(b, esize) as i128 + 1) >> 1) as i64 as u64
            }
            (true, 0b00010) if size < 3 => {
                // URHADD
                (((a as u128) + (b as u128) + 1) >> 1) as u64
            }
            (false, 0b00100) if size < 3 => {
                // SHSUB
                ((sign_ext_lane(a, esize) as i128 - sign_ext_lane(b, esize) as i128) >> 1) as i64 as u64
            }
            (true, 0b00100) if size < 3 => {
                // UHSUB
                (((a as i128) - (b as i128)) >> 1) as i64 as u64
            }
            (false, 0b00101) => {
                // SQSUB
                let (v, s) = sat_signed(
                    sign_ext_lane(a, esize) as i128 - sign_ext_lane(b, esize) as i128,
                    esize,
                );
                sat_any |= s;
                v
            }
            (true, 0b00101) => {
                // UQSUB
                let (v, s) = sat_unsigned(a as i128 - b as i128, esize);
                sat_any |= s;
                v
            }
            (false, 0b10000) => a.wrapping_add(b), // ADD
            (true, 0b10000) => a.wrapping_sub(b),  // SUB
            (true, 0b10001) => if a == b { lane_mask } else { 0 }, // CMEQ
            (false, 0b10001) => if (a & b) != 0 { lane_mask } else { 0 }, // CMTST
            (false, 0b00110) => if sign_ext_lane(a, esize) > sign_ext_lane(b, esize) { lane_mask } else { 0 },  // CMGT
            (false, 0b00111) => if sign_ext_lane(a, esize) >= sign_ext_lane(b, esize) { lane_mask } else { 0 }, // CMGE
            (true, 0b00110) => if a > b { lane_mask } else { 0 },  // CMHI
            (true, 0b00111) => if a >= b { lane_mask } else { 0 }, // CMHS
            (false, 0b01100) => sign_ext_lane(a, esize).max(sign_ext_lane(b, esize)) as u64, // SMAX
            (false, 0b01101) => sign_ext_lane(a, esize).min(sign_ext_lane(b, esize)) as u64, // SMIN
            (true, 0b01100) => a.max(b), // UMAX
            (true, 0b01101) => a.min(b), // UMIN
            (false, 0b01110) if size < 3 => {
                // SABD
                (sign_ext_lane(a, esize) as i128 - sign_ext_lane(b, esize) as i128).unsigned_abs() as u64
            }
            (true, 0b01110) if size < 3 => {
                // UABD
                a.abs_diff(b)
            }
            (false, 0b01111) if size < 3 => {
                // SABA
                let diff = (sign_ext_lane(a, esize) as i128 - sign_ext_lane(b, esize) as i128).unsigned_abs() as u64;
                d.wrapping_add(diff)
            }
            (true, 0b01111) if size < 3 => {
                // UABA
                d.wrapping_add(a.abs_diff(b))
            }
            (false, 0b10011) => a.wrapping_mul(b), // MUL
            (true, 0b10011) if size == 0 => {
                // PMUL (8-bit polynomial multiply, low 8 bits)
                (poly_mul_u8(a as u8, b as u8) & 0xFF) as u64
            }
            (false, 0b10010) => d.wrapping_add(a.wrapping_mul(b)), // MLA
            (true, 0b10010) => d.wrapping_sub(a.wrapping_mul(b)),  // MLS
            (_, 0b10110) if size == 1 || size == 2 => {
                // SQDMULH (u=0) / SQRDMULH (u=1)
                let (v, s) = sqdmulh_lane(a, b, esize, u);
                sat_any |= s;
                v
            }
            (false, 0b01000) => var_shift_lane(a, b as u8 as i8, esize, false, false, false).0, // SSHL
            (true, 0b01000) => var_shift_lane(a, b as u8 as i8, esize, true, false, false).0,   // USHL
            (false, 0b01001) => {
                // SQSHL
                let (v, s) = var_shift_lane(a, b as u8 as i8, esize, false, false, true);
                sat_any |= s;
                v
            }
            (true, 0b01001) => {
                // UQSHL
                let (v, s) = var_shift_lane(a, b as u8 as i8, esize, true, false, true);
                sat_any |= s;
                v
            }
            (false, 0b01010) => var_shift_lane(a, b as u8 as i8, esize, false, true, false).0,  // SRSHL
            (true, 0b01010) => var_shift_lane(a, b as u8 as i8, esize, true, true, false).0,    // URSHL
            (false, 0b01011) => {
                // SQRSHL
                let (v, s) = var_shift_lane(a, b as u8 as i8, esize, false, true, true);
                sat_any |= s;
                v
            }
            (true, 0b01011) => {
                // UQRSHL
                let (v, s) = var_shift_lane(a, b as u8 as i8, esize, true, true, true);
                sat_any |= s;
                v
            }
            (false, 0b10111) => {
                // ADDP (pairwise add)
                let half = lanes / 2;
                if i < half {
                    get_lane(vn, esize, i * 2).wrapping_add(get_lane(vn, esize, i * 2 + 1))
                } else {
                    let j = i - half;
                    get_lane(vm, esize, j * 2).wrapping_add(get_lane(vm, esize, j * 2 + 1))
                }
            }
            (false, 0b10100) if size < 3 => {
                // SMAXP
                let half = lanes / 2;
                let (x, y) = if i < half {
                    (get_lane(vn, esize, i * 2), get_lane(vn, esize, i * 2 + 1))
                } else {
                    let j = i - half;
                    (get_lane(vm, esize, j * 2), get_lane(vm, esize, j * 2 + 1))
                };
                sign_ext_lane(x, esize).max(sign_ext_lane(y, esize)) as u64
            }
            (false, 0b10101) if size < 3 => {
                // SMINP
                let half = lanes / 2;
                let (x, y) = if i < half {
                    (get_lane(vn, esize, i * 2), get_lane(vn, esize, i * 2 + 1))
                } else {
                    let j = i - half;
                    (get_lane(vm, esize, j * 2), get_lane(vm, esize, j * 2 + 1))
                };
                sign_ext_lane(x, esize).min(sign_ext_lane(y, esize)) as u64
            }
            (true, 0b10100) => {
                // UMAXP
                let half = lanes / 2;
                if i < half {
                    get_lane(vn, esize, i * 2).max(get_lane(vn, esize, i * 2 + 1))
                } else {
                    let j = i - half;
                    get_lane(vm, esize, j * 2).max(get_lane(vm, esize, j * 2 + 1))
                }
            }
            (true, 0b10101) => {
                // UMINP
                let half = lanes / 2;
                if i < half {
                    get_lane(vn, esize, i * 2).min(get_lane(vn, esize, i * 2 + 1))
                } else {
                    let j = i - half;
                    get_lane(vm, esize, j * 2).min(get_lane(vm, esize, j * 2 + 1))
                }
            }
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        out = set_lane(out, esize, i, r);
    }

    if sat_any {
        cpu.fpsr |= 1 << 27;
    }
    cpu.v[rd] = out & mask;
    cpu.pc = cpu.pc.wrapping_add(4);
}

fn exec_advsimd_three_diff(cpu: &mut Cpu, insn: u32) {
    let q = ((insn >> 30) & 1) != 0;
    let u = ((insn >> 29) & 1) != 0;
    let size = (insn >> 22) & 3;
    let rm = ((insn >> 16) & 0x1F) as usize;
    let opcode = (insn >> 12) & 0xF;
    let rn = ((insn >> 5) & 0x1F) as usize;
    let rd = (insn & 0x1F) as usize;

    // PMULL / PMULL2 (U=0, opcode=0b1110): size=00 (8B->8H) or size=11 (1D->1Q)
    if !u && opcode == 0b1110 {
        if size == 3 {
            let a = if q { (cpu.v[rn] >> 64) as u64 } else { cpu.v[rn] as u64 };
            let b = if q { (cpu.v[rm] >> 64) as u64 } else { cpu.v[rm] as u64 };
            cpu.v[rd] = poly_mul_u64(a, b);
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        if size == 0 {
            let base = if q { 8 } else { 0 };
            let vn = cpu.v[rn];
            let vm = cpu.v[rm];
            let mut out = 0u128;
            for i in 0..8 {
                let a = get_lane(vn, 8, base + i) as u8;
                let b = get_lane(vm, 8, base + i) as u8;
                out = set_lane(out, 16, i, poly_mul_u8(a, b) as u64);
            }
            cpu.v[rd] = out;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        undefined_insn(cpu, insn);
        return;
    }

    if size >= 3 {
        undefined_insn(cpu, insn);
        return;
    }

    // Narrowing high-half ops: ADDHN/RADDHN (opcode=0b0100), SUBHN/RSUBHN (opcode=0b0110)
    if opcode == 0b0100 || opcode == 0b0110 {
        let dst_esize = 8u32 << size;
        let src_esize = dst_esize * 2;
        let count = 128 / src_esize;
        let round = if u { 1u128 << (dst_esize - 1) } else { 0u128 };
        let mut res = if q { cpu.v[rd] & (u64::MAX as u128) } else { 0u128 };
        let base = if q { count } else { 0 };
        let vn = cpu.v[rn];
        let vm = cpu.v[rm];
        for i in 0..count {
            let a = get_lane(vn, src_esize, i) as u128;
            let b = get_lane(vm, src_esize, i) as u128;
            let sum = if opcode == 0b0100 {
                a.wrapping_add(b).wrapping_add(round)
            } else {
                a.wrapping_sub(b).wrapping_add(round)
            };
            res = set_lane(res, dst_esize, base + i, (sum >> dst_esize) as u64);
        }
        cpu.v[rd] = res;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    let esize = 8u32 << size;
    let dst_esize = esize * 2;
    let count = 64 / esize;
    let base = if q { count } else { 0 };
    let vn = cpu.v[rn];
    let vm = cpu.v[rm];
    let vd = cpu.v[rd];
    let mut out = 0u128;
    let mut sat_any = false;

    let ext = |v: u64, bits: u32| -> i128 {
        if u {
            v as i128
        } else {
            sign_ext_lane(v, bits) as i128
        }
    };

    for i in 0..count {
        let a_narrow = ext(get_lane(vn, esize, base + i), esize);
        let b_narrow = ext(get_lane(vm, esize, base + i), esize);
        let a_wide = ext(get_lane(vn, dst_esize, i), dst_esize);
        let d_wide = get_lane(vd, dst_esize, i);
        let r: u64 = match opcode {
            0b0000 => a_narrow.wrapping_add(b_narrow) as u64, // SADDL / UADDL
            0b0001 => a_wide.wrapping_add(b_narrow) as u64,   // SADDW / UADDW
            0b0010 => a_narrow.wrapping_sub(b_narrow) as u64, // SSUBL / USUBL
            0b0011 => a_wide.wrapping_sub(b_narrow) as u64,   // SSUBW / USUBW
            0b0101 => d_wide.wrapping_add(a_narrow.wrapping_sub(b_narrow).unsigned_abs() as u64), // SABAL / UABAL
            0b0111 => a_narrow.wrapping_sub(b_narrow).unsigned_abs() as u64, // SABDL / UABDL
            0b1000 => d_wide.wrapping_add(a_narrow.wrapping_mul(b_narrow) as u64), // SMLAL / UMLAL
            0b1001 if !u && size >= 1 => {
                // SQDMLAL: saturate 2*a*b to dst_esize before accumulating
                let (prod_u, s1) = sat_signed(2i128 * a_narrow * b_narrow, dst_esize);
                let prod = sign_ext_lane(prod_u, dst_esize) as i128;
                let acc = sign_ext_lane(d_wide, dst_esize) as i128;
                let (v, s2) = sat_signed(acc + prod, dst_esize);
                sat_any |= s1 | s2;
                v
            }
            0b1010 => d_wide.wrapping_sub(a_narrow.wrapping_mul(b_narrow) as u64), // SMLSL / UMLSL
            0b1011 if !u && size >= 1 => {
                // SQDMLSL: saturate 2*a*b to dst_esize before subtracting
                let (prod_u, s1) = sat_signed(2i128 * a_narrow * b_narrow, dst_esize);
                let prod = sign_ext_lane(prod_u, dst_esize) as i128;
                let acc = sign_ext_lane(d_wide, dst_esize) as i128;
                let (v, s2) = sat_signed(acc - prod, dst_esize);
                sat_any |= s1 | s2;
                v
            }
            0b1100 => a_narrow.wrapping_mul(b_narrow) as u64, // SMULL / UMULL
            0b1101 if !u && size >= 1 => {
                // SQDMULL
                let (v, s) = sat_signed(2i128 * a_narrow * b_narrow, dst_esize);
                sat_any |= s;
                v
            }
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        out = set_lane(out, dst_esize, i, r);
    }

    if sat_any {
        cpu.fpsr |= 1 << 27;
    }
    cpu.v[rd] = out;
    cpu.pc = cpu.pc.wrapping_add(4);
}

fn exec_advsimd_two_reg_misc(cpu: &mut Cpu, insn: u32) {
    let q = ((insn >> 30) & 1) != 0;
    let u = ((insn >> 29) & 1) != 0;
    let size = (insn >> 22) & 3;
    let opcode = (insn >> 12) & 0x1F;
    let rn = ((insn >> 5) & 0x1F) as usize;
    let rd = (insn & 0x1F) as usize;
    let mask = if q { u128::MAX } else { u64::MAX as u128 };
    let vn = cpu.v[rn] & mask;

    // Bitwise / bytewise ops independent of lane arithmetic
    match (u, size, opcode) {
        (true, 0, 0b00101) => {
            // NOT (MVN)
            cpu.v[rd] = (!vn) & mask;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        (true, 1, 0b00101) => {
            // RBIT (bytewise bit reverse)
            let bytes = vn.to_le_bytes();
            let mut out = [0u8; 16];
            for i in 0..(if q { 16 } else { 8 }) {
                out[i] = bytes[i].reverse_bits();
            }
            cpu.v[rd] = u128::from_le_bytes(out) & mask;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        (false, 0, 0b00101) => {
            // CNT (popcount per byte)
            let bytes = vn.to_le_bytes();
            let mut out = [0u8; 16];
            for i in 0..(if q { 16 } else { 8 }) {
                out[i] = bytes[i].count_ones() as u8;
            }
            cpu.v[rd] = u128::from_le_bytes(out) & mask;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        (false, _, 0b00000) => {
            // REV64
            let esize = 8u32 << size;
            let per64 = 64 / esize;
            let chunks = if q { 2 } else { 1 };
            let mut out = 0u128;
            for c in 0..chunks {
                for i in 0..per64 {
                    let v = get_lane(vn, esize, c * per64 + i);
                    out = set_lane(out, esize, c * per64 + (per64 - 1 - i), v);
                }
            }
            cpu.v[rd] = out & mask;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        (true, _, 0b00000) => {
            // REV32
            let esize = 8u32 << size;
            let per32 = 32 / esize;
            let chunks = if q { 4 } else { 2 };
            let mut out = 0u128;
            for c in 0..chunks {
                for i in 0..per32 {
                    let v = get_lane(vn, esize, c * per32 + i);
                    out = set_lane(out, esize, c * per32 + (per32 - 1 - i), v);
                }
            }
            cpu.v[rd] = out & mask;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        (false, 0, 0b00001) => {
            // REV16
            let chunks = if q { 8 } else { 4 };
            let mut out = 0u128;
            for c in 0..chunks {
                let b0 = get_lane(vn, 8, c * 2);
                let b1 = get_lane(vn, 8, c * 2 + 1);
                out = set_lane(out, 8, c * 2, b1);
                out = set_lane(out, 8, c * 2 + 1, b0);
            }
            cpu.v[rd] = out & mask;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        // SADDLP / UADDLP (opcode=0b00010) and SADALP / UADALP (opcode=0b00110)
        (_, _, 0b00010 | 0b00110) if size < 3 => {
            let esize = 8u32 << size;
            let dst_esize = esize * 2;
            let pairs = if q { 128 / dst_esize } else { 64 / dst_esize };
            let accumulate = opcode == 0b00110;
            let vd = cpu.v[rd] & mask;
            let mut out = 0u128;
            for i in 0..pairs {
                let a = get_lane(vn, esize, i * 2);
                let b = get_lane(vn, esize, i * 2 + 1);
                let mut sum = if u {
                    a.wrapping_add(b)
                } else {
                    sign_ext_lane(a, esize).wrapping_add(sign_ext_lane(b, esize)) as u64
                };
                if accumulate {
                    sum = sum.wrapping_add(get_lane(vd, dst_esize, i));
                }
                out = set_lane(out, dst_esize, i, sum);
            }
            cpu.v[rd] = out & mask;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        // XTN / XTN2 (U=0, opcode=0b10010), SQXTUN / SQXTUN2 (U=1, opcode=0b10010),
        // SQXTN / SQXTN2 (U=0, opcode=0b10100), UQXTN / UQXTN2 (U=1, opcode=0b10100)
        (_, _, 0b10010 | 0b10100) if size < 3 => {
            let dst_esize = 8u32 << size;
            let src_esize = dst_esize * 2;
            let count = 128 / src_esize;
            let mut res = if q { cpu.v[rd] & (u64::MAX as u128) } else { 0u128 };
            let base = if q { count } else { 0 };
            let mut sat_any = false;
            for i in 0..count {
                let raw = get_lane(cpu.v[rn], src_esize, i);
                let v = match (u, opcode) {
                    (false, 0b10010) => raw, // XTN
                    (true, 0b10010) => {
                        // SQXTUN
                        let (sv, s) = sat_unsigned(sign_ext_lane(raw, src_esize) as i128, dst_esize);
                        sat_any |= s;
                        sv
                    }
                    (false, 0b10100) => {
                        // SQXTN
                        let (sv, s) = sat_signed(sign_ext_lane(raw, src_esize) as i128, dst_esize);
                        sat_any |= s;
                        sv
                    }
                    (true, 0b10100) => {
                        // UQXTN
                        let (sv, s) = sat_unsigned(raw as i128, dst_esize);
                        sat_any |= s;
                        sv
                    }
                    _ => unreachable!(),
                };
                res = set_lane(res, dst_esize, base + i, v);
            }
            if sat_any {
                cpu.fpsr |= 1 << 27;
            }
            cpu.v[rd] = res;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        // SHLL / SHLL2 (U=1, opcode=0b10011): widen and shift left by esize
        (true, _, 0b10011) if size < 3 => {
            let src_esize = 8u32 << size;
            let dst_esize = src_esize * 2;
            let count = 64 / src_esize;
            let base = if q { count } else { 0 };
            let mut res = 0u128;
            for i in 0..count {
                let v = get_lane(cpu.v[rn], src_esize, base + i) << src_esize;
                res = set_lane(res, dst_esize, i, v);
            }
            cpu.v[rd] = res;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        // FCVTL / FCVTL2 (f16 -> f32): u=0, size=0, opcode=0b10111
        (false, 0, 0b10111) => {
            let src = cpu.v[rn];
            let base = if q { 4u32 } else { 0u32 };
            let mut out = 0u128;
            for i in 0..4u32 {
                let h = get_lane(src, 16, base + i) as u16;
                out = set_lane(out, 32, i, f16_to_f32(h).to_bits() as u64);
            }
            cpu.v[rd] = out;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        // FCVTL / FCVTL2 (f32 -> f64): u=0, size=1, opcode=0b10111
        (false, 1, 0b10111) => {
            let src = cpu.v[rn];
            let base = if q { 2u32 } else { 0u32 };
            let f0 = f32::from_bits(get_lane(src, 32, base) as u32) as f64;
            let f1 = f32::from_bits(get_lane(src, 32, base + 1) as u32) as f64;
            cpu.v[rd] = (f0.to_bits() as u128) | ((f1.to_bits() as u128) << 64);
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        // FCVTN / FCVTN2 (f32 -> f16): u=0, size=0, opcode=0b10110
        (false, 0, 0b10110) => {
            let src = cpu.v[rn];
            let mut packed = 0u128;
            for i in 0..4u32 {
                let f = f32::from_bits(get_lane(src, 32, i) as u32);
                packed |= (f32_to_f16(f) as u128) << (i * 16);
            }
            cpu.v[rd] = if q {
                (cpu.v[rd] & (u64::MAX as u128)) | (packed << 64)
            } else {
                packed
            };
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        // FCVTN / FCVTN2 (f64 -> f32) and FCVTXN / FCVTXN2 (u=1, round to odd): size=1, opcode=0b10110
        (_, 1, 0b10110) => {
            let src = cpu.v[rn];
            let d0 = f64::from_bits(src as u64);
            let d1 = f64::from_bits((src >> 64) as u64);
            let (f0, f1) = if u {
                (f64_to_f32_round_odd(d0), f64_to_f32_round_odd(d1))
            } else {
                (d0 as f32, d1 as f32)
            };
            let packed = (f0.to_bits() as u128) | ((f1.to_bits() as u128) << 32);
            cpu.v[rd] = if q {
                (cpu.v[rd] & (u64::MAX as u128)) | (packed << 64)
            } else {
                packed
            };
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        // FRINT32Z / FRINT32X / FRINT64Z / FRINT64X (vector): 0 Q U 01110 0 sz 10000 1111 limit 10 Rn Rd
        (_, 0 | 1, 0b11110 | 0b11111) => {
            let is_f64 = (size & 1) != 0;
            if is_f64 && !q {
                undefined_insn(cpu, insn);
                return;
            }
            let limit = if opcode == 0b11111 { 63 } else { 31 };
            let rmode = if u { (cpu.fpcr >> 22) & 3 } else { 3 };
            let flush = (cpu.fpcr & (1 << 24)) != 0;
            let mut flags = 0u32;
            let esize = if is_f64 { 64u32 } else { 32u32 };
            let lanes = if q { 128 / esize } else { 64 / esize };
            let mut out = 0u128;
            for i in 0..lanes {
                let bits = get_lane(vn, esize, i);
                let r = if is_f64 {
                    round_ieee_int(bits, 52, 11, limit, rmode, flush, &mut flags)
                } else {
                    round_ieee_int(bits, 23, 8, limit, rmode, flush, &mut flags)
                };
                out = set_lane(out, esize, i, r);
            }
            cpu.fpsr |= flags;
            cpu.v[rd] = out & mask;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        // Vector FP 2-reg misc: FABS, FNEG, FSQRT, FRINT*, SCVTF, UCVTF, FCVT{N,M,P,Z,A}{S,U}, FCM* #0, FRECPE, FRSQRTE
        (_, _, 0b01100..=0b01111 | 0b11000..=0b11101 | 0b11111)
            if (size & 2) != 0 || matches!(opcode, 0b11000..=0b11101) =>
        {
            let is_f64 = (size & 1) != 0;
            if is_f64 && !q {
                undefined_insn(cpu, insn);
                return;
            }
            let esize = if is_f64 { 64u32 } else { 32u32 };
            let lanes = if q { 128 / esize } else { 64 / esize };
            let mut out = 0u128;
            for i in 0..lanes {
                let bits = get_lane(vn, esize, i);
                let r: u64 = if !is_f64 {
                    let b32 = bits as u32;
                    let f = f32::from_bits(b32);
                    match (u, (size & 2) != 0, opcode) {
                        (false, true, 0b01111) => (b32 & 0x7FFF_FFFF) as u64,
                        (true, true, 0b01111) => (b32 ^ 0x8000_0000) as u64,
                        (true, true, 0b11111) => f.sqrt().to_bits() as u64,
                        (false, false, 0b11000) => f.round_ties_even().to_bits() as u64, // FRINTN
                        (false, false, 0b11001) => f.floor().to_bits() as u64,           // FRINTM
                        (false, true, 0b11000) => f.ceil().to_bits() as u64,             // FRINTP
                        (false, true, 0b11001) => f.trunc().to_bits() as u64,            // FRINTZ
                        (true, false, 0b11000) => f.round().to_bits() as u64,            // FRINTA
                        (true, false, 0b11001) | (true, true, 0b11001) => {
                            f.round_ties_even().to_bits() as u64                         // FRINTX / FRINTI
                        }
                        (false, false, 0b11101) => ((b32 as i32) as f32).to_bits() as u64,
                        (true, false, 0b11101) => (b32 as f32).to_bits() as u64,
                        (false, true, 0b11101) => (1.0f32 / f).to_bits() as u64,         // FRECPE
                        (true, true, 0b11101) => (1.0f32 / f.sqrt()).to_bits() as u64,   // FRSQRTE
                        (unsigned, false, 0b11010) => float_to_int((f as f64).round_ties_even(), false, unsigned),
                        (unsigned, true, 0b11010) => float_to_int((f as f64).ceil(), false, unsigned),
                        (unsigned, false, 0b11011) => float_to_int((f as f64).floor(), false, unsigned),
                        (unsigned, true, 0b11011) => float_to_int((f as f64).trunc(), false, unsigned),
                        (unsigned, false, 0b11100) => float_to_int((f as f64).round(), false, unsigned),
                        (false, true, 0b01100) => if f > 0.0 { u32::MAX as u64 } else { 0 },
                        (false, true, 0b01101) => if f == 0.0 { u32::MAX as u64 } else { 0 },
                        (false, true, 0b01110) => if f < 0.0 { u32::MAX as u64 } else { 0 },
                        (true, true, 0b01100) => if f >= 0.0 { u32::MAX as u64 } else { 0 },
                        (true, true, 0b01101) => if f <= 0.0 { u32::MAX as u64 } else { 0 },
                        _ => {
                            undefined_insn(cpu, insn);
                            return;
                        }
                    }
                } else {
                    let f = f64::from_bits(bits);
                    match (u, (size & 2) != 0, opcode) {
                        (false, true, 0b01111) => bits & 0x7FFF_FFFF_FFFF_FFFF,
                        (true, true, 0b01111) => bits ^ 0x8000_0000_0000_0000,
                        (true, true, 0b11111) => f.sqrt().to_bits(),
                        (false, false, 0b11000) => f.round_ties_even().to_bits(),
                        (false, false, 0b11001) => f.floor().to_bits(),
                        (false, true, 0b11000) => f.ceil().to_bits(),
                        (false, true, 0b11001) => f.trunc().to_bits(),
                        (true, false, 0b11000) => f.round().to_bits(),
                        (true, false, 0b11001) | (true, true, 0b11001) => {
                            f.round_ties_even().to_bits()
                        }
                        (false, false, 0b11101) => ((bits as i64) as f64).to_bits(),
                        (true, false, 0b11101) => (bits as f64).to_bits(),
                        (false, true, 0b11101) => (1.0f64 / f).to_bits(),
                        (true, true, 0b11101) => (1.0f64 / f.sqrt()).to_bits(),
                        (unsigned, false, 0b11010) => float_to_int(f.round_ties_even(), true, unsigned),
                        (unsigned, true, 0b11010) => float_to_int(f.ceil(), true, unsigned),
                        (unsigned, false, 0b11011) => float_to_int(f.floor(), true, unsigned),
                        (unsigned, true, 0b11011) => float_to_int(f.trunc(), true, unsigned),
                        (unsigned, false, 0b11100) => float_to_int(f.round(), true, unsigned),
                        (false, true, 0b01100) => if f > 0.0 { u64::MAX } else { 0 },
                        (false, true, 0b01101) => if f == 0.0 { u64::MAX } else { 0 },
                        (false, true, 0b01110) => if f < 0.0 { u64::MAX } else { 0 },
                        (true, true, 0b01100) => if f >= 0.0 { u64::MAX } else { 0 },
                        (true, true, 0b01101) => if f <= 0.0 { u64::MAX } else { 0 },
                        _ => {
                            undefined_insn(cpu, insn);
                            return;
                        }
                    }
                };
                out = set_lane(out, esize, i, r);
            }
            cpu.v[rd] = out & mask;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        _ => {}
    }

    let esize = 8u32 << size;
    let lanes = if q { 128 / esize } else { 64 / esize };
    let lane_mask = if esize == 64 { u64::MAX } else { (1u64 << esize) - 1 };
    let mut out = 0u128;
    let mut sat_any = false;
    let vd = cpu.v[rd] & mask;

    for i in 0..lanes {
        let a = get_lane(vn, esize, i);
        let sa = sign_ext_lane(a, esize);
        let d = get_lane(vd, esize, i);
        let r = match (u, opcode) {
            (false, 0b00011) => {
                // SUQADD: Vd = sat_signed(signed(Vd) + unsigned(Vn))
                let (v, s) = sat_signed(sign_ext_lane(d, esize) as i128 + a as i128, esize);
                sat_any |= s;
                v
            }
            (true, 0b00011) => {
                // USQADD: Vd = sat_unsigned(unsigned(Vd) + signed(Vn))
                let (v, s) = sat_unsigned(d as i128 + sa as i128, esize);
                sat_any |= s;
                v
            }
            (false, 0b00100) if size < 3 => {
                // CLS: count leading sign bits (excluding sign bit itself)
                let shifted = (sa as u64) << (64 - esize);
                let xor = shifted ^ (shifted << 1);
                let cnt = xor.leading_zeros().min(esize - 1);
                cnt as u64
            }
            (false, 0b00111) => {
                // SQABS
                let (v, s) = sat_signed((sa as i128).abs(), esize);
                sat_any |= s;
                v
            }
            (true, 0b00111) => {
                // SQNEG
                let (v, s) = sat_signed(-(sa as i128), esize);
                sat_any |= s;
                v
            }
            (false, 0b01001) => if a == 0 { lane_mask } else { 0 },  // CMEQ #0
            (false, 0b01000) => if sa > 0 { lane_mask } else { 0 },  // CMGT #0
            (true, 0b01000) => if sa >= 0 { lane_mask } else { 0 },  // CMGE #0
            (true, 0b01001) => if sa <= 0 { lane_mask } else { 0 },  // CMLE #0
            (false, 0b01010) => if sa < 0 { lane_mask } else { 0 },  // CMLT #0
            (false, 0b01011) => sa.wrapping_abs() as u64,            // ABS
            (true, 0b01011) => (0u64).wrapping_sub(a),               // NEG
            (true, 0b00100) => {
                // CLZ
                let lz = a.leading_zeros().saturating_sub(64 - esize);
                lz as u64
            }
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        out = set_lane(out, esize, i, r);
    }

    if sat_any {
        cpu.fpsr |= 1 << 27;
    }
    cpu.v[rd] = out & mask;
    cpu.pc = cpu.pc.wrapping_add(4);
}

fn exec_advsimd_scalar_two_reg_misc(cpu: &mut Cpu, insn: u32) {
    let u = ((insn >> 29) & 1) != 0;
    let size = (insn >> 22) & 3;
    let opcode = (insn >> 12) & 0x1F;
    let rn = ((insn >> 5) & 0x1F) as usize;
    let rd = (insn & 0x1F) as usize;

    // Scalar SQXTN (u=0, 0b10100), UQXTN (u=1, 0b10100), SQXTUN (u=1, 0b10010)
    if (opcode == 0b10100 || (u && opcode == 0b10010)) && size < 3 {
        let dst_esize = 8u32 << size;
        let src_esize = dst_esize * 2;
        let raw = get_lane(cpu.v[rn], src_esize, 0);
        let (v, sat) = match (u, opcode) {
            (true, 0b10010) => sat_unsigned(sign_ext_lane(raw, src_esize) as i128, dst_esize),
            (false, 0b10100) => sat_signed(sign_ext_lane(raw, src_esize) as i128, dst_esize),
            (true, 0b10100) => sat_unsigned(raw as i128, dst_esize),
            _ => unreachable!(),
        };
        if sat {
            cpu.fpsr |= 1 << 27;
        }
        cpu.v[rd] = v as u128;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // Scalar SQABS (u=0, 0b00111), SQNEG (u=1, 0b00111), SUQADD (u=0, 0b00011), USQADD (u=1, 0b00011)
    if opcode == 0b00111 || opcode == 0b00011 {
        let esize = 8u32 << size;
        let a = get_lane(cpu.v[rn], esize, 0);
        let sa = sign_ext_lane(a, esize) as i128;
        let d = get_lane(cpu.v[rd], esize, 0);
        let (v, sat) = match (u, opcode) {
            (false, 0b00011) => sat_signed(sign_ext_lane(d, esize) as i128 + a as i128, esize),
            (true, 0b00011) => sat_unsigned(d as i128 + sa, esize),
            (false, 0b00111) => sat_signed(sa.abs(), esize),
            (true, 0b00111) => sat_signed(-sa, esize),
            _ => unreachable!(),
        };
        if sat {
            cpu.fpsr |= 1 << 27;
        }
        cpu.v[rd] = v as u128;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // Integer 64-bit scalar ops (size == 3)
    if size == 3 && matches!(opcode, 0b01000..=0b01011) {
        let a = cpu.v[rn] as u64;
        let sa = a as i64;
        let r = match (u, opcode) {
            (false, 0b01001) => if a == 0 { u64::MAX } else { 0 },  // CMEQ #0
            (false, 0b01000) => if sa > 0 { u64::MAX } else { 0 },  // CMGT #0
            (true, 0b01000) => if sa >= 0 { u64::MAX } else { 0 },  // CMGE #0
            (true, 0b01001) => if sa <= 0 { u64::MAX } else { 0 },  // CMLE #0
            (false, 0b01010) => if sa < 0 { u64::MAX } else { 0 },  // CMLT #0
            (false, 0b01011) => sa.wrapping_abs() as u64,           // ABS D
            (true, 0b01011) => 0u64.wrapping_sub(a),                // NEG D
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        cpu.v[rd] = r as u128;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // FP scalar two-register misc: SCVTF/UCVTF, FCVT{N,M,P,Z,A}{S,U}, FCM* #0, FRECPE, FRSQRTE
    let is_f64 = (size & 1) != 0;
    let sz_hi = (size & 2) != 0;
    let res: u64 = if !is_f64 {
        let b32 = cpu.v[rn] as u32;
        let f = f32::from_bits(b32);
        match (u, sz_hi, opcode) {
            (false, false, 0b11101) => ((b32 as i32) as f32).to_bits() as u64,
            (true, false, 0b11101) => (b32 as f32).to_bits() as u64,
            (unsigned, false, 0b11010) => float_to_int((f as f64).round_ties_even(), false, unsigned),
            (unsigned, true, 0b11010) => float_to_int((f as f64).ceil(), false, unsigned),
            (unsigned, false, 0b11011) => float_to_int((f as f64).floor(), false, unsigned),
            (unsigned, true, 0b11011) => float_to_int((f as f64).trunc(), false, unsigned),
            (unsigned, false, 0b11100) => float_to_int((f as f64).round(), false, unsigned),
            (false, true, 0b01100) => if f > 0.0 { u32::MAX as u64 } else { 0 },
            (false, true, 0b01101) => if f == 0.0 { u32::MAX as u64 } else { 0 },
            (false, true, 0b01110) => if f < 0.0 { u32::MAX as u64 } else { 0 },
            (true, true, 0b01100) => if f >= 0.0 { u32::MAX as u64 } else { 0 },
            (true, true, 0b01101) => if f <= 0.0 { u32::MAX as u64 } else { 0 },
            (false, true, 0b11101) => (1.0f32 / f).to_bits() as u64,
            (true, true, 0b11101) => (1.0f32 / f.sqrt()).to_bits() as u64,
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        }
    } else {
        let bits = cpu.v[rn] as u64;
        let f = f64::from_bits(bits);
        match (u, sz_hi, opcode) {
            (false, false, 0b11101) => ((bits as i64) as f64).to_bits(),
            (true, false, 0b11101) => (bits as f64).to_bits(),
            (unsigned, false, 0b11010) => float_to_int(f.round_ties_even(), true, unsigned),
            (unsigned, true, 0b11010) => float_to_int(f.ceil(), true, unsigned),
            (unsigned, false, 0b11011) => float_to_int(f.floor(), true, unsigned),
            (unsigned, true, 0b11011) => float_to_int(f.trunc(), true, unsigned),
            (unsigned, false, 0b11100) => float_to_int(f.round(), true, unsigned),
            (false, true, 0b01100) => if f > 0.0 { u64::MAX } else { 0 },
            (false, true, 0b01101) => if f == 0.0 { u64::MAX } else { 0 },
            (false, true, 0b01110) => if f < 0.0 { u64::MAX } else { 0 },
            (true, true, 0b01100) => if f >= 0.0 { u64::MAX } else { 0 },
            (true, true, 0b01101) => if f <= 0.0 { u64::MAX } else { 0 },
            (false, true, 0b11101) => (1.0f64 / f).to_bits(),
            (true, true, 0b11101) => (1.0f64 / f.sqrt()).to_bits(),
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        }
    };
    cpu.v[rd] = res as u128;
    cpu.pc = cpu.pc.wrapping_add(4);
}

fn exec_advsimd_across_lanes(cpu: &mut Cpu, insn: u32) {
    let q = ((insn >> 30) & 1) != 0;
    let u = ((insn >> 29) & 1) != 0;
    let size = (insn >> 22) & 3;
    let opcode = (insn >> 12) & 0x1F;
    let rn = ((insn >> 5) & 0x1F) as usize;
    let rd = (insn & 0x1F) as usize;
    let vn = cpu.v[rn];

    // FP across-lanes (FMAXV, FMINV, FMAXNMV, FMINNMV) on 4S (Q=1, U=1, size=0 or 2)
    if u && q && (opcode == 0b01111 || opcode == 0b01100) && (size == 0 || size == 2) {
        let f = [
            f32::from_bits(vn as u32),
            f32::from_bits((vn >> 32) as u32),
            f32::from_bits((vn >> 64) as u32),
            f32::from_bits((vn >> 96) as u32),
        ];
        let out = match (size, opcode) {
            (0, 0b01111) => fp_max_f32(fp_max_f32(f[0], f[1]), fp_max_f32(f[2], f[3])),
            (2, 0b01111) => fp_min_f32(fp_min_f32(f[0], f[1]), fp_min_f32(f[2], f[3])),
            (0, 0b01100) => fp_maxnm_f32(fp_maxnm_f32(f[0], f[1]), fp_maxnm_f32(f[2], f[3])),
            (2, 0b01100) => fp_minnm_f32(fp_minnm_f32(f[0], f[1]), fp_minnm_f32(f[2], f[3])),
            _ => unreachable!(),
        };
        cpu.v[rd] = out.to_bits() as u128;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    let esize = 8u32 << size;
    let lanes = if q { 128 / esize } else { 64 / esize };

    let res: u64 = match (u, opcode) {
        (false, 0b11011) => {
            // ADDV
            let mut sum = 0u64;
            for i in 0..lanes {
                sum = sum.wrapping_add(get_lane(vn, esize, i));
            }
            if esize == 64 { sum } else { sum & ((1u64 << esize) - 1) }
        }
        (true, 0b01010) => {
            // UMAXV
            let mut m = 0u64;
            for i in 0..lanes {
                m = m.max(get_lane(vn, esize, i));
            }
            m
        }
        (true, 0b11010) => {
            // UMINV
            let mut m = u64::MAX;
            for i in 0..lanes {
                m = m.min(get_lane(vn, esize, i));
            }
            m
        }
        (false, 0b01010) => {
            // SMAXV
            let mut m = i64::MIN;
            for i in 0..lanes {
                m = m.max(sign_ext_lane(get_lane(vn, esize, i), esize));
            }
            (m as u64) & ((1u64 << esize) - 1)
        }
        (false, 0b11010) => {
            // SMINV
            let mut m = i64::MAX;
            for i in 0..lanes {
                m = m.min(sign_ext_lane(get_lane(vn, esize, i), esize));
            }
            (m as u64) & ((1u64 << esize) - 1)
        }
        (true, 0b00011) => {
            // UADDLV
            let mut sum = 0u64;
            for i in 0..lanes {
                sum = sum.wrapping_add(get_lane(vn, esize, i));
            }
            sum
        }
        (false, 0b00011) => {
            // SADDLV (result is 2*esize bits zero-extended in V[d])
            let mut sum = 0i64;
            for i in 0..lanes {
                sum = sum.wrapping_add(sign_ext_lane(get_lane(vn, esize, i), esize));
            }
            let out_bits = esize * 2;
            if out_bits >= 64 {
                sum as u64
            } else {
                (sum as u64) & ((1u64 << out_bits) - 1)
            }
        }
        _ => {
            undefined_insn(cpu, insn);
            return;
        }
    };
    cpu.v[rd] = res as u128;
    cpu.pc = cpu.pc.wrapping_add(4);
}

fn exec_advsimd_vec_indexed(cpu: &mut Cpu, insn: u32) {
    let q = ((insn >> 30) & 1) != 0;
    let u = ((insn >> 29) & 1) != 0;
    let size = (insn >> 22) & 3;
    let l = (insn >> 21) & 1;
    let m = (insn >> 20) & 1;
    let rm_lo = (insn >> 16) & 0xF;
    let opcode = (insn >> 12) & 0xF;
    let h = (insn >> 11) & 1;
    let rn = ((insn >> 5) & 0x1F) as usize;
    let rd = (insn & 0x1F) as usize;
    let mask = if q { u128::MAX } else { u64::MAX as u128 };

    // DotProd indexed (SDOT / UDOT): size=2, opcode=0b1110
    if size == 2 && opcode == 0b1110 {
        let rm = ((m << 4) | rm_lo) as usize;
        let idx = (h << 1) | l;
        let lanes = if q { 4 } else { 2 };
        let vn = cpu.v[rn];
        let vm = cpu.v[rm];
        let vd = cpu.v[rd];
        let mut out = 0u128;
        for i in 0..lanes {
            let mut acc = get_lane(vd, 32, i) as u32;
            for k in 0..4 {
                let a = get_lane(vn, 8, i * 4 + k);
                let b = get_lane(vm, 8, idx * 4 + k);
                let prod = if u {
                    (a as u32).wrapping_mul(b as u32)
                } else {
                    ((a as u8 as i8 as i32).wrapping_mul(b as u8 as i8 as i32)) as u32
                };
                acc = acc.wrapping_add(prod);
            }
            out = set_lane(out, 32, i, acc as u64);
        }
        cpu.v[rd] = out & mask;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // FCMLA indexed: U=1, (opcode & 0b1001) == 0b0001, size=1 (H) or size=2 (S)
    if u && (opcode & 0b1001) == 0b0001 && (size == 1 || size == 2) {
        let rot = (opcode >> 1) & 3;
        let vn = cpu.v[rn];
        let vd = cpu.v[rd];
        let mut out = 0u128;
        if size == 1 {
            let rm = rm_lo as usize;
            let idx = (h << 1) | l;
            let b0 = f16_to_f32(get_lane(cpu.v[rm], 16, idx * 2) as u16);
            let b1 = f16_to_f32(get_lane(cpu.v[rm], 16, idx * 2 + 1) as u16);
            let pairs = if q { 4 } else { 2 };
            for i in 0..pairs {
                let a0 = f16_to_f32(get_lane(vn, 16, i * 2) as u16);
                let a1 = f16_to_f32(get_lane(vn, 16, i * 2 + 1) as u16);
                let d0 = f16_to_f32(get_lane(vd, 16, i * 2) as u16);
                let d1 = f16_to_f32(get_lane(vd, 16, i * 2 + 1) as u16);
                let (r0, r1) = fcmla_pair_f32(a0, a1, b0, b1, d0, d1, rot);
                out = set_lane(out, 16, i * 2, f32_to_f16(r0) as u64);
                out = set_lane(out, 16, i * 2 + 1, f32_to_f16(r1) as u64);
            }
        } else {
            if !q {
                undefined_insn(cpu, insn);
                return;
            }
            let rm = ((m << 4) | rm_lo) as usize;
            let idx = h;
            let b0 = f32::from_bits(get_lane(cpu.v[rm], 32, idx * 2) as u32);
            let b1 = f32::from_bits(get_lane(cpu.v[rm], 32, idx * 2 + 1) as u32);
            for i in 0..2 {
                let a0 = f32::from_bits(get_lane(vn, 32, i * 2) as u32);
                let a1 = f32::from_bits(get_lane(vn, 32, i * 2 + 1) as u32);
                let d0 = f32::from_bits(get_lane(vd, 32, i * 2) as u32);
                let d1 = f32::from_bits(get_lane(vd, 32, i * 2 + 1) as u32);
                let (r0, r1) = fcmla_pair_f32(a0, a1, b0, b1, d0, d1, rot);
                out = set_lane(out, 32, i * 2, r0.to_bits() as u64);
                out = set_lane(out, 32, i * 2 + 1, r1.to_bits() as u64);
            }
        }
        cpu.v[rd] = out & mask;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // Floating-point vector x element: FMUL, FMULX, FMLA, FMLS (size=0 for 4H/8H, size=2 for 2S/4S, size=3 Q=1 for 2D)
    if matches!(opcode, 0b0001 | 0b0101 | 0b1001) {
        if size == 0 {
            let rm = rm_lo as usize;
            let idx = (h << 2) | (l << 1) | m;
            let lanes = if q { 8 } else { 4 };
            let elem = f16_to_f32(get_lane(cpu.v[rm], 16, idx) as u16);
            let vn = cpu.v[rn];
            let vd = cpu.v[rd];
            let mut out = 0u128;
            for i in 0..lanes {
                let a = f16_to_f32(get_lane(vn, 16, i) as u16);
                let d = f16_to_f32(get_lane(vd, 16, i) as u16);
                let r = match (u, opcode) {
                    (false, 0b1001) => a * elem,
                    (true, 0b1001) => {
                        if (a == 0.0 && elem.is_infinite()) || (a.is_infinite() && elem == 0.0) {
                            if a.is_sign_negative() ^ elem.is_sign_negative() { -2.0 } else { 2.0 }
                        } else {
                            a * elem
                        }
                    }
                    (false, 0b0001) => a.mul_add(elem, d),
                    (false, 0b0101) => (-a).mul_add(elem, d),
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                };
                out = set_lane(out, 16, i, f32_to_f16(r) as u64);
            }
            cpu.v[rd] = out & mask;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        } else if size == 2 {
            let rm = ((m << 4) | rm_lo) as usize;
            let idx = (h << 1) | l;
            let lanes = if q { 4 } else { 2 };
            let elem = f32::from_bits(get_lane(cpu.v[rm], 32, idx) as u32);
            let vn = cpu.v[rn];
            let vd = cpu.v[rd];
            let mut out = 0u128;
            for i in 0..lanes {
                let a = f32::from_bits(get_lane(vn, 32, i) as u32);
                let d = f32::from_bits(get_lane(vd, 32, i) as u32);
                let r = match (u, opcode) {
                    (false, 0b1001) => a * elem,          // FMUL
                    (true, 0b1001) => {
                        // FMULX: 0 * inf = 2.0 with XOR sign
                        if (a == 0.0 && elem.is_infinite()) || (a.is_infinite() && elem == 0.0) {
                            if a.is_sign_negative() ^ elem.is_sign_negative() { -2.0 } else { 2.0 }
                        } else {
                            a * elem
                        }
                    }
                    (false, 0b0001) => a.mul_add(elem, d),  // FMLA
                    (false, 0b0101) => (-a).mul_add(elem, d), // FMLS
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                };
                out = set_lane(out, 32, i, r.to_bits() as u64);
            }
            cpu.v[rd] = out & mask;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        } else if size == 3 && q && l == 0 {
            let rm = ((m << 4) | rm_lo) as usize;
            let idx = h;
            let elem = f64::from_bits(get_lane(cpu.v[rm], 64, idx));
            let vn = cpu.v[rn];
            let vd = cpu.v[rd];
            let mut out = 0u128;
            for i in 0..2 {
                let a = f64::from_bits(get_lane(vn, 64, i));
                let d = f64::from_bits(get_lane(vd, 64, i));
                let r = match (u, opcode) {
                    (false, 0b1001) => a * elem,
                    (true, 0b1001) => {
                        if (a == 0.0 && elem.is_infinite()) || (a.is_infinite() && elem == 0.0) {
                            if a.is_sign_negative() ^ elem.is_sign_negative() { -2.0 } else { 2.0 }
                        } else {
                            a * elem
                        }
                    }
                    (false, 0b0001) => a.mul_add(elem, d),
                    (false, 0b0101) => (-a).mul_add(elem, d),
                    _ => {
                        undefined_insn(cpu, insn);
                        return;
                    }
                };
                out = set_lane(out, 64, i, r.to_bits());
            }
            cpu.v[rd] = out;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        undefined_insn(cpu, insn);
        return;
    }

    // Integer vector x element: MUL, MLA, MLS, SMULL/UMULL, SMLAL/UMLAL, SMLSL/UMLSL (size=1 H or size=2 S)
    let (esize, rm, idx) = match size {
        1 => (16u32, rm_lo as usize, (h << 2) | (l << 1) | m),
        2 => (32u32, ((m << 4) | rm_lo) as usize, (h << 1) | l),
        _ => {
            undefined_insn(cpu, insn);
            return;
        }
    };
    let vn = cpu.v[rn];
    let vd = cpu.v[rd];
    let elem = get_lane(cpu.v[rm], esize, idx);

    match (u, opcode) {
        (false, 0b1000) | (true, 0b0000) | (true, 0b0100) => {
            // MUL / MLA / MLS
            let lanes = if q { 128 / esize } else { 64 / esize };
            let lane_mask = (1u64 << esize) - 1;
            let mut out = 0u128;
            for i in 0..lanes {
                let a = get_lane(vn, esize, i);
                let prod = a.wrapping_mul(elem);
                let r = match opcode {
                    0b1000 => prod,
                    0b0000 => get_lane(vd, esize, i).wrapping_add(prod),
                    0b0100 => get_lane(vd, esize, i).wrapping_sub(prod),
                    _ => unreachable!(),
                };
                out = set_lane(out, esize, i, r & lane_mask);
            }
            cpu.v[rd] = out & mask;
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        (_, 0b1010) | (_, 0b0010) | (_, 0b0110) => {
            // SMULL/UMULL, SMLAL/UMLAL, SMLSL/UMLSL (widening)
            let dst_esize = esize * 2;
            let lanes = 128 / dst_esize;
            let base = if q { lanes } else { 0 };
            let mut out = 0u128;
            for i in 0..lanes {
                let a = get_lane(vn, esize, base + i);
                let prod: u64 = if u {
                    a.wrapping_mul(elem)
                } else {
                    (sign_ext_lane(a, esize).wrapping_mul(sign_ext_lane(elem, esize))) as u64
                };
                let r = match opcode {
                    0b1010 => prod,
                    0b0010 => get_lane(vd, dst_esize, i).wrapping_add(prod),
                    0b0110 => get_lane(vd, dst_esize, i).wrapping_sub(prod),
                    _ => unreachable!(),
                };
                out = set_lane(out, dst_esize, i, r);
            }
            cpu.v[rd] = out;
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        (false, 0b1100) | (false, 0b1101) => {
            // SQDMULH (0b1100) / SQRDMULH (0b1101) vector x indexed element
            let rounding = opcode == 0b1101;
            let lanes = if q { 128 / esize } else { 64 / esize };
            let mut out = 0u128;
            let mut sat_any = false;
            for i in 0..lanes {
                let a = get_lane(vn, esize, i);
                let (res, sat) = sqdmulh_lane(a, elem, esize, rounding);
                sat_any |= sat;
                out = set_lane(out, esize, i, res);
            }
            if sat_any {
                cpu.fpsr |= 1 << 27;
            }
            cpu.v[rd] = out & mask;
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        (false, 0b1011) | (false, 0b0011) | (false, 0b0111) => {
            // SQDMULL{2} (0b1011), SQDMLAL{2} (0b0011), SQDMLSL{2} (0b0111) vector x indexed element
            let dst_esize = esize * 2;
            let lanes = 128 / dst_esize;
            let base = if q { lanes } else { 0 };
            let b_narrow = sign_ext_lane(elem, esize) as i128;
            let mut out = 0u128;
            let mut sat_any = false;
            for i in 0..lanes {
                let a_narrow = sign_ext_lane(get_lane(vn, esize, base + i), esize) as i128;
                let (prod_u, s1) = sat_signed(2i128 * a_narrow * b_narrow, dst_esize);
                sat_any |= s1;
                let r = match opcode {
                    0b1011 => prod_u,
                    0b0011 => {
                        let prod = sign_ext_lane(prod_u, dst_esize) as i128;
                        let acc = sign_ext_lane(get_lane(vd, dst_esize, i), dst_esize) as i128;
                        let (v, s2) = sat_signed(acc + prod, dst_esize);
                        sat_any |= s2;
                        v
                    }
                    0b0111 => {
                        let prod = sign_ext_lane(prod_u, dst_esize) as i128;
                        let acc = sign_ext_lane(get_lane(vd, dst_esize, i), dst_esize) as i128;
                        let (v, s2) = sat_signed(acc - prod, dst_esize);
                        sat_any |= s2;
                        v
                    }
                    _ => unreachable!(),
                };
                out = set_lane(out, dst_esize, i, r);
            }
            if sat_any {
                cpu.fpsr |= 1 << 27;
            }
            cpu.v[rd] = out;
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        (true, 0b1101) | (true, 0b1111) => {
            // RDM: SQRDMLAH (0b1101) / SQRDMLSH (0b1111) indexed
            let is_sub = opcode == 0b1111;
            let lanes = if q { 128 / esize } else { 64 / esize };
            let mut out = 0u128;
            let mut sat_any = false;
            for i in 0..lanes {
                let a = get_lane(vn, esize, i);
                let d = get_lane(vd, esize, i);
                let (res, sat) = sqrdmlah_lane(d, a, elem, esize, is_sub);
                sat_any |= sat;
                out = set_lane(out, esize, i, res);
            }
            if sat_any {
                cpu.fpsr |= 1 << 27;
            }
            cpu.v[rd] = out & mask;
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        _ => undefined_insn(cpu, insn),
    }
}

fn exec_advsimd_scalar_indexed(cpu: &mut Cpu, insn: u32) {
    let u = ((insn >> 29) & 1) != 0;
    let size = (insn >> 22) & 3;
    let l = (insn >> 21) & 1;
    let m = (insn >> 20) & 1;
    let rm = (((m << 4) | ((insn >> 16) & 0xF)) as usize) & 31;
    let opcode = (insn >> 12) & 0xF;
    let h = (insn >> 11) & 1;
    let rn = ((insn >> 5) & 0x1F) as usize;
    let rd = (insn & 0x1F) as usize;

    // RDM scalar x indexed element: SQRDMLAH (U=1, opcode=0b1101) / SQRDMLSH (U=1, opcode=0b1111)
    if u && (opcode == 0b1101 || opcode == 0b1111) && (size == 1 || size == 2) {
        let is_sub = opcode == 0b1111;
        let (esize, rm_rdm, idx) = if size == 1 {
            (16u32, ((insn >> 16) & 0xF) as usize, (h << 2) | (l << 1) | m)
        } else {
            (32u32, rm, (h << 1) | l)
        };
        let a = get_lane(cpu.v[rn], esize, 0);
        let b = get_lane(cpu.v[rm_rdm], esize, idx);
        let d = get_lane(cpu.v[rd], esize, 0);
        let (res, sat) = sqrdmlah_lane(d, a, b, esize, is_sub);
        if sat {
            cpu.fpsr |= 1 << 27;
        }
        cpu.v[rd] = res as u128;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // Saturating doubling multiply scalar x indexed element:
    // SQDMULH (0b1100), SQRDMULH (0b1101), SQDMULL (0b1011), SQDMLAL (0b0011), SQDMLSL (0b0111)
    if !u
        && (size == 1 || size == 2)
        && matches!(opcode, 0b1100 | 0b1101 | 0b1011 | 0b0011 | 0b0111)
    {
        let (esize, rm_i, idx) = if size == 1 {
            (16u32, ((insn >> 16) & 0xF) as usize, (h << 2) | (l << 1) | m)
        } else {
            (32u32, rm, (h << 1) | l)
        };
        let a = get_lane(cpu.v[rn], esize, 0);
        let elem = get_lane(cpu.v[rm_i], esize, idx);
        let (res, sat) = match opcode {
            0b1100 | 0b1101 => sqdmulh_lane(a, elem, esize, opcode == 0b1101),
            0b1011 | 0b0011 | 0b0111 => {
                let dst_esize = esize * 2;
                let a_narrow = sign_ext_lane(a, esize) as i128;
                let b_narrow = sign_ext_lane(elem, esize) as i128;
                let (prod_u, s1) = sat_signed(2i128 * a_narrow * b_narrow, dst_esize);
                match opcode {
                    0b1011 => (prod_u, s1),
                    0b0011 => {
                        let prod = sign_ext_lane(prod_u, dst_esize) as i128;
                        let acc = sign_ext_lane(get_lane(cpu.v[rd], dst_esize, 0), dst_esize) as i128;
                        let (v, s2) = sat_signed(acc + prod, dst_esize);
                        (v, s1 | s2)
                    }
                    0b0111 => {
                        let prod = sign_ext_lane(prod_u, dst_esize) as i128;
                        let acc = sign_ext_lane(get_lane(cpu.v[rd], dst_esize, 0), dst_esize) as i128;
                        let (v, s2) = sat_signed(acc - prod, dst_esize);
                        (v, s1 | s2)
                    }
                    _ => unreachable!(),
                }
            }
            _ => unreachable!(),
        };
        if sat {
            cpu.fpsr |= 1 << 27;
        }
        cpu.v[rd] = res as u128;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    let res: u64 = if size == 0 && matches!(opcode, 0b0001 | 0b0101 | 0b1001) {
        let rm_h = ((insn >> 16) & 0xF) as usize;
        let idx = (h << 2) | (l << 1) | m;
        let a = f16_to_f32(cpu.v[rn] as u16);
        let d = f16_to_f32(cpu.v[rd] as u16);
        let elem = f16_to_f32(get_lane(cpu.v[rm_h], 16, idx) as u16);
        let r = match (u, opcode) {
            (false, 0b1001) => a * elem,
            (true, 0b1001) => {
                if (a == 0.0 && elem.is_infinite()) || (a.is_infinite() && elem == 0.0) {
                    if a.is_sign_negative() ^ elem.is_sign_negative() { -2.0 } else { 2.0 }
                } else {
                    a * elem
                }
            }
            (false, 0b0001) => a.mul_add(elem, d),
            (false, 0b0101) => (-a).mul_add(elem, d),
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        f32_to_f16(r) as u64
    } else if size == 2 {
        let idx = (h << 1) | l;
        let a = f32::from_bits(cpu.v[rn] as u32);
        let d = f32::from_bits(cpu.v[rd] as u32);
        let elem = f32::from_bits(get_lane(cpu.v[rm], 32, idx) as u32);
        let r = match (u, opcode) {
            (false, 0b1001) => a * elem,
            (true, 0b1001) => {
                if (a == 0.0 && elem.is_infinite()) || (a.is_infinite() && elem == 0.0) {
                    if a.is_sign_negative() ^ elem.is_sign_negative() { -2.0 } else { 2.0 }
                } else {
                    a * elem
                }
            }
            (false, 0b0001) => a.mul_add(elem, d),
            (false, 0b0101) => (-a).mul_add(elem, d),
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        r.to_bits() as u64
    } else if size == 3 && l == 0 {
        let idx = h;
        let a = f64::from_bits(cpu.v[rn] as u64);
        let d = f64::from_bits(cpu.v[rd] as u64);
        let elem = f64::from_bits(get_lane(cpu.v[rm], 64, idx));
        let r = match (u, opcode) {
            (false, 0b1001) => a * elem,
            (true, 0b1001) => {
                if (a == 0.0 && elem.is_infinite()) || (a.is_infinite() && elem == 0.0) {
                    if a.is_sign_negative() ^ elem.is_sign_negative() { -2.0 } else { 2.0 }
                } else {
                    a * elem
                }
            }
            (false, 0b0001) => a.mul_add(elem, d),
            (false, 0b0101) => (-a).mul_add(elem, d),
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        r.to_bits()
    } else {
        undefined_insn(cpu, insn);
        return;
    };

    cpu.v[rd] = res as u128;
    cpu.pc = cpu.pc.wrapping_add(4);
}

fn exec_advsimd_shift_imm(cpu: &mut Cpu, insn: u32) {
    let q = ((insn >> 30) & 1) != 0;
    let u = ((insn >> 29) & 1) != 0;
    let immh = (insn >> 19) & 0xF;
    let immb = (insn >> 16) & 7;
    let opcode = (insn >> 11) & 0x1F;
    let rn = ((insn >> 5) & 0x1F) as usize;
    let rd = (insn & 0x1F) as usize;
    let mask = if q { u128::MAX } else { u64::MAX as u128 };

    let highest = 31 - immh.leading_zeros(); // 0=B, 1=H, 2=S, 3=D
    let esize = 8u32 << highest;
    let lanes = if q { 128 / esize } else { 64 / esize };
    let immhb = (immh << 3) | immb;
    let shift_right = (2 * esize) - immhb;
    let shift_left = immhb - esize;

    let vn = cpu.v[rn];
    let vd = cpu.v[rd];
    let mut out = 0u128;

    // Narrowing shift right ops:
    // SHRN/RSHRN (u=0, 0b10000/10001), SQSHRUN/SQRSHRUN (u=1, 0b10000/10001),
    // SQSHRN/SQRSHRN (u=0, 0b10010/10011), UQSHRN/UQRSHRN (u=1, 0b10010/10011)
    if matches!(opcode, 0b10000..=0b10011) && esize < 64 {
        let round = (opcode & 1) != 0;
        let src_esize = esize * 2;
        let src_lanes = 128 / src_esize;
        let narrow_shift = src_esize - immhb;
        let mut res = if q { vd & (u64::MAX as u128) } else { 0u128 };
        let base_lane = if q { src_lanes } else { 0 };
        let mut sat_any = false;
        for i in 0..src_lanes {
            let raw = get_lane(vn, src_esize, i);
            let v = match (u, opcode >> 1) {
                (false, 0b1000) => {
                    // SHRN / RSHRN
                    let mut x = raw;
                    if round && narrow_shift > 0 {
                        x = x.wrapping_add(1u64 << (narrow_shift - 1));
                    }
                    x >> narrow_shift
                }
                (true, 0b1000) => {
                    // SQSHRUN / SQRSHRUN
                    let s = sign_ext_lane(raw, src_esize) as i128;
                    let r = if round { s + (1i128 << (narrow_shift - 1)) } else { s } >> narrow_shift;
                    let (sv, st) = sat_unsigned(r, esize);
                    sat_any |= st;
                    sv
                }
                (false, 0b1001) => {
                    // SQSHRN / SQRSHRN
                    let s = sign_ext_lane(raw, src_esize) as i128;
                    let r = if round { s + (1i128 << (narrow_shift - 1)) } else { s } >> narrow_shift;
                    let (sv, st) = sat_signed(r, esize);
                    sat_any |= st;
                    sv
                }
                (true, 0b1001) => {
                    // UQSHRN / UQRSHRN
                    let r = if round {
                        ((raw as u128) + (1u128 << (narrow_shift - 1))) >> narrow_shift
                    } else {
                        (raw as u128) >> narrow_shift
                    };
                    let (sv, st) = sat_unsigned(r as i128, esize);
                    sat_any |= st;
                    sv
                }
                _ => unreachable!(),
            };
            res = set_lane(res, esize, base_lane + i, v);
        }
        if sat_any {
            cpu.fpsr |= 1 << 27;
        }
        cpu.v[rd] = res;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // SSHLL / SSHLL2 / USHLL / USHLL2 (widen & shift left; SXTL/UXTL when shift==0): opcode=10100
    if opcode == 0b10100 && esize < 64 {
        let dst_esize = esize * 2;
        let count = 64 / esize;
        let base = if q { count } else { 0 };
        let mut res = 0u128;
        for i in 0..count {
            let raw = get_lane(vn, esize, base + i);
            let extended = if u {
                raw
            } else {
                sign_ext_lane(raw, esize) as u64
            };
            res = set_lane(res, dst_esize, i, extended.wrapping_shl(shift_left));
        }
        cpu.v[rd] = res;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // Vector fixed-point SCVTF/UCVTF (opcode=11100) and FCVTZS/FCVTZU (opcode=11111)
    if opcode == 0b11100 || opcode == 0b11111 {
        let fbits = (2 * esize) - immhb;
        let factor = 2.0f64.powi(fbits as i32);
        let mut res = 0u128;
        for i in 0..lanes {
            let a = get_lane(vn, esize, i);
            let r = match (esize, opcode, u) {
                (32, 0b11100, false) => (((a as u32 as i32) as f64 / factor) as f32).to_bits() as u64,
                (32, 0b11100, true) => (((a as u32) as f64 / factor) as f32).to_bits() as u64,
                (64, 0b11100, false) => ((a as i64) as f64 / factor).to_bits(),
                (64, 0b11100, true) => (a as f64 / factor).to_bits(),
                (32, 0b11111, false) => float_to_int((f32::from_bits(a as u32) as f64 * factor).trunc(), false, false),
                (32, 0b11111, true) => float_to_int((f32::from_bits(a as u32) as f64 * factor).trunc(), false, true),
                (64, 0b11111, false) => float_to_int((f64::from_bits(a) * factor).trunc(), true, false),
                (64, 0b11111, true) => float_to_int((f64::from_bits(a) * factor).trunc(), true, true),
                _ => {
                    undefined_insn(cpu, insn);
                    return;
                }
            };
            res = set_lane(res, esize, i, r);
        }
        cpu.v[rd] = res & mask;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    let mut sat_any = false;
    for i in 0..lanes {
        let a = get_lane(vn, esize, i);
        let d = get_lane(vd, esize, i);
        let r = match (u, opcode) {
            (false, 0b00000) => (sign_ext_lane(a, esize) >> shift_right) as u64, // SSHR
            (true, 0b00000) => a >> shift_right,                                  // USHR
            (false, 0b00010) => d.wrapping_add((sign_ext_lane(a, esize) >> shift_right) as u64), // SSRA
            (true, 0b00010) => d.wrapping_add(a >> shift_right),                  // USRA
            (false, 0b00100) => rshr_signed(a, shift_right, esize),               // SRSHR
            (true, 0b00100) => rshr_unsigned(a, shift_right, esize),              // URSHR
            (false, 0b00110) => d.wrapping_add(rshr_signed(a, shift_right, esize)), // SRSRA
            (true, 0b00110) => d.wrapping_add(rshr_unsigned(a, shift_right, esize)), // URSRA
            (false, 0b01010) => a.wrapping_shl(shift_left),                       // SHL
            (true, 0b01100) => {
                // SQSHLU
                let sa = sign_ext_lane(a, esize) as i128;
                let (v, s) = sat_unsigned(sa << shift_left, esize);
                sat_any |= s;
                v
            }
            (false, 0b01110) => {
                // SQSHL (imm)
                let sa = sign_ext_lane(a, esize) as i128;
                let (v, s) = sat_signed(sa << shift_left, esize);
                sat_any |= s;
                v
            }
            (true, 0b01110) => {
                // UQSHL (imm)
                let (v, s) = sat_unsigned((a as i128) << shift_left, esize);
                sat_any |= s;
                v
            }
            (true, 0b01010) => {
                // SLI
                let lmask = if esize == 64 { u64::MAX } else { (1u64 << esize) - 1 };
                let insert_mask = (lmask << shift_left) & lmask;
                (d & !insert_mask) | ((a << shift_left) & insert_mask)
            }
            (true, 0b01000) => {
                // SRI
                if shift_right >= esize {
                    d
                } else {
                    let lmask = if esize == 64 { u64::MAX } else { (1u64 << esize) - 1 };
                    let insert_mask = lmask >> shift_right;
                    (d & !insert_mask) | ((a >> shift_right) & insert_mask)
                }
            }
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        out = set_lane(out, esize, i, r);
    }

    if sat_any {
        cpu.fpsr |= 1 << 27;
    }
    cpu.v[rd] = out & mask;
    cpu.pc = cpu.pc.wrapping_add(4);
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let frac = (h & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let shift = frac.leading_zeros() - 21;
        let e = 113 - shift;
        let mant = (frac << shift) & 0x03FF;
        f32::from_bits(sign | (e << 23) | (mant << 13))
    } else if exp == 31 {
        if frac == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (frac << 13))
        }
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
    }
}

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return if frac == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((frac >> 13) as u16)
        };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        let sig = 0x0080_0000u32 | frac;
        let shift = ((-14 - unbiased) as u32) + 13;
        let half = 1u32 << (shift - 1);
        let rem = sig & ((1u32 << shift) - 1);
        let q = sig >> shift;
        let rounded = if rem > half || (rem == half && (q & 1) != 0) {
            q + 1
        } else {
            q
        };
        return sign | (rounded as u16);
    }
    let hexp = (unbiased + 15) as u32;
    let rem = frac & 0x1FFF;
    let q = frac >> 13;
    let rounded = if rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0) {
        q + 1
    } else {
        q
    };
    let (hexp, hfrac) = if rounded == 0x0400 {
        (hexp + 1, 0)
    } else {
        (hexp, rounded)
    };
    if hexp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((hexp as u16) << 10) | (hfrac as u16)
    }
}

fn f64_to_f16(v: f64) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let frac = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp == 2047 {
        return if frac == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((frac >> 42) as u16)
        };
    }
    let unbiased = exp - 1023;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        let sig = 0x0010_0000_0000_0000u64 | frac;
        let shift = ((-14 - unbiased) as u32) + 42;
        let half = 1u64 << (shift - 1);
        let rem = sig & ((1u64 << shift) - 1);
        let q = sig >> shift;
        let rounded = if rem > half || (rem == half && (q & 1) != 0) {
            q + 1
        } else {
            q
        };
        return sign | (rounded as u16);
    }
    let hexp = (unbiased + 15) as u64;
    let half = 1u64 << 41;
    let rem = frac & ((1u64 << 42) - 1);
    let q = frac >> 42;
    let rounded = if rem > half || (rem == half && (q & 1) != 0) {
        q + 1
    } else {
        q
    };
    let (hexp, hfrac) = if rounded == 0x0400 {
        (hexp + 1, 0)
    } else {
        (hexp, rounded)
    };
    if hexp >= 31 {
        sign | 0x7C00
    } else {
        sign | ((hexp as u16) << 10) | (hfrac as u16)
    }
}

fn f64_to_f32_round_odd(v: f64) -> f32 {
    if !v.is_finite() || v == 0.0 {
        return v as f32;
    }
    let trunc_bits = (v as f32).to_bits();
    let rt = f32::from_bits(trunc_bits) as f64;
    if rt == v {
        f32::from_bits(trunc_bits)
    } else if (trunc_bits & 1) == 0 {
        // Move toward zero if rounding increased magnitude, else make LSB odd.
        let adj = if rt.abs() > v.abs() {
            trunc_bits.wrapping_sub(1)
        } else {
            trunc_bits | 1
        };
        f32::from_bits(adj)
    } else {
        f32::from_bits(trunc_bits)
    }
}

#[inline]
fn vfp_expand_imm_f16(imm8: u32) -> u16 {
    let sign = ((imm8 >> 7) & 1) as u16;
    let exp_b = (imm8 >> 6) & 1;
    let exp_rest = (imm8 >> 4) & 3;
    let mant = (imm8 & 0xF) as u16;
    let exp = (((exp_b ^ 1) << 4) | (if exp_b != 0 { 0x3 << 2 } else { 0 }) | exp_rest) as u16;
    (sign << 15) | (exp << 10) | (mant << 6)
}

const FPSR_IOC: u32 = 0x01;
const FPSR_IXC: u32 = 0x10;
const FPSR_IDC: u32 = 0x80;

/// Exact IEEE-754 FRINT32{Z,X} / FRINT64{Z,X} rounding to signed 32/64-bit integer range.
fn round_ieee_int(
    bits: u64,
    fb: u32,
    eb: u32,
    limit_bits: u32,
    rmode: u32,
    flush_subnorm: bool,
    flags: &mut u32,
) -> u64 {
    let sign_bit = fb + eb;
    let bias = ((1u32 << (eb - 1)) - 1) as i32;
    let exp_mask = (1u64 << eb) - 1;
    let frac_mask = (1u64 << fb) - 1;
    let biased_exp = (bits >> fb) & exp_mask;
    let frac = bits & frac_mask;
    let sign = bits & (1u64 << sign_bit);
    let neg = sign != 0;
    let min_val = (1u64 << sign_bit) | (((bias + limit_bits as i32) as u64) << fb);
    let exp = (biased_exp as i32) - bias;

    if biased_exp == 0 && frac == 0 {
        return bits;
    }
    if biased_exp == 0 && flush_subnorm {
        *flags |= FPSR_IDC;
        return sign;
    }
    if biased_exp == exp_mask || exp > limit_bits as i32 {
        *flags |= FPSR_IOC;
        return min_val;
    }
    if exp >= fb as i32 {
        if exp == limit_bits as i32 && bits != min_val {
            *flags |= FPSR_IOC;
            return min_val;
        }
        return bits;
    }

    let mant = (if biased_exp != 0 { 1u64 << fb } else { 0 }) | frac;
    let mut ipart = 0u64;
    let mut rem_cmp = 1u32; // 0: exact, 1: <0.5, 2: ==0.5, 3: >0.5
    if exp >= -1 {
        let shift = fb - (exp as u32);
        let half = 1u64 << (shift - 1);
        let low = mant & ((half << 1) - 1);
        ipart = mant >> shift;
        rem_cmp = if low == 0 {
            0
        } else if low < half {
            1
        } else if low == half {
            2
        } else {
            3
        };
    }

    if rem_cmp != 0 {
        let round_up = match rmode {
            0 => rem_cmp == 3 || (rem_cmp == 2 && (ipart & 1) != 0),
            1 => !neg,
            2 => neg,
            _ => false,
        };
        if round_up {
            ipart += 1;
        }
    }

    let max_mag = (1u64 << limit_bits) - if neg { 0 } else { 1 };
    if ipart > max_mag {
        *flags |= FPSR_IOC;
        return min_val;
    }
    if rem_cmp != 0 {
        *flags |= FPSR_IXC;
    }
    if ipart == 0 {
        return sign;
    }
    let msb = 63 - ipart.leading_zeros();
    let out_frac = (ipart << (fb - msb)) & frac_mask;
    sign | (((bias + msb as i32) as u64) << fb) | out_frac
}

/// Exact ARMv8.3-JSCVT `FJCVTZS Wd, Dn`.
fn fjcvtzs_core(bits: u64, flush_subnorm: bool, z_flag: &mut bool, flags: &mut u32) -> u32 {
    let sign = (bits >> 63) != 0;
    let exp = (((bits >> 52) & 0x7FF) as i32) - 1023;
    let frac = bits & 0x000F_FFFF_FFFF_FFFF;

    *z_flag = false;
    if exp >= 84 {
        *flags |= FPSR_IOC;
        return 0;
    }
    if exp < 0 {
        if (bits << 1) == 0 {
            *z_flag = !sign;
        } else if exp == -1023 && flush_subnorm {
            *flags |= FPSR_IDC;
        } else {
            *flags |= FPSR_IXC;
        }
        return 0;
    }

    let mant = (1u64 << 52) | frac;
    let mag = if exp >= 52 {
        mant << (exp - 52)
    } else {
        mant >> (52 - exp)
    };
    let has_frac = exp < 52 && (mant & ((1u64 << (52 - exp)) - 1)) != 0;
    let in_range = exp < 31 || (exp == 31 && sign && (frac >> 21) == 0);
    if !in_range {
        *flags |= FPSR_IOC;
    } else if has_frac {
        *flags |= FPSR_IXC;
    }
    *z_flag = in_range && !has_frac;
    if sign {
        0u32.wrapping_sub(mag as u32)
    } else {
        mag as u32
    }
}

fn sha1_hash_4rounds(abcd: u128, mut y: u32, wk: u128, mode: u32) -> u128 {
    let mut x = [
        abcd as u32,
        (abcd >> 32) as u32,
        (abcd >> 64) as u32,
        (abcd >> 96) as u32,
    ];
    for i in 0..4u32 {
        let w = (wk >> (i * 32)) as u32;
        let t = match mode {
            0 => ((x[2] ^ x[3]) & x[1]) ^ x[3],                      // SHA1C (choose)
            1 => x[1] ^ x[2] ^ x[3],                                 // SHA1P (parity)
            _ => (x[1] & x[2]) | ((x[1] | x[2]) & x[3]),             // SHA1M (majority)
        };
        let next_a = y
            .wrapping_add(x[0].rotate_left(5))
            .wrapping_add(t)
            .wrapping_add(w);
        x[1] = x[1].rotate_left(30);
        y = x[3];
        x = [next_a, x[0], x[1], x[2]];
    }
    (x[0] as u128) | ((x[1] as u128) << 32) | ((x[2] as u128) << 64) | ((x[3] as u128) << 96)
}

fn sha1_su0(vd: u128, vn: u128, vm: u128) -> u128 {
    let op = (vd >> 64) | ((vn & (u64::MAX as u128)) << 64);
    op ^ vd ^ vm
}

fn sha1_su1(vd: u128, vn: u128) -> u128 {
    let t0 = (vd as u32) ^ ((vn >> 32) as u32);
    let t1 = ((vd >> 32) as u32) ^ ((vn >> 64) as u32);
    let t2 = ((vd >> 64) as u32) ^ ((vn >> 96) as u32);
    let t3 = (vd >> 96) as u32;
    let r0 = t0.rotate_left(1);
    let r1 = t1.rotate_left(1);
    let r2 = t2.rotate_left(1);
    let r3 = (t3 ^ r0).rotate_left(1);
    (r0 as u128) | ((r1 as u128) << 32) | ((r2 as u128) << 64) | ((r3 as u128) << 96)
}

fn exec_crypto_sha3_sha512(cpu: &mut Cpu, insn: u32) -> bool {
    let top11 = insn >> 21;
    let rd = (insn & 0x1F) as usize;
    let rn = ((insn >> 5) & 0x1F) as usize;
    let rm = ((insn >> 16) & 0x1F) as usize;

    // FEAT_SHA3: EOR3, BCAX, RAX1, XAR
    let is_eor3 = top11 == (0xCE00_0000 >> 21) && (insn & 0x8000) == 0;
    let is_bcax = top11 == (0xCE20_0000 >> 21) && (insn & 0x8000) == 0;
    let is_rax1 = top11 == (0xCE60_0000 >> 21) && (insn & 0xFC00) == 0x8C00;
    let is_xar = top11 == (0xCE80_0000 >> 21);

    if is_eor3 || is_bcax || is_rax1 || is_xar {
        let vn = [cpu.v[rn] as u64, (cpu.v[rn] >> 64) as u64];
        let vm = [cpu.v[rm] as u64, (cpu.v[rm] >> 64) as u64];
        let ra = ((insn >> 10) & 0x1F) as usize;
        let va = [cpu.v[ra] as u64, (cpu.v[ra] >> 64) as u64];
        let imm6 = (insn >> 10) & 63;
        let mut out = [0u64; 2];
        for i in 0..2 {
            out[i] = if is_eor3 {
                vn[i] ^ vm[i] ^ va[i]
            } else if is_bcax {
                vn[i] ^ (vm[i] & !va[i])
            } else if is_rax1 {
                vn[i] ^ vm[i].rotate_left(1)
            } else {
                (vn[i] ^ vm[i]).rotate_right(imm6)
            };
        }
        cpu.v[rd] = (out[0] as u128) | ((out[1] as u128) << 64);
        return true;
    }

    // FEAT_SHA512: SHA512H, SHA512H2, SHA512SU0, SHA512SU1
    let is_su0 = top11 == (0xCEC0_0000 >> 21) && (insn & 0x1F_FC00) == 0x8000;
    let is_h = top11 == (0xCE60_0000 >> 21) && (insn & 0xFC00) == 0x8000;
    let is_h2 = top11 == (0xCE60_0000 >> 21) && (insn & 0xFC00) == 0x8400;
    let is_su1 = top11 == (0xCE60_0000 >> 21) && (insn & 0xFC00) == 0x8800;
    if !(is_su0 || is_h || is_h2 || is_su1) {
        return false;
    }

    let n = [cpu.v[rn] as u64, (cpu.v[rn] >> 64) as u64];
    let m = [cpu.v[rm] as u64, (cpu.v[rm] >> 64) as u64];
    let d = [cpu.v[rd] as u64, (cpu.v[rd] >> 64) as u64];
    let mut out = [0u64; 2];
    if is_su0 {
        out[0] = d[0].wrapping_add(d[1].rotate_right(1) ^ d[1].rotate_right(8) ^ (d[1] >> 7));
        out[1] = d[1].wrapping_add(n[0].rotate_right(1) ^ n[0].rotate_right(8) ^ (n[0] >> 7));
    } else if is_su1 {
        for i in 0..2 {
            out[i] = d[i]
                .wrapping_add(m[i])
                .wrapping_add(n[i].rotate_right(19) ^ n[i].rotate_right(61) ^ (n[i] >> 6));
        }
    } else if is_h {
        let hi = d[1]
            .wrapping_add((m[1] & n[0]) ^ (!m[1] & n[1]))
            .wrapping_add(m[1].rotate_right(14) ^ m[1].rotate_right(18) ^ m[1].rotate_right(41));
        let t = hi.wrapping_add(m[0]);
        out[0] = d[0]
            .wrapping_add((t & m[1]) ^ (!t & n[0]))
            .wrapping_add(t.rotate_right(14) ^ t.rotate_right(18) ^ t.rotate_right(41));
        out[1] = hi;
    } else {
        let hi = d[1]
            .wrapping_add((n[0] & m[1]) ^ (n[0] & m[0]) ^ (m[1] & m[0]))
            .wrapping_add(m[0].rotate_right(28) ^ m[0].rotate_right(34) ^ m[0].rotate_right(39));
        out[0] = d[0]
            .wrapping_add((hi & m[0]) ^ (hi & m[1]) ^ (m[1] & m[0]))
            .wrapping_add(hi.rotate_right(28) ^ hi.rotate_right(34) ^ hi.rotate_right(39));
        out[1] = hi;
    }
    cpu.v[rd] = (out[0] as u128) | ((out[1] as u128) << 64);
    true
}

#[inline]
fn sqrdmlah_lane(acc: u64, a: u64, b: u64, esize: u32, is_sub: bool) -> (u64, bool) {
    let sa = sign_ext_lane(a, esize) as i128;
    let sb = sign_ext_lane(b, esize) as i128;
    let sd = sign_ext_lane(acc, esize) as i128;
    let prod2 = 2i128 * sa * sb;
    let round = 1i128 << (esize - 1);
    let sum = if is_sub {
        (sd << esize) - prod2 + round
    } else {
        (sd << esize) + prod2 + round
    };
    let shifted = sum >> esize;
    let min_v = -(1i128 << (esize - 1));
    let max_v = (1i128 << (esize - 1)) - 1;
    let saturated = shifted < min_v || shifted > max_v;
    let sat = shifted.clamp(min_v, max_v) as i64 as u64;
    let res = if esize == 64 {
        sat
    } else {
        sat & ((1u64 << esize) - 1)
    };
    (res, saturated)
}

#[inline]
fn fcmla_pair_f32(a0: f32, a1: f32, b0: f32, b1: f32, d0: f32, d1: f32, rot: u32) -> (f32, f32) {
    match rot & 3 {
        0 => (a0.mul_add(b0, d0), a0.mul_add(b1, d1)),
        1 => ((-a1).mul_add(b1, d0), a1.mul_add(b0, d1)),
        2 => ((-a0).mul_add(b0, d0), (-a0).mul_add(b1, d1)),
        _ => (a1.mul_add(b1, d0), (-a1).mul_add(b0, d1)),
    }
}

#[inline]
fn fcmla_pair_f64(a0: f64, a1: f64, b0: f64, b1: f64, d0: f64, d1: f64, rot: u32) -> (f64, f64) {
    match rot & 3 {
        0 => (a0.mul_add(b0, d0), a0.mul_add(b1, d1)),
        1 => ((-a1).mul_add(b1, d0), a1.mul_add(b0, d1)),
        2 => ((-a0).mul_add(b0, d0), (-a0).mul_add(b1, d1)),
        _ => (a1.mul_add(b1, d0), (-a1).mul_add(b0, d1)),
    }
}

fn exec_advsimd_three_same_extra(cpu: &mut Cpu, insn: u32) {
    let q = ((insn >> 30) & 1) != 0;
    let u = ((insn >> 29) & 1) != 0;
    let size = (insn >> 22) & 3;
    let rm = ((insn >> 16) & 0x1F) as usize;
    let opcode = (insn >> 11) & 0x1F;
    let rn = ((insn >> 5) & 0x1F) as usize;
    let rd = (insn & 0x1F) as usize;
    let mask = if q { u128::MAX } else { u64::MAX as u128 };
    let vn = cpu.v[rn];
    let vm = cpu.v[rm];
    let vd = cpu.v[rd];

    // RDM: SQRDMLAH (U=1, opcode=0b10000) / SQRDMLSH (U=1, opcode=0b10001), size=1(H)/2(S)
    if u && (opcode == 0b10000 || opcode == 0b10001) && (size == 1 || size == 2) {
        let is_sub = opcode == 0b10001;
        let esize = 8u32 << size;
        let lanes = if q { 128 / esize } else { 64 / esize };
        let mut out = 0u128;
        let mut sat_any = false;
        for i in 0..lanes {
            let a = get_lane(vn, esize, i);
            let b = get_lane(vm, esize, i);
            let d = get_lane(vd, esize, i);
            let (res, sat) = sqrdmlah_lane(d, a, b, esize, is_sub);
            sat_any |= sat;
            out = set_lane(out, esize, i, res);
        }
        if sat_any {
            cpu.fpsr |= 1 << 27;
        }
        cpu.v[rd] = out & mask;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // DotProd: SDOT (U=0, size=2, opcode=0b10010) / UDOT (U=1, size=2, opcode=0b10010)
    if size == 2 && opcode == 0b10010 {
        let lanes = if q { 4 } else { 2 };
        let mut out = 0u128;
        for i in 0..lanes {
            let mut acc = get_lane(vd, 32, i) as u32;
            for k in 0..4 {
                let a = get_lane(vn, 8, i * 4 + k);
                let b = get_lane(vm, 8, i * 4 + k);
                let prod = if u {
                    (a as u32).wrapping_mul(b as u32)
                } else {
                    ((a as u8 as i8 as i32).wrapping_mul(b as u8 as i8 as i32)) as u32
                };
                acc = acc.wrapping_add(prod);
            }
            out = set_lane(out, 32, i, acc as u64);
        }
        cpu.v[rd] = out & mask;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // FCMA: FCMLA (U=1, opcode=0b110xx -> rot = opcode[1:0]) & FCADD (U=1, opcode=0b11100/0b11110 -> rot = bit12)
    if u && (opcode & 0b11100) == 0b11000 && matches!(size, 1..=3) {
        let rot = opcode & 3;
        let mut out = 0u128;
        match size {
            1 => {
                let pairs = if q { 4 } else { 2 };
                for i in 0..pairs {
                    let a0 = f16_to_f32(get_lane(vn, 16, i * 2) as u16);
                    let a1 = f16_to_f32(get_lane(vn, 16, i * 2 + 1) as u16);
                    let b0 = f16_to_f32(get_lane(vm, 16, i * 2) as u16);
                    let b1 = f16_to_f32(get_lane(vm, 16, i * 2 + 1) as u16);
                    let d0 = f16_to_f32(get_lane(vd, 16, i * 2) as u16);
                    let d1 = f16_to_f32(get_lane(vd, 16, i * 2 + 1) as u16);
                    let (r0, r1) = fcmla_pair_f32(a0, a1, b0, b1, d0, d1, rot);
                    out = set_lane(out, 16, i * 2, f32_to_f16(r0) as u64);
                    out = set_lane(out, 16, i * 2 + 1, f32_to_f16(r1) as u64);
                }
            }
            2 => {
                let pairs = if q { 2 } else { 1 };
                for i in 0..pairs {
                    let a0 = f32::from_bits(get_lane(vn, 32, i * 2) as u32);
                    let a1 = f32::from_bits(get_lane(vn, 32, i * 2 + 1) as u32);
                    let b0 = f32::from_bits(get_lane(vm, 32, i * 2) as u32);
                    let b1 = f32::from_bits(get_lane(vm, 32, i * 2 + 1) as u32);
                    let d0 = f32::from_bits(get_lane(vd, 32, i * 2) as u32);
                    let d1 = f32::from_bits(get_lane(vd, 32, i * 2 + 1) as u32);
                    let (r0, r1) = fcmla_pair_f32(a0, a1, b0, b1, d0, d1, rot);
                    out = set_lane(out, 32, i * 2, r0.to_bits() as u64);
                    out = set_lane(out, 32, i * 2 + 1, r1.to_bits() as u64);
                }
            }
            3 if q => {
                let a0 = f64::from_bits(get_lane(vn, 64, 0));
                let a1 = f64::from_bits(get_lane(vn, 64, 1));
                let b0 = f64::from_bits(get_lane(vm, 64, 0));
                let b1 = f64::from_bits(get_lane(vm, 64, 1));
                let d0 = f64::from_bits(get_lane(vd, 64, 0));
                let d1 = f64::from_bits(get_lane(vd, 64, 1));
                let (r0, r1) = fcmla_pair_f64(a0, a1, b0, b1, d0, d1, rot);
                out = (r0.to_bits() as u128) | ((r1.to_bits() as u128) << 64);
            }
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        }
        cpu.v[rd] = out & mask;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    if u && (opcode == 0b11100 || opcode == 0b11110) && matches!(size, 1..=3) {
        let rot270 = (opcode & 2) != 0;
        let mut out = 0u128;
        match size {
            1 => {
                let pairs = if q { 4 } else { 2 };
                for i in 0..pairs {
                    let a0 = f16_to_f32(get_lane(vn, 16, i * 2) as u16);
                    let a1 = f16_to_f32(get_lane(vn, 16, i * 2 + 1) as u16);
                    let b0 = f16_to_f32(get_lane(vm, 16, i * 2) as u16);
                    let b1 = f16_to_f32(get_lane(vm, 16, i * 2 + 1) as u16);
                    let (r0, r1) = if rot270 { (a0 + b1, a1 - b0) } else { (a0 - b1, a1 + b0) };
                    out = set_lane(out, 16, i * 2, f32_to_f16(r0) as u64);
                    out = set_lane(out, 16, i * 2 + 1, f32_to_f16(r1) as u64);
                }
            }
            2 => {
                let pairs = if q { 2 } else { 1 };
                for i in 0..pairs {
                    let a0 = f32::from_bits(get_lane(vn, 32, i * 2) as u32);
                    let a1 = f32::from_bits(get_lane(vn, 32, i * 2 + 1) as u32);
                    let b0 = f32::from_bits(get_lane(vm, 32, i * 2) as u32);
                    let b1 = f32::from_bits(get_lane(vm, 32, i * 2 + 1) as u32);
                    let (r0, r1) = if rot270 { (a0 + b1, a1 - b0) } else { (a0 - b1, a1 + b0) };
                    out = set_lane(out, 32, i * 2, r0.to_bits() as u64);
                    out = set_lane(out, 32, i * 2 + 1, r1.to_bits() as u64);
                }
            }
            3 if q => {
                let a0 = f64::from_bits(get_lane(vn, 64, 0));
                let a1 = f64::from_bits(get_lane(vn, 64, 1));
                let b0 = f64::from_bits(get_lane(vm, 64, 0));
                let b1 = f64::from_bits(get_lane(vm, 64, 1));
                let (r0, r1) = if rot270 { (a0 + b1, a1 - b0) } else { (a0 - b1, a1 + b0) };
                out = (r0.to_bits() as u128) | ((r1.to_bits() as u128) << 64);
            }
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        }
        cpu.v[rd] = out & mask;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    undefined_insn(cpu, insn);
}

fn exec_advsimd_three_same_fp16(cpu: &mut Cpu, insn: u32) {
    let q = ((insn >> 30) & 1) != 0;
    let u = ((insn >> 29) & 1) != 0;
    let is_sub_variant = ((insn >> 23) & 1) != 0;
    let rm = ((insn >> 16) & 0x1F) as usize;
    let opc3 = (insn >> 11) & 7;
    let rn = ((insn >> 5) & 0x1F) as usize;
    let rd = (insn & 0x1F) as usize;
    let mask = if q { u128::MAX } else { u64::MAX as u128 };
    let vn = cpu.v[rn] & mask;
    let vm = cpu.v[rm] & mask;
    let lanes = if q { 8u32 } else { 4u32 };

    let is_pairwise = u && ((opc3 == 2 && !is_sub_variant) || opc3 == 6 || opc3 == 0);
    let mut out = 0u128;
    if is_pairwise {
        let half = lanes / 2;
        for i in 0..lanes {
            let (src, idx) = if i < half { (vn, i * 2) } else { (vm, (i - half) * 2) };
            let a = f16_to_f32(get_lane(src, 16, idx) as u16);
            let b = f16_to_f32(get_lane(src, 16, idx + 1) as u16);
            let r = match (is_sub_variant, opc3) {
                (false, 2) => a + b,
                (false, 6) => fp_max_f32(a, b),
                (true, 6) => fp_min_f32(a, b),
                (false, 0) => fp_maxnm_f32(a, b),
                (true, 0) => fp_minnm_f32(a, b),
                _ => {
                    undefined_insn(cpu, insn);
                    return;
                }
            };
            out = set_lane(out, 16, i, f32_to_f16(r) as u64);
        }
        cpu.v[rd] = out & mask;
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    for i in 0..lanes {
        let a = f16_to_f32(get_lane(vn, 16, i) as u16);
        let b = f16_to_f32(get_lane(vm, 16, i) as u16);
        let d = f16_to_f32(get_lane(cpu.v[rd], 16, i) as u16);
        let bits: u16 = match (u, is_sub_variant, opc3) {
            (false, false, 0) => f32_to_f16(fp_maxnm_f32(a, b)),
            (false, true, 0) => f32_to_f16(fp_minnm_f32(a, b)),
            (false, false, 1) => f32_to_f16(a.mul_add(b, d)),
            (false, true, 1) => f32_to_f16((-a).mul_add(b, d)),
            (false, false, 2) => f32_to_f16(a + b),
            (false, true, 2) => f32_to_f16(a - b),
            (true, true, 2) => f32_to_f16((a - b).abs()),
            (true, false, 3) => f32_to_f16(a * b),
            (false, false, 3) => {
                let r = if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                    if a.is_sign_negative() ^ b.is_sign_negative() { -2.0 } else { 2.0 }
                } else {
                    a * b
                };
                f32_to_f16(r)
            }
            (false, false, 4) => if a == b { u16::MAX } else { 0 },
            (true, false, 4) => if a >= b { u16::MAX } else { 0 },
            (true, true, 4) => if a > b { u16::MAX } else { 0 },
            (true, false, 5) => if a.abs() >= b.abs() { u16::MAX } else { 0 },
            (true, true, 5) => if a.abs() > b.abs() { u16::MAX } else { 0 },
            (false, false, 6) => f32_to_f16(fp_max_f32(a, b)),
            (false, true, 6) => f32_to_f16(fp_min_f32(a, b)),
            (true, false, 7) => f32_to_f16(a / b),
            (false, false, 7) => {
                let r = if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                    2.0f32
                } else {
                    2.0f32 - a * b
                };
                f32_to_f16(r)
            }
            (false, true, 7) => {
                let r = if (a == 0.0 && b.is_infinite()) || (a.is_infinite() && b == 0.0) {
                    1.5f32
                } else {
                    (3.0f32 - a * b) * 0.5
                };
                f32_to_f16(r)
            }
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        out = set_lane(out, 16, i, bits as u64);
    }
    cpu.v[rd] = out & mask;
    cpu.pc = cpu.pc.wrapping_add(4);
}

fn exec_advsimd_two_reg_misc_fp16(cpu: &mut Cpu, insn: u32) {
    let q = ((insn >> 30) & 1) != 0;
    let u = ((insn >> 29) & 1) != 0;
    let a_bit = ((insn >> 23) & 1) != 0;
    let opcode = (insn >> 12) & 0x1F;
    let rn = ((insn >> 5) & 0x1F) as usize;
    let rd = (insn & 0x1F) as usize;
    let mask = if q { u128::MAX } else { u64::MAX as u128 };
    let vn = cpu.v[rn] & mask;
    let lanes = if q { 8u32 } else { 4u32 };
    let mut out = 0u128;

    for i in 0..lanes {
        let bits = get_lane(vn, 16, i) as u16;
        let f = f16_to_f32(bits);
        let r: u16 = match (u, a_bit, opcode) {
            (false, true, 0b01111) => bits & 0x7FFF,               // FABS
            (true, true, 0b01111) => bits ^ 0x8000,                // FNEG
            (true, true, 0b11111) => f32_to_f16(f.sqrt()),         // FSQRT
            (false, false, 0b11000) => f32_to_f16(f.round_ties_even()), // FRINTN
            (false, false, 0b11001) => f32_to_f16(f.floor()),           // FRINTM
            (false, true, 0b11000) => f32_to_f16(f.ceil()),             // FRINTP
            (false, true, 0b11001) => f32_to_f16(f.trunc()),            // FRINTZ
            (true, false, 0b11000) => f32_to_f16(f.round()),            // FRINTA
            (true, false, 0b11001) | (true, true, 0b11001) => {
                f32_to_f16(f.round_ties_even())
            }
            (false, false, 0b11101) => f32_to_f16((bits as i16) as f32), // SCVTF
            (true, false, 0b11101) => f32_to_f16(bits as f32),           // UCVTF
            (false, true, 0b11101) => f32_to_f16(1.0f32 / f),            // FRECPE
            (true, true, 0b11101) => f32_to_f16(1.0f32 / f.sqrt()),      // FRSQRTE
            (unsigned, false, 0b11010) => float_to_int16(f.round_ties_even(), unsigned),
            (unsigned, true, 0b11010) => float_to_int16(f.ceil(), unsigned),
            (unsigned, false, 0b11011) => float_to_int16(f.floor(), unsigned),
            (unsigned, true, 0b11011) => float_to_int16(f.trunc(), unsigned),
            (unsigned, false, 0b11100) => float_to_int16(f.round(), unsigned),
            (false, true, 0b01100) => if f > 0.0 { u16::MAX } else { 0 },
            (false, true, 0b01101) => if f == 0.0 { u16::MAX } else { 0 },
            (false, true, 0b01110) => if f < 0.0 { u16::MAX } else { 0 },
            (true, true, 0b01100) => if f >= 0.0 { u16::MAX } else { 0 },
            (true, true, 0b01101) => if f <= 0.0 { u16::MAX } else { 0 },
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        out = set_lane(out, 16, i, r as u64);
    }
    cpu.v[rd] = out & mask;
    cpu.pc = cpu.pc.wrapping_add(4);
}

#[inline]
fn sat_signed(val: i128, bits: u32) -> (u64, bool) {
    let min_v = -(1i128 << (bits - 1));
    let max_v = (1i128 << (bits - 1)) - 1;
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    if val < min_v {
        ((min_v as i64 as u64) & mask, true)
    } else if val > max_v {
        ((max_v as i64 as u64) & mask, true)
    } else {
        ((val as i64 as u64) & mask, false)
    }
}

#[inline]
fn sat_unsigned(val: i128, bits: u32) -> (u64, bool) {
    let max_v = if bits == 64 {
        u64::MAX as i128
    } else {
        (1i128 << bits) - 1
    };
    if val < 0 {
        (0, true)
    } else if val > max_v {
        (max_v as u64, true)
    } else {
        (val as u64, false)
    }
}

#[inline]
fn rshr_signed(a: u64, shift: u32, esize: u32) -> u64 {
    let sa = sign_ext_lane(a, esize) as i128;
    let r = (sa + (1i128 << (shift - 1))) >> shift;
    r as i64 as u64
}

#[inline]
fn rshr_unsigned(a: u64, shift: u32, esize: u32) -> u64 {
    let _ = esize;
    (((a as u128) + (1u128 << (shift - 1))) >> shift) as u64
}

#[inline]
fn sqdmulh_lane(a: u64, b: u64, esize: u32, rounding: bool) -> (u64, bool) {
    let sa = sign_ext_lane(a, esize) as i128;
    let sb = sign_ext_lane(b, esize) as i128;
    let mut prod = 2i128 * sa * sb;
    if rounding {
        prod += 1i128 << (esize - 1);
    }
    sat_signed(prod >> esize, esize)
}

#[inline]
fn var_shift_lane(
    a: u64,
    sh: i8,
    esize: u32,
    unsigned: bool,
    rounding: bool,
    saturating: bool,
) -> (u64, bool) {
    let lane_mask = if esize == 64 { u64::MAX } else { (1u64 << esize) - 1 };
    if sh >= 0 {
        let lsh = sh as u32;
        if !saturating {
            let v = if lsh >= esize { 0 } else { a.wrapping_shl(lsh) };
            (v & lane_mask, false)
        } else if unsigned {
            if a == 0 {
                (0, false)
            } else if lsh >= esize {
                (lane_mask, true)
            } else {
                sat_unsigned((a as i128) << lsh, esize)
            }
        } else {
            let sa = sign_ext_lane(a, esize) as i128;
            if sa == 0 {
                (0, false)
            } else if lsh >= esize {
                let min_v = (-(1i128 << (esize - 1)) as i64 as u64) & lane_mask;
                let max_v = (((1i128 << (esize - 1)) - 1) as i64 as u64) & lane_mask;
                (if sa > 0 { max_v } else { min_v }, true)
            } else {
                sat_signed(sa << lsh, esize)
            }
        }
    } else {
        let rsh = (-(sh as i32)) as u32;
        if unsigned {
            if rsh > esize {
                (0, false)
            } else if rsh == esize {
                let v = if rounding { (a >> (esize - 1)) & 1 } else { 0 };
                (v, false)
            } else {
                let round_add = if rounding { 1u128 << (rsh - 1) } else { 0 };
                let v = (((a as u128) + round_add) >> rsh) as u64;
                (v & lane_mask, false)
            }
        } else {
            let sa = sign_ext_lane(a, esize) as i128;
            if rsh >= esize {
                let v = if rounding {
                    0
                } else if sa < 0 {
                    lane_mask
                } else {
                    0
                };
                (v, false)
            } else {
                let round_add = if rounding { 1i128 << (rsh - 1) } else { 0 };
                let v = ((sa + round_add) >> rsh) as i64 as u64;
                (v & lane_mask, false)
            }
        }
    }
}

#[inline]
fn float_to_int16(x: f32, unsigned: bool) -> u16 {
    if x.is_nan() {
        return 0;
    }
    if unsigned {
        if x <= 0.0 {
            0
        } else if x >= u16::MAX as f32 {
            u16::MAX
        } else {
            x as u16
        }
    } else if x >= i16::MAX as f32 {
        i16::MAX as u16
    } else if x <= i16::MIN as f32 {
        i16::MIN as u16
    } else {
        (x as i16) as u16
    }
}
