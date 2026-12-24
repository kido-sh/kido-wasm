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
// Advanced SIMD (NEON) — Essential 64/128-bit vector ops for Darwin & XNU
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

    // 0b. Cryptographic SHA-256 two-register: SHA256SU0 Vd.4S, Vn.4S (0x5E28_2800)
    if (insn & 0xFFFF_FC00) == 0x5E28_2800 {
        cpu.v[rd] = sha256_su0(cpu.v[rd], cpu.v[rn]);
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }

    // 0c. Cryptographic SHA-256 three-register: SHA256H / SHA256H2 / SHA256SU1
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

    // 1. AdvSIMD modified immediate (MOVI / MVNI / ORR / BIC / FMOV): [31]=0, [28:19]=0111100000
    if (insn & 0x9FF8_0000) == 0x0F00_0000 && ((insn >> 10) & 1) == 1 {
        let op = u;
        let abc = (insn >> 16) & 7;
        let cmode = (insn >> 12) & 0xF;
        let defgh = (insn >> 5) & 0x1F;
        let imm8 = ((abc << 5) | defgh) as u64;

        let val64: u64 = match (op, cmode) {
            // MOVI / ORR 32-bit shifted left
            (false, 0x0) | (false, 0x1) | (false, 0x2) | (false, 0x3)
            | (false, 0x4) | (false, 0x5) | (false, 0x6) | (false, 0x7) => {
                let shift = ((cmode >> 1) & 3) * 8;
                let w = (imm8 as u32) << shift;
                ((w as u64) << 32) | (w as u64)
            }
            // MOVI / ORR 16-bit
            (false, 0x8) | (false, 0x9) | (false, 0xA) | (false, 0xB) => {
                let shift = ((cmode >> 1) & 1) * 8;
                let h = ((imm8 as u16) << shift) as u64;
                h | (h << 16) | (h << 32) | (h << 48)
            }
            // MOVI 32-bit shifting ones
            (false, 0xC) => {
                let w = ((imm8 as u32) << 8) | 0xFF;
                ((w as u64) << 32) | (w as u64)
            }
            (false, 0xD) => {
                let w = ((imm8 as u32) << 16) | 0xFFFF;
                ((w as u64) << 32) | (w as u64)
            }
            // MOVI 8-bit replicated
            (false, 0xE) => imm8 * 0x0101_0101_0101_0101,
            // FMOV 32-bit vector
            (false, 0xF) => {
                let w = vfp_expand_imm_f32(imm8 as u32).to_bits() as u64;
                (w << 32) | w
            }
            // MVNI / BIC 32-bit
            (true, 0x0) | (true, 0x1) | (true, 0x2) | (true, 0x3)
            | (true, 0x4) | (true, 0x5) | (true, 0x6) | (true, 0x7) => {
                let shift = ((cmode >> 1) & 3) * 8;
                let w = !((imm8 as u32) << shift);
                ((w as u64) << 32) | (w as u64)
            }
            // MVNI / BIC 16-bit
            (true, 0x8) | (true, 0x9) | (true, 0xA) | (true, 0xB) => {
                let shift = ((cmode >> 1) & 1) * 8;
                let h = (!((imm8 as u16) << shift)) as u64;
                h | (h << 16) | (h << 32) | (h << 48)
            }
            // MVNI 32-bit shifting ones
            (true, 0xC) => {
                let w = !(((imm8 as u32) << 8) | 0xFF);
                ((w as u64) << 32) | (w as u64)
            }
            (true, 0xD) => {
                let w = !(((imm8 as u32) << 16) | 0xFFFF);
                ((w as u64) << 32) | (w as u64)
            }
            // MOVI 64-bit bytemask (op=1, cmode=1110) — used constantly for MOVI Vd.2D, #0!
            (true, 0xE) => {
                let mut v = 0u64;
                for i in 0..8 {
                    if ((imm8 >> i) & 1) != 0 {
                        v |= 0xFFu64 << (i * 8);
                    }
                }
                v
            }
            // FMOV 64-bit vector (op=1, cmode=1111, Q=1)
            (true, 0xF) => vfp_expand_imm_f64(imm8 as u32).to_bits(),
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

    // 11. AdvSIMD Scalar Three Same / Pairwise (e.g. ADDP Dd, Vn.2D): 0 1 U 11110 size 1 Rm opcode 1 Rn Rd
    if (insn & 0xDF20_0400) == 0x5E20_0400 {
        let size = (insn >> 22) & 3;
        let rm = ((insn >> 16) & 0x1F) as usize;
        let opcode = (insn >> 11) & 0x1F;
        // Scalar FABD: U=1, size=0b10 (S) or 0b11 (D), opcode=0b11010
        if u && opcode == 0b11010 && (size == 2 || size == 3) {
            let res: u64 = if size == 2 {
                let a = f32::from_bits(cpu.v[rn] as u32);
                let b = f32::from_bits(cpu.v[rm] as u32);
                (a - b).abs().to_bits() as u64
            } else {
                let a = f64::from_bits(cpu.v[rn] as u64);
                let b = f64::from_bits(cpu.v[rm] as u64);
                (a - b).abs().to_bits()
            };
            cpu.v[rd] = res as u128;
            cpu.pc = cpu.pc.wrapping_add(4);
            return;
        }
        if size == 3 {
            let a = cpu.v[rn] as u64;
            let b = cpu.v[rm] as u64;
            let res = match (u, opcode) {
                (false, 0b10000) => a.wrapping_add(b), // ADD Dd, Dn, Dm
                (true, 0b10000) => a.wrapping_sub(b),  // SUB Dd, Dn, Dm
                (true, 0b10001) => if a == b { u64::MAX } else { 0 }, // CMEQ
                (false, 0b00110) => if (a as i64) > (b as i64) { u64::MAX } else { 0 },  // CMGT
                (false, 0b00111) => if (a as i64) >= (b as i64) { u64::MAX } else { 0 }, // CMGE
                (true, 0b00110) => if a > b { u64::MAX } else { 0 },  // CMHI
                (true, 0b00111) => if a >= b { u64::MAX } else { 0 }, // CMHS
                (false, 0b10001) => if (a & b) != 0 { u64::MAX } else { 0 }, // CMTST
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
        if (immh & 8) != 0 {
            let val = cpu.v[rn] as u64;
            let shift_right = 128 - ((immh << 3) | immb);
            let shift_left = ((immh << 3) | immb) - 64;
            let res = match (u, opcode) {
                (false, 0b00000) => ((val as i64) >> shift_right) as u64, // SSHR D
                (true, 0b00000) => val >> shift_right,                    // USHR D
                (false, 0b01010) => val << shift_left,                    // SHL D
                (true, 0b01010) => {
                    // SLI D
                    let mask = u64::MAX << shift_left;
                    ((cpu.v[rd] as u64) & !mask) | (val << shift_left)
                }
                (true, 0b01000) => {
                    // SRI D
                    let mask = u64::MAX >> shift_right;
                    ((cpu.v[rd] as u64) & !mask) | (val >> shift_right)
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
                    (false, false, 0b11111) => (2.0f32 - a * b).to_bits(),   // FRECPS
                    (false, true, 0b11111) => ((3.0f32 - a * b) * 0.5).to_bits(), // FRSQRTS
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
                    (false, false, 0b11111) => (2.0f64 - a * b).to_bits(),
                    (false, true, 0b11111) => ((3.0f64 - a * b) * 0.5).to_bits(),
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
    for i in 0..lanes {
        let a = get_lane(vn, esize, i);
        let b = get_lane(vm, esize, i);
        let d = get_lane(cpu.v[rd], esize, i);
        let r = match (u, opcode) {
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
            (false, 0b10011) => a.wrapping_mul(b), // MUL
            (false, 0b10010) => d.wrapping_add(a.wrapping_mul(b)), // MLA
            (true, 0b10010) => d.wrapping_sub(a.wrapping_mul(b)),  // MLS
            (false, 0b01000) => {
                // SSHL (signed variable shift by signed low byte of b)
                let sh = (b as u8) as i8;
                if sh >= 0 {
                    if (sh as u32) >= esize { 0 } else { a.wrapping_shl(sh as u32) }
                } else {
                    let rsh = (-(sh as i32)) as u32;
                    let sa = sign_ext_lane(a, esize);
                    if rsh >= esize { if sa < 0 { lane_mask } else { 0 } } else { (sa >> rsh) as u64 }
                }
            }
            (true, 0b01000) => {
                // USHL
                let sh = (b as u8) as i8;
                if sh >= 0 {
                    if (sh as u32) >= esize { 0 } else { a.wrapping_shl(sh as u32) }
                } else {
                    let rsh = (-(sh as i32)) as u32;
                    if rsh >= esize { 0 } else { a >> rsh }
                }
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
    let esize = 8u32 << size;
    let dst_esize = esize * 2;
    let count = 64 / esize;
    let base = if q { count } else { 0 };
    let vn = cpu.v[rn];
    let vm = cpu.v[rm];
    let vd = cpu.v[rd];
    let mut out = 0u128;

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
            0b1010 => d_wide.wrapping_sub(a_narrow.wrapping_mul(b_narrow) as u64), // SMLSL / UMLSL
            0b1100 => a_narrow.wrapping_mul(b_narrow) as u64, // SMULL / UMULL
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        out = set_lane(out, dst_esize, i, r);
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
        // XTN / XTN2 (U=0, opcode=0b10010): narrow 2*esize lanes into esize lanes
        (false, _, 0b10010) if size < 3 => {
            let dst_esize = 8u32 << size;
            let src_esize = dst_esize * 2;
            let count = 128 / src_esize;
            let mut res = if q { cpu.v[rd] & (u64::MAX as u128) } else { 0u128 };
            let base = if q { count } else { 0 };
            for i in 0..count {
                let v = get_lane(cpu.v[rn], src_esize, i);
                res = set_lane(res, dst_esize, base + i, v);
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
                        (unsigned, true, 0b11010) => float_to_int((f as f64).floor(), false, unsigned),
                        (unsigned, false, 0b11011) => float_to_int((f as f64).ceil(), false, unsigned),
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
                        (unsigned, true, 0b11010) => float_to_int(f.floor(), true, unsigned),
                        (unsigned, false, 0b11011) => float_to_int(f.ceil(), true, unsigned),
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

    for i in 0..lanes {
        let a = get_lane(vn, esize, i);
        let sa = sign_ext_lane(a, esize);
        let r = match (u, opcode) {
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

    cpu.v[rd] = out & mask;
    cpu.pc = cpu.pc.wrapping_add(4);
}

fn exec_advsimd_scalar_two_reg_misc(cpu: &mut Cpu, insn: u32) {
    let u = ((insn >> 29) & 1) != 0;
    let size = (insn >> 22) & 3;
    let opcode = (insn >> 12) & 0x1F;
    let rn = ((insn >> 5) & 0x1F) as usize;
    let rd = (insn & 0x1F) as usize;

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
            (unsigned, true, 0b11010) => float_to_int((f as f64).floor(), false, unsigned),
            (unsigned, false, 0b11011) => float_to_int((f as f64).ceil(), false, unsigned),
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
            (unsigned, true, 0b11010) => float_to_int(f.floor(), true, unsigned),
            (unsigned, false, 0b11011) => float_to_int(f.ceil(), true, unsigned),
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

    // Floating-point vector x element: FMUL, FMULX, FMLA, FMLS (size=2 for 2S/4S, size=3 Q=1 for 2D)
    if matches!(opcode, 0b0001 | 0b0101 | 0b1001) {
        if size == 2 {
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

    let res: u64 = if size == 2 {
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

    // SHRN / SHRN2 / RSHRN / RSHRN2 (narrowing shift right): u=0, opcode=10000 or 10001
    if !u && (opcode == 0b10000 || opcode == 0b10001) {
        let round = opcode == 0b10001;
        let src_esize = esize * 2;
        let src_lanes = 128 / src_esize;
        let narrow_shift = src_esize - immhb;
        let mut res = if q { vd & (u64::MAX as u128) } else { 0u128 };
        let base_lane = if q { src_lanes } else { 0 };
        for i in 0..src_lanes {
            let mut v = get_lane(vn, src_esize, i);
            if round && narrow_shift > 0 {
                v = v.wrapping_add(1u64 << (narrow_shift - 1));
            }
            res = set_lane(res, esize, base_lane + i, v >> narrow_shift);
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

    for i in 0..lanes {
        let a = get_lane(vn, esize, i);
        let d = get_lane(vd, esize, i);
        let r = match (u, opcode) {
            (false, 0b00000) => (sign_ext_lane(a, esize) >> shift_right) as u64, // SSHR
            (true, 0b00000) => a >> shift_right,                                  // USHR
            (false, 0b00010) => d.wrapping_add((sign_ext_lane(a, esize) >> shift_right) as u64), // SSRA
            (true, 0b00010) => d.wrapping_add(a >> shift_right),                  // USRA
            (false, 0b01010) => a.wrapping_shl(shift_left),                       // SHL
            (true, 0b01010) => {
                // SLI
                let lmask = if esize == 64 { u64::MAX } else { (1u64 << esize) - 1 };
                let insert_mask = (lmask << shift_left) & lmask;
                (d & !insert_mask) | ((a << shift_left) & insert_mask)
            }
            (true, 0b01000) => {
                // SRI
                let lmask = if esize == 64 { u64::MAX } else { (1u64 << esize) - 1 };
                let insert_mask = lmask >> shift_right;
                (d & !insert_mask) | ((a >> shift_right) & insert_mask)
            }
            _ => {
                undefined_insn(cpu, insn);
                return;
            }
        };
        out = set_lane(out, esize, i, r);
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
