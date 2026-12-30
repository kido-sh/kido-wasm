//! Zero-dependency AArch64 immediate, bitmask, and VFP immediate decoding helpers.

#[inline(always)]
pub const fn sign_extend(val: u64, bits: u32) -> u64 {
    let shift = 64 - bits;
    (((val << shift) as i64) >> shift) as u64
}

/// ARMv8-A `DecodeBitMasks(N, imms, immr, immediate)` -> `Some((wmask, tmask))`.
#[inline]
pub fn decode_bitmasks(n: u32, imms: u32, immr: u32, immediate: bool) -> Option<(u64, u64)> {
    let combined = ((n & 1) << 6) | (!imms & 0x3F);
    if combined == 0 {
        return None;
    }
    let len = 31 - combined.leading_zeros();
    if len < 1 {
        return None;
    }
    let levels = (1u32 << len) - 1;
    if immediate && (imms & levels) == levels {
        return None;
    }
    let s = imms & levels;
    let r = immr & levels;
    let diff = s.wrapping_sub(r) & levels;
    let esize = 1u32 << len;

    let welem = if s + 1 == 64 {
        u64::MAX
    } else {
        (1u64 << (s + 1)) - 1
    };
    let telem = if diff + 1 == 64 {
        u64::MAX
    } else {
        (1u64 << (diff + 1)) - 1
    };

    let w_rot = ror_n(welem, r, esize);
    Some((replicate(w_rot, esize), replicate(telem, esize)))
}

#[inline(always)]
pub fn ror_n(val: u64, shift: u32, width: u32) -> u64 {
    if width == 64 {
        val.rotate_right(shift & 63)
    } else {
        let mask = (1u64 << width) - 1;
        let v = val & mask;
        let s = shift % width;
        if s == 0 {
            v
        } else {
            ((v >> s) | (v << (width - s))) & mask
        }
    }
}

#[inline(always)]
fn replicate(mut pattern: u64, mut esize: u32) -> u64 {
    while esize < 64 {
        pattern |= pattern << esize;
        esize <<= 1;
    }
    pattern
}

/// ARMv8-A `VFPExpandImm` for 8-bit immediate to f32 bits.
#[inline]
pub const fn vfp_expand_imm_f32_bits(imm8: u32) -> u32 {
    let sign = (imm8 >> 7) & 1;
    let exp_b = (imm8 >> 6) & 1;
    let exp_rest = (imm8 >> 4) & 3;
    let mant = imm8 & 0xF;
    let exp = ((exp_b ^ 1) << 7) | (if exp_b != 0 { 0x1F << 2 } else { 0 }) | exp_rest;
    (sign << 31) | (exp << 23) | (mant << 19)
}

/// ARMv8-A `VFPExpandImm` for 8-bit immediate to f16 bits.
#[inline]
pub const fn vfp_expand_imm_f16_bits(imm8: u32) -> u16 {
    let sign = ((imm8 >> 7) & 1) as u16;
    let exp_b = (imm8 >> 6) & 1;
    let exp_rest = (imm8 >> 4) & 3;
    let mant = (imm8 & 0xF) as u16;
    let exp = (((exp_b ^ 1) << 4) | (if exp_b != 0 { 0x3 << 2 } else { 0 }) | exp_rest) as u16;
    (sign << 15) | (exp << 10) | (mant << 6)
}

/// ARMv8-A `VFPExpandImm` for 8-bit immediate to f64 bits.
#[inline]
pub const fn vfp_expand_imm_f64_bits(imm8: u32) -> u64 {
    let sign = ((imm8 >> 7) & 1) as u64;
    let exp_b = ((imm8 >> 6) & 1) as u64;
    let exp_rest = ((imm8 >> 4) & 3) as u64;
    let mant = (imm8 & 0xF) as u64;
    let exp = ((exp_b ^ 1) << 10) | (if exp_b != 0 { 0xFF << 2 } else { 0 }) | exp_rest;
    (sign << 63) | (exp << 52) | (mant << 48)
}

/// Decode AdvSIMD modified immediate (MOVI / MVNI / ORR / BIC / FMOV) into a 128-bit constant.
pub fn decode_advsimd_mod_imm(q: bool, op: bool, cmode: u32, o2: bool, imm8: u64) -> Option<u128> {
    if (o2 && (op || cmode != 0xF)) || (op && cmode == 0xF && !q) {
        return None;
    }
    let val64: u64 = match (op, cmode, o2) {
        (false, 0x0..=0x7, false) => {
            let shift = ((cmode >> 1) & 3) * 8;
            let w = (imm8 as u32) << shift;
            ((w as u64) << 32) | (w as u64)
        }
        (false, 0x8..=0xB, false) => {
            let shift = ((cmode >> 1) & 1) * 8;
            let h = ((imm8 as u16) << shift) as u64;
            h | (h << 16) | (h << 32) | (h << 48)
        }
        (false, 0xC, false) => {
            let w = ((imm8 as u32) << 8) | 0xFF;
            ((w as u64) << 32) | (w as u64)
        }
        (false, 0xD, false) => {
            let w = ((imm8 as u32) << 16) | 0xFFFF;
            ((w as u64) << 32) | (w as u64)
        }
        (false, 0xE, false) => imm8.wrapping_mul(0x0101_0101_0101_0101),
        (false, 0xF, false) => {
            let w = vfp_expand_imm_f32_bits(imm8 as u32) as u64;
            (w << 32) | w
        }
        (false, 0xF, true) => {
            let h = vfp_expand_imm_f16_bits(imm8 as u32) as u64;
            h | (h << 16) | (h << 32) | (h << 48)
        }
        (true, 0x0..=0x7, false) => {
            let shift = ((cmode >> 1) & 3) * 8;
            let w = !((imm8 as u32) << shift);
            ((w as u64) << 32) | (w as u64)
        }
        (true, 0x8..=0xB, false) => {
            let shift = ((cmode >> 1) & 1) * 8;
            let h = (!((imm8 as u16) << shift)) as u64;
            h | (h << 16) | (h << 32) | (h << 48)
        }
        (true, 0xC, false) => {
            let w = !(((imm8 as u32) << 8) | 0xFF);
            ((w as u64) << 32) | (w as u64)
        }
        (true, 0xD, false) => {
            let w = !(((imm8 as u32) << 16) | 0xFFFF);
            ((w as u64) << 32) | (w as u64)
        }
        (true, 0xE, false) => {
            let mut v = 0u64;
            let mut i = 0;
            while i < 8 {
                if ((imm8 >> i) & 1) != 0 {
                    v |= 0xFFu64 << (i * 8);
                }
                i += 1;
            }
            v
        }
        (true, 0xF, false) => vfp_expand_imm_f64_bits(imm8 as u32),
        _ => return None,
    };

    Some(if q {
        (val64 as u128) | ((val64 as u128) << 64)
    } else {
        val64 as u128
    })
}
