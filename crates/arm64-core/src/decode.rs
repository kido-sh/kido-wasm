//! AArch64 bitfield, immediate, shift, extend, and CRC32 decoding helpers.

#[inline(always)]
pub fn sign_extend(val: u64, bits: u32) -> u64 {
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

#[inline(always)]
pub fn shift_reg(val: u64, shift_type: u32, amount: u32, is_64: bool) -> u64 {
    if is_64 {
        let s = amount & 63;
        match shift_type {
            0 => val.wrapping_shl(s),
            1 => val.wrapping_shr(s),
            2 => ((val as i64).wrapping_shr(s)) as u64,
            _ => val.rotate_right(s),
        }
    } else {
        let v = val as u32;
        let s = amount & 31;
        let res = match shift_type {
            0 => v.wrapping_shl(s),
            1 => v.wrapping_shr(s),
            2 => ((v as i32).wrapping_shr(s)) as u32,
            _ => v.rotate_right(s),
        };
        res as u64
    }
}

#[inline(always)]
pub fn extend_reg(val: u64, option: u32, shift: u32, is_64: bool) -> u64 {
    let extended: u64 = match option {
        0 => (val as u8) as u64,              // UXTB
        1 => (val as u16) as u64,             // UXTH
        2 => (val as u32) as u64,             // UXTW
        3 => val,                             // UXTX
        4 => (val as u8 as i8) as i64 as u64, // SXTB
        5 => (val as u16 as i16) as i64 as u64, // SXTH
        6 => (val as u32 as i32) as i64 as u64, // SXTW
        _ => val,                             // SXTX
    };
    let shifted = extended.wrapping_shl(shift);
    if is_64 {
        shifted
    } else {
        (shifted as u32) as u64
    }
}

#[inline(always)]
pub fn add_with_carry_64(x: u64, y: u64, carry_in: bool) -> (u64, bool, bool, bool, bool) {
    let sum = (x as u128) + (y as u128) + (carry_in as u128);
    let res = sum as u64;
    let n = (res >> 63) != 0;
    let z = res == 0;
    let c = (sum >> 64) != 0;
    let v = (((!(x ^ y)) & (x ^ res)) >> 63) != 0;
    (res, n, z, c, v)
}

#[inline(always)]
pub fn add_with_carry_32(x: u32, y: u32, carry_in: bool) -> (u32, bool, bool, bool, bool) {
    let sum = (x as u64) + (y as u64) + (carry_in as u64);
    let res = sum as u32;
    let n = (res >> 31) != 0;
    let z = res == 0;
    let c = (sum >> 32) != 0;
    let v = (((!(x ^ y)) & (x ^ res)) >> 31) != 0;
    (res, n, z, c, v)
}

pub fn crc32_update(mut acc: u32, val: u64, bytes: usize, castagnoli: bool) -> u32 {
    let poly: u32 = if castagnoli { 0x82F6_3B78 } else { 0xEDB8_8320 };
    for i in 0..bytes {
        let byte = ((val >> (i * 8)) & 0xFF) as u32;
        acc ^= byte;
        for _ in 0..8 {
            if (acc & 1) != 0 {
                acc = (acc >> 1) ^ poly;
            } else {
                acc >>= 1;
            }
        }
    }
    acc
}

/// ARMv8-A `VFPExpandImm` for 8-bit immediate to f32 / f64.
pub fn vfp_expand_imm_f32(imm8: u32) -> f32 {
    let sign = (imm8 >> 7) & 1;
    let exp_b = (imm8 >> 6) & 1;
    let exp_rest = (imm8 >> 4) & 3;
    let mant = imm8 & 0xF;
    let exp = ((exp_b ^ 1) << 7) | (if exp_b != 0 { 0x1F << 2 } else { 0 }) | exp_rest;
    let bits = (sign << 31) | (exp << 23) | (mant << 19);
    f32::from_bits(bits)
}

pub fn vfp_expand_imm_f64(imm8: u32) -> f64 {
    let sign = ((imm8 >> 7) & 1) as u64;
    let exp_b = ((imm8 >> 6) & 1) as u64;
    let exp_rest = ((imm8 >> 4) & 3) as u64;
    let mant = (imm8 & 0xF) as u64;
    let exp = ((exp_b ^ 1) << 10) | (if exp_b != 0 { 0xFF << 2 } else { 0 }) | exp_rest;
    let bits = (sign << 63) | (exp << 52) | (mant << 48);
    f64::from_bits(bits)
}
