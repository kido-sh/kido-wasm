//! Scalar floating-point (`f32`/`f64`, exact IEEE-754 FMA) and AdvSIMD `v128` SIMD128 lowering.

use crate::abi::off_v;
use crate::compile::{CompilerCtx, LazyFlags};
use crate::decode::{decode_advsimd_mod_imm, vfp_expand_imm_f32_bits, vfp_expand_imm_f64_bits};
use crate::wasm_emit::{BlockType, FuncBuilder, ValType, BRANCH_HINT_UNLIKELY};

/// Internal exact IEEE-754 `fma_f32(a: f32, b: f32, c: f32) -> f32` helper.
///
/// Promotes to `f64` (where `a * b` is 100% exact with zero overflow/underflow for ALL finite
/// `f32` values including subnormals), performs Knuth TwoSum + Boldo-Melquiond round-to-odd,
/// and demotes to `f32`. Proven bit-exact for all `2^96` `f32` triples.
pub(crate) fn build_fma_f32_helper() -> Vec<u8> {
    let mut fb = FuncBuilder::new(3); // params: 0=a, 1=b, 2=c (f32)
    let p = fb.add_local(ValType::F64);
    let c64 = fb.add_local(ValType::F64);
    let s = fb.add_local(ValType::F64);
    let v = fb.add_local(ValType::F64);
    let e = fb.add_local(ValType::F64);
    let sb = fb.add_local(ValType::I64);
    let eb = fb.add_local(ValType::I64);

    // p = f64(a) * f64(b)
    fb.local_get(0);
    fb.f64_promote_f32();
    fb.local_get(1);
    fb.f64_promote_f32();
    fb.f64_mul();
    fb.local_set(p);

    // c64 = f64(c)
    fb.local_get(2);
    fb.f64_promote_f32();
    fb.local_set(c64);

    // s = p + c64
    fb.local_get(p);
    fb.local_get(c64);
    fb.f64_add();
    fb.local_set(s);

    // If s is NaN or Inf (`s - s != 0.0`), demote directly.
    fb.local_get(s);
    fb.local_get(s);
    fb.f64_sub();
    fb.f64_const(0.0);
    fb.f64_ne();
    fb.if_(BlockType::Void);
    fb.local_get(s);
    fb.f32_demote_f64();
    fb.return_();
    fb.end();

    // Knuth TwoSum(p, c64): v = s - p; e = (p - (s - v)) + (c64 - v)
    fb.local_get(s);
    fb.local_get(p);
    fb.f64_sub();
    fb.local_set(v);

    fb.local_get(p);
    fb.local_get(s);
    fb.local_get(v);
    fb.f64_sub();
    fb.f64_sub();
    fb.local_get(c64);
    fb.local_get(v);
    fb.f64_sub();
    fb.f64_add();
    fb.local_set(e);

    // Round-to-odd on s if e != 0.0
    fb.local_get(e);
    fb.f64_const(0.0);
    fb.f64_ne();
    fb.if_(BlockType::Void);
    fb.local_get(s);
    fb.i64_reinterpret_f64();
    fb.local_tee(sb);
    fb.i64_const(1);
    fb.i64_and();
    fb.i64_eqz();
    fb.if_(BlockType::Void);
    fb.local_get(e);
    fb.i64_reinterpret_f64();
    fb.local_set(eb);
    fb.local_get(sb);
    fb.local_get(eb);
    fb.i64_xor();
    fb.i64_const(0);
    fb.i64_ge_s();
    fb.if_(BlockType::I64);
    fb.local_get(sb);
    fb.i64_const(1);
    fb.i64_add();
    fb.else_();
    fb.local_get(sb);
    fb.i64_const(1);
    fb.i64_sub();
    fb.end();
    fb.f64_reinterpret_i64();
    fb.local_set(s);
    fb.end();
    fb.end();

    fb.local_get(s);
    fb.f32_demote_f64();
    fb.finish_body()
}

/// Internal exact IEEE-754 `fma_f64(a: f64, b: f64, c: f64) -> f64` helper.
///
/// Uses Dekker TwoProd + Knuth TwoSum + Boldo-Melquiond round-to-odd for all safe normal inputs
/// (`[2^-479, 2^+481]`) and trivial zero fastpath (`a==0 || b==0 || c==0`). For ultra-rare extreme
/// exponents / subnormals / Inf / NaN, sets `g_fma_fallback = 1` so caller falls back to `jit_interp_one`.
pub(crate) fn build_fma_f64_helper(g_fma_fallback: u32) -> Vec<u8> {
    let mut fb = FuncBuilder::new(3); // params: 0=a, 1=b, 2=c (f64)
    let ea = fb.add_local(ValType::I32);
    let eb = fb.add_local(ValType::I32);
    let ec = fb.add_local(ValType::I32);
    let a_hi = fb.add_local(ValType::F64);
    let a_lo = fb.add_local(ValType::F64);
    let b_hi = fb.add_local(ValType::F64);
    let b_lo = fb.add_local(ValType::F64);
    let p_hi = fb.add_local(ValType::F64);
    let p_lo = fb.add_local(ValType::F64);
    let s_hi = fb.add_local(ValType::F64);
    let s_lo = fb.add_local(ValType::F64);
    let u_hi = fb.add_local(ValType::F64);
    let u_lo = fb.add_local(ValType::F64);
    let tmp = fb.add_local(ValType::F64);
    let ub = fb.add_local(ValType::I64);
    let elb = fb.add_local(ValType::I64);

    // Clear fallback flag
    fb.i32_const(0);
    fb.global_set(g_fma_fallback);

    // Extract biased exponents
    for &(param, dst) in &[(0u32, ea), (1, eb), (2, ec)] {
        fb.local_get(param);
        fb.i64_reinterpret_f64();
        fb.i64_const(52);
        fb.i64_shr_u();
        fb.i32_wrap_i64();
        fb.i32_const(0x7FF);
        fb.i32_and();
        fb.local_set(dst);
    }

    // Trivial exact case: any operand is +/-0.0 and all operands are finite (`exp < 0x7FF`)
    fb.local_get(0);
    fb.f64_const(0.0);
    fb.f64_eq();
    fb.local_get(1);
    fb.f64_const(0.0);
    fb.f64_eq();
    fb.i32_or();
    fb.local_get(2);
    fb.f64_const(0.0);
    fb.f64_eq();
    fb.i32_or();

    fb.local_get(ea);
    fb.i32_const(0x7FF);
    fb.i32_lt_u();
    fb.local_get(eb);
    fb.i32_const(0x7FF);
    fb.i32_lt_u();
    fb.i32_and();
    fb.local_get(ec);
    fb.i32_const(0x7FF);
    fb.i32_lt_u();
    fb.i32_and();
    fb.i32_and();

    fb.if_(BlockType::Void);
    fb.local_get(0);
    fb.local_get(1);
    fb.f64_mul();
    fb.local_get(2);
    fb.f64_add();
    fb.return_();
    fb.end();

    // Check safe normal exponent range [0x220, 0x5E0] for all three operands.
    let check_range = |fb: &mut FuncBuilder, e: u32| {
        fb.local_get(e);
        fb.i32_const(0x220);
        fb.i32_ge_u();
        fb.local_get(e);
        fb.i32_const(0x5E0);
        fb.i32_le_u();
        fb.i32_and();
    };
    check_range(&mut fb, ea);
    check_range(&mut fb, eb);
    fb.i32_and();
    check_range(&mut fb, ec);
    fb.i32_and();
    fb.i32_eqz();
    fb.if_(BlockType::Void);
    fb.i32_const(1);
    fb.global_set(g_fma_fallback);
    fb.f64_const(0.0);
    fb.return_();
    fb.end();

    // Veltkamp split a: tmp = a * 134217729.0; a_hi = tmp - (tmp - a); a_lo = a - a_hi
    fb.local_get(0);
    fb.f64_const(134_217_729.0);
    fb.f64_mul();
    fb.local_tee(tmp);
    fb.local_get(tmp);
    fb.local_get(0);
    fb.f64_sub();
    fb.f64_sub();
    fb.local_set(a_hi);
    fb.local_get(0);
    fb.local_get(a_hi);
    fb.f64_sub();
    fb.local_set(a_lo);

    // Veltkamp split b
    fb.local_get(1);
    fb.f64_const(134_217_729.0);
    fb.f64_mul();
    fb.local_tee(tmp);
    fb.local_get(tmp);
    fb.local_get(1);
    fb.f64_sub();
    fb.f64_sub();
    fb.local_set(b_hi);
    fb.local_get(1);
    fb.local_get(b_hi);
    fb.f64_sub();
    fb.local_set(b_lo);

    // Dekker TwoProd: p_hi = a * b; p_lo = ((a_hi*b_hi - p_hi) + a_hi*b_lo + a_lo*b_hi) + a_lo*b_lo
    fb.local_get(0);
    fb.local_get(1);
    fb.f64_mul();
    fb.local_set(p_hi);

    fb.local_get(a_hi);
    fb.local_get(b_hi);
    fb.f64_mul();
    fb.local_get(p_hi);
    fb.f64_sub();
    fb.local_get(a_hi);
    fb.local_get(b_lo);
    fb.f64_mul();
    fb.f64_add();
    fb.local_get(a_lo);
    fb.local_get(b_hi);
    fb.f64_mul();
    fb.f64_add();
    fb.local_get(a_lo);
    fb.local_get(b_lo);
    fb.f64_mul();
    fb.f64_add();
    fb.local_set(p_lo);

    // Knuth TwoSum(p_hi, c) -> (s_hi, s_lo)
    fb.local_get(p_hi);
    fb.local_get(2);
    fb.f64_add();
    fb.local_set(s_hi);
    fb.local_get(s_hi);
    fb.local_get(p_hi);
    fb.f64_sub();
    fb.local_set(tmp);
    fb.local_get(p_hi);
    fb.local_get(s_hi);
    fb.local_get(tmp);
    fb.f64_sub();
    fb.f64_sub();
    fb.local_get(2);
    fb.local_get(tmp);
    fb.f64_sub();
    fb.f64_add();
    fb.local_set(s_lo);

    // Knuth TwoSum(s_lo, p_lo) -> (u_hi, u_lo)
    fb.local_get(s_lo);
    fb.local_get(p_lo);
    fb.f64_add();
    fb.local_set(u_hi);
    fb.local_get(u_hi);
    fb.local_get(s_lo);
    fb.f64_sub();
    fb.local_set(tmp);
    fb.local_get(s_lo);
    fb.local_get(u_hi);
    fb.local_get(tmp);
    fb.f64_sub();
    fb.f64_sub();
    fb.local_get(p_lo);
    fb.local_get(tmp);
    fb.f64_sub();
    fb.f64_add();
    fb.local_set(u_lo);

    // If u_hi == 0.0 -> return s_hi directly (preserves signed zero!)
    fb.local_get(u_hi);
    fb.f64_const(0.0);
    fb.f64_eq();
    fb.if_(BlockType::Void);
    fb.local_get(s_hi);
    fb.return_();
    fb.end();

    // Round-to-odd on u_hi using u_lo
    fb.local_get(u_lo);
    fb.f64_const(0.0);
    fb.f64_ne();
    fb.if_(BlockType::Void);
    fb.local_get(u_hi);
    fb.i64_reinterpret_f64();
    fb.local_tee(ub);
    fb.i64_const(1);
    fb.i64_and();
    fb.i64_eqz();
    fb.if_(BlockType::Void);
    fb.local_get(u_lo);
    fb.i64_reinterpret_f64();
    fb.local_set(elb);
    fb.local_get(ub);
    fb.local_get(elb);
    fb.i64_xor();
    fb.i64_const(0);
    fb.i64_ge_s();
    fb.if_(BlockType::I64);
    fb.local_get(ub);
    fb.i64_const(1);
    fb.i64_add();
    fb.else_();
    fb.local_get(ub);
    fb.i64_const(1);
    fb.i64_sub();
    fb.end();
    fb.f64_reinterpret_i64();
    fb.local_set(u_hi);
    fb.end();
    fb.end();

    fb.local_get(s_hi);
    fb.local_get(u_hi);
    fb.f64_add();
    fb.finish_body()
}

impl<'a> CompilerCtx<'a> {
    // ---- V-register load/store helpers ----
    #[inline]
    pub(crate) fn emit_read_v128(&mut self, r: u32) {
        if let Some(loc) = self.vreg_locals[r as usize] {
            self.fb.local_get(loc);
        } else {
            self.fb.local_get(self.l_cpu);
            self.fb.v128_load(4, off_v(r));
        }
    }

    #[inline]
    pub(crate) fn emit_write_v128(&mut self, r: u32) {
        if let Some(loc) = self.vreg_locals[r as usize] {
            self.fb.local_set(loc);
        } else {
            let tmp = self.l_v128_a.unwrap();
            self.fb.local_set(tmp);
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(tmp);
            self.fb.v128_store(4, off_v(r));
        }
    }

    #[inline]
    pub(crate) fn emit_read_v_scalar_u64(&mut self, r: u32) {
        if let Some(loc) = self.vreg_locals[r as usize] {
            self.fb.local_get(loc);
            self.fb.i64x2_extract_lane(0);
        } else {
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, off_v(r));
        }
    }

    #[inline]
    pub(crate) fn emit_write_v_scalar_u64(&mut self, r: u32) {
        if let Some(loc) = self.vreg_locals[r as usize] {
            self.fb.local_set(self.l_t64_c);
            self.fb.v128_const(0);
            self.fb.local_get(self.l_t64_c);
            self.fb.i64x2_replace_lane(0);
            self.fb.local_set(loc);
        } else {
            self.fb.local_set(self.l_t64_c);
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(self.l_t64_c);
            self.fb.i64_store(3, off_v(r));
            self.fb.local_get(self.l_cpu);
            self.fb.i64_const(0);
            self.fb.i64_store(3, off_v(r) + 8);
        }
    }

    #[inline]
    pub(crate) fn emit_read_v_f32(&mut self, r: u32) {
        if let Some(loc) = self.vreg_locals[r as usize] {
            self.fb.local_get(loc);
            self.fb.f32x4_extract_lane(0);
        } else {
            self.fb.local_get(self.l_cpu);
            self.fb.f32_load(2, off_v(r));
        }
    }

    #[inline]
    pub(crate) fn emit_write_v_f32(&mut self, r: u32) {
        let tmp = self.l_f32_a.unwrap();
        if let Some(loc) = self.vreg_locals[r as usize] {
            self.fb.local_set(tmp);
            self.fb.v128_const(0);
            self.fb.local_get(tmp);
            self.fb.f32x4_replace_lane(0);
            self.fb.local_set(loc);
        } else {
            self.fb.local_set(tmp);
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(tmp);
            self.fb.f32_store(2, off_v(r));
            self.fb.local_get(self.l_cpu);
            self.fb.i32_const(0);
            self.fb.i32_store(2, off_v(r) + 4);
            self.fb.local_get(self.l_cpu);
            self.fb.i64_const(0);
            self.fb.i64_store(3, off_v(r) + 8);
        }
    }

    #[inline]
    pub(crate) fn emit_read_v_f64(&mut self, r: u32) {
        if let Some(loc) = self.vreg_locals[r as usize] {
            self.fb.local_get(loc);
            self.fb.f64x2_extract_lane(0);
        } else {
            self.fb.local_get(self.l_cpu);
            self.fb.f64_load(3, off_v(r));
        }
    }

    #[inline]
    pub(crate) fn emit_write_v_f64(&mut self, r: u32) {
        let tmp = self.l_f64_a.unwrap();
        if let Some(loc) = self.vreg_locals[r as usize] {
            self.fb.local_set(tmp);
            self.fb.v128_const(0);
            self.fb.local_get(tmp);
            self.fb.f64x2_replace_lane(0);
            self.fb.local_set(loc);
        } else {
            self.fb.local_set(tmp);
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(tmp);
            self.fb.f64_store(3, off_v(r));
            self.fb.local_get(self.l_cpu);
            self.fb.i64_const(0);
            self.fb.i64_store(3, off_v(r) + 8);
        }
    }

    #[inline]
    fn emit_mask_q(&mut self, q: bool) {
        if !q {
            self.fb.v128_const(u64::MAX as u128);
            self.fb.v128_and();
        }
    }

    /// Top-level FP & AdvSIMD compiler entry point (`op0 = x111`).
    pub(crate) fn compile_fp_simd(&mut self, insn: u32, pc: u64, nzcv_live_after: bool) -> bool {
        if self.opts.fp_trapped {
            return false;
        }
        // Scalar Floating-Point family
        if (insn & 0x5E00_0000) == 0x1E00_0000 {
            return self.compile_scalar_fp(insn, pc, nzcv_live_after);
        }
        // AdvSIMD Vector (only when SIMD128 enabled!)
        if self.opts.enable_simd && (insn & 0x1E00_0000) == 0x0E00_0000 {
            return self.compile_advsimd(insn, pc);
        }
        // AdvSIMD Scalar (only when SIMD128 enabled!)
        if self.opts.enable_simd && (insn & 0xDE00_0000) == 0x5E00_0000 {
            return self.compile_advsimd_scalar(insn, pc);
        }
        false
    }

    // =========================================================================
    // Scalar Floating-Point (`f32` / `f64`)
    // =========================================================================
    fn compile_scalar_fp(&mut self, insn: u32, pc: u64, nzcv_live_after: bool) -> bool {
        let m = (insn >> 31) & 1;
        let s = (insn >> 29) & 1;
        let ftype = (insn >> 22) & 3; // 0=f32, 1=f64
        let bit24 = (insn >> 24) & 1;
        let bit21 = (insn >> 21) & 1;

        // 1. 3-source: FMADD / FMSUB / FNMADD / FNMSUB (exact IEEE-754!)
        if (insn & 0xFF00_0000) == 0x1F00_0000 {
            let o1 = (insn >> 21) & 1;
            let rm = (insn >> 16) & 0x1F;
            let o0 = (insn >> 15) & 1;
            let ra = (insn >> 10) & 0x1F;
            let rn = (insn >> 5) & 0x1F;
            let rd = insn & 0x1F;

            match ftype {
                0 => {
                    if self.opts.enable_simd && self.opts.enable_relaxed_simd {
                        // Direct-lane v128 lowering avoids scalar extract + splat round-trips!
                        let emit_f32_lane0 = |ctx: &mut Self, r: u32| {
                            if let Some(vloc) = ctx.vreg_locals[r as usize] {
                                ctx.fb.local_get(vloc);
                            } else {
                                ctx.fb.local_get(ctx.l_cpu);
                                ctx.fb.v128_load32_zero(2, off_v(r));
                            }
                        };
                        emit_f32_lane0(self, rn);
                        emit_f32_lane0(self, rm);
                        emit_f32_lane0(self, ra);
                        if o1 == 1 {
                            self.fb.f32x4_neg();
                        }
                        if o1 != o0 {
                            self.fb.f32x4_relaxed_nmadd();
                        } else {
                            self.fb.f32x4_relaxed_madd();
                        }
                        self.fb.f32x4_extract_lane(0);
                        self.emit_write_v_f32(rd);
                        return true;
                    }
                    let Some(fma_fn) = self.fn_fma_f32 else { return false };
                    self.emit_read_v_f32(rn);
                    if (o1 == 0 && o0 == 1) || (o1 == 1 && o0 == 0) {
                        self.fb.f32_neg(); // FMSUB: (-n)*m + a, FNMADD: (-n)*m + (-a)
                    }
                    self.emit_read_v_f32(rm);
                    self.emit_read_v_f32(ra);
                    if o1 == 1 {
                        self.fb.f32_neg(); // FNMADD / FNMSUB: negate a
                    }
                    self.fb.call(fma_fn);
                    self.emit_write_v_f32(rd);
                    return true;
                }
                1 => {
                    if self.opts.enable_simd && self.opts.enable_relaxed_simd {
                        let emit_f64_lane0 = |ctx: &mut Self, r: u32| {
                            if let Some(vloc) = ctx.vreg_locals[r as usize] {
                                ctx.fb.local_get(vloc);
                            } else {
                                ctx.fb.local_get(ctx.l_cpu);
                                ctx.fb.v128_load64_zero(3, off_v(r));
                            }
                        };
                        emit_f64_lane0(self, rn);
                        emit_f64_lane0(self, rm);
                        emit_f64_lane0(self, ra);
                        if o1 == 1 {
                            self.fb.f64x2_neg();
                        }
                        if o1 != o0 {
                            self.fb.f64x2_relaxed_nmadd();
                        } else {
                            self.fb.f64x2_relaxed_madd();
                        }
                        self.fb.f64x2_extract_lane(0);
                        self.emit_write_v_f64(rd);
                        return true;
                    }
                    let Some(fma_fn) = self.fn_fma_f64 else { return false };
                    let g_fb = self.g_fma_fallback.unwrap();
                    self.emit_read_v_f64(rn);
                    if (o1 == 0 && o0 == 1) || (o1 == 1 && o0 == 0) {
                        self.fb.f64_neg();
                    }
                    self.emit_read_v_f64(rm);
                    self.emit_read_v_f64(ra);
                    if o1 == 1 {
                        self.fb.f64_neg();
                    }
                    self.fb.call(fma_fn);
                    let tmp = self.l_f64_b.unwrap();
                    self.fb.local_set(tmp);
                    self.fb.global_get(g_fb);
                    self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
                    self.emit_interp_fallback_inline_fp(pc);
                    self.fb.else_();
                    self.fb.local_get(tmp);
                    self.emit_write_v_f64(rd);
                    self.pop_end();
                    return true;
                }
                _ => return false,
            }
        }

        if m == 0 && s == 0 && bit24 == 0 && bit21 == 1 {
            let bits11_10 = (insn >> 10) & 3;
            match bits11_10 {
                // 2-source: FMUL/FDIV/FADD/FSUB/FMAX/FMIN/FMAXNM/FMINNM/FNMUL
                0b10 => {
                    let rm = (insn >> 16) & 0x1F;
                    let opcode = (insn >> 12) & 0xF;
                    let rn = (insn >> 5) & 0x1F;
                    let rd = insn & 0x1F;
                    match ftype {
                        0 => {
                            if opcode > 8 { return false; }
                            self.emit_read_v_f32(rn);
                            self.emit_read_v_f32(rm);
                            match opcode {
                                0 => self.fb.f32_mul(),
                                1 => self.fb.f32_div(),
                                2 => self.fb.f32_add(),
                                3 => self.fb.f32_sub(),
                                4 => self.fb.f32_max(),
                                5 => self.fb.f32_min(),
                                6 => self.emit_f32_maxmin_nm(true),
                                7 => self.emit_f32_maxmin_nm(false),
                                8 => { self.fb.f32_mul(); self.fb.f32_neg(); }
                                _ => unreachable!(),
                            }
                            self.emit_write_v_f32(rd);
                            return true;
                        }
                        1 => {
                            if opcode > 8 { return false; }
                            self.emit_read_v_f64(rn);
                            self.emit_read_v_f64(rm);
                            match opcode {
                                0 => self.fb.f64_mul(),
                                1 => self.fb.f64_div(),
                                2 => self.fb.f64_add(),
                                3 => self.fb.f64_sub(),
                                4 => self.fb.f64_max(),
                                5 => self.fb.f64_min(),
                                6 => self.emit_f64_maxmin_nm(true),
                                7 => self.emit_f64_maxmin_nm(false),
                                8 => { self.fb.f64_mul(); self.fb.f64_neg(); }
                                _ => unreachable!(),
                            }
                            self.emit_write_v_f64(rd);
                            return true;
                        }
                        _ => return false,
                    }
                }
                // FCSEL
                0b11 => {
                    let rm = (insn >> 16) & 0x1F;
                    let cond = (insn >> 12) & 0xF;
                    let rn = (insn >> 5) & 0x1F;
                    let rd = insn & 0x1F;
                    match ftype {
                        0 => {
                            self.emit_read_v_f32(rn);
                            self.emit_read_v_f32(rm);
                            self.emit_eval_cond(cond);
                            self.fb.select();
                            self.emit_write_v_f32(rd);
                            return true;
                        }
                        1 => {
                            self.emit_read_v_f64(rn);
                            self.emit_read_v_f64(rm);
                            self.emit_eval_cond(cond);
                            self.fb.select();
                            self.emit_write_v_f64(rd);
                            return true;
                        }
                        _ => return false,
                    }
                }
                // FCCMP / FCCMPE
                0b01 => {
                    let rm = (insn >> 16) & 0x1F;
                    let cond = (insn >> 12) & 0xF;
                    let rn = (insn >> 5) & 0x1F;
                    let nzcv_imm = (insn & 0xF) << 28;
                    if ftype != 0 && ftype != 1 {
                        return false;
                    }
                    if !nzcv_live_after {
                        self.stats.num_dead_nzcv_elims += 1;
                        return true;
                    }
                    self.emit_eval_cond(cond);
                    self.push_if(BlockType::Void);
                    if ftype == 0 {
                        self.emit_read_v_f32(rn);
                        self.emit_read_v_f32(rm);
                        self.emit_fcmp_f32();
                    } else {
                        self.emit_read_v_f64(rn);
                        self.emit_read_v_f64(rm);
                        self.emit_fcmp_f64();
                    }
                    self.fb.else_();
                    self.fb.i32_const(nzcv_imm as i32);
                    self.fb.local_set(self.l_nzcv.unwrap());
                    self.pop_end();
                    self.lazy_flags = LazyFlags::Materialized;
                    return true;
                }
                // 0b00: FMOV imm, FCMP/FCMPE, 1-source
                0b00 => {
                    let bit12 = (insn >> 12) & 1;
                    let bits14_13 = (insn >> 13) & 3;
                    if bit12 == 1 {
                        // FMOV (immediate)
                        let imm8 = (insn >> 13) & 0xFF;
                        let rd = insn & 0x1F;
                        match ftype {
                            0 => {
                                self.fb.f32_const_bits(vfp_expand_imm_f32_bits(imm8));
                                self.emit_write_v_f32(rd);
                                return true;
                            }
                            1 => {
                                self.fb.f64_const_bits(vfp_expand_imm_f64_bits(imm8));
                                self.emit_write_v_f64(rd);
                                return true;
                            }
                            _ => return false,
                        }
                    }
                    if bits14_13 == 0b01 {
                        // FCMP / FCMPE -> lazy FP compare (0 branches when fused with B.cond/FCSEL/CSEL!)
                        let rm = (insn >> 16) & 0x1F;
                        let rn = (insn >> 5) & 0x1F;
                        let cmp_zero = ((insn >> 3) & 1) != 0;
                        if ftype != 0 && ftype != 1 {
                            return false;
                        }
                        if !nzcv_live_after {
                            self.stats.num_dead_nzcv_elims += 1;
                            return true;
                        }
                        if ftype == 0 {
                            let a = self.l_fl_f32_a.unwrap();
                            self.emit_read_v_f32(rn);
                            self.fb.local_set(a);
                            if cmp_zero {
                                self.lazy_flags = LazyFlags::FcmpZero { is_64: false };
                            } else {
                                let b = self.l_fl_f32_b.unwrap();
                                self.emit_read_v_f32(rm);
                                self.fb.local_set(b);
                                self.lazy_flags = LazyFlags::Fcmp { is_64: false };
                            }
                        } else {
                            let a = self.l_fl_f64_a.unwrap();
                            self.emit_read_v_f64(rn);
                            self.fb.local_set(a);
                            if cmp_zero {
                                self.lazy_flags = LazyFlags::FcmpZero { is_64: true };
                            } else {
                                let b = self.l_fl_f64_b.unwrap();
                                self.emit_read_v_f64(rm);
                                self.fb.local_set(b);
                                self.lazy_flags = LazyFlags::Fcmp { is_64: true };
                            }
                        }
                        return true;
                    }
                    if ((insn >> 10) & 0x1F) == 0b10000 {
                        // 1-source: FMOV/FABS/FNEG/FSQRT/FCVT/FRINT*
                        let opcode = (insn >> 15) & 0x3F;
                        let rn = (insn >> 5) & 0x1F;
                        let rd = insn & 0x1F;
                        match (ftype, opcode) {
                            (0, 0b000000) => { self.emit_read_v_f32(rn); self.emit_write_v_f32(rd); return true; }
                            (1, 0b000000) => { self.emit_read_v_f64(rn); self.emit_write_v_f64(rd); return true; }
                            (0, 0b000001) => { self.emit_read_v_f32(rn); self.fb.f32_abs(); self.emit_write_v_f32(rd); return true; }
                            (1, 0b000001) => { self.emit_read_v_f64(rn); self.fb.f64_abs(); self.emit_write_v_f64(rd); return true; }
                            (0, 0b000010) => { self.emit_read_v_f32(rn); self.fb.f32_neg(); self.emit_write_v_f32(rd); return true; }
                            (1, 0b000010) => { self.emit_read_v_f64(rn); self.fb.f64_neg(); self.emit_write_v_f64(rd); return true; }
                            (0, 0b000011) => { self.emit_read_v_f32(rn); self.fb.f32_sqrt(); self.emit_write_v_f32(rd); return true; }
                            (1, 0b000011) => { self.emit_read_v_f64(rn); self.fb.f64_sqrt(); self.emit_write_v_f64(rd); return true; }
                            (0, 0b000101) => { self.emit_read_v_f32(rn); self.fb.f64_promote_f32(); self.emit_write_v_f64(rd); return true; }
                            (1, 0b000100) => { self.emit_read_v_f64(rn); self.fb.f32_demote_f64(); self.emit_write_v_f32(rd); return true; }
                            // FRINTN(0), FRINTP(1), FRINTM(2), FRINTZ(3), FRINTX(6), FRINTI(7) (skip FRINTA=4 round-ties-away)
                            (0, 0b001000..=0b001111) if (opcode & 7) != 4 => {
                                self.emit_read_v_f32(rn);
                                match opcode & 7 {
                                    0 | 6 | 7 => self.fb.f32_nearest(),
                                    1 => self.fb.f32_ceil(),
                                    2 => self.fb.f32_floor(),
                                    3 => self.fb.f32_trunc(),
                                    _ => return false,
                                }
                                self.emit_write_v_f32(rd);
                                return true;
                            }
                            (1, 0b001000..=0b001111) if (opcode & 7) != 4 => {
                                self.emit_read_v_f64(rn);
                                match opcode & 7 {
                                    0 | 6 | 7 => self.fb.f64_nearest(),
                                    1 => self.fb.f64_ceil(),
                                    2 => self.fb.f64_floor(),
                                    3 => self.fb.f64_trunc(),
                                    _ => return false,
                                }
                                self.emit_write_v_f64(rd);
                                return true;
                            }
                            _ => return false,
                        }
                    }
                }
                _ => {}
            }
        }

        // 2. Conversion between FP and integer / FMOV GP<->FP
        if (insn & 0x7F20_FC00) == 0x1E20_0000 {
            let sf = (insn >> 31) != 0;
            let rmode = (insn >> 19) & 3;
            let opcode = (insn >> 16) & 7;
            let rn = (insn >> 5) & 0x1F;
            let rd = insn & 0x1F;

            match (rmode, opcode) {
                // SCVTF / UCVTF (int -> f32 / f64)
                (0, 2) | (0, 3) => {
                    let unsigned = opcode == 3;
                    match ftype {
                        0 => {
                            self.emit_read_gpr(rn);
                            match (sf, unsigned) {
                                (false, false) => { self.fb.i32_wrap_i64(); self.fb.f32_convert_i32_s(); }
                                (false, true) => { self.fb.i32_wrap_i64(); self.fb.f32_convert_i32_u(); }
                                (true, false) => self.fb.f32_convert_i64_s(),
                                (true, true) => self.fb.f32_convert_i64_u(),
                            }
                            self.emit_write_v_f32(rd);
                            return true;
                        }
                        1 => {
                            self.emit_read_gpr(rn);
                            match (sf, unsigned) {
                                (false, false) => { self.fb.i32_wrap_i64(); self.fb.f64_convert_i32_s(); }
                                (false, true) => { self.fb.i32_wrap_i64(); self.fb.f64_convert_i32_u(); }
                                (true, false) => self.fb.f64_convert_i64_s(),
                                (true, true) => self.fb.f64_convert_i64_u(),
                            }
                            self.emit_write_v_f64(rd);
                            return true;
                        }
                        _ => return false,
                    }
                }
                // FMOV FP -> GP
                (0, 6) => match (sf, ftype) {
                    (false, 0) => {
                        self.emit_read_v_scalar_u64(rn);
                        self.fb.i64_const(0xFFFF_FFFF);
                        self.fb.i64_and();
                        self.emit_write_gpr(rd);
                        return true;
                    }
                    (true, 1) => {
                        self.emit_read_v_scalar_u64(rn);
                        self.emit_write_gpr(rd);
                        return true;
                    }
                    _ => return false,
                },
                // FMOV GP -> FP
                (0, 7) => match (sf, ftype) {
                    (false, 0) => {
                        self.emit_read_gpr(rn);
                        self.fb.i64_const(0xFFFF_FFFF);
                        self.fb.i64_and();
                        self.emit_write_v_scalar_u64(rd);
                        return true;
                    }
                    (true, 1) => {
                        self.emit_read_gpr(rn);
                        self.emit_write_v_scalar_u64(rd);
                        return true;
                    }
                    _ => return false,
                },
                // FMOV Xd, Vn.D[1]
                (1, 6) if sf && ftype == 2 => {
                    if let Some(vloc) = self.vreg_locals[rn as usize] {
                        self.fb.local_get(vloc);
                        self.fb.i64x2_extract_lane(1);
                    } else {
                        self.fb.local_get(self.l_cpu);
                        self.fb.i64_load(3, off_v(rn) + 8);
                    }
                    self.emit_write_gpr(rd);
                    return true;
                }
                // FMOV Vd.D[1], Xn
                (1, 7) if sf && ftype == 2 => {
                    if let Some(vloc) = self.vreg_locals[rd as usize] {
                        self.fb.local_get(vloc);
                        self.emit_read_gpr(rn);
                        self.fb.i64x2_replace_lane(1);
                        self.fb.local_set(vloc);
                    } else {
                        self.fb.local_get(self.l_cpu);
                        self.emit_read_gpr(rn);
                        self.fb.i64_store(3, off_v(rd) + 8);
                    }
                    return true;
                }
                // FCVT{N,P,M,Z}{S,U} (float -> int, saturating via Wasm `trunc_sat`!)
                (_, 0) | (_, 1) if ftype == 0 || ftype == 1 => {
                    let unsigned = (opcode & 1) != 0;
                    if ftype == 0 {
                        self.emit_read_v_f32(rn);
                        match rmode {
                            0 => self.fb.f32_nearest(),
                            1 => self.fb.f32_ceil(),
                            2 => self.fb.f32_floor(),
                            _ => {} // rmode == 3 (Z): trunc_sat already truncates!
                        }
                        match (sf, unsigned) {
                            (false, false) => { self.fb.i32_trunc_sat_f32_s(); self.fb.i64_extend_i32_u(); }
                            (false, true) => { self.fb.i32_trunc_sat_f32_u(); self.fb.i64_extend_i32_u(); }
                            (true, false) => self.fb.i64_trunc_sat_f32_s(),
                            (true, true) => self.fb.i64_trunc_sat_f32_u(),
                        }
                    } else {
                        self.emit_read_v_f64(rn);
                        match rmode {
                            0 => self.fb.f64_nearest(),
                            1 => self.fb.f64_ceil(),
                            2 => self.fb.f64_floor(),
                            _ => {}
                        }
                        match (sf, unsigned) {
                            (false, false) => { self.fb.i32_trunc_sat_f64_s(); self.fb.i64_extend_i32_u(); }
                            (false, true) => { self.fb.i32_trunc_sat_f64_u(); self.fb.i64_extend_i32_u(); }
                            (true, false) => self.fb.i64_trunc_sat_f64_s(),
                            (true, true) => self.fb.i64_trunc_sat_f64_u(),
                        }
                    }
                    self.emit_write_gpr(rd);
                    return true;
                }
                _ => return false,
            }
        }

        // 3. Conversion between fixed-point and FP (SF 0 0 11110 ftype 0 rmode opcode scale Rn Rd)
        if (insn & 0x7F20_0000) == 0x1E00_0000 && (ftype == 0 || ftype == 1) {
            let sf = (insn >> 31) != 0;
            let rmode = (insn >> 19) & 3;
            let opcode = (insn >> 16) & 7;
            let scale = 64 - ((insn >> 10) & 0x3F);
            let rn = (insn >> 5) & 0x1F;
            let rd = insn & 0x1F;
            let factor = 2.0f64.powi(scale as i32);

            match (rmode, opcode) {
                // SCVTF / UCVTF (fixed-point int -> f32 / f64)
                (0, 2) | (0, 3) => {
                    let unsigned = opcode == 3;
                    self.emit_read_gpr(rn);
                    match (sf, unsigned) {
                        (false, false) => {
                            self.fb.i32_wrap_i64();
                            self.fb.f64_convert_i32_s();
                        }
                        (false, true) => {
                            self.fb.i32_wrap_i64();
                            self.fb.f64_convert_i32_u();
                        }
                        (true, false) => self.fb.f64_convert_i64_s(),
                        (true, true) => self.fb.f64_convert_i64_u(),
                    }
                    self.fb.f64_const_bits(factor.to_bits());
                    self.fb.f64_div();
                    if ftype == 0 {
                        self.fb.f32_demote_f64();
                        self.emit_write_v_f32(rd);
                    } else {
                        self.emit_write_v_f64(rd);
                    }
                    return true;
                }
                // FCVTZS / FCVTZU (f32 / f64 -> fixed-point int)
                (3, 0) | (3, 1) => {
                    let unsigned = opcode == 1;
                    if ftype == 0 {
                        self.emit_read_v_f32(rn);
                        self.fb.f64_promote_f32();
                    } else {
                        self.emit_read_v_f64(rn);
                    }
                    self.fb.f64_const_bits(factor.to_bits());
                    self.fb.f64_mul();
                    match (sf, unsigned) {
                        (false, false) => {
                            self.fb.i32_trunc_sat_f64_s();
                            self.fb.i64_extend_i32_u();
                        }
                        (false, true) => {
                            self.fb.i32_trunc_sat_f64_u();
                            self.fb.i64_extend_i32_u();
                        }
                        (true, false) => self.fb.i64_trunc_sat_f64_s(),
                        (true, true) => self.fb.i64_trunc_sat_f64_u(),
                    }
                    self.emit_write_gpr(rd);
                    return true;
                }
                _ => return false,
            }
        }

        false
    }

    fn emit_f32_maxmin_nm(&mut self, is_max: bool) {
        let a = self.l_f32_a.unwrap();
        let b = self.l_f32_b.unwrap();
        self.fb.local_set(b);
        self.fb.local_set(a);
        // If a != a -> b (or canonical NaN if b != b); else if b != b -> a; else max/min(a, b)
        self.fb.local_get(a);
        self.fb.local_get(a);
        self.fb.f32_ne();
        self.push_if(BlockType::F32);
        self.fb.local_get(b);
        self.fb.else_();
        self.fb.local_get(b);
        self.fb.local_get(b);
        self.fb.f32_ne();
        self.push_if(BlockType::F32);
        self.fb.local_get(a);
        self.fb.else_();
        self.fb.local_get(a);
        self.fb.local_get(b);
        if is_max { self.fb.f32_max(); } else { self.fb.f32_min(); }
        self.pop_end();
        self.pop_end();
    }

    fn emit_f64_maxmin_nm(&mut self, is_max: bool) {
        let a = self.l_f64_a.unwrap();
        let b = self.l_f64_b.unwrap();
        self.fb.local_set(b);
        self.fb.local_set(a);
        self.fb.local_get(a);
        self.fb.local_get(a);
        self.fb.f64_ne();
        self.push_if(BlockType::F64);
        self.fb.local_get(b);
        self.fb.else_();
        self.fb.local_get(b);
        self.fb.local_get(b);
        self.fb.f64_ne();
        self.push_if(BlockType::F64);
        self.fb.local_get(a);
        self.fb.else_();
        self.fb.local_get(a);
        self.fb.local_get(b);
        if is_max { self.fb.f64_max(); } else { self.fb.f64_min(); }
        self.pop_end();
        self.pop_end();
    }

    fn emit_fcmp_f32(&mut self) {
        let a = self.l_f32_a.unwrap();
        let b = self.l_f32_b.unwrap();
        let l_nzcv = self.l_nzcv.unwrap();
        self.fb.local_set(b);
        self.fb.local_set(a);

        self.fb.local_get(a);
        self.fb.local_get(b);
        self.fb.f32_eq();
        self.push_if(BlockType::I32);
        self.fb.i32_const(0x6000_0000); // Z=1, C=1
        self.fb.else_();
        self.fb.local_get(a);
        self.fb.local_get(b);
        self.fb.f32_lt();
        self.push_if(BlockType::I32);
        self.fb.i32_const(0x8000_0000u32 as i32); // N=1
        self.fb.else_();
        self.fb.local_get(a);
        self.fb.local_get(b);
        self.fb.f32_gt();
        self.push_if(BlockType::I32);
        self.fb.i32_const(0x2000_0000); // C=1
        self.fb.else_();
        self.fb.i32_const(0x3000_0000); // Unordered (NaN): C=1, V=1
        self.pop_end();
        self.pop_end();
        self.pop_end();
        self.fb.local_set(l_nzcv);
    }

    fn emit_fcmp_f64(&mut self) {
        let a = self.l_f64_a.unwrap();
        let b = self.l_f64_b.unwrap();
        let l_nzcv = self.l_nzcv.unwrap();
        self.fb.local_set(b);
        self.fb.local_set(a);

        self.fb.local_get(a);
        self.fb.local_get(b);
        self.fb.f64_eq();
        self.push_if(BlockType::I32);
        self.fb.i32_const(0x6000_0000);
        self.fb.else_();
        self.fb.local_get(a);
        self.fb.local_get(b);
        self.fb.f64_lt();
        self.push_if(BlockType::I32);
        self.fb.i32_const(0x8000_0000u32 as i32);
        self.fb.else_();
        self.fb.local_get(a);
        self.fb.local_get(b);
        self.fb.f64_gt();
        self.push_if(BlockType::I32);
        self.fb.i32_const(0x2000_0000);
        self.fb.else_();
        self.fb.i32_const(0x3000_0000);
        self.pop_end();
        self.pop_end();
        self.pop_end();
        self.fb.local_set(l_nzcv);
    }

    /// Cold inline `jit_interp_one` fallback for extreme-exponent `f64` FMA.
    fn emit_interp_fallback_inline_fp(&mut self, pc: u64) {
        self.block_mem_anchor = None;
        use crate::abi::{OFF_EXIT_REASON, OFF_INSN_BUDGET, OFF_INSN_COUNT, OFF_PC, OFF_PSTATE, OFF_SP_ACTIVE, off_x};
        use crate::compile::FN_INTERP_ONE;

        let saved_lazy = self.lazy_flags;
        self.emit_materialize_lazy_flags();
        self.lazy_flags = saved_lazy;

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

        // Save original insn_count -> l_t64_d, write accurate count BEFORE this insn for jit_interp_one
        self.fb.local_get(self.l_cpu);
        self.fb.i64_load(3, OFF_INSN_COUNT);
        self.fb.local_set(self.l_t64_d);

        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_t64_d);
        self.fb.local_get(self.l_budget_start);
        self.fb.local_get(self.l_budget);
        self.fb.i32_sub();
        self.fb.i32_const(self.pending_insns as i32);
        self.fb.i32_add();
        self.fb.i64_extend_i32_u();
        self.fb.i64_add();
        self.fb.i64_store(3, OFF_INSN_COUNT);

        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_budget);
        self.fb.i32_const(self.pending_insns as i32);
        self.fb.i32_sub();
        self.fb.i32_store(2, OFF_INSN_BUDGET);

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

        // Restore original insn_count so normal end-of-block accounting doesn't double count.
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_t64_d);
        self.fb.i64_store(3, OFF_INSN_COUNT);

        // Reload Vregs from JitCpuState.
        if self.opts.enable_simd {
            for r in 0..32u32 {
                if let Some(loc) = self.vreg_locals[r as usize] {
                    self.fb.local_get(self.l_cpu);
                    self.fb.v128_load(4, off_v(r));
                    self.fb.local_set(loc);
                }
            }
        }
    }

    // =========================================================================
    // AdvSIMD `v128` SIMD128 Lowering
    // =========================================================================
    fn compile_advsimd(&mut self, insn: u32, pc: u64) -> bool {
        let q = ((insn >> 30) & 1) != 0;
        let u = ((insn >> 29) & 1) != 0;
        let rn = (insn >> 5) & 0x1F;
        let rd = insn & 0x1F;

        // 1. Modified immediate: MOVI / MVNI / ORR / BIC / FMOV
        if (insn & 0x9FF8_0000) == 0x0F00_0000 && ((insn >> 10) & 1) == 1 {
            let op = u;
            let abc = (insn >> 16) & 7;
            let cmode = (insn >> 12) & 0xF;
            let defgh = (insn >> 5) & 0x1F;
            let imm8 = ((abc << 5) | defgh) as u64;
            let imm128 = decode_advsimd_mod_imm(q, op, cmode, imm8);
            let is_orr = !op && (cmode & 1) == 1 && cmode < 0xC;
            let is_bic = op && (cmode & 1) == 1 && cmode < 0xC;

            if is_orr {
                self.emit_read_v128(rd);
                self.fb.v128_const(imm128);
                self.fb.v128_or();
                self.emit_mask_q(q);
            } else if is_bic {
                self.emit_read_v128(rd);
                self.fb.v128_const(imm128);
                self.fb.v128_and();
                self.emit_mask_q(q);
            } else {
                self.fb.v128_const(imm128);
            }
            self.emit_write_v128(rd);
            return true;
        }

        // 1b. Single-register table lookup `TBL Vd.{8B,16B}, {Vn.16B}, Vm.{8B,16B}`.
        // Uses standard `i8x16.swizzle` (0xFD 0x0E) which guarantees zeroing indices >= 16.
        if (insn & 0xBFE0_8C00) == 0x0E00_0000 {
            let len = ((insn >> 13) & 3) + 1;
            let is_tbx = ((insn >> 12) & 1) != 0;
            if len == 1 && !is_tbx {
                let rm = (insn >> 16) & 0x1F;
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                self.fb.i8x16_swizzle();
                self.emit_mask_q(q);
                self.emit_write_v128(rd);
                return true;
            }
            return false;
        }

        // 2. Copy: DUP (element/general), INS (general/element), UMOV, SMOV
        if (insn & 0x9FE0_8400) == 0x0E00_0400 {
            let op = u;
            let imm5 = (insn >> 16) & 0x1F;
            let imm4 = (insn >> 11) & 0xF;
            if imm5 == 0 {
                return false;
            }
            let tz = imm5.trailing_zeros(); // 0=B, 1=H, 2=S, 3=D
            if tz > 3 {
                return false;
            }
            let index = (imm5 >> (tz + 1)) as u8;

            if !op {
                match imm4 {
                    0b0000 => {
                        // DUP Vd.T, Vn.Ts[index]
                        if tz == 3 && !q {
                            return false;
                        }
                        self.emit_read_v128(rn);
                        match tz {
                            0 => { self.fb.i8x16_extract_lane_u(index); self.fb.i8x16_splat(); }
                            1 => { self.fb.i16x8_extract_lane_u(index); self.fb.i16x8_splat(); }
                            2 => { self.fb.i32x4_extract_lane(index); self.fb.i32x4_splat(); }
                            _ => { self.fb.i64x2_extract_lane(index); self.fb.i64x2_splat(); }
                        }
                        self.emit_mask_q(q);
                        self.emit_write_v128(rd);
                        return true;
                    }
                    0b0001 => {
                        // DUP Vd.T, Rn
                        self.emit_read_gpr(rn);
                        match tz {
                            0 => { self.fb.i32_wrap_i64(); self.fb.i8x16_splat(); }
                            1 => { self.fb.i32_wrap_i64(); self.fb.i16x8_splat(); }
                            2 => { self.fb.i32_wrap_i64(); self.fb.i32x4_splat(); }
                            _ => { self.fb.i64x2_splat(); }
                        }
                        self.emit_mask_q(q);
                        self.emit_write_v128(rd);
                        return true;
                    }
                    0b0011 => {
                        // INS Vd.Ts[index], Rn
                        self.emit_read_v128(rd);
                        self.emit_read_gpr(rn);
                        match tz {
                            0 => { self.fb.i32_wrap_i64(); self.fb.i8x16_replace_lane(index); }
                            1 => { self.fb.i32_wrap_i64(); self.fb.i16x8_replace_lane(index); }
                            2 => { self.fb.i32_wrap_i64(); self.fb.i32x4_replace_lane(index); }
                            _ => { self.fb.i64x2_replace_lane(index); }
                        }
                        self.emit_write_v128(rd);
                        return true;
                    }
                    0b0101 => {
                        // SMOV Rd, Vn.Ts[index]
                        self.emit_read_v128(rn);
                        match tz {
                            0 => {
                                self.fb.i8x16_extract_lane_s(index);
                                if q { self.fb.i64_extend_i32_s(); } else { self.fb.i64_extend_i32_u(); }
                            }
                            1 => {
                                self.fb.i16x8_extract_lane_s(index);
                                if q { self.fb.i64_extend_i32_s(); } else { self.fb.i64_extend_i32_u(); }
                            }
                            2 => {
                                self.fb.i32x4_extract_lane(index);
                                if q { self.fb.i64_extend_i32_s(); } else { self.fb.i64_extend_i32_u(); }
                            }
                            _ => {
                                self.fb.i64x2_extract_lane(index);
                            }
                        }
                        self.emit_write_gpr(rd);
                        return true;
                    }
                    0b0111 => {
                        // UMOV Rd, Vn.Ts[index]
                        self.emit_read_v128(rn);
                        match tz {
                            0 => { self.fb.i8x16_extract_lane_u(index); self.fb.i64_extend_i32_u(); }
                            1 => { self.fb.i16x8_extract_lane_u(index); self.fb.i64_extend_i32_u(); }
                            2 => { self.fb.i32x4_extract_lane(index); self.fb.i64_extend_i32_u(); }
                            _ => {
                                self.fb.i64x2_extract_lane(index);
                                if !q {
                                    self.fb.i64_const(0xFFFF_FFFF);
                                    self.fb.i64_and();
                                }
                            }
                        }
                        self.emit_write_gpr(rd);
                        return true;
                    }
                    _ => return false,
                }
            } else {
                // INS Vd.Ts[index], Vn.Ts[src_idx]
                let src_idx = (imm4 >> tz) as u8;
                self.emit_read_v128(rd);
                self.emit_read_v128(rn);
                match tz {
                    0 => { self.fb.i8x16_extract_lane_u(src_idx); self.fb.i8x16_replace_lane(index); }
                    1 => { self.fb.i16x8_extract_lane_u(src_idx); self.fb.i16x8_replace_lane(index); }
                    2 => { self.fb.i32x4_extract_lane(src_idx); self.fb.i32x4_replace_lane(index); }
                    _ => { self.fb.i64x2_extract_lane(src_idx); self.fb.i64x2_replace_lane(index); }
                }
                self.emit_write_v128(rd);
                return true;
            }
        }

        // 3. EXT Vd, Vn, Vm, #imm4 (`i8x16.shuffle`!)
        if (insn & 0xBFE0_8400) == 0x2E00_0000 {
            let rm = (insn >> 16) & 0x1F;
            let imm4 = ((insn >> 11) & 0xF) as u8;
            let mut lanes = [0u8; 16];
            if q {
                for i in 0..16u8 {
                    lanes[i as usize] = imm4 + i;
                }
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                self.fb.i8x16_shuffle(lanes);
            } else {
                let sh = imm4 & 7;
                for i in 0..8u8 {
                    let s = sh + i;
                    lanes[i as usize] = if s < 8 { s } else { 16 + (s - 8) };
                }
                // Upper 8 bytes will be masked to 0
                lanes[8..16].fill(0);
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                self.fb.i8x16_shuffle(lanes);
                self.emit_mask_q(false);
            }
            self.emit_write_v128(rd);
            return true;
        }

        // 4. Permute: UZP1 / TRN1 / ZIP1 / UZP2 / TRN2 / ZIP2 (`i8x16.shuffle`!)
        if (insn & 0xBF20_8C00) == 0x0E00_0800 {
            let size = (insn >> 22) & 3;
            let rm = (insn >> 16) & 0x1F;
            let opc = (insn >> 12) & 7;
            if size == 3 && !q {
                return false;
            }
            if !matches!(opc, 1 | 2 | 3 | 5 | 6 | 7) {
                return false;
            }
            let ebytes = 1usize << size;
            let nlanes = if q { 16 / ebytes } else { 8 / ebytes };
            let mut shuf = [0u8; 16];
            let mut set_elem = |dst_lane: usize, from_vm: bool, src_lane: usize| {
                let src_base = (if from_vm { 16 } else { 0 }) + src_lane * ebytes;
                for b in 0..ebytes {
                    shuf[dst_lane * ebytes + b] = (src_base + b) as u8;
                }
            };
            match opc {
                1 => {
                    // UZP1
                    let half = nlanes / 2;
                    for i in 0..half {
                        set_elem(i, false, i * 2);
                        set_elem(i + half, true, i * 2);
                    }
                }
                2 => {
                    // TRN1
                    let pairs = nlanes / 2;
                    for i in 0..pairs {
                        set_elem(i * 2, false, i * 2);
                        set_elem(i * 2 + 1, true, i * 2);
                    }
                }
                3 => {
                    // ZIP1
                    let pairs = nlanes / 2;
                    for i in 0..pairs {
                        set_elem(i * 2, false, i);
                        set_elem(i * 2 + 1, true, i);
                    }
                }
                5 => {
                    // UZP2
                    let half = nlanes / 2;
                    for i in 0..half {
                        set_elem(i, false, i * 2 + 1);
                        set_elem(i + half, true, i * 2 + 1);
                    }
                }
                6 => {
                    // TRN2
                    let pairs = nlanes / 2;
                    for i in 0..pairs {
                        set_elem(i * 2, false, i * 2 + 1);
                        set_elem(i * 2 + 1, true, i * 2 + 1);
                    }
                }
                7 => {
                    // ZIP2
                    let pairs = nlanes / 2;
                    for i in 0..pairs {
                        set_elem(i * 2, false, i + pairs);
                        set_elem(i * 2 + 1, true, i + pairs);
                    }
                }
                _ => unreachable!(),
            }
            self.emit_read_v128(rn);
            self.emit_read_v128(rm);
            self.fb.i8x16_shuffle(shuf);
            self.emit_mask_q(q);
            self.emit_write_v128(rd);
            return true;
        }

        // 5. Three Same: bitwise, integer ADD/SUB/MUL/MLA/MLS/CM*/MIN/MAX, FP FADD/FSUB/FMUL/FDIV/FMLA/FMLS/FCM*
        if (insn & 0x9F20_0400) == 0x0E20_0400 {
            return self.compile_advsimd_three_same(insn, pc);
        }

        // 5b. Three Different: SMULL/SMULL2/UMULL/UMULL2, SMLAL/SMLAL2/UMLAL/UMLAL2, SMLSL/SMLSL2/UMLSL/UMLSL2
        if (insn & 0x9F20_0C00) == 0x0E20_0000 {
            return self.compile_advsimd_three_diff(insn);
        }

        // 6. Across-Lanes: UADDLV / SADDLV / UMAXV / SMAXV / UMINV / SMINV / ADDV
        if (insn & 0x9F3E_0C00) == 0x0E30_0800 {
            return self.compile_advsimd_across_lanes(insn);
        }

        // 7. Two-Register Miscellaneous: NOT, CNT, REV64/32/16, SADDLP/UADDLP/SADALP/UADALP, ABS, NEG, XTN/XTN2, CMEQ/CMGT/CMGE/CMLE/CMLT #0, FABS/FNEG/FSQRT
        if (insn & 0x9F3E_0C00) == 0x0E20_0800 {
            return self.compile_advsimd_two_reg_misc(insn);
        }

        // 8. Shift by Immediate: SHL, USHR, SSHR
        if (insn & 0x9F80_0400) == 0x0F00_0400 && ((insn >> 19) & 0xF) != 0 {
            return self.compile_advsimd_shift_imm(insn);
        }

        // 9. Vector x Indexed Element: FMUL, FMLA, FMLS (2S/4S/2D)
        if (insn & 0x9F00_0400) == 0x0F00_0000 {
            return self.compile_advsimd_vec_indexed(insn, pc);
        }

        false
    }

    fn compile_advsimd_three_diff(&mut self, insn: u32) -> bool {
        let q = ((insn >> 30) & 1) != 0;
        let u = ((insn >> 29) & 1) != 0;
        let size = (insn >> 22) & 3;
        let rm = (insn >> 16) & 0x1F;
        let opcode = (insn >> 12) & 0xF;
        let rn = (insn >> 5) & 0x1F;
        let rd = insn & 0x1F;

        if size >= 3 || !matches!(opcode, 0b1000 | 0b1010 | 0b1100) {
            return false;
        }

        if opcode != 0b1100 {
            // SMLAL / UMLAL (0b1000) and SMLSL / UMLSL (0b1010) accumulate into Vd
            self.emit_read_v128(rd);
        }
        self.emit_read_v128(rn);
        self.emit_read_v128(rm);
        match (size, q, u) {
            (0, false, false) => self.fb.i16x8_extmul_low_i8x16_s(),
            (0, true, false) => self.fb.i16x8_extmul_high_i8x16_s(),
            (0, false, true) => self.fb.i16x8_extmul_low_i8x16_u(),
            (0, true, true) => self.fb.i16x8_extmul_high_i8x16_u(),
            (1, false, false) => self.fb.i32x4_extmul_low_i16x8_s(),
            (1, true, false) => self.fb.i32x4_extmul_high_i16x8_s(),
            (1, false, true) => self.fb.i32x4_extmul_low_i16x8_u(),
            (1, true, true) => self.fb.i32x4_extmul_high_i16x8_u(),
            (2, false, false) => self.fb.i64x2_extmul_low_i32x4_s(),
            (2, true, false) => self.fb.i64x2_extmul_high_i32x4_s(),
            (2, false, true) => self.fb.i64x2_extmul_low_i32x4_u(),
            (2, true, true) => self.fb.i64x2_extmul_high_i32x4_u(),
            _ => unreachable!(),
        }
        match (opcode, size) {
            (0b1000, 0) => self.fb.i16x8_add(),
            (0b1000, 1) => self.fb.i32x4_add(),
            (0b1000, 2) => self.fb.i64x2_add(),
            (0b1010, 0) => self.fb.i16x8_sub(),
            (0b1010, 1) => self.fb.i32x4_sub(),
            (0b1010, 2) => self.fb.i64x2_sub(),
            _ => {}
        }
        // Widening ops always produce a full 128-bit result in Vd (even when Q=0).
        self.emit_write_v128(rd);
        true
    }

    fn compile_advsimd_vec_indexed(&mut self, insn: u32, pc: u64) -> bool {
        let q = ((insn >> 30) & 1) != 0;
        let u = ((insn >> 29) & 1) != 0;
        let size = (insn >> 22) & 3;
        let l = (insn >> 21) & 1;
        let m = (insn >> 20) & 1;
        let rm = (m << 4) | ((insn >> 16) & 0xF);
        let opcode = (insn >> 12) & 0xF;
        let h = (insn >> 11) & 1;
        let rn = (insn >> 5) & 0x1F;
        let rd = insn & 0x1F;

        if u || !matches!(opcode, 0b0001 | 0b0101 | 0b1001) {
            return false;
        }

        if size == 2 {
            let idx = ((h << 1) | l) as u8;
            if opcode == 0b1001 {
                // FMUL Vd.{2S,4S}, Vn.{2S,4S}, Vm.S[idx]
                let b = idx * 4;
                let shuf = [
                    b, b + 1, b + 2, b + 3,
                    b, b + 1, b + 2, b + 3,
                    b, b + 1, b + 2, b + 3,
                    b, b + 1, b + 2, b + 3,
                ];
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                self.emit_read_v128(rm);
                self.fb.i8x16_shuffle(shuf);
                self.fb.f32x4_mul();
                self.emit_mask_q(q);
                self.emit_write_v128(rd);
                return true;
            }
            // FMLA (0b0001) / FMLS (0b0101) per-lane exact IEEE-754 FMA
            let is_sub = opcode == 0b0101;
            if self.opts.enable_relaxed_simd {
                let b = idx * 4;
                let shuf = [
                    b, b + 1, b + 2, b + 3,
                    b, b + 1, b + 2, b + 3,
                    b, b + 1, b + 2, b + 3,
                    b, b + 1, b + 2, b + 3,
                ];
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                self.emit_read_v128(rm);
                self.fb.i8x16_shuffle(shuf);
                self.emit_read_v128(rd);
                if is_sub {
                    self.fb.f32x4_relaxed_nmadd();
                } else {
                    self.fb.f32x4_relaxed_madd();
                }
                self.emit_mask_q(q);
                self.emit_write_v128(rd);
                return true;
            }
            let Some(fma_fn) = self.fn_fma_f32 else { return false };
            let nlanes = if q { 4u8 } else { 2u8 };
            let elem_loc = self.l_f32_b.unwrap();
            let out = self.l_v128_b.unwrap();
            self.emit_read_v128(rm);
            self.fb.f32x4_extract_lane(idx);
            self.fb.local_set(elem_loc);
            self.fb.v128_const(0);
            self.fb.local_set(out);
            for lane in 0..nlanes {
                self.fb.local_get(out);
                self.emit_read_v128(rn);
                self.fb.f32x4_extract_lane(lane);
                if is_sub {
                    self.fb.f32_neg();
                }
                self.fb.local_get(elem_loc);
                self.emit_read_v128(rd);
                self.fb.f32x4_extract_lane(lane);
                self.fb.call(fma_fn);
                self.fb.f32x4_replace_lane(lane);
                self.fb.local_set(out);
            }
            self.fb.local_get(out);
            self.emit_write_v128(rd);
            return true;
        }

        if size == 3 && q && l == 0 {
            let idx = h as u8;
            if opcode == 0b1001 {
                // FMUL Vd.2D, Vn.2D, Vm.D[idx]
                let b = idx * 8;
                let shuf = [
                    b, b + 1, b + 2, b + 3, b + 4, b + 5, b + 6, b + 7,
                    b, b + 1, b + 2, b + 3, b + 4, b + 5, b + 6, b + 7,
                ];
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                self.emit_read_v128(rm);
                self.fb.i8x16_shuffle(shuf);
                self.fb.f64x2_mul();
                self.emit_write_v128(rd);
                return true;
            }
            let is_sub = opcode == 0b0101;
            if self.opts.enable_relaxed_simd {
                let b = idx * 8;
                let shuf = [
                    b, b + 1, b + 2, b + 3, b + 4, b + 5, b + 6, b + 7,
                    b, b + 1, b + 2, b + 3, b + 4, b + 5, b + 6, b + 7,
                ];
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                self.emit_read_v128(rm);
                self.fb.i8x16_shuffle(shuf);
                self.emit_read_v128(rd);
                if is_sub {
                    self.fb.f64x2_relaxed_nmadd();
                } else {
                    self.fb.f64x2_relaxed_madd();
                }
                self.emit_write_v128(rd);
                return true;
            }
            let Some(fma_fn) = self.fn_fma_f64 else { return false };
            let g_fb = self.g_fma_fallback.unwrap();
            let elem_loc = self.l_f64_b.unwrap();
            let out = self.l_v128_b.unwrap();
            let fb_any = self.l_t32_a;
            self.emit_read_v128(rm);
            self.fb.f64x2_extract_lane(idx);
            self.fb.local_set(elem_loc);
            self.fb.i32_const(0);
            self.fb.local_set(fb_any);
            self.fb.v128_const(0);
            self.fb.local_set(out);
            for lane in 0..2u8 {
                self.fb.local_get(out);
                self.emit_read_v128(rn);
                self.fb.f64x2_extract_lane(lane);
                if is_sub {
                    self.fb.f64_neg();
                }
                self.fb.local_get(elem_loc);
                self.emit_read_v128(rd);
                self.fb.f64x2_extract_lane(lane);
                self.fb.call(fma_fn);
                self.fb.f64x2_replace_lane(lane);
                self.fb.local_set(out);
                self.fb.local_get(fb_any);
                self.fb.global_get(g_fb);
                self.fb.i32_or();
                self.fb.local_set(fb_any);
            }
            self.fb.local_get(fb_any);
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
            self.emit_interp_fallback_inline_fp(pc);
            self.fb.else_();
            self.fb.local_get(out);
            self.emit_write_v128(rd);
            self.pop_end();
            return true;
        }

        false
    }

    fn compile_advsimd_scalar(&mut self, insn: u32, pc: u64) -> bool {
        let rn = (insn >> 5) & 0x1F;
        let rd = insn & 0x1F;

        // 1. AdvSIMD Scalar Copy: DUP Bd/Hd/Sd/Dd, Vn.Ts[idx]
        if (insn & 0xFFE0_FC00) == 0x5E00_0400 {
            let imm5 = (insn >> 16) & 0x1F;
            if imm5 == 0 {
                return false;
            }
            let tz = imm5.trailing_zeros();
            if tz > 3 {
                return false;
            }
            let index = (imm5 >> (tz + 1)) as u8;
            self.fb.v128_const(0);
            self.emit_read_v128(rn);
            match tz {
                0 => {
                    self.fb.i8x16_extract_lane_u(index);
                    self.fb.i8x16_replace_lane(0);
                }
                1 => {
                    self.fb.i16x8_extract_lane_u(index);
                    self.fb.i16x8_replace_lane(0);
                }
                2 => {
                    self.fb.i32x4_extract_lane(index);
                    self.fb.i32x4_replace_lane(0);
                }
                _ => {
                    self.fb.i64x2_extract_lane(index);
                    self.fb.i64x2_replace_lane(0);
                }
            }
            self.emit_write_v128(rd);
            return true;
        }

        // 2. AdvSIMD Scalar x Indexed Element: FMUL, FMLA, FMLS (S / D)
        if (insn & 0xDF00_0400) == 0x5F00_0000 {
            let u = ((insn >> 29) & 1) != 0;
            let size = (insn >> 22) & 3;
            let l = (insn >> 21) & 1;
            let m = (insn >> 20) & 1;
            let rm = (m << 4) | ((insn >> 16) & 0xF);
            let opcode = (insn >> 12) & 0xF;
            let h = (insn >> 11) & 1;
            if u || !matches!(opcode, 0b0001 | 0b0101 | 0b1001) {
                return false;
            }
            if size == 2 {
                let idx = ((h << 1) | l) as u8;
                if opcode == 0b1001 {
                    self.emit_read_v_f32(rn);
                    self.emit_read_v128(rm);
                    self.fb.f32x4_extract_lane(idx);
                    self.fb.f32_mul();
                    self.emit_write_v_f32(rd);
                    return true;
                }
                if self.opts.enable_relaxed_simd {
                    self.emit_read_v_f32(rn);
                    self.fb.f32x4_splat();
                    self.emit_read_v128(rm);
                    self.fb.f32x4_extract_lane(idx);
                    self.fb.f32x4_splat();
                    self.emit_read_v_f32(rd);
                    self.fb.f32x4_splat();
                    if opcode == 0b0101 {
                        self.fb.f32x4_relaxed_nmadd();
                    } else {
                        self.fb.f32x4_relaxed_madd();
                    }
                    self.fb.f32x4_extract_lane(0);
                    self.emit_write_v_f32(rd);
                    return true;
                }
                let Some(fma_fn) = self.fn_fma_f32 else { return false };
                self.emit_read_v_f32(rn);
                if opcode == 0b0101 {
                    self.fb.f32_neg();
                }
                self.emit_read_v128(rm);
                self.fb.f32x4_extract_lane(idx);
                self.emit_read_v_f32(rd);
                self.fb.call(fma_fn);
                self.emit_write_v_f32(rd);
                return true;
            }
            if size == 3 && l == 0 {
                let idx = h as u8;
                if opcode == 0b1001 {
                    self.emit_read_v_f64(rn);
                    self.emit_read_v128(rm);
                    self.fb.f64x2_extract_lane(idx);
                    self.fb.f64_mul();
                    self.emit_write_v_f64(rd);
                    return true;
                }
                if self.opts.enable_relaxed_simd {
                    self.emit_read_v_f64(rn);
                    self.fb.f64x2_splat();
                    self.emit_read_v128(rm);
                    self.fb.f64x2_extract_lane(idx);
                    self.fb.f64x2_splat();
                    self.emit_read_v_f64(rd);
                    self.fb.f64x2_splat();
                    if opcode == 0b0101 {
                        self.fb.f64x2_relaxed_nmadd();
                    } else {
                        self.fb.f64x2_relaxed_madd();
                    }
                    self.fb.f64x2_extract_lane(0);
                    self.emit_write_v_f64(rd);
                    return true;
                }
                let Some(fma_fn) = self.fn_fma_f64 else { return false };
                let g_fb = self.g_fma_fallback.unwrap();
                self.emit_read_v_f64(rn);
                if opcode == 0b0101 {
                    self.fb.f64_neg();
                }
                self.emit_read_v128(rm);
                self.fb.f64x2_extract_lane(idx);
                self.emit_read_v_f64(rd);
                self.fb.call(fma_fn);
                let tmp = self.l_f64_b.unwrap();
                self.fb.local_set(tmp);
                self.fb.global_get(g_fb);
                self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
                self.emit_interp_fallback_inline_fp(pc);
                self.fb.else_();
                self.fb.local_get(tmp);
                self.emit_write_v_f64(rd);
                self.pop_end();
                return true;
            }
            return false;
        }

        // 3. AdvSIMD Scalar Two-Register Miscellaneous: SCVTF/UCVTF, FCVT{N,M,P,Z}{S,U}
        if (insn & 0xDF3E_0C00) == 0x5E20_0800 {
            let u = ((insn >> 29) & 1) != 0;
            let size = (insn >> 22) & 3;
            let opcode = (insn >> 12) & 0x1F;
            if size == 3 && matches!(opcode, 0b01000..=0b01011) {
                return false;
            }
            let is_f64 = (size & 1) != 0;
            let sz_hi = (size & 2) != 0;

            // SCVTF / UCVTF (scalar-SIMD)
            if !sz_hi && opcode == 0b11101 {
                if !is_f64 {
                    self.emit_read_v128(rn);
                    self.fb.i32x4_extract_lane(0);
                    if u {
                        self.fb.f32_convert_i32_u();
                    } else {
                        self.fb.f32_convert_i32_s();
                    }
                    self.emit_write_v_f32(rd);
                } else {
                    self.emit_read_v128(rn);
                    self.fb.i64x2_extract_lane(0);
                    if u {
                        self.fb.f64_convert_i64_u();
                    } else {
                        self.fb.f64_convert_i64_s();
                    }
                    self.emit_write_v_f64(rd);
                }
                return true;
            }

            // FCVT{N,M,P,Z}{S,U} (scalar-SIMD)
            if opcode == 0b11010 || opcode == 0b11011 {
                if !is_f64 {
                    self.emit_read_v_f32(rn);
                    match (sz_hi, opcode) {
                        (false, 0b11010) => self.fb.f32_nearest(),
                        (true, 0b11010) => self.fb.f32_floor(),
                        (false, 0b11011) => self.fb.f32_ceil(),
                        _ => {} // (true, 0b11011): FCVTZS/FCVTZU
                    }
                    if u {
                        self.fb.i32_trunc_sat_f32_u();
                    } else {
                        self.fb.i32_trunc_sat_f32_s();
                    }
                    self.fb.local_set(self.l_t32_a);
                    self.fb.v128_const(0);
                    self.fb.local_get(self.l_t32_a);
                    self.fb.i32x4_replace_lane(0);
                    self.emit_write_v128(rd);
                } else {
                    self.emit_read_v_f64(rn);
                    match (sz_hi, opcode) {
                        (false, 0b11010) => self.fb.f64_nearest(),
                        (true, 0b11010) => self.fb.f64_floor(),
                        (false, 0b11011) => self.fb.f64_ceil(),
                        _ => {} // (true, 0b11011): FCVTZS/FCVTZU
                    }
                    if u {
                        self.fb.i64_trunc_sat_f64_u();
                    } else {
                        self.fb.i64_trunc_sat_f64_s();
                    }
                    self.fb.local_set(self.l_t64_a);
                    self.fb.v128_const(0);
                    self.fb.local_get(self.l_t64_a);
                    self.fb.i64x2_replace_lane(0);
                    self.emit_write_v128(rd);
                }
                return true;
            }
        }

        false
    }

    fn compile_advsimd_across_lanes(&mut self, insn: u32) -> bool {
        let q = ((insn >> 30) & 1) != 0;
        let u = ((insn >> 29) & 1) != 0;
        let size = (insn >> 22) & 3;
        let opcode = (insn >> 12) & 0x1F;
        let rn = (insn >> 5) & 0x1F;
        let rd = insn & 0x1F;

        // Valid lane shapes: (size=0: 8B/16B), (size=1: 4H/8H), (size=2 && q: 4S).
        if size == 3 || (size == 2 && !q) {
            return false;
        }

        let va = self.l_v128_a.unwrap();
        let vb = self.l_v128_b.unwrap();

        match (u, opcode) {
            // SADDLV (u=0) / UADDLV (u=1)
            (_, 0b00011) => {
                self.emit_read_v128(rn);
                if !q {
                    self.emit_mask_q(false);
                }
                match size {
                    0 => {
                        // 8B/16B -> H (result in low 16 bits of Vd, upper bits zeroed)
                        if u {
                            self.fb.i16x8_extadd_pairwise_i8x16_u();
                            self.fb.i32x4_extadd_pairwise_i16x8_u();
                        } else {
                            self.fb.i16x8_extadd_pairwise_i8x16_s();
                            self.fb.i32x4_extadd_pairwise_i16x8_s();
                        }
                        self.fb.local_set(va);
                        self.fb.local_get(va);
                        self.fb.i32x4_extract_lane(0);
                        self.fb.local_get(va);
                        self.fb.i32x4_extract_lane(1);
                        self.fb.i32_add();
                        if q {
                            self.fb.local_get(va);
                            self.fb.i32x4_extract_lane(2);
                            self.fb.i32_add();
                            self.fb.local_get(va);
                            self.fb.i32x4_extract_lane(3);
                            self.fb.i32_add();
                        }
                        self.fb.local_set(self.l_t32_a);
                        self.fb.v128_const(0);
                        self.fb.local_get(self.l_t32_a);
                        self.fb.i16x8_replace_lane(0);
                    }
                    1 => {
                        // 4H/8H -> S (result in low 32 bits of Vd)
                        if u {
                            self.fb.i32x4_extadd_pairwise_i16x8_u();
                        } else {
                            self.fb.i32x4_extadd_pairwise_i16x8_s();
                        }
                        self.fb.local_set(va);
                        self.fb.local_get(va);
                        self.fb.i32x4_extract_lane(0);
                        self.fb.local_get(va);
                        self.fb.i32x4_extract_lane(1);
                        self.fb.i32_add();
                        if q {
                            self.fb.local_get(va);
                            self.fb.i32x4_extract_lane(2);
                            self.fb.i32_add();
                            self.fb.local_get(va);
                            self.fb.i32x4_extract_lane(3);
                            self.fb.i32_add();
                        }
                        self.fb.local_set(self.l_t32_a);
                        self.fb.v128_const(0);
                        self.fb.local_get(self.l_t32_a);
                        self.fb.i32x4_replace_lane(0);
                    }
                    2 => {
                        // 4S -> D (64-bit widening sum in low 64 bits of Vd)
                        self.fb.local_set(va);
                        self.fb.local_get(va);
                        if u { self.fb.i64x2_extend_low_i32x4_u(); } else { self.fb.i64x2_extend_low_i32x4_s(); }
                        self.fb.local_get(va);
                        if u { self.fb.i64x2_extend_high_i32x4_u(); } else { self.fb.i64x2_extend_high_i32x4_s(); }
                        self.fb.i64x2_add();
                        self.fb.local_set(vb);
                        self.fb.local_get(vb);
                        self.fb.i64x2_extract_lane(0);
                        self.fb.local_get(vb);
                        self.fb.i64x2_extract_lane(1);
                        self.fb.i64_add();
                        self.fb.local_set(self.l_t64_a);
                        self.fb.v128_const(0);
                        self.fb.local_get(self.l_t64_a);
                        self.fb.i64x2_replace_lane(0);
                    }
                    _ => unreachable!(),
                }
                self.emit_write_v128(rd);
                true
            }
            // SMAXV (0,0x0A) / UMAXV (1,0x0A) / SMINV (0,0x1A) / UMINV (1,0x1A) / ADDV (0,0x1B)
            (false, 0b01010) | (true, 0b01010) | (false, 0b11010) | (true, 0b11010) | (false, 0b11011) => {
                let emit_reduce_op = |ctx: &mut Self| match (u, opcode, size) {
                    (false, 0b01010, 0) => ctx.fb.i8x16_max_s(),
                    (false, 0b01010, 1) => ctx.fb.i16x8_max_s(),
                    (false, 0b01010, 2) => ctx.fb.i32x4_max_s(),
                    (true, 0b01010, 0) => ctx.fb.i8x16_max_u(),
                    (true, 0b01010, 1) => ctx.fb.i16x8_max_u(),
                    (true, 0b01010, 2) => ctx.fb.i32x4_max_u(),
                    (false, 0b11010, 0) => ctx.fb.i8x16_min_s(),
                    (false, 0b11010, 1) => ctx.fb.i16x8_min_s(),
                    (false, 0b11010, 2) => ctx.fb.i32x4_min_s(),
                    (true, 0b11010, 0) => ctx.fb.i8x16_min_u(),
                    (true, 0b11010, 1) => ctx.fb.i16x8_min_u(),
                    (true, 0b11010, 2) => ctx.fb.i32x4_min_u(),
                    (false, 0b11011, 0) => ctx.fb.i8x16_add(),
                    (false, 0b11011, 1) => ctx.fb.i16x8_add(),
                    (false, 0b11011, 2) => ctx.fb.i32x4_add(),
                    _ => unreachable!(),
                };
                self.emit_read_v128(rn);
                self.fb.local_set(va);
                // Tree-reduce 16B -> 8B (if q), 8B -> 4B, 4B -> 2B (if size <= 1), 2B -> 1B (if size == 0)
                if q {
                    self.fb.local_get(va);
                    self.fb.local_get(va);
                    self.fb.local_get(va);
                    self.fb.i8x16_shuffle([8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7]);
                    emit_reduce_op(self);
                    self.fb.local_set(va);
                }
                // 8B -> 4B
                self.fb.local_get(va);
                self.fb.local_get(va);
                self.fb.local_get(va);
                self.fb.i8x16_shuffle([4, 5, 6, 7, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7]);
                emit_reduce_op(self);
                self.fb.local_set(va);
                if size <= 1 {
                    // 4B -> 2B
                    self.fb.local_get(va);
                    self.fb.local_get(va);
                    self.fb.local_get(va);
                    self.fb.i8x16_shuffle([2, 3, 0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7]);
                    emit_reduce_op(self);
                    self.fb.local_set(va);
                }
                if size == 0 {
                    // 2B -> 1B
                    self.fb.local_get(va);
                    self.fb.local_get(va);
                    self.fb.local_get(va);
                    self.fb.i8x16_shuffle([1, 0, 0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7]);
                    emit_reduce_op(self);
                    self.fb.local_set(va);
                }
                self.fb.local_get(va);
                match size {
                    0 => {
                        self.fb.i8x16_extract_lane_u(0);
                        self.fb.local_set(self.l_t32_a);
                        self.fb.v128_const(0);
                        self.fb.local_get(self.l_t32_a);
                        self.fb.i8x16_replace_lane(0);
                    }
                    1 => {
                        self.fb.i16x8_extract_lane_u(0);
                        self.fb.local_set(self.l_t32_a);
                        self.fb.v128_const(0);
                        self.fb.local_get(self.l_t32_a);
                        self.fb.i16x8_replace_lane(0);
                    }
                    _ => {
                        self.fb.i32x4_extract_lane(0);
                        self.fb.local_set(self.l_t32_a);
                        self.fb.v128_const(0);
                        self.fb.local_get(self.l_t32_a);
                        self.fb.i32x4_replace_lane(0);
                    }
                }
                self.emit_write_v128(rd);
                true
            }
            _ => false,
        }
    }

    fn compile_advsimd_three_same(&mut self, insn: u32, pc: u64) -> bool {
        let q = ((insn >> 30) & 1) != 0;
        let u = ((insn >> 29) & 1) != 0;
        let size = (insn >> 22) & 3;
        let rm = (insn >> 16) & 0x1F;
        let opcode = (insn >> 11) & 0x1F;
        let rn = (insn >> 5) & 0x1F;
        let rd = insn & 0x1F;

        // Bitwise logic (opcode == 0b00011): AND/BIC/ORR/ORN/EOR/BSL/BIT/BIF
        if opcode == 0b00011 {
            match (u, size) {
                (false, 0) => {
                    // AND
                    self.emit_read_v128(rn);
                    self.emit_read_v128(rm);
                    self.fb.v128_and();
                }
                (false, 1) => {
                    // BIC: vn & !vm
                    self.emit_read_v128(rn);
                    self.emit_read_v128(rm);
                    self.fb.v128_andnot();
                }
                (false, 2) => {
                    // ORR (and MOV Vd, Vn when rn == rm!)
                    if rn == rm {
                        self.emit_read_v128(rn);
                    } else {
                        self.emit_read_v128(rn);
                        self.emit_read_v128(rm);
                        self.fb.v128_or();
                    }
                }
                (false, 3) => {
                    // ORN: vn | !vm
                    self.emit_read_v128(rn);
                    self.emit_read_v128(rm);
                    self.fb.v128_not();
                    self.fb.v128_or();
                }
                (true, 0) => {
                    // EOR
                    self.emit_read_v128(rn);
                    self.emit_read_v128(rm);
                    self.fb.v128_xor();
                }
                (true, 1) => {
                    // BSL: (vn & vd) | (vm & !vd) = bitselect(vn, vm, vd)
                    self.emit_read_v128(rn);
                    self.emit_read_v128(rm);
                    self.emit_read_v128(rd);
                    self.fb.v128_bitselect();
                }
                (true, 2) => {
                    // BIT: (vn & vm) | (vd & !vm) = bitselect(vn, vd, vm)
                    self.emit_read_v128(rn);
                    self.emit_read_v128(rd);
                    self.emit_read_v128(rm);
                    self.fb.v128_bitselect();
                }
                (true, 3) => {
                    // BIF: (vn & !vm) | (vd & vm) = bitselect(vd, vn, vm)
                    self.emit_read_v128(rd);
                    self.emit_read_v128(rn);
                    self.emit_read_v128(rm);
                    self.fb.v128_bitselect();
                }
                _ => return false,
            }
            self.emit_mask_q(q);
            self.emit_write_v128(rd);
            return true;
        }

        // Vector FP ops (opcode 0b11000..=0b11111)
        if matches!(opcode, 0b11000..=0b11111) {
            let sz_bit = (size & 1) != 0; // 0 = f32, 1 = f64
            let is_sub = (size & 2) != 0;
            if sz_bit && !q {
                return false;
            }
            // Skip pairwise (u && ...)
            let is_pairwise = u && ((opcode == 0b11010 && !is_sub) || opcode == 0b11110 || opcode == 0b11000);
            if is_pairwise {
                return false;
            }
            match (u, is_sub, opcode) {
                (false, false, 0b11010) => {
                    // FADD
                    self.emit_read_v128(rn);
                    self.emit_read_v128(rm);
                    if !sz_bit { self.fb.f32x4_add(); } else { self.fb.f64x2_add(); }
                }
                (false, true, 0b11010) => {
                    // FSUB
                    self.emit_read_v128(rn);
                    self.emit_read_v128(rm);
                    if !sz_bit { self.fb.f32x4_sub(); } else { self.fb.f64x2_sub(); }
                }
                (true, false, 0b11011) => {
                    // FMUL
                    self.emit_read_v128(rn);
                    self.emit_read_v128(rm);
                    if !sz_bit { self.fb.f32x4_mul(); } else { self.fb.f64x2_mul(); }
                }
                (true, false, 0b11111) => {
                    // FDIV
                    self.emit_read_v128(rn);
                    self.emit_read_v128(rm);
                    if !sz_bit { self.fb.f32x4_div(); } else { self.fb.f64x2_div(); }
                }
                (false, false, 0b11110) => {
                    // FMAX
                    self.emit_read_v128(rn);
                    self.emit_read_v128(rm);
                    if !sz_bit { self.fb.f32x4_max(); } else { self.fb.f64x2_max(); }
                }
                (false, true, 0b11110) => {
                    // FMIN
                    self.emit_read_v128(rn);
                    self.emit_read_v128(rm);
                    if !sz_bit { self.fb.f32x4_min(); } else { self.fb.f64x2_min(); }
                }
                (false, false, 0b11100) => {
                    // FCMEQ
                    self.emit_read_v128(rn);
                    self.emit_read_v128(rm);
                    if !sz_bit { self.fb.f32x4_eq(); } else { self.fb.f64x2_eq(); }
                }
                (true, false, 0b11100) => {
                    // FCMGE
                    self.emit_read_v128(rn);
                    self.emit_read_v128(rm);
                    if !sz_bit { self.fb.f32x4_ge(); } else { self.fb.f64x2_ge(); }
                }
                (true, true, 0b11100) => {
                    // FCMGT
                    self.emit_read_v128(rn);
                    self.emit_read_v128(rm);
                    if !sz_bit { self.fb.f32x4_gt(); } else { self.fb.f64x2_gt(); }
                }
                (false, _, 0b11001) => {
                    // FMLA (is_sub=false) / FMLS (is_sub=true): Relaxed SIMD FMA or per-lane exact IEEE-754 FMA.
                    if !sz_bit {
                        if self.opts.enable_relaxed_simd {
                            self.emit_read_v128(rn);
                            self.emit_read_v128(rm);
                            self.emit_read_v128(rd);
                            if is_sub {
                                self.fb.f32x4_relaxed_nmadd();
                            } else {
                                self.fb.f32x4_relaxed_madd();
                            }
                            self.emit_mask_q(q);
                            self.emit_write_v128(rd);
                            return true;
                        }
                        let Some(fma_fn) = self.fn_fma_f32 else { return false };
                        let nlanes = if q { 4u8 } else { 2u8 };
                        let out = self.l_v128_a.unwrap();
                        self.fb.v128_const(0);
                        self.fb.local_set(out);
                        for lane in 0..nlanes {
                            self.fb.local_get(out);
                            self.emit_read_v128(rn);
                            self.fb.f32x4_extract_lane(lane);
                            if is_sub { self.fb.f32_neg(); }
                            self.emit_read_v128(rm);
                            self.fb.f32x4_extract_lane(lane);
                            self.emit_read_v128(rd);
                            self.fb.f32x4_extract_lane(lane);
                            self.fb.call(fma_fn);
                            self.fb.f32x4_replace_lane(lane);
                            self.fb.local_set(out);
                        }
                        self.fb.local_get(out);
                        self.emit_write_v128(rd);
                        return true;
                    } else {
                        if self.opts.enable_relaxed_simd {
                            self.emit_read_v128(rn);
                            self.emit_read_v128(rm);
                            self.emit_read_v128(rd);
                            if is_sub {
                                self.fb.f64x2_relaxed_nmadd();
                            } else {
                                self.fb.f64x2_relaxed_madd();
                            }
                            self.emit_write_v128(rd);
                            return true;
                        }
                        let Some(fma_fn) = self.fn_fma_f64 else { return false };
                        let g_fb = self.g_fma_fallback.unwrap();
                        let out = self.l_v128_a.unwrap();
                        let fb_any = self.l_t32_a;
                        self.fb.i32_const(0);
                        self.fb.local_set(fb_any);
                        self.fb.v128_const(0);
                        self.fb.local_set(out);
                        for lane in 0..2u8 {
                            self.fb.local_get(out);
                            self.emit_read_v128(rn);
                            self.fb.f64x2_extract_lane(lane);
                            if is_sub { self.fb.f64_neg(); }
                            self.emit_read_v128(rm);
                            self.fb.f64x2_extract_lane(lane);
                            self.emit_read_v128(rd);
                            self.fb.f64x2_extract_lane(lane);
                            self.fb.call(fma_fn);
                            self.fb.f64x2_replace_lane(lane);
                            self.fb.local_set(out);
                            self.fb.local_get(fb_any);
                            self.fb.global_get(g_fb);
                            self.fb.i32_or();
                            self.fb.local_set(fb_any);
                        }
                        self.fb.local_get(fb_any);
                        self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
                        self.emit_interp_fallback_inline_fp(pc);
                        self.fb.else_();
                        self.fb.local_get(out);
                        self.emit_write_v128(rd);
                        self.pop_end();
                        return true;
                    }
                }
                _ => return false,
            }
            self.emit_mask_q(q);
            self.emit_write_v128(rd);
            return true;
        }

        // Integer lane ops (8B/16B/4H/8H/2S/4S/2D)
        if size == 3 && !q {
            return false;
        }

        match (u, opcode) {
            // ADD
            (false, 0b10000) => {
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                match size {
                    0 => self.fb.i8x16_add(),
                    1 => self.fb.i16x8_add(),
                    2 => self.fb.i32x4_add(),
                    _ => self.fb.i64x2_add(),
                }
            }
            // SUB
            (true, 0b10000) => {
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                match size {
                    0 => self.fb.i8x16_sub(),
                    1 => self.fb.i16x8_sub(),
                    2 => self.fb.i32x4_sub(),
                    _ => self.fb.i64x2_sub(),
                }
            }
            // MUL (8B/16B, 4H/8H, 2S/4S, 2D)
            (false, 0b10011) => {
                self.emit_vec_mul(rn, rm, size);
            }
            // MLA (u=false) / MLS (u=true)
            (_, 0b10010) if size < 3 => {
                self.emit_read_v128(rd);
                self.emit_vec_mul(rn, rm, size);
                match (u, size) {
                    (false, 0) => self.fb.i8x16_add(),
                    (false, 1) => self.fb.i16x8_add(),
                    (false, _) => self.fb.i32x4_add(),
                    (true, 0) => self.fb.i8x16_sub(),
                    (true, 1) => self.fb.i16x8_sub(),
                    (true, _) => self.fb.i32x4_sub(),
                }
            }
            // CMEQ
            (true, 0b10001) => {
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                match size {
                    0 => self.fb.i8x16_eq(),
                    1 => self.fb.i16x8_eq(),
                    2 => self.fb.i32x4_eq(),
                    _ => self.fb.i64x2_eq(),
                }
            }
            // CMTST: (vn & vm) != 0
            (false, 0b10001) => {
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                self.fb.v128_and();
                self.fb.v128_const(0);
                match size {
                    0 => self.fb.i8x16_ne(),
                    1 => self.fb.i16x8_ne(),
                    2 => self.fb.i32x4_ne(),
                    _ => self.fb.i64x2_ne(),
                }
            }
            // CMGT (signed >)
            (false, 0b00110) => {
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                match size {
                    0 => self.fb.i8x16_gt_s(),
                    1 => self.fb.i16x8_gt_s(),
                    2 => self.fb.i32x4_gt_s(),
                    _ => self.fb.i64x2_gt_s(),
                }
            }
            // CMGE (signed >=)
            (false, 0b00111) => {
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                match size {
                    0 => self.fb.i8x16_ge_s(),
                    1 => self.fb.i16x8_ge_s(),
                    2 => self.fb.i32x4_ge_s(),
                    _ => self.fb.i64x2_ge_s(),
                }
            }
            // CMHI (unsigned >)
            (true, 0b00110) => {
                if size == 3 {
                    // Unsigned 64x2 compare via sign-bit bias XOR 0x8000...
                    let bias = (0x8000_0000_0000_0000u128) | (0x8000_0000_0000_0000u128 << 64);
                    self.emit_read_v128(rn);
                    self.fb.v128_const(bias);
                    self.fb.v128_xor();
                    self.emit_read_v128(rm);
                    self.fb.v128_const(bias);
                    self.fb.v128_xor();
                    self.fb.i64x2_gt_s();
                } else {
                    self.emit_read_v128(rn);
                    self.emit_read_v128(rm);
                    match size {
                        0 => self.fb.i8x16_gt_u(),
                        1 => self.fb.i16x8_gt_u(),
                        _ => self.fb.i32x4_gt_u(),
                    }
                }
            }
            // CMHS (unsigned >=)
            (true, 0b00111) => {
                if size == 3 {
                    let bias = (0x8000_0000_0000_0000u128) | (0x8000_0000_0000_0000u128 << 64);
                    self.emit_read_v128(rn);
                    self.fb.v128_const(bias);
                    self.fb.v128_xor();
                    self.emit_read_v128(rm);
                    self.fb.v128_const(bias);
                    self.fb.v128_xor();
                    self.fb.i64x2_ge_s();
                } else {
                    self.emit_read_v128(rn);
                    self.emit_read_v128(rm);
                    match size {
                        0 => self.fb.i8x16_ge_u(),
                        1 => self.fb.i16x8_ge_u(),
                        _ => self.fb.i32x4_ge_u(),
                    }
                }
            }
            // SMAX / SMIN / UMAX / UMIN (8/16/32-bit)
            (false, 0b01100) if size < 3 => {
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                match size { 0 => self.fb.i8x16_max_s(), 1 => self.fb.i16x8_max_s(), _ => self.fb.i32x4_max_s() }
            }
            (false, 0b01101) if size < 3 => {
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                match size { 0 => self.fb.i8x16_min_s(), 1 => self.fb.i16x8_min_s(), _ => self.fb.i32x4_min_s() }
            }
            (true, 0b01100) if size < 3 => {
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                match size { 0 => self.fb.i8x16_max_u(), 1 => self.fb.i16x8_max_u(), _ => self.fb.i32x4_max_u() }
            }
            (true, 0b01101) if size < 3 => {
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                match size { 0 => self.fb.i8x16_min_u(), 1 => self.fb.i16x8_min_u(), _ => self.fb.i32x4_min_u() }
            }
            _ => return false,
        }

        self.emit_mask_q(q);
        self.emit_write_v128(rd);
        true
    }

    fn emit_vec_mul(&mut self, rn: u32, rm: u32, size: u32) {
        match size {
            0 => {
                // i8x16 multiply via extmul_low_u + extmul_high_u + shuffle even bytes!
                let va = self.l_v128_a.unwrap();
                let vb = self.l_v128_b.unwrap();
                self.emit_read_v128(rn);
                self.fb.local_set(va);
                self.emit_read_v128(rm);
                self.fb.local_set(vb);

                self.fb.local_get(va);
                self.fb.local_get(vb);
                self.fb.i16x8_extmul_low_i8x16_u();
                self.fb.local_get(va);
                self.fb.local_get(vb);
                self.fb.i16x8_extmul_high_i8x16_u();
                self.fb.i8x16_shuffle([
                    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
                ]);
            }
            1 => {
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                self.fb.i16x8_mul();
            }
            2 => {
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                self.fb.i32x4_mul();
            }
            _ => {
                self.emit_read_v128(rn);
                self.emit_read_v128(rm);
                self.fb.i64x2_mul();
            }
        }
    }

    fn compile_advsimd_two_reg_misc(&mut self, insn: u32) -> bool {
        let q = ((insn >> 30) & 1) != 0;
        let u = ((insn >> 29) & 1) != 0;
        let size = (insn >> 22) & 3;
        let opcode = (insn >> 12) & 0x1F;
        let rn = (insn >> 5) & 0x1F;
        let rd = insn & 0x1F;

        match (u, size, opcode) {
            // NOT (MVN)
            (true, 0, 0b00101) => {
                self.emit_read_v128(rn);
                self.fb.v128_not();
            }
            // CNT (popcount per byte -> native `i8x16.popcnt`!)
            (false, 0, 0b00101) => {
                self.emit_read_v128(rn);
                self.fb.i8x16_popcnt();
            }
            // REV64
            (false, 0..=2, 0b00000) => {
                let ebytes = 1usize << size;
                let per64 = 8 / ebytes;
                let mut shuf = [0u8; 16];
                for c in 0..2 {
                    for i in 0..per64 {
                        let dst = c * 8 + (per64 - 1 - i) * ebytes;
                        let src = c * 8 + i * ebytes;
                        for b in 0..ebytes {
                            shuf[dst + b] = (src + b) as u8;
                        }
                    }
                }
                self.emit_read_v128(rn);
                self.emit_read_v128(rn);
                self.fb.i8x16_shuffle(shuf);
            }
            // REV32
            (true, 0..=1, 0b00000) => {
                let ebytes = 1usize << size;
                let per32 = 4 / ebytes;
                let mut shuf = [0u8; 16];
                for c in 0..4 {
                    for i in 0..per32 {
                        let dst = c * 4 + (per32 - 1 - i) * ebytes;
                        let src = c * 4 + i * ebytes;
                        for b in 0..ebytes {
                            shuf[dst + b] = (src + b) as u8;
                        }
                    }
                }
                self.emit_read_v128(rn);
                self.emit_read_v128(rn);
                self.fb.i8x16_shuffle(shuf);
            }
            // REV16
            (false, 0, 0b00001) => {
                self.emit_read_v128(rn);
                self.emit_read_v128(rn);
                self.fb.i8x16_shuffle([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14]);
            }
            // SADDLP / UADDLP (opcode=0b00010) and SADALP / UADALP (opcode=0b00110)
            (_, 0..=2, 0b00010 | 0b00110) => {
                let accumulate = opcode == 0b00110;
                if accumulate {
                    self.emit_read_v128(rd);
                }
                match size {
                    0 => {
                        self.emit_read_v128(rn);
                        if u {
                            self.fb.i16x8_extadd_pairwise_i8x16_u();
                        } else {
                            self.fb.i16x8_extadd_pairwise_i8x16_s();
                        }
                        if accumulate {
                            self.fb.i16x8_add();
                        }
                    }
                    1 => {
                        self.emit_read_v128(rn);
                        if u {
                            self.fb.i32x4_extadd_pairwise_i16x8_u();
                        } else {
                            self.fb.i32x4_extadd_pairwise_i16x8_s();
                        }
                        if accumulate {
                            self.fb.i32x4_add();
                        }
                    }
                    _ => {
                        let va = self.l_v128_a.unwrap();
                        self.emit_read_v128(rn);
                        self.fb.local_set(va);
                        // Even i32 lanes [0, 2] -> i64x2
                        self.fb.local_get(va);
                        self.fb.local_get(va);
                        self.fb.i8x16_shuffle([
                            0, 1, 2, 3, 8, 9, 10, 11, 0, 0, 0, 0, 0, 0, 0, 0,
                        ]);
                        if u {
                            self.fb.i64x2_extend_low_i32x4_u();
                        } else {
                            self.fb.i64x2_extend_low_i32x4_s();
                        }
                        // Odd i32 lanes [1, 3] -> i64x2
                        self.fb.local_get(va);
                        self.fb.local_get(va);
                        self.fb.i8x16_shuffle([
                            4, 5, 6, 7, 12, 13, 14, 15, 0, 0, 0, 0, 0, 0, 0, 0,
                        ]);
                        if u {
                            self.fb.i64x2_extend_low_i32x4_u();
                        } else {
                            self.fb.i64x2_extend_low_i32x4_s();
                        }
                        self.fb.i64x2_add();
                        if accumulate {
                            self.fb.i64x2_add();
                        }
                    }
                }
            }
            // XTN (Q=0) / XTN2 (Q=1): extract narrow 8H->8B, 4S->4H, 2D->2S
            (false, 0..=2, 0b10010) => {
                let narrow8: [u8; 8] = match size {
                    0 => [0, 2, 4, 6, 8, 10, 12, 14],
                    1 => [0, 1, 4, 5, 8, 9, 12, 13],
                    _ => [0, 1, 2, 3, 8, 9, 10, 11],
                };
                if !q {
                    let mut shuf = [16u8; 16];
                    shuf[..8].copy_from_slice(&narrow8);
                    self.emit_read_v128(rn);
                    self.fb.v128_const(0);
                    self.fb.i8x16_shuffle(shuf);
                } else {
                    let mut shuf = [0u8; 16];
                    for i in 0..8 {
                        shuf[i] = i as u8;
                        shuf[8 + i] = 16 + narrow8[i];
                    }
                    self.emit_read_v128(rd);
                    self.emit_read_v128(rn);
                    self.fb.i8x16_shuffle(shuf);
                }
                self.emit_write_v128(rd);
                return true;
            }
            // Vector FP: FABS, FNEG, FSQRT
            (false, 2, 0b01111) => { self.emit_read_v128(rn); self.fb.f32x4_abs(); }
            (false, 3, 0b01111) if q => { self.emit_read_v128(rn); self.fb.f64x2_abs(); }
            (true, 2, 0b01111) => { self.emit_read_v128(rn); self.fb.f32x4_neg(); }
            (true, 3, 0b01111) if q => { self.emit_read_v128(rn); self.fb.f64x2_neg(); }
            (true, 2, 0b11111) => { self.emit_read_v128(rn); self.fb.f32x4_sqrt(); }
            (true, 3, 0b11111) if q => { self.emit_read_v128(rn); self.fb.f64x2_sqrt(); }
            // Integer CMEQ #0, CMGT #0, CMGE #0, CMLE #0, CMLT #0, ABS, NEG
            (false, _, 0b01001) if size < 3 || q => {
                self.emit_read_v128(rn);
                self.fb.v128_const(0);
                match size { 0 => self.fb.i8x16_eq(), 1 => self.fb.i16x8_eq(), 2 => self.fb.i32x4_eq(), _ => self.fb.i64x2_eq() }
            }
            (false, _, 0b01000) if size < 3 || q => {
                self.emit_read_v128(rn);
                self.fb.v128_const(0);
                match size { 0 => self.fb.i8x16_gt_s(), 1 => self.fb.i16x8_gt_s(), 2 => self.fb.i32x4_gt_s(), _ => self.fb.i64x2_gt_s() }
            }
            (true, _, 0b01000) if size < 3 || q => {
                self.emit_read_v128(rn);
                self.fb.v128_const(0);
                match size { 0 => self.fb.i8x16_ge_s(), 1 => self.fb.i16x8_ge_s(), 2 => self.fb.i32x4_ge_s(), _ => self.fb.i64x2_ge_s() }
            }
            (true, _, 0b01001) if size < 3 || q => {
                self.emit_read_v128(rn);
                self.fb.v128_const(0);
                match size { 0 => self.fb.i8x16_le_s(), 1 => self.fb.i16x8_le_s(), 2 => self.fb.i32x4_le_s(), _ => self.fb.i64x2_le_s() }
            }
            (false, _, 0b01010) if size < 3 || q => {
                self.emit_read_v128(rn);
                self.fb.v128_const(0);
                match size { 0 => self.fb.i8x16_lt_s(), 1 => self.fb.i16x8_lt_s(), 2 => self.fb.i32x4_lt_s(), _ => self.fb.i64x2_lt_s() }
            }
            (false, _, 0b01011) if size < 3 || q => {
                self.emit_read_v128(rn);
                match size { 0 => self.fb.i8x16_abs(), 1 => self.fb.i16x8_abs(), 2 => self.fb.i32x4_abs(), _ => self.fb.i64x2_abs() }
            }
            (true, _, 0b01011) if size < 3 || q => {
                self.emit_read_v128(rn);
                match size { 0 => self.fb.i8x16_neg(), 1 => self.fb.i16x8_neg(), 2 => self.fb.i32x4_neg(), _ => self.fb.i64x2_neg() }
            }
            _ => return false,
        }

        self.emit_mask_q(q);
        self.emit_write_v128(rd);
        true
    }

    fn compile_advsimd_shift_imm(&mut self, insn: u32) -> bool {
        let q = ((insn >> 30) & 1) != 0;
        let u = ((insn >> 29) & 1) != 0;
        let immh = (insn >> 19) & 0xF;
        let immb = (insn >> 16) & 7;
        let opcode = (insn >> 11) & 0x1F;
        let rn = (insn >> 5) & 0x1F;
        let rd = insn & 0x1F;

        let highest = 31 - immh.leading_zeros(); // 0=B, 1=H, 2=S, 3=D
        if highest == 3 && !q {
            return false;
        }
        let esize = 8u32 << highest;
        let immhb = (immh << 3) | immb;
        let shift_right = (2 * esize) - immhb;
        let shift_left = immhb - esize;

        match (u, opcode) {
            // SHL
            (false, 0b01010) => {
                self.emit_read_v128(rn);
                self.fb.i32_const(shift_left as i32);
                match highest {
                    0 => self.fb.i8x16_shl(),
                    1 => self.fb.i16x8_shl(),
                    2 => self.fb.i32x4_shl(),
                    _ => self.fb.i64x2_shl(),
                }
            }
            // USHR (careful: shift_right == esize must produce 0, NOT shift by 0!)
            (true, 0b00000) => {
                if shift_right >= esize {
                    self.fb.v128_const(0);
                } else {
                    self.emit_read_v128(rn);
                    self.fb.i32_const(shift_right as i32);
                    match highest {
                        0 => self.fb.i8x16_shr_u(),
                        1 => self.fb.i16x8_shr_u(),
                        2 => self.fb.i32x4_shr_u(),
                        _ => self.fb.i64x2_shr_u(),
                    }
                }
            }
            // SSHR (careful: shift_right == esize must shift by esize - 1 to propagate sign bit!)
            (false, 0b00000) => {
                let sh = shift_right.min(esize - 1);
                self.emit_read_v128(rn);
                self.fb.i32_const(sh as i32);
                match highest {
                    0 => self.fb.i8x16_shr_s(),
                    1 => self.fb.i16x8_shr_s(),
                    2 => self.fb.i32x4_shr_s(),
                    _ => self.fb.i64x2_shr_s(),
                }
            }
            _ => return false,
        }

        self.emit_mask_q(q);
        self.emit_write_v128(rd);
        true
    }
}
