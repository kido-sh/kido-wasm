//! Lazy NZCV condition-code tracking, predicate fusion, and materialization.

use crate::compile::CompilerCtx;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LazyFlags {
    Materialized,
    Sub { is_64: bool },
    SubImm { is_64: bool, res_local: u32, imm: u64 },
    CmpImm { is_64: bool, lhs_local: u32, imm: u64 },
    CmpReg { is_64: bool, lhs_local: u32, rhs_local: u32 },
    Add { is_64: bool },
    AddImm { is_64: bool, res_local: u32, imm: u64 },
    Logic { is_64: bool, res_local: u32 },
    Fcmp { is_64: bool },
    FcmpZero { is_64: bool },
}

#[inline]
pub(crate) fn eval_const_nzcv(cond: u32, nzcv_imm: u32) -> bool {
    let n = ((nzcv_imm >> 3) & 1) != 0;
    let z = ((nzcv_imm >> 2) & 1) != 0;
    let c = ((nzcv_imm >> 1) & 1) != 0;
    let v = (nzcv_imm & 1) != 0;
    match cond & 0xF {
        0 => z,
        1 => !z,
        2 => c,
        3 => !c,
        4 => n,
        5 => !n,
        6 => v,
        7 => !v,
        8 => c && !z,
        9 => !c || z,
        10 => n == v,
        11 => n != v,
        12 => !z && (n == v),
        13 => z || (n != v),
        _ => true,
    }
}

impl<'a> CompilerCtx<'a> {
    /// Ensure lazy flags do not alias `loc` before `loc` is overwritten.
    pub(crate) fn detach_lazy_if_uses(&mut self, loc: u32) {
        if let Some(a) = self.block_mem_anchor {
            if a.rn_local == Some(loc) {
                self.block_mem_anchor = None;
            }
        }
        match self.lazy_flags {
            LazyFlags::SubImm { is_64, res_local, imm } if res_local == loc => {
                let dst = self.l_fl_res.unwrap();
                self.fb.local_get(loc);
                self.fb.local_set(dst);
                self.lazy_flags = LazyFlags::SubImm { is_64, res_local: dst, imm };
            }
            LazyFlags::AddImm { is_64, res_local, imm } if res_local == loc => {
                let dst = self.l_fl_res.unwrap();
                self.fb.local_get(loc);
                self.fb.local_set(dst);
                self.lazy_flags = LazyFlags::AddImm { is_64, res_local: dst, imm };
            }
            LazyFlags::Logic { is_64, res_local } if res_local == loc => {
                let dst = self.l_fl_res.unwrap();
                self.fb.local_get(loc);
                self.fb.local_set(dst);
                self.lazy_flags = LazyFlags::Logic { is_64, res_local: dst };
            }
            LazyFlags::CmpImm { is_64, lhs_local, imm } if lhs_local == loc => {
                let dst = self.l_fl_lhs.unwrap();
                self.fb.local_get(loc);
                self.fb.local_set(dst);
                self.lazy_flags = LazyFlags::CmpImm { is_64, lhs_local: dst, imm };
            }
            LazyFlags::CmpReg { is_64, mut lhs_local, mut rhs_local }
                if lhs_local == loc || rhs_local == loc =>
            {
                if lhs_local == loc {
                    let dst = self.l_fl_lhs.unwrap();
                    self.fb.local_get(loc);
                    self.fb.local_set(dst);
                    lhs_local = dst;
                }
                if rhs_local == loc {
                    let dst = self.l_fl_rhs.unwrap();
                    self.fb.local_get(loc);
                    self.fb.local_set(dst);
                    rhs_local = dst;
                }
                self.lazy_flags = LazyFlags::CmpReg { is_64, lhs_local, rhs_local };
            }
            _ => {}
        }
    }

    // ---- Lazy NZCV evaluation & materialization ----
    pub(crate) fn emit_eval_cond(&mut self, cond: u32) {
        if (cond & 0xE) == 0xE {
            self.fb.i32_const(1);
            return;
        }
        match self.lazy_flags {
            LazyFlags::Materialized => {
                self.emit_eval_cond_from_nzcv(cond);
            }
            LazyFlags::CmpImm { is_64, lhs_local, imm } => {
                self.stats.num_fused_conds += 1;
                self.emit_eval_sub_cond(is_64, cond, Some(lhs_local), None, Some(imm), None);
            }
            LazyFlags::CmpReg { is_64, lhs_local, rhs_local } => {
                self.stats.num_fused_conds += 1;
                self.emit_eval_sub_cond(is_64, cond, Some(lhs_local), Some(rhs_local), None, None);
            }
            LazyFlags::Sub { is_64 } => {
                self.stats.num_fused_conds += 1;
                self.emit_eval_sub_cond(
                    is_64,
                    cond,
                    Some(self.l_fl_lhs.unwrap()),
                    Some(self.l_fl_rhs.unwrap()),
                    None,
                    Some(self.l_fl_res.unwrap()),
                );
            }
            LazyFlags::SubImm { is_64, res_local, imm } => {
                self.stats.num_fused_conds += 1;
                // Reconstruct lhs only when needed; EQ/NE/MI/PL directly inspect `res_local`!
                match cond {
                    0 => {
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_eqz(); } else { self.fb.i32_wrap_i64(); self.fb.i32_eqz(); }
                    }
                    1 => {
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_const(0); self.fb.i64_ne(); }
                        else { self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_ne(); }
                    }
                    4 => {
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_const(0); self.fb.i64_lt_s(); }
                        else { self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_lt_s(); }
                    }
                    5 => {
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_const(0); self.fb.i64_ge_s(); }
                        else { self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_ge_s(); }
                    }
                    6 | 7 if imm > 0 && (if is_64 { (imm as i64) > 0 } else { (imm as u32 as i32) > 0 }) => {
                        // Fast constant-sub overflow: `lhs - imm` overflows signed iff
                        // `res in [INT_MIN - imm, INT_MIN - 1]` <=> `(res - (INT_MIN - imm)) <u imm`!
                        self.fb.local_get(res_local);
                        if is_64 {
                            let lo = (i64::MIN as u64).wrapping_sub(imm);
                            self.fb.i64_const(lo as i64);
                            self.fb.i64_sub();
                            self.fb.i64_const(imm as i64);
                            if cond == 6 { self.fb.i64_lt_u(); } else { self.fb.i64_ge_u(); }
                        } else {
                            let imm32 = imm as u32;
                            let lo = (i32::MIN as u32).wrapping_sub(imm32);
                            self.fb.i32_wrap_i64();
                            self.fb.i32_const(lo as i32);
                            self.fb.i32_sub();
                            self.fb.i32_const(imm32 as i32);
                            if cond == 6 { self.fb.i32_lt_u(); } else { self.fb.i32_ge_u(); }
                        }
                    }
                    _ => {
                        // Reconstruct lhs = res + imm into l_t64_c
                        self.fb.local_get(res_local);
                        self.fb.i64_const(imm as i64);
                        self.fb.i64_add();
                        self.fb.local_set(self.l_t64_c);
                        self.emit_eval_sub_cond(is_64, cond, Some(self.l_t64_c), None, Some(imm), Some(res_local));
                    }
                }
            }
            LazyFlags::Logic { is_64, res_local } => {
                self.stats.num_fused_conds += 1;
                match cond {
                    0 => {
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_eqz(); } else { self.fb.i32_wrap_i64(); self.fb.i32_eqz(); }
                    }
                    1 => {
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_const(0); self.fb.i64_ne(); }
                        else { self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_ne(); }
                    }
                    2 | 6 | 8 => self.fb.i32_const(0), // C=0, V=0
                    3 | 7 | 9 => self.fb.i32_const(1),
                    4 | 11 => {
                        // MI / LT (since V=0, N!=V <=> N==1)
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_const(0); self.fb.i64_lt_s(); }
                        else { self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_lt_s(); }
                    }
                    5 | 10 => {
                        // PL / GE (since V=0, N==V <=> N==0)
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_const(0); self.fb.i64_ge_s(); }
                        else { self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_ge_s(); }
                    }
                    12 => {
                        // GT: res >s 0
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_const(0); self.fb.i64_gt_s(); }
                        else { self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_gt_s(); }
                    }
                    13 => {
                        // LE: res <=s 0
                        self.fb.local_get(res_local);
                        if is_64 { self.fb.i64_const(0); self.fb.i64_le_s(); }
                        else { self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_le_s(); }
                    }
                    _ => self.fb.i32_const(1),
                }
            }
            LazyFlags::Add { is_64 } => {
                let res_local = self.l_fl_res.unwrap();
                let lhs_local = self.l_fl_lhs.unwrap();
                let rhs_local = self.l_fl_rhs.unwrap();
                match cond {
                    0..=5 => {
                        self.stats.num_fused_conds += 1;
                        self.emit_eval_add_fast_cond(is_64, cond, lhs_local, res_local);
                    }
                    6 | 7 => {
                        self.stats.num_fused_conds += 1;
                        self.emit_eval_add_overflow_cond(is_64, cond, lhs_local, rhs_local, res_local);
                    }
                    _ => {
                        self.emit_materialize_lazy_flags();
                        self.emit_eval_cond_from_nzcv(cond);
                    }
                }
            }
            LazyFlags::AddImm { is_64, res_local, imm } => {
                match cond {
                    0 | 1 | 4 | 5 => {
                        self.stats.num_fused_conds += 1;
                        self.emit_eval_add_fast_cond(is_64, cond, res_local, res_local);
                    }
                    2 | 3 => {
                        self.stats.num_fused_conds += 1;
                        self.fb.local_get(res_local);
                        self.fb.i64_const(imm as i64);
                        self.fb.i64_sub();
                        self.fb.local_set(self.l_t64_c);
                        self.emit_eval_add_fast_cond(is_64, cond, self.l_t64_c, res_local);
                    }
                    6 | 7 if imm > 0 && (if is_64 { (imm as i64) > 0 } else { (imm as u32 as i32) > 0 }) => {
                        // Fast constant-add overflow: `lhs + imm` overflows signed iff
                        // `res in [INT_MIN, INT_MIN + imm - 1]` <=> `(res - INT_MIN) <u imm`!
                        self.stats.num_fused_conds += 1;
                        self.fb.local_get(res_local);
                        if is_64 {
                            self.fb.i64_const(i64::MIN);
                            self.fb.i64_sub();
                            self.fb.i64_const(imm as i64);
                            if cond == 6 { self.fb.i64_lt_u(); } else { self.fb.i64_ge_u(); }
                        } else {
                            self.fb.i32_wrap_i64();
                            self.fb.i32_const(i32::MIN);
                            self.fb.i32_sub();
                            self.fb.i32_const(imm as u32 as i32);
                            if cond == 6 { self.fb.i32_lt_u(); } else { self.fb.i32_ge_u(); }
                        }
                    }
                    _ => {
                        self.emit_materialize_lazy_flags();
                        self.emit_eval_cond_from_nzcv(cond);
                    }
                }
            }
            LazyFlags::Fcmp { is_64 } => {
                self.stats.num_fused_conds += 1;
                self.emit_eval_fcmp_cond(is_64, false, cond);
            }
            LazyFlags::FcmpZero { is_64 } => {
                self.stats.num_fused_conds += 1;
                self.emit_eval_fcmp_cond(is_64, true, cond);
            }
        }
    }

    /// Evaluate ARM64 condition `cond` (`0..13`) directly from lazy `FCMP` operands with exact
    /// IEEE-754 NaN semantics (`EQ: ZC`, `LT: N`, `GT: C`, `NaN: CV`).
    fn emit_eval_fcmp_cond(&mut self, is_64: bool, cmp_zero: bool, cond: u32) {
        let a = if is_64 {
            self.l_fl_f64_a.unwrap()
        } else {
            self.l_fl_f32_a.unwrap()
        };
        let b_opt = if cmp_zero {
            None
        } else {
            Some(if is_64 {
                self.l_fl_f64_b.unwrap()
            } else {
                self.l_fl_f32_b.unwrap()
            })
        };
        let push_pair = |ctx: &mut Self| {
            ctx.fb.local_get(a);
            if let Some(b) = b_opt {
                ctx.fb.local_get(b);
            } else if is_64 {
                ctx.fb.f64_const(0.0);
            } else {
                ctx.fb.f32_const(0.0);
            }
        };
        match cond {
            0 => {
                // EQ: a == b
                push_pair(self);
                if is_64 { self.fb.f64_eq(); } else { self.fb.f32_eq(); }
            }
            1 => {
                // NE: a != b (true on NaN)
                push_pair(self);
                if is_64 { self.fb.f64_ne(); } else { self.fb.f32_ne(); }
            }
            2 | 5 => {
                // CS/HS / PL: !(a < b) (EQ, GT, NaN)
                push_pair(self);
                if is_64 { self.fb.f64_lt(); } else { self.fb.f32_lt(); }
                self.fb.i32_eqz();
            }
            3 | 4 => {
                // CC/LO / MI: a < b
                push_pair(self);
                if is_64 { self.fb.f64_lt(); } else { self.fb.f32_lt(); }
            }
            6 => {
                // VS (unordered / NaN): a != a || b != b
                self.fb.local_get(a);
                self.fb.local_get(a);
                if is_64 { self.fb.f64_ne(); } else { self.fb.f32_ne(); }
                if let Some(b) = b_opt {
                    self.fb.local_get(b);
                    self.fb.local_get(b);
                    if is_64 { self.fb.f64_ne(); } else { self.fb.f32_ne(); }
                    self.fb.i32_or();
                }
            }
            7 => {
                // VC (ordered): a == a && b == b
                self.fb.local_get(a);
                self.fb.local_get(a);
                if is_64 { self.fb.f64_eq(); } else { self.fb.f32_eq(); }
                if let Some(b) = b_opt {
                    self.fb.local_get(b);
                    self.fb.local_get(b);
                    if is_64 { self.fb.f64_eq(); } else { self.fb.f32_eq(); }
                    self.fb.i32_and();
                }
            }
            8 => {
                // HI: !(a <= b) (GT, NaN)
                push_pair(self);
                if is_64 { self.fb.f64_le(); } else { self.fb.f32_le(); }
                self.fb.i32_eqz();
            }
            9 => {
                // LS: a <= b (LT, EQ)
                push_pair(self);
                if is_64 { self.fb.f64_le(); } else { self.fb.f32_le(); }
            }
            10 => {
                // GE: a >= b (EQ, GT)
                push_pair(self);
                if is_64 { self.fb.f64_ge(); } else { self.fb.f32_ge(); }
            }
            11 => {
                // LT: !(a >= b) (LT, NaN)
                push_pair(self);
                if is_64 { self.fb.f64_ge(); } else { self.fb.f32_ge(); }
                self.fb.i32_eqz();
            }
            12 => {
                // GT: a > b (GT only)
                push_pair(self);
                if is_64 { self.fb.f64_gt(); } else { self.fb.f32_gt(); }
            }
            13 => {
                // LE: !(a > b) (LT, EQ, NaN)
                push_pair(self);
                if is_64 { self.fb.f64_gt(); } else { self.fb.f32_gt(); }
                self.fb.i32_eqz();
            }
            _ => self.fb.i32_const(1),
        }
    }

    /// Evaluate `VS` (6) or `VC` (7) directly for `res = lhs + rhs`: `V = ((lhs ^ res) & (rhs ^ res)) <s 0`.
    pub(crate) fn emit_eval_add_overflow_cond(&mut self, is_64: bool, cond: u32, lhs_loc: u32, rhs_loc: u32, res_loc: u32) {
        if is_64 {
            self.fb.local_get(lhs_loc);
            self.fb.local_get(res_loc);
            self.fb.i64_xor();
            self.fb.local_get(rhs_loc);
            self.fb.local_get(res_loc);
            self.fb.i64_xor();
            self.fb.i64_and();
            self.fb.i64_const(0);
            if cond == 6 { self.fb.i64_lt_s(); } else { self.fb.i64_ge_s(); }
        } else {
            self.fb.local_get(lhs_loc);
            self.fb.i32_wrap_i64();
            self.fb.local_get(res_loc);
            self.fb.i32_wrap_i64();
            self.fb.i32_xor();
            self.fb.local_get(rhs_loc);
            self.fb.i32_wrap_i64();
            self.fb.local_get(res_loc);
            self.fb.i32_wrap_i64();
            self.fb.i32_xor();
            self.fb.i32_and();
            self.fb.i32_const(0);
            if cond == 6 { self.fb.i32_lt_s(); } else { self.fb.i32_ge_s(); }
        }
    }

    pub(crate) fn emit_eval_add_fast_cond(&mut self, is_64: bool, cond: u32, lhs_loc: u32, res_loc: u32) {
        if is_64 {
            match cond {
                0 => { self.fb.local_get(res_loc); self.fb.i64_eqz(); }
                1 => { self.fb.local_get(res_loc); self.fb.i64_const(0); self.fb.i64_ne(); }
                2 => { self.fb.local_get(res_loc); self.fb.local_get(lhs_loc); self.fb.i64_lt_u(); }
                3 => { self.fb.local_get(res_loc); self.fb.local_get(lhs_loc); self.fb.i64_ge_u(); }
                4 => { self.fb.local_get(res_loc); self.fb.i64_const(0); self.fb.i64_lt_s(); }
                _ => { self.fb.local_get(res_loc); self.fb.i64_const(0); self.fb.i64_ge_s(); }
            }
        } else {
            match cond {
                0 => { self.fb.local_get(res_loc); self.fb.i32_wrap_i64(); self.fb.i32_eqz(); }
                1 => { self.fb.local_get(res_loc); self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_ne(); }
                2 => { self.fb.local_get(res_loc); self.fb.i32_wrap_i64(); self.fb.local_get(lhs_loc); self.fb.i32_wrap_i64(); self.fb.i32_lt_u(); }
                3 => { self.fb.local_get(res_loc); self.fb.i32_wrap_i64(); self.fb.local_get(lhs_loc); self.fb.i32_wrap_i64(); self.fb.i32_ge_u(); }
                4 => { self.fb.local_get(res_loc); self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_lt_s(); }
                _ => { self.fb.local_get(res_loc); self.fb.i32_wrap_i64(); self.fb.i32_const(0); self.fb.i32_ge_s(); }
            }
        }
    }

    pub(crate) fn emit_eval_sub_cond(
        &mut self,
        is_64: bool,
        cond: u32,
        lhs_loc: Option<u32>,
        rhs_loc: Option<u32>,
        rhs_imm: Option<u64>,
        res_loc: Option<u32>,
    ) {
        let push_lhs = |ctx: &mut Self| {
            ctx.fb.local_get(lhs_loc.unwrap());
            if !is_64 {
                ctx.fb.i32_wrap_i64();
            }
        };
        let push_rhs = |ctx: &mut Self| {
            if let Some(rl) = rhs_loc {
                ctx.fb.local_get(rl);
                if !is_64 {
                    ctx.fb.i32_wrap_i64();
                }
            } else {
                let imm = rhs_imm.unwrap();
                if is_64 {
                    ctx.fb.i64_const(imm as i64);
                } else {
                    ctx.fb.i32_const(imm as u32 as i32);
                }
            }
        };
        let push_res = |ctx: &mut Self| {
            if let Some(rl) = res_loc {
                ctx.fb.local_get(rl);
                if !is_64 {
                    ctx.fb.i32_wrap_i64();
                }
            } else {
                push_lhs(ctx);
                push_rhs(ctx);
                if is_64 { ctx.fb.i64_sub(); } else { ctx.fb.i32_sub(); }
            }
        };

        if matches!(cond, 6 | 7) {
            // VS / VC: V = ((lhs ^ rhs) & (lhs ^ res)) <s 0
            push_lhs(self);
            push_rhs(self);
            if is_64 { self.fb.i64_xor(); } else { self.fb.i32_xor(); }
            push_lhs(self);
            push_res(self);
            if is_64 {
                self.fb.i64_xor();
                self.fb.i64_and();
                self.fb.i64_const(0);
                if cond == 6 { self.fb.i64_lt_s(); } else { self.fb.i64_ge_s(); }
            } else {
                self.fb.i32_xor();
                self.fb.i32_and();
                self.fb.i32_const(0);
                if cond == 6 { self.fb.i32_lt_s(); } else { self.fb.i32_ge_s(); }
            }
            return;
        }
        if matches!(cond, 4 | 5) {
            // MI / PL: res <s 0 / res >=s 0
            push_res(self);
            if is_64 {
                self.fb.i64_const(0);
                if cond == 4 { self.fb.i64_lt_s(); } else { self.fb.i64_ge_s(); }
            } else {
                self.fb.i32_const(0);
                if cond == 4 { self.fb.i32_lt_s(); } else { self.fb.i32_ge_s(); }
            }
            return;
        }

        push_lhs(self);
        push_rhs(self);
        if is_64 {
            match cond {
                0 => self.fb.i64_eq(),
                1 => self.fb.i64_ne(),
                2 => self.fb.i64_ge_u(),
                3 => self.fb.i64_lt_u(),
                8 => self.fb.i64_gt_u(),
                9 => self.fb.i64_le_u(),
                10 => self.fb.i64_ge_s(),
                11 => self.fb.i64_lt_s(),
                12 => self.fb.i64_gt_s(),
                13 => self.fb.i64_le_s(),
                _ => { self.fb.drop(); self.fb.drop(); self.fb.i32_const(1); }
            }
        } else {
            match cond {
                0 => self.fb.i32_eq(),
                1 => self.fb.i32_ne(),
                2 => self.fb.i32_ge_u(),
                3 => self.fb.i32_lt_u(),
                8 => self.fb.i32_gt_u(),
                9 => self.fb.i32_le_u(),
                10 => self.fb.i32_ge_s(),
                11 => self.fb.i32_lt_s(),
                12 => self.fb.i32_gt_s(),
                13 => self.fb.i32_le_s(),
                _ => { self.fb.drop(); self.fb.drop(); self.fb.i32_const(1); }
            }
        }
    }

    fn emit_eval_cond_from_nzcv(&mut self, cond: u32) {
        let nzcv = self.l_nzcv.unwrap();
        match cond {
            0 => {
                // EQ: Z == 1
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x4000_0000);
                self.fb.i32_and();
                self.fb.i32_const(0);
                self.fb.i32_ne();
            }
            1 => {
                // NE: Z == 0
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x4000_0000);
                self.fb.i32_and();
                self.fb.i32_eqz();
            }
            2 => {
                // CS: C == 1
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x2000_0000);
                self.fb.i32_and();
                self.fb.i32_const(0);
                self.fb.i32_ne();
            }
            3 => {
                // CC: C == 0
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x2000_0000);
                self.fb.i32_and();
                self.fb.i32_eqz();
            }
            4 => {
                // MI: N == 1 (bit 31)
                self.fb.local_get(nzcv);
                self.fb.i32_const(0);
                self.fb.i32_lt_s();
            }
            5 => {
                // PL: N == 0
                self.fb.local_get(nzcv);
                self.fb.i32_const(0);
                self.fb.i32_ge_s();
            }
            6 => {
                // VS: V == 1
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x1000_0000);
                self.fb.i32_and();
                self.fb.i32_const(0);
                self.fb.i32_ne();
            }
            7 => {
                // VC: V == 0
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x1000_0000);
                self.fb.i32_and();
                self.fb.i32_eqz();
            }
            8 => {
                // HI: C == 1 && Z == 0
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x6000_0000);
                self.fb.i32_and();
                self.fb.i32_const(0x2000_0000);
                self.fb.i32_eq();
            }
            9 => {
                // LS: C == 0 || Z == 1
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x6000_0000);
                self.fb.i32_and();
                self.fb.i32_const(0x2000_0000);
                self.fb.i32_ne();
            }
            10 => {
                // GE: N == V
                self.fb.local_get(nzcv);
                self.fb.local_get(nzcv);
                self.fb.i32_const(3);
                self.fb.i32_shl();
                self.fb.i32_xor();
                self.fb.i32_const(0);
                self.fb.i32_ge_s();
            }
            11 => {
                // LT: N != V
                self.fb.local_get(nzcv);
                self.fb.local_get(nzcv);
                self.fb.i32_const(3);
                self.fb.i32_shl();
                self.fb.i32_xor();
                self.fb.i32_const(0);
                self.fb.i32_lt_s();
            }
            12 => {
                // GT: Z == 0 && N == V
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x4000_0000);
                self.fb.i32_and();
                self.fb.i32_eqz();
                self.fb.local_get(nzcv);
                self.fb.local_get(nzcv);
                self.fb.i32_const(3);
                self.fb.i32_shl();
                self.fb.i32_xor();
                self.fb.i32_const(0);
                self.fb.i32_ge_s();
                self.fb.i32_and();
            }
            13 => {
                // LE: Z == 1 || N != V
                self.fb.local_get(nzcv);
                self.fb.i32_const(0x4000_0000);
                self.fb.i32_and();
                self.fb.i32_const(0);
                self.fb.i32_ne();
                self.fb.local_get(nzcv);
                self.fb.local_get(nzcv);
                self.fb.i32_const(3);
                self.fb.i32_shl();
                self.fb.i32_xor();
                self.fb.i32_const(0);
                self.fb.i32_lt_s();
                self.fb.i32_or();
            }
            _ => self.fb.i32_const(1),
        }
    }

    /// Materialize `self.lazy_flags` into `l_nzcv` (bits `[31:28]`).
    pub(crate) fn emit_materialize_lazy_flags(&mut self) {
        let Some(l_nzcv) = self.l_nzcv else {
            debug_assert_eq!(
                self.lazy_flags,
                LazyFlags::Materialized,
                "lazy_flags cannot be active without l_nzcv"
            );
            self.lazy_flags = LazyFlags::Materialized;
            return;
        };
        if self.lazy_flags != LazyFlags::Materialized {
            debug_assert!(
                self.cfg.writes_nzcv,
                "materializing lazy flags requires cfg.writes_nzcv == true"
            );
        }
        match self.lazy_flags {
            LazyFlags::Materialized => return,
            LazyFlags::Logic { is_64, res_local } => {
                // N = sign(res), Z = (res == 0), C = 0, V = 0
                self.fb.local_get(res_local);
                if is_64 {
                    self.fb.i64_const(32);
                    self.fb.i64_shr_u();
                    self.fb.i32_wrap_i64();
                    self.fb.i32_const(0x8000_0000u32 as i32);
                    self.fb.i32_and();
                    self.fb.local_get(res_local);
                    self.fb.i64_eqz();
                } else {
                    self.fb.i32_wrap_i64();
                    self.fb.i32_const(0x8000_0000u32 as i32);
                    self.fb.i32_and();
                    self.fb.local_get(res_local);
                    self.fb.i32_wrap_i64();
                    self.fb.i32_eqz();
                }
                self.fb.i32_const(30);
                self.fb.i32_shl();
                self.fb.i32_or();
                self.fb.local_set(l_nzcv);
            }
            LazyFlags::Sub { is_64 } => {
                self.emit_materialize_sub_nzcv(
                    is_64,
                    self.l_fl_lhs.unwrap(),
                    self.l_fl_rhs.unwrap(),
                    self.l_fl_res.unwrap(),
                );
            }
            LazyFlags::SubImm { is_64, res_local, imm } => {
                let l_lhs = self.l_fl_lhs.unwrap();
                let l_rhs = self.l_fl_rhs.unwrap();
                self.fb.local_get(res_local);
                self.fb.i64_const(imm as i64);
                self.fb.i64_add();
                self.fb.local_set(l_lhs);
                self.fb.i64_const(imm as i64);
                self.fb.local_set(l_rhs);
                self.emit_materialize_sub_nzcv(is_64, l_lhs, l_rhs, res_local);
            }
            LazyFlags::CmpImm { is_64, lhs_local, imm } => {
                let l_rhs = self.l_fl_rhs.unwrap();
                let l_res = self.l_fl_res.unwrap();
                self.fb.i64_const(imm as i64);
                self.fb.local_set(l_rhs);
                self.fb.local_get(lhs_local);
                self.fb.i64_const(imm as i64);
                self.fb.i64_sub();
                self.fb.local_set(l_res);
                self.emit_materialize_sub_nzcv(is_64, lhs_local, l_rhs, l_res);
            }
            LazyFlags::CmpReg { is_64, lhs_local, rhs_local } => {
                let l_res = self.l_fl_res.unwrap();
                self.fb.local_get(lhs_local);
                self.fb.local_get(rhs_local);
                self.fb.i64_sub();
                self.fb.local_set(l_res);
                self.emit_materialize_sub_nzcv(is_64, lhs_local, rhs_local, l_res);
            }
            LazyFlags::Add { is_64 } => {
                self.emit_materialize_add_nzcv(
                    is_64,
                    self.l_fl_lhs.unwrap(),
                    self.l_fl_rhs.unwrap(),
                    self.l_fl_res.unwrap(),
                );
            }
            LazyFlags::AddImm { is_64, res_local, imm } => {
                let l_lhs = self.l_fl_lhs.unwrap();
                let l_rhs = self.l_fl_rhs.unwrap();
                self.fb.local_get(res_local);
                self.fb.i64_const(imm as i64);
                self.fb.i64_sub();
                self.fb.local_set(l_lhs);
                self.fb.i64_const(imm as i64);
                self.fb.local_set(l_rhs);
                self.emit_materialize_add_nzcv(is_64, l_lhs, l_rhs, res_local);
            }
            LazyFlags::Fcmp { is_64 } => {
                self.emit_materialize_fcmp_nzcv(is_64, false);
            }
            LazyFlags::FcmpZero { is_64 } => {
                self.emit_materialize_fcmp_nzcv(is_64, true);
            }
        }
        self.lazy_flags = LazyFlags::Materialized;
    }

    /// Branchlessly materialize ARM64 `FCMP` NZCV (`EQ=0x6000_0000`, `LT=0x8000_0000`,
    /// `GT=0x2000_0000`, `NaN=0x3000_0000`) from lazy FP locals into `l_nzcv`.
    fn emit_materialize_fcmp_nzcv(&mut self, is_64: bool, cmp_zero: bool) {
        let l_nzcv = self.l_nzcv.unwrap();
        let a = if is_64 {
            self.l_fl_f64_a.unwrap()
        } else {
            self.l_fl_f32_a.unwrap()
        };
        let b_opt = if cmp_zero {
            None
        } else {
            Some(if is_64 {
                self.l_fl_f64_b.unwrap()
            } else {
                self.l_fl_f32_b.unwrap()
            })
        };
        let push_pair = |ctx: &mut Self| {
            ctx.fb.local_get(a);
            if let Some(b) = b_opt {
                ctx.fb.local_get(b);
            } else if is_64 {
                ctx.fb.f64_const(0.0);
            } else {
                ctx.fb.f32_const(0.0);
            }
        };

        // select(EQ, select(LT, select(GT, NaN, a > b), a < b), a == b)
        self.fb.i32_const(0x6000_0000);
        self.fb.i32_const(0x8000_0000u32 as i32);
        self.fb.i32_const(0x2000_0000);
        self.fb.i32_const(0x3000_0000);
        push_pair(self);
        if is_64 { self.fb.f64_gt(); } else { self.fb.f32_gt(); }
        self.fb.select();
        push_pair(self);
        if is_64 { self.fb.f64_lt(); } else { self.fb.f32_lt(); }
        self.fb.select();
        push_pair(self);
        if is_64 { self.fb.f64_eq(); } else { self.fb.f32_eq(); }
        self.fb.select();
        self.fb.local_set(l_nzcv);
    }

    pub(crate) fn emit_materialize_sub_nzcv(&mut self, is_64: bool, lhs: u32, rhs: u32, res: u32) {
        let l_nzcv = self.l_nzcv.unwrap();
        if is_64 {
            // N (bit 31)
            self.fb.local_get(res);
            self.fb.i64_const(32);
            self.fb.i64_shr_u();
            self.fb.i32_wrap_i64();
            self.fb.i32_const(0x8000_0000u32 as i32);
            self.fb.i32_and();
            // Z (bit 30)
            self.fb.local_get(res);
            self.fb.i64_eqz();
            self.fb.i32_const(30);
            self.fb.i32_shl();
            self.fb.i32_or();
            // C = (lhs >=u rhs) (bit 29)
            self.fb.local_get(lhs);
            self.fb.local_get(rhs);
            self.fb.i64_ge_u();
            self.fb.i32_const(29);
            self.fb.i32_shl();
            self.fb.i32_or();
            // V = (((lhs ^ rhs) & (lhs ^ res)) <s 0) (bit 28)
            self.fb.local_get(lhs);
            self.fb.local_get(rhs);
            self.fb.i64_xor();
            self.fb.local_get(lhs);
            self.fb.local_get(res);
            self.fb.i64_xor();
            self.fb.i64_and();
            self.fb.i64_const(0);
            self.fb.i64_lt_s();
            self.fb.i32_const(28);
            self.fb.i32_shl();
            self.fb.i32_or();
            self.fb.local_set(l_nzcv);
        } else {
            // 32-bit SUB NZCV
            self.fb.local_get(res);
            self.fb.i32_wrap_i64();
            self.fb.local_tee(self.l_t32_b);
            self.fb.i32_const(0x8000_0000u32 as i32);
            self.fb.i32_and();

            self.fb.local_get(self.l_t32_b);
            self.fb.i32_eqz();
            self.fb.i32_const(30);
            self.fb.i32_shl();
            self.fb.i32_or();

            self.fb.local_get(lhs);
            self.fb.i32_wrap_i64();
            self.fb.local_tee(self.l_t32_c);
            self.fb.local_get(rhs);
            self.fb.i32_wrap_i64();
            self.fb.i32_ge_u();
            self.fb.i32_const(29);
            self.fb.i32_shl();
            self.fb.i32_or();

            self.fb.local_get(self.l_t32_c);
            self.fb.local_get(rhs);
            self.fb.i32_wrap_i64();
            self.fb.i32_xor();
            self.fb.local_get(self.l_t32_c);
            self.fb.local_get(self.l_t32_b);
            self.fb.i32_xor();
            self.fb.i32_and();
            self.fb.i32_const(0);
            self.fb.i32_lt_s();
            self.fb.i32_const(28);
            self.fb.i32_shl();
            self.fb.i32_or();
            self.fb.local_set(l_nzcv);
        }
    }

    pub(crate) fn emit_materialize_add_nzcv(&mut self, is_64: bool, lhs: u32, rhs: u32, res: u32) {
        let l_nzcv = self.l_nzcv.unwrap();
        if is_64 {
            // N (bit 31)
            self.fb.local_get(res);
            self.fb.i64_const(32);
            self.fb.i64_shr_u();
            self.fb.i32_wrap_i64();
            self.fb.i32_const(0x8000_0000u32 as i32);
            self.fb.i32_and();
            // Z (bit 30)
            self.fb.local_get(res);
            self.fb.i64_eqz();
            self.fb.i32_const(30);
            self.fb.i32_shl();
            self.fb.i32_or();
            // C = (res <u lhs) (bit 29)
            self.fb.local_get(res);
            self.fb.local_get(lhs);
            self.fb.i64_lt_u();
            self.fb.i32_const(29);
            self.fb.i32_shl();
            self.fb.i32_or();
            // V = (((!(lhs ^ rhs)) & (lhs ^ res)) <s 0) (bit 28)
            self.fb.local_get(lhs);
            self.fb.local_get(rhs);
            self.fb.i64_xor();
            self.fb.i64_const(-1);
            self.fb.i64_xor();
            self.fb.local_get(lhs);
            self.fb.local_get(res);
            self.fb.i64_xor();
            self.fb.i64_and();
            self.fb.i64_const(0);
            self.fb.i64_lt_s();
            self.fb.i32_const(28);
            self.fb.i32_shl();
            self.fb.i32_or();
            self.fb.local_set(l_nzcv);
        } else {
            self.fb.local_get(res);
            self.fb.i32_wrap_i64();
            self.fb.local_tee(self.l_t32_b);
            self.fb.i32_const(0x8000_0000u32 as i32);
            self.fb.i32_and();

            self.fb.local_get(self.l_t32_b);
            self.fb.i32_eqz();
            self.fb.i32_const(30);
            self.fb.i32_shl();
            self.fb.i32_or();

            self.fb.local_get(self.l_t32_b);
            self.fb.local_get(lhs);
            self.fb.i32_wrap_i64();
            self.fb.local_tee(self.l_t32_c);
            self.fb.i32_lt_u();
            self.fb.i32_const(29);
            self.fb.i32_shl();
            self.fb.i32_or();

            self.fb.local_get(self.l_t32_c);
            self.fb.local_get(rhs);
            self.fb.i32_wrap_i64();
            self.fb.i32_xor();
            self.fb.i32_const(-1);
            self.fb.i32_xor();
            self.fb.local_get(self.l_t32_c);
            self.fb.local_get(self.l_t32_b);
            self.fb.i32_xor();
            self.fb.i32_and();
            self.fb.i32_const(0);
            self.fb.i32_lt_s();
            self.fb.i32_const(28);
            self.fb.i32_shl();
            self.fb.i32_or();
            self.fb.local_set(l_nzcv);
        }
    }

}
