//! Inline Fast-TLB, SP/X29/MRU base-page caches, memarg anchoring, and ARM64 load/store lowering.

use crate::abi::*;
use crate::cfg::BasicBlock;
use crate::compile::{
    CompilerCtx, LabelKind, FN_DC_ZVA, FN_INTERP_ONE, FN_SLOW_LOAD, FN_SLOW_LOAD_V128,
    FN_SLOW_STORE, FN_SLOW_STORE_V128, FN_TLB_REFILL,
};
use crate::decode::sign_extend;
use crate::flags::LazyFlags;
use crate::wasm_emit::{BlockType, BRANCH_HINT_LIKELY, BRANCH_HINT_UNLIKELY};

#[derive(Clone, Copy)]
pub(crate) struct BaseCacheLocals {
    pub page: u32,
    pub host: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BaseCacheSlot {
    Sp,
    Fp,
    Mru,
}

/// Active intra-block translated base pointer for folding consecutive same-base constant-offset
/// loads/stores directly into Wasm memarg offsets (`host_addr + delta`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockMemAnchor {
    pub rn: u32,
    pub rn_local: Option<u32>,
    pub base_off: i64,
    pub is_write: bool,
}

impl<'a> CompilerCtx<'a> {

    // =========================================================================
    // Inline Fast-TLB + Dedicated SP/X29/MRU Base-Page Cache
    // =========================================================================
    fn base_cache_for(&self, slot: BaseCacheSlot, is_write: bool) -> Option<BaseCacheLocals> {
        match (slot, is_write) {
            (BaseCacheSlot::Sp, false) => self.cache_sp_r,
            (BaseCacheSlot::Sp, true) => self.cache_sp_w,
            (BaseCacheSlot::Fp, false) => self.cache_fp_r,
            (BaseCacheSlot::Fp, true) => self.cache_fp_w,
            (BaseCacheSlot::Mru, false) => self.cache_mru_r,
            (BaseCacheSlot::Mru, true) => self.cache_mru_w,
        }
    }

    #[inline]
    pub(crate) fn base_slot_for_reg(rn: u32) -> BaseCacheSlot {
        match rn {
            31 => BaseCacheSlot::Sp,
            29 => BaseCacheSlot::Fp,
            _ => BaseCacheSlot::Mru,
        }
    }

    /// Emit the body that checks whether a write of `access_bytes` starting at `host_loc + delta`
    /// overlaps the active 64-byte exclusive monitor granule (`OFF_EXCL_HOST_GRANULE*`), clearing
    /// `l_excl_valid` and `OFF_EXCL_VALID` inline when it matches (zero `$SlowMemExit` on
    /// unrelated writes while `l_excl_valid == 1`). Caller must guard on `l_excl_valid != 0`.
    ///
    /// Exact unsigned overlap identity for 64-byte-aligned `ex` and `1 <= access_bytes <= 64`:
    /// `[a, a + k]` intersects `[ex, ex + 63]` iff `((a + k) - ex) <u (64 + k)` (`k = bytes - 1`).
    fn emit_clear_excl_granule_check_body(
        &mut self,
        host_loc: u32,
        delta: u32,
        access_bytes: u32,
        known_aligned_64: bool,
    ) {
        debug_assert!((1..=64).contains(&access_bytes));
        let end_off = delta + access_bytes - 1;
        let span = 64 + access_bytes - 1;
        if self.opts.memory64 {
            // ex = [l_cpu + OFF_EXCL_HOST_GRANULE64] -> l_t64_d
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, OFF_EXCL_HOST_GRANULE64);
            self.fb.local_tee(self.l_t64_d);
            // matches = (ex == u64::MAX)
            self.fb.i64_const(-1);
            self.fb.i64_eq();

            self.fb.local_get(host_loc);
            if known_aligned_64 && delta == 0 {
                // Both `host_loc` and `ex` are 64-byte aligned.
                self.fb.local_get(self.l_t64_d);
                self.fb.i64_eq();
            } else {
                if end_off != 0 {
                    self.fb.i64_const(end_off as i64);
                    self.fb.i64_add();
                }
                self.fb.local_get(self.l_t64_d);
                self.fb.i64_sub();
                self.fb.i64_const(span as i64);
                self.fb.i64_lt_u();
            }
            self.fb.i32_or();
        } else {
            // ex = [l_cpu + OFF_EXCL_HOST_GRANULE] -> l_t32_b
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_EXCL_HOST_GRANULE);
            self.fb.local_tee(self.l_t32_b);
            self.fb.i32_const(-1);
            self.fb.i32_eq();

            self.fb.local_get(host_loc);
            if known_aligned_64 && delta == 0 {
                self.fb.local_get(self.l_t32_b);
                self.fb.i32_eq();
            } else {
                if end_off != 0 {
                    self.fb.i32_const(end_off as i32);
                    self.fb.i32_add();
                }
                self.fb.local_get(self.l_t32_b);
                self.fb.i32_sub();
                self.fb.i32_const(span as i32);
                self.fb.i32_lt_u();
            }
            self.fb.i32_or();
        }
        self.push_if(BlockType::Void);
        self.fb.i32_const(0);
        self.fb.local_set(self.l_excl_valid.unwrap());
        self.fb.local_get(self.l_cpu);
        self.fb.i32_const(0);
        self.fb.i32_store(2, OFF_EXCL_VALID);
        self.pop_end();
    }

    fn emit_clear_excl_if_granule_matches(
        &mut self,
        host_loc: u32,
        delta: u32,
        access_bytes: u32,
    ) {
        self.emit_clear_excl_if_granule_matches_inner(host_loc, delta, access_bytes, false);
    }

    fn emit_clear_excl_if_granule_matches_inner(
        &mut self,
        host_loc: u32,
        delta: u32,
        access_bytes: u32,
        known_aligned_64: bool,
    ) {
        self.fb.local_get(self.l_excl_valid.unwrap());
        self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
        self.emit_clear_excl_granule_check_body(host_loc, delta, access_bytes, known_aligned_64);
        self.pop_end();
    }

    /// Translate guest VA in `l_va` for an access of `access_bytes` bytes (`1, 2, 4, 8, 16, 32, 64`).
    /// Leaves `i32` (`1` = fastpath hit with `l_host_addr` populated, `0` = slowpath needed) on stack!
    pub(crate) fn emit_fast_tlb_lookup(&mut self, slot: BaseCacheSlot, is_write: bool, access_bytes: u32) {
        self.emit_fast_tlb_lookup_opts(slot, is_write, access_bytes, true, false);
    }

    fn emit_fast_tlb_lookup_inner(
        &mut self,
        slot: BaseCacheSlot,
        is_write: bool,
        access_bytes: u32,
        check_excl: bool,
    ) {
        self.emit_fast_tlb_lookup_opts(slot, is_write, access_bytes, check_excl, false);
    }

    fn emit_fast_tlb_lookup_opts(
        &mut self,
        slot: BaseCacheSlot,
        is_write: bool,
        access_bytes: u32,
        check_excl: bool,
        known_aligned_64: bool,
    ) {
        self.block_mem_anchor = None;
        let l_va = self.l_va.unwrap();
        let l_va_page = self.l_va_page.unwrap();
        let l_page_off = self.l_page_off.unwrap();
        let l_host_addr = self.l_host_addr.unwrap();
        let l_tlb_entry = self.l_tlb_entry.unwrap();
        let l_page_shift = self.l_page_shift.unwrap();
        let l_page_mask = self.l_page_mask.unwrap();
        let l_tlb_ptr = self.l_tlb_ptr.unwrap();
        let l_tlb_mask = self.l_tlb_mask.unwrap();

        // va_page = va >> page_shift
        self.fb.local_get(l_va);
        self.fb.local_get(l_page_shift);
        self.fb.i64_shr_u();
        self.fb.local_set(l_va_page);

        // page_off = (va as i32) & page_mask
        self.fb.local_get(l_va);
        self.fb.i32_wrap_i64();
        self.fb.local_get(l_page_mask);
        self.fb.i32_and();
        self.fb.local_set(l_page_off);

        let cache = self.base_cache_for(slot, is_write);
        let need_cross_check = access_bytes > 1 && !known_aligned_64;

        self.push_block(LabelKind::Temp, BlockType::I32);

        // Page-crossing guard: if page_off > (page_mask - (access_bytes - 1)) -> bail to slow path (0)!
        if need_cross_check {
            self.fb.local_get(l_page_off);
            self.fb.local_get(l_page_mask);
            self.fb.i32_const((access_bytes - 1) as i32);
            self.fb.i32_sub();
            self.fb.i32_gt_u();
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
            self.fb.i32_const(0);
            self.fb.br(1);
            self.pop_end();
        }

        // 1. Check dedicated SP/FP/MRU same-page host pointer cache (1 register compare!)
        // Leave unhinted so MRU misses into the inline Fast-TLB probe remain hot on pointer-chasing workloads.
        if let Some(c) = cache {
            self.fb.local_get(l_va_page);
            self.fb.local_get(c.page);
            self.fb.i64_eq();
            self.push_if(BlockType::Void);
            self.fb.local_get(c.host);
            self.fb.local_get(l_page_off);
            if self.opts.memory64 {
                self.fb.i64_extend_i32_u();
                self.fb.i64_add();
            } else {
                self.fb.i32_add();
            }
            self.fb.local_set(l_host_addr);
            self.fb.i32_const(1);
            self.fb.br(1);
            self.pop_end();
        }

        // 2. Inline 16-byte Fast-TLB probe!
        // entry_ptr = tlb_ptr + (((va_page as i32) & tlb_mask) << 4)
        self.fb.local_get(l_tlb_ptr);
        self.fb.local_get(l_va_page);
        self.fb.i32_wrap_i64();
        self.fb.local_get(l_tlb_mask);
        self.fb.i32_and();
        self.fb.i32_const(4);
        self.fb.i32_shl();
        if self.opts.memory64 {
            self.fb.i64_extend_i32_u();
            self.fb.i64_add();
        } else {
            self.fb.i32_add();
        }
        self.fb.local_set(l_tlb_entry);

        // Check `entry.va_page == va_page && (entry.meta & mask) == expected`
        self.fb.local_get(l_tlb_entry);
        self.fb.i64_load(3, TLB_OFF_VA_PAGE);
        self.fb.local_get(l_va_page);
        self.fb.i64_eq();

        self.fb.local_get(l_tlb_entry);
        self.fb.i32_load(2, TLB_OFF_META);
        self.fb.local_get(if is_write {
            self.l_write_mask.unwrap()
        } else {
            self.l_read_mask.unwrap()
        });
        self.fb.i32_and();
        self.fb.local_get(if is_write {
            self.l_write_exp.unwrap()
        } else {
            self.l_read_exp.unwrap()
        });
        self.fb.i32_eq();
        self.fb.i32_and();

        self.push_if_hinted(BlockType::I32, BRANCH_HINT_LIKELY);
        // Fast-TLB HIT! Load host_ram_ptr, populate base cache, compute host_addr = host_ram_ptr + page_off!
        self.fb.local_get(l_tlb_entry);
        if self.opts.memory64 {
            self.fb.i64_load32_u(2, TLB_OFF_HOST_RAM_PTR);
            self.fb.i64_const(12);
            self.fb.i64_shl();
        } else {
            self.fb.i32_load(2, TLB_OFF_HOST_RAM_PTR);
        }
        if let Some(c) = cache {
            self.fb.local_tee(c.host);
            self.fb.local_get(l_va_page);
            self.fb.local_set(c.page);
        }
        self.fb.local_get(l_page_off);
        if self.opts.memory64 {
            self.fb.i64_extend_i32_u();
            self.fb.i64_add();
        } else {
            self.fb.i32_add();
        }
        self.fb.local_set(l_host_addr);
        self.fb.i32_const(1);
        self.fb.else_();
        if self.opts.enable_tlb_refill {
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(l_va);
            self.fb.i32_const(if is_write { 1 } else { 0 });
            self.fb.call(FN_TLB_REFILL);
            self.fb.local_tee(l_host_addr);
            if self.opts.memory64 {
                self.fb.i64_const(0);
                self.fb.i64_ne();
            }
            self.push_if_hinted(BlockType::I32, BRANCH_HINT_LIKELY);
            if let Some(c) = cache {
                self.fb.local_get(l_host_addr);
                self.fb.local_set(c.host);
                self.fb.local_get(l_va_page);
                self.fb.local_set(c.page);
            }
            self.fb.local_get(l_host_addr);
            self.fb.local_get(l_page_off);
            if self.opts.memory64 {
                self.fb.i64_extend_i32_u();
                self.fb.i64_add();
            } else {
                self.fb.i32_add();
            }
            self.fb.local_set(l_host_addr);
            self.fb.i32_const(1);
            self.fb.else_();
            self.fb.i32_const(0);
            self.pop_end();
        } else {
            self.fb.i32_const(0);
        }
        self.pop_end();

        self.pop_end();
        if is_write && check_excl {
            self.fb.local_tee(self.l_t32_a);
            self.fb.local_get(self.l_excl_valid.unwrap());
            self.fb.i32_and();
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
            self.emit_clear_excl_granule_check_body(l_host_addr, 0, access_bytes, known_aligned_64);
            self.pop_end();
            self.fb.local_get(self.l_t32_a);
        }
    }

    /// Fast-path inline SMP WFE wakeup after a release store or atomic RMW:
    /// checks `wfe_waiters_ptr != 0 && *wfe_waiters_ptr != 0` (~0.7 ns when idle) and only then
    /// bumps `sev_epoch` and executes `memory.atomic.notify` directly in Wasm.
    pub(crate) fn emit_smp_wake_wfe_waiters(&mut self) {
        if !self.opts.smp {
            return;
        }
        if self.opts.memory64 {
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, OFF_WFE_WAITERS_PTR64);
            self.fb.local_tee(self.l_t64_c);
            self.fb.i64_const(0);
            self.fb.i64_ne();
            self.push_if(BlockType::Void);
            self.fb.local_get(self.l_t64_c);
            self.fb.i32_atomic_load(0);
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, OFF_SEV_EPOCH_PTR64);
            self.fb.local_tee(self.l_t64_d);
            self.fb.i64_const(0);
            self.fb.i64_ne();
            self.push_if(BlockType::Void);
            self.fb.local_get(self.l_t64_d);
            self.fb.i32_const(1);
            self.fb.i32_atomic_rmw_add(0);
            self.fb.drop();
            self.fb.local_get(self.l_t64_d);
            self.fb.i32_const(-1);
            self.fb.memory_atomic_notify(0);
            self.fb.drop();
            self.pop_end();
            self.pop_end();
            self.pop_end();
            return;
        }
        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_WFE_WAITERS_PTR);
        self.fb.local_tee(self.l_t32_a);
        self.push_if(BlockType::Void);
        self.fb.local_get(self.l_t32_a);
        self.fb.i32_atomic_load(0);
        self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_SEV_EPOCH_PTR);
        self.fb.local_tee(self.l_t32_b);
        self.push_if(BlockType::Void);
        self.fb.local_get(self.l_t32_b);
        self.fb.i32_const(1);
        self.fb.i32_atomic_rmw_add(0);
        self.fb.drop();
        self.fb.local_get(self.l_t32_b);
        self.fb.i32_const(-1);
        self.fb.memory_atomic_notify(0);
        self.fb.drop();
        self.pop_end();
        self.pop_end();
        self.pop_end();
    }

    /// Combine `(host_addr & (bytes - 1)) == 0` with the boolean `i32` on top of stack.
    #[inline]
    fn emit_host_aligned_and(&mut self, l_host: u32, bytes: u32) {
        if bytes > 1 {
            self.fb.local_get(l_host);
            if self.opts.memory64 {
                self.fb.i64_const((bytes - 1) as i64);
                self.fb.i64_and();
                self.fb.i64_eqz();
            } else {
                self.fb.i32_const((bytes - 1) as i32);
                self.fb.i32_and();
                self.fb.i32_eqz();
            }
            self.fb.i32_and();
        }
    }

    /// Flush state for a cold slow-load/store helper call at `pc`.
    /// Commits `pending_insns + 1` (this faulting/slow instruction counts as executed) and keeps `lazy_flags` intact
    /// for the fast path!
    pub(crate) fn emit_prepare_slow_mem_call(&mut self, pc: u64) {
        let extra = self.pending_insns + 1;
        // Write insn_count + l_executed + extra, insn_budget - extra WITHOUT mutating l_executed/l_budget on fast path!
        // Instead, on slow path we DO update l_executed & l_budget if we return 0? Wait: on fast path, `pending_insns`
        // will be committed at the end of the block! So on the slow path we MUST leave `l_executed` and `l_budget`
        // consistent with the fast path!
        // Look how clean that is:
        //   Before helper: store `insn_count + l_executed + extra` and `l_budget - extra` to JitCpuState (keep l_executed, l_budget unchanged!).
        //   Wait: if the helper aborts (returns != 0), JitCpuState already has the EXACT insn_count & insn_budget!
        //   If the helper succeeds (returns == 0), we continue in the block where `pending_insns` will STILL be added at block end,
        //   so we MUST NOT double-add! Just restore `JitCpuState.insn_count` back (by not clearing `l_executed`, and letting the next flush add `l_executed` ONLY once)!
        //   WAIT: if `jit_slow_load` does NOT modify `JitCpuState.insn_count`, then storing `old_count + l_executed + extra` before calling
        //   and subtracting `l_executed + extra` back on return 0 is messy - MUCH SIMPLER:
        //   Just commit `pending_insns` BEFORE the `if fastpath {} else { slowpath }` split? No, committing `pending_insns` once at block end is faster!
        //   Instead: inside the cold slowpath:
        //     1. Save `old_insn_count = mem[OFF_INSN_COUNT]` -> `l_t64_d`
        //     2. Store `old_insn_count + l_executed + extra` -> `mem[OFF_INSN_COUNT]`
        //     3. Store `l_budget - extra` -> `mem[OFF_INSN_BUDGET]`
        //     4. Flush GPRs, Vregs, NZCV (with `keep_lazy = true`), PC = pc!
        //     5. Call slow helper!
        //     6. If error/abort -> return `exit_reason` (JitCpuState has EXACT count & budget!)
        //     7. If ok (0) -> restore `mem[OFF_INSN_COUNT] = l_t64_d` (so normal end-of-block commit adds `l_executed + pending_insns` cleanly with ZERO double-counting!!),
        //        reload TLB state + invalidate base caches!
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
        self.emit_flush_nzcv();
        // Save original insn_count -> l_t64_d, write accurate insn_count + budget + pc for potential abort!
        self.fb.local_get(self.l_cpu);
        self.fb.i64_load(3, OFF_INSN_COUNT);
        self.fb.local_set(self.l_t64_d);

        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_t64_d);
        self.fb.local_get(self.l_budget_start);
        self.fb.local_get(self.l_budget);
        self.fb.i32_sub();
        self.fb.i32_const(extra as i32);
        self.fb.i32_add();
        self.fb.i64_extend_i32_u();
        self.fb.i64_add();
        self.fb.i64_store(3, OFF_INSN_COUNT);

        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_budget);
        self.fb.i32_const(extra as i32);
        self.fb.i32_sub();
        self.fb.i32_store(2, OFF_INSN_BUDGET);

        self.fb.local_get(self.l_cpu);
        self.emit_va(pc);
        self.fb.i64_store(3, OFF_PC);
    }

    /// Lightweight pre-call sync for pure memory helpers (`jit_slow_load*`, `jit_slow_store*`, `jit_dc_zva`).
    /// Those helpers ONLY read `OFF_PC`, `OFF_PSTATE` (NZCV), `OFF_SP_ACTIVE`, and `OFF_EXCL_VALID`,
    /// never `x[0..30]` or other `v[0..31]`. On an actual fault, we branch to the single shared
    /// `$FaultExit` block at the end of `run()` which flushes `x[0..30]`, `v[0..31]`, and `insn_count` ONCE!
    pub(crate) fn emit_prepare_slow_mem_call_light(&mut self, pc: u64) {
        if self.cfg.writes_nzcv {
            let saved_lazy = self.lazy_flags;
            self.emit_materialize_lazy_flags();
            self.lazy_flags = saved_lazy;
            self.emit_flush_nzcv();
        }
        if (self.cfg.written_gprs & (1u32 << 31)) != 0 {
            if let Some(sp_loc) = self.gpr_locals[31] {
                self.fb.local_get(self.l_cpu);
                self.fb.local_get(sp_loc);
                self.fb.i64_store(3, OFF_SP_ACTIVE);
            }
        }
        self.fb.local_get(self.l_cpu);
        self.emit_va(pc);
        self.fb.i64_store(3, OFF_PC);
    }

    /// Jump to the single shared `$FaultExit` block with `extra = pending_insns + 1`.
    fn emit_br_fault_exit(&mut self) {
        self.used_fault_exit = true;
        let extra = self.pending_insns + 1;
        self.fb.i32_const(extra as i32);
        self.fb.local_set(self.l_t32_c);
        let depth = self.depth_of(LabelKind::FaultExit).unwrap();
        self.fb.br(depth);
    }

    /// Lightweight post-call refresh after a successful `jit_slow_load*`/`jit_slow_store*`/`jit_dc_zva`.
    /// Avoids emitting 150B of full `emit_load_tlb_state` at every memory instruction!
    pub(crate) fn emit_finish_slow_mem_ok_light(&mut self) {
        // Reload `excl_valid` (1 load) and invalidate base caches.
        if let Some(l_excl_valid) = self.l_excl_valid {
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_EXCL_VALID);
            self.fb.local_set(l_excl_valid);
        }
        self.emit_invalidate_base_caches();

        // Refresh `l_read_exp`/`l_write_exp` ONLY if `tlb_gen_shifted` wrapped (1 in 16M flushes!).
        let Some(ref_exp) = self.l_read_exp.or(self.l_write_exp) else {
            return;
        };
        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_TLB_GEN_SHIFTED);
        self.fb.local_tee(self.l_t32_a);
        self.fb.local_get(ref_exp);
        self.fb.i32_const(TLB_META_GEN_MASK as i32);
        self.fb.i32_and();
        self.fb.i32_ne();
        self.push_if(BlockType::Void);
        if let Some(l_read_exp) = self.l_read_exp {
            self.fb.local_get(self.l_t32_a);
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_EL_PERM_READ);
            self.fb.i32_or();
            self.fb.local_set(l_read_exp);
        }
        if let Some(l_write_exp) = self.l_write_exp {
            self.fb.local_get(self.l_t32_a);
            self.fb.local_get(self.l_cpu);
            self.fb.i32_load(2, OFF_EL_PERM_WRITE);
            self.fb.i32_or();
            self.fb.local_set(l_write_exp);
        }
        self.pop_end();
    }

    /// Direct slow scalar load (skips FastTLB probe, used by `emit_load_scalar_u` and `LDP` slow path).
    fn emit_slow_load_scalar_u_direct(&mut self, size: u32, pc: u64) {
        let l_va = self.l_va.unwrap();
        self.emit_prepare_slow_mem_call_light(pc);
        self.fb.local_get(self.l_cpu);
        self.fb.i32_const(0);
        self.fb.i32_store(2, OFF_EXIT_REASON);

        self.fb.local_get(self.l_cpu);
        self.fb.local_get(l_va);
        self.fb.i32_const(size as i32);
        self.fb.call(FN_SLOW_LOAD);
        self.fb.local_set(self.l_t64_c);

        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_EXIT_REASON);
        self.push_if(BlockType::Void);
        self.emit_br_fault_exit();
        self.pop_end();

        self.emit_finish_slow_mem_ok_light();
        self.fb.local_get(self.l_t64_c);
    }

    /// Direct slow scalar store (skips FastTLB probe, used by `emit_store_scalar` and `STP` slow path).
    fn emit_slow_store_scalar_direct(&mut self, size: u32, val_loc: u32, pc: u64) {
        let l_va = self.l_va.unwrap();
        self.emit_prepare_slow_mem_call_light(pc);
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(l_va);
        self.fb.local_get(val_loc);
        self.fb.i32_const(size as i32);
        self.fb.call(FN_SLOW_STORE);
        self.fb.local_tee(self.l_t32_a);
        self.fb.i32_const(0);
        self.fb.i32_ne();
        self.fb.local_get(self.l_t32_a);
        self.fb.i32_const(EXIT_SMC_WRITE as i32);
        self.fb.i32_ne();
        self.fb.i32_and();
        self.push_if(BlockType::Void);
        self.emit_br_fault_exit();
        self.pop_end();
        self.emit_finish_slow_mem_ok_light();
    }

    /// Direct operand-stack Fast-TLB lookup for `side_exit_slow_mem` (with optional inline
    /// `env.jit_tlb_refill` retry on cold RAM misses before taking `$SlowMemExit`).
    /// Leaves `host_addr` directly on the Wasm operand stack on hit or jumps directly to
    /// `$SlowMemExit` on miss, eliminating outer `if/else` overhead on single loads/stores.
    fn emit_fast_tlb_addr_side_exit(
        &mut self,
        slot: BaseCacheSlot,
        is_write: bool,
        access_bytes: u32,
        check_excl: bool,
        pc: u64,
    ) {
        self.emit_fast_tlb_addr_side_exit_opts(slot, is_write, access_bytes, check_excl, false, pc);
    }

    /// Probe Fast-TLB tag and permissions at `l_tlb_entry`, loading host page base and branching
    /// to `hit_depth` (optionally updating `cache_to_update`) on hit.
    fn emit_fast_tlb_probe_and_branch(
        &mut self,
        is_write: bool,
        hit_depth: u32,
        cache_to_update: Option<BaseCacheLocals>,
    ) {
        let l_va_page = self.l_va_page.unwrap();
        let l_tlb_entry = self.l_tlb_entry.unwrap();

        self.fb.local_get(l_tlb_entry);
        self.fb.i64_load(3, TLB_OFF_VA_PAGE);
        self.fb.local_get(l_va_page);
        self.fb.i64_eq();

        self.fb.local_get(l_tlb_entry);
        self.fb.i32_load(2, TLB_OFF_META);
        self.fb.local_get(if is_write {
            self.l_write_mask.unwrap()
        } else {
            self.l_read_mask.unwrap()
        });
        self.fb.i32_and();
        self.fb.local_get(if is_write {
            self.l_write_exp.unwrap()
        } else {
            self.l_read_exp.unwrap()
        });
        self.fb.i32_eq();
        self.fb.i32_and();

        self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
        self.fb.local_get(l_tlb_entry);
        if self.opts.memory64 {
            self.fb.i64_load32_u(2, TLB_OFF_HOST_RAM_PTR);
            self.fb.i64_const(12);
            self.fb.i64_shl();
        } else {
            self.fb.i32_load(2, TLB_OFF_HOST_RAM_PTR);
        }
        if let Some(c) = cache_to_update {
            self.fb.local_tee(c.host);
            self.fb.local_get(l_va_page);
            self.fb.local_set(c.page);
        }
        self.fb.br(hit_depth);
        self.pop_end();
    }

    /// Invoke `env.jit_tlb_refill` for `l_va` and branch to `hit_depth` with `page_host` on hit.
    fn emit_tlb_refill_and_branch(&mut self, is_write: bool, hit_depth: u32) {
        let l_host = self.l_host_addr.unwrap();
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_va.unwrap());
        self.fb.i32_const(if is_write { 1 } else { 0 });
        self.fb.call(FN_TLB_REFILL);
        self.fb.local_tee(l_host);
        if self.opts.memory64 {
            self.fb.i64_const(0);
            self.fb.i64_ne();
        }
        self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
        self.fb.local_get(l_host);
        self.fb.br(hit_depth);
        self.pop_end();
    }

    fn emit_fast_tlb_addr_side_exit_opts(
        &mut self,
        slot: BaseCacheSlot,
        is_write: bool,
        access_bytes: u32,
        check_excl: bool,
        known_aligned_64: bool,
        pc: u64,
    ) {
        self.block_mem_anchor = None;
        let l_va = self.l_va.unwrap();
        let l_va_page = self.l_va_page.unwrap();
        let l_page_off = self.l_page_off.unwrap();
        let l_tlb_entry = self.l_tlb_entry.unwrap();
        let l_page_shift = self.l_page_shift.unwrap();
        let l_page_mask = self.l_page_mask.unwrap();
        let l_tlb_ptr = self.l_tlb_ptr.unwrap();
        let l_tlb_mask = self.l_tlb_mask.unwrap();

        // va_page = va >> page_shift
        self.fb.local_get(l_va);
        self.fb.local_get(l_page_shift);
        self.fb.i64_shr_u();
        self.fb.local_set(l_va_page);

        // page_off = (va as i32) & page_mask
        self.fb.local_get(l_va);
        self.fb.i32_wrap_i64();
        self.fb.local_get(l_page_mask);
        self.fb.i32_and();
        self.fb.local_set(l_page_off);

        let cache = self.base_cache_for(slot, is_write);
        let need_cross_check = access_bytes > 1 && !known_aligned_64;
        let use_refill = self.opts.enable_tlb_refill;
        let need_slow_block = use_refill || need_cross_check;
        // Depth from an inner `if` directly inside `$slow_exit` (or `$hit`) to `$hit`.
        let hit_depth_from_if = if need_slow_block { 2 } else { 1 };

        // `block $hit (result ptr_ty)` returns the host page base; `l_page_off` is added ONCE
        // after `$hit` instead of being duplicated across base-cache, TLB, and refill paths!
        let addr_bt = if self.opts.memory64 { BlockType::I64 } else { BlockType::I32 };
        self.push_block(LabelKind::Temp, addr_bt);
        if need_slow_block {
            self.push_block(LabelKind::Temp, BlockType::Void);
        }

        if need_cross_check {
            self.fb.local_get(l_page_off);
            self.fb.local_get(l_page_mask);
            self.fb.i32_const((access_bytes - 1) as i32);
            self.fb.i32_sub();
            self.fb.i32_gt_u();
            self.emit_br_if_hinted(0, BRANCH_HINT_UNLIKELY);
        }

        // 1. Dedicated SP/FP/MRU same-page host pointer cache (leave unhinted for pointer-chasing)
        if let Some(c) = cache {
            self.fb.local_get(l_va_page);
            self.fb.local_get(c.page);
            self.fb.i64_eq();
            self.push_if(BlockType::Void);
            self.fb.local_get(c.host);
            self.fb.br(hit_depth_from_if);
            self.pop_end();
        }

        // 2. Inline 16-byte Fast-TLB probe
        self.fb.local_get(l_tlb_ptr);
        self.fb.local_get(l_va_page);
        self.fb.i32_wrap_i64();
        self.fb.local_get(l_tlb_mask);
        self.fb.i32_and();
        self.fb.i32_const(4);
        self.fb.i32_shl();
        if self.opts.memory64 {
            self.fb.i64_extend_i32_u();
            self.fb.i64_add();
        } else {
            self.fb.i32_add();
        }
        self.fb.local_set(l_tlb_entry);

        if let Some(c) = cache.filter(|_| use_refill) {
            // Unify base-cache writeback between Fast-TLB hit and cold `FN_TLB_REFILL` hit!
            self.push_block(LabelKind::Temp, addr_bt); // $tlb_ok
            self.emit_fast_tlb_probe_and_branch(is_write, 1, None);
            self.emit_tlb_refill_and_branch(is_write, 1);
            self.fb.br(1); // -> $slow_exit
            self.pop_end(); // end $tlb_ok (`page_host` on stack)

            self.fb.local_tee(c.host);
            self.fb.local_get(l_va_page);
            self.fb.local_set(c.page);
            self.fb.br(1); // -> $hit
        } else {
            self.emit_fast_tlb_probe_and_branch(is_write, hit_depth_from_if, cache);
            if use_refill {
                self.emit_tlb_refill_and_branch(is_write, hit_depth_from_if);
            }
        }

        if need_slow_block {
            self.pop_end(); // End $slow_exit
        }

        // $slow_exit -> shared cold $SlowMemExit (unconditional br makes $hit result polymorphic)
        self.emit_br_slow_mem_exit(pc);
        self.pop_end(); // End $hit (`page_host` on stack)

        // Compute `host_addr = page_host + page_off` ONCE across all hit paths!
        self.fb.local_get(l_page_off);
        if self.opts.memory64 {
            self.fb.i64_extend_i32_u();
            self.fb.i64_add();
        } else {
            self.fb.i32_add();
        }

        if is_write && check_excl {
            let l_host = self.l_host_addr.unwrap();
            self.fb.local_tee(l_host);
            self.emit_clear_excl_if_granule_matches_inner(l_host, 0, access_bytes, known_aligned_64);
        }
    }

    /// Translate `l_va` into `l_host_addr` for an aligned atomic/ordered access when
    /// `side_exit_slow_mem == true`, jumping straight to `$SlowMemExit` on miss or unaligned
    /// address without materializing lazy flags on the fast path.
    fn emit_fast_tlb_aligned_side_exit(
        &mut self,
        slot: BaseCacheSlot,
        is_write: bool,
        bytes: u32,
        pc: u64,
    ) {
        let l_host = self.l_host_addr.unwrap();
        self.emit_fast_tlb_addr_side_exit_opts(slot, is_write, bytes, false, false, pc);
        if bytes > 1 {
            self.fb.local_tee(l_host);
            if self.opts.memory64 {
                self.fb.i32_wrap_i64();
            }
            self.fb.i32_const((bytes - 1) as i32);
            self.fb.i32_and();
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
            self.emit_br_slow_mem_exit(pc);
            self.pop_end();
        } else {
            self.fb.local_set(l_host);
        }
    }

    /// Perform scalar integer load of `size` bytes (`1, 2, 4, 8`) from `l_va` into stack (`i64`, unsigned!).
    pub(crate) fn emit_load_scalar_u(&mut self, slot: BaseCacheSlot, size: u32, pc: u64) {
        if self.opts.side_exit_slow_mem {
            self.emit_fast_tlb_addr_side_exit(slot, false, size, true, pc);
            match size {
                1 => self.fb.i64_load8_u(0),
                2 => self.fb.i64_load16_u(0, 0),
                4 => self.fb.i64_load32_u(0, 0),
                _ => self.fb.i64_load(0, 0),
            }
            return;
        }
        let l_host = self.l_host_addr.unwrap();

        self.emit_fast_tlb_lookup(slot, false, size);
        self.push_if_hinted(BlockType::I64, BRANCH_HINT_LIKELY);
        self.fb.local_get(l_host);
        match size {
            1 => self.fb.i64_load8_u(0),
            2 => self.fb.i64_load16_u(0, 0),
            4 => self.fb.i64_load32_u(0, 0),
            _ => self.fb.i64_load(0, 0),
        }
        self.fb.else_();
        self.emit_slow_load_scalar_u_direct(size, pc);
        self.pop_end();
    }

    /// Perform scalar integer store of `size` bytes (`1, 2, 4, 8`) of `val_loc: i64` to `l_va`.
    pub(crate) fn emit_store_scalar(&mut self, slot: BaseCacheSlot, size: u32, val_loc: u32, pc: u64) {
        if self.opts.side_exit_slow_mem {
            self.emit_fast_tlb_addr_side_exit(slot, true, size, true, pc);
            self.fb.local_get(val_loc);
            match size {
                1 => self.fb.i64_store8(0),
                2 => self.fb.i64_store16(0, 0),
                4 => self.fb.i64_store32(0, 0),
                _ => self.fb.i64_store(0, 0),
            }
            return;
        }
        let l_host = self.l_host_addr.unwrap();

        self.emit_fast_tlb_lookup(slot, true, size);
        self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
        self.fb.local_get(l_host);
        self.fb.local_get(val_loc);
        match size {
            1 => self.fb.i64_store8(0),
            2 => self.fb.i64_store16(0, 0),
            4 => self.fb.i64_store32(0, 0),
            _ => self.fb.i64_store(0, 0),
        }
        self.fb.else_();
        self.emit_slow_store_scalar_direct(size, val_loc, pc);
        self.pop_end();
    }

    /// Perform `DC ZVA Xt` (64-byte aligned zero via `memory.fill` fastpath + `env.jit_dc_zva` slowpath).
    pub(crate) fn emit_dc_zva(&mut self, rt: u32, pc: u64) {
        let l_va = self.l_va.unwrap();
        self.emit_read_gpr(rt);
        self.fb.i64_const(!63u64 as i64);
        self.fb.i64_and();
        self.fb.local_set(l_va);

        let slot = Self::base_slot_for_reg(rt);
        if self.opts.side_exit_slow_mem {
            self.emit_fast_tlb_addr_side_exit_opts(slot, true, 64, true, true, pc);
            self.fb.i32_const(0);
            if self.opts.memory64 {
                self.fb.i64_const(64);
            } else {
                self.fb.i32_const(64);
            }
            self.fb.memory_fill();
            return;
        }
        let l_host = self.l_host_addr.unwrap();
        self.emit_fast_tlb_lookup_opts(slot, true, 64, true, true);
        self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
        self.fb.local_get(l_host);
        self.fb.i32_const(0);
        if self.opts.memory64 {
            self.fb.i64_const(64);
        } else {
            self.fb.i32_const(64);
        }
        self.fb.memory_fill();
        self.fb.else_();
        self.emit_prepare_slow_mem_call_light(pc);
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(l_va);
        self.fb.call(FN_DC_ZVA);
        self.fb.local_tee(self.l_t32_a);
        self.fb.i32_const(0);
        self.fb.i32_ne();
        self.fb.local_get(self.l_t32_a);
        self.fb.i32_const(EXIT_SMC_WRITE as i32);
        self.fb.i32_ne();
        self.fb.i32_and();
        self.push_if(BlockType::Void);
        self.emit_br_fault_exit();
        self.pop_end();
        self.emit_finish_slow_mem_ok_light();
        self.pop_end();
    }

    /// Load 128-bit Q value from `l_va` into V-register `rt` (promoted `v128` local or `JitCpuState.v[rt]`).
    pub(crate) fn emit_load_v128(&mut self, slot: BaseCacheSlot, rt: u32, pc: u64) {
        let l_va = self.l_va.unwrap();

        if self.opts.enable_simd {
            if self.opts.side_exit_slow_mem {
                self.emit_fast_tlb_addr_side_exit(slot, false, 16, true, pc);
                self.fb.v128_load(0, 0);
                self.emit_write_v128(rt);
                return;
            }
            let l_host = self.l_host_addr.unwrap();
            self.emit_fast_tlb_lookup(slot, false, 16);
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
            self.fb.local_get(l_host);
            self.fb.v128_load(0, 0);
            self.emit_write_v128(rt);
            self.fb.else_();
            self.emit_prepare_slow_mem_call_light(pc);
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(l_va);
            self.fb.i32_const(rt as i32);
            self.fb.call(FN_SLOW_LOAD_V128);
            self.push_if(BlockType::Void);
            self.emit_br_fault_exit();
            self.pop_end();
            self.emit_finish_slow_mem_ok_light();
            // Reload V[rt] from JitCpuState.v[rt] into promoted v128 local!
            if let Some(vloc) = self.vreg_locals[rt as usize] {
                self.fb.local_get(self.l_cpu);
                self.fb.v128_load(4, off_v(rt));
                self.fb.local_set(vloc);
            }
            self.pop_end();
        } else {
            // Non-SIMD fallback: two 64-bit loads into JitCpuState.v[rt] (preserve l_t64_a for wb!)
            self.emit_load_scalar_u(slot, 8, pc);
            self.fb.local_set(self.l_t64_b);
            self.fb.local_get(l_va);
            self.fb.i64_const(8);
            self.fb.i64_add();
            self.fb.local_set(l_va);
            self.emit_load_scalar_u(slot, 8, pc);
            self.fb.local_set(self.l_t64_c);

            self.fb.local_get(self.l_cpu);
            self.fb.local_get(self.l_t64_b);
            self.fb.i64_store(3, off_v(rt));
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(self.l_t64_c);
            self.fb.i64_store(3, off_v(rt) + 8);
        }
    }

    /// Store 128-bit Q value from V-register `rt` to `l_va`.
    pub(crate) fn emit_store_v128(&mut self, slot: BaseCacheSlot, rt: u32, pc: u64) {
        let l_va = self.l_va.unwrap();

        if self.opts.enable_simd {
            if self.opts.side_exit_slow_mem {
                self.emit_fast_tlb_addr_side_exit(slot, true, 16, true, pc);
                self.emit_read_v128(rt);
                self.fb.v128_store(0, 0);
                return;
            }
            let l_host = self.l_host_addr.unwrap();
            self.emit_fast_tlb_lookup(slot, true, 16);
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
            self.fb.local_get(l_host);
            self.emit_read_v128(rt);
            self.fb.v128_store(0, 0);
            self.fb.else_();
            // Ensure JitCpuState.v[rt] has the latest value before jit_slow_store_v128!
            if let Some(vloc) = self.vreg_locals[rt as usize] {
                self.fb.local_get(self.l_cpu);
                self.fb.local_get(vloc);
                self.fb.v128_store(4, off_v(rt));
            }
            self.emit_prepare_slow_mem_call_light(pc);
            self.fb.local_get(self.l_cpu);
            self.fb.local_get(l_va);
            self.fb.i32_const(rt as i32);
            self.fb.call(FN_SLOW_STORE_V128);
            self.fb.local_tee(self.l_t32_a);
            self.fb.i32_const(0);
            self.fb.i32_ne();
            self.fb.local_get(self.l_t32_a);
            self.fb.i32_const(EXIT_SMC_WRITE as i32);
            self.fb.i32_ne();
            self.fb.i32_and();
            self.push_if(BlockType::Void);
            self.emit_br_fault_exit();
            self.pop_end();
            self.emit_finish_slow_mem_ok_light();
            self.pop_end();
        } else {
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, off_v(rt));
            self.fb.local_set(self.l_t64_b);
            self.emit_store_scalar(slot, 8, self.l_t64_b, pc);
            self.fb.local_get(l_va);
            self.fb.i64_const(8);
            self.fb.i64_add();
            self.fb.local_set(l_va);
            self.fb.local_get(self.l_cpu);
            self.fb.i64_load(3, off_v(rt) + 8);
            self.fb.local_set(self.l_t64_b);
            self.emit_store_scalar(slot, 8, self.l_t64_b, pc);
        }
    }

    /// Try to reuse the active intra-block translated base pointer (`l_host_addr`, `l_page_off`)
    /// for a same-base, same-direction constant-offset access `[rn, #off]` of `access_bytes` bytes.
    /// Supports both positive (`0..=2048`, folded directly into the Wasm memarg offset) and
    /// negative (`-2048..0`, shifting `l_host_addr` and `l_page_off` down in-place for descending
    /// stack prologues and struct accesses) deltas with exact same-page boundary guards.
    fn try_emit_anchored_addr(
        &mut self,
        rn: u32,
        off: i64,
        is_write: bool,
        access_bytes: u32,
        pc: u64,
    ) -> Option<u32> {
        if !self.opts.side_exit_slow_mem {
            return None;
        }
        let anchor = self.block_mem_anchor?;
        if anchor.rn != rn || anchor.is_write != is_write || access_bytes == 0 || access_bytes > 32 {
            return None;
        }
        let delta = off.checked_sub(anchor.base_off)?;
        if !(-2048..=2048).contains(&delta) {
            return None;
        }
        let l_host = self.l_host_addr.unwrap();
        let l_page_off = self.l_page_off.unwrap();
        if delta >= 0 {
            let delta_u32 = delta as u32;
            let guard_sub = delta_u32 + access_bytes - 1;
            if guard_sub > 0 {
                self.fb.local_get(l_page_off);
                self.fb.local_get(self.l_page_mask.unwrap());
                self.fb.i32_const(guard_sub as i32);
                self.fb.i32_sub();
                self.fb.i32_gt_u();
                self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
                self.emit_br_slow_mem_exit(pc);
                self.pop_end();
            }
            if is_write {
                self.emit_clear_excl_if_granule_matches(l_host, delta_u32, access_bytes);
            }
            self.fb.local_get(l_host);
            return Some(delta_u32);
        }

        // Negative delta (`-2048 <= delta < 0`): guard lower page boundary (and upper bound only
        // if `access_bytes - 1 > neg`), then shift `l_page_off` and `l_host_addr` down by `neg`
        // so the anchor stays valid for subsequent accesses at `off`.
        let neg = (-delta) as u32;
        self.fb.local_get(l_page_off);
        self.fb.i32_const(neg as i32);
        self.fb.i32_lt_u();
        if access_bytes - 1 > neg {
            let over = (access_bytes - 1) - neg;
            self.fb.local_get(l_page_off);
            self.fb.local_get(self.l_page_mask.unwrap());
            self.fb.i32_const(over as i32);
            self.fb.i32_sub();
            self.fb.i32_gt_u();
            self.fb.i32_or();
        }
        self.push_if_hinted(BlockType::Void, BRANCH_HINT_UNLIKELY);
        self.emit_br_slow_mem_exit(pc);
        self.pop_end();

        self.fb.local_get(l_page_off);
        self.fb.i32_const(neg as i32);
        self.fb.i32_sub();
        self.fb.local_set(l_page_off);

        self.fb.local_get(l_host);
        if self.opts.memory64 {
            self.fb.i64_const(neg as i64);
            self.fb.i64_sub();
        } else {
            self.fb.i32_const(neg as i32);
            self.fb.i32_sub();
        }
        self.fb.local_tee(l_host);
        self.block_mem_anchor = Some(BlockMemAnchor {
            base_off: off,
            ..anchor
        });
        if is_write {
            self.emit_clear_excl_if_granule_matches(l_host, 0, access_bytes);
        }
        Some(0)
    }

    /// Look ahead within the current basic block to decide whether seeding `block_mem_anchor`
    /// (`local.tee(l_host_addr)`) will be reused by a subsequent same-base constant-offset access.
    fn has_same_base_mem_ahead(
        blk: &BasicBlock,
        idx: usize,
        rn: u32,
        base_off: i64,
        is_write: bool,
        pauth_enabled: bool,
    ) -> bool {
        let end = (idx + 9).min(blk.insns.len());
        for &w in &blk.insns[idx + 1..end] {
            let top = (w >> 25) & 0xF;
            if matches!(top, 0b0100 | 0b0110 | 0b1100 | 0b1110) {
                let w_rn = (w >> 5) & 0x1F;
                // LDP / STP (non-writeback)
                if (w & 0x3A00_0000) == 0x2800_0000 {
                    let mode = (w >> 23) & 3;
                    if (mode == 0 || mode == 2) && w_rn == rn {
                        let w_write = ((w >> 22) & 1) == 0;
                        let opc = (w >> 30) & 3;
                        let is_simd = ((w >> 26) & 1) != 0;
                        let scale = if is_simd {
                            match opc { 0 => 2, 1 => 3, 2 => 4, _ => return false }
                        } else {
                            match (opc, !w_write) { (0, _) => 2, (1, true) => 2, (2, _) => 3, _ => return false }
                        };
                        let off2 = sign_extend(((w >> 15) & 0x7F) as u64, 7).wrapping_shl(scale) as i64;
                        if w_write == is_write && (-2048..=2048).contains(&(off2.wrapping_sub(base_off))) {
                            return true;
                        }
                    }
                    return false;
                }
                // LDR / STR (uimm, LDUR/STUR, or non-writeback LDRAA/LDRAB when PAuth disabled)
                if (w & 0x3B00_0000) == 0x3800_0000 || (w & 0x3B00_0000) == 0x3900_0000 {
                    if !pauth_enabled && (w & 0xFF20_0400) == 0xF820_0400 {
                        let wb = ((w >> 11) & 1) != 0;
                        if !wb && w_rn == rn && !is_write {
                            let sbit = ((w >> 22) & 1) as u64;
                            let imm9 = ((w >> 12) & 0x1FF) as u64;
                            let off2 = sign_extend((sbit << 9) | imm9, 10).wrapping_shl(3) as i64;
                            if (-2048..=2048).contains(&(off2.wrapping_sub(base_off))) {
                                return true;
                            }
                        }
                        return false;
                    }
                    let is_simd = ((w >> 26) & 1) != 0;
                    let is_uimm = ((w >> 24) & 1) != 0;
                    let opc = (w >> 22) & 3;
                    let size = (w >> 30) & 3;
                    if !is_simd && size == 3 && opc == 2 && is_uimm {
                        continue; // PRFM -> NOP
                    }
                    if w_rn == rn && (is_uimm || (((w >> 21) & 1) == 0 && ((w >> 10) & 3) == 0)) {
                        let w_write = if is_simd { (opc & 1) == 0 } else { opc == 0 };
                        let scale = if is_simd && (opc & 2) != 0 {
                            if size == 0 { 4 } else { return false }
                        } else {
                            size
                        };
                        let off2 = if is_uimm {
                            (((w >> 10) & 0xFFF) as i64) << scale
                        } else {
                            sign_extend(((w >> 12) & 0x1FF) as u64, 9) as i64
                        };
                        if w_write == is_write && (-2048..=2048).contains(&(off2.wrapping_sub(base_off))) {
                            return true;
                        }
                    }
                    return false;
                }
                return false;
            }
        }
        false
    }

    // =========================================================================
    // Loads and Stores (op0 = x1x0)
    // =========================================================================
    pub(crate) fn compile_ldst(&mut self, blk: &BasicBlock, idx: usize, insn: u32, pc: u64) -> bool {
        // 1. Load/Store Exclusive, Ordered (LDAR/STLR), and CAS/CASP: [29:24] = 001000
        if (insn & 0x3F00_0000) == 0x0800_0000 {
            return self.compile_ldst_ordered_cas(insn, pc);
        }
        // 2. AdvSIMD load/store multiple/single structures: [29:24] = 001100 or 001101
        if (insn & 0x3E00_0000) == 0x0C00_0000 {
            return self.compile_simd_ldst_struct(insn, pc);
        }
        // 3. Load register (literal): [29:27] = 011, [25:24] = 00
        if (insn & 0x3B00_0000) == 0x1800_0000 {
            return self.compile_ldr_literal(insn, pc);
        }
        // 3b. LDAPUR / STLUR
        if (insn & 0x3F20_0C00) == 0x1900_0000 {
            return self.compile_ldapur_stlur(insn, pc);
        }
        // 4. Load/Store Pair (LDP / STP / LDNP / STNP / LDPSW)
        if (insn & 0x3A00_0000) == 0x2800_0000 {
            return self.compile_ldst_pair(blk, idx, insn, pc);
        }
        // 5. Load/Store Register (uimm, unscaled, post/pre-idx, reg-offset, LSE atomics, LDAPR)
        if (insn & 0x3B00_0000) == 0x3800_0000 || (insn & 0x3B00_0000) == 0x3900_0000 {
            return self.compile_ldst_reg(blk, idx, insn, pc);
        }
        false
    }

    fn apply_load_sign_ext(&mut self, size: u32, opc: u32) -> bool {
        match (size, opc) {
            (_, 1) => true, // unsigned
            (0, 2) => { self.fb.i64_extend8_s(); true }
            (0, 3) => { self.fb.i32_wrap_i64(); self.fb.i32_extend8_s(); self.fb.i64_extend_i32_u(); true }
            (1, 2) => { self.fb.i64_extend16_s(); true }
            (1, 3) => { self.fb.i32_wrap_i64(); self.fb.i32_extend16_s(); self.fb.i64_extend_i32_u(); true }
            (2, 2) => { self.fb.i64_extend32_s(); true }
            _ => false,
        }
    }

    fn compile_ldst_ordered_cas(&mut self, insn: u32, pc: u64) -> bool {
        let size = (insn >> 30) & 3;
        let o2 = (insn >> 23) & 1;
        let l = (insn >> 22) & 1;
        let o1 = (insn >> 21) & 1;
        let rs = (insn >> 16) & 0x1F;
        let rn = (insn >> 5) & 0x1F;
        let rt = insn & 0x1F;

        // Non-exclusive Load-Acquire / Store-Release: o2 == 1, o1 == 0
        if o2 == 1 && o1 == 0 {
            let bytes = 1u32 << size;
            let slot = Self::base_slot_for_reg(rn);
            if self.opts.smp {
                if self.opts.shared_memory_max_pages.is_none() {
                    return false;
                }
                let l_host = self.l_host_addr.unwrap();
                self.emit_read_gpr_sp(rn);
                self.fb.local_set(self.l_va.unwrap());
                let side_exit = self.opts.side_exit_slow_mem;
                if side_exit {
                    self.emit_fast_tlb_aligned_side_exit(slot, l == 0, bytes, pc);
                } else {
                    self.emit_materialize_lazy_flags();
                    self.emit_fast_tlb_lookup_inner(slot, l == 0, bytes, false);
                    self.emit_host_aligned_and(l_host, bytes);
                    self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
                }
                if l == 1 {
                    self.fb.local_get(l_host);
                    match bytes {
                        1 => {
                            self.fb.i32_atomic_load8_u(0);
                            self.fb.i64_extend_i32_u();
                        }
                        2 => {
                            self.fb.i32_atomic_load16_u(0);
                            self.fb.i64_extend_i32_u();
                        }
                        4 => {
                            self.fb.i32_atomic_load(0);
                            self.fb.i64_extend_i32_u();
                        }
                        _ => self.fb.i64_atomic_load(0),
                    }
                    self.emit_write_gpr(rt);
                } else {
                    self.emit_clear_excl_if_granule_matches(l_host, 0, bytes);
                    self.fb.local_get(l_host);
                    self.emit_read_gpr(rt);
                    match bytes {
                        1 => {
                            self.fb.i32_wrap_i64();
                            self.fb.i32_atomic_store8(0);
                        }
                        2 => {
                            self.fb.i32_wrap_i64();
                            self.fb.i32_atomic_store16(0);
                        }
                        4 => {
                            self.fb.i32_wrap_i64();
                            self.fb.i32_atomic_store(0);
                        }
                        _ => self.fb.i64_atomic_store(0),
                    }
                    // Wake any vCPU parked in `smp_wfe` (ticket-lock handoff!) via 1-cycle predictable check.
                    self.emit_smp_wake_wfe_waiters();
                }
                if !side_exit {
                    self.fb.else_();
                    self.emit_interp_fallback_inline(pc);
                    self.pop_end();
                }
                return true;
            }
            self.emit_read_gpr_sp(rn);
            self.fb.local_set(self.l_va.unwrap());
            if l == 1 {
                self.emit_load_scalar_u(slot, bytes, pc);
                self.emit_write_gpr(rt);
            } else {
                self.emit_read_gpr(rt);
                self.fb.local_set(self.l_t64_a);
                self.emit_store_scalar(slot, bytes, self.l_t64_a, pc);
            }
            return true;
        }

        // CAS / CASA / CASL / CASAL: o2 == 1, o1 == 1
        if o2 == 1 && o1 == 1 {
            let bytes = 1u32 << size;
            let slot = Self::base_slot_for_reg(rn);
            let l_host = self.l_host_addr.unwrap();
            if self.opts.smp {
                if self.opts.shared_memory_max_pages.is_none() {
                    return false;
                }
                self.emit_read_gpr_sp(rn);
                self.fb.local_set(self.l_va.unwrap());
                let side_exit = self.opts.side_exit_slow_mem;
                if side_exit {
                    self.emit_fast_tlb_aligned_side_exit(slot, true, bytes, pc);
                } else {
                    self.emit_materialize_lazy_flags();
                    self.emit_fast_tlb_lookup_inner(slot, true, bytes, false);
                    self.emit_host_aligned_and(l_host, bytes);
                    self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
                }
                self.emit_clear_excl_if_granule_matches(l_host, 0, bytes);
                // expected (masked for subword comparison) -> l_t64_b
                self.emit_read_gpr(rs);
                if bytes < 8 {
                    let mask = (1u64 << (bytes * 8)) - 1;
                    self.fb.i64_const(mask as i64);
                    self.fb.i64_and();
                }
                self.fb.local_set(self.l_t64_b);

                self.fb.local_get(l_host);
                match bytes {
                    1 => {
                        self.fb.local_get(self.l_t64_b);
                        self.fb.i32_wrap_i64();
                        self.emit_read_gpr(rt);
                        self.fb.i32_wrap_i64();
                        self.fb.i32_atomic_rmw8_cmpxchg_u(0);
                        self.fb.i64_extend_i32_u();
                    }
                    2 => {
                        self.fb.local_get(self.l_t64_b);
                        self.fb.i32_wrap_i64();
                        self.emit_read_gpr(rt);
                        self.fb.i32_wrap_i64();
                        self.fb.i32_atomic_rmw16_cmpxchg_u(0);
                        self.fb.i64_extend_i32_u();
                    }
                    4 => {
                        self.fb.local_get(self.l_t64_b);
                        self.fb.i32_wrap_i64();
                        self.emit_read_gpr(rt);
                        self.fb.i32_wrap_i64();
                        self.fb.i32_atomic_rmw_cmpxchg(0);
                        self.fb.i64_extend_i32_u();
                    }
                    _ => {
                        self.fb.local_get(self.l_t64_b);
                        self.emit_read_gpr(rt);
                        self.fb.i64_atomic_rmw_cmpxchg(0);
                    }
                }
                self.fb.local_tee(self.l_t64_a); // old
                self.emit_write_gpr(rs);
                // Wake WFE lock waiters only when CAS actually wrote the replacement value.
                self.fb.local_get(self.l_t64_a);
                self.fb.local_get(self.l_t64_b);
                self.fb.i64_eq();
                self.push_if(BlockType::Void);
                self.emit_smp_wake_wfe_waiters();
                self.pop_end();
                if !side_exit {
                    self.fb.else_();
                    self.emit_interp_fallback_inline(pc);
                    self.pop_end();
                }
                return true;
            }
            self.emit_read_gpr_sp(rn);
            self.fb.local_set(self.l_va.unwrap());

            let side_exit = self.opts.side_exit_slow_mem;
            if side_exit {
                self.emit_fast_tlb_addr_side_exit(slot, true, bytes, true, pc);
                self.fb.local_set(l_host);
            } else {
                self.emit_materialize_lazy_flags();
                self.emit_fast_tlb_lookup(slot, true, bytes);
                self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
            }
            self.fb.local_get(l_host);
            match bytes {
                1 => self.fb.i64_load8_u(0),
                2 => self.fb.i64_load16_u(0, 0),
                4 => self.fb.i64_load32_u(0, 0),
                _ => self.fb.i64_load(0, 0),
            }
            self.fb.local_tee(self.l_t64_a); // old
            self.emit_read_gpr(rs);
            if bytes < 8 {
                let mask = (1u64 << (bytes * 8)) - 1;
                self.fb.i64_const(mask as i64);
                self.fb.i64_and();
            }
            self.fb.i64_eq();
            self.push_if(BlockType::Void);
            self.fb.local_get(l_host);
            self.emit_read_gpr(rt);
            match bytes {
                1 => self.fb.i64_store8(0),
                2 => self.fb.i64_store16(0, 0),
                4 => self.fb.i64_store32(0, 0),
                _ => self.fb.i64_store(0, 0),
            }
            self.pop_end();
            self.fb.local_get(self.l_t64_a);
            self.emit_write_gpr(rs);
            if !side_exit {
                self.fb.else_();
                self.emit_interp_fallback_inline(pc);
                self.pop_end();
            }
            return true;
        }

        // Single-core Load/Store Exclusive (`LDXR`/`LDAXR`/`STXR`/`STLXR`): o2 == 0, o1 == 0
        if o2 == 0 && o1 == 0 && !self.opts.smp {
            let bytes = 1u32 << size;
            let slot = Self::base_slot_for_reg(rn);
            let l_host = self.l_host_addr.unwrap();
            let l_excl = self.l_excl_valid.unwrap();
            self.emit_read_gpr_sp(rn);
            self.fb.local_set(self.l_va.unwrap());
            let side_exit = self.opts.side_exit_slow_mem;
            if !side_exit {
                self.emit_materialize_lazy_flags();
            }

            if l == 1 {
                if side_exit {
                    self.emit_fast_tlb_addr_side_exit(slot, false, bytes, false, pc);
                    self.fb.local_set(l_host);
                } else {
                    self.emit_fast_tlb_lookup_inner(slot, false, bytes, false);
                    self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
                }
                self.fb.local_get(l_host);
                match bytes {
                    1 => self.fb.i64_load8_u(0),
                    2 => self.fb.i64_load16_u(0, 0),
                    4 => self.fb.i64_load32_u(0, 0),
                    _ => self.fb.i64_load(0, 0),
                }
                self.emit_write_gpr(rt);
                self.fb.i32_const(1);
                self.fb.local_set(l_excl);
                self.fb.local_get(self.l_cpu);
                self.fb.i32_const(1);
                self.fb.i32_store(2, OFF_EXCL_VALID);
                self.fb.local_get(self.l_cpu);
                self.fb.local_get(l_host);
                if self.opts.memory64 {
                    self.fb.i64_const(!63i64);
                    self.fb.i64_and();
                    self.fb.i64_store(3, OFF_EXCL_HOST_GRANULE64);
                } else {
                    self.fb.i32_const(!63i32);
                    self.fb.i32_and();
                    self.fb.i32_store(2, OFF_EXCL_HOST_GRANULE);
                }
                if !side_exit {
                    self.fb.else_();
                    self.emit_interp_fallback_inline(pc);
                    self.pop_end();
                }
            } else {
                // `STXR`/`STLXR`: check write permissions & !SMC (skipping `excl_valid != 0` guard!).
                if side_exit {
                    self.emit_fast_tlb_addr_side_exit(slot, true, bytes, false, pc);
                    self.fb.local_set(l_host);
                } else {
                    self.emit_fast_tlb_lookup_inner(slot, true, bytes, false);
                    self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
                }
                self.fb.local_get(l_excl);
                self.fb.local_get(l_host);
                if self.opts.memory64 {
                    self.fb.i64_const(!63i64);
                    self.fb.i64_and();
                    self.fb.local_get(self.l_cpu);
                    self.fb.i64_load(3, OFF_EXCL_HOST_GRANULE64);
                    self.fb.i64_eq();
                } else {
                    self.fb.i32_const(!63i32);
                    self.fb.i32_and();
                    self.fb.local_get(self.l_cpu);
                    self.fb.i32_load(2, OFF_EXCL_HOST_GRANULE);
                    self.fb.i32_eq();
                }
                self.fb.i32_and();
                self.push_if(BlockType::I64);
                self.fb.local_get(l_host);
                self.emit_read_gpr(rt);
                match bytes {
                    1 => self.fb.i64_store8(0),
                    2 => self.fb.i64_store16(0, 0),
                    4 => self.fb.i64_store32(0, 0),
                    _ => self.fb.i64_store(0, 0),
                }
                self.fb.i64_const(0);
                self.fb.else_();
                self.fb.i64_const(1);
                self.pop_end();
                // Unconditional write after join keeps `detach_lazy_if_uses(rs)` consistent across both arms!
                self.emit_write_gpr(rs);
                self.fb.i32_const(0);
                self.fb.local_set(l_excl);
                self.fb.local_get(self.l_cpu);
                self.fb.i32_const(0);
                self.fb.i32_store(2, OFF_EXCL_VALID);
                if !side_exit {
                    self.fb.else_();
                    self.emit_interp_fallback_inline(pc);
                    self.pop_end();
                }
            }
            return true;
        }

        // SMP exclusives / LDXP / STXP / CASP -> jit_interp_one
        false
    }

    /// Cold-branch inline fallback to `jit_interp_one` inside an `else` of an instruction (keeps `pending_insns` accurate!).
    /// Callers MUST materialize lazy flags BEFORE the enclosing `if/else` so fast and slow paths agree on `l_nzcv`!
    pub(crate) fn emit_interp_fallback_inline(&mut self, pc: u64) {
        self.block_mem_anchor = None;
        if self.opts.side_exit_slow_mem {
            self.emit_br_slow_mem_exit(pc);
            return;
        }
        debug_assert_eq!(
            self.lazy_flags,
            LazyFlags::Materialized,
            "lazy_flags must be materialized before branching to emit_interp_fallback_inline"
        );
        self.emit_prepare_slow_mem_call(pc);
        // Correct insn_count for jit_interp_one (which will increment by 1 itself): subtract 1 from what prepare wrote.
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_cpu);
        self.fb.i64_load(3, OFF_INSN_COUNT);
        self.fb.i64_const(1);
        self.fb.i64_sub();
        self.fb.i64_store(3, OFF_INSN_COUNT);

        self.fb.local_get(self.l_cpu);
        self.emit_va(pc);
        self.fb.call(FN_INTERP_ONE);
        self.push_if(BlockType::Void);
        self.fb.local_get(self.l_cpu);
        self.fb.i32_load(2, OFF_EXIT_REASON);
        self.fb.return_();
        self.pop_end();

        // Restore original insn_count (since end-of-block commit will count this instruction too!).
        self.fb.local_get(self.l_cpu);
        self.fb.local_get(self.l_t64_d);
        self.fb.i64_store(3, OFF_INSN_COUNT);
        self.emit_load_promoted_state();
        self.emit_load_tlb_state();
    }

    fn compile_ldapur_stlur(&mut self, insn: u32, pc: u64) -> bool {
        let size = (insn >> 30) & 3;
        let opc = (insn >> 22) & 3;
        let imm9 = ((insn >> 12) & 0x1FF) as u64;
        let rn = (insn >> 5) & 0x1F;
        let rt = insn & 0x1F;
        let bytes = 1u32 << size;
        let slot = Self::base_slot_for_reg(rn);

        if opc != 0 && !matches!((size, opc), (_, 1) | (0, 2) | (0, 3) | (1, 2) | (1, 3) | (2, 2)) {
            return false;
        }

        if self.opts.smp {
            if self.opts.shared_memory_max_pages.is_none() {
                return false;
            }
            let l_host = self.l_host_addr.unwrap();
            self.emit_read_gpr_sp(rn);
            let off = sign_extend(imm9, 9);
            if off != 0 {
                self.fb.i64_const(off as i64);
                self.fb.i64_add();
            }
            self.fb.local_set(self.l_va.unwrap());
            let side_exit = self.opts.side_exit_slow_mem;
            if side_exit {
                self.emit_fast_tlb_aligned_side_exit(slot, opc == 0, bytes, pc);
            } else {
                self.emit_materialize_lazy_flags();
                self.emit_fast_tlb_lookup_inner(slot, opc == 0, bytes, false);
                self.emit_host_aligned_and(l_host, bytes);
                self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
            }
            if opc == 0 {
                self.emit_clear_excl_if_granule_matches(l_host, 0, bytes);
                self.fb.local_get(l_host);
                self.emit_read_gpr(rt);
                match bytes {
                    1 => {
                        self.fb.i32_wrap_i64();
                        self.fb.i32_atomic_store8(0);
                    }
                    2 => {
                        self.fb.i32_wrap_i64();
                        self.fb.i32_atomic_store16(0);
                    }
                    4 => {
                        self.fb.i32_wrap_i64();
                        self.fb.i32_atomic_store(0);
                    }
                    _ => self.fb.i64_atomic_store(0),
                }
                self.emit_smp_wake_wfe_waiters();
            } else {
                self.fb.local_get(l_host);
                match bytes {
                    1 => {
                        self.fb.i32_atomic_load8_u(0);
                        self.fb.i64_extend_i32_u();
                    }
                    2 => {
                        self.fb.i32_atomic_load16_u(0);
                        self.fb.i64_extend_i32_u();
                    }
                    4 => {
                        self.fb.i32_atomic_load(0);
                        self.fb.i64_extend_i32_u();
                    }
                    _ => self.fb.i64_atomic_load(0),
                }
                self.apply_load_sign_ext(size, opc);
                self.emit_write_gpr(rt);
            }
            if !side_exit {
                self.fb.else_();
                self.emit_interp_fallback_inline(pc);
                self.pop_end();
            }
            return true;
        }

        self.emit_read_gpr_sp(rn);
        let off = sign_extend(imm9, 9);
        if off != 0 {
            self.fb.i64_const(off as i64);
            self.fb.i64_add();
        }
        self.fb.local_set(self.l_va.unwrap());

        if opc == 0 {
            self.emit_read_gpr(rt);
            self.fb.local_set(self.l_t64_a);
            self.emit_store_scalar(slot, bytes, self.l_t64_a, pc);
        } else {
            self.emit_load_scalar_u(slot, bytes, pc);
            self.apply_load_sign_ext(size, opc);
            self.emit_write_gpr(rt);
        }
        true
    }

    fn compile_ldr_literal(&mut self, insn: u32, pc: u64) -> bool {
        let opc = (insn >> 30) & 3;
        let is_simd = ((insn >> 26) & 1) != 0;
        let imm19 = ((insn >> 5) & 0x7_FFFF) as u64;
        let rt = insn & 0x1F;
        let addr = pc.wrapping_add(sign_extend(imm19 << 2, 21));

        if is_simd {
            if self.opts.fp_trapped || opc == 3 {
                return false;
            }
            self.emit_va(addr);
            self.fb.local_set(self.l_va.unwrap());
            match opc {
                0 => {
                    self.emit_load_scalar_u(BaseCacheSlot::Mru, 4, pc);
                    self.emit_write_v_scalar_u64(rt);
                }
                1 => {
                    self.emit_load_scalar_u(BaseCacheSlot::Mru, 8, pc);
                    self.emit_write_v_scalar_u64(rt);
                }
                2 => {
                    self.emit_load_v128(BaseCacheSlot::Mru, rt, pc);
                }
                _ => return false,
            }
            return true;
        }

        if opc == 3 {
            return true; // PRFM literal -> NOP
        }
        self.emit_va(addr);
        self.fb.local_set(self.l_va.unwrap());
        match opc {
            0 => {
                self.emit_load_scalar_u(BaseCacheSlot::Mru, 4, pc);
                self.emit_write_gpr(rt);
            }
            1 => {
                self.emit_load_scalar_u(BaseCacheSlot::Mru, 8, pc);
                self.emit_write_gpr(rt);
            }
            2 => {
                self.emit_load_scalar_u(BaseCacheSlot::Mru, 4, pc);
                self.fb.i64_extend32_s();
                self.emit_write_gpr(rt);
            }
            _ => return false,
        }
        true
    }

    fn compile_ldst_pair(&mut self, blk: &BasicBlock, idx: usize, insn: u32, pc: u64) -> bool {
        let opc = (insn >> 30) & 3;
        let is_simd = ((insn >> 26) & 1) != 0;
        let mode = (insn >> 23) & 3; // 0=LDNP/STNP, 1=post-idx, 2=signed-off, 3=pre-idx
        let is_load = ((insn >> 22) & 1) != 0;
        let imm7 = ((insn >> 15) & 0x7F) as u64;
        let rt2 = (insn >> 10) & 0x1F;
        let rn = (insn >> 5) & 0x1F;
        let rt = insn & 0x1F;

        if is_simd && self.opts.fp_trapped {
            return false;
        }
        let scale = if is_simd {
            match opc {
                0 => 2u32,
                1 => 3u32,
                2 => 4u32,
                _ => return false,
            }
        } else {
            match (opc, is_load) {
                (0, _) => 2u32,
                (1, true) => 2u32, // LDPSW
                (2, _) => 3u32,
                _ => return false,
            }
        };

        let dbytes = 1u32 << scale;
        let total_bytes = dbytes * 2;
        let offset = sign_extend(imm7, 7).wrapping_shl(scale);
        let wb = mode == 1 || mode == 3;
        let slot = Self::base_slot_for_reg(rn);
        let l_va = self.l_va.unwrap();
        let l_host = self.l_host_addr.unwrap();
        let direct_side_exit = self.opts.side_exit_slow_mem;

        // Fast intra-block same-base memarg folding for non-writeback LDP/STP!
        if direct_side_exit && !wb {
            let off_i64 = offset as i64;
            let mem_off = if let Some(delta) = self.try_emit_anchored_addr(rn, off_i64, !is_load, total_bytes, pc) {
                // l_host already holds the anchor host address and is on top of stack!
                delta
            } else {
                self.emit_read_gpr_sp(rn);
                if offset != 0 {
                    self.fb.i64_const(off_i64);
                    self.fb.i64_add();
                }
                self.fb.local_set(l_va);
                self.emit_fast_tlb_addr_side_exit(slot, !is_load, total_bytes, true, pc);
                self.fb.local_tee(l_host);
                if Self::has_same_base_mem_ahead(blk, idx, rn, off_i64, !is_load, self.opts.pauth_enabled) {
                    self.block_mem_anchor = Some(BlockMemAnchor {
                        rn,
                        rn_local: self.gpr_locals[rn as usize],
                        base_off: off_i64,
                        is_write: !is_load,
                    });
                }
                0u32
            };

            if is_simd {
                if is_load {
                    match scale {
                        2 => {
                            self.fb.i64_load32_u(0, mem_off);
                            self.emit_write_v_scalar_u64(rt);
                            self.fb.local_get(l_host);
                            self.fb.i64_load32_u(0, mem_off + 4);
                            self.emit_write_v_scalar_u64(rt2);
                        }
                        3 => {
                            self.fb.i64_load(0, mem_off);
                            self.emit_write_v_scalar_u64(rt);
                            self.fb.local_get(l_host);
                            self.fb.i64_load(0, mem_off + 8);
                            self.emit_write_v_scalar_u64(rt2);
                        }
                        4 => {
                            if self.opts.enable_simd {
                                self.fb.v128_load(0, mem_off);
                                self.emit_write_v128(rt);
                                self.fb.local_get(l_host);
                                self.fb.v128_load(0, mem_off + 16);
                                self.emit_write_v128(rt2);
                            } else {
                                self.fb.drop();
                                for (idx_b, reg) in [(mem_off, rt), (mem_off + 16, rt2)] {
                                    self.fb.local_get(self.l_cpu);
                                    self.fb.local_get(l_host);
                                    self.fb.i64_load(0, idx_b);
                                    self.fb.i64_store(3, off_v(reg));
                                    self.fb.local_get(self.l_cpu);
                                    self.fb.local_get(l_host);
                                    self.fb.i64_load(0, idx_b + 8);
                                    self.fb.i64_store(3, off_v(reg) + 8);
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                } else {
                    match scale {
                        2 => {
                            self.emit_read_v_scalar_u64(rt);
                            self.fb.i64_store32(0, mem_off);
                            self.fb.local_get(l_host);
                            self.emit_read_v_scalar_u64(rt2);
                            self.fb.i64_store32(0, mem_off + 4);
                        }
                        3 => {
                            self.emit_read_v_scalar_u64(rt);
                            self.fb.i64_store(0, mem_off);
                            self.fb.local_get(l_host);
                            self.emit_read_v_scalar_u64(rt2);
                            self.fb.i64_store(0, mem_off + 8);
                        }
                        4 => {
                            if self.opts.enable_simd {
                                self.emit_read_v128(rt);
                                self.fb.v128_store(0, mem_off);
                                self.fb.local_get(l_host);
                                self.emit_read_v128(rt2);
                                self.fb.v128_store(0, mem_off + 16);
                            } else {
                                self.fb.drop();
                                for (idx_b, reg) in [(mem_off, rt), (mem_off + 16, rt2)] {
                                    self.fb.local_get(l_host);
                                    self.fb.local_get(self.l_cpu);
                                    self.fb.i64_load(3, off_v(reg));
                                    self.fb.i64_store(0, idx_b);
                                    self.fb.local_get(l_host);
                                    self.fb.local_get(self.l_cpu);
                                    self.fb.i64_load(3, off_v(reg) + 8);
                                    self.fb.i64_store(0, idx_b + 8);
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                }
            } else if is_load {
                if scale == 2 {
                    if opc == 1 { self.fb.i64_load32_s(0, mem_off); } else { self.fb.i64_load32_u(0, mem_off); }
                } else {
                    self.fb.i64_load(0, mem_off);
                }
                if rt != rt2 {
                    self.emit_write_gpr(rt);
                    self.fb.local_get(l_host);
                    if scale == 2 {
                        if opc == 1 { self.fb.i64_load32_s(0, mem_off + 4); } else { self.fb.i64_load32_u(0, mem_off + 4); }
                    } else {
                        self.fb.i64_load(0, mem_off + 8);
                    }
                    self.emit_write_gpr(rt2);
                } else {
                    self.fb.drop();
                    self.fb.local_get(l_host);
                    if scale == 2 {
                        if opc == 1 { self.fb.i64_load32_s(0, mem_off + 4); } else { self.fb.i64_load32_u(0, mem_off + 4); }
                    } else {
                        self.fb.i64_load(0, mem_off + 8);
                    }
                    self.emit_write_gpr(rt2);
                }
            } else {
                self.emit_read_gpr(rt);
                if scale == 2 { self.fb.i64_store32(0, mem_off); } else { self.fb.i64_store(0, mem_off); }
                self.fb.local_get(l_host);
                self.emit_read_gpr(rt2);
                if scale == 2 { self.fb.i64_store32(0, mem_off + 4); } else { self.fb.i64_store(0, mem_off + 8); }
            }
            return true;
        }

        // Compute base -> l_t64_a, addr -> l_va
        self.emit_read_gpr_sp(rn);
        self.fb.local_tee(self.l_t64_a);
        if mode != 1 && offset != 0 {
            self.fb.i64_const(offset as i64);
            self.fb.i64_add();
        }
        self.fb.local_set(l_va);

        // Single Fast-TLB/base-cache lookup for the whole pair (`total_bytes`)!
        if is_simd {
            if direct_side_exit {
                self.emit_fast_tlb_addr_side_exit(slot, !is_load, total_bytes, true, pc);
                self.fb.local_tee(l_host);
                if is_load {
                    match scale {
                        2 => {
                            self.fb.i64_load32_u(0, 0);
                            self.emit_write_v_scalar_u64(rt);
                            self.fb.local_get(l_host);
                            self.fb.i64_load32_u(0, 4);
                            self.emit_write_v_scalar_u64(rt2);
                        }
                        3 => {
                            self.fb.i64_load(0, 0);
                            self.emit_write_v_scalar_u64(rt);
                            self.fb.local_get(l_host);
                            self.fb.i64_load(0, 8);
                            self.emit_write_v_scalar_u64(rt2);
                        }
                        4 => {
                            if self.opts.enable_simd {
                                self.fb.v128_load(0, 0);
                                self.emit_write_v128(rt);
                                self.fb.local_get(l_host);
                                self.fb.v128_load(0, 16);
                                self.emit_write_v128(rt2);
                            } else {
                                self.fb.drop();
                                for (idx, reg) in [(0u32, rt), (16u32, rt2)] {
                                    self.fb.local_get(self.l_cpu);
                                    self.fb.local_get(l_host);
                                    self.fb.i64_load(0, idx);
                                    self.fb.i64_store(3, off_v(reg));
                                    self.fb.local_get(self.l_cpu);
                                    self.fb.local_get(l_host);
                                    self.fb.i64_load(0, idx + 8);
                                    self.fb.i64_store(3, off_v(reg) + 8);
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                } else {
                    match scale {
                        2 => {
                            self.emit_read_v_scalar_u64(rt);
                            self.fb.i64_store32(0, 0);
                            self.fb.local_get(l_host);
                            self.emit_read_v_scalar_u64(rt2);
                            self.fb.i64_store32(0, 4);
                        }
                        3 => {
                            self.emit_read_v_scalar_u64(rt);
                            self.fb.i64_store(0, 0);
                            self.fb.local_get(l_host);
                            self.emit_read_v_scalar_u64(rt2);
                            self.fb.i64_store(0, 8);
                        }
                        4 => {
                            if self.opts.enable_simd {
                                self.emit_read_v128(rt);
                                self.fb.v128_store(0, 0);
                                self.fb.local_get(l_host);
                                self.emit_read_v128(rt2);
                                self.fb.v128_store(0, 16);
                            } else {
                                self.fb.drop();
                                for (idx, reg) in [(0u32, rt), (16u32, rt2)] {
                                    self.fb.local_get(l_host);
                                    self.fb.local_get(self.l_cpu);
                                    self.fb.i64_load(3, off_v(reg));
                                    self.fb.i64_store(0, idx);
                                    self.fb.local_get(l_host);
                                    self.fb.local_get(self.l_cpu);
                                    self.fb.i64_load(3, off_v(reg) + 8);
                                    self.fb.i64_store(0, idx + 8);
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                }
                if wb {
                    self.fb.local_get(self.l_t64_a);
                    self.fb.i64_const(offset as i64);
                    self.fb.i64_add();
                    self.emit_write_gpr_sp(rn);
                    if mode == 3
                        && Self::has_same_base_mem_ahead(blk, idx, rn, 0, !is_load, self.opts.pauth_enabled)
                    {
                        self.block_mem_anchor = Some(BlockMemAnchor {
                            rn,
                            rn_local: self.gpr_locals[rn as usize],
                            base_off: 0,
                            is_write: !is_load,
                        });
                    }
                }
                return true;
            }
            // Materialize lazy flags BEFORE the fast/slow branch so `emit_interp_fallback_inline`
            // (which calls `emit_load_promoted_state()`) never leaves fast path with stale `l_nzcv`!
            self.emit_materialize_lazy_flags();
            if is_load {
                self.emit_fast_tlb_lookup(slot, false, total_bytes);
                self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
                match scale {
                    2 => {
                        self.fb.local_get(l_host);
                        self.fb.i64_load32_u(0, 0);
                        self.emit_write_v_scalar_u64(rt);
                        self.fb.local_get(l_host);
                        self.fb.i64_load32_u(0, 4);
                        self.emit_write_v_scalar_u64(rt2);
                    }
                    3 => {
                        self.fb.local_get(l_host);
                        self.fb.i64_load(0, 0);
                        self.emit_write_v_scalar_u64(rt);
                        self.fb.local_get(l_host);
                        self.fb.i64_load(0, 8);
                        self.emit_write_v_scalar_u64(rt2);
                    }
                    4 => {
                        if self.opts.enable_simd {
                            self.fb.local_get(l_host);
                            self.fb.v128_load(0, 0);
                            self.emit_write_v128(rt);
                            self.fb.local_get(l_host);
                            self.fb.v128_load(0, 16);
                            self.emit_write_v128(rt2);
                        } else {
                            for (idx, reg) in [(0u32, rt), (16u32, rt2)] {
                                self.fb.local_get(self.l_cpu);
                                self.fb.local_get(l_host);
                                self.fb.i64_load(0, idx);
                                self.fb.i64_store(3, off_v(reg));
                                self.fb.local_get(self.l_cpu);
                                self.fb.local_get(l_host);
                                self.fb.i64_load(0, idx + 8);
                                self.fb.i64_store(3, off_v(reg) + 8);
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                if wb {
                    self.fb.local_get(self.l_t64_a);
                    self.fb.i64_const(offset as i64);
                    self.fb.i64_add();
                    self.emit_write_gpr_sp(rn);
                }
                self.fb.else_();
                self.emit_interp_fallback_inline(pc);
                self.pop_end();
            } else {
                // SIMD STP
                self.emit_fast_tlb_lookup(slot, true, total_bytes);
                self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
                match scale {
                    2 => {
                        self.fb.local_get(l_host);
                        self.emit_read_v_scalar_u64(rt);
                        self.fb.i64_store32(0, 0);
                        self.fb.local_get(l_host);
                        self.emit_read_v_scalar_u64(rt2);
                        self.fb.i64_store32(0, 4);
                    }
                    3 => {
                        self.fb.local_get(l_host);
                        self.emit_read_v_scalar_u64(rt);
                        self.fb.i64_store(0, 0);
                        self.fb.local_get(l_host);
                        self.emit_read_v_scalar_u64(rt2);
                        self.fb.i64_store(0, 8);
                    }
                    4 => {
                        if self.opts.enable_simd {
                            self.fb.local_get(l_host);
                            self.emit_read_v128(rt);
                            self.fb.v128_store(0, 0);
                            self.fb.local_get(l_host);
                            self.emit_read_v128(rt2);
                            self.fb.v128_store(0, 16);
                        } else {
                            for (idx, reg) in [(0u32, rt), (16u32, rt2)] {
                                self.fb.local_get(l_host);
                                self.fb.local_get(self.l_cpu);
                                self.fb.i64_load(3, off_v(reg));
                                self.fb.i64_store(0, idx);
                                self.fb.local_get(l_host);
                                self.fb.local_get(self.l_cpu);
                                self.fb.i64_load(3, off_v(reg) + 8);
                                self.fb.i64_store(0, idx + 8);
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                if wb {
                    self.fb.local_get(self.l_t64_a);
                    self.fb.i64_const(offset as i64);
                    self.fb.i64_add();
                    self.emit_write_gpr_sp(rn);
                }
                self.fb.else_();
                self.emit_interp_fallback_inline(pc);
                self.pop_end();
            }
            return true;
        }

        // Integer LDP / STP / LDPSW / LDNP / STNP
        if is_load {
            if direct_side_exit {
                self.emit_fast_tlb_addr_side_exit(slot, false, total_bytes, true, pc);
                self.fb.local_tee(l_host);
                if scale == 2 {
                    if opc == 1 { self.fb.i64_load32_s(0, 0); } else { self.fb.i64_load32_u(0, 0); }
                } else {
                    self.fb.i64_load(0, 0);
                }
                if !wb && rt != rt2 {
                    self.emit_write_gpr(rt);
                    self.fb.local_get(l_host);
                    if scale == 2 {
                        if opc == 1 { self.fb.i64_load32_s(0, 4); } else { self.fb.i64_load32_u(0, 4); }
                    } else {
                        self.fb.i64_load(0, 8);
                    }
                    self.emit_write_gpr(rt2);
                } else {
                    self.fb.local_set(self.l_t64_b);
                    self.fb.local_get(l_host);
                    if scale == 2 {
                        if opc == 1 { self.fb.i64_load32_s(0, 4); } else { self.fb.i64_load32_u(0, 4); }
                    } else {
                        self.fb.i64_load(0, 8);
                    }
                    self.fb.local_set(self.l_t64_c);
                    if wb {
                        self.fb.local_get(self.l_t64_a);
                        self.fb.i64_const(offset as i64);
                        self.fb.i64_add();
                        self.emit_write_gpr_sp(rn);
                    }
                    self.fb.local_get(self.l_t64_b);
                    self.emit_write_gpr(rt);
                    self.fb.local_get(self.l_t64_c);
                    self.emit_write_gpr(rt2);
                    if mode == 3
                        && rn != rt
                        && rn != rt2
                        && Self::has_same_base_mem_ahead(blk, idx, rn, 0, false, self.opts.pauth_enabled)
                    {
                        self.block_mem_anchor = Some(BlockMemAnchor {
                            rn,
                            rn_local: self.gpr_locals[rn as usize],
                            base_off: 0,
                            is_write: false,
                        });
                    }
                }
                return true;
            }
            self.emit_fast_tlb_lookup(slot, false, total_bytes);
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
            self.fb.local_get(l_host);
            if scale == 2 {
                if opc == 1 { self.fb.i64_load32_s(0, 0); } else { self.fb.i64_load32_u(0, 0); }
            } else {
                self.fb.i64_load(0, 0);
            }
            self.fb.local_set(self.l_t64_b);

            self.fb.local_get(l_host);
            if scale == 2 {
                if opc == 1 { self.fb.i64_load32_s(0, 4); } else { self.fb.i64_load32_u(0, 4); }
            } else {
                self.fb.i64_load(0, 8);
            }
            self.fb.local_set(self.l_t64_c);
            self.fb.else_();
            if self.opts.side_exit_slow_mem {
                self.emit_br_slow_mem_exit(pc);
            } else {
                // Slow path (TLB miss, MMIO, or pair straddling a page boundary):
                // Load both halves directly via jit_slow_load; writeback only after both succeed!
                self.emit_slow_load_scalar_u_direct(dbytes, pc);
                if scale == 2 && opc == 1 {
                    self.fb.i64_extend32_s();
                }
                self.fb.local_set(self.l_t64_b);
                self.fb.local_get(l_va);
                self.fb.i64_const(dbytes as i64);
                self.fb.i64_add();
                self.fb.local_set(l_va);
                self.emit_slow_load_scalar_u_direct(dbytes, pc);
                if scale == 2 && opc == 1 {
                    self.fb.i64_extend32_s();
                }
                self.fb.local_set(self.l_t64_c);
            }
            self.pop_end();
            // Emit register writes AFTER the join so `detach_lazy_if_uses` runs unconditionally on both paths!
            // Exact arm64-core order: wb first, then rt, then rt2.
            if wb {
                self.fb.local_get(self.l_t64_a);
                self.fb.i64_const(offset as i64);
                self.fb.i64_add();
                self.emit_write_gpr_sp(rn);
            }
            self.fb.local_get(self.l_t64_b);
            self.emit_write_gpr(rt);
            self.fb.local_get(self.l_t64_c);
            self.emit_write_gpr(rt2);
        } else {
            // Integer STP / STNP
            if direct_side_exit {
                self.emit_fast_tlb_addr_side_exit(slot, true, total_bytes, true, pc);
                self.fb.local_tee(l_host);
                self.emit_read_gpr(rt);
                if scale == 2 { self.fb.i64_store32(0, 0); } else { self.fb.i64_store(0, 0); }
                self.fb.local_get(l_host);
                self.emit_read_gpr(rt2);
                if scale == 2 { self.fb.i64_store32(0, 4); } else { self.fb.i64_store(0, 8); }
                if wb {
                    self.fb.local_get(self.l_t64_a);
                    self.fb.i64_const(offset as i64);
                    self.fb.i64_add();
                    self.emit_write_gpr_sp(rn);
                    if mode == 3
                        && Self::has_same_base_mem_ahead(blk, idx, rn, 0, true, self.opts.pauth_enabled)
                    {
                        self.block_mem_anchor = Some(BlockMemAnchor {
                            rn,
                            rn_local: self.gpr_locals[rn as usize],
                            base_off: 0,
                            is_write: true,
                        });
                    }
                }
                return true;
            }
            self.emit_read_gpr(rt);
            self.fb.local_set(self.l_t64_b);
            self.emit_read_gpr(rt2);
            self.fb.local_set(self.l_t64_c);

            self.emit_fast_tlb_lookup(slot, true, total_bytes);
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
            self.fb.local_get(l_host);
            self.fb.local_get(self.l_t64_b);
            if scale == 2 { self.fb.i64_store32(0, 0); } else { self.fb.i64_store(0, 0); }
            self.fb.local_get(l_host);
            self.fb.local_get(self.l_t64_c);
            if scale == 2 { self.fb.i64_store32(0, 4); } else { self.fb.i64_store(0, 8); }
            self.fb.else_();
            if self.opts.side_exit_slow_mem {
                self.emit_br_slow_mem_exit(pc);
            } else {
                self.emit_slow_store_scalar_direct(dbytes, self.l_t64_b, pc);
                self.fb.local_get(l_va);
                self.fb.i64_const(dbytes as i64);
                self.fb.i64_add();
                self.fb.local_set(l_va);
                self.emit_slow_store_scalar_direct(dbytes, self.l_t64_c, pc);
            }
            self.pop_end();
            if wb {
                self.fb.local_get(self.l_t64_a);
                self.fb.i64_const(offset as i64);
                self.fb.i64_add();
                self.emit_write_gpr_sp(rn);
            }
        }
        true
    }

    fn compile_ldst_reg(&mut self, blk: &BasicBlock, idx: usize, insn: u32, pc: u64) -> bool {
        let size = (insn >> 30) & 3;
        let is_simd = ((insn >> 26) & 1) != 0;
        let is_uimm = ((insn >> 24) & 1) != 0;
        let opc = (insn >> 22) & 3;
        let rn = (insn >> 5) & 0x1F;
        let rt = insn & 0x1F;
        // Immediate PRFM is a pure no-op and does not allocate `l_va` in `cfg.rs`.
        if !is_simd && is_uimm && size == 3 && opc == 2 {
            return true;
        }
        let slot = Self::base_slot_for_reg(rn);
        let l_va = self.l_va.unwrap();

        // LDRAA / LDRAB (ARMv8.3-PAuth authenticated 64-bit load, direct pass-through when PAuth disabled)
        if (insn & 0xFF20_0400) == 0xF820_0400 {
            if self.opts.pauth_enabled {
                return false;
            }
            let sbit = ((insn >> 22) & 1) as u64;
            let imm9 = ((insn >> 12) & 0x1FF) as u64;
            let wb = ((insn >> 11) & 1) != 0;
            let off = sign_extend((sbit << 9) | imm9, 10).wrapping_shl(3);
            if !wb && self.opts.side_exit_slow_mem {
                let off_i64 = off as i64;
                let mem_off = if let Some(delta) = self.try_emit_anchored_addr(rn, off_i64, false, 8, pc) {
                    delta
                } else {
                    self.emit_read_gpr_sp(rn);
                    if off_i64 != 0 {
                        self.fb.i64_const(off_i64);
                        self.fb.i64_add();
                    }
                    self.fb.local_set(l_va);
                    self.emit_fast_tlb_addr_side_exit(slot, false, 8, true, pc);
                    if Self::has_same_base_mem_ahead(blk, idx, rn, off_i64, false, false) {
                        self.fb.local_tee(self.l_host_addr.unwrap());
                        self.block_mem_anchor = Some(BlockMemAnchor {
                            rn,
                            rn_local: self.gpr_locals[rn as usize],
                            base_off: off_i64,
                            is_write: false,
                        });
                    }
                    0u32
                };
                self.fb.i64_load(0, mem_off);
                self.emit_write_gpr(rt);
                return true;
            }
            self.emit_read_gpr_sp(rn);
            if off != 0 {
                self.fb.i64_const(off as i64);
                self.fb.i64_add();
            }
            self.fb.local_set(l_va);
            self.emit_load_scalar_u(slot, 8, pc);
            if wb {
                self.fb.local_get(l_va);
                self.emit_write_gpr_sp(rn);
            }
            self.emit_write_gpr(rt);
            return true;
        }

        // LDAPR (ARMv8.3-RCPC)
        if !is_simd && !is_uimm && (insn & 0x3FFF_FC00) == 0x38BF_C000 {
            let bytes = 1u32 << size;
            if self.opts.smp {
                if self.opts.shared_memory_max_pages.is_none() {
                    return false;
                }
                let l_host = self.l_host_addr.unwrap();
                self.emit_read_gpr_sp(rn);
                self.fb.local_set(l_va);
                let side_exit = self.opts.side_exit_slow_mem;
                if side_exit {
                    self.emit_fast_tlb_aligned_side_exit(slot, false, bytes, pc);
                } else {
                    self.emit_materialize_lazy_flags();
                    self.emit_fast_tlb_lookup(slot, false, bytes);
                    self.emit_host_aligned_and(l_host, bytes);
                    self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
                }
                self.fb.local_get(l_host);
                match bytes {
                    1 => {
                        self.fb.i32_atomic_load8_u(0);
                        self.fb.i64_extend_i32_u();
                    }
                    2 => {
                        self.fb.i32_atomic_load16_u(0);
                        self.fb.i64_extend_i32_u();
                    }
                    4 => {
                        self.fb.i32_atomic_load(0);
                        self.fb.i64_extend_i32_u();
                    }
                    _ => self.fb.i64_atomic_load(0),
                }
                self.emit_write_gpr(rt);
                if !side_exit {
                    self.fb.else_();
                    self.emit_interp_fallback_inline(pc);
                    self.pop_end();
                }
                return true;
            }
            self.emit_read_gpr_sp(rn);
            self.fb.local_set(l_va);
            self.emit_load_scalar_u(slot, bytes, pc);
            self.emit_write_gpr(rt);
            return true;
        }

        // LSE Atomics (`SWP`, `LDADD`, `LDCLR`, `LDEOR`, `LDSET`, `LDSMAX`, `LDSMIN`, `LDUMAX`, `LDUMIN`)
        if !is_simd && !is_uimm && ((insn >> 21) & 1) != 0 && ((insn >> 10) & 3) == 0 {
            return self.compile_lse_atomic(insn, pc);
        }

        if is_simd && self.opts.fp_trapped {
            return false;
        }

        let scale = if is_simd && (opc & 2) != 0 {
            if size != 0 {
                return false;
            }
            4u32 // 128-bit Q
        } else {
            size
        };

        // PRFM -> NOP
        if !is_simd && size == 3 && opc == 2 && (is_uimm || ((insn >> 21) & 1) != 0 || ((insn >> 10) & 3) == 0) {
            return true;
        }

        // Reject unprivileged LDTR/STTR (fallback to jit_interp_one for exact EL0 perm check!)
        if !is_uimm && ((insn >> 21) & 1) == 0 && ((insn >> 10) & 3) == 2 {
            return false;
        }
        // Reject invalid reg-offset sub-encoding
        if !is_uimm && ((insn >> 21) & 1) != 0 && ((insn >> 10) & 3) != 2 {
            return false;
        }
        if !is_simd && opc != 0 && !matches!((size, opc), (_, 1) | (0, 2) | (0, 3) | (1, 2) | (1, 3) | (2, 2)) {
            return false;
        }

        // Fast intra-block same-base memarg folding for non-writeback immediate LDR/STR/LDUR/STUR!
        let direct_side_exit = self.opts.side_exit_slow_mem;
        let const_no_wb_off: Option<i64> = if is_uimm {
            Some((((insn >> 10) & 0xFFF) as i64) << scale)
        } else if ((insn >> 21) & 1) == 0 && ((insn >> 10) & 3) == 0 {
            Some(sign_extend(((insn >> 12) & 0x1FF) as u64, 9) as i64)
        } else {
            None
        };
        if direct_side_exit {
            if let Some(off_i64) = const_no_wb_off {
                let is_write = if is_simd { (opc & 1) == 0 } else { opc == 0 };
                let bytes = 1u32 << scale;
                let mem_off = if let Some(delta) = self.try_emit_anchored_addr(rn, off_i64, is_write, bytes, pc) {
                    delta
                } else {
                    self.emit_read_gpr_sp(rn);
                    if off_i64 != 0 {
                        self.fb.i64_const(off_i64);
                        self.fb.i64_add();
                    }
                    self.fb.local_set(l_va);
                    self.emit_fast_tlb_addr_side_exit(slot, is_write, bytes, true, pc);
                    if Self::has_same_base_mem_ahead(blk, idx, rn, off_i64, is_write, self.opts.pauth_enabled) {
                        self.fb.local_tee(self.l_host_addr.unwrap());
                        self.block_mem_anchor = Some(BlockMemAnchor {
                            rn,
                            rn_local: self.gpr_locals[rn as usize],
                            base_off: off_i64,
                            is_write,
                        });
                    }
                    0u32
                };

                if is_simd {
                    if !is_write {
                        if scale == 4 {
                            if self.opts.enable_simd {
                                self.fb.v128_load(0, mem_off);
                                self.emit_write_v128(rt);
                            } else {
                                let l_host = self.l_host_addr.unwrap();
                                self.fb.local_set(l_host);
                                self.fb.local_get(self.l_cpu);
                                self.fb.local_get(l_host);
                                self.fb.i64_load(0, mem_off);
                                self.fb.i64_store(3, off_v(rt));
                                self.fb.local_get(self.l_cpu);
                                self.fb.local_get(l_host);
                                self.fb.i64_load(0, mem_off + 8);
                                self.fb.i64_store(3, off_v(rt) + 8);
                            }
                        } else {
                            match bytes {
                                1 => self.fb.i64_load8_u(mem_off),
                                2 => self.fb.i64_load16_u(0, mem_off),
                                4 => self.fb.i64_load32_u(0, mem_off),
                                _ => self.fb.i64_load(0, mem_off),
                            }
                            self.emit_write_v_scalar_u64(rt);
                        }
                    } else if scale == 4 {
                        if self.opts.enable_simd {
                            self.emit_read_v128(rt);
                            self.fb.v128_store(0, mem_off);
                        } else {
                            let l_host = self.l_host_addr.unwrap();
                            self.fb.local_set(l_host);
                            self.fb.local_get(l_host);
                            self.fb.local_get(self.l_cpu);
                            self.fb.i64_load(3, off_v(rt));
                            self.fb.i64_store(0, mem_off);
                            self.fb.local_get(l_host);
                            self.fb.local_get(self.l_cpu);
                            self.fb.i64_load(3, off_v(rt) + 8);
                            self.fb.i64_store(0, mem_off + 8);
                        }
                    } else {
                        self.emit_read_v_scalar_u64(rt);
                        match bytes {
                            1 => self.fb.i64_store8(mem_off),
                            2 => self.fb.i64_store16(0, mem_off),
                            4 => self.fb.i64_store32(0, mem_off),
                            _ => self.fb.i64_store(0, mem_off),
                        }
                    }
                    return true;
                }

                if is_write {
                    self.emit_read_gpr(rt);
                    match bytes {
                        1 => self.fb.i64_store8(mem_off),
                        2 => self.fb.i64_store16(0, mem_off),
                        4 => self.fb.i64_store32(0, mem_off),
                        _ => self.fb.i64_store(0, mem_off),
                    }
                } else {
                    match bytes {
                        1 => self.fb.i64_load8_u(mem_off),
                        2 => self.fb.i64_load16_u(0, mem_off),
                        4 => self.fb.i64_load32_u(0, mem_off),
                        _ => self.fb.i64_load(0, mem_off),
                    }
                    self.apply_load_sign_ext(size, opc);
                    self.emit_write_gpr(rt);
                }
                return true;
            }
        }

        // Compute effective address -> `l_va`, optional writeback address -> `l_t64_a`.
        let mut has_wb = false;
        self.emit_read_gpr_sp(rn);
        if is_uimm {
            let imm12 = ((insn >> 10) & 0xFFF) as u64;
            let off = imm12 << scale;
            if off != 0 {
                self.fb.i64_const(off as i64);
                self.fb.i64_add();
            }
            self.fb.local_set(l_va);
        } else if ((insn >> 21) & 1) != 0 {
            // Register offset
            let rm = (insn >> 16) & 0x1F;
            let option = (insn >> 13) & 7;
            let s_bit = (insn >> 12) & 1;
            let shift = if s_bit != 0 { scale } else { 0 };
            self.emit_extend_reg(rm, option, shift, true);
            self.fb.i64_add();
            self.fb.local_set(l_va);
        } else {
            let imm9 = ((insn >> 12) & 0x1FF) as u64;
            let off = sign_extend(imm9, 9);
            match (insn >> 10) & 3 {
                0b00 => {
                    // LDUR / STUR
                    if off != 0 {
                        self.fb.i64_const(off as i64);
                        self.fb.i64_add();
                    }
                    self.fb.local_set(l_va);
                }
                0b01 => {
                    // Post-indexed: addr = base, wb = base + off
                    has_wb = true;
                    self.fb.local_tee(l_va);
                    self.fb.i64_const(off as i64);
                    self.fb.i64_add();
                    self.fb.local_set(self.l_t64_a);
                }
                0b11 => {
                    // Pre-indexed: addr = base + off, wb = addr
                    has_wb = true;
                    if off != 0 {
                        self.fb.i64_const(off as i64);
                        self.fb.i64_add();
                    }
                    self.fb.local_tee(l_va);
                    self.fb.local_set(self.l_t64_a);
                }
                _ => return false,
            }
        }

        if is_simd {
            let is_load = (opc & 1) != 0;
            if is_load {
                if scale == 4 {
                    self.emit_load_v128(slot, rt, pc);
                } else {
                    self.emit_load_scalar_u(slot, 1u32 << scale, pc);
                    self.emit_write_v_scalar_u64(rt);
                }
                if has_wb {
                    self.fb.local_get(self.l_t64_a);
                    self.emit_write_gpr_sp(rn);
                }
            } else {
                if scale == 4 {
                    self.emit_store_v128(slot, rt, pc);
                } else if self.opts.side_exit_slow_mem {
                    let bytes = 1u32 << scale;
                    self.emit_fast_tlb_addr_side_exit(slot, true, bytes, true, pc);
                    self.emit_read_v_scalar_u64(rt);
                    match bytes {
                        1 => self.fb.i64_store8(0),
                        2 => self.fb.i64_store16(0, 0),
                        4 => self.fb.i64_store32(0, 0),
                        _ => self.fb.i64_store(0, 0),
                    }
                } else {
                    self.emit_read_v_scalar_u64(rt);
                    self.fb.local_set(self.l_t64_b);
                    self.emit_store_scalar(slot, 1u32 << scale, self.l_t64_b, pc);
                }
                if has_wb {
                    self.fb.local_get(self.l_t64_a);
                    self.emit_write_gpr_sp(rn);
                }
            }
            return true;
        }

        let bytes = 1u32 << size;
        if opc == 0 {
            // Store (read old rt before writeback!)
            if self.opts.side_exit_slow_mem {
                self.emit_fast_tlb_addr_side_exit(slot, true, bytes, true, pc);
                self.emit_read_gpr(rt);
                match bytes {
                    1 => self.fb.i64_store8(0),
                    2 => self.fb.i64_store16(0, 0),
                    4 => self.fb.i64_store32(0, 0),
                    _ => self.fb.i64_store(0, 0),
                }
            } else {
                self.emit_read_gpr(rt);
                self.fb.local_set(self.l_t64_b);
                self.emit_store_scalar(slot, bytes, self.l_t64_b, pc);
            }
            if has_wb {
                self.fb.local_get(self.l_t64_a);
                self.emit_write_gpr_sp(rn);
            }
        } else {
            // Load
            self.emit_load_scalar_u(slot, bytes, pc);
            self.apply_load_sign_ext(size, opc);
            if has_wb {
                self.fb.local_set(self.l_t64_b);
                self.fb.local_get(self.l_t64_a);
                self.emit_write_gpr_sp(rn);
                self.fb.local_get(self.l_t64_b);
            }
            self.emit_write_gpr(rt);
        }
        true
    }

    fn compile_lse_atomic(&mut self, insn: u32, pc: u64) -> bool {
        let size = (insn >> 30) & 3;
        let rs = (insn >> 16) & 0x1F;
        let o3 = (insn >> 15) & 1;
        let opc = (insn >> 12) & 7;
        let rn = (insn >> 5) & 0x1F;
        let rt = insn & 0x1F;
        if !(o3 == 0 || (o3 == 1 && opc == 0)) {
            return false;
        }
        let bytes = 1u32 << size;
        let bits = 8u32 << size;
        let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        let slot = Self::base_slot_for_reg(rn);
        let l_host = self.l_host_addr.unwrap();

        if self.opts.smp {
            if self.opts.shared_memory_max_pages.is_none() {
                return false;
            }
            // In SMP mode inline SWP and LDADD/LDCLR/LDEOR/LDSET via native Wasm atomic RMW;
            // keep signed/unsigned min/max (`opc = 4..=7`) on the exact interpreter slow path.
            if o3 == 0 && opc > 3 {
                return false;
            }
            self.emit_read_gpr_sp(rn);
            self.fb.local_set(self.l_va.unwrap());
            let side_exit = self.opts.side_exit_slow_mem;
            if side_exit {
                self.emit_fast_tlb_aligned_side_exit(slot, true, bytes, pc);
            } else {
                self.emit_materialize_lazy_flags();
                self.emit_fast_tlb_lookup_inner(slot, true, bytes, false);
                self.emit_host_aligned_and(l_host, bytes);
                self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
            }
            self.emit_clear_excl_if_granule_matches(l_host, 0, bytes);
            self.fb.local_get(l_host);
            self.emit_read_gpr(rs);
            if o3 == 0 && opc == 1 {
                // LDCLR: old & !rs
                self.fb.i64_const(-1);
                self.fb.i64_xor();
            }
            if bytes <= 4 {
                self.fb.i32_wrap_i64();
            }
            match (o3, opc, bytes) {
                (1, 0, 1) => { self.fb.i32_atomic_rmw8_xchg_u(0); self.fb.i64_extend_i32_u(); }
                (1, 0, 2) => { self.fb.i32_atomic_rmw16_xchg_u(0); self.fb.i64_extend_i32_u(); }
                (1, 0, 4) => { self.fb.i32_atomic_rmw_xchg(0); self.fb.i64_extend_i32_u(); }
                (1, 0, _) => self.fb.i64_atomic_rmw_xchg(0),
                (0, 0, 1) => { self.fb.i32_atomic_rmw8_add_u(0); self.fb.i64_extend_i32_u(); }
                (0, 0, 2) => { self.fb.i32_atomic_rmw16_add_u(0); self.fb.i64_extend_i32_u(); }
                (0, 0, 4) => { self.fb.i32_atomic_rmw_add(0); self.fb.i64_extend_i32_u(); }
                (0, 0, _) => self.fb.i64_atomic_rmw_add(0),
                (0, 1, 1) => { self.fb.i32_atomic_rmw8_and_u(0); self.fb.i64_extend_i32_u(); }
                (0, 1, 2) => { self.fb.i32_atomic_rmw16_and_u(0); self.fb.i64_extend_i32_u(); }
                (0, 1, 4) => { self.fb.i32_atomic_rmw_and(0); self.fb.i64_extend_i32_u(); }
                (0, 1, _) => self.fb.i64_atomic_rmw_and(0),
                (0, 2, 1) => { self.fb.i32_atomic_rmw8_xor_u(0); self.fb.i64_extend_i32_u(); }
                (0, 2, 2) => { self.fb.i32_atomic_rmw16_xor_u(0); self.fb.i64_extend_i32_u(); }
                (0, 2, 4) => { self.fb.i32_atomic_rmw_xor(0); self.fb.i64_extend_i32_u(); }
                (0, 2, _) => self.fb.i64_atomic_rmw_xor(0),
                (0, 3, 1) => { self.fb.i32_atomic_rmw8_or_u(0); self.fb.i64_extend_i32_u(); }
                (0, 3, 2) => { self.fb.i32_atomic_rmw16_or_u(0); self.fb.i64_extend_i32_u(); }
                (0, 3, 4) => { self.fb.i32_atomic_rmw_or(0); self.fb.i64_extend_i32_u(); }
                (0, 3, _) => self.fb.i64_atomic_rmw_or(0),
                _ => unreachable!(),
            }
            self.emit_write_gpr(rt);
            self.emit_smp_wake_wfe_waiters();
            if !side_exit {
                self.fb.else_();
                self.emit_interp_fallback_inline(pc);
                self.pop_end();
            }
            return true;
        }

        self.emit_read_gpr_sp(rn);
        self.fb.local_set(self.l_va.unwrap());

        let side_exit = self.opts.side_exit_slow_mem;
        if side_exit {
            self.emit_fast_tlb_addr_side_exit(slot, true, bytes, true, pc);
            self.fb.local_set(l_host);
        } else {
            self.emit_materialize_lazy_flags();
            self.emit_fast_tlb_lookup(slot, true, bytes);
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
        }

        // old -> l_t64_a
        self.fb.local_get(l_host);
        match bytes {
            1 => self.fb.i64_load8_u(0),
            2 => self.fb.i64_load16_u(0, 0),
            4 => self.fb.i64_load32_u(0, 0),
            _ => self.fb.i64_load(0, 0),
        }
        self.fb.local_set(self.l_t64_a);

        // operand & mask -> l_t64_b
        self.emit_read_gpr(rs);
        if bits < 64 {
            self.fb.i64_const(mask as i64);
            self.fb.i64_and();
        }
        self.fb.local_set(self.l_t64_b);

        // Compute new_val and store to [l_host]
        self.fb.local_get(l_host);
        if o3 == 1 && opc == 0 {
            // SWP
            self.fb.local_get(self.l_t64_b);
        } else {
            match opc {
                0 => {
                    // LDADD
                    self.fb.local_get(self.l_t64_a);
                    self.fb.local_get(self.l_t64_b);
                    self.fb.i64_add();
                }
                1 => {
                    // LDCLR: a & !b
                    self.fb.local_get(self.l_t64_a);
                    self.fb.local_get(self.l_t64_b);
                    self.fb.i64_const(-1);
                    self.fb.i64_xor();
                    self.fb.i64_and();
                }
                2 => {
                    // LDEOR
                    self.fb.local_get(self.l_t64_a);
                    self.fb.local_get(self.l_t64_b);
                    self.fb.i64_xor();
                }
                3 => {
                    // LDSET
                    self.fb.local_get(self.l_t64_a);
                    self.fb.local_get(self.l_t64_b);
                    self.fb.i64_or();
                }
                4 | 5 => {
                    // LDSMAX (4) / LDSMIN (5)
                    self.fb.local_get(self.l_t64_a);
                    match bytes {
                        1 => self.fb.i64_extend8_s(),
                        2 => self.fb.i64_extend16_s(),
                        4 => self.fb.i64_extend32_s(),
                        _ => {}
                    }
                    self.fb.local_tee(self.l_t64_c);
                    self.fb.local_get(self.l_t64_b);
                    match bytes {
                        1 => self.fb.i64_extend8_s(),
                        2 => self.fb.i64_extend16_s(),
                        4 => self.fb.i64_extend32_s(),
                        _ => {}
                    }
                    self.fb.local_tee(self.l_t64_d);
                    self.fb.local_get(self.l_t64_c);
                    self.fb.local_get(self.l_t64_d);
                    if opc == 4 { self.fb.i64_gt_s(); } else { self.fb.i64_lt_s(); }
                    self.fb.select();
                }
                _ => {
                    // LDUMAX (6) / LDUMIN (7)
                    self.fb.local_get(self.l_t64_a);
                    self.fb.local_get(self.l_t64_b);
                    self.fb.local_get(self.l_t64_a);
                    self.fb.local_get(self.l_t64_b);
                    if opc == 6 { self.fb.i64_gt_u(); } else { self.fb.i64_lt_u(); }
                    self.fb.select();
                }
            }
        }
        match bytes {
            1 => self.fb.i64_store8(0),
            2 => self.fb.i64_store16(0, 0),
            4 => self.fb.i64_store32(0, 0),
            _ => self.fb.i64_store(0, 0),
        }
        self.fb.local_get(self.l_t64_a);
        self.emit_write_gpr(rt);

        if !side_exit {
            self.fb.else_();
            self.emit_interp_fallback_inline(pc);
            self.pop_end();
        }
        true
    }

    /// AdvSIMD `LD1`/`ST1` multiple structures (`selem == 1`, 1..4 regs, Q=0/1, with/without post-index)
    /// and `LD1R` single-structure replicate (`selem == 1`, 8B/16B/4H/8H/2S/4S/1D/2D, with/without post-index).
    fn compile_simd_ldst_struct(&mut self, insn: u32, pc: u64) -> bool {
        if self.opts.fp_trapped {
            return false;
        }
        let q = ((insn >> 30) & 1) != 0;
        let is_single = ((insn >> 24) & 1) != 0;
        let is_post = ((insn >> 23) & 1) != 0;
        let is_load = ((insn >> 22) & 1) != 0;
        let rm = (insn >> 16) & 0x1F;
        let rn = (insn >> 5) & 0x1F;
        let rt = insn & 0x1F;

        if is_single {
            // LD1R (replicate single structure, selem == 1): is_load=1, r_bit=0, opcode=0b110, s_bit=0.
            if !is_load || !self.opts.enable_simd {
                return false;
            }
            let r_bit = (insn >> 21) & 1;
            let opcode = (insn >> 13) & 7;
            let s_bit = (insn >> 12) & 1;
            let size = (insn >> 10) & 3;
            if r_bit != 0 || opcode != 0b110 || s_bit != 0 {
                return false;
            }
            let esize = 1u32 << size;
            let slot = Self::base_slot_for_reg(rn);
            let l_va = self.l_va.unwrap();
            let l_host = self.l_host_addr.unwrap();

            self.emit_read_gpr_sp(rn);
            self.fb.local_tee(self.l_t64_a);
            self.fb.local_set(l_va);

            let side_exit = self.opts.side_exit_slow_mem;
            if side_exit {
                self.emit_fast_tlb_addr_side_exit(slot, false, esize, true, pc);
            } else {
                self.emit_materialize_lazy_flags();
                self.emit_fast_tlb_lookup(slot, false, esize);
                self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
                self.fb.local_get(l_host);
            }
            match size {
                0 => {
                    self.fb.i32_load8_u(0);
                    self.fb.i8x16_splat();
                }
                1 => {
                    self.fb.i32_load16_u(0, 0);
                    self.fb.i16x8_splat();
                }
                2 => {
                    self.fb.i32_load(0, 0);
                    self.fb.i32x4_splat();
                }
                _ => {
                    self.fb.i64_load(0, 0);
                    self.fb.i64x2_splat();
                }
            }
            self.emit_mask_q(q);
            self.emit_write_v128(rt);
            if is_post {
                self.fb.local_get(self.l_t64_a);
                if rm == 31 {
                    self.fb.i64_const(esize as i64);
                } else {
                    self.emit_read_gpr(rm);
                }
                self.fb.i64_add();
                self.emit_write_gpr_sp(rn);
            }
            if !side_exit {
                self.fb.else_();
                self.emit_interp_fallback_inline(pc);
                self.pop_end();
            }
            return true;
        }
        if ((insn >> 21) & 1) != 0 {
            return false;
        }
        let opcode = (insn >> 12) & 0xF;
        let nregs: u32 = match opcode {
            0b0111 => 1,
            0b1010 => 2,
            0b0110 => 3,
            0b0010 => 4,
            _ => return false, // LD2/LD3/LD4 interleaved -> jit_interp_one
        };
        let datasize = if q { 16u32 } else { 8u32 };
        let total_bytes = nregs * datasize;
        let slot = Self::base_slot_for_reg(rn);
        let l_va = self.l_va.unwrap();
        let l_host = self.l_host_addr.unwrap();

        self.emit_read_gpr_sp(rn);
        self.fb.local_tee(self.l_t64_a);
        self.fb.local_set(l_va);

        let side_exit = self.opts.side_exit_slow_mem;
        if side_exit {
            self.emit_fast_tlb_addr_side_exit(slot, !is_load, total_bytes, true, pc);
            self.fb.local_set(l_host);
        } else {
            self.emit_materialize_lazy_flags();
            self.emit_fast_tlb_lookup(slot, !is_load, total_bytes);
            self.push_if_hinted(BlockType::Void, BRANCH_HINT_LIKELY);
        }
        for r in 0..nregs {
            let vreg = (rt + r) & 31;
            let byte_off = r * datasize;
            if is_load {
                if q {
                    if self.opts.enable_simd {
                        self.fb.local_get(l_host);
                        self.fb.v128_load(0, byte_off);
                        self.emit_write_v128(vreg);
                    } else {
                        self.fb.local_get(self.l_cpu);
                        self.fb.local_get(l_host);
                        self.fb.i64_load(0, byte_off);
                        self.fb.i64_store(3, off_v(vreg));
                        self.fb.local_get(self.l_cpu);
                        self.fb.local_get(l_host);
                        self.fb.i64_load(0, byte_off + 8);
                        self.fb.i64_store(3, off_v(vreg) + 8);
                    }
                } else {
                    self.fb.local_get(l_host);
                    self.fb.i64_load(0, byte_off);
                    self.emit_write_v_scalar_u64(vreg);
                }
            } else if q {
                if self.opts.enable_simd {
                    self.fb.local_get(l_host);
                    self.emit_read_v128(vreg);
                    self.fb.v128_store(0, byte_off);
                } else {
                    self.fb.local_get(l_host);
                    self.fb.local_get(self.l_cpu);
                    self.fb.i64_load(3, off_v(vreg));
                    self.fb.i64_store(0, byte_off);
                    self.fb.local_get(l_host);
                    self.fb.local_get(self.l_cpu);
                    self.fb.i64_load(3, off_v(vreg) + 8);
                    self.fb.i64_store(0, byte_off + 8);
                }
            } else {
                self.fb.local_get(l_host);
                self.emit_read_v_scalar_u64(vreg);
                self.fb.i64_store(0, byte_off);
            }
        }
        if is_post {
            self.fb.local_get(self.l_t64_a);
            if rm == 31 {
                self.fb.i64_const(total_bytes as i64);
            } else {
                self.emit_read_gpr(rm);
            }
            self.fb.i64_add();
            self.emit_write_gpr_sp(rn);
        }
        if !side_exit {
            self.fb.else_();
            self.emit_interp_fallback_inline(pc);
            self.pop_end();
        }
        true
    }
}
