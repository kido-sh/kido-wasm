#![cfg_attr(
    all(target_arch = "wasm32", target_feature = "atomics"),
    feature(stdarch_wasm_atomic_wait)
)]

pub mod cpu;
pub mod decode;
pub mod exception;
pub mod exec;
pub mod exec_fp;
pub mod gic;
pub mod jit_abi;
pub mod mmu;
pub mod psci;
pub mod smp;
pub mod sysreg;
pub mod timer;

#[cfg(test)]
mod tests;

pub use cpu::{Cpu, CpuSnapshot, ExclusiveMonitor, ExitReason, StepOutcome};
pub use gic::{
    GicSnapshot, GicV2, GicVersion, GICC_BASE, GICC_SIZE, GICD_BASE, GICD_SIZE, GICR_BASE,
    GICR_SIZE, GIC_NUM_IRQS,
};
pub use jit_abi::{
    jit_chain_index_pc, FastTlbEntry, JitChainEntry, JitCpuState, JitEntryFn,
    FAST_TLB_FLAG_HAS_JIT_CODE, FAST_TLB_GEN_MASK, FAST_TLB_PERM_PAN_OK, JIT_CHAIN_MASK,
    JIT_CHAIN_SIZE, JIT_CODE_PAGE_SHIFT, JIT_CODE_PAGE_SIZE, JIT_DEFAULT_HOT_THRESHOLD,
    JIT_EXIT_BRANCH_MISS, JIT_EXIT_BUDGET, JIT_EXIT_CHAIN_MISS, JIT_EXIT_EXCEPTION,
    JIT_EXIT_FALLBACK, JIT_EXIT_FAULT, JIT_EXIT_INTERP_ONE, JIT_EXIT_NONE, JIT_EXIT_SMC,
    JIT_EXIT_WFI, JIT_EXIT_YIELD, JIT_HELPER_OK, JIT_SMC_THRASH_LIMIT,
};
pub use smp::{
    GicCpuInterface, GicDistSnapshot, GicRedistCpu, GicRedistCpuSnapshot, SharedGic, SmpClock,
    SmpShared, TlbShootdownOp, GICR_VCPU_STRIDE, MAX_VCPUS, VCPU_STATE_BOOTING, VCPU_STATE_HALTED,
    VCPU_STATE_OFF, VCPU_STATE_RUNNING, VCPU_STATE_WFI,
};
pub use sysreg::SysRegs;
pub use timer::{GenericTimer, TimerSnapshot, TIMER_FREQ_HZ, TIMER_PPI_PHYS, TIMER_PPI_VIRT};

/// Platform-agnostic physical memory and MMIO bus interface.
///
/// Direct slice access to guest RAM enables monomorphized fast-path loads,
/// stores, and instruction fetches with zero virtual dispatch overhead.
pub trait SystemBus {
    fn ram_base(&self) -> u64;
    fn ram(&self) -> &[u8];
    fn ram_mut(&mut self) -> &mut [u8];

    fn mmio_read(&mut self, addr: u64, size: usize) -> u64;
    fn mmio_write(&mut self, addr: u64, size: usize, val: u64);

    fn gic(&self) -> &GicV2;
    fn gic_mut(&mut self) -> &mut GicV2;

    /// Returns `true` when running in multi-vCPU SMP mode with shared RAM & lock-free GICv3.
    #[inline(always)]
    fn is_smp(&self) -> bool {
        false
    }

    /// Optional shared SMP coordination context (returns `Some` in multi-vCPU mode).
    #[inline(always)]
    fn smp_shared(&self) -> Option<&SmpShared> {
        None
    }

    /// Calling vCPU index (`0..MAX_VCPUS`).
    #[inline(always)]
    fn vcpu_id(&self) -> usize {
        0
    }

    /// Raw guest RAM base pointer (page-aligned in SMP mode for hardware atomic RMW/CAS).
    #[inline(always)]
    fn ram_raw_ptr(&self) -> *mut u8 {
        self.ram().as_ptr() as *mut u8
    }

    /// Ensure demand-paged guest RAM covering `[off, off + len)` is resident before access.
    #[inline(always)]
    fn ensure_ram_present(&self, _off: usize, _len: usize) {}

    /// Record that guest RAM covering `[off, off + len)` may be mutated by the guest.
    #[inline(always)]
    fn mark_ram_dirty(&self, _off: usize, _len: usize) {}

    /// Monotonic counter incremented on any DMA / non-CPU write to guest RAM (`write_slice`,
    /// `slice_mut`, `zero_range`). Defaults to `u64::MAX` (always verify) for SMP or test buses.
    #[inline(always)]
    fn dma_write_gen(&self) -> u64 {
        u64::MAX
    }

    /// Drain 4 KiB physical page indices dirtied by DMA since the last check.
    /// Returns `true` if exact per-page DMA dirty tracking is supported (single-core `MachineBus`),
    /// or `false` if the caller must fall back to scanning all compiled pages (SMP or test buses).
    #[inline(always)]
    fn drain_dma_dirty_4k(&self, _out: &mut Vec<usize>) -> bool {
        false
    }

    /// Non-destructively collect 4 KiB physical page indices dirtied by DMA after `since_gen`
    /// (safe for concurrent multi-vCPU readers). Returns `Some(latest_gen)` if all dirty pages
    /// since `since_gen` fit in the ring, or `None` if unsupported or overflowed.
    #[inline(always)]
    fn collect_dma_dirty_4k_since(&self, _since_gen: u64, _out: &mut Vec<usize>) -> Option<u64> {
        None
    }

    /// Guest RAM byte length (override in SMP mode to avoid creating `&[u8]` over shared RAM).
    #[inline(always)]
    fn ram_len(&self) -> usize {
        self.ram().len()
    }

    /// Fast guest RAM reads/writes by offset (overridden in SMP mode using raw pointers to avoid
    /// creating aliasing `&mut [u8]` references across concurrent vCPU threads).
    #[inline(always)]
    fn ram_read_u8(&self, off: usize) -> u8 {
        self.ram()[off]
    }

    #[inline(always)]
    fn ram_read_u16(&self, off: usize) -> u16 {
        let r = self.ram();
        u16::from_le_bytes([r[off], r[off + 1]])
    }

    #[inline(always)]
    fn ram_read_u32(&self, off: usize) -> u32 {
        let r = self.ram();
        u32::from_le_bytes([r[off], r[off + 1], r[off + 2], r[off + 3]])
    }

    #[inline(always)]
    fn ram_read_u64(&self, off: usize) -> u64 {
        let r = self.ram();
        u64::from_le_bytes([
            r[off],
            r[off + 1],
            r[off + 2],
            r[off + 3],
            r[off + 4],
            r[off + 5],
            r[off + 6],
            r[off + 7],
        ])
    }

    #[inline(always)]
    fn ram_write_u8(&mut self, off: usize, val: u8) {
        self.ram_mut()[off] = val;
    }

    #[inline(always)]
    fn ram_write_u16(&mut self, off: usize, val: u16) {
        self.ram_mut()[off..off + 2].copy_from_slice(&val.to_le_bytes());
    }

    #[inline(always)]
    fn ram_write_u32(&mut self, off: usize, val: u32) {
        self.ram_mut()[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    #[inline(always)]
    fn ram_write_u64(&mut self, off: usize, val: u64) {
        self.ram_mut()[off..off + 8].copy_from_slice(&val.to_le_bytes());
    }

    /// Optional hint allowing devices with async host-delegated work (e.g. browser
    /// WebGPU VirtIO-Metal) or interactive console echo TX to yield `step_batch` early.
    #[inline(always)]
    fn should_yield_batch(&self) -> bool {
        false
    }

    /// Optional hint indicating unread console RX bytes are queued for timer-polled UARTs
    /// (enables 0 ms single-WFI wakeup in wall-clock mode for instant CLI echo).
    #[inline(always)]
    fn has_pending_console_rx(&self) -> bool {
        false
    }

    // ---- Timer & GICv3 CPU Interface Hooks (default to single-vCPU `GicV2` / `GenericTimer`) ----

    #[inline(always)]
    fn read_counter(&self, cpu: &Cpu) -> u64 {
        cpu.timer.counter(cpu.insn_count)
    }

    #[inline(always)]
    fn sync_timer_to_gic(&mut self, cpu: &Cpu) {
        cpu.timer.sync_to_gic(cpu.insn_count, self.gic_mut());
    }

    #[inline(always)]
    fn gic_is_v3(&self) -> bool {
        self.gic().is_v3()
    }

    #[inline(always)]
    fn has_pending_irq(&self) -> bool {
        self.gic().has_pending_irq()
    }

    #[inline(always)]
    fn has_pending_fiq(&self) -> bool {
        self.gic().has_pending_fiq()
    }

    #[inline(always)]
    fn has_pending_any(&self) -> bool {
        self.gic().has_pending_any()
    }

    #[inline(always)]
    fn icc_sre(&self) -> u64 {
        self.gic().icc_sre()
    }

    #[inline(always)]
    fn icc_pmr(&self) -> u64 {
        self.gic().icc_pmr()
    }

    #[inline(always)]
    fn write_icc_pmr(&mut self, val: u64) {
        self.gic_mut().write_icc_pmr(val);
    }

    #[inline(always)]
    fn icc_igrpen0(&self) -> u64 {
        self.gic().icc_igrpen0()
    }

    #[inline(always)]
    fn write_icc_igrpen0(&mut self, val: u64) {
        self.gic_mut().write_icc_igrpen0(val);
    }

    #[inline(always)]
    fn icc_igrpen1(&self) -> u64 {
        self.gic().icc_igrpen1()
    }

    #[inline(always)]
    fn write_icc_igrpen1(&mut self, val: u64) {
        self.gic_mut().write_icc_igrpen1(val);
    }

    #[inline(always)]
    fn icc_iar0(&mut self) -> u64 {
        self.gic_mut().icc_iar0()
    }

    #[inline(always)]
    fn write_icc_eoir0(&mut self, val: u64) {
        self.gic_mut().write_icc_eoir0(val);
    }

    #[inline(always)]
    fn icc_iar1(&mut self) -> u64 {
        self.gic_mut().icc_iar1()
    }

    #[inline(always)]
    fn write_icc_eoir1(&mut self, val: u64) {
        self.gic_mut().write_icc_eoir1(val);
    }

    #[inline(always)]
    fn write_icc_dir(&mut self, val: u64) {
        self.gic_mut().write_icc_dir(val);
    }

    #[inline(always)]
    fn icc_hppir0(&self) -> u64 {
        self.gic().icc_hppir0()
    }

    #[inline(always)]
    fn icc_hppir1(&self) -> u64 {
        self.gic().icc_hppir1()
    }

    #[inline(always)]
    fn icc_rpr(&self) -> u64 {
        self.gic().icc_rpr()
    }

    #[inline(always)]
    fn icc_ctlr(&self) -> u64 {
        self.gic().icc_ctlr()
    }

    #[inline(always)]
    fn write_icc_ctlr(&mut self, val: u64) {
        self.gic_mut().write_icc_ctlr(val);
    }

    #[inline(always)]
    fn icc_bpr0(&self) -> u64 {
        self.gic().icc_bpr0()
    }

    #[inline(always)]
    fn write_icc_bpr0(&mut self, val: u64) {
        self.gic_mut().write_icc_bpr0(val);
    }

    #[inline(always)]
    fn icc_bpr1(&self) -> u64 {
        self.gic().icc_bpr1()
    }

    #[inline(always)]
    fn write_icc_bpr1(&mut self, val: u64) {
        self.gic_mut().write_icc_bpr1(val);
    }

    #[inline(always)]
    fn write_icc_sgir(&mut self, val: u64) {
        self.gic_mut().write_icc_sgir(val);
    }

    // ---- PSCI & SMP Synchronization Hooks ----

    #[inline]
    fn psci_cpu_on(&mut self, target_mpidr: u64, _entry_pa: u64, _context_id: u64) -> u64 {
        let aff = target_mpidr & 0x00FF_00FF_FFFF;
        if aff == 0 {
            smp::PSCI_RET_ALREADY_ON
        } else {
            smp::PSCI_RET_INVALID_PARAMETERS
        }
    }

    #[inline]
    fn psci_affinity_info(&self, target_mpidr: u64) -> u64 {
        let aff = target_mpidr & 0x00FF_00FF_FFFF;
        if aff == 0 {
            smp::PSCI_AFFINITY_ON
        } else {
            smp::PSCI_RET_INVALID_PARAMETERS
        }
    }

    #[inline]
    fn psci_notify_halt(&mut self, _reason: &ExitReason) {}

    #[inline(always)]
    fn smp_enter_batch(&mut self, _cpu: &mut Cpu) {}

    #[inline(always)]
    fn smp_leave_batch(&mut self, _cpu: &mut Cpu) {}

    #[inline(always)]
    fn smp_safepoint(&mut self, _cpu: &mut Cpu) {}

    #[inline(always)]
    fn smp_tlbi_broadcast(&mut self, cpu: &mut Cpu) {
        cpu.flush_tlb_all();
    }

    #[inline(always)]
    fn smp_tlbi_broadcast_op(&mut self, cpu: &mut Cpu, op: TlbShootdownOp) {
        match op {
            TlbShootdownOp::All => self.smp_tlbi_broadcast(cpu),
            TlbShootdownOp::Asid(asid) => cpu.flush_tlb_asid(asid),
            TlbShootdownOp::Va { va, asid } => cpu.flush_tlb_va(va, asid),
            TlbShootdownOp::IcSync => cpu.invalidate_fetch_cache(),
            TlbShootdownOp::ProtectPa(_) => {}
        }
    }

    #[inline(always)]
    fn smp_dsb_ish(&mut self, _cpu: &mut Cpu) {}

    #[inline(always)]
    fn smp_sev(&mut self) {}

    #[inline(always)]
    fn smp_wfe(&mut self, _cpu: &mut Cpu) {}

    /// Returns `true` if a cross-vCPU TLB shootdown occurred during an MMIO lock and must be
    /// flushed before executing the next guest instruction.
    #[inline(always)]
    fn needs_immediate_safepoint(&self) -> bool {
        false
    }

    #[inline]
    fn ram_end(&self) -> u64 {
        self.ram_base().saturating_add(self.ram_len() as u64)
    }

    #[inline]
    fn ram_offset(&self, pa: u64, size: usize) -> Option<usize> {
        let off = pa.checked_sub(self.ram_base())?;
        let off_usize = usize::try_from(off).ok()?;
        let end = off_usize.checked_add(size)?;
        if end <= self.ram_len() {
            self.ensure_ram_present(off_usize, size);
            Some(off_usize)
        } else {
            None
        }
    }

    #[inline]
    fn read_phys_u8(&mut self, pa: u64) -> u8 {
        if let Some(off) = self.ram_offset(pa, 1) {
            self.ram_read_u8(off)
        } else {
            self.mmio_read(pa, 1) as u8
        }
    }

    #[inline]
    fn read_phys_u16(&mut self, pa: u64) -> u16 {
        if let Some(off) = self.ram_offset(pa, 2) {
            self.ram_read_u16(off)
        } else {
            self.mmio_read(pa, 2) as u16
        }
    }

    #[inline]
    fn read_phys_u32(&mut self, pa: u64) -> u32 {
        if let Some(off) = self.ram_offset(pa, 4) {
            self.ram_read_u32(off)
        } else {
            self.mmio_read(pa, 4) as u32
        }
    }

    #[inline]
    fn read_phys_u64(&mut self, pa: u64) -> u64 {
        if let Some(off) = self.ram_offset(pa, 8) {
            self.ram_read_u64(off)
        } else {
            self.mmio_read(pa, 8)
        }
    }

    #[inline]
    fn write_phys_u8(&mut self, pa: u64, val: u8) {
        if let Some(off) = self.ram_offset(pa, 1) {
            self.ram_write_u8(off, val);
        } else {
            self.mmio_write(pa, 1, val as u64);
        }
    }

    #[inline]
    fn write_phys_u16(&mut self, pa: u64, val: u16) {
        if let Some(off) = self.ram_offset(pa, 2) {
            self.ram_write_u16(off, val);
        } else {
            self.mmio_write(pa, 2, val as u64);
        }
    }

    #[inline]
    fn write_phys_u32(&mut self, pa: u64, val: u32) {
        if let Some(off) = self.ram_offset(pa, 4) {
            self.ram_write_u32(off, val);
        } else {
            self.mmio_write(pa, 4, val as u64);
        }
    }

    #[inline]
    fn write_phys_u64(&mut self, pa: u64, val: u64) {
        if let Some(off) = self.ram_offset(pa, 8) {
            self.ram_write_u64(off, val);
        } else {
            self.mmio_write(pa, 8, val);
        }
    }
}
