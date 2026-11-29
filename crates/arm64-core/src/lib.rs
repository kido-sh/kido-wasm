pub mod cpu;
pub mod decode;
pub mod exception;
pub mod exec;
pub mod exec_fp;
pub mod gic;
pub mod jit_abi;
pub mod mmu;
pub mod psci;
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
    FastTlbEntry, JitChainEntry, JitCpuState, JitEntryFn, FAST_TLB_FLAG_HAS_JIT_CODE,
    FAST_TLB_GEN_MASK, FAST_TLB_PERM_PAN_OK, JIT_CHAIN_MASK, JIT_CHAIN_SIZE, JIT_CODE_PAGE_SHIFT,
    JIT_CODE_PAGE_SIZE, JIT_DEFAULT_HOT_THRESHOLD, JIT_EXIT_BUDGET, JIT_EXIT_CHAIN_MISS,
    JIT_EXIT_EXCEPTION, JIT_EXIT_FALLBACK, JIT_EXIT_NONE, JIT_EXIT_SMC, JIT_EXIT_WFI,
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

    #[inline]
    fn ram_end(&self) -> u64 {
        self.ram_base().saturating_add(self.ram().len() as u64)
    }

    #[inline]
    fn ram_offset(&self, pa: u64, size: usize) -> Option<usize> {
        let off = pa.checked_sub(self.ram_base())?;
        let off_usize = usize::try_from(off).ok()?;
        let end = off_usize.checked_add(size)?;
        if end <= self.ram().len() {
            Some(off_usize)
        } else {
            None
        }
    }

    #[inline]
    fn read_phys_u8(&mut self, pa: u64) -> u8 {
        if let Some(off) = self.ram_offset(pa, 1) {
            self.ram()[off]
        } else {
            self.mmio_read(pa, 1) as u8
        }
    }

    #[inline]
    fn read_phys_u16(&mut self, pa: u64) -> u16 {
        if let Some(off) = self.ram_offset(pa, 2) {
            let r = self.ram();
            u16::from_le_bytes([r[off], r[off + 1]])
        } else {
            self.mmio_read(pa, 2) as u16
        }
    }

    #[inline]
    fn read_phys_u32(&mut self, pa: u64) -> u32 {
        if let Some(off) = self.ram_offset(pa, 4) {
            let r = self.ram();
            u32::from_le_bytes([r[off], r[off + 1], r[off + 2], r[off + 3]])
        } else {
            self.mmio_read(pa, 4) as u32
        }
    }

    #[inline]
    fn read_phys_u64(&mut self, pa: u64) -> u64 {
        if let Some(off) = self.ram_offset(pa, 8) {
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
        } else {
            self.mmio_read(pa, 8)
        }
    }

    #[inline]
    fn write_phys_u8(&mut self, pa: u64, val: u8) {
        if let Some(off) = self.ram_offset(pa, 1) {
            self.ram_mut()[off] = val;
        } else {
            self.mmio_write(pa, 1, val as u64);
        }
    }

    #[inline]
    fn write_phys_u16(&mut self, pa: u64, val: u16) {
        if let Some(off) = self.ram_offset(pa, 2) {
            self.ram_mut()[off..off + 2].copy_from_slice(&val.to_le_bytes());
        } else {
            self.mmio_write(pa, 2, val as u64);
        }
    }

    #[inline]
    fn write_phys_u32(&mut self, pa: u64, val: u32) {
        if let Some(off) = self.ram_offset(pa, 4) {
            self.ram_mut()[off..off + 4].copy_from_slice(&val.to_le_bytes());
        } else {
            self.mmio_write(pa, 4, val as u64);
        }
    }

    #[inline]
    fn write_phys_u64(&mut self, pa: u64, val: u64) {
        if let Some(off) = self.ram_offset(pa, 8) {
            self.ram_mut()[off..off + 8].copy_from_slice(&val.to_le_bytes());
        } else {
            self.mmio_write(pa, 8, val);
        }
    }
}
