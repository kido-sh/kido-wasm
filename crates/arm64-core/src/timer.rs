use crate::gic::GicV2;

pub const TIMER_FREQ_HZ: u64 = 24_000_000;
/// Virtual timer PPI 11 -> GIC INTID 27.
pub const TIMER_PPI_VIRT: u32 = 27;
/// Non-secure physical timer PPI 14 -> GIC INTID 30.
pub const TIMER_PPI_PHYS: u32 = 30;

const CTL_ENABLE: u64 = 1 << 0;
const CTL_IMASK: u64 = 1 << 1;
const CTL_ISTATUS: u64 = 1 << 2;

/// Number of executed instructions per 24 MHz timer tick (2 insns/tick = 48 MHz virtual core).
const INSN_SHIFT: u32 = 1;

#[derive(Debug, Clone, Copy, Default)]
struct TimerChannel {
    cval: u64,
    ctl: u64,
}

impl TimerChannel {
    #[inline]
    fn enabled(&self) -> bool {
        (self.ctl & CTL_ENABLE) != 0
    }

    #[inline]
    fn masked(&self) -> bool {
        (self.ctl & CTL_IMASK) != 0
    }

    #[inline]
    fn met(&self, now: u64) -> bool {
        self.enabled() && now >= self.cval
    }

    #[inline]
    fn irq_asserted(&self, now: u64) -> bool {
        self.met(now) && !self.masked()
    }

    #[inline]
    fn read_ctl(&self, now: u64) -> u64 {
        let mut v = self.ctl & (CTL_ENABLE | CTL_IMASK);
        if self.met(now) {
            v |= CTL_ISTATUS;
        }
        v
    }

    #[inline]
    fn read_tval(&self, now: u64) -> u64 {
        // 32-bit signed difference sign-extended to 64 bits.
        let diff = self.cval.wrapping_sub(now) as i32;
        diff as i64 as u64
    }

    #[inline]
    fn write_tval(&mut self, now: u64, val: u64) {
        let signed = (val as u32 as i32) as i64;
        self.cval = now.wrapping_add(signed as u64);
    }

    #[inline]
    fn write_ctl(&mut self, val: u64) {
        self.ctl = val & (CTL_ENABLE | CTL_IMASK);
    }
}

/// Serializable ARMv8-A Generic Timer state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TimerSnapshot {
    pub wfi_offset: u64,
    pub virt_cval: u64,
    pub virt_ctl: u64,
    pub phys_cval: u64,
    pub phys_ctl: u64,
}

/// ARMv8-A Generic Timer (Virtual + Non-Secure Physical channels).
pub struct GenericTimer {
    /// Additional counter ticks skipped during WFI fast-forward.
    wfi_offset: u64,
    virt: TimerChannel,
    phys: TimerChannel,
}

impl Default for GenericTimer {
    fn default() -> Self {
        Self::new()
    }
}

impl GenericTimer {
    pub fn new() -> Self {
        Self {
            wfi_offset: 0,
            virt: TimerChannel::default(),
            phys: TimerChannel::default(),
        }
    }

    #[inline(always)]
    pub fn counter(&self, insn_count: u64) -> u64 {
        self.wfi_offset.wrapping_add(insn_count >> INSN_SHIFT)
    }

    pub fn virt_ctl(&self, insn_count: u64) -> u64 {
        self.virt.read_ctl(self.counter(insn_count))
    }

    pub fn virt_tval(&self, insn_count: u64) -> u64 {
        self.virt.read_tval(self.counter(insn_count))
    }

    pub fn virt_cval(&self) -> u64 {
        self.virt.cval
    }

    pub fn write_virt_ctl(&mut self, val: u64) {
        self.virt.write_ctl(val);
    }

    pub fn write_virt_tval(&mut self, insn_count: u64, val: u64) {
        let now = self.counter(insn_count);
        self.virt.write_tval(now, val);
    }

    pub fn write_virt_cval(&mut self, val: u64) {
        self.virt.cval = val;
    }

    pub fn phys_ctl(&self, insn_count: u64) -> u64 {
        self.phys.read_ctl(self.counter(insn_count))
    }

    pub fn phys_tval(&self, insn_count: u64) -> u64 {
        self.phys.read_tval(self.counter(insn_count))
    }

    pub fn phys_cval(&self) -> u64 {
        self.phys.cval
    }

    pub fn write_phys_ctl(&mut self, val: u64) {
        self.phys.write_ctl(val);
    }

    pub fn write_phys_tval(&mut self, insn_count: u64, val: u64) {
        let now = self.counter(insn_count);
        self.phys.write_tval(now, val);
    }

    pub fn write_phys_cval(&mut self, val: u64) {
        self.phys.cval = val;
    }

    /// Synchronize timer comparator outputs to GICv2 PPI 27 and PPI 30.
    #[inline]
    pub fn sync_to_gic(&self, insn_count: u64, gic: &mut GicV2) {
        let now = self.counter(insn_count);
        gic.set_irq_level(TIMER_PPI_VIRT, self.virt.irq_asserted(now));
        gic.set_irq_level(TIMER_PPI_PHYS, self.phys.irq_asserted(now));
    }

    /// Advance the virtual counter modestly on WFE idle spins so OS idle loops
    /// reach WFI without burning millions of instructions.
    #[inline]
    pub fn nudge_wfe(&mut self) {
        self.wfi_offset = self.wfi_offset.wrapping_add(256);
    }

    /// On `WFI`, fast-forward the virtual counter directly to the earliest armed
    /// unmasked timer deadline whose PPI is enabled in the GIC.
    pub fn fast_forward_wfi(&mut self, insn_count: u64, gic: &mut GicV2) -> bool {
        let now = self.counter(insn_count);
        let mut next_deadline: Option<u64> = None;

        if self.virt.enabled() && !self.virt.masked() && gic.is_enabled(TIMER_PPI_VIRT) {
            next_deadline = Some(self.virt.cval);
        }
        if self.phys.enabled() && !self.phys.masked() && gic.is_enabled(TIMER_PPI_PHYS) {
            next_deadline = Some(match next_deadline {
                Some(d) => d.min(self.phys.cval),
                None => self.phys.cval,
            });
        }

        let Some(deadline) = next_deadline else {
            return false;
        };

        if deadline > now {
            self.wfi_offset = self.wfi_offset.wrapping_add(deadline - now);
        } else {
            self.wfi_offset = self.wfi_offset.wrapping_add(1);
        }
        self.sync_to_gic(insn_count, gic);
        true
    }

    pub fn snapshot(&self) -> TimerSnapshot {
        TimerSnapshot {
            wfi_offset: self.wfi_offset,
            virt_cval: self.virt.cval,
            virt_ctl: self.virt.ctl,
            phys_cval: self.phys.cval,
            phys_ctl: self.phys.ctl,
        }
    }

    pub fn restore(&mut self, snap: TimerSnapshot) {
        self.wfi_offset = snap.wfi_offset;
        self.virt.cval = snap.virt_cval;
        self.virt.ctl = snap.virt_ctl & (CTL_ENABLE | CTL_IMASK);
        self.phys.cval = snap.phys_cval;
        self.phys.ctl = snap.phys_ctl & (CTL_ENABLE | CTL_IMASK);
    }
}
