use crate::gic::GicV2;

pub const TIMER_FREQ_HZ: u64 = 24_000_000;
/// Virtual timer PPI 11 -> GIC INTID 27.
pub const TIMER_PPI_VIRT: u32 = 27;
/// Non-secure physical timer PPI 14 -> GIC INTID 30.
pub const TIMER_PPI_PHYS: u32 = 30;

const CTL_ENABLE: u64 = 1 << 0;
const CTL_IMASK: u64 = 1 << 1;
const CTL_ISTATUS: u64 = 1 << 2;

/// Number of executed instructions per 24 MHz timer tick in deterministic synthetic mode
/// (2 insns/tick = 48 MHz virtual core).
const INSN_SHIFT: u32 = 1;

/// Small intra-batch interpolation in wall-clock mode (1 tick per 64 insns, clamped to 1 ms)
/// so tight polling loops reading CNTVCT_EL0 observe smooth monotonic forward progress inside
/// a single batch without accelerating wall-clock time under high-MIPS JIT execution.
const WALL_INTRA_BATCH_SHIFT: u32 = 6;
const WALL_INTRA_BATCH_MAX_TICKS: u64 = TIMER_FREQ_HZ / 1000; // 24,000 ticks = 1 ms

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
///
/// Supports two clock sources:
/// 1. Deterministic synthetic mode (default for CLI/unit tests): `wfi_offset + (insn_count >> 1)`
///    with full WFI fast-forwarding.
/// 2. Monotonic wall-clock mode (browser runtime + JIT): driven by host `host_now_ns` at 24 MHz
///    with snapshot continuity, clamped intra-batch interpolation, true WFI sleep, and targeted
///    0 ms single-WFI wakeup for interactive console input.
pub struct GenericTimer {
    /// Additional counter ticks skipped during WFI fast-forward (and snapshot serialization bridge).
    wfi_offset: u64,
    virt: TimerChannel,
    phys: TimerChannel,
    // Wall-clock mode runtime state (not serialized; seamlessly re-anchored on snapshot restore).
    wall_clock_enabled: bool,
    wall_clock_anchored: bool,
    wall_base_host_ns: u64,
    wall_base_counter: u64,
    wall_warp_ticks: u64,
    wall_batch_base_counter: u64,
    wall_batch_start_insn: u64,
    wall_last_counter: u64,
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
            wall_clock_enabled: false,
            wall_clock_anchored: false,
            wall_base_host_ns: 0,
            wall_base_counter: 0,
            wall_warp_ticks: 0,
            wall_batch_base_counter: 0,
            wall_batch_start_insn: 0,
            wall_last_counter: 0,
        }
    }

    #[inline(always)]
    pub fn is_wall_clock_enabled(&self) -> bool {
        self.wall_clock_enabled
    }

    #[inline(always)]
    pub fn is_wall_clock_anchored(&self) -> bool {
        self.wall_clock_anchored
    }

    #[inline(always)]
    pub fn wfi_offset(&self) -> u64 {
        self.wfi_offset
    }

    #[inline(always)]
    pub fn wall_batch_base_counter(&self) -> u64 {
        self.wall_batch_base_counter
    }

    #[inline(always)]
    pub fn wall_batch_start_insn(&self) -> u64 {
        self.wall_batch_start_insn
    }

    #[inline]
    pub fn set_wall_clock_enabled(&mut self, enabled: bool) {
        self.wall_clock_enabled = enabled;
        if !enabled {
            self.wall_clock_anchored = false;
        }
    }

    /// Anchor or advance wall-clock time at the start of a batch (`host_now_ns` monotonic).
    pub fn begin_wall_clock_batch(&mut self, host_now_ns: u64, insn_count: u64) {
        self.wall_clock_enabled = true;
        if !self.wall_clock_anchored {
            let base = self.wfi_offset.wrapping_add(insn_count >> INSN_SHIFT);
            self.wall_base_host_ns = host_now_ns;
            self.wall_base_counter = base;
            self.wall_warp_ticks = 0;
            self.wall_batch_base_counter = base;
            self.wall_batch_start_insn = insn_count;
            self.wall_last_counter = base;
            self.wall_clock_anchored = true;
            return;
        }

        let elapsed_ns = host_now_ns.saturating_sub(self.wall_base_host_ns);
        let host_ticks =
            ((elapsed_ns as u128) * (TIMER_FREQ_HZ as u128) / 1_000_000_000u128) as u64;
        let raw_counter = self
            .wall_base_counter
            .wrapping_add(host_ticks)
            .wrapping_add(self.wall_warp_ticks);
        // Guarantee strict monotonicity across batches even if intra-batch interpolation
        // briefly got ahead of host wall time.
        let monotonic = if raw_counter >= self.wall_last_counter {
            raw_counter
        } else {
            self.wall_last_counter
        };
        self.wall_batch_base_counter = monotonic;
        self.wall_batch_start_insn = insn_count;
        self.wall_last_counter = monotonic;
    }

    /// Commit high-water mark and keep snapshot-compatible `wfi_offset` synchronized at batch end.
    pub fn end_wall_clock_batch(&mut self, insn_count: u64) {
        if self.wall_clock_enabled && self.wall_clock_anchored {
            let now = self.counter(insn_count);
            if now > self.wall_last_counter {
                self.wall_last_counter = now;
            }
            self.wfi_offset = self.wall_last_counter.wrapping_sub(insn_count >> INSN_SHIFT);
        }
    }

    #[inline(always)]
    pub fn counter(&self, insn_count: u64) -> u64 {
        if self.wall_clock_enabled && self.wall_clock_anchored {
            let delta = insn_count.saturating_sub(self.wall_batch_start_insn);
            let intra = (delta >> WALL_INTRA_BATCH_SHIFT).min(WALL_INTRA_BATCH_MAX_TICKS);
            self.wall_batch_base_counter.wrapping_add(intra)
        } else {
            self.wfi_offset.wrapping_add(insn_count >> INSN_SHIFT)
        }
    }

    #[inline(always)]
    pub fn virt_enabled(&self) -> bool {
        self.virt.enabled()
    }

    #[inline(always)]
    pub fn virt_masked(&self) -> bool {
        self.virt.masked()
    }

    #[inline(always)]
    pub fn phys_enabled(&self) -> bool {
        self.phys.enabled()
    }

    #[inline(always)]
    pub fn phys_masked(&self) -> bool {
        self.phys.masked()
    }

    #[inline(always)]
    pub fn virt_ctl_at(&self, now: u64) -> u64 {
        self.virt.read_ctl(now)
    }

    #[inline(always)]
    pub fn virt_tval_at(&self, now: u64) -> u64 {
        self.virt.read_tval(now)
    }

    #[inline(always)]
    pub fn write_virt_tval_at(&mut self, now: u64, val: u64) {
        self.virt.write_tval(now, val);
    }

    #[inline(always)]
    pub fn phys_ctl_at(&self, now: u64) -> u64 {
        self.phys.read_ctl(now)
    }

    #[inline(always)]
    pub fn phys_tval_at(&self, now: u64) -> u64 {
        self.phys.read_tval(now)
    }

    #[inline(always)]
    pub fn write_phys_tval_at(&mut self, now: u64, val: u64) {
        self.phys.write_tval(now, val);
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

    /// Synchronize timer comparator outputs to GICv2/v3 PPI 27 and PPI 30.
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
        if self.wall_clock_enabled && self.wall_clock_anchored {
            // Tiny 64-tick (~2.6 us) nudge avoids wall-clock dilation while preventing WFE stalls.
            self.wall_warp_ticks = self.wall_warp_ticks.wrapping_add(64);
            self.wall_batch_base_counter = self.wall_batch_base_counter.wrapping_add(64);
            if self.wall_batch_base_counter > self.wall_last_counter {
                self.wall_last_counter = self.wall_batch_base_counter;
            }
        } else {
            self.wfi_offset = self.wfi_offset.wrapping_add(256);
        }
    }

    /// Earliest armed, unmasked timer deadline whose PPI is enabled in the GIC.
    #[inline]
    fn earliest_armed_deadline(&self, gic: &GicV2) -> Option<u64> {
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
        next_deadline
    }

    /// Compute nanoseconds remaining until the earliest armed, unmasked, GIC-enabled timer
    /// deadline, or `None` if no timer interrupt is currently armed.
    pub fn next_deadline_ns(&self, insn_count: u64, gic: &GicV2) -> Option<u64> {
        let deadline = self.earliest_armed_deadline(gic)?;
        let now = self.counter(insn_count);
        if deadline <= now {
            return Some(0);
        }
        let delta_ticks = deadline - now;
        let ns = ((delta_ticks as u128) * 1_000_000_000u128).div_ceil(TIMER_FREQ_HZ as u128);
        Some(ns.min(u64::MAX as u128) as u64)
    }

    /// On `WFI` in deterministic synthetic mode, fast-forward the virtual counter directly
    /// to the earliest armed unmasked timer deadline whose PPI is enabled in the GIC.
    pub fn fast_forward_wfi(&mut self, insn_count: u64, gic: &mut GicV2) -> bool {
        self.fast_forward_wfi_capped(insn_count, gic, u64::MAX)
    }

    /// Fast-forward the virtual counter to the earliest armed unmasked GIC-enabled timer
    /// deadline only if it is within `max_ticks` of `now`.
    ///
    /// Used in wall-clock mode for the 0 ms CLI keystroke wake trick: when interactive
    /// console RX arrives while idle in WFI, warp ONLY that single WFI straight to XNU's
    /// armed 16 ms `serial_keyboard_poll` deadline.
    pub fn fast_forward_wfi_capped(
        &mut self,
        insn_count: u64,
        gic: &mut GicV2,
        max_ticks: u64,
    ) -> bool {
        let Some(deadline) = self.earliest_armed_deadline(gic) else {
            return false;
        };
        let now = self.counter(insn_count);
        let delta = if deadline > now {
            let d = deadline - now;
            if d > max_ticks {
                return false;
            }
            d
        } else {
            1
        };

        if self.wall_clock_enabled && self.wall_clock_anchored {
            self.wall_warp_ticks = self.wall_warp_ticks.wrapping_add(delta);
            self.wall_batch_base_counter = self.wall_batch_base_counter.wrapping_add(delta);
            let updated = self.counter(insn_count);
            if updated > self.wall_last_counter {
                self.wall_last_counter = updated;
            }
            self.wfi_offset = self.wall_last_counter.wrapping_sub(insn_count >> INSN_SHIFT);
        } else {
            self.wfi_offset = self.wfi_offset.wrapping_add(delta);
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
        self.wall_clock_anchored = false;
        self.wall_base_host_ns = 0;
        self.wall_base_counter = 0;
        self.wall_warp_ticks = 0;
        self.wall_batch_base_counter = 0;
        self.wall_batch_start_insn = 0;
        self.wall_last_counter = 0;
    }
}
