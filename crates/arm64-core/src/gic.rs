pub const GICD_BASE: u64 = 0x0800_0000;
pub const GICD_SIZE: u64 = 0x0001_0000;
pub const GICC_BASE: u64 = 0x0801_0000;
pub const GICC_SIZE: u64 = 0x0001_0000;
pub const GICR_BASE: u64 = 0x080A_0000;
pub const GICR_SIZE: u64 = 0x0002_0000;

pub const GIC_NUM_IRQS: usize = 128;
const SPURIOUS_INTID: u32 = 1023;
const GRP1_SPEC_INTID: u32 = 1022;
const NUM_WORDS: usize = GIC_NUM_IRQS / 32;

const GICD_CTLR_DS: u32 = 1 << 6;
const GICC_CTLR_FIQ_EN: u32 = 1 << 3;
const GICC_CTLR_ACK_CTL: u32 = 1 << 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GicVersion {
    V2,
    V3,
}

/// Complete serializable state of the ARM GIC (GICv2 and GICv3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GicSnapshot {
    pub version: GicVersion,
    pub dist_ctlr: u32,
    pub cpu_ctlr: u32,
    pub pmr: u32,
    pub bpr: u32,
    pub bpr1: u32,
    pub icc_ctlr: u32,
    pub gicr_waker: u32,
    pub igrpmod0: u32,
    pub igroup: [u32; NUM_WORDS],
    pub enabled: [u32; NUM_WORDS],
    pub pending: [u32; NUM_WORDS],
    pub level: [u32; NUM_WORDS],
    pub active: [u32; NUM_WORDS],
    pub priority: [u8; GIC_NUM_IRQS],
    pub target: [u8; GIC_NUM_IRQS],
    pub irouter: [u64; GIC_NUM_IRQS],
    pub icfgr: [u32; GIC_NUM_IRQS / 16],
    pub active_prios: Vec<(u32, u8)>,
}

/// Platform-agnostic single-vCPU ARM GIC (supports both GICv2 MMIO and GICv3 Redistributor + ICC_*_EL1).
pub struct GicV2 {
    version: GicVersion,
    dist_ctlr: u32,
    cpu_ctlr: u32,
    pmr: u32,
    bpr: u32,
    bpr1: u32,
    icc_ctlr: u32,
    gicr_waker: u32,
    igrpmod0: u32,
    igroup: [u32; NUM_WORDS],
    enabled: [u32; NUM_WORDS],
    pending: [u32; NUM_WORDS],
    level: [u32; NUM_WORDS],
    active: [u32; NUM_WORDS],
    priority: [u8; GIC_NUM_IRQS],
    target: [u8; GIC_NUM_IRQS],
    irouter: [u64; GIC_NUM_IRQS],
    icfgr: [u32; GIC_NUM_IRQS / 16],
    /// Stack of running priorities for nested preemption.
    active_prios: Vec<(u32, u8)>,
    /// Cached pending-IRQ / pending-FIQ hints for fast polling in the CPU loop.
    irq_signaled: bool,
    fiq_signaled: bool,
}

impl Default for GicV2 {
    fn default() -> Self {
        Self::new()
    }
}

impl GicV2 {
    pub fn new() -> Self {
        Self::new_with_version(GicVersion::V2)
    }

    pub fn new_v3() -> Self {
        Self::new_with_version(GicVersion::V3)
    }

    pub fn new_with_version(version: GicVersion) -> Self {
        let mut g = Self {
            version,
            dist_ctlr: if version == GicVersion::V3 { GICD_CTLR_DS } else { 0 },
            cpu_ctlr: if version == GicVersion::V3 { GICC_CTLR_FIQ_EN } else { 0 },
            pmr: 0,
            bpr: 0,
            bpr1: 0,
            icc_ctlr: 0,
            gicr_waker: 0x6, // ProcessorSleep | ChildrenAsleep
            igrpmod0: 0,
            igroup: [0; NUM_WORDS],
            enabled: [0; NUM_WORDS],
            pending: [0; NUM_WORDS],
            level: [0; NUM_WORDS],
            active: [0; NUM_WORDS],
            priority: [0; GIC_NUM_IRQS],
            target: [1; GIC_NUM_IRQS],
            irouter: [0; GIC_NUM_IRQS],
            icfgr: [0; GIC_NUM_IRQS / 16],
            active_prios: Vec::with_capacity(16),
            irq_signaled: false,
            fiq_signaled: false,
        };
        if version == GicVersion::V2 {
            // SGIs (0..16) are always enabled and edge-triggered in GICv2.
            g.enabled[0] = 0x0000_FFFF;
        }
        g.icfgr[0] = 0xAAAA_AAAA;
        g
    }

    #[inline(always)]
    pub fn version(&self) -> GicVersion {
        self.version
    }

    #[inline(always)]
    pub fn is_v3(&self) -> bool {
        self.version == GicVersion::V3
    }

    #[inline(always)]
    pub fn has_pending_irq(&self) -> bool {
        self.irq_signaled
    }

    #[inline(always)]
    pub fn has_pending_fiq(&self) -> bool {
        self.fiq_signaled
    }

    #[inline(always)]
    pub fn has_pending_any(&self) -> bool {
        self.irq_signaled || self.fiq_signaled
    }

    #[inline(always)]
    pub fn is_enabled(&self, intid: u32) -> bool {
        let id = intid as usize;
        if id >= GIC_NUM_IRQS {
            return false;
        }
        (self.enabled[id / 32] & (1u32 << (id % 32))) != 0
    }

    #[inline]
    fn is_edge(&self, intid: usize) -> bool {
        let word = intid / 16;
        let shift = (intid % 16) * 2 + 1;
        ((self.icfgr[word] >> shift) & 1) != 0
    }

    #[inline]
    fn is_group1(&self, intid: usize) -> bool {
        (self.igroup[intid / 32] & (1u32 << (intid % 32))) != 0
    }

    #[inline]
    fn fiq_en(&self) -> bool {
        self.is_v3() || (self.cpu_ctlr & GICC_CTLR_FIQ_EN) != 0
    }

    #[inline]
    fn grp0_enabled(&self) -> bool {
        (self.dist_ctlr & 1) != 0 && (self.cpu_ctlr & 1) != 0
    }

    #[inline]
    fn grp1_enabled(&self) -> bool {
        let dist_g1 = (self.dist_ctlr & 2) != 0 || (self.is_v3() && (self.dist_ctlr & 4) != 0);
        dist_g1 && (self.cpu_ctlr & 2) != 0
    }

    #[inline]
    fn running_priority(&self) -> u8 {
        self.active_prios.last().map_or(0xFF, |&(_, p)| p)
    }

    fn recompute_irq(&mut self) {
        if self.fiq_en() {
            self.fiq_signaled = self.highest_pending(Some(false)).is_some();
            self.irq_signaled = self.highest_pending(Some(true)).is_some();
        } else {
            self.fiq_signaled = false;
            self.irq_signaled = self.highest_pending(None).is_some();
        }
    }

    fn highest_pending(&self, group_filter: Option<bool>) -> Option<(u32, u8, bool)> {
        let g0_en = self.grp0_enabled();
        let g1_en = self.grp1_enabled();
        if !g0_en && !g1_en {
            return None;
        }
        let pmr = (self.pmr & 0xFF) as u8;
        let run_prio = self.running_priority();
        let limit = pmr.min(run_prio);
        if limit == 0 {
            return None;
        }

        let mut best: Option<(u32, u8, bool)> = None;
        for w in 0..NUM_WORDS {
            let eff_pending = (self.pending[w] | self.level[w]) & self.enabled[w] & !self.active[w];
            let mut bits = eff_pending;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let id = w * 32 + tz;
                let g1 = self.is_group1(id);
                if g1 && !g1_en {
                    continue;
                }
                if !g1 && !g0_en {
                    continue;
                }
                if let Some(want_g1) = group_filter {
                    if g1 != want_g1 {
                        continue;
                    }
                }
                let prio = self.priority[id];
                if prio < limit {
                    match best {
                        None => best = Some((id as u32, prio, g1)),
                        Some((_, bp, _)) if prio < bp => best = Some((id as u32, prio, g1)),
                        _ => {}
                    }
                }
            }
        }
        best
    }

    fn ack_intid(&mut self, intid: u32, prio: u8) -> u32 {
        let id = intid as usize;
        let w = id / 32;
        let bit = 1u32 << (id % 32);
        self.active[w] |= bit;
        // Clear latched pending bit (level interrupts stay pending while asserted)
        self.pending[w] &= !bit;
        self.active_prios.push((intid, prio));
        self.recompute_irq();
        intid
    }

    fn eoi_intid(&mut self, intid: u32, deactivate: bool) {
        if let Some(pos) = self.active_prios.iter().rposition(|&(id, _)| id == intid) {
            self.active_prios.remove(pos);
        }
        if deactivate && (intid as usize) < GIC_NUM_IRQS {
            let id = intid as usize;
            self.active[id / 32] &= !(1u32 << (id % 32));
        }
        self.recompute_irq();
    }

    fn deactivate_intid(&mut self, intid: u32) {
        if (intid as usize) < GIC_NUM_IRQS {
            let id = intid as usize;
            self.active[id / 32] &= !(1u32 << (id % 32));
        }
        self.recompute_irq();
    }

    /// Drive an interrupt line (PPI 16..31 or SPI 32..127).
    pub fn set_irq_level(&mut self, intid: u32, asserted: bool) {
        let id = intid as usize;
        if id >= GIC_NUM_IRQS {
            return;
        }
        let w = id / 32;
        let bit = 1u32 << (id % 32);
        let was_high = (self.level[w] & bit) != 0;
        if was_high == asserted {
            return;
        }
        if asserted {
            self.level[w] |= bit;
            if self.is_edge(id) {
                self.pending[w] |= bit;
            }
        } else {
            self.level[w] &= !bit;
        }
        self.recompute_irq();
    }

    /// Convenience helper for SPI numbers (0-based -> INTID = spi + 32).
    pub fn set_spi_level(&mut self, spi: u32, asserted: bool) {
        self.set_irq_level(spi + 32, asserted);
    }

    /// Latch an edge-triggered SPI (0-based -> INTID = spi + 32), used by GICv2m MSI-X `SETSPI_NS`.
    pub fn pulse_spi(&mut self, spi: u32) {
        let id = (spi + 32) as usize;
        if id >= GIC_NUM_IRQS {
            return;
        }
        let w = id / 32;
        let bit = 1u32 << (id % 32);
        self.pending[w] |= bit;
        self.recompute_irq();
    }

    pub fn read_dist(&self, offset: u64, size: usize) -> u64 {
        if (0x6000..0x8000).contains(&offset) {
            let idx = ((offset - 0x6000) / 8) as usize;
            let val = self.irouter.get(idx).copied().unwrap_or(0);
            if size == 8 {
                return val;
            }
            let shift = ((offset & 7) * 8) as u32;
            let mask = if size == 4 { 0xFFFF_FFFF } else { (1u64 << (size * 8)) - 1 };
            return (val >> shift) & mask;
        }
        let aligned = offset & !3;
        let shift = ((offset & 3) * 8) as u32;
        let word = self.read_dist_u32(aligned);
        let mask = match size {
            1 => 0xFF,
            2 => 0xFFFF,
            4 => 0xFFFF_FFFF,
            _ => 0xFFFF_FFFF,
        };
        ((word >> shift) & mask) as u64
    }

    fn read_dist_u32(&self, off: u64) -> u32 {
        match off {
            0x000 => self.dist_ctlr,
            0x004 => {
                // ITLinesNumber = (128 / 32) - 1 = 3, CPUNumber = 0, SecurityExtn = 0
                (NUM_WORDS as u32) - 1
            }
            0x008 => 0x0200_043B, // ARM GIC-400/GICv3
            0x080..=0x0FC => {
                let idx = ((off - 0x080) >> 2) as usize;
                self.igroup.get(idx).copied().unwrap_or(0)
            }
            0x100..=0x17C => {
                let idx = ((off - 0x100) >> 2) as usize;
                self.enabled.get(idx).copied().unwrap_or(0)
            }
            0x180..=0x1FC => {
                let idx = ((off - 0x180) >> 2) as usize;
                self.enabled.get(idx).copied().unwrap_or(0)
            }
            0x200..=0x27C | 0x280..=0x2FC => {
                let base = if off < 0x280 { 0x200 } else { 0x280 };
                let idx = ((off - base) >> 2) as usize;
                if idx < NUM_WORDS {
                    self.pending[idx] | self.level[idx]
                } else {
                    0
                }
            }
            0x300..=0x37C | 0x380..=0x3FC => {
                let base = if off < 0x380 { 0x300 } else { 0x380 };
                let idx = ((off - base) >> 2) as usize;
                self.active.get(idx).copied().unwrap_or(0)
            }
            0x400..=0x7FC => {
                let base = (off - 0x400) as usize;
                let mut v = 0u32;
                for i in 0..4 {
                    if let Some(&p) = self.priority.get(base + i) {
                        v |= (p as u32) << (i * 8);
                    }
                }
                v
            }
            0x800..=0xBFC => {
                let base = (off - 0x800) as usize;
                let mut v = 0u32;
                for i in 0..4 {
                    if let Some(&t) = self.target.get(base + i) {
                        v |= (t as u32) << (i * 8);
                    }
                }
                v
            }
            0xC00..=0xCFC => {
                let idx = ((off - 0xC00) >> 2) as usize;
                self.icfgr.get(idx).copied().unwrap_or(0)
            }
            0xFE0 | 0xFFE0 => 0x90,
            0xFE4 | 0xFFE4 => 0xB4,
            0xFE8 | 0xFFE8 => if self.is_v3() { 0x3B } else { 0x2B },
            0xFEC | 0xFFEC => 0x00,
            0xFF0 | 0xFFF0 => 0x0D,
            0xFF4 | 0xFFF4 => 0xF0,
            0xFF8 | 0xFFF8 => 0x05,
            0xFFC | 0xFFFC => 0xB1,
            _ => 0,
        }
    }

    pub fn write_dist(&mut self, offset: u64, size: usize, val: u64) {
        if (0x6000..0x8000).contains(&offset) {
            let idx = ((offset - 0x6000) / 8) as usize;
            if idx < GIC_NUM_IRQS {
                if size == 8 {
                    self.irouter[idx] = val;
                } else {
                    let shift = ((offset & 7) * 8) as u32;
                    let mask = if size == 4 { 0xFFFF_FFFF } else { (1u64 << (size * 8)) - 1 };
                    self.irouter[idx] = (self.irouter[idx] & !(mask << shift)) | ((val & mask) << shift);
                }
            }
            return;
        }
        // Handle byte-granular priority & target writes directly.
        if (0x400..0x800).contains(&offset) {
            let base = (offset - 0x400) as usize;
            for i in 0..size.min(4) {
                if base + i < GIC_NUM_IRQS {
                    self.priority[base + i] = ((val >> (i * 8)) & 0xFF) as u8;
                }
            }
            self.recompute_irq();
            return;
        }
        if (0x800..0xC00).contains(&offset) {
            let base = (offset - 0x800) as usize;
            for i in 0..size.min(4) {
                let id = base + i;
                if (32..GIC_NUM_IRQS).contains(&id) {
                    self.target[id] = ((val >> (i * 8)) & 0xFF) as u8;
                }
            }
            return;
        }

        let off = offset & !3;
        let v = val as u32;
        match off {
            0x000 => {
                if self.is_v3() {
                    self.dist_ctlr = (v & 0x37) | GICD_CTLR_DS;
                } else {
                    self.dist_ctlr = v & 0x3;
                }
            }
            0x080..=0x0FC => {
                let idx = ((off - 0x080) >> 2) as usize;
                if idx < NUM_WORDS {
                    self.igroup[idx] = v;
                }
            }
            0x100..=0x17C => {
                let idx = ((off - 0x100) >> 2) as usize;
                if idx < NUM_WORDS {
                    self.enabled[idx] |= v;
                }
            }
            0x180..=0x1FC => {
                let idx = ((off - 0x180) >> 2) as usize;
                if idx < NUM_WORDS {
                    let mask = if idx == 0 && !self.is_v3() {
                        v & 0xFFFF_0000
                    } else {
                        v
                    };
                    self.enabled[idx] &= !mask;
                }
            }
            0x200..=0x27C => {
                let idx = ((off - 0x200) >> 2) as usize;
                if idx < NUM_WORDS {
                    self.pending[idx] |= v;
                }
            }
            0x280..=0x2FC => {
                let idx = ((off - 0x280) >> 2) as usize;
                if idx < NUM_WORDS {
                    self.pending[idx] &= !v;
                }
            }
            0x300..=0x37C => {
                let idx = ((off - 0x300) >> 2) as usize;
                if idx < NUM_WORDS {
                    self.active[idx] |= v;
                }
            }
            0x380..=0x3FC => {
                let idx = ((off - 0x380) >> 2) as usize;
                if idx < NUM_WORDS {
                    self.active[idx] &= !v;
                }
            }
            0xC00..=0xCFC => {
                let idx = ((off - 0xC00) >> 2) as usize;
                if idx > 0 && idx < self.icfgr.len() {
                    self.icfgr[idx] = v;
                }
            }
            0xF00 => {
                // GICD_SGIR
                let intid = (v & 0xF) as usize;
                let filter = (v >> 24) & 0x3;
                let target_list = (v >> 16) & 0xFF;
                if filter == 2 || (filter == 0 && (target_list & 1) != 0) {
                    self.pending[0] |= 1u32 << intid;
                }
            }
            0xF10..=0xF1C => {
                let base = ((off - 0xF10) as usize) * 4;
                for i in 0..4 {
                    if ((v >> (i * 8)) & 0xFF) != 0 && base + i < 16 {
                        self.pending[0] &= !(1u32 << (base + i));
                    }
                }
            }
            0xF20..=0xF2C => {
                let base = ((off - 0xF20) as usize) * 4;
                for i in 0..4 {
                    if ((v >> (i * 8)) & 0xFF) != 0 && base + i < 16 {
                        self.pending[0] |= 1u32 << (base + i);
                    }
                }
            }
            _ => {}
        }
        self.recompute_irq();
    }

    pub fn read_cpu(&mut self, offset: u64) -> u64 {
        let val = match offset & !3 {
            0x000 => self.cpu_ctlr,
            0x004 => self.pmr,
            0x008 => self.bpr,
            0x00C => {
                // GICC_IAR
                let ack_ctl = (self.cpu_ctlr & GICC_CTLR_ACK_CTL) != 0;
                if self.fiq_en() && !ack_ctl {
                    match self.highest_pending(None) {
                        Some((id, prio, false)) => self.ack_intid(id, prio),
                        Some((_, _, true)) => GRP1_SPEC_INTID,
                        None => SPURIOUS_INTID,
                    }
                } else if let Some((id, prio, _)) = self.highest_pending(None) {
                    self.ack_intid(id, prio)
                } else {
                    SPURIOUS_INTID
                }
            }
            0x020 => {
                // GICC_AIAR (Group 1)
                if let Some((id, prio, _)) = self.highest_pending(Some(true)) {
                    self.ack_intid(id, prio)
                } else {
                    SPURIOUS_INTID
                }
            }
            0x014 => self.running_priority() as u32,
            0x018 => self
                .highest_pending(if self.fiq_en() { Some(false) } else { None })
                .map_or(SPURIOUS_INTID, |(id, _, _)| id),
            0x028 => self
                .highest_pending(Some(true))
                .map_or(SPURIOUS_INTID, |(id, _, _)| id),
            0x0FC => 0x0202_143B, // ARM GICv2 CPU interface
            _ => 0,
        };
        val as u64
    }

    pub fn write_cpu(&mut self, offset: u64, val: u64) {
        let v = val as u32;
        match offset & !3 {
            0x000 => {
                self.cpu_ctlr = v & 0x3FF;
                self.recompute_irq();
            }
            0x004 => {
                self.pmr = v & 0xFF;
                self.recompute_irq();
            }
            0x008 => self.bpr = v & 0x7,
            0x010 | 0x024 => {
                // GICC_EOIR / GICC_AEOIR
                let intid = v & 0x3FF;
                let eoi_mode = (self.cpu_ctlr & (1 << 9)) != 0;
                self.eoi_intid(intid, !eoi_mode);
            }
            0x1000 => {
                // GICC_DIR
                self.deactivate_intid(v & 0x3FF);
            }
            _ => {}
        }
    }

    // ---- GICv3 Redistributor (RD frame +0x00000, SGI/PPI frame +0x10000) ----

    pub fn read_redist(&self, offset: u64, size: usize) -> u64 {
        // RD_base frame: 0x00000..0x10000
        if offset < 0x10000 {
            if (0x0008..0x0010).contains(&offset) {
                // GICR_TYPER: Aff=0 (vCPU0), Last=1 (bit 4)
                let typer: u64 = 1 << 4;
                if size == 8 {
                    return typer;
                }
                let shift = ((offset & 7) * 8) as u32;
                let mask = if size == 4 { 0xFFFF_FFFF } else { (1u64 << (size * 8)) - 1 };
                return (typer >> shift) & mask;
            }
            let word = match offset & !3 {
                0x0000 => 0,           // GICR_CTLR
                0x0004 => 0x0200_043B, // GICR_IIDR
                0x0014 => self.gicr_waker,
                0xFFE0 => 0x90,
                0xFFE4 => 0xB4,
                0xFFE8 => 0x3B, // ArchRev = 3
                0xFFEC => 0x00,
                0xFFF0 => 0x0D,
                0xFFF4 => 0xF0,
                0xFFF8 => 0x05,
                0xFFFC => 0xB1,
                _ => 0,
            };
            let shift = ((offset & 3) * 8) as u32;
            let mask = match size {
                1 => 0xFF,
                2 => 0xFFFF,
                _ => 0xFFFF_FFFF,
            };
            return ((word >> shift) & mask) as u64;
        }

        // SGI_base frame: 0x10000..0x20000
        let sgi_off = offset - 0x10000;
        if (0x0400..0x0420).contains(&sgi_off) {
            let base = (sgi_off - 0x0400) as usize;
            let mut v = 0u64;
            for i in 0..size.min(4) {
                if base + i < 32 {
                    v |= (self.priority[base + i] as u64) << (i * 8);
                }
            }
            return v;
        }
        let word = match sgi_off & !3 {
            0x0080 => self.igroup[0],
            0x0100 | 0x0180 => self.enabled[0],
            0x0200 | 0x0280 => self.pending[0] | self.level[0],
            0x0300 | 0x0380 => self.active[0],
            0x0C00 => self.icfgr[0],
            0x0C04 => self.icfgr[1],
            0x0D00 => self.igrpmod0,
            _ => 0,
        };
        let shift = ((sgi_off & 3) * 8) as u32;
        let mask = match size {
            1 => 0xFF,
            2 => 0xFFFF,
            _ => 0xFFFF_FFFF,
        };
        ((word >> shift) & mask) as u64
    }

    pub fn write_redist(&mut self, offset: u64, size: usize, val: u64) {
        if offset < 0x10000 {
            if (offset & !3) == 0x0014 {
                // GICR_WAKER: bit 1 = ProcessorSleep; ChildrenAsleep (bit 2) mirrors it immediately
                let sleep = (val as u32) & (1 << 1);
                self.gicr_waker = sleep | (sleep << 1);
            }
            return;
        }

        let sgi_off = offset - 0x10000;
        if (0x0400..0x0420).contains(&sgi_off) {
            let base = (sgi_off - 0x0400) as usize;
            for i in 0..size.min(4) {
                if base + i < 32 {
                    self.priority[base + i] = ((val >> (i * 8)) & 0xFF) as u8;
                }
            }
            self.recompute_irq();
            return;
        }

        let v = val as u32;
        match sgi_off & !3 {
            0x0080 => self.igroup[0] = v,
            0x0100 => self.enabled[0] |= v,
            0x0180 => self.enabled[0] &= !v,
            0x0200 => self.pending[0] |= v,
            0x0280 => self.pending[0] &= !v,
            0x0300 => self.active[0] |= v,
            0x0380 => self.active[0] &= !v,
            0x0C04 => self.icfgr[1] = v,
            0x0D00 => self.igrpmod0 = v,
            _ => {}
        }
        self.recompute_irq();
    }

    // ---- GICv3 System Register CPU Interface (ICC_*_EL1) ----

    pub fn icc_sre(&self) -> u64 {
        0x7 // SRE | DFB | DIB
    }

    pub fn icc_pmr(&self) -> u64 {
        self.pmr as u64
    }

    pub fn write_icc_pmr(&mut self, val: u64) {
        self.pmr = (val as u32) & 0xFF;
        self.recompute_irq();
    }

    pub fn icc_igrpen0(&self) -> u64 {
        (self.cpu_ctlr & 1) as u64
    }

    pub fn write_icc_igrpen0(&mut self, val: u64) {
        if (val & 1) != 0 {
            self.cpu_ctlr |= 1;
        } else {
            self.cpu_ctlr &= !1;
        }
        self.recompute_irq();
    }

    pub fn icc_igrpen1(&self) -> u64 {
        ((self.cpu_ctlr >> 1) & 1) as u64
    }

    pub fn write_icc_igrpen1(&mut self, val: u64) {
        if (val & 1) != 0 {
            self.cpu_ctlr |= 2;
        } else {
            self.cpu_ctlr &= !2;
        }
        self.recompute_irq();
    }

    pub fn icc_iar0(&mut self) -> u64 {
        if let Some((id, prio, _)) = self.highest_pending(Some(false)) {
            self.ack_intid(id, prio) as u64
        } else {
            SPURIOUS_INTID as u64
        }
    }

    pub fn write_icc_eoir0(&mut self, val: u64) {
        let eoi_mode = (self.icc_ctlr & (1 << 1)) != 0;
        self.eoi_intid((val as u32) & 0x3FF, !eoi_mode);
    }

    pub fn icc_iar1(&mut self) -> u64 {
        if let Some((id, prio, _)) = self.highest_pending(Some(true)) {
            self.ack_intid(id, prio) as u64
        } else {
            SPURIOUS_INTID as u64
        }
    }

    pub fn write_icc_eoir1(&mut self, val: u64) {
        let eoi_mode = (self.icc_ctlr & (1 << 1)) != 0;
        self.eoi_intid((val as u32) & 0x3FF, !eoi_mode);
    }

    pub fn write_icc_dir(&mut self, val: u64) {
        self.deactivate_intid((val as u32) & 0x3FF);
    }

    pub fn icc_hppir0(&self) -> u64 {
        self.highest_pending(Some(false))
            .map_or(SPURIOUS_INTID, |(id, _, _)| id) as u64
    }

    pub fn icc_hppir1(&self) -> u64 {
        self.highest_pending(Some(true))
            .map_or(SPURIOUS_INTID, |(id, _, _)| id) as u64
    }

    pub fn icc_rpr(&self) -> u64 {
        self.running_priority() as u64
    }

    pub fn icc_ctlr(&self) -> u64 {
        self.icc_ctlr as u64
    }

    pub fn write_icc_ctlr(&mut self, val: u64) {
        self.icc_ctlr = (val as u32) & 0x7F;
    }

    pub fn icc_bpr0(&self) -> u64 {
        self.bpr as u64
    }

    pub fn write_icc_bpr0(&mut self, val: u64) {
        self.bpr = (val as u32) & 0x7;
    }

    pub fn icc_bpr1(&self) -> u64 {
        self.bpr1 as u64
    }

    pub fn write_icc_bpr1(&mut self, val: u64) {
        self.bpr1 = (val as u32) & 0x7;
    }

    pub fn write_icc_sgir(&mut self, val: u64) {
        let intid = ((val >> 24) & 0xF) as usize;
        let irm = (val >> 40) & 1;
        let target_list = val & 0xFFFF;
        // Single vCPU0 (Aff0=0, Aff1=0, Aff2=0, Aff3=0)
        if irm == 1 || (target_list & 1) != 0 {
            self.pending[0] |= 1u32 << intid;
            self.recompute_irq();
        }
    }

    pub fn snapshot(&self) -> GicSnapshot {
        GicSnapshot {
            version: self.version,
            dist_ctlr: self.dist_ctlr,
            cpu_ctlr: self.cpu_ctlr,
            pmr: self.pmr,
            bpr: self.bpr,
            bpr1: self.bpr1,
            icc_ctlr: self.icc_ctlr,
            gicr_waker: self.gicr_waker,
            igrpmod0: self.igrpmod0,
            igroup: self.igroup,
            enabled: self.enabled,
            pending: self.pending,
            level: self.level,
            active: self.active,
            priority: self.priority,
            target: self.target,
            irouter: self.irouter,
            icfgr: self.icfgr,
            active_prios: self.active_prios.clone(),
        }
    }

    pub fn restore(&mut self, snap: GicSnapshot) {
        self.version = snap.version;
        self.dist_ctlr = if self.version == GicVersion::V3 {
            (snap.dist_ctlr & 0x37) | GICD_CTLR_DS
        } else {
            snap.dist_ctlr & 0x3
        };
        self.cpu_ctlr = snap.cpu_ctlr & 0x3FF;
        self.pmr = snap.pmr & 0xFF;
        self.bpr = snap.bpr & 0x7;
        self.bpr1 = snap.bpr1 & 0x7;
        self.icc_ctlr = snap.icc_ctlr & 0x7F;
        let sleep = snap.gicr_waker & (1 << 1);
        self.gicr_waker = sleep | (sleep << 1);
        self.igrpmod0 = snap.igrpmod0;
        self.igroup = snap.igroup;
        self.enabled = snap.enabled;
        if self.version == GicVersion::V2 {
            self.enabled[0] |= 0x0000_FFFF;
        }
        self.pending = snap.pending;
        self.level = snap.level;
        self.active = snap.active;
        self.priority = snap.priority;
        self.target = snap.target;
        self.irouter = snap.irouter;
        self.icfgr = snap.icfgr;
        self.icfgr[0] = 0xAAAA_AAAA;
        self.active_prios = snap
            .active_prios
            .into_iter()
            .filter(|&(id, _)| (id as usize) < GIC_NUM_IRQS)
            .take(GIC_NUM_IRQS)
            .collect();
        self.recompute_irq();
    }
}
