use crate::exception::{self, ExceptionClass};
use crate::mmu::{self, TlbEntry, TLB_SIZE};
use crate::sysreg::SysRegs;
use crate::timer::{GenericTimer, TimerSnapshot};
use crate::SystemBus;

pub const PSTATE_N: u64 = 1 << 31;
pub const PSTATE_Z: u64 = 1 << 30;
pub const PSTATE_C: u64 = 1 << 29;
pub const PSTATE_V: u64 = 1 << 28;
pub const PSTATE_PAN: u64 = 1 << 22;
pub const PSTATE_D: u64 = 1 << 9;
pub const PSTATE_A: u64 = 1 << 8;
pub const PSTATE_I: u64 = 1 << 7;
pub const PSTATE_F: u64 = 1 << 6;
pub const PSTATE_EL_MASK: u64 = 0x3 << 2;
pub const PSTATE_SP_SEL: u64 = 1 << 0;

/// EL1h with DAIF all masked (standard Linux/Darwin ARM64 boot state).
pub const PSTATE_EL1H_MASKED: u64 = PSTATE_D | PSTATE_A | PSTATE_I | PSTATE_F | (1 << 2) | PSTATE_SP_SEL;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExitReason {
    StepLimit,
    SystemOff,
    SystemReset,
    CpuOff,
    WfiIdle,
    UndefinedInstruction { pc: u64, insn: u32 },
    FaultLoop { pc: u64, esr: u64, far: u64 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepOutcome {
    pub executed: u64,
    pub reason: ExitReason,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExclusiveMonitor {
    pub valid: bool,
    pub pa_granule: u64,
}

/// Complete serializable architectural CPU state (excluding software TLB / fetch caches).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuSnapshot {
    pub x: [u64; 31],
    pub sp_el0: u64,
    pub sp_el1: u64,
    pub pc: u64,
    pub pstate: u64,
    pub v: [u128; 32],
    pub fpcr: u32,
    pub fpsr: u32,
    pub sys: SysRegs,
    pub timer: TimerSnapshot,
    pub excl: ExclusiveMonitor,
    pub insn_count: u64,
    pub halt_reason: Option<ExitReason>,
    pub wfi_waiting: bool,
    pub stop_on_undef: bool,
}

pub struct Cpu {
    /// General-purpose registers X0..X30.
    pub x: [u64; 31],
    /// Stack pointers: sp[0] = SP_EL0, sp[1] = SP_EL1.
    pub sp_el0: u64,
    pub sp_el1: u64,
    /// Program counter.
    pub pc: u64,
    /// PSTATE (NZCV, PAN, DAIF, EL, SPSel).
    pub pstate: u64,
    /// 128-bit SIMD/FP registers V0..V31 stored as little-endian u128.
    pub v: [u128; 32],
    /// Floating-point control and status registers.
    pub fpcr: u32,
    pub fpsr: u32,
    /// System registers.
    pub sys: SysRegs,
    /// ARM Generic Timer state.
    pub timer: GenericTimer,
    /// Local exclusive monitor for LDXR/STXR/LDXP/STXP.
    pub excl: ExclusiveMonitor,
    /// Direct-mapped software TLB (4 KiB granularity, supports 4 KiB / 16 KiB / 64 KiB walks).
    pub tlb: Box<[TlbEntry; TLB_SIZE]>,
    pub tlb_gen: u32,
    /// Single-page instruction fetch cache.
    pub fetch_va_page: u64,
    pub fetch_ram_off: usize,
    pub fetch_gen: u32,
    pub fetch_el: u8,
    /// Total executed instructions.
    pub insn_count: u64,
    /// Set by PSCI SYSTEM_OFF / SYSTEM_RESET / CPU_OFF.
    pub halt_reason: Option<ExitReason>,
    /// Set when executing WFI with no pending IRQ and no armed timer.
    pub wfi_waiting: bool,
    /// Optional trap-on-undefined mode (default false: delivers architectural undef exception).
    pub stop_on_undef: bool,
    /// Diagnostic counters for unknown sysregs / unimplemented opcodes.
    pub unknown_sysregs: Vec<(u32, bool, u64)>,
    pub undef_log: Vec<(u64, u32)>,
}

impl Default for Cpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Cpu {
    pub fn new() -> Self {
        Self {
            x: [0; 31],
            sp_el0: 0,
            sp_el1: 0,
            pc: 0,
            pstate: PSTATE_EL1H_MASKED,
            v: [0; 32],
            fpcr: 0,
            fpsr: 0,
            sys: SysRegs::new(),
            timer: GenericTimer::new(),
            excl: ExclusiveMonitor::default(),
            tlb: Box::new([TlbEntry::empty(); TLB_SIZE]),
            tlb_gen: 1,
            fetch_va_page: u64::MAX,
            fetch_ram_off: usize::MAX,
            fetch_gen: 0,
            fetch_el: 0xFF,
            insn_count: 0,
            halt_reason: None,
            wfi_waiting: false,
            stop_on_undef: false,
            unknown_sysregs: Vec::new(),
            undef_log: Vec::new(),
        }
    }

    /// Configure vCPU0 for standard ARM64 Linux/Darwin boot protocol.
    pub fn reset_boot(&mut self, entry_pc: u64, fdt_gpa: u64) {
        self.x = [0; 31];
        self.x[0] = fdt_gpa;
        self.sp_el0 = 0;
        self.sp_el1 = 0;
        self.pc = entry_pc;
        self.pstate = PSTATE_EL1H_MASKED;
        self.v = [0; 32];
        self.fpcr = 0;
        self.fpsr = 0;
        self.sys = SysRegs::new();
        self.timer = GenericTimer::new();
        self.excl = ExclusiveMonitor::default();
        self.flush_tlb_all();
        self.insn_count = 0;
        self.halt_reason = None;
        self.wfi_waiting = false;
    }

    #[inline(always)]
    pub fn current_el(&self) -> u8 {
        ((self.pstate >> 2) & 0x3) as u8
    }

    #[inline(always)]
    pub fn sp_sel(&self) -> bool {
        (self.pstate & PSTATE_SP_SEL) != 0
    }

    #[inline(always)]
    pub fn read_sp(&self) -> u64 {
        if self.current_el() == 0 || !self.sp_sel() {
            self.sp_el0
        } else {
            self.sp_el1
        }
    }

    #[inline(always)]
    pub fn write_sp(&mut self, val: u64) {
        if self.current_el() == 0 || !self.sp_sel() {
            self.sp_el0 = val;
        } else {
            self.sp_el1 = val;
        }
    }

    #[inline(always)]
    pub fn reg(&self, idx: u32) -> u64 {
        if idx == 31 {
            0
        } else {
            self.x[idx as usize]
        }
    }

    #[inline(always)]
    pub fn set_reg(&mut self, idx: u32, val: u64) {
        if idx < 31 {
            self.x[idx as usize] = val;
        }
    }

    #[inline(always)]
    pub fn reg_sp(&self, idx: u32) -> u64 {
        if idx == 31 {
            self.read_sp()
        } else {
            self.x[idx as usize]
        }
    }

    #[inline(always)]
    pub fn set_reg_sp(&mut self, idx: u32, val: u64) {
        if idx == 31 {
            self.write_sp(val);
        } else {
            self.x[idx as usize] = val;
        }
    }

    #[inline(always)]
    pub fn flag_n(&self) -> bool {
        (self.pstate & PSTATE_N) != 0
    }
    #[inline(always)]
    pub fn flag_z(&self) -> bool {
        (self.pstate & PSTATE_Z) != 0
    }
    #[inline(always)]
    pub fn flag_c(&self) -> bool {
        (self.pstate & PSTATE_C) != 0
    }
    #[inline(always)]
    pub fn flag_v(&self) -> bool {
        (self.pstate & PSTATE_V) != 0
    }

    #[inline(always)]
    pub fn set_nzcv(&mut self, n: bool, z: bool, c: bool, v: bool) {
        let mut flags = 0u64;
        if n {
            flags |= PSTATE_N;
        }
        if z {
            flags |= PSTATE_Z;
        }
        if c {
            flags |= PSTATE_C;
        }
        if v {
            flags |= PSTATE_V;
        }
        self.pstate = (self.pstate & !0xF000_0000) | flags;
    }

    #[inline(always)]
    pub fn eval_cond(&self, cond: u32) -> bool {
        let base = match cond >> 1 {
            0 => self.flag_z(),                                  // EQ / NE
            1 => self.flag_c(),                                  // CS / CC
            2 => self.flag_n(),                                  // MI / PL
            3 => self.flag_v(),                                  // VS / VC
            4 => self.flag_c() && !self.flag_z(),                // HI / LS
            5 => self.flag_n() == self.flag_v(),                 // GE / LT
            6 => !self.flag_z() && (self.flag_n() == self.flag_v()), // GT / LE
            _ => true,                                           // AL / NV
        };
        if (cond & 1) != 0 && (cond & 0xE) != 0xE {
            !base
        } else {
            base
        }
    }

    #[inline(always)]
    pub fn mmu_enabled(&self) -> bool {
        (self.sys.sctlr_el1 & 1) != 0
    }

    #[inline(always)]
    pub fn active_asid(&self) -> u16 {
        if (self.sys.tcr_el1 & (1 << 22)) != 0 {
            (self.sys.ttbr1_el1 >> 48) as u16
        } else {
            (self.sys.ttbr0_el1 >> 48) as u16
        }
    }

    #[inline]
    pub fn invalidate_fetch_cache(&mut self) {
        self.fetch_gen = 0;
        self.fetch_va_page = u64::MAX;
        self.fetch_ram_off = usize::MAX;
    }

    #[inline]
    pub fn flush_tlb_all(&mut self) {
        self.tlb_gen = self.tlb_gen.wrapping_add(1);
        if self.tlb_gen == 0 {
            for e in self.tlb.iter_mut() {
                *e = TlbEntry::empty();
            }
            self.tlb_gen = 1;
        }
        self.invalidate_fetch_cache();
    }

    #[inline]
    pub fn clear_exclusive(&mut self) {
        self.excl.valid = false;
    }

    #[inline]
    pub fn check_fp_trapped(&mut self) -> bool {
        let fpen = (self.sys.cpacr_el1 >> 20) & 3;
        let el = self.current_el();
        let trapped = match fpen {
            0 | 2 => true,
            1 => el == 0,
            _ => false,
        };
        if trapped {
            exception::take_sync_exception(self, ExceptionClass::FpSimdTrap, 0x01e0_0000, None);
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn record_unknown_sysreg(&mut self, key: u32, is_write: bool) {
        if self.unknown_sysregs.len() < 128
            && !self
                .unknown_sysregs
                .iter()
                .any(|&(k, w, _)| k == key && w == is_write)
        {
            self.unknown_sysregs.push((key, is_write, self.pc));
        }
    }

    #[inline]
    pub fn record_undef(&mut self, pc: u64, insn: u32) {
        if self.undef_log.len() < 64 && !self.undef_log.iter().any(|&(_, i)| i == insn) {
            self.undef_log.push((pc, insn));
        }
    }

    /// Execute up to `max_steps` instructions, updating timer/GIC periodically.
    pub fn step_batch<B: SystemBus>(&mut self, bus: &mut B, max_steps: u64) -> StepOutcome {
        if let Some(reason) = self.halt_reason.clone() {
            return StepOutcome {
                executed: 0,
                reason,
            };
        }

        let start_count = self.insn_count;
        let target_count = start_count.saturating_add(max_steps);
        let mut check_countdown: u32 = 1;

        while self.insn_count < target_count {
            if let Some(reason) = self.halt_reason.clone() {
                return StepOutcome {
                    executed: self.insn_count - start_count,
                    reason,
                };
            }

            check_countdown -= 1;
            if check_countdown == 0 {
                check_countdown = 64;
                self.timer.sync_to_gic(self.insn_count, bus.gic_mut());
                if bus.should_yield_batch() {
                    return StepOutcome {
                        executed: self.insn_count - start_count,
                        reason: ExitReason::StepLimit,
                    };
                }
                if self.wfi_waiting {
                    if bus.gic().has_pending_any()
                        || self.timer.fast_forward_wfi(self.insn_count, bus.gic_mut())
                    {
                        self.wfi_waiting = false;
                    } else {
                        return StepOutcome {
                            executed: self.insn_count - start_count,
                            reason: ExitReason::WfiIdle,
                        };
                    }
                }
                if (self.pstate & PSTATE_F) == 0 && bus.gic().has_pending_fiq() {
                    exception::take_fiq(self);
                } else if (self.pstate & PSTATE_I) == 0 && bus.gic().has_pending_irq() {
                    exception::take_irq(self);
                }
            }

            if self.wfi_waiting {
                check_countdown = 1;
                continue;
            }

            // Fast-path instruction fetch.
            let pc = self.pc;
            let insn = if (pc & !0xFFF) == self.fetch_va_page
                && self.fetch_gen == self.tlb_gen
                && self.fetch_el == self.current_el()
                && (pc & 3) == 0
            {
                let off = self.fetch_ram_off + (pc & 0xFFF) as usize;
                let r = bus.ram();
                u32::from_le_bytes([r[off], r[off + 1], r[off + 2], r[off + 3]])
            } else {
                match mmu::fetch_insn_slow(self, bus, pc) {
                    Some(w) => w,
                    None => {
                        self.insn_count += 1;
                        continue;
                    }
                }
            };

            self.insn_count += 1;
            crate::exec::execute_insn(self, bus, insn);

            if self.wfi_waiting {
                // Immediately check whether WFI can wake or fast-forward.
                check_countdown = 1;
            }
        }

        // Sync timer at end of batch so callers observing GIC see up-to-date PPIs.
        self.timer.sync_to_gic(self.insn_count, bus.gic_mut());

        StepOutcome {
            executed: self.insn_count - start_count,
            reason: ExitReason::StepLimit,
        }
    }

    pub fn snapshot(&self) -> CpuSnapshot {
        CpuSnapshot {
            x: self.x,
            sp_el0: self.sp_el0,
            sp_el1: self.sp_el1,
            pc: self.pc,
            pstate: self.pstate,
            v: self.v,
            fpcr: self.fpcr,
            fpsr: self.fpsr,
            sys: self.sys.clone(),
            timer: self.timer.snapshot(),
            excl: self.excl,
            insn_count: self.insn_count,
            halt_reason: self.halt_reason.clone(),
            wfi_waiting: self.wfi_waiting,
            stop_on_undef: self.stop_on_undef,
        }
    }

    pub fn restore(&mut self, snap: CpuSnapshot) {
        self.x = snap.x;
        self.sp_el0 = snap.sp_el0;
        self.sp_el1 = snap.sp_el1;
        self.pc = snap.pc;
        self.pstate = snap.pstate;
        self.v = snap.v;
        self.fpcr = snap.fpcr;
        self.fpsr = snap.fpsr;
        self.sys = snap.sys;
        self.timer.restore(snap.timer);
        self.excl = snap.excl;
        self.insn_count = snap.insn_count;
        self.halt_reason = snap.halt_reason;
        self.wfi_waiting = snap.wfi_waiting;
        self.stop_on_undef = snap.stop_on_undef;
        self.unknown_sysregs.clear();
        self.undef_log.clear();
        self.flush_tlb_all();
    }
}
