use crate::cpu::{Cpu, PSTATE_A, PSTATE_D, PSTATE_F, PSTATE_I, PSTATE_PAN, PSTATE_SP_SEL};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ExceptionClass {
    Unknown = 0x00,
    FpSimdTrap = 0x07,
    SvcAArch64 = 0x15,
    MsrMrsTrap = 0x18,
    InsnAbortLower = 0x20,
    InsnAbortSame = 0x21,
    PcAlignment = 0x22,
    DataAbortLower = 0x24,
    DataAbortSame = 0x25,
    SpAlignment = 0x26,
    BrkAArch64 = 0x3C,
}

#[inline]
fn vector_base_offset(cpu: &Cpu) -> u64 {
    if cpu.current_el() == 0 {
        0x400 // Lower EL using AArch64
    } else if cpu.sp_sel() {
        0x200 // Current EL with SPx
    } else {
        0x000 // Current EL with SP0
    }
}

/// Deliver a synchronous exception to EL1.
pub fn take_sync_exception(cpu: &mut Cpu, ec: ExceptionClass, iss: u32, far: Option<u64>) {
    let vec_off = vector_base_offset(cpu);
    cpu.sys.spsr_el1 = cpu.pstate;
    // SVC sets ELR_EL1 to the instruction following SVC; faults set ELR_EL1 to the faulting PC.
    cpu.sys.elr_el1 = if ec == ExceptionClass::SvcAArch64 {
        cpu.pc.wrapping_add(4)
    } else {
        cpu.pc
    };
    let esr = ((ec as u64) << 26) | (1u64 << 25) | ((iss as u64) & 0x01FF_FFFF);
    cpu.sys.esr_el1 = esr;
    if let Some(f) = far {
        cpu.sys.far_el1 = f;
    }

    // Enter EL1h with DAIF masked; preserve NZCV.
    let nzcv = cpu.pstate & 0xF000_0000;
    let span = ((cpu.sys.sctlr_el1 >> 23) & 1) == 0;
    let pan_bit = if span { PSTATE_PAN } else { cpu.pstate & PSTATE_PAN };
    cpu.pstate = nzcv | pan_bit | PSTATE_D | PSTATE_A | PSTATE_I | PSTATE_F | (1 << 2) | PSTATE_SP_SEL;
    cpu.clear_exclusive();
    cpu.invalidate_fetch_cache();
    cpu.pc = cpu.sys.vbar_el1.wrapping_add(vec_off);
}

/// Deliver a physical IRQ exception to EL1.
pub fn take_irq(cpu: &mut Cpu) {
    let vec_off = vector_base_offset(cpu) + 0x080;
    cpu.sys.spsr_el1 = cpu.pstate;
    cpu.sys.elr_el1 = cpu.pc;

    let nzcv = cpu.pstate & 0xF000_0000;
    let span = ((cpu.sys.sctlr_el1 >> 23) & 1) == 0;
    let pan_bit = if span { PSTATE_PAN } else { cpu.pstate & PSTATE_PAN };
    cpu.pstate = nzcv | pan_bit | PSTATE_D | PSTATE_A | PSTATE_I | PSTATE_F | (1 << 2) | PSTATE_SP_SEL;
    cpu.clear_exclusive();
    cpu.invalidate_fetch_cache();
    cpu.pc = cpu.sys.vbar_el1.wrapping_add(vec_off);
}

/// Deliver a physical FIQ exception to EL1.
pub fn take_fiq(cpu: &mut Cpu) {
    let vec_off = vector_base_offset(cpu) + 0x100;
    cpu.sys.spsr_el1 = cpu.pstate;
    cpu.sys.elr_el1 = cpu.pc;

    let nzcv = cpu.pstate & 0xF000_0000;
    let span = ((cpu.sys.sctlr_el1 >> 23) & 1) == 0;
    let pan_bit = if span { PSTATE_PAN } else { cpu.pstate & PSTATE_PAN };
    cpu.pstate = nzcv | pan_bit | PSTATE_D | PSTATE_A | PSTATE_I | PSTATE_F | (1 << 2) | PSTATE_SP_SEL;
    cpu.clear_exclusive();
    cpu.invalidate_fetch_cache();
    cpu.pc = cpu.sys.vbar_el1.wrapping_add(vec_off);
}

/// Execute `ERET`: restore PSTATE from `SPSR_EL1` and branch to `ELR_EL1`.
pub fn eret(cpu: &mut Cpu) {
    if cpu.current_el() == 0 {
        take_sync_exception(cpu, ExceptionClass::Unknown, 0, None);
        return;
    }
    let spsr = cpu.sys.spsr_el1;
    let target_el = (spsr >> 2) & 0x3;
    let sp_sel = spsr & PSTATE_SP_SEL;
    // Clamp illegal return ELs above EL1 back to EL1h safely.
    let mode_bits = if target_el == 0 {
        0 // EL0t
    } else {
        (1 << 2) | sp_sel
    };
    let mask = 0xF000_0000 | PSTATE_PAN | PSTATE_D | PSTATE_A | PSTATE_I | PSTATE_F;
    cpu.pstate = (spsr & mask) | mode_bits;
    cpu.clear_exclusive();
    cpu.invalidate_fetch_cache();
    cpu.pc = cpu.sys.elr_el1;
}
