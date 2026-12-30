use crate::cpu::{Cpu, PSTATE_A, PSTATE_D, PSTATE_F, PSTATE_I, PSTATE_PAN, PSTATE_SP_SEL};
use crate::exception::{self, ExceptionClass};
use crate::mmu;
use crate::timer::TIMER_FREQ_HZ;
use crate::SystemBus;

#[inline(always)]
pub const fn sysreg_key(op0: u32, op1: u32, crn: u32, crm: u32, op2: u32) -> u32 {
    ((op0 & 0x3) << 14) | ((op1 & 0x7) << 11) | ((crn & 0xF) << 7) | ((crm & 0xF) << 3) | (op2 & 0x7)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SysRegs {
    pub sctlr_el1: u64,
    pub actlr_el1: u64,
    pub cpacr_el1: u64,
    pub ttbr0_el1: u64,
    pub ttbr1_el1: u64,
    pub tcr_el1: u64,
    pub mair_el1: u64,
    pub amair_el1: u64,
    pub vbar_el1: u64,
    pub esr_el1: u64,
    pub far_el1: u64,
    pub elr_el1: u64,
    pub spsr_el1: u64,
    pub par_el1: u64,
    pub afsr0_el1: u64,
    pub afsr1_el1: u64,
    pub contextidr_el1: u64,
    pub tpidr_el0: u64,
    pub tpidrro_el0: u64,
    pub tpidr_el1: u64,
    pub csselr_el1: u64,
    pub cntkctl_el1: u64,
    pub mpidr_el1: u64,
    pub midr_el1: u64,
    // Debug / PMU / misc EL1 registers stored cleanly
    pub mdscr_el1: u64,
    pub osdlr_el1: u64,
    pub oslsr_el1: u64,
    pub dbgprcr_el1: u64,
    pub dbgclaim: u64,
    pub dbgbvr: [u64; 16],
    pub dbgbcr: [u64; 16],
    pub dbgwvr: [u64; 16],
    pub dbgwcr: [u64; 16],
    pub pmcr_el0: u64,
    pub pmcnten: u64,
    pub pmovs: u64,
    pub pmselr_el0: u64,
    pub pmuserenr_el0: u64,
    pub pminten: u64,
    pub pmccfiltr_el0: u64,
    pub uao: u64,
    pub dit: u64,
    pub ssbs: u64,
    pub tco: u64,
    // Pointer authentication key registers (stored for EL1 context switches;
    // direct PAuth pass-through keeps ID_AA64ISAR1_EL1.{APA,API,GPA,GPI}=0).
    pub apia_key_lo: u64,
    pub apia_key_hi: u64,
    pub apib_key_lo: u64,
    pub apib_key_hi: u64,
    pub apda_key_lo: u64,
    pub apda_key_hi: u64,
    pub apdb_key_lo: u64,
    pub apdb_key_hi: u64,
    pub apga_key_lo: u64,
    pub apga_key_hi: u64,
}

impl Default for SysRegs {
    fn default() -> Self {
        Self::new()
    }
}

impl SysRegs {
    pub fn new() -> Self {
        Self {
            // Standard ARMv8-A EL1 reset RES1 bits; MMU disabled (M=0).
            sctlr_el1: 0x30D0_0800,
            actlr_el1: 0,
            // Enable FP/AdvSIMD at EL1 and EL0 on boot; XNU overwrites during early init.
            cpacr_el1: 0x0030_0000,
            ttbr0_el1: 0,
            ttbr1_el1: 0,
            tcr_el1: 0,
            mair_el1: 0,
            amair_el1: 0,
            vbar_el1: 0,
            esr_el1: 0,
            far_el1: 0,
            elr_el1: 0,
            spsr_el1: 0,
            par_el1: 0,
            afsr0_el1: 0,
            afsr1_el1: 0,
            contextidr_el1: 0,
            tpidr_el0: 0,
            tpidrro_el0: 0,
            tpidr_el1: 0,
            csselr_el1: 0,
            cntkctl_el1: 0,
            mpidr_el1: 0x8000_0000,
            midr_el1: 0x410F_D083, // ARM Cortex-A72 r0p3
            mdscr_el1: 0,
            osdlr_el1: 0,
            oslsr_el1: 0x08, // OS Lock implemented, unlocked
            dbgprcr_el1: 0,
            dbgclaim: 0,
            dbgbvr: [0; 16],
            dbgbcr: [0; 16],
            dbgwvr: [0; 16],
            dbgwcr: [0; 16],
            pmcr_el0: 0,
            pmcnten: 0,
            pmovs: 0,
            pmselr_el0: 0,
            pmuserenr_el0: 0,
            pminten: 0,
            pmccfiltr_el0: 0,
            uao: 0,
            dit: 0,
            ssbs: 0,
            tco: 0,
            apia_key_lo: 0,
            apia_key_hi: 0,
            apib_key_lo: 0,
            apib_key_hi: 0,
            apda_key_lo: 0,
            apda_key_hi: 0,
            apdb_key_lo: 0,
            apdb_key_hi: 0,
            apga_key_lo: 0,
            apga_key_hi: 0,
        }
    }
}

// Well-known ARMv8-A system register encodings
const MIDR_EL1: u32 = sysreg_key(3, 0, 0, 0, 0);
const MPIDR_EL1: u32 = sysreg_key(3, 0, 0, 0, 5);
const REVIDR_EL1: u32 = sysreg_key(3, 0, 0, 0, 6);
const ID_AA64PFR0_EL1: u32 = sysreg_key(3, 0, 0, 4, 0);
const ID_AA64PFR1_EL1: u32 = sysreg_key(3, 0, 0, 4, 1);
const ID_AA64PFR2_EL1: u32 = sysreg_key(3, 0, 0, 4, 2);
const ID_AA64ZFR0_EL1: u32 = sysreg_key(3, 0, 0, 4, 4);
const ID_AA64SMFR0_EL1: u32 = sysreg_key(3, 0, 0, 4, 5);
const ID_AA64FPFR0_EL1: u32 = sysreg_key(3, 0, 0, 4, 7);
const ID_AA64DFR0_EL1: u32 = sysreg_key(3, 0, 0, 5, 0);
const ID_AA64DFR1_EL1: u32 = sysreg_key(3, 0, 0, 5, 1);
const ID_AA64AFR0_EL1: u32 = sysreg_key(3, 0, 0, 5, 4);
const ID_AA64AFR1_EL1: u32 = sysreg_key(3, 0, 0, 5, 5);
const ID_AA64ISAR0_EL1: u32 = sysreg_key(3, 0, 0, 6, 0);
const ID_AA64ISAR1_EL1: u32 = sysreg_key(3, 0, 0, 6, 1);
const ID_AA64ISAR2_EL1: u32 = sysreg_key(3, 0, 0, 6, 2);
const ID_AA64ISAR3_EL1: u32 = sysreg_key(3, 0, 0, 6, 3);
const ID_AA64MMFR0_EL1: u32 = sysreg_key(3, 0, 0, 7, 0);
const ID_AA64MMFR1_EL1: u32 = sysreg_key(3, 0, 0, 7, 1);
const ID_AA64MMFR2_EL1: u32 = sysreg_key(3, 0, 0, 7, 2);
const ID_AA64MMFR3_EL1: u32 = sysreg_key(3, 0, 0, 7, 3);
const ID_AA64MMFR4_EL1: u32 = sysreg_key(3, 0, 0, 7, 4);
const MVFR0_EL1: u32 = sysreg_key(3, 0, 0, 3, 0);
const MVFR1_EL1: u32 = sysreg_key(3, 0, 0, 3, 1);
const MVFR2_EL1: u32 = sysreg_key(3, 0, 0, 3, 2);

const CCSIDR_EL1: u32 = sysreg_key(3, 1, 0, 0, 0);
const CLIDR_EL1: u32 = sysreg_key(3, 1, 0, 0, 1);
const AIDR_EL1: u32 = sysreg_key(3, 1, 0, 0, 7);
const CSSELR_EL1: u32 = sysreg_key(3, 2, 0, 0, 0);
const CTR_EL0: u32 = sysreg_key(3, 3, 0, 0, 1);
const DCZID_EL0: u32 = sysreg_key(3, 3, 0, 0, 7);

const SCTLR_EL1: u32 = sysreg_key(3, 0, 1, 0, 0);
const ACTLR_EL1: u32 = sysreg_key(3, 0, 1, 0, 1);
const CPACR_EL1: u32 = sysreg_key(3, 0, 1, 0, 2);

const TTBR0_EL1: u32 = sysreg_key(3, 0, 2, 0, 0);
const TTBR1_EL1: u32 = sysreg_key(3, 0, 2, 0, 1);
const TCR_EL1: u32 = sysreg_key(3, 0, 2, 0, 2);
const APIAKEYLO_EL1: u32 = sysreg_key(3, 0, 2, 1, 0);
const APIAKEYHI_EL1: u32 = sysreg_key(3, 0, 2, 1, 1);
const APIBKEYLO_EL1: u32 = sysreg_key(3, 0, 2, 1, 2);
const APIBKEYHI_EL1: u32 = sysreg_key(3, 0, 2, 1, 3);
const APDAKEYLO_EL1: u32 = sysreg_key(3, 0, 2, 2, 0);
const APDAKEYHI_EL1: u32 = sysreg_key(3, 0, 2, 2, 1);
const APDBKEYLO_EL1: u32 = sysreg_key(3, 0, 2, 2, 2);
const APDBKEYHI_EL1: u32 = sysreg_key(3, 0, 2, 2, 3);
const APGAKEYLO_EL1: u32 = sysreg_key(3, 0, 2, 3, 0);
const APGAKEYHI_EL1: u32 = sysreg_key(3, 0, 2, 3, 1);

const SPSR_EL1: u32 = sysreg_key(3, 0, 4, 0, 0);
const ELR_EL1: u32 = sysreg_key(3, 0, 4, 0, 1);
const SP_EL0: u32 = sysreg_key(3, 0, 4, 1, 0);
const SPSEL: u32 = sysreg_key(3, 0, 4, 2, 0);
const CURRENTEL: u32 = sysreg_key(3, 0, 4, 2, 2);
const PAN: u32 = sysreg_key(3, 0, 4, 2, 3);
const UAO: u32 = sysreg_key(3, 0, 4, 2, 4);

const NZCV: u32 = sysreg_key(3, 3, 4, 2, 0);
const DAIF: u32 = sysreg_key(3, 3, 4, 2, 1);
const DIT: u32 = sysreg_key(3, 3, 4, 2, 5);
const SSBS: u32 = sysreg_key(3, 3, 4, 2, 6);
const TCO: u32 = sysreg_key(3, 3, 4, 2, 7);
const FPCR: u32 = sysreg_key(3, 3, 4, 4, 0);
const FPSR: u32 = sysreg_key(3, 3, 4, 4, 1);

const AFSR0_EL1: u32 = sysreg_key(3, 0, 5, 1, 0);
const AFSR1_EL1: u32 = sysreg_key(3, 0, 5, 1, 1);
const ESR_EL1: u32 = sysreg_key(3, 0, 5, 2, 0);
const FAR_EL1: u32 = sysreg_key(3, 0, 6, 0, 0);
const PAR_EL1: u32 = sysreg_key(3, 0, 7, 4, 0);

const MAIR_EL1: u32 = sysreg_key(3, 0, 10, 2, 0);
const AMAIR_EL1: u32 = sysreg_key(3, 0, 10, 3, 0);

const VBAR_EL1: u32 = sysreg_key(3, 0, 12, 0, 0);
const ISR_EL1: u32 = sysreg_key(3, 0, 12, 1, 0);

const CONTEXTIDR_EL1: u32 = sysreg_key(3, 0, 13, 0, 1);
const TPIDR_EL1: u32 = sysreg_key(3, 0, 13, 0, 4);
const TPIDR_EL0: u32 = sysreg_key(3, 3, 13, 0, 2);
const TPIDRRO_EL0: u32 = sysreg_key(3, 3, 13, 0, 3);

const CNTKCTL_EL1: u32 = sysreg_key(3, 0, 14, 1, 0);
const CNTFRQ_EL0: u32 = sysreg_key(3, 3, 14, 0, 0);
const CNTPCT_EL0: u32 = sysreg_key(3, 3, 14, 0, 1);
const CNTVCT_EL0: u32 = sysreg_key(3, 3, 14, 0, 2);
const CNTPCTSS_EL0: u32 = sysreg_key(3, 3, 14, 0, 5);
const CNTVCTSS_EL0: u32 = sysreg_key(3, 3, 14, 0, 6);
const CNTP_TVAL_EL0: u32 = sysreg_key(3, 3, 14, 2, 0);
const CNTP_CTL_EL0: u32 = sysreg_key(3, 3, 14, 2, 1);
const CNTP_CVAL_EL0: u32 = sysreg_key(3, 3, 14, 2, 2);
const CNTV_TVAL_EL0: u32 = sysreg_key(3, 3, 14, 3, 0);
const CNTV_CTL_EL0: u32 = sysreg_key(3, 3, 14, 3, 1);
const CNTV_CVAL_EL0: u32 = sysreg_key(3, 3, 14, 3, 2);

// Debug / OS Lock
const MDSCR_EL1: u32 = sysreg_key(2, 0, 0, 2, 2);
const OSLAR_EL1: u32 = sysreg_key(2, 0, 1, 0, 4);
const OSLSR_EL1: u32 = sysreg_key(2, 0, 1, 1, 4);
const OSDLR_EL1: u32 = sysreg_key(2, 0, 1, 3, 4);
const DBGPRCR_EL1: u32 = sysreg_key(2, 0, 1, 4, 4);
const DBGCLAIMSET_EL1: u32 = sysreg_key(2, 0, 7, 8, 6);
const DBGCLAIMCLR_EL1: u32 = sysreg_key(2, 0, 7, 9, 6);
const MDCCSR_EL0: u32 = sysreg_key(2, 3, 0, 1, 0);
const MDCCINT_EL1: u32 = sysreg_key(2, 0, 0, 2, 0);

// PMU
const PMCR_EL0: u32 = sysreg_key(3, 3, 9, 12, 0);
const PMCNTENSET_EL0: u32 = sysreg_key(3, 3, 9, 12, 1);
const PMCNTENCLR_EL0: u32 = sysreg_key(3, 3, 9, 12, 2);
const PMOVSCLR_EL0: u32 = sysreg_key(3, 3, 9, 12, 3);
const PMSELR_EL0: u32 = sysreg_key(3, 3, 9, 12, 5);
const PMCEID0_EL0: u32 = sysreg_key(3, 3, 9, 12, 6);
const PMCEID1_EL0: u32 = sysreg_key(3, 3, 9, 12, 7);
const PMCCNTR_EL0: u32 = sysreg_key(3, 3, 9, 13, 0);
const PMUSERENR_EL0: u32 = sysreg_key(3, 3, 9, 14, 0);
const PMOVSSET_EL0: u32 = sysreg_key(3, 3, 9, 14, 3);
const PMINTENSET_EL1: u32 = sysreg_key(3, 0, 9, 14, 1);
const PMINTENCLR_EL1: u32 = sysreg_key(3, 0, 9, 14, 2);
const PMCCFILTR_EL0: u32 = sysreg_key(3, 3, 14, 15, 7);

// GICv3 CPU Interface (ICC_*_EL1)
const ICC_PMR_EL1: u32 = sysreg_key(3, 0, 4, 6, 0);
const ICC_IAR0_EL1: u32 = sysreg_key(3, 0, 12, 8, 0);
const ICC_EOIR0_EL1: u32 = sysreg_key(3, 0, 12, 8, 1);
const ICC_HPPIR0_EL1: u32 = sysreg_key(3, 0, 12, 8, 2);
const ICC_BPR0_EL1: u32 = sysreg_key(3, 0, 12, 8, 3);
const ICC_DIR_EL1: u32 = sysreg_key(3, 0, 12, 11, 1);
const ICC_RPR_EL1: u32 = sysreg_key(3, 0, 12, 11, 3);
const ICC_SGI1R_EL1: u32 = sysreg_key(3, 0, 12, 11, 5);
const ICC_SGI0R_EL1: u32 = sysreg_key(3, 0, 12, 11, 7);
const ICC_IAR1_EL1: u32 = sysreg_key(3, 0, 12, 12, 0);
const ICC_EOIR1_EL1: u32 = sysreg_key(3, 0, 12, 12, 1);
const ICC_HPPIR1_EL1: u32 = sysreg_key(3, 0, 12, 12, 2);
const ICC_BPR1_EL1: u32 = sysreg_key(3, 0, 12, 12, 3);
const ICC_CTLR_EL1: u32 = sysreg_key(3, 0, 12, 12, 4);
const ICC_SRE_EL1: u32 = sysreg_key(3, 0, 12, 12, 5);
const ICC_IGRPEN0_EL1: u32 = sysreg_key(3, 0, 12, 12, 6);
const ICC_IGRPEN1_EL1: u32 = sysreg_key(3, 0, 12, 12, 7);

fn el0_can_read(op0: u32, op1: u32, crn: u32, crm: u32, op2: u32) -> bool {
    let key = sysreg_key(op0, op1, crn, crm, op2);
    matches!(
        key,
        CTR_EL0
            | DCZID_EL0
            | NZCV
            | DIT
            | SSBS
            | TCO
            | FPCR
            | FPSR
            | TPIDR_EL0
            | TPIDRRO_EL0
            | CNTFRQ_EL0
            | CNTPCT_EL0
            | CNTVCT_EL0
            | CNTPCTSS_EL0
            | CNTVCTSS_EL0
            | PMCCNTR_EL0
            | PMCR_EL0
    )
}

fn el0_can_write(op0: u32, op1: u32, crn: u32, crm: u32, op2: u32) -> bool {
    let key = sysreg_key(op0, op1, crn, crm, op2);
    matches!(key, NZCV | DIT | SSBS | TCO | FPCR | FPSR | TPIDR_EL0)
}

#[allow(clippy::too_many_arguments)]
fn trap_sysreg(cpu: &mut Cpu, op0: u32, op1: u32, crn: u32, crm: u32, op2: u32, rt: u32, is_read: bool) {
    let iss = ((op0 & 3) << 20)
        | ((op2 & 7) << 17)
        | ((op1 & 7) << 14)
        | ((crn & 0xF) << 10)
        | ((rt & 0x1F) << 5)
        | ((crm & 0xF) << 1)
        | u32::from(is_read);
    exception::take_sync_exception(cpu, ExceptionClass::MsrMrsTrap, iss, None);
}

#[allow(clippy::too_many_arguments)]
pub fn mrs<B: SystemBus>(
    cpu: &mut Cpu,
    bus: &mut B,
    op0: u32,
    op1: u32,
    crn: u32,
    crm: u32,
    op2: u32,
    rt: u32,
) {
    if cpu.current_el() == 0 && !el0_can_read(op0, op1, crn, crm, op2) {
        trap_sysreg(cpu, op0, op1, crn, crm, op2, rt, true);
        return;
    }

    let key = sysreg_key(op0, op1, crn, crm, op2);

    // Check FP trap for FPCR/FPSR
    if (key == FPCR || key == FPSR) && cpu.check_fp_trapped() {
        return;
    }

    let val: u64 = match key {
        MIDR_EL1 => cpu.sys.midr_el1,
        MPIDR_EL1 => cpu.sys.mpidr_el1,
        REVIDR_EL1 => 0,
        // EL0=AArch64 (1), EL1=AArch64 (1), FP=1 (FP16), AdvSIMD=1 (FP16), GIC=0/1, DIT=1
        ID_AA64PFR0_EL1 => {
            let base: u64 = 0x0001_0000_0011_0011;
            if bus.gic_is_v3() {
                base | 0x0000_0000_0100_0000
            } else {
                base
            }
        }
        // BT=1 (BTI), SSBS=2
        ID_AA64PFR1_EL1 => 0x0000_0000_0000_0021,
        ID_AA64PFR2_EL1 | ID_AA64ZFR0_EL1 | ID_AA64SMFR0_EL1 | ID_AA64FPFR0_EL1 => 0,
        // DebugVer=6 (ARMv8), BRPs=1 (2), WRPs=1 (2), PMUVer=0
        ID_AA64DFR0_EL1 => 0x0000_0000_0010_1006,
        ID_AA64DFR1_EL1 | ID_AA64AFR0_EL1 | ID_AA64AFR1_EL1 => 0,
        // AES=2 (+PMULL), SHA1=1, SHA2=2 (+SHA512), CRC32=1, Atomic=2 (LSE),
        // RDM=1, SHA3=1, DP=1 (DotProd), TS=2 (FlagM+FlagM2)
        ID_AA64ISAR0_EL1 => 0x0020_1001_1021_2120,
        // Direct PAuth pass-through: APA=0, API=0, GPA=0, GPI=0.
        // JSCVT=1, FCMA=1, LRCPC=2, FRINTTS=1, SB=1.
        ID_AA64ISAR1_EL1 => 0x0000_0011_0021_1000,
        ID_AA64ISAR2_EL1 | ID_AA64ISAR3_EL1 => 0,
        // PARange=2 (40-bit), ASIDBits=2 (16-bit), TGran16=1, TGran64=0, TGran4=0, ECV=1
        ID_AA64MMFR0_EL1 => 0x1000_0000_0010_0022,
        // PAN=1
        ID_AA64MMFR1_EL1 => 0x0000_0000_0010_0000,
        ID_AA64MMFR2_EL1 | ID_AA64MMFR3_EL1 | ID_AA64MMFR4_EL1 => 0,
        MVFR0_EL1 => 0x1011_0222,
        MVFR1_EL1 => 0x1211_1111,
        MVFR2_EL1 => 0x0000_0043,
        // 32-bit ID registers (RAZ)
        k if op0 == 3 && op1 == 0 && crn == 0 && (1..=3).contains(&crm) => {
            let _ = k;
            0
        }
        // Cache IDs: 64-byte line size
        CCSIDR_EL1 => {
            // LineSize = 2 (64 bytes), Associativity = 3 (4-way), NumSets = 127 (32 KiB)
            (127 << 13) | (3 << 3) | 2
        }
        CLIDR_EL1 => 0x0A20_0023,
        AIDR_EL1 => 0,
        CSSELR_EL1 => cpu.sys.csselr_el1,
        CTR_EL0 => 0x8444_C004,
        DCZID_EL0 => 0x4, // 64-byte DC ZVA (2^(4+2) = 64)

        SCTLR_EL1 => cpu.sys.sctlr_el1,
        ACTLR_EL1 => cpu.sys.actlr_el1,
        CPACR_EL1 => cpu.sys.cpacr_el1,
        TTBR0_EL1 => cpu.sys.ttbr0_el1,
        TTBR1_EL1 => cpu.sys.ttbr1_el1,
        TCR_EL1 => cpu.sys.tcr_el1,
        APIAKEYLO_EL1 => cpu.sys.apia_key_lo,
        APIAKEYHI_EL1 => cpu.sys.apia_key_hi,
        APIBKEYLO_EL1 => cpu.sys.apib_key_lo,
        APIBKEYHI_EL1 => cpu.sys.apib_key_hi,
        APDAKEYLO_EL1 => cpu.sys.apda_key_lo,
        APDAKEYHI_EL1 => cpu.sys.apda_key_hi,
        APDBKEYLO_EL1 => cpu.sys.apdb_key_lo,
        APDBKEYHI_EL1 => cpu.sys.apdb_key_hi,
        APGAKEYLO_EL1 => cpu.sys.apga_key_lo,
        APGAKEYHI_EL1 => cpu.sys.apga_key_hi,

        SPSR_EL1 => cpu.sys.spsr_el1,
        ELR_EL1 => cpu.sys.elr_el1,
        SP_EL0 => cpu.sp_el0,
        SPSEL => u64::from(cpu.sp_sel()),
        CURRENTEL => (cpu.current_el() as u64) << 2,
        PAN => u64::from((cpu.pstate & PSTATE_PAN) != 0) << 22,
        UAO => cpu.sys.uao,

        NZCV => cpu.pstate & 0xF000_0000,
        DAIF => cpu.pstate & (PSTATE_D | PSTATE_A | PSTATE_I | PSTATE_F),
        DIT => cpu.sys.dit,
        SSBS => cpu.sys.ssbs,
        TCO => cpu.sys.tco,
        FPCR => cpu.fpcr as u64,
        FPSR => cpu.fpsr as u64,

        AFSR0_EL1 => cpu.sys.afsr0_el1,
        AFSR1_EL1 => cpu.sys.afsr1_el1,
        ESR_EL1 => cpu.sys.esr_el1,
        FAR_EL1 => cpu.sys.far_el1,
        PAR_EL1 => cpu.sys.par_el1,

        MAIR_EL1 => cpu.sys.mair_el1,
        AMAIR_EL1 => cpu.sys.amair_el1,
        VBAR_EL1 => cpu.sys.vbar_el1,
        ISR_EL1 => {
            bus.sync_timer_to_gic(cpu);
            let mut v = 0u64;
            if bus.has_pending_irq() {
                v |= 1 << 7;
            }
            if bus.has_pending_fiq() {
                v |= 1 << 6;
            }
            v
        }
        CONTEXTIDR_EL1 => cpu.sys.contextidr_el1,
        TPIDR_EL1 => cpu.sys.tpidr_el1,
        TPIDR_EL0 => cpu.sys.tpidr_el0,
        TPIDRRO_EL0 => cpu.sys.tpidrro_el0,

        CNTKCTL_EL1 => cpu.sys.cntkctl_el1,
        CNTFRQ_EL0 => TIMER_FREQ_HZ,
        CNTPCT_EL0 | CNTVCT_EL0 | CNTPCTSS_EL0 | CNTVCTSS_EL0 => bus.read_counter(cpu),
        CNTP_TVAL_EL0 => cpu.timer.phys_tval_at(bus.read_counter(cpu)),
        CNTP_CTL_EL0 => cpu.timer.phys_ctl_at(bus.read_counter(cpu)),
        CNTP_CVAL_EL0 => cpu.timer.phys_cval(),
        CNTV_TVAL_EL0 => cpu.timer.virt_tval_at(bus.read_counter(cpu)),
        CNTV_CTL_EL0 => cpu.timer.virt_ctl_at(bus.read_counter(cpu)),
        CNTV_CVAL_EL0 => cpu.timer.virt_cval(),

        MDSCR_EL1 => cpu.sys.mdscr_el1,
        OSLSR_EL1 => cpu.sys.oslsr_el1,
        OSDLR_EL1 => cpu.sys.osdlr_el1,
        DBGPRCR_EL1 => cpu.sys.dbgprcr_el1,
        DBGCLAIMSET_EL1 | DBGCLAIMCLR_EL1 => cpu.sys.dbgclaim,
        MDCCSR_EL0 => 0,
        MDCCINT_EL1 => 0,

        PMCR_EL0 => cpu.sys.pmcr_el0,
        PMCNTENSET_EL0 | PMCNTENCLR_EL0 => cpu.sys.pmcnten,
        PMOVSCLR_EL0 | PMOVSSET_EL0 => cpu.sys.pmovs,
        PMSELR_EL0 => cpu.sys.pmselr_el0,
        PMCEID0_EL0 | PMCEID1_EL0 => 0,
        PMCCNTR_EL0 => cpu.insn_count,
        PMUSERENR_EL0 => cpu.sys.pmuserenr_el0,
        PMINTENSET_EL1 | PMINTENCLR_EL1 => cpu.sys.pminten,
        PMCCFILTR_EL0 => cpu.sys.pmccfiltr_el0,

        ICC_PMR_EL1 => bus.icc_pmr(),
        ICC_IAR0_EL1 => bus.icc_iar0(),
        ICC_HPPIR0_EL1 => bus.icc_hppir0(),
        ICC_BPR0_EL1 => bus.icc_bpr0(),
        ICC_RPR_EL1 => bus.icc_rpr(),
        ICC_IAR1_EL1 => bus.icc_iar1(),
        ICC_HPPIR1_EL1 => bus.icc_hppir1(),
        ICC_BPR1_EL1 => bus.icc_bpr1(),
        ICC_CTLR_EL1 => bus.icc_ctlr(),
        ICC_SRE_EL1 => bus.icc_sre(),
        ICC_IGRPEN0_EL1 => bus.icc_igrpen0(),
        ICC_IGRPEN1_EL1 => bus.icc_igrpen1(),

        _ => {
            // Debug breakpoint/watchpoint arrays: op0=2, op1=0, crn=0, crm=0..15, op2=4..7
            if op0 == 2 && op1 == 0 && crn == 0 {
                match op2 {
                    4 => cpu.sys.dbgbvr[crm as usize],
                    5 => cpu.sys.dbgbcr[crm as usize],
                    6 => cpu.sys.dbgwvr[crm as usize],
                    7 => cpu.sys.dbgwcr[crm as usize],
                    _ => {
                        cpu.record_unknown_sysreg(key, false);
                        0
                    }
                }
            } else {
                cpu.record_unknown_sysreg(key, false);
                0
            }
        }
    };

    cpu.set_reg(rt, val);
    cpu.pc = cpu.pc.wrapping_add(4);
}

#[allow(clippy::too_many_arguments)]
pub fn msr<B: SystemBus>(
    cpu: &mut Cpu,
    bus: &mut B,
    op0: u32,
    op1: u32,
    crn: u32,
    crm: u32,
    op2: u32,
    rt: u32,
) {
    if cpu.current_el() == 0 && !el0_can_write(op0, op1, crn, crm, op2) {
        trap_sysreg(cpu, op0, op1, crn, crm, op2, rt, false);
        return;
    }

    let key = sysreg_key(op0, op1, crn, crm, op2);

    if (key == FPCR || key == FPSR) && cpu.check_fp_trapped() {
        return;
    }

    let val = cpu.reg(rt);
    match key {
        SCTLR_EL1 => {
            let old = cpu.sys.sctlr_el1;
            cpu.sys.sctlr_el1 = val;
            if ((old ^ val) & ((1 << 0) | (1 << 19))) != 0 {
                // M or WXN changed
                cpu.flush_tlb_all();
            }
        }
        ACTLR_EL1 => cpu.sys.actlr_el1 = val,
        CPACR_EL1 => cpu.sys.cpacr_el1 = val,
        TTBR0_EL1 => {
            let old = cpu.sys.ttbr0_el1;
            cpu.sys.ttbr0_el1 = val;
            if old != val {
                cpu.switch_ttbr0(old, val);
            }
        }
        TTBR1_EL1 => {
            if cpu.sys.ttbr1_el1 != val {
                cpu.sys.ttbr1_el1 = val;
                cpu.flush_tlb_all();
            }
        }
        TCR_EL1 => {
            if cpu.sys.tcr_el1 != val {
                cpu.sys.tcr_el1 = val;
                cpu.update_tlb_granule();
                cpu.flush_tlb_all();
            }
        }
        APIAKEYLO_EL1 => cpu.sys.apia_key_lo = val,
        APIAKEYHI_EL1 => cpu.sys.apia_key_hi = val,
        APIBKEYLO_EL1 => cpu.sys.apib_key_lo = val,
        APIBKEYHI_EL1 => cpu.sys.apib_key_hi = val,
        APDAKEYLO_EL1 => cpu.sys.apda_key_lo = val,
        APDAKEYHI_EL1 => cpu.sys.apda_key_hi = val,
        APDBKEYLO_EL1 => cpu.sys.apdb_key_lo = val,
        APDBKEYHI_EL1 => cpu.sys.apdb_key_hi = val,
        APGAKEYLO_EL1 => cpu.sys.apga_key_lo = val,
        APGAKEYHI_EL1 => cpu.sys.apga_key_hi = val,
        CSSELR_EL1 => cpu.sys.csselr_el1 = val & 0xF,
        SPSR_EL1 => cpu.sys.spsr_el1 = val,
        ELR_EL1 => cpu.sys.elr_el1 = val,
        SP_EL0 => cpu.sp_el0 = val,
        SPSEL => {
            if (val & 1) != 0 {
                cpu.pstate |= PSTATE_SP_SEL;
            } else {
                cpu.pstate &= !PSTATE_SP_SEL;
            }
        }
        PAN => {
            if (val & PSTATE_PAN) != 0 {
                cpu.pstate |= PSTATE_PAN;
            } else {
                cpu.pstate &= !PSTATE_PAN;
            }
        }
        UAO => cpu.sys.uao = val,
        NZCV => cpu.pstate = (cpu.pstate & !0xF000_0000) | (val & 0xF000_0000),
        DAIF => {
            let mask = PSTATE_D | PSTATE_A | PSTATE_I | PSTATE_F;
            cpu.pstate = (cpu.pstate & !mask) | (val & mask);
        }
        DIT => cpu.sys.dit = val,
        SSBS => cpu.sys.ssbs = val,
        TCO => cpu.sys.tco = val,
        FPCR => cpu.fpcr = val as u32,
        FPSR => cpu.fpsr = val as u32,

        AFSR0_EL1 => cpu.sys.afsr0_el1 = val,
        AFSR1_EL1 => cpu.sys.afsr1_el1 = val,
        ESR_EL1 => cpu.sys.esr_el1 = val,
        FAR_EL1 => cpu.sys.far_el1 = val,
        PAR_EL1 => cpu.sys.par_el1 = val,

        MAIR_EL1 => cpu.sys.mair_el1 = val,
        AMAIR_EL1 => cpu.sys.amair_el1 = val,
        VBAR_EL1 => cpu.sys.vbar_el1 = val & !0x7FF,
        CONTEXTIDR_EL1 => cpu.sys.contextidr_el1 = val,
        TPIDR_EL1 => cpu.sys.tpidr_el1 = val,
        TPIDR_EL0 => cpu.sys.tpidr_el0 = val,
        TPIDRRO_EL0 => cpu.sys.tpidrro_el0 = val,

        CNTKCTL_EL1 => cpu.sys.cntkctl_el1 = val,
        CNTP_TVAL_EL0 => {
            let now = bus.read_counter(cpu);
            cpu.timer.write_phys_tval_at(now, val);
            bus.sync_timer_to_gic(cpu);
        }
        CNTP_CTL_EL0 => {
            cpu.timer.write_phys_ctl(val);
            bus.sync_timer_to_gic(cpu);
        }
        CNTP_CVAL_EL0 => {
            cpu.timer.write_phys_cval(val);
            bus.sync_timer_to_gic(cpu);
        }
        CNTV_TVAL_EL0 => {
            let now = bus.read_counter(cpu);
            cpu.timer.write_virt_tval_at(now, val);
            bus.sync_timer_to_gic(cpu);
        }
        CNTV_CTL_EL0 => {
            cpu.timer.write_virt_ctl(val);
            bus.sync_timer_to_gic(cpu);
        }
        CNTV_CVAL_EL0 => {
            cpu.timer.write_virt_cval(val);
            bus.sync_timer_to_gic(cpu);
        }

        MDSCR_EL1 => cpu.sys.mdscr_el1 = val,
        OSLAR_EL1 => {
            if (val & 1) != 0 {
                cpu.sys.oslsr_el1 |= 2;
            } else {
                cpu.sys.oslsr_el1 &= !2;
            }
        }
        OSDLR_EL1 => cpu.sys.osdlr_el1 = val,
        DBGPRCR_EL1 => cpu.sys.dbgprcr_el1 = val,
        DBGCLAIMSET_EL1 => cpu.sys.dbgclaim |= val & 0xFF,
        DBGCLAIMCLR_EL1 => cpu.sys.dbgclaim &= !(val & 0xFF),
        MDCCINT_EL1 => {}

        PMCR_EL0 => cpu.sys.pmcr_el0 = val,
        PMCNTENSET_EL0 => cpu.sys.pmcnten |= val,
        PMCNTENCLR_EL0 => cpu.sys.pmcnten &= !val,
        PMOVSCLR_EL0 => cpu.sys.pmovs &= !val,
        PMOVSSET_EL0 => cpu.sys.pmovs |= val,
        PMSELR_EL0 => cpu.sys.pmselr_el0 = val,
        PMCCNTR_EL0 => {}
        PMUSERENR_EL0 => cpu.sys.pmuserenr_el0 = val,
        PMINTENSET_EL1 => cpu.sys.pminten |= val,
        PMINTENCLR_EL1 => cpu.sys.pminten &= !val,
        PMCCFILTR_EL0 => cpu.sys.pmccfiltr_el0 = val,

        ICC_PMR_EL1 => bus.write_icc_pmr(val),
        ICC_EOIR0_EL1 => bus.write_icc_eoir0(val),
        ICC_BPR0_EL1 => bus.write_icc_bpr0(val),
        ICC_DIR_EL1 => bus.write_icc_dir(val),
        ICC_SGI1R_EL1 | ICC_SGI0R_EL1 => bus.write_icc_sgir(val),
        ICC_EOIR1_EL1 => bus.write_icc_eoir1(val),
        ICC_BPR1_EL1 => bus.write_icc_bpr1(val),
        ICC_CTLR_EL1 => bus.write_icc_ctlr(val),
        ICC_SRE_EL1 => {}
        ICC_IGRPEN0_EL1 => bus.write_icc_igrpen0(val),
        ICC_IGRPEN1_EL1 => bus.write_icc_igrpen1(val),

        _ => {
            if op0 == 2 && op1 == 0 && crn == 0 {
                match op2 {
                    4 => cpu.sys.dbgbvr[crm as usize] = val,
                    5 => cpu.sys.dbgbcr[crm as usize] = val,
                    6 => cpu.sys.dbgwvr[crm as usize] = val,
                    7 => cpu.sys.dbgwcr[crm as usize] = val,
                    _ => cpu.record_unknown_sysreg(key, true),
                }
            } else {
                cpu.record_unknown_sysreg(key, true);
            }
        }
    }

    cpu.pc = cpu.pc.wrapping_add(4);
}

/// Handle `MSR <pstatefield>, #imm` and FlagM/FlagM2 `CFINV`/`XAFLAG`/`AXFLAG` (op0=0, crn=4).
pub fn msr_imm(cpu: &mut Cpu, op1: u32, crm: u32, op2: u32) {
    let imm = crm & 0xF;
    // FlagM / FlagM2 (CFINV, XAFLAG, AXFLAG): op1=0, crm=0, op2=0..=2 are EL0-accessible.
    if op1 == 0 && crm == 0 && op2 <= 2 {
        match op2 {
            0 => {
                // CFINV: invert Carry flag
                cpu.pstate ^= crate::cpu::PSTATE_C;
            }
            1 => {
                // XAFLAG: convert x86-style flags in NZCV to ARM64 NZCV
                let z = cpu.flag_z();
                let c = cpu.flag_c();
                cpu.set_nzcv(!c && !z, z && c, c || z, !c && z);
            }
            2 => {
                // AXFLAG: convert ARM64 NZCV to x86-style flags in NZCV
                let z = cpu.flag_z();
                let c = cpu.flag_c();
                let v = cpu.flag_v();
                cpu.set_nzcv(false, z || v, c && !v, false);
            }
            _ => unreachable!(),
        }
        cpu.pc = cpu.pc.wrapping_add(4);
        return;
    }
    if cpu.current_el() == 0 && !(op1 == 3 && (op2 == 2 || op2 == 1)) {
        trap_sysreg(cpu, 0, op1, 4, crm, op2, 31, false);
        return;
    }
    match (op1, op2) {
        (0, 5) => {
            // SPSel
            if (imm & 1) != 0 {
                cpu.pstate |= PSTATE_SP_SEL;
            } else {
                cpu.pstate &= !PSTATE_SP_SEL;
            }
        }
        (0, 4) => {
            // PAN
            if (imm & 1) != 0 {
                cpu.pstate |= PSTATE_PAN;
            } else {
                cpu.pstate &= !PSTATE_PAN;
            }
        }
        (0, 3) => {
            // UAO
            cpu.sys.uao = u64::from((imm & 1) != 0) << 23;
        }
        (3, 1) => {
            // SSBS (or TCO)
            cpu.sys.ssbs = u64::from((imm & 1) != 0) << 12;
        }
        (3, 2) => {
            // DIT
            cpu.sys.dit = u64::from((imm & 1) != 0) << 24;
        }
        (3, 4) => {
            // TCO
            cpu.sys.tco = u64::from((imm & 1) != 0) << 25;
        }
        (3, 6) => {
            // DAIFSet
            cpu.pstate |= (imm as u64) << 6;
        }
        (3, 7) => {
            // DAIFClr
            cpu.pstate &= !((imm as u64) << 6);
        }
        _ => {}
    }
    cpu.pc = cpu.pc.wrapping_add(4);
}

#[inline(always)]
fn decode_tlbi_va(xt: u64) -> u64 {
    let va_56 = (xt & 0x0000_0FFF_FFFF_FFFF) << 12;
    if (va_56 & (1u64 << 55)) != 0 {
        va_56 | 0xFF00_0000_0000_0000
    } else {
        va_56
    }
}

/// Handle `SYS` instructions (`IC`, `DC`, `AT`, `TLBI`).
pub fn sys_op<B: SystemBus>(
    cpu: &mut Cpu,
    bus: &mut B,
    op1: u32,
    crn: u32,
    crm: u32,
    op2: u32,
    rt: u32,
) {
    match (op1, crn, crm, op2) {
        // DC ZVA (op1=3, CRn=7, CRm=4, op2=1): 1 TLB translate + 64-byte slice fill(0)
        (3, 7, 4, 1) => {
            let va = cpu.reg(rt) & !63u64;
            if !mmu::zero_line_64(cpu, bus, va) {
                return;
            }
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        // IC IVAU (op1=3, CRn=7, CRm=5, op2=1): per-4K-PA invalidation (BEAM JIT-on-JIT safe!)
        (3, 7, 5, 1) => {
            let va = cpu.reg(rt);
            cpu.invalidate_ic_va(bus, va);
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        // IC IALLUIS (op1=0, CRn=7, CRm=1, op2=0): inner-shareable invalidate instruction caches.
        // Uses O(compiled_pages) content-hash verification so XNU's 50+ execve `IC IALLUIS` calls
        // never wipe unchanged kernel / dyld shared cache JIT pages while catching any DMA/SMC edit!
        (0, 7, 1, 0) => {
            if cpu.current_el() == 0 {
                trap_sysreg(cpu, 1, op1, crn, crm, op2, rt, false);
                return;
            }
            cpu.verify_ic_all(bus);
            if bus.is_smp() {
                bus.smp_tlbi_broadcast_op(cpu, crate::TlbShootdownOp::IcSync);
            }
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        // IC IALLU (op1=0, CRn=7, CRm=5, op2=0): local invalidate instruction caches.
        (0, 7, 5, 0) => {
            if cpu.current_el() == 0 {
                trap_sysreg(cpu, 1, op1, crn, crm, op2, rt, false);
                return;
            }
            cpu.verify_ic_all(bus);
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        // Other IC instructions (CRn=7, CRm=1 inner-shareable or CRm=5 local): invalidate fetch cache
        (_, 7, 1, _) => {
            if bus.is_smp() {
                bus.smp_tlbi_broadcast_op(cpu, crate::TlbShootdownOp::IcSync);
            } else {
                cpu.invalidate_fetch_cache();
            }
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        (_, 7, 5, _) => {
            cpu.invalidate_fetch_cache();
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        // DC maintenance (CVAC, CIVAC, CVAU, IVAC, CSW, CISW, ISW, etc.) -> coherent no-op
        (_, 7, 6, _)
        | (_, 7, 10, _)
        | (_, 7, 11, _)
        | (_, 7, 12, _)
        | (_, 7, 13, _)
        | (_, 7, 14, _) => {
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        // AT S1E1R / S1E1W / S1E0R / S1E0W (op1=0, CRn=7, CRm=8, op2=0..3)
        (0, 7, 8, op2 @ 0..=3) => {
            if cpu.current_el() == 0 {
                trap_sysreg(cpu, 1, op1, crn, crm, op2, rt, false);
                return;
            }
            let va = cpu.reg(rt);
            let target_el = if op2 >= 2 { 0 } else { 1 };
            let is_write = (op2 & 1) != 0;
            cpu.sys.par_el1 = mmu::address_translate_par(cpu, bus, va, target_el, is_write);
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        // TLBI (CRn=8): broadcast inner/outer shareable invalidations in SMP, targeted VA/ASID locally.
        (_, 8, crm, _) => {
            if cpu.current_el() == 0 {
                trap_sysreg(cpu, 1, op1, crn, crm, op2, rt, false);
                return;
            }
            if bus.is_smp() && crm != 7 {
                let op = if op1 == 0 && matches!(crm, 1 | 3) {
                    match op2 {
                        1 | 5 => {
                            let xt = cpu.reg(rt);
                            crate::TlbShootdownOp::Va {
                                va: decode_tlbi_va(xt),
                                asid: Some((xt >> 48) as u16),
                            }
                        }
                        3 | 7 => {
                            let xt = cpu.reg(rt);
                            crate::TlbShootdownOp::Va {
                                va: decode_tlbi_va(xt),
                                asid: None,
                            }
                        }
                        2 => crate::TlbShootdownOp::Asid((cpu.reg(rt) >> 48) as u16),
                        _ => crate::TlbShootdownOp::All,
                    }
                } else {
                    crate::TlbShootdownOp::All
                };
                bus.smp_tlbi_broadcast_op(cpu, op);
            } else if op1 == 0 && matches!(crm, 1 | 3 | 7) {
                match op2 {
                    // VAE1* / VALE1*: invalidate targeted VA (+ ASID for non-global entries)
                    1 | 5 => {
                        let xt = cpu.reg(rt);
                        let asid = (xt >> 48) as u16;
                        let va = decode_tlbi_va(xt);
                        cpu.flush_tlb_va(va, Some(asid));
                    }
                    // VAAE1* / VAALE1*: invalidate targeted VA (all ASIDs)
                    3 | 7 => {
                        let xt = cpu.reg(rt);
                        let va = decode_tlbi_va(xt);
                        cpu.flush_tlb_va(va, None);
                    }
                    // ASIDE1*: invalidate only non-global entries matching ASID
                    2 => {
                        let asid = (cpu.reg(rt) >> 48) as u16;
                        cpu.flush_tlb_asid(asid);
                    }
                    // VMALLE1* and all other ops
                    _ => cpu.flush_tlb_all(),
                }
            } else {
                cpu.flush_tlb_all();
            }
            cpu.pc = cpu.pc.wrapping_add(4);
        }
        _ => {
            if cpu.current_el() == 0 {
                trap_sysreg(cpu, 1, op1, crn, crm, op2, rt, false);
                return;
            }
            cpu.pc = cpu.pc.wrapping_add(4);
        }
    }
}
