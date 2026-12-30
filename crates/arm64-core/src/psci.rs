use crate::cpu::{Cpu, ExitReason};
use crate::SystemBus;

const PSCI_VERSION: u32 = 0x8400_0000;
const PSCI_CPU_SUSPEND_32: u32 = 0x8400_0001;
const PSCI_CPU_SUSPEND_64: u32 = 0xC400_0001;
const PSCI_CPU_OFF: u32 = 0x8400_0002;
const PSCI_CPU_ON_32: u32 = 0x8400_0003;
const PSCI_CPU_ON_64: u32 = 0xC400_0003;
const PSCI_AFFINITY_INFO_32: u32 = 0x8400_0004;
const PSCI_AFFINITY_INFO_64: u32 = 0xC400_0004;
const PSCI_MIGRATE_INFO_TYPE: u32 = 0x8400_0006;
const PSCI_SYSTEM_OFF: u32 = 0x8400_0008;
const PSCI_SYSTEM_RESET: u32 = 0x8400_0009;
const PSCI_FEATURES: u32 = 0x8400_000A;
const PSCI_SYSTEM_RESET2_32: u32 = 0x8400_0012;
const PSCI_SYSTEM_RESET2_64: u32 = 0xC400_0012;

const SMCCC_VERSION: u32 = 0x8000_0000;
const SMCCC_ARCH_FEATURES: u32 = 0x8000_0001;

const PSCI_SUCCESS: u64 = 0;
const PSCI_NOT_SUPPORTED: u64 = (-1i64) as u64;

/// Handle PSCI 1.1 and SMCCC 1.1 calls via `HVC #0` / `SMC #0`.
pub fn handle_hvc<B: SystemBus>(cpu: &mut Cpu, bus: &mut B) {
    let fid = cpu.x[0] as u32;
    let ret = match fid {
        PSCI_VERSION => 0x0001_0001, // PSCI 1.1
        SMCCC_VERSION => 0x0001_0001, // SMCCC 1.1
        SMCCC_ARCH_FEATURES => PSCI_NOT_SUPPORTED,
        PSCI_CPU_SUSPEND_32 | PSCI_CPU_SUSPEND_64 => {
            cpu.wfi_waiting = true;
            PSCI_SUCCESS
        }
        PSCI_CPU_OFF => {
            cpu.halt_reason = Some(ExitReason::CpuOff);
            bus.psci_notify_halt(&ExitReason::CpuOff);
            PSCI_SUCCESS
        }
        PSCI_CPU_ON_32 | PSCI_CPU_ON_64 => bus.psci_cpu_on(cpu.x[1], cpu.x[2], cpu.x[3]),
        PSCI_AFFINITY_INFO_32 | PSCI_AFFINITY_INFO_64 => bus.psci_affinity_info(cpu.x[1]),
        PSCI_MIGRATE_INFO_TYPE => 2, // Trusted OS not present
        PSCI_SYSTEM_OFF => {
            cpu.halt_reason = Some(ExitReason::SystemOff);
            bus.psci_notify_halt(&ExitReason::SystemOff);
            PSCI_SUCCESS
        }
        PSCI_SYSTEM_RESET | PSCI_SYSTEM_RESET2_32 | PSCI_SYSTEM_RESET2_64 => {
            cpu.halt_reason = Some(ExitReason::SystemReset);
            bus.psci_notify_halt(&ExitReason::SystemReset);
            PSCI_SUCCESS
        }
        PSCI_FEATURES => {
            let query = cpu.x[1] as u32;
            match query {
                PSCI_VERSION
                | PSCI_CPU_SUSPEND_32
                | PSCI_CPU_SUSPEND_64
                | PSCI_CPU_OFF
                | PSCI_CPU_ON_32
                | PSCI_CPU_ON_64
                | PSCI_AFFINITY_INFO_32
                | PSCI_AFFINITY_INFO_64
                | PSCI_MIGRATE_INFO_TYPE
                | PSCI_SYSTEM_OFF
                | PSCI_SYSTEM_RESET
                | PSCI_SYSTEM_RESET2_32
                | PSCI_SYSTEM_RESET2_64
                | PSCI_FEATURES
                | SMCCC_VERSION => PSCI_SUCCESS,
                _ => PSCI_NOT_SUPPORTED,
            }
        }
        _ => PSCI_NOT_SUPPORTED,
    };
    cpu.x[0] = ret;
    cpu.pc = cpu.pc.wrapping_add(4);
}
