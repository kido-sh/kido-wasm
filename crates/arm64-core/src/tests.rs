use crate::cpu::{Cpu, ExitReason, PSTATE_F, PSTATE_I};
use crate::gic::{GicV2, GICC_BASE, GICC_SIZE, GICD_BASE, GICD_SIZE};
use crate::mmu::{self, AccessType};
use crate::timer::TIMER_PPI_VIRT;
use crate::SystemBus;

const TEST_RAM_BASE: u64 = 0x4000_0000;

struct TestBus {
    ram: Vec<u8>,
    gic: GicV2,
    pending_console_rx: bool,
}

impl TestBus {
    fn new(size: usize) -> Self {
        Self {
            ram: vec![0u8; size],
            gic: GicV2::new(),
            pending_console_rx: false,
        }
    }

    fn write_insns(&mut self, addr: u64, insns: &[u32]) {
        let off = (addr - TEST_RAM_BASE) as usize;
        for (i, &w) in insns.iter().enumerate() {
            self.ram[off + i * 4..off + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
    }

    fn write_u64(&mut self, addr: u64, val: u64) {
        let off = (addr - TEST_RAM_BASE) as usize;
        self.ram[off..off + 8].copy_from_slice(&val.to_le_bytes());
    }

    fn read_u64(&self, addr: u64) -> u64 {
        let off = (addr - TEST_RAM_BASE) as usize;
        u64::from_le_bytes(self.ram[off..off + 8].try_into().unwrap())
    }
}

impl SystemBus for TestBus {
    fn ram_base(&self) -> u64 {
        TEST_RAM_BASE
    }
    fn ram(&self) -> &[u8] {
        &self.ram
    }
    fn ram_mut(&mut self) -> &mut [u8] {
        &mut self.ram
    }
    fn mmio_read(&mut self, addr: u64, size: usize) -> u64 {
        if (GICD_BASE..GICD_BASE + GICD_SIZE).contains(&addr) {
            self.gic.read_dist(addr - GICD_BASE, size)
        } else if (GICC_BASE..GICC_BASE + GICC_SIZE).contains(&addr) {
            self.gic.read_cpu(addr - GICC_BASE)
        } else {
            0
        }
    }
    fn mmio_write(&mut self, addr: u64, size: usize, val: u64) {
        if (GICD_BASE..GICD_BASE + GICD_SIZE).contains(&addr) {
            self.gic.write_dist(addr - GICD_BASE, size, val);
        } else if (GICC_BASE..GICC_BASE + GICC_SIZE).contains(&addr) {
            self.gic.write_cpu(addr - GICC_BASE, val);
        }
    }
    fn gic(&self) -> &GicV2 {
        &self.gic
    }
    fn gic_mut(&mut self) -> &mut GicV2 {
        &mut self.gic
    }
    fn has_pending_console_rx(&self) -> bool {
        self.pending_console_rx
    }
}

#[test]
fn alu_bitfield_branch_and_psci_system_off() {
    let mut bus = TestBus::new(1024 * 1024);
    let mut cpu = Cpu::new();
    cpu.reset_boot(TEST_RAM_BASE, 0);

    // Program:
    //   movz x1, #100
    //   movz x2, #42
    //   add  x3, x1, x2          -> 142
    //   subs x4, x2, x1          -> -58 (N=1, C=0)
    //   csel x5, x1, x2, lt      -> 100
    //   lsl  x6, x2, #4          -> 672 (UBFM)
    //   movz x0, #0x0008
    //   movk x0, #0x8400, lsl #16 (PSCI_SYSTEM_OFF)
    //   hvc  #0
    let code = [
        0xD280_0C81, // movz x1, #100
        0xD280_0542, // movz x2, #42
        0x8B02_0023, // add x3, x1, x2
        0xEB01_0044, // subs x4, x2, x1
        0x9A82_B025, // csel x5, x1, x2, lt
        0xD37C_EC46, // lsl x6, x2, #4 (ubfm x6, x2, #60, #59)
        0xD280_0100, // movz x0, #0x0008
        0xF2B0_8000, // movk x0, #0x8400, lsl #16
        0xD400_0002, // hvc #0
    ];
    bus.write_insns(TEST_RAM_BASE, &code);

    let out = cpu.step_batch(&mut bus, 100);
    assert_eq!(out.reason, ExitReason::SystemOff);
    assert_eq!(cpu.x[3], 142);
    assert_eq!(cpu.x[4], (-58i64) as u64);
    assert_eq!(cpu.x[5], 100);
    assert_eq!(cpu.x[6], 42 << 4);
}

#[test]
fn exclusives_and_lse_atomics() {
    let mut bus = TestBus::new(1024 * 1024);
    let mut cpu = Cpu::new();
    cpu.reset_boot(TEST_RAM_BASE, 0);

    let data_pa = TEST_RAM_BASE + 0x10000;
    bus.write_u64(data_pa, 10);
    cpu.x[10] = data_pa;
    cpu.x[1] = 25;
    cpu.x[2] = 5;

    // ldxr x0, [x10]
    // stxr w3, x1, [x10]   -> should succeed (w3=0), mem=25
    // stxr w4, x2, [x10]   -> monitor cleared, should fail (w4=1), mem still 25
    // ldaddal x2, x5, [x10] -> x5=25, mem=30
    // mov x6, #30; mov x7, #99; casal x6, x7, [x10] -> x6=30, mem=99
    let code = [
        0xC85F_7D40, // ldxr x0, [x10]
        0xC803_7D41, // stxr w3, x1, [x10]
        0xC804_7D42, // stxr w4, x2, [x10]
        0xF8E2_0145, // ldaddal x2, x5, [x10]
        0xD280_03C6, // movz x6, #30
        0xD280_0C67, // movz x7, #99
        0xC8E6_FD47, // casal x6, x7, [x10]
    ];
    bus.write_insns(TEST_RAM_BASE, &code);

    cpu.step_batch(&mut bus, code.len() as u64);
    assert_eq!(cpu.x[0], 10);
    assert_eq!(cpu.x[3], 0);
    assert_eq!(cpu.x[4], 1);
    assert_eq!(cpu.x[5], 25);
    assert_eq!(cpu.x[6], 30);
    assert_eq!(bus.read_u64(data_pa), 99);
}

#[test]
fn mmu_stage1_4k_and_16k_granules_and_at_par() {
    let mut bus = TestBus::new(4 * 1024 * 1024);
    let mut cpu = Cpu::new();
    cpu.reset_boot(TEST_RAM_BASE, 0);

    // ---- Test 1: 4 KiB granule (TTBR0, T0SZ=25 -> 39-bit VA, start level 1) ----
    let l1_pa = TEST_RAM_BASE + 0x10_0000;
    let l2_pa = TEST_RAM_BASE + 0x10_1000;
    let l3_pa = TEST_RAM_BASE + 0x10_2000;
    let target_pa = TEST_RAM_BASE + 0x20_0000;
    bus.write_u64(target_pa + 0x123, 0xCAFE_BABE_1234_5678);

    // Map VA 0x0000_0000_0000_5000 -> target_pa (EL1 RW, AF=1, page desc = 0b11)
    // L1 idx = 0 -> l2_pa | 0b11
    // L2 idx = 0 -> l3_pa | 0b11
    // L3 idx = 5 -> target_pa | AF(1<<10) | 0b11
    bus.write_u64(l1_pa, l2_pa | 0b11);
    bus.write_u64(l2_pa, l3_pa | 0b11);
    bus.write_u64(l3_pa + 5 * 8, target_pa | (1 << 10) | 0b11);

    cpu.sys.ttbr0_el1 = l1_pa;
    cpu.sys.tcr_el1 = 25; // T0SZ=25, TG0=00 (4 KiB)
    cpu.sys.sctlr_el1 |= 1; // Enable MMU
    cpu.flush_tlb_all();

    let (pa, _) = mmu::translate(&mut cpu, &mut bus, 0x5123, 1, AccessType::Read).unwrap();
    assert_eq!(pa, target_pa + 0x123);
    assert_eq!(mmu::load_u64(&mut cpu, &mut bus, 0x5123), Some(0xCAFE_BABE_1234_5678));
    // Unmapped page faults with level 3 translation fault (FSC=7)
    let err = mmu::walk_stage1(&cpu, &mut bus, 0x6000, 1, AccessType::Read).unwrap_err();
    assert_eq!(err.fsc, 7);

    // ---- Test 2: 16 KiB granule (TTBR1, T1SZ=25 -> 39-bit VA, TG1=01 = 16 KiB, start level 1) ----
    // 16 KiB pages: L1 shift=36 (bits 38:36), L2 shift=25 (bits 35:25), L3 shift=14 (bits 24:14)
    let k_l1_pa = TEST_RAM_BASE + 0x11_0000; // 16 KiB aligned
    let k_l2_pa = TEST_RAM_BASE + 0x11_4000;
    let k_l3_pa = TEST_RAM_BASE + 0x11_8000;
    let k_page_pa = TEST_RAM_BASE + 0x24_0000; // 16 KiB aligned
    bus.write_u64(k_page_pa + 0x3A00, 0xDEAD_BEEF_F00D_FACE);

    // VA = 0xFFFF_FF80_0000_BA00 -> L1 idx=0, L2 idx=0, L3 idx=2 (0x8000..0xBFFF), offset=0x3A00
    let k_va: u64 = 0xFFFF_FF80_0000_BA00;
    bus.write_u64(k_l1_pa, k_l2_pa | 0b11);
    bus.write_u64(k_l2_pa, k_l3_pa | 0b11);
    // AP[2:1] = 0b10 (RO for EL1, bit 7=1) -> read succeeds, write faults with Permission fault!
    bus.write_u64(k_l3_pa + 2 * 8, k_page_pa | (1 << 10) | (1 << 7) | 0b11);

    cpu.sys.ttbr1_el1 = k_l1_pa;
    cpu.sys.tcr_el1 = 25 | (25 << 16) | (0b01 << 30); // TG1=01 (16 KiB)
    cpu.flush_tlb_all();

    let (kpa, _) = mmu::translate(&mut cpu, &mut bus, k_va, 1, AccessType::Read).unwrap();
    assert_eq!(kpa, k_page_pa + 0x3A00);
    assert_eq!(mmu::load_u64(&mut cpu, &mut bus, k_va), Some(0xDEAD_BEEF_F00D_FACE));

    // AT S1E1R succeeds (bit 0 == 0), AT S1E1W fails with permission fault (bit 0 == 1, FST = 0x0F)
    let par_r = mmu::address_translate_par(&cpu, &mut bus, k_va, 1, false);
    assert_eq!(par_r & 1, 0);
    assert_eq!(par_r & 0x0000_FFFF_FFFF_F000, (k_page_pa + 0x3000));
    let par_w = mmu::address_translate_par(&cpu, &mut bus, k_va, 1, true);
    assert_eq!(par_w & 1, 1);
    assert_eq!((par_w >> 1) & 0x3F, 0x0F); // Level 3 permission fault
}

#[test]
fn gicv2_timer_wfi_fast_forward_and_irq_delivery() {
    let mut bus = TestBus::new(1024 * 1024);
    let mut cpu = Cpu::new();
    let entry = TEST_RAM_BASE + 0x1000;
    let vbar = TEST_RAM_BASE + 0x4000;
    cpu.reset_boot(entry, 0);
    cpu.sys.vbar_el1 = vbar;

    // Enable GICv2 distributor + CPU interface + PPI 27 (virtual timer)
    bus.gic.write_dist(0x000, 4, 1); // GICD_CTLR = Enable
    bus.gic.write_dist(0x100, 4, 1 << TIMER_PPI_VIRT); // ISENABLER0
    bus.gic.write_cpu(0x000, 1); // GICC_CTLR = Enable
    bus.gic.write_cpu(0x004, 0xF0); // GICC_PMR

    // Arm virtual timer for 1_000_000 ticks in the future
    cpu.timer.write_virt_tval(0, 1_000_000);
    cpu.timer.write_virt_ctl(1); // Enable, unmasked

    // Unmask IRQ in PSTATE
    cpu.pstate &= !PSTATE_I;

    // Main code: WFI; NOP
    bus.write_insns(entry, &[0xD503_207F, 0xD503_201F]);
    // IRQ handler at VBAR + 0x280 (EL1h IRQ):
    //   movz x20, #0x42
    //   movz x0, #0x0008; movk x0, #0x8400, lsl #16; hvc #0 (SYSTEM_OFF)
    bus.write_insns(
        vbar + 0x280,
        &[0xD280_0854, 0xD280_0100, 0xF2B0_8000, 0xD400_0002],
    );

    let out = cpu.step_batch(&mut bus, 100);
    assert_eq!(out.reason, ExitReason::SystemOff);
    assert_eq!(cpu.x[20], 0x42);
    // WFI fast-forwarded past 1_000_000 ticks in < 10 instructions!
    assert!(cpu.timer.counter(cpu.insn_count) >= 1_000_000);
    assert!(out.executed < 20);
    // Verify GICC_IAR reports INTID 27
    assert_eq!(bus.gic.read_cpu(0x00C), TIMER_PPI_VIRT as u64);
}

#[test]
fn scalar_fp_and_advsimd_neon() {
    let mut bus = TestBus::new(1024 * 1024);
    let mut cpu = Cpu::new();
    cpu.reset_boot(TEST_RAM_BASE, 0);

    cpu.x[1] = 7;
    cpu.x[2] = 3;
    // scvtf d0, x1        (7.0)
    // scvtf d1, x2        (3.0)
    // fmul  d2, d0, d1    (21.0)
    // fadd  d2, d2, d1    (24.0)
    // fcvtzs x3, d2       (24)
    // movi  v4.16b, #0x55 (all 16 bytes = 0x55)
    // umov  x4, v4.d[1]   (0x5555_5555_5555_5555)
    let code = [
        0x9E62_0020, // scvtf d0, x1
        0x9E62_0041, // scvtf d1, x2
        0x1E61_0802, // fmul d2, d0, d1
        0x1E61_2842, // fadd d2, d2, d1
        0x9E78_0043, // fcvtzs x3, d2
        0x4F02_E6A4, // movi v4.16b, #0x55 (abc=0b010, defgh=0b10101 -> 0x55)
        0x4E18_3C84, // umov x4, v4.d[1]
    ];
    bus.write_insns(TEST_RAM_BASE, &code);
    cpu.step_batch(&mut bus, code.len() as u64);

    assert_eq!(cpu.x[3], 24);
    assert_eq!(cpu.x[4], 0x5555_5555_5555_5555);
}

#[test]
fn svc_el0_to_el1_and_eret_roundtrip() {
    let mut bus = TestBus::new(1024 * 1024);
    let mut cpu = Cpu::new();
    let el0_pc = TEST_RAM_BASE + 0x1000;
    let vbar = TEST_RAM_BASE + 0x4000;
    cpu.reset_boot(el0_pc, 0);
    cpu.sys.vbar_el1 = vbar;
    // Drop into EL0t
    cpu.pstate = 0;

    // EL0 code: svc #0x80; add x0, x0, #1
    bus.write_insns(el0_pc, &[0xD400_1001, 0x9100_0400]);
    // EL1 Lower-EL Sync vector at VBAR + 0x400: movz x0, #41; eret
    bus.write_insns(vbar + 0x400, &[0xD280_0520, 0xD69F_03E0]);

    cpu.step_batch(&mut bus, 4);
    assert_eq!(cpu.current_el(), 0);
    assert_eq!(cpu.x[0], 42);
    assert_eq!((cpu.sys.esr_el1 >> 26) & 0x3F, 0x15);
    assert_eq!(cpu.sys.esr_el1 & 0xFFFF, 0x80);
}

#[test]
fn advsimd_compare_widening_fneg_and_scalar_ucvtf() {
    let mut bus = TestBus::new(1024 * 1024);
    let mut cpu = Cpu::new();
    cpu.reset_boot(TEST_RAM_BASE, 0);

    // Lane 0: 0xFF (-1 signed, 255 unsigned) vs 0x01 (+1)
    // Lane 1: 0x05 vs 0x05 (equal)
    // Lane 2: 0x02 vs 0x05 (less)
    let mut v0 = [0u8; 16];
    let mut v1 = [0u8; 16];
    v0[0] = 0xFF;
    v1[0] = 0x01;
    v0[1] = 0x05;
    v1[1] = 0x05;
    v0[2] = 0x02;
    v1[2] = 0x05;
    cpu.v[0] = u128::from_le_bytes(v0);
    cpu.v[1] = u128::from_le_bytes(v1);
    // All-ones (NaN bit pattern) for bitwise sign-flip FNEG test
    cpu.v[10] = u128::MAX;
    // Unsigned integer 42 in d11 for scalar UCVTF
    cpu.v[11] = 42u128;

    let code = [
        0x6E21_3402, // cmhi  v2.16b, v0.16b, v1.16b
        0x6E21_3C03, // cmhs  v3.16b, v0.16b, v1.16b
        0x4E21_3404, // cmgt  v4.16b, v0.16b, v1.16b
        0x4E21_3C05, // cmge  v5.16b, v0.16b, v1.16b
        0x6EE0_F946, // fneg  v6.2d, v10.2d
        0x2F08_A407, // ushll v7.8h, v0.8b, #0 (uxtl)
        0x2E21_0008, // uaddl v8.8h, v0.8b, v1.8b
        0x7E61_D969, // ucvtf d9, d11
    ];
    bus.write_insns(TEST_RAM_BASE, &code);
    cpu.step_batch(&mut bus, code.len() as u64);

    let b2 = cpu.v[2].to_le_bytes();
    let b3 = cpu.v[3].to_le_bytes();
    let b4 = cpu.v[4].to_le_bytes();
    let b5 = cpu.v[5].to_le_bytes();
    // Unsigned: 255 > 1 (hi+hs), 5 == 5 (!hi, hs), 2 < 5 (!hi, !hs)
    assert_eq!((b2[0], b2[1], b2[2]), (0xFF, 0x00, 0x00));
    assert_eq!((b3[0], b3[1], b3[2]), (0xFF, 0xFF, 0x00));
    // Signed: -1 < 1 (!gt, !ge), 5 == 5 (!gt, ge), 2 < 5 (!gt, !ge)
    assert_eq!((b4[0], b4[1], b4[2]), (0x00, 0x00, 0x00));
    assert_eq!((b5[0], b5[1], b5[2]), (0x00, 0xFF, 0x00));

    // Bitwise sign-flip of all-ones leaves 0x7FFF_FFFF_FFFF_FFFF in both lanes
    assert_eq!(cpu.v[6] as u64, 0x7FFF_FFFF_FFFF_FFFF);
    assert_eq!((cpu.v[6] >> 64) as u64, 0x7FFF_FFFF_FFFF_FFFF);

    // USHLL/UXTL zero-extends bytes to u16 lanes
    assert_eq!((cpu.v[7] & 0xFFFF) as u16, 0x00FF);
    assert_eq!(((cpu.v[7] >> 16) & 0xFFFF) as u16, 0x0005);
    assert_eq!(((cpu.v[7] >> 32) & 0xFFFF) as u16, 0x0002);

    // UADDL widens byte sums to u16: 0xFF + 0x01 = 0x100, 5 + 5 = 10, 2 + 5 = 7
    assert_eq!((cpu.v[8] & 0xFFFF) as u16, 0x0100);
    assert_eq!(((cpu.v[8] >> 16) & 0xFFFF) as u16, 10);
    assert_eq!(((cpu.v[8] >> 32) & 0xFFFF) as u16, 7);

    // Scalar UCVTF d9, d11 -> 42.0_f64
    assert_eq!(f64::from_bits(cpu.v[9] as u64), 42.0);
}

#[test]
fn rcpc_ldapr_and_ldapur_stlur() {
    let mut bus = TestBus::new(1024 * 1024);
    let mut cpu = Cpu::new();
    cpu.reset_boot(TEST_RAM_BASE, 0);

    let base = TEST_RAM_BASE + 0x20000;
    bus.write_u64(base, 0x1122_3344_DEAD_BEEF);
    cpu.x[10] = base;
    cpu.x[2] = 0xFFFF_FFFF_8000_0005;

    let code = [
        0xB8BF_C141, // ldapr    w1, [x10]
        0xD901_0142, // stlur    x2, [x10, #0x10]
        0xD941_0143, // ldapur   x3, [x10, #0x10]
        0x9981_0144, // ldapursw x4, [x10, #0x10]
    ];
    bus.write_insns(TEST_RAM_BASE, &code);
    cpu.step_batch(&mut bus, code.len() as u64);

    assert_eq!(cpu.x[1], 0xDEAD_BEEF);
    assert_eq!(cpu.x[3], 0xFFFF_FFFF_8000_0005);
    assert_eq!(cpu.x[4], 0xFFFF_FFFF_8000_0005);
    assert_eq!(bus.read_u64(base + 0x10), 0xFFFF_FFFF_8000_0005);
}

#[test]
fn wfi_respects_gic_enabled_timer_channel() {
    let mut bus = TestBus::new(1024 * 1024);
    let mut cpu = Cpu::new();
    cpu.reset_boot(TEST_RAM_BASE, 0);

    // Enable only virtual timer PPI 27 in GIC, leave physical PPI 30 disabled
    bus.gic.write_dist(0x000, 4, 1);
    bus.gic.write_dist(0x100, 4, 1 << TIMER_PPI_VIRT);
    bus.gic.write_cpu(0x000, 1);
    bus.gic.write_cpu(0x004, 0xF0);

    // Physical timer has an earlier deadline (500), virtual timer is later (10_000)
    cpu.timer.write_phys_cval(500);
    cpu.timer.write_phys_ctl(1);
    cpu.timer.write_virt_cval(10_000);
    cpu.timer.write_virt_ctl(1);

    let jumped = cpu.timer.fast_forward_wfi(0, &mut bus.gic);
    assert!(jumped);
    assert_eq!(cpu.timer.counter(0), 10_000);
}

#[test]
fn gicv3_group0_timer_fiq_and_group1_spi_irq() {
    let mut bus = TestBus::new(1024 * 1024);
    bus.gic = GicV2::new_v3();
    let mut cpu = Cpu::new();
    let entry = TEST_RAM_BASE + 0x1000;
    let vbar = TEST_RAM_BASE + 0x4000;
    cpu.reset_boot(entry, 0);
    cpu.sys.vbar_el1 = vbar;

    // Configure GICv3 distributor + redistributor: PPI 27 in Group 0 (FIQ), SPI 36 in Group 1 (IRQ)
    bus.gic.write_dist(0x000, 4, 0x13); // ARE | EnableGrp1 | EnableGrp0
    bus.gic.write_dist(0x084, 4, 0xFFFF_FFFF); // SPIs in Group 1
    bus.gic.write_dist(0x104, 4, 1 << (36 - 32)); // Enable SPI 36
    bus.gic.write_dist(0x400 + 36, 1, 0x80);
    bus.gic.write_redist(0x0014, 4, 0); // Clear ProcessorSleep
    assert_eq!(bus.gic.read_redist(0x0014, 4), 0);
    bus.gic.write_redist(0x10080, 4, 0); // PPIs in Group 0
    bus.gic.write_redist(0x10100, 4, 1 << TIMER_PPI_VIRT);
    bus.gic.write_redist(0x10400 + TIMER_PPI_VIRT as u64, 1, 0x00);
    bus.gic.write_icc_pmr(0xFF);
    bus.gic.write_icc_igrpen0(1);
    bus.gic.write_icc_igrpen1(1);

    // Trigger SPI 36 -> signals IRQ (not FIQ)
    bus.gic.set_spi_level(4, true);
    assert!(bus.gic.has_pending_irq());
    assert!(!bus.gic.has_pending_fiq());
    assert_eq!(bus.gic.icc_iar1(), 36);
    bus.gic.set_spi_level(4, false);
    bus.gic.write_icc_eoir1(36);
    assert!(!bus.gic.has_pending_irq());

    // Arm virtual timer -> WFI fast-forward -> signals FIQ -> VBAR + 0x300 (EL1h FIQ)
    cpu.timer.write_virt_tval(0, 50_000);
    cpu.timer.write_virt_ctl(1);
    cpu.pstate &= !PSTATE_F;

    bus.write_insns(entry, &[0xD503_207F, 0xD503_201F]); // WFI; NOP
    // FIQ vector at VBAR + 0x300: mrs x19, ICC_IAR0_EL1; msr ICC_EOIR0_EL1, x19; PSCI SYSTEM_OFF
    // ICC_IAR0_EL1 = S3_0_C12_C8_0 -> mrs x19 = 0xD538_C813
    // ICC_EOIR0_EL1 = S3_0_C12_C8_1 -> msr x19 = 0xD518_C833
    bus.write_insns(
        vbar + 0x300,
        &[
            0xD538_C813,
            0xD518_C833,
            0xD280_0100,
            0xF2B0_8000,
            0xD400_0002,
        ],
    );

    let out = cpu.step_batch(&mut bus, 100);
    assert_eq!(out.reason, ExitReason::SystemOff);
    assert_eq!(cpu.x[19], TIMER_PPI_VIRT as u64);
    assert!(cpu.timer.counter(cpu.insn_count) >= 50_000);
}

#[test]
fn advsimd_pairwise_add_long_and_accumulate() {
    let mut bus = TestBus::new(1024 * 1024);
    let mut cpu = Cpu::new();
    let entry = TEST_RAM_BASE + 0x1000;
    cpu.reset_boot(entry, 0);
    cpu.sys.cpacr_el1 = 3 << 20;

    // V4 = [0x0000_0001, 0xFFFF_FFFF, 0x8000_0000, 0x8000_0001] (4x u32)
    cpu.v[4] = 0x0000_0001u128
        | (0xFFFF_FFFFu128 << 32)
        | (0x8000_0000u128 << 64)
        | (0x8000_0001u128 << 96);
    // V0 initial accumulator = [10, 20] (2x u64)
    cpu.v[0] = 10u128 | (20u128 << 64);

    // 0x6ea06880: uadalp v0.2d, v4.4s
    // 0x6ea02881: uaddlp v1.2d, v4.4s
    // 0x4ea02882: saddlp v2.2d, v4.4s
    // 0x4ea06883: sadalp v3.2d, v4.4s
    cpu.v[3] = 5u128 | (7u128 << 64);
    bus.write_insns(
        entry,
        &[
            0x6ea0_6880,
            0x6ea0_2881,
            0x4ea0_2882,
            0x4ea0_6883,
            0xD280_0100,
            0xF2B0_8000,
            0xD400_0002,
        ],
    );
    let out = cpu.step_batch(&mut bus, 32);
    assert_eq!(out.reason, ExitReason::SystemOff);

    // Unsigned pairs: (1 + 0xFFFF_FFFF = 0x1_0000_0000), (0x8000_0000 + 0x8000_0001 = 0x1_0000_0001)
    assert_eq!(cpu.v[1] as u64, 0x1_0000_0000);
    assert_eq!((cpu.v[1] >> 64) as u64, 0x1_0000_0001);
    assert_eq!(cpu.v[0] as u64, 0x1_0000_0000 + 10);
    assert_eq!((cpu.v[0] >> 64) as u64, 0x1_0000_0001 + 20);

    // Signed pairs: (1 + (-1) = 0), ((-2147483648) + (-2147483647) = -4294967295)
    assert_eq!(cpu.v[2] as u64, 0);
    assert_eq!((cpu.v[2] >> 64) as u64, (-4_294_967_295i64) as u64);
    assert_eq!(cpu.v[3] as u64, 5);
    assert_eq!((cpu.v[3] >> 64) as u64, (-4_294_967_295i64 + 7) as u64);
}

#[test]
fn advsimd_scalar_and_vector_fabd() {
    let mut bus = TestBus::new(1024 * 1024);
    let mut cpu = Cpu::new();
    let entry = TEST_RAM_BASE + 0x1000;
    cpu.reset_boot(entry, 0);
    cpu.sys.cpacr_el1 = 3 << 20;

    // Scalar f32: s3 = 1.5, s2 = 4.25 -> fabd s2, s3, s2 (0x7ea2d462) = 2.75
    cpu.v[3] = 1.5f32.to_bits() as u128;
    cpu.v[2] = 4.25f32.to_bits() as u128;
    // Scalar f64: d5 = -3.0, d4 = 2.5 -> fabd d4, d5, d4 (0x7ee4d4a4) = 5.5
    cpu.v[5] = (-3.0f64).to_bits() as u128;
    cpu.v[4] = 2.5f64.to_bits() as u128;
    // Vector 4S: v7 = [1.0, -2.0, 5.0, 0.0], v8 = [3.5, 4.0, 2.0, 0.0] -> fabd v6.4s, v7.4s, v8.4s (0x6ea8d4e6)
    cpu.v[7] = (1.0f32.to_bits() as u128)
        | ((f32::to_bits(-2.0) as u128) << 32)
        | ((f32::to_bits(5.0) as u128) << 64)
        | ((f32::to_bits(0.0) as u128) << 96);
    cpu.v[8] = (3.5f32.to_bits() as u128)
        | ((f32::to_bits(4.0) as u128) << 32)
        | ((f32::to_bits(2.0) as u128) << 64)
        | ((f32::to_bits(0.0) as u128) << 96);

    bus.write_insns(
        entry,
        &[
            0x7ea2_d462, // fabd s2, s3, s2
            0x7ee4_d4a4, // fabd d4, d5, d4
            0x6ea8_d4e6, // fabd v6.4s, v7.4s, v8.4s
            0xD280_0100,
            0xF2B0_8000,
            0xD400_0002,
        ],
    );
    let out = cpu.step_batch(&mut bus, 32);
    assert_eq!(out.reason, ExitReason::SystemOff);

    assert_eq!(f32::from_bits(cpu.v[2] as u32), 2.75);
    assert_eq!(f64::from_bits(cpu.v[4] as u64), 5.5);
    assert_eq!(f32::from_bits(cpu.v[6] as u32), 2.5);
    assert_eq!(f32::from_bits((cpu.v[6] >> 32) as u32), 6.0);
    assert_eq!(f32::from_bits((cpu.v[6] >> 64) as u32), 3.0);
    assert_eq!(f32::from_bits((cpu.v[6] >> 96) as u32), 0.0);

    // Additional edge cases: FABD Vd.2S, Vd.2D, -0.0, +/-inf, negative NaN, and Q=0 sz=1 (UNDEF).
    let mut cpu2 = Cpu::new();
    cpu2.reset_boot(entry, 0);
    cpu2.sys.cpacr_el1 = 3 << 20;
    cpu2.stop_on_undef = true;
    // v1 = [-0.0f32, -inf], v2 = [0.0f32, +inf] -> fabd v0.2s, v1.2s, v2.2s (0x2ea2d420)
    cpu2.v[1] = ((-0.0f32).to_bits() as u128) | ((f32::NEG_INFINITY.to_bits() as u128) << 32);
    cpu2.v[2] = (0.0f32.to_bits() as u128) | ((f32::INFINITY.to_bits() as u128) << 32);
    // v4 = [-NaN f64, -1.25f64], v5 = [0.0f64, 2.75f64] -> fabd v3.2d, v4.2d, v5.2d (0x6ee5d483)
    cpu2.v[4] = (0xFFF8_0000_0000_0001u64 as u128) | (((-1.25f64).to_bits() as u128) << 64);
    cpu2.v[5] = (0.0f64.to_bits() as u128) | ((2.75f64.to_bits() as u128) << 64);
    bus.write_insns(
        entry,
        &[
            0x2ea2_d420, // fabd v0.2s, v1.2s, v2.2s
            0x6ee5_d483, // fabd v3.2d, v4.2d, v5.2d
            0x2ee5_d483, // Q=0, sz=1 -> UNDEFINED
        ],
    );
    let out2 = cpu2.step_batch(&mut bus, 16);
    assert!(matches!(out2.reason, ExitReason::UndefinedInstruction { insn: 0x2ee5_d483, .. }));
    assert_eq!(cpu2.v[0] as u32, 0.0f32.to_bits(), "-0.0 - +0.0 abs must be +0.0");
    assert_eq!(f32::from_bits((cpu2.v[0] >> 32) as u32), f32::INFINITY);
    assert_eq!(cpu2.v[0] >> 64, 0, "upper 64 bits of 2S result must be zero");
    assert!(f64::from_bits(cpu2.v[3] as u64).is_nan());
    assert_eq!((cpu2.v[3] as u64) >> 63, 0, "FABD clears sign bit on negative NaN");
    assert_eq!(f64::from_bits((cpu2.v[3] >> 64) as u64), 4.0);
}

#[test]
fn armv8_crypto_aes_fips197_and_pmull_and_isar0() {
    let mut bus = TestBus::new(0x10_0000);
    let entry = TEST_RAM_BASE;

    // NIST FIPS-197 Appendix C.1 AES-128 test vector:
    // Key:       000102030405060708090a0b0c0d0e0f
    // Plaintext: 00112233445566778899aabbccddeeff
    // Ciphertext: 69c4e0d86a7b0430d8cdb78070b4c55a
    // Round keys k0..k10 for AES-128(0001..0f):
    let rkeys: [[u8; 16]; 11] = [
        [0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f],
        [0xd6, 0xaa, 0x74, 0xfd, 0xd2, 0xaf, 0x72, 0xfa, 0xda, 0xa6, 0x78, 0xf1, 0xd6, 0xab, 0x76, 0xfe],
        [0xb6, 0x92, 0xcf, 0x0b, 0x64, 0x3d, 0xbd, 0xf1, 0xbe, 0x9b, 0xc5, 0x00, 0x68, 0x30, 0xb3, 0xfe],
        [0xb6, 0xff, 0x74, 0x4e, 0xd2, 0xc2, 0xc9, 0xbf, 0x6c, 0x59, 0x0c, 0xbf, 0x04, 0x69, 0xbf, 0x41],
        [0x47, 0xf7, 0xf7, 0xbc, 0x95, 0x35, 0x3e, 0x03, 0xf9, 0x6c, 0x32, 0xbc, 0xfd, 0x05, 0x8d, 0xfd],
        [0x3c, 0xaa, 0xa3, 0xe8, 0xa9, 0x9f, 0x9d, 0xeb, 0x50, 0xf3, 0xaf, 0x57, 0xad, 0xf6, 0x22, 0xaa],
        [0x5e, 0x39, 0x0f, 0x7d, 0xf7, 0xa6, 0x92, 0x96, 0xa7, 0x55, 0x3d, 0xc1, 0x0a, 0xa3, 0x1f, 0x6b],
        [0x14, 0xf9, 0x70, 0x1a, 0xe3, 0x5f, 0xe2, 0x8c, 0x44, 0x0a, 0xdf, 0x4d, 0x4e, 0xa9, 0xc0, 0x26],
        [0x47, 0x43, 0x87, 0x35, 0xa4, 0x1c, 0x65, 0xb9, 0xe0, 0x16, 0xba, 0xf4, 0xae, 0xbf, 0x7a, 0xd2],
        [0x54, 0x99, 0x32, 0xd1, 0xf0, 0x85, 0x57, 0x68, 0x10, 0x93, 0xed, 0x9c, 0xbe, 0x2c, 0x97, 0x4e],
        [0x13, 0x11, 0x1d, 0x7f, 0xe3, 0x94, 0x4a, 0x17, 0xf3, 0x07, 0xa7, 0x8b, 0x4d, 0x2b, 0x30, 0xc5],
    ];
    let plaintext: [u8; 16] = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
    ];
    let expected_ct: [u8; 16] = [
        0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30,
        0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5, 0x5a,
    ];

    let mut cpu = Cpu::new();
    cpu.reset_boot(entry, 0);
    cpu.sys.cpacr_el1 = 3 << 20;
    cpu.stop_on_undef = true;

    // Load round keys k0..k10 into v10..v20 and plaintext into v6.
    // Also place k0 in v0 to exercise exact opcode 0x4e28_4806 (aese v6.16b, v0.16b).
    cpu.v[0] = u128::from_le_bytes(rkeys[0]);
    for (i, rk) in rkeys.iter().enumerate() {
        cpu.v[10 + i] = u128::from_le_bytes(*rk);
    }
    cpu.v[6] = u128::from_le_bytes(plaintext);

    let aese = |rd: u32, rn: u32| 0x4e28_4800 | (rn << 5) | rd;
    let aesd = |rd: u32, rn: u32| 0x4e28_5800 | (rn << 5) | rd;
    let aesmc = |rd: u32, rn: u32| 0x4e28_6800 | (rn << 5) | rd;
    let aesimc = |rd: u32, rn: u32| 0x4e28_7800 | (rn << 5) | rd;
    let eor16b = |rd: u32, rn: u32, rm: u32| 0x6e20_1c00 | (rm << 16) | (rn << 5) | rd;
    assert_eq!(aese(6, 0), 0x4e28_4806);

    let mut code = Vec::new();
    // 10 rounds AES-128 encryption into v6:
    // Round 0 uses v0 (= k0) via exact 0x4e284806; rounds 1..9 use v11..v19; final EOR uses v20 (k10).
    code.push(aese(6, 0));
    code.push(aesmc(6, 6));
    for r in 1..9u32 {
        code.push(aese(6, 10 + r));
        code.push(aesmc(6, 6));
    }
    code.push(aese(6, 19));
    code.push(eor16b(6, 6, 20));

    // Copy ciphertext into v7 (via ORR v7.16b, v6.16b, v6.16b) and decrypt back with Equivalent Inverse Cipher:
    // First apply AESIMC to middle round keys k1..k9 into v21..v29.
    code.push(0x4ea6_1cc7); // orr v7.16b, v6.16b, v6.16b
    for r in 1..10u32 {
        code.push(aesimc(20 + r, 10 + r));
    }
    code.push(aesd(7, 20)); // k10
    code.push(aesimc(7, 7));
    for r in (2..=9u32).rev() {
        code.push(aesd(7, 20 + r));
        code.push(aesimc(7, 7));
    }
    code.push(aesd(7, 21)); // inv_mix(k1)
    code.push(eor16b(7, 7, 10)); // k0

    // PMULL / PMULL2 tests (64x64->128 and 8x8->16):
    // v1 = [lo=0x0123_4567_89ab_cdef, hi=0x8000_0000_0000_0001]
    // v2 = [lo=0xfedc_ba98_7654_3210, hi=0x8000_0000_0000_0003]
    cpu.v[1] = (0x0123_4567_89ab_cdefu64 as u128) | ((0x8000_0000_0000_0001u64 as u128) << 64);
    cpu.v[2] = (0xfedc_ba98_7654_3210u64 as u128) | ((0x8000_0000_0000_0003u64 as u128) << 64);
    // pmull v3.1q, v1.1d, v2.1d (Q=0, U=0, size=11, Rm=2, op=1110, Rn=1, Rd=3)
    code.push(0x0ee2_e023);
    // pmull2 v4.1q, v1.2d, v2.2d (Q=1, U=0, size=11, Rm=2, op=1110, Rn=1, Rd=4)
    code.push(0x4ee2_e024);
    // pmull v5.8h, v1.8b, v2.8b (Q=0, U=0, size=00, Rm=2, op=1110, Rn=1, Rd=5)
    code.push(0x0e22_e025);
    // pmull2 v8.8h, v1.16b, v2.16b (Q=1, U=0, size=00, Rm=2, op=1110, Rn=1, Rd=8)
    code.push(0x4e22_e028);

    // Read ID_AA64ISAR0_EL1 into x1: mrs x1, id_aa64isar0_el1 (op0=3, op1=0, crn=0, crm=6, op2=0)
    code.push(0xd538_0601);
    // PSCI SYSTEM_OFF (clobbers x0)
    code.extend_from_slice(&[0xD280_0100, 0xF2B0_8000, 0xD400_0002]);

    bus.write_insns(entry, &code);
    let out = cpu.step_batch(&mut bus, 128);
    assert_eq!(out.reason, ExitReason::SystemOff);

    assert_eq!(cpu.v[6].to_le_bytes(), expected_ct, "AES-128 FIPS-197 encrypt mismatch");
    assert_eq!(cpu.v[7].to_le_bytes(), plaintext, "AES-128 FIPS-197 decrypt mismatch");

    // Verify 64-bit PMULL2: (x^63 + 1) * (x^63 + x + 1) = x^126 + x^64 + x + 1
    let expected_pmull2: u128 = (1u128 << 126) ^ (1u128 << 64) ^ 3u128;
    assert_eq!(cpu.v[4], expected_pmull2, "PMULL2 64x64->128 mismatch");

    // Reference check for 64-bit PMULL on low lanes
    let mut ref_pmull = 0u128;
    for i in 0..64 {
        if ((0xfedc_ba98_7654_3210u64 >> i) & 1) != 0 {
            ref_pmull ^= (0x0123_4567_89ab_cdefu64 as u128) << i;
        }
    }
    assert_eq!(cpu.v[3], ref_pmull, "PMULL 64x64->128 mismatch");

    // Verify 8-bit PMULL/PMULL2 lane 0 (0xef * 0x10 = 0x0ef0 in GF(2)) and upper lane 0 (0x01 * 0x03 = 0x0003)
    assert_eq!((cpu.v[5] & 0xFFFF) as u16, 0x0ef0, "PMULL 8B->8H lane 0 mismatch");
    assert_eq!((cpu.v[8] & 0xFFFF) as u16, 0x0003, "PMULL2 16B->8H lane 0 mismatch");

    // Verify ID_AA64ISAR0_EL1 advertises AES = 2 (AES + PMULL) and SHA2 = 2 (SHA-256 + SHA-512)
    let isar0 = cpu.x[1];
    assert_eq!((isar0 >> 4) & 0xF, 2, "ID_AA64ISAR0_EL1.AES must be 2");
    assert_eq!((isar0 >> 12) & 0xF, 2, "ID_AA64ISAR0_EL1.SHA2 must be 2");
}

#[test]
fn armv8_crypto_sha256_fips180_4_abc() {
    let mut bus = TestBus::new(0x10_0000);
    let entry = TEST_RAM_BASE;

    // NIST FIPS 180-4 SHA-256("abc") =
    // ba7816bf 8f01cfea 414140de 5dae2223 b00361a3 96177a9c b410ff61 f20015ad
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let pack4 = |w: [u32; 4]| -> u128 {
        (w[0] as u128)
            | ((w[1] as u128) << 32)
            | ((w[2] as u128) << 64)
            | ((w[3] as u128) << 96)
    };

    let mut cpu = Cpu::new();
    cpu.reset_boot(entry, 0);
    cpu.sys.cpacr_el1 = 3 << 20;
    cpu.stop_on_undef = true;

    // Initial SHA-256 IV in v0 (abcd) and v1 (efgh)
    let iv0 = [0x6a09e667u32, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a];
    let iv1 = [0x510e527fu32, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    cpu.v[0] = pack4(iv0);
    cpu.v[1] = pack4(iv1);
    // Message block for "abc" (padded big-endian u32 words) in v4..v7
    cpu.v[4] = pack4([0x61626380, 0, 0, 0]);
    cpu.v[5] = 0;
    cpu.v[6] = 0;
    cpu.v[7] = pack4([0, 0, 0, 24]);

    // Store K table at TEST_RAM_BASE + 0x1000
    let k_addr = TEST_RAM_BASE + 0x1000;
    for (i, &kw) in K.iter().enumerate() {
        let off = (k_addr - TEST_RAM_BASE) as usize + i * 4;
        bus.ram[off..off + 4].copy_from_slice(&kw.to_le_bytes());
    }
    cpu.x[0] = k_addr;

    let ldr_q = |rt: u32, rn: u32, imm16: u32| 0x3dc0_0000 | (imm16 << 10) | (rn << 5) | rt;
    let add4s = |rd: u32, rn: u32, rm: u32| 0x4ea0_8400 | (rm << 16) | (rn << 5) | rd;
    let mov16b = |rd: u32, rn: u32| 0x4ea0_1c00 | (rn << 16) | (rn << 5) | rd;
    let sha256h = |rd: u32, rn: u32, rm: u32| 0x5e00_4000 | (rm << 16) | (rn << 5) | rd;
    let sha256h2 = |rd: u32, rn: u32, rm: u32| 0x5e00_5000 | (rm << 16) | (rn << 5) | rd;
    let sha256su0 = |rd: u32, rn: u32| 0x5e28_2800 | (rn << 5) | rd;
    let sha256su1 = |rd: u32, rn: u32, rm: u32| 0x5e00_6000 | (rm << 16) | (rn << 5) | rd;
    assert_eq!(sha256su0(4, 5), 0x5e28_28a4);

    let mut code = Vec::new();
    // Save initial IV in v8, v9
    code.push(mov16b(8, 0));
    code.push(mov16b(9, 1));
    // 16 groups of 4 rounds (64 rounds total)
    for grp in 0..16u32 {
        let w0 = 4 + (grp % 4);
        let w1 = 4 + ((grp + 1) % 4);
        let w2 = 4 + ((grp + 2) % 4);
        let w3 = 4 + ((grp + 3) % 4);
        // Load K[grp*4..grp*4+4] into v2, compute v3 = w0 + K
        code.push(ldr_q(2, 0, grp));
        code.push(add4s(3, w0, 2));
        // Save v0 into v10, run SHA256H + SHA256H2
        code.push(mov16b(10, 0));
        code.push(sha256h(0, 1, 3));
        code.push(sha256h2(1, 10, 3));
        // Advance message schedule for next 4 words (not needed on final 4 groups)
        if grp < 12 {
            code.push(sha256su0(w0, w1));
            code.push(sha256su1(w0, w2, w3));
        }
    }
    // Add initial IV back
    code.push(add4s(0, 0, 8));
    code.push(add4s(1, 1, 9));
    // PSCI SYSTEM_OFF
    code.extend_from_slice(&[0xD280_0100, 0xF2B0_8000, 0xD400_0002]);

    bus.write_insns(entry, &code);
    let out = cpu.step_batch(&mut bus, 256);
    assert_eq!(out.reason, ExitReason::SystemOff);

    let expected_abcd = pack4([0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223]);
    let expected_efgh = pack4([0xb00361a3, 0x96177a9c, 0xb410ff61, 0xf20015ad]);
    assert_eq!(cpu.v[0], expected_abcd, "SHA-256(\"abc\") abcd mismatch");
    assert_eq!(cpu.v[1], expected_efgh, "SHA-256(\"abc\") efgh mismatch");
}

#[test]
fn test_scalar_fp_3src_fnmadd_fnmsub_and_f16_conversions() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Cpu::new();
    let entry = TEST_RAM_BASE + 0x1000;
    cpu.pc = entry;
    cpu.sys.cpacr_el1 = 3 << 20;

    // d0 = 3.0, d1 = 4.0, d2 = 10.0
    cpu.v[0] = 3.0f64.to_bits() as u128;
    cpu.v[1] = 4.0f64.to_bits() as u128;
    cpu.v[2] = 10.0f64.to_bits() as u128;

    let code: [u32; 8] = [
        // fmadd d3, d0, d1, d2  => 10 + 3*4 = 22.0
        0x1F41_0803,
        // fmsub d4, d0, d1, d2  => 10 - 3*4 = -2.0
        0x1F41_8804,
        // fnmadd d5, d0, d1, d2 => -10 - 3*4 = -22.0
        0x1F61_0805,
        // fnmsub d6, d0, d1, d2 => -10 + 3*4 = 2.0
        0x1F61_8806,
        // fcvt h7, d3 (22.0 -> f16 0x4D80)
        0x1E63_C067,
        // fcvt s8, h7 (f16 -> f32 22.0)
        0x1EE2_40E8,
        // fcvt d9, h7 (f16 -> f64 22.0)
        0x1EE2_C0E9,
        // PSCI SYSTEM_OFF
        0xD400_0002,
    ];
    cpu.x[0] = 0x8400_0008;
    bus.write_insns(entry, &code);
    let out = cpu.step_batch(&mut bus, 32);
    assert_eq!(out.reason, ExitReason::SystemOff);

    assert_eq!(f64::from_bits(cpu.v[3] as u64), 22.0);
    assert_eq!(f64::from_bits(cpu.v[4] as u64), -2.0);
    assert_eq!(f64::from_bits(cpu.v[5] as u64), -22.0);
    assert_eq!(f64::from_bits(cpu.v[6] as u64), 2.0);
    assert_eq!(cpu.v[7] as u16, 0x4D80);
    assert_eq!(f32::from_bits(cpu.v[8] as u32), 22.0);
    assert_eq!(f64::from_bits(cpu.v[9] as u64), 22.0);
}

#[test]
fn test_advsimd_accelerate_and_mlx_fp_ops() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Cpu::new();
    let entry = TEST_RAM_BASE + 0x1000;
    cpu.pc = entry;
    cpu.sys.cpacr_el1 = 3 << 20;

    let pack4f = |a: [f32; 4]| -> u128 {
        (a[0].to_bits() as u128)
            | ((a[1].to_bits() as u128) << 32)
            | ((a[2].to_bits() as u128) << 64)
            | ((a[3].to_bits() as u128) << 96)
    };
    let unpack4f = |v: u128| -> [f32; 4] {
        [
            f32::from_bits(v as u32),
            f32::from_bits((v >> 32) as u32),
            f32::from_bits((v >> 64) as u32),
            f32::from_bits((v >> 96) as u32),
        ]
    };

    // v0 = [2.0, 3.0, 4.0, 5.0], v1 = [1.5, -2.5, 6.25, 0.5]
    cpu.v[0] = pack4f([2.0, 3.0, 4.0, 5.0]);
    cpu.v[1] = pack4f([1.5, -2.5, 6.25, 0.5]);
    cpu.v[2] = pack4f([10.0, 20.0, 30.0, 40.0]);
    // v10 = 4 x f16: [1.0 (0x3C00), -2.0 (0xC000), 0.5 (0x3800), 6.5 (0x4680)]
    cpu.v[10] = (0x3C00u128)
        | ((0xC000u128) << 16)
        | ((0x3800u128) << 32)
        | ((0x4680u128) << 48);

    let code: [u32; 11] = [
        // fmul.4s v3, v0, v1[2]  (v0 * 6.25)
        0x4F81_9803,
        // fmla.4s v2, v0, v1[0]  (v2 + v0 * 1.5)
        0x4F81_1002,
        // fmaxnm.4s v4, v0, v1   ([2.0, 3.0, 6.25, 5.0])
        0x4E21_C404,
        // faddp.2s s5, v0        (2.0 + 3.0 = 5.0)
        0x7E30_D805,
        // fmaxv.4s s6, v1        (6.25)
        0x6E30_F826,
        // faddp.4s v7, v0, v1    ([5.0, 9.0, -1.0, 6.75])
        0x6E21_D407,
        // fcvtl v8.4s, v10.4h    ([1.0, -2.0, 0.5, 6.5])
        0x0E21_7948,
        // fcvtn v9.4h, v8.4s     (roundtrip back to v10)
        0x0E21_6909,
        // frintm.4s v11, v1      ([1.0, -3.0, 6.0, 0.0])
        0x4E21_982B,
        // pacia x1, x2 (pass-through when PAC is disabled)
        0xDAC1_0041,
        // PSCI SYSTEM_OFF
        0xD400_0002,
    ];
    cpu.x[0] = 0x8400_0008;
    cpu.x[1] = 0x1234_5678_9ABC_DEF0;
    cpu.x[2] = 0xCAFE;
    bus.write_insns(entry, &code);
    let out = cpu.step_batch(&mut bus, 32);
    assert_eq!(out.reason, ExitReason::SystemOff);

    assert_eq!(unpack4f(cpu.v[3]), [12.5, 18.75, 25.0, 31.25]);
    assert_eq!(unpack4f(cpu.v[2]), [13.0, 24.5, 36.0, 47.5]);
    assert_eq!(unpack4f(cpu.v[4]), [2.0, 3.0, 6.25, 5.0]);
    assert_eq!(f32::from_bits(cpu.v[5] as u32), 5.0);
    assert_eq!(f32::from_bits(cpu.v[6] as u32), 6.25);
    assert_eq!(unpack4f(cpu.v[7]), [5.0, 9.0, -1.0, 6.75]);
    assert_eq!(unpack4f(cpu.v[8]), [1.0, -2.0, 0.5, 6.5]);
    assert_eq!(cpu.v[9] as u64, cpu.v[10] as u64);
    assert_eq!(unpack4f(cpu.v[11]), [1.0, -3.0, 6.0, 0.0]);
    assert_eq!(cpu.x[1], 0x1234_5678_9ABC_DEF0);
}

#[test]
fn test_pac_branch_and_return_passthrough() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Cpu::new();
    let entry = TEST_RAM_BASE + 0x1000;
    let target = TEST_RAM_BASE + 0x2000;
    cpu.pc = entry;
    cpu.x[0] = 0x8400_0008;
    cpu.x[30] = target;

    // entry: retaa -> jumps to x30 (target)
    bus.write_insns(entry, &[0xD65F_0BFF]);
    // target: hvc #0 (PSCI SYSTEM_OFF)
    bus.write_insns(target, &[0xD400_0002]);

    let out = cpu.step_batch(&mut bus, 16);
    assert_eq!(out.reason, ExitReason::SystemOff);
    assert_eq!(cpu.pc, target + 4);
}

#[test]
fn braa_blraa_pac_register_branches_do_not_trap() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Cpu::new();
    let entry = TEST_RAM_BASE + 0x1000;
    let fn_a = TEST_RAM_BASE + 0x2000;
    let fn_b = TEST_RAM_BASE + 0x3000;
    let fn_c = TEST_RAM_BASE + 0x4000;
    cpu.reset_boot(entry, 0);
    cpu.stop_on_undef = true;

    // X16 = fn_a, X17 = modifier, X18 = fn_b, X19 = fn_c
    cpu.x[16] = fn_a;
    cpu.x[17] = 0x1234_5678;
    cpu.x[18] = fn_b;
    cpu.x[19] = fn_c;

    // entry: blraa x16, x17 (0xd73f0a11) -> sets X30 = entry+4, jumps to fn_a
    // entry+4: mov x0, #0x8400_0008; hvc #0 (PSCI SYSTEM_OFF)
    bus.write_insns(
        entry,
        &[
            0xD73F_0A11, // blraa x16, x17 (bit24=1, opc=9, op3=2)
            0xD280_0100,
            0xF2B0_8000,
            0xD400_0002,
        ],
    );
    // fn_a: mov x1, #0x11; braa x18, x17 (0xd71f0a51) -> jumps to fn_b
    bus.write_insns(
        fn_a,
        &[
            0xD280_0221, // mov x1, #0x11
            0xD71F_0A51, // braa x18, x17 (bit24=1, opc=8, op3=2)
        ],
    );
    // fn_b: mov x2, #0x22; brab x19, x17 (0xd71f0e71) -> jumps to fn_c
    bus.write_insns(
        fn_b,
        &[
            0xD280_0442, // mov x2, #0x22
            0xD71F_0E71, // brab x19, x17 (bit24=1, opc=8, op3=3)
        ],
    );
    // fn_c: mov x3, #0x33; ret (returns to entry+4 via X30 from blraa)
    bus.write_insns(
        fn_c,
        &[
            0xD280_0663, // mov x3, #0x33
            0xD65F_03C0, // ret
        ],
    );

    let out = cpu.step_batch(&mut bus, 32);
    assert_eq!(out.reason, ExitReason::SystemOff);
    assert!(cpu.undef_log.is_empty(), "BRAA/BLRAA must not fire UndefExc");
    assert_eq!(cpu.x[1], 0x11);
    assert_eq!(cpu.x[2], 0x22);
    assert_eq!(cpu.x[3], 0x33);
    assert_eq!(cpu.x[30], entry + 4);

    // Also verify the exact instruction encoding reported in the CPU profile: 0xd71f0a11 (BRAA X16, X17)
    let mut cpu2 = Cpu::new();
    cpu2.reset_boot(entry, 0);
    cpu2.stop_on_undef = true;
    cpu2.x[16] = fn_c;
    cpu2.x[17] = 0xCAFE;
    cpu2.x[30] = entry + 4;
    bus.write_insns(entry, &[0xD71F_0A11, 0xD280_0100, 0xF2B0_8000, 0xD400_0002]);
    let out2 = cpu2.step_batch(&mut bus, 16);
    assert_eq!(out2.reason, ExitReason::SystemOff);
    assert_eq!(cpu2.x[3], 0x33);
}

#[test]
fn jit_cpu_state_and_fast_tlb_abi_offsets() {
    use crate::jit_abi::{FastTlbEntry, JitChainEntry, JitCpuState};
    use core::mem::{align_of, offset_of, size_of};

    assert_eq!(size_of::<JitCpuState>(), 992);
    assert_eq!(align_of::<JitCpuState>(), 16);
    assert_eq!(offset_of!(JitCpuState, x), 0);
    assert_eq!(offset_of!(JitCpuState, sp_el0), 248);
    assert_eq!(offset_of!(JitCpuState, sp_el1), 256);
    assert_eq!(offset_of!(JitCpuState, sp_active), 264);
    assert_eq!(offset_of!(JitCpuState, pc), 272);
    assert_eq!(offset_of!(JitCpuState, pstate), 280);
    assert_eq!(offset_of!(JitCpuState, v), 288);
    assert_eq!(offset_of!(JitCpuState, insn_count), 800);
    assert_eq!(offset_of!(JitCpuState, insn_budget), 808);
    assert_eq!(offset_of!(JitCpuState, tlb_gen_shifted), 812);
    assert_eq!(offset_of!(JitCpuState, tlb_ptr), 816);
    assert_eq!(offset_of!(JitCpuState, tlb_mask), 820);
    assert_eq!(offset_of!(JitCpuState, tlb_page_shift), 824);
    assert_eq!(offset_of!(JitCpuState, ram_base_ptr), 828);
    assert_eq!(offset_of!(JitCpuState, el_perm_read), 832);
    assert_eq!(offset_of!(JitCpuState, el_perm_write), 836);
    assert_eq!(offset_of!(JitCpuState, exit_reason), 840);
    assert_eq!(offset_of!(JitCpuState, _pad0), 844);
    assert_eq!(offset_of!(JitCpuState, exit_arg), 848);
    assert_eq!(offset_of!(JitCpuState, jit_chain_ptr), 856);
    assert_eq!(offset_of!(JitCpuState, jit_epoch), 860);
    assert_eq!(offset_of!(JitCpuState, fpcr), 864);
    assert_eq!(offset_of!(JitCpuState, fpsr), 868);
    assert_eq!(offset_of!(JitCpuState, excl_valid), 872);

    assert_eq!(size_of::<FastTlbEntry>(), 16);
    assert_eq!(offset_of!(FastTlbEntry, va_page), 0);
    assert_eq!(offset_of!(FastTlbEntry, host_ram_ptr), 8);
    assert_eq!(offset_of!(FastTlbEntry, meta), 12);

    assert_eq!(size_of::<JitChainEntry>(), 16);
    assert_eq!(offset_of!(JitChainEntry, va), 0);
    assert_eq!(offset_of!(JitChainEntry, slot), 8);
    assert_eq!(offset_of!(JitChainEntry, epoch), 12);
}

#[test]
fn fast_tlb_16k_granule_targeted_tlbi_dc_zva_and_ic_ivau() {
    let mut bus = TestBus::new(2 * 1024 * 1024);
    let mut cpu = Cpu::new();
    cpu.reset_boot(TEST_RAM_BASE, 0);

    // 16 KiB granule for both TTBR0 (TG0=10) and TTBR1 (TG1=01), T0SZ=28, T1SZ=28 (36-bit VA -> L2+L3).
    // L2 covers bits [35:25] (11 bits, 2048 entries), L3 covers bits [24:14] (11 bits, 2048 entries).
    let ttbr0_l2 = TEST_RAM_BASE + 0x10000;
    let ttbr0_l3 = TEST_RAM_BASE + 0x14000;
    let ttbr1_l2 = TEST_RAM_BASE + 0x18000;
    let ttbr1_l3 = TEST_RAM_BASE + 0x1C000;

    let user_pa_0 = TEST_RAM_BASE + 0x40000; // 16 KiB aligned
    let user_pa_1 = TEST_RAM_BASE + 0x44000;
    let kern_pa_0 = TEST_RAM_BASE + 0x48000;

    // L2[0] -> L3 table (valid + table = 0b11)
    bus.write_u64(ttbr0_l2, ttbr0_l3 | 0b11);
    bus.write_u64(ttbr1_l2, ttbr1_l3 | 0b11);

    // Non-global (nG=bit 11) user pages at VA 0x0000_0000 and 0x0000_4000 (EL0/EL1 RW: AP1=1, AP2=0, AF=1)
    let user_flags = (1u64 << 11) | (1u64 << 10) | (1u64 << 6) | 0b11;
    bus.write_u64(ttbr0_l3, user_pa_0 | user_flags);
    bus.write_u64(ttbr0_l3 + 8, user_pa_1 | user_flags);

    // Global (nG=0) kernel page at VA 0xFFFF_FFF0_0000_8000 (L3[2], distinct TLB slot from VA 0x0 / 0x4000)
    let kern_flags = (1u64 << 10) | 0b11;
    bus.write_u64(ttbr1_l3 + 16, kern_pa_0 | kern_flags);

    let tcr_16k = 28u64 | (0b10u64 << 14) | (28u64 << 16) | (0b01u64 << 30);
    cpu.sys.tcr_el1 = tcr_16k;
    cpu.sys.ttbr0_el1 = (1u64 << 48) | ttbr0_l2; // ASID = 1
    cpu.sys.ttbr1_el1 = ttbr1_l2;
    cpu.sys.sctlr_el1 |= 1; // MMU enable
    cpu.update_tlb_granule();
    cpu.flush_tlb_all();
    assert_eq!(cpu.tlb_page_shift, 14, "expected 16 KiB Fast-TLB granule");

    // 1. Accessing all four 4 KiB sub-pages inside a single 16 KiB page causes ONLY 1 TLB miss!
    let kern_va = 0xFFFF_FFF0_0000_8000u64;
    bus.write_u64(kern_pa_0, 0xAAAA);
    bus.write_u64(kern_pa_0 + 0x1000, 0xBBBB);
    bus.write_u64(kern_pa_0 + 0x2000, 0xCCCC);
    bus.write_u64(kern_pa_0 + 0x3000, 0xDDDD);
    assert_eq!(mmu::load_u64(&mut cpu, &mut bus, kern_va), Some(0xAAAA));
    assert_eq!(cpu.tlb_misses, 1);
    assert_eq!(mmu::load_u64(&mut cpu, &mut bus, kern_va + 0x1000), Some(0xBBBB));
    assert_eq!(mmu::load_u64(&mut cpu, &mut bus, kern_va + 0x2000), Some(0xCCCC));
    assert_eq!(mmu::load_u64(&mut cpu, &mut bus, kern_va + 0x3000), Some(0xDDDD));
    assert_eq!(cpu.tlb_misses, 1, "16 KiB TLB must cover all 4x 4 KiB sub-pages with 1 miss");

    // 2. Populate non-global user VA 0x0000_0000 (ASID 1) and VA 0x0000_4000 (ASID 1).
    bus.write_u64(user_pa_0, 0x1111);
    bus.write_u64(user_pa_1, 0x2222);
    assert_eq!(mmu::load_u64(&mut cpu, &mut bus, 0x0000), Some(0x1111));
    assert_eq!(mmu::load_u64(&mut cpu, &mut bus, 0x4000), Some(0x2222));
    assert_eq!(cpu.tlb_misses, 3);

    // 3. Targeted TLBI VAE1IS on VA 0x0000 (ASID 1): invalidates ONLY 0x0000, preserves kern_va and 0x4000!
    cpu.flush_tlb_va(0x0000, Some(1));
    assert_eq!(mmu::load_u64(&mut cpu, &mut bus, kern_va), Some(0xAAAA));
    assert_eq!(mmu::load_u64(&mut cpu, &mut bus, 0x4000), Some(0x2222));
    assert_eq!(cpu.tlb_misses, 3, "targeted TLBI VAE1IS must preserve kernel and sibling user TLB entries");
    assert_eq!(mmu::load_u64(&mut cpu, &mut bus, 0x0000), Some(0x1111));
    assert_eq!(cpu.tlb_misses, 4, "invalidated VA 0x0000 must re-walk");

    // 4. Targeted TLBI ASIDE1IS on ASID 1: invalidates ONLY non-global ASID 1 entries, preserves global kern_va!
    cpu.flush_tlb_asid(1);
    assert_eq!(mmu::load_u64(&mut cpu, &mut bus, kern_va), Some(0xAAAA));
    assert_eq!(cpu.tlb_misses, 4, "TLBI ASIDE1IS must keep global kernel TTBR1 entries hot");
    assert_eq!(mmu::load_u64(&mut cpu, &mut bus, 0x0000), Some(0x1111));
    assert_eq!(cpu.tlb_misses, 5);

    // 5. Fast DC ZVA zeroes 64 bytes in a single TLB hit.
    for i in 0..8u64 {
        bus.write_u64(kern_pa_0 + 0x100 + i * 8, 0xDEAD_BEEF_CAFE_BABE);
    }
    let misses_before_zva = cpu.tlb_misses;
    assert!(mmu::zero_line_64(&mut cpu, &mut bus, kern_va + 0x100));
    assert_eq!(cpu.tlb_misses, misses_before_zva);
    for i in 0..8u64 {
        assert_eq!(bus.read_u64(kern_pa_0 + 0x100 + i * 8), 0);
    }

    // 6. Per-page IC IVAU + SMC bitmap invalidation (BEAM JIT-on-JIT safety).
    cpu.init_jit_for_ram(bus.ram.len(), 64);
    cpu.register_jit_page(user_pa_0, 0x0000, 100, TEST_RAM_BASE).unwrap();
    cpu.register_jit_page(user_pa_1, 0x4000, 101, TEST_RAM_BASE).unwrap();
    let epoch_before = cpu.jit_epoch;

    // IC IVAU on non-JIT kernel page must be a no-op (no epoch bump, no invalidation queued).
    cpu.invalidate_ic_va(&mut bus, kern_va);
    assert_eq!(cpu.jit_epoch, epoch_before);
    assert!(cpu.jit_invalidations.is_empty());

    // IC IVAU on user_pa_0 must invalidate ONLY user_pa_0, keeping user_pa_1 compiled!
    cpu.invalidate_ic_va(&mut bus, 0x0000);
    assert_eq!(cpu.jit_epoch, epoch_before + 1);
    assert_eq!(cpu.jit_invalidations.pop_front(), Some(user_pa_0));
    assert!(!cpu.pa_page_has_jit_code(user_pa_0, 12, TEST_RAM_BASE));
    assert!(cpu.pa_page_has_jit_code(user_pa_1, 12, TEST_RAM_BASE));

    // Store to user_pa_1 (which still has FAST_TLB_FLAG_HAS_JIT_CODE) must trap SMC & invalidate user_pa_1!
    assert!(mmu::store_u64(&mut cpu, &mut bus, 0x4000, 0x9999));
    assert_eq!(cpu.jit_invalidations.pop_front(), Some(user_pa_1));
    assert!(!cpu.pa_page_has_jit_code(user_pa_1, 12, TEST_RAM_BASE));
}

#[test]
fn wall_clock_timer_true_wfi_idle_and_zero_ms_rx_wake() {
    use crate::timer::TIMER_FREQ_HZ;

    let mut bus = TestBus::new(1024 * 1024);
    bus.gic = GicV2::new_v3();
    let mut cpu = Cpu::new();
    let entry = TEST_RAM_BASE + 0x1000;
    let vbar = TEST_RAM_BASE + 0x4000;
    cpu.reset_boot(entry, 0);
    cpu.sys.vbar_el1 = vbar;

    // Enable GICv3 Group 0 FIQ for virtual timer PPI 27.
    bus.gic.write_dist(0x000, 4, 0x13);
    bus.gic.write_redist(0x0014, 4, 0);
    bus.gic.write_redist(0x10080, 4, 0);
    bus.gic.write_redist(0x10100, 4, 1 << TIMER_PPI_VIRT);
    bus.gic.write_redist(0x10400 + TIMER_PPI_VIRT as u64, 1, 0x00);
    bus.gic.write_icc_pmr(0xFF);
    bus.gic.write_icc_igrpen0(1);

    // Arm virtual timer 16 ms ahead (384,000 ticks @ 24 MHz), matching XNU serial_keyboard_poll.
    let poll_ticks = (TIMER_FREQ_HZ * 16) / 1000;
    cpu.timer.write_virt_cval(poll_ticks);
    cpu.timer.write_virt_ctl(1);
    cpu.pstate &= !PSTATE_F;

    // Guest loop: WFI; B -4
    bus.write_insns(entry, &[0xD503_207F, 0x17FF_FFFF]);
    // FIQ vector at VBAR + 0x300: ack IAR0, EOIR0, increment x20, re-arm timer +16ms, ERET
    // Simpler: ack IAR0, EOIR0, mov x20, #1, PSCI SYSTEM_OFF
    bus.write_insns(
        vbar + 0x300,
        &[
            0xD538_C813, // mrs x19, ICC_IAR0_EL1
            0xD518_C833, // msr ICC_EOIR0_EL1, x19
            0xD280_0034, // mov x20, #1
            0xD280_0100, // mov x0, #8
            0xF2B0_8000, // movk x0, #0x8400, lsl #16
            0xD400_0002, // hvc #0 (SYSTEM_OFF)
        ],
    );

    // 1. In wall-clock mode at t=0, WFI MUST NOT warp; it must return WfiIdle with ~16 ms deadline!
    let out1 = cpu.step_batch_with_time(&mut bus, 1000, 1_000_000_000);
    assert_eq!(out1.reason, ExitReason::WfiIdle);
    assert_eq!(cpu.wfi_idle_count, 1);
    let dl_ns = cpu.next_timer_deadline_ns.expect("expected armed timer deadline");
    assert!(
        (15_000_000..=16_500_000).contains(&dl_ns),
        "expected ~16 ms deadline, got {dl_ns} ns"
    );
    assert_eq!(cpu.x[20], 0, "FIQ must not have fired yet");

    // 2. Advancing host time by 5 ms still sleeps in WfiIdle (~11 ms left).
    let out2 = cpu.step_batch_with_time(&mut bus, 1000, 1_005_000_000);
    assert_eq!(out2.reason, ExitReason::WfiIdle);
    assert_eq!(cpu.wfi_idle_count, 2);
    let dl2_ns = cpu.next_timer_deadline_ns.unwrap();
    assert!((10_000_000..=11_500_000).contains(&dl2_ns), "got {dl2_ns} ns");

    // 3. 0 ms CLI echo trick: console RX arrives at t=5 ms -> warps ONLY this WFI -> instant FIQ!
    bus.pending_console_rx = true;
    cpu.arm_console_wfi_wake(1);
    let out3 = cpu.step_batch_with_time(&mut bus, 1000, 1_005_000_000);
    assert_eq!(out3.reason, ExitReason::SystemOff);
    assert_eq!(cpu.x[20], 1, "0 ms RX wakeup must deliver timer FIQ immediately");
    assert_eq!(cpu.x[19], TIMER_PPI_VIRT as u64);

    // 4. Sub-millisecond (5 us) WFI deadline in wall-clock mode fast-forwards inline without
    // yielding WfiIdle to browser setTimeout clamping.
    bus.pending_console_rx = false;
    let wfi_before = cpu.wfi_idle_count;
    cpu.reset_boot(entry, 0);
    cpu.sys.vbar_el1 = vbar;
    cpu.pstate &= !PSTATE_F;
    let short_ticks = (TIMER_FREQ_HZ * 5) / 1_000_000;
    cpu.timer.write_virt_cval(short_ticks);
    cpu.timer.write_virt_ctl(1);
    let out4 = cpu.step_batch_with_time(&mut bus, 1000, 2_000_000_000);
    assert_eq!(out4.reason, ExitReason::SystemOff);
    assert_eq!(cpu.x[20], 1, "5 us WFI deadline must fire inline inside the batch");
    assert_eq!(
        cpu.wfi_idle_count, wfi_before,
        "sub-ms WFI must not increment WfiIdle exits"
    );
}

#[test]
fn jit_hot_page_profiling_dispatch_and_smc_invalidation() {
    use crate::jit_abi::JIT_EXIT_BUDGET;

    let mut bus = TestBus::new(256 * 1024);
    let mut cpu = Cpu::new();
    let page_a = TEST_RAM_BASE + 0x1000;
    let page_b = TEST_RAM_BASE + 0x2000;
    cpu.reset_boot(page_a, 0);
    cpu.init_jit_for_ram(bus.ram.len(), 3);

    // Ping-pong between page_a and page_b so page_a crosses hot_threshold=3.
    // page_a: add x1, x1, #1; b page_b
    // page_b: b page_a
    bus.write_insns(page_a, &[0x9100_0421, 0x1400_03FF]);
    bus.write_insns(page_b, &[0x17FF_FC00]);

    let out1 = cpu.step_batch(&mut bus, 20);
    assert_eq!(out1.reason, ExitReason::StepLimit);
    assert!(
        cpu.jit_compile_queue.iter().any(|&(pa, _, _)| pa == page_a),
        "hot page_a must be enqueued for JIT compilation"
    );

    // Register mock JIT slot 77 for page_a and dispatch through step_batch_with_time_and_jit.
    cpu.register_jit_page(page_a, page_a, 77, TEST_RAM_BASE).unwrap();
    cpu.pc = page_a;
    let mut dispatched_slots = Vec::new();
    let out2 = cpu.step_batch_with_time_and_jit(&mut bus, 100, None, &mut |c, _b, slot, pc_off| {
        dispatched_slots.push((slot, pc_off));
        // Simulate compiled Wasm block mutating JitCpuState directly.
        c.jit_state.x[1] += 50;
        c.jit_state.insn_count += 50;
        c.jit_state.pc = page_b;
        c.sync_from_jit_state();
        JIT_EXIT_BUDGET
    });
    assert_eq!(out2.reason, ExitReason::StepLimit);
    assert!(!dispatched_slots.is_empty());
    assert_eq!(dispatched_slots[0], (77, 0));
    assert!(cpu.jit_insns_executed >= 50);
    assert!(cpu.x[1] >= 50);

    // Writing to page_a must trigger SMC invalidation and enqueue page_a in jit_invalidations.
    assert!(mmu::store_u32(&mut cpu, &mut bus, page_a, 0xD503_201F));
    assert_eq!(cpu.jit_invalidations.pop_front(), Some(page_a));
    assert_eq!(cpu.jit_page_slots[((page_a - TEST_RAM_BASE) >> 12) as usize], 0);
}

#[test]
fn smp_gicr_typer_last_bit_sgi_and_psci_lifecycle() {
    use crate::smp::{
        GicCpuInterface, SmpShared, GICR_VCPU_STRIDE, PSCI_AFFINITY_OFF, PSCI_AFFINITY_ON,
        PSCI_AFFINITY_ON_PENDING, PSCI_RET_ALREADY_ON, PSCI_RET_INVALID_PARAMETERS,
        PSCI_RET_SUCCESS, VCPU_STATE_RUNNING,
    };
    use std::sync::atomic::Ordering;

    let smp = SmpShared::new(16);
    assert_eq!(smp.gic.gicr_region_size(), 16 * GICR_VCPU_STRIDE);

    // GICR_TYPER: Aff0 = cpu, Processor_Number = cpu, Last (bit 4) set ONLY on vcpu == 15.
    for cpu in 0..16u64 {
        let typer = smp.gic.read_redist(cpu * GICR_VCPU_STRIDE + 0x0008, 8);
        assert_eq!((typer >> 32) as u32, cpu as u32);
        assert_eq!(((typer >> 8) & 0xFFFF) as u32, cpu as u32);
        let is_last = (typer & (1 << 4)) != 0;
        assert_eq!(is_last, cpu == 15);
    }

    // PSCI_CPU_ON + PSCI_AFFINITY_INFO lifecycle for vCPUs 0..15.
    assert_eq!(smp.psci_affinity_info(0), PSCI_AFFINITY_ON);
    assert_eq!(smp.psci_affinity_info(15), PSCI_AFFINITY_OFF);
    assert_eq!(smp.psci_affinity_info(16), PSCI_RET_INVALID_PARAMETERS);
    assert_eq!(smp.psci_cpu_on(0, 0x4100_0000, 0), PSCI_RET_ALREADY_ON);
    assert_eq!(smp.psci_cpu_on(16, 0x4100_0000, 0), PSCI_RET_INVALID_PARAMETERS);

    assert_eq!(smp.psci_cpu_on(7, 0x4200_1000, 77), PSCI_RET_SUCCESS);
    assert_eq!(smp.psci_affinity_info(7), PSCI_AFFINITY_ON_PENDING);
    assert_eq!(smp.vcpus[7].boot_pc.load(Ordering::Acquire), 0x4200_1000);
    assert_eq!(smp.vcpus[7].boot_x0.load(Ordering::Acquire), 77);
    smp.vcpus[7].state.store(VCPU_STATE_RUNNING, Ordering::Release);
    assert_eq!(smp.psci_affinity_info(7), PSCI_AFFINITY_ON);
    assert_eq!(smp.psci_cpu_on(7, 0x4200_1000, 77), PSCI_RET_ALREADY_ON);

    // ICC_SGI0R_EL1: Group 0 FIQ delivery for cross-CPU IPI + self-IPI (PDArmCPU.cpp:419-428).
    smp.gic.write_dist(0, 0x000, 4, 0x13); // ARE | ENGRP0 | ENGRP1
    let mut cpu0_if = GicCpuInterface::new();
    let mut cpu7_if = GicCpuInterface::new();
    cpu0_if.pmr = 0xFF;
    cpu0_if.cpu_ctlr |= 0x3;
    cpu7_if.pmr = 0xFF;
    cpu7_if.cpu_ctlr |= 0x3;
    // Enable SGI 0 on vCPU 0 and vCPU 7 in Group 0.
    smp.gic.write_redist(0x10100, 4, 1);
    smp.gic.write_redist(7 * GICR_VCPU_STRIDE + 0x10100, 4, 1);

    // Self-IPI from vCPU 0 to vCPU 0 (SGI 0, TargetList bit 0).
    let mask_self = smp.gic.write_icc_sgir(0, 1u64 << 0);
    assert_eq!(mask_self, 1);
    assert!(smp.gic.has_pending_fiq(0, &cpu0_if));
    assert_eq!(smp.gic.icc_iar(0, &mut cpu0_if, false), 0);
    smp.gic.icc_eoir(0, &mut cpu0_if, 0);
    assert!(!smp.gic.has_pending_fiq(0, &cpu0_if));

    // Cross-IPI from vCPU 0 to vCPU 7 (SGI 0, TargetList bit 7).
    let mask_cross = smp.gic.write_icc_sgir(0, 1u64 << 7);
    assert_eq!(mask_cross, 1 << 7);
    assert!(smp.gic.has_pending_fiq(7, &cpu7_if));
    assert_eq!(smp.gic.icc_iar(7, &mut cpu7_if, false), 0);
    smp.gic.icc_eoir(7, &mut cpu7_if, 0);
    assert!(!smp.gic.has_pending_fiq(7, &cpu7_if));
}

#[test]
fn smp_clock_wall_clock_caps_high_mips_and_stalls() {
    use crate::smp::SmpClock;
    use crate::timer::TIMER_FREQ_HZ;

    // 1. Default deterministic mode (CLI / snapshot baking): pure instruction pacing.
    let det = SmpClock::new(1000);
    assert!(!det.is_wall_clock_enabled());
    det.advance_from_insns(64_000, 16);
    assert_eq!(det.now_ticks(), 2000);

    // 2. Wall-clock mode (browser SMP): 16 cores at 4,563 MIPS/core must stay strictly <= 1.0x real time!
    let clk = SmpClock::new(500_000);
    clk.set_wall_clock_enabled(true);
    let t0_ns = 1_000_000_000u64;
    clk.sync_wall_clock_ns(t0_ns);
    assert_eq!(clk.now_ticks(), 500_000);

    // Simulate 100 ms of 4,563 MIPS/core x 16 cores in 500 us slices (including brief WFE drops to 1 active core).
    for step in 1..=200u64 {
        let now_ns = t0_ns + step * 500_000; // +0.5 ms
        clk.sync_wall_clock_ns(now_ns);
        let running = if step % 10 == 0 { 1 } else { 16 };
        // 36.5M insns in 0.5 ms across 16 cores (~73,000 MIPS aggregate!)
        for _ in 0..16 {
            clk.advance_from_insns(2_281_500, running);
        }
    }
    let elapsed_ticks = clk.now_ticks() - 500_000;
    let expected_100ms = TIMER_FREQ_HZ / 10; // 2,400,000 ticks
    assert!(
        elapsed_ticks >= expected_100ms - 2_400 && elapsed_ticks <= expected_100ms,
        "100 ms wall time under 73k MIPS must advance ~2.4M ticks, got {elapsed_ticks}"
    );

    // 3. Browser GC stall (500 ms gap): single sync must cap <= 10 ms (240k ticks) to prevent lock_ticket panic.
    let before_stall = clk.now_ticks();
    clk.sync_wall_clock_ns(t0_ns + 600_000_000);
    clk.advance_from_insns(100_000_000, 1);
    let stall_jump = clk.now_ticks() - before_stall;
    assert!(
        stall_jump <= TIMER_FREQ_HZ / 100,
        "500 ms stall jump must be capped at <= 10 ms (240k ticks), got {stall_jump}"
    );

    // 4. Slow interpreter (0.25x real time) must stay instruction-paced and NEVER bank catch-up debt.
    let slow_base = clk.now_ticks();
    let mut now_ns = t0_ns + 600_000_000;
    for _ in 0..200 {
        now_ns += 1_000_000; // +1 ms wall (24,000 ticks/ms)
        clk.sync_wall_clock_ns(now_ns);
        // 24,000 insns / (4 * 1) = 6,000 ticks (0.25x real time)
        clk.advance_from_insns(24_000, 1);
    }
    let slow_ticks = clk.now_ticks() - slow_base;
    assert_eq!(slow_ticks, 200 * 6_000);
    // When high-MIPS JIT suddenly resumes without extra wall time, ceiling must lead by <= 10 ms!
    let before_resume = clk.now_ticks();
    clk.advance_from_insns(100_000_000, 1);
    assert!(clk.now_ticks() - before_resume <= TIMER_FREQ_HZ / 100);

    // 5. All-WFI idle advances cleanly at exact 1.0x real wall time (24 MHz).
    let idle_base = clk.now_ticks();
    let idle_after = clk.advance_idle_wall_ns(now_ns + 25_000_000); // +25 ms
    assert_eq!(idle_after - idle_base, (TIMER_FREQ_HZ * 25) / 1000);
}

#[test]
fn jit_aslr_pic_reuse_and_cross_half_rebind() {
    use crate::jit_abi::{jit_chain_index_pc, JIT_EXIT_BUDGET};

    let mut bus = TestBus::new(256 * 1024);
    let mut cpu = Cpu::new();
    let page_a = TEST_RAM_BASE + 0x1000;
    let page_b = TEST_RAM_BASE + 0x2000;
    let old_aslr_va = TEST_RAM_BASE + 0x0010_1000;
    cpu.reset_boot(page_a, 0);
    cpu.init_jit_for_ram(bus.ram.len(), 3);

    // Ping-pong between page_a and page_b so page_a hits fetch_insn_slow repeatedly.
    bus.write_insns(page_a, &[0x9100_0421, 0x1400_03FF]);
    bus.write_insns(page_b, &[0x17FF_FC00]);

    // Run 1: physical page `page_a` was compiled & cached at `old_aslr_va` (user half).
    // Registration must NOT eagerly seed `jit_chain` before the active address space executes it.
    cpu.register_jit_page(page_a, old_aslr_va, 77, TEST_RAM_BASE)
        .unwrap();
    let p4k = ((page_a - TEST_RAM_BASE) >> 12) as usize;
    let epoch_run1 = cpu.jit_epoch;
    let old_cidx = jit_chain_index_pc(old_aslr_va);
    assert_eq!(cpu.jit_chain[old_cidx].slot, 0);

    // Run 2: same physical page executed at a new ASLR VA in the same user half (`page_a`):
    // position-independent code dispatches immediately to slot 77 with zero recompiles and
    // seeds `jit_chain` for the verified executed PC `page_a`.
    cpu.jit_compile_queue.clear();
    let mut dispatched = Vec::new();
    let _ = cpu.step_batch_with_time_and_jit(&mut bus, 100, None, &mut |c, _b, slot, pc_off| {
        dispatched.push((slot, pc_off));
        c.jit_state.x[1] += 40;
        c.jit_state.insn_count += 40;
        c.jit_state.pc = page_b;
        c.sync_from_jit_state();
        JIT_EXIT_BUDGET
    });
    assert_eq!(dispatched.first().copied(), Some((77, 0)));
    assert!(cpu.jit_insns_executed >= 40);
    assert!(cpu.jit_compile_queue.is_empty());
    let run2_cidx = jit_chain_index_pc(page_a);
    assert_eq!(cpu.jit_chain[run2_cidx].va, page_a);
    assert_eq!(cpu.jit_chain[run2_cidx].slot, 77);
    assert_eq!(cpu.jit_chain[run2_cidx].epoch, epoch_run1);

    // Immutable per-entry slots: registering a second entry on the same page preserves slot 77 at off=0.
    cpu.register_jit_page_entries(page_a, page_a + 0x40, 88, &[0, 0x40], TEST_RAM_BASE)
        .unwrap();
    let es = cpu.jit_entry_slots[p4k].as_ref().unwrap();
    assert_eq!(es[0], 77, "existing compiled entry slot must stay immutable");
    assert_eq!(es[0x40 >> 2], 88, "new entry slot must map to its own compiled unit");

    // Cross-half remap (user half -> kernel TTBR1 half): must bump jit_epoch and replace slots.
    let kern_va = 0xFFFF_FE00_0020_5000u64;
    cpu.register_jit_page(page_a, kern_va, 99, TEST_RAM_BASE)
        .unwrap();
    assert_eq!(cpu.jit_page_vas[p4k], kern_va);
    assert_ne!(
        cpu.jit_epoch, epoch_run1,
        "cross-half VA rebind must bump jit_epoch to invalidate old-half jit_chain"
    );
    assert_ne!(cpu.jit_chain[run2_cidx].epoch, cpu.jit_epoch);
    assert_eq!(cpu.jit_entry_slots[p4k].as_ref().unwrap()[0], 99);
}

#[test]
fn asid_banks_preserve_tlb_chain_and_region_smc_cascades() {
    use crate::jit_abi::{
        encode_fast_tlb_host_ptr, jit_chain_index_pc, FastTlbEntry, FAST_TLB_FLAG_HAS_JIT_CODE,
    };

    let bus = TestBus::new(256 * 1024);
    let mut cpu = Cpu::new();
    let root_pa = TEST_RAM_BASE + 0x1000;
    let dep_pa = TEST_RAM_BASE + 0x3000;
    let root_va = 0x0000_0001_0000_1000u64;
    cpu.reset_boot(root_va, 0);
    cpu.init_jit_for_ram(bus.ram.len(), 4);

    // Populate ASID 7 with a FastTlb entry and a compiled multi-page region spanning `root_pa` + `dep_pa`.
    let ttbr0_asid7 = (7u64 << 48) | 0x4001_0000;
    let ttbr0_asid0 = 0x4002_0000u64;
    cpu.sys.ttbr0_el1 = ttbr0_asid7;
    cpu.register_jit_page(root_pa, root_va, 42, TEST_RAM_BASE)
        .unwrap();
    cpu.register_jit_region_deps(root_pa, root_va, &[(0x2000, dep_pa, 0x1234)], TEST_RAM_BASE);
    let idx = ((root_va >> cpu.tlb_page_shift) as usize) & crate::mmu::TLB_MASK;
    let root_host_ptr = encode_fast_tlb_host_ptr(bus.ram_raw_ptr(), 0x1000);
    cpu.sys.sctlr_el1 |= 1; // Enable MMU so Fast-TLB verifies `root_va -> root_pa`.
    cpu.fast_tlb[idx] = FastTlbEntry {
        va_page: root_va >> cpu.tlb_page_shift,
        host_ram_ptr: root_host_ptr,
        meta: (cpu.tlb_gen << 8) | 0x3F | FAST_TLB_FLAG_HAS_JIT_CODE,
    };
    assert_eq!(
        cpu.resolve_compiled_jit_target_fast(&bus, root_va, cpu.pstate, true),
        Some((42, 0))
    );
    let ep_asid7 = cpu.jit_epoch;
    let cidx = jit_chain_index_pc(root_va);
    assert_eq!(cpu.jit_chain[cidx].epoch, ep_asid7);

    // KPTI round-trip: ASID 7 -> ASID 0 -> ASID 7 must preserve TLB entry, jit_chain, and epoch!
    cpu.sys.ttbr0_el1 = ttbr0_asid0;
    cpu.switch_ttbr0(ttbr0_asid7, ttbr0_asid0);
    assert_ne!(cpu.jit_epoch, ep_asid7);
    cpu.sys.ttbr0_el1 = ttbr0_asid7;
    cpu.switch_ttbr0(ttbr0_asid0, ttbr0_asid7);
    assert_eq!(cpu.jit_epoch, ep_asid7, "returning to ASID 7 must restore its exact jit_epoch");
    assert_eq!(cpu.jit_chain[cidx].slot, 42);
    assert_eq!(cpu.fast_tlb[idx].host_ram_ptr, root_host_ptr);

    // Targeted TLBI VA on an unrelated data VA must NOT bump ASID 7's jit_epoch!
    cpu.flush_tlb_va(0x0000_0001_0080_0000, Some(7));
    assert_eq!(cpu.jit_epoch, ep_asid7);

    // SMC write to dependency page `dep_pa` must cascade invalidation to `root_pa`!
    let root_p4k = ((root_pa - TEST_RAM_BASE) >> 12) as usize;
    assert_eq!(cpu.jit_page_slots[root_p4k], 42);
    assert!(cpu.invalidate_jit_code_pa(dep_pa, TEST_RAM_BASE));
    assert_eq!(
        cpu.jit_page_slots[root_p4k], 0,
        "invalidating a multi-page region dependency page must cascade to root page"
    );
}

#[test]
fn smp_idle_clock_and_deadline_hygiene() {
    use std::sync::atomic::Ordering;
    use crate::smp::{SmpClock, SmpShared, VCPU_STATE_RUNNING, VCPU_STATE_WFI};
    use crate::timer::TIMER_FREQ_HZ;

    // 1. record_host_ns must NOT clobber last_wall_ns before advance_idle_wall_ns,
    // and 200 ms hidden-tab sleep must advance cleanly at exact 1.0x real time.
    let clk = SmpClock::new(100_000);
    clk.set_wall_clock_enabled(true);
    let t0 = 1_000_000_000u64;
    clk.sync_wall_clock_ns(t0);
    clk.record_host_ns(t0 + 200_000_000);
    let after = clk.advance_idle_wall_ns(t0 + 200_000_000);
    assert_eq!(after - 100_000, (TIMER_FREQ_HZ * 200) / 1000);

    // 2. next_wfi_deadline_ns returns earliest online WFI deadline when all cores are parked,
    // and vCPU 0's own deadline when a peer vCPU is actively running.
    let smp = SmpShared::new(4);
    smp.clock.advance_to(1_000_000);
    smp.vcpus[0].state.store(VCPU_STATE_WFI, Ordering::Release);
    smp.vcpus[1].state.store(VCPU_STATE_WFI, Ordering::Release);
    smp.vcpus[0]
        .next_deadline_ticks
        .store(1_000_000 + TIMER_FREQ_HZ / 20, Ordering::Release); // 50 ms
    smp.vcpus[1]
        .next_deadline_ticks
        .store(1_000_000 + TIMER_FREQ_HZ / 100, Ordering::Release); // 10 ms
    let dl_all_wfi = smp.next_wfi_deadline_ns().expect("all-WFI deadline");
    assert!((9_900_000..=10_100_000).contains(&dl_all_wfi));

    smp.vcpus[1].state.store(VCPU_STATE_RUNNING, Ordering::Release);
    smp.online_running_mask.store(1 << 1, Ordering::Release);
    let dl_peer_running = smp.next_wfi_deadline_ns().expect("vCPU 0 deadline");
    assert!((49_900_000..=50_100_000).contains(&dl_peer_running));
}

#[test]
fn smp_targeted_tlbi_shootdown_and_protect_pa() {
    use crate::jit_abi::{encode_fast_tlb_host_ptr, FastTlbEntry, FAST_TLB_FLAG_HAS_JIT_CODE};
    use crate::smp::{SmpShared, TlbShootdownOp};
    use crate::Cpu;

    let smp = SmpShared::new(4);
    let mut cpu = Cpu::new();
    cpu.vcpu_id = 1;
    cpu.tlb_page_shift = 14;
    cpu.tlb_page_mask = (1u64 << 14) - 1;
    cpu.tlb_gen = 5;
    cpu.local_tlb_epoch = 1;

    let target_va: u64 = 0x0000_0001_0004_0000;
    let keep_va: u64 = 0x0000_0001_0008_0000;
    let target_pa: u64 = TEST_RAM_BASE + 0x4_0000;
    let keep_pa: u64 = TEST_RAM_BASE + 0x8_0000;

    let idx_target = ((target_va >> 14) as usize) & (crate::mmu::TLB_SIZE - 1);
    let idx_keep = ((keep_va >> 14) as usize) & (crate::mmu::TLB_SIZE - 1);
    let ram_base_ptr = core::ptr::null_mut();
    cpu.fast_tlb[idx_target] = FastTlbEntry {
        va_page: target_va >> 14,
        host_ram_ptr: encode_fast_tlb_host_ptr(ram_base_ptr, 0x4_0000),
        meta: (5 << 8) | 0x3F,
    };
    cpu.tlb_aux[idx_target].gen = 5;
    cpu.tlb_aux[idx_target].va_page = target_va;
    cpu.tlb_aux[idx_target].pa_page = target_pa;
    cpu.tlb_aux[idx_target].ram_off = 0x4_0000;

    cpu.fast_tlb[idx_keep] = FastTlbEntry {
        va_page: keep_va >> 14,
        host_ram_ptr: encode_fast_tlb_host_ptr(ram_base_ptr, 0x8_0000),
        meta: (5 << 8) | 0x3F,
    };
    cpu.tlb_aux[idx_keep].gen = 5;
    cpu.tlb_aux[idx_keep].va_page = keep_va;
    cpu.tlb_aux[idx_keep].pa_page = keep_pa;
    cpu.tlb_aux[idx_keep].ram_off = 0x8_0000;

    // 1. Broadcast IcSync, ProtectPa(keep_pa), and Va(target_va) in sequence.
    let ep2 = smp.broadcast_tlb_op(TlbShootdownOp::IcSync);
    let ep3 = smp.broadcast_tlb_op(TlbShootdownOp::ProtectPa(keep_pa + 0x1000));
    let ep4 = smp.broadcast_tlb_op(TlbShootdownOp::Va {
        va: target_va,
        asid: None,
    });
    assert_eq!(ep2, 2);
    assert_eq!(ep3, 3);
    assert_eq!(ep4, 4);

    let mut ops = Vec::new();
    let drained_ep = smp
        .drain_tlb_ops(cpu.local_tlb_epoch, &mut ops)
        .expect("ring must not overflow for 3 ops");
    assert_eq!(drained_ep, ep4);
    assert_eq!(ops.len(), 3);
    for op in ops {
        cpu.apply_tlb_shootdown_op(op, TEST_RAM_BASE);
    }
    cpu.local_tlb_epoch = drained_ep;

    // target_va must be invalidated, while keep_va stays live with HAS_JIT_CODE set.
    assert_eq!(cpu.fast_tlb[idx_target].va_page, u64::MAX);
    assert_eq!(cpu.fast_tlb[idx_keep].va_page, keep_va >> 14);
    assert_ne!(
        cpu.fast_tlb[idx_keep].meta & FAST_TLB_FLAG_HAS_JIT_CODE,
        0,
        "ProtectPa must set HAS_JIT_CODE on peer Fast-TLB entry without flushing it"
    );

    // 2. Ring overflow (> 64 ops) must return None so caller falls back to flush_tlb_all().
    for _ in 0..70 {
        smp.broadcast_tlb_op(TlbShootdownOp::IcSync);
    }
    assert!(
        smp.drain_tlb_ops(cpu.local_tlb_epoch, &mut Vec::new()).is_none(),
        "ring overflow must force full TLB flush fallback"
    );
}

#[test]
fn flush_tlb_va_evicts_only_2mib_block_span_and_preserves_unrelated_entries() {
    use crate::jit_abi::{encode_fast_tlb_host_ptr, FastTlbEntry};

    let mut cpu = Cpu::new();
    cpu.tlb_page_shift = 12;
    cpu.tlb_page_mask = 0xFFF;
    cpu.tlb_gen = 7;
    cpu.tlb_gen_shifted = 7 << 8;

    let block_base: u64 = 0xFFFF_8000_0020_0000; // 2 MiB aligned
    let block_va0: u64 = block_base;
    let block_va1: u64 = block_base + 0x10_0000; // inside same 2 MiB block
    let keep_va: u64 = 0xFFFF_8000_0040_0000; // next 2 MiB block (must survive!)

    let ram_ptr = core::ptr::null_mut();
    for &(va, bshift) in &[(block_va0, 21u8), (block_va1, 21u8), (keep_va, 21u8)] {
        let idx = ((va >> 12) as usize) & crate::mmu::TLB_MASK;
        cpu.fast_tlb[idx] = FastTlbEntry {
            va_page: va >> 12,
            host_ram_ptr: encode_fast_tlb_host_ptr(ram_ptr, 0x1000),
            meta: (7 << 8) | 0x3F,
        };
        cpu.tlb_aux[idx] = crate::mmu::TlbAux {
            va_page: va,
            pa_page: TEST_RAM_BASE + 0x1000,
            ram_off: 0x1000,
            gen: 7,
            asid: 0,
            perms: 0x3F,
            global: true,
            block_shift: bshift,
        };
    }

    cpu.flush_tlb_va(block_va0, None);

    let idx0 = ((block_va0 >> 12) as usize) & crate::mmu::TLB_MASK;
    let idx1 = ((block_va1 >> 12) as usize) & crate::mmu::TLB_MASK;
    let idx_keep = ((keep_va >> 12) as usize) & crate::mmu::TLB_MASK;
    assert_eq!(cpu.fast_tlb[idx0].va_page, u64::MAX);
    assert_eq!(cpu.fast_tlb[idx1].va_page, u64::MAX);
    assert_eq!(
        cpu.fast_tlb[idx_keep].va_page,
        keep_va >> 12,
        "2 MiB block TLBI VA must preserve unrelated mappings outside the unmapped block span"
    );

    // Also verify TLBI VA on an uncached base address still evicts a cached sibling page inside
    // a tracked 2 MiB user-half block AND refreshes saved ASID bank `jit_epoch`.
    cpu.jit_enabled = true;
    let user_block_base: u64 = 0x0000_0000_4020_0000;
    let user_sibling_va: u64 = user_block_base + 0x0010_0000;
    let idx_sib = ((user_sibling_va >> 12) as usize) & crate::mmu::TLB_MASK;
    cpu.note_tlb_block(21, user_sibling_va, false);
    cpu.fast_tlb[idx_sib] = FastTlbEntry {
        va_page: user_sibling_va >> 12,
        host_ram_ptr: encode_fast_tlb_host_ptr(ram_ptr, 0x2000),
        meta: (7 << 8) | 0x3F,
    };
    cpu.tlb_aux[idx_sib] = crate::mmu::TlbAux {
        va_page: user_sibling_va,
        pa_page: TEST_RAM_BASE + 0x2000,
        ram_off: 0x2000,
        gen: 7,
        asid: 1,
        perms: 0x3F,
        global: false,
        block_shift: 21,
    };
    cpu.set_non_global_tlb_slot(idx_sib, true);
    cpu.sys.ttbr0_el1 = (1u64 << 48) | 0x1000;
    let saved_ep_before = cpu.jit_epoch;
    // Switch to ASID 2 so ASID 1 moves into `asid_banks`.
    cpu.switch_ttbr0((1u64 << 48) | 0x1000, (2u64 << 48) | 0x2000);
    assert_eq!(cpu.asid_banks.len(), 1);
    assert_eq!(cpu.asid_banks[0].jit_epoch, saved_ep_before);

    // Issue TLBI VAE1 at `user_block_base` (which is NOT itself cached in fast_tlb) for ASID 1.
    cpu.flush_tlb_va(user_block_base, Some(1));
    assert_eq!(
        cpu.asid_banks[0].fast_tlb[idx_sib].va_page,
        u64::MAX,
        "TLBI on uncached block base must evict cached sibling page inside saved ASID bank"
    );
    assert_ne!(
        cpu.asid_banks[0].jit_epoch, saved_ep_before,
        "block-mapping TLBI VA must refresh saved ASID bank jit_epoch"
    );
}

#[test]
fn broadcast_tlb_op_and_drain_preserves_intervening_ops_and_handles_overflow() {
    use crate::{SmpShared, TlbShootdownOp};

    let smp = SmpShared::new(2);
    let mut intervening = Vec::new();

    let va_a = 0x0000_0000_2000_0000u64;
    let va_b = 0x0000_0000_3000_0000u64;
    // Peer vCPU 1 broadcasts op_a at epoch 2 while vCPU 0 is still at local epoch 1.
    let ep_a = smp.broadcast_tlb_op(TlbShootdownOp::Va { va: va_a, asid: Some(1) });
    assert_eq!(ep_a, 2);
    assert_eq!(
        smp.vcpus[1].tlb_ack_epoch.load(std::sync::atomic::Ordering::Acquire),
        0,
        "broadcast_tlb_op must not advance tlb_ack_epoch before local application"
    );

    // vCPU 0 atomically drains intervening (1 -> 2) and publishes op_b at epoch 3.
    let (ep_b, overflow) = smp.broadcast_tlb_op_and_drain(
        1,
        TlbShootdownOp::Va { va: va_b, asid: Some(2) },
        &mut intervening,
    );
    assert_eq!(ep_b, 3);
    assert!(!overflow);
    assert_eq!(intervening.len(), 1);
    assert_eq!(intervening[0], TlbShootdownOp::Va { va: va_a, asid: Some(1) });

    // Overflow (> 64 intervening ops) must report overflow = true and still publish new op.
    for _ in 0..70 {
        smp.broadcast_tlb_op(TlbShootdownOp::IcSync);
    }
    let (ep_ovf, ovf) = smp.broadcast_tlb_op_and_drain(3, TlbShootdownOp::All, &mut intervening);
    assert!(ovf);
    assert!(intervening.is_empty());
    assert_eq!(ep_ovf, 74);
}

#[test]
fn flush_tlb_va_evicts_global_ttbr0_entries_across_all_asid_banks() {
    use crate::jit_abi::{encode_fast_tlb_host_ptr, FastTlbEntry};

    let mut cpu = Cpu::new();
    cpu.tlb_page_shift = 12;
    cpu.tlb_page_mask = 0xFFF;
    cpu.tlb_gen = 3;
    cpu.tlb_gen_shifted = 3 << 8;

    let shared_user_va: u64 = 0x0000_0000_7FFE_0000;
    let idx = ((shared_user_va >> 12) as usize) & crate::mmu::TLB_MASK;
    let ram_ptr = core::ptr::null_mut();

    // Populate a global (nG = 0) TTBR0 mapping while ASID 1 is active, then switch to ASID 2
    // so ASID 1 sits inside `asid_banks`.
    cpu.fast_tlb[idx] = FastTlbEntry {
        va_page: shared_user_va >> 12,
        host_ram_ptr: encode_fast_tlb_host_ptr(ram_ptr, 0x3000),
        meta: (3 << 8) | 0x3F,
    };
    cpu.tlb_aux[idx] = crate::mmu::TlbAux {
        va_page: shared_user_va,
        pa_page: TEST_RAM_BASE + 0x3000,
        ram_off: 0x3000,
        gen: 3,
        asid: 1,
        perms: 0x3F,
        global: true,
        block_shift: 0,
    };
    cpu.sys.ttbr0_el1 = (1u64 << 48) | 0x1000;
    cpu.jit_enabled = true;
    cpu.has_global_user_tlb = true;
    cpu.jit_va_live.insert(shared_user_va);
    cpu.switch_ttbr0((1u64 << 48) | 0x1000, (2u64 << 48) | 0x2000);
    assert_eq!(cpu.asid_banks.len(), 1);
    assert_eq!(cpu.asid_banks[0].asid, 1);
    let active_ep_before = cpu.jit_epoch;
    let bank_ep_before = cpu.asid_banks[0].jit_epoch;

    // Issue TLBI VAE1 targeting ASID 99 (does NOT match active ASID 2 or bank ASID 1);
    // global entry MUST flush from both AND refresh both JIT epochs.
    cpu.flush_tlb_va(shared_user_va, Some(99));
    assert_eq!(
        cpu.fast_tlb[idx].va_page,
        u64::MAX,
        "global TTBR0 entry in active bank must flush on TLBI VAE1 regardless of ASID"
    );
    assert_eq!(
        cpu.asid_banks[0].fast_tlb[idx].va_page,
        u64::MAX,
        "global TTBR0 entry in non-matching ASID bank must flush on TLBI VAE1"
    );
    assert_ne!(
        cpu.jit_epoch, active_ep_before,
        "global TTBR0 eviction must bump active jit_epoch even on foreign ASID"
    );
    assert_ne!(
        cpu.asid_banks[0].jit_epoch, bank_ep_before,
        "global TTBR0 eviction must bump saved ASID bank jit_epoch even on foreign ASID"
    );

    // Even if the global TTBR0 TLB entry was already displaced from TLB, a second foreign-ASID
    // TLBI VAE1 with `has_global_user_tlb` still bumps both epochs while live in `jit_va_live`.
    let active_ep_mid = cpu.jit_epoch;
    let bank_ep_mid = cpu.asid_banks[0].jit_epoch;
    cpu.flush_tlb_va(shared_user_va, Some(77));
    assert_ne!(cpu.jit_epoch, active_ep_mid);
    assert_ne!(cpu.asid_banks[0].jit_epoch, bank_ep_mid);
}

#[test]
fn smp_shared_sync_diag_logs_mirrors_and_deduplicates_entries() {
    use crate::SmpShared;

    let smp = SmpShared::new(2);
    let mut cpu0 = Cpu::new();
    let mut cpu1 = Cpu::new();
    let mut u0 = 0usize;
    let mut s0 = 0usize;
    let mut u1 = 0usize;
    let mut s1 = 0usize;

    cpu0.record_undef(0x1000, 0x0000_0001);
    cpu0.pc = 0x2000;
    cpu0.record_unknown_sysreg(0x1234, false);
    smp.sync_diag_logs(&cpu0, &mut u0, &mut s0);

    // Duplicate opcode on vCPU 1 deduplicates; new opcode appends.
    cpu1.record_undef(0x1004, 0x0000_0001);
    cpu1.record_undef(0x1008, 0x0000_0002);
    cpu1.pc = 0x2004;
    cpu1.record_unknown_sysreg(0x1234, true);
    smp.sync_diag_logs(&cpu1, &mut u1, &mut s1);

    assert_eq!(smp.diag_undef_count(), 2);
    assert_eq!(smp.diag_undef_entry(0), Some((0x1000, 0x0000_0001)));
    assert_eq!(smp.diag_undef_entry(1), Some((0x1008, 0x0000_0002)));
    assert_eq!(smp.diag_unknown_sysreg_count(), 2);
    assert_eq!(smp.diag_unknown_sysreg_entry(0), Some((0x1234, false, 0x2000)));
    assert_eq!(smp.diag_unknown_sysreg_entry(1), Some((0x1234, true, 0x2004)));
}

#[cfg(target_pointer_width = "64")]
#[test]
fn fast_tlb_host_ptr_64bit_roundtrip_above_4gib() {
    use crate::jit_abi::{decode_fast_tlb_ram_off, encode_fast_tlb_host_ptr, FastTlbEntry};

    let base_addrs: &[usize] = &[
        0x0000_0000_1000_0000,
        0x0000_0000_FFFF_0000,
        0x0000_6000_0000_0000,
        0x0000_6000_0000_0030,
        0x0000_0FFF_FFFF_F000,
    ];
    let offsets_above_4gib: &[usize] = &[
        0x1_0000_0000, // 4 GiB exact (would alias to 0 under u32 byte truncation)
        0x1_4000_3000, // 5 GiB + 12 KiB
        0x1_8000_0000, // 6 GiB
        0x2_FFFF_F000, // 12 GiB - 4 KiB
    ];

    for &base_addr in base_addrs {
        let base_ptr = base_addr as *mut u8;
        let low_zero = encode_fast_tlb_host_ptr(base_ptr, 0);
        for &ram_off in offsets_above_4gib {
            let encoded = encode_fast_tlb_host_ptr(base_ptr, ram_off);
            let low_alias_off = ram_off & 0xFFFF_FFFF;
            let low_encoded = encode_fast_tlb_host_ptr(base_ptr, low_alias_off);
            assert_ne!(
                encoded, low_encoded,
                "ram_off {ram_off:#x} must not alias below 4 GiB offset {low_alias_off:#x}"
            );
            assert_ne!(
                encoded, low_zero,
                "ram_off {ram_off:#x} must not alias to offset 0"
            );

            let entry = FastTlbEntry {
                va_page: (0xFFFF_8000_0000_0000u64 + ram_off as u64) >> 12,
                host_ram_ptr: encoded,
                meta: (1 << 8) | 0x3F,
            };
            let decoded = decode_fast_tlb_ram_off(entry.host_ram_ptr, base_ptr);
            assert_eq!(
                decoded, ram_off,
                "FastTlbEntry 4 KiB PFN decode mismatch for base={base_addr:#x} ram_off={ram_off:#x}"
            );
        }
    }
}

#[test]
fn armv83_to_v85_pauth_flagm_jscvt_frintts_and_psci() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Cpu::new();
    let entry = TEST_RAM_BASE + 0x1000;
    let data = TEST_RAM_BASE + 0x4000;
    cpu.reset_boot(entry, 0);
    cpu.stop_on_undef = true;

    bus.write_u64(data + 8, 0x1122_3344_5566_7788);
    bus.write_u64(data - 16, 0xCAFE_BABE_DEAD_BEEF);
    bus.write_u64(data + 8, 0x1122_3344_5566_7788);

    cpu.x[4] = data;
    cpu.x[5] = 0x9999;
    cpu.x[3] = 0xAAAA_BBBB_CCCC_DDDD;
    cpu.v[4] = (42.0f64).to_bits() as u128;
    cpu.v[6] = (-3.75f64).to_bits() as u128;
    cpu.v[7] = (1.0e20f64).to_bits() as u128;

    let insns: [u32; 19] = [
        // 0: pacga x3, x4, x5 -> x3 = 0
        0x9AC5_3083,
        // 1: ldraa x1, [x4, #8] -> x1 = *(data + 8)
        0xF820_1481,
        // 2: ldraa x2, [x4, #-16]! -> x4 = data - 16, x2 = *(data - 16)
        0xF87F_EC82,
        // 3: ldrab x6, [x4, #24]! -> x4 = data + 8, x6 = *(data + 8)
        0xF8A0_3C86,
        // 4: msr APIAKeyLo_EL1 (3,0,2,1,0), x1 -> 0xD518_2101
        0xD518_2101,
        // 5: mrs x7, APIAKeyLo_EL1 -> 0xD538_2107
        0xD538_2107,
        // 6: msr APGAKeyHi_EL1 (3,0,2,3,1), x2 -> 0xD518_2322
        0xD518_2322,
        // 7: mrs x8, APGAKeyHi_EL1 -> 0xD538_2328
        0xD538_2328,
        // 8: mrs x9, ID_AA64ISAR1_EL1 (3,0,0,6,1) -> 0xD538_0629
        0xD538_0629,
        // 9: mrs x10, CNTVCTSS_EL0 -> 0xD53B_E0CA
        0xD53B_E0CA,
        // 10: mrs x11, CNTPCTSS_EL0 -> 0xD53B_E0AB
        0xD53B_E0AB,
        // 11: fjcvtzs w12, d4 -> 42, Z=1
        0x1E7E_008C,
        // 12: cset x13, eq -> 1
        0x9A9F_17ED,
        // 13: fjcvtzs w14, d6 -> -3 (0xFFFF_FFFD), Z=0
        0x1E7E_00CE,
        // 14: cset x15, ne -> 1
        0x9A9F_07EF,
        // 15: frint32z d8, d6 -> -3.0
        0x1E68_40C8,
        // 16: frint32z d9, d7 -> -2^31 (-2147483648.0) on overflow
        0x1E68_40E9,
        // 17: cfinv (inverts C from 0 -> 1)
        0xD500_401F,
        // 18: cset x16, cs -> 1
        0x9A9F_37F0,
    ];
    bus.write_insns(entry, &insns);
    let out = cpu.step_batch(&mut bus, 19);
    assert_eq!(out.reason, ExitReason::StepLimit);
    assert!(cpu.undef_log.is_empty(), "unexpected undefs: {:?}", cpu.undef_log);

    assert_eq!(cpu.x[3], 0, "PACGA must zero Xd in pass-through mode");
    assert_eq!(cpu.x[1], 0x1122_3344_5566_7788);
    assert_eq!(cpu.x[2], 0xCAFE_BABE_DEAD_BEEF);
    assert_eq!(cpu.x[6], 0x1122_3344_5566_7788);
    assert_eq!(cpu.x[4], data + 8);
    assert_eq!(cpu.x[7], 0x1122_3344_5566_7788);
    assert_eq!(cpu.x[8], 0xCAFE_BABE_DEAD_BEEF);
    // ID_AA64ISAR1_EL1 PAC fields (APA/API/GPA/GPI) must remain 0
    assert_eq!(cpu.x[9] & 0x0000_0000_FF00_0FF0, 0);
    assert_eq!(cpu.x[12], 42);
    assert_eq!(cpu.x[13], 1);
    assert_eq!(cpu.x[14], (-3i32 as u32) as u64);
    assert_eq!(cpu.x[15], 1);
    assert_eq!(f64::from_bits(cpu.v[8] as u64), -3.0);
    assert_eq!(f64::from_bits(cpu.v[9] as u64), -2147483648.0);
    assert_eq!(cpu.x[16], 1);

    // Verify PSCI_VERSION == 1.1 (0x0001_0001)
    cpu.x[0] = 0x8400_0000;
    bus.write_insns(cpu.pc, &[0xD400_0002]);
    let _ = cpu.step_batch(&mut bus, 1);
    assert_eq!(cpu.x[0], 0x0001_0001);

    // Verify FlagM SETF8 / RMIF / AXFLAG / XAFLAG at EL0 (must not trap!)
    cpu.pstate = 0; // EL0t
    cpu.x[4] = 0x0000_0080; // bit7=1, bit8=0 -> N=1, Z=0, V=1
    cpu.x[5] = 0x0000_000A << 7; // rotate right by 7 -> 0xA (N=1, Z=0, C=1, V=0)
    let el0_code: [u32; 4] = [
        0x3A00_088D, // setf8 w4
        0xBA03_84AF, // rmif x5, #7, #0xF -> NZCV = 0b1010 (N=1, C=1)
        0xD500_405F, // axflag (Z=0, C=1, V=0 -> N=0, Z=0, C=1, V=0)
        0xD500_403F, // xaflag (Z=0, C=1 -> N=0, Z=0, C=1, V=0)
    ];
    let el0_pc = TEST_RAM_BASE + 0x2000;
    cpu.pc = el0_pc;
    bus.write_insns(el0_pc, &el0_code);
    let _ = cpu.step_batch(&mut bus, 1);
    assert!(cpu.flag_n() && !cpu.flag_z() && cpu.flag_v());
    let _ = cpu.step_batch(&mut bus, 1);
    assert!(cpu.flag_n() && !cpu.flag_z() && cpu.flag_c() && !cpu.flag_v());
    let _ = cpu.step_batch(&mut bus, 2);
    assert!(!cpu.flag_n() && !cpu.flag_z() && cpu.flag_c() && !cpu.flag_v());
    assert_eq!(cpu.current_el(), 0);
}

#[test]
fn armv82_to_v84_crypto_rdm_dotprod_fcma_and_fp16() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Cpu::new();
    let entry = TEST_RAM_BASE + 0x1000;
    cpu.reset_boot(entry, 0);
    cpu.stop_on_undef = true;

    // SHA3 inputs
    cpu.v[4] = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210u128;
    cpu.v[5] = 0x1111_2222_3333_4444_5555_6666_7777_8888u128;
    cpu.v[6] = 0xAAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000_1111u128;
    // DotProd inputs: v8 = [1,2,3,4, 5,6,7,8, ...], v9 = [1,1,1,1, 2,2,2,2, ...]
    cpu.v[8] = u128::from_le_bytes([1, 2, 3, 4, 5, 6, 7, 8, 1, 1, 1, 1, 2, 2, 2, 2]);
    cpu.v[9] = u128::from_le_bytes([1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4]);
    cpu.v[10] = 0;
    // FCADD / FCMLA inputs: (2.0 + 3.0i) and (4.0 + 5.0i) in v11, v12 (f32)
    let pack2f = |a: f32, b: f32| (a.to_bits() as u128) | ((b.to_bits() as u128) << 32);
    cpu.v[11] = pack2f(2.0, 3.0) | (pack2f(1.0, -1.0) << 64);
    cpu.v[12] = pack2f(4.0, 5.0) | (pack2f(2.0, 3.0) << 64);
    cpu.v[13] = 0;
    // FP16 scalar inputs: 1.5 (0x3E00) and 2.5 (0x4100)
    cpu.v[14] = 0x3E00u128 | (0x4100u128 << 16) | (0x3C00u128 << 32) | (0x4000u128 << 48);
    cpu.v[15] = 0x4100u128 | (0x3C00u128 << 16) | (0x4000u128 << 32) | (0x3E00u128 << 48);
    // RDM inputs: 0x4000 (0.5 in Q15) * 0x4000 (0.5) -> 0.25 = 0x2000
    cpu.v[16] = 0x4000u128;
    cpu.v[17] = 0x4000u128;
    cpu.v[18] = 0x1000u128;

    let insns: [u32; 12] = [
        // 0: eor3 v0.16b, v4.16b, v5.16b, v6.16b
        0xCE05_1880,
        // 1: bcax v1.16b, v4.16b, v5.16b, v6.16b
        0xCE25_1881,
        // 2: rax1 v2.2d, v4.2d, v5.2d
        0xCE65_8C82,
        // 3: xar v3.2d, v4.2d, v5.2d, #13
        0xCE85_3483,
        // 4: udot v10.4s, v8.16b, v9.16b -> [10, 52, 12, 32]
        0x6E89_950A,
        // 5: fcadd v19.4s, v11.4s, v12.4s, #90 -> (2-5, 3+4) = (-3, 7)
        0x6E8C_E573,
        // 6: fcmla v13.4s, v11.4s, v12.4s, #0
        0x6E8C_C56D,
        // 7: fcmla v13.4s, v11.4s, v12.4s, #90 -> (2+3i)*(4+5i) = (-7 + 22i)
        0x6E8C_CD6D,
        // 8: fadd h20, h14, h15 -> 1.5 + 2.5 = 4.0 (0x4400)
        0x1EEF_29D4,
        // 9: fadd v21.4h, v14.4h, v15.4h -> [4.0, 3.5, 3.0, 3.5]
        0x0E4F_15D5,
        // 10: sqrdmlah h18, h16, h17 -> 0x1000 + 0x2000 = 0x3000
        0x7E51_8612,
        // 11: sha1h s22, s4 -> (v4 as u32).rotate_left(30)
        0x5E28_0896,
    ];
    bus.write_insns(entry, &insns);
    let out = cpu.step_batch(&mut bus, 12);
    assert_eq!(out.reason, ExitReason::StepLimit);
    assert!(cpu.undef_log.is_empty(), "unexpected undefs: {:?}", cpu.undef_log);

    assert_eq!(cpu.v[0], cpu.v[4] ^ cpu.v[5] ^ cpu.v[6]);
    assert_eq!(cpu.v[1], cpu.v[4] ^ (cpu.v[5] & !cpu.v[6]));
    let v4_lo = cpu.v[4] as u64;
    let v4_hi = (cpu.v[4] >> 64) as u64;
    let v5_lo = cpu.v[5] as u64;
    let v5_hi = (cpu.v[5] >> 64) as u64;
    assert_eq!(cpu.v[2] as u64, v4_lo ^ v5_lo.rotate_left(1));
    assert_eq!((cpu.v[2] >> 64) as u64, v4_hi ^ v5_hi.rotate_left(1));
    assert_eq!(cpu.v[3] as u64, (v4_lo ^ v5_lo).rotate_right(13));
    assert_eq!((cpu.v[3] >> 64) as u64, (v4_hi ^ v5_hi).rotate_right(13));

    assert_eq!(cpu.v[10] as u32, 10);
    assert_eq!((cpu.v[10] >> 32) as u32, 52);
    assert_eq!((cpu.v[10] >> 64) as u32, 12);
    assert_eq!((cpu.v[10] >> 96) as u32, 32);

    assert_eq!(f32::from_bits(cpu.v[19] as u32), -3.0);
    assert_eq!(f32::from_bits((cpu.v[19] >> 32) as u32), 7.0);
    assert_eq!(f32::from_bits(cpu.v[13] as u32), -7.0);
    assert_eq!(f32::from_bits((cpu.v[13] >> 32) as u32), 22.0);
    assert_eq!(cpu.v[20] as u16, 0x4400); // 4.0f16
    assert_eq!(cpu.v[21] as u16, 0x4400); // 4.0f16
    assert_eq!((cpu.v[21] >> 16) as u16, 0x4300); // 3.5f16
    assert_eq!(cpu.v[18] as u16, 0x3000);
    assert_eq!(cpu.v[22] as u32, (cpu.v[4] as u32).rotate_left(30));
}

#[test]
fn advsimd_saturating_rounding_narrowing_and_id_regs() {
    let mut bus = TestBus::new(0x10000);
    let mut cpu = Cpu::new();
    let entry = TEST_RAM_BASE + 0x1000;
    cpu.reset_boot(entry, 0);
    cpu.stop_on_undef = true;

    // v1 = [200, 100, 250, 10, 0x7F, 0x80, 1, 255]
    // v2 = [100, 150,  20, 30, 0x05, 0x80, 2, 1]
    cpu.v[1] = u64::from_le_bytes([200, 100, 250, 10, 0x7F, 0x80, 1, 255]) as u128;
    cpu.v[2] = u64::from_le_bytes([100, 150, 20, 30, 0x05, 0x80, 2, 1]) as u128;
    // v3 = 8 x u16: [0x0100, 0x0080, 0xFFFF, 0x8000, 0x007F, 0xFF80, 0x0000, 0x0001]
    cpu.v[3] = u128::from_le_bytes([
        0x00, 0x01, 0x80, 0x00, 0xFF, 0xFF, 0x00, 0x80,
        0x7F, 0x00, 0x80, 0xFF, 0x00, 0x00, 0x01, 0x00,
    ]);
    // v4 = 4 x i16: [0x4000, 0x8000, 0x2000, 0x7FFF]
    cpu.v[4] = (0x4000u128) | (0x8000u128 << 16) | (0x2000u128 << 32) | (0x7FFFu128 << 48);
    // v5 = 4 x i16: [0x4000, 0x8000, 0x4000, 0x7FFF]
    cpu.v[5] = (0x4000u128) | (0x8000u128 << 16) | (0x4000u128 << 32) | (0x7FFFu128 << 48);

    let insns: [u32; 12] = [
        // 0: uqadd v0.8b, v1.8b, v2.8b
        0x2E22_0C20,
        // 1: uqsub v6.8b, v1.8b, v2.8b
        0x2E22_2C26,
        // 2: sqadd v7.8b, v1.8b, v2.8b
        0x0E22_0C27,
        // 3: uhadd v8.8b, v1.8b, v2.8b
        0x2E22_0428,
        // 4: urhadd v9.8b, v1.8b, v2.8b
        0x2E22_1429,
        // 5: uabd v10.8b, v1.8b, v2.8b
        0x2E22_742A,
        // 6: uqxtn v11.8b, v3.8h
        0x2E21_486B,
        // 7: sqxtun v12.8b, v3.8h
        0x2E21_286C,
        // 8: sqdmulh v13.4h, v4.4h, v5.4h
        0x0E65_B48D,
        // 9: urshr v14.8b, v1.8b, #3 (immh=1, immb=5 -> shift=3)
        0x2F0D_242E,
        // 10: mrs x0, S3_0_C0_C6_3 (ID_AA64ISAR3_EL1)
        0xD538_0660,
        // 11: mrs x1, S3_0_C0_C4_5 (ID_AA64SMFR0_EL1)
        0xD538_04A1,
    ];
    bus.write_insns(entry, &insns);
    let out = cpu.step_batch(&mut bus, insns.len() as u64);
    assert_eq!(out.reason, ExitReason::StepLimit);
    assert!(cpu.undef_log.is_empty(), "unexpected undefs: {:?}", cpu.undef_log);
    assert!(
        cpu.unknown_sysregs.is_empty(),
        "unexpected sysregs: {:?}",
        cpu.unknown_sysregs
    );

    assert_eq!(
        (cpu.v[0] as u64).to_le_bytes(),
        [255, 250, 255, 40, 132, 255, 3, 255]
    );
    assert_eq!(
        (cpu.v[6] as u64).to_le_bytes(),
        [100, 0, 230, 0, 122, 0, 0, 254]
    );
    assert_eq!(
        (cpu.v[7] as u64).to_le_bytes(),
        [
            44, // (-56 + 100) = 44
            0xFA, // (100 + -106) = -6
            14, // (-6 + 20) = 14
            40, // (10 + 30) = 40
            127, // (127 + 5) -> sat 127
            0x80, // (-128 + -128) -> sat -128
            3,
            0, // (-1 + 1) = 0
        ]
    );
    assert_eq!(
        (cpu.v[8] as u64).to_le_bytes(),
        [150, 125, 135, 20, 66, 128, 1, 128]
    );
    assert_eq!(
        (cpu.v[9] as u64).to_le_bytes(),
        [150, 125, 135, 20, 66, 128, 2, 128]
    );
    assert_eq!(
        (cpu.v[10] as u64).to_le_bytes(),
        [100, 50, 230, 20, 122, 0, 1, 254]
    );
    assert_eq!(
        (cpu.v[11] as u64).to_le_bytes(),
        [255, 128, 255, 255, 127, 255, 0, 1]
    );
    assert_eq!(
        (cpu.v[12] as u64).to_le_bytes(),
        [255, 128, 0, 0, 127, 0, 0, 1]
    );
    assert_eq!(cpu.v[13] as u16, 0x2000);
    assert_eq!((cpu.v[13] >> 16) as u16, 0x7FFF); // (-32768 * -32768 * 2) >> 16 saturates to 0x7FFF
    assert_eq!((cpu.v[13] >> 32) as u16, 0x1000);
    assert_eq!((cpu.v[14] as u64).to_le_bytes()[0], 25); // (200 + 4) >> 3 = 25
    assert_eq!((cpu.v[14] as u64).to_le_bytes()[1], 13); // (100 + 4) >> 3 = 13
    assert_eq!(cpu.x[0], 0);
    assert_eq!(cpu.x[1], 0);
    assert_ne!(cpu.fpsr & (1 << 27), 0); // QC saturation flag set
}

#[test]
fn jit_kernel_epoch_isolation_across_asid_switches_and_tlbi() {
    let mut cpu = Cpu::new();
    let ram_len = 256 * 1024;
    cpu.init_jit_for_ram(ram_len, 10);

    // Kernel epoch must be bit-31 tagged and disjoint from user epoch.
    let u0 = cpu.jit_epoch;
    let k0 = cpu.jit_kernel_epoch;
    assert_eq!(u0 & 0x8000_0000, 0);
    assert_ne!(k0 & 0x8000_0000, 0);

    // Populate a kernel TTBR1 fast-TLB entry so we can verify cold ASID inheritance.
    let kernel_va: u64 = 0xFFFF_FE00_0700_0000;
    let kernel_page = kernel_va >> cpu.tlb_page_shift;
    let k_idx = (kernel_page as usize) & (cpu.fast_tlb.len() - 1);
    cpu.fast_tlb[k_idx].va_page = kernel_page;
    cpu.fast_tlb[k_idx].host_ram_ptr = 0x4000;
    cpu.fast_tlb[k_idx].meta = (cpu.tlb_gen << 8) | 0x01;

    // Switching TTBR0 to a brand-new ASID must bump user epoch only and preserve kernel epoch + kernel TLB.
    let ttbr0_a = 0x3000_0000u64;
    let ttbr0_b = (1u64 << 48) | 0x4000_0000;
    cpu.sys.ttbr0_el1 = ttbr0_a;
    cpu.switch_ttbr0(ttbr0_a, ttbr0_b);
    cpu.sys.ttbr0_el1 = ttbr0_b;
    assert_ne!(cpu.jit_epoch, u0);
    assert_eq!(cpu.jit_kernel_epoch, k0);
    assert_eq!(cpu.fast_tlb[k_idx].va_page, kernel_page);
    assert_eq!(cpu.fast_tlb[k_idx].meta >> 8, cpu.tlb_gen);

    // ASID-scoped flush and live user VA flush must bump user epoch only (kernel epoch unchanged).
    let user_va: u64 = 0x0000_0001_0000_4000;
    let user_va_page = user_va & !((1u64 << cpu.tlb_page_shift) - 1);
    let kernel_va_page = kernel_va & !((1u64 << cpu.tlb_page_shift) - 1);
    cpu.jit_va_live.insert(user_va_page);
    cpu.jit_va_live.insert(kernel_va_page);

    let u1 = cpu.jit_epoch;
    cpu.flush_tlb_asid(1);
    assert_ne!(cpu.jit_epoch, u1);
    assert_eq!(cpu.jit_kernel_epoch, k0);

    let u2 = cpu.jit_epoch;
    cpu.flush_tlb_va(user_va, Some(1));
    assert_ne!(cpu.jit_epoch, u2);
    assert_eq!(cpu.jit_kernel_epoch, k0);

    // Live kernel VA flush must bump kernel epoch only (user epoch unchanged).
    let u3 = cpu.jit_epoch;
    cpu.flush_tlb_va(kernel_va, None);
    let k1 = cpu.jit_kernel_epoch;
    assert_ne!(k1, k0);
    assert_ne!(k1 & 0x8000_0000, 0);
    assert_eq!(cpu.jit_epoch, u3);

    // Full TLB flush MUST bump both epochs.
    cpu.flush_tlb_all();
    let k2 = cpu.jit_kernel_epoch;
    assert_ne!(k2, k1);
    assert_ne!(k2 & 0x8000_0000, 0);
    assert_ne!(cpu.jit_epoch, u3);
}

#[test]
fn jit_mid_block_slow_mem_exit_interprets_once_without_reentry_or_queue_spam() {
    use crate::jit_abi::JIT_EXIT_INTERP_ONE;

    let mut bus = TestBus::new(256 * 1024);
    let mut cpu = Cpu::new();
    let page_a = TEST_RAM_BASE + 0x1000;
    cpu.reset_boot(page_a, 0);
    cpu.init_jit_for_ram(bus.ram.len(), 1);

    // page_a+0: add x1, x1, #1
    // page_a+4: add x2, x2, #10  (mid-block slow-mem exit target)
    // page_a+8: add x3, x3, #100
    bus.write_insns(page_a, &[0x9100_0421, 0x9100_2842, 0x9101_9063]);
    cpu.register_jit_page_entries(page_a, page_a, 55, &[0], TEST_RAM_BASE)
        .unwrap();

    // Fast target resolution must find compiled offset 0 and reject uncompiled offset 4.
    assert_eq!(
        cpu.resolve_compiled_jit_target_fast(&bus, page_a, cpu.pstate, true),
        Some((55, 0))
    );
    assert_eq!(
        cpu.resolve_compiled_jit_target_fast(&bus, page_a + 4, cpu.pstate, true),
        None
    );

    let mut invocations = 0u32;
    let out = cpu.step_batch_with_time_and_jit(&mut bus, 3, None, &mut |c, _b, slot, pc_off| {
        invocations += 1;
        assert_eq!((slot, pc_off), (55, 0));
        // Simulate executing insn 0 then hitting mid-block $SlowMemExit at page_a+4.
        c.jit_state.x[1] += 1;
        c.jit_state.insn_count += 1;
        c.jit_state.pc = page_a + 4;
        c.sync_from_jit_state();
        JIT_EXIT_INTERP_ONE
    });
    assert_eq!(out.reason, ExitReason::StepLimit);
    assert_eq!(invocations, 1, "mid-block JIT_EXIT_INTERP_ONE must not re-enter JIT");
    assert_eq!(cpu.x[1], 1);
    assert_eq!(cpu.x[2], 10);
    assert_eq!(cpu.x[3], 100);
    assert!(
        cpu.jit_compile_queue.is_empty(),
        "mid-block slow-mem exit must not enqueue transient mid-block offsets"
    );
}

#[test]
fn advsimd_fmov_f16_vector_immediate() {
    let mut bus = TestBus::new(64 * 1024);
    let mut cpu = Cpu::new();
    let base = TEST_RAM_BASE + 0x1000;
    cpu.reset_boot(base, 0);

    // FMOV V0.4H, #1.0 (imm8=0x70: abc=0b011, defgh=0b10000, Q=0, op=0, cmode=0xF, o2=1)
    let fmov_4h = 0x0F00_FC00u32 | (0b011 << 16) | (0b10000 << 5);
    // FMOV V1.8H, #2.0 (imm8=0x00: Q=1, op=0, cmode=0xF, o2=1, Rd=1)
    let fmov_8h = 0x4F00_FC01u32;
    // FMOV V2.4S, #1.0 (imm8=0x70: Q=1, op=0, cmode=0xF, o2=0, Rd=2)
    let fmov_4s = 0x4F00_F402u32 | (0b011 << 16) | (0b10000 << 5);
    bus.write_insns(base, &[fmov_4h, fmov_8h, fmov_4s]);

    let out = cpu.step_batch(&mut bus, 3);
    assert_eq!(out.reason, ExitReason::StepLimit);
    assert_eq!(cpu.v[0], 0x3C00_3C00_3C00_3C00u128);
    assert_eq!(cpu.v[1], 0x4000_4000_4000_4000_4000_4000_4000_4000u128);
    let f1 = 1.0f32.to_bits() as u128;
    assert_eq!(cpu.v[2], f1 | (f1 << 32) | (f1 << 64) | (f1 << 96));
}

#[test]
fn sqdmlal_and_sqdmlsl_saturate_intermediate_product() {
    let mut bus = TestBus::new(64 * 1024);
    let mut cpu = Cpu::new();
    let base = TEST_RAM_BASE + 0x1000;
    cpu.reset_boot(base, 0);

    // SQDMLAL V2.4S, V0.4H, V1.4H (Q=0, U=0, size=01, Rm=1, opcode=1001, Rn=0, Rd=2)
    let sqdmlal_4s = 0x0E61_9002u32;
    // SQDMLSL V3.4S, V0.4H, V1.4H (Q=0, U=0, size=01, Rm=1, opcode=1011, Rn=0, Rd=3)
    let sqdmlsl_4s = 0x0E61_B003u32;
    bus.write_insns(base, &[sqdmlal_4s, sqdmlsl_4s]);

    // Lane 0: a = -32768, b = -32768 -> 2*a*b = +2147483648 saturates to +2147483647 first!
    cpu.v[0] = 0x8000u128;
    cpu.v[1] = 0x8000u128;
    // acc = -1 -> -1 + 2147483647 = 2147483646 (0x7FFF_FFFE), NOT 2147483647!
    cpu.v[2] = 0xFFFF_FFFFu128;
    // acc = 0 -> 0 - 2147483647 = -2147483647 (0x8000_0001), NOT -2147483648!
    cpu.v[3] = 0u128;
    cpu.fpsr = 0;

    let out = cpu.step_batch(&mut bus, 2);
    assert_eq!(out.reason, ExitReason::StepLimit);
    assert_eq!(cpu.v[2] as u32, 2_147_483_646u32);
    assert_eq!((cpu.v[3] as u32) as i32, -2_147_483_647i32);
    assert_ne!(cpu.fpsr & (1 << 27), 0, "FPSR.QC must be set on intermediate saturation");
}

#[test]
fn sqrdmlah_and_sqrdmlsh_set_fpsr_qc_on_saturation() {
    let mut bus = TestBus::new(64 * 1024);
    let mut cpu = Cpu::new();
    let base = TEST_RAM_BASE + 0x1000;
    cpu.reset_boot(base, 0);

    // SQRDMLAH V2.4S, V0.4S, V1.4S: Q=1, U=1, size=10, Rm=1, opcode=10000, Rn=0, Rd=2
    // Encoding: 0 Q U 01110 size 0 Rm 10000 1 Rn Rd = 0x6E81_8402
    let sqrdmlah_vec = 0x6E81_8402u32;
    // SQRDMLSH S3, S0, S1 (scalar): 0 1 1 11110 10 0 Rm 10001 1 Rn Rd = 0x7E81_8C03
    let sqrdmlsh_scalar = 0x7E81_8C03u32;
    bus.write_insns(base, &[sqrdmlah_vec, sqrdmlsh_scalar]);

    // a = -32768<<16 (i32::MIN), b = i32::MIN, acc = i32::MAX -> saturates to i32::MAX, sets FPSR.QC!
    cpu.v[0] = (i32::MIN as u32) as u128;
    cpu.v[1] = (i32::MIN as u32) as u128;
    cpu.v[2] = (i32::MAX as u32) as u128;
    cpu.v[3] = (i32::MIN as u32) as u128;
    cpu.fpsr = 0;

    let out = cpu.step_batch(&mut bus, 1);
    assert_eq!(out.reason, ExitReason::StepLimit);
    assert_eq!(cpu.v[2] as u32, i32::MAX as u32);
    assert_ne!(cpu.fpsr & (1 << 27), 0, "vector SQRDMLAH must set FPSR.QC on saturation");

    cpu.fpsr = 0;
    let out2 = cpu.step_batch(&mut bus, 1);
    assert_eq!(out2.reason, ExitReason::StepLimit);
    assert_eq!(cpu.v[3] as u32, i32::MIN as u32);
    assert_ne!(cpu.fpsr & (1 << 27), 0, "scalar SQRDMLSH must set FPSR.QC on saturation");
}

#[test]
fn jit_kernel_epoch_flushes_on_non_global_ttbr1_asid_invalidation() {
    let mut cpu = Cpu::new();
    cpu.init_jit_for_ram(256 * 1024, 10);

    let k0 = cpu.jit_kernel_epoch;
    cpu.sys.ttbr0_el1 = 1u64 << 48;
    cpu.has_non_global_kernel_tlb = true;

    cpu.flush_tlb_asid(1);
    let k1 = cpu.jit_kernel_epoch;
    assert_ne!(k1, k0, "non-global TTBR1 mappings must invalidate jit_kernel_epoch on TLBI ASIDE1");

    cpu.switch_ttbr0(1u64 << 48, 2u64 << 48);
    let k2 = cpu.jit_kernel_epoch;
    assert_ne!(k2, k1, "non-global TTBR1 mappings must invalidate jit_kernel_epoch on ASID switch");

    // Full TLB flush clears the sticky non-global TTBR1 flag so global-only mappings stay fast.
    cpu.flush_tlb_all();
    assert!(!cpu.has_non_global_kernel_tlb);
}

#[test]
fn advsimd_indexed_sqdmulh_sqrdmulh_and_widening_ops() {
    let mut bus = TestBus::new(64 * 1024);
    let mut cpu = Cpu::new();
    let base = TEST_RAM_BASE + 0x1000;
    cpu.reset_boot(base, 0);

    // SQRDMULH V16.8H, V16.8H, V7.H[2]: 0x4F67_D210
    let sqrdmulh_vec_8h = 0x4F67_D210u32;
    // SQDMULH V17.4S, V1.4S, V2.S[1]: Q=1, U=0, size=10, L=1, M=0, Rm=2, op=1100, H=0, Rn=1, Rd=17
    let sqdmulh_vec_4s = 0x4FA2_C031u32;
    // SQDMULL V18.4S, V1.4H, V7.H[2]: Q=0, U=0, size=01, L=1, M=0, Rm=7, op=1011, H=0, Rn=1, Rd=18
    let sqdmull_vec_4s = 0x0F67_B032u32;
    // SQDMLAL V19.4S, V1.4H, V7.H[2]: Q=0, U=0, size=01, L=1, M=0, Rm=7, op=0011, H=0, Rn=1, Rd=19
    let sqdmlal_vec_4s = 0x0F67_3033u32;
    // SQDMLSL V20.4S, V1.4H, V7.H[2]: Q=0, U=0, size=01, L=1, M=0, Rm=7, op=0111, H=0, Rn=1, Rd=20
    let sqdmlsl_vec_4s = 0x0F67_7034u32;
    // SQRDMULH H21, H1, V7.H[2] (scalar): 0 1 0 11111 01 1 0 0111 1101 0 0 00001 10101 = 0x5F67_D035
    let sqrdmulh_scalar_h = 0x5F67_D035u32;
    // SQDMULL S22, H1, V7.H[2] (scalar): 0 1 0 11111 01 1 0 0111 1011 0 0 00001 10110 = 0x5F67_B036
    let sqdmull_scalar_s = 0x5F67_B036u32;
    // MSR PMCCNTR_EL0, X0 (S3_3_C9_C13_0): 0xD51B_9D00
    let msr_pmccntr = 0xD51B_9D00u32;

    bus.write_insns(
        base,
        &[
            sqrdmulh_vec_8h,
            sqdmulh_vec_4s,
            sqdmull_vec_4s,
            sqdmlal_vec_4s,
            sqdmlsl_vec_4s,
            sqrdmulh_scalar_h,
            sqdmull_scalar_s,
            msr_pmccntr,
        ],
    );

    // V7.H[2] = -32768 (0x8000) to test both normal lanes and saturation.
    cpu.v[7] = (0x8000u128) << 32;
    // V16.8H: lane 0 = -32768 (saturates to 32767), lane 1 = 16384 (2*16384*-32768 = -2^30 -> -16384),
    // lane 2 = 1 (2*1*-32768 + 32768 = -32768 -> -1).
    cpu.v[16] = (0x8000u128) | (0x4000u128 << 16) | (1u128 << 32);
    // V1.4H = [-32768, 1000, -500, 0]; also V1.4S lane 0 = 0x4000_0000 (2^30)
    cpu.v[1] = (0x8000u128) | (1000u128 << 16) | (((-500i16) as u16 as u128) << 32);
    // V2.S[1] = 0x4000_0000 (2^30)
    cpu.v[2] = (0x4000_0000u128) << 32;
    // V19.4S lane 0 = -1 (tests intermediate saturation: -1 + i32::MAX = i32::MAX - 1)
    cpu.v[19] = 0xFFFF_FFFFu128;
    // V20.4S lane 0 = 0 (tests intermediate saturation: 0 - i32::MAX = -i32::MAX)
    cpu.v[20] = 0u128;
    cpu.fpsr = 0;

    let out = cpu.step_batch(&mut bus, 8);
    assert_eq!(out.reason, ExitReason::StepLimit);
    assert!(cpu.undef_log.is_empty(), "unexpected undefs: {:?}", cpu.undef_log);
    assert!(
        cpu.unknown_sysregs.is_empty(),
        "unexpected unknown sysregs: {:?}",
        cpu.unknown_sysregs
    );

    // SQRDMULH V16.8H
    assert_eq!((cpu.v[16] & 0xFFFF) as u16 as i16, i16::MAX);
    assert_eq!(((cpu.v[16] >> 16) & 0xFFFF) as u16 as i16, -16384);
    assert_eq!(((cpu.v[16] >> 32) & 0xFFFF) as u16 as i16, -1);
    assert_ne!(cpu.fpsr & (1 << 27), 0, "FPSR.QC must be set on saturation");

    // SQDMULH V17.4S: V1.S[0] = 0x03E8_8000 (65568768), V2.S[1] = 2^30
    // (2 * 65568768 * 2^30) >> 32 = 65568768 / 2 = 32784384
    assert_eq!(cpu.v[17] as u32 as i32, 32_784_384);

    // SQDMULL V18.4S: lane 0 saturates to i32::MAX; lane 1 = 2 * 1000 * (-32768) = -65536000
    assert_eq!(cpu.v[18] as u32 as i32, i32::MAX);
    assert_eq!((cpu.v[18] >> 32) as u32 as i32, -65_536_000);

    // SQDMLAL / SQDMLSL intermediate saturation check
    assert_eq!(cpu.v[19] as u32 as i32, i32::MAX - 1);
    assert_eq!(cpu.v[20] as u32 as i32, -i32::MAX);

    // Scalar SQRDMULH H21 and SQDMULL S22
    assert_eq!(cpu.v[21] as u16 as i16, i16::MAX);
    assert_eq!(cpu.v[22] as u32 as i32, i32::MAX);
}

#[test]
fn smp_jit_smc_drain_handles_wraparound_overflow_and_flush_all() {
    use crate::smp::SmpShared;
    use std::sync::atomic::Ordering;

    let ram_bytes = 8 * 1024 * 1024;
    let shared = SmpShared::new(2);
    shared.init_jit_for_ram(ram_bytes);

    let mut cpu = Cpu::new();
    cpu.init_jit_for_ram(ram_bytes, 4);
    cpu.local_jit_smc_epoch = shared.jit_smc_epoch.load(Ordering::Acquire);

    // 1. Monotonic 64-bit epoch progression past 2^32 must deliver every PA without wraparound.
    let base_hi = (u32::MAX as u64) - 1;
    shared.jit_smc_epoch.store(base_hi, Ordering::Release);
    cpu.local_jit_smc_epoch = base_hi;

    let pa_a = TEST_RAM_BASE + 0x1000;
    let pa_b = TEST_RAM_BASE + 0x2000;
    let pa_c = TEST_RAM_BASE + 0x3000;
    for &(pa, slot) in &[(pa_a, 10u32), (pa_b, 11u32), (pa_c, 12u32)] {
        assert!(!shared.mark_jit_page_compiled(pa, TEST_RAM_BASE));
        cpu.register_jit_page(pa, pa, slot, TEST_RAM_BASE).unwrap();
    }
    assert!(shared.invalidate_jit_pa(pa_a, TEST_RAM_BASE));
    assert!(shared.invalidate_jit_pa(pa_b, TEST_RAM_BASE));
    assert!(shared.invalidate_jit_pa(pa_c, TEST_RAM_BASE));
    let expected_after_3 = base_hi + 3;
    assert_eq!(shared.jit_smc_epoch.load(Ordering::Acquire), expected_after_3);

    let mut drained = Vec::new();
    let (latest, flush_all) = shared.drain_jit_smc_events(cpu.local_jit_smc_epoch, &mut drained);
    assert_eq!(latest, expected_after_3);
    assert!(!flush_all, "contiguous 64-bit progression must not spuriously flush all");
    assert_eq!(drained, vec![pa_a, pa_b, pa_c]);

    cpu.sync_smp_jit_invalidations(&shared, TEST_RAM_BASE);
    assert_eq!(cpu.local_jit_smc_epoch, expected_after_3);
    assert!(!cpu.pa_page_has_jit_code(pa_a, 12, TEST_RAM_BASE));
    assert!(!cpu.pa_page_has_jit_code(pa_b, 12, TEST_RAM_BASE));
    assert!(!cpu.pa_page_has_jit_code(pa_c, 12, TEST_RAM_BASE));

    // 2. IC IALLUIS (invalidate_jit_all) followed by a single-page invalidation:
    //    - consumer lagging behind flush-all must see flush_all = true
    //    - consumer already at the flush-all epoch must see only the trailing PA.
    let pa_d = TEST_RAM_BASE + 0x4000;
    let pa_e = TEST_RAM_BASE + 0x5000;
    shared.mark_jit_page_compiled(pa_d, TEST_RAM_BASE);
    cpu.register_jit_page(pa_d, pa_d, 13, TEST_RAM_BASE).unwrap();
    let ep_before_flush = shared.jit_smc_epoch.load(Ordering::Acquire);
    shared.invalidate_jit_all();
    let ep_at_flush = shared.jit_smc_epoch.load(Ordering::Acquire);
    shared.mark_jit_page_compiled(pa_e, TEST_RAM_BASE);
    assert!(shared.invalidate_jit_pa(pa_e, TEST_RAM_BASE));
    let ep_after_e = shared.jit_smc_epoch.load(Ordering::Acquire);

    let (ep1, fa1) = shared.drain_jit_smc_events(ep_before_flush, &mut drained);
    assert_eq!(ep1, ep_after_e);
    assert!(fa1, "consumer lagging before IC IALLUIS must trigger full flush");

    let (ep2, fa2) = shared.drain_jit_smc_events(ep_at_flush, &mut drained);
    assert_eq!(ep2, ep_after_e);
    assert!(!fa2, "consumer at IC IALLUIS epoch should replay only subsequent PA");
    assert_eq!(drained, vec![pa_e]);

    cpu.sync_smp_jit_invalidations(&shared, TEST_RAM_BASE);
    assert_eq!(cpu.local_jit_smc_epoch, ep_after_e);
    assert!(!cpu.pa_page_has_jit_code(pa_d, 12, TEST_RAM_BASE));

    // 3. Ring overflow (> 1024 events) must trigger full flush fallback.
    let ep_before_overflow = shared.jit_smc_epoch.load(Ordering::Acquire);
    for i in 0..1030u64 {
        let pa = TEST_RAM_BASE + ((i + 16) << 12);
        shared.mark_jit_page_compiled(pa, TEST_RAM_BASE);
        assert!(shared.invalidate_jit_pa(pa, TEST_RAM_BASE));
    }
    let (ep3, fa3) = shared.drain_jit_smc_events(ep_before_overflow, &mut drained);
    assert_eq!(ep3, shared.jit_smc_epoch.load(Ordering::Acquire));
    assert!(fa3, "ring overflow past log capacity must trigger full flush");

    // 4. reset_jit_state must force full flush for lagging consumers.
    let ep_before_reset = shared.jit_smc_epoch.load(Ordering::Acquire);
    shared.reset_jit_state();
    let (ep4, fa4) = shared.drain_jit_smc_events(ep_before_reset, &mut drained);
    assert_eq!(ep4, shared.jit_smc_epoch.load(Ordering::Acquire));
    assert!(fa4, "reset_jit_state must force full flush for lagging consumers");
}

#[test]
fn smp_jit_smc_epoch_never_advances_before_event_is_enqueued() {
    use crate::smp::SmpShared;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Barrier};

    let ram_bytes = 8 * 1024 * 1024;
    let shared = Arc::new(SmpShared::new(4));
    shared.init_jit_for_ram(ram_bytes);

    // Part A: Deterministic lock-held check. While jit_smc_events lock is held by a consumer,
    // a concurrent producer calling invalidate_jit_pa MUST NOT advance jit_smc_epoch before
    // pushing its event under the lock.
    let pa_lock_test = TEST_RAM_BASE + 0x1000;
    shared.mark_jit_page_compiled(pa_lock_test, TEST_RAM_BASE);
    let initial_epoch = shared.jit_smc_epoch.load(Ordering::Acquire);
    let ev_guard = shared.jit_smc_events.lock().unwrap();
    let prod_started = Arc::new(AtomicBool::new(false));
    let shared_p = Arc::clone(&shared);
    let started_p = Arc::clone(&prod_started);
    let handle = std::thread::spawn(move || {
        started_p.store(true, Ordering::Release);
        assert!(shared_p.invalidate_jit_pa(pa_lock_test, TEST_RAM_BASE));
    });
    while !prod_started.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    // Give producer thread time to clear bitmap and block on jit_smc_events mutex.
    std::thread::sleep(std::time::Duration::from_millis(5));
    assert_eq!(
        shared.jit_smc_epoch.load(Ordering::Acquire),
        initial_epoch,
        "jit_smc_epoch must not advance before producer acquires jit_smc_events and pushes event"
    );
    drop(ev_guard);
    handle.join().unwrap();

    let mut out = Vec::new();
    let (after_ep, flush_all) = shared.drain_jit_smc_events(initial_epoch, &mut out);
    assert_eq!(after_ep, initial_epoch.wrapping_add(1));
    assert!(!flush_all);
    assert_eq!(out, vec![pa_lock_test]);

    // Part B: Multi-threaded producer/consumer stress test. Four producers concurrently publish
    // distinct 4 KiB PA invalidations while two consumers poll jit_smc_epoch and drain events.
    // Every published PA must be delivered (or covered by flush_all) with zero skipped epochs.
    let total_pages = 512usize; // well below JIT_SMC_LOG_CAP (1024) so zero ring overflows occur
    let num_producers = 4usize;
    let pages_per_producer = total_pages / num_producers;
    for i in 0..total_pages {
        let pa = TEST_RAM_BASE + (((i + 32) as u64) << 12);
        shared.mark_jit_page_compiled(pa, TEST_RAM_BASE);
    }

    let base_epoch = shared.jit_smc_epoch.load(Ordering::Acquire);
    let start_barrier = Arc::new(Barrier::new(num_producers + 2));
    let done = Arc::new(AtomicBool::new(false));

    let mut producers = Vec::new();
    for tid in 0..num_producers {
        let s = Arc::clone(&shared);
        let b = Arc::clone(&start_barrier);
        producers.push(std::thread::spawn(move || {
            b.wait();
            for j in 0..pages_per_producer {
                let idx = tid * pages_per_producer + j;
                let pa = TEST_RAM_BASE + (((idx + 32) as u64) << 12);
                assert!(s.invalidate_jit_pa(pa, TEST_RAM_BASE));
            }
        }));
    }

    let mut consumers = Vec::new();
    for _ in 0..2 {
        let s = Arc::clone(&shared);
        let b = Arc::clone(&start_barrier);
        let d = Arc::clone(&done);
        consumers.push(std::thread::spawn(move || {
            let mut local_epoch = base_epoch;
            let mut seen = std::collections::HashSet::new();
            let mut buf = Vec::new();
            b.wait();
            loop {
                let (next_ep, flush) = s.drain_jit_smc_events(local_epoch, &mut buf);
                assert!(!flush, "must not overflow or see missing epoch gaps");
                let delta = next_ep.wrapping_sub(local_epoch) as usize;
                assert_eq!(
                    buf.len(),
                    delta,
                    "every epoch increment must correspond to an already-enqueued event"
                );
                for &pa in &buf {
                    assert!(seen.insert(pa), "duplicate PA {pa:#x} drained");
                }
                local_epoch = next_ep;
                if d.load(Ordering::Acquire)
                    && s.jit_smc_epoch.load(Ordering::Acquire) == local_epoch
                {
                    break;
                }
                std::thread::yield_now();
            }
            (local_epoch, seen)
        }));
    }

    for p in producers {
        p.join().unwrap();
    }
    done.store(true, Ordering::Release);

    let expected_final_epoch = base_epoch + (total_pages as u64);
    for c in consumers {
        let (final_ep, seen) = c.join().unwrap();
        assert_eq!(final_ep, expected_final_epoch);
        assert_eq!(
            seen.len(),
            total_pages,
            "consumer must observe every single invalidated PA without skipping any"
        );
    }
}

#[test]
fn smp_jit_eviction_keeps_write_protection_and_never_counts_as_smc() {
    use crate::smp::SmpShared;
    use std::sync::atomic::Ordering;

    let ram_bytes = 8 * 1024 * 1024;
    let shared = SmpShared::new(1);
    shared.init_jit_for_ram(ram_bytes);
    let mut cpu = Cpu::new();
    cpu.init_jit_for_ram(ram_bytes, 4);
    cpu.local_jit_smc_epoch = shared.jit_smc_epoch.load(Ordering::Acquire);
    let pa = TEST_RAM_BASE + 0x1000;

    for slot in 10..30u32 {
        shared.mark_jit_page_compiled(pa, TEST_RAM_BASE);
        cpu.register_jit_page(pa, pa, slot, TEST_RAM_BASE).unwrap();
        let epoch = shared.record_jit_eviction(pa, TEST_RAM_BASE).unwrap();
        cpu.sync_smp_jit_invalidations(&shared, TEST_RAM_BASE);
        shared.ack_jit_smc_epoch(0, cpu.local_jit_smc_epoch);

        assert_eq!(cpu.local_jit_smc_epoch, epoch);
        assert_eq!(cpu.jit_page_slots[1], 0);
        assert_eq!(cpu.jit_smc_counts[1], 0);
        assert_eq!(cpu.jit_hot_counts[1], 0, "page must not become no_jit");
        assert!(shared.pa_page_has_jit_code(pa, 12, TEST_RAM_BASE));
    }
    assert_eq!(shared.jit_smc_counts.get().unwrap()[1].load(Ordering::Relaxed), 0);
    assert!(shared.jit_host_invalidations.lock().unwrap().is_empty());
    assert!(shared.enqueue_jit_compile(pa, pa, 0, TEST_RAM_BASE));
    assert_eq!(shared.jit_compile_queue.lock().unwrap().len(), 1);
    assert!(
        shared.invalidate_jit_pa(pa, TEST_RAM_BASE),
        "a guest store to an evicted page must still be seen as SMC"
    );
}

#[test]
fn smp_jit_eviction_stops_before_overflowing_a_lagging_vcpu() {
    use crate::smp::SmpShared;
    use std::sync::atomic::Ordering;

    let shared = SmpShared::new(2);
    shared.init_jit_for_ram(8 * 1024 * 1024);
    let start = shared.jit_smc_epoch.load(Ordering::Acquire);
    let evict = |i: u64| shared.record_jit_eviction(TEST_RAM_BASE + ((i % 2048) << 12), TEST_RAM_BASE);

    let mut accepted = 0u64;
    while let Some(epoch) = evict(accepted) {
        accepted += 1;
        shared.ack_jit_smc_epoch(0, epoch);
        assert!(accepted < 1024, "vCPU 1 never acknowledged, so evictions must stop");
    }
    let mut drained = Vec::new();
    let (latest, flush_all) = shared.drain_jit_smc_events(start, &mut drained);
    assert!(!flush_all, "lagging vCPU must still be able to replay every eviction");
    assert_eq!(drained.len() as u64, accepted);

    shared.ack_jit_smc_epoch(1, latest);
    assert!(evict(accepted).is_some());
}

#[test]
fn register_jit_page_entries_does_not_poison_foreign_asid_jit_chain() {
    use crate::jit_abi::jit_chain_index_pc;

    let bus = TestBus::new(256 * 1024);
    let mut cpu = Cpu::new();
    let shared_va = 0x0000_7FF6_0001_0000u64;
    let pa_proc_a = TEST_RAM_BASE + 0x1000;
    cpu.reset_boot(shared_va, 0);
    cpu.init_jit_for_ram(bus.ram.len(), 4);

    // vCPU is currently executing Process B (ASID 2) when async compilation for
    // Process A's physical page (`pa_proc_a`, compiled at `shared_va`) finishes.
    cpu.sys.ttbr0_el1 = (2u64 << 48) | 0x4002_0000;
    cpu.register_jit_page_entries(pa_proc_a, shared_va, 77, &[0], TEST_RAM_BASE)
        .unwrap();

    let cidx = jit_chain_index_pc(shared_va);
    assert_eq!(
        cpu.jit_chain[cidx].slot, 0,
        "registering another process's PA must not poison active ASID's jit_chain"
    );
    assert!(
        !cpu.jit_va_live.contains(&(shared_va & !cpu.tlb_page_mask)),
        "unverified VA must not be marked live during async page registration"
    );
}

#[test]
fn step_batch_seeds_jit_chain_before_invoke_so_mid_block_tlbi_invalidates() {
    use crate::jit_abi::{jit_chain_index_pc, JIT_EXIT_BUDGET};

    let mut bus = TestBus::new(256 * 1024);
    let mut cpu = Cpu::new();
    let page_a = TEST_RAM_BASE + 0x1000;
    let page_b = TEST_RAM_BASE + 0x2000;
    cpu.reset_boot(page_a, 0);
    cpu.init_jit_for_ram(bus.ram.len(), 4);
    bus.write_insns(page_a, &[0xD503_201F, 0x1400_03FF]);
    bus.write_insns(page_b, &[0xD503_201F]);
    cpu.register_jit_page(page_a, page_a, 66, TEST_RAM_BASE)
        .unwrap();

    let cidx = jit_chain_index_pc(page_a);
    let epoch_before = cpu.jit_epoch;
    let mut saw_seeded_in_invoke = false;
    let _ = cpu.step_batch_with_time_and_jit(&mut bus, 16, None, &mut |c, _b, slot, _| {
        assert_eq!(slot, 66);
        saw_seeded_in_invoke =
            c.jit_chain[cidx].va == page_a && c.jit_chain[cidx].slot == 66 && c.jit_chain[cidx].epoch == epoch_before;
        // Simulate a targeted `TLBI VAE1` for `page_a` executing mid-block.
        c.flush_tlb_va(page_a, None);
        c.jit_state.insn_count += 4;
        c.jit_state.pc = page_b;
        c.sync_from_jit_state();
        JIT_EXIT_BUDGET
    });

    assert!(
        saw_seeded_in_invoke,
        "step_batch must seed jit_chain and jit_va_live before invoking JIT block"
    );
    assert_ne!(
        cpu.jit_epoch, epoch_before,
        "mid-block TLBI VAE1 on active page must bump jit_epoch"
    );
    assert_ne!(
        cpu.jit_chain[cidx].epoch, cpu.jit_epoch,
        "post-invoke step_batch must not re-stamp stale jit_chain entry after mid-block TLBI"
    );
}

#[test]
fn resolve_compiled_jit_target_fast_refuses_stale_smp_epochs() {
    use crate::jit_abi::{encode_fast_tlb_host_ptr, jit_chain_index_pc, FastTlbEntry};
    use crate::smp::SmpShared;
    use std::sync::Arc;

    struct SmpStubBus {
        inner: TestBus,
        shared: Arc<SmpShared>,
    }

    impl SystemBus for SmpStubBus {
        fn is_smp(&self) -> bool {
            true
        }
        fn smp_shared(&self) -> Option<&SmpShared> {
            Some(&self.shared)
        }
        fn ram_base(&self) -> u64 {
            self.inner.ram_base()
        }
        fn ram_raw_ptr(&self) -> *mut u8 {
            self.inner.ram_raw_ptr()
        }
        fn ram_len(&self) -> usize {
            self.inner.ram_len()
        }
        fn ram(&self) -> &[u8] {
            self.inner.ram()
        }
        fn ram_mut(&mut self) -> &mut [u8] {
            self.inner.ram_mut()
        }
        fn mmio_read(&mut self, addr: u64, size: usize) -> u64 {
            self.inner.mmio_read(addr, size)
        }
        fn mmio_write(&mut self, addr: u64, size: usize, val: u64) {
            self.inner.mmio_write(addr, size, val)
        }
        fn gic(&self) -> &GicV2 {
            self.inner.gic()
        }
        fn gic_mut(&mut self) -> &mut GicV2 {
            self.inner.gic_mut()
        }
    }

    let bus = SmpStubBus {
        inner: TestBus::new(256 * 1024),
        shared: Arc::new(SmpShared::new(2)),
    };
    let mut cpu = Cpu::new();
    let pa = TEST_RAM_BASE + 0x1000;
    let va = 0x0000_0001_0000_1000u64;
    cpu.reset_boot(va, 0);
    cpu.init_jit_for_ram(bus.ram_len(), 4);
    cpu.sys.sctlr_el1 |= 1;
    cpu.local_tlb_epoch = bus.shared.tlb_global_epoch.load(std::sync::atomic::Ordering::Acquire);
    cpu.local_jit_smc_epoch = bus.shared.jit_smc_epoch.load(std::sync::atomic::Ordering::Acquire);
    cpu.register_jit_page(pa, va, 55, TEST_RAM_BASE).unwrap();

    let idx = ((va >> cpu.tlb_page_shift) as usize) & crate::mmu::TLB_MASK;
    cpu.fast_tlb[idx] = FastTlbEntry {
        va_page: va >> cpu.tlb_page_shift,
        host_ram_ptr: encode_fast_tlb_host_ptr(bus.ram_raw_ptr(), 0x1000),
        meta: (cpu.tlb_gen << 8) | 0x3F,
    };

    // Pending TLB shootdown must refuse fast resolution and leave jit_chain untouched.
    let new_tlb_ep = bus.shared.broadcast_tlb_op(crate::TlbShootdownOp::All);
    assert_eq!(cpu.resolve_compiled_jit_target_fast(&bus, va, cpu.pstate, true), None);
    assert_eq!(cpu.jit_chain[jit_chain_index_pc(va)].slot, 0);

    // Sync TLB epoch, then advance SMC epoch via rebind: must still refuse.
    cpu.local_tlb_epoch = new_tlb_ep;
    let new_smc_ep = bus.shared.record_jit_rebind_invalidation(pa);
    assert_eq!(cpu.resolve_compiled_jit_target_fast(&bus, va, cpu.pstate, true), None);
    assert_eq!(cpu.jit_chain[jit_chain_index_pc(va)].slot, 0);

    // Once both epochs match, fast resolution succeeds and populates jit_chain.
    cpu.local_jit_smc_epoch = new_smc_ep;
    assert_eq!(
        cpu.resolve_compiled_jit_target_fast(&bus, va, cpu.pstate, true),
        Some((55, 0))
    );
    assert_eq!(cpu.jit_chain[jit_chain_index_pc(va)].slot, 55);
}
