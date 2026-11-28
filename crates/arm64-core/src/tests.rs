use crate::cpu::{Cpu, ExitReason, PSTATE_F, PSTATE_I};
use crate::gic::{GicV2, GICC_BASE, GICC_SIZE, GICD_BASE, GICD_SIZE};
use crate::mmu::{self, AccessType};
use crate::timer::TIMER_PPI_VIRT;
use crate::SystemBus;

const TEST_RAM_BASE: u64 = 0x4000_0000;

struct TestBus {
    ram: Vec<u8>,
    gic: GicV2,
}

impl TestBus {
    fn new(size: usize) -> Self {
        Self {
            ram: vec![0u8; size],
            gic: GicV2::new(),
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
