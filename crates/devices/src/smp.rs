#[cfg(target_family = "wasm")]
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

#[cfg(not(target_family = "wasm"))]
use std::sync::atomic::{AtomicU16, AtomicU64, AtomicU8};

use kido_arm64_core::{
    Cpu, CpuSnapshot, ExitReason, GicCpuInterface, GicDistSnapshot, GicRedistCpuSnapshot,
    GicV2, GicVersion, SmpClock, SmpShared, StepOutcome, SystemBus, GICD_BASE, GICD_SIZE,
    GICR_BASE, MAX_VCPUS, TIMER_FREQ_HZ, VCPU_STATE_BOOTING, VCPU_STATE_HALTED, VCPU_STATE_OFF,
    VCPU_STATE_RUNNING, VCPU_STATE_WFI,
};

use crate::boot::{
    build_fdt, ecam_layout_for_pa_bits, load_kernel_and_initrd_bytes, write_fdt_to_ram, EcamLayout,
    FdtConfig, LoadedImages, FDT_GPA, PCIE_MMIO32_BASE, PCIE_MMIO32_SIZE, PCIE_MMIO64_BASE,
    PCIE_MMIO64_SIZE, PL011_BASE, PL011_SIZE, PL011_SPI, PL031_BASE, PL031_SIZE,
};
use crate::memory::{GuestRam, RAM_BASE};
use crate::pci::{PciBus, PciBusSnapshot, ShmBarConfig};
use crate::pci_msi::{Gicv2mFrame, MsiBackend, GICV2M_SIZE, UEFI_GICV2M_BASE};
use crate::pl011::{Pl011, Pl011Snapshot};
use crate::pl031::{Pl031, Pl031Snapshot};
use crate::uefi::{
    build_uefi_fdt, RamfbConfig, UefiFdtConfig, UefiPlatform, FW_CFG_BASE, FW_CFG_SIZE,
    PFLASH0_BASE, PFLASH1_BASE, PFLASH_SIZE,
};
use crate::virtio::blk::{BlockBackend, VirtioBlk};
use crate::virtio::pci::VirtioPciDevice;
use crate::virtio::{VirtioDevice, VirtioMetalSnapshot, VirtioNetSnapshot};
use crate::MachineStateSnapshot;

struct SmpMsiBackend {
    shared: Arc<SmpShared>,
}

impl MsiBackend for SmpMsiBackend {
    fn inject_msi_spi(&self, spi: u32) {
        if let Some(target) = self.shared.gic.pulse_spi(spi) {
            self.shared.wake_vcpu(target);
        }
    }
}

/// Per-vCPU snapshot state for `.kwsn` v2 snapshots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VcpuSnapshot {
    pub vcpu_id: u32,
    pub online_state: u8,
    pub boot_pc: u64,
    pub boot_x0: u64,
    pub cpu: CpuSnapshot,
}

/// Complete serializable multi-vCPU machine state for `.kwsn` v2 snapshots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmpMachineStateSnapshot {
    pub num_vcpus: u32,
    pub shared_clock_ticks: u64,
    pub tlb_global_epoch: u64,
    pub vcpus: Vec<VcpuSnapshot>,
    pub gic_dist: GicDistSnapshot,
    pub gic_redists: Vec<GicRedistCpuSnapshot>,
    pub pl011: Pl011Snapshot,
    pub pl031: Pl031Snapshot,
    pub pci: PciBusSnapshot,
    pub ecam: EcamLayout,
    pub elapsed_secs: u64,
    pub next_pci_slot: u8,
}

impl SmpMachineStateSnapshot {
    /// Upgrade a legacy v1 single-vCPU `MachineStateSnapshot` into an SMP snapshot with
    /// `target_vcpus` (`1..=16`), keeping vCPU 0's exact state and secondary vCPUs `OFF`.
    pub fn from_v1(v1: MachineStateSnapshot, target_vcpus: usize) -> Self {
        let num_vcpus = target_vcpus.clamp(1, MAX_VCPUS);
        let shared_clock_ticks = v1.cpu.timer.wfi_offset.saturating_add(v1.cpu.insn_count >> 1);

        let mut vcpus = Vec::with_capacity(num_vcpus);
        let v0_state = if v1.cpu.halt_reason.is_some() {
            VCPU_STATE_HALTED as u8
        } else if v1.cpu.wfi_waiting {
            VCPU_STATE_WFI as u8
        } else {
            VCPU_STATE_RUNNING as u8
        };
        vcpus.push(VcpuSnapshot {
            vcpu_id: 0,
            online_state: v0_state,
            boot_pc: 0,
            boot_x0: 0,
            cpu: v1.cpu,
        });
        for i in 1..num_vcpus {
            let mut sec = Cpu::new();
            sec.reset_secondary(i as u32, 0, 0);
            vcpus.push(VcpuSnapshot {
                vcpu_id: i as u32,
                online_state: VCPU_STATE_OFF as u8,
                boot_pc: 0,
                boot_x0: 0,
                cpu: sec.snapshot(),
            });
        }

        let g = &v1.gic;
        let gic_dist = GicDistSnapshot {
            version: GicVersion::V3,
            dist_ctlr: g.dist_ctlr,
            spi_igroup: [g.igroup[1], g.igroup[2], g.igroup[3]],
            spi_enabled: [g.enabled[1], g.enabled[2], g.enabled[3]],
            spi_pending: [g.pending[1], g.pending[2], g.pending[3]],
            spi_level: [g.level[1], g.level[2], g.level[3]],
            spi_active: [g.active[1], g.active[2], g.active[3]],
            spi_priority: g.priority[32..128].try_into().unwrap(),
            spi_target: g.target[32..128].try_into().unwrap(),
            spi_irouter: g.irouter[32..128].try_into().unwrap(),
            spi_icfgr: g.icfgr[2..8].try_into().unwrap(),
        };

        let mut gic_redists = Vec::with_capacity(num_vcpus);
        gic_redists.push(GicRedistCpuSnapshot {
            waker: g.gicr_waker,
            igroup0: g.igroup[0],
            enabled0: g.enabled[0],
            pending0: g.pending[0],
            level0: g.level[0],
            active0: g.active[0],
            icfgr1: g.icfgr[1],
            igrpmod0: g.igrpmod0,
            priority0: g.priority[0..32].try_into().unwrap(),
            cpu_ctlr: g.cpu_ctlr,
            pmr: g.pmr,
            bpr: g.bpr,
            bpr1: g.bpr1,
            icc_ctlr: g.icc_ctlr,
            active_prios: g.active_prios.clone(),
        });
        for _ in 1..num_vcpus {
            gic_redists.push(GicRedistCpuSnapshot {
                waker: 0x6,
                igroup0: 0,
                enabled0: 0,
                pending0: 0,
                level0: 0,
                active0: 0,
                icfgr1: 0,
                igrpmod0: 0,
                priority0: [0; 32],
                cpu_ctlr: 1 << 3,
                pmr: 0,
                bpr: 0,
                bpr1: 0,
                icc_ctlr: 0,
                active_prios: Vec::new(),
            });
        }

        Self {
            num_vcpus: num_vcpus as u32,
            shared_clock_ticks,
            tlb_global_epoch: 1,
            vcpus,
            gic_dist,
            gic_redists,
            pl011: v1.pl011,
            pl031: v1.pl031,
            pci: v1.pci,
            ecam: v1.ecam,
            elapsed_secs: v1.elapsed_secs,
            next_pci_slot: v1.next_pci_slot,
        }
    }

    /// Downcast vCPU 0 state into a legacy v1 `MachineStateSnapshot` (valid when `num_vcpus == 1`).
    pub fn to_v1(&self) -> Result<MachineStateSnapshot, String> {
        if self.vcpus.is_empty() || self.gic_redists.is_empty() {
            return Err("SMP snapshot has no vCPU 0 state".to_string());
        }
        let rd0 = &self.gic_redists[0];
        let d = &self.gic_dist;
        let mut priority = [0u8; 128];
        priority[0..32].copy_from_slice(&rd0.priority0);
        priority[32..128].copy_from_slice(&d.spi_priority);
        let mut target = [1u8; 128];
        target[32..128].copy_from_slice(&d.spi_target);
        let mut irouter = [0u64; 128];
        irouter[32..128].copy_from_slice(&d.spi_irouter);
        let mut icfgr = [0u32; 8];
        icfgr[0] = 0xAAAA_AAAA;
        icfgr[1] = rd0.icfgr1;
        icfgr[2..8].copy_from_slice(&d.spi_icfgr);

        let gic = kido_arm64_core::GicSnapshot {
            version: d.version,
            dist_ctlr: d.dist_ctlr,
            cpu_ctlr: rd0.cpu_ctlr,
            pmr: rd0.pmr,
            bpr: rd0.bpr,
            bpr1: rd0.bpr1,
            icc_ctlr: rd0.icc_ctlr,
            gicr_waker: rd0.waker,
            igrpmod0: rd0.igrpmod0,
            igroup: [rd0.igroup0, d.spi_igroup[0], d.spi_igroup[1], d.spi_igroup[2]],
            enabled: [rd0.enabled0, d.spi_enabled[0], d.spi_enabled[1], d.spi_enabled[2]],
            pending: [rd0.pending0, d.spi_pending[0], d.spi_pending[1], d.spi_pending[2]],
            level: [rd0.level0, d.spi_level[0], d.spi_level[1], d.spi_level[2]],
            active: [rd0.active0, d.spi_active[0], d.spi_active[1], d.spi_active[2]],
            priority,
            target,
            irouter,
            icfgr,
            active_prios: rd0.active_prios.clone(),
        };
        Ok(MachineStateSnapshot {
            cpu: self.vcpus[0].cpu.clone(),
            gic,
            pl011: self.pl011.clone(),
            pl031: self.pl031,
            pci: self.pci.clone(),
            ecam: self.ecam,
            elapsed_secs: self.elapsed_secs,
            next_pci_slot: self.next_pci_slot,
        })
    }
}

/// Shared MMIO devices (PL011, PL031, PCI/VirtIO) protected by a single mutex in SMP mode.
/// GICv3 `GICD` and `GICR` are lock-free inside `SmpShared` and bypass this mutex entirely.
pub struct SharedDevices {
    pub ram: GuestRam,
    pub pl011: Pl011,
    pub pl031: Pl031,
    pub pci: PciBus,
    pub gicv2m: Option<Arc<Gicv2mFrame>>,
    pub uefi: Option<UefiPlatform>,
    pub ecam: EcamLayout,
    pub elapsed_secs: u64,
    pub next_pci_slot: u8,
    pub net_now_ms: u64,
}

impl SharedDevices {
    pub fn sync_device_irqs(&self, shared: &SmpShared) {
        if let Some(target) = shared
            .gic
            .set_spi_level(PL011_SPI, self.pl011.irq_asserted())
        {
            shared.wake_vcpu(target);
        }
        let pci_levels = self.pci.intx_spi_levels();
        for (i, &asserted) in pci_levels.iter().enumerate() {
            if let Some(target) = shared.gic.set_spi_level(3 + i as u32, asserted) {
                shared.wake_vcpu(target);
            }
        }
    }
}

/// Sample host monotonic wall clock every N safepoints (~30 us in interp, ~450 us in Kirito JIT).
const SMP_CLOCK_SAMPLE_STRIDE: u32 = 32;
/// Brief spin-before-park `WFE` count so short kernel spinlocks avoid 20 us futex sleep.
const SMP_WFE_SPIN_LIMIT: u32 = 8;
/// Instruction gap that resets consecutive `WFE` spin streak.
const SMP_WFE_RESET_INSNS: u64 = 64;

/// Per-vCPU `SystemBus` implementation for SMP execution.
///
/// - Guest RAM reads/writes go lock-free through page-aligned raw pointers.
/// - GICv3 `GICD`, `GICR`, and `ICC_*_EL1` go lock-free through `SmpShared.gic`.
/// - Only non-GIC MMIO (PL011, PL031, PCI/VirtIO) acquires `SharedDevices` mutex,
///   temporarily clearing `online_running_mask` so cross-vCPU `TLBI *IS` shootdowns never stall.
pub struct SmpVcpuBus {
    pub vcpu_id: usize,
    pub ram: GuestRam,
    pub shared: Arc<SmpShared>,
    pub devices: Arc<Mutex<SharedDevices>>,
    pub metal_yield_hint: Arc<AtomicU32>,
    pub cpu_if: GicCpuInterface,
    pub dummy_gic: GicV2,
    pub last_seen_epoch: u64,
    pub last_clock_insns: u64,
    pub clock_safepoints: u32,
    pub wfe_streak: u32,
    pub last_wfe_insns: u64,
    pub tlb_resync_needed: bool,
    pub tlb_ops_scratch: Vec<kido_arm64_core::TlbShootdownOp>,
    pub synced_undefs: usize,
    pub synced_sysregs: usize,
    pub ecam: EcamLayout,
}

impl SmpVcpuBus {
    #[inline]
    fn apply_pending_tlb_ops(&mut self, cpu: &mut Cpu) {
        let ram_base = self.ram.base();
        match self
            .shared
            .drain_tlb_ops(cpu.local_tlb_epoch, &mut self.tlb_ops_scratch)
        {
            Some(ep) => {
                for &op in &self.tlb_ops_scratch {
                    cpu.apply_tlb_shootdown_op(op, ram_base);
                }
                cpu.local_tlb_epoch = ep;
            }
            None => {
                // Capture global epoch BEFORE flushing so any shootdown published concurrently
                // during `flush_tlb_all()` remains visible (`global > local_tlb_epoch`).
                let ep = self.shared.tlb_global_epoch.load(Ordering::SeqCst);
                cpu.flush_tlb_all();
                cpu.local_tlb_epoch = ep;
            }
        }
        self.shared.vcpus[self.vcpu_id]
            .tlb_ack_epoch
            .store(cpu.local_tlb_epoch, Ordering::Release);
        self.last_seen_epoch = cpu.local_tlb_epoch;
    }

    #[inline]
    fn flush_clock(&mut self, insn_count: u64, threshold: u64, force_wall_sample: bool) {
        self.clock_safepoints = self.clock_safepoints.wrapping_add(1);
        if force_wall_sample || self.clock_safepoints >= SMP_CLOCK_SAMPLE_STRIDE {
            self.clock_safepoints = 0;
            self.shared.clock.sample_wall_clock();
        }
        if insn_count < self.last_clock_insns {
            self.last_clock_insns = insn_count;
            return;
        }
        let delta = insn_count - self.last_clock_insns;
        if delta >= threshold {
            self.last_clock_insns = insn_count;
            let running = self
                .shared
                .online_running_mask
                .load(Ordering::Relaxed)
                .count_ones()
                .max(1);
            self.shared.clock.advance_from_insns(delta, running);
        }
    }
    #[inline]
    fn in_range(addr: u64, len: usize, base: u64, size: u64) -> Option<u64> {
        let end = addr.checked_add(len as u64)?;
        let region_end = base.checked_add(size)?;
        if addr >= base && end <= region_end {
            Some(addr - base)
        } else {
            None
        }
    }
}

impl SystemBus for SmpVcpuBus {
    #[inline(always)]
    fn is_smp(&self) -> bool {
        true
    }

    #[inline(always)]
    fn smp_shared(&self) -> Option<&SmpShared> {
        Some(&self.shared)
    }

    #[inline(always)]
    fn ram_base(&self) -> u64 {
        self.ram.base()
    }

    #[inline(always)]
    fn ram_raw_ptr(&self) -> *mut u8 {
        self.ram.raw_ptr()
    }

    #[inline(always)]
    fn ram_len(&self) -> usize {
        self.ram.len()
    }

    #[inline(always)]
    fn ensure_ram_present(&self, off: usize, len: usize) {
        self.ram.ensure_range_present(off, len);
    }

    #[inline(always)]
    fn mark_ram_dirty(&self, off: usize, len: usize) {
        self.ram.mark_range_dirty(off, len);
    }

    #[inline(always)]
    fn dma_write_gen(&self) -> u64 {
        self.ram.dma_write_gen()
    }

    #[inline(always)]
    fn collect_dma_dirty_4k_since(&self, since_gen: u64, out: &mut Vec<usize>) -> Option<u64> {
        self.ram.collect_dma_dirty_4k_since(since_gen, out)
    }

    #[inline(always)]
    fn ram(&self) -> &[u8] {
        self.ram.as_slice()
    }

    #[inline(always)]
    fn ram_mut(&mut self) -> &mut [u8] {
        self.ram.as_mut_slice()
    }

    #[inline(always)]
    fn ram_read_u8(&self, off: usize) -> u8 {
        #[cfg(not(target_family = "wasm"))]
        unsafe {
            AtomicU8::from_ptr(self.ram.raw_ptr().add(off)).load(Ordering::Relaxed)
        }
        #[cfg(target_family = "wasm")]
        unsafe {
            ptr::read(self.ram.raw_ptr().add(off))
        }
    }

    #[inline(always)]
    fn ram_read_u16(&self, off: usize) -> u16 {
        #[cfg(not(target_family = "wasm"))]
        unsafe {
            let p = self.ram.raw_ptr().add(off);
            if (off & 1) == 0 {
                AtomicU16::from_ptr(p as *mut u16).load(Ordering::Relaxed)
            } else {
                let b0 = AtomicU8::from_ptr(p).load(Ordering::Relaxed);
                let b1 = AtomicU8::from_ptr(p.add(1)).load(Ordering::Relaxed);
                u16::from_le_bytes([b0, b1])
            }
        }
        #[cfg(target_family = "wasm")]
        unsafe {
            u16::from_le_bytes(ptr::read_unaligned(self.ram.raw_ptr().add(off) as *const [u8; 2]))
        }
    }

    #[inline(always)]
    fn ram_read_u32(&self, off: usize) -> u32 {
        #[cfg(not(target_family = "wasm"))]
        unsafe {
            let p = self.ram.raw_ptr().add(off);
            if (off & 3) == 0 {
                AtomicU32::from_ptr(p as *mut u32).load(Ordering::Relaxed)
            } else {
                let b0 = AtomicU8::from_ptr(p).load(Ordering::Relaxed);
                let b1 = AtomicU8::from_ptr(p.add(1)).load(Ordering::Relaxed);
                let b2 = AtomicU8::from_ptr(p.add(2)).load(Ordering::Relaxed);
                let b3 = AtomicU8::from_ptr(p.add(3)).load(Ordering::Relaxed);
                u32::from_le_bytes([b0, b1, b2, b3])
            }
        }
        #[cfg(target_family = "wasm")]
        unsafe {
            u32::from_le_bytes(ptr::read_unaligned(self.ram.raw_ptr().add(off) as *const [u8; 4]))
        }
    }

    #[inline(always)]
    fn ram_read_u64(&self, off: usize) -> u64 {
        #[cfg(not(target_family = "wasm"))]
        unsafe {
            let p = self.ram.raw_ptr().add(off);
            if (off & 7) == 0 {
                AtomicU64::from_ptr(p as *mut u64).load(Ordering::Relaxed)
            } else {
                let mut bytes = [0u8; 8];
                for (i, slot) in bytes.iter_mut().enumerate() {
                    *slot = AtomicU8::from_ptr(p.add(i)).load(Ordering::Relaxed);
                }
                u64::from_le_bytes(bytes)
            }
        }
        #[cfg(target_family = "wasm")]
        unsafe {
            u64::from_le_bytes(ptr::read_unaligned(self.ram.raw_ptr().add(off) as *const [u8; 8]))
        }
    }

    #[inline(always)]
    fn ram_write_u8(&mut self, off: usize, val: u8) {
        #[cfg(not(target_family = "wasm"))]
        unsafe {
            AtomicU8::from_ptr(self.ram.raw_ptr().add(off)).store(val, Ordering::Relaxed);
        }
        #[cfg(target_family = "wasm")]
        unsafe {
            ptr::write(self.ram.raw_ptr().add(off), val);
        }
    }

    #[inline(always)]
    fn ram_write_u16(&mut self, off: usize, val: u16) {
        #[cfg(not(target_family = "wasm"))]
        unsafe {
            let p = self.ram.raw_ptr().add(off);
            if (off & 1) == 0 {
                AtomicU16::from_ptr(p as *mut u16).store(val, Ordering::Relaxed);
            } else {
                let b = val.to_le_bytes();
                AtomicU8::from_ptr(p).store(b[0], Ordering::Relaxed);
                AtomicU8::from_ptr(p.add(1)).store(b[1], Ordering::Relaxed);
            }
        }
        #[cfg(target_family = "wasm")]
        unsafe {
            ptr::write_unaligned(
                self.ram.raw_ptr().add(off) as *mut [u8; 2],
                val.to_le_bytes(),
            );
        }
    }

    #[inline(always)]
    fn ram_write_u32(&mut self, off: usize, val: u32) {
        #[cfg(not(target_family = "wasm"))]
        unsafe {
            let p = self.ram.raw_ptr().add(off);
            if (off & 3) == 0 {
                AtomicU32::from_ptr(p as *mut u32).store(val, Ordering::Relaxed);
            } else {
                let b = val.to_le_bytes();
                for (i, &byte) in b.iter().enumerate() {
                    AtomicU8::from_ptr(p.add(i)).store(byte, Ordering::Relaxed);
                }
            }
        }
        #[cfg(target_family = "wasm")]
        unsafe {
            ptr::write_unaligned(
                self.ram.raw_ptr().add(off) as *mut [u8; 4],
                val.to_le_bytes(),
            );
        }
    }

    #[inline(always)]
    fn ram_write_u64(&mut self, off: usize, val: u64) {
        #[cfg(not(target_family = "wasm"))]
        unsafe {
            let p = self.ram.raw_ptr().add(off);
            if (off & 7) == 0 {
                AtomicU64::from_ptr(p as *mut u64).store(val, Ordering::Relaxed);
            } else {
                let b = val.to_le_bytes();
                for (i, &byte) in b.iter().enumerate() {
                    AtomicU8::from_ptr(p.add(i)).store(byte, Ordering::Relaxed);
                }
            }
        }
        #[cfg(target_family = "wasm")]
        unsafe {
            ptr::write_unaligned(
                self.ram.raw_ptr().add(off) as *mut [u8; 8],
                val.to_le_bytes(),
            );
        }
    }

    fn mmio_read(&mut self, addr: u64, size: usize) -> u64 {
        if !matches!(size, 1 | 2 | 4 | 8) {
            return 0;
        }
        // Lock-free GICv3 GICD and GICR paths
        if let Some(off) = Self::in_range(addr, size, GICD_BASE, GICD_SIZE) {
            return self.shared.gic.read_dist(self.vcpu_id, off, size);
        }
        let gicr_size = self.shared.gic.gicr_region_size();
        if let Some(off) = Self::in_range(addr, size, GICR_BASE, gicr_size) {
            return self.shared.gic.read_redist(off, size);
        }

        // Release online_running_mask while holding device lock so peer TLBI shootdowns never stall.
        self.shared.leave_running(self.vcpu_id);
        let res = {
            let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ref mut uefi) = dev.uefi {
                if let Some(off) = Self::in_range(addr, size, PFLASH0_BASE, PFLASH_SIZE) {
                    let val = uefi.pflash0.read(off, size);
                    drop(dev);
                    let epoch = self.shared.enter_running(self.vcpu_id);
                    if epoch != self.last_seen_epoch {
                        self.tlb_resync_needed = true;
                    }
                    return val;
                }
                if let Some(off) = Self::in_range(addr, size, PFLASH1_BASE, PFLASH_SIZE) {
                    let val = uefi.pflash1.read(off, size);
                    drop(dev);
                    let epoch = self.shared.enter_running(self.vcpu_id);
                    if epoch != self.last_seen_epoch {
                        self.tlb_resync_needed = true;
                    }
                    return val;
                }
                if let Some(off) = Self::in_range(addr, size, FW_CFG_BASE, FW_CFG_SIZE) {
                    let val = uefi.fw_cfg.mmio_read(off, size);
                    drop(dev);
                    let epoch = self.shared.enter_running(self.vcpu_id);
                    if epoch != self.last_seen_epoch {
                        self.tlb_resync_needed = true;
                    }
                    return val;
                }
            }
            if let Some(off) = Self::in_range(addr, size, PL011_BASE, PL011_SIZE) {
                let val = dev.pl011.read(off, size);
                dev.sync_device_irqs(&self.shared);
                val
            } else if let Some(off) = Self::in_range(addr, size, PL031_BASE, PL031_SIZE) {
                let elapsed = self.shared.clock.now_ticks() / TIMER_FREQ_HZ;
                dev.elapsed_secs = elapsed;
                dev.pl031.read(off, elapsed)
            } else if let Some((gicv2m, off)) = dev
                .gicv2m
                .as_ref()
                .and_then(|g| Self::in_range(addr, size, g.base(), GICV2M_SIZE).map(|o| (g, o)))
            {
                let mut buf = [0u8; 8];
                gicv2m.read(off, &mut buf[..size]);
                u64::from_le_bytes(buf)
            } else if let Some(off) = Self::in_range(addr, size, self.ecam.base, self.ecam.size) {
                let mut buf = [0u8; 8];
                dev.pci.ecam_read(off, &mut buf[..size]);
                u64::from_le_bytes(buf)
            } else if Self::in_range(addr, size, PCIE_MMIO32_BASE, PCIE_MMIO32_SIZE).is_some() {
                let mut buf = [0u8; 8];
                dev.pci.bar_read(addr, &mut buf[..size]);
                dev.sync_device_irqs(&self.shared);
                u64::from_le_bytes(buf)
            } else if Self::in_range(addr, size, PCIE_MMIO64_BASE, PCIE_MMIO64_SIZE).is_some() {
                let mut buf = [0u8; 8];
                dev.pci.bar64_read(addr, &mut buf[..size]);
                u64::from_le_bytes(buf)
            } else {
                0
            }
        };
        let epoch = self.shared.enter_running(self.vcpu_id);
        if epoch != self.last_seen_epoch {
            self.tlb_resync_needed = true;
        }
        res
    }

    fn mmio_write(&mut self, addr: u64, size: usize, val: u64) {
        if !matches!(size, 1 | 2 | 4 | 8) {
            return;
        }
        // Lock-free GICv3 GICD and GICR paths
        if let Some(off) = Self::in_range(addr, size, GICD_BASE, GICD_SIZE) {
            let wake_mask = self.shared.gic.write_dist(self.vcpu_id, off, size, val);
            if wake_mask != 0 {
                self.shared.wake_mask(wake_mask);
            }
            return;
        }
        let gicr_size = self.shared.gic.gicr_region_size();
        if let Some(off) = Self::in_range(addr, size, GICR_BASE, gicr_size) {
            if let Some(target) = self.shared.gic.write_redist(off, size, val) {
                self.shared.wake_vcpu(target);
            }
            return;
        }

        // Release online_running_mask while holding device lock (crucial when VirtIO-Blk fetches chunks).
        self.shared.leave_running(self.vcpu_id);
        let mut wake_vcpu0 = false;
        {
            let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
            let mut handled_uefi = false;
            if dev.uefi.is_some() {
                let SharedDevices { uefi, ram, .. } = &mut *dev;
                if let Some(ref mut u) = uefi {
                    if let Some(off) = Self::in_range(addr, size, PFLASH0_BASE, PFLASH_SIZE) {
                        u.pflash0.write(off, size, val);
                        handled_uefi = true;
                    } else if let Some(off) = Self::in_range(addr, size, PFLASH1_BASE, PFLASH_SIZE) {
                        u.pflash1.write(off, size, val);
                        handled_uefi = true;
                    } else if let Some(off) = Self::in_range(addr, size, FW_CFG_BASE, FW_CFG_SIZE) {
                        u.fw_cfg.mmio_write(off, size, val, ram);
                        handled_uefi = true;
                    }
                }
            }
            if handled_uefi {
                // Already handled by UEFI flash or fw_cfg.
            } else if let Some(off) = Self::in_range(addr, size, PL011_BASE, PL011_SIZE) {
                dev.pl011.write(off, val);
                if dev.pl011.tx_pending_len() > 0 {
                    self.shared.console_tx_pending.store(1, Ordering::Release);
                    if self.vcpu_id > 0 {
                        wake_vcpu0 = true;
                    }
                }
                dev.sync_device_irqs(&self.shared);
            } else if let Some(off) = Self::in_range(addr, size, PL031_BASE, PL031_SIZE) {
                let elapsed = self.shared.clock.now_ticks() / TIMER_FREQ_HZ;
                dev.elapsed_secs = elapsed;
                dev.pl031.write(off, val, elapsed);
            } else if let Some((gicv2m, off)) = dev
                .gicv2m
                .as_ref()
                .and_then(|g| Self::in_range(addr, size, g.base(), GICV2M_SIZE).map(|o| (g, o)))
            {
                let bytes = val.to_le_bytes();
                gicv2m.write(off, &bytes[..size]);
            } else if let Some(off) = Self::in_range(addr, size, self.ecam.base, self.ecam.size) {
                let bytes = val.to_le_bytes();
                let SharedDevices { pci, ram, .. } = &mut *dev;
                pci.ecam_write(off, &bytes[..size]);
                pci.flush_pending_metal_completions(ram);
                dev.sync_device_irqs(&self.shared);
            } else if Self::in_range(addr, size, PCIE_MMIO32_BASE, PCIE_MMIO32_SIZE).is_some() {
                let bytes = val.to_le_bytes();
                let SharedDevices { pci, ram, .. } = &mut *dev;
                pci.bar_write(addr, &bytes[..size], ram);
                pci.flush_pending_metal_completions(ram);
                if pci.has_pending_metal_req() {
                    self.metal_yield_hint.store(1, Ordering::Release);
                    wake_vcpu0 = true;
                }
                if self.vcpu_id > 0 && pci.has_wisp_tx() {
                    wake_vcpu0 = true;
                }
                dev.sync_device_irqs(&self.shared);
            } else if Self::in_range(addr, size, PCIE_MMIO64_BASE, PCIE_MMIO64_SIZE).is_some() {
                let bytes = val.to_le_bytes();
                dev.pci.bar64_write(addr, &bytes[..size]);
            }
        }
        if wake_vcpu0 {
            self.shared.wake_vcpu(0);
        }
        let epoch = self.shared.enter_running(self.vcpu_id);
        if epoch != self.last_seen_epoch {
            self.tlb_resync_needed = true;
        }
    }

    #[inline(always)]
    fn gic(&self) -> &GicV2 {
        &self.dummy_gic
    }

    #[inline(always)]
    fn gic_mut(&mut self) -> &mut GicV2 {
        &mut self.dummy_gic
    }

    #[inline(always)]
    fn gic_is_v3(&self) -> bool {
        true
    }

    #[inline(always)]
    fn should_yield_batch(&self) -> bool {
        self.shared.pause_requested.load(Ordering::Acquire) != 0
            || self.shared.halt_requested.load(Ordering::Acquire) != 0
            || (self.vcpu_id == 0
                && (self.metal_yield_hint.load(Ordering::Acquire) != 0
                    || self.shared.jit_compile_yield_hint.load(Ordering::Acquire) != 0))
            || (self.vcpu_id > 0
                && self.shared.jit_install_posted_seq.load(Ordering::Relaxed)
                    != self.shared.vcpus[self.vcpu_id]
                        .jit_install_seen_seq
                        .load(Ordering::Relaxed))
    }

    #[inline(always)]
    fn read_counter(&self, _cpu: &Cpu) -> u64 {
        self.shared.clock.now_ticks()
    }

    #[inline(always)]
    fn sync_timer_to_gic(&mut self, cpu: &Cpu) {
        let _ = self.shared.sync_vcpu_timer(self.vcpu_id, &cpu.timer);
    }

    #[inline(always)]
    fn has_pending_irq(&self) -> bool {
        self.shared.gic.has_pending_irq(self.vcpu_id, &self.cpu_if)
    }

    #[inline(always)]
    fn has_pending_fiq(&self) -> bool {
        self.shared.gic.has_pending_fiq(self.vcpu_id, &self.cpu_if)
    }

    #[inline(always)]
    fn has_pending_any(&self) -> bool {
        self.shared.gic.has_pending_any(self.vcpu_id, &self.cpu_if)
    }

    #[inline(always)]
    fn icc_sre(&self) -> u64 {
        0x7
    }

    #[inline(always)]
    fn icc_pmr(&self) -> u64 {
        self.cpu_if.pmr as u64
    }

    #[inline(always)]
    fn write_icc_pmr(&mut self, val: u64) {
        self.cpu_if.pmr = (val as u32) & 0xFF;
    }

    #[inline(always)]
    fn icc_igrpen0(&self) -> u64 {
        (self.cpu_if.cpu_ctlr & 1) as u64
    }

    #[inline(always)]
    fn write_icc_igrpen0(&mut self, val: u64) {
        if (val & 1) != 0 {
            self.cpu_if.cpu_ctlr |= 1;
        } else {
            self.cpu_if.cpu_ctlr &= !1;
        }
    }

    #[inline(always)]
    fn icc_igrpen1(&self) -> u64 {
        ((self.cpu_if.cpu_ctlr >> 1) & 1) as u64
    }

    #[inline(always)]
    fn write_icc_igrpen1(&mut self, val: u64) {
        if (val & 1) != 0 {
            self.cpu_if.cpu_ctlr |= 2;
        } else {
            self.cpu_if.cpu_ctlr &= !2;
        }
    }

    #[inline(always)]
    fn icc_iar0(&mut self) -> u64 {
        self.shared.gic.icc_iar(self.vcpu_id, &mut self.cpu_if, false)
    }

    #[inline(always)]
    fn write_icc_eoir0(&mut self, val: u64) {
        self.shared.gic.icc_eoir(self.vcpu_id, &mut self.cpu_if, val);
    }

    #[inline(always)]
    fn icc_iar1(&mut self) -> u64 {
        self.shared.gic.icc_iar(self.vcpu_id, &mut self.cpu_if, true)
    }

    #[inline(always)]
    fn write_icc_eoir1(&mut self, val: u64) {
        self.shared.gic.icc_eoir(self.vcpu_id, &mut self.cpu_if, val);
    }

    #[inline(always)]
    fn write_icc_dir(&mut self, val: u64) {
        self.shared
            .gic
            .deactivate_intid(self.vcpu_id, (val as u32) & 0x3FF);
    }

    #[inline(always)]
    fn icc_hppir0(&self) -> u64 {
        self.shared
            .gic
            .highest_pending(self.vcpu_id, &self.cpu_if, Some(false))
            .map_or(1023, |(id, _, _)| id) as u64
    }

    #[inline(always)]
    fn icc_hppir1(&self) -> u64 {
        self.shared
            .gic
            .highest_pending(self.vcpu_id, &self.cpu_if, Some(true))
            .map_or(1023, |(id, _, _)| id) as u64
    }

    #[inline(always)]
    fn icc_rpr(&self) -> u64 {
        self.cpu_if.running_priority() as u64
    }

    #[inline(always)]
    fn icc_ctlr(&self) -> u64 {
        self.cpu_if.icc_ctlr as u64
    }

    #[inline(always)]
    fn write_icc_ctlr(&mut self, val: u64) {
        self.cpu_if.icc_ctlr = (val as u32) & 0x7F;
    }

    #[inline(always)]
    fn icc_bpr0(&self) -> u64 {
        self.cpu_if.bpr as u64
    }

    #[inline(always)]
    fn write_icc_bpr0(&mut self, val: u64) {
        self.cpu_if.bpr = (val as u32) & 0x7;
    }

    #[inline(always)]
    fn icc_bpr1(&self) -> u64 {
        self.cpu_if.bpr1 as u64
    }

    #[inline(always)]
    fn write_icc_bpr1(&mut self, val: u64) {
        self.cpu_if.bpr1 = (val as u32) & 0x7;
    }

    #[inline(always)]
    fn write_icc_sgir(&mut self, val: u64) {
        let wake_mask = self.shared.gic.write_icc_sgir(self.vcpu_id, val);
        if wake_mask != 0 {
            self.shared.wake_mask(wake_mask);
        }
    }

    #[inline]
    fn psci_cpu_on(&mut self, target_mpidr: u64, entry_pa: u64, context_id: u64) -> u64 {
        self.shared.psci_cpu_on(target_mpidr, entry_pa, context_id)
    }

    #[inline]
    fn psci_affinity_info(&self, target_mpidr: u64) -> u64 {
        self.shared.psci_affinity_info(target_mpidr)
    }

    fn psci_notify_halt(&mut self, reason: &ExitReason) {
        match reason {
            ExitReason::SystemOff => self.shared.request_halt(2),
            ExitReason::SystemReset => self.shared.request_halt(3),
            ExitReason::CpuOff => {
                self.shared.vcpus[self.vcpu_id]
                    .state
                    .store(VCPU_STATE_OFF, Ordering::Release);
            }
            _ => {}
        }
    }

    #[inline]
    fn smp_enter_batch(&mut self, cpu: &mut Cpu) {
        if self.last_clock_insns == 0 || self.last_clock_insns > cpu.insn_count {
            self.last_clock_insns = cpu.insn_count;
        }
        let epoch = self.shared.enter_running(self.vcpu_id);
        if epoch != cpu.local_tlb_epoch {
            self.apply_pending_tlb_ops(cpu);
        }
        let jit_smc = self.shared.jit_smc_epoch.load(Ordering::Acquire);
        if jit_smc != cpu.local_jit_smc_epoch {
            cpu.sync_smp_jit_invalidations(&self.shared, self.ram.base());
        }
        self.shared
            .ack_jit_smc_epoch(self.vcpu_id, cpu.local_jit_smc_epoch);
        self.last_seen_epoch = cpu.local_tlb_epoch;
        self.tlb_resync_needed = false;
    }

    #[inline]
    fn smp_leave_batch(&mut self, cpu: &mut Cpu) {
        self.flush_clock(cpu.insn_count, 64, true);
        self.shared
            .sync_diag_logs(cpu, &mut self.synced_undefs, &mut self.synced_sysregs);
        self.shared.vcpus[self.vcpu_id]
            .insn_count_shared
            .store(cpu.insn_count, Ordering::Relaxed);
        self.shared.vcpus[self.vcpu_id]
            .pc_shared
            .store(cpu.pc, Ordering::Relaxed);
        self.shared.leave_running(self.vcpu_id);
    }

    #[inline]
    fn smp_safepoint(&mut self, cpu: &mut Cpu) {
        self.tlb_resync_needed = false;
        self.flush_clock(cpu.insn_count, 1024, false);
        let cur = self.shared.tlb_global_epoch.load(Ordering::Acquire);
        if cur != cpu.local_tlb_epoch {
            self.apply_pending_tlb_ops(cpu);
        }
        let jit_smc = self.shared.jit_smc_epoch.load(Ordering::Acquire);
        if jit_smc != cpu.local_jit_smc_epoch {
            cpu.sync_smp_jit_invalidations(&self.shared, self.ram.base());
        }
        self.shared
            .ack_jit_smc_epoch(self.vcpu_id, cpu.local_jit_smc_epoch);
        self.shared
            .sync_diag_logs(cpu, &mut self.synced_undefs, &mut self.synced_sysregs);
        self.shared.vcpus[self.vcpu_id]
            .insn_count_shared
            .store(cpu.insn_count, Ordering::Relaxed);
        self.shared.vcpus[self.vcpu_id]
            .pc_shared
            .store(cpu.pc, Ordering::Relaxed);
    }

    #[inline]
    fn smp_tlbi_broadcast(&mut self, cpu: &mut Cpu) {
        self.smp_tlbi_broadcast_op(cpu, kido_arm64_core::TlbShootdownOp::All);
    }

    #[inline]
    fn smp_tlbi_broadcast_op(&mut self, cpu: &mut Cpu, op: kido_arm64_core::TlbShootdownOp) {
        // Atomically drain any peer shootdowns in `(local_tlb_epoch + 1)..=prev_global` AND
        // publish `op` at `epoch = prev_global + 1` under the ring lock so no concurrent peer
        // `TLBI *IS` can ever be skipped between drain and publish.
        let (epoch, overflow) = self.shared.broadcast_tlb_op_and_drain(
            cpu.local_tlb_epoch,
            op,
            &mut self.tlb_ops_scratch,
        );
        let ram_base = self.ram.base();
        if overflow {
            cpu.flush_tlb_all();
        } else {
            for &prev_op in &self.tlb_ops_scratch {
                cpu.apply_tlb_shootdown_op(prev_op, ram_base);
            }
            cpu.apply_tlb_shootdown_op(op, ram_base);
        }
        cpu.local_tlb_epoch = epoch;
        self.last_seen_epoch = epoch;
        cpu.pending_tlbi_ish = true;
        cpu.pending_tlbi_epoch = epoch;
        // Publish acknowledgment ONLY AFTER all intervening peer ops and `op` are locally applied.
        self.shared.vcpus[self.vcpu_id]
            .tlb_ack_epoch
            .store(epoch, Ordering::Release);
    }

    #[inline]
    fn smp_dsb_ish(&mut self, cpu: &mut Cpu) {
        let need = cpu.pending_tlbi_epoch;
        cpu.pending_tlbi_ish = false;
        let ram_base = self.ram.base();
        let ops = &mut self.tlb_ops_scratch;
        self.shared.wait_tlb_shootdown(self.vcpu_id, need, || {
            match self.shared.drain_tlb_ops(cpu.local_tlb_epoch, ops) {
                Some(ep) => {
                    for &op in ops.iter() {
                        cpu.apply_tlb_shootdown_op(op, ram_base);
                    }
                    cpu.local_tlb_epoch = ep;
                }
                None => {
                    let ep = self.shared.tlb_global_epoch.load(Ordering::SeqCst);
                    cpu.flush_tlb_all();
                    cpu.local_tlb_epoch = ep;
                }
            }
            Some(cpu.local_tlb_epoch)
        });
        if self.shared.tlb_global_epoch.load(Ordering::Acquire) != cpu.local_tlb_epoch {
            self.apply_pending_tlb_ops(cpu);
        }
        self.last_seen_epoch = cpu.local_tlb_epoch;
    }

    #[inline]
    fn smp_sev(&mut self) {
        self.shared.signal_sev();
    }

    #[inline]
    fn smp_wfe(&mut self, cpu: &mut Cpu) {
        self.smp_safepoint(cpu);
        let _ = self.shared.sync_vcpu_timer(self.vcpu_id, &cpu.timer);
        if self.shared.gic.has_pending_any(self.vcpu_id, &self.cpu_if) {
            self.wfe_streak = 0;
            return;
        }
        if cpu.insn_count.saturating_sub(self.last_wfe_insns) > SMP_WFE_RESET_INSNS {
            self.wfe_streak = 0;
        }
        self.last_wfe_insns = cpu.insn_count;
        self.wfe_streak = self.wfe_streak.saturating_add(1);
        if self.wfe_streak <= SMP_WFE_SPIN_LIMIT {
            std::hint::spin_loop();
            return;
        }
        // XNU ticket-lock waiters execute `LDXR` + `WFE` waiting for a release store (`STLR`/LSE)
        // on the monitored word. Spin-poll the monitored RAM word briefly before parking in
        // `wait_sev_brief()` so lock handoffs wake in nanoseconds instead of 20-60 us wait timeouts.
        if cpu.excl.valid && !cpu.excl_is_pair && cpu.excl_size <= 3 {
            let width = 1usize << cpu.excl_size;
            let pa = cpu.excl_pa;
            if (pa & ((width - 1) as u64)) == 0 {
                if let Some(off) = self.ram_offset(pa, width) {
                    let ptr = unsafe { self.ram_raw_ptr().add(off) };
                    for iter in 0..2048u32 {
                        if unsafe {
                            SmpShared::monitored_word_changed(
                                ptr,
                                cpu.excl_size,
                                cpu.excl_expected_lo,
                            )
                        } {
                            self.wfe_streak = 0;
                            return;
                        }
                        if (iter & 63) == 63 {
                            self.smp_safepoint(cpu);
                            let _ = self.shared.sync_vcpu_timer(self.vcpu_id, &cpu.timer);
                            if self.shared.gic.has_pending_any(self.vcpu_id, &self.cpu_if)
                                || self.shared.pause_requested.load(Ordering::Acquire) != 0
                                || self.shared.halt_requested.load(Ordering::Acquire) != 0
                            {
                                self.wfe_streak = 0;
                                return;
                            }
                        }
                        std::hint::spin_loop();
                    }
                }
            }
        }
        self.shared.leave_running(self.vcpu_id);
        self.shared.wait_sev_brief();
        let epoch = self.shared.enter_running(self.vcpu_id);
        if epoch != cpu.local_tlb_epoch {
            self.apply_pending_tlb_ops(cpu);
        }
        self.last_seen_epoch = cpu.local_tlb_epoch;
    }

    #[inline(always)]
    fn needs_immediate_safepoint(&self) -> bool {
        self.tlb_resync_needed
    }
}

/// Exclusive per-vCPU execution slot (CPU architectural state + per-vCPU bus).
pub struct SmpVcpuSlot {
    pub cpu: Cpu,
    pub bus: SmpVcpuBus,
}

/// Up-to-16-vCPU ARM64 SMP virtual machine supporting both native OS threads and
/// WebAssembly SharedArrayBuffer Web Workers.
pub struct SmpMachine {
    pub num_vcpus: usize,
    pub ram: GuestRam,
    pub shared: Arc<SmpShared>,
    pub devices: Arc<Mutex<SharedDevices>>,
    pub metal_yield_hint: Arc<AtomicU32>,
    pub vcpus: Vec<Mutex<SmpVcpuSlot>>,
}

impl SmpMachine {
    pub fn new(num_vcpus: usize, ram_size: usize, epoch_secs: i64) -> Result<Self, String> {
        let n = num_vcpus.clamp(1, MAX_VCPUS);
        let ram = GuestRam::allocate(RAM_BASE, ram_size).map_err(|e| e.to_string())?;
        let shared = Arc::new(SmpShared::new(n));
        let ecam = ecam_layout_for_pa_bits(40);
        let devices = Arc::new(Mutex::new(SharedDevices {
            ram: ram.clone_shared(),
            pl011: Pl011::new(),
            pl031: Pl031::new(epoch_secs),
            pci: PciBus::new(),
            gicv2m: None,
            uefi: None,
            ecam,
            elapsed_secs: 0,
            next_pci_slot: 1,
            net_now_ms: 0,
        }));
        let metal_yield_hint = Arc::new(AtomicU32::new(0));

        let mut vcpus = Vec::with_capacity(n);
        for i in 0..n {
            let mut cpu = Cpu::new();
            cpu.vcpu_id = i as u32;
            cpu.sys.mpidr_el1 = 0x8000_0000 | (i as u64);
            cpu.local_tlb_epoch = 1;
            shared.vcpus[i].tlb_ack_epoch.store(1, Ordering::Release);
            let bus = SmpVcpuBus {
                vcpu_id: i,
                ram: ram.clone_shared(),
                shared: Arc::clone(&shared),
                devices: Arc::clone(&devices),
                metal_yield_hint: Arc::clone(&metal_yield_hint),
                cpu_if: GicCpuInterface::new(),
                dummy_gic: GicV2::new_v3(),
                last_seen_epoch: 1,
                last_clock_insns: 0,
                clock_safepoints: 0,
                wfe_streak: 0,
                last_wfe_insns: 0,
                tlb_resync_needed: false,
                tlb_ops_scratch: Vec::with_capacity(16),
                synced_undefs: 0,
                synced_sysregs: 0,
                ecam,
            };
            vcpus.push(Mutex::new(SmpVcpuSlot { cpu, bus }));
        }

        Ok(Self {
            num_vcpus: n,
            ram,
            shared,
            devices,
            metal_yield_hint,
            vcpus,
        })
    }

    pub fn set_stop_on_undef(&self, stop: bool) {
        for slot in &self.vcpus {
            let mut g = slot.lock().unwrap_or_else(|e| e.into_inner());
            g.cpu.stop_on_undef = stop;
        }
    }

    pub fn attach_blk(&self, backend: Box<dyn BlockBackend>) -> Result<u8, String> {
        self.attach_blk_with_block_size(backend, 512)
    }

    pub fn attach_blk_with_block_size(
        &self,
        backend: Box<dyn BlockBackend>,
        blk_size: u32,
    ) -> Result<u8, String> {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        while dev.pci.has_slot(dev.next_pci_slot) {
            dev.next_pci_slot = dev
                .next_pci_slot
                .checked_add(1)
                .filter(|&s| s <= 31)
                .ok_or_else(|| "no free PCI slots available".to_string())?;
        }
        let slot = dev.next_pci_slot;
        let idx = (slot - 1) as usize;
        let blk = VirtioBlk::new_with_block_size(backend, idx, blk_size)?;
        let vpci = VirtioPciDevice::new(Box::new(blk));
        dev.pci.add_virtio_device_with_shm(slot, vpci, None)?;
        dev.next_pci_slot = dev.next_pci_slot.saturating_add(1);
        Ok(slot)
    }

    pub fn attach_virtio_device(
        &self,
        slot: u8,
        device: Box<dyn VirtioDevice>,
    ) -> Result<u8, String> {
        self.attach_virtio_device_at_with_shm(slot, device, None)
    }

    pub fn attach_virtio_device_with_shm(
        &self,
        device: Box<dyn VirtioDevice>,
        shm: Option<ShmBarConfig>,
    ) -> Result<u8, String> {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        while dev.pci.has_slot(dev.next_pci_slot) {
            dev.next_pci_slot = dev
                .next_pci_slot
                .checked_add(1)
                .filter(|&s| s <= 31)
                .ok_or_else(|| "no free PCI slots available".to_string())?;
        }
        let slot = dev.next_pci_slot;
        let vpci = VirtioPciDevice::new(device);
        dev.pci.add_virtio_device_with_shm(slot, vpci, shm)?;
        dev.next_pci_slot = dev.next_pci_slot.saturating_add(1);
        Ok(slot)
    }

    pub fn attach_virtio_device_at_with_shm(
        &self,
        slot: u8,
        device: Box<dyn VirtioDevice>,
        shm: Option<ShmBarConfig>,
    ) -> Result<u8, String> {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        let vpci = VirtioPciDevice::new(device);
        dev.pci.add_virtio_device_with_shm(slot, vpci, shm)?;
        if slot >= dev.next_pci_slot {
            dev.next_pci_slot = slot.saturating_add(1);
        }
        Ok(slot)
    }

    /// Enable ARM64 `virt` GICv2m MSI-X (`0x0802_0000`) and modern VirtIO PCI subsystem IDs
    /// for standard UEFI/ACPI guests. Must be called before attaching VirtIO PCI devices.
    pub fn enable_uefi_msi(&self) {
        let backend = Arc::new(SmpMsiBackend {
            shared: Arc::clone(&self.shared),
        });
        let gicv2m = Arc::new(Gicv2mFrame::new_at_base(UEFI_GICV2M_BASE, backend));
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        dev.pci.enable_msix(Arc::clone(&gicv2m));
        dev.pci.enable_modern_subsys_id();
        dev.gicv2m = Some(gicv2m);
    }

    fn reset_vcpus_for_boot(&self, vcpu0_pc: u64, vcpu0_x0: u64) {
        for i in 0..self.num_vcpus {
            let mut slot = self.vcpus[i].lock().unwrap_or_else(|e| e.into_inner());
            if i == 0 {
                slot.cpu.reset_boot(vcpu0_pc, vcpu0_x0);
                self.shared.vcpus[0]
                    .state
                    .store(VCPU_STATE_RUNNING, Ordering::Release);
            } else {
                slot.cpu.reset_secondary(i as u32, 0, 0);
                self.shared.vcpus[i]
                    .state
                    .store(VCPU_STATE_OFF, Ordering::Release);
            }
            slot.cpu.local_tlb_epoch = 1;
            slot.bus.last_seen_epoch = 1;
            slot.bus.tlb_resync_needed = false;
            slot.bus.synced_undefs = 0;
            slot.bus.synced_sysregs = 0;
            self.shared.vcpus[i].tlb_ack_epoch.store(1, Ordering::Release);
            self.shared.vcpus[i].insn_count_shared.store(0, Ordering::Release);
            self.shared.vcpus[i].pc_shared.store(slot.cpu.pc, Ordering::Release);
        }
        self.shared.clear_diag_logs();
        self.shared.tlb_global_epoch.store(1, Ordering::Release);
        self.shared.clock.reset_to(0);
    }

    /// Initialize ARM64 UEFI (`pflash0` firmware, `pflash1` NVRAM, `fw_cfg` with ACPI 6.3 + `ramfb`)
    /// for multi-vCPU SMP execution starting from `PFLASH0_BASE` (`0x0000_0000`).
    pub fn load_uefi(
        &self,
        firmware: &[u8],
        vars: Option<&[u8]>,
        rng_seed: [u8; 32],
    ) -> Result<(), String> {
        self.load_uefi_with_processor_name(firmware, vars, rng_seed, None)
    }

    /// Initialize ARM64 UEFI for SMP execution with an optional SMBIOS Type 4 processor name.
    pub fn load_uefi_with_processor_name(
        &self,
        firmware: &[u8],
        vars: Option<&[u8]>,
        rng_seed: [u8; 32],
        processor_name: Option<&str>,
    ) -> Result<(), String> {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        let uefi = UefiPlatform::new_with_processor_name(
            firmware,
            vars,
            dev.ram.len() as u64,
            self.num_vcpus as u32,
            dev.ecam,
            processor_name,
        )?;
        let mpidrs: Vec<u64> = (0..self.num_vcpus)
            .map(|i| 0x8000_0000 | (i as u64))
            .collect();
        let dtb = build_uefi_fdt(&UefiFdtConfig {
            ram_base: dev.ram.base(),
            ram_size: dev.ram.len() as u64,
            cpu_mpidrs: &mpidrs,
            gic_version: GicVersion::V3,
            ecam: dev.ecam,
            rng_seed,
        })?;
        write_fdt_to_ram(&mut dev.ram, &dtb)?;
        if dev.gicv2m.as_ref().is_some_and(|g| g.base() == FW_CFG_BASE) {
            dev.gicv2m = None;
        }
        dev.pci.enable_modern_subsys_id();
        dev.uefi = Some(uefi);
        drop(dev);

        self.reset_vcpus_for_boot(PFLASH0_BASE, FDT_GPA);
        Ok(())
    }

    pub fn ramfb(&self) -> Option<RamfbConfig> {
        let dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        dev.uefi.as_ref().map(|u| u.ramfb())
    }

    pub fn copy_ramfb_rgba(&self) -> Option<(u32, u32, Vec<u8>)> {
        let dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        dev.uefi.as_ref().and_then(|u| u.copy_ramfb_rgba(&dev.ram))
    }

    pub fn load_images(
        &self,
        kernel: &[u8],
        initrd: &[u8],
        boot_args: &str,
        rng_seed: [u8; 32],
    ) -> Result<LoadedImages, String> {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        let loaded = load_kernel_and_initrd_bytes(&mut dev.ram, kernel, initrd)?;
        let mpidrs: Vec<u64> = (0..self.num_vcpus)
            .map(|i| 0x8000_0000 | (i as u64))
            .collect();
        let dtb = build_fdt(&FdtConfig {
            ram_base: dev.ram.base(),
            ram_size: dev.ram.len() as u64,
            cpu_mpidrs: &mpidrs,
            gic_version: GicVersion::V3,
            ecam: dev.ecam,
            boot_args,
            initrd_start: loaded.initrd_gpa,
            initrd_end: loaded.initrd_end,
            rng_seed,
        })?;
        write_fdt_to_ram(&mut dev.ram, &dtb)?;
        drop(dev);

        self.reset_vcpus_for_boot(loaded.kernel_gpa, FDT_GPA);
        Ok(loaded)
    }

    #[inline]
    fn try_lock_devices(&self) -> Option<std::sync::MutexGuard<'_, SharedDevices>> {
        match self.devices.try_lock() {
            Ok(g) => Some(g),
            Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }

    /// Execute one batch on `vcpu_id` (0 = primary, 1..N-1 = secondary).
    ///
    /// For secondary vCPUs in `OFF` or `WFI`, blocks cleanly on `wake_futex` up to `max_wait_ms`
    /// using `memory.atomic.wait32` (Wasm) or `Condvar` (native), waking in microseconds on
    /// `PSCI_CPU_ON`, `ICC_SGI0R_EL1`/`ICC_SGI1R_EL1`, routed SPIs, pause, or halt.
    pub fn step_vcpu(&self, vcpu_id: usize, max_steps: u64, max_wait_ms: u64) -> StepOutcome {
        self.step_vcpu_with_jit(vcpu_id, max_steps, max_wait_ms, &mut |_cpu, _bus, _slot, _off| {
            kido_arm64_core::JIT_EXIT_INTERP_ONE
        })
    }

    /// Execute one batch on `vcpu_id` with a per-worker Kirito JIT dispatch callback.
    pub fn step_vcpu_with_jit<F>(
        &self,
        vcpu_id: usize,
        max_steps: u64,
        max_wait_ms: u64,
        jit_invoke: &mut F,
    ) -> StepOutcome
    where
        F: FnMut(&mut Cpu, &mut SmpVcpuBus, u32, u32) -> u32,
    {
        if vcpu_id >= self.num_vcpus {
            return StepOutcome {
                executed: 0,
                reason: ExitReason::CpuOff,
            };
        }

        if self.shared.halt_requested.load(Ordering::Acquire) != 0 {
            let code = self.shared.halt_code.load(Ordering::Acquire);
            let reason = match code {
                2 => ExitReason::SystemOff,
                3 => ExitReason::SystemReset,
                _ => ExitReason::CpuOff,
            };
            return StepOutcome {
                executed: 0,
                reason,
            };
        }

        let cb = &self.shared.vcpus[vcpu_id];
        if self.shared.pause_requested.load(Ordering::Acquire) != 0 {
            if vcpu_id > 0 {
                let bit = 1u32 << vcpu_id;
                self.shared.paused_ack_mask.fetch_or(bit, Ordering::Release);
                if max_wait_ms > 0 {
                    let pause_wait_ns = max_wait_ms.min(25) * 1_000_000;
                    while self.shared.pause_requested.load(Ordering::Acquire) != 0
                        && self.shared.halt_requested.load(Ordering::Acquire) == 0
                    {
                        let futex_seq = cb.wake_futex.load(Ordering::SeqCst);
                        if self.shared.pause_requested.load(Ordering::Acquire) == 0
                            || self.shared.halt_requested.load(Ordering::Acquire) != 0
                        {
                            break;
                        }
                        cb.wait_timeout_ns(futex_seq, pause_wait_ns);
                    }
                }
                self.shared.paused_ack_mask.fetch_and(!bit, Ordering::Release);
            }
            return StepOutcome {
                executed: 0,
                reason: ExitReason::StepLimit,
            };
        }

        let max_wait_ns = max_wait_ms.saturating_mul(1_000_000);
        let futex_before = cb.wake_futex.load(Ordering::SeqCst);
        let st = cb.state.load(Ordering::Acquire);

        if st == VCPU_STATE_OFF {
            if vcpu_id > 0 && max_wait_ns > 0 {
                // Re-check pause/halt after reading futex_before to prevent lost wakeup.
                if self.shared.pause_requested.load(Ordering::Acquire) == 0
                    && self.shared.halt_requested.load(Ordering::Acquire) == 0
                    && cb.state.load(Ordering::Acquire) == VCPU_STATE_OFF
                {
                    cb.wait_timeout_ns(futex_before, max_wait_ns);
                }
            }
            return StepOutcome {
                executed: 0,
                reason: ExitReason::WfiIdle,
            };
        }

        if st == VCPU_STATE_HALTED {
            return StepOutcome {
                executed: 0,
                reason: ExitReason::CpuOff,
            };
        }

        if st == VCPU_STATE_BOOTING {
            let entry_pc = cb.boot_pc.load(Ordering::Acquire);
            let ctx_id = cb.boot_x0.load(Ordering::Acquire);
            let mut slot = self.vcpus[vcpu_id].lock().unwrap_or_else(|e| e.into_inner());
            slot.cpu.reset_secondary(vcpu_id as u32, entry_pc, ctx_id);
            slot.bus.cpu_if = GicCpuInterface::new();
            slot.bus.last_clock_insns = 0;
            slot.bus.clock_safepoints = 0;
            slot.bus.wfe_streak = 0;
            slot.bus.last_wfe_insns = 0;
            let cur_epoch = self.shared.tlb_global_epoch.load(Ordering::Acquire);
            slot.cpu.local_tlb_epoch = cur_epoch;
            slot.bus.last_seen_epoch = cur_epoch;
            slot.bus.tlb_resync_needed = false;
            slot.bus.synced_undefs = 0;
            slot.bus.synced_sysregs = 0;
            cb.tlb_ack_epoch.store(cur_epoch, Ordering::Release);
            cb.state.store(VCPU_STATE_RUNNING, Ordering::Release);
            drop(slot);
        } else if st == VCPU_STATE_WFI {
            let _ = self.shared.try_tick_idle_wall();
            let mut slot = self.vcpus[vcpu_id].lock().unwrap_or_else(|e| e.into_inner());
            let next_dl = self.shared.sync_vcpu_timer(vcpu_id, &slot.cpu.timer);
            if self.shared.gic.has_pending_any(vcpu_id, &slot.bus.cpu_if) {
                slot.cpu.wfi_waiting = false;
                cb.state.store(VCPU_STATE_RUNNING, Ordering::Release);
            } else {
                drop(slot);
                if self.shared.try_fast_forward_all_wfi() {
                    return StepOutcome {
                        executed: 0,
                        reason: ExitReason::WfiIdle,
                    };
                }
                if max_wait_ns > 0
                    && self.shared.pause_requested.load(Ordering::Acquire) == 0
                    && self.shared.halt_requested.load(Ordering::Acquire) == 0
                {
                    let min_hidden_ns = if self.shared.online_running_mask.load(Ordering::Acquire) == 0 {
                        self.shared.hidden_min_wait_ns.load(Ordering::Acquire)
                    } else {
                        0
                    };
                    let wait_ns = match next_dl {
                        Some(dl) => {
                            let now = self.shared.clock.now_ticks();
                            let rem = if dl <= now {
                                0
                            } else {
                                SmpClock::ticks_to_ns(dl - now)
                            };
                            rem.max(min_hidden_ns).min(max_wait_ns)
                        }
                        None => max_wait_ns,
                    };
                    if wait_ns > 0 {
                        cb.wait_timeout_ns(futex_before, wait_ns);
                    }
                }
                return StepOutcome {
                    executed: 0,
                    reason: ExitReason::WfiIdle,
                };
            }
        }

        // Poll network/metal devices on vCPU 0 without blocking on secondary vCPU disk I/O.
        if vcpu_id == 0 {
            self.shared
                .jit_compile_yield_hint
                .store(0, Ordering::Release);
            if let Some(mut dev) = self.try_lock_devices() {
                let now_ms = dev.net_now_ms;
                let SharedDevices { pci, ram, .. } = &mut *dev;
                pci.poll_devices(now_ms, ram);
                let pending_metal = pci.has_pending_metal_req();
                self.metal_yield_hint
                    .store(u32::from(pending_metal), Ordering::Release);
                dev.sync_device_irqs(&self.shared);
            }
        }

        let outcome = {
            let mut slot = self.vcpus[vcpu_id].lock().unwrap_or_else(|e| e.into_inner());
            let SmpVcpuSlot { cpu, bus } = &mut *slot;
            let out = cpu.step_batch_with_time_and_jit(bus, max_steps, None, jit_invoke);
            match out.reason {
                ExitReason::WfiIdle => {
                    cb.state.store(VCPU_STATE_WFI, Ordering::Release);
                    self.shared.wfi_idle_count.fetch_add(1, Ordering::Relaxed);
                    self.shared.clock.mark_idle_start();
                    let _ = self.shared.sync_vcpu_timer(vcpu_id, &cpu.timer);
                }
                ExitReason::CpuOff => {
                    cb.state.store(VCPU_STATE_OFF, Ordering::Release);
                }
                ExitReason::StepLimit => {
                    if cb.state.load(Ordering::Acquire) != VCPU_STATE_WFI {
                        cb.state.store(VCPU_STATE_RUNNING, Ordering::Release);
                    }
                }
                _ => {
                    cb.state.store(VCPU_STATE_HALTED, Ordering::Release);
                }
            }
            out
        };

        if vcpu_id == 0 {
            self.shared
                .jit_compile_yield_hint
                .store(0, Ordering::Release);
            if let Some(mut dev) = self.try_lock_devices() {
                let now_ms = dev.net_now_ms;
                let SharedDevices { pci, ram, .. } = &mut *dev;
                pci.poll_devices(now_ms, ram);
                let pending_metal = pci.has_pending_metal_req();
                self.metal_yield_hint
                    .store(u32::from(pending_metal), Ordering::Release);
                dev.sync_device_irqs(&self.shared);
            }
        }

        if outcome.reason == ExitReason::WfiIdle {
            let _ = self.shared.try_fast_forward_all_wfi();
        }

        outcome
    }

    /// Pause all secondary workers at a clean barrier (call before taking a `.kwsn` v2 snapshot).
    pub fn pause_all_secondaries(&self, expected_secondary_mask: u32, max_spins: u32) -> bool {
        self.shared.pause_requested.store(1, Ordering::Release);
        if expected_secondary_mask == 0 {
            return true;
        }
        let initial_ack = self.shared.paused_ack_mask.load(Ordering::Acquire);
        let missing = expected_secondary_mask & !initial_ack;
        if missing == 0 {
            return true;
        }
        self.shared.wake_mask(missing);
        for _ in 0..max_spins {
            let ack = self.shared.paused_ack_mask.load(Ordering::Acquire);
            if (ack & expected_secondary_mask) == expected_secondary_mask {
                return true;
            }
            #[cfg(not(target_family = "wasm"))]
            std::thread::sleep(std::time::Duration::from_millis(1));
            #[cfg(target_family = "wasm")]
            std::hint::spin_loop();
        }
        false
    }

    pub fn resume_all(&self) {
        self.shared.pause_requested.store(0, Ordering::Release);
        self.shared.wake_all();
    }

    /// Consume this `SmpMachine`, release all vCPU and device references to guest RAM,
    /// and return the backing `GuestRam` with unique ownership for in-place reuse.
    pub fn into_ram(self) -> GuestRam {
        let Self {
            ram,
            vcpus,
            devices,
            shared,
            metal_yield_hint,
            ..
        } = self;
        drop(vcpus);
        drop(devices);
        drop(shared);
        drop(metal_yield_hint);
        ram
    }

    /// Remaining nanoseconds until the next armed timer deadline relevant to vCPU 0's idle loop.
    #[inline]
    pub fn next_timer_deadline_ns(&self) -> Option<u64> {
        self.shared.next_wfi_deadline_ns()
    }

    /// Snapshot vCPU 0's `wake_futex` sequence and verify vCPU 0 has no pending interrupts,
    /// console TX, Metal RPCs, or JIT work so JS `Atomics.waitAsync` cannot miss a wakeup.
    pub fn vcpu0_idle_wait_seq(&self) -> Option<u32> {
        let cb = &self.shared.vcpus[0];
        let seq = cb.wake_futex.load(Ordering::SeqCst);
        let include_compile = self.shared.jit_compile_paused.load(Ordering::Acquire) == 0
            && !(self.shared.hidden_min_wait_ns.load(Ordering::Acquire) != 0
                && self.shared.online_running_mask.load(Ordering::Acquire) == 0);
        if self.shared.halt_requested.load(Ordering::Acquire) != 0
            || self.shared.pause_requested.load(Ordering::Acquire) != 0
            || self.metal_yield_hint.load(Ordering::Acquire) != 0
            || self.shared.has_pending_jit_work(include_compile)
        {
            return None;
        }
        let st = cb.state.load(Ordering::Acquire);
        if st != VCPU_STATE_WFI && st != VCPU_STATE_OFF {
            return None;
        }
        {
            let slot = self.vcpus[0].lock().unwrap_or_else(|e| e.into_inner());
            if self.shared.gic.has_pending_any(0, &slot.bus.cpu_if) {
                return None;
            }
        }
        if self.shared.console_tx_pending.load(Ordering::Acquire) != 0
            || self.metal_yield_hint.load(Ordering::Acquire) != 0
        {
            return None;
        }
        if let Some(dev) = self.try_lock_devices() {
            if dev.pl011.tx_pending_len() > 0 || dev.pci.has_pending_metal_req() {
                return None;
            }
        } else {
            return None;
        }
        Some(seq)
    }

    // ---- Device & Console Bridges ----

    pub fn take_console_output(&self) -> Vec<u8> {
        if self.shared.console_tx_pending.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let Some(mut dev) = self.try_lock_devices() else {
            return Vec::new();
        };
        let out = dev.pl011.take_tx();
        if dev.pl011.tx_pending_len() == 0 {
            self.shared.console_tx_pending.store(0, Ordering::Release);
        }
        out
    }

    /// Blocking console drain used at shutdown/teardown so final TX bytes are never dropped.
    pub fn take_console_output_blocking(&self) -> Vec<u8> {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        let out = dev.pl011.take_tx();
        self.shared.console_tx_pending.store(0, Ordering::Release);
        out
    }

    pub fn push_console_input(&self, bytes: &[u8]) {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        dev.pl011.push_rx(bytes);
        dev.sync_device_irqs(&self.shared);
        drop(dev);
        self.shared.wake_vcpu(0);
    }

    pub fn poll_network(&self, now_ms: u64) {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        dev.net_now_ms = dev.net_now_ms.max(now_ms);
        let eff_ms = dev.net_now_ms;
        let SharedDevices { pci, ram, .. } = &mut *dev;
        pci.poll_devices(eff_ms, ram);
        dev.sync_device_irqs(&self.shared);
    }

    pub fn drain_wisp_tx_frame(&self) -> Option<Vec<u8>> {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        dev.pci.drain_wisp_tx_frame()
    }

    pub fn push_wisp_rx_frame(&self, frame: &[u8]) {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        dev.pci.push_wisp_rx_frame(frame);
        let eff_ms = dev.net_now_ms;
        let SharedDevices { pci, ram, .. } = &mut *dev;
        pci.poll_devices(eff_ms, ram);
        dev.sync_device_irqs(&self.shared);
    }

    pub fn set_wisp_connected(&self, connected: bool) {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        dev.pci.set_wisp_connected(connected);
        let eff_ms = dev.net_now_ms;
        let SharedDevices { pci, ram, .. } = &mut *dev;
        pci.poll_devices(eff_ms, ram);
        dev.sync_device_irqs(&self.shared);
    }

    pub fn wisp_stream_rx_room(&self, stream_id: u32) -> Option<usize> {
        let dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        dev.pci.wisp_stream_rx_room(stream_id)
    }

    pub fn has_pending_metal_req(&self) -> bool {
        if self.metal_yield_hint.load(Ordering::Acquire) != 0 {
            return true;
        }
        if let Some(dev) = self.try_lock_devices() {
            let pending = dev.pci.has_pending_metal_req();
            if pending {
                self.metal_yield_hint.store(1, Ordering::Release);
            }
            return pending;
        }
        false
    }

    pub fn take_metal_req(&self) -> Option<Vec<u8>> {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        let req = dev.pci.take_metal_req();
        self.metal_yield_hint.store(
            u32::from(dev.pci.has_pending_metal_req()),
            Ordering::Release,
        );
        req
    }

    pub fn metal_reset_gen(&self) -> u64 {
        let dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        dev.pci.metal_reset_gen()
    }

    pub fn set_metal_host_checkpoint(&self, blob: Vec<u8>) {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        dev.pci.set_metal_host_checkpoint(blob);
    }

    pub fn metal_push_input_events(&self, raw_events: &[u8]) -> u32 {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        dev.pci.metal_push_input_events(raw_events)
    }

    pub fn push_virtio_input_events(
        &self,
        profile: u8,
        events: &[crate::virtio::VirtioInputEvent],
    ) -> bool {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        let SharedDevices { pci, ram, .. } = &mut *dev;
        let delivered = pci.push_virtio_input_events(profile, events, ram);
        if delivered {
            dev.sync_device_irqs(&self.shared);
        }
        delivered
    }

    pub fn metal_set_input_caps(&self, tier: u32, source_max_hz: u32, cap_flags: u32) {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        dev.pci.metal_set_input_caps(tier, source_max_hz, cap_flags);
    }

    pub fn metal_clear_input_queue(&self) {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        dev.pci.metal_clear_input_queue();
    }

    pub fn flush_metal_completions(&self) {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        let SharedDevices { pci, ram, .. } = &mut *dev;
        pci.flush_pending_metal_completions(ram);
        self.metal_yield_hint.store(
            u32::from(pci.has_pending_metal_req()),
            Ordering::Release,
        );
        dev.sync_device_irqs(&self.shared);
    }

    pub fn complete_metal_req(
        &self,
        req_id: u64,
        status: i32,
        arg0: u64,
        arg1: u64,
        extra: &[u8],
    ) -> Result<(), String> {
        let mut dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        let SharedDevices { pci, ram, .. } = &mut *dev;
        pci.complete_metal_req(req_id, status, arg0, arg1, extra, ram)?;
        self.metal_yield_hint.store(
            u32::from(pci.has_pending_metal_req()),
            Ordering::Release,
        );
        dev.sync_device_irqs(&self.shared);
        Ok(())
    }

    pub fn check_metal_snapshot_idle(&self) -> Result<(), String> {
        let dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        dev.pci.check_metal_snapshot_idle()
    }

    /// Capture complete `.kwsn` v2 SMP machine state (caller MUST pause all vCPUs first!).
    pub fn snapshot_state(&self) -> Result<SmpMachineStateSnapshot, String> {
        if self
            .devices
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .uefi
            .is_some()
        {
            return Err("UEFI machine snapshots are not supported yet".to_string());
        }
        let mut vcpus = Vec::with_capacity(self.num_vcpus);
        let mut gic_redists = Vec::with_capacity(self.num_vcpus);
        for i in 0..self.num_vcpus {
            let slot = self.vcpus[i].lock().unwrap_or_else(|e| e.into_inner());
            let cb = &self.shared.vcpus[i];
            let raw_state = cb.state.load(Ordering::Acquire);
            let online_state = if raw_state > VCPU_STATE_HALTED {
                VCPU_STATE_BOOTING as u8
            } else {
                raw_state as u8
            };
            vcpus.push(VcpuSnapshot {
                vcpu_id: i as u32,
                online_state,
                boot_pc: cb.boot_pc.load(Ordering::Acquire),
                boot_x0: cb.boot_x0.load(Ordering::Acquire),
                cpu: slot.cpu.snapshot(),
            });
            gic_redists.push(self.shared.gic.redist[i].snapshot(&slot.bus.cpu_if));
        }

        let dev = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        Ok(SmpMachineStateSnapshot {
            num_vcpus: self.num_vcpus as u32,
            shared_clock_ticks: self.shared.clock.now_ticks(),
            tlb_global_epoch: self.shared.tlb_global_epoch.load(Ordering::Acquire),
            vcpus,
            gic_dist: self.shared.gic.snapshot_dist(),
            gic_redists,
            pl011: dev.pl011.snapshot(),
            pl031: dev.pl031.snapshot(),
            pci: dev.pci.snapshot()?,
            ecam: dev.ecam,
            elapsed_secs: self.shared.clock.now_ticks() / TIMER_FREQ_HZ,
            next_pci_slot: dev.next_pci_slot,
        })
    }

    pub fn from_snapshot_with_devices<FN, FM>(
        ram: GuestRam,
        state: SmpMachineStateSnapshot,
        block_backends: Vec<Box<dyn BlockBackend>>,
        net_factory: FN,
        metal_factory: FM,
    ) -> Result<Self, String>
    where
        FN: FnMut(&VirtioNetSnapshot) -> Result<Box<dyn VirtioDevice>, String>,
        FM: FnMut(&VirtioMetalSnapshot) -> Result<(Box<dyn VirtioDevice>, ShmBarConfig), String>,
    {
        let n = state.num_vcpus as usize;
        if n == 0 || n > MAX_VCPUS {
            return Err(format!("invalid snapshot num_vcpus {n} (expected 1..={MAX_VCPUS})"));
        }
        if state.vcpus.len() != n || state.gic_redists.len() != n {
            return Err(format!(
                "snapshot vCPU/redistributor count mismatch: num_vcpus={n}, vcpus={}, redists={}",
                state.vcpus.len(),
                state.gic_redists.len()
            ));
        }
        if state.next_pci_slot == 0 || state.next_pci_slot > 32 {
            return Err(format!(
                "invalid next_pci_slot {} in snapshot",
                state.next_pci_slot
            ));
        }
        if state
            .pci
            .slots
            .iter()
            .any(|s| s.dev_num >= state.next_pci_slot)
        {
            return Err("snapshot PCI slot number >= next_pci_slot".to_string());
        }
        if state.ecam != ecam_layout_for_pa_bits(40) && state.ecam != ecam_layout_for_pa_bits(36) {
            return Err("unsupported ECAM layout in snapshot".to_string());
        }

        let shared = Arc::new(SmpShared::new(n));
        shared.clock.reset_to(state.shared_clock_ticks);
        let tlb_epoch = state.tlb_global_epoch.max(1);
        shared.tlb_global_epoch.store(tlb_epoch, Ordering::Release);
        shared.gic.restore_dist(&state.gic_dist);

        let mut pl011 = Pl011::new();
        pl011.restore(state.pl011);
        if pl011.tx_pending_len() > 0 {
            shared.console_tx_pending.store(1, Ordering::Release);
        }

        let mut pl031 = Pl031::new(state.pl031.base_epoch_secs);
        pl031.restore(state.pl031);

        let gicv2m = None;

        let pci = PciBus::from_snapshot_with_devices_and_msi(
            &state.pci,
            block_backends,
            net_factory,
            metal_factory,
            &ram,
            gicv2m.clone(),
        )?;

        let devices = Arc::new(Mutex::new(SharedDevices {
            ram: ram.clone_shared(),
            pl011,
            pl031,
            pci,
            gicv2m,
            uefi: None,
            ecam: state.ecam,
            elapsed_secs: state.elapsed_secs,
            next_pci_slot: state.next_pci_slot,
            net_now_ms: 0,
        }));
        let metal_yield_hint = Arc::new(AtomicU32::new(0));

        let mut vcpus = Vec::with_capacity(n);
        for (i, (vsnap, rsnap)) in state
            .vcpus
            .into_iter()
            .zip(state.gic_redists.iter())
            .enumerate()
        {
            let el = (vsnap.cpu.pstate >> 2) & 0x3;
            if el > 1 {
                return Err(format!(
                    "unsupported CPU{i} exception level EL{el} in snapshot"
                ));
            }
            let mut cpu = Cpu::new();
            cpu.restore(vsnap.cpu);
            cpu.vcpu_id = i as u32;
            cpu.local_tlb_epoch = tlb_epoch;

            let mut cpu_if = GicCpuInterface::new();
            shared.gic.redist[i].restore(rsnap, &mut cpu_if);
            let _ = shared.sync_vcpu_timer(i, &cpu.timer);

            let cb = &shared.vcpus[i];
            let online = match vsnap.online_state as u32 {
                VCPU_STATE_OFF => VCPU_STATE_OFF,
                VCPU_STATE_BOOTING => VCPU_STATE_BOOTING,
                VCPU_STATE_RUNNING => VCPU_STATE_RUNNING,
                VCPU_STATE_WFI => VCPU_STATE_WFI,
                VCPU_STATE_HALTED => VCPU_STATE_HALTED,
                other => {
                    return Err(format!(
                        "invalid online_state {other} for vCPU {i} in snapshot"
                    ));
                }
            };
            cb.boot_pc.store(vsnap.boot_pc, Ordering::Release);
            cb.boot_x0.store(vsnap.boot_x0, Ordering::Release);
            cb.state.store(online, Ordering::Release);
            cb.tlb_ack_epoch.store(tlb_epoch, Ordering::Release);
            cb.insn_count_shared
                .store(cpu.insn_count, Ordering::Release);
            cb.pc_shared.store(cpu.pc, Ordering::Release);

            let bus = SmpVcpuBus {
                vcpu_id: i,
                ram: ram.clone_shared(),
                shared: Arc::clone(&shared),
                devices: Arc::clone(&devices),
                metal_yield_hint: Arc::clone(&metal_yield_hint),
                cpu_if,
                dummy_gic: GicV2::new_v3(),
                last_seen_epoch: tlb_epoch,
                last_clock_insns: cpu.insn_count,
                clock_safepoints: 0,
                wfe_streak: 0,
                last_wfe_insns: cpu.insn_count,
                tlb_resync_needed: false,
                tlb_ops_scratch: Vec::with_capacity(16),
                synced_undefs: 0,
                synced_sysregs: 0,
                ecam: state.ecam,
            };
            vcpus.push(Mutex::new(SmpVcpuSlot { cpu, bus }));
        }

        {
            let dev = devices.lock().unwrap_or_else(|e| e.into_inner());
            dev.sync_device_irqs(&shared);
        }

        Ok(Self {
            num_vcpus: n,
            ram,
            shared,
            devices,
            metal_yield_hint,
            vcpus,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn take_console_output_lockless_fast_path_drains_pl011_tx_without_loss() {
        let smp = SmpMachine::new(2, 256 * 1024, 0).expect("smp machine");
        assert!(smp.take_console_output().is_empty());
        assert_eq!(smp.shared.console_tx_pending.load(Ordering::Acquire), 0);

        {
            let mut v0 = smp.vcpus[0].lock().unwrap();
            v0.bus.mmio_write(PL011_BASE, 4, b'O' as u64);
            v0.bus.mmio_write(PL011_BASE, 4, b'K' as u64);
        }
        assert_eq!(smp.shared.console_tx_pending.load(Ordering::Acquire), 1);

        // Contended devices mutex returns empty without clearing the pending flag.
        {
            let _held = smp.devices.lock().unwrap();
            assert!(smp.take_console_output().is_empty());
            assert_eq!(smp.shared.console_tx_pending.load(Ordering::Acquire), 1);
        }

        // Once uncontended, all pending bytes are drained and the pending flag clears.
        assert_eq!(smp.take_console_output(), b"OK");
        assert_eq!(smp.shared.console_tx_pending.load(Ordering::Acquire), 0);
        assert!(smp.take_console_output().is_empty());
    }

    #[test]
    fn concurrent_tlbi_broadcasts_never_skip_peer_invalidation_or_lead_ack() {
        use kido_arm64_core::jit_abi::{encode_fast_tlb_host_ptr, FastTlbEntry};
        use kido_arm64_core::mmu::{TlbAux, TLB_MASK};
        use kido_arm64_core::TlbShootdownOp;

        let smp = SmpMachine::new(2, 256 * 1024, 0).expect("smp machine");
        let ram_base = smp.ram.base();
        let va_a = 0x0000_0000_1000_1000u64;
        let va_b = 0x0000_0000_2000_2000u64;
        let idx_a = ((va_a >> 12) as usize) & TLB_MASK;
        let idx_b = ((va_b >> 12) as usize) & TLB_MASK;
        assert_ne!(idx_a, idx_b);

        // Seed both vCPUs with cached Fast-TLB mappings for va_a and va_b.
        for vid in 0..2 {
            let mut slot = smp.vcpus[vid].lock().unwrap();
            let raw = slot.bus.ram_raw_ptr();
            slot.cpu.tlb_page_shift = 12;
            slot.cpu.tlb_page_mask = 0xFFF;
            slot.cpu.tlb_gen = 4;
            slot.cpu.tlb_gen_shifted = 4 << 8;
            for &(va, idx, off) in &[(va_a, idx_a, 0x1000usize), (va_b, idx_b, 0x2000usize)] {
                slot.cpu.fast_tlb[idx] = FastTlbEntry {
                    va_page: va >> 12,
                    host_ram_ptr: encode_fast_tlb_host_ptr(raw, off),
                    meta: (4 << 8) | 0x3F,
                };
                slot.cpu.tlb_aux[idx] = TlbAux {
                    va_page: va,
                    pa_page: ram_base + off as u64,
                    ram_off: off,
                    gen: 4,
                    asid: 0,
                    perms: 0x3F,
                    global: true,
                    block_shift: 0,
                };
            }
            let _ = smp.shared.enter_running(vid);
        }

        // Interleave: vCPU 1 broadcasts va_b (epoch 2), then vCPU 0 broadcasts va_a (epoch 3)
        // WITHOUT having drained epoch 2 first. vCPU 0 MUST atomically drain and apply va_b too!
        {
            let mut s1 = smp.vcpus[1].lock().unwrap();
            let SmpVcpuSlot { cpu, bus } = &mut *s1;
            bus.smp_tlbi_broadcast_op(cpu, TlbShootdownOp::Va { va: va_b, asid: None });
            assert_eq!(cpu.local_tlb_epoch, 2);
            assert_eq!(smp.shared.vcpus[1].tlb_ack_epoch.load(Ordering::Acquire), 2);
            assert_eq!(cpu.fast_tlb[idx_b].va_page, u64::MAX);
            assert_eq!(cpu.fast_tlb[idx_a].va_page, va_a >> 12);
        }
        {
            let mut s0 = smp.vcpus[0].lock().unwrap();
            let SmpVcpuSlot { cpu, bus } = &mut *s0;
            bus.smp_tlbi_broadcast_op(cpu, TlbShootdownOp::Va { va: va_a, asid: None });
            assert_eq!(cpu.local_tlb_epoch, 3);
            assert_eq!(smp.shared.vcpus[0].tlb_ack_epoch.load(Ordering::Acquire), 3);
            assert_eq!(
                cpu.fast_tlb[idx_a].va_page,
                u64::MAX,
                "vCPU 0 must invalidate its own target VA"
            );
            assert_eq!(
                cpu.fast_tlb[idx_b].va_page,
                u64::MAX,
                "vCPU 0 must not skip concurrent peer TLBI va_b while broadcasting va_a"
            );
        }

        // vCPU 1 finishes DSB ISH: services epoch 3 (va_a) during wait_tlb_shootdown!
        {
            let mut s1 = smp.vcpus[1].lock().unwrap();
            let SmpVcpuSlot { cpu, bus } = &mut *s1;
            bus.smp_dsb_ish(cpu);
            assert_eq!(cpu.local_tlb_epoch, 3);
            assert_eq!(smp.shared.vcpus[1].tlb_ack_epoch.load(Ordering::Acquire), 3);
            assert_eq!(cpu.fast_tlb[idx_a].va_page, u64::MAX);
        }
        // vCPU 0 finishes DSB ISH cleanly without stalling.
        {
            let mut s0 = smp.vcpus[0].lock().unwrap();
            let SmpVcpuSlot { cpu, bus } = &mut *s0;
            bus.smp_dsb_ish(cpu);
        }
        smp.shared.leave_running(0);
        smp.shared.leave_running(1);
    }

    #[test]
    fn wait_tlb_shootdown_with_none_callback_never_advances_ack_epoch() {
        use kido_arm64_core::TlbShootdownOp;

        let smp = SmpMachine::new(2, 256 * 1024, 0).expect("smp machine");
        let ep = smp
            .shared
            .broadcast_tlb_op(TlbShootdownOp::ProtectPa(smp.ram.base() + 0x1000));
        assert_eq!(ep, 2);
        // No vCPU is in online_running_mask; wait_tlb_shootdown returns immediately and MUST NOT
        // falsely bump vCPU 0's tlb_ack_epoch past 1.
        smp.shared.wait_tlb_shootdown(0, ep, || None);
        assert_eq!(smp.shared.vcpus[0].tlb_ack_epoch.load(Ordering::Acquire), 1);
    }

    #[test]
    fn multithreaded_concurrent_tlbi_shootdowns_stay_coherent_and_deadlock_free() {
        use kido_arm64_core::jit_abi::{encode_fast_tlb_host_ptr, FastTlbEntry};
        use kido_arm64_core::mmu::{TlbAux, TLB_MASK};
        use kido_arm64_core::TlbShootdownOp;
        use std::sync::Barrier;

        let smp = Arc::new(SmpMachine::new(2, 256 * 1024, 0).expect("smp machine"));
        let ram_base = smp.ram.base();
        let barrier = Arc::new(Barrier::new(2));

        let mut handles = Vec::new();
        for vid in 0..2usize {
            let smp_c = Arc::clone(&smp);
            let bar = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || -> Result<(), String> {
                let my_va = 0x0000_0000_4000_0000u64 + ((vid as u64 + 1) << 12);
                let peer_va = 0x0000_0000_4000_0000u64 + (((1 - vid) as u64 + 1) << 12);
                let my_idx = ((my_va >> 12) as usize) & TLB_MASK;
                let peer_idx = ((peer_va >> 12) as usize) & TLB_MASK;

                let mut slot = smp_c.vcpus[vid].lock().unwrap();
                let SmpVcpuSlot { cpu, bus } = &mut *slot;
                cpu.tlb_page_shift = 12;
                cpu.tlb_page_mask = 0xFFF;
                bus.smp_enter_batch(cpu);
                let raw = bus.ram_raw_ptr();
                let mut first_err: Option<String> = None;

                for round in 0..200u64 {
                    let gen = cpu.tlb_gen;
                    for &(va, idx, off) in &[
                        (my_va, my_idx, 0x1000usize),
                        (peer_va, peer_idx, 0x2000usize),
                    ] {
                        cpu.fast_tlb[idx] = FastTlbEntry {
                            va_page: va >> 12,
                            host_ram_ptr: encode_fast_tlb_host_ptr(raw, off),
                            meta: (gen << 8) | 0x3F,
                        };
                        cpu.tlb_aux[idx] = TlbAux {
                            va_page: va,
                            pa_page: ram_base + off as u64,
                            ram_off: off,
                            gen,
                            asid: 0,
                            perms: 0x3F,
                            global: true,
                            block_shift: 0,
                        };
                    }
                    // Synchronize before both threads fire TLBI VAE1IS + DSB ISH concurrently.
                    bar.wait();
                    bus.smp_tlbi_broadcast_op(
                        cpu,
                        TlbShootdownOp::Va {
                            va: my_va,
                            asid: None,
                        },
                    );
                    bus.smp_dsb_ish(cpu);
                    // Wait until peer has also finished its DSB ISH, then drain if needed.
                    bar.wait();
                    bus.smp_safepoint(cpu);
                    if first_err.is_none() && cpu.fast_tlb[my_idx].va_page != u64::MAX {
                        first_err = Some(format!(
                            "round {round} vcpu {vid}: own VA not invalidated"
                        ));
                    }
                    if first_err.is_none() && cpu.fast_tlb[peer_idx].va_page != u64::MAX {
                        first_err = Some(format!(
                            "round {round} vcpu {vid}: peer VA skipped during concurrent TLBI"
                        ));
                    }
                }
                bus.smp_leave_batch(cpu);
                match first_err {
                    Some(msg) => Err(msg),
                    None => Ok(()),
                }
            }));
        }
        let results: Vec<_> = handles
            .into_iter()
            .map(|h| h.join().expect("vcpu thread panicked"))
            .collect();
        for res in results {
            res.expect("concurrent TLBI shootdown invariant violated");
        }
    }

    #[test]
    fn smp_pending_tlbi_suppresses_fast_tlb_and_fetch_cache_fill_until_safepoint() {
        use kido_arm64_core::mmu::{self, AccessType, TLB_MASK};
        use kido_arm64_core::TlbShootdownOp;

        let mut smp = SmpMachine::new(2, 256 * 1024, 0).expect("smp machine");
        let ram_base = smp.ram.base();
        let l1_pa = ram_base + 0x1000;
        let l2_pa = ram_base + 0x2000;
        let l3_pa = ram_base + 0x3000;
        let code_pa = ram_base + 0x4000;
        let va: u64 = 0x0000_0000_0000_1000;
        let idx = ((va >> 12) as usize) & TLB_MASK;

        // Build a valid 3-level 4 KiB Stage-1 page table (T0SZ=25 => 39-bit VA, starts at L1).
        let table_desc = |next_pa: u64| next_pa | 0x3;
        let leaf_desc = |pa: u64| pa | 0x3 | (1 << 10) | (3 << 8); // AF=1, ISH, EL1 RWX
        smp.ram
            .write_slice(l1_pa, &table_desc(l2_pa).to_le_bytes())
            .unwrap();
        smp.ram
            .write_slice(l2_pa, &table_desc(l3_pa).to_le_bytes())
            .unwrap();
        smp.ram
            .write_slice(l3_pa + 8, &leaf_desc(code_pa).to_le_bytes())
            .unwrap();
        let nop_insn: u32 = 0xD503_201F;
        smp.ram
            .write_slice(code_pa, &nop_insn.to_le_bytes())
            .unwrap();

        let mut slot = smp.vcpus[0].lock().unwrap();
        let SmpVcpuSlot { cpu, bus } = &mut *slot;
        cpu.sys.ttbr0_el1 = l1_pa;
        cpu.sys.tcr_el1 = 25; // T0SZ=25, TG0=4KiB
        cpu.sys.sctlr_el1 = 1; // M=1 (MMU on)
        cpu.update_tlb_granule();
        cpu.flush_tlb_all();
        bus.smp_enter_batch(cpu);

        // Peer broadcasts a shootdown while vCPU 0 has not yet hit a safepoint.
        let ep = smp
            .shared
            .broadcast_tlb_op(TlbShootdownOp::Va { va, asid: None });
        assert_ne!(ep, cpu.local_tlb_epoch);

        // 1. refill_fast_tlb_nofault must bail cleanly (return 0) without filling fast_tlb.
        assert_eq!(mmu::refill_fast_tlb_nofault(cpu, bus, va, false), 0);
        assert_eq!(cpu.fast_tlb[idx].va_page, u64::MAX);

        // 2. translate and fetch_insn_slow must succeed WITHOUT caching into fast_tlb or fetch cache.
        let (pa, ram_off) = mmu::translate(cpu, bus, va, 1, AccessType::Read).expect("translate");
        assert_eq!(pa, code_pa);
        assert_eq!(ram_off, (code_pa - ram_base) as usize);
        assert_eq!(
            cpu.fast_tlb[idx].va_page,
            u64::MAX,
            "translate_slow must not populate fast_tlb while shootdown is pending"
        );
        assert_eq!(mmu::fetch_insn_slow(cpu, bus, va), Some(nop_insn));
        assert_eq!(
            cpu.fetch_va_page,
            u64::MAX,
            "fetch_insn_slow must not populate fetch cache while shootdown is pending"
        );

        // 3. After smp_safepoint drains the shootdown, refill and fetch populate caches normally.
        bus.smp_safepoint(cpu);
        assert_eq!(cpu.local_tlb_epoch, ep);
        assert_ne!(mmu::refill_fast_tlb_nofault(cpu, bus, va, false), 0);
        assert_eq!(cpu.fast_tlb[idx].va_page, va >> 12);
        assert_eq!(mmu::fetch_insn_slow(cpu, bus, va), Some(nop_insn));
        assert_eq!(cpu.fetch_va_page, va);
        bus.smp_leave_batch(cpu);
    }
}
