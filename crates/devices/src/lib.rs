pub mod boot;
pub mod memory;
pub mod pci;
pub mod pci_msi;
pub mod pl011;
pub mod pl031;
pub mod smp;
pub mod uefi;
pub mod virtio;

pub use smp::{SmpMachine, SmpMachineStateSnapshot, SmpVcpuBus, VcpuSnapshot};

#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use kido_arm64_core::{
    Cpu, CpuSnapshot, GicSnapshot, GicV2, GicVersion, StepOutcome, SystemBus, GICC_BASE, GICC_SIZE,
    GICD_BASE, GICD_SIZE, GICR_BASE, GICR_SIZE, TIMER_FREQ_HZ,
};

use crate::boot::{
    build_fdt, ecam_layout_for_pa_bits, load_kernel_and_initrd_bytes, write_fdt_to_ram, EcamLayout,
    FdtConfig, LoadedImages, FDT_GPA, PCIE_MMIO32_BASE, PCIE_MMIO32_SIZE, PCIE_MMIO64_BASE,
    PCIE_MMIO64_SIZE, PL011_BASE, PL011_SIZE, PL011_SPI, PL031_BASE, PL031_SIZE,
};
use crate::memory::{GuestRam, RAM_BASE};
use crate::pci::{PciBus, PciBusSnapshot, ShmBarConfig};
use crate::pci_msi::{
    Gicv2mFrame, MsiBackend, GICV2M_SIZE, GICV2M_SPI_BASE_INTID, UEFI_GICV2M_BASE,
};
use crate::pl011::{Pl011, Pl011Snapshot};
use crate::pl031::{Pl031, Pl031Snapshot};
use crate::uefi::{
    build_uefi_fdt, RamfbConfig, UefiFdtConfig, UefiPlatform, FW_CFG_BASE, FW_CFG_SIZE,
    PFLASH0_BASE, PFLASH1_BASE, PFLASH_SIZE,
};
use crate::virtio::blk::{BlockBackend, VirtioBlk};
use crate::virtio::pci::VirtioPciDevice;
use crate::virtio::{VirtioDevice, VirtioMetalSnapshot, VirtioNetSnapshot};

struct BitmaskMsiBackend {
    pending: Arc<AtomicU64>,
}

impl MsiBackend for BitmaskMsiBackend {
    fn inject_msi_spi(&self, spi: u32) {
        let base_spi = GICV2M_SPI_BASE_INTID - 32;
        if let Some(bit) = spi.checked_sub(base_spi) {
            if bit < 64 {
                self.pending.fetch_or(1u64 << bit, Ordering::Release);
            }
        }
    }
}

/// Complete serializable machine state (excluding Guest RAM, which is stored sparsely).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineStateSnapshot {
    pub cpu: CpuSnapshot,
    pub gic: GicSnapshot,
    pub pl011: Pl011Snapshot,
    pub pl031: Pl031Snapshot,
    pub pci: PciBusSnapshot,
    pub ecam: EcamLayout,
    pub elapsed_secs: u64,
    pub next_pci_slot: u8,
}

pub struct MachineBus {
    pub ram: GuestRam,
    pub gic: GicV2,
    pub pl011: Pl011,
    pub pl031: Pl031,
    pub pci: PciBus,
    pub gicv2m: Option<Arc<Gicv2mFrame>>,
    pub msi_pending_spis: Arc<AtomicU64>,
    pub uefi: Option<UefiPlatform>,
    pub ecam: EcamLayout,
    /// Elapsed virtual seconds updated from timer counter before each batch.
    pub elapsed_secs: u64,
    /// Set when an async host-delegated device (VirtIO-Metal) needs the host event loop.
    pub yield_requested: bool,
    /// Set when host pushes console RX; transitions to `console_rx_drained` once guest reads UARTDR.
    pub console_rx_pending_echo: bool,
    /// Set once guest drains a pending RX byte from PL011 UARTDR.
    pub console_rx_drained: bool,
    /// Set on the first PL011 TX write following an RX drain so keystroke echo yields in <1 ms.
    pub console_tx_yield: bool,
}

impl MachineBus {
    pub fn new(ram_size: usize, epoch_secs: i64) -> Result<Self, String> {
        Self::new_with_gic(ram_size, epoch_secs, GicVersion::V3)
    }

    pub fn new_with_gic(
        ram_size: usize,
        epoch_secs: i64,
        gic_version: GicVersion,
    ) -> Result<Self, String> {
        let ram = GuestRam::allocate(RAM_BASE, ram_size).map_err(|e| e.to_string())?;
        Ok(Self {
            ram,
            gic: GicV2::new_with_version(gic_version),
            pl011: Pl011::new(),
            pl031: Pl031::new(epoch_secs),
            pci: PciBus::new(),
            gicv2m: None,
            msi_pending_spis: Arc::new(AtomicU64::new(0)),
            uefi: None,
            ecam: ecam_layout_for_pa_bits(40),
            elapsed_secs: 0,
            yield_requested: false,
            console_rx_pending_echo: false,
            console_rx_drained: false,
            console_tx_yield: false,
        })
    }

    #[inline]
    pub fn sync_device_irqs(&mut self) {
        self.gic.set_spi_level(PL011_SPI, self.pl011.irq_asserted());
        let pci_levels = self.pci.intx_spi_levels();
        for (i, &asserted) in pci_levels.iter().enumerate() {
            self.gic.set_spi_level(3 + i as u32, asserted);
        }
        let mut pending_msi = self.msi_pending_spis.swap(0, Ordering::AcqRel);
        let base_spi = GICV2M_SPI_BASE_INTID - 32;
        while pending_msi != 0 {
            let tz = pending_msi.trailing_zeros();
            pending_msi &= pending_msi - 1;
            self.gic.pulse_spi(base_spi + tz);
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

impl SystemBus for MachineBus {
    #[inline(always)]
    fn ram_base(&self) -> u64 {
        self.ram.base()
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
    fn drain_dma_dirty_4k(&self, out: &mut Vec<usize>) -> bool {
        self.ram.drain_dma_dirty_4k(out);
        true
    }

    fn mmio_read(&mut self, addr: u64, size: usize) -> u64 {
        if !matches!(size, 1 | 2 | 4 | 8) {
            return 0;
        }
        if let Some(ref mut uefi) = self.uefi {
            if let Some(off) = Self::in_range(addr, size, PFLASH0_BASE, PFLASH_SIZE) {
                return uefi.pflash0.read(off, size);
            }
            if let Some(off) = Self::in_range(addr, size, PFLASH1_BASE, PFLASH_SIZE) {
                return uefi.pflash1.read(off, size);
            }
            if let Some(off) = Self::in_range(addr, size, FW_CFG_BASE, FW_CFG_SIZE) {
                return uefi.fw_cfg.mmio_read(off, size);
            }
        }
        if let Some(off) = Self::in_range(addr, size, GICD_BASE, GICD_SIZE) {
            self.gic.read_dist(off, size)
        } else if self.gic.is_v3() && Self::in_range(addr, size, GICR_BASE, GICR_SIZE).is_some() {
            self.gic.read_redist(addr - GICR_BASE, size)
        } else if !self.gic.is_v3() && Self::in_range(addr, size, GICC_BASE, GICC_SIZE).is_some() {
            self.gic.read_cpu(addr - GICC_BASE)
        } else if let Some(off) = Self::in_range(addr, size, PL011_BASE, PL011_SIZE) {
            let had_rx = off == 0 && self.pl011.rx_fifo_len() > 0;
            let val = self.pl011.read(off, size);
            if had_rx && self.console_rx_pending_echo {
                self.console_rx_drained = true;
            }
            self.gic.set_spi_level(PL011_SPI, self.pl011.irq_asserted());
            val
        } else if let Some(off) = Self::in_range(addr, size, PL031_BASE, PL031_SIZE) {
            self.pl031.read(off, self.elapsed_secs)
        } else if let Some((gicv2m, off)) = self
            .gicv2m
            .as_ref()
            .and_then(|g| Self::in_range(addr, size, g.base(), GICV2M_SIZE).map(|o| (g, o)))
        {
            let mut buf = [0u8; 8];
            gicv2m.read(off, &mut buf[..size]);
            u64::from_le_bytes(buf)
        } else if let Some(off) = Self::in_range(addr, size, self.ecam.base, self.ecam.size) {
            let mut buf = [0u8; 8];
            self.pci.ecam_read(off, &mut buf[..size]);
            u64::from_le_bytes(buf)
        } else if Self::in_range(addr, size, PCIE_MMIO32_BASE, PCIE_MMIO32_SIZE).is_some() {
            let mut buf = [0u8; 8];
            self.pci.bar_read(addr, &mut buf[..size]);
            self.sync_device_irqs();
            u64::from_le_bytes(buf)
        } else if Self::in_range(addr, size, PCIE_MMIO64_BASE, PCIE_MMIO64_SIZE).is_some() {
            let mut buf = [0u8; 8];
            self.pci.bar64_read(addr, &mut buf[..size]);
            u64::from_le_bytes(buf)
        } else {
            0
        }
    }

    fn mmio_write(&mut self, addr: u64, size: usize, val: u64) {
        if !matches!(size, 1 | 2 | 4 | 8) {
            return;
        }
        if let Some(ref mut uefi) = self.uefi {
            if let Some(off) = Self::in_range(addr, size, PFLASH0_BASE, PFLASH_SIZE) {
                uefi.pflash0.write(off, size, val);
                return;
            }
            if let Some(off) = Self::in_range(addr, size, PFLASH1_BASE, PFLASH_SIZE) {
                uefi.pflash1.write(off, size, val);
                return;
            }
            if let Some(off) = Self::in_range(addr, size, FW_CFG_BASE, FW_CFG_SIZE) {
                uefi.fw_cfg.mmio_write(off, size, val, &mut self.ram);
                return;
            }
        }
        if let Some(off) = Self::in_range(addr, size, GICD_BASE, GICD_SIZE) {
            self.gic.write_dist(off, size, val);
        } else if self.gic.is_v3() && Self::in_range(addr, size, GICR_BASE, GICR_SIZE).is_some() {
            self.gic.write_redist(addr - GICR_BASE, size, val);
        } else if !self.gic.is_v3() && Self::in_range(addr, size, GICC_BASE, GICC_SIZE).is_some() {
            self.gic.write_cpu(addr - GICC_BASE, val);
        } else if let Some(off) = Self::in_range(addr, size, PL011_BASE, PL011_SIZE) {
            self.pl011.write(off, val);
            if off == 0 && self.console_rx_drained {
                self.console_tx_yield = true;
                self.console_rx_drained = false;
                if self.pl011.rx_fifo_len() == 0 {
                    self.console_rx_pending_echo = false;
                }
            }
            self.gic.set_spi_level(PL011_SPI, self.pl011.irq_asserted());
        } else if let Some(off) = Self::in_range(addr, size, PL031_BASE, PL031_SIZE) {
            self.pl031.write(off, val, self.elapsed_secs);
        } else if let Some((gicv2m, off)) = self
            .gicv2m
            .as_ref()
            .and_then(|g| Self::in_range(addr, size, g.base(), GICV2M_SIZE).map(|o| (g, o)))
        {
            let bytes = val.to_le_bytes();
            gicv2m.write(off, &bytes[..size]);
            self.sync_device_irqs();
        } else if let Some(off) = Self::in_range(addr, size, self.ecam.base, self.ecam.size) {
            let bytes = val.to_le_bytes();
            self.pci.ecam_write(off, &bytes[..size]);
            self.pci.flush_pending_metal_completions(&mut self.ram);
            self.sync_device_irqs();
        } else if Self::in_range(addr, size, PCIE_MMIO32_BASE, PCIE_MMIO32_SIZE).is_some() {
            let bytes = val.to_le_bytes();
            self.pci.bar_write(addr, &bytes[..size], &mut self.ram);
            self.pci.flush_pending_metal_completions(&mut self.ram);
            self.yield_requested = self.pci.has_pending_metal_req();
            self.sync_device_irqs();
        } else if Self::in_range(addr, size, PCIE_MMIO64_BASE, PCIE_MMIO64_SIZE).is_some() {
            let bytes = val.to_le_bytes();
            self.pci.bar64_write(addr, &bytes[..size]);
        }
    }

    #[inline(always)]
    fn gic(&self) -> &GicV2 {
        &self.gic
    }

    #[inline(always)]
    fn gic_mut(&mut self) -> &mut GicV2 {
        &mut self.gic
    }

    #[inline(always)]
    fn should_yield_batch(&self) -> bool {
        self.yield_requested || self.console_tx_yield
    }

    #[inline(always)]
    fn has_pending_console_rx(&self) -> bool {
        self.pl011.rx_fifo_len() > 0
    }
}

/// Full ARM64 virtual machine integrating CPU, Stage-1 MMU, GICv2, Timer, UART, RTC, and VirtIO-PCI.
pub struct Machine {
    pub cpu: Cpu,
    pub bus: MachineBus,
    next_pci_slot: u8,
    net_now_ms: u64,
}

impl Machine {
    pub fn new(ram_size: usize, epoch_secs: i64) -> Result<Self, String> {
        Self::new_with_gic(ram_size, epoch_secs, GicVersion::V3)
    }

    pub fn new_with_gic(
        ram_size: usize,
        epoch_secs: i64,
        gic_version: GicVersion,
    ) -> Result<Self, String> {
        let bus = MachineBus::new_with_gic(ram_size, epoch_secs, gic_version)?;
        Ok(Self {
            cpu: Cpu::new(),
            bus,
            next_pci_slot: 1,
            net_now_ms: 0,
        })
    }

    pub fn attach_blk(&mut self, backend: Box<dyn BlockBackend>) -> Result<u8, String> {
        self.attach_blk_with_block_size(backend, 512)
    }

    pub fn attach_blk_with_block_size(
        &mut self,
        backend: Box<dyn BlockBackend>,
        blk_size: u32,
    ) -> Result<u8, String> {
        while self.bus.pci.has_slot(self.next_pci_slot) {
            self.next_pci_slot = self
                .next_pci_slot
                .checked_add(1)
                .filter(|&s| s <= 31)
                .ok_or_else(|| "no free PCI slots available".to_string())?;
        }
        let slot = self.next_pci_slot;
        let idx = (slot - 1) as usize;
        let blk = VirtioBlk::new_with_block_size(backend, idx, blk_size)?;
        self.attach_virtio_device_with_shm(Box::new(blk), None)
    }

    pub fn attach_virtio_device_with_shm(
        &mut self,
        device: Box<dyn VirtioDevice>,
        shm: Option<ShmBarConfig>,
    ) -> Result<u8, String> {
        while self.bus.pci.has_slot(self.next_pci_slot) {
            self.next_pci_slot = self
                .next_pci_slot
                .checked_add(1)
                .filter(|&s| s <= 31)
                .ok_or_else(|| "no free PCI slots available".to_string())?;
        }
        let slot = self.next_pci_slot;
        let vpci = VirtioPciDevice::new(device);
        self.bus.pci.add_virtio_device_with_shm(slot, vpci, shm)?;
        self.next_pci_slot = self.next_pci_slot.saturating_add(1);
        Ok(slot)
    }

    pub fn attach_virtio_device(
        &mut self,
        slot: u8,
        device: Box<dyn VirtioDevice>,
    ) -> Result<u8, String> {
        self.attach_virtio_device_at_with_shm(slot, device, None)
    }

    pub fn attach_virtio_device_at_with_shm(
        &mut self,
        slot: u8,
        device: Box<dyn VirtioDevice>,
        shm: Option<ShmBarConfig>,
    ) -> Result<u8, String> {
        let vpci = VirtioPciDevice::new(device);
        self.bus.pci.add_virtio_device_with_shm(slot, vpci, shm)?;
        if slot >= self.next_pci_slot {
            self.next_pci_slot = slot.saturating_add(1);
        }
        Ok(slot)
    }

    pub fn has_pending_metal_req(&self) -> bool {
        self.bus.pci.has_pending_metal_req()
    }

    pub fn take_metal_req(&mut self) -> Option<Vec<u8>> {
        let req = self.bus.pci.take_metal_req();
        self.bus.yield_requested = self.bus.pci.has_pending_metal_req();
        req
    }

    pub fn metal_reset_gen(&self) -> u64 {
        self.bus.pci.metal_reset_gen()
    }

    pub fn set_metal_host_checkpoint(&mut self, blob: Vec<u8>) {
        self.bus.pci.set_metal_host_checkpoint(blob);
    }

    pub fn metal_push_input_events(&mut self, raw_events: &[u8]) -> u32 {
        self.bus.pci.metal_push_input_events(raw_events)
    }

    pub fn push_virtio_input_events(
        &mut self,
        profile: u8,
        events: &[crate::virtio::VirtioInputEvent],
    ) -> bool {
        let delivered = self
            .bus
            .pci
            .push_virtio_input_events(profile, events, &mut self.bus.ram);
        if delivered {
            self.bus.sync_device_irqs();
        }
        delivered
    }

    pub fn metal_set_input_caps(&mut self, tier: u32, source_max_hz: u32, cap_flags: u32) {
        self.bus
            .pci
            .metal_set_input_caps(tier, source_max_hz, cap_flags);
    }

    pub fn metal_clear_input_queue(&mut self) {
        self.bus.pci.metal_clear_input_queue();
    }

    pub fn flush_metal_completions(&mut self) {
        self.bus.pci.flush_pending_metal_completions(&mut self.bus.ram);
        self.bus.yield_requested = self.bus.pci.has_pending_metal_req();
        self.bus.sync_device_irqs();
    }

    pub fn complete_metal_req(
        &mut self,
        req_id: u64,
        status: i32,
        arg0: u64,
        arg1: u64,
        extra: &[u8],
    ) -> Result<(), String> {
        self.bus
            .pci
            .complete_metal_req(req_id, status, arg0, arg1, extra, &mut self.bus.ram)?;
        self.bus.yield_requested = self.bus.pci.has_pending_metal_req();
        self.bus.sync_device_irqs();
        Ok(())
    }

    pub fn poll_network(&mut self, now_ms: u64) {
        self.net_now_ms = self.net_now_ms.max(now_ms);
        self.bus.pci.poll_devices(self.net_now_ms, &mut self.bus.ram);
        self.bus.sync_device_irqs();
    }

    pub fn drain_wisp_tx_frame(&mut self) -> Option<Vec<u8>> {
        self.bus.pci.drain_wisp_tx_frame()
    }

    pub fn push_wisp_rx_frame(&mut self, frame: &[u8]) {
        self.bus.pci.push_wisp_rx_frame(frame);
        self.bus.pci.poll_devices(self.net_now_ms, &mut self.bus.ram);
        self.bus.sync_device_irqs();
    }

    pub fn set_wisp_connected(&mut self, connected: bool) {
        self.bus.pci.set_wisp_connected(connected);
        self.bus.pci.poll_devices(self.net_now_ms, &mut self.bus.ram);
        self.bus.sync_device_irqs();
    }

    pub fn wisp_stream_rx_room(&self, stream_id: u32) -> Option<usize> {
        self.bus.pci.wisp_stream_rx_room(stream_id)
    }

    /// Enable ARM64 `virt` GICv2m MSI-X (`0x0802_0000`) and modern VirtIO PCI subsystem IDs
    /// for standard UEFI/ACPI guests. Must be called before attaching VirtIO PCI devices.
    pub fn enable_uefi_msi(&mut self) {
        let backend = Arc::new(BitmaskMsiBackend {
            pending: Arc::clone(&self.bus.msi_pending_spis),
        });
        let gicv2m = Arc::new(Gicv2mFrame::new_at_base(UEFI_GICV2M_BASE, backend));
        self.bus.pci.enable_msix(Arc::clone(&gicv2m));
        self.bus.pci.enable_modern_subsys_id();
        self.bus.gicv2m = Some(gicv2m);
    }

    /// Initialize ARM64 UEFI (`pflash0` firmware, `pflash1` NVRAM, `fw_cfg` with ACPI 6.3 + `ramfb`)
    /// and boot directly from `PFLASH0_BASE` (`0x0000_0000`) with the QEMU `virt` FDT at `FDT_GPA`.
    pub fn load_uefi(
        &mut self,
        firmware: &[u8],
        vars: Option<&[u8]>,
        rng_seed: [u8; 32],
    ) -> Result<(), String> {
        self.load_uefi_with_processor_name(firmware, vars, rng_seed, None)
    }

    /// Initialize ARM64 UEFI with an optional custom SMBIOS Type 4 processor name.
    pub fn load_uefi_with_processor_name(
        &mut self,
        firmware: &[u8],
        vars: Option<&[u8]>,
        rng_seed: [u8; 32],
        processor_name: Option<&str>,
    ) -> Result<(), String> {
        let uefi = UefiPlatform::new_with_processor_name(
            firmware,
            vars,
            self.bus.ram.len() as u64,
            1,
            self.bus.ecam,
            processor_name,
        )?;
        let mpidrs = [self.cpu.sys.mpidr_el1];
        let dtb = build_uefi_fdt(&UefiFdtConfig {
            ram_base: self.bus.ram.base(),
            ram_size: self.bus.ram.len() as u64,
            cpu_mpidrs: &mpidrs,
            gic_version: self.bus.gic.version(),
            ecam: self.bus.ecam,
            rng_seed,
        })?;
        write_fdt_to_ram(&mut self.bus.ram, &dtb)?;
        if self
            .bus
            .gicv2m
            .as_ref()
            .is_some_and(|g| g.base() == FW_CFG_BASE)
        {
            self.bus.gicv2m = None;
        }
        self.bus.pci.enable_modern_subsys_id();
        self.bus.uefi = Some(uefi);
        self.cpu.reset_boot(PFLASH0_BASE, FDT_GPA);
        Ok(())
    }

    pub fn ramfb(&self) -> Option<RamfbConfig> {
        self.bus.uefi.as_ref().map(|u| u.ramfb())
    }

    pub fn copy_ramfb_rgba(&self) -> Option<(u32, u32, Vec<u8>)> {
        self.bus
            .uefi
            .as_ref()
            .and_then(|u| u.copy_ramfb_rgba(&self.bus.ram))
    }

    pub fn load_images(
        &mut self,
        kernel: &[u8],
        initrd: &[u8],
        boot_args: &str,
        rng_seed: [u8; 32],
    ) -> Result<LoadedImages, String> {
        let loaded = load_kernel_and_initrd_bytes(&mut self.bus.ram, kernel, initrd)?;
        let mpidrs = [self.cpu.sys.mpidr_el1];
        let dtb = build_fdt(&FdtConfig {
            ram_base: self.bus.ram.base(),
            ram_size: self.bus.ram.len() as u64,
            cpu_mpidrs: &mpidrs,
            gic_version: self.bus.gic.version(),
            ecam: self.bus.ecam,
            boot_args,
            initrd_start: loaded.initrd_gpa,
            initrd_end: loaded.initrd_end,
            rng_seed,
        })?;
        write_fdt_to_ram(&mut self.bus.ram, &dtb)?;
        self.cpu.reset_boot(loaded.kernel_gpa, FDT_GPA);
        Ok(loaded)
    }

    pub fn step_batch(&mut self, max_steps: u64) -> StepOutcome {
        self.bus.console_tx_yield = false;
        self.bus.elapsed_secs = self.cpu.timer.counter(self.cpu.insn_count) / TIMER_FREQ_HZ;
        self.bus.pci.poll_devices(self.net_now_ms, &mut self.bus.ram);
        self.bus.yield_requested = self.bus.pci.has_pending_metal_req();
        self.bus.sync_device_irqs();
        let outcome = self.cpu.step_batch(&mut self.bus, max_steps);
        self.bus.pci.poll_devices(self.net_now_ms, &mut self.bus.ram);
        self.bus.sync_device_irqs();
        outcome
    }

    pub fn step_batch_with_time(&mut self, max_steps: u64, host_now_ns: u64) -> StepOutcome {
        self.step_batch_with_time_and_jit(
            max_steps,
            Some(host_now_ns),
            &mut |_cpu, _bus, _slot, _pc_off| kido_arm64_core::JIT_EXIT_FALLBACK,
        )
    }

    pub fn step_batch_with_time_and_jit<F>(
        &mut self,
        max_steps: u64,
        host_now_ns: Option<u64>,
        jit_invoke: &mut F,
    ) -> StepOutcome
    where
        F: FnMut(&mut Cpu, &mut MachineBus, u32, u32) -> u32,
    {
        if let Some(now_ns) = host_now_ns {
            self.net_now_ms = self.net_now_ms.max(now_ns / 1_000_000);
        }
        self.bus.console_tx_yield = false;
        self.bus.elapsed_secs = self.cpu.timer.counter(self.cpu.insn_count) / TIMER_FREQ_HZ;
        self.bus.pci.poll_devices(self.net_now_ms, &mut self.bus.ram);
        self.bus.yield_requested = self.bus.pci.has_pending_metal_req();
        self.bus.sync_device_irqs();
        let outcome = self
            .cpu
            .step_batch_with_time_and_jit(&mut self.bus, max_steps, host_now_ns, jit_invoke);
        self.bus.pci.poll_devices(self.net_now_ms, &mut self.bus.ram);
        self.bus.sync_device_irqs();
        outcome
    }

    pub fn take_console_output(&mut self) -> Vec<u8> {
        self.bus.console_tx_yield = false;
        self.bus.pl011.take_tx()
    }

    pub fn push_console_input(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let was_empty = self.bus.pl011.rx_fifo_len() == 0;
        self.bus.pl011.push_rx(bytes);
        self.bus.console_rx_pending_echo = true;
        if was_empty || self.cpu.wfi_waiting {
            self.cpu.arm_console_wfi_wake(bytes.len() as u32);
        }
        self.bus.sync_device_irqs();
    }

    pub fn check_metal_snapshot_idle(&self) -> Result<(), String> {
        self.bus.pci.check_metal_snapshot_idle()
    }

    /// Consume this `Machine`, release all device state, and return the backing `GuestRam`
    /// so a subsequent snapshot restore can reuse the allocation in place.
    pub fn into_ram(self) -> GuestRam {
        let Self { cpu, bus, .. } = self;
        drop(cpu);
        let MachineBus {
            ram,
            gic,
            pl011,
            pci,
            ..
        } = bus;
        drop(pci);
        drop(pl011);
        drop(gic);
        ram
    }

    pub fn snapshot_state(&self) -> Result<MachineStateSnapshot, String> {
        if self.bus.uefi.is_some() {
            return Err("UEFI machine snapshots are not supported yet".to_string());
        }
        Ok(MachineStateSnapshot {
            cpu: self.cpu.snapshot(),
            gic: self.bus.gic.snapshot(),
            pl011: self.bus.pl011.snapshot(),
            pl031: self.bus.pl031.snapshot(),
            pci: self.bus.pci.snapshot()?,
            ecam: self.bus.ecam,
            elapsed_secs: self.bus.elapsed_secs,
            next_pci_slot: self.next_pci_slot,
        })
    }

    pub fn from_snapshot(
        ram: GuestRam,
        state: MachineStateSnapshot,
        block_backends: Vec<Box<dyn BlockBackend>>,
    ) -> Result<Self, String> {
        Self::from_snapshot_with_net(
            ram,
            state,
            block_backends,
            |_net| Err("snapshot contains VirtIO-Net device but no net factory was provided".to_string()),
        )
    }

    pub fn from_snapshot_with_net<F>(
        ram: GuestRam,
        state: MachineStateSnapshot,
        block_backends: Vec<Box<dyn BlockBackend>>,
        net_factory: F,
    ) -> Result<Self, String>
    where
        F: FnMut(&VirtioNetSnapshot) -> Result<Box<dyn VirtioDevice>, String>,
    {
        Self::from_snapshot_with_devices(
            ram,
            state,
            block_backends,
            net_factory,
            |_metal| {
                Err("snapshot contains VirtIO-Metal device but no metal factory was provided"
                    .to_string())
            },
        )
    }

    pub fn from_snapshot_with_devices<FN, FM>(
        ram: GuestRam,
        state: MachineStateSnapshot,
        block_backends: Vec<Box<dyn BlockBackend>>,
        net_factory: FN,
        metal_factory: FM,
    ) -> Result<Self, String>
    where
        FN: FnMut(&VirtioNetSnapshot) -> Result<Box<dyn VirtioDevice>, String>,
        FM: FnMut(&VirtioMetalSnapshot) -> Result<(Box<dyn VirtioDevice>, ShmBarConfig), String>,
    {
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
        let el = (state.cpu.pstate >> 2) & 0x3;
        if el > 1 {
            return Err(format!("unsupported CPU exception level EL{el} in snapshot"));
        }
        let mut cpu = Cpu::new();
        cpu.restore(state.cpu);

        let mut gic = GicV2::new_with_version(state.gic.version);
        gic.restore(state.gic);

        let mut pl011 = Pl011::new();
        pl011.restore(state.pl011);

        let mut pl031 = Pl031::new(state.pl031.base_epoch_secs);
        pl031.restore(state.pl031);

        let msi_pending_spis = Arc::new(AtomicU64::new(0));
        let gicv2m = None;

        let pci = PciBus::from_snapshot_with_devices_and_msi(
            &state.pci,
            block_backends,
            net_factory,
            metal_factory,
            &ram,
            gicv2m.clone(),
        )?;

        let mut bus = MachineBus {
            ram,
            gic,
            pl011,
            pl031,
            pci,
            gicv2m,
            msi_pending_spis,
            uefi: None,
            ecam: state.ecam,
            elapsed_secs: state.elapsed_secs,
            yield_requested: false,
            console_rx_pending_echo: false,
            console_rx_drained: false,
            console_tx_yield: false,
        };
        cpu.timer.sync_to_gic(cpu.insn_count, &mut bus.gic);
        bus.sync_device_irqs();
        Ok(Self {
            cpu,
            bus,
            next_pci_slot: state.next_pci_slot,
            net_now_ms: 0,
        })
    }
}
