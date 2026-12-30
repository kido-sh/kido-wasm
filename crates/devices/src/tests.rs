use crate::boot::{
    build_fdt, ecam_layout_for_pa_bits, load_kernel_and_initrd_bytes, FdtConfig, FDT_GPA,
    KERNEL_GPA, PCIE_ECAM_HIGH_BASE, PL011_BASE, PL031_BASE,
};
use crate::memory::{GuestRam, RAM_BASE};
use crate::pci::{
    BAR0_SIZE_MASK, VIRTIO_COMMON_OFF, VIRTIO_DEVICE_OFF, VIRTIO_ISR_OFF, VIRTIO_NOTIFY_OFF,
};
use crate::virtio::blk::MemoryDisk;
use crate::virtio::queue::{VRING_DESC_F_NEXT, VRING_DESC_F_WRITE};
use crate::virtio::{
    VIRTIO_STATUS_ACKNOWLEDGE, VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK,
    VIRTIO_STATUS_FEATURES_OK,
};
use crate::Machine;
use kido_arm64_core::{GicVersion, SystemBus};

#[test]
fn fdt_and_arm64_image_loader() {
    let mut kernel = vec![0xAAu8; 4096];
    kernel[0x08..0x10].copy_from_slice(&0u64.to_le_bytes());
    kernel[0x10..0x18].copy_from_slice(&8192u64.to_le_bytes());
    kernel[0x38..0x3c].copy_from_slice(&0x644d_5241u32.to_le_bytes());
    let initrd = vec![0x55u8; 2048];

    let mut ram = GuestRam::allocate(RAM_BASE, 16 * 1024 * 1024).unwrap();
    let loaded = load_kernel_and_initrd_bytes(&mut ram, &kernel, &initrd).unwrap();
    assert_eq!(loaded.kernel_gpa, KERNEL_GPA);
    assert_eq!(loaded.initrd_gpa, KERNEL_GPA + 0x20_0000);

    let dtb = build_fdt(&FdtConfig {
        ram_base: RAM_BASE,
        ram_size: 16 * 1024 * 1024,
        cpu_mpidrs: &[0x8000_0000],
        gic_version: GicVersion::V3,
        ecam: ecam_layout_for_pa_bits(40),
        boot_args: "serial=3",
        initrd_start: loaded.initrd_gpa,
        initrd_end: loaded.initrd_end,
        rng_seed: [0x42; 32],
    })
    .unwrap();
    assert_eq!(u32::from_be_bytes(dtb[0..4].try_into().unwrap()), 0xd00d_feed);
    assert_eq!(FDT_GPA, RAM_BASE);

    let dtb_v2 = build_fdt(&FdtConfig {
        ram_base: RAM_BASE,
        ram_size: 16 * 1024 * 1024,
        cpu_mpidrs: &[0x8000_0000],
        gic_version: GicVersion::V2,
        ecam: ecam_layout_for_pa_bits(40),
        boot_args: "serial=3",
        initrd_start: loaded.initrd_gpa,
        initrd_end: loaded.initrd_end,
        rng_seed: [0x42; 32],
    })
    .unwrap();
    assert_eq!(u32::from_be_bytes(dtb_v2[0..4].try_into().unwrap()), 0xd00d_feed);
}

#[test]
fn machine_pl011_pl031_pci_virtio_blk_e2e() {
    let mut disk_data = vec![0u8; 8192];
    disk_data[0..8].copy_from_slice(b"DARWINFS");

    let mut vm = Machine::new(16 * 1024 * 1024, 1_750_000_000).unwrap();
    let slot = vm.attach_blk(Box::new(MemoryDisk::new(disk_data, false))).unwrap();
    assert_eq!(slot, 1);

    // 1. PL011 TX & RX
    vm.bus.mmio_write(PL011_BASE, 4, b'K' as u64);
    vm.bus.mmio_write(PL011_BASE, 4, b'I' as u64);
    assert_eq!(vm.take_console_output(), b"KI");

    vm.push_console_input(b"Z");
    assert_eq!(vm.bus.mmio_read(PL011_BASE, 4), b'Z' as u64);

    // 2. PL031 RTC
    assert_eq!(vm.bus.mmio_read(PL031_BASE, 4), 1_750_000_000);

    // 3. PCIe ECAM BAR0 probe & VirtIO-Blk sector 0 read
    let ecam_slot1 = PCIE_ECAM_HIGH_BASE + (1u64 << 15);
    assert_eq!(vm.bus.mmio_read(ecam_slot1, 4), 0x1042_1af4);
    vm.bus.mmio_write(ecam_slot1 + 0x10, 4, 0xFFFF_FFFF);
    assert_eq!(vm.bus.mmio_read(ecam_slot1 + 0x10, 4), BAR0_SIZE_MASK as u64);

    let bar0: u64 = 0x1000_0000;
    vm.bus.mmio_write(ecam_slot1 + 0x10, 4, bar0);
    vm.bus.mmio_write(ecam_slot1 + 0x04, 2, 0x0006); // Memory + BusMaster

    let common = bar0 + VIRTIO_COMMON_OFF as u64;
    vm.bus.mmio_write(common + 0x14, 1, 0);
    vm.bus.mmio_write(common + 0x14, 1, (VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER) as u64);
    vm.bus.mmio_write(common + 0x08, 4, 1);
    vm.bus.mmio_write(common + 0x0c, 4, 1); // VIRTIO_F_VERSION_1
    vm.bus.mmio_write(
        common + 0x14,
        1,
        (VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK) as u64,
    );
    assert_ne!(vm.bus.mmio_read(common + 0x14, 1) & (VIRTIO_STATUS_FEATURES_OK as u64), 0);

    // Device capacity = 16 sectors (8192 bytes)
    assert_eq!(vm.bus.mmio_read(bar0 + VIRTIO_DEVICE_OFF as u64, 8), 16);

    let desc = RAM_BASE + 0x1000;
    let avail = RAM_BASE + 0x2000;
    let used = RAM_BASE + 0x3000;
    vm.bus.mmio_write(common + 0x16, 2, 0);
    vm.bus.mmio_write(common + 0x20, 8, desc);
    vm.bus.mmio_write(common + 0x28, 8, avail);
    vm.bus.mmio_write(common + 0x30, 8, used);
    vm.bus.mmio_write(common + 0x18, 2, 16);
    vm.bus.mmio_write(common + 0x1c, 2, 1);
    vm.bus.mmio_write(
        common + 0x14,
        1,
        (VIRTIO_STATUS_ACKNOWLEDGE
            | VIRTIO_STATUS_DRIVER
            | VIRTIO_STATUS_FEATURES_OK
            | VIRTIO_STATUS_DRIVER_OK) as u64,
    );

    let hdr_gpa = RAM_BASE + 0x5000;
    let dst_gpa = RAM_BASE + 0x6000;
    let status_gpa = RAM_BASE + 0x5100;
    vm.bus.ram.write_slice(hdr_gpa, &[0u8; 16]).unwrap();
    vm.bus.ram.write_u8(status_gpa, 0xFF).unwrap();

    let mut write_desc = |idx: u16, addr: u64, len: u32, flags: u16, next: u16| {
        let mut raw = [0u8; 16];
        raw[0..8].copy_from_slice(&addr.to_le_bytes());
        raw[8..12].copy_from_slice(&len.to_le_bytes());
        raw[12..14].copy_from_slice(&flags.to_le_bytes());
        raw[14..16].copy_from_slice(&next.to_le_bytes());
        vm.bus.ram.write_slice(desc + (idx as u64) * 16, &raw).unwrap();
    };
    write_desc(0, hdr_gpa, 16, VRING_DESC_F_NEXT, 1);
    write_desc(1, dst_gpa, 512, VRING_DESC_F_NEXT | VRING_DESC_F_WRITE, 2);
    write_desc(2, status_gpa, 1, VRING_DESC_F_WRITE, 0);
    vm.bus.ram.store_u16_le(avail + 4, 0).unwrap();
    vm.bus.ram.store_u16_le(avail + 2, 1).unwrap();

    // Notify queue 0
    vm.bus.mmio_write(bar0 + VIRTIO_NOTIFY_OFF as u64, 2, 0);

    assert_eq!(vm.bus.ram.read_u8(status_gpa).unwrap(), 0);
    let mut got = [0u8; 8];
    vm.bus.ram.read_slice(dst_gpa, &mut got).unwrap();
    assert_eq!(&got, b"DARWINFS");
    // Reading ISR clears pending IRQ
    assert_eq!(vm.bus.mmio_read(bar0 + VIRTIO_ISR_OFF as u64, 1), 1);
    assert_eq!(vm.bus.mmio_read(bar0 + VIRTIO_ISR_OFF as u64, 1), 0);
}

#[test]
fn pl011_rx_timeout_irq_and_pl031_virtual_clock() {
    let mut vm = Machine::new(4 * 1024 * 1024, 1_750_000_000).unwrap();

    // Enable RX (bit 4) and RT (bit 6) interrupts in UARTIMSC (0x038)
    vm.bus.mmio_write(PL011_BASE + 0x038, 4, (1 << 4) | (1 << 6));
    assert!(!vm.bus.pl011.irq_asserted());

    vm.push_console_input(b"AB");
    assert!(vm.bus.pl011.irq_asserted());
    // UARTMIS (0x040) reports both RX and RT pending
    assert_eq!(vm.bus.mmio_read(PL011_BASE + 0x040, 4), (1 << 4) | (1 << 6));

    // Clearing via UARTICR (0x044) while FIFO still has bytes keeps RX/RT asserted
    vm.bus.mmio_write(PL011_BASE + 0x044, 4, (1 << 4) | (1 << 6));
    assert!(vm.bus.pl011.irq_asserted());

    assert_eq!(vm.bus.mmio_read(PL011_BASE, 4), b'A' as u64);
    assert!(vm.bus.pl011.irq_asserted());
    assert_eq!(vm.bus.mmio_read(PL011_BASE, 4), b'B' as u64);
    assert!(!vm.bus.pl011.irq_asserted());

    // PL031 advances with virtual elapsed_secs
    vm.bus.elapsed_secs = 42;
    assert_eq!(vm.bus.mmio_read(PL031_BASE, 4), 1_750_000_042);
}

#[test]
fn pci_64bit_shm_bar_probe_map_rw_and_unmap() {
    use crate::boot::PCIE_MMIO64_BASE;
    use crate::pci::{
        SharedMemoryRegion, ShmBarConfig, PCI_BAR_MEM64_PREFETCH, PCI_DEVICE_VIRTIO_METAL,
        VIRTIO_PCI_CAP_SHARED_MEMORY_CFG,
    };
    use crate::virtio::{QueueOutcome, VirtioDevice, VIRTIO_F_VERSION_1};

    struct DummyMetal;
    impl VirtioDevice for DummyMetal {
        fn pci_device_id(&self) -> u16 {
            PCI_DEVICE_VIRTIO_METAL
        }
        fn pci_subsystem_id(&self) -> u16 {
            0x0050
        }
        fn pci_class_code(&self) -> u32 {
            0x030200
        }
        fn features(&self) -> u64 {
            VIRTIO_F_VERSION_1
        }
        fn queue_max_sizes(&self) -> &[u16] {
            &[128, 128]
        }
        fn read_config(&self, _offset: u64, data: &mut [u8]) {
            data.fill(0);
        }
        fn process_queue(
            &mut self,
            _queue_index: u16,
            _queue: &mut crate::virtio::queue::VirtQueue,
            _mem: &mut GuestRam,
        ) -> QueueOutcome {
            QueueOutcome::default()
        }
    }

    let shm_size = 64 * 1024usize;
    let shm = SharedMemoryRegion::new(shm_size).unwrap();
    let shm_cfg = ShmBarConfig::from_region(&shm).unwrap();

    let mut vm = Machine::new(4 * 1024 * 1024, 1_750_000_000).unwrap();
    let slot = vm
        .attach_virtio_device_with_shm(Box::new(DummyMetal), Some(shm_cfg))
        .unwrap();
    assert_eq!(slot, 1);

    let ecam = PCIE_ECAM_HIGH_BASE + ((slot as u64) << 15);
    // Vendor 0x1af4, Device 0x1090
    assert_eq!(vm.bus.mmio_read(ecam, 4), 0x1090_1af4);
    // Class code 0x030200 (3D controller) at offset 0x08 (rev=1)
    assert_eq!(vm.bus.mmio_read(ecam + 0x08, 4), 0x0302_0001);
    // Cap 4 next pointer -> 0x84, Cap 5 = SHARED_MEMORY_CFG (bar=4, len=24)
    assert_eq!(vm.bus.mmio_read(ecam + 0x75, 1), 0x84);
    assert_eq!(vm.bus.mmio_read(ecam + 0x84, 4), 0x0818_0009);
    assert_eq!(vm.bus.mmio_read(ecam + 0x84 + 3, 1), VIRTIO_PCI_CAP_SHARED_MEMORY_CFG as u64);
    assert_eq!(vm.bus.mmio_read(ecam + 0x84 + 4, 1), 4);
    assert_eq!(vm.bus.mmio_read(ecam + 0x84 + 12, 4), shm_size as u64);

    // Probe 64-bit BAR4/BAR5 size (min 64 MiB aperture -> mask 0xFC00_0000 | 0x0C, hi 0xFFFF_FFFF)
    vm.bus.mmio_write(ecam + 0x20, 4, 0xFFFF_FFFF);
    vm.bus.mmio_write(ecam + 0x24, 4, 0xFFFF_FFFF);
    assert_eq!(
        vm.bus.mmio_read(ecam + 0x20, 4),
        (0xFC00_0000u32 | PCI_BAR_MEM64_PREFETCH) as u64
    );
    assert_eq!(vm.bus.mmio_read(ecam + 0x24, 4), 0xFFFF_FFFF);

    // Program BAR4/BAR5 to PCIE_MMIO64_BASE without memory space enabled -> reads return 0
    vm.bus.mmio_write(ecam + 0x20, 4, PCIE_MMIO64_BASE as u32 as u64);
    vm.bus
        .mmio_write(ecam + 0x24, 4, (PCIE_MMIO64_BASE >> 32) as u32 as u64);
    vm.bus.mmio_write(PCIE_MMIO64_BASE + 0x100, 8, 0xDEAD_BEEF_CAFE_BABE);
    assert_eq!(vm.bus.mmio_read(PCIE_MMIO64_BASE + 0x100, 8), 0);

    // Enable PCI_COMMAND_MEMORY -> BAR4 SHM reads/writes work directly!
    vm.bus.mmio_write(ecam + 0x04, 2, 0x0002);
    vm.bus.mmio_write(PCIE_MMIO64_BASE + 0x100, 8, 0xDEAD_BEEF_CAFE_BABE);
    assert_eq!(
        vm.bus.mmio_read(PCIE_MMIO64_BASE + 0x100, 8),
        0xDEAD_BEEF_CAFE_BABE
    );
    let mut host_bytes = [0u8; 8];
    shm.read_bytes(0x100, &mut host_bytes).unwrap();
    assert_eq!(u64::from_le_bytes(host_bytes), 0xDEAD_BEEF_CAFE_BABE);

    // Torn BAR4 size probe while PCI_COMMAND_MEMORY is enabled keeps active mapping intact
    vm.bus.mmio_write(ecam + 0x20, 4, 0xFFFF_FFFF);
    assert_eq!(
        vm.bus.mmio_read(PCIE_MMIO64_BASE + 0x100, 8),
        0xDEAD_BEEF_CAFE_BABE
    );
    vm.bus.mmio_write(ecam + 0x20, 4, PCIE_MMIO64_BASE as u32 as u64);
    vm.bus
        .mmio_write(ecam + 0x24, 4, (PCIE_MMIO64_BASE >> 32) as u32 as u64);

    // Disabling PCI_COMMAND_MEMORY unmaps BAR4 SHM
    vm.bus.mmio_write(ecam + 0x04, 2, 0x0000);
    assert_eq!(vm.bus.mmio_read(PCIE_MMIO64_BASE + 0x100, 8), 0);

    // Re-enable and live-relocate BAR4 to a different aligned address in the 64-bit window
    vm.bus.mmio_write(ecam + 0x04, 2, 0x0002);
    assert_eq!(
        vm.bus.mmio_read(PCIE_MMIO64_BASE + 0x100, 8),
        0xDEAD_BEEF_CAFE_BABE
    );
    let relocated = PCIE_MMIO64_BASE + 0x0400_0000;
    vm.bus.mmio_write(ecam + 0x20, 4, relocated as u32 as u64);
    vm.bus
        .mmio_write(ecam + 0x24, 4, (relocated >> 32) as u32 as u64);
    // Old base must be unmapped; new base must serve the exact same backing SHM
    assert_eq!(vm.bus.mmio_read(PCIE_MMIO64_BASE + 0x100, 8), 0);
    assert_eq!(
        vm.bus.mmio_read(relocated + 0x100, 8),
        0xDEAD_BEEF_CAFE_BABE
    );
    // Out-of-bounds offset within the 64 MiB BAR aperture past `shm_size` must return 0 safely
    assert_eq!(vm.bus.mmio_read(relocated + shm_size as u64 + 16, 8), 0);
}

#[test]
fn virtqueue_accepts_large_indirect_descriptor_table() {
    use crate::memory::GuestRam;
    use crate::virtio::queue::{
        QueueError, VirtQueue, MAX_INDIRECT_DESCS, VRING_DESC_F_INDIRECT, VRING_DESC_F_NEXT,
    };

    // 4 MiB RAM: ring structures at base, indirect table for 300 descriptors (> queue.size=128)
    let mut ram = GuestRam::allocate(RAM_BASE, 4 * 1024 * 1024).unwrap();
    let base = RAM_BASE;
    let desc_addr = base + 0x1000;
    let avail_addr = base + 0x2000;
    let used_addr = base + 0x3000;
    let ind_addr = base + 0x10000;
    let data_addr = base + 0x100000;

    let mut q = VirtQueue::new(128);
    q.set_desc_table(desc_addr);
    q.set_avail_ring(avail_addr);
    q.set_used_ring(used_addr);
    assert!(q.enable(&ram));

    let w64 = |r: &mut GuestRam, a: u64, v: u64| r.write_slice(a, &v.to_le_bytes()).unwrap();
    let w32 = |r: &mut GuestRam, a: u64, v: u32| r.write_slice(a, &v.to_le_bytes()).unwrap();
    let w16 = |r: &mut GuestRam, a: u64, v: u16| r.write_slice(a, &v.to_le_bytes()).unwrap();

    // Build an indirect descriptor table with 300 entries (exceeds queue.size=128, within MAX_INDIRECT_DESCS).
    let ind_count = 300u32;
    for i in 0..ind_count {
        let entry_off = ind_addr + (i as u64) * 16;
        let flags: u16 = if i + 1 < ind_count { VRING_DESC_F_NEXT } else { 0 };
        let next: u16 = if i + 1 < ind_count { (i + 1) as u16 } else { 0 };
        w64(&mut ram, entry_off, data_addr + (i as u64) * 16);
        w32(&mut ram, entry_off + 8, 16);
        w16(&mut ram, entry_off + 12, flags);
        w16(&mut ram, entry_off + 14, next);
    }

    // Primary descriptor 0 points to the indirect table.
    w64(&mut ram, desc_addr, ind_addr);
    w32(&mut ram, desc_addr + 8, ind_count * 16);
    w16(&mut ram, desc_addr + 12, VRING_DESC_F_INDIRECT);
    w16(&mut ram, desc_addr + 14, 0);

    // Publish descriptor 0 in avail ring.
    w16(&mut ram, avail_addr, 0);
    w16(&mut ram, avail_addr + 2, 1);
    w16(&mut ram, avail_addr + 4, 0);

    let chain = q.pop_avail(&ram).unwrap().expect("expected indirect chain");
    assert_eq!(chain.head_index, 0);
    assert_eq!(chain.descriptors.len(), ind_count as usize);

    // Oversized indirect table exceeding MAX_INDIRECT_DESCS must be rejected.
    w32(&mut ram, desc_addr + 8, (MAX_INDIRECT_DESCS + 1) * 16);
    w16(&mut ram, avail_addr + 2, 2);
    w16(&mut ram, avail_addr + 6, 0);
    assert_eq!(q.pop_avail(&ram), Err(QueueError::ChainTooLong));
}

#[test]
fn pl011_rx_drain_triggers_early_tx_yield_without_throttling_bulk_tx() {
    use crate::boot::PL011_BASE;
    use kido_arm64_core::SystemBus;

    let mut vm = Machine::new(64 * 1024 * 1024, 1_700_000_000).unwrap();

    // Bulk TX without prior RX must NOT trigger early batch yield.
    vm.bus.mmio_write(PL011_BASE, 4, b'A' as u64);
    assert!(!vm.bus.should_yield_batch());
    assert_eq!(vm.take_console_output(), b"A");

    // Push interactive RX -> guest drains UARTDR -> guest echoes TX -> MUST trigger early yield!
    vm.push_console_input(b"x");
    assert!(vm.bus.has_pending_console_rx());
    assert!(vm.cpu.console_rx_wake_budget >= 1);
    assert!(!vm.bus.should_yield_batch());

    let ch = vm.bus.mmio_read(PL011_BASE, 4);
    assert_eq!(ch, b'x' as u64);
    assert!(!vm.bus.has_pending_console_rx());
    assert!(!vm.bus.should_yield_batch());

    vm.bus.mmio_write(PL011_BASE, 4, b'x' as u64);
    assert!(
        vm.bus.should_yield_batch(),
        "echo TX after RX drain must trigger early yield for <1 ms CLI latency"
    );
    assert_eq!(vm.take_console_output(), b"x");
    assert!(!vm.bus.should_yield_batch());

    // Subsequent bulk TX bytes after echo must not yield.
    vm.bus.mmio_write(PL011_BASE, 4, b'y' as u64);
    assert!(!vm.bus.should_yield_batch());
}

#[test]
fn smp_should_yield_batch_does_not_prematurely_clear_jit_compile_hint() {
    use std::sync::atomic::Ordering;
    use kido_arm64_core::SystemBus;

    let smp = crate::smp::SmpMachine::new(2, 64 * 1024 * 1024, 1_700_000_000).unwrap();
    smp.shared.jit_compile_yield_hint.store(1, Ordering::Release);
    let slot0 = smp.vcpus[0].lock().unwrap();
    assert!(slot0.bus.should_yield_batch());
    assert!(
        slot0.bus.should_yield_batch(),
        "repeated should_yield_batch checks must not clear jit_compile_yield_hint before returning to JS"
    );
    drop(slot0);
    // Stepping vCPU 0 clears the hint once control returns to the caller.
    let _ = smp.step_vcpu(0, 1, 0);
    assert_eq!(smp.shared.jit_compile_yield_hint.load(Ordering::Acquire), 0);
}

#[test]
fn virtio_devices_advertise_page_aligned_queue_sizes_for_16k_guests() {
    use crate::virtio::rng::VirtioRng;
    use crate::virtio::{VirtioDevice, VirtioInput};
    use crate::VirtioBlk;

    // Split-virtqueue total allocation bytes for 4 KiB used-ring alignment:
    // align_up(qsize * 18 + 6, 4096) + qsize * 8 + 6.
    // On 16 KiB-page ARM64 kernels, sub-page slab zones extend up to 8192 bytes,
    // where right-aligned allocations can place avail_ring across a 4 KiB boundary.
    let split_vring_alloc_bytes = |qsize: u16| -> usize {
        let q = qsize as usize;
        let used_off = (q * 18 + 6 + 4095) & !4095;
        used_off + q * 8 + 6
    };

    let blk = VirtioBlk::new(Box::new(MemoryDisk::new(vec![0u8; 4096], false)), 0).unwrap();
    let rng = VirtioRng::new(1);
    let kbd = VirtioInput::keyboard();

    for (name, sizes) in [
        ("virtio-blk", blk.queue_max_sizes()),
        ("virtio-rng", rng.queue_max_sizes()),
        ("virtio-input", kbd.queue_max_sizes()),
    ] {
        assert!(!sizes.is_empty(), "{name} must expose at least one queue");
        for &sz in sizes {
            assert!(sz.is_power_of_two(), "{name} queue size {sz} must be power of two");
            assert!(
                sz >= 256,
                "{name} queue size {sz} must be >= 256 to stay above 8 KiB sub-page slabs"
            );
            assert!(
                split_vring_alloc_bytes(sz) > 8192,
                "{name} vring allocation must exceed 8192 bytes"
            );
        }
    }
}

#[test]
fn virtio_pci_snapshot_accepts_legacy_smaller_queue_max_size() {
    use crate::{VirtioBlk, VirtioPciDevice};

    let ram = GuestRam::allocate(RAM_BASE, 64 * 1024 * 1024).unwrap();
    let blk = VirtioBlk::new(Box::new(MemoryDisk::new(vec![0u8; 4096], false)), 0).unwrap();
    let pci = VirtioPciDevice::new(Box::new(blk));
    let mut snap = pci.snapshot().unwrap();
    assert_eq!(snap.queues[0].max_size, 256);

    // Legacy snapshot captured with max_size=128 must still restore cleanly.
    snap.queues[0].max_size = 128;
    snap.queues[0].size = 128;
    let restored = VirtioPciDevice::from_snapshot(
        &snap,
        Box::new(MemoryDisk::new(vec![0u8; 4096], false)),
        &ram,
    )
    .expect("legacy max_size=128 snapshot must restore");
    assert_eq!(restored.snapshot().unwrap().queues[0].max_size, 128);

    // Oversized or non-power-of-two max_size must be rejected.
    snap.queues[0].max_size = 512;
    snap.queues[0].size = 256;
    assert!(
        VirtioPciDevice::from_snapshot(
            &snap,
            Box::new(MemoryDisk::new(vec![0u8; 4096], false)),
            &ram,
        )
        .is_err()
    );
}
