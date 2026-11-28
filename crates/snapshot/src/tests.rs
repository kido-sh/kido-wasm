use std::collections::HashMap;
use std::sync::atomic::Ordering;

use kido_arm64_core::{GicVersion, SystemBus};
use kido_devices::boot::{PCIE_ECAM_HIGH_BASE, PL011_BASE, PL031_BASE};
use kido_devices::memory::RAM_BASE;
use kido_devices::pci::{VIRTIO_COMMON_OFF, VIRTIO_NOTIFY_OFF};
use kido_devices::virtio::blk::{BlockBackend, BlockError, MemoryDisk, COW_BLOCK_SIZE};
use kido_devices::virtio::queue::{VRING_DESC_F_NEXT, VRING_DESC_F_WRITE};
use kido_devices::virtio::{
    VIRTIO_STATUS_ACKNOWLEDGE, VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK,
    VIRTIO_STATUS_FEATURES_OK,
};
use kido_devices::Machine;

use crate::disk_pack::{
    compress_chunk, ChunkCompression, ChunkFetcher, ChunkedDisk, ChunkedDiskCounters,
};
use crate::{
    inspect_snapshot_header, restore_snapshot, save_snapshot, SnapshotCompression, HEADER_LEN,
};

struct MemChunkFetcher {
    chunks: HashMap<u32, Vec<u8>>,
}

impl ChunkFetcher for MemChunkFetcher {
    fn fetch_chunk(&mut self, chunk_idx: u32, dst: &mut [u8]) -> Result<usize, BlockError> {
        let data = self.chunks.get(&chunk_idx).ok_or(BlockError::Io)?;
        if data.len() > dst.len() {
            return Err(BlockError::Io);
        }
        dst[..data.len()].copy_from_slice(data);
        Ok(data.len())
    }
}

fn build_populated_vm() -> (Machine, Vec<u8>) {
    let mut disk_img = vec![0u8; 64 * 1024];
    disk_img[0..12].copy_from_slice(b"BASE-SECTOR0");
    disk_img[4096..4108].copy_from_slice(b"BASE-SECTOR8");

    let mut vm = Machine::new_with_gic(4 * 1024 * 1024, 1_750_000_000, GicVersion::V3).unwrap();

    // Populate CPU, FP/SIMD, SysRegs, Timer, GIC, PL011, PL031, Guest RAM.
    for (i, reg) in vm.cpu.x.iter_mut().enumerate() {
        *reg = 0x1000_0000_0000_0000 + i as u64;
    }
    vm.cpu.sp_el0 = 0x7FFF_0000;
    vm.cpu.sp_el1 = 0xFFFF_8000_0010_0000;
    vm.cpu.pc = RAM_BASE + 0x20_0000;
    vm.cpu.pstate = 0x6000_03C5;
    for (i, reg) in vm.cpu.v.iter_mut().enumerate() {
        *reg = ((i as u128) << 64) | 0xDEAD_BEEF_CAFE_BABEu128;
    }
    vm.cpu.fpcr = 0x0300_0000;
    vm.cpu.fpsr = 0x0000_001F;
    vm.cpu.sys.sctlr_el1 = 0x30D0_0801;
    vm.cpu.sys.ttbr0_el1 = 0x0001_0000_4010_0000;
    vm.cpu.sys.ttbr1_el1 = 0x0002_0000_4020_0000;
    vm.cpu.sys.vbar_el1 = 0xFFFF_0000_0800_0000;
    vm.cpu.sys.tpidr_el0 = 0x1122_3344_5566_7788;
    vm.cpu.sys.tpidr_el1 = 0x8877_6655_4433_2211;
    vm.cpu.excl.valid = true;
    vm.cpu.excl.pa_granule = RAM_BASE + 0x4000;
    vm.cpu.insn_count = 12_345_678;
    vm.cpu.wfi_waiting = true;
    vm.cpu.timer.write_virt_cval(999_999);
    vm.cpu.timer.write_virt_ctl(1);
    vm.cpu.timer.write_phys_cval(555_555);
    vm.cpu.timer.write_phys_ctl(3);
    vm.cpu.timer.sync_to_gic(vm.cpu.insn_count, &mut vm.bus.gic);

    vm.bus.gic.write_dist(0x000, 4, 0x37);
    vm.bus.gic.write_dist(0x100, 4, 0xFFFF_0000);
    vm.bus.gic.write_icc_pmr(0xF0);
    vm.bus.gic.write_icc_igrpen0(1);
    vm.bus.gic.write_icc_igrpen1(1);

    vm.bus.mmio_write(PL011_BASE + 0x038, 4, (1 << 4) | (1 << 6));
    vm.push_console_input(b"hi");
    vm.bus.mmio_write(PL011_BASE, 4, b'#' as u64);
    vm.bus.mmio_write(PL031_BASE + 0x008, 4, 1_760_000_000);
    vm.bus.elapsed_secs = 77;

    // Write sparse RAM pages at page 0, page 3, and last page.
    vm.bus.ram.write_slice(RAM_BASE, b"PAGE0_MARKER").unwrap();
    vm.bus
        .ram
        .write_slice(RAM_BASE + 3 * 4096 + 128, b"PAGE3_DATA")
        .unwrap();
    vm.bus
        .ram
        .write_slice(RAM_BASE + 4 * 1024 * 1024 - 16, b"LAST_PAGE_MARKER")
        .unwrap();

    // Attach ChunkedDisk with a dirty CoW block and configure VirtIO-Blk over PCIe.
    let chunk_size = 16 * 1024;
    let mut chunks = HashMap::new();
    chunks.insert(
        0,
        compress_chunk(&disk_img[0..chunk_size], ChunkCompression::Deflate).unwrap(),
    );
    let counters = ChunkedDiskCounters::new();
    let mut c_disk = ChunkedDisk::new(
        MemChunkFetcher { chunks },
        disk_img.len() as u64,
        chunk_size,
        ChunkCompression::Deflate,
        vec![0b0001u8],
        counters,
    )
    .unwrap();
    // Create a dirty CoW write on block 1 (offset 4096).
    c_disk.write_at(4096, b"DIRTY-COW-WRITE!").unwrap();
    vm.attach_blk(Box::new(c_disk)).unwrap();

    let ecam_slot1 = PCIE_ECAM_HIGH_BASE + (1u64 << 15);
    let bar0: u64 = 0x1000_0000;
    vm.bus.mmio_write(ecam_slot1 + 0x10, 4, bar0);
    vm.bus.mmio_write(ecam_slot1 + 0x04, 2, 0x0006);
    let common = bar0 + VIRTIO_COMMON_OFF as u64;
    vm.bus.mmio_write(
        common + 0x14,
        1,
        (VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER) as u64,
    );
    vm.bus.mmio_write(common + 0x08, 4, 1);
    vm.bus.mmio_write(common + 0x0c, 4, 1);
    vm.bus.mmio_write(
        common + 0x14,
        1,
        (VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK) as u64,
    );
    let desc = RAM_BASE + 0x1_0000;
    let avail = RAM_BASE + 0x1_1000;
    let used = RAM_BASE + 0x1_2000;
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

    (vm, disk_img)
}

#[test]
fn snapshot_roundtrip_all_compressions_and_dirty_cow_blocks() {
    let (vm, base_disk) = build_populated_vm();
    let expected_state = vm.snapshot_state().unwrap();

    for comp in [
        SnapshotCompression::Raw,
        SnapshotCompression::Lz4,
        SnapshotCompression::Deflate,
    ] {
        let (bytes, stats) = save_snapshot(&vm, comp).unwrap();
        assert_eq!(stats.total_pages, 1024);
        // Only 3 non-zero RAM pages written out of 1024!
        assert_eq!(stats.present_pages, 3);
        assert_eq!(stats.dirty_disk_blocks, 1);

        let hdr = inspect_snapshot_header(&bytes).unwrap();
        assert_eq!(hdr.compression, comp);
        assert_eq!(hdr.ram_size, 4 * 1024 * 1024);

        // Restore onto a brand-new base disk (without the dirty CoW block pre-applied).
        let fresh_disk = MemoryDisk::new(base_disk.clone(), false);
        let (mut restored, _) = restore_snapshot(&bytes, vec![Box::new(fresh_disk)]).unwrap();

        let restored_state = restored.snapshot_state().unwrap();
        assert_eq!(restored_state.cpu, expected_state.cpu);
        assert_eq!(restored_state.gic, expected_state.gic);
        assert_eq!(restored_state.pl011, expected_state.pl011);
        assert_eq!(restored_state.pl031, expected_state.pl031);
        assert_eq!(restored_state.elapsed_secs, expected_state.elapsed_secs);
        assert_eq!(restored_state.ecam, expected_state.ecam);
        assert_eq!(restored.bus.ram.as_slice(), vm.bus.ram.as_slice());

        // Issue a VirtIO-Blk read for sector 8 (offset 4096) on the restored VM
        // and verify it sees the snapshotted dirty CoW block!
        let desc = RAM_BASE + 0x1_0000;
        let avail = RAM_BASE + 0x1_1000;
        let hdr_gpa = RAM_BASE + 0x1_5000;
        let dst_gpa = RAM_BASE + 0x1_6000;
        let status_gpa = RAM_BASE + 0x1_5100;

        let mut req = [0u8; 16];
        req[8..16].copy_from_slice(&8u64.to_le_bytes()); // sector 8 = offset 4096
        restored.bus.ram.write_slice(hdr_gpa, &req).unwrap();
        restored.bus.ram.write_u8(status_gpa, 0xFF).unwrap();

        let mut write_desc = |idx: u16, addr: u64, len: u32, flags: u16, next: u16| {
            let mut raw = [0u8; 16];
            raw[0..8].copy_from_slice(&addr.to_le_bytes());
            raw[8..12].copy_from_slice(&len.to_le_bytes());
            raw[12..14].copy_from_slice(&flags.to_le_bytes());
            raw[14..16].copy_from_slice(&next.to_le_bytes());
            restored
                .bus
                .ram
                .write_slice(desc + (idx as u64) * 16, &raw)
                .unwrap();
        };
        write_desc(0, hdr_gpa, 16, VRING_DESC_F_NEXT, 1);
        write_desc(1, dst_gpa, 512, VRING_DESC_F_NEXT | VRING_DESC_F_WRITE, 2);
        write_desc(2, status_gpa, 1, VRING_DESC_F_WRITE, 0);
        restored.bus.ram.store_u16_le(avail + 4, 0).unwrap();
        restored.bus.ram.store_u16_le(avail + 2, 1).unwrap();

        restored
            .bus
            .mmio_write(0x1000_0000 + VIRTIO_NOTIFY_OFF as u64, 2, 0);
        assert_eq!(restored.bus.ram.read_u8(status_gpa).unwrap(), 0);
        let mut got = [0u8; 16];
        restored.bus.ram.read_slice(dst_gpa, &mut got).unwrap();
        assert_eq!(&got, b"DIRTY-COW-WRITE!");
    }
}

#[test]
fn snapshot_rejects_corrupted_truncated_and_malformed_inputs() {
    let (vm, base_disk) = build_populated_vm();
    let (valid, _) = save_snapshot(&vm, SnapshotCompression::Deflate).unwrap();

    // 1. Too short
    assert!(restore_snapshot(&valid[..10], vec![]).is_err());

    // 2. Bad magic
    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    assert!(restore_snapshot(&bad_magic, vec![]).is_err());

    // 3. Bad version
    let mut bad_ver = valid.clone();
    bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
    assert!(restore_snapshot(&bad_ver, vec![]).is_err());

    // 4. Bit flip in compressed payload -> compressed CRC mismatch
    let mut flipped = valid.clone();
    flipped[HEADER_LEN + 5] ^= 0xFF;
    assert!(
        restore_snapshot(&flipped, vec![Box::new(MemoryDisk::new(base_disk.clone(), false))])
            .is_err()
    );

    // 5. Truncated payload -> compressed_len mismatch
    let truncated = &valid[..valid.len() - 4];
    assert!(restore_snapshot(
        truncated,
        vec![Box::new(MemoryDisk::new(base_disk.clone(), false))]
    )
    .is_err());

    // 6. Missing block backend
    assert!(restore_snapshot(&valid, vec![]).is_err());

    // 7. Wrong uncompressed_len in header (with recomputed compressed CRC) -> rejected
    let mut bad_uncomp = valid.clone();
    bad_uncomp[32..40].copy_from_slice(&128u64.to_le_bytes());
    assert!(restore_snapshot(
        &bad_uncomp,
        vec![Box::new(MemoryDisk::new(base_disk.clone(), false))]
    )
    .is_err());

    // 8. Oversized RAM header rejected before allocation
    let mut huge_ram = valid.clone();
    huge_ram[24..32].copy_from_slice(&(8u64 * 1024 * 1024 * 1024).to_le_bytes());
    assert!(restore_snapshot(&huge_ram, vec![]).is_err());

    // 9. Crafted raw snapshot claiming huge dirty_count rejected before allocation (H1)
    let (mut raw_snap, _) = save_snapshot(&vm, SnapshotCompression::Raw).unwrap();
    // Locate the single dirty block count (= 1u32 LE) right after disk_id "kido-blk0"
    let needle = b"kido-blk0\0\0\0\0\0\0\0\0\0\0\0";
    let id_pos = raw_snap
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("disk_id found in raw snapshot");
    let dirty_cnt_off = id_pos + 20;
    raw_snap[dirty_cnt_off..dirty_cnt_off + 4].copy_from_slice(&100_000u32.to_le_bytes());
    let mut c_hash = crc32fast::Hasher::new();
    c_hash.update(&raw_snap[HEADER_LEN..]);
    let new_crc = c_hash.finalize();
    raw_snap[48..52].copy_from_slice(&new_crc.to_le_bytes());
    raw_snap[52..56].copy_from_slice(&new_crc.to_le_bytes());
    assert!(restore_snapshot(
        &raw_snap,
        vec![Box::new(MemoryDisk::new(base_disk, false))]
    )
    .is_err());
}

#[test]
fn chunked_disk_skips_zero_chunks_and_caches_and_restores_dirty_blocks() {
    let chunk_size = 16 * 1024;
    let mut chunk1 = vec![0u8; chunk_size];
    chunk1[512..524].copy_from_slice(b"HELLO-CHUNK1");

    let mut chunks = HashMap::new();
    chunks.insert(1, compress_chunk(&chunk1, ChunkCompression::Lz4).unwrap());

    let counters = ChunkedDiskCounters::new();
    let mut disk = ChunkedDisk::new(
        MemChunkFetcher { chunks },
        64 * 1024,
        chunk_size,
        ChunkCompression::Lz4,
        vec![0b0010u8], // only chunk 1 present
        counters.clone(),
    )
    .unwrap();

    // Reading chunk 0 (absent) returns zeros without fetching!
    let mut buf = [0xAAu8; 512];
    disk.read_at(0, &mut buf).unwrap();
    assert!(buf.iter().all(|&b| b == 0));
    assert_eq!(counters.fetched_chunks.load(Ordering::Relaxed), 0);
    assert_eq!(counters.zero_reads.load(Ordering::Relaxed), 1);

    // Reading chunk 1 fetches once, second read hits cache!
    let mut got = [0u8; 12];
    disk.read_at(chunk_size as u64 + 512, &mut got).unwrap();
    assert_eq!(&got, b"HELLO-CHUNK1");
    assert_eq!(counters.fetched_chunks.load(Ordering::Relaxed), 1);

    disk.read_at(chunk_size as u64 + 512, &mut got).unwrap();
    assert_eq!(counters.fetched_chunks.load(Ordering::Relaxed), 1);
    assert_eq!(counters.cache_hits.load(Ordering::Relaxed), 1);

    // Dirty block restore directly injects CoW block without fetching absent chunk 2.
    let mut dirty_page = [0u8; COW_BLOCK_SIZE];
    dirty_page[0..9].copy_from_slice(b"DIRTY-BLK");
    disk.restore_dirty_blocks(&[(8, dirty_page)]).unwrap();
    let mut out = [0u8; 9];
    disk.read_at(8 * COW_BLOCK_SIZE as u64, &mut out).unwrap();
    assert_eq!(&out, b"DIRTY-BLK");
    assert_eq!(counters.fetched_chunks.load(Ordering::Relaxed), 1);
    assert_eq!(counters.dirty_blocks.load(Ordering::Relaxed), 1);
}

#[test]
fn snapshot_roundtrip_with_virtio_net_slot2() {
    use kido_virtio_net::{VirtioNet, DEFAULT_GUEST_MAC, DEFAULT_NET_PCI_SLOT};

    let (mut vm, base_disk) = build_populated_vm();
    let net_slot = vm
        .attach_virtio_device(DEFAULT_NET_PCI_SLOT, Box::new(VirtioNet::new(DEFAULT_GUEST_MAC)))
        .unwrap();
    assert_eq!(net_slot, 2);

    // Configure VirtIO-Net PCI BAR0 & RX/TX virtqueues at slot 2.
    let ecam_slot2 = PCIE_ECAM_HIGH_BASE + (2u64 << 15);
    assert_eq!(vm.bus.mmio_read(ecam_slot2, 4), 0x1041_1af4);
    let bar0: u64 = 0x1000_4000;
    vm.bus.mmio_write(ecam_slot2 + 0x10, 4, bar0);
    vm.bus.mmio_write(ecam_slot2 + 0x04, 2, 0x0006);
    let common = bar0 + VIRTIO_COMMON_OFF as u64;
    vm.bus.mmio_write(
        common + 0x14,
        1,
        (VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER) as u64,
    );
    vm.bus.mmio_write(common + 0x08, 4, 1);
    vm.bus.mmio_write(common + 0x0c, 4, 1);
    vm.bus.mmio_write(
        common + 0x14,
        1,
        (VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK) as u64,
    );
    for q in 0u64..2 {
        let base = RAM_BASE + 0x2_0000 + q * 0x4000;
        vm.bus.mmio_write(common + 0x16, 2, q);
        vm.bus.mmio_write(common + 0x20, 8, base);
        vm.bus.mmio_write(common + 0x28, 8, base + 0x1000);
        vm.bus.mmio_write(common + 0x30, 8, base + 0x2000);
        vm.bus.mmio_write(common + 0x18, 2, 16);
        vm.bus.mmio_write(common + 0x1c, 2, 1);
    }
    vm.bus.mmio_write(
        common + 0x14,
        1,
        (VIRTIO_STATUS_ACKNOWLEDGE
            | VIRTIO_STATUS_DRIVER
            | VIRTIO_STATUS_FEATURES_OK
            | VIRTIO_STATUS_DRIVER_OK) as u64,
    );

    let expected_state = vm.snapshot_state().unwrap();
    let (bytes, _) = save_snapshot(&vm, SnapshotCompression::Deflate).unwrap();
    let fresh_disk = MemoryDisk::new(base_disk, false);
    let (mut restored, _) = restore_snapshot(&bytes, vec![Box::new(fresh_disk)]).unwrap();
    let restored_pci = restored.snapshot_state().unwrap().pci;
    assert_eq!(restored_pci.slots.len(), 2);
    assert_eq!(restored_pci.slots[1], expected_state.pci.slots[1]);
    // Verify PCI device ID 0x1041 is live at slot 2 and MAC config reads back intact.
    assert_eq!(restored.bus.mmio_read(ecam_slot2, 4), 0x1041_1af4);
    let mac_lo = restored.bus.mmio_read(bar0 + 0x2000, 4) as u32;
    let mac_hi = restored.bus.mmio_read(bar0 + 0x2004, 2) as u16;
    let mut got_mac = [0u8; 6];
    got_mac[0..4].copy_from_slice(&mac_lo.to_le_bytes());
    got_mac[4..6].copy_from_slice(&mac_hi.to_le_bytes());
    assert_eq!(got_mac, DEFAULT_GUEST_MAC);
}
