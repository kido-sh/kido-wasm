use std::collections::HashMap;
use std::sync::atomic::Ordering;

use kido_arm64_core::{GicVersion, SystemBus};
use kido_devices::boot::{PCIE_ECAM_HIGH_BASE, PL011_BASE, PL031_BASE};
use kido_devices::memory::RAM_BASE;
use kido_devices::pci::{VIRTIO_COMMON_OFF, VIRTIO_NOTIFY_MULT, VIRTIO_NOTIFY_OFF};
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
    inspect_snapshot_header, restore_smp_snapshot, restore_snapshot, save_smp_snapshot,
    save_snapshot, SnapshotCompression, HEADER_LEN, SNAPSHOT_VERSION, SNAPSHOT_VERSION_V2,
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
        SnapshotCompression::Zstd,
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

    // 9. Crafted raw snapshot claiming huge dirty_count rejected before allocation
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

fn ipv4_checksum(data: &[u8]) -> u16 {
    let mut sum: u32 = 0;
    let mut i = 0;
    while i + 1 < data.len() {
        sum += u16::from_be_bytes([data[i], data[i + 1]]) as u32;
        i += 2;
    }
    if i < data.len() {
        sum += (data[i] as u32) << 8;
    }
    while (sum >> 16) != 0 {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    !(sum as u16)
}

fn tcp_checksum(src: [u8; 4], dst: [u8; 4], tcp: &[u8]) -> u16 {
    let mut sum: u32 = 0;
    sum += u16::from_be_bytes([src[0], src[1]]) as u32;
    sum += u16::from_be_bytes([src[2], src[3]]) as u32;
    sum += u16::from_be_bytes([dst[0], dst[1]]) as u32;
    sum += u16::from_be_bytes([dst[2], dst[3]]) as u32;
    sum += 6u32; // IPPROTO_TCP
    sum += tcp.len() as u32;
    let mut i = 0;
    while i + 1 < tcp.len() {
        sum += u16::from_be_bytes([tcp[i], tcp[i + 1]]) as u32;
        i += 2;
    }
    if i < tcp.len() {
        sum += (tcp[i] as u32) << 8;
    }
    while (sum >> 16) != 0 {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    !(sum as u16)
}

fn build_guest_tcp_syn_frame(
    guest_mac: [u8; 6],
    router_mac: [u8; 6],
    src_ip: [u8; 4],
    src_port: u16,
    dst_ip: [u8; 4],
    dst_port: u16,
) -> Vec<u8> {
    let mut frame = vec![0u8; 14 + 20 + 20];
    frame[0..6].copy_from_slice(&router_mac);
    frame[6..12].copy_from_slice(&guest_mac);
    frame[12..14].copy_from_slice(&0x0800u16.to_be_bytes());

    let ip = &mut frame[14..34];
    ip[0] = 0x45;
    ip[2..4].copy_from_slice(&40u16.to_be_bytes());
    ip[4..6].copy_from_slice(&1u16.to_be_bytes());
    ip[8] = 64;
    ip[9] = 6;
    ip[12..16].copy_from_slice(&src_ip);
    ip[16..20].copy_from_slice(&dst_ip);
    let ip_cksum = ipv4_checksum(ip);
    ip[10..12].copy_from_slice(&ip_cksum.to_be_bytes());

    let tcp = &mut frame[34..54];
    tcp[0..2].copy_from_slice(&src_port.to_be_bytes());
    tcp[2..4].copy_from_slice(&dst_port.to_be_bytes());
    tcp[4..8].copy_from_slice(&1000u32.to_be_bytes());
    tcp[12] = 0x50;
    tcp[13] = 0x02; // SYN
    tcp[14..16].copy_from_slice(&65535u16.to_be_bytes());
    let t_cksum = tcp_checksum(src_ip, dst_ip, tcp);
    tcp[16..18].copy_from_slice(&t_cksum.to_be_bytes());
    frame
}

fn blk_io_sector(vm: &mut Machine, avail_idx: &mut u16, is_write: bool, sector: u64, data: &mut [u8; 512]) {
    let desc = RAM_BASE + 0x1_0000;
    let avail = RAM_BASE + 0x1_1000;
    let hdr_gpa = RAM_BASE + 0x1_5000;
    let buf_gpa = RAM_BASE + 0x1_6000;
    let status_gpa = RAM_BASE + 0x1_5100;

    let mut req = [0u8; 16];
    req[0..4].copy_from_slice(&(if is_write { 1u32 } else { 0u32 }).to_le_bytes());
    req[8..16].copy_from_slice(&sector.to_le_bytes());
    vm.bus.ram.write_slice(hdr_gpa, &req).unwrap();
    if is_write {
        vm.bus.ram.write_slice(buf_gpa, data).unwrap();
    } else {
        vm.bus.ram.zero_range(buf_gpa, 512).unwrap();
    }
    vm.bus.ram.write_u8(status_gpa, 0xFF).unwrap();

    let mut write_desc = |idx: u16, addr: u64, len: u32, flags: u16, next: u16| {
        let mut raw = [0u8; 16];
        raw[0..8].copy_from_slice(&addr.to_le_bytes());
        raw[8..12].copy_from_slice(&len.to_le_bytes());
        raw[12..14].copy_from_slice(&flags.to_le_bytes());
        raw[14..16].copy_from_slice(&next.to_le_bytes());
        vm.bus
            .ram
            .write_slice(desc + (idx as u64) * 16, &raw)
            .unwrap();
    };
    let data_flags = if is_write {
        VRING_DESC_F_NEXT
    } else {
        VRING_DESC_F_NEXT | VRING_DESC_F_WRITE
    };
    write_desc(0, hdr_gpa, 16, VRING_DESC_F_NEXT, 1);
    write_desc(1, buf_gpa, 512, data_flags, 2);
    write_desc(2, status_gpa, 1, VRING_DESC_F_WRITE, 0);

    let ring_slot = (*avail_idx as u64) % 16;
    vm.bus
        .ram
        .store_u16_le(avail + 4 + ring_slot * 2, 0)
        .unwrap();
    *avail_idx = avail_idx.wrapping_add(1);
    vm.bus.ram.store_u16_le(avail + 2, *avail_idx).unwrap();
    vm.bus
        .mmio_write(0x1000_0000 + VIRTIO_NOTIFY_OFF as u64, 2, 0);
    assert_eq!(vm.bus.ram.read_u8(status_gpa).unwrap(), 0);
    if !is_write {
        vm.bus.ram.read_slice(buf_gpa, data).unwrap();
    }
}

fn net_send_tx_frame(vm: &mut Machine, tx_avail: &mut u16, eth_frame: &[u8]) {
    let tx_desc = RAM_BASE + 0x2_4000;
    let tx_avail_gpa = RAM_BASE + 0x2_5000;
    let pkt_gpa = RAM_BASE + 0x3_0000;

    let mut buf = vec![0u8; 12 + eth_frame.len()];
    buf[12..].copy_from_slice(eth_frame);
    vm.bus.ram.write_slice(pkt_gpa, &buf).unwrap();

    let mut d = [0u8; 16];
    d[0..8].copy_from_slice(&pkt_gpa.to_le_bytes());
    d[8..12].copy_from_slice(&(buf.len() as u32).to_le_bytes());
    vm.bus.ram.write_slice(tx_desc, &d).unwrap();

    let ring_slot = (*tx_avail as u64) % 16;
    vm.bus
        .ram
        .store_u16_le(tx_avail_gpa + 4 + ring_slot * 2, 0)
        .unwrap();
    *tx_avail = tx_avail.wrapping_add(1);
    vm.bus
        .ram
        .store_u16_le(tx_avail_gpa + 2, *tx_avail)
        .unwrap();
    vm.bus
        .mmio_write(0x1000_4000 + (VIRTIO_NOTIFY_OFF + VIRTIO_NOTIFY_MULT) as u64, 2, 1);
}

fn setup_net_slot2(vm: &mut Machine) {
    use kido_virtio_net::{VirtioNet, DEFAULT_GUEST_MAC, DEFAULT_NET_PCI_SLOT};

    vm.attach_virtio_device(DEFAULT_NET_PCI_SLOT, Box::new(VirtioNet::new(DEFAULT_GUEST_MAC)))
        .unwrap();
    let ecam_slot2 = PCIE_ECAM_HIGH_BASE + (2u64 << 15);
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
}

#[test]
fn live_snapshot_rollback_reverts_ram_dirty_disk_and_resets_net_streams() {
    use kido_virtio_net::{DEFAULT_GUEST_MAC, GUEST_IP, LOCAL_MIRROR_IP, LOCAL_MIRROR_PORT, ROUTER_MAC};

    let (mut vm, base_disk) = build_populated_vm();
    setup_net_slot2(&mut vm);

    // Activate Wisp on VM 1 and open a real TCP proxy session to 10.0.2.2:8080.
    vm.set_wisp_connected(true);
    let mut cont0 = [0u8; 9];
    cont0[0] = 0x03; // WISP_PKT_CONTINUE
    cont0[5..9].copy_from_slice(&32u32.to_le_bytes());
    vm.push_wisp_rx_frame(&cont0);

    let mut tx_avail = 0u16;
    let syn1 = build_guest_tcp_syn_frame(
        DEFAULT_GUEST_MAC,
        ROUTER_MAC,
        GUEST_IP.octets(),
        42001,
        LOCAL_MIRROR_IP.octets(),
        LOCAL_MIRROR_PORT,
    );
    net_send_tx_frame(&mut vm, &mut tx_avail, &syn1);
    let connect_frame = vm.drain_wisp_tx_frame().expect("expected Wisp CONNECT");
    assert_eq!(connect_frame[0], 0x01);
    let stream_id = u32::from_le_bytes(connect_frame[1..5].try_into().unwrap());
    assert!(vm.wisp_stream_rx_room(stream_id).is_some());

    // Write checkpoint data to RAM and dirty disk sector 8.
    let mut blk_avail = 0u16;
    let mut sec_buf = [0u8; 512];
    sec_buf[0..13].copy_from_slice(b"CHECKPOINT_V1");
    blk_io_sector(&mut vm, &mut blk_avail, true, 8, &mut sec_buf);
    vm.bus.ram.write_slice(RAM_BASE + 0x8000, b"RAM_CHECKPOINT_V1").unwrap();
    vm.cpu.x[0] = 0x1111_2222_3333_4444;

    // Capture live LZ4 snapshot.
    let (checkpoint_bytes, _stats) = save_snapshot(&vm, SnapshotCompression::Lz4).unwrap();

    // Mutate VM 1 RAM, CPU, sector 8, and a new dirty sector 16.
    let mut mut_buf = [0u8; 512];
    mut_buf[0..10].copy_from_slice(b"MUTATED_V2");
    blk_io_sector(&mut vm, &mut blk_avail, true, 8, &mut mut_buf);
    let mut extra_buf = [0u8; 512];
    extra_buf[0..11].copy_from_slice(b"EXTRA_DIRTY");
    blk_io_sector(&mut vm, &mut blk_avail, true, 16, &mut extra_buf);
    vm.bus.ram.write_slice(RAM_BASE + 0x8000, b"RAM_MUTATED_V2___").unwrap();
    vm.cpu.x[0] = 0xDEAD_BEEF_DEAD_BEEF;

    // Roll back from checkpoint onto a fresh base disk.
    let (mut restored, _) = restore_snapshot(
        &checkpoint_bytes,
        vec![Box::new(MemoryDisk::new(base_disk, false))],
    )
    .unwrap();

    // Verify exact rollback of CPU, RAM, and dirty disk blocks.
    assert_eq!(restored.cpu.x[0], 0x1111_2222_3333_4444);
    let mut ram_got = [0u8; 17];
    restored.bus.ram.read_slice(RAM_BASE + 0x8000, &mut ram_got).unwrap();
    assert_eq!(&ram_got, b"RAM_CHECKPOINT_V1");

    let mut restored_avail = blk_avail;
    let mut read_sec8 = [0u8; 512];
    blk_io_sector(&mut restored, &mut restored_avail, false, 8, &mut read_sec8);
    assert_eq!(&read_sec8[0..13], b"CHECKPOINT_V1");

    let mut read_sec16 = [0u8; 512];
    blk_io_sector(&mut restored, &mut restored_avail, false, 16, &mut read_sec16);
    assert!(read_sec16.iter().all(|&b| b == 0));

    // Verify stale Wisp stream handle from VM 1 was reset cleanly, and new connections work.
    assert!(restored.wisp_stream_rx_room(stream_id).is_none());
    restored.set_wisp_connected(true);
    restored.push_wisp_rx_frame(&cont0);
    let mut restored_tx = tx_avail;
    let syn2 = build_guest_tcp_syn_frame(
        DEFAULT_GUEST_MAC,
        ROUTER_MAC,
        GUEST_IP.octets(),
        42002,
        LOCAL_MIRROR_IP.octets(),
        LOCAL_MIRROR_PORT,
    );
    net_send_tx_frame(&mut restored, &mut restored_tx, &syn2);
    let new_connect = restored
        .drain_wisp_tx_frame()
        .expect("restored VM should open fresh Wisp stream");
    assert_eq!(new_connect[0], 0x01);
}

#[test]
fn live_snapshot_fork_isolates_vm1_and_vm2_ram_disk_and_net() {
    use kido_virtio_net::{DEFAULT_GUEST_MAC, GUEST_IP, LOCAL_MIRROR_IP, LOCAL_MIRROR_PORT, ROUTER_MAC};

    let (mut vm1, base_disk) = build_populated_vm();
    setup_net_slot2(&mut vm1);

    vm1.set_wisp_connected(true);
    let mut cont0 = [0u8; 9];
    cont0[0] = 0x03;
    cont0[5..9].copy_from_slice(&32u32.to_le_bytes());
    vm1.push_wisp_rx_frame(&cont0);

    let mut tx1 = 0u16;
    let syn1 = build_guest_tcp_syn_frame(
        DEFAULT_GUEST_MAC,
        ROUTER_MAC,
        GUEST_IP.octets(),
        43001,
        LOCAL_MIRROR_IP.octets(),
        LOCAL_MIRROR_PORT,
    );
    net_send_tx_frame(&mut vm1, &mut tx1, &syn1);
    let f1 = vm1.drain_wisp_tx_frame().unwrap();
    let vm1_stream = u32::from_le_bytes(f1[1..5].try_into().unwrap());
    assert!(vm1.wisp_stream_rx_room(vm1_stream).is_some());

    let mut blk1 = 0u16;
    let mut shared_sec = [0u8; 512];
    shared_sec[0..14].copy_from_slice(b"SHARED_FORK_V1");
    blk_io_sector(&mut vm1, &mut blk1, true, 8, &mut shared_sec);
    vm1.bus.ram.write_slice(RAM_BASE + 0x9000, b"RAM_SHARED_V1").unwrap();

    // Fork VM 1 live state into an independent VM 2 instance.
    let (fork_blob, _) = save_snapshot(&vm1, SnapshotCompression::Lz4).unwrap();
    let (mut vm2, _) = restore_snapshot(
        &fork_blob,
        vec![Box::new(MemoryDisk::new(base_disk, false))],
    )
    .unwrap();
    let mut blk2 = blk1;
    let mut tx2 = tx1;

    // VM 2 inherits RAM and dirty disk, and has zero leaked TCP/Wisp stream handles from VM 1.
    let mut vm2_ram = [0u8; 13];
    vm2.bus.ram.read_slice(RAM_BASE + 0x9000, &mut vm2_ram).unwrap();
    assert_eq!(&vm2_ram, b"RAM_SHARED_V1");
    let mut vm2_sec = [0u8; 512];
    blk_io_sector(&mut vm2, &mut blk2, false, 8, &mut vm2_sec);
    assert_eq!(&vm2_sec[0..14], b"SHARED_FORK_V1");
    assert!(vm2.wisp_stream_rx_room(vm1_stream).is_none());

    // Diverge VM 1 and VM 2 independently.
    let mut vm1_new = [0u8; 512];
    vm1_new[0..11].copy_from_slice(b"ONLY_IN_VM1");
    blk_io_sector(&mut vm1, &mut blk1, true, 8, &mut vm1_new);
    vm1.bus.ram.write_slice(RAM_BASE + 0x9000, b"RAM_ONLY_VM1!").unwrap();

    let mut vm2_new = [0u8; 512];
    vm2_new[0..11].copy_from_slice(b"ONLY_IN_VM2");
    blk_io_sector(&mut vm2, &mut blk2, true, 8, &mut vm2_new);
    vm2.bus.ram.write_slice(RAM_BASE + 0x9000, b"RAM_ONLY_VM2!").unwrap();

    // Verify complete RAM and disk isolation.
    let mut check_ram1 = [0u8; 13];
    let mut check_ram2 = [0u8; 13];
    vm1.bus.ram.read_slice(RAM_BASE + 0x9000, &mut check_ram1).unwrap();
    vm2.bus.ram.read_slice(RAM_BASE + 0x9000, &mut check_ram2).unwrap();
    assert_eq!(&check_ram1, b"RAM_ONLY_VM1!");
    assert_eq!(&check_ram2, b"RAM_ONLY_VM2!");

    let mut check_sec1 = [0u8; 512];
    let mut check_sec2 = [0u8; 512];
    blk_io_sector(&mut vm1, &mut blk1, false, 8, &mut check_sec1);
    blk_io_sector(&mut vm2, &mut blk2, false, 8, &mut check_sec2);
    assert_eq!(&check_sec1[0..11], b"ONLY_IN_VM1");
    assert_eq!(&check_sec2[0..11], b"ONLY_IN_VM2");

    // Verify VM 2 can independently open Wisp streams while VM 1 retains its existing stream.
    vm2.set_wisp_connected(true);
    vm2.push_wisp_rx_frame(&cont0);
    let syn2 = build_guest_tcp_syn_frame(
        DEFAULT_GUEST_MAC,
        ROUTER_MAC,
        GUEST_IP.octets(),
        43002,
        LOCAL_MIRROR_IP.octets(),
        LOCAL_MIRROR_PORT,
    );
    net_send_tx_frame(&mut vm2, &mut tx2, &syn2);
    let f2 = vm2.drain_wisp_tx_frame().expect("VM 2 should emit Wisp CONNECT");
    assert_eq!(f2[0], 0x01);
    assert!(vm1.wisp_stream_rx_room(vm1_stream).is_some());
}


#[test]
fn snapshot_v2_roundtrip_16_vcpus_and_v1_compat() {
    use kido_arm64_core::{VCPU_STATE_OFF, VCPU_STATE_RUNNING, VCPU_STATE_WFI};
    use kido_devices::SmpMachine;

    let smp = SmpMachine::new(16, 4 * 1024 * 1024, 1_750_000_000).unwrap();
    let base_disk = vec![0x22u8; 64 * 1024];
    smp.attach_blk(Box::new(MemoryDisk::new(base_disk.clone(), false)))
        .unwrap();

    // Populate distinct state on all 16 vCPUs + GICv3 redistributors + shared clock/TLB epoch.
    smp.shared.clock.reset_to(12_345_678);
    smp.shared
        .tlb_global_epoch
        .store(42, std::sync::atomic::Ordering::Release);
    smp.shared
        .gic
        .write_dist(0, 0x000, 4, 0x13); // ARE | ENGRP0 | ENGRP1
    smp.shared
        .gic
        .write_dist(0, 0x6000 + 35 * 8, 8, 7); // Route SPI 35 to vCPU 7
    for i in 0..16usize {
        let mut slot = smp.vcpus[i].lock().unwrap();
        slot.cpu.pc = RAM_BASE + 0x1000 + (i as u64) * 0x100;
        slot.cpu.x[0] = 0x1000 + i as u64;
        slot.cpu.x[1] = 0xDEAD_0000 | (i as u64);
        slot.cpu.sys.mpidr_el1 = 0x8000_0000 | (i as u64);
        slot.cpu.insn_count = 1000 * (i as u64 + 1);
        slot.bus.cpu_if.pmr = 0xF0;
        slot.bus.cpu_if.cpu_ctlr = 0xB;
        let state = match i {
            0..=7 => VCPU_STATE_RUNNING,
            8..=11 => VCPU_STATE_WFI,
            _ => VCPU_STATE_OFF,
        };
        smp.shared.vcpus[i]
            .state
            .store(state, std::sync::atomic::Ordering::Release);
        smp.shared
            .gic
            .write_redist((i as u64) * 0x20000 + 0x10100, 4, (1 << 27) | (1 << 0));
    }

    let expected = smp.snapshot_state().unwrap();
    for comp in [
        SnapshotCompression::Raw,
        SnapshotCompression::Lz4,
        SnapshotCompression::Deflate,
        SnapshotCompression::Zstd,
    ] {
        let (bytes, _stats) = save_smp_snapshot(&smp, comp).unwrap();
        let hdr = inspect_snapshot_header(&bytes).unwrap();
        assert_eq!(hdr.version, SNAPSHOT_VERSION_V2);
        assert_eq!(hdr.compression, comp);

        let (restored, rhdr) = restore_smp_snapshot(
            &bytes,
            16,
            vec![Box::new(MemoryDisk::new(base_disk.clone(), false))],
        )
        .unwrap();
        assert_eq!(rhdr.version, SNAPSHOT_VERSION_V2);
        assert_eq!(restored.num_vcpus, 16);
        let got = restored.snapshot_state().unwrap();
        assert_eq!(got.num_vcpus, 16);
        assert_eq!(got.tlb_global_epoch, 42);
        assert_eq!(got.vcpus, expected.vcpus);
        assert_eq!(got.gic_dist, expected.gic_dist);
        assert_eq!(got.gic_redists, expected.gic_redists);
    }

    // Backwards compatibility: restore a v1 single-vCPU snapshot into a 4-vCPU SmpMachine.
    let (v1_vm, v1_disk) = build_populated_vm();
    let v1_expected = v1_vm.snapshot_state().unwrap();
    let (v1_bytes, _) = save_snapshot(&v1_vm, SnapshotCompression::Lz4).unwrap();
    let (upgraded, uhdr) = restore_smp_snapshot(
        &v1_bytes,
        4,
        vec![Box::new(MemoryDisk::new(v1_disk, false))],
    )
    .unwrap();
    assert_eq!(uhdr.version, SNAPSHOT_VERSION);
    assert_eq!(upgraded.num_vcpus, 4);
    let up_state = upgraded.snapshot_state().unwrap();
    assert_eq!(up_state.vcpus[0].cpu.pc, v1_expected.cpu.pc);
    assert_eq!(up_state.vcpus[0].cpu.x, v1_expected.cpu.x);
    for vcpu in up_state.vcpus.iter().take(4).skip(1) {
        assert_eq!(vcpu.online_state, VCPU_STATE_OFF as u8);
    }
}

#[test]
fn chunked_snapshot_buf_multi_slab_crc_and_flatten() {
    use std::io::Write;
    let mut buf = crate::ChunkedSnapshotBuf::new_with_header_placeholder().unwrap();
    let payload_len: usize = 5 * 1024 * 1024 + 137;
    let payload: Vec<u8> = (0..payload_len)
        .map(|i: usize| ((i.wrapping_mul(31) ^ (i >> 7)) & 0xff) as u8)
        .collect();
    // Write in irregular slices crossing 2 MiB slab boundaries.
    let mut off = 0;
    let mut step = 131_073;
    while off < payload.len() {
        let end = (off + step).min(payload.len());
        buf.write_all(&payload[off..end]).unwrap();
        off = end;
        step = (step + 65_537) % 700_000 + 1024;
    }
    assert!(buf.chunks().len() >= 3);
    assert_eq!(buf.payload_len(), payload.len());
    assert_eq!(buf.total_len(), HEADER_LEN + payload.len());

    let mut expected_crc = crc32fast::Hasher::new();
    expected_crc.update(&payload);
    assert_eq!(buf.payload_crc32(), expected_crc.finalize());

    let mut hdr = [0u8; HEADER_LEN];
    hdr[0..4].copy_from_slice(&crate::SNAPSHOT_MAGIC);
    hdr[4..8].copy_from_slice(&SNAPSHOT_VERSION_V2.to_le_bytes());
    buf.write_header(&hdr);

    let flat = buf.into_vec().unwrap();
    assert_eq!(flat.len(), HEADER_LEN + payload.len());
    assert_eq!(&flat[..HEADER_LEN], &hdr);
    assert_eq!(&flat[HEADER_LEN..], &payload[..]);
}

#[test]
fn smp_restore_reuses_guest_ram_in_place_and_zeroes_absent_pages() {
    use kido_devices::SmpMachine;

    let ram_size = 4 * 1024 * 1024;
    let mut vm_a = SmpMachine::new(4, ram_size, 1_750_000_000).unwrap();
    let page_a = RAM_BASE + 0x2000;
    let page_b = RAM_BASE + 0x5000;
    vm_a.ram.write_slice(page_a, &[0xAAu8; 4096]).unwrap();
    let (snap_a, _) = save_smp_snapshot(&vm_a, SnapshotCompression::Lz4).unwrap();

    let mut vm_b = SmpMachine::new(4, ram_size, 1_750_000_000).unwrap();
    vm_b.ram.write_slice(page_b, &[0xBBu8; 4096]).unwrap();
    let (snap_b, _) = save_smp_snapshot(&vm_b, SnapshotCompression::Lz4).unwrap();

    let mut reusable_ram = Some(vm_a.into_ram());
    let expected_ptr = reusable_ram.as_ref().unwrap().raw_ptr() as usize;
    drop(vm_b);

    for round in 0..20 {
        let use_a = (round % 2) == 0;
        let snap = if use_a { &snap_a } else { &snap_b };
        let (restored, _hdr) = crate::restore_smp_snapshot_with_metal_reusing_ram(
            snap,
            4,
            Vec::new(),
            |_| Err("unexpected metal device".to_string()),
            &mut reusable_ram,
        )
        .unwrap();
        assert!(reusable_ram.is_none());
        assert_eq!(
            restored.ram.raw_ptr() as usize,
            expected_ptr,
            "round {round} must reuse the exact GuestRam backing pointer"
        );

        let mut buf_a = [0u8; 4096];
        let mut buf_b = [0u8; 4096];
        restored.ram.read_slice(page_a, &mut buf_a).unwrap();
        restored.ram.read_slice(page_b, &mut buf_b).unwrap();
        if use_a {
            assert_eq!(buf_a, [0xAAu8; 4096]);
            assert_eq!(buf_b, [0u8; 4096], "stale page from branch B must be zeroed");
        } else {
            assert_eq!(buf_a, [0u8; 4096], "stale page from branch A must be zeroed");
            assert_eq!(buf_b, [0xBBu8; 4096]);
        }

        let recycled = restored.into_ram();
        assert!(recycled.is_unique());
        reusable_ram = Some(recycled);
    }
}

#[test]
fn zstd_transcode_to_raw_and_trailing_byte_rejection() {
    let (vm, base_disk) = build_populated_vm();
    let (zstd_bytes, stats) = save_snapshot(&vm, SnapshotCompression::Zstd).unwrap();
    assert_eq!(stats.compression, SnapshotCompression::Zstd);
    assert_eq!(zstd_bytes[12], SnapshotCompression::Zstd as u8);

    let raw_buf = crate::transcode_kwsn_to_raw(&zstd_bytes).unwrap();
    let raw_bytes = raw_buf.into_vec().unwrap();
    let raw_hdr = inspect_snapshot_header(&raw_bytes).unwrap();
    assert_eq!(raw_hdr.compression, SnapshotCompression::Raw);

    let (restored, _) =
        restore_snapshot(&raw_bytes, vec![Box::new(MemoryDisk::new(base_disk, false))]).unwrap();
    assert_eq!(restored.bus.ram.as_slice(), vm.bus.ram.as_slice());

    // Appending a trailing byte to a Zstd stream must be rejected (CRC + trailing check).
    let mut extended = zstd_bytes.clone();
    extended.push(0x00);
    let new_comp_len = (extended.len() - HEADER_LEN) as u64;
    extended[40..48].copy_from_slice(&new_comp_len.to_le_bytes());
    let mut crc = crc32fast::Hasher::new();
    crc.update(&extended[HEADER_LEN..]);
    extended[48..52].copy_from_slice(&crc.finalize().to_le_bytes());
    assert!(restore_snapshot(&extended, vec![]).is_err());
}

#[cfg(target_pointer_width = "64")]
#[test]
fn sparse_zstd_6gib_smp_snapshot_roundtrip_above_4gib() {
    use kido_devices::SmpMachine;

    let ram_size: usize = 6 * 1024 * 1024 * 1024;
    let mut vm = SmpMachine::new(8, ram_size, 1_750_000_000).unwrap();

    // Populate a handful of sparse 4 KiB pages across the 6 GiB guest address space,
    // including addresses strictly above the 4 GiB boundary.
    let offsets: &[(u64, u8)] = &[
        (0x1000, 0x11),
        (0x8000_0000, 0x22),          // 2 GiB offset
        (0x1_0000_0000, 0x33),        // exact 4 GiB offset
        (0x1_6000_0000, 0x44),        // 5.5 GiB offset
        ((ram_size - 4096) as u64, 0x55), // final page of 6 GiB RAM
    ];
    for &(off, tag) in offsets {
        let mut page = [0u8; 4096];
        for (i, b) in page.iter_mut().enumerate() {
            *b = tag.wrapping_add((i & 0xff) as u8);
        }
        vm.ram.write_slice(RAM_BASE + off, &page).unwrap();
    }

    let (chunked, stats) = crate::save_smp_snapshot_chunked(&vm, SnapshotCompression::Zstd).unwrap();
    assert_eq!(stats.ram_bytes, ram_size);
    assert_eq!(stats.total_pages, ram_size / 4096);
    assert_eq!(stats.present_pages, offsets.len());
    // Sparse Zstd snapshot of 6 GiB RAM with 5 dirty pages must stay tiny (well under 128 KiB).
    assert!(
        chunked.total_len() < 128 * 1024,
        "expected tiny sparse 6 GiB Zstd snapshot, got {} bytes",
        chunked.total_len()
    );

    let snap_bytes = chunked.into_vec().unwrap();
    let hdr = inspect_snapshot_header(&snap_bytes).unwrap();
    assert_eq!(hdr.version, SNAPSHOT_VERSION_V2);
    assert_eq!(hdr.compression, SnapshotCompression::Zstd);
    assert_eq!(hdr.ram_size, ram_size as u64);

    // Drop the source 6 GiB VM before restoring into a fresh 6 GiB GuestRam.
    drop(vm);
    let (restored, rhdr) = restore_smp_snapshot(&snap_bytes, 8, Vec::new()).unwrap();
    assert_eq!(rhdr.ram_size, ram_size as u64);
    assert_eq!(restored.num_vcpus, 8);
    assert_eq!(restored.ram.len(), ram_size);

    for &(off, tag) in offsets {
        let mut got = [0u8; 4096];
        restored.ram.read_slice(RAM_BASE + off, &mut got).unwrap();
        for (i, &b) in got.iter().enumerate() {
            assert_eq!(
                b,
                tag.wrapping_add((i & 0xff) as u8),
                "mismatch at offset {off:#x} byte {i}"
            );
        }
    }
    // Verify an untouched mid-range page remains zero.
    let mut untouched = [0xFFu8; 4096];
    restored
        .ram
        .read_slice(RAM_BASE + 0x1_2000_0000, &mut untouched)
        .unwrap();
    assert_eq!(untouched, [0u8; 4096]);
}

#[test]
fn lz4_chunked_v1_and_v2_roundtrip_reuses_ram_and_transcodes_to_raw() {
    use crate::{restore_smp_snapshot_with_metal_reusing_ram, transcode_kwsn_to_raw};
    use kido_devices::memory::GuestRam;
    use kido_devices::SmpMachine;

    let mut vm = SmpMachine::new(4, 16 * 1024 * 1024, 1_750_000_000).expect("smp machine");
    {
        let ram = vm.ram.as_mut_slice();
        // Mix zero chunks, sparse pages, repeating compressible pages, and incompressible PRNG pages.
        ram[0..4096].fill(0x5a);
        ram[4096 * 7 + 4095] = 0x11;
        let mut seed: u64 = 0xfeed_face_cafe_beef;
        for b in &mut ram[4 * 1024 * 1024..4 * 1024 * 1024 + 65_536] {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *b = (seed >> 24) as u8;
        }
        ram[14 * 1024 * 1024..14 * 1024 * 1024 + 8192].fill(0xaa);
    }

    let (bytes, stats) =
        save_smp_snapshot(&vm, SnapshotCompression::Lz4Chunked).expect("save v2 lz4-chunked");
    assert_eq!(stats.compression, SnapshotCompression::Lz4Chunked);
    let hdr = inspect_snapshot_header(&bytes).expect("inspect header");
    assert_eq!(hdr.version, SNAPSHOT_VERSION_V2);
    assert_eq!(hdr.compression, SnapshotCompression::Lz4Chunked);
    assert_eq!(
        hdr.compressed_crc32,
        kido_lz4_simd::crc32_bytes(&bytes[HEADER_LEN..]),
        "GF(2) combined compressed_crc32 must match linear CRC32 over payload"
    );

    // Restore onto fresh RAM and verify bit-exact guest RAM.
    let (restored, _) = restore_smp_snapshot(&bytes, 4, Vec::new()).expect("restore v2 fresh");
    assert_eq!(restored.ram.as_slice(), vm.ram.as_slice());

    // Restore onto dirty reused RAM and verify absent zero pages are cleared cleanly.
    let mut dirty_ram = GuestRam::allocate(RAM_BASE, 16 * 1024 * 1024).expect("dirty ram");
    dirty_ram.as_mut_slice().fill(0xcc);
    let mut reusable = Some(dirty_ram);
    let (reused_vm, _) = restore_smp_snapshot_with_metal_reusing_ram(
        &bytes,
        4,
        Vec::new(),
        |_| Err("no metal".to_string()),
        &mut reusable,
    )
    .expect("restore v2 reused");
    assert!(reusable.is_none());
    assert_eq!(reused_vm.ram.as_slice(), vm.ram.as_slice());

    // Transcode Lz4Chunked -> Raw and verify standard Raw restore matches bit-for-bit.
    let raw_buf = transcode_kwsn_to_raw(&bytes).expect("transcode lz4-chunked to raw");
    let raw_bytes = raw_buf.into_vec().expect("flatten raw");
    let raw_hdr = inspect_snapshot_header(&raw_bytes).expect("inspect raw header");
    assert_eq!(raw_hdr.compression, SnapshotCompression::Raw);
    let (from_raw, _) = restore_smp_snapshot(&raw_bytes, 4, Vec::new()).expect("restore raw");
    assert_eq!(from_raw.ram.as_slice(), vm.ram.as_slice());

    // Single-vCPU v1 Lz4Chunked round-trip.
    let mut v1 = Machine::new(4 * 1024 * 1024, 1_750_000_000).expect("v1 machine");
    v1.bus.ram.as_mut_slice()[4096 * 3..4096 * 4].fill(0x77);
    let (v1_bytes, _) =
        save_snapshot(&v1, SnapshotCompression::Lz4Chunked).expect("save v1 lz4-chunked");
    let (v1_restored, v1_hdr) = restore_snapshot(&v1_bytes, Vec::new()).expect("restore v1");
    assert_eq!(v1_hdr.version, SNAPSHOT_VERSION);
    assert_eq!(v1_hdr.compression, SnapshotCompression::Lz4Chunked);
    assert_eq!(v1_restored.bus.ram.as_slice(), v1.bus.ram.as_slice());
}

#[test]
fn lz4_chunked_rejects_corrupted_header_directory_and_chunk_payloads() {
    use kido_devices::SmpMachine;

    let mut vm = SmpMachine::new(2, 4 * 1024 * 1024, 1_750_000_000).expect("smp machine");
    vm.ram.as_mut_slice()[0..4096].fill(0x33);
    vm.ram.as_mut_slice()[2 * 1024 * 1024..2 * 1024 * 1024 + 4096].fill(0x66);
    let (valid, _) = save_smp_snapshot(&vm, SnapshotCompression::Lz4Chunked).expect("save");

    // 1. Truncated payload.
    assert!(restore_smp_snapshot(&valid[..valid.len() - 4], 2, Vec::new()).is_err());

    // 2. Corrupted subheader magic with recomputed outer compressed_crc32.
    let mut bad_sub = valid.clone();
    bad_sub[HEADER_LEN] ^= 0xff;
    let crc = kido_lz4_simd::crc32_bytes(&bad_sub[HEADER_LEN..]);
    bad_sub[48..52].copy_from_slice(&crc.to_le_bytes());
    assert!(restore_smp_snapshot(&bad_sub, 2, Vec::new()).is_err());

    // 3. Corrupted directory reserved byte with recomputed outer compressed_crc32.
    let mut bad_dir = valid.clone();
    bad_dir[HEADER_LEN + crate::lz4_chunked::KLZ4_SUBHEADER_LEN + 23] = 1;
    let crc = kido_lz4_simd::crc32_bytes(&bad_dir[HEADER_LEN..]);
    bad_dir[48..52].copy_from_slice(&crc.to_le_bytes());
    assert!(restore_smp_snapshot(&bad_dir, 2, Vec::new()).is_err());

    // 4. Flipped byte in compressed chunk data.
    let mut bad_chunk = valid.clone();
    let last = bad_chunk.len() - 1;
    bad_chunk[last] ^= 0x01;
    assert!(restore_smp_snapshot(&bad_chunk, 2, Vec::new()).is_err());

    // 5. pack_lazy_snapshot_from_kwsn rejects corrupted outer compressed_crc32.
    let mut bad_outer_crc = valid.clone();
    bad_outer_crc[48] ^= 0xff;
    let tmp_dir = std::env::temp_dir().join("kido-test-pack-lazy-crc");
    let err = crate::ram_cas::pack_lazy_snapshot_from_kwsn(&bad_outer_crc, &[], &tmp_dir, "bad")
        .expect_err("outer compressed_crc32 mismatch must be rejected");
    assert!(err.contains("CRC32"), "unexpected error: {err}");

    // 6. default_chunk_pages & resolve_chunk_pages clamp chunk count <= MAX_LZ4_CHUNKS on >4 GiB RAM.
    let large_ram_bytes = 8usize * 1024 * 1024 * 1024;
    let cp = crate::lz4_chunked::default_chunk_pages(large_ram_bytes);
    assert!(
        (large_ram_bytes / crate::PAGE_SIZE).div_ceil(cp as usize)
            <= crate::lz4_chunked::MAX_LZ4_CHUNKS as usize
    );
    let clamped = crate::lz4_chunked::resolve_chunk_pages_for_test(large_ram_bytes, 16);
    assert!(
        (large_ram_bytes / crate::PAGE_SIZE).div_ceil(clamped as usize)
            <= crate::lz4_chunked::MAX_LZ4_CHUNKS as usize,
        "explicit 16-page chunk request on 8 GiB RAM must clamp to valid chunk count"
    );
}
