use super::*;
use kido_snapshot::SnapshotCompression;
use kido_virtio_metal::{KMTL_FN_TYPE_FRAGMENT, KMTL_FN_TYPE_KERNEL, KMTL_FN_TYPE_VERTEX};

const FIXTURE_METALLIB: &[u8] =
    include_bytes!("../../virtio-metal/tests/fixtures/real_apple_kernels.metallib");

#[test]
fn wasm_entry_lists_and_compiles_real_metallib() {
    let len = unsafe {
        vm_metal_list_metallib_kernels(FIXTURE_METALLIB.as_ptr(), FIXTURE_METALLIB.len())
    };
    assert!(len > 0, "expected kernel list bytes");
    let ptr = vm_metal_compile_out_ptr();
    let raw = unsafe { slice::from_raw_parts(ptr, len as usize) };
    let names: Vec<&str> = raw
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| std::str::from_utf8(s).unwrap())
        .collect();
    assert!(!names.is_empty(), "expected at least one compute kernel");

    let first = names[0];
    let json_len = unsafe {
        vm_metal_compile_metallib(
            FIXTURE_METALLIB.as_ptr(),
            FIXTURE_METALLIB.len(),
            first.as_ptr(),
            first.len(),
            16,
            1,
            1,
            std::ptr::null(),
            0,
            0,
        )
    };
    assert!(json_len > 0, "expected compiled WGSL JSON");
    let json_ptr = vm_metal_compile_out_ptr();
    let json = std::str::from_utf8(unsafe { slice::from_raw_parts(json_ptr, json_len as usize) })
        .unwrap();
    assert!(json.contains("\"entryPoint\":"));
    assert!(json.contains("\"wgsl\":"));
    assert!(json.contains("@compute"));

    // Static threadgroup kernel compiles cleanly with dynamic_threadgroup_bytes = 0.
    let matmul = b"matmul_tiled";
    let matmul_len = unsafe {
        vm_metal_compile_metallib(
            FIXTURE_METALLIB.as_ptr(),
            FIXTURE_METALLIB.len(),
            matmul.as_ptr(),
            matmul.len(),
            16,
            16,
            1,
            std::ptr::null(),
            0,
            0,
        )
    };
    assert!(matmul_len > 0, "expected static-TG matmul_tiled WGSL JSON");
    let matmul_ptr = vm_metal_compile_out_ptr();
    let matmul_json =
        std::str::from_utf8(unsafe { slice::from_raw_parts(matmul_ptr, matmul_len as usize) })
            .unwrap();
    assert!(matmul_json.contains("var<workgroup>"));
}

#[test]
fn wasm_entry_rejects_malformed_metallib_and_invalid_config() {
    let bad = b"not-a-metallib";
    let rc = unsafe { vm_metal_list_metallib_kernels(bad.as_ptr(), bad.len()) };
    assert_eq!(rc, -1);

    let name = b"foo";
    let rc = unsafe {
        vm_metal_compile_metallib(
            FIXTURE_METALLIB.as_ptr(),
            FIXTURE_METALLIB.len(),
            name.as_ptr(),
            name.len(),
            0,
            1,
            1,
            std::ptr::null(),
            0,
            0,
        )
    };
    assert_eq!(rc, -1);

    // Reject dynamic_threadgroup_bytes above MAX_DYNAMIC_TG_BYTES (32768).
    let vec_add = b"vec_add";
    let rc = unsafe {
        vm_metal_compile_metallib(
            FIXTURE_METALLIB.as_ptr(),
            FIXTURE_METALLIB.len(),
            vec_add.as_ptr(),
            vec_add.len(),
            64,
            1,
            1,
            std::ptr::null(),
            0,
            MAX_DYNAMIC_TG_BYTES + 16,
        )
    };
    assert_eq!(rc, -1);

    // Configure Metal rejects invalid UTF-8 device name.
    let bad_utf8: [u8; 2] = [0xff, 0xfe];
    let rc = unsafe {
        vm_configure_metal(
            1,
            bad_utf8.as_ptr(),
            bad_utf8.len(),
            64,
            64 * 1024 * 1024,
            256,
            256,
            64,
            32768,
            32,
            65535,
        )
    };
    assert_eq!(rc, -1);

    let adapter = b"Test Adapter";
    let rc = unsafe {
        vm_configure_metal(
            1,
            adapter.as_ptr(),
            adapter.len(),
            64,
            64 * 1024 * 1024,
            256,
            256,
            64,
            32768,
            32,
            65535,
        )
    };
    assert_eq!(rc, 0);
}

fn make_test_vm_for_wasm_entry(with_metal: bool) -> (Machine, Option<SharedMemoryRegion>) {
    use kido_arm64_core::SystemBus;
    use kido_devices::boot::{PCIE_ECAM_HIGH_BASE, PCIE_MMIO64_BASE};
    use kido_devices::memory::RAM_BASE;
    use kido_devices::pci::{VIRTIO_COMMON_OFF, VIRTIO_NOTIFY_OFF};
    use kido_devices::virtio::queue::{VRING_DESC_F_NEXT, VRING_DESC_F_WRITE};
    use kido_devices::virtio::{
        VIRTIO_STATUS_ACKNOWLEDGE, VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK,
        VIRTIO_STATUS_FEATURES_OK,
    };

    let mut vm = Machine::new(4 * 1024 * 1024, 1_750_000_000).unwrap();
    let counters = ChunkedDiskCounters::new();
    let disk = ChunkedDisk::new(
        WasmChunkFetcher,
        64 * 1024,
        16 * 1024,
        ChunkCompression::Lz4,
        vec![0u8; 1], // all chunks sparse/zero so base reads never invoke host fetch
        counters,
    )
    .unwrap();
    vm.attach_blk(Box::new(disk)).unwrap();
    vm.attach_virtio_device(
        DEFAULT_NET_PCI_SLOT,
        Box::new(VirtioNet::new(DEFAULT_GUEST_MAC)),
    )
    .unwrap();

    let mut metal_shm = None;
    if with_metal {
        let shm = SharedMemoryRegion::new(2 * 1024 * 1024).unwrap();
        let shm_cfg = ShmBarConfig::from_region(&shm).unwrap();
        let metal = VirtioMetal::new_async(shm.clone(), DeviceCaps::default());
        vm.attach_virtio_device_at_with_shm(
            DEFAULT_METAL_PCI_SLOT,
            Box::new(metal),
            Some(shm_cfg),
        )
        .unwrap();

        let ecam3 = PCIE_ECAM_HIGH_BASE + ((DEFAULT_METAL_PCI_SLOT as u64) << 15);
        let bar0_m: u64 = 0x1000_8000;
        let bar4_m: u64 = PCIE_MMIO64_BASE + 0x0400_0000;
        vm.bus.mmio_write(ecam3 + 0x10, 4, bar0_m);
        vm.bus.mmio_write(ecam3 + 0x20, 4, bar4_m as u32 as u64);
        vm.bus.mmio_write(ecam3 + 0x24, 4, (bar4_m >> 32) as u32 as u64);
        vm.bus.mmio_write(ecam3 + 0x04, 2, 0x0006);
        let common_m = bar0_m + VIRTIO_COMMON_OFF as u64;
        vm.bus.mmio_write(
            common_m + 0x14,
            1,
            (VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER) as u64,
        );
        vm.bus.mmio_write(common_m + 0x08, 4, 1);
        vm.bus.mmio_write(common_m + 0x0c, 4, 1);
        vm.bus.mmio_write(
            common_m + 0x14,
            1,
            (VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK)
                as u64,
        );
        vm.bus.mmio_write(common_m + 0x16, 2, 0);
        vm.bus.mmio_write(common_m + 0x20, 8, RAM_BASE + 0x4_0000);
        vm.bus.mmio_write(common_m + 0x28, 8, RAM_BASE + 0x4_1000);
        vm.bus.mmio_write(common_m + 0x30, 8, RAM_BASE + 0x4_2000);
        vm.bus.mmio_write(common_m + 0x18, 2, 16);
        vm.bus.mmio_write(common_m + 0x1c, 2, 1);
        vm.bus.mmio_write(
            common_m + 0x14,
            1,
            (VIRTIO_STATUS_ACKNOWLEDGE
                | VIRTIO_STATUS_DRIVER
                | VIRTIO_STATUS_FEATURES_OK
                | VIRTIO_STATUS_DRIVER_OK) as u64,
        );
        metal_shm = Some(shm);
    }

    // Probe VirtIO-Blk at slot 1 and write initial checkpoint data to sector 8.
    let ecam1 = PCIE_ECAM_HIGH_BASE + (1u64 << 15);
    let bar0: u64 = 0x1000_0000;
    vm.bus.mmio_write(ecam1 + 0x10, 4, bar0);
    vm.bus.mmio_write(ecam1 + 0x04, 2, 0x0006);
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
    vm.bus.mmio_write(common + 0x16, 2, 0);
    vm.bus.mmio_write(common + 0x20, 8, RAM_BASE + 0x1_0000);
    vm.bus.mmio_write(common + 0x28, 8, RAM_BASE + 0x1_1000);
    vm.bus.mmio_write(common + 0x30, 8, RAM_BASE + 0x1_2000);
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

    // Write "CHECKPOINT_V1" into disk sector 8 via VirtIO-Blk VQ0.
    let hdr_gpa = RAM_BASE + 0x1_5000;
    let buf_gpa = RAM_BASE + 0x1_6000;
    let status_gpa = RAM_BASE + 0x1_5100;
    let mut req = [0u8; 16];
    req[0..4].copy_from_slice(&1u32.to_le_bytes()); // VIRTIO_BLK_T_OUT
    req[8..16].copy_from_slice(&8u64.to_le_bytes());
    vm.bus.ram.write_slice(hdr_gpa, &req).unwrap();
    let mut sec = [0u8; 512];
    sec[0..13].copy_from_slice(b"CHECKPOINT_V1");
    vm.bus.ram.write_slice(buf_gpa, &sec).unwrap();
    vm.bus.ram.write_u8(status_gpa, 0xFF).unwrap();

    let desc = RAM_BASE + 0x1_0000;
    let mut write_d = |idx: u16, addr: u64, len: u32, flags: u16, next: u16| {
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
    write_d(0, hdr_gpa, 16, VRING_DESC_F_NEXT, 1);
    write_d(1, buf_gpa, 512, VRING_DESC_F_NEXT, 2);
    write_d(2, status_gpa, 1, VRING_DESC_F_WRITE, 0);
    vm.bus.ram.store_u16_le(RAM_BASE + 0x1_1004, 0).unwrap();
    vm.bus.ram.store_u16_le(RAM_BASE + 0x1_1002, 1).unwrap();
    vm.bus.mmio_write(bar0 + VIRTIO_NOTIFY_OFF as u64, 2, 0);
    assert_eq!(vm.bus.ram.read_u8(status_gpa).unwrap(), 0);

    vm.bus.ram.write_slice(RAM_BASE + 0x8000, b"RAM_V1_MARKER").unwrap();
    vm.cpu.x[0] = 0xCAFE_0001;
    (vm, metal_shm)
}

fn blk_read_sector_in_state(sector: u64, next_avail: &mut u16) -> [u8; 512] {
    use kido_arm64_core::SystemBus;
    use kido_devices::memory::RAM_BASE;
    use kido_devices::pci::VIRTIO_NOTIFY_OFF;
    use kido_devices::virtio::queue::{VRING_DESC_F_NEXT, VRING_DESC_F_WRITE};

    let mut out = [0u8; 512];
    try_with_state((), |st| {
        let Some(ActiveMachine::Single(vm)) = st.machine.as_mut() else {
            panic!("expected single-vCPU machine");
        };
        let hdr_gpa = RAM_BASE + 0x1_5000;
        let buf_gpa = RAM_BASE + 0x1_6000;
        let status_gpa = RAM_BASE + 0x1_5100;
        let mut req = [0u8; 16];
        req[8..16].copy_from_slice(&sector.to_le_bytes());
        vm.bus.ram.write_slice(hdr_gpa, &req).unwrap();
        vm.bus.ram.zero_range(buf_gpa, 512).unwrap();
        vm.bus.ram.write_u8(status_gpa, 0xFF).unwrap();

        let desc = RAM_BASE + 0x1_0000;
        let mut write_d = |idx: u16, addr: u64, len: u32, flags: u16, next: u16| {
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
        write_d(0, hdr_gpa, 16, VRING_DESC_F_NEXT, 1);
        write_d(1, buf_gpa, 512, VRING_DESC_F_NEXT | VRING_DESC_F_WRITE, 2);
        write_d(2, status_gpa, 1, VRING_DESC_F_WRITE, 0);
        let slot = (*next_avail as u64) % 16;
        vm.bus
            .ram
            .store_u16_le(RAM_BASE + 0x1_1004 + slot * 2, 0)
            .unwrap();
        *next_avail = next_avail.wrapping_add(1);
        vm.bus
            .ram
            .store_u16_le(RAM_BASE + 0x1_1002, *next_avail)
            .unwrap();
        vm.bus.mmio_write(0x1000_0000 + VIRTIO_NOTIFY_OFF as u64, 2, 0);
        assert_eq!(vm.bus.ram.read_u8(status_gpa).unwrap(), 0);
        vm.bus.ram.read_slice(buf_gpa, &mut out).unwrap();
    });
    out
}

#[test]
fn wasm_entry_live_snapshot_save_mutate_restore_rollback() {
    use kido_arm64_core::SystemBus;
    use kido_devices::memory::RAM_BASE;
    use kido_devices::pci::VIRTIO_NOTIFY_OFF;
    use kido_devices::virtio::queue::{VRING_DESC_F_NEXT, VRING_DESC_F_WRITE};

    vm_destroy();
    // Configure disk and metal matching the test VM so vm_restore_snapshot succeeds.
    let bmp = [0u8; 1];
    assert_eq!(
        unsafe { vm_configure_disk(64 * 1024, 16 * 1024, 1, bmp.as_ptr(), bmp.len()) },
        0
    );
    let adapter = b"Test GPU";
    assert_eq!(
        unsafe {
            vm_configure_metal(
                1,
                adapter.as_ptr(),
                adapter.len(),
                16,
                16 * 1024 * 1024,
                256,
                256,
                64,
                32768,
                32,
                65535,
            )
        },
        0
    );

    let (vm, shm) = make_test_vm_for_wasm_entry(true);
    try_with_state((), |st| {
        st.machine = Some(ActiveMachine::Single(vm));
        st.metal_shm = shm;
    });

    // Capture live LZ4 snapshot via Wasm FFI export.
    assert_eq!(vm_save_snapshot(1), 0);
    let len = vm_snapshot_len();
    assert!(len > 56);
    let ptr = vm_snapshot_ptr();
    assert!(!ptr.is_null());
    let saved = unsafe { slice::from_raw_parts(ptr, len) }.to_vec();
    assert_eq!(&saved[0..4], b"KWSN");
    vm_snapshot_clear();
    assert_eq!(vm_snapshot_len(), 0);

    // Mutate live VM RAM, CPU, and dirty disk sector 8.
    try_with_state((), |st| {
        let Some(ActiveMachine::Single(vm)) = st.machine.as_mut() else {
            panic!("expected single-vCPU machine");
        };
        vm.cpu.x[0] = 0xDEAD_9999;
        vm.bus.ram.write_slice(RAM_BASE + 0x8000, b"RAM_V2_MUTATE").unwrap();

        let hdr_gpa = RAM_BASE + 0x1_5000;
        let buf_gpa = RAM_BASE + 0x1_6000;
        let status_gpa = RAM_BASE + 0x1_5100;
        let mut req = [0u8; 16];
        req[0..4].copy_from_slice(&1u32.to_le_bytes());
        req[8..16].copy_from_slice(&8u64.to_le_bytes());
        vm.bus.ram.write_slice(hdr_gpa, &req).unwrap();
        let mut sec = [0u8; 512];
        sec[0..10].copy_from_slice(b"MUTATED_V2");
        vm.bus.ram.write_slice(buf_gpa, &sec).unwrap();
        vm.bus.ram.write_u8(status_gpa, 0xFF).unwrap();

        let desc = RAM_BASE + 0x1_0000;
        let mut write_d = |idx: u16, addr: u64, len: u32, flags: u16, next: u16| {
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
        write_d(0, hdr_gpa, 16, VRING_DESC_F_NEXT, 1);
        write_d(1, buf_gpa, 512, VRING_DESC_F_NEXT, 2);
        write_d(2, status_gpa, 1, VRING_DESC_F_WRITE, 0);
        vm.bus.ram.store_u16_le(RAM_BASE + 0x1_1006, 0).unwrap();
        vm.bus.ram.store_u16_le(RAM_BASE + 0x1_1002, 2).unwrap();
        vm.bus.mmio_write(0x1000_0000 + VIRTIO_NOTIFY_OFF as u64, 2, 0);
        assert_eq!(vm.bus.ram.read_u8(status_gpa).unwrap(), 0);
    });

    let mut avail = 2u16;
    let mutated_sec = blk_read_sector_in_state(8, &mut avail);
    assert_eq!(&mutated_sec[0..10], b"MUTATED_V2");

    // Restore saved snapshot in-place and confirm exact rollback.
    assert_eq!(unsafe { vm_restore_snapshot(saved.as_ptr(), saved.len()) }, 0);
    try_with_state((), |st| {
        let Some(ActiveMachine::Single(vm)) = st.machine.as_ref() else {
            panic!("expected single-vCPU machine");
        };
        assert_eq!(vm.cpu.x[0], 0xCAFE_0001);
        let mut ram_got = [0u8; 13];
        vm.bus.ram.read_slice(RAM_BASE + 0x8000, &mut ram_got).unwrap();
        assert_eq!(&ram_got, b"RAM_V1_MARKER");
    });
    let mut restored_avail = 1u16;
    let rolled_back_sec = blk_read_sector_in_state(8, &mut restored_avail);
    assert_eq!(&rolled_back_sec[0..13], b"CHECKPOINT_V1");

    vm_destroy();
}

#[test]
fn wasm_entry_live_snapshot_returns_distinct_metal_busy_error() {
    use kido_arm64_core::SystemBus;
    use kido_devices::memory::RAM_BASE;
    use kido_devices::pci::VIRTIO_NOTIFY_OFF;
    use kido_virtio_metal::{KmtlOpcode, KmtlReqHdr, KMTL_RESP_HDR_LEN};

    vm_destroy();
    // No active VM returns generic error (-1).
    assert_eq!(vm_save_snapshot(1), VM_SNAPSHOT_ERR_GENERIC);

    let (vm, shm) = make_test_vm_for_wasm_entry(true);
    try_with_state((), |st| {
        st.machine = Some(ActiveMachine::Single(vm));
        st.metal_shm = shm;
    });

    // Idle Metal VM snapshots cleanly.
    assert_eq!(vm_save_snapshot(1), 0);
    assert!(vm_snapshot_len() > 56);
    vm_snapshot_clear();
    assert_eq!(vm_snapshot_len(), 0);

    // Open a Metal client via VQ0 so VirtioMetal becomes busy.
    let send_metal_op = |avail_idx: u16, op: KmtlOpcode, arg0: u64| {
        try_with_state((), |st| {
            let Some(ActiveMachine::Single(vm)) = st.machine.as_mut() else {
                panic!("expected single-vCPU machine");
            };
            let req = KmtlReqHdr::new(op, 7, 0, arg0, 0).encode();
            let req_gpa = RAM_BASE + 0x5_0000;
            let resp_gpa = RAM_BASE + 0x5_1000;
            vm.bus.ram.write_slice(req_gpa, &req).unwrap();
            vm.bus
                .ram
                .zero_range(resp_gpa, KMTL_RESP_HDR_LEN + 64)
                .unwrap();
            let desc = RAM_BASE + 0x4_0000;
            vm.bus.ram.write_slice(desc, &req_gpa.to_le_bytes()).unwrap();
            vm.bus
                .ram
                .write_slice(desc + 8, &(req.len() as u32).to_le_bytes())
                .unwrap();
            vm.bus.ram.write_slice(desc + 12, &1u16.to_le_bytes()).unwrap();
            vm.bus.ram.write_slice(desc + 14, &1u16.to_le_bytes()).unwrap();

            let d1 = desc + 16;
            vm.bus.ram.write_slice(d1, &resp_gpa.to_le_bytes()).unwrap();
            vm.bus
                .ram
                .write_slice(d1 + 8, &((KMTL_RESP_HDR_LEN + 64) as u32).to_le_bytes())
                .unwrap();
            vm.bus.ram.write_slice(d1 + 12, &2u16.to_le_bytes()).unwrap();
            vm.bus.ram.write_slice(d1 + 14, &0u16.to_le_bytes()).unwrap();

            let slot = (avail_idx as u64) % 16;
            vm.bus
                .ram
                .store_u16_le(RAM_BASE + 0x4_1004 + slot * 2, 0)
                .unwrap();
            vm.bus
                .ram
                .store_u16_le(RAM_BASE + 0x4_1002, avail_idx + 1)
                .unwrap();
            vm.bus.mmio_write(0x1000_8000 + VIRTIO_NOTIFY_OFF as u64, 2, 0);
        });
    };

    send_metal_op(0, KmtlOpcode::ClientOpen, 0);
    // Live Metal client with no in-flight async RPC now checkpoints cleanly!
    let fake_host_cp = b"KMGP\x01\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00{}";
    assert_eq!(
        unsafe { vm_metal_set_host_checkpoint(fake_host_cp.as_ptr(), fake_host_cp.len()) },
        0
    );
    // Write non-zero sentinel into BAR4 SHM to verify SHM page round-trip.
    unsafe {
        let shm_ptr = vm_metal_shm_ptr();
        assert!(!shm_ptr.is_null());
        *shm_ptr.add(4096) = 0x5A;
        *shm_ptr.add(4097) = 0xA5;
    }
    assert_eq!(vm_save_snapshot(1), 0);
    assert!(vm_snapshot_len() > 56);
    let saved = unsafe { slice::from_raw_parts(vm_snapshot_ptr(), vm_snapshot_len()) }.to_vec();
    vm_snapshot_clear();

    // Configure disk and WebGPU Metal before restoring a live GPU snapshot.
    let bmp = [0u8; 1];
    assert_eq!(
        unsafe { vm_configure_disk(64 * 1024, 16 * 1024, 1, bmp.as_ptr(), bmp.len()) },
        0
    );
    let adapter = b"Test GPU";
    assert_eq!(
        unsafe {
            vm_configure_metal(
                1,
                adapter.as_ptr(),
                adapter.len(),
                2,
                2 * 1024 * 1024,
                256,
                256,
                64,
                16384,
                1,
                65535,
            )
        },
        0
    );
    // Restore live Metal snapshot and verify SHM + host checkpoint survived intact.
    assert_eq!(
        unsafe { vm_restore_snapshot(saved.as_ptr(), saved.len()) },
        0
    );
    assert_eq!(vm_metal_host_checkpoint_len(), fake_host_cp.len());
    let restored_cp = unsafe {
        slice::from_raw_parts(
            vm_metal_host_checkpoint_ptr(),
            vm_metal_host_checkpoint_len(),
        )
    };
    assert_eq!(restored_cp, fake_host_cp);
    vm_metal_clear_host_checkpoint();
    assert_eq!(vm_metal_host_checkpoint_len(), 0);
    unsafe {
        let shm_ptr = vm_metal_shm_ptr();
        assert_eq!(*shm_ptr.add(4096), 0x5A);
        assert_eq!(*shm_ptr.add(4097), 0xA5);
    }

    // Verify CreateBuffer on the restored active client queues an async host request,
    // and snapshot returns VM_SNAPSHOT_ERR_METAL_BUSY while an async RPC is genuinely in-flight.
    send_metal_op(1, KmtlOpcode::CreateBuffer, 16384);
    assert_eq!(vm_metal_has_pending_req(), 1);
    assert_eq!(vm_save_snapshot(1), VM_SNAPSHOT_ERR_METAL_BUSY);
    assert_eq!(vm_snapshot_len(), 0);
    let err_len = vm_last_error_len();
    let err_str = std::str::from_utf8(unsafe {
        slice::from_raw_parts(vm_last_error_ptr(), err_len)
    })
    .unwrap();
    assert!(
        err_str.contains("pending async"),
        "unexpected err: {err_str}"
    );
    // Drain and complete the pending CreateBuffer request; quiesced snapshot succeeds again.
    let req_len = vm_metal_take_req();
    assert!(req_len >= 24);
    let req_id = unsafe {
        let p = vm_metal_req_ptr();
        u64::from_le_bytes(slice::from_raw_parts(p, 8).try_into().unwrap())
    };
    assert_eq!(
        unsafe { vm_metal_complete_req(req_id, 0, 0, 0, std::ptr::null(), 0) },
        0
    );
    assert_eq!(vm_metal_flush_completions(), 0);
    assert_eq!(vm_save_snapshot(1), 0);
    assert!(vm_snapshot_len() > 56);
    vm_snapshot_clear();
    vm_destroy();
}

#[test]
fn wasm_entry_live_snapshot_raw_roundtrip() {
    use kido_devices::memory::RAM_BASE;

    vm_destroy();
    let bmp = [0u8; 1];
    assert_eq!(
        unsafe { vm_configure_disk(64 * 1024, 16 * 1024, 1, bmp.as_ptr(), bmp.len()) },
        0
    );
    let adapter = b"Test GPU";
    assert_eq!(
        unsafe {
            vm_configure_metal(
                1,
                adapter.as_ptr(),
                adapter.len(),
                16,
                16 * 1024 * 1024,
                256,
                256,
                64,
                32768,
                32,
                65535,
            )
        },
        0
    );

    let (vm, shm) = make_test_vm_for_wasm_entry(true);
    try_with_state((), |st| {
        st.machine = Some(ActiveMachine::Single(vm));
        st.metal_shm = shm;
    });

    // Capture live Raw sparse snapshot (compression id 0) for fast worker-to-worker fork.
    assert_eq!(vm_save_snapshot(0), 0);
    let len = vm_snapshot_len();
    assert!(len > 56);
    let ptr = vm_snapshot_ptr();
    assert!(!ptr.is_null());
    let saved = unsafe { slice::from_raw_parts(ptr, len) }.to_vec();
    assert_eq!(&saved[0..4], b"KWSN");
    assert_eq!(saved[12], SnapshotCompression::Raw as u8);
    vm_snapshot_clear();

    // Mutate CPU and RAM, then restore from Raw snapshot and confirm exact rollback.
    try_with_state((), |st| {
        let Some(ActiveMachine::Single(vm)) = st.machine.as_mut() else {
            panic!("expected single-vCPU machine");
        };
        vm.cpu.x[0] = 0xBEEF_1234;
        vm.bus
            .ram
            .write_slice(RAM_BASE + 0x8000, b"RAW_MUTATED!!")
            .unwrap();
    });

    assert_eq!(
        unsafe { vm_restore_snapshot(saved.as_ptr(), saved.len()) },
        0
    );
    try_with_state((), |st| {
        let Some(ActiveMachine::Single(vm)) = st.machine.as_ref() else {
            panic!("expected single-vCPU machine");
        };
        assert_eq!(vm.cpu.x[0], 0xCAFE_0001);
        let mut ram_got = [0u8; 13];
        vm.bus
            .ram
            .read_slice(RAM_BASE + 0x8000, &mut ram_got)
            .unwrap();
        assert_eq!(&ram_got, b"RAM_V1_MARKER");
    });

    vm_destroy();
}

#[test]
fn wasm_entry_cached_metallib_register_compile_and_tier_validation() {
    vm_destroy();
    let lib_handle = 42u64;
    let list_len = unsafe {
        vm_metal_register_library(lib_handle, FIXTURE_METALLIB.as_ptr(), FIXTURE_METALLIB.len())
    };
    assert!(list_len > 0, "expected kernel list from register_library");
    let list_ptr = vm_metal_compile_out_ptr();
    let list_raw = unsafe { slice::from_raw_parts(list_ptr, list_len as usize) };
    let names: Vec<&str> = list_raw
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| std::str::from_utf8(s).unwrap())
        .collect();
    assert!(!names.is_empty());

    let kernel = names[0].to_string();
    // Compile with each valid WebGPU matrix tier (T0=0, T1=1, T2=2).
    for tier in [
        WEBGPU_MATRIX_TIER_SUBGROUP_MATRIX,
        WEBGPU_MATRIX_TIER_SUBGROUPS,
        WEBGPU_MATRIX_TIER_BASELINE,
    ] {
        let json_len = unsafe {
            vm_metal_compile_library_kernel(
                lib_handle,
                kernel.as_ptr(),
                kernel.len(),
                64,
                1,
                1,
                std::ptr::null(),
                0,
                0,
                tier,
            )
        };
        assert!(json_len > 0, "expected WGSL JSON for tier {tier}");
        let json_ptr = vm_metal_compile_out_ptr();
        let json = std::str::from_utf8(unsafe {
            slice::from_raw_parts(json_ptr, json_len as usize)
        })
        .unwrap();
        assert!(json.contains(&format!("\"matrixTier\":{tier}")));
        assert!(json.contains("@compute"));
    }

    // Invalid matrix tier (> 2) must fail cleanly.
    let bad_tier = unsafe {
        vm_metal_compile_library_kernel(
            lib_handle,
            kernel.as_ptr(),
            kernel.len(),
            64,
            1,
            1,
            std::ptr::null(),
            0,
            0,
            3,
        )
    };
    assert_eq!(bad_tier, -1);

    // Unregistering releases the cached library so subsequent compiles return -1.
    vm_metal_unregister_library(lib_handle);
    let after_unreg = unsafe {
        vm_metal_compile_library_kernel(
            lib_handle,
            kernel.as_ptr(),
            kernel.len(),
            64,
            1,
            1,
            std::ptr::null(),
            0,
            0,
            WEBGPU_MATRIX_TIER_BASELINE,
        )
    };
    assert_eq!(after_unreg, -1);
    vm_destroy();
}

const GRAPHICS_FIXTURE_METALLIB: &[u8] =
    include_bytes!("../../virtio-metal/tests/fixtures/real_graphics_shaders.metallib");

#[test]
fn wasm_entry_lists_and_compiles_graphics_metallib_vertex_fragment_and_compute() {
    vm_destroy();
    let lib_handle = 99u64;

    // 1. Register graphics metallib and verify all 6 functions (vertex, fragment, compute) are listed.
    let list_len = unsafe {
        vm_metal_register_library(
            lib_handle,
            GRAPHICS_FIXTURE_METALLIB.as_ptr(),
            GRAPHICS_FIXTURE_METALLIB.len(),
        )
    };
    assert!(list_len > 0, "expected NUL-separated shader names");
    let list_raw =
        unsafe { slice::from_raw_parts(vm_metal_compile_out_ptr(), list_len as usize) };
    let names: Vec<&str> = list_raw
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| std::str::from_utf8(s).unwrap())
        .collect();
    for expected in [
        "cube_vertex",
        "quad_vertex",
        "cube_fragment",
        "textured_quad_fragment",
        "mrt_fragment",
        "texture_invert_compute",
    ] {
        assert!(
            names.contains(&expected),
            "missing '{expected}' in register_library list: {names:?}"
        );
    }

    // 2. Verify vm_metal_list_library_functions reports exact KMTL_FN_TYPE stages (1/2/3).
    let fn_json_len = vm_metal_list_library_functions(lib_handle);
    assert!(fn_json_len > 0);
    let fn_json = std::str::from_utf8(unsafe {
        slice::from_raw_parts(vm_metal_compile_out_ptr(), fn_json_len as usize)
    })
    .unwrap();
    assert!(fn_json.contains("{\"name\":\"cube_vertex\",\"stage\":1}"));
    assert!(fn_json.contains("{\"name\":\"cube_fragment\",\"stage\":2}"));
    assert!(fn_json.contains("{\"name\":\"textured_quad_fragment\",\"stage\":2}"));
    assert!(fn_json.contains("{\"name\":\"texture_invert_compute\",\"stage\":3}"));

    // 3. Strict compute entry point rejects vertex shader cleanly.
    let vs_name = b"cube_vertex";
    let compute_rc = unsafe {
        vm_metal_compile_library_kernel(
            lib_handle,
            vs_name.as_ptr(),
            vs_name.len(),
            64,
            1,
            1,
            std::ptr::null(),
            0,
            0,
            WEBGPU_MATRIX_TIER_BASELINE,
        )
    };
    assert_eq!(compute_rc, -1, "vertex shader must not compile as compute");

    // 4. Compile cube_vertex via vm_metal_compile_library_shader (stage=VERTEX).
    let vs_len = unsafe {
        vm_metal_compile_library_shader(
            lib_handle,
            vs_name.as_ptr(),
            vs_name.len(),
            KMTL_FN_TYPE_VERTEX,
            std::ptr::null(),
            0,
            WEBGPU_MATRIX_TIER_BASELINE,
        )
    };
    assert!(vs_len > 0, "cube_vertex compile failed");
    let vs_json = std::str::from_utf8(unsafe {
        slice::from_raw_parts(vm_metal_compile_out_ptr(), vs_len as usize)
    })
    .unwrap()
    .to_string();
    assert!(vs_json.contains("\"stage\":1"), "vs json: {vs_json}");
    assert!(vs_json.contains("\"kind\":\"buffer\""));
    assert!(vs_json.contains("\"bufferType\":\"read-only-storage\""));
    assert!(vs_json.contains("\"vertexInputMask\":7"));
    assert!(vs_json.contains("\"varyingLocations\":{"));
    assert!(vs_json.contains("@vertex"));
    assert!(vs_json.contains("@group(0) @binding(0)"));

    // 5. Compile paired cube_fragment with explicit varying_locations override.
    let fs_name = b"cube_fragment";
    let varyings = b"locn0=0\nlocn1=1\n";
    let fs_len = unsafe {
        vm_metal_compile_library_shader_with_varyings(
            lib_handle,
            fs_name.as_ptr(),
            fs_name.len(),
            KMTL_FN_TYPE_FRAGMENT,
            std::ptr::null(),
            0,
            varyings.as_ptr(),
            varyings.len(),
            WEBGPU_MATRIX_TIER_BASELINE,
        )
    };
    assert!(fs_len > 0, "cube_fragment compile failed");
    let fs_json = std::str::from_utf8(unsafe {
        slice::from_raw_parts(vm_metal_compile_out_ptr(), fs_len as usize)
    })
    .unwrap()
    .to_string();
    assert!(fs_json.contains("\"stage\":2"));
    assert!(fs_json.contains("\"bindGroup\":1"));
    assert!(fs_json.contains("\"colorOutputMask\":1"));
    assert!(fs_json.contains("@fragment"));
    assert!(fs_json.contains("@group(1) @binding(0)"));

    // 6. Compile textured_quad_fragment and verify texture (binding 32) + sampler (binding 48).
    let tex_fs = b"textured_quad_fragment";
    let tex_fs_len = unsafe {
        vm_metal_compile_library_shader(
            lib_handle,
            tex_fs.as_ptr(),
            tex_fs.len(),
            0, // auto-detect stage
            std::ptr::null(),
            0,
            WEBGPU_MATRIX_TIER_BASELINE,
        )
    };
    assert!(tex_fs_len > 0, "textured_quad_fragment compile failed");
    let tex_fs_json = std::str::from_utf8(unsafe {
        slice::from_raw_parts(vm_metal_compile_out_ptr(), tex_fs_len as usize)
    })
    .unwrap()
    .to_string();
    assert!(tex_fs_json.contains("\"stage\":2"));
    assert!(tex_fs_json.contains("\"kind\":\"texture\""));
    assert!(tex_fs_json.contains("\"binding\":32"));
    assert!(tex_fs_json.contains("\"kind\":\"sampler\""));
    assert!(tex_fs_json.contains("\"binding\":48"));
    assert!(tex_fs_json.contains("\"textureMask\":1"));
    assert!(tex_fs_json.contains("\"samplerMask\":1"));
    assert!(tex_fs_json.contains("textureSample("));

    // 7. Compile mrt_fragment and verify 2 color targets + frag_depth reflection.
    let mrt_fs = b"mrt_fragment";
    let mrt_len = unsafe {
        vm_metal_compile_library_shader(
            lib_handle,
            mrt_fs.as_ptr(),
            mrt_fs.len(),
            KMTL_FN_TYPE_FRAGMENT,
            std::ptr::null(),
            0,
            WEBGPU_MATRIX_TIER_BASELINE,
        )
    };
    assert!(mrt_len > 0, "mrt_fragment compile failed");
    let mrt_json = std::str::from_utf8(unsafe {
        slice::from_raw_parts(vm_metal_compile_out_ptr(), mrt_len as usize)
    })
    .unwrap()
    .to_string();
    assert!(mrt_json.contains("\"writesDepth\":true"));
    assert!(mrt_json.contains("\"colorOutputMask\":3"));

    // 8. Compile texture_invert_compute and verify storage texture bindings on group 0.
    let cs_name = b"texture_invert_compute";
    let cs_len = unsafe {
        vm_metal_compile_library_shader(
            lib_handle,
            cs_name.as_ptr(),
            cs_name.len(),
            KMTL_FN_TYPE_KERNEL,
            std::ptr::null(),
            0,
            WEBGPU_MATRIX_TIER_BASELINE,
        )
    };
    assert!(cs_len > 0, "texture_invert_compute compile failed");
    let cs_json = std::str::from_utf8(unsafe {
        slice::from_raw_parts(vm_metal_compile_out_ptr(), cs_len as usize)
    })
    .unwrap()
    .to_string();
    assert!(cs_json.contains("\"stage\":3"));
    assert!(cs_json.contains("\"kind\":\"texture\""));
    assert!(cs_json.contains("\"kind\":\"storageTexture\""));
    assert!(cs_json.contains("\"textureMask\":3"));
    assert!(cs_json.contains("@compute"));

    vm_metal_unregister_library(lib_handle);
    vm_destroy();
}

#[test]
fn metal_3d_demo_metallib_compiles_all_shaders() {
    const DEMO3D_METALLIB: &[u8] = include_bytes!("../../../demos/metal-3d/demo3d.metallib");
    vm_destroy();
    let lib_handle = 0x3D01_u64;
    let list_len = unsafe {
        vm_metal_register_library(lib_handle, DEMO3D_METALLIB.as_ptr(), DEMO3D_METALLIB.len())
    };
    assert!(list_len > 0, "expected shader names from demo3d.metallib");

    let fn_json_len = vm_metal_list_library_functions(lib_handle);
    assert!(fn_json_len > 0);
    let fn_json = std::str::from_utf8(unsafe {
        slice::from_raw_parts(vm_metal_compile_out_ptr(), fn_json_len as usize)
    })
    .unwrap()
    .to_string();
    assert!(fn_json.contains("{\"name\":\"bg_vs\",\"stage\":1}"), "fn_json={fn_json}");
    assert!(fn_json.contains("{\"name\":\"bg_fs\",\"stage\":2}"), "fn_json={fn_json}");
    assert!(fn_json.contains("{\"name\":\"mesh_vs\",\"stage\":1}"), "fn_json={fn_json}");
    assert!(fn_json.contains("{\"name\":\"mesh_fs\",\"stage\":2}"), "fn_json={fn_json}");
    assert!(fn_json.contains("{\"name\":\"particles_init\",\"stage\":3}"), "fn_json={fn_json}");
    assert!(fn_json.contains("{\"name\":\"particles_step\",\"stage\":3}"), "fn_json={fn_json}");
    assert!(fn_json.contains("{\"name\":\"particles_vs\",\"stage\":1}"), "fn_json={fn_json}");
    assert!(fn_json.contains("{\"name\":\"particles_fs\",\"stage\":2}"), "fn_json={fn_json}");
    assert!(fn_json.contains("{\"name\":\"ripple_init\",\"stage\":3}"), "fn_json={fn_json}");
    assert!(fn_json.contains("{\"name\":\"ripple_step\",\"stage\":3}"), "fn_json={fn_json}");
    assert!(fn_json.contains("{\"name\":\"ripple_normals\",\"stage\":3}"), "fn_json={fn_json}");

    for (name, stage) in [
        ("bg_vs", KMTL_FN_TYPE_VERTEX),
        ("bg_fs", KMTL_FN_TYPE_FRAGMENT),
        ("mesh_vs", KMTL_FN_TYPE_VERTEX),
        ("mesh_fs", KMTL_FN_TYPE_FRAGMENT),
        ("particles_init", KMTL_FN_TYPE_KERNEL),
        ("particles_step", KMTL_FN_TYPE_KERNEL),
        ("particles_vs", KMTL_FN_TYPE_VERTEX),
        ("particles_fs", KMTL_FN_TYPE_FRAGMENT),
        ("ripple_init", KMTL_FN_TYPE_KERNEL),
        ("ripple_step", KMTL_FN_TYPE_KERNEL),
        ("ripple_normals", KMTL_FN_TYPE_KERNEL),
    ] {
        let nbytes = name.as_bytes();
        let out_len = unsafe {
            vm_metal_compile_library_shader(
                lib_handle,
                nbytes.as_ptr(),
                nbytes.len(),
                stage,
                std::ptr::null(),
                0,
                WEBGPU_MATRIX_TIER_BASELINE,
            )
        };
        if out_len < 0 {
            let err_len = vm_last_error_len();
            let err = std::str::from_utf8(unsafe {
                slice::from_raw_parts(vm_last_error_ptr(), err_len)
            })
            .unwrap_or("<non-utf8>");
            panic!("failed compiling demo3d shader {name}: {err}");
        }
        let wgsl_json = std::str::from_utf8(unsafe {
            slice::from_raw_parts(vm_metal_compile_out_ptr(), out_len as usize)
        })
        .unwrap();
        if name == "particles_vs" {
            assert!(
                wgsl_json.contains("\"bufferType\":\"read-only-storage\"")
                    && !wgsl_json.contains("read_write"),
                "particles_vs must emit read-only-storage for WebGPU vertex stage: {wgsl_json}"
            );
        }
        let out_json = std::str::from_utf8(unsafe {
            slice::from_raw_parts(vm_metal_compile_out_ptr(), out_len as usize)
        })
        .unwrap()
        .to_string();
        assert!(out_json.contains(&format!("\"stage\":{stage}")));
        if stage == KMTL_FN_TYPE_VERTEX {
            assert!(out_json.contains("@vertex"));
        } else if stage == KMTL_FN_TYPE_FRAGMENT {
            assert!(out_json.contains("@fragment"));
        } else {
            assert!(out_json.contains("@compute"));
        }
    }

    vm_metal_unregister_library(lib_handle);
    vm_destroy();
}

#[test]
fn wasm_entry_jit_bridge_helpers_compile_queue_and_invalidation() {
    use kido_arm64_core::{JitCpuState, JIT_EXIT_BUDGET, JIT_EXIT_NONE, JIT_EXIT_SMC};
    use kido_devices::memory::RAM_BASE;

    vm_destroy();
    jit_bridge::clear_native_jit_fns();

    // Set up a minimal 64 MiB VM directly in STATE for testing the full JIT FFI surface.
    let mut machine = Machine::new(64 * 1024 * 1024, 1_700_000_000).unwrap();
    let page_a = RAM_BASE + 0x1000;
    let page_b = RAM_BASE + 0x2000;
    let data_pa = RAM_BASE + 0x10000;
    machine.cpu.reset_boot(page_a, 0);
    // page_a: add x1, x1, #1; b page_b
    // page_b: b page_a
    let mut code_a = [0u8; 8];
    code_a[0..4].copy_from_slice(&0x9100_0421u32.to_le_bytes());
    code_a[4..8].copy_from_slice(&0x1400_03FFu32.to_le_bytes());
    machine.bus.ram.write_slice(page_a, &code_a).unwrap();
    machine
        .bus
        .ram
        .write_slice(page_b, &0x17FF_FC00u32.to_le_bytes())
        .unwrap();
    machine
        .bus
        .ram
        .write_slice(data_pa, &0x1122_3344_5566_7788u64.to_le_bytes())
        .unwrap();

    try_with_state((), |st| {
        st.machine = Some(ActiveMachine::Single(machine));
    });

    assert_eq!(vm_jit_init(100, 1024, 3), 0);
    assert_ne!(vm_jit_get_cpu_state_ptr(), 0);

    // Step until page_a crosses hot_threshold=3 and enters compile queue.
    let ran = vm_step_batch_with_time(20, 1_000_000_000.0);
    assert_eq!(ran, 20);

    let mut req_pa = 0u64;
    let mut req_va = 0u64;
    let mut req_ram_ptr = 0u32;
    let mut req_len = 0u32;
    let got = unsafe {
        vm_jit_poll_compile_request(
            &mut req_pa,
            &mut req_va,
            &mut req_ram_ptr,
            &mut req_len,
        )
    };
    assert_eq!(got, 1);
    assert_eq!(req_pa, page_a);
    assert_eq!(req_va, page_a);
    assert_eq!(req_len, 4096);

    // Verify slow helpers work cleanly while ACTIVE_JIT_HOST is active during JIT dispatch!
    extern "C" fn mock_jit_page(_cpu_ptr: usize, _pc_off: u32) -> u32 {
        let page_a = RAM_BASE + 0x1000;
        let data_pa = RAM_BASE + 0x10000;
        let loaded = jit_slow_load(0, data_pa, 8);
        assert_eq!(loaded, 0x1122_3344_5566_7788);
        assert_eq!(
            jit_slow_store(0, data_pa + 8, loaded ^ 0xFF, 8),
            JIT_EXIT_NONE
        );
        assert_eq!(jit_slow_load_v128(0, data_pa, 2), JIT_EXIT_NONE);
        assert_eq!(jit_slow_store_v128(0, data_pa + 0x20, 2), JIT_EXIT_NONE);
        assert_eq!(jit_dc_zva(0, data_pa + 0x40), JIT_EXIT_NONE);
        // Execute 1 real instruction at current PC via jit_interp_one!
        assert_eq!(jit_interp_one(0, page_a), JIT_EXIT_NONE);
        JIT_EXIT_BUDGET
    }

    // Register mock JIT fn at slot 150 (within [100, 1124)) and step!
    jit_bridge::register_native_jit_fn(150, mock_jit_page);
    assert_eq!(vm_jit_register_compiled_page(page_a, page_a, 150), 0);
    // Out-of-range slot must be rejected.
    assert_eq!(vm_jit_register_compiled_page(page_b, page_b, 50), -1);

    // Reset PC to page_a and verify mock_jit_page executes via dispatch + slow helpers.
    try_with_state((), |st| {
        let Some(ActiveMachine::Single(m)) = st.machine.as_mut() else {
            panic!("expected Single machine");
        };
        m.cpu.pc = page_a;
        m.bus.ram.write_slice(data_pa + 0x40, &[0xAA; 64]).unwrap();
    });
    let ran2 = vm_step_batch_with_time(4, 1_001_000_000.0);
    assert!(ran2 >= 1);

    // Verify slow store, v128 copy, and dc_zva effects in guest RAM.
    try_with_state((), |st| {
        let Some(ActiveMachine::Single(m)) = st.machine.as_ref() else {
            panic!("expected Single machine");
        };
        let mut b8 = [0u8; 8];
        m.bus.ram.read_slice(data_pa + 8, &mut b8).unwrap();
        assert_eq!(u64::from_le_bytes(b8), 0x1122_3344_5566_7788 ^ 0xFF);
        let mut b16 = [0u8; 16];
        m.bus.ram.read_slice(data_pa + 0x20, &mut b16).unwrap();
        assert_eq!(u64::from_le_bytes(b16[0..8].try_into().unwrap()), 0x1122_3344_5566_7788);
        assert_eq!(
            u64::from_le_bytes(b16[8..16].try_into().unwrap()),
            0x1122_3344_5566_7788 ^ 0xFF
        );
        let mut z64 = [1u8; 64];
        m.bus.ram.read_slice(data_pa + 0x40, &mut z64).unwrap();
        assert_eq!(z64, [0u8; 64]);
    });

    // Trigger SMC via jit_slow_store on page_a -> must return JIT_EXIT_SMC and queue invalidation!
    let smc_rc = jit_slow_store(0, page_a, 0xD503_201F, 4);
    assert_eq!(smc_rc, JIT_EXIT_SMC);

    let mut inv_buf = [0u64; 8];
    let inv_n = unsafe { vm_jit_poll_invalidations(inv_buf.as_mut_ptr(), 8) };
    assert_eq!(inv_n, 1);
    assert_eq!(inv_buf[0], page_a);

    // Verify vm_jit_stats telemetry output.
    let mut jstats = [0u64; 8];
    unsafe { vm_jit_stats(jstats.as_mut_ptr()) };
    assert_eq!(jstats[0], 1, "jit_blocks");
    assert!(jstats[2] >= 20, "interp_insns");
    assert_eq!(jstats[5], 1, "jit_invalidations");
    assert_eq!(core::mem::size_of::<JitCpuState>(), 992);

    jit_bridge::clear_native_jit_fns();
    vm_destroy();
}

#[test]
fn wasm_entry_repeated_smp_metal_restore_reuses_ram_and_shm() {
    use kido_devices::memory::RAM_BASE;
    use kido_devices::pci::{SharedMemoryRegion, ShmBarConfig};
    use kido_devices::virtio::VirtioDevice;
    use kido_devices::SmpMachine;
    use kido_snapshot::{save_smp_snapshot, SnapshotCompression};
    use kido_virtio_metal::{DeviceCaps, VirtioMetal, DEFAULT_METAL_PCI_SLOT};

    vm_destroy();
    assert_eq!(smp::vm_smp_active_workers(), 0);
    assert_eq!(vm_configure_cpus(4), 4);
    assert_eq!(
        unsafe {
            vm_configure_metal(
                1,
                std::ptr::null(),
                0,
                16,
                16 * 1024 * 1024,
                256,
                256,
                64,
                32768,
                256,
                65535,
            )
        },
        0
    );

    let ram_size = 4 * 1024 * 1024;
    let shm_size = 16 * 1024 * 1024;
    let build_branch_snap = |ram_page_off: u64, ram_fill: u8, shm_off: u64, shm_fill: u8, cp: &[u8]| {
        let mut smp = SmpMachine::new(4, ram_size, 1_750_000_000).unwrap();
        smp.ram
            .write_slice(RAM_BASE + ram_page_off, &[ram_fill; 4096])
            .unwrap();
        let shm = SharedMemoryRegion::new(shm_size).unwrap();
        shm.write_bytes(shm_off, &[shm_fill; 64]).unwrap();
        let shm_cfg = ShmBarConfig::from_region(&shm).unwrap();
        let mut dev = VirtioMetal::new_async(shm, DeviceCaps::default());
        dev.set_metal_host_checkpoint(cp.to_vec());
        smp.attach_virtio_device_at_with_shm(
            DEFAULT_METAL_PCI_SLOT,
            Box::new(dev),
            Some(shm_cfg),
        )
        .unwrap();
        let (bytes, _stats) = save_smp_snapshot(&smp, SnapshotCompression::Lz4).unwrap();
        bytes
    };

    let snap_a = build_branch_snap(0x3000, 0xA5, 0x4000, 0x11, b"KMGP_BRANCH_A");
    let snap_b = build_branch_snap(0x6000, 0x5A, 0x8000, 0x22, b"KMGP_BRANCH_B");

    let rc0 = unsafe { vm_restore_snapshot(snap_a.as_ptr(), snap_a.len()) };
    assert_eq!(rc0, 0, "initial restore failed");

    let (initial_ram_ptr, initial_shm_ptr) = try_with_state((0usize, 0usize), |st| {
        let ram_ptr = match st.machine.as_ref().unwrap() {
            ActiveMachine::Smp(s) => s.ram.raw_ptr() as usize,
            ActiveMachine::Single(m) => m.bus.ram.raw_ptr() as usize,
        };
        let shm_ptr = unsafe { st.metal_shm.as_ref().unwrap().raw_ptr() as usize };
        (ram_ptr, shm_ptr)
    });
    assert_ne!(initial_ram_ptr, 0);
    assert_ne!(initial_shm_ptr, 0);

    // Simulate 16 rapid branch switches (save/release/restore alternating between A and B).
    for round in 0..16 {
        let use_b = (round % 2) == 0;
        let snap = if use_b { &snap_b } else { &snap_a };

        // Worker step with stale generation must exit cleanly and leave active workers at 0.
        assert_eq!(smp::vm_smp_worker_step(1, 0, 16, 0), -1);
        assert_eq!(smp::vm_smp_active_workers(), 0);

        vm_release_for_restore();
        let rc = unsafe { vm_restore_snapshot(snap.as_ptr(), snap.len()) };
        assert_eq!(rc, 0, "restore round {round} failed");

        let (ram_ptr, shm_ptr) = try_with_state((0usize, 0usize), |st| {
            let ram_ptr = match st.machine.as_ref().unwrap() {
                ActiveMachine::Smp(s) => s.ram.raw_ptr() as usize,
                ActiveMachine::Single(m) => m.bus.ram.raw_ptr() as usize,
            };
            let shm = st.metal_shm.as_ref().unwrap();
            let mut s_a = [0u8; 64];
            let mut s_b = [0u8; 64];
            shm.read_bytes(0x4000, &mut s_a).unwrap();
            shm.read_bytes(0x8000, &mut s_b).unwrap();
            if use_b {
                assert_eq!(s_a, [0u8; 64], "stale SHM from branch A must be zeroed");
                assert_eq!(s_b, [0x22u8; 64]);
            } else {
                assert_eq!(s_a, [0x11u8; 64]);
                assert_eq!(s_b, [0u8; 64], "stale SHM from branch B must be zeroed");
            }
            let shm_ptr = unsafe { shm.raw_ptr() as usize };
            (ram_ptr, shm_ptr)
        });
        assert_eq!(
            ram_ptr, initial_ram_ptr,
            "round {round} must reuse GuestRam in place"
        );
        assert_eq!(
            shm_ptr, initial_shm_ptr,
            "round {round} must reuse Metal SHM in place"
        );

        // Verify live save round-trip succeeds after every restore.
        let cp = if use_b { b"KMGP_ROUND_B" } else { b"KMGP_ROUND_A" };
        assert_eq!(
            unsafe { vm_metal_set_host_checkpoint(cp.as_ptr(), cp.len()) },
            0
        );
        assert_eq!(vm_save_snapshot(1), 0, "save round {round} failed");
        assert!(vm_snapshot_len() > 0);
        vm_snapshot_clear();
    }

    vm_destroy();
    assert_eq!(smp::vm_smp_active_workers(), 0);
}

#[test]
fn wasm_entry_sync_disk_staging_validation() {
    assert_eq!(vm_configure_sync_disk(0, 0), -1);
    assert_eq!(vm_configure_sync_disk(40 * 1024 * 1024 * 1024, 0), 0);
    vm_destroy();
}

#[test]
fn uefi_extra_disk_staging_validates_id_size_block_size_and_reset() {
    assert_eq!(vm_uefi_reset(), 0);
    // Reject disk_id 0, bad block size, and <512 byte size.
    assert_eq!(vm_uefi_add_extra_disk(0, 4096, 0, 512), -1);
    assert_eq!(vm_uefi_add_extra_disk(1, 4096, 0, 1000), -1);
    assert_eq!(vm_uefi_add_extra_disk(1, 256, 0, 512), -1);
    // Accept valid writable OPFS target disk + read-only 2048B virtio-win.iso.
    assert_eq!(
        vm_uefi_add_extra_disk(1, 40 * 1024 * 1024 * 1024, 0, 512),
        0
    );
    assert_eq!(vm_uefi_add_extra_disk(2, 877_373_440, 1, 2048), 0);
    // Duplicate disk_id rejected.
    assert_eq!(vm_uefi_add_extra_disk(1, 4096, 1, 512), -1);
    // Cap at 4 extra disks.
    assert_eq!(vm_uefi_add_extra_disk(3, 4096, 1, 512), 0);
    assert_eq!(vm_uefi_add_extra_disk(4, 4096, 1, 512), 0);
    assert_eq!(vm_uefi_add_extra_disk(5, 4096, 1, 512), -1);
    // Reset clears staged extra disks cleanly.
    assert_eq!(vm_uefi_reset(), 0);
    assert_eq!(vm_uefi_add_extra_disk(1, 4096, 1, 2048), 0);
    assert_eq!(vm_uefi_reset(), 0);
    vm_destroy();
}

#[test]
fn wasm_entry_parallel_lz4_snapshot_transaction_commit_and_abort() {
    use kido_devices::memory::RAM_BASE;
    use kido_devices::SmpMachine;
    use kido_snapshot::lz4_chunked::{
        parse_klz4_subheader, KLZ4_DIR_ENTRY_LEN, KLZ4_SUBHEADER_LEN,
    };
    use kido_snapshot::{
        inspect_snapshot_header, save_smp_snapshot, SnapshotCompression, HEADER_LEN,
    };

    vm_destroy();
    assert_eq!(vm_configure_cpus(4), 4);

    let ram_size = 4 * 1024 * 1024;
    let mut smp = SmpMachine::new(4, ram_size, 1_750_000_000).unwrap();
    smp.ram.write_slice(RAM_BASE + 0x2000, &[0x7eu8; 4096]).unwrap();
    smp.ram
        .write_slice(RAM_BASE + 2 * 1024 * 1024, &[0x3cu8; 4096])
        .unwrap();
    let (snap_bytes, _stats) = save_smp_snapshot(&smp, SnapshotCompression::Lz4Chunked).unwrap();

    // Restore initially via normal vm_restore_snapshot (proves Lz4Chunked works through legacy FFI too).
    assert_eq!(
        unsafe { vm_restore_snapshot(snap_bytes.as_ptr(), snap_bytes.len()) },
        0
    );

    // Prepare parallel state export without copying RAM.
    assert_eq!(vm_snapshot_prepare_parallel_state(512), 0);
    let mut meta = [0u64; 12];
    assert_eq!(unsafe { vm_snapshot_parallel_meta(meta.as_mut_ptr()) }, 0);
    assert_eq!(meta[0], 2); // v2
    assert_ne!(meta[2], 0); // ram_ptr
    assert_eq!(meta[3], RAM_BASE);
    assert_eq!(meta[4], ram_size as u64);
    assert_eq!(meta[5], 512); // chunk_pages
    assert_eq!(meta[6], 2); // num_chunks = 4 MiB / 2 MiB
    assert!(meta[9] > 0); // state_stored_len
    assert_ne!(meta[11], 0); // state_stored_ptr
    vm_snapshot_clear();

    // Begin parallel restore transaction, verify abort parks RAM cleanly for reuse.
    let hdr = inspect_snapshot_header(&snap_bytes).unwrap();
    let sub = parse_klz4_subheader(&snap_bytes[HEADER_LEN..], &hdr).unwrap();
    let dir_bytes = (sub.num_chunks as usize) * KLZ4_DIR_ENTRY_LEN;
    let state_start = HEADER_LEN + KLZ4_SUBHEADER_LEN + dir_bytes;
    let state_end = state_start + sub.state_stored_len as usize;

    let mut out_meta = [0u64; 7];
    let rc_begin1 = unsafe {
        vm_restore_snapshot_parallel_begin(
            snap_bytes.as_ptr(),
            HEADER_LEN,
            snap_bytes[HEADER_LEN..].as_ptr(),
            KLZ4_SUBHEADER_LEN,
            snap_bytes[state_start..state_end].as_ptr(),
            sub.state_stored_len as usize,
            out_meta.as_mut_ptr(),
        )
    };
    assert_eq!(rc_begin1, 0);
    let ram_ptr_1 = out_meta[0];
    let tx_id_1 = out_meta[6] as u32;
    assert_ne!(ram_ptr_1, 0);
    assert_ne!(tx_id_1, 0);
    assert_eq!(out_meta[1], ram_size as u64);
    assert_eq!(out_meta[2], 1); // reused GuestRam from active VM
    assert_eq!(out_meta[3], 4); // 4 vCPUs
    // Before commit, global SMP generation must be 0 (not exposed to secondary workers).
    assert_eq!(smp::vm_smp_generation(), 0);

    // Mismatched tx_id must NOT abort or commit an active pending restore.
    assert_eq!(vm_restore_snapshot_parallel_abort(tx_id_1.wrapping_add(99)), 0);
    assert_eq!(vm_restore_snapshot_parallel_commit(tx_id_1.wrapping_add(99)), -1);

    // Matching abort returns GuestRam to reusable pool without exposing partial VM.
    assert_eq!(vm_restore_snapshot_parallel_abort(tx_id_1), 1);
    assert_eq!(vm_restore_snapshot_parallel_commit(tx_id_1), -1);

    // Second begin gets a strictly newer tx_id and reuses the parked GuestRam buffer.
    let mut out_meta2 = [0u64; 7];
    let rc_begin2 = unsafe {
        vm_restore_snapshot_parallel_begin(
            snap_bytes.as_ptr(),
            HEADER_LEN,
            snap_bytes[HEADER_LEN..].as_ptr(),
            KLZ4_SUBHEADER_LEN,
            snap_bytes[state_start..state_end].as_ptr(),
            sub.state_stored_len as usize,
            out_meta2.as_mut_ptr(),
        )
    };
    assert_eq!(rc_begin2, 0);
    let tx_id_2 = out_meta2[6] as u32;
    assert_ne!(tx_id_2, tx_id_1);
    assert_eq!(out_meta2[0], ram_ptr_1);
    assert_eq!(out_meta2[2], 1);
    // Stale tx_id_1 cannot abort tx_id_2!
    assert_eq!(vm_restore_snapshot_parallel_abort(tx_id_1), 0);
    assert_eq!(vm_restore_snapshot_parallel_commit(tx_id_2), 0);
    assert!(smp::vm_smp_generation() > 0);
    assert_eq!(smp::vm_smp_num_vcpus(), 4);

    // vm_destroy clears any pending parallel restore and parallel metadata cleanly.
    let mut out_meta3 = [0u64; 7];
    assert_eq!(
        unsafe {
            vm_restore_snapshot_parallel_begin(
                snap_bytes.as_ptr(),
                HEADER_LEN,
                snap_bytes[HEADER_LEN..].as_ptr(),
                KLZ4_SUBHEADER_LEN,
                snap_bytes[state_start..state_end].as_ptr(),
                sub.state_stored_len as usize,
                out_meta3.as_mut_ptr(),
            )
        },
        0
    );
    let tx_id_3 = out_meta3[6] as u32;
    vm_destroy();
    assert_eq!(vm_restore_snapshot_parallel_commit(tx_id_3), -1);

    // Format/CRC corruption returns distinct code -3 (not -1 environment failure).
    let mut bad_hdr = snap_bytes.clone();
    bad_hdr[0] ^= 0xff;
    let mut bad_meta = [0u64; 7];
    let rc_corrupt_begin = unsafe {
        vm_restore_snapshot_parallel_begin(
            bad_hdr.as_ptr(),
            HEADER_LEN,
            snap_bytes[HEADER_LEN..].as_ptr(),
            KLZ4_SUBHEADER_LEN,
            snap_bytes[state_start..state_end].as_ptr(),
            sub.state_stored_len as usize,
            bad_meta.as_mut_ptr(),
        )
    };
    assert_eq!(rc_corrupt_begin, -3);
    assert_eq!(
        unsafe { vm_restore_snapshot(bad_hdr.as_ptr(), bad_hdr.len()) },
        -3
    );
    vm_destroy();
}
