//! Snapshot & restore tests for idle VirtioMetal devices and rejection of active/corrupted states.

use std::sync::Arc;

use kido_arm64_core::SystemBus;
use kido_devices::boot::{PCIE_ECAM_HIGH_BASE, PCIE_MMIO64_BASE};
use kido_devices::memory::RAM_BASE;
use kido_devices::pci::{
    NullShmBarBackend, SharedMemoryRegion, ShmBarConfig, VIRTIO_COMMON_OFF, VIRTIO_NOTIFY_OFF,
};
use kido_devices::virtio::{
    VIRTIO_STATUS_ACKNOWLEDGE, VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK,
    VIRTIO_STATUS_FEATURES_OK,
};
use kido_devices::Machine;
use kido_snapshot::{
    restore_snapshot, restore_snapshot_with_metal, save_snapshot, SnapshotCompression,
};
use kido_virtio_metal::{
    DeviceCaps, KmtlOpcode, KmtlReqHdr, KmtlRespHdr, KmtlStatus, VirtioMetal,
    DEFAULT_METAL_PCI_SLOT, KMTL_RESP_HDR_LEN,
};

const BAR0_BASE: u64 = 0x1000_0000;
const BAR4_BASE: u64 = PCIE_MMIO64_BASE + 0x0400_0000;
const DESC_GPA: u64 = RAM_BASE + 0x1000;
const AVAIL_GPA: u64 = RAM_BASE + 0x2000;
const USED_GPA: u64 = RAM_BASE + 0x3000;
const REQ_GPA: u64 = RAM_BASE + 0x10_0000;
const RESP_GPA: u64 = RAM_BASE + 0x20_0000;

fn test_caps(name: &str) -> DeviceCaps {
    DeviceCaps {
        name: name.to_string(),
        ..DeviceCaps::default()
    }
}

fn make_probed_metal_vm(shm_bytes: usize) -> (Machine, SharedMemoryRegion) {
    let mut vm = Machine::new(4 * 1024 * 1024, 1_750_000_000).unwrap();
    let shm = SharedMemoryRegion::new(shm_bytes).unwrap();
    let shm_cfg = ShmBarConfig::from_region(&shm).unwrap();
    let vdev = VirtioMetal::new_async(shm.clone(), test_caps("Snapshot Test GPU"));
    vm.attach_virtio_device_at_with_shm(DEFAULT_METAL_PCI_SLOT, Box::new(vdev), Some(shm_cfg))
        .unwrap();

    let ecam = PCIE_ECAM_HIGH_BASE + ((DEFAULT_METAL_PCI_SLOT as u64) << 15);
    vm.bus.mmio_write(ecam + 0x10, 4, BAR0_BASE);
    vm.bus.mmio_write(ecam + 0x20, 4, BAR4_BASE as u32 as u64);
    vm.bus.mmio_write(ecam + 0x24, 4, (BAR4_BASE >> 32) as u32 as u64);
    vm.bus.mmio_write(ecam + 0x04, 2, 0x0006);

    let common = BAR0_BASE + VIRTIO_COMMON_OFF as u64;
    vm.bus.mmio_write(common + 0x14, 1, 0);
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
    vm.bus.mmio_write(common + 0x20, 8, DESC_GPA);
    vm.bus.mmio_write(common + 0x28, 8, AVAIL_GPA);
    vm.bus.mmio_write(common + 0x30, 8, USED_GPA);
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
    (vm, shm)
}

fn send_vq0_rpc(vm: &mut Machine, avail_idx: &mut u16, req: &KmtlReqHdr) -> KmtlRespHdr {
    let req_bytes = req.encode();
    vm.bus.ram.write_slice(REQ_GPA, &req_bytes).unwrap();
    vm.bus.ram.zero_range(RESP_GPA, KMTL_RESP_HDR_LEN + 256).unwrap();

    vm.bus.ram.write_slice(DESC_GPA, &REQ_GPA.to_le_bytes()).unwrap();
    vm.bus
        .ram
        .write_slice(DESC_GPA + 8, &(req_bytes.len() as u32).to_le_bytes())
        .unwrap();
    vm.bus.ram.write_slice(DESC_GPA + 12, &1u16.to_le_bytes()).unwrap();
    vm.bus.ram.write_slice(DESC_GPA + 14, &1u16.to_le_bytes()).unwrap();

    let d1 = DESC_GPA + 16;
    vm.bus.ram.write_slice(d1, &RESP_GPA.to_le_bytes()).unwrap();
    vm.bus
        .ram
        .write_slice(d1 + 8, &((KMTL_RESP_HDR_LEN + 256) as u32).to_le_bytes())
        .unwrap();
    vm.bus.ram.write_slice(d1 + 12, &2u16.to_le_bytes()).unwrap();
    vm.bus.ram.write_slice(d1 + 14, &0u16.to_le_bytes()).unwrap();

    let ring_slot = (*avail_idx as u64) % 16;
    vm.bus
        .ram
        .write_slice(AVAIL_GPA + 4 + ring_slot * 2, &0u16.to_le_bytes())
        .unwrap();
    *avail_idx = avail_idx.wrapping_add(1);
    vm.bus
        .ram
        .write_slice(AVAIL_GPA + 2, &avail_idx.to_le_bytes())
        .unwrap();
    vm.bus.mmio_write(BAR0_BASE + VIRTIO_NOTIFY_OFF as u64, 2, 0);

    let mut out = [0u8; KMTL_RESP_HDR_LEN];
    vm.bus.ram.read_slice(RESP_GPA, &mut out).unwrap();
    KmtlRespHdr::decode(&out).unwrap()
}

#[test]
fn idle_metal_snapshot_restore_preserves_bar4_and_allows_post_restore_rpc() {
    let shm_size = 4 * 1024 * 1024;
    let (mut vm, _shm) = make_probed_metal_vm(shm_size);
    let mut avail = 0u16;

    // VirtioMetal.kext calls GetDeviceInfo during start() and remains idle.
    let resp = send_vq0_rpc(
        &mut vm,
        &mut avail,
        &KmtlReqHdr::new(KmtlOpcode::GetDeviceInfo, 0, 0, 0, 0),
    );
    assert_eq!(resp.status, KmtlStatus::Ok as i32);

    for comp in [
        SnapshotCompression::Raw,
        SnapshotCompression::Lz4,
        SnapshotCompression::Deflate,
    ] {
        let (blob, _stats) = save_snapshot(&vm, comp).expect("idle Metal snapshot should succeed");

        // Plain restore_snapshot without metal factory must cleanly error.
        assert!(restore_snapshot(&blob, Vec::new()).is_err());

        // Restore with fresh async VirtioMetal + SHM at exact restored active_bar4.
        let mut restored_shm: Option<SharedMemoryRegion> = None;
        let (mut restored, _hdr) = restore_snapshot_with_metal(&blob, Vec::new(), |ms| {
            assert_eq!(ms.shm_size, shm_size as u64);
            let s = SharedMemoryRegion::new(ms.shm_size as usize)?;
            let cfg = ShmBarConfig::from_region(&s)?;
            let dev = VirtioMetal::new_async(s.clone(), test_caps("Restored GPU"));
            restored_shm = Some(s);
            Ok((Box::new(dev), cfg))
        })
        .expect("restore_snapshot_with_metal should succeed");

        // Guest MMIO write to BAR4 lands directly in restored SHM!
        restored.bus.mmio_write(BAR4_BASE + 0x100, 4, 0xCAFE_BABE);
        let mut readback = [0u8; 4];
        restored_shm
            .as_ref()
            .unwrap()
            .read_bytes(0x100, &mut readback)
            .unwrap();
        assert_eq!(u32::from_le_bytes(readback), 0xCAFE_BABE);
        assert_eq!(restored.bus.mmio_read(BAR4_BASE + 0x100, 4), 0xCAFE_BABE);

        // Post-restore VQ0 RPC works immediately without re-probing!
        let mut post_avail = avail;
        let resp = send_vq0_rpc(
            &mut restored,
            &mut post_avail,
            &KmtlReqHdr::new(KmtlOpcode::ClientOpen, 42, 0, 0, 0),
        );
        assert_eq!(resp.status, KmtlStatus::Ok as i32);

        // Unavailable stub restore also succeeds with zero SHM allocation.
        let (mut stub_vm, _) = restore_snapshot_with_metal(&blob, Vec::new(), |ms| {
            let dev = VirtioMetal::new_unavailable(ms.shm_size, "no WebGPU")?;
            let cfg = ShmBarConfig::new(ms.shm_size, Arc::new(NullShmBarBackend))?;
            Ok((Box::new(dev), cfg))
        })
        .expect("unavailable Metal restore should succeed");
        let mut stub_avail = avail;
        let stub_resp = send_vq0_rpc(
            &mut stub_vm,
            &mut stub_avail,
            &KmtlReqHdr::new(KmtlOpcode::ClientOpen, 99, 0, 0, 0),
        );
        assert_eq!(stub_resp.status, KmtlStatus::ErrUnsupp as i32);
    }
}

#[test]
fn metal_snapshot_rejected_when_active_or_dirty() {
    let (mut vm, shm) = make_probed_metal_vm(2 * 1024 * 1024);
    let mut avail = 0u16;

    // Reject if SHM has non-zero data even with 0 clients.
    shm.write_bytes(0, &[1, 2, 3, 4]).unwrap();
    let err = save_snapshot(&vm, SnapshotCompression::Raw).unwrap_err();
    assert!(err.contains("non-zero"), "unexpected err: {err}");
    shm.fill_bytes(0, 4, 0).unwrap();
    assert!(save_snapshot(&vm, SnapshotCompression::Raw).is_ok());

    // Reject if a Metal client is open.
    let resp = send_vq0_rpc(
        &mut vm,
        &mut avail,
        &KmtlReqHdr::new(KmtlOpcode::ClientOpen, 1, 0, 0, 0),
    );
    assert_eq!(resp.status, 0);
    let err = save_snapshot(&vm, SnapshotCompression::Raw).unwrap_err();
    assert!(err.contains("active client"), "unexpected err: {err}");

    // Closing the client returns the device to idle so snapshot succeeds again.
    let resp = send_vq0_rpc(
        &mut vm,
        &mut avail,
        &KmtlReqHdr::new(KmtlOpcode::ClientClose, 1, 0, 0, 0),
    );
    assert_eq!(resp.status, 0);
    assert!(save_snapshot(&vm, SnapshotCompression::Raw).is_ok());
}

#[test]
fn metal_snapshot_rejects_mismatched_factory_shm_size() {
    let (vm, _shm) = make_probed_metal_vm(4 * 1024 * 1024);
    let (blob, _) = save_snapshot(&vm, SnapshotCompression::Raw).unwrap();

    // Factory returning wrong SHM size must fail validation.
    let res = restore_snapshot_with_metal(&blob, Vec::new(), |_ms| {
        let s = SharedMemoryRegion::new(2 * 1024 * 1024)?;
        let cfg = ShmBarConfig::from_region(&s)?;
        let dev = VirtioMetal::new_async(s, test_caps("Wrong Size"));
        Ok((Box::new(dev), cfg))
    });
    assert!(res.is_err());
}

#[test]
fn metal_snapshot_rejects_tampered_config_and_active_bar4_mismatch() {
    let (vm, _shm) = make_probed_metal_vm(4 * 1024 * 1024);
    let mut state = vm.snapshot_state().unwrap();
    let ram_bytes = vm.bus.ram.as_slice().to_vec();

    // H-5(1): active_bar4 == 0 while config space encodes mapped BAR4 must be rejected.
    let mut bad_bar4 = state.clone();
    bad_bar4.pci.slots[0].active_bar4 = 0;
    let ram1 = kido_devices::memory::GuestRam::from_vec(RAM_BASE, ram_bytes.clone());
    let err = Machine::from_snapshot_with_devices(
        ram1,
        bad_bar4,
        Vec::new(),
        |_| unreachable!(),
        |ms| {
            let s = SharedMemoryRegion::new(ms.shm_size as usize)?;
            let cfg = ShmBarConfig::from_region(&s)?;
            Ok((Box::new(VirtioMetal::new_async(s, test_caps("T"))), cfg))
        },
    )
    .err()
    .expect("must reject active_bar4=0 when config BAR4 is mapped");
    assert!(err.contains("active_bar4"), "unexpected err: {err}");

    // H-5(2): tampered SHM capability bytes in config[0x40..] must be rejected.
    let mut bad_cap = state.clone();
    bad_cap.pci.slots[0].config[0x84 + 4] = 2; // spoof SHM BAR index
    let ram2 = kido_devices::memory::GuestRam::from_vec(RAM_BASE, ram_bytes.clone());
    let err = Machine::from_snapshot_with_devices(
        ram2,
        bad_cap,
        Vec::new(),
        |_| unreachable!(),
        |ms| {
            let s = SharedMemoryRegion::new(ms.shm_size as usize)?;
            let cfg = ShmBarConfig::from_region(&s)?;
            Ok((Box::new(VirtioMetal::new_async(s, test_caps("T"))), cfg))
        },
    )
    .err()
    .expect("must reject tampered capability list");
    assert!(err.contains("capability list"), "unexpected err: {err}");

    // H-5(3): disabled VQ with next_avail != next_used must be rejected.
    state.pci.slots[0].virtio.queues[1].enabled = false;
    state.pci.slots[0].virtio.queues[1].next_avail = 3;
    state.pci.slots[0].virtio.queues[1].next_used = 1;
    let ram3 = kido_devices::memory::GuestRam::from_vec(RAM_BASE, ram_bytes);
    let err = Machine::from_snapshot_with_devices(
        ram3,
        state,
        Vec::new(),
        |_| unreachable!(),
        |ms| {
            let s = SharedMemoryRegion::new(ms.shm_size as usize)?;
            let cfg = ShmBarConfig::from_region(&s)?;
            Ok((Box::new(VirtioMetal::new_async(s, test_caps("T"))), cfg))
        },
    )
    .err()
    .expect("must reject unconsumed descriptors on disabled VQ");
    assert!(err.contains("unconsumed descriptors"), "unexpected err: {err}");
}
