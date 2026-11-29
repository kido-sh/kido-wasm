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
fn metal_live_snapshot_roundtrips_clients_buffers_shm_and_host_state() {
    let (mut vm, shm) = make_probed_metal_vm(2 * 1024 * 1024);
    let mut avail = 0u16;

    // Open client + write non-zero BAR4 SHM bytes + attach opaque host checkpoint blob.
    let resp = send_vq0_rpc(
        &mut vm,
        &mut avail,
        &KmtlReqHdr::new(KmtlOpcode::ClientOpen, 7, 0, 0, 0),
    );
    assert_eq!(resp.status, 0);

    // Create a queue (immediate in AsyncHost mode, no pending host op).
    let q_resp = send_vq0_rpc(
        &mut vm,
        &mut avail,
        &KmtlReqHdr::new(KmtlOpcode::CreateQueue, 7, 0, 0, 0),
    );
    assert_eq!(q_resp.status, 0);
    let q_handle = q_resp.handle;
    assert!(q_handle >= 1);

    // Create a buffer (async in AsyncHost mode -> complete it cleanly).
    let _ = send_vq0_rpc(
        &mut vm,
        &mut avail,
        &KmtlReqHdr::new(KmtlOpcode::CreateBuffer, 7, 0, 32768, 0),
    );
    assert!(vm.has_pending_metal_req());
    // While async host request is in-flight, snapshot must be rejected as busy.
    let busy_err = save_snapshot(&vm, SnapshotCompression::Raw).unwrap_err();
    assert!(
        busy_err.contains("pending async"),
        "unexpected err while in-flight: {busy_err}"
    );
    let req_buf = vm.take_metal_req().unwrap();
    let req_id = u64::from_le_bytes(req_buf[0..8].try_into().unwrap());
    let buf_handle = u64::from_le_bytes(req_buf[16..24].try_into().unwrap());
    let shm_off = u64::from_le_bytes(req_buf[24..32].try_into().unwrap());
    vm.complete_metal_req(req_id, 0, 0, 0, &[]).unwrap();
    assert!(!vm.has_pending_metal_req());

    // Populate live buffer data in BAR4 SHM and attach host checkpoint payload.
    shm.write_bytes(shm_off, &[0xDE, 0xAD, 0xBE, 0xEF]).unwrap();
    let host_blob = b"KMGP\x01\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00{}".to_vec();
    vm.set_metal_host_checkpoint(host_blob.clone());

    for comp in [
        SnapshotCompression::Raw,
        SnapshotCompression::Lz4,
        SnapshotCompression::Deflate,
    ] {
        let (blob, _stats) = save_snapshot(&vm, comp).expect("live Metal snapshot must succeed");
        let mut restored_shm: Option<SharedMemoryRegion> = None;
        let mut restored_host = Vec::new();
        let (mut restored, hdr) = restore_snapshot_with_metal(&blob, Vec::new(), |ms| {
            let live = ms.live.as_ref().expect("live metal state expected");
            restored_host = live.host_state.clone();
            assert_eq!(live.clients.len(), 1);
            assert_eq!(live.clients[0].0, 7);
            assert_eq!(live.buffers.len(), 1);
            assert_eq!(live.buffers[0].handle, buf_handle);
            assert_eq!(live.queues.len(), 1);
            assert_eq!(live.queues[0].handle, q_handle);
            let s = SharedMemoryRegion::new(ms.shm_size as usize)?;
            let cfg = ShmBarConfig::from_region(&s)?;
            let dev = VirtioMetal::from_snapshot_async(s.clone(), test_caps("Restored Live"), ms)?;
            restored_shm = Some(s);
            Ok((Box::new(dev), cfg))
        })
        .expect("live Metal restore must succeed");
        assert_ne!(hdr.flags & kido_snapshot::SNAPSHOT_FLAG_METAL_LIVE, 0);
        assert_eq!(restored_host, host_blob);

        // Verify BAR4 SHM bytes survived bit-exact and are isolated from parent.
        let mut readback = [0u8; 4];
        restored_shm
            .as_ref()
            .unwrap()
            .read_bytes(shm_off, &mut readback)
            .unwrap();
        assert_eq!(readback, [0xDE, 0xAD, 0xBE, 0xEF]);
        restored_shm
            .as_ref()
            .unwrap()
            .write_bytes(shm_off, &[1, 2, 3, 4])
            .unwrap();
        let mut parent_rb = [0u8; 4];
        shm.read_bytes(shm_off, &mut parent_rb).unwrap();
        assert_eq!(parent_rb, [0xDE, 0xAD, 0xBE, 0xEF]);

        // Verify restored VM can destroy the restored queue handle and allocate new handles
        // without colliding with existing handles or SHM spans.
        let mut post_avail = avail;
        let dq = send_vq0_rpc(
            &mut restored,
            &mut post_avail,
            &KmtlReqHdr::new(KmtlOpcode::DestroyQueue, 7, q_handle, 0, 0),
        );
        assert_eq!(dq.status, 0);

        let _ = send_vq0_rpc(
            &mut restored,
            &mut post_avail,
            &KmtlReqHdr::new(KmtlOpcode::CreateBuffer, 7, 0, 16384, 0),
        );
        let req2 = restored.take_metal_req().unwrap();
        let buf2_handle = u64::from_le_bytes(req2[16..24].try_into().unwrap());
        let buf2_off = u64::from_le_bytes(req2[24..32].try_into().unwrap());
        assert!(buf2_handle > buf_handle);
        assert!(buf2_off >= shm_off + 32768);
    }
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
