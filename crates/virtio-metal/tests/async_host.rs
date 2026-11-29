//! Integration tests for async host-delegated VirtioMetal mode (browser WebGPU path).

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
use kido_virtio_metal::{
    DeviceCaps, HostMetalOp, KmtlCmd, KmtlFunctionReq, KmtlOpcode, KmtlReqHdr, KmtlRespHdr,
    KmtlStatus, VirtioMetal, DEFAULT_METAL_PCI_SLOT, KMTL_COMMIT_WAIT_COMPLETED, KMTL_RESP_HDR_LEN,
};
use std::sync::Arc;

const DESC_GPA: u64 = RAM_BASE + 0x1000;
const AVAIL_GPA: u64 = RAM_BASE + 0x2000;
const USED_GPA: u64 = RAM_BASE + 0x3000;
const REQ_GPA: u64 = RAM_BASE + 0x10_0000;
const RESP_GPA: u64 = RAM_BASE + 0x30_0000;
const BAR0_BASE: u64 = 0x1000_0000;
const BAR4_BASE: u64 = PCIE_MMIO64_BASE;

fn setup_machine_with_metal(vdev: VirtioMetal, shm_cfg: ShmBarConfig) -> Machine {
    let mut vm = Machine::new(16 * 1024 * 1024, 1_750_000_000).unwrap();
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
    vm.bus.mmio_write(common + 0x18, 2, 128);
    vm.bus.mmio_write(common + 0x1c, 2, 1);
    vm.bus.mmio_write(
        common + 0x14,
        1,
        (VIRTIO_STATUS_ACKNOWLEDGE
            | VIRTIO_STATUS_DRIVER
            | VIRTIO_STATUS_FEATURES_OK
            | VIRTIO_STATUS_DRIVER_OK) as u64,
    );
    vm
}

fn submit_vq0(
    vm: &mut Machine,
    avail_idx: &mut u16,
    slot_idx: u16,
    req: &KmtlReqHdr,
    in_payload: &[u8],
    out_cap: usize,
) -> (u64, usize) {
    let mut req_bytes = Vec::with_capacity(40 + in_payload.len());
    req_bytes.extend_from_slice(&req.encode());
    req_bytes.extend_from_slice(in_payload);
    let this_req_gpa = REQ_GPA + (slot_idx as u64) * 4096;
    let this_resp_gpa = RESP_GPA + (slot_idx as u64) * 4096;
    let total_out = KMTL_RESP_HDR_LEN + out_cap;
    vm.bus.ram.write_slice(this_req_gpa, &req_bytes).unwrap();
    vm.bus.ram.zero_range(this_resp_gpa, total_out).unwrap();

    let d0_idx = (slot_idx * 2) % 128;
    let d1_idx = (d0_idx + 1) % 128;
    let d0 = DESC_GPA + (d0_idx as u64) * 16;
    vm.bus.ram.write_slice(d0, &this_req_gpa.to_le_bytes()).unwrap();
    vm.bus
        .ram
        .write_slice(d0 + 8, &(req_bytes.len() as u32).to_le_bytes())
        .unwrap();
    vm.bus.ram.write_slice(d0 + 12, &1u16.to_le_bytes()).unwrap();
    vm.bus.ram.write_slice(d0 + 14, &d1_idx.to_le_bytes()).unwrap();

    let d1 = DESC_GPA + (d1_idx as u64) * 16;
    vm.bus.ram.write_slice(d1, &this_resp_gpa.to_le_bytes()).unwrap();
    vm.bus
        .ram
        .write_slice(d1 + 8, &(total_out as u32).to_le_bytes())
        .unwrap();
    vm.bus.ram.write_slice(d1 + 12, &2u16.to_le_bytes()).unwrap();
    vm.bus.ram.write_slice(d1 + 14, &0u16.to_le_bytes()).unwrap();

    let ring_slot = (*avail_idx as u64) % 128;
    vm.bus
        .ram
        .write_slice(AVAIL_GPA + 4 + ring_slot * 2, &d0_idx.to_le_bytes())
        .unwrap();
    *avail_idx = avail_idx.wrapping_add(1);
    vm.bus
        .ram
        .write_slice(AVAIL_GPA + 2, &avail_idx.to_le_bytes())
        .unwrap();
    vm.bus.mmio_write(BAR0_BASE + VIRTIO_NOTIFY_OFF as u64, 2, 0);
    (this_resp_gpa, total_out)
}

fn read_used_idx(vm: &Machine) -> u16 {
    let mut b = [0u8; 2];
    vm.bus.ram.read_slice(USED_GPA + 2, &mut b).unwrap();
    u16::from_le_bytes(b)
}

fn read_resp(vm: &Machine, resp_gpa: u64, total_out: usize) -> (KmtlRespHdr, Vec<u8>) {
    let mut out = vec![0u8; total_out];
    vm.bus.ram.read_slice(resp_gpa, &mut out).unwrap();
    let hdr = KmtlRespHdr::decode(&out[..KMTL_RESP_HDR_LEN]).unwrap();
    let extra = out[KMTL_RESP_HDR_LEN..KMTL_RESP_HDR_LEN + hdr.extra_len as usize].to_vec();
    (hdr, extra)
}

fn decode_host_hdr(pkt: &[u8]) -> (u64, u32, u64) {
    assert!(pkt.len() >= 24);
    let req_id = u64::from_le_bytes(pkt[0..8].try_into().unwrap());
    let op = u32::from_le_bytes(pkt[8..12].try_into().unwrap());
    let handle = u64::from_le_bytes(pkt[16..24].try_into().unwrap());
    (req_id, op, handle)
}

fn test_caps(name: &str) -> DeviceCaps {
    DeviceCaps {
        name: name.to_string(),
        ..DeviceCaps::default()
    }
}

#[test]
fn async_host_full_lifecycle_and_irq() {
    let shm = SharedMemoryRegion::new(4 * 1024 * 1024).unwrap();
    let shm_cfg = ShmBarConfig::from_region(&shm).unwrap();
    let mut caps = test_caps("Chrome WebGPU Test");
    caps.max_buffer_length = 4 * 1024 * 1024;
    let vdev = VirtioMetal::new_async(shm.clone(), caps);
    let mut vm = setup_machine_with_metal(vdev, shm_cfg);
    let mut avail = 0u16;

    // 1. GetDeviceInfo completes synchronously without enqueuing a host job.
    let (resp_gpa, total) = submit_vq0(
        &mut vm,
        &mut avail,
        0,
        &KmtlReqHdr::new(KmtlOpcode::GetDeviceInfo, 0, 0, 0, 0),
        &[],
        256,
    );
    assert!(!vm.has_pending_metal_req());
    assert_eq!(read_used_idx(&vm), 1);
    let (hdr, extra) = read_resp(&vm, resp_gpa, total);
    assert_eq!(hdr.status, KmtlStatus::Ok as i32);
    assert!(String::from_utf8_lossy(&extra).contains("Chrome WebGPU Test"));

    // 2. ClientOpen completes synchronously.
    let (resp_gpa, total) = submit_vq0(
        &mut vm,
        &mut avail,
        1,
        &KmtlReqHdr::new(KmtlOpcode::ClientOpen, 7, 0, 0, 0),
        &[],
        0,
    );
    assert_eq!(read_used_idx(&vm), 2);
    assert_eq!(read_resp(&vm, resp_gpa, total).0.status, 0);

    // 3. CreateBuffer defers to host, yields batch, then completes via complete_metal_req!
    let (resp_gpa, total) = submit_vq0(
        &mut vm,
        &mut avail,
        2,
        &KmtlReqHdr::new(KmtlOpcode::CreateBuffer, 7, 0, 4096, 0),
        &[],
        0,
    );
    assert!(vm.has_pending_metal_req());
    assert!(vm.bus.should_yield_batch());
    assert_eq!(read_used_idx(&vm), 2, "must not mark used until host completes");
    let pkt = vm.take_metal_req().expect("expected host packet");
    let (req_id, op, buf_handle) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::CreateBuffer as u32);
    assert!(buf_handle > 0);
    vm.complete_metal_req(req_id, 0, 0, 0, &[]).unwrap();
    assert_eq!(read_used_idx(&vm), 3);
    let (hdr, _) = read_resp(&vm, resp_gpa, total);
    assert_eq!(hdr.status, 0);
    assert_eq!(hdr.handle, buf_handle);
    assert_eq!(hdr.arg1, 16384);

    // 4. CreateLibraryData -> CreateFunction -> CreateComputePipeline -> CreateQueue -> Commit -> ClientClose
    let (resp_gpa, total) = submit_vq0(
        &mut vm,
        &mut avail,
        3,
        &KmtlReqHdr::new(KmtlOpcode::CreateLibraryData, 7, 0, 0, 0),
        b"MTLBdummy",
        128,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, op, lib_handle) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::CreateLibraryData as u32);
    vm.complete_metal_req(req_id, 0, 0, 0, b"matmul_tiled\0")
        .unwrap();
    let (hdr, extra) = read_resp(&vm, resp_gpa, total);
    assert_eq!(hdr.status, 0);
    assert_eq!(hdr.handle, lib_handle);
    assert_eq!(extra, b"matmul_tiled\0");

    let mut fn_req = Vec::new();
    let name = b"matmul_tiled";
    fn_req.extend_from_slice(
        &KmtlFunctionReq {
            name_len: name.len() as u32,
            num_constants: 0,
        }
        .encode(),
    );
    fn_req.extend_from_slice(name);
    while fn_req.len() % 8 != 0 {
        fn_req.push(0);
    }
    let (resp_gpa, total) = submit_vq0(
        &mut vm,
        &mut avail,
        4,
        &KmtlReqHdr::new(KmtlOpcode::CreateFunction, 7, lib_handle, 0, 0),
        &fn_req,
        0,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, op, fn_handle) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::CreateFunction as u32);
    vm.complete_metal_req(req_id, 0, 0, 0, &[]).unwrap();
    assert_eq!(read_resp(&vm, resp_gpa, total).0.handle, fn_handle);

    let (resp_gpa, total) = submit_vq0(
        &mut vm,
        &mut avail,
        5,
        &KmtlReqHdr::new(KmtlOpcode::CreateComputePipeline, 7, fn_handle, 0, 0),
        &[],
        0,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, op, pso_handle) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::CreateComputePipeline as u32);
    vm.complete_metal_req(req_id, 0, 256 | (32u64 << 32), 0, &[])
        .unwrap();
    let (hdr, _) = read_resp(&vm, resp_gpa, total);
    assert_eq!(hdr.handle, pso_handle);
    assert_eq!(hdr.arg0 & 0xFFFF_FFFF, 256);

    let (resp_gpa, total) = submit_vq0(
        &mut vm,
        &mut avail,
        6,
        &KmtlReqHdr::new(KmtlOpcode::CreateQueue, 7, 0, 0, 0),
        &[],
        0,
    );
    let queue_handle = read_resp(&vm, resp_gpa, total).0.handle;
    assert!(queue_handle > 0);

    // Commit a compute dispatch (including concurrent flag = 1 as emitted by KidoMetalCommand.m)
    let mut cmd_bytes = Vec::new();
    let mut begin = KmtlCmd::BeginCompute.encode();
    begin[2..4].copy_from_slice(&1u16.to_le_bytes()); // MTLDispatchTypeConcurrent
    cmd_bytes.extend_from_slice(&begin);
    cmd_bytes.extend_from_slice(&KmtlCmd::SetPipeline { pso_handle }.encode());
    cmd_bytes.extend_from_slice(
        &KmtlCmd::SetBuffer {
            index: 0,
            buf_handle,
            offset: 0,
        }
        .encode(),
    );
    cmd_bytes.extend_from_slice(
        &KmtlCmd::DispatchThreadgroups {
            grid: [1, 1, 1],
            threads: [16, 16, 1],
        }
        .encode(),
    );
    cmd_bytes.extend_from_slice(&KmtlCmd::EndEncoder.encode());

    let (resp_gpa, total) = submit_vq0(
        &mut vm,
        &mut avail,
        7,
        &KmtlReqHdr::new(
            KmtlOpcode::CommitCommandBuffer,
            7,
            queue_handle,
            KMTL_COMMIT_WAIT_COMPLETED,
            0,
        ),
        &cmd_bytes,
        0,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, op, qh) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::Commit as u32);
    assert_eq!(qh, queue_handle);
    vm.complete_metal_req(req_id, 0, 1000, 2500, &[]).unwrap();
    let (hdr, _) = read_resp(&vm, resp_gpa, total);
    assert_eq!(hdr.status, 0);
    assert_eq!(hdr.arg0, 1000);
    assert_eq!(hdr.arg1, 2500);

    // ClientClose defers to host, then zeros and frees SHM on completion.
    shm.write_bytes(0, &[0xAB; 64]).unwrap();
    let (resp_gpa, total) = submit_vq0(
        &mut vm,
        &mut avail,
        8,
        &KmtlReqHdr::new(KmtlOpcode::ClientClose, 7, 0, 0, 0),
        &[],
        0,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, op, cid) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::ClientClose as u32);
    assert_eq!(cid, 7);
    vm.complete_metal_req(req_id, 0, 0, 0, &[]).unwrap();
    assert_eq!(read_resp(&vm, resp_gpa, total).0.status, 0);
    assert!(shm.is_all_zero(), "SHM must be zeroed after ClientClose");
}

#[test]
fn async_host_reset_ignores_stale_completion_and_bumps_gen() {
    let shm = SharedMemoryRegion::new(1024 * 1024).unwrap();
    let shm_cfg = ShmBarConfig::from_region(&shm).unwrap();
    let vdev = VirtioMetal::new_async(shm, test_caps("Reset Test"));
    let mut vm = setup_machine_with_metal(vdev, shm_cfg);
    let mut avail = 0u16;

    let gen1 = vm.metal_reset_gen();
    assert!(gen1 >= 1);

    submit_vq0(
        &mut vm,
        &mut avail,
        0,
        &KmtlReqHdr::new(KmtlOpcode::ClientOpen, 1, 0, 0, 0),
        &[],
        0,
    );
    submit_vq0(
        &mut vm,
        &mut avail,
        1,
        &KmtlReqHdr::new(KmtlOpcode::CreateBuffer, 1, 0, 4096, 0),
        &[],
        0,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (stale_req_id, _, _) = decode_host_hdr(&pkt);

    // Guest resets VirtIO device (status = 0).
    let common = BAR0_BASE + VIRTIO_COMMON_OFF as u64;
    vm.bus.mmio_write(common + 0x14, 1, 0);
    assert!(vm.metal_reset_gen() > gen1);

    // Late completion for stale req_id must be silently ignored (Ok).
    vm.complete_metal_req(stale_req_id, 0, 0, 0, &[]).unwrap();
}

#[test]
fn async_host_orphan_cleanup_when_client_closes_mid_flight() {
    let shm = SharedMemoryRegion::new(1024 * 1024).unwrap();
    let shm_cfg = ShmBarConfig::from_region(&shm).unwrap();
    let vdev = VirtioMetal::new_async(shm.clone(), test_caps("Orphan Test"));
    let mut vm = setup_machine_with_metal(vdev, shm_cfg);
    let mut avail = 0u16;

    submit_vq0(
        &mut vm,
        &mut avail,
        0,
        &KmtlReqHdr::new(KmtlOpcode::ClientOpen, 3, 0, 0, 0),
        &[],
        0,
    );
    let (buf_resp_gpa, buf_total) = submit_vq0(
        &mut vm,
        &mut avail,
        1,
        &KmtlReqHdr::new(KmtlOpcode::CreateBuffer, 3, 0, 4096, 0),
        &[],
        64,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (buf_req_id, _, buf_handle) = decode_host_hdr(&pkt);

    // Client closes BEFORE CreateBuffer completes! ClientClose defers behind in-flight ops.
    submit_vq0(
        &mut vm,
        &mut avail,
        2,
        &KmtlReqHdr::new(KmtlOpcode::ClientClose, 3, 0, 0, 0),
        &[],
        0,
    );
    let close_pkt = vm.take_metal_req().expect("expected deferred ClientClose packet");
    let (close_req_id, close_op, _) = decode_host_hdr(&close_pkt);
    assert_eq!(close_op, HostMetalOp::ClientClose as u32);
    // Now CreateBuffer returns Ok from host; VirtioMetal must reject it with ErrPerm and emit req_id==0 cleanup.
    vm.complete_metal_req(buf_req_id, 0, 0, 0, &[]).unwrap();
    let (hdr, _) = read_resp(&vm, buf_resp_gpa, buf_total);
    assert_eq!(hdr.status, KmtlStatus::ErrPerm as i32);

    let cleanup = vm.take_metal_req().expect("expected orphan cleanup packet");
    let (clean_req_id, clean_op, clean_handle) = decode_host_hdr(&cleanup);
    assert_eq!(clean_req_id, 0);
    assert_eq!(clean_op, HostMetalOp::DestroyBuffer as u32);
    assert_eq!(clean_handle, buf_handle);
    vm.complete_metal_req(close_req_id, 0, 0, 0, &[]).unwrap();
    assert!(shm.is_all_zero());
}

#[test]
fn unavailable_metal_stub_rejects_client_open_cleanly() {
    let vdev = VirtioMetal::new_unavailable(64 * 1024 * 1024, "WebGPU unavailable").unwrap();
    let shm_cfg = ShmBarConfig::new(64 * 1024 * 1024, Arc::new(NullShmBarBackend)).unwrap();
    let mut vm = setup_machine_with_metal(vdev, shm_cfg);
    let mut avail = 0u16;

    // GetDeviceInfo works so VirtioMetal.kext probe succeeds.
    let (resp_gpa, total) = submit_vq0(
        &mut vm,
        &mut avail,
        0,
        &KmtlReqHdr::new(KmtlOpcode::GetDeviceInfo, 0, 0, 0, 0),
        &[],
        256,
    );
    assert_eq!(read_resp(&vm, resp_gpa, total).0.status, 0);

    // ClientOpen returns ErrUnsupp so MTLCreateSystemDefaultDevice() returns nil cleanly.
    let (resp_gpa, total) = submit_vq0(
        &mut vm,
        &mut avail,
        1,
        &KmtlReqHdr::new(KmtlOpcode::ClientOpen, 1, 0, 0, 0),
        &[],
        128,
    );
    let (hdr, extra) = read_resp(&vm, resp_gpa, total);
    assert_eq!(hdr.status, KmtlStatus::ErrUnsupp as i32);
    assert!(String::from_utf8_lossy(&extra).contains("WebGPU unavailable"));
}

#[test]
fn async_host_audit_regressions_session_gen_pipelined_wait_and_bus_master() {
    let shm = SharedMemoryRegion::new(4 * 1024 * 1024).unwrap();
    let shm_cfg = ShmBarConfig::from_region(&shm).unwrap();
    let vdev = VirtioMetal::new_async(shm.clone(), test_caps("Audit Test"));
    let mut vm = setup_machine_with_metal(vdev, shm_cfg);
    let mut avail = 0u16;

    // H-1: ClientClose + ClientOpen must NOT resurrect stale in-flight CreateBuffer from old session!
    submit_vq0(
        &mut vm,
        &mut avail,
        0,
        &KmtlReqHdr::new(KmtlOpcode::ClientOpen, 7, 0, 0, 0),
        &[],
        0,
    );
    let (buf_resp_gpa, buf_total) = submit_vq0(
        &mut vm,
        &mut avail,
        1,
        &KmtlReqHdr::new(KmtlOpcode::CreateBuffer, 7, 0, 4096, 0),
        &[],
        64,
    );
    let buf_pkt = vm.take_metal_req().unwrap();
    let (old_buf_req, _, old_buf_handle) = decode_host_hdr(&buf_pkt);

    // ClientClose defers behind in-flight CreateBuffer for client 7.
    let (close_resp_gpa, close_total) = submit_vq0(
        &mut vm,
        &mut avail,
        2,
        &KmtlReqHdr::new(KmtlOpcode::ClientClose, 7, 0, 0, 0),
        &[],
        0,
    );
    let close_pkt = vm.take_metal_req().expect("ClientClose must defer while ops in flight");
    let (close_req, close_op, _) = decode_host_hdr(&close_pkt);
    assert_eq!(close_op, HostMetalOp::ClientClose as u32);

    // Complete ClientClose and reopen client 7 BEFORE old CreateBuffer completes.
    vm.complete_metal_req(close_req, 0, 0, 0, &[]).unwrap();
    assert_eq!(read_resp(&vm, close_resp_gpa, close_total).0.status, 0);
    submit_vq0(
        &mut vm,
        &mut avail,
        3,
        &KmtlReqHdr::new(KmtlOpcode::ClientOpen, 7, 0, 0, 0),
        &[],
        0,
    );

    // Old CreateBuffer finishes -> must fail with ErrPerm (session_gen mismatch) and emit orphan cleanup!
    vm.complete_metal_req(old_buf_req, 0, 0, 0, &[]).unwrap();
    assert_eq!(read_resp(&vm, buf_resp_gpa, buf_total).0.status, KmtlStatus::ErrPerm as i32);
    let cleanup = vm.take_metal_req().expect("expected orphan DestroyBuffer");
    assert_eq!(decode_host_hdr(&cleanup), (0, HostMetalOp::DestroyBuffer as u32, old_buf_handle));

    // M-4: CreateLibraryData truncates cleanly on whole NUL-terminated kernel name boundaries.
    let (lib_resp_gpa, lib_total) = submit_vq0(
        &mut vm,
        &mut avail,
        4,
        &KmtlReqHdr::new(KmtlOpcode::CreateLibraryData, 7, 0, 0, 0),
        b"MTLBtest",
        10, // Fits "alpha\0" (6B) but would cut "beta_kernel\0" mid-string!
    );
    let lib_pkt = vm.take_metal_req().unwrap();
    let (lib_req, _, _) = decode_host_hdr(&lib_pkt);
    vm.complete_metal_req(lib_req, 0, 0, 0, b"alpha\0beta_kernel\0").unwrap();
    let (hdr, extra) = read_resp(&vm, lib_resp_gpa, lib_total);
    assert_eq!(hdr.status, 0);
    assert_eq!(extra, b"alpha\0", "truncated name list must end on whole NUL boundary");

    // H-2: Pipelined Commit(flags=0) + WaitQueue(arg0=0) must defer WaitQueue behind Commit!
    let (q_resp_gpa, q_total) = submit_vq0(
        &mut vm,
        &mut avail,
        5,
        &KmtlReqHdr::new(KmtlOpcode::CreateQueue, 7, 0, 0, 0),
        &[],
        0,
    );
    let q_handle = read_resp(&vm, q_resp_gpa, q_total).0.handle;
    let empty_cmd = [KmtlCmd::BeginCompute.encode(), KmtlCmd::EndEncoder.encode()].concat();
    let (c_resp_gpa, c_total) = submit_vq0(
        &mut vm,
        &mut avail,
        6,
        &KmtlReqHdr::new(KmtlOpcode::CommitCommandBuffer, 7, q_handle, 0, 0),
        &empty_cmd,
        0,
    );
    let c_pkt = vm.take_metal_req().unwrap();
    let (c_req, c_op, _) = decode_host_hdr(&c_pkt);
    assert_eq!(c_op, HostMetalOp::Commit as u32);

    let (w_resp_gpa, w_total) = submit_vq0(
        &mut vm,
        &mut avail,
        7,
        &KmtlReqHdr::new(KmtlOpcode::WaitQueue, 7, q_handle, 0, 0),
        &[],
        0,
    );
    let w_pkt = vm.take_metal_req().expect("WaitQueue must defer behind in-flight Commit");
    let (w_req, w_op, _) = decode_host_hdr(&w_pkt);
    assert_eq!(w_op, HostMetalOp::WaitQueue as u32);

    // M-5: Clearing PCI_COMMAND_BUS_MASTER while completing, then re-enabling, must flush completion!
    let ecam = PCIE_ECAM_HIGH_BASE + ((DEFAULT_METAL_PCI_SLOT as u64) << 15);
    vm.bus.mmio_write(ecam + 0x04, 2, 0x0002); // MEM=1, BUS_MASTER=0
    let used_before = read_used_idx(&vm);
    vm.complete_metal_req(c_req, 0, 100, 200, &[]).unwrap();
    vm.complete_metal_req(w_req, 0, 100, 200, &[]).unwrap();
    assert_eq!(read_used_idx(&vm), used_before, "cannot DMA used ring while BUS_MASTER=0");
    vm.bus.mmio_write(ecam + 0x04, 2, 0x0006); // Re-enable BUS_MASTER=1 -> flushes immediately!
    assert_eq!(read_used_idx(&vm), used_before + 2);
    assert_eq!(read_resp(&vm, c_resp_gpa, c_total).0.arg0, 1);
    assert_eq!(read_resp(&vm, w_resp_gpa, w_total).0.arg1, 200);
}

#[test]
fn async_host_stage_g1_graphics_opcodes_and_cleanup() {
    use kido_virtio_metal::{
        KmtlCompileOpts, KmtlDepthStencilDesc, KmtlRenderColorAttachDesc, KmtlRenderPipelineDesc,
        KmtlSamplerDesc, KmtlStencilDesc, KmtlTexRegionReq, KmtlTextureDesc, KMTL_FEAT_GRAPHICS,
        KMTL_FN_TYPE_FRAGMENT, KMTL_FN_TYPE_VERTEX, KMTL_RPSO_FLAG_RASTER_ENABLED,
    };

    let shm = SharedMemoryRegion::new(4 * 1024 * 1024).unwrap();
    let shm_cfg = ShmBarConfig::from_region(&shm).unwrap();
    let caps = test_caps("Chrome WebGPU Graphics Test");
    assert_ne!(caps.flags & KMTL_FEAT_GRAPHICS, 0);
    let vdev = VirtioMetal::new_async(shm.clone(), caps);
    let mut vm = setup_machine_with_metal(vdev, shm_cfg);
    let mut avail = 0u16;

    // ClientOpen
    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        0,
        &KmtlReqHdr::new(KmtlOpcode::ClientOpen, 3, 0, 0, 0),
        &[],
        0,
    );
    assert_eq!(read_resp(&vm, r_gpa, r_tot).0.status, 0);

    // CreateTexture
    let td = KmtlTextureDesc {
        texture_type: 2,
        pixel_format: 70,
        width: 4,
        height: 4,
        depth: 1,
        mipmap_level_count: 1,
        sample_count: 1,
        array_length: 1,
        resource_options: 0,
        storage_mode: 0,
        usage: 5,
        allow_gpu_optimized: 1,
        parent_handle: 0,
        base_level: 0,
        level_count: 0,
        base_slice: 0,
        slice_count: 0,
        swizzle: [0; 4],
        flags: 0,
    };
    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        1,
        &KmtlReqHdr::new(KmtlOpcode::CreateTexture, 3, 0, 0, 0),
        &td.encode(),
        0,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, op, tex_h) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::CreateTexture as u32);
    assert_eq!(pkt.len(), 24 + 80);
    vm.complete_metal_req(req_id, 0, 64, 1 | (1u64 << 32), &[])
        .unwrap();
    let (hdr, _) = read_resp(&vm, r_gpa, r_tot);
    assert_eq!(hdr.status, 0);
    assert_eq!(hdr.handle, tex_h);
    assert_eq!(hdr.arg0, 64);

    // TextureReplaceRegion + TextureGetBytes
    let rr = KmtlTexRegionReq {
        x: 0,
        y: 0,
        z: 0,
        width: 2,
        height: 2,
        depth: 1,
        mipmap_level: 0,
        slice: 0,
        bytes_per_row: 8,
        bytes_per_image: 16,
        data_len: 16,
        flags: 0,
    };
    let mut rep = rr.encode().to_vec();
    rep.extend_from_slice(&[0xABu8; 16]);
    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        2,
        &KmtlReqHdr::new(KmtlOpcode::TextureReplaceRegion, 3, tex_h, 0, 0),
        &rep,
        0,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, op, h) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::TextureReplaceRegion as u32);
    assert_eq!(h, tex_h);
    vm.complete_metal_req(req_id, 0, 0, 0, &[]).unwrap();
    assert_eq!(read_resp(&vm, r_gpa, r_tot).0.status, 0);

    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        3,
        &KmtlReqHdr::new(KmtlOpcode::TextureGetBytes, 3, tex_h, 0, 0),
        &rr.encode(),
        64,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, op, _) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::TextureGetBytes as u32);
    vm.complete_metal_req(req_id, 0, 0, 0, &[0xABu8; 16]).unwrap();
    let (hdr, extra) = read_resp(&vm, r_gpa, r_tot);
    assert_eq!(hdr.status, 0);
    assert_eq!(extra, vec![0xABu8; 16]);

    // CreateSampler & CreateDepthStencil
    let sd = KmtlSamplerDesc {
        min_filter: 1,
        mag_filter: 1,
        mip_filter: 2,
        max_anisotropy: 1,
        s_address_mode: 0,
        t_address_mode: 0,
        r_address_mode: 0,
        border_color: 0,
        normalized_coordinates: 1,
        compare_function: 0,
        lod_min_clamp: 0.0,
        lod_max_clamp: 32.0,
        lod_average: 0,
        support_argument_buffers: 0,
    };
    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        4,
        &KmtlReqHdr::new(KmtlOpcode::CreateSampler, 3, 0, 0, 0),
        &sd.encode(),
        0,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, op, samp_h) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::CreateSampler as u32);
    vm.complete_metal_req(req_id, 0, 0, 0, &[]).unwrap();
    assert_eq!(read_resp(&vm, r_gpa, r_tot).0.handle, samp_h);

    let dsd = KmtlDepthStencilDesc {
        depth_compare_function: 1,
        depth_write_enabled: 1,
        has_front_stencil: 0,
        has_back_stencil: 0,
        front_stencil: KmtlStencilDesc::default(),
        back_stencil: KmtlStencilDesc::default(),
    };
    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        5,
        &KmtlReqHdr::new(KmtlOpcode::CreateDepthStencil, 3, 0, 0, 0),
        &dsd.encode(),
        0,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, op, ds_h) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::CreateDepthStencil as u32);
    vm.complete_metal_req(req_id, 0, 0, 0, &[]).unwrap();
    assert_eq!(read_resp(&vm, r_gpa, r_tot).0.handle, ds_h);

    // CreateLibrarySource -> CreateFunction (vertex + fragment) -> CreateRenderPipeline
    let src = b"@vertex fn vs() {}\n@fragment fn fs() {}\n";
    let mut lib_in = KmtlCompileOpts {
        fast_math: 1,
        language_version: 0,
        source_len: src.len() as u32,
        num_macros: 0,
    }
    .encode()
    .to_vec();
    lib_in.extend_from_slice(src);
    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        6,
        &KmtlReqHdr::new(KmtlOpcode::CreateLibrarySource, 3, 0, 0, 0),
        &lib_in,
        64,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, op, lib_h) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::CreateLibrarySource as u32);
    vm.complete_metal_req(req_id, 0, 0, 0, b"vs\0fs\0").unwrap();
    assert_eq!(read_resp(&vm, r_gpa, r_tot).0.handle, lib_h);

    let enc_fn = |name: &[u8]| {
        let mut p = KmtlFunctionReq {
            name_len: name.len() as u32,
            num_constants: 0,
        }
        .encode()
        .to_vec();
        p.extend_from_slice(name);
        while !p.len().is_multiple_of(8) {
            p.push(0);
        }
        p
    };
    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        7,
        &KmtlReqHdr::new(KmtlOpcode::CreateFunction, 3, lib_h, 0, 0),
        &enc_fn(b"vs"),
        0,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, _, vs_h) = decode_host_hdr(&pkt);
    vm.complete_metal_req(req_id, 0, KMTL_FN_TYPE_VERTEX as u64, 0, &[])
        .unwrap();
    let (hdr, _) = read_resp(&vm, r_gpa, r_tot);
    assert_eq!(hdr.handle, vs_h);
    assert_eq!(hdr.arg0, KMTL_FN_TYPE_VERTEX as u64);

    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        8,
        &KmtlReqHdr::new(KmtlOpcode::CreateFunction, 3, lib_h, 0, 0),
        &enc_fn(b"fs"),
        0,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, _, fs_h) = decode_host_hdr(&pkt);
    vm.complete_metal_req(req_id, 0, KMTL_FN_TYPE_FRAGMENT as u64, 0, &[])
        .unwrap();
    let (hdr, _) = read_resp(&vm, r_gpa, r_tot);
    assert_eq!(hdr.handle, fs_h);
    assert_eq!(hdr.arg0, KMTL_FN_TYPE_FRAGMENT as u64);

    let mut cas = [KmtlRenderColorAttachDesc::default(); 8];
    cas[0].pixel_format = 70;
    cas[0].write_mask = 0xf;
    let rpd = KmtlRenderPipelineDesc {
        vertex_fn_handle: vs_h,
        fragment_fn_handle: fs_h,
        raster_sample_count: 1,
        depth_pixel_format: 0,
        stencil_pixel_format: 0,
        input_primitive_topology: 3,
        flags: KMTL_RPSO_FLAG_RASTER_ENABLED,
        color_attachments: cas,
        vertex_attrs: vec![],
        vertex_layouts: vec![],
        label: String::new(),
    };
    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        9,
        &KmtlReqHdr::new(KmtlOpcode::CreateRenderPipeline, 3, 0, 0, 0),
        &rpd.encode(),
        0,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, op, rpso_h) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::CreateRenderPipeline as u32);
    vm.complete_metal_req(req_id, 0, 0, 0, &[]).unwrap();
    assert_eq!(read_resp(&vm, r_gpa, r_tot).0.handle, rpso_h);

    // ClientClose sends all 8 handle lists (compute + graphics) to host!
    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        10,
        &KmtlReqHdr::new(KmtlOpcode::ClientClose, 3, 0, 0, 0),
        &[],
        0,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, op, _) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::ClientClose as u32);
    // Decode all 8 handle lists after 24-byte header.
    let mut pos = 24usize;
    let mut lists = Vec::new();
    for _ in 0..8 {
        let count = u32::from_le_bytes(pkt[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let mut items = Vec::with_capacity(count);
        for _ in 0..count {
            items.push(u64::from_le_bytes(pkt[pos..pos + 8].try_into().unwrap()));
            pos += 8;
        }
        lists.push(items);
    }
    assert_eq!(lists[4], vec![rpso_h]);
    assert_eq!(lists[5], vec![ds_h]);
    assert_eq!(lists[6], vec![samp_h]);
    assert_eq!(lists[7], vec![tex_h]);
    vm.complete_metal_req(req_id, 0, 0, 0, &[]).unwrap();
    assert_eq!(read_resp(&vm, r_gpa, r_tot).0.status, 0);
}

#[test]
fn async_host_stage_g2_display_surface_and_present() {
    use kido_virtio_metal::{
        KmtlBeginRenderPass, KmtlCmd, KmtlCmdPresentDrawable, KmtlDrawableInfo, KmtlPresentReq,
        KmtlRpColorAttach, KmtlRpDepthAttach, KmtlRpStencilAttach, KmtlStatus, KmtlSurfaceDesc,
        KmtlSurfaceInfo, KMTL_COMMIT_WAIT_COMPLETED, KMTL_PRESENT_FLAG_DISCARD,
        KMTL_SURFACE_FLAG_DISPLAY_SYNC, KMTL_SURFACE_FLAG_FRAMEBUFFER_ONLY,
    };

    let shm = SharedMemoryRegion::new(4 * 1024 * 1024).unwrap();
    let shm_cfg = ShmBarConfig::from_region(&shm).unwrap();
    let caps = test_caps("Chrome WebGPU Display Test");
    let vdev = VirtioMetal::new_async(shm.clone(), caps);
    let mut vm = setup_machine_with_metal(vdev, shm_cfg);
    let mut avail = 0u16;

    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        0,
        &KmtlReqHdr::new(KmtlOpcode::ClientOpen, 5, 0, 0, 0),
        &[],
        0,
    );
    assert_eq!(read_resp(&vm, r_gpa, r_tot).0.status, 0);

    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        1,
        &KmtlReqHdr::new(KmtlOpcode::CreateQueue, 5, 0, 0, 0),
        &[],
        0,
    );
    let q_h = read_resp(&vm, r_gpa, r_tot).0.handle;

    // CreateSurface (2 drawables, 512x512 BGRA8Unorm)
    let sd = KmtlSurfaceDesc {
        width: 512,
        height: 512,
        pixel_format: 80,
        drawable_count: 2,
        flags: KMTL_SURFACE_FLAG_FRAMEBUFFER_ONLY | KMTL_SURFACE_FLAG_DISPLAY_SYNC,
    };
    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        2,
        &KmtlReqHdr::new(KmtlOpcode::CreateSurface, 5, 0, 0, 0),
        &sd.encode(),
        64,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, op, surf_h) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::CreateSurface as u32);
    let tex_count = u32::from_le_bytes(pkt[56..60].try_into().unwrap());
    assert_eq!(tex_count, 2);
    let sinfo = KmtlSurfaceInfo {
        width: 512,
        height: 512,
        window_width: 512,
        window_height: 512,
        scale_milli: 2000,
        pixel_format: 80,
        drawable_count: 2,
        state_flags: 0,
    };
    vm.complete_metal_req(req_id, 0, 0, 0, &sinfo.encode())
        .unwrap();
    let (hdr, extra) = read_resp(&vm, r_gpa, r_tot);
    assert_eq!(hdr.status, 0);
    assert_eq!(hdr.handle, surf_h);
    assert_eq!(KmtlSurfaceInfo::decode(&extra).unwrap().scale_milli, 2000);

    // AcquireDrawable -> returns drawable_id & swapchain texture handle.
    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        3,
        &KmtlReqHdr::new(KmtlOpcode::AcquireDrawable, 5, surf_h, 0, 0),
        &[],
        64,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, op, h) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::AcquireDrawable as u32);
    assert_eq!(h, surf_h);
    vm.complete_metal_req(req_id, 0, 0, 0, &[]).unwrap();
    let (hdr, extra) = read_resp(&vm, r_gpa, r_tot);
    assert_eq!(hdr.status, 0);
    let dinfo = KmtlDrawableInfo::decode(&extra).unwrap();
    assert_eq!(dinfo.drawable_id, hdr.handle);
    assert_eq!(dinfo.texture_handle, hdr.arg0);

    // Manual DestroyTexture on swapchain texture rejected immediately with ERR_PERM!
    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        4,
        &KmtlReqHdr::new(KmtlOpcode::DestroyTexture, 5, dinfo.texture_handle, 0, 0),
        &[],
        64,
    );
    assert_eq!(read_resp(&vm, r_gpa, r_tot).0.status, KmtlStatus::ErrPerm as i32);

    // Commit render pass + KMTL_CMD_PRESENT_DRAWABLE = 80
    let rp = KmtlBeginRenderPass {
        flags: 0,
        rt_width: 512,
        rt_height: 512,
        rt_array_length: 1,
        default_sample_count: 1,
        depth: KmtlRpDepthAttach::default(),
        stencil: KmtlRpStencilAttach::default(),
        colors: vec![KmtlRpColorAttach {
            tex_handle: dinfo.texture_handle,
            load_action: 2,
            store_action: 1,
            clear_r: 0.0,
            clear_g: 0.0,
            clear_b: 0.0,
            clear_a: 1.0,
            ..KmtlRpColorAttach::default()
        }],
    };
    let mut stream = Vec::new();
    stream.extend_from_slice(&KmtlCmd::BeginRenderPass(rp).encode());
    stream.extend_from_slice(&KmtlCmd::EndEncoder.encode());
    stream.extend_from_slice(
        &KmtlCmd::PresentDrawable(KmtlCmdPresentDrawable {
            surface_handle: surf_h,
            drawable_id: dinfo.drawable_id,
            flags: 0,
            target_time_ns: 0,
            min_duration_ns: 0,
        })
        .encode(),
    );
    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        5,
        &KmtlReqHdr::new(
            KmtlOpcode::CommitCommandBuffer,
            5,
            q_h,
            KMTL_COMMIT_WAIT_COMPLETED,
            0,
        ),
        &stream,
        64,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, op, _) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::Commit as u32);
    vm.complete_metal_req(req_id, 0, 100, 200, &[]).unwrap();
    assert_eq!(read_resp(&vm, r_gpa, r_tot).0.status, 0);

    // Acquire again + discard via standalone PresentDrawable(KMTL_PRESENT_FLAG_DISCARD)
    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        6,
        &KmtlReqHdr::new(KmtlOpcode::AcquireDrawable, 5, surf_h, 0, 0),
        &[],
        64,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, _, _) = decode_host_hdr(&pkt);
    vm.complete_metal_req(req_id, 0, 0, 0, &[]).unwrap();
    let d2_id = read_resp(&vm, r_gpa, r_tot).0.handle;

    let preq = KmtlPresentReq {
        drawable_id: d2_id,
        flags: KMTL_PRESENT_FLAG_DISCARD,
        target_time_ns: 0,
        min_duration_ns: 0,
    };
    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        7,
        &KmtlReqHdr::new(KmtlOpcode::PresentDrawable, 5, surf_h, 0, 0),
        &preq.encode(),
        64,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, op, _) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::PresentDrawable as u32);
    vm.complete_metal_req(req_id, 0, 0, 0, &[]).unwrap();
    assert_eq!(read_resp(&vm, r_gpa, r_tot).0.status, 0);

    // ClientClose sends 9th handle list containing surf_h!
    let (r_gpa, r_tot) = submit_vq0(
        &mut vm,
        &mut avail,
        8,
        &KmtlReqHdr::new(KmtlOpcode::ClientClose, 5, 0, 0, 0),
        &[],
        0,
    );
    let pkt = vm.take_metal_req().unwrap();
    let (req_id, op, _) = decode_host_hdr(&pkt);
    assert_eq!(op, HostMetalOp::ClientClose as u32);
    let mut pos = 24usize;
    let mut lists = Vec::new();
    for _ in 0..9 {
        let count = u32::from_le_bytes(pkt[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let mut items = Vec::with_capacity(count);
        for _ in 0..count {
            items.push(u64::from_le_bytes(pkt[pos..pos + 8].try_into().unwrap()));
            pos += 8;
        }
        lists.push(items);
    }
    assert_eq!(lists[8], vec![surf_h]);
    vm.complete_metal_req(req_id, 0, 0, 0, &[]).unwrap();
    assert_eq!(read_resp(&vm, r_gpa, r_tot).0.status, 0);
}
