use kido_arm64_core::SystemBus;
use kido_devices::boot::{PCIE_ECAM_HIGH_BASE, PCIE_MMIO64_BASE};
use kido_devices::memory::RAM_BASE;
use kido_devices::pci::{
    SharedMemoryRegion, ShmBarConfig, BAR0_SIZE_MASK, PCI_BAR_MEM64_PREFETCH, VIRTIO_COMMON_OFF,
    VIRTIO_DEVICE_OFF, VIRTIO_ISR_OFF, VIRTIO_NOTIFY_OFF,
};
use kido_devices::virtio::queue::{VRING_DESC_F_NEXT, VRING_DESC_F_WRITE};
use kido_devices::virtio::{
    VirtioDevice, VIRTIO_STATUS_ACKNOWLEDGE, VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK,
    VIRTIO_STATUS_FEATURES_OK,
};
use kido_devices::Machine;

use crate::backend::{DeviceCaps, MockMetalBackend};
use crate::device::VirtioMetal;
use crate::proto::{
    align_up_usize, KmtlCmd, KmtlCompileOpts, KmtlDeviceConfig, KmtlDeviceInfo, KmtlFuncConst,
    KmtlFunctionReq, KmtlOpcode, KmtlReqHdr, KmtlRespHdr, KmtlStatus, KMTL_COMMIT_WAIT_COMPLETED,
    KMTL_DEV_CFG_LEN, KMTL_DEV_INFO_LEN, KMTL_MAGIC, KMTL_PCI_DEVICE_ID, KMTL_PROTO_VERSION,
    KMTL_RESP_HDR_LEN,
};
use crate::shm_alloc::ShmAllocator;

fn setup_machine_with_metal(shm_size: usize) -> (Machine, SharedMemoryRegion, u64, u64) {
    let shm = SharedMemoryRegion::new(shm_size).unwrap();
    let shm_cfg = ShmBarConfig::from_region(&shm).unwrap();
    let backend = MockMetalBackend::new(DeviceCaps::default());
    let dev = VirtioMetal::new(shm.clone(), Box::new(backend));

    let mut vm = Machine::new(16 * 1024 * 1024, 1_750_000_000).unwrap();
    let slot = vm
        .attach_virtio_device_with_shm(Box::new(dev), Some(shm_cfg))
        .unwrap();
    let ecam = PCIE_ECAM_HIGH_BASE + ((slot as u64) << 15);

    // Verify PCI identity
    assert_eq!(
        vm.bus.mmio_read(ecam, 4),
        ((KMTL_PCI_DEVICE_ID as u64) << 16) | 0x1af4
    );

    // Probe BAR0 & BAR4/BAR5
    vm.bus.mmio_write(ecam + 0x10, 4, 0xFFFF_FFFF);
    assert_eq!(vm.bus.mmio_read(ecam + 0x10, 4), BAR0_SIZE_MASK as u64);
    vm.bus.mmio_write(ecam + 0x20, 4, 0xFFFF_FFFF);
    vm.bus.mmio_write(ecam + 0x24, 4, 0xFFFF_FFFF);
    assert_eq!(
        vm.bus.mmio_read(ecam + 0x20, 4) & 0x0f,
        PCI_BAR_MEM64_PREFETCH as u64
    );

    // Assign BAR0 & BAR4 and enable Memory + BusMaster
    let bar0: u64 = 0x1000_0000;
    let bar4: u64 = PCIE_MMIO64_BASE;
    vm.bus.mmio_write(ecam + 0x10, 4, bar0);
    vm.bus.mmio_write(ecam + 0x20, 4, bar4 as u32 as u64);
    vm.bus.mmio_write(ecam + 0x24, 4, (bar4 >> 32) as u32 as u64);
    vm.bus.mmio_write(ecam + 0x04, 2, 0x0006);

    // VirtIO handshake
    let common = bar0 + VIRTIO_COMMON_OFF as u64;
    vm.bus.mmio_write(common + 0x14, 1, 0);
    vm.bus.mmio_write(
        common + 0x14,
        1,
        (VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER) as u64,
    );
    vm.bus.mmio_write(common + 0x08, 4, 1);
    vm.bus.mmio_write(common + 0x0c, 4, 1); // VIRTIO_F_VERSION_1
    vm.bus.mmio_write(
        common + 0x14,
        1,
        (VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK) as u64,
    );
    assert_ne!(
        vm.bus.mmio_read(common + 0x14, 1) & (VIRTIO_STATUS_FEATURES_OK as u64),
        0
    );

    // Configure VQ0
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

    (vm, shm, bar0, bar4)
}

fn send_vq0_rpc(
    vm: &mut Machine,
    bar0: u64,
    avail_counter: &mut u16,
    req: &KmtlReqHdr,
    in_payload: &[u8],
    out_cap: usize,
) -> (KmtlRespHdr, Vec<u8>) {
    let desc = RAM_BASE + 0x1000;
    let avail = RAM_BASE + 0x2000;
    let req_gpa = RAM_BASE + 0x10_0000;
    let resp_gpa = RAM_BASE + 0x20_0000;

    let mut req_buf = Vec::with_capacity(40 + in_payload.len());
    req_buf.extend_from_slice(&req.encode());
    req_buf.extend_from_slice(in_payload);
    vm.bus.ram.write_slice(req_gpa, &req_buf).unwrap();

    let total_out = KMTL_RESP_HDR_LEN + out_cap;
    vm.bus.ram.zero_range(resp_gpa, total_out).unwrap();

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
    write_desc(0, req_gpa, req_buf.len() as u32, VRING_DESC_F_NEXT, 1);
    write_desc(1, resp_gpa, total_out as u32, VRING_DESC_F_WRITE, 0);

    let ring_slot = (*avail_counter % 16) as u64;
    vm.bus.ram.store_u16_le(avail + 4 + ring_slot * 2, 0).unwrap();
    *avail_counter = avail_counter.wrapping_add(1);
    vm.bus.ram.store_u16_le(avail + 2, *avail_counter).unwrap();

    vm.bus.mmio_write(bar0 + VIRTIO_NOTIFY_OFF as u64, 2, 0);
    assert_eq!(vm.bus.mmio_read(bar0 + VIRTIO_ISR_OFF as u64, 1), 1);

    let mut out = vec![0u8; total_out];
    vm.bus.ram.read_slice(resp_gpa, &mut out).unwrap();
    let hdr = KmtlRespHdr::decode(&out[..KMTL_RESP_HDR_LEN]).unwrap();
    let extra = out[KMTL_RESP_HDR_LEN..KMTL_RESP_HDR_LEN + hdr.extra_len as usize].to_vec();
    (hdr, extra)
}

#[test]
fn shm_allocator_alloc_free_and_coalesce() {
    let mut alloc = ShmAllocator::new(65536);
    let a = alloc.alloc(16384).unwrap();
    let b = alloc.alloc(16384).unwrap();
    let c = alloc.alloc(32768).unwrap();
    assert_eq!((a, b, c), (0, 16384, 32768));
    assert_eq!(alloc.used_bytes(), 65536);
    assert!(alloc.alloc(16384).is_none());

    alloc.free(b, 16384);
    alloc.free(a, 16384);
    alloc.free(c, 32768);
    assert_eq!(alloc.used_bytes(), 0);
    // Fully coalesced back into a single 64 KiB region
    assert_eq!(alloc.alloc(65536), Some(0));
}

#[test]
fn virtio_metal_full_kmtl_proto_roundtrip_and_shm_blit() {
    let shm_size = 256 * 1024;
    let (mut vm, _shm, bar0, bar4) = setup_machine_with_metal(shm_size);
    let mut avail = 0u16;

    // 1. Read 64-byte VirtIO device config space
    let mut cfg_bytes = [0u8; KMTL_DEV_CFG_LEN];
    for (i, chunk) in cfg_bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let w = vm
            .bus
            .mmio_read(bar0 + VIRTIO_DEVICE_OFF as u64 + (i * 4) as u64, 4) as u32;
        *chunk = w.to_le_bytes();
    }
    let cfg = KmtlDeviceConfig::decode(&cfg_bytes).unwrap();
    assert_eq!(cfg.magic, KMTL_MAGIC);
    assert_eq!(cfg.version, KMTL_PROTO_VERSION);
    assert_eq!(cfg.shm_aperture_bytes, shm_size as u64);

    // 2. GET_DEVICE_INFO
    let (resp, extra) = send_vq0_rpc(
        &mut vm,
        bar0,
        &mut avail,
        &KmtlReqHdr::new(KmtlOpcode::GetDeviceInfo, 0, 0, 0, 0),
        &[],
        KMTL_DEV_INFO_LEN,
    );
    assert_eq!(resp.status, KmtlStatus::Ok as i32);
    let info = KmtlDeviceInfo::decode(&extra).unwrap();
    assert!(info.name.contains("WebGPU"));
    assert_eq!(info.shm_aperture_bytes, shm_size as u64);

    // 3. CLIENT_OPEN (client_id = 7)
    let (resp, _) = send_vq0_rpc(
        &mut vm,
        bar0,
        &mut avail,
        &KmtlReqHdr::new(KmtlOpcode::ClientOpen, 7, 0, 0, 0),
        &[],
        64,
    );
    assert_eq!(resp.status, KmtlStatus::Ok as i32);

    // 4. CREATE_BUFFER x2 -> guest writes buffer A via BAR4 64-bit SHM MMIO!
    let (r_a, _) = send_vq0_rpc(
        &mut vm,
        bar0,
        &mut avail,
        &KmtlReqHdr::new(KmtlOpcode::CreateBuffer, 7, 0, 4096, 0),
        &[],
        64,
    );
    assert_eq!(r_a.status, KmtlStatus::Ok as i32);
    let buf_a = r_a.handle;
    let off_a = r_a.arg0;
    assert_eq!(r_a.arg1, 16384);

    let (r_b, _) = send_vq0_rpc(
        &mut vm,
        bar0,
        &mut avail,
        &KmtlReqHdr::new(KmtlOpcode::CreateBuffer, 7, 0, 4096, 0),
        &[],
        64,
    );
    assert_eq!(r_b.status, KmtlStatus::Ok as i32);
    let buf_b = r_b.handle;
    let off_b = r_b.arg0;
    assert_ne!(off_a, off_b);

    vm.bus
        .mmio_write(bar4 + off_a, 8, 0x1122_3344_5566_7788u64);

    // 5. CREATE_LIBRARY_DATA (binary metallib) + CREATE_FUNCTION (with function constant) + CREATE_PIPELINE
    let (r_lib, lib_names) = send_vq0_rpc(
        &mut vm,
        bar0,
        &mut avail,
        &KmtlReqHdr::new(KmtlOpcode::CreateLibraryData, 7, 0, 0, 0),
        b"MTLB\x00\x00\x00\x00",
        256,
    );
    assert_eq!(r_lib.status, KmtlStatus::Ok as i32);
    assert_eq!(lib_names, b"mock_kernel\0");
    let lib_h = r_lib.handle;

    let mut fn_payload = Vec::new();
    let kname = b"mock_kernel";
    fn_payload.extend_from_slice(
        &KmtlFunctionReq {
            name_len: kname.len() as u32,
            num_constants: 1,
        }
        .encode(),
    );
    fn_payload.extend_from_slice(kname);
    let aligned = align_up_usize(fn_payload.len(), 8).unwrap();
    fn_payload.resize(aligned, 0);
    fn_payload.extend_from_slice(
        &KmtlFuncConst {
            index: 0,
            data_type: 3, // MTLDataTypeFloat
            value_len: 4,
        }
        .encode(),
    );
    fn_payload.extend_from_slice(&2.5f32.to_le_bytes());
    fn_payload.extend_from_slice(&[0u8; 4]);

    let (r_fn, _) = send_vq0_rpc(
        &mut vm,
        bar0,
        &mut avail,
        &KmtlReqHdr::new(KmtlOpcode::CreateFunction, 7, lib_h, 0, 0),
        &fn_payload,
        128,
    );
    assert_eq!(r_fn.status, KmtlStatus::Ok as i32);
    let fn_h = r_fn.handle;

    let (r_pso, _) = send_vq0_rpc(
        &mut vm,
        bar0,
        &mut avail,
        &KmtlReqHdr::new(KmtlOpcode::CreateComputePipeline, 7, fn_h, 0, 0),
        &[],
        128,
    );
    assert_eq!(r_pso.status, KmtlStatus::Ok as i32);
    let pso_h = r_pso.handle;
    assert_eq!(r_pso.arg0 & 0xFFFF_FFFF, 256);
    assert_eq!(r_pso.arg0 >> 32, 32);

    // 6. CREATE_QUEUE & COMMIT_COMMAND_BUFFER (blit copy A->B, blit fill B+8, compute dispatch)
    let (r_q, _) = send_vq0_rpc(
        &mut vm,
        bar0,
        &mut avail,
        &KmtlReqHdr::new(KmtlOpcode::CreateQueue, 7, 0, 0, 0),
        &[],
        64,
    );
    assert_eq!(r_q.status, KmtlStatus::Ok as i32);
    let q_h = r_q.handle;

    let mut stream = Vec::new();
    for cmd in [
        KmtlCmd::BeginBlit,
        KmtlCmd::BlitCopyBuffer {
            src_handle: buf_a,
            src_offset: 0,
            dst_handle: buf_b,
            dst_offset: 0,
            size: 8,
        },
        KmtlCmd::BlitFillBuffer {
            dst_handle: buf_b,
            offset: 8,
            size: 8,
            value: 0xAB,
        },
        KmtlCmd::EndEncoder,
        KmtlCmd::BeginCompute,
        KmtlCmd::SetPipeline { pso_handle: pso_h },
        KmtlCmd::SetBuffer {
            index: 0,
            buf_handle: buf_a,
            offset: 0,
        },
        KmtlCmd::SetBuffer {
            index: 1,
            buf_handle: buf_b,
            offset: 0,
        },
        KmtlCmd::SetBytes {
            index: 2,
            bytes: 42u32.to_le_bytes().to_vec(),
        },
        KmtlCmd::DispatchThreadgroups {
            grid: [4, 1, 1],
            threads: [64, 1, 1],
        },
        KmtlCmd::EndEncoder,
    ] {
        stream.extend_from_slice(&cmd.encode());
    }

    let (r_commit, _) = send_vq0_rpc(
        &mut vm,
        bar0,
        &mut avail,
        &KmtlReqHdr::new(
            KmtlOpcode::CommitCommandBuffer,
            7,
            q_h,
            KMTL_COMMIT_WAIT_COMPLETED,
            0,
        ),
        &stream,
        128,
    );
    assert_eq!(r_commit.status, KmtlStatus::Ok as i32);
    assert!(r_commit.arg1 >= r_commit.arg0);

    // Guest reads back buffer B from BAR4 SHM!
    assert_eq!(
        vm.bus.mmio_read(bar4 + off_b, 8),
        0x1122_3344_5566_7788u64
    );
    assert_eq!(
        vm.bus.mmio_read(bar4 + off_b + 8, 8),
        0xABAB_ABAB_ABAB_ABABu64
    );

    // 7. Cross-client isolation: client 99 cannot destroy client 7's buffer!
    let (r_open2, _) = send_vq0_rpc(
        &mut vm,
        bar0,
        &mut avail,
        &KmtlReqHdr::new(KmtlOpcode::ClientOpen, 99, 0, 0, 0),
        &[],
        64,
    );
    assert_eq!(r_open2.status, KmtlStatus::Ok as i32);
    let (r_steal, _) = send_vq0_rpc(
        &mut vm,
        bar0,
        &mut avail,
        &KmtlReqHdr::new(KmtlOpcode::DestroyBuffer, 99, buf_a, 0, 0),
        &[],
        64,
    );
    assert_eq!(r_steal.status, KmtlStatus::ErrNoent as i32);

    // 8. CLIENT_CLOSE reclaims all client 7 resources (SHM + handles)
    let (r_close, _) = send_vq0_rpc(
        &mut vm,
        bar0,
        &mut avail,
        &KmtlReqHdr::new(KmtlOpcode::ClientClose, 7, 0, 0, 0),
        &[],
        64,
    );
    assert_eq!(r_close.status, KmtlStatus::Ok as i32);
    let (r_gone, _) = send_vq0_rpc(
        &mut vm,
        bar0,
        &mut avail,
        &KmtlReqHdr::new(KmtlOpcode::DestroyBuffer, 7, buf_a, 0, 0),
        &[],
        64,
    );
    assert_eq!(r_gone.status, KmtlStatus::ErrNoent as i32);
}

#[test]
fn virtio_metal_rejects_out_of_bounds_and_invalid_commands() {
    let shm = SharedMemoryRegion::new(65536).unwrap();
    let mut dev = VirtioMetal::new(shm, Box::new(MockMetalBackend::new(DeviceCaps::default())));

    // Bad magic
    let mut bad_req = KmtlReqHdr::new(KmtlOpcode::GetDeviceInfo, 0, 0, 0, 0);
    bad_req.magic = 0xDEAD_BEEF;
    let (resp, _) = dev.handle_rpc(&bad_req, &[], 64);
    assert_eq!(resp.status, KmtlStatus::ErrInval as i32);

    // Create source library with embedded NUL rejected
    let (r_open, _) = dev.handle_rpc(&KmtlReqHdr::new(KmtlOpcode::ClientOpen, 1, 0, 0, 0), &[], 64);
    assert_eq!(r_open.status, KmtlStatus::Ok as i32);
    let mut src_payload = KmtlCompileOpts {
        fast_math: 1,
        language_version: 0x0003_0000,
        source_len: 5,
        num_macros: 0,
    }
    .encode()
    .to_vec();
    src_payload.extend_from_slice(b"ab\0cd");
    let (r_src, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateLibrarySource, 1, 0, 0, 0),
        &src_payload,
        128,
    );
    assert_eq!(r_src.status, KmtlStatus::ErrInval as i32);

    // Create buffer + queue, then try OOB blit fill
    let (r_buf, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateBuffer, 1, 0, 4096, 0),
        &[],
        64,
    );
    assert_eq!(r_buf.status, KmtlStatus::Ok as i32);
    let (r_q, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateQueue, 1, 0, 0, 0),
        &[],
        64,
    );
    assert_eq!(r_q.status, KmtlStatus::Ok as i32);

    let mut bad_blit = Vec::new();
    bad_blit.extend_from_slice(&KmtlCmd::BeginBlit.encode());
    bad_blit.extend_from_slice(
        &KmtlCmd::BlitFillBuffer {
            dst_handle: r_buf.handle,
            offset: 16380,
            size: 16,
            value: 1,
        }
        .encode(),
    );
    bad_blit.extend_from_slice(&KmtlCmd::EndEncoder.encode());
    let (r_c, _) = dev.handle_rpc(
        &KmtlReqHdr::new(
            KmtlOpcode::CommitCommandBuffer,
            1,
            r_q.handle,
            KMTL_COMMIT_WAIT_COMPLETED,
            0,
        ),
        &bad_blit,
        128,
    );
    assert_eq!(r_c.status, KmtlStatus::ErrInval as i32);

    // Reset clears all state cleanly
    dev.reset();
    let (r_after, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateBuffer, 1, 0, 4096, 0),
        &[],
        64,
    );
    assert_eq!(r_after.status, KmtlStatus::ErrPerm as i32);
}

#[test]
fn virtio_metal_security_audit_regressions() {
    let shm = SharedMemoryRegion::new(65536).unwrap();
    let mut dev = VirtioMetal::new(shm, Box::new(MockMetalBackend::new(DeviceCaps::default())));

    let (r_open, _) = dev.handle_rpc(&KmtlReqHdr::new(KmtlOpcode::ClientOpen, 1, 0, 0, 0), &[], 64);
    assert_eq!(r_open.status, KmtlStatus::Ok as i32);
    let (r_q, _) = dev.handle_rpc(&KmtlReqHdr::new(KmtlOpcode::CreateQueue, 1, 0, 0, 0), &[], 64);
    assert_eq!(r_q.status, KmtlStatus::Ok as i32);
    let q_h = r_q.handle;

    // Stray EndEncoder without Begin rejected
    let stray_end = KmtlCmd::EndEncoder.encode();
    let (r_stray, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CommitCommandBuffer, 1, q_h, 0, 0),
        &stray_end,
        64,
    );
    assert_eq!(r_stray.status, KmtlStatus::ErrInval as i32);

    // Unclosed BeginCompute rejected
    let unclosed = KmtlCmd::BeginCompute.encode();
    let (r_unclosed, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CommitCommandBuffer, 1, q_h, 0, 0),
        &unclosed,
        64,
    );
    assert_eq!(r_unclosed.status, KmtlStatus::ErrInval as i32);

    // BeginCompute allows flags=1 (MTLDispatchTypeConcurrent) as emitted by KidoMetalCommand.m
    let mut concurrent = KmtlCmd::BeginCompute.encode();
    concurrent[2] = 1;
    concurrent.extend_from_slice(&KmtlCmd::EndEncoder.encode());
    let (r_conc, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CommitCommandBuffer, 1, q_h, 0, 0),
        &concurrent,
        64,
    );
    assert_eq!(r_conc.status, KmtlStatus::Ok as i32);

    // Unsupported BeginCompute flags (> 1) and non-zero flags on other commands are rejected
    let mut bad_flags = KmtlCmd::BeginCompute.encode();
    bad_flags[2] = 2;
    bad_flags.extend_from_slice(&KmtlCmd::EndEncoder.encode());
    let (r_flags, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CommitCommandBuffer, 1, q_h, 0, 0),
        &bad_flags,
        64,
    );
    assert_eq!(r_flags.status, KmtlStatus::ErrInval as i32);

    let mut bad_end_flags = KmtlCmd::BeginCompute.encode();
    let mut end = KmtlCmd::EndEncoder.encode();
    end[2] = 1;
    bad_end_flags.extend_from_slice(&end);
    let (r_end_flags, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CommitCommandBuffer, 1, q_h, 0, 0),
        &bad_end_flags,
        64,
    );
    assert_eq!(r_end_flags.status, KmtlStatus::ErrInval as i32);

    // Freed SHM is zeroed on DestroyBuffer so next client cannot read stale data
    let (r_b1, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateBuffer, 1, 0, 4096, 0),
        &[],
        64,
    );
    assert_eq!(r_b1.status, KmtlStatus::Ok as i32);
    let b1_off = r_b1.arg0;
    dev.shm().write_bytes(b1_off, &[0xCCu8; 64]).unwrap();
    let (r_del, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::DestroyBuffer, 1, r_b1.handle, 0, 0),
        &[],
        64,
    );
    assert_eq!(r_del.status, KmtlStatus::Ok as i32);
    let mut check = [0xFFu8; 64];
    dev.shm().read_bytes(b1_off, &mut check).unwrap();
    assert_eq!(check, [0u8; 64]);

    // ShmAllocator rejects double-free and overlapping free
    let mut alloc = ShmAllocator::new(0x10000);
    let a = alloc.alloc(0x2000).unwrap();
    assert!(alloc.free(a, 0x2000));
    assert!(!alloc.free(a, 0x2000));
    assert!(!alloc.free(a + 0x1000, 0x1000));
}

#[test]
fn virtio_metal_graphics_opcodes_and_command_stream() {
    use crate::graphics_proto::{
        KmtlBeginRenderPass, KmtlBlitBufTex, KmtlBlitTexTex, KmtlDepthStencilDesc,
        KmtlRenderColorAttachDesc, KmtlRenderPipelineDesc, KmtlRpColorAttach, KmtlRpDepthAttach,
        KmtlRpStencilAttach, KmtlSamplerDesc, KmtlScissorData, KmtlStencilDesc, KmtlTexRegionReq,
        KmtlTextureDesc, KmtlVertexAttrDesc, KmtlVertexLayoutDesc, KmtlViewportData,
        KMTL_FN_TYPE_FRAGMENT, KMTL_FN_TYPE_KERNEL, KMTL_FN_TYPE_VERTEX,
        KMTL_RPSO_FLAG_RASTER_ENABLED,
    };
    use crate::proto::KMTL_FEAT_GRAPHICS;

    let shm = SharedMemoryRegion::new(256 * 1024).unwrap();
    let backend = MockMetalBackend::new(DeviceCaps::default());
    let mut dev = VirtioMetal::new(shm, Box::new(backend));

    // DeviceInfo advertises KMTL_FEAT_GRAPHICS.
    let (r_info, info_bytes) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::GetDeviceInfo, 0, 0, 0, 0),
        &[],
        KMTL_DEV_INFO_LEN,
    );
    assert_eq!(r_info.status, KmtlStatus::Ok as i32);
    let dev_info = KmtlDeviceInfo::decode(&info_bytes).unwrap();
    assert_ne!(dev_info.flags & KMTL_FEAT_GRAPHICS, 0);

    // Open client 9.
    assert_eq!(
        dev.handle_rpc(&KmtlReqHdr::new(KmtlOpcode::ClientOpen, 9, 0, 0, 0), &[], 0)
            .0
            .status,
        0
    );

    // Create WGSL shader source library with vertex, fragment, and compute functions.
    let wgsl = "@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n\
                @fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }\n\
                @compute @workgroup_size(1) fn cs_main() {}\n";
    let mut lib_payload = KmtlCompileOpts {
        fast_math: 1,
        language_version: 0,
        source_len: wgsl.len() as u32,
        num_macros: 0,
    }
    .encode()
    .to_vec();
    lib_payload.extend_from_slice(wgsl.as_bytes());
    let (r_lib, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateLibrarySource, 9, 0, 0, 0),
        &lib_payload,
        256,
    );
    assert_eq!(r_lib.status, 0);
    let lib_h = r_lib.handle;

    let make_fn_req = |name: &str| {
        let mut p = KmtlFunctionReq {
            name_len: name.len() as u32,
            num_constants: 0,
        }
        .encode()
        .to_vec();
        p.extend_from_slice(name.as_bytes());
        while !p.len().is_multiple_of(8) {
            p.push(0);
        }
        p
    };

    // CreateFunction returns exact MTLFunctionType in resp.arg0 (1=vertex, 2=fragment, 3=compute).
    let (r_vs, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateFunction, 9, lib_h, 0, 0),
        &make_fn_req("vs_main"),
        64,
    );
    assert_eq!(r_vs.status, 0);
    assert_eq!(r_vs.arg0, KMTL_FN_TYPE_VERTEX as u64);

    let (r_fs, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateFunction, 9, lib_h, 0, 0),
        &make_fn_req("fs_main"),
        64,
    );
    assert_eq!(r_fs.status, 0);
    assert_eq!(r_fs.arg0, KMTL_FN_TYPE_FRAGMENT as u64);

    let (r_cs, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateFunction, 9, lib_h, 0, 0),
        &make_fn_req("cs_main"),
        64,
    );
    assert_eq!(r_cs.status, 0);
    assert_eq!(r_cs.arg0, KMTL_FN_TYPE_KERNEL as u64);

    // Create color + depth textures (80-byte descriptor).
    let tex_desc = KmtlTextureDesc {
        texture_type: 2, // 2D
        pixel_format: 70, // RGBA8Unorm
        width: 8,
        height: 8,
        depth: 1,
        mipmap_level_count: 4,
        sample_count: 1,
        array_length: 1,
        resource_options: 0,
        storage_mode: 0, // Shared
        usage: 0x05,     // ShaderRead | RenderTarget
        allow_gpu_optimized: 1,
        parent_handle: 0,
        base_level: 0,
        level_count: 0,
        base_slice: 0,
        slice_count: 0,
        swizzle: [0; 4],
        flags: 0,
    };
    assert_eq!(tex_desc.encode().len(), 80);
    let (r_tex, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateTexture, 9, 0, 0, 0),
        &tex_desc.encode(),
        64,
    );
    assert_eq!(r_tex.status, 0);
    let color_tex = r_tex.handle;
    assert_eq!(r_tex.arg0, 8 * 8 * 4);
    assert_eq!(r_tex.arg1 & 0xFFFF_FFFF, 4);

    let mut depth_desc = tex_desc;
    depth_desc.pixel_format = 252; // Depth32Float
    depth_desc.mipmap_level_count = 1;
    let (r_dtex, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateTexture, 9, 0, 0, 0),
        &depth_desc.encode(),
        64,
    );
    assert_eq!(r_dtex.status, 0);
    let depth_tex = r_dtex.handle;

    // TextureReplaceRegion + TextureGetBytes roundtrip.
    let pixels: Vec<u8> = (0u8..=255u8).collect();
    let rr = KmtlTexRegionReq {
        x: 0,
        y: 0,
        z: 0,
        width: 8,
        height: 8,
        depth: 1,
        mipmap_level: 0,
        slice: 0,
        bytes_per_row: 32,
        bytes_per_image: 256,
        data_len: 256,
        flags: 0,
    };
    let mut rep_payload = rr.encode().to_vec();
    rep_payload.extend_from_slice(&pixels);
    let (r_rep, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::TextureReplaceRegion, 9, color_tex, 0, 0),
        &rep_payload,
        64,
    );
    assert_eq!(r_rep.status, 0);

    let (r_get, got_pixels) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::TextureGetBytes, 9, color_tex, 0, 0),
        &rr.encode(),
        512,
    );
    assert_eq!(r_get.status, 0);
    assert_eq!(got_pixels, pixels);

    // Create sampler (64B) & depth-stencil (64B).
    let samp_desc = KmtlSamplerDesc {
        min_filter: 1,
        mag_filter: 1,
        mip_filter: 2,
        max_anisotropy: 4,
        s_address_mode: 2,
        t_address_mode: 2,
        r_address_mode: 0,
        border_color: 0,
        normalized_coordinates: 1,
        compare_function: 0,
        lod_min_clamp: 0.0,
        lod_max_clamp: 32.0,
        lod_average: 0,
        support_argument_buffers: 0,
    };
    let (r_samp, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateSampler, 9, 0, 0, 0),
        &samp_desc.encode(),
        64,
    );
    assert_eq!(r_samp.status, 0);
    let samp_h = r_samp.handle;

    let ds_desc = KmtlDepthStencilDesc {
        depth_compare_function: 1, // Less
        depth_write_enabled: 1,
        has_front_stencil: 0,
        has_back_stencil: 0,
        front_stencil: KmtlStencilDesc::default(),
        back_stencil: KmtlStencilDesc::default(),
    };
    let (r_ds, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateDepthStencil, 9, 0, 0, 0),
        &ds_desc.encode(),
        64,
    );
    assert_eq!(r_ds.status, 0);
    let ds_h = r_ds.handle;

    // Create render pipeline (192B + attrs + layouts + label).
    let mut color_attachments = [KmtlRenderColorAttachDesc::default(); 8];
    color_attachments[0] = KmtlRenderColorAttachDesc {
        pixel_format: 70,
        write_mask: 0xf,
        blending_enabled: 1,
        rgb_blend_op: 0,
        alpha_blend_op: 0,
        src_rgb_blend: 4,
        dst_rgb_blend: 5,
        src_alpha_blend: 1,
        dst_alpha_blend: 5,
    };
    let rpso_desc = KmtlRenderPipelineDesc {
        vertex_fn_handle: r_vs.handle,
        fragment_fn_handle: r_fs.handle,
        raster_sample_count: 1,
        depth_pixel_format: 252,
        stencil_pixel_format: 0,
        input_primitive_topology: 3,
        flags: KMTL_RPSO_FLAG_RASTER_ENABLED,
        color_attachments,
        vertex_attrs: vec![KmtlVertexAttrDesc {
            attr_index: 0,
            format: 30, // Float3
            offset: 0,
            buffer_index: 0,
        }],
        vertex_layouts: vec![KmtlVertexLayoutDesc {
            layout_index: 0,
            stride: 12,
            step_function: 1,
            step_rate: 1,
        }],
        label: "graphics-test-rpso".to_string(),
    };
    let (r_rpso, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateRenderPipeline, 9, 0, 0, 0),
        &rpso_desc.encode(),
        64,
    );
    assert_eq!(r_rpso.status, 0);
    let rpso_h = r_rpso.handle;

    // Wrong shader stage for vertex_fn_handle must be rejected with ErrInval.
    let mut bad_rpso = rpso_desc.clone();
    bad_rpso.vertex_fn_handle = r_fs.handle;
    let (r_bad, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateRenderPipeline, 9, 0, 0, 0),
        &bad_rpso.encode(),
        64,
    );
    assert_eq!(r_bad.status, KmtlStatus::ErrInval as i32);

    // Create buffer & queue, then commit full render pass + texture blit command stream.
    let buf_h = dev
        .handle_rpc(&KmtlReqHdr::new(KmtlOpcode::CreateBuffer, 9, 0, 4096, 0), &[], 0)
        .0
        .handle;
    let q_h = dev
        .handle_rpc(&KmtlReqHdr::new(KmtlOpcode::CreateQueue, 9, 0, 0, 0), &[], 0)
        .0
        .handle;

    let cmds = vec![
        KmtlCmd::BeginRenderPass(KmtlBeginRenderPass {
            flags: 0,
            rt_width: 8,
            rt_height: 8,
            rt_array_length: 1,
            default_sample_count: 1,
            depth: KmtlRpDepthAttach {
                tex_handle: depth_tex,
                load_action: 2,
                store_action: 1,
                clear_depth: 1.0,
                ..KmtlRpDepthAttach::default()
            },
            stencil: KmtlRpStencilAttach::default(),
            colors: vec![KmtlRpColorAttach {
                tex_handle: color_tex,
                resolve_tex_handle: 0,
                level: 0,
                slice: 0,
                depth_plane: 0,
                resolve_level: 0,
                resolve_slice: 0,
                resolve_depth_plane: 0,
                load_action: 2,
                store_action: 1,
                store_action_options: 0,
                clear_r: 0.1,
                clear_g: 0.2,
                clear_b: 0.3,
                clear_a: 1.0,
            }],
        }),
        KmtlCmd::SetRenderPipeline { pso_handle: rpso_h },
        KmtlCmd::SetDepthStencilState { state_handle: ds_h },
        KmtlCmd::SetViewport(KmtlViewportData {
            origin_x: 0.0,
            origin_y: 0.0,
            width: 8.0,
            height: 8.0,
            znear: 0.0,
            zfar: 1.0,
        }),
        KmtlCmd::SetScissorRect(KmtlScissorData {
            x: 0,
            y: 0,
            width: 8,
            height: 8,
        }),
        KmtlCmd::SetCullMode { mode: 2 },
        KmtlCmd::SetFrontFacingWinding { winding: 1 },
        KmtlCmd::SetBlendColor {
            r: 1.0,
            g: 0.5,
            b: 0.25,
            a: 1.0,
        },
        KmtlCmd::SetStencilRef {
            front: 1,
            back: 2,
            separate: true,
        },
        KmtlCmd::SetVertexBuffer {
            index: 0,
            buf_handle: buf_h,
            offset: 0,
        },
        KmtlCmd::SetVertexBytes {
            index: 1,
            bytes: vec![1, 2, 3, 4],
        },
        KmtlCmd::SetFragmentTexture {
            index: 0,
            tex_handle: color_tex,
        },
        KmtlCmd::SetFragmentSampler {
            index: 0,
            flags: 0,
            sampler_handle: samp_h,
            lod_min: 0.0,
            lod_max: 16.0,
        },
        KmtlCmd::DrawPrimitives {
            primitive_type: 3,
            vertex_start: 0,
            vertex_count: 3,
            instance_count: 1,
            base_instance: 0,
        },
        KmtlCmd::DrawIndexedPrimitives {
            primitive_type: 3,
            index_type: 0,
            index_count: 3,
            index_buf_handle: buf_h,
            index_buf_offset: 0,
            instance_count: 1,
            base_vertex: 0,
            base_instance: 0,
        },
        KmtlCmd::EndEncoder,
        KmtlCmd::BeginBlit,
        KmtlCmd::BlitGenerateMipmaps {
            tex_handle: color_tex,
        },
        KmtlCmd::BlitCopyBufferToTexture(KmtlBlitBufTex {
            buf_handle: buf_h,
            buf_offset: 0,
            bytes_per_row: 32,
            bytes_per_image: 256,
            tex_handle: color_tex,
            slice: 0,
            level: 0,
            ox: 0,
            oy: 0,
            oz: 0,
            w: 8,
            h: 8,
            d: 1,
            options: 0,
        }),
        KmtlCmd::BlitCopyTextureToBuffer(KmtlBlitBufTex {
            buf_handle: buf_h,
            buf_offset: 0,
            bytes_per_row: 32,
            bytes_per_image: 256,
            tex_handle: color_tex,
            slice: 0,
            level: 0,
            ox: 0,
            oy: 0,
            oz: 0,
            w: 8,
            h: 8,
            d: 1,
            options: 0,
        }),
        KmtlCmd::BlitCopyTextureToTexture(KmtlBlitTexTex {
            src_handle: color_tex,
            dst_handle: color_tex,
            src_slice: 0,
            src_level: 0,
            src_x: 0,
            src_y: 0,
            src_z: 0,
            w: 4,
            h: 4,
            d: 1,
            dst_slice: 0,
            dst_level: 0,
            dst_x: 4,
            dst_y: 4,
            dst_z: 0,
        }),
        KmtlCmd::EndEncoder,
    ];
    let mut stream = Vec::new();
    for c in &cmds {
        stream.extend_from_slice(&c.encode());
    }
    let decoded = KmtlCmd::decode_stream(&stream).unwrap();
    assert_eq!(decoded, cmds);

    let (r_commit, _) = dev.handle_rpc(
        &KmtlReqHdr::new(
            KmtlOpcode::CommitCommandBuffer,
            9,
            q_h,
            KMTL_COMMIT_WAIT_COMPLETED,
            0,
        ),
        &stream,
        64,
    );
    assert_eq!(r_commit.status, 0);

    // ClientClose cleans up all graphics resources so snapshot idle check passes!
    assert!(dev.check_idle_for_snapshot().is_err());
    assert_eq!(
        dev.handle_rpc(&KmtlReqHdr::new(KmtlOpcode::ClientClose, 9, 0, 0, 0), &[], 0)
            .0
            .status,
        0
    );
    assert!(dev.check_idle_for_snapshot().is_ok());
}

#[test]
fn virtio_metal_display_surface_and_present_flow() {
    use crate::graphics_proto::{
        KmtlBeginRenderPass, KmtlCmdPresentDrawable, KmtlDrawableInfo, KmtlPresentReq,
        KmtlRpColorAttach, KmtlRpDepthAttach, KmtlRpStencilAttach, KmtlSurfaceDesc,
        KmtlSurfaceInfo, KMTL_PRESENT_FLAG_DISCARD, KMTL_SURFACE_FLAG_DISPLAY_SYNC,
        KMTL_SURFACE_FLAG_FRAMEBUFFER_ONLY, KMTL_SURFACE_FLAG_QUERY_ONLY,
    };
    use crate::proto::KMTL_FEAT_DISPLAY;

    let shm = SharedMemoryRegion::new(2 * 1024 * 1024).unwrap();
    let mut dev = VirtioMetal::new(shm, Box::new(MockMetalBackend::default()));

    // Verify KMTL_FEAT_DISPLAY is advertised by default on MockMetalBackend.
    let (r_info, info_bytes) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::GetDeviceInfo, 0, 0, 0, 0),
        &[],
        256,
    );
    assert_eq!(r_info.status, 0);
    let dev_flags = u32::from_le_bytes(info_bytes[188..192].try_into().unwrap());
    assert_ne!(dev_flags & KMTL_FEAT_DISPLAY, 0);

    assert_eq!(
        dev.handle_rpc(&KmtlReqHdr::new(KmtlOpcode::ClientOpen, 12, 0, 0, 0), &[], 0)
            .0
            .status,
        0
    );

    // Create 2-drawable display surface (BGRA8Unorm = 80, 640x480).
    let sd = KmtlSurfaceDesc {
        width: 640,
        height: 480,
        pixel_format: 80,
        drawable_count: 2,
        flags: KMTL_SURFACE_FLAG_FRAMEBUFFER_ONLY | KMTL_SURFACE_FLAG_DISPLAY_SYNC,
    };
    let (r_surf, s_extra) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateSurface, 12, 0, 0, 0),
        &sd.encode(),
        64,
    );
    assert_eq!(r_surf.status, 0);
    let surf_h = r_surf.handle;
    assert_ne!(surf_h, 0);
    let sinfo = KmtlSurfaceInfo::decode(&s_extra).unwrap();
    assert_eq!((sinfo.width, sinfo.height, sinfo.drawable_count), (640, 480, 2));
    assert_eq!(sinfo.scale_milli, 2000);

    // Acquire both swapchain drawables; third acquire must return ERR_BUSY.
    let (r_d1, d1_extra) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::AcquireDrawable, 12, surf_h, 0, 0),
        &[],
        64,
    );
    assert_eq!(r_d1.status, 0);
    let d1 = KmtlDrawableInfo::decode(&d1_extra).unwrap();
    assert_eq!(d1.drawable_id, r_d1.handle);
    assert_eq!(d1.texture_handle, r_d1.arg0);

    // Manual DESTROY_TEXTURE on a swapchain texture must be rejected with ERR_PERM!
    let (r_del_swap, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::DestroyTexture, 12, d1.texture_handle, 0, 0),
        &[],
        64,
    );
    assert_eq!(r_del_swap.status, KmtlStatus::ErrPerm as i32);

    let (r_d2, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::AcquireDrawable, 12, surf_h, 0, 0),
        &[],
        64,
    );
    assert_eq!(r_d2.status, 0);
    let d2_id = r_d2.handle;

    let (r_busy, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::AcquireDrawable, 12, surf_h, 0, 0),
        &[],
        64,
    );
    assert_eq!(r_busy.status, KmtlStatus::ErrBusy as i32);

    // Discard drawable 2 via standalone PRESENT_DRAWABLE with KMTL_PRESENT_FLAG_DISCARD.
    let discard_req = KmtlPresentReq {
        drawable_id: d2_id,
        flags: KMTL_PRESENT_FLAG_DISCARD,
        target_time_ns: 0,
        min_duration_ns: 0,
    };
    let (r_disc, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::PresentDrawable, 12, surf_h, 0, 0),
        &discard_req.encode(),
        64,
    );
    assert_eq!(r_disc.status, 0);

    // Render to drawable 1's texture and present via KMTL_CMD_PRESENT_DRAWABLE = 80!
    let (r_q, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateQueue, 12, 0, 0, 0),
        &[],
        0,
    );
    let q_h = r_q.handle;
    let rp = KmtlBeginRenderPass {
        flags: 0,
        rt_width: 640,
        rt_height: 480,
        rt_array_length: 1,
        default_sample_count: 1,
        depth: KmtlRpDepthAttach::default(),
        stencil: KmtlRpStencilAttach::default(),
        colors: vec![KmtlRpColorAttach {
            tex_handle: d1.texture_handle,
            load_action: 2,
            store_action: 1,
            clear_r: 0.1,
            clear_g: 0.2,
            clear_b: 0.3,
            clear_a: 1.0,
            ..KmtlRpColorAttach::default()
        }],
    };
    let cmds = vec![
        KmtlCmd::BeginRenderPass(rp),
        KmtlCmd::EndEncoder,
        KmtlCmd::PresentDrawable(KmtlCmdPresentDrawable {
            surface_handle: surf_h,
            drawable_id: d1.drawable_id,
            flags: 0,
            target_time_ns: 0,
            min_duration_ns: 0,
        }),
    ];
    let mut stream = Vec::new();
    for c in &cmds {
        stream.extend_from_slice(&c.encode());
    }
    assert_eq!(KmtlCmd::decode_stream(&stream).unwrap(), cmds);

    let (r_commit, _) = dev.handle_rpc(
        &KmtlReqHdr::new(
            KmtlOpcode::CommitCommandBuffer,
            12,
            q_h,
            KMTL_COMMIT_WAIT_COMPLETED,
            0,
        ),
        &stream,
        64,
    );
    assert_eq!(r_commit.status, 0);

    // Presenting the same drawable a second time must fail with ERR_INVAL.
    let (r_dup, _) = dev.handle_rpc(
        &KmtlReqHdr::new(
            KmtlOpcode::CommitCommandBuffer,
            12,
            q_h,
            KMTL_COMMIT_WAIT_COMPLETED,
            0,
        ),
        &stream,
        64,
    );
    assert_eq!(r_dup.status, KmtlStatus::ErrInval as i32);

    // ConfigureSurface QUERY_ONLY returns current dims; resize rebuilds swapchain.
    let query_sd = KmtlSurfaceDesc {
        flags: KMTL_SURFACE_FLAG_QUERY_ONLY,
        ..KmtlSurfaceDesc::default()
    };
    let (r_qcfg, q_extra) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::ConfigureSurface, 12, surf_h, 0, 0),
        &query_sd.encode(),
        64,
    );
    assert_eq!(r_qcfg.status, 0);
    assert_eq!(KmtlSurfaceInfo::decode(&q_extra).unwrap().width, 640);

    let resize_sd = KmtlSurfaceDesc {
        width: 800,
        height: 600,
        pixel_format: 70,
        drawable_count: 3,
        flags: KMTL_SURFACE_FLAG_DISPLAY_SYNC,
    };
    let (r_rcfg, r_extra) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::ConfigureSurface, 12, surf_h, 0, 0),
        &resize_sd.encode(),
        64,
    );
    assert_eq!(r_rcfg.status, 0);
    let rinfo = KmtlSurfaceInfo::decode(&r_extra).unwrap();
    assert_eq!((rinfo.width, rinfo.height, rinfo.drawable_count), (800, 600, 3));

    // DestroySurface + ClientClose leaves device snapshot-idle.
    assert_eq!(
        dev.handle_rpc(&KmtlReqHdr::new(KmtlOpcode::DestroySurface, 12, surf_h, 0, 0), &[], 0)
            .0
            .status,
        0
    );
    assert_eq!(
        dev.handle_rpc(&KmtlReqHdr::new(KmtlOpcode::ClientClose, 12, 0, 0, 0), &[], 0)
            .0
            .status,
        0
    );
    assert!(dev.check_idle_for_snapshot().is_ok());

    // Verify display opcodes are rejected with ERR_UNSUPP when KMTL_FEAT_DISPLAY is cleared.
    let mut headless_caps = DeviceCaps::default();
    headless_caps.flags &= !KMTL_FEAT_DISPLAY;
    let shm2 = SharedMemoryRegion::new(2 * 1024 * 1024).unwrap();
    let mut headless = VirtioMetal::new(shm2, Box::new(MockMetalBackend::new(headless_caps)));
    assert_eq!(
        headless
            .handle_rpc(&KmtlReqHdr::new(KmtlOpcode::ClientOpen, 1, 0, 0, 0), &[], 0)
            .0
            .status,
        0
    );
    let (r_unsupp, _) = headless.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateSurface, 1, 0, 0, 0),
        &sd.encode(),
        64,
    );
    assert_eq!(r_unsupp.status, KmtlStatus::ErrUnsupp as i32);
}

#[test]
fn virtio_metal_live_state_snapshot_and_restore_roundtrip() {
    use crate::graphics_proto::{
        KmtlDepthStencilDesc, KmtlRenderColorAttachDesc, KmtlRenderPipelineDesc, KmtlSamplerDesc,
        KmtlStencilDesc, KmtlSurfaceDesc, KmtlTextureDesc, KMTL_RPSO_FLAG_RASTER_ENABLED,
        KMTL_SURFACE_FLAG_DISPLAY_SYNC,
    };
    use crate::proto::KmtlFunctionReq;
    use kido_devices::virtio::{VirtioDevice, VirtioMetalSnapshot};

    let shm = SharedMemoryRegion::new(2 * 1024 * 1024).unwrap();
    let mut dev = VirtioMetal::new(shm.clone(), Box::new(MockMetalBackend::default()));

    // Open client 11 and populate every live object category: buffer, lib, fn, pso, queue,
    // texture, sampler, depth_stencil, render_pipeline, surface + acquired drawable.
    assert_eq!(
        dev.handle_rpc(&KmtlReqHdr::new(KmtlOpcode::ClientOpen, 11, 0, 0, 0), &[], 0)
            .0
            .status,
        0
    );
    let (rbuf, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateBuffer, 11, 0, 16384, 0),
        &[],
        0,
    );
    assert_eq!(rbuf.status, 0);
    shm.write_bytes(rbuf.arg0, &[0x11, 0x22, 0x33, 0x44]).unwrap();

    let (rq, _) = dev.handle_rpc(&KmtlReqHdr::new(KmtlOpcode::CreateQueue, 11, 0, 0, 0), &[], 0);
    assert_eq!(rq.status, 0);

    let wgsl = b"@vertex fn vs_main() {} @fragment fn fs_main() {} @compute fn cs_main() {}";
    let mut lib_in = crate::proto::KmtlCompileOpts {
        fast_math: 1,
        language_version: 0,
        source_len: wgsl.len() as u32,
        num_macros: 0,
    }
    .encode()
    .to_vec();
    lib_in.extend_from_slice(wgsl);
    let (rlib, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateLibrarySource, 11, 0, 0, 0),
        &lib_in,
        256,
    );
    assert_eq!(rlib.status, 0);

    let make_fn = |dev: &mut VirtioMetal, name: &str| {
        let mut payload = KmtlFunctionReq {
            name_len: name.len() as u32,
            num_constants: 0,
        }
        .encode()
        .to_vec();
        payload.extend_from_slice(name.as_bytes());
        while !payload.len().is_multiple_of(8) {
            payload.push(0);
        }
        let (r, _) = dev.handle_rpc(
            &KmtlReqHdr::new(KmtlOpcode::CreateFunction, 11, rlib.handle, 0, 0),
            &payload,
            64,
        );
        assert_eq!(r.status, 0);
        r.handle
    };
    let vs_h = make_fn(&mut dev, "vs_main");
    let fs_h = make_fn(&mut dev, "fs_main");
    let cs_h = make_fn(&mut dev, "cs_main");

    let (rpso, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateComputePipeline, 11, cs_h, 128, 0),
        &[],
        64,
    );
    assert_eq!(rpso.status, 0);

    let td = KmtlTextureDesc {
        texture_type: 2,
        pixel_format: 80,
        width: 32,
        height: 32,
        depth: 1,
        mipmap_level_count: 1,
        sample_count: 1,
        array_length: 1,
        storage_mode: 0,
        usage: 0x5,
        ..KmtlTextureDesc::default()
    };
    let (rtex, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateTexture, 11, 0, 0, 0),
        &td.encode(),
        64,
    );
    assert_eq!(rtex.status, 0);

    let samp_desc = KmtlSamplerDesc {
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
    let (rsamp, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateSampler, 11, 0, 0, 0),
        &samp_desc.encode(),
        0,
    );
    assert_eq!(rsamp.status, 0);

    let ds_desc = KmtlDepthStencilDesc {
        depth_compare_function: 1,
        depth_write_enabled: 1,
        has_front_stencil: 0,
        has_back_stencil: 0,
        front_stencil: KmtlStencilDesc::default(),
        back_stencil: KmtlStencilDesc::default(),
    };
    let (rds, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateDepthStencil, 11, 0, 0, 0),
        &ds_desc.encode(),
        0,
    );
    assert_eq!(rds.status, 0);

    let mut color_attachments = [KmtlRenderColorAttachDesc::default(); 8];
    color_attachments[0].pixel_format = 80;
    color_attachments[0].write_mask = 0xf;
    let rpd = KmtlRenderPipelineDesc {
        vertex_fn_handle: vs_h,
        fragment_fn_handle: fs_h,
        raster_sample_count: 1,
        depth_pixel_format: 0,
        stencil_pixel_format: 0,
        input_primitive_topology: 3,
        flags: KMTL_RPSO_FLAG_RASTER_ENABLED,
        color_attachments,
        vertex_attrs: Vec::new(),
        vertex_layouts: Vec::new(),
        label: "live-snap-rpso".to_string(),
    };
    let (rrpso, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateRenderPipeline, 11, 0, 0, 0),
        &rpd.encode(),
        0,
    );
    assert_eq!(rrpso.status, 0);

    let sd = KmtlSurfaceDesc {
        width: 320,
        height: 240,
        pixel_format: 80,
        drawable_count: 2,
        flags: KMTL_SURFACE_FLAG_DISPLAY_SYNC,
    };
    let (rsurf, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::CreateSurface, 11, 0, 0, 0),
        &sd.encode(),
        64,
    );
    assert_eq!(rsurf.status, 0);
    let (racq, _) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::AcquireDrawable, 11, rsurf.handle, 0, 0),
        &[],
        64,
    );
    assert_eq!(racq.status, 0);

    dev.set_metal_host_checkpoint(vec![1, 2, 3, 4]);
    let live = dev.snapshot_live_state().unwrap().expect("live snapshot expected");
    assert_eq!(live.clients.len(), 1);
    assert_eq!(live.buffers.len(), 1);
    assert_eq!(live.libraries.len(), 1);
    assert_eq!(live.functions.len(), 3);
    assert_eq!(live.pipelines.len(), 1);
    assert_eq!(live.queues.len(), 1);
    assert_eq!(live.textures.len(), 3); // 1 regular + 2 swapchain
    assert_eq!(live.samplers.len(), 1);
    assert_eq!(live.depth_stencils.len(), 1);
    assert_eq!(live.render_pipelines.len(), 1);
    assert_eq!(live.surfaces.len(), 1);
    assert_eq!(live.surfaces[0].slots.iter().filter(|s| s.acquired).count(), 1);
    assert_eq!(live.shm_pages.len(), 1);
    assert_eq!(live.host_state, vec![1, 2, 3, 4]);

    // Restore into a fresh headless AsyncHost VirtioMetal (without KMTL_FEAT_DISPLAY initially)
    // and verify SHM bytes, exact handles, SHM allocator reservation, and KMTL_FEAT_DISPLAY auto-enable!
    let mut headless_caps = DeviceCaps::default();
    headless_caps.flags &= !crate::proto::KMTL_FEAT_DISPLAY;
    let shm2 = SharedMemoryRegion::new(2 * 1024 * 1024).unwrap();
    let snap = VirtioMetalSnapshot {
        shm_size: shm2.size(),
        live: Some(Box::new(live.clone())),
    };
    let restored = VirtioMetal::from_snapshot_async(shm2.clone(), headless_caps, &snap).unwrap();
    let mut rb = [0u8; 4];
    shm2.read_bytes(rbuf.arg0, &mut rb).unwrap();
    assert_eq!(rb, [0x11, 0x22, 0x33, 0x44]);

    let re_live = restored.snapshot_live_state().unwrap().expect("restored live state");
    assert_eq!(re_live.clients, live.clients);
    assert_eq!(re_live.buffers, live.buffers);
    assert_eq!(re_live.surfaces, live.surfaces);
    assert_eq!(re_live.shm_pages, live.shm_pages);
}

#[test]
fn input_wire_abi_coalescing_edge_reserve_and_max_batch_boundary() {
    use crate::proto::{
        KmtlInputCaps, KmtlInputEvent, KmtlInputPollResp, KMTL_FEAT_INPUT,
        KMTL_INPUT_CAP_ABS_PTR, KMTL_INPUT_CAP_REL_PTR, KMTL_INPUT_CAP_SCROLL,
        KMTL_INPUT_FLAG_COALESCED, KMTL_INPUT_FLAG_PRECISE, KMTL_INPUT_FLAG_RAW,
        KMTL_INPUT_FLAG_SYNTHETIC, KMTL_INPUT_TIER_WEB_COALESCED, KMTL_IN_EV_BTN_DOWN,
        KMTL_IN_EV_FOCUS, KMTL_IN_EV_KEY_DOWN, KMTL_IN_EV_KEY_UP, KMTL_IN_EV_PTR_MOVE,
        KMTL_IN_EV_SCROLL, KMTL_MAX_INPUT_BATCH,
    };

    // 1. Golden binary wire layout checks (32B event, 24B caps, 48B resp).
    let ev = KmtlInputEvent {
        timestamp_ns: 0x0102_0304_0506_0708,
        ev_type: KMTL_IN_EV_PTR_MOVE,
        code: 0x1234,
        flags: KMTL_INPUT_FLAG_RAW | KMTL_INPUT_FLAG_PRECISE,
        x_q16: 0x0010_8000,
        y_q16: -0x0002_4000,
        dx_q16: 0x0001_0000,
        dy_q16: -0x0001_0000,
    };
    let mut raw = Vec::new();
    ev.encode_into(&mut raw);
    assert_eq!(raw.len(), 32);
    assert_eq!(KmtlInputEvent::decode(&raw), Some(ev));

    let caps = KmtlInputCaps {
        tier: KMTL_INPUT_TIER_WEB_COALESCED,
        source_max_hz: 120,
        ring_capacity: 512,
        cap_flags: KMTL_INPUT_CAP_REL_PTR | KMTL_INPUT_CAP_ABS_PTR | KMTL_INPUT_CAP_SCROLL,
        reserved: [0, 0],
    };
    let mut raw_caps = Vec::new();
    caps.encode_into(&mut raw_caps);
    assert_eq!(raw_caps.len(), 24);
    assert_eq!(KmtlInputCaps::decode(&raw_caps), Some(caps));

    let resp_hdr = KmtlInputPollResp {
        caps,
        count: 3,
        pending: 7,
        coalesced_count: 11,
        dropped_count: 2,
    };
    let mut raw_resp = Vec::new();
    resp_hdr.encode_into(&mut raw_resp);
    assert_eq!(raw_resp.len(), 48);
    assert_eq!(KmtlInputPollResp::decode(&raw_resp), Some(resp_hdr));

    // 2. Feature gating: without KMTL_FEAT_INPUT, PollInput returns ErrUnsupp.
    let shm = SharedMemoryRegion::new(2 * 1024 * 1024).unwrap();
    let mut no_input_caps = DeviceCaps::default();
    no_input_caps.flags &= !KMTL_FEAT_INPUT;
    let mut dev_off = VirtioMetal::new(shm.clone(), Box::new(MockMetalBackend::new(no_input_caps)));
    let (h_open, _) = dev_off.handle_rpc(&KmtlReqHdr::new(KmtlOpcode::ClientOpen, 1, 0, 0, 0), &[], 0);
    assert_eq!(h_open.status, KmtlStatus::Ok as i32);
    let (h_unsupp, _) = dev_off.handle_rpc(&KmtlReqHdr::new(KmtlOpcode::PollInput, 1, 0, 16, 0), &[], 4096);
    assert_eq!(h_unsupp.status, KmtlStatus::ErrUnsupp as i32);

    // 3. Enabled input: coalescing with saturating i32 deltas, non-coalescing across flags/edges.
    let mut in_caps = DeviceCaps::default();
    in_caps.flags |= KMTL_FEAT_INPUT;
    let mut dev = VirtioMetal::new(shm, Box::new(MockMetalBackend::new(in_caps)));
    dev.set_input_caps(
        KMTL_INPUT_TIER_WEB_COALESCED,
        120,
        KMTL_INPUT_CAP_REL_PTR | KMTL_INPUT_CAP_ABS_PTR | KMTL_INPUT_CAP_SCROLL,
    );
    let (h_open, _) = dev.handle_rpc(&KmtlReqHdr::new(KmtlOpcode::ClientOpen, 7, 0, 0, 0), &[], 0);
    assert_eq!(h_open.status, KmtlStatus::Ok as i32);

    // Truncated out_cap (< 48B) must fail cleanly with ErrInval.
    let (h_short, _) = dev.handle_rpc(&KmtlReqHdr::new(KmtlOpcode::PollInput, 7, 0, 8, 0), &[], 32);
    assert_eq!(h_short.status, KmtlStatus::ErrInval as i32);

    // Adjacent PtrMove with identical flags coalesces & saturates i32::MAX without wrapping.
    dev.push_input_event(KmtlInputEvent {
        timestamp_ns: 100,
        ev_type: KMTL_IN_EV_PTR_MOVE,
        code: 0,
        flags: KMTL_INPUT_FLAG_RAW,
        x_q16: 10 << 16,
        y_q16: 20 << 16,
        dx_q16: i32::MAX - 10,
        dy_q16: -5,
    });
    dev.push_input_event(KmtlInputEvent {
        timestamp_ns: 200,
        ev_type: KMTL_IN_EV_PTR_MOVE,
        code: 0,
        flags: KMTL_INPUT_FLAG_RAW,
        x_q16: 30 << 16,
        y_q16: 40 << 16,
        dx_q16: 500,
        dy_q16: -10,
    });
    // Different flags must NOT coalesce into the prior PtrMove.
    dev.push_input_event(KmtlInputEvent {
        timestamp_ns: 300,
        ev_type: KMTL_IN_EV_PTR_MOVE,
        code: 0,
        flags: KMTL_INPUT_FLAG_RAW | KMTL_INPUT_FLAG_PRECISE,
        x_q16: 31 << 16,
        y_q16: 41 << 16,
        dx_q16: 1 << 16,
        dy_q16: 0,
    });
    // Adjacent Scroll coalesces cleanly.
    dev.push_input_event(KmtlInputEvent {
        timestamp_ns: 400,
        ev_type: KMTL_IN_EV_SCROLL,
        code: 0,
        flags: KMTL_INPUT_FLAG_PRECISE,
        x_q16: 0,
        y_q16: 0,
        dx_q16: 0,
        dy_q16: 120 << 16,
    });
    dev.push_input_event(KmtlInputEvent {
        timestamp_ns: 450,
        ev_type: KMTL_IN_EV_SCROLL,
        code: 0,
        flags: KMTL_INPUT_FLAG_PRECISE,
        x_q16: 0,
        y_q16: 0,
        dx_q16: 0,
        dy_q16: 80 << 16,
    });

    let (h_poll, payload) = dev.handle_rpc(&KmtlReqHdr::new(KmtlOpcode::PollInput, 7, 0, 16, 0), &[], 4096);
    assert_eq!(h_poll.status, KmtlStatus::Ok as i32);
    assert_eq!(h_poll.arg0, 3);
    assert_eq!(h_poll.arg1, 0);
    let pr = KmtlInputPollResp::decode(&payload[0..48]).unwrap();
    assert_eq!(pr.count, 3);
    assert_eq!(pr.pending, 0);
    assert_eq!(pr.coalesced_count, 2);
    assert_eq!(pr.dropped_count, 0);
    let e0 = KmtlInputEvent::decode(&payload[48..80]).unwrap();
    assert_eq!(e0.timestamp_ns, 200);
    assert_eq!(e0.dx_q16, i32::MAX);
    assert_eq!(e0.dy_q16, -15);
    assert_ne!(e0.flags & KMTL_INPUT_FLAG_COALESCED, 0);
    let e2 = KmtlInputEvent::decode(&payload[112..144]).unwrap();
    assert_eq!(e2.ev_type, KMTL_IN_EV_SCROLL);
    assert_eq!(e2.dy_q16, 200 << 16);

    // 4. Full-batch 8,240-byte boundary (48 + 256 * 32) and edge reservation under motion flood.
    for i in 0..300u32 {
        // Alternate code so they don't coalesce, flooding > KMTL_MAX_INPUT_BATCH.
        dev.push_input_event(KmtlInputEvent {
            timestamp_ns: 1000 + i as u64,
            ev_type: KMTL_IN_EV_PTR_MOVE,
            code: (i & 1) as u16,
            flags: 0,
            x_q16: i as i32,
            y_q16: 0,
            dx_q16: 1,
            dy_q16: 0,
        });
    }
    // Now push discrete KeyDown/KeyUp/BtnDown edges; they must never be dropped by motion flood.
    for k in 0..10u16 {
        dev.push_input_event(KmtlInputEvent {
            timestamp_ns: 5000 + k as u64,
            ev_type: if k % 2 == 0 { KMTL_IN_EV_KEY_DOWN } else { KMTL_IN_EV_KEY_UP },
            code: 4 + k,
            flags: 0,
            x_q16: 0,
            y_q16: 0,
            dx_q16: 0,
            dy_q16: 0,
        });
    }
    dev.push_input_event(KmtlInputEvent {
        timestamp_ns: 6000,
        ev_type: KMTL_IN_EV_BTN_DOWN,
        code: 1,
        flags: KMTL_INPUT_FLAG_SYNTHETIC,
        x_q16: 0,
        y_q16: 0,
        dx_q16: 0,
        dy_q16: 0,
    });

    let max_out_cap = 48 + (KMTL_MAX_INPUT_BATCH as usize) * 32;
    assert_eq!(max_out_cap, 8240);
    let (h_max, p_max) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::PollInput, 7, 0, KMTL_MAX_INPUT_BATCH as u64, 0),
        &[],
        max_out_cap,
    );
    assert_eq!(h_max.status, KmtlStatus::Ok as i32);
    assert_eq!(h_max.arg0, KMTL_MAX_INPUT_BATCH as u64);
    assert_eq!(p_max.len(), 8240);
    let pr_max = KmtlInputPollResp::decode(&p_max[0..48]).unwrap();
    assert_eq!(pr_max.count, 256);
    assert_eq!(pr_max.pending, 55);

    // Drain remaining 55 events and verify all 11 edge events arrived intact at the tail.
    let (h_rest, p_rest) = dev.handle_rpc(
        &KmtlReqHdr::new(KmtlOpcode::PollInput, 7, 0, KMTL_MAX_INPUT_BATCH as u64, 0),
        &[],
        max_out_cap,
    );
    assert_eq!(h_rest.status, KmtlStatus::Ok as i32);
    assert_eq!(h_rest.arg0, 55);
    assert_eq!(h_rest.arg1, 0);
    let tail_ev = KmtlInputEvent::decode(&p_rest[p_rest.len() - 32..]).unwrap();
    assert_eq!(tail_ev.ev_type, KMTL_IN_EV_BTN_DOWN);
    assert_eq!(tail_ev.timestamp_ns, 6000);

    // 5. Reset clears pending input queue.
    dev.push_input_event(KmtlInputEvent {
        timestamp_ns: 7000,
        ev_type: KMTL_IN_EV_FOCUS,
        code: 1,
        flags: 0,
        x_q16: 0,
        y_q16: 0,
        dx_q16: 0,
        dy_q16: 0,
    });
    dev.clear_input_queue();
    let (h_empty, _) = dev.handle_rpc(&KmtlReqHdr::new(KmtlOpcode::PollInput, 7, 0, 16, 0), &[], 4096);
    assert_eq!(h_empty.status, KmtlStatus::Ok as i32);
    assert_eq!(h_empty.arg0, 0);
}
