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
    for (i, chunk) in cfg_bytes.chunks_exact_mut(4).enumerate() {
        let w = vm
            .bus
            .mmio_read(bar0 + VIRTIO_DEVICE_OFF as u64 + (i * 4) as u64, 4) as u32;
        chunk.copy_from_slice(&w.to_le_bytes());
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
