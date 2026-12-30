use std::io::{Read, Write};

use crc32fast::Hasher as Crc32;
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use flate2::Compression;
use kido_arm64_core::{
    GicDistSnapshot, GicRedistCpuSnapshot, GicVersion, GIC_NUM_IRQS, MAX_VCPUS,
};
use kido_devices::boot::EcamLayout;
use kido_devices::memory::GuestRam;
use kido_devices::pci::ShmBarConfig;
use kido_devices::virtio::blk::BlockBackend;
use kido_devices::virtio::{VirtioDevice, VirtioMetalSnapshot};
use kido_devices::{SmpMachine, SmpMachineStateSnapshot, VcpuSnapshot};
use kido_virtio_net::VirtioNet;

use crate::{
    inspect_snapshot_header, read_cpu_snapshot, read_devices_only, read_payload,
    read_ram_section, scan_ram_bitmap, state_snapshot_flags,
    write_cpu_snapshot, write_devices, write_ram_pages,
    BoundedCrcReader, ChunkedSnapshotBuf, CrcCountingWriter, SnapshotCompression, SnapshotHeader,
    SnapshotStats, HEADER_LEN, SNAPSHOT_MAGIC, SNAPSHOT_VERSION,
    ZSTD_COMPRESSION_LEVEL,
};

pub const SNAPSHOT_VERSION_V2: u32 = 2;

pub(crate) fn write_v2_state_only<W: Write>(
    w: &mut CrcCountingWriter<W>,
    state: &SmpMachineStateSnapshot,
    flags: u32,
) -> Result<usize, String> {
    // Section 1: Machine metadata & SMP globals
    w.write_u64(state.ecam.base)?;
    w.write_u64(state.ecam.size)?;
    w.write_u32(state.ecam.max_bus)?;
    w.write_u64(state.elapsed_secs)?;
    w.write_u8(state.next_pci_slot)?;
    w.write_u32(state.num_vcpus)?;
    w.write_u64(state.shared_clock_ticks)?;
    w.write_u64(state.tlb_global_epoch)?;

    // Section 1b: Per-vCPU snapshots
    for vcpu in &state.vcpus {
        w.write_u32(vcpu.vcpu_id)?;
        w.write_u8(vcpu.online_state)?;
        w.write_u64(vcpu.boot_pc)?;
        w.write_u64(vcpu.boot_x0)?;
        write_cpu_snapshot(w, &vcpu.cpu)?;
    }

    // Section 2: Split GICv3 Distributor + per-vCPU Redistributors
    let d = &state.gic_dist;
    w.write_u8(match d.version {
        GicVersion::V2 => 2,
        GicVersion::V3 => 3,
    })?;
    w.write_u32(d.dist_ctlr)?;
    for arr in [
        &d.spi_igroup,
        &d.spi_enabled,
        &d.spi_pending,
        &d.spi_level,
        &d.spi_active,
    ] {
        for &v in arr {
            w.write_u32(v)?;
        }
    }
    w.write_bytes(&d.spi_priority)?;
    w.write_bytes(&d.spi_target)?;
    for &v in &d.spi_irouter {
        w.write_u64(v)?;
    }
    for &v in &d.spi_icfgr {
        w.write_u32(v)?;
    }

    for rd in &state.gic_redists {
        for &v in &[
            rd.waker,
            rd.igroup0,
            rd.enabled0,
            rd.pending0,
            rd.level0,
            rd.active0,
            rd.icfgr1,
            rd.igrpmod0,
            rd.cpu_ctlr,
            rd.pmr,
            rd.bpr,
            rd.bpr1,
            rd.icc_ctlr,
        ] {
            w.write_u32(v)?;
        }
        w.write_bytes(&rd.priority0)?;
        let prio_len = u32::try_from(rd.active_prios.len())
            .map_err(|_| "redist active_prios length overflow".to_string())?;
        w.write_u32(prio_len)?;
        for &(intid, prio) in &rd.active_prios {
            w.write_u32(intid)?;
            w.write_u8(prio)?;
        }
    }

    let dirty_blocks = write_devices(w, &state.pl011, &state.pl031, &state.pci, flags)?;
    Ok(dirty_blocks)
}

fn write_v2_payload<W: Write>(
    w: &mut CrcCountingWriter<W>,
    state: SmpMachineStateSnapshot,
    ram: &[u8],
    total_pages: usize,
    present_pages: usize,
    bitmap: &[u8],
    flags: u32,
) -> Result<(usize, usize, usize), String> {
    let dirty_blocks_total = write_v2_state_only(w, &state, flags)?;
    // Free cloned SMP + VirtIO-Metal state before compressing guest RAM.
    drop(state);
    write_ram_pages(w, ram, total_pages, present_pages, bitmap)?;

    Ok((total_pages, present_pages, dirty_blocks_total))
}

pub(crate) fn read_v2_state_only<R: Read>(
    r: &mut BoundedCrcReader<R>,
    flags: u32,
) -> Result<SmpMachineStateSnapshot, String> {
    let ecam = EcamLayout {
        base: r.read_u64()?,
        size: r.read_u64()?,
        max_bus: r.read_u32()?,
    };
    let elapsed_secs = r.read_u64()?;
    let next_pci_slot = r.read_u8()?;
    let num_vcpus = r.read_u32()?;
    if num_vcpus == 0 || (num_vcpus as usize) > MAX_VCPUS {
        return Err(format!(
            "invalid v2 snapshot num_vcpus {num_vcpus} (expected 1..={MAX_VCPUS})"
        ));
    }
    let shared_clock_ticks = r.read_u64()?;
    let tlb_global_epoch = r.read_u64()?;

    let n = num_vcpus as usize;
    let mut vcpus = Vec::with_capacity(n);
    for i in 0..n {
        let vcpu_id = r.read_u32()?;
        if vcpu_id as usize != i {
            return Err(format!(
                "v2 snapshot vcpu_id mismatch: expected {i}, got {vcpu_id}"
            ));
        }
        let online_state = r.read_u8()?;
        let boot_pc = r.read_u64()?;
        let boot_x0 = r.read_u64()?;
        let cpu = read_cpu_snapshot(r)?;
        vcpus.push(VcpuSnapshot {
            vcpu_id,
            online_state,
            boot_pc,
            boot_x0,
            cpu,
        });
    }

    // Section 2: Split GICv3 Distributor + per-vCPU Redistributors
    let gic_version = match r.read_u8()? {
        2 => GicVersion::V2,
        3 => GicVersion::V3,
        other => return Err(format!("invalid GIC version {other} in v2 snapshot")),
    };
    let dist_ctlr = r.read_u32()?;
    let mut read_u32_3 = || -> Result<[u32; 3], String> {
        Ok([r.read_u32()?, r.read_u32()?, r.read_u32()?])
    };
    let spi_igroup = read_u32_3()?;
    let spi_enabled = read_u32_3()?;
    let spi_pending = read_u32_3()?;
    let spi_level = read_u32_3()?;
    let spi_active = read_u32_3()?;
    let mut spi_priority = [0u8; 96];
    r.read_exact_checked(&mut spi_priority)?;
    let mut spi_target = [0u8; 96];
    r.read_exact_checked(&mut spi_target)?;
    let mut spi_irouter = [0u64; 96];
    for slot in &mut spi_irouter {
        *slot = r.read_u64()?;
    }
    let mut spi_icfgr = [0u32; 6];
    for slot in &mut spi_icfgr {
        *slot = r.read_u32()?;
    }
    let gic_dist = GicDistSnapshot {
        version: gic_version,
        dist_ctlr,
        spi_igroup,
        spi_enabled,
        spi_pending,
        spi_level,
        spi_active,
        spi_priority,
        spi_target,
        spi_irouter,
        spi_icfgr,
    };

    let mut gic_redists = Vec::with_capacity(n);
    for _ in 0..n {
        let waker = r.read_u32()?;
        let igroup0 = r.read_u32()?;
        let enabled0 = r.read_u32()?;
        let pending0 = r.read_u32()?;
        let level0 = r.read_u32()?;
        let active0 = r.read_u32()?;
        let icfgr1 = r.read_u32()?;
        let igrpmod0 = r.read_u32()?;
        let cpu_ctlr = r.read_u32()?;
        let pmr = r.read_u32()?;
        let bpr = r.read_u32()?;
        let bpr1 = r.read_u32()?;
        let icc_ctlr = r.read_u32()?;
        let mut priority0 = [0u8; 32];
        r.read_exact_checked(&mut priority0)?;
        let prio_len = r.read_u32()? as usize;
        if prio_len > GIC_NUM_IRQS {
            return Err(format!(
                "v2 snapshot redist active_prios length {prio_len} exceeds {GIC_NUM_IRQS}"
            ));
        }
        let mut active_prios = Vec::with_capacity(prio_len);
        for _ in 0..prio_len {
            let intid = r.read_u32()?;
            let prio = r.read_u8()?;
            if (intid as usize) >= GIC_NUM_IRQS {
                return Err(format!("invalid GIC INTID {intid} in v2 active_prios"));
            }
            active_prios.push((intid, prio));
        }
        gic_redists.push(GicRedistCpuSnapshot {
            waker,
            igroup0,
            enabled0,
            pending0,
            level0,
            active0,
            icfgr1,
            igrpmod0,
            priority0,
            cpu_ctlr,
            pmr,
            bpr,
            bpr1,
            icc_ctlr,
            active_prios,
        });
    }

    let (pl011, pl031, pci) = read_devices_only(r, flags)?;

    Ok(SmpMachineStateSnapshot {
        num_vcpus,
        shared_clock_ticks,
        tlb_global_epoch,
        vcpus,
        gic_dist,
        gic_redists,
        pl011,
        pl031,
        pci,
        ecam,
        elapsed_secs,
        next_pci_slot,
    })
}

fn read_v2_payload<R: Read>(
    r: &mut BoundedCrcReader<R>,
    ram_base: u64,
    ram_size: usize,
    flags: u32,
    reusable_ram: &mut Option<GuestRam>,
) -> Result<(SmpMachineStateSnapshot, GuestRam), String> {
    let state = read_v2_state_only(r, flags)?;
    let ram = read_ram_section(r, ram_base, ram_size, reusable_ram)?;
    Ok((state, ram))
}

pub(crate) fn decompress_v2_payload(
    hdr: &SnapshotHeader,
    compressed_payload: &[u8],
    ram_size: usize,
    reusable_ram: &mut Option<GuestRam>,
) -> Result<(SmpMachineStateSnapshot, GuestRam), String> {
    match hdr.compression {
        SnapshotCompression::Raw => {
            let mut reader = BoundedCrcReader::new(compressed_payload, hdr.uncompressed_len);
            let res = read_v2_payload(&mut reader, hdr.ram_base, ram_size, hdr.flags, reusable_ram)?;
            reader.finish_and_verify(hdr.uncompressed_crc32)?;
            Ok(res)
        }
        SnapshotCompression::Lz4 => {
            let dec = lz4_flex::frame::FrameDecoder::new(compressed_payload);
            let mut reader = BoundedCrcReader::new(dec, hdr.uncompressed_len);
            let res = read_v2_payload(&mut reader, hdr.ram_base, ram_size, hdr.flags, reusable_ram)?;
            reader.finish_and_verify(hdr.uncompressed_crc32)?;
            Ok(res)
        }
        SnapshotCompression::Deflate => {
            let dec = DeflateDecoder::new(compressed_payload);
            let mut reader = BoundedCrcReader::new(dec, hdr.uncompressed_len);
            let res = read_v2_payload(&mut reader, hdr.ram_base, ram_size, hdr.flags, reusable_ram)?;
            let dec = reader.finish_and_verify(hdr.uncompressed_crc32)?;
            if dec.total_in() != compressed_payload.len() as u64 {
                return Err(format!(
                    "v2 snapshot deflate stream has trailing compressed bytes: consumed {}, total {}",
                    dec.total_in(),
                    compressed_payload.len()
                ));
            }
            Ok(res)
        }
        SnapshotCompression::Zstd => {
            let dec = zstd_native::Decoder::with_buffer(compressed_payload);
            let mut reader = BoundedCrcReader::new(dec, hdr.uncompressed_len);
            let res = read_v2_payload(&mut reader, hdr.ram_base, ram_size, hdr.flags, reusable_ram)?;
            let dec = reader.finish_and_verify(hdr.uncompressed_crc32)?;
            if !dec.into_inner().is_empty() {
                return Err("v2 snapshot zstd stream has trailing compressed bytes".to_string());
            }
            Ok(res)
        }
        SnapshotCompression::Lz4Chunked => {
            crate::lz4_chunked::decompress_lz4_chunked_v2_payload(
                hdr,
                compressed_payload,
                ram_size,
                reusable_ram,
            )
        }
    }
}

/// Save an SMP machine into a chunked `.kwsn` v2 snapshot buffer (fixed 2 MiB slabs,
/// zero `Vec` doubling spikes inside 1 GiB Wasm linear memory).
/// Caller MUST ensure all vCPUs are paused at a clean barrier before invoking this function.
pub fn save_smp_snapshot_chunked(
    vm: &SmpMachine,
    compression: SnapshotCompression,
) -> Result<(ChunkedSnapshotBuf, SnapshotStats), String> {
    if compression == SnapshotCompression::Lz4Chunked {
        return crate::lz4_chunked::save_v2_lz4_chunked(vm);
    }
    vm.ram.materialize_all();
    let state = vm.snapshot_state()?;
    let ram = vm.ram.as_slice();
    let ram_base = vm.ram.base();
    let ram_bytes = ram.len();
    let (total_pages, present_pages, bitmap) = scan_ram_bitmap(ram)?;
    let flags = state_snapshot_flags(&state.pci);

    let mut out = ChunkedSnapshotBuf::new_with_header_placeholder()?;

    let (total_pages, present_pages, dirty_disk_blocks, uncompressed_len, uncompressed_crc) =
        match compression {
            SnapshotCompression::Raw => {
                let mut w = CrcCountingWriter::new(&mut out);
                let (tp, pp, db) = write_v2_payload(
                    &mut w,
                    state,
                    ram,
                    total_pages,
                    present_pages,
                    &bitmap,
                    flags,
                )?;
                let (_, len, crc) = w.finish()?;
                (tp, pp, db, len, crc)
            }
            SnapshotCompression::Lz4 => {
                let enc = lz4_flex::frame::FrameEncoder::new(&mut out);
                let mut w = CrcCountingWriter::new(enc);
                let (tp, pp, db) = write_v2_payload(
                    &mut w,
                    state,
                    ram,
                    total_pages,
                    present_pages,
                    &bitmap,
                    flags,
                )?;
                let (enc, len, crc) = w.finish()?;
                enc.finish()
                    .map_err(|e| format!("lz4 frame finish error: {e}"))?;
                (tp, pp, db, len, crc)
            }
            SnapshotCompression::Deflate => {
                let enc = DeflateEncoder::new(&mut out, Compression::default());
                let mut w = CrcCountingWriter::new(enc);
                let (tp, pp, db) = write_v2_payload(
                    &mut w,
                    state,
                    ram,
                    total_pages,
                    present_pages,
                    &bitmap,
                    flags,
                )?;
                let (enc, len, crc) = w.finish()?;
                enc.finish()
                    .map_err(|e| format!("deflate finish error: {e}"))?;
                (tp, pp, db, len, crc)
            }
            SnapshotCompression::Zstd => {
                let enc = zstd_native::Encoder::new(&mut out, ZSTD_COMPRESSION_LEVEL);
                let mut w = CrcCountingWriter::new(enc);
                let (tp, pp, db) = write_v2_payload(
                    &mut w,
                    state,
                    ram,
                    total_pages,
                    present_pages,
                    &bitmap,
                    flags,
                )?;
                let (enc, len, crc) = w.finish()?;
                enc.finish()
                    .map_err(|e| format!("zstd finish error: {e}"))?;
                (tp, pp, db, len, crc)
            }
            SnapshotCompression::Lz4Chunked => unreachable!(),
        };

    let compressed_len = out.payload_len() as u64;
    let compressed_crc = if compression == SnapshotCompression::Raw {
        uncompressed_crc
    } else {
        out.payload_crc32()
    };

    let mut hdr = [0u8; HEADER_LEN];
    hdr[0..4].copy_from_slice(&SNAPSHOT_MAGIC);
    hdr[4..8].copy_from_slice(&SNAPSHOT_VERSION_V2.to_le_bytes());
    hdr[8..12].copy_from_slice(&flags.to_le_bytes());
    hdr[12] = compression as u8;
    hdr[16..24].copy_from_slice(&ram_base.to_le_bytes());
    hdr[24..32].copy_from_slice(&(ram_bytes as u64).to_le_bytes());
    hdr[32..40].copy_from_slice(&uncompressed_len.to_le_bytes());
    hdr[40..48].copy_from_slice(&compressed_len.to_le_bytes());
    hdr[48..52].copy_from_slice(&compressed_crc.to_le_bytes());
    hdr[52..56].copy_from_slice(&uncompressed_crc.to_le_bytes());
    out.write_header(&hdr);

    let stats = SnapshotStats {
        ram_bytes,
        total_pages,
        present_pages,
        dirty_disk_blocks,
        uncompressed_bytes: uncompressed_len,
        compressed_bytes: compressed_len,
        total_bytes: out.total_len(),
        compression,
    };
    Ok((out, stats))
}

/// Save an SMP machine into a contiguous `.kwsn` v2 snapshot `Vec<u8>`.
/// Caller MUST ensure all vCPUs are paused at a clean barrier before invoking this function.
pub fn save_smp_snapshot(
    vm: &SmpMachine,
    compression: SnapshotCompression,
) -> Result<(Vec<u8>, SnapshotStats), String> {
    let (buf, stats) = save_smp_snapshot_chunked(vm, compression)?;
    Ok((buf.into_vec()?, stats))
}

/// Restore either a `.kwsn` v1 or `.kwsn` v2 snapshot into an `SmpMachine`.
/// Legacy v1 snapshots load cleanly as 1-vCPU (or with `target_cpus - 1` idle secondaries ready).
pub fn restore_smp_snapshot(
    bytes: &[u8],
    target_cpus: usize,
    block_backends: Vec<Box<dyn BlockBackend>>,
) -> Result<(SmpMachine, SnapshotHeader), String> {
    restore_smp_snapshot_with_metal(bytes, target_cpus, block_backends, |_metal| {
        Err("snapshot contains VirtIO-Metal device but no metal factory was provided".to_string())
    })
}

pub fn restore_smp_snapshot_with_metal<FM>(
    bytes: &[u8],
    target_cpus: usize,
    block_backends: Vec<Box<dyn BlockBackend>>,
    metal_factory: FM,
) -> Result<(SmpMachine, SnapshotHeader), String>
where
    FM: FnMut(&VirtioMetalSnapshot) -> Result<(Box<dyn VirtioDevice>, ShmBarConfig), String>,
{
    let mut no_reuse = None;
    restore_smp_snapshot_with_metal_reusing_ram(
        bytes,
        target_cpus,
        block_backends,
        metal_factory,
        &mut no_reuse,
    )
}

pub fn restore_smp_snapshot_with_metal_reusing_ram<FM>(
    bytes: &[u8],
    target_cpus: usize,
    block_backends: Vec<Box<dyn BlockBackend>>,
    metal_factory: FM,
    reusable_ram: &mut Option<GuestRam>,
) -> Result<(SmpMachine, SnapshotHeader), String>
where
    FM: FnMut(&VirtioMetalSnapshot) -> Result<(Box<dyn VirtioDevice>, ShmBarConfig), String>,
{
    let hdr = inspect_snapshot_header(bytes)?;
    let compressed_payload = &bytes[HEADER_LEN..];

    if hdr.compression == SnapshotCompression::Raw {
        if hdr.compressed_len != hdr.uncompressed_len {
            return Err(format!(
                "raw snapshot length mismatch: compressed={}, uncompressed={}",
                hdr.compressed_len, hdr.uncompressed_len
            ));
        }
        if hdr.compressed_crc32 != hdr.uncompressed_crc32 {
            return Err(format!(
                "raw snapshot CRC32 header mismatch: compressed={:#010x}, uncompressed={:#010x}",
                hdr.compressed_crc32, hdr.uncompressed_crc32
            ));
        }
    } else {
        let mut comp_hasher = Crc32::new();
        comp_hasher.update(compressed_payload);
        let actual_comp_crc = comp_hasher.finalize();
        if actual_comp_crc != hdr.compressed_crc32 {
            return Err(format!(
                "snapshot compressed CRC32 mismatch: expected {:#010x}, got {actual_comp_crc:#010x}",
                hdr.compressed_crc32
            ));
        }
    }

    let ram_size =
        usize::try_from(hdr.ram_size).map_err(|_| "snapshot ram_size overflows usize".to_string())?;

    let (smp_state, ram) = if hdr.version == SNAPSHOT_VERSION_V2 {
        decompress_v2_payload(&hdr, compressed_payload, ram_size, reusable_ram)?
    } else if hdr.version == SNAPSHOT_VERSION {
        let (v1_state, ram) = match hdr.compression {
            SnapshotCompression::Raw => {
                let mut reader = BoundedCrcReader::new(compressed_payload, hdr.uncompressed_len);
                let res = read_payload(&mut reader, hdr.ram_base, ram_size, hdr.flags, reusable_ram)?;
                reader.finish_and_verify(hdr.uncompressed_crc32)?;
                res
            }
            SnapshotCompression::Lz4 => {
                let dec = lz4_flex::frame::FrameDecoder::new(compressed_payload);
                let mut reader = BoundedCrcReader::new(dec, hdr.uncompressed_len);
                let res = read_payload(&mut reader, hdr.ram_base, ram_size, hdr.flags, reusable_ram)?;
                reader.finish_and_verify(hdr.uncompressed_crc32)?;
                res
            }
            SnapshotCompression::Deflate => {
                let dec = DeflateDecoder::new(compressed_payload);
                let mut reader = BoundedCrcReader::new(dec, hdr.uncompressed_len);
                let res = read_payload(&mut reader, hdr.ram_base, ram_size, hdr.flags, reusable_ram)?;
                let dec = reader.finish_and_verify(hdr.uncompressed_crc32)?;
                if dec.total_in() != compressed_payload.len() as u64 {
                    return Err(format!(
                        "snapshot deflate stream has trailing compressed bytes: consumed {}, total {}",
                        dec.total_in(),
                        compressed_payload.len()
                    ));
                }
                res
            }
            SnapshotCompression::Zstd => {
                let dec = zstd_native::Decoder::with_buffer(compressed_payload);
                let mut reader = BoundedCrcReader::new(dec, hdr.uncompressed_len);
                let res = read_payload(&mut reader, hdr.ram_base, ram_size, hdr.flags, reusable_ram)?;
                let dec = reader.finish_and_verify(hdr.uncompressed_crc32)?;
                if !dec.into_inner().is_empty() {
                    return Err("snapshot zstd stream has trailing compressed bytes".to_string());
                }
                res
            }
            SnapshotCompression::Lz4Chunked => {
                crate::lz4_chunked::decompress_lz4_chunked_v1_payload(
                    &hdr,
                    compressed_payload,
                    ram_size,
                    reusable_ram,
                )?
            }
        };
        (
            SmpMachineStateSnapshot::from_v1(v1_state, target_cpus.clamp(1, MAX_VCPUS)),
            ram,
        )
    } else {
        return Err(format!("unsupported snapshot version {}", hdr.version));
    };

    let machine = SmpMachine::from_snapshot_with_devices(
        ram,
        smp_state,
        block_backends,
        |net| Ok(Box::new(VirtioNet::from_snapshot(net)?)),
        metal_factory,
    )?;
    Ok((machine, hdr))
}
