pub mod disk_pack;
pub mod lz4_chunked;
pub mod ram_cas;
pub mod v2;

#[cfg(test)]
mod tests;

use std::io::{self, Read, Write};

use crc32fast::Hasher as Crc32;
use flate2::read::{DeflateDecoder, GzDecoder};
use flate2::write::DeflateEncoder;
use flate2::Compression;
use kido_arm64_core::{
    CpuSnapshot, ExclusiveMonitor, ExitReason, GicSnapshot, GicVersion, SysRegs, TimerSnapshot,
    GIC_NUM_IRQS,
};
use kido_devices::boot::EcamLayout;
use kido_devices::memory::{GuestRam, PLATFORM_MAX_RAM_SIZE, RAM_BASE};
use kido_devices::pci::{
    PciBusSnapshot, PciSlotSnapshot, ShmBarConfig, MAX_SNAPSHOT_METAL_SHM_BYTES, SHM_PAGE_ALIGN,
};
use kido_devices::pl011::Pl011Snapshot;
use kido_devices::pl031::Pl031Snapshot;
use kido_devices::virtio::blk::{BlockBackend, VirtioBlkSnapshot, COW_BLOCK_SIZE};
use kido_devices::virtio::pci::VirtioPciSnapshot;
use kido_devices::virtio::queue::VirtQueueSnapshot;
use kido_devices::virtio::{
    MetalBufferSnap, MetalClientObjSnap, MetalFunctionSnap, MetalLibrarySnap,
    MetalPipelineSnap, MetalQueueSnap, MetalSurfaceSnap, MetalSwapSlotSnap, MetalTextureSnap,
    VirtioDevice, VirtioDeviceSnapshot, VirtioMetalLiveSnapshot, VirtioMetalSnapshot,
    VirtioNetSnapshot, VirtioRngSnapshot,
};
use kido_devices::{Machine, MachineStateSnapshot};
use kido_virtio_net::VirtioNet;

pub use v2::{
    restore_smp_snapshot, restore_smp_snapshot_with_metal,
    restore_smp_snapshot_with_metal_reusing_ram, save_smp_snapshot, save_smp_snapshot_chunked,
    SNAPSHOT_VERSION_V2,
};

pub const SNAPSHOT_MAGIC: [u8; 4] = *b"KWSN";
pub const SNAPSHOT_VERSION: u32 = 1;
pub const HEADER_LEN: usize = 56;
pub const PAGE_SIZE: usize = 4096;
pub const SNAPSHOT_FLAG_METAL_LIVE: u32 = 1 << 0;
pub(crate) const SUPPORTED_SNAPSHOT_FLAGS: u32 = SNAPSHOT_FLAG_METAL_LIVE;
const SNAPSHOT_CHUNK_BYTES: usize = 2 * 1024 * 1024;
pub(crate) const ZSTD_COMPRESSION_LEVEL: i32 = 3;

/// Fixed-slab chunked byte buffer for `.kwsn` snapshot serialization.
///
/// Allocates fixed 2 MiB slabs via `try_reserve_exact` instead of a single
/// exponentially doubling `Vec<u8>`, eliminating 96 -> 192 MiB realloc spikes
/// inside 1 GiB Wasm linear memory (Safari WebKit SMP cap).
#[derive(Debug, Default)]
pub struct ChunkedSnapshotBuf {
    chunks: Vec<Vec<u8>>,
    total_len: usize,
}

impl ChunkedSnapshotBuf {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn new_with_header_placeholder() -> Result<Self, String> {
        let mut first = Vec::new();
        first
            .try_reserve_exact(SNAPSHOT_CHUNK_BYTES)
            .map_err(|_| "out of memory allocating snapshot header chunk".to_string())?;
        first.resize(HEADER_LEN, 0);
        Ok(Self {
            chunks: vec![first],
            total_len: HEADER_LEN,
        })
    }

    pub(crate) fn write_header(&mut self, header: &[u8; HEADER_LEN]) {
        if let Some(first) = self.chunks.first_mut() {
            if first.len() >= HEADER_LEN {
                first[..HEADER_LEN].copy_from_slice(header);
            }
        }
    }

    pub(crate) fn write_zeros(&mut self, mut count: usize) -> Result<(), String> {
        const ZERO_SLAB: [u8; 4096] = [0u8; 4096];
        while count > 0 {
            let take = count.min(ZERO_SLAB.len());
            self.write_all(&ZERO_SLAB[..take])
                .map_err(|e| format!("snapshot zero placeholder write error: {e}"))?;
            count -= take;
        }
        Ok(())
    }

    pub(crate) fn patch_bytes(&mut self, mut offset: usize, mut data: &[u8]) -> Result<(), String> {
        if offset.checked_add(data.len()).is_none_or(|e| e > self.total_len) {
            return Err("snapshot patch_bytes out of bounds".to_string());
        }
        for chunk in &mut self.chunks {
            if data.is_empty() {
                break;
            }
            if offset >= chunk.len() {
                offset -= chunk.len();
                continue;
            }
            let take = (chunk.len() - offset).min(data.len());
            chunk[offset..offset + take].copy_from_slice(&data[..take]);
            data = &data[take..];
            offset = 0;
        }
        Ok(())
    }

    pub(crate) fn payload_len(&self) -> usize {
        self.total_len.saturating_sub(HEADER_LEN)
    }

    pub(crate) fn payload_crc32(&self) -> u32 {
        let mut hasher = Crc32::new();
        for (i, chunk) in self.chunks.iter().enumerate() {
            let slice = if i == 0 {
                if chunk.len() > HEADER_LEN {
                    &chunk[HEADER_LEN..]
                } else {
                    &[]
                }
            } else {
                chunk.as_slice()
            };
            if !slice.is_empty() {
                hasher.update(slice);
            }
        }
        hasher.finalize()
    }

    pub fn total_len(&self) -> usize {
        self.total_len
    }

    pub fn is_empty(&self) -> bool {
        self.total_len == 0
    }

    pub fn chunks(&self) -> &[Vec<u8>] {
        &self.chunks
    }

    pub fn clear(&mut self) {
        self.chunks.clear();
        self.chunks.shrink_to_fit();
        self.total_len = 0;
    }

    pub fn into_vec(self) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        out.try_reserve_exact(self.total_len)
            .map_err(|_| format!("out of memory flattening {} byte snapshot", self.total_len))?;
        for chunk in self.chunks {
            out.extend_from_slice(&chunk);
        }
        Ok(out)
    }
}

impl Write for ChunkedSnapshotBuf {
    fn write(&mut self, mut buf: &[u8]) -> io::Result<usize> {
        let written = buf.len();
        while !buf.is_empty() {
            let need_new = self
                .chunks
                .last()
                .is_none_or(|c| c.len() >= SNAPSHOT_CHUNK_BYTES);
            if need_new {
                let mut chunk = Vec::new();
                chunk.try_reserve_exact(SNAPSHOT_CHUNK_BYTES).map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::OutOfMemory,
                        "out of memory allocating 2 MiB snapshot slab",
                    )
                })?;
                self.chunks.push(chunk);
            }
            let cur = self.chunks.last_mut().expect("chunk just pushed");
            let avail = SNAPSHOT_CHUNK_BYTES - cur.len();
            let take = buf.len().min(avail);
            cur.extend_from_slice(&buf[..take]);
            buf = &buf[take..];
        }
        self.total_len += written;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

const MAX_UNCOMPRESSED_OVERHEAD: u64 = 128 * 1024 * 1024 + 16 * 1024 * 1024;
const MAX_PCI_SLOTS: usize = 31;
const MAX_VIRTIO_QUEUES: usize = 16;
const MAX_TOTAL_DIRTY_BLOCKS: usize = 32_768; // 128 MiB global cap across all slots
const MAX_PL011_RX: usize = 512;
const MAX_PL011_TX: usize = 65_536;
const MAX_METAL_CLIENTS: usize = 256;
const MAX_METAL_OBJS: usize = 65_536;
const MAX_METAL_SURFACES: usize = 256;
const MAX_METAL_SWAP_SLOTS: usize = 16;
const MAX_METAL_HOST_STATE: usize = 96 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SnapshotCompression {
    Raw = 0,
    Lz4 = 1,
    Deflate = 2,
    Zstd = 3,
    Lz4Chunked = 4,
}

impl SnapshotCompression {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Raw),
            1 => Ok(Self::Lz4),
            2 => Ok(Self::Deflate),
            3 => Ok(Self::Zstd),
            4 => Ok(Self::Lz4Chunked),
            _ => Err(format!("unsupported snapshot compression id {v}")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Lz4 => "lz4",
            Self::Deflate => "deflate",
            Self::Zstd => "zstd",
            Self::Lz4Chunked => "lz4-chunked",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotHeader {
    pub version: u32,
    pub flags: u32,
    pub compression: SnapshotCompression,
    pub ram_base: u64,
    pub ram_size: u64,
    pub uncompressed_len: u64,
    pub compressed_len: u64,
    pub compressed_crc32: u32,
    pub uncompressed_crc32: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotStats {
    pub ram_bytes: usize,
    pub total_pages: usize,
    pub present_pages: usize,
    pub dirty_disk_blocks: usize,
    pub uncompressed_bytes: u64,
    pub compressed_bytes: u64,
    pub total_bytes: usize,
    pub compression: SnapshotCompression,
}

/// Decompress a gzip stream with an explicit output size cap to guard against zip bombs.
pub fn decompress_gzip_bounded(data: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    let mut decoder = GzDecoder::new(data);
    let mut out = Vec::new();
    let mut limited = (&mut decoder).take((max_out as u64).saturating_add(1));
    limited
        .read_to_end(&mut out)
        .map_err(|e| format!("gzip decompress failed: {e}"))?;
    if out.len() > max_out {
        return Err(format!("gzip payload exceeds maximum size of {max_out} bytes"));
    }
    Ok(out)
}

#[inline]
fn is_zero_page(page: &[u8]) -> bool {
    kido_lz4_simd::is_zero_slice(page)
}

pub(crate) struct CrcCountingWriter<W: Write> {
    inner: W,
    crc: Crc32,
    written: u64,
}

impl<W: Write> CrcCountingWriter<W> {
    pub(crate) fn new(inner: W) -> Self {
        Self {
            inner,
            crc: Crc32::new(),
            written: 0,
        }
    }

    pub(crate) fn write_u8(&mut self, v: u8) -> Result<(), String> {
        self.write_bytes(&[v])
    }

    pub(crate) fn write_bool(&mut self, v: bool) -> Result<(), String> {
        self.write_u8(u8::from(v))
    }

    pub(crate) fn write_u16(&mut self, v: u16) -> Result<(), String> {
        self.write_bytes(&v.to_le_bytes())
    }

    pub(crate) fn write_u32(&mut self, v: u32) -> Result<(), String> {
        self.write_bytes(&v.to_le_bytes())
    }

    pub(crate) fn write_u64(&mut self, v: u64) -> Result<(), String> {
        self.write_bytes(&v.to_le_bytes())
    }

    pub(crate) fn write_i64(&mut self, v: i64) -> Result<(), String> {
        self.write_bytes(&v.to_le_bytes())
    }

    pub(crate) fn write_u128(&mut self, v: u128) -> Result<(), String> {
        self.write_bytes(&v.to_le_bytes())
    }

    pub(crate) fn write_bytes(&mut self, buf: &[u8]) -> Result<(), String> {
        self.inner
            .write_all(buf)
            .map_err(|e| format!("snapshot write error: {e}"))?;
        self.crc.update(buf);
        self.written = self
            .written
            .checked_add(buf.len() as u64)
            .ok_or_else(|| "snapshot payload length overflow".to_string())?;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<(W, u64, u32), String> {
        self.inner
            .flush()
            .map_err(|e| format!("snapshot flush error: {e}"))?;
        Ok((self.inner, self.written, self.crc.finalize()))
    }
}

pub(crate) struct BoundedCrcReader<R: Read> {
    inner: R,
    crc: Crc32,
    read_bytes: u64,
    limit: u64,
}

impl<R: Read> BoundedCrcReader<R> {
    pub(crate) fn new(inner: R, limit: u64) -> Self {
        Self {
            inner,
            crc: Crc32::new(),
            read_bytes: 0,
            limit,
        }
    }

    #[inline]
    pub(crate) fn remaining(&self) -> u64 {
        self.limit.saturating_sub(self.read_bytes)
    }

    pub(crate) fn read_exact_checked(&mut self, mut buf: &mut [u8]) -> Result<(), String> {
        let next_total = self
            .read_bytes
            .checked_add(buf.len() as u64)
            .ok_or_else(|| "snapshot read offset overflow".to_string())?;
        if next_total > self.limit {
            return Err("snapshot payload truncated or exceeds declared uncompressed size".to_string());
        }
        while !buf.is_empty() {
            match self.inner.read(buf) {
                Ok(0) => {
                    return Err("unexpected EOF in snapshot payload".to_string());
                }
                Ok(n) => {
                    self.crc.update(&buf[..n]);
                    self.read_bytes += n as u64;
                    buf = &mut buf[n..];
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("snapshot decompress error: {e}")),
            }
        }
        Ok(())
    }

    pub(crate) fn read_u8(&mut self) -> Result<u8, String> {
        let mut b = [0u8; 1];
        self.read_exact_checked(&mut b)?;
        Ok(b[0])
    }

    pub(crate) fn read_bool(&mut self) -> Result<bool, String> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(format!("invalid boolean byte {other} in snapshot")),
        }
    }

    pub(crate) fn read_u16(&mut self) -> Result<u16, String> {
        let mut b = [0u8; 2];
        self.read_exact_checked(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    pub(crate) fn read_u32(&mut self) -> Result<u32, String> {
        let mut b = [0u8; 4];
        self.read_exact_checked(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    pub(crate) fn read_u64(&mut self) -> Result<u64, String> {
        let mut b = [0u8; 8];
        self.read_exact_checked(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    pub(crate) fn read_i64(&mut self) -> Result<i64, String> {
        let mut b = [0u8; 8];
        self.read_exact_checked(&mut b)?;
        Ok(i64::from_le_bytes(b))
    }

    pub(crate) fn read_u128(&mut self) -> Result<u128, String> {
        let mut b = [0u8; 16];
        self.read_exact_checked(&mut b)?;
        Ok(u128::from_le_bytes(b))
    }

    pub(crate) fn read_vec(&mut self, max_len: usize) -> Result<Vec<u8>, String> {
        let len = self.read_u32()? as usize;
        if len > max_len {
            return Err(format!(
                "snapshot vector length {len} exceeds maximum {max_len}"
            ));
        }
        let mut v = vec![0u8; len];
        self.read_exact_checked(&mut v)?;
        Ok(v)
    }

    pub(crate) fn finish_and_verify(mut self, expected_crc: u32) -> Result<R, String> {
        if self.read_bytes != self.limit {
            return Err(format!(
                "snapshot uncompressed size mismatch: read {} bytes, header declared {}",
                self.read_bytes, self.limit
            ));
        }
        // Ensure the compressed stream contains no trailing unconsumed bytes.
        let mut extra = [0u8; 1];
        loop {
            match self.inner.read(&mut extra) {
                Ok(0) => break,
                Ok(_) => {
                    return Err("snapshot compressed stream has trailing data".to_string());
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("snapshot trailing check error: {e}")),
            }
        }
        let actual_crc = self.crc.finalize();
        if actual_crc != expected_crc {
            return Err(format!(
                "snapshot uncompressed CRC32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
            ));
        }
        Ok(self.inner)
    }
}

fn write_exit_reason<W: Write>(
    w: &mut CrcCountingWriter<W>,
    reason: &Option<ExitReason>,
) -> Result<(), String> {
    match reason {
        None => w.write_u8(0),
        Some(ExitReason::StepLimit) => w.write_u8(1),
        Some(ExitReason::SystemOff) => w.write_u8(2),
        Some(ExitReason::SystemReset) => w.write_u8(3),
        Some(ExitReason::CpuOff) => w.write_u8(4),
        Some(ExitReason::WfiIdle) => w.write_u8(5),
        Some(ExitReason::UndefinedInstruction { pc, insn }) => {
            w.write_u8(6)?;
            w.write_u64(*pc)?;
            w.write_u32(*insn)
        }
        Some(ExitReason::FaultLoop { pc, esr, far }) => {
            w.write_u8(7)?;
            w.write_u64(*pc)?;
            w.write_u64(*esr)?;
            w.write_u64(*far)
        }
    }
}

fn read_exit_reason<R: Read>(r: &mut BoundedCrcReader<R>) -> Result<Option<ExitReason>, String> {
    match r.read_u8()? {
        0 => Ok(None),
        1 => Ok(Some(ExitReason::StepLimit)),
        2 => Ok(Some(ExitReason::SystemOff)),
        3 => Ok(Some(ExitReason::SystemReset)),
        4 => Ok(Some(ExitReason::CpuOff)),
        5 => Ok(Some(ExitReason::WfiIdle)),
        6 => Ok(Some(ExitReason::UndefinedInstruction {
            pc: r.read_u64()?,
            insn: r.read_u32()?,
        })),
        7 => Ok(Some(ExitReason::FaultLoop {
            pc: r.read_u64()?,
            esr: r.read_u64()?,
            far: r.read_u64()?,
        })),
        tag => Err(format!("invalid halt_reason tag {tag} in snapshot")),
    }
}

pub(crate) fn scan_ram_bitmap(ram: &[u8]) -> Result<(usize, usize, Vec<u8>), String> {
    if !ram.len().is_multiple_of(PAGE_SIZE) {
        return Err("guest RAM size is not 4 KiB aligned".to_string());
    }
    let total_pages = ram.len() / PAGE_SIZE;
    let bitmap_len = total_pages.div_ceil(8);
    let mut bitmap = vec![0u8; bitmap_len];
    let mut present_pages = 0usize;
    let (pages, _) = ram.as_chunks::<PAGE_SIZE>();
    for (p, page) in pages.iter().enumerate() {
        if !is_zero_page(page) {
            bitmap[p / 8] |= 1u8 << (p % 8);
            present_pages += 1;
        }
    }
    Ok((total_pages, present_pages, bitmap))
}

pub(crate) fn write_cpu_snapshot<W: Write>(
    w: &mut CrcCountingWriter<W>,
    cpu: &CpuSnapshot,
) -> Result<(), String> {
    for &reg in &cpu.x {
        w.write_u64(reg)?;
    }
    w.write_u64(cpu.sp_el0)?;
    w.write_u64(cpu.sp_el1)?;
    w.write_u64(cpu.pc)?;
    w.write_u64(cpu.pstate)?;
    for &vec in &cpu.v {
        w.write_u128(vec)?;
    }
    w.write_u32(cpu.fpcr)?;
    w.write_u32(cpu.fpsr)?;

    let s = &cpu.sys;
    for &v in &[
        s.sctlr_el1,
        s.actlr_el1,
        s.cpacr_el1,
        s.ttbr0_el1,
        s.ttbr1_el1,
        s.tcr_el1,
        s.mair_el1,
        s.amair_el1,
        s.vbar_el1,
        s.esr_el1,
        s.far_el1,
        s.elr_el1,
        s.spsr_el1,
        s.par_el1,
        s.afsr0_el1,
        s.afsr1_el1,
        s.contextidr_el1,
        s.tpidr_el0,
        s.tpidrro_el0,
        s.tpidr_el1,
        s.csselr_el1,
        s.cntkctl_el1,
        s.mpidr_el1,
        s.midr_el1,
        s.mdscr_el1,
        s.osdlr_el1,
        s.oslsr_el1,
        s.dbgprcr_el1,
        s.dbgclaim,
        s.pmcr_el0,
        s.pmcnten,
        s.pmovs,
        s.pmselr_el0,
        s.pmuserenr_el0,
        s.pminten,
        s.pmccfiltr_el0,
        s.uao,
        s.dit,
        s.ssbs,
        s.tco,
    ] {
        w.write_u64(v)?;
    }
    for arr in [&s.dbgbvr, &s.dbgbcr, &s.dbgwvr, &s.dbgwcr] {
        for &v in arr {
            w.write_u64(v)?;
        }
    }

    w.write_u64(cpu.timer.wfi_offset)?;
    w.write_u64(cpu.timer.virt_cval)?;
    w.write_u64(cpu.timer.virt_ctl)?;
    w.write_u64(cpu.timer.phys_cval)?;
    w.write_u64(cpu.timer.phys_ctl)?;

    w.write_bool(cpu.excl.valid)?;
    w.write_u64(cpu.excl.pa_granule)?;
    w.write_u64(cpu.insn_count)?;
    write_exit_reason(w, &cpu.halt_reason)?;
    w.write_bool(cpu.wfi_waiting)?;
    w.write_bool(cpu.stop_on_undef)?;
    Ok(())
}

pub(crate) fn state_snapshot_flags(pci: &PciBusSnapshot) -> u32 {
    let mut flags = 0u32;
    let has_metal_live = pci.slots.iter().any(|slot| {
        matches!(
            slot.virtio.device,
            VirtioDeviceSnapshot::Metal(ref m) if m.live.is_some()
        )
    });
    if has_metal_live {
        flags |= SNAPSHOT_FLAG_METAL_LIVE;
    }
    flags
}

fn write_metal_live<W: Write>(
    w: &mut CrcCountingWriter<W>,
    live: &VirtioMetalLiveSnapshot,
) -> Result<(), String> {
    w.write_u64(live.next_handle)?;
    w.write_u64(live.next_client_gen)?;

    w.write_u32(
        u32::try_from(live.clients.len()).map_err(|_| "metal clients count overflow".to_string())?,
    )?;
    for &(cid, gen) in &live.clients {
        w.write_u32(cid)?;
        w.write_u64(gen)?;
    }

    w.write_u32(
        u32::try_from(live.buffers.len()).map_err(|_| "metal buffers count overflow".to_string())?,
    )?;
    for b in &live.buffers {
        w.write_u64(b.handle)?;
        w.write_u32(b.client_id)?;
        w.write_u64(b.shm_offset)?;
        w.write_u64(b.aligned_len)?;
    }

    w.write_u32(
        u32::try_from(live.libraries.len())
            .map_err(|_| "metal libraries count overflow".to_string())?,
    )?;
    for l in &live.libraries {
        w.write_u64(l.handle)?;
        w.write_u32(l.client_id)?;
        w.write_u64(l.byte_len)?;
    }

    w.write_u32(
        u32::try_from(live.functions.len())
            .map_err(|_| "metal functions count overflow".to_string())?,
    )?;
    for f in &live.functions {
        w.write_u64(f.handle)?;
        w.write_u32(f.client_id)?;
        w.write_u32(f.function_type)?;
    }

    w.write_u32(
        u32::try_from(live.pipelines.len())
            .map_err(|_| "metal pipelines count overflow".to_string())?,
    )?;
    for p in &live.pipelines {
        w.write_u64(p.handle)?;
        w.write_u32(p.client_id)?;
        w.write_u32(p.max_total_threads)?;
    }

    w.write_u32(
        u32::try_from(live.queues.len()).map_err(|_| "metal queues count overflow".to_string())?,
    )?;
    for q in &live.queues {
        w.write_u64(q.handle)?;
        w.write_u32(q.client_id)?;
        w.write_u64(q.submitted_seq)?;
        w.write_u64(q.completed_seq)?;
        w.write_u64(q.gpu_start_ns)?;
        w.write_u64(q.gpu_end_ns)?;
    }

    w.write_u32(
        u32::try_from(live.textures.len())
            .map_err(|_| "metal textures count overflow".to_string())?,
    )?;
    for t in &live.textures {
        w.write_u64(t.handle)?;
        w.write_u32(t.client_id)?;
        w.write_u32(t.storage_mode)?;
        w.write_bool(t.is_swapchain)?;
    }

    for objs in [&live.samplers, &live.depth_stencils, &live.render_pipelines] {
        w.write_u32(
            u32::try_from(objs.len()).map_err(|_| "metal object count overflow".to_string())?,
        )?;
        for o in objs {
            w.write_u64(o.handle)?;
            w.write_u32(o.client_id)?;
        }
    }

    w.write_u32(
        u32::try_from(live.surfaces.len())
            .map_err(|_| "metal surfaces count overflow".to_string())?,
    )?;
    for s in &live.surfaces {
        w.write_u64(s.handle)?;
        w.write_u32(s.client_id)?;
        w.write_u32(s.width)?;
        w.write_u32(s.height)?;
        w.write_u32(s.pixel_format)?;
        w.write_u32(s.drawable_count)?;
        w.write_bool(s.framebuffer_only)?;
        w.write_bool(s.display_sync)?;
        w.write_u64(s.next_drawable_id)?;
        w.write_u32(s.cursor)?;
        w.write_u32(
            u32::try_from(s.slots.len()).map_err(|_| "metal swap slots overflow".to_string())?,
        )?;
        for sl in &s.slots {
            w.write_u64(sl.tex_handle)?;
            w.write_u64(sl.drawable_id)?;
            w.write_bool(sl.acquired)?;
        }
    }

    w.write_u32(
        u32::try_from(live.shm_pages.len())
            .map_err(|_| "metal shm_pages count overflow".to_string())?,
    )?;
    for &(page_idx, ref page) in &live.shm_pages {
        w.write_u32(page_idx)?;
        w.write_bytes(page)?;
    }

    if live.host_state.len() > MAX_METAL_HOST_STATE {
        return Err(format!(
            "metal host_state {} exceeds limit {MAX_METAL_HOST_STATE}",
            live.host_state.len()
        ));
    }
    w.write_u32(live.host_state.len() as u32)?;
    w.write_bytes(&live.host_state)?;
    Ok(())
}

fn read_metal_client_objs<R: Read>(
    r: &mut BoundedCrcReader<R>,
    label: &str,
) -> Result<Vec<MetalClientObjSnap>, String> {
    let n = r.read_u32()? as usize;
    if n > MAX_METAL_OBJS {
        return Err(format!("snapshot metal {label} count {n} exceeds {MAX_METAL_OBJS}"));
    }
    let mut out = Vec::with_capacity(n.min(1024));
    for _ in 0..n {
        out.push(MetalClientObjSnap {
            handle: r.read_u64()?,
            client_id: r.read_u32()?,
        });
    }
    Ok(out)
}

fn read_metal_live<R: Read>(
    r: &mut BoundedCrcReader<R>,
    shm_size: u64,
) -> Result<VirtioMetalLiveSnapshot, String> {
    let next_handle = r.read_u64()?;
    let next_client_gen = r.read_u64()?;

    let client_n = r.read_u32()? as usize;
    if client_n > MAX_METAL_CLIENTS {
        return Err(format!("snapshot metal clients count {client_n} exceeds {MAX_METAL_CLIENTS}"));
    }
    let mut clients = Vec::with_capacity(client_n);
    for _ in 0..client_n {
        clients.push((r.read_u32()?, r.read_u64()?));
    }

    let buf_n = r.read_u32()? as usize;
    if buf_n > MAX_METAL_OBJS {
        return Err(format!("snapshot metal buffers count {buf_n} exceeds {MAX_METAL_OBJS}"));
    }
    let mut buffers = Vec::with_capacity(buf_n.min(1024));
    for _ in 0..buf_n {
        buffers.push(MetalBufferSnap {
            handle: r.read_u64()?,
            client_id: r.read_u32()?,
            shm_offset: r.read_u64()?,
            aligned_len: r.read_u64()?,
        });
    }

    let lib_n = r.read_u32()? as usize;
    if lib_n > MAX_METAL_OBJS {
        return Err(format!("snapshot metal libraries count {lib_n} exceeds {MAX_METAL_OBJS}"));
    }
    let mut libraries = Vec::with_capacity(lib_n.min(1024));
    for _ in 0..lib_n {
        libraries.push(MetalLibrarySnap {
            handle: r.read_u64()?,
            client_id: r.read_u32()?,
            byte_len: r.read_u64()?,
        });
    }

    let fn_n = r.read_u32()? as usize;
    if fn_n > MAX_METAL_OBJS {
        return Err(format!("snapshot metal functions count {fn_n} exceeds {MAX_METAL_OBJS}"));
    }
    let mut functions = Vec::with_capacity(fn_n.min(1024));
    for _ in 0..fn_n {
        functions.push(MetalFunctionSnap {
            handle: r.read_u64()?,
            client_id: r.read_u32()?,
            function_type: r.read_u32()?,
        });
    }

    let pso_n = r.read_u32()? as usize;
    if pso_n > MAX_METAL_OBJS {
        return Err(format!("snapshot metal pipelines count {pso_n} exceeds {MAX_METAL_OBJS}"));
    }
    let mut pipelines = Vec::with_capacity(pso_n.min(1024));
    for _ in 0..pso_n {
        pipelines.push(MetalPipelineSnap {
            handle: r.read_u64()?,
            client_id: r.read_u32()?,
            max_total_threads: r.read_u32()?,
        });
    }

    let q_n = r.read_u32()? as usize;
    if q_n > MAX_METAL_OBJS {
        return Err(format!("snapshot metal queues count {q_n} exceeds {MAX_METAL_OBJS}"));
    }
    let mut queues = Vec::with_capacity(q_n.min(1024));
    for _ in 0..q_n {
        queues.push(MetalQueueSnap {
            handle: r.read_u64()?,
            client_id: r.read_u32()?,
            submitted_seq: r.read_u64()?,
            completed_seq: r.read_u64()?,
            gpu_start_ns: r.read_u64()?,
            gpu_end_ns: r.read_u64()?,
        });
    }

    let tex_n = r.read_u32()? as usize;
    if tex_n > MAX_METAL_OBJS {
        return Err(format!("snapshot metal textures count {tex_n} exceeds {MAX_METAL_OBJS}"));
    }
    let mut textures = Vec::with_capacity(tex_n.min(1024));
    for _ in 0..tex_n {
        textures.push(MetalTextureSnap {
            handle: r.read_u64()?,
            client_id: r.read_u32()?,
            storage_mode: r.read_u32()?,
            is_swapchain: r.read_bool()?,
        });
    }

    let samplers = read_metal_client_objs(r, "samplers")?;
    let depth_stencils = read_metal_client_objs(r, "depth_stencils")?;
    let render_pipelines = read_metal_client_objs(r, "render_pipelines")?;

    let surf_n = r.read_u32()? as usize;
    if surf_n > MAX_METAL_SURFACES {
        return Err(format!("snapshot metal surfaces count {surf_n} exceeds {MAX_METAL_SURFACES}"));
    }
    let mut surfaces = Vec::with_capacity(surf_n);
    for _ in 0..surf_n {
        let handle = r.read_u64()?;
        let client_id = r.read_u32()?;
        let width = r.read_u32()?;
        let height = r.read_u32()?;
        let pixel_format = r.read_u32()?;
        let drawable_count = r.read_u32()?;
        let framebuffer_only = r.read_bool()?;
        let display_sync = r.read_bool()?;
        let next_drawable_id = r.read_u64()?;
        let cursor = r.read_u32()?;
        let slot_n = r.read_u32()? as usize;
        if slot_n > MAX_METAL_SWAP_SLOTS {
            return Err(format!(
                "snapshot metal surface slots {slot_n} exceeds {MAX_METAL_SWAP_SLOTS}"
            ));
        }
        let mut slots = Vec::with_capacity(slot_n);
        for _ in 0..slot_n {
            slots.push(MetalSwapSlotSnap {
                tex_handle: r.read_u64()?,
                drawable_id: r.read_u64()?,
                acquired: r.read_bool()?,
            });
        }
        surfaces.push(MetalSurfaceSnap {
            handle,
            client_id,
            width,
            height,
            pixel_format,
            drawable_count,
            framebuffer_only,
            display_sync,
            next_drawable_id,
            cursor,
            slots,
        });
    }

    let max_shm_pages = shm_size / PAGE_SIZE as u64;
    let shm_page_n = r.read_u32()? as usize;
    if (shm_page_n as u64) > max_shm_pages {
        return Err(format!(
            "snapshot metal shm_pages {shm_page_n} exceeds aperture pages ({max_shm_pages})"
        ));
    }
    let needed_shm = (shm_page_n as u64)
        .checked_mul(4 + PAGE_SIZE as u64)
        .ok_or_else(|| "snapshot metal shm_pages byte count overflow".to_string())?;
    if needed_shm > r.remaining() {
        return Err("snapshot metal shm_pages exceed remaining payload bytes".to_string());
    }
    let mut shm_pages = Vec::with_capacity(shm_page_n.min(1024));
    let mut prev_page_idx: Option<u32> = None;
    for _ in 0..shm_page_n {
        let page_idx = r.read_u32()?;
        if (page_idx as u64) >= max_shm_pages {
            return Err(format!(
                "snapshot metal shm page {page_idx} out of bounds ({max_shm_pages})"
            ));
        }
        if let Some(prev) = prev_page_idx {
            if page_idx <= prev {
                return Err(format!(
                    "snapshot metal shm page {page_idx} duplicate or out of order after {prev}"
                ));
            }
        }
        prev_page_idx = Some(page_idx);
        let mut page = [0u8; PAGE_SIZE];
        r.read_exact_checked(&mut page)?;
        shm_pages.push((page_idx, page));
    }

    let host_state = r.read_vec(MAX_METAL_HOST_STATE)?;

    Ok(VirtioMetalLiveSnapshot {
        next_handle,
        next_client_gen,
        clients,
        buffers,
        libraries,
        functions,
        pipelines,
        queues,
        textures,
        samplers,
        depth_stencils,
        render_pipelines,
        surfaces,
        shm_pages,
        host_state,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn write_devices<W: Write>(
    w: &mut CrcCountingWriter<W>,
    pl011: &Pl011Snapshot,
    pl031: &Pl031Snapshot,
    pci: &PciBusSnapshot,
    flags: u32,
) -> Result<usize, String> {
    // Section 3: PL011 + PL031
    w.write_u32(pl011.rx_fifo.len() as u32)?;
    w.write_bytes(&pl011.rx_fifo)?;
    w.write_u32(pl011.tx_buf.len() as u32)?;
    w.write_bytes(&pl011.tx_buf)?;
    for &v in &[
        pl011.rsr,
        pl011.ilpr,
        pl011.ibrd,
        pl011.fbrd,
        pl011.lcr_h,
        pl011.cr,
        pl011.ifls,
        pl011.imsc,
        pl011.ris,
        pl011.dmacr,
    ] {
        w.write_u32(v)?;
    }

    w.write_i64(pl031.base_epoch_secs)?;
    w.write_i64(pl031.offset_secs)?;
    for &v in &[pl031.mr, pl031.lr, pl031.cr, pl031.imsc, pl031.ris] {
        w.write_u32(v)?;
    }

    // Section 4: PCI + VirtIO-PCI + VirtIO-Blk + Dirty CoW Blocks
    w.write_bytes(&pci.host_bridge_config)?;
    w.write_u32(pci.slots.len() as u32)?;
    let mut dirty_blocks_total = 0usize;
    for slot in &pci.slots {
        w.write_u8(slot.dev_num)?;
        w.write_bytes(&slot.config)?;
        w.write_u64(slot.active_bar0)?;

        let vp = &slot.virtio;
        let device_kind: u8 = match vp.device {
            VirtioDeviceSnapshot::Blk(_) => 1,
            VirtioDeviceSnapshot::Net(_) => 2,
            VirtioDeviceSnapshot::Metal(_) => 3,
            VirtioDeviceSnapshot::Rng(_) => 4,
            VirtioDeviceSnapshot::Input(_) => 5,
        };
        w.write_u8(device_kind)?;
        w.write_u32(vp.device_feature_select)?;
        w.write_u32(vp.driver_feature_select)?;
        w.write_u64(vp.driver_features)?;
        w.write_u8(vp.device_status)?;
        w.write_u16(vp.queue_select)?;
        w.write_u8(vp.isr_status)?;
        w.write_bool(vp.intx_disabled)?;
        w.write_bool(vp.bus_master)?;

        w.write_u32(vp.queues.len() as u32)?;
        for q in &vp.queues {
            w.write_u16(q.max_size)?;
            w.write_u16(q.size)?;
            w.write_bool(q.enabled)?;
            w.write_u64(q.desc_table)?;
            w.write_u64(q.avail_ring)?;
            w.write_u64(q.used_ring)?;
            w.write_u16(q.next_avail)?;
            w.write_u16(q.next_used)?;
        }

        match vp.device {
            VirtioDeviceSnapshot::Blk(ref blk) => {
                w.write_u64(blk.disk_bytes)?;
                w.write_bool(blk.read_only)?;
                w.write_bytes(&blk.disk_id)?;
                let dirty_count = u32::try_from(blk.dirty_blocks.len())
                    .map_err(|_| "dirty block count overflow".to_string())?;
                w.write_u32(dirty_count)?;
                for &(blk_idx, ref page) in &blk.dirty_blocks {
                    w.write_u64(blk_idx)?;
                    w.write_bytes(page)?;
                }
                dirty_blocks_total = dirty_blocks_total.saturating_add(blk.dirty_blocks.len());
            }
            VirtioDeviceSnapshot::Net(ref net) => {
                w.write_bytes(&net.mac)?;
            }
            VirtioDeviceSnapshot::Metal(ref metal) => {
                w.write_u64(metal.shm_size)?;
                w.write_u64(slot.active_bar4)?;
                if (flags & SNAPSHOT_FLAG_METAL_LIVE) != 0 {
                    w.write_bool(metal.live.is_some())?;
                    if let Some(ref live) = metal.live {
                        write_metal_live(w, live)?;
                    }
                }
            }
            VirtioDeviceSnapshot::Rng(ref rng) => {
                w.write_u64(rng.state)?;
            }
            VirtioDeviceSnapshot::Input(ref inp) => {
                w.write_u8(inp.profile)?;
                w.write_u8(inp.select)?;
                w.write_u8(inp.subsel)?;
                w.write_u32(inp.led_state)?;
            }
        }
    }

    Ok(dirty_blocks_total)
}

pub(crate) fn write_ram_pages<W: Write>(
    w: &mut CrcCountingWriter<W>,
    ram: &[u8],
    total_pages: usize,
    present_pages: usize,
    bitmap: &[u8],
) -> Result<(), String> {
    // Section 5: Sparse 4 KiB Guest RAM
    let (pages, _) = ram.as_chunks::<PAGE_SIZE>();
    w.write_u32(PAGE_SIZE as u32)?;
    w.write_u32(total_pages as u32)?;
    w.write_u32(present_pages as u32)?;
    w.write_u32(bitmap.len() as u32)?;
    w.write_bytes(bitmap)?;
    for (p, page) in pages.iter().enumerate() {
        if (bitmap[p / 8] & (1u8 << (p % 8))) != 0 {
            w.write_bytes(page)?;
        }
    }
    Ok(())
}

pub(crate) fn write_v1_state_only<W: Write>(
    w: &mut CrcCountingWriter<W>,
    state: &MachineStateSnapshot,
    flags: u32,
) -> Result<usize, String> {
    // Section 1: Machine metadata & CPU
    w.write_u64(state.ecam.base)?;
    w.write_u64(state.ecam.size)?;
    w.write_u32(state.ecam.max_bus)?;
    w.write_u64(state.elapsed_secs)?;
    w.write_u8(state.next_pci_slot)?;
    write_cpu_snapshot(w, &state.cpu)?;

    // Section 2: GIC
    let gic = &state.gic;
    w.write_u8(match gic.version {
        GicVersion::V2 => 2,
        GicVersion::V3 => 3,
    })?;
    for &v in &[
        gic.dist_ctlr,
        gic.cpu_ctlr,
        gic.pmr,
        gic.bpr,
        gic.bpr1,
        gic.icc_ctlr,
        gic.gicr_waker,
        gic.igrpmod0,
    ] {
        w.write_u32(v)?;
    }
    for arr in [&gic.igroup, &gic.enabled, &gic.pending, &gic.level, &gic.active] {
        for &v in arr {
            w.write_u32(v)?;
        }
    }
    w.write_bytes(&gic.priority)?;
    w.write_bytes(&gic.target)?;
    for &v in &gic.irouter {
        w.write_u64(v)?;
    }
    for &v in &gic.icfgr {
        w.write_u32(v)?;
    }
    let prio_len = u32::try_from(gic.active_prios.len())
        .map_err(|_| "active_prios length overflow".to_string())?;
    w.write_u32(prio_len)?;
    for &(intid, prio) in &gic.active_prios {
        w.write_u32(intid)?;
        w.write_u8(prio)?;
    }

    let dirty_blocks = write_devices(w, &state.pl011, &state.pl031, &state.pci, flags)?;
    Ok(dirty_blocks)
}

fn write_payload<W: Write>(
    w: &mut CrcCountingWriter<W>,
    state: MachineStateSnapshot,
    ram: &[u8],
    total_pages: usize,
    present_pages: usize,
    bitmap: &[u8],
    flags: u32,
) -> Result<(usize, usize, usize), String> {
    let dirty_blocks_total = write_v1_state_only(w, &state, flags)?;
    // Free cloned device state (BAR4 SHM pages, dirty CoW blocks, host checkpoint)
    // before compressing guest RAM to minimize peak Wasm linear memory usage.
    drop(state);
    write_ram_pages(w, ram, total_pages, present_pages, bitmap)?;

    Ok((total_pages, present_pages, dirty_blocks_total))
}

pub(crate) fn read_cpu_snapshot<R: Read>(r: &mut BoundedCrcReader<R>) -> Result<CpuSnapshot, String> {
    let mut x = [0u64; 31];
    for slot in &mut x {
        *slot = r.read_u64()?;
    }
    let sp_el0 = r.read_u64()?;
    let sp_el1 = r.read_u64()?;
    let pc = r.read_u64()?;
    let pstate = r.read_u64()?;
    let mut v = [0u128; 32];
    for slot in &mut v {
        *slot = r.read_u128()?;
    }
    let fpcr = r.read_u32()?;
    let fpsr = r.read_u32()?;

    let mut sys = SysRegs::new();
    sys.sctlr_el1 = r.read_u64()?;
    sys.actlr_el1 = r.read_u64()?;
    sys.cpacr_el1 = r.read_u64()?;
    sys.ttbr0_el1 = r.read_u64()?;
    sys.ttbr1_el1 = r.read_u64()?;
    sys.tcr_el1 = r.read_u64()?;
    sys.mair_el1 = r.read_u64()?;
    sys.amair_el1 = r.read_u64()?;
    sys.vbar_el1 = r.read_u64()?;
    sys.esr_el1 = r.read_u64()?;
    sys.far_el1 = r.read_u64()?;
    sys.elr_el1 = r.read_u64()?;
    sys.spsr_el1 = r.read_u64()?;
    sys.par_el1 = r.read_u64()?;
    sys.afsr0_el1 = r.read_u64()?;
    sys.afsr1_el1 = r.read_u64()?;
    sys.contextidr_el1 = r.read_u64()?;
    sys.tpidr_el0 = r.read_u64()?;
    sys.tpidrro_el0 = r.read_u64()?;
    sys.tpidr_el1 = r.read_u64()?;
    sys.csselr_el1 = r.read_u64()?;
    sys.cntkctl_el1 = r.read_u64()?;
    sys.mpidr_el1 = r.read_u64()?;
    sys.midr_el1 = r.read_u64()?;
    sys.mdscr_el1 = r.read_u64()?;
    sys.osdlr_el1 = r.read_u64()?;
    sys.oslsr_el1 = r.read_u64()?;
    sys.dbgprcr_el1 = r.read_u64()?;
    sys.dbgclaim = r.read_u64()?;
    sys.pmcr_el0 = r.read_u64()?;
    sys.pmcnten = r.read_u64()?;
    sys.pmovs = r.read_u64()?;
    sys.pmselr_el0 = r.read_u64()?;
    sys.pmuserenr_el0 = r.read_u64()?;
    sys.pminten = r.read_u64()?;
    sys.pmccfiltr_el0 = r.read_u64()?;
    sys.uao = r.read_u64()?;
    sys.dit = r.read_u64()?;
    sys.ssbs = r.read_u64()?;
    sys.tco = r.read_u64()?;
    for slot in &mut sys.dbgbvr {
        *slot = r.read_u64()?;
    }
    for slot in &mut sys.dbgbcr {
        *slot = r.read_u64()?;
    }
    for slot in &mut sys.dbgwvr {
        *slot = r.read_u64()?;
    }
    for slot in &mut sys.dbgwcr {
        *slot = r.read_u64()?;
    }

    let timer = TimerSnapshot {
        wfi_offset: r.read_u64()?,
        virt_cval: r.read_u64()?,
        virt_ctl: r.read_u64()?,
        phys_cval: r.read_u64()?,
        phys_ctl: r.read_u64()?,
    };
    let excl = ExclusiveMonitor {
        valid: r.read_bool()?,
        pa_granule: r.read_u64()?,
    };
    let insn_count = r.read_u64()?;
    let halt_reason = read_exit_reason(r)?;
    let wfi_waiting = r.read_bool()?;
    let stop_on_undef = r.read_bool()?;

    Ok(CpuSnapshot {
        x,
        sp_el0,
        sp_el1,
        pc,
        pstate,
        v,
        fpcr,
        fpsr,
        sys,
        timer,
        excl,
        insn_count,
        halt_reason,
        wfi_waiting,
        stop_on_undef,
    })
}

pub(crate) fn read_devices_only<R: Read>(
    r: &mut BoundedCrcReader<R>,
    flags: u32,
) -> Result<(Pl011Snapshot, Pl031Snapshot, PciBusSnapshot), String> {
    // Section 3: PL011 + PL031
    let rx_fifo = r.read_vec(MAX_PL011_RX)?;
    let tx_buf = r.read_vec(MAX_PL011_TX)?;
    let pl011 = Pl011Snapshot {
        rx_fifo,
        tx_buf,
        rsr: r.read_u32()?,
        ilpr: r.read_u32()?,
        ibrd: r.read_u32()?,
        fbrd: r.read_u32()?,
        lcr_h: r.read_u32()?,
        cr: r.read_u32()?,
        ifls: r.read_u32()?,
        imsc: r.read_u32()?,
        ris: r.read_u32()?,
        dmacr: r.read_u32()?,
    };
    let pl031 = Pl031Snapshot {
        base_epoch_secs: r.read_i64()?,
        offset_secs: r.read_i64()?,
        mr: r.read_u32()?,
        lr: r.read_u32()?,
        cr: r.read_u32()?,
        imsc: r.read_u32()?,
        ris: r.read_u32()?,
    };

    // Section 4: PCI + VirtIO
    let mut host_bridge_config = [0u8; 256];
    r.read_exact_checked(&mut host_bridge_config)?;
    let slot_count = r.read_u32()? as usize;
    if slot_count > MAX_PCI_SLOTS {
        return Err(format!(
            "snapshot PCI slot count {slot_count} exceeds {MAX_PCI_SLOTS}"
        ));
    }
    let mut slots = Vec::with_capacity(slot_count);
    let mut total_dirty_blocks = 0usize;
    let mut net_slot_count = 0usize;
    let mut metal_slot_count = 0usize;
    for _ in 0..slot_count {
        let dev_num = r.read_u8()?;
        let mut config = [0u8; 256];
        r.read_exact_checked(&mut config)?;
        let active_bar0 = r.read_u64()?;
        let mut active_bar4 = 0u64;
        let device_kind = r.read_u8()?;
        if !matches!(device_kind, 1..=5) {
            return Err(format!("unsupported VirtIO device kind {device_kind}"));
        }
        let device_feature_select = r.read_u32()?;
        let driver_feature_select = r.read_u32()?;
        let driver_features = r.read_u64()?;
        let device_status = r.read_u8()?;
        let queue_select = r.read_u16()?;
        let isr_status = r.read_u8()?;
        let intx_disabled = r.read_bool()?;
        let bus_master = r.read_bool()?;

        let q_count = r.read_u32()? as usize;
        if q_count > MAX_VIRTIO_QUEUES {
            return Err(format!(
                "snapshot virtqueue count {q_count} exceeds {MAX_VIRTIO_QUEUES}"
            ));
        }
        let mut queues = Vec::with_capacity(q_count);
        for _ in 0..q_count {
            queues.push(VirtQueueSnapshot {
                max_size: r.read_u16()?,
                size: r.read_u16()?,
                enabled: r.read_bool()?,
                desc_table: r.read_u64()?,
                avail_ring: r.read_u64()?,
                used_ring: r.read_u64()?,
                next_avail: r.read_u16()?,
                next_used: r.read_u16()?,
            });
        }

        let (active_bar1, msix_config_vector, queue_msix_vectors, msix) =
            (0u64, 0xffffu16, vec![0xffffu16; q_count], None);

        let device = match device_kind {
            1 => {
                let disk_bytes = r.read_u64()?;
                let read_only = r.read_bool()?;
                let mut disk_id = [0u8; 20];
                r.read_exact_checked(&mut disk_id)?;
                let dirty_count = r.read_u32()? as usize;
                let max_blk_idx = disk_bytes.div_ceil(COW_BLOCK_SIZE as u64);
                total_dirty_blocks = total_dirty_blocks
                    .checked_add(dirty_count)
                    .ok_or_else(|| "snapshot total dirty block count overflow".to_string())?;
                if total_dirty_blocks > MAX_TOTAL_DIRTY_BLOCKS {
                    return Err(format!(
                        "snapshot dirty block count {total_dirty_blocks} exceeds global limit {MAX_TOTAL_DIRTY_BLOCKS}"
                    ));
                }
                if (dirty_count as u64) > max_blk_idx {
                    return Err(format!(
                        "snapshot dirty block count {dirty_count} exceeds disk blocks ({max_blk_idx})"
                    ));
                }
                let needed_bytes = (dirty_count as u64)
                    .checked_mul(8 + COW_BLOCK_SIZE as u64)
                    .ok_or_else(|| "snapshot dirty block byte count overflow".to_string())?;
                if needed_bytes > r.remaining() {
                    return Err("snapshot dirty blocks exceed remaining payload bytes".to_string());
                }
                let mut dirty_blocks = Vec::with_capacity(dirty_count.min(1024));
                let mut prev_blk_idx: Option<u64> = None;
                for _ in 0..dirty_count {
                    let blk_idx = r.read_u64()?;
                    if blk_idx >= max_blk_idx {
                        return Err(format!(
                            "snapshot dirty block index {blk_idx} out of disk bounds ({max_blk_idx})"
                        ));
                    }
                    if let Some(prev) = prev_blk_idx {
                        if blk_idx <= prev {
                            return Err(format!(
                                "snapshot dirty block index {blk_idx} is duplicate or out of order after {prev}"
                            ));
                        }
                    }
                    prev_blk_idx = Some(blk_idx);
                    let mut page = [0u8; COW_BLOCK_SIZE];
                    r.read_exact_checked(&mut page)?;
                    dirty_blocks.push((blk_idx, page));
                }
                VirtioDeviceSnapshot::Blk(VirtioBlkSnapshot {
                    disk_bytes,
                    read_only,
                    disk_id,
                    dirty_blocks,
                })
            }
            2 => {
                net_slot_count += 1;
                if net_slot_count > 1 {
                    return Err("snapshot contains more than one VirtIO-Net device".to_string());
                }
                let mut mac = [0u8; 6];
                r.read_exact_checked(&mut mac)?;
                if mac == [0; 6] || (mac[0] & 1) != 0 {
                    return Err("invalid VirtIO-Net MAC address in snapshot".to_string());
                }
                VirtioDeviceSnapshot::Net(VirtioNetSnapshot { mac })
            }
            3 => {
                metal_slot_count += 1;
                if metal_slot_count > 1 {
                    return Err("snapshot contains more than one VirtIO-Metal device".to_string());
                }
                let shm_size = r.read_u64()?;
                active_bar4 = r.read_u64()?;
                if shm_size == 0
                    || (shm_size & (SHM_PAGE_ALIGN - 1)) != 0
                    || shm_size > MAX_SNAPSHOT_METAL_SHM_BYTES
                {
                    return Err(format!(
                        "invalid VirtIO-Metal SHM size {shm_size:#x} in snapshot"
                    ));
                }
                let live = if (flags & SNAPSHOT_FLAG_METAL_LIVE) != 0 && r.read_bool()? {
                    Some(Box::new(read_metal_live(r, shm_size)?))
                } else {
                    None
                };
                VirtioDeviceSnapshot::Metal(VirtioMetalSnapshot { shm_size, live })
            }
            4 => VirtioDeviceSnapshot::Rng(VirtioRngSnapshot {
                state: r.read_u64()?,
            }),
            5 => VirtioDeviceSnapshot::Input(kido_devices::virtio::VirtioInputSnapshot {
                profile: r.read_u8()?,
                select: r.read_u8()?,
                subsel: r.read_u8()?,
                led_state: r.read_u32()?,
            }),
            _ => unreachable!(),
        };

        slots.push(PciSlotSnapshot {
            dev_num,
            config,
            active_bar0,
            active_bar1,
            active_bar4,
            msix,
            virtio: VirtioPciSnapshot {
                device_feature_select,
                driver_feature_select,
                driver_features,
                device_status,
                queue_select,
                isr_status,
                intx_disabled,
                bus_master,
                msix_config_vector,
                queue_msix_vectors,
                queues,
                device,
            },
        });
    }

    let pci = PciBusSnapshot {
        host_bridge_config,
        slots,
    };

    Ok((pl011, pl031, pci))
}

pub(crate) fn read_ram_section<R: Read>(
    r: &mut BoundedCrcReader<R>,
    ram_base: u64,
    ram_size: usize,
    reusable_ram: &mut Option<GuestRam>,
) -> Result<GuestRam, String> {
    // Section 5: Sparse 4 KiB Guest RAM streamed directly into GuestRam
    let page_size = r.read_u32()? as usize;
    if page_size != PAGE_SIZE {
        return Err(format!(
            "unsupported snapshot page size {page_size} (expected {PAGE_SIZE})"
        ));
    }
    let expected_pages = ram_size / PAGE_SIZE;
    let total_pages = r.read_u32()? as usize;
    if total_pages != expected_pages {
        return Err(format!(
            "snapshot page count {total_pages} does not match header ram_size ({expected_pages} pages)"
        ));
    }
    let present_pages = r.read_u32()? as usize;
    if present_pages > total_pages {
        return Err(format!(
            "snapshot present_pages {present_pages} exceeds total_pages {total_pages}"
        ));
    }
    let expected_bitmap_len = total_pages.div_ceil(8);
    let bitmap_len = r.read_u32()? as usize;
    if bitmap_len != expected_bitmap_len {
        return Err(format!(
            "snapshot bitmap length {bitmap_len} does not match expected {expected_bitmap_len}"
        ));
    }
    let mut bitmap = vec![0u8; bitmap_len];
    r.read_exact_checked(&mut bitmap)?;

    let rem_bits = total_pages % 8;
    if rem_bits != 0 {
        let mask = !((1u8 << rem_bits) - 1);
        if (bitmap[bitmap_len - 1] & mask) != 0 {
            return Err("snapshot RAM bitmap has non-zero padding bits".to_string());
        }
    }
    let actual_popcount: usize = bitmap.iter().map(|b| b.count_ones() as usize).sum();
    if actual_popcount != present_pages {
        return Err(format!(
            "snapshot RAM bitmap popcount {actual_popcount} disagrees with present_pages {present_pages}"
        ));
    }

    if !ram_size.is_multiple_of(PAGE_SIZE) {
        return Err(format!("snapshot ram_size {ram_size:#x} is not {PAGE_SIZE}-byte aligned"));
    }
    let mut reused = false;
    let mut ram = match reusable_ram.take() {
        Some(mut prev) if prev.len() == ram_size && prev.is_unique() => {
            prev.set_pager(None);
            prev.set_access_tracker(None);
            prev.rebind_base(ram_base).map_err(|e| e.to_string())?;
            reused = true;
            prev
        }
        other => {
            drop(other);
            GuestRam::allocate(ram_base, ram_size).map_err(|e| e.to_string())?
        }
    };
    ram.invalidate_known_hashes();
    let ram_slice = ram.as_mut_slice();
    if !reused {
        // Freshly zero-allocated guest RAM: touch ONLY non-zero pages so OS demand-paging
        // never faults or commits untouched zero pages on multi-GiB wasm64 snapshots.
        for (byte_idx, &bits) in bitmap.iter().enumerate() {
            let mut m = bits;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                let p = byte_idx * 8 + bit;
                let off = p * PAGE_SIZE;
                r.read_exact_checked(&mut ram_slice[off..off + PAGE_SIZE])?;
                m &= m - 1;
            }
        }
    } else {
        for p in 0..total_pages {
            let off = p * PAGE_SIZE;
            if (bitmap[p / 8] & (1u8 << (p % 8))) != 0 {
                r.read_exact_checked(&mut ram_slice[off..off + PAGE_SIZE])?;
            } else if !is_zero_page(&ram_slice[off..off + PAGE_SIZE]) {
                ram_slice[off..off + PAGE_SIZE].fill(0);
            }
        }
    }

    Ok(ram)
}

pub(crate) fn read_v1_state_only<R: Read>(
    r: &mut BoundedCrcReader<R>,
    flags: u32,
) -> Result<MachineStateSnapshot, String> {
    // Section 1: Machine metadata & CPU
    let ecam = EcamLayout {
        base: r.read_u64()?,
        size: r.read_u64()?,
        max_bus: r.read_u32()?,
    };
    let elapsed_secs = r.read_u64()?;
    let next_pci_slot = r.read_u8()?;
    let cpu = read_cpu_snapshot(r)?;

    // Section 2: GIC
    let gic_version = match r.read_u8()? {
        2 => GicVersion::V2,
        3 => GicVersion::V3,
        other => return Err(format!("invalid GIC version {other} in snapshot")),
    };
    let dist_ctlr = r.read_u32()?;
    let cpu_ctlr = r.read_u32()?;
    let pmr = r.read_u32()?;
    let bpr = r.read_u32()?;
    let bpr1 = r.read_u32()?;
    let icc_ctlr = r.read_u32()?;
    let gicr_waker = r.read_u32()?;
    let igrpmod0 = r.read_u32()?;

    let mut read_u32_4 = || -> Result<[u32; 4], String> {
        Ok([r.read_u32()?, r.read_u32()?, r.read_u32()?, r.read_u32()?])
    };
    let igroup = read_u32_4()?;
    let enabled = read_u32_4()?;
    let pending = read_u32_4()?;
    let level = read_u32_4()?;
    let active = read_u32_4()?;

    let mut priority = [0u8; GIC_NUM_IRQS];
    r.read_exact_checked(&mut priority)?;
    let mut target = [0u8; GIC_NUM_IRQS];
    r.read_exact_checked(&mut target)?;
    let mut irouter = [0u64; GIC_NUM_IRQS];
    for slot in &mut irouter {
        *slot = r.read_u64()?;
    }
    let mut icfgr = [0u32; GIC_NUM_IRQS / 16];
    for slot in &mut icfgr {
        *slot = r.read_u32()?;
    }
    let prio_len = r.read_u32()? as usize;
    if prio_len > GIC_NUM_IRQS {
        return Err(format!(
            "snapshot GIC active_prios length {prio_len} exceeds {GIC_NUM_IRQS}"
        ));
    }
    let mut active_prios = Vec::with_capacity(prio_len);
    for _ in 0..prio_len {
        let intid = r.read_u32()?;
        let prio = r.read_u8()?;
        if (intid as usize) >= GIC_NUM_IRQS {
            return Err(format!("invalid GIC INTID {intid} in active_prios"));
        }
        active_prios.push((intid, prio));
    }
    let gic = GicSnapshot {
        version: gic_version,
        dist_ctlr,
        cpu_ctlr,
        pmr,
        bpr,
        bpr1,
        icc_ctlr,
        gicr_waker,
        igrpmod0,
        igroup,
        enabled,
        pending,
        level,
        active,
        priority,
        target,
        irouter,
        icfgr,
        active_prios,
    };

    let (pl011, pl031, pci) = read_devices_only(r, flags)?;

    Ok(MachineStateSnapshot {
        cpu,
        gic,
        pl011,
        pl031,
        pci,
        ecam,
        elapsed_secs,
        next_pci_slot,
    })
}

pub(crate) fn read_payload<R: Read>(
    r: &mut BoundedCrcReader<R>,
    ram_base: u64,
    ram_size: usize,
    flags: u32,
    reusable_ram: &mut Option<GuestRam>,
) -> Result<(MachineStateSnapshot, GuestRam), String> {
    let state = read_v1_state_only(r, flags)?;
    let ram = read_ram_section(r, ram_base, ram_size, reusable_ram)?;
    Ok((state, ram))
}

/// Validate the 56-byte `.kwsn` header fields independently of the trailing payload slice.
pub fn inspect_snapshot_header_bytes(bytes: &[u8]) -> Result<SnapshotHeader, String> {
    if bytes.len() < HEADER_LEN {
        return Err(format!(
            "snapshot too small: {} bytes (need >= {HEADER_LEN})",
            bytes.len()
        ));
    }
    if bytes[0..4] != SNAPSHOT_MAGIC {
        return Err("invalid snapshot magic (expected KWSN)".to_string());
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if version != SNAPSHOT_VERSION && version != SNAPSHOT_VERSION_V2 {
        return Err(format!(
            "unsupported snapshot version {version} (expected {SNAPSHOT_VERSION} or {SNAPSHOT_VERSION_V2})"
        ));
    }
    let flags = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if (flags & !SUPPORTED_SNAPSHOT_FLAGS) != 0 {
        return Err(format!("unsupported snapshot flags {flags:#x}"));
    }
    let compression = SnapshotCompression::from_u8(bytes[12])?;
    if bytes[13..16] != [0, 0, 0] {
        return Err("non-zero reserved header bytes in snapshot".to_string());
    }
    let ram_base = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    let ram_size = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
    let uncompressed_len = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
    let compressed_len = u64::from_le_bytes(bytes[40..48].try_into().unwrap());
    let compressed_crc32 = u32::from_le_bytes(bytes[48..52].try_into().unwrap());
    let uncompressed_crc32 = u32::from_le_bytes(bytes[52..56].try_into().unwrap());

    if ram_base != RAM_BASE {
        return Err(format!(
            "unsupported snapshot ram_base {ram_base:#x} (expected {RAM_BASE:#x})"
        ));
    }
    if ram_size == 0
        || (ram_size & 0xfff) != 0
        || ram_size > PLATFORM_MAX_RAM_SIZE as u64
        || ram_size > isize::MAX as u64
        || ram_base.checked_add(ram_size).is_none()
    {
        return Err(format!("invalid snapshot ram_size {ram_size:#x}"));
    }
    let metal_extra = if (flags & SNAPSHOT_FLAG_METAL_LIVE) != 0 {
        MAX_SNAPSHOT_METAL_SHM_BYTES.saturating_add(MAX_METAL_HOST_STATE as u64)
    } else {
        0
    };
    let max_uncomp = ram_size
        .saturating_add(MAX_UNCOMPRESSED_OVERHEAD)
        .saturating_add(metal_extra);
    if uncompressed_len == 0 || uncompressed_len > max_uncomp {
        return Err(format!(
            "snapshot uncompressed_len {uncompressed_len} out of bounds (max {max_uncomp})"
        ));
    }

    Ok(SnapshotHeader {
        version,
        flags,
        compression,
        ram_base,
        ram_size,
        uncompressed_len,
        compressed_len,
        compressed_crc32,
        uncompressed_crc32,
    })
}

pub fn inspect_snapshot_header(bytes: &[u8]) -> Result<SnapshotHeader, String> {
    let hdr = inspect_snapshot_header_bytes(bytes)?;
    let payload_len = (bytes.len() - HEADER_LEN) as u64;
    if hdr.compressed_len != payload_len {
        return Err(format!(
            "snapshot compressed_len mismatch: header={}, actual={payload_len}",
            hdr.compressed_len
        ));
    }
    Ok(hdr)
}

pub fn save_snapshot_chunked(
    vm: &Machine,
    compression: SnapshotCompression,
) -> Result<(ChunkedSnapshotBuf, SnapshotStats), String> {
    if compression == SnapshotCompression::Lz4Chunked {
        return lz4_chunked::save_v1_lz4_chunked(vm);
    }
    vm.bus.ram.materialize_all();
    let state = vm.snapshot_state()?;
    let ram = vm.bus.ram.as_slice();
    let ram_base = vm.bus.ram.base();
    let ram_bytes = ram.len();
    let (total_pages, present_pages, bitmap) = scan_ram_bitmap(ram)?;
    let flags = state_snapshot_flags(&state.pci);

    let mut out = ChunkedSnapshotBuf::new_with_header_placeholder()?;
    let (total_pages, present_pages, dirty_disk_blocks, uncompressed_len, uncompressed_crc) =
        match compression {
            SnapshotCompression::Raw => {
                let mut w = CrcCountingWriter::new(&mut out);
                let (tp, pp, db) = write_payload(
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
                let (tp, pp, db) = write_payload(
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
                let (tp, pp, db) = write_payload(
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
                let (tp, pp, db) = write_payload(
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
    hdr[4..8].copy_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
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

pub fn save_snapshot(
    vm: &Machine,
    compression: SnapshotCompression,
) -> Result<(Vec<u8>, SnapshotStats), String> {
    let (buf, stats) = save_snapshot_chunked(vm, compression)?;
    Ok((buf.into_vec()?, stats))
}

pub fn restore_snapshot(
    bytes: &[u8],
    block_backends: Vec<Box<dyn BlockBackend>>,
) -> Result<(Machine, SnapshotHeader), String> {
    restore_snapshot_with_metal(bytes, block_backends, |_metal| {
        Err("snapshot contains VirtIO-Metal device but no metal factory was provided".to_string())
    })
}

pub fn restore_snapshot_with_metal<FM>(
    bytes: &[u8],
    block_backends: Vec<Box<dyn BlockBackend>>,
    metal_factory: FM,
) -> Result<(Machine, SnapshotHeader), String>
where
    FM: FnMut(&VirtioMetalSnapshot) -> Result<(Box<dyn VirtioDevice>, ShmBarConfig), String>,
{
    let mut no_reuse = None;
    restore_snapshot_with_metal_reusing_ram(bytes, block_backends, metal_factory, &mut no_reuse)
}

pub fn restore_snapshot_with_metal_reusing_ram<FM>(
    bytes: &[u8],
    block_backends: Vec<Box<dyn BlockBackend>>,
    metal_factory: FM,
    reusable_ram: &mut Option<GuestRam>,
) -> Result<(Machine, SnapshotHeader), String>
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

    let (state, ram) = if hdr.version == SNAPSHOT_VERSION_V2 {
        let (smp_state, ram) =
            v2::decompress_v2_payload(&hdr, compressed_payload, ram_size, reusable_ram)?;
        let v1_state = smp_state.to_v1()?;
        (v1_state, ram)
    } else {
        match hdr.compression {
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
            SnapshotCompression::Lz4Chunked => lz4_chunked::decompress_lz4_chunked_v1_payload(
                &hdr,
                compressed_payload,
                ram_size,
                reusable_ram,
            )?,
        }
    };

    let machine = Machine::from_snapshot_with_devices(
        ram,
        state,
        block_backends,
        |net| Ok(Box::new(VirtioNet::from_snapshot(net)?)),
        metal_factory,
    )?;
    Ok((machine, hdr))
}

/// Pure, zero-VM-state transcoding of any valid v1 or v2 `KWSN` snapshot (raw, lz4, or deflate)
/// into an uncompressed (`SnapshotCompression::Raw`) sparse `KWSN` buffer for fast OPFS reload.
pub fn transcode_kwsn_to_raw(bytes: &[u8]) -> Result<ChunkedSnapshotBuf, String> {
    let hdr = inspect_snapshot_header(bytes)?;
    let compressed_payload = &bytes[HEADER_LEN..];

    let mut comp_hasher = Crc32::new();
    comp_hasher.update(compressed_payload);
    let actual_comp_crc = comp_hasher.finalize();
    if actual_comp_crc != hdr.compressed_crc32 {
        return Err(format!(
            "snapshot compressed CRC32 mismatch: expected {:#010x}, got {actual_comp_crc:#010x}",
            hdr.compressed_crc32
        ));
    }

    if hdr.compression == SnapshotCompression::Lz4Chunked {
        return lz4_chunked::transcode_lz4_chunked_to_raw(bytes, &hdr);
    }

    let mut out = ChunkedSnapshotBuf::new_with_header_placeholder()?;
    if hdr.compression == SnapshotCompression::Raw {
        if compressed_payload.len() as u64 != hdr.uncompressed_len {
            return Err("raw snapshot payload length mismatch".to_string());
        }
        out.write_all(compressed_payload)
            .map_err(|e| format!("raw copy error: {e}"))?;
    } else {
        let mut uncomp_crc = Crc32::new();
        let mut total_written = 0u64;
        let mut copy_from = |reader: &mut dyn Read| -> Result<(), String> {
            let mut scratch = [0u8; 65_536];
            loop {
                let n = reader
                    .read(&mut scratch)
                    .map_err(|e| format!("snapshot transcode decompress error: {e}"))?;
                if n == 0 {
                    break;
                }
                total_written = total_written
                    .checked_add(n as u64)
                    .ok_or_else(|| "snapshot uncompressed length overflow".to_string())?;
                if total_written > hdr.uncompressed_len {
                    return Err("snapshot uncompressed stream exceeded declared length".to_string());
                }
                uncomp_crc.update(&scratch[..n]);
                out.write_all(&scratch[..n])
                    .map_err(|e| format!("snapshot transcode write error: {e}"))?;
            }
            Ok(())
        };

        match hdr.compression {
            SnapshotCompression::Lz4 => {
                let mut dec = lz4_flex::frame::FrameDecoder::new(compressed_payload);
                copy_from(&mut dec)?;
            }
            SnapshotCompression::Deflate => {
                let mut dec = DeflateDecoder::new(compressed_payload);
                copy_from(&mut dec)?;
                if dec.total_in() != compressed_payload.len() as u64 {
                    return Err("snapshot deflate stream has trailing compressed bytes".to_string());
                }
            }
            SnapshotCompression::Zstd => {
                let mut dec = zstd_native::Decoder::with_buffer(compressed_payload);
                copy_from(&mut dec)?;
                if !dec.into_inner().is_empty() {
                    return Err("snapshot zstd stream has trailing compressed bytes".to_string());
                }
            }
            SnapshotCompression::Raw | SnapshotCompression::Lz4Chunked => unreachable!(),
        }

        if total_written != hdr.uncompressed_len {
            return Err(format!(
                "snapshot uncompressed size mismatch: got {total_written}, expected {}",
                hdr.uncompressed_len
            ));
        }
        let actual_crc = uncomp_crc.finalize();
        if actual_crc != hdr.uncompressed_crc32 {
            return Err(format!(
                "snapshot uncompressed CRC32 mismatch: expected {:#010x}, got {actual_crc:#010x}",
                hdr.uncompressed_crc32
            ));
        }
    }

    let mut raw_hdr = [0u8; HEADER_LEN];
    raw_hdr.copy_from_slice(&bytes[..HEADER_LEN]);
    raw_hdr[12] = SnapshotCompression::Raw as u8;
    raw_hdr[40..48].copy_from_slice(&hdr.uncompressed_len.to_le_bytes());
    raw_hdr[48..52].copy_from_slice(&hdr.uncompressed_crc32.to_le_bytes());
    out.write_header(&raw_hdr);
    Ok(out)
}
