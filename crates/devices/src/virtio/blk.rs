use std::collections::BTreeSet;
use std::sync::Mutex;

use crate::memory::GuestRam;
use crate::pci::PCI_DEVICE_VIRTIO_BLK;
use crate::virtio::queue::{Descriptor, DescriptorChain, QueueError, VirtQueue};
use crate::virtio::{QueueOutcome, VirtioDevice, VIRTIO_F_VERSION_1};

const VIRTIO_BLK_F_SIZE_MAX: u64 = 1 << 1;
const VIRTIO_BLK_F_SEG_MAX: u64 = 1 << 2;
const VIRTIO_BLK_F_RO: u64 = 1 << 5;
const VIRTIO_BLK_F_BLK_SIZE: u64 = 1 << 6;
const VIRTIO_BLK_F_FLUSH: u64 = 1 << 9;

const VIRTIO_BLK_T_IN: u32 = 0;
const VIRTIO_BLK_T_OUT: u32 = 1;
const VIRTIO_BLK_T_FLUSH: u32 = 4;
const VIRTIO_BLK_T_GET_ID: u32 = 8;

const VIRTIO_BLK_S_OK: u8 = 0;
const VIRTIO_BLK_S_IOERR: u8 = 1;
const VIRTIO_BLK_S_UNSUPP: u8 = 2;

pub const SECTOR_SIZE: u64 = 512;
pub const COW_BLOCK_SIZE: usize = 4096;
const DEFAULT_BLK_SIZE: u32 = 512;
const DEFAULT_SIZE_MAX: u32 = 1024 * 1024;
const DEFAULT_SEG_MAX: u32 = 126;
// 256 entries puts the 4 KiB-aligned split-virtqueue buffer at 10246 bytes (> 8192),
// keeping guest 16 KiB-page allocators out of sub-page slab zones where avail_ring
// can straddle a 4 KiB boundary and cause AppleVirtIOQueue's physical used_ring
// address calculation to alias into avail_ring instead of the real used_ring page.
const QUEUE_MAX_SIZE: u16 = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtioBlkSnapshot {
    pub disk_bytes: u64,
    pub read_only: bool,
    pub disk_id: [u8; 20],
    pub dirty_blocks: Vec<(u64, [u8; COW_BLOCK_SIZE])>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockError {
    OutOfBounds,
    ReadOnly,
    Io,
}

/// Platform-agnostic block storage backend (supports in-memory, native CoW file, or browser OPFS/HTTP).
pub trait BlockBackend: Send {
    fn len_bytes(&self) -> u64;
    fn read_only(&self) -> bool {
        false
    }
    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), BlockError>;
    fn write_at(&mut self, offset: u64, src: &[u8]) -> Result<(), BlockError>;
    fn flush(&mut self) -> Result<(), BlockError> {
        Ok(())
    }
    /// Return sorted `(block_index_4k, page)` pairs for modified copy-on-write blocks.
    fn snapshot_dirty_blocks(&self) -> Vec<(u64, [u8; COW_BLOCK_SIZE])> {
        Vec::new()
    }
    /// Apply dirty 4 KiB blocks captured in a snapshot into this backend's overlay.
    fn restore_dirty_blocks(
        &mut self,
        blocks: &[(u64, [u8; COW_BLOCK_SIZE])],
    ) -> Result<(), BlockError> {
        for &(blk_idx, ref data) in blocks {
            let off = blk_idx
                .checked_mul(COW_BLOCK_SIZE as u64)
                .ok_or(BlockError::OutOfBounds)?;
            if off >= self.len_bytes() {
                return Err(BlockError::OutOfBounds);
            }
            let valid = (self.len_bytes() - off).min(COW_BLOCK_SIZE as u64) as usize;
            self.write_at(off, &data[..valid])?;
        }
        Ok(())
    }
}

/// Pure in-memory disk backend (ideal for tests and Wasm).
pub struct MemoryDisk {
    data: Vec<u8>,
    read_only: bool,
}

impl MemoryDisk {
    pub fn new(data: Vec<u8>, read_only: bool) -> Self {
        Self { data, read_only }
    }
}

impl BlockBackend for MemoryDisk {
    fn len_bytes(&self) -> u64 {
        self.data.len() as u64
    }

    fn read_only(&self) -> bool {
        self.read_only
    }

    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), BlockError> {
        let start = usize::try_from(offset).map_err(|_| BlockError::OutOfBounds)?;
        let end = start.checked_add(dst.len()).ok_or(BlockError::OutOfBounds)?;
        if end > self.data.len() {
            return Err(BlockError::OutOfBounds);
        }
        dst.copy_from_slice(&self.data[start..end]);
        Ok(())
    }

    fn write_at(&mut self, offset: u64, src: &[u8]) -> Result<(), BlockError> {
        if self.read_only {
            return Err(BlockError::ReadOnly);
        }
        let start = usize::try_from(offset).map_err(|_| BlockError::OutOfBounds)?;
        let end = start.checked_add(src.len()).ok_or(BlockError::OutOfBounds)?;
        if end > self.data.len() {
            return Err(BlockError::OutOfBounds);
        }
        self.data[start..end].copy_from_slice(src);
        Ok(())
    }
}

/// Host-provided synchronous block I/O callbacks for direct writable storage
/// (such as Chrome OPFS `FileSystemSyncAccessHandle`), avoiding Wasm-heap dirty-page maps.
pub trait SyncDiskCallbacks: Send {
    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), BlockError>;
    fn write_at(&mut self, offset: u64, src: &[u8]) -> Result<(), BlockError>;
    fn flush(&mut self) -> Result<(), BlockError>;
}

/// Writable `BlockBackend` backed directly by synchronous host read/write/flush callbacks.
///
/// Tracks modified 4 KiB block indices in a compact `BTreeSet<u64>` (zero Wasm-heap page
/// copies during normal execution) so `.kwsn` snapshot capture preserves all writable guest
/// disk mutations by reading modified blocks back from the backing store on demand.
pub struct SyncCallbackDisk<C: SyncDiskCallbacks> {
    callbacks: Mutex<C>,
    len_bytes: u64,
    read_only: bool,
    dirty_blocks: BTreeSet<u64>,
}

impl<C: SyncDiskCallbacks> SyncCallbackDisk<C> {
    pub fn new(callbacks: C, len_bytes: u64, read_only: bool) -> Result<Self, String> {
        let aligned = (len_bytes / SECTOR_SIZE) * SECTOR_SIZE;
        if aligned == 0 {
            return Err("sync disk size must be at least 512 bytes".to_string());
        }
        Ok(Self {
            callbacks: Mutex::new(callbacks),
            len_bytes: aligned,
            read_only,
            dirty_blocks: BTreeSet::new(),
        })
    }
}

impl<C: SyncDiskCallbacks> BlockBackend for SyncCallbackDisk<C> {
    fn len_bytes(&self) -> u64 {
        self.len_bytes
    }

    fn read_only(&self) -> bool {
        self.read_only
    }

    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), BlockError> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(dst.len() as u64)
            .ok_or(BlockError::OutOfBounds)?;
        if end > self.len_bytes {
            return Err(BlockError::OutOfBounds);
        }
        let mut cb = self.callbacks.lock().unwrap_or_else(|e| e.into_inner());
        cb.read_at(offset, dst)
    }

    fn write_at(&mut self, offset: u64, src: &[u8]) -> Result<(), BlockError> {
        if self.read_only {
            return Err(BlockError::ReadOnly);
        }
        if src.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(src.len() as u64)
            .ok_or(BlockError::OutOfBounds)?;
        if end > self.len_bytes {
            return Err(BlockError::OutOfBounds);
        }
        let mut cb = self.callbacks.lock().unwrap_or_else(|e| e.into_inner());
        cb.write_at(offset, src)?;
        let first_blk = offset / (COW_BLOCK_SIZE as u64);
        let last_blk = (end - 1) / (COW_BLOCK_SIZE as u64);
        for blk in first_blk..=last_blk {
            self.dirty_blocks.insert(blk);
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), BlockError> {
        if self.read_only {
            return Ok(());
        }
        let mut cb = self.callbacks.lock().unwrap_or_else(|e| e.into_inner());
        cb.flush()
    }

    fn snapshot_dirty_blocks(&self) -> Vec<(u64, [u8; COW_BLOCK_SIZE])> {
        if self.dirty_blocks.is_empty() {
            return Vec::new();
        }
        let mut cb = self.callbacks.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(self.dirty_blocks.len());
        for &blk_idx in &self.dirty_blocks {
            let Some(off) = blk_idx.checked_mul(COW_BLOCK_SIZE as u64) else {
                continue;
            };
            if off >= self.len_bytes {
                continue;
            }
            let valid = (self.len_bytes - off).min(COW_BLOCK_SIZE as u64) as usize;
            let mut page = [0u8; COW_BLOCK_SIZE];
            if cb.read_at(off, &mut page[..valid]).is_ok() {
                out.push((blk_idx, page));
            }
        }
        out
    }
}

pub struct VirtioBlk {
    backend: Box<dyn BlockBackend>,
    disk_bytes: u64,
    read_only: bool,
    disk_id: [u8; 20],
    config: [u8; 64],
}

impl VirtioBlk {
    pub fn new(backend: Box<dyn BlockBackend>, index: usize) -> Result<Self, String> {
        Self::new_with_block_size(backend, index, DEFAULT_BLK_SIZE)
    }

    pub fn new_with_block_size(
        backend: Box<dyn BlockBackend>,
        index: usize,
        blk_size: u32,
    ) -> Result<Self, String> {
        if !matches!(blk_size, 512 | 1024 | 2048 | 4096) {
            return Err(format!("unsupported VirtIO-Blk block size {blk_size}"));
        }
        let disk_bytes = (backend.len_bytes() / SECTOR_SIZE) * SECTOR_SIZE;
        if disk_bytes == 0 {
            return Err("disk size must be at least 512 bytes".to_string());
        }
        let capacity_sectors = disk_bytes / SECTOR_SIZE;
        let read_only = backend.read_only();

        let mut disk_id = [0u8; 20];
        let label = format!("kido-blk{index}");
        let copy_len = label.len().min(disk_id.len());
        disk_id[..copy_len].copy_from_slice(&label.as_bytes()[..copy_len]);

        let mut config = [0u8; 64];
        config[0..8].copy_from_slice(&capacity_sectors.to_le_bytes());
        config[8..12].copy_from_slice(&DEFAULT_SIZE_MAX.to_le_bytes());
        config[12..16].copy_from_slice(&DEFAULT_SEG_MAX.to_le_bytes());
        config[20..24].copy_from_slice(&blk_size.to_le_bytes());

        Ok(Self {
            backend,
            disk_bytes,
            read_only,
            disk_id,
            config,
        })
    }

    pub fn from_snapshot(
        mut backend: Box<dyn BlockBackend>,
        snap: &VirtioBlkSnapshot,
    ) -> Result<Self, String> {
        let backend_bytes = (backend.len_bytes() / SECTOR_SIZE) * SECTOR_SIZE;
        if snap.disk_bytes == 0 || !snap.disk_bytes.is_multiple_of(SECTOR_SIZE) {
            return Err(format!("invalid snapshot disk_bytes {}", snap.disk_bytes));
        }
        if backend_bytes != snap.disk_bytes {
            return Err(format!(
                "disk size mismatch: backend has {backend_bytes} bytes, snapshot expects {}",
                snap.disk_bytes
            ));
        }
        if backend.read_only() && !snap.read_only {
            return Err(
                "read-only block backend cannot restore writable snapshot disk".to_string(),
            );
        }
        if !snap.dirty_blocks.is_empty() {
            if snap.read_only || backend.read_only() {
                return Err("snapshot contains dirty blocks for a read-only disk".to_string());
            }
            backend
                .restore_dirty_blocks(&snap.dirty_blocks)
                .map_err(|e| format!("failed to restore dirty disk blocks: {e:?}"))?;
        }
        let capacity_sectors = snap.disk_bytes / SECTOR_SIZE;
        let mut config = [0u8; 64];
        config[0..8].copy_from_slice(&capacity_sectors.to_le_bytes());
        config[8..12].copy_from_slice(&DEFAULT_SIZE_MAX.to_le_bytes());
        config[12..16].copy_from_slice(&DEFAULT_SEG_MAX.to_le_bytes());
        config[20..24].copy_from_slice(&DEFAULT_BLK_SIZE.to_le_bytes());
        Ok(Self {
            backend,
            disk_bytes: snap.disk_bytes,
            read_only: snap.read_only,
            disk_id: snap.disk_id,
            config,
        })
    }

    fn execute_chain(&mut self, chain: &DescriptorChain, mem: &mut GuestRam) -> (u8, u32) {
        if chain.descriptors.len() < 2 {
            return (VIRTIO_BLK_S_IOERR, 0);
        }
        let hdr_desc = chain.descriptors[0];
        let status_desc = *chain.descriptors.last().unwrap();
        if hdr_desc.is_write() || hdr_desc.len < 16 {
            return (VIRTIO_BLK_S_IOERR, 0);
        }
        if !status_desc.is_write() || status_desc.len < 1 {
            return (VIRTIO_BLK_S_IOERR, 0);
        }

        let mut hdr = [0u8; 16];
        if mem.read_slice(hdr_desc.addr, &mut hdr).is_err() {
            return (VIRTIO_BLK_S_IOERR, 0);
        }
        let req_type = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        let sector = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        let data_descs = &chain.descriptors[1..chain.descriptors.len() - 1];

        let (status, data_written) = match req_type {
            VIRTIO_BLK_T_IN => self.handle_read(sector, data_descs, mem),
            VIRTIO_BLK_T_OUT => self.handle_write(sector, data_descs, mem),
            VIRTIO_BLK_T_FLUSH => self.handle_flush(),
            VIRTIO_BLK_T_GET_ID => self.handle_get_id(data_descs, mem),
            _ => (VIRTIO_BLK_S_UNSUPP, 0),
        };

        let _ = mem.write_u8(status_desc.addr, status);
        (status, data_written.saturating_add(1))
    }

    fn handle_read(&mut self, sector: u64, descs: &[Descriptor], mem: &mut GuestRam) -> (u8, u32) {
        let Some(mut off) = sector.checked_mul(SECTOR_SIZE) else {
            return (VIRTIO_BLK_S_IOERR, 0);
        };
        let mut written: u32 = 0;
        for d in descs {
            if !d.is_write() {
                return (VIRTIO_BLK_S_IOERR, written);
            }
            let len = d.len as usize;
            let Some(end) = off.checked_add(len as u64) else {
                return (VIRTIO_BLK_S_IOERR, written);
            };
            if end > self.disk_bytes {
                return (VIRTIO_BLK_S_IOERR, written);
            }
            let Ok(dst) = mem.slice_mut(d.addr, len) else {
                return (VIRTIO_BLK_S_IOERR, written);
            };
            if self.backend.read_at(off, dst).is_err() {
                return (VIRTIO_BLK_S_IOERR, written);
            }
            mem.commit_dma_write(d.addr, len);
            off = end;
            written = written.saturating_add(d.len);
        }
        (VIRTIO_BLK_S_OK, written)
    }

    fn handle_write(&mut self, sector: u64, descs: &[Descriptor], mem: &GuestRam) -> (u8, u32) {
        if self.read_only {
            return (VIRTIO_BLK_S_IOERR, 0);
        }
        let Some(mut off) = sector.checked_mul(SECTOR_SIZE) else {
            return (VIRTIO_BLK_S_IOERR, 0);
        };
        for d in descs {
            if d.is_write() {
                return (VIRTIO_BLK_S_IOERR, 0);
            }
            let len = d.len as usize;
            let Some(end) = off.checked_add(len as u64) else {
                return (VIRTIO_BLK_S_IOERR, 0);
            };
            if end > self.disk_bytes {
                return (VIRTIO_BLK_S_IOERR, 0);
            }
            let Ok(src) = mem.slice(d.addr, len) else {
                return (VIRTIO_BLK_S_IOERR, 0);
            };
            if self.backend.write_at(off, src).is_err() {
                return (VIRTIO_BLK_S_IOERR, 0);
            }
            off = end;
        }
        (VIRTIO_BLK_S_OK, 0)
    }

    fn handle_flush(&mut self) -> (u8, u32) {
        if self.read_only || self.backend.flush().is_ok() {
            (VIRTIO_BLK_S_OK, 0)
        } else {
            (VIRTIO_BLK_S_IOERR, 0)
        }
    }

    fn handle_get_id(&self, descs: &[Descriptor], mem: &mut GuestRam) -> (u8, u32) {
        let mut offset = 0usize;
        for d in descs {
            if !d.is_write() {
                return (VIRTIO_BLK_S_IOERR, offset as u32);
            }
            let remain = self.disk_id.len().saturating_sub(offset);
            let n = (d.len as usize).min(remain);
            if n > 0 {
                if mem
                    .write_slice(d.addr, &self.disk_id[offset..offset + n])
                    .is_err()
                {
                    return (VIRTIO_BLK_S_IOERR, offset as u32);
                }
                offset += n;
            }
        }
        (VIRTIO_BLK_S_OK, offset as u32)
    }
}

impl VirtioDevice for VirtioBlk {
    fn pci_device_id(&self) -> u16 {
        PCI_DEVICE_VIRTIO_BLK
    }

    fn pci_subsystem_id(&self) -> u16 {
        0x0002
    }

    fn pci_class_code(&self) -> u32 {
        0x010000
    }

    fn features(&self) -> u64 {
        let mut feats = VIRTIO_F_VERSION_1
            | VIRTIO_BLK_F_SIZE_MAX
            | VIRTIO_BLK_F_SEG_MAX
            | VIRTIO_BLK_F_BLK_SIZE
            | VIRTIO_BLK_F_FLUSH;
        if self.read_only {
            feats |= VIRTIO_BLK_F_RO;
        }
        feats
    }

    fn queue_max_sizes(&self) -> &[u16] {
        &[QUEUE_MAX_SIZE]
    }

    fn read_config(&self, offset: u64, data: &mut [u8]) {
        for (i, byte) in data.iter_mut().enumerate() {
            let idx = (offset as usize).saturating_add(i);
            *byte = self.config.get(idx).copied().unwrap_or(0);
        }
    }

    fn process_queue(
        &mut self,
        queue_index: u16,
        queue: &mut VirtQueue,
        mem: &mut GuestRam,
    ) -> QueueOutcome {
        let mut outcome = QueueOutcome::default();
        if queue_index != 0 {
            return outcome;
        }
        let budget = queue.size() as usize;
        for _ in 0..budget {
            match queue.pop_avail(mem) {
                Ok(Some(chain)) => {
                    let (_, written_len) = self.execute_chain(&chain, mem);
                    if queue.push_used(mem, chain.head_index, written_len) {
                        outcome.raise_irq = true;
                    }
                }
                Ok(None) | Err(QueueError::NotReady) => break,
                Err(_) => {
                    outcome.needs_reset = true;
                    break;
                }
            }
        }
        outcome
    }

    fn snapshot_blk_state(&self) -> Option<VirtioBlkSnapshot> {
        Some(VirtioBlkSnapshot {
            disk_bytes: self.disk_bytes,
            read_only: self.read_only,
            disk_id: self.disk_id,
            dirty_blocks: self.backend.snapshot_dirty_blocks(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MemCallbacks {
        buf: Vec<u8>,
        flushes: u32,
    }

    impl SyncDiskCallbacks for MemCallbacks {
        fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<(), BlockError> {
            let start = usize::try_from(offset).map_err(|_| BlockError::OutOfBounds)?;
            let end = start.checked_add(dst.len()).ok_or(BlockError::OutOfBounds)?;
            if end > self.buf.len() {
                return Err(BlockError::OutOfBounds);
            }
            dst.copy_from_slice(&self.buf[start..end]);
            Ok(())
        }

        fn write_at(&mut self, offset: u64, src: &[u8]) -> Result<(), BlockError> {
            let start = usize::try_from(offset).map_err(|_| BlockError::OutOfBounds)?;
            let end = start.checked_add(src.len()).ok_or(BlockError::OutOfBounds)?;
            if end > self.buf.len() {
                return Err(BlockError::OutOfBounds);
            }
            self.buf[start..end].copy_from_slice(src);
            Ok(())
        }

        fn flush(&mut self) -> Result<(), BlockError> {
            self.flushes += 1;
            Ok(())
        }
    }

    #[test]
    fn sync_callback_disk_rw_flush_and_bounds() {
        assert!(SyncCallbackDisk::new(
            MemCallbacks {
                buf: vec![0; 128],
                flushes: 0,
            },
            128,
            false,
        )
        .is_err());

        let mut disk = SyncCallbackDisk::new(
            MemCallbacks {
                buf: vec![0; 8192],
                flushes: 0,
            },
            8192,
            false,
        )
        .unwrap();
        assert_eq!(disk.len_bytes(), 8192);
        assert!(!disk.read_only());

        disk.write_at(512, b"OPFS-SYNC-TEST").unwrap();
        let mut out = [0u8; 14];
        disk.read_at(512, &mut out).unwrap();
        assert_eq!(&out, b"OPFS-SYNC-TEST");
        disk.flush().unwrap();
        assert_eq!(disk.callbacks.lock().unwrap().flushes, 1);

        // Snapshot dirty blocks must capture modified 4 KiB blocks accurately.
        let dirty = disk.snapshot_dirty_blocks();
        assert_eq!(dirty.len(), 1);
        assert_eq!(dirty[0].0, 0);
        assert_eq!(&dirty[0].1[512..526], b"OPFS-SYNC-TEST");

        // Restoring those dirty blocks into a fresh SyncCallbackDisk reproduces writes.
        let mut restored = SyncCallbackDisk::new(
            MemCallbacks {
                buf: vec![0; 8192],
                flushes: 0,
            },
            8192,
            false,
        )
        .unwrap();
        restored.restore_dirty_blocks(&dirty).unwrap();
        let mut r_out = [0u8; 14];
        restored.read_at(512, &mut r_out).unwrap();
        assert_eq!(&r_out, b"OPFS-SYNC-TEST");
        assert_eq!(restored.snapshot_dirty_blocks().len(), 1);

        // Out of bounds rejected cleanly
        assert_eq!(disk.read_at(8192, &mut out), Err(BlockError::OutOfBounds));
        assert_eq!(disk.write_at(8188, &out), Err(BlockError::OutOfBounds));

        // Restore dirty blocks writes directly to backing store
        let mut page = [0u8; COW_BLOCK_SIZE];
        page[0..6].copy_from_slice(b"BLK1OK");
        disk.restore_dirty_blocks(&[(1, page)]).unwrap();
        let mut got = [0u8; 6];
        disk.read_at(COW_BLOCK_SIZE as u64, &mut got).unwrap();
        assert_eq!(&got, b"BLK1OK");

        // Read-only instance rejects writes
        let mut ro = SyncCallbackDisk::new(
            MemCallbacks {
                buf: vec![0xAA; 1024],
                flushes: 0,
            },
            1024,
            true,
        )
        .unwrap();
        assert!(ro.read_only());
        assert_eq!(ro.write_at(0, b"nope"), Err(BlockError::ReadOnly));
    }
}
