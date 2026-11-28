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
const QUEUE_MAX_SIZE: u16 = 128;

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
pub trait BlockBackend {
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

pub struct VirtioBlk {
    backend: Box<dyn BlockBackend>,
    disk_bytes: u64,
    read_only: bool,
    disk_id: [u8; 20],
    config: [u8; 64],
    scratch: Vec<u8>,
}

impl VirtioBlk {
    pub fn new(backend: Box<dyn BlockBackend>, index: usize) -> Result<Self, String> {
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
        config[20..24].copy_from_slice(&DEFAULT_BLK_SIZE.to_le_bytes());

        Ok(Self {
            backend,
            disk_bytes,
            read_only,
            disk_id,
            config,
            scratch: Vec::with_capacity(65536),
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
            scratch: Vec::with_capacity(65536),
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
            self.scratch.resize(len, 0);
            if self.backend.read_at(off, &mut self.scratch).is_err() {
                return (VIRTIO_BLK_S_IOERR, written);
            }
            if mem.write_slice(d.addr, &self.scratch).is_err() {
                return (VIRTIO_BLK_S_IOERR, written);
            }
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
            self.scratch.resize(len, 0);
            if mem.read_slice(d.addr, &mut self.scratch).is_err() {
                return (VIRTIO_BLK_S_IOERR, 0);
            }
            if self.backend.write_at(off, &self.scratch).is_err() {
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

    fn flush(&mut self) {
        if !self.read_only {
            let _ = self.backend.flush();
        }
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
