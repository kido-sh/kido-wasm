use std::sync::atomic::{fence, Ordering};

use crate::memory::GuestRam;

pub const VRING_DESC_F_NEXT: u16 = 1;
pub const VRING_DESC_F_WRITE: u16 = 2;
pub const VRING_DESC_F_INDIRECT: u16 = 4;
pub const VRING_AVAIL_F_NO_INTERRUPT: u16 = 1;

const DESC_SIZE: u64 = 16;
const AVAIL_HDR_SIZE: u64 = 4;
const AVAIL_ELEM_SIZE: u64 = 2;
const USED_HDR_SIZE: u64 = 4;
const USED_ELEM_SIZE: u64 = 8;

// 2 GiB cap accommodates single-request UEFI firmware reads of large ramdisk
// images (for example Windows 11 ARM64 `sources/boot.wim` at ~600+ MiB) while
// remaining safely bounded inside 32-bit virtqueue `used.len` accounting.
pub const MAX_CHAIN_BYTES: u64 = 2 * 1024 * 1024 * 1024;
pub const MAX_INDIRECT_DESCS: u32 = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Descriptor {
    pub addr: u64,
    pub len: u32,
    pub flags: u16,
    pub next: u16,
}

impl Descriptor {
    #[inline]
    pub fn is_write(&self) -> bool {
        (self.flags & VRING_DESC_F_WRITE) != 0
    }

    #[inline]
    pub fn has_next(&self) -> bool {
        (self.flags & VRING_DESC_F_NEXT) != 0
    }

    #[inline]
    pub fn is_indirect(&self) -> bool {
        (self.flags & VRING_DESC_F_INDIRECT) != 0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DescriptorChain {
    pub head_index: u16,
    pub descriptors: Vec<Descriptor>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueueError {
    NotReady,
    InvalidAvailIdx,
    InvalidHead(u16),
    CycleDetected,
    ChainTooLong,
    InvalidIndirect,
    OutOfBounds(u64, u32),
    TotalBytesExceeded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtQueueSnapshot {
    pub max_size: u16,
    pub size: u16,
    pub enabled: bool,
    pub desc_table: u64,
    pub avail_ring: u64,
    pub used_ring: u64,
    pub next_avail: u16,
    pub next_used: u16,
}

pub struct VirtQueue {
    max_size: u16,
    size: u16,
    enabled: bool,
    desc_table: u64,
    avail_ring: u64,
    used_ring: u64,
    next_avail: u16,
    next_used: u16,
}

impl VirtQueue {
    pub fn new(max_size: u16) -> Self {
        Self {
            max_size,
            size: max_size,
            enabled: false,
            desc_table: 0,
            avail_ring: 0,
            used_ring: 0,
            next_avail: 0,
            next_used: 0,
        }
    }

    pub fn reset(&mut self) {
        self.size = self.max_size;
        self.enabled = false;
        self.desc_table = 0;
        self.avail_ring = 0;
        self.used_ring = 0;
        self.next_avail = 0;
        self.next_used = 0;
    }

    pub fn size(&self) -> u16 {
        self.size
    }

    pub fn set_size(&mut self, size: u16) {
        if self.enabled {
            return;
        }
        if size > 0 && size <= self.max_size && size.is_power_of_two() {
            self.size = size;
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn desc_table(&self) -> u64 {
        self.desc_table
    }

    pub fn avail_ring(&self) -> u64 {
        self.avail_ring
    }

    pub fn used_ring(&self) -> u64 {
        self.used_ring
    }

    pub fn set_desc_table(&mut self, addr: u64) {
        if !self.enabled {
            self.desc_table = addr;
        }
    }

    pub fn set_desc_table_low(&mut self, lo: u32) {
        if !self.enabled {
            self.desc_table = (self.desc_table & 0xffff_ffff_0000_0000) | (lo as u64);
        }
    }

    pub fn set_desc_table_high(&mut self, hi: u32) {
        if !self.enabled {
            self.desc_table = (self.desc_table & 0x0000_0000_ffff_ffff) | ((hi as u64) << 32);
        }
    }

    pub fn set_avail_ring(&mut self, addr: u64) {
        if !self.enabled {
            self.avail_ring = addr;
        }
    }

    pub fn set_avail_ring_low(&mut self, lo: u32) {
        if !self.enabled {
            self.avail_ring = (self.avail_ring & 0xffff_ffff_0000_0000) | (lo as u64);
        }
    }

    pub fn set_avail_ring_high(&mut self, hi: u32) {
        if !self.enabled {
            self.avail_ring = (self.avail_ring & 0x0000_0000_ffff_ffff) | ((hi as u64) << 32);
        }
    }

    pub fn set_used_ring(&mut self, addr: u64) {
        if !self.enabled {
            self.used_ring = addr;
        }
    }

    pub fn set_used_ring_low(&mut self, lo: u32) {
        if !self.enabled {
            self.used_ring = (self.used_ring & 0xffff_ffff_0000_0000) | (lo as u64);
        }
    }

    pub fn set_used_ring_high(&mut self, hi: u32) {
        if !self.enabled {
            self.used_ring = (self.used_ring & 0x0000_0000_ffff_ffff) | ((hi as u64) << 32);
        }
    }

    pub fn enable(&mut self, mem: &GuestRam) -> bool {
        if self.enabled {
            return true;
        }
        if self.size == 0 || !self.size.is_power_of_two() || self.size > self.max_size {
            return false;
        }
        if self.desc_table == 0 || self.avail_ring == 0 || self.used_ring == 0 {
            return false;
        }
        if (self.desc_table & 0xf) != 0 || (self.avail_ring & 0x1) != 0 || (self.used_ring & 0x3) != 0
        {
            return false;
        }
        let qsz = self.size as usize;
        let desc_bytes = (DESC_SIZE as usize) * qsz;
        let avail_bytes = (AVAIL_HDR_SIZE as usize) + (AVAIL_ELEM_SIZE as usize) * qsz;
        let used_bytes = (USED_HDR_SIZE as usize) + (USED_ELEM_SIZE as usize) * qsz;
        if mem.validate_range(self.desc_table, desc_bytes).is_err()
            || mem.validate_range(self.avail_ring, avail_bytes).is_err()
            || mem.validate_range(self.used_ring, used_bytes).is_err()
        {
            return false;
        }
        self.enabled = true;
        true
    }

    fn read_desc(mem: &GuestRam, table_gpa: u64, index: u16) -> Result<Descriptor, QueueError> {
        let gpa = table_gpa
            .checked_add((index as u64) * DESC_SIZE)
            .ok_or(QueueError::OutOfBounds(table_gpa, DESC_SIZE as u32))?;
        let mut raw = [0u8; 16];
        mem.read_slice(gpa, &mut raw)
            .map_err(|_| QueueError::OutOfBounds(gpa, 16))?;
        Ok(Descriptor {
            addr: u64::from_le_bytes(raw[0..8].try_into().unwrap()),
            len: u32::from_le_bytes(raw[8..12].try_into().unwrap()),
            flags: u16::from_le_bytes(raw[12..14].try_into().unwrap()),
            next: u16::from_le_bytes(raw[14..16].try_into().unwrap()),
        })
    }

    pub fn pop_avail(&mut self, mem: &GuestRam) -> Result<Option<DescriptorChain>, QueueError> {
        if !self.enabled {
            return Err(QueueError::NotReady);
        }
        let avail_idx_gpa = self
            .avail_ring
            .checked_add(2)
            .ok_or(QueueError::OutOfBounds(self.avail_ring, 2))?;
        let avail_idx = mem
            .load_u16_le(avail_idx_gpa)
            .map_err(|_| QueueError::OutOfBounds(avail_idx_gpa, 2))?;
        // Acquire barrier: ensure descriptor table and guest payload writes published
        // before avail.idx advance are visible to this vCPU/host worker under SMP.
        fence(Ordering::Acquire);
        let pending = avail_idx.wrapping_sub(self.next_avail);
        if pending == 0 {
            return Ok(None);
        }
        if pending > self.size {
            return Err(QueueError::InvalidAvailIdx);
        }

        let ring_slot = (self.next_avail % self.size) as u64;
        let head_gpa = self
            .avail_ring
            .checked_add(AVAIL_HDR_SIZE)
            .and_then(|v| v.checked_add(ring_slot * AVAIL_ELEM_SIZE))
            .ok_or(QueueError::OutOfBounds(self.avail_ring, 2))?;
        let head = mem
            .load_u16_le(head_gpa)
            .map_err(|_| QueueError::OutOfBounds(head_gpa, 2))?;
        self.next_avail = self.next_avail.wrapping_add(1);

        if head >= self.size {
            return Err(QueueError::InvalidHead(head));
        }

        let mut descriptors = Vec::with_capacity(8);
        let mut total_bytes: u64 = 0;
        let mut idx = head;
        let mut steps: u16 = 0;

        loop {
            if steps >= self.size {
                return Err(QueueError::CycleDetected);
            }
            if idx >= self.size {
                return Err(QueueError::InvalidHead(idx));
            }
            let desc = Self::read_desc(mem, self.desc_table, idx)?;
            steps += 1;

            if desc.is_indirect() {
                if steps > 1
                    || desc.is_write()
                    || desc.has_next()
                    || desc.len == 0
                    || (desc.len % 16) != 0
                {
                    return Err(QueueError::InvalidIndirect);
                }
                let ind_count = desc.len / 16;
                if ind_count > MAX_INDIRECT_DESCS {
                    return Err(QueueError::ChainTooLong);
                }
                if mem.validate_range(desc.addr, desc.len as usize).is_err() {
                    return Err(QueueError::OutOfBounds(desc.addr, desc.len));
                }
                let mut ind_idx: u16 = 0;
                let mut ind_steps: u32 = 0;
                loop {
                    if ind_steps >= ind_count {
                        return Err(QueueError::CycleDetected);
                    }
                    if (ind_idx as u32) >= ind_count {
                        return Err(QueueError::InvalidIndirect);
                    }
                    let idesc = Self::read_desc(mem, desc.addr, ind_idx)?;
                    if idesc.is_indirect() {
                        return Err(QueueError::InvalidIndirect);
                    }
                    if mem.validate_range(idesc.addr, idesc.len as usize).is_err() {
                        return Err(QueueError::OutOfBounds(idesc.addr, idesc.len));
                    }
                    total_bytes = total_bytes
                        .checked_add(idesc.len as u64)
                        .ok_or(QueueError::TotalBytesExceeded)?;
                    if total_bytes > MAX_CHAIN_BYTES {
                        return Err(QueueError::TotalBytesExceeded);
                    }
                    descriptors.push(idesc);
                    ind_steps += 1;
                    if !idesc.has_next() {
                        break;
                    }
                    ind_idx = idesc.next;
                }
                break;
            }

            if mem.validate_range(desc.addr, desc.len as usize).is_err() {
                return Err(QueueError::OutOfBounds(desc.addr, desc.len));
            }
            total_bytes = total_bytes
                .checked_add(desc.len as u64)
                .ok_or(QueueError::TotalBytesExceeded)?;
            if total_bytes > MAX_CHAIN_BYTES {
                return Err(QueueError::TotalBytesExceeded);
            }
            descriptors.push(desc);

            if !desc.has_next() {
                break;
            }
            idx = desc.next;
        }

        Ok(Some(DescriptorChain {
            head_index: head,
            descriptors,
        }))
    }

    pub fn push_used(&mut self, mem: &mut GuestRam, head_index: u16, written_len: u32) -> bool {
        if !self.enabled {
            return false;
        }
        let slot = (self.next_used % self.size) as u64;
        let Some(elem_gpa) = self
            .used_ring
            .checked_add(USED_HDR_SIZE)
            .and_then(|v| v.checked_add(slot * USED_ELEM_SIZE))
        else {
            return false;
        };
        let Some(len_gpa) = elem_gpa.checked_add(4) else {
            return false;
        };
        let Some(used_idx_gpa) = self.used_ring.checked_add(2) else {
            return false;
        };
        let _ = mem.store_u32_le(elem_gpa, head_index as u32);
        let _ = mem.store_u32_le(len_gpa, written_len);
        self.next_used = self.next_used.wrapping_add(1);
        // Release barrier: make device payload writes and used.ring[slot] visible before used.idx.
        fence(Ordering::Release);
        let _ = mem.store_u16_le(used_idx_gpa, self.next_used);
        // Full barrier before reading avail.flags to prevent missed interrupts under SMP.
        fence(Ordering::SeqCst);
        let avail_flags = mem.load_u16_le(self.avail_ring).unwrap_or(0);
        (avail_flags & VRING_AVAIL_F_NO_INTERRUPT) == 0
    }

    pub fn snapshot(&self) -> VirtQueueSnapshot {
        VirtQueueSnapshot {
            max_size: self.max_size,
            size: self.size,
            enabled: self.enabled,
            desc_table: self.desc_table,
            avail_ring: self.avail_ring,
            used_ring: self.used_ring,
            next_avail: self.next_avail,
            next_used: self.next_used,
        }
    }

    pub fn from_snapshot(snap: VirtQueueSnapshot, mem: &GuestRam) -> Result<Self, String> {
        if snap.max_size == 0 || !snap.max_size.is_power_of_two() {
            return Err(format!("invalid virtqueue max_size {}", snap.max_size));
        }
        if snap.size == 0 || snap.size > snap.max_size || !snap.size.is_power_of_two() {
            return Err(format!(
                "invalid virtqueue size {} (max {})",
                snap.size, snap.max_size
            ));
        }
        let mut q = Self {
            max_size: snap.max_size,
            size: snap.size,
            enabled: false,
            desc_table: snap.desc_table,
            avail_ring: snap.avail_ring,
            used_ring: snap.used_ring,
            next_avail: snap.next_avail,
            next_used: snap.next_used,
        };
        if snap.enabled && !q.enable(mem) {
            return Err("virtqueue ring addresses fail guest RAM validation".to_string());
        }
        Ok(q)
    }
}
