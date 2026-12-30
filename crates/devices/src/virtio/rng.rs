//! Pure-Rust VirtIO-RNG entropy device (`PCI 0x1af4:0x1044`).

use crate::memory::GuestRam;
use crate::virtio::queue::{VirtQueue, VRING_DESC_F_WRITE};
use crate::virtio::{
    QueueOutcome, VirtioDevice, VirtioDeviceSnapshot, VIRTIO_F_VERSION_1,
    VIRTIO_RING_F_INDIRECT_DESC,
};

pub const PCI_DEVICE_VIRTIO_RNG: u16 = 0x1044;
const VIRTIO_SUBSYS_RNG: u16 = 4;
const PCI_CLASS_MISC: u32 = 0x00ff_0000;
// 256 entries keeps the split-virtqueue allocation above the 8 KiB sub-page slab
// threshold on 16 KiB-page ARM64 guests so avail_ring never straddles a 4 KiB boundary.
const RNG_QUEUE_SIZES: [u16; 1] = [256];

/// Serializable PRNG state for `VirtioRng`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtioRngSnapshot {
    pub state: u64,
}

/// Deterministic SplitMix64 VirtIO-RNG entropy device (works identically on native and Wasm).
pub struct VirtioRng {
    state: u64,
}

impl VirtioRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    pub fn from_snapshot(snap: &VirtioRngSnapshot) -> Self {
        Self { state: snap.state }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

impl VirtioDevice for VirtioRng {
    fn pci_device_id(&self) -> u16 {
        PCI_DEVICE_VIRTIO_RNG
    }

    fn pci_subsystem_id(&self) -> u16 {
        VIRTIO_SUBSYS_RNG
    }

    fn pci_class_code(&self) -> u32 {
        PCI_CLASS_MISC
    }

    fn features(&self) -> u64 {
        VIRTIO_F_VERSION_1 | VIRTIO_RING_F_INDIRECT_DESC
    }

    fn queue_max_sizes(&self) -> &[u16] {
        &RNG_QUEUE_SIZES
    }

    fn read_config(&self, _offset: u64, data: &mut [u8]) {
        data.fill(0);
    }

    fn process_queue(
        &mut self,
        queue_index: u16,
        queue: &mut VirtQueue,
        mem: &mut GuestRam,
    ) -> QueueOutcome {
        if queue_index != 0 {
            return QueueOutcome::default();
        }
        let mut raise_irq = false;
        while let Ok(Some(chain)) = queue.pop_avail(mem) {
            let mut written = 0u32;
            let mut buf = [0u8; 256];
            for desc in &chain.descriptors {
                if (desc.flags & VRING_DESC_F_WRITE) == 0 || desc.len == 0 {
                    continue;
                }
                let mut rem = desc.len as usize;
                let mut addr = desc.addr;
                while rem > 0 {
                    let take = rem.min(buf.len());
                    let mut off = 0usize;
                    while off < take {
                        let w = self.next_u64().to_le_bytes();
                        let chunk = (take - off).min(8);
                        buf[off..off + chunk].copy_from_slice(&w[..chunk]);
                        off += chunk;
                    }
                    if mem.write_slice(addr, &buf[..take]).is_err() {
                        break;
                    }
                    addr = addr.wrapping_add(take as u64);
                    rem -= take;
                    written = written.saturating_add(take as u32);
                }
            }
            if queue.push_used(mem, chain.head_index, written) {
                raise_irq = true;
            }
        }
        QueueOutcome {
            raise_irq,
            needs_reset: false,
        }
    }

    fn snapshot_device_state(&self) -> Option<VirtioDeviceSnapshot> {
        Some(VirtioDeviceSnapshot::Rng(VirtioRngSnapshot {
            state: self.state,
        }))
    }
}
