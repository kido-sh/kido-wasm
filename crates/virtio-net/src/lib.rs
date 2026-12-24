pub mod dhcp;
pub mod dns;
pub mod stack;
pub mod wisp;

#[cfg(test)]
mod tests;

use kido_devices::memory::GuestRam;
use kido_devices::pci::PCI_DEVICE_VIRTIO_NET;
use kido_devices::virtio::queue::{QueueError, VirtQueue};
use kido_devices::virtio::{
    QueueOutcome, VirtioDevice, VirtioDeviceSnapshot, VirtioNetSnapshot, VIRTIO_F_VERSION_1,
};

pub use crate::stack::{
    is_local_mirror_endpoint, NetStack, DEFAULT_GUEST_MAC, DNS_IP, GATEWAY_IP, GUEST_IP,
    LOCAL_MIRROR_IP, LOCAL_MIRROR_PORT, MAX_TCP_SESSIONS, ROUTER_MAC,
};
pub use crate::wisp::WispTransport;

/// Default PCI slot for VirtIO-Net matching kido-vmm so Darwin attaches `en0` cleanly.
pub const DEFAULT_NET_PCI_SLOT: u8 = 2;

const VIRTIO_NET_F_MTU: u64 = 1 << 3;
const VIRTIO_NET_F_MAC: u64 = 1 << 5;

pub const VIRTIO_NET_HDR_LEN: usize = 12;
pub const VIRTIO_NET_MAX_FRAME: usize = 2048;
const DEFAULT_MTU: u16 = 1500;
const LINK_STATUS_UP: u16 = 1;
const QUEUE_MAX_SIZES: [u16; 2] = [256, 256];

/// Modern VirtIO-PCI network device (`0x1041`) backed by pure-Rust `smoltcp` and Wisp v1.
pub struct VirtioNet {
    mac: [u8; 6],
    config: [u8; 16],
    stack: NetStack,
}

impl VirtioNet {
    pub fn new(mac: [u8; 6]) -> Self {
        let mut config = [0u8; 16];
        config[0..6].copy_from_slice(&mac);
        config[6..8].copy_from_slice(&LINK_STATUS_UP.to_le_bytes());
        config[8..10].copy_from_slice(&1u16.to_le_bytes());
        config[10..12].copy_from_slice(&DEFAULT_MTU.to_le_bytes());
        Self {
            mac,
            config,
            stack: NetStack::new(mac),
        }
    }

    /// Restore a VirtioNet device from snapshot metadata with a clean ephemeral network stack.
    pub fn from_snapshot(snap: &VirtioNetSnapshot) -> Result<Self, String> {
        if snap.mac == [0; 6] || (snap.mac[0] & 1) != 0 {
            return Err("invalid MAC address in VirtIO-Net snapshot".to_string());
        }
        Ok(Self::new(snap.mac))
    }

    pub fn mac(&self) -> [u8; 6] {
        self.mac
    }

    pub fn stack(&self) -> &NetStack {
        &self.stack
    }

    pub fn stack_mut(&mut self) -> &mut NetStack {
        &mut self.stack
    }

    fn process_rx(&mut self, queue: &mut VirtQueue, mem: &mut GuestRam) -> QueueOutcome {
        let mut outcome = QueueOutcome::default();
        let budget = queue.size() as usize;
        for _ in 0..budget {
            if !self.stack.has_egress_frame() {
                break;
            }
            let chain = match queue.pop_avail(mem) {
                Ok(Some(c)) => c,
                Ok(None) | Err(QueueError::NotReady) => break,
                Err(_) => {
                    outcome.needs_reset = true;
                    break;
                }
            };
            let Some(frame) = self.stack.pop_egress_frame() else {
                break;
            };
            if frame.is_empty() || frame.len() > VIRTIO_NET_MAX_FRAME {
                if queue.push_used(mem, chain.head_index, 0) {
                    outcome.raise_irq = true;
                }
                continue;
            }

            let total_needed = VIRTIO_NET_HDR_LEN + frame.len();
            let mut written = 0usize;
            let hdr = [0u8; VIRTIO_NET_HDR_LEN];
            let mut ok = true;

            for d in &chain.descriptors {
                if !d.is_write() {
                    ok = false;
                    break;
                }
                if written >= total_needed {
                    break;
                }
                let mut desc_off = 0usize;
                let desc_len = d.len as usize;

                if written < VIRTIO_NET_HDR_LEN && desc_off < desc_len {
                    let hdr_rem = VIRTIO_NET_HDR_LEN - written;
                    let chunk = hdr_rem.min(desc_len - desc_off);
                    let Some(dst_addr) = d.addr.checked_add(desc_off as u64) else {
                        ok = false;
                        break;
                    };
                    if mem
                        .write_slice(dst_addr, &hdr[written..written + chunk])
                        .is_err()
                    {
                        ok = false;
                        break;
                    }
                    written += chunk;
                    desc_off += chunk;
                }

                if written >= VIRTIO_NET_HDR_LEN && written < total_needed && desc_off < desc_len {
                    let frame_off = written - VIRTIO_NET_HDR_LEN;
                    let frame_rem = frame.len() - frame_off;
                    let chunk = frame_rem.min(desc_len - desc_off);
                    let Some(dst_addr) = d.addr.checked_add(desc_off as u64) else {
                        ok = false;
                        break;
                    };
                    if mem
                        .write_slice(
                            dst_addr,
                            &frame[frame_off..frame_off + chunk],
                        )
                        .is_err()
                    {
                        ok = false;
                        break;
                    }
                    written += chunk;
                }
            }

            let used_len = if ok && written == total_needed {
                total_needed as u32
            } else {
                0
            };
            if queue.push_used(mem, chain.head_index, used_len) {
                outcome.raise_irq = true;
            }
        }
        outcome
    }

    fn process_tx(&mut self, queue: &mut VirtQueue, mem: &mut GuestRam) -> QueueOutcome {
        let mut outcome = QueueOutcome::default();
        let budget = queue.size() as usize;
        for _ in 0..budget {
            let chain = match queue.pop_avail(mem) {
                Ok(Some(c)) => c,
                Ok(None) | Err(QueueError::NotReady) => break,
                Err(_) => {
                    outcome.needs_reset = true;
                    break;
                }
            };

            let mut total_len = 0usize;
            let mut valid = true;
            for d in &chain.descriptors {
                if d.is_write() {
                    valid = false;
                    break;
                }
                match total_len.checked_add(d.len as usize) {
                    Some(n) if n <= VIRTIO_NET_HDR_LEN + VIRTIO_NET_MAX_FRAME => total_len = n,
                    _ => {
                        valid = false;
                        break;
                    }
                }
            }

            if valid && total_len > VIRTIO_NET_HDR_LEN {
                let frame_len = total_len - VIRTIO_NET_HDR_LEN;
                let mut frame = Vec::with_capacity(frame_len);
                let mut skipped = 0usize;
                for d in &chain.descriptors {
                    let len = d.len as usize;
                    let Ok(src) = mem.slice(d.addr, len) else {
                        valid = false;
                        break;
                    };
                    if skipped < VIRTIO_NET_HDR_LEN {
                        let hdr_part = (VIRTIO_NET_HDR_LEN - skipped).min(len);
                        skipped += hdr_part;
                        if hdr_part < len {
                            frame.extend_from_slice(&src[hdr_part..]);
                        }
                    } else {
                        frame.extend_from_slice(src);
                    }
                }
                if valid && frame.len() == frame_len {
                    self.stack.ingest_guest_frame(frame);
                }
            }

            if queue.push_used(mem, chain.head_index, 0) {
                outcome.raise_irq = true;
            }
        }
        outcome
    }
}

impl WispTransport for VirtioNet {
    fn is_wisp_connected(&self) -> bool {
        self.stack.is_wisp_connected()
    }

    fn set_wisp_connected(&mut self, connected: bool) {
        self.stack.set_wisp_connected(connected);
    }

    fn drain_wisp_tx_frames(&mut self) -> Vec<Vec<u8>> {
        self.stack.drain_wisp_tx_frames()
    }

    fn pop_wisp_tx_frame(&mut self) -> Option<Vec<u8>> {
        self.stack.pop_wisp_tx_frame()
    }

    fn push_wisp_rx_frame(&mut self, frame: &[u8]) {
        self.stack.push_wisp_rx_frame(frame);
    }
}

impl VirtioDevice for VirtioNet {
    fn pci_device_id(&self) -> u16 {
        PCI_DEVICE_VIRTIO_NET
    }

    fn pci_subsystem_id(&self) -> u16 {
        0x0001
    }

    fn pci_class_code(&self) -> u32 {
        0x020000
    }

    fn features(&self) -> u64 {
        VIRTIO_F_VERSION_1 | VIRTIO_NET_F_MAC | VIRTIO_NET_F_MTU
    }

    fn queue_max_sizes(&self) -> &[u16] {
        &QUEUE_MAX_SIZES
    }

    fn read_config(&self, offset: u64, data: &mut [u8]) {
        let Ok(base) = usize::try_from(offset) else {
            data.fill(0);
            return;
        };
        for (i, byte) in data.iter_mut().enumerate() {
            let idx = base.saturating_add(i);
            *byte = self.config.get(idx).copied().unwrap_or(0);
        }
    }

    fn process_queue(
        &mut self,
        queue_index: u16,
        queue: &mut VirtQueue,
        mem: &mut GuestRam,
    ) -> QueueOutcome {
        match queue_index {
            0 => self.process_rx(queue, mem),
            1 => self.process_tx(queue, mem),
            _ => QueueOutcome::default(),
        }
    }

    fn reset(&mut self) {
        self.stack.reset();
    }

    fn snapshot_device_state(&self) -> Option<VirtioDeviceSnapshot> {
        Some(VirtioDeviceSnapshot::Net(VirtioNetSnapshot {
            mac: self.mac,
        }))
    }

    fn poll_device(&mut self, now_ms: u64) {
        self.stack.poll(now_ms);
    }

    fn has_pending_rx(&self) -> bool {
        self.stack.has_egress_frame()
    }

    fn has_wisp_tx(&self) -> bool {
        self.stack.has_wisp_tx()
    }

    fn drain_wisp_tx_frame(&mut self) -> Option<Vec<u8>> {
        self.stack.pop_wisp_tx_frame()
    }

    fn push_wisp_rx_frame(&mut self, frame: &[u8]) {
        self.stack.push_wisp_rx_frame(frame);
    }

    fn set_wisp_connected(&mut self, connected: bool) {
        self.stack.set_wisp_connected(connected);
    }

    fn wisp_stream_rx_room(&self, stream_id: u32) -> Option<usize> {
        self.stack.stream_rx_room(stream_id)
    }
}
